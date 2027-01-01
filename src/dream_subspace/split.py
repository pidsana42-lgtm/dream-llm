"""DreamSplit & DreamSplit-MoE: Dual-Precision Sub-4-Bit Quantization with Shared INT8 <BOS> Core.

Splits each weight matrix W into:
    W_hat = A* U^T (INT8/FP16 <BOS> Core) + R_hat (2-bit or 3-bit Nullspace Residual)
with Exact Core Absorption A* = (W - R_hat) U (Proposition 1: exact zero error on span(U) in FP
before INT8 rounding) and shared core basis U across co-input projections & all MoE experts.

Includes:
  - `RealPacked2BitLinear` & `SharedInt8Basis`: true uint8 2-bit packing (4 weights/byte)
  - `pack_model_dreamsplit_2bit`: in-place compression of HuggingFace CausalLMs
  - `save_dreamsplit_2bit` & `load_dreamsplit_2bit`: complete save/reload roundtrip for packed checkpoints
  - `dreamsplit_quantize_moe_experts`: shared-<BOS>-core quantization across all E MoE experts (simulated)
  - `include_moe=True`: real bit-packing of sparse MoE experts, see `dream_subspace.moe_split`
"""
from __future__ import annotations

import warnings
import weakref
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dream_subspace.bos import discover_co_input_groups, extract_bos_subspace, get_decoder_layers, projection_shape, projection_weight, sample_bos_dreams
from dream_subspace.quant import fit_group_qparams_mse, gptq_apply_hinv, prepare_hinv
from dream_subspace.triton_kernel import (
    can_use_triton_2bit,
    from_triton_layout,
    supports_triton_layout,
    to_triton_layout,
    triton_2bit_linear,
)


def quant_int8_per_col(M: torch.Tensor) -> torch.Tensor:
    """Symmetric per-column INT8 quantization for compact core factors A and U."""
    s = M.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(M / s).clamp(-127, 127) * s


class SharedInt8Basis(nn.Module):
    """Shared INT8 <BOS> core basis U (d_in x r) referenced across co-input projections or MoE experts.

    Two inference caches make `z = x @ U` cheap. Neither is a buffer, so `state_dict()` only ever holds
    `U_q` and `U_s`:

    - `U` itself, dequantized to the dtype of `x` (`d_in * r * 2` bytes in FP16), so a projection is one
      cuBLAS call. It is rebuilt when `U_q`/`U_s` are modified or replaced, or when the dtype changes.
    - The last `z`: co-input projections (`q/k/v`, `gate/up`) receive the same tensor object `x`. A hit
      requires the very same live tensor (`x_ref() is x`) at the same `_version`, never just an equal
      `data_ptr()`, so memory recycled by the allocator cannot produce a stale hit. `x` is only weakly
      referenced.
    """

    # Class-level defaults keep modules pickled by older versions loadable
    _cache: tuple | None = None
    _u_fp: torch.Tensor | None = None
    _u_key: tuple | None = None

    def __init__(self, U_fp: torch.Tensor | None = None, shape: tuple[int, int] | None = None):
        super().__init__()
        if U_fp is not None:
            s = U_fp.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(U_fp / s).clamp(-127, 127).to(torch.int8).contiguous()
            self.register_buffer("U_q", q)
            self.register_buffer("U_s", s.squeeze(0).to(torch.float16).contiguous())
        elif shape is not None:
            d_in, r = shape
            self.register_buffer("U_q", torch.zeros((d_in, r), dtype=torch.int8))
            self.register_buffer("U_s", torch.ones((r,), dtype=torch.float16))
        else:
            raise ValueError("Provide either `U_fp` or `shape=(d_in, r)`.")

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("_cache", "_u_fp", "_u_key"):  # weak references cannot be pickled or deep-copied
            state.pop(name, None)
        return state

    def _apply(self, fn, recurse=True):
        self.clear_cache(basis=True)
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear_cache(basis=True)
        super()._load_from_state_dict(*args, **kwargs)

    def clear_cache(self, basis: bool = False) -> None:
        """Forget the last projection and, with `basis=True`, the dequantized U as well."""
        self._cache = None
        if basis:
            self._u_fp = self._u_key = None

    def _dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        return (self.U_q.to(dtype) * self.U_s.to(dtype)).T.contiguous()

    def basis_fp(self, dtype: torch.dtype) -> torch.Tensor:
        """Return U as a `(r, d_in)` weight for `F.linear`, cached for one dtype at a time.

        A compiled graph cannot check tensor versions, so it uses the U cached at trace time (or
        dequantizes in the graph if there is none). After editing `U_q`/`U_s` by hand under
        `torch.compile`, call `clear_cache(basis=True)`; `load_state_dict()` and `.to()` already do.
        """
        if torch.compiler.is_compiling():
            u = self._u_fp
            return u if u is not None and u.dtype == dtype else self._dequantize(dtype)
        if self.U_q.is_inference() or self.U_s.is_inference():
            return self._dequantize(dtype)  # inference tensors have no version counter to validate
        key = self._u_key
        if (
            key is None
            or key[0]() is not self.U_q
            or key[1]() is not self.U_s
            or key[2:] != (self.U_q._version, self.U_s._version, dtype)
        ):
            # Must be a normal tensor even if the first call happens under `torch.inference_mode()`
            with torch.inference_mode(False), torch.no_grad():
                u = self._dequantize(dtype)
            if u.is_cuda:
                # As for parameters: CUDA graphs then read it in place instead of copying it on every call
                torch._dynamo.mark_static_address(u)
            self._u_fp = u
            self._u_key = (
                weakref.ref(self.U_q),
                weakref.ref(self.U_s),
                self.U_q._version,
                self.U_s._version,
                dtype,
            )
        return self._u_fp

    def _can_cache(self, x: torch.Tensor) -> bool:
        # Inference tensors carry no version counter, so in-place edits would go unnoticed.
        return not (
            torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled()
            or x.is_inference()
            or self.U_q.is_inference()
            or self.U_s.is_inference()
        )

    def _cached(self, x: torch.Tensor) -> torch.Tensor | None:
        if self._cache is None:
            return None
        refs, versions, x_ptr, z = self._cache
        if (
            all(ref() is t for ref, t in zip(refs, (x, self.U_q, self.U_s)))
            and versions == (x._version, self.U_q._version, self.U_s._version, z._version)
            and x_ptr == x.data_ptr()  # catches `x.data = other`, which keeps identity and version
        ):
            return z
        return None

    def project_x(self, x: torch.Tensor) -> torch.Tensor:
        """Return `z = x @ U`, reusing the previous result when `x` is the same unmodified tensor.

        The `z` cache is bypassed under autograd, autocast, `torch.inference_mode()` and `torch.compile`.
        """
        # `is_compiling()` comes first: it is a constant while tracing, so no cache code is traced.
        use_cache = not torch.compiler.is_compiling() and self._can_cache(x)
        if use_cache:
            z = self._cached(x)
            if z is not None:
                return z
        z = F.linear(x, self.basis_fp(x.dtype))
        if use_cache:
            self._cache = (
                tuple(weakref.ref(t) for t in (x, self.U_q, self.U_s)),
                (x._version, self.U_q._version, self.U_s._version, z._version),
                x.data_ptr(),
                z,
            )
        return z


class RealPacked2BitLinear(nn.Module):
    """True bit-packed 2-bit linear layer (4 weights/byte uint8) + shared INT8 <BOS> Core A @ U^T.

    Automatically dispatches autoregressive decoding (`M <= 16`) on CUDA GPUs to the fused Triton
    2-bit dequant-GEMV kernel (`dream_subspace.triton_kernel`): residual, INT8 core and bias are evaluated in
    a single launch without materializing FP16 matrices in VRAM. Falls back cleanly to PyTorch on CPU/MPS
    or large prefill batches (`M > 16`, where cuBLAS GEMM amortizes unpacking).

    The first eager forward on a CUDA GPU with Triton converts `qweight`, `scales`, `zeros` and `A_q` IN
    PLACE to the kernel's coalesced layout (see `dream_subspace.triton_kernel`), so no second copy stays in VRAM.
    `state_dict()` still emits the row-major checkpoint format (converted on the CPU), and
    `load_state_dict()` accepts it in either state.
    """

    _triton_layout: bool = False  # class-level default keeps modules pickled by older versions loadable

    def __init__(
        self,
        d_out: int,
        d_in: int,
        scales: torch.Tensor | None = None,
        zeros: torch.Tensor | None = None,
        q_codes: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        A_fp: torch.Tensor | None = None,
        shared_basis: SharedInt8Basis | None = None,
        group_size: int = 64,
        has_bias: bool = False,
        rank: int = 0,
        use_triton: bool = True,
    ):
        super().__init__()
        self.d_out = int(d_out)
        self.d_in = int(d_in)
        self.group_size = int(group_size)
        self.use_triton = bool(use_triton)
        n_groups = (self.d_in + self.group_size - 1) // self.group_size
        packed_cols = (self.d_in + 3) // 4

        if q_codes is not None and scales is not None and zeros is not None:
            q_u8 = q_codes.to(torch.uint8)
            pad4 = (4 - (q_u8.shape[1] % 4)) % 4
            if pad4 > 0:
                q_u8 = F.pad(q_u8, (0, pad4))
            packed = (
                q_u8[:, 0::4]
                | (q_u8[:, 1::4] << 2)
                | (q_u8[:, 2::4] << 4)
                | (q_u8[:, 3::4] << 6)
            ).contiguous()
            self.register_buffer("qweight", packed)
            self.register_buffer("scales", scales.to(torch.float16).contiguous())
            self.register_buffer("zeros", zeros.to(torch.float16).contiguous())
        else:
            self.register_buffer("qweight", torch.zeros((self.d_out, packed_cols), dtype=torch.uint8))
            self.register_buffer("scales", torch.ones((self.d_out, n_groups), dtype=torch.float16))
            self.register_buffer("zeros", torch.zeros((self.d_out, n_groups), dtype=torch.float16))

        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float16).contiguous())
        elif has_bias:
            self.register_buffer("bias", torch.zeros((self.d_out,), dtype=torch.float16))
        else:
            self.bias = None

        self.shared_basis = shared_basis
        if A_fp is not None and shared_basis is not None:
            s_a = A_fp.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / 127.0
            q_a = torch.round(A_fp / s_a).clamp(-127, 127).to(torch.int8).contiguous()
            self.register_buffer("A_q", q_a)
            self.register_buffer("A_s", s_a.squeeze(0).to(torch.float16).contiguous())
        elif rank > 0 and shared_basis is not None:
            self.register_buffer("A_q", torch.zeros((self.d_out, rank), dtype=torch.int8))
            self.register_buffer("A_s", torch.ones((rank,), dtype=torch.float16))
        else:
            self.A_q = None
            self.A_s = None

    def _layout_buffers(self) -> dict[str, torch.Tensor | None]:
        return {"qweight": self.qweight, "scales": self.scales, "zeros": self.zeros, "A_q": self.A_q}

    def _row_major(self, device: str | torch.device | None = None) -> dict[str, torch.Tensor | None]:
        """Weight buffers in the `(d_out, ...)` checkpoint format, whatever the current layout is."""
        bufs = self._layout_buffers()
        if device is not None:
            bufs = {k: None if t is None else t.to(device) for k, t in bufs.items()}
        return from_triton_layout(**bufs, d_out=self.d_out, d_in=self.d_in) if self._triton_layout else bufs

    def _coalesced(self) -> dict[str, torch.Tensor | None]:
        """Weight buffers in the Triton layout, whatever the current layout is."""
        bufs = self._layout_buffers()
        return bufs if self._triton_layout else to_triton_layout(**bufs, group_size=self.group_size)

    def _set_layout(self, triton: bool) -> None:
        """Replace the weight buffers by their converted version; the old ones are freed."""
        if triton == self._triton_layout:
            return
        # Buffers must stay normal tensors even if the first call happens under `torch.inference_mode()`
        with torch.inference_mode(False), torch.no_grad():
            bufs = self._coalesced() if triton else self._row_major()
        for name, t in bufs.items():
            setattr(self, name, t)
        self._triton_layout = triton

    def prepare_for_triton(self) -> None:
        """Convert the weights to the coalesced layout now, if this layer can use the Triton kernel."""
        if self.use_triton and supports_triton_layout(self.qweight, self.group_size):
            self._set_layout(True)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self._triton_layout:
            # Convert on the CPU: a whole-model `state_dict()` must not duplicate the weights in VRAM
            for name, t in self._row_major(device="cpu").items():
                if t is not None:
                    destination[prefix + name] = t

    def _load_from_state_dict(self, *args, **kwargs):
        self._set_layout(False)  # checkpoints are row-major; the next forward converts again
        super()._load_from_state_dict(*args, **kwargs)

    def unpack_residual(self, dtype: torch.dtype) -> torch.Tensor:
        """Dequantize the 2-bit residual to a dense `(d_out, d_in)` matrix."""
        bufs = self._row_major()
        qweight, scales, zeros = bufs["qweight"], bufs["scales"], bufs["zeros"]
        b0 = (qweight & 0x03).to(dtype)
        b1 = ((qweight >> 2) & 0x03).to(dtype)
        b2 = ((qweight >> 4) & 0x03).to(dtype)
        b3 = ((qweight >> 6) & 0x03).to(dtype)
        q = torch.stack([b0, b1, b2, b3], dim=-1).reshape(self.d_out, -1)[:, : self.d_in]
        pad = (self.group_size - (self.d_in % self.group_size)) % self.group_size
        if pad > 0:
            q = F.pad(q, (0, pad))
        qg = q.view(self.d_out, -1, self.group_size)
        return ((qg - zeros.to(dtype).unsqueeze(-1)) * scales.to(dtype).unsqueeze(-1)).reshape(self.d_out, -1)[:, : self.d_in]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        has_core = self.A_q is not None and self.shared_basis is not None
        if not torch.compiler.is_compiling():
            # Also on prefill, which usually runs eagerly: a decode step compiled later finds the layout ready
            self.prepare_for_triton()
        if self.use_triton and can_use_triton_2bit(x, self.qweight, self.group_size):
            bufs = self._coalesced()
            return triton_2bit_linear(
                x,
                bufs["qweight"],
                bufs["scales"],
                bufs["zeros"],
                self.d_out,
                self.group_size,
                bias=self.bias,
                z=self.shared_basis.project_x(x) if has_core else None,
                A_q=bufs["A_q"] if has_core else None,
                A_s=self.A_s if has_core else None,
            )
        w = self.unpack_residual(x.dtype)
        y = F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)
        if has_core:
            z = self.shared_basis.project_x(x)
            a_q = self.A_q.T[: self.d_out] if self._triton_layout else self.A_q
            y = y + F.linear(z, a_q.to(x.dtype) * self.A_s.to(x.dtype))
        return y


@torch.no_grad()
def prepare_for_triton(model: nn.Module, dtype: torch.dtype = torch.float16) -> nn.Module:
    """Eagerly build what the first CUDA forward would build lazily, for activations of `dtype`.

    Only needed before `torch.compile` when no eager forward (such as the prefill) runs first: a graph
    traced on an unprepared model stays correct, but redoes the layout conversion on every call.
    """
    for mod in model.modules():
        if isinstance(mod, RealPacked2BitLinear):
            mod.prepare_for_triton()
        elif isinstance(mod, SharedInt8Basis):
            mod.basis_fp(dtype)
    return model


@torch.no_grad()
def dreamsplit_quantize_matrix(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    bits: int = 2,
    rank: int = 64,
    group_size: int = 64,
    core_bits: int = 8,
    n_iters: int = 2,
    U_override: torch.Tensor | None = None,
    H_deflated_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run DreamSplit alternating core-absorption + ridge-floored nullspace OBS on matrix W."""
    W = W_in.float()
    if U_override is not None and H_deflated_override is not None:
        U = U_override.float()
        H_use = H_deflated_override.float()
    else:
        sub = extract_bos_subspace(H_in, rank=rank)
        U = sub.U
        H_use = sub.H_deflated

    Hinv, dead, perm, invperm = prepare_hinv(H_use, bits=bits, actorder=True)
    A = W @ U
    R_hat = None
    for _ in range(n_iters):
        R = W - A @ U.T
        R_hat = gptq_apply_hinv(R, Hinv, dead, perm, invperm, bits=bits, group_size=group_size)
        A = (W - R_hat) @ U  # Exact Core Absorption: (R_hat + A U^T) U == W U!

    if core_bits == 8:
        W_hat = R_hat + quant_int8_per_col(A) @ quant_int8_per_col(U).T
    elif core_bits == 16:
        W_hat = R_hat + A.half().float() @ U.half().float().T
    else:
        W_hat = R_hat + A @ U.T
    return W_hat, R_hat, A, U


@torch.no_grad()
def dreamsplit_quantize_moe_experts(
    experts_3d: torch.Tensor,
    H_shared: torch.Tensor,
    bits: int = 2,
    rank: int = 64,
    group_size: int = 64,
    core_bits: int = 8,
    n_iters: int = 2,
    chunk_experts: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DreamSplit-MoE: Simulated dual-precision quantization of E routed experts sharing ONE <BOS> core U.

    Eliminates MoE expert starvation by computing one layer-wide <BOS> Hessian H_shared across all
    tokens entering the MoE block, amortizing the shared basis U across all E experts (~0 overhead).
    Note: returns dequantized weights in the original tensor dtype for PPL/accuracy evaluation
    (does not bit-pack experts to uint8).
    """
    E, d_out, d_in = experts_3d.shape
    sub = extract_bos_subspace(H_shared, rank=min(rank, d_in // 4))
    Hinv, dead, perm, invperm = prepare_hinv(sub.H_deflated, bits=bits, actorder=True)
    U = sub.U
    U_q = quant_int8_per_col(U) if core_bits == 8 else (U.half().float() if core_bits == 16 else U)

    out = torch.empty_like(experts_3d, dtype=torch.float32)
    for e0 in range(0, E, chunk_experts):
        e1 = min(e0 + chunk_experts, E)
        W_blk = experts_3d[e0:e1].float().reshape((e1 - e0) * d_out, d_in)
        A = W_blk @ U
        R_hat = None
        for _ in range(n_iters):
            R = W_blk - A @ U.T
            R_hat = gptq_apply_hinv(R, Hinv, dead, perm, invperm, bits=bits, group_size=group_size)
            A = (W_blk - R_hat) @ U
        A_q = quant_int8_per_col(A) if core_bits == 8 else (A.half().float() if core_bits == 16 else A)
        out[e0:e1] = (R_hat + A_q @ U_q.T).view(e1 - e0, d_out, d_in)
    return out.to(dtype=experts_3d.dtype), U


@torch.no_grad()
def _gptq_2bit_packable(W_in: torch.Tensor, H_in: torch.Tensor, group_size: int = 64):
    W = W_in.clone().float()
    H = H_in.clone().float()
    d_out, d_in = W.shape
    maxq = 3
    diag = torch.arange(d_in, device=W.device)
    dead = (~torch.isfinite(H[diag, diag])) | (H[diag, diag] <= 0)
    if dead.all():
        # Degenerate Hessian (e.g. non-finite or zero-activation layer): fall back to identity instead of zeroing W
        H = torch.eye(d_in, device=W.device, dtype=torch.float32)
        dead = torch.zeros(d_in, dtype=torch.bool, device=W.device)
    elif dead.any():
        H = torch.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
        H[dead, dead] = 1.0
        W[:, dead] = 0.0
    orig_diag = H[diag, diag].clone()
    damp = 0.10 * torch.mean(orig_diag).clamp(min=1e-6)
    Hinv = None
    for mult in (1.0, 2.0, 5.0, 20.0, 100.0):
        try:
            H[diag, diag] = orig_diag + mult * damp
            L = torch.linalg.cholesky(H)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
            break
        except RuntimeError:
            continue

    n_groups = (d_in + group_size - 1) // group_size
    Q = torch.zeros_like(W)
    Q_codes = torch.zeros((d_out, d_in), dtype=torch.uint8, device=W.device)
    scales = torch.zeros((d_out, n_groups), dtype=torch.float32, device=W.device)
    zeros = torch.zeros((d_out, n_groups), dtype=torch.float32, device=W.device)

    for g_idx, i1 in enumerate(range(0, d_in, group_size)):
        i2 = min(i1 + group_size, d_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        scale, zp = fit_group_qparams_mse(W1, bits=2)
        s, z = scale[:, 0], zp[:, 0]
        scales[:, g_idx] = s
        zeros[:, g_idx] = z
        if Hinv is None:
            codes = torch.round(W1 / s.unsqueeze(1) + z.unsqueeze(1)).clamp(0, maxq)
            Q_codes[:, i1:i2] = codes.to(torch.uint8)
            Q[:, i1:i2] = (codes - z.unsqueeze(1)) * s.unsqueeze(1)
            continue
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i].clamp(min=1e-6)
            code = torch.round(w / s + z).clamp(0, maxq)
            q = (code - z) * s
            Q1[:, i] = q
            Q_codes[:, i1 + i] = code.to(torch.uint8)
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        if i2 < d_in:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, scales, zeros, Q_codes


def _set_submodule(root: nn.Module, path: str, val: nn.Module):
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    setattr(cur, parts[-1], val)


@torch.no_grad()
def pack_model_dreamsplit_2bit(
    model: nn.Module,
    tokenizer,
    rank: int = 64,
    group_size: int = 64,
    n_dreams: int = 64,
    seq_len: int = 128,
    batch_size: int = 8,
    min_dim: int = 64,
    seed: int | None = 42,
    include_moe: bool = False,
    experts_only: bool = False,
    layer_path: str | None = None,
) -> nn.Module:
    """Compress a HuggingFace CausalLM in-place into REAL bit-packed 2-bit + shared INT8 <BOS> Core.

    With `include_moe=True`, the experts of sparse MoE blocks are packed as well, into banks that share one
    layer-wide basis (`dream_subspace.moe_split`). Their routers stay in floating point.
    """
    from dream_subspace.moe_split import ExpertHessians, SharedCoreMoEBlock, find_moe_experts, pack_experts

    if include_moe and group_size % 16:
        raise ValueError(f"include_moe=True needs a group_size that is a multiple of 16, got {group_size}.")
    device = next(model.parameters()).device
    dream_seqs = sample_bos_dreams(
        model, tokenizer, n_seqs=n_dreams, seq_len=seq_len, batch_size=min(16, n_dreams), seed=seed
    )
    layers = get_decoder_layers(model, layer_path=layer_path)
    captured = []

    def to_dev(obj, dev):
        if torch.is_tensor(obj):
            return obj.detach().to(dev)
        if isinstance(obj, tuple):
            return tuple(to_dev(x, dev) for x in obj)
        if isinstance(obj, list):
            return [to_dev(x, dev) for x in obj]
        if isinstance(obj, dict):
            return {k: to_dev(v, dev) for k, v in obj.items()}
        return obj

    class Catcher(nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.orig = orig
            for a in ("layer_type", "layer_idx"):
                if hasattr(orig, a):
                    setattr(self, a, getattr(orig, a))
        def forward(self, *args, **kwargs):
            if args:
                h_in, rest_args = args[0], args[1:]
                kw_rest = kwargs
            else:
                kw_rest = dict(kwargs)
                h_in = kw_rest.pop("hidden_states")
                rest_args = ()
            captured.append((h_in.detach().cpu(), to_dev(rest_args, "cpu"), to_dev(kw_rest, "cpu")))
            raise ValueError("caught")

    orig_l0 = layers[0]
    layers[0] = Catcher(orig_l0)
    try:
        for i in range(0, len(dream_seqs), batch_size):
            inp = torch.stack([s[:seq_len] for s in dream_seqs[i : i + batch_size]], dim=0).to(device)
            try:
                model(input_ids=inp, use_cache=False)
            except ValueError as e:
                if str(e) != "caught":
                    raise
    finally:
        layers[0] = orig_l0

    packed_count = 0
    skipped_unrouted = 0
    has_3d_experts = False

    for layer in layers:
        moe_experts = find_moe_experts(layer) if include_moe else {}
        routers = {id(m.router_linear) for m in layer.modules() if isinstance(m, SharedCoreMoEBlock)}
        # Also protect native 5.x MoE router/gate linears (critical when num_experts >= min_dim, e.g. E=64/128)
        for mod_name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear) and any(
                k in mod_name.lower() for k in ("router", "moe.gate", "block_sparse_moe.gate", "mlp.gate")
            ):
                if not mod_name.endswith("gate_proj"):
                    routers.add(id(mod))
        moe_params = {id(p) for m in moe_experts.values() for p in m.parameters()}
        if any(p.ndim == 3 and id(p) not in moe_params for p in layer.parameters()):
            has_3d_experts = True
        targets = (
            []
            if (include_moe and experts_only)
            else [
                (n, m)
                for n, m in layer.named_modules()
                if (sh := projection_shape(m)) is not None and min(sh) >= min_dim and id(m) not in routers
            ]
        )
        if not targets and not moe_experts:
            continue
        name_to_mod = dict(targets)
        if targets:
            h0, a0, kw0 = captured[0]
            g_rep, g_to_p = discover_co_input_groups(
                layer, targets, lambda: layer(h0.to(device), *to_dev(a0, device), **to_dev(kw0, device))
            )
            seen_names = {pn for pnames in g_to_p.values() for pn in pnames}
            skipped_unrouted += len(targets) - len(seen_names)
        else:
            g_rep, g_to_p = {}, {}

        H_acc, cnts = {}, {}
        hs = []
        for gid, rn in g_rep.items():
            def make_h(g):
                def hook(_m, inp, _o):
                    if inp[0].numel() == 0:
                        return
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    h = x.T @ x
                    H_acc[g] = h if g not in H_acc else H_acc[g] + h
                    cnts[g] = cnts.get(g, 0) + x.shape[0]
                return hook
            hs.append(name_to_mod[rn].register_forward_hook(make_h(gid)))
        moe_hessians = {path: ExpertHessians(m) for path, m in moe_experts.items()}
        hs.extend(h.handle for h in moe_hessians.values())
        for hc, ac, kwc in captured:
            layer(hc.to(device), *to_dev(ac, device), **to_dev(kwc, device))
        for h in hs:
            h.remove()

        for path in list(moe_experts):
            hessians = moe_hessians.pop(path)
            if not hessians.H:
                skipped_unrouted += 1
                continue
            _set_submodule(layer, path, pack_experts(moe_experts.pop(path), hessians, rank, group_size).to(device))
            packed_count += 1

        for gid, pnames in g_to_p.items():
            if gid not in H_acc:
                skipped_unrouted += len(pnames)
                continue
            H_sc = H_acc.pop(gid) * (2.0 / max(cnts[gid], 1))
            r_use = max(1, min(rank, H_sc.shape[0] // 4))
            sub = extract_bos_subspace(H_sc, rank=r_use)
            shared_basis = SharedInt8Basis(sub.U).to(device)
            for pn in pnames:
                mod = name_to_mod[pn]
                W = projection_weight(mod).detach().float()
                bias = mod.bias.data if mod.bias is not None else None
                A = W @ sub.U
                for _ in range(2):
                    R = W - A @ sub.U.T
                    R_hat, sc, zp, q_codes = _gptq_2bit_packable(R, sub.H_deflated, group_size=group_size)
                    A = (W - R_hat) @ sub.U
                packed = RealPacked2BitLinear(
                    W.shape[0], W.shape[1], sc, zp, q_codes, bias=bias, A_fp=A, shared_basis=shared_basis, group_size=group_size
                ).to(device)
                _set_submodule(layer, pn, packed)
                packed_count += 1

        new_cap = []
        for hc, ac, kwc in captured:
            out = layer(hc.to(device), *to_dev(ac, device), **to_dev(kwc, device))
            h_next = out[0] if isinstance(out, tuple) else out
            if not torch.isfinite(h_next).all():
                h_next = torch.nan_to_num(h_next, nan=0.0, posinf=65000.0, neginf=-65000.0)
            new_cap.append((h_next.detach().cpu(), ac, kwc))
        captured = new_cap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if packed_count == 0:
        raise RuntimeError(
            f"pack_model_dreamsplit_2bit packed 0 layers on {type(model).__name__} (min_dim={min_dim}). "
            "Supported projections are standard nn.Linear and Hugging Face Conv1D."
        )
    if skipped_unrouted > 0 or has_3d_experts:
        warnings.warn(
            f"pack_model_dreamsplit_2bit skipped {skipped_unrouted} unrouted projection(s) "
            f"(3D MoE expert tensors present={has_3d_experts}). "
            + (
                "Their block layout is not supported by `include_moe=True`."
                if include_moe
                else "Pass `include_moe=True` to bit-pack the experts of sparse MoE blocks."
            ),
            UserWarning,
            stacklevel=2,
        )

    return model


compress_dreamsplit = pack_model_dreamsplit_2bit


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def save_dreamsplit_2bit(
    model: nn.Module, path: str | Path, model_id: str | None = None
) -> None:
    """Save a packed DreamSplit 2-bit model with layout metadata so `load_dreamsplit_2bit` can reconstruct it safely."""
    from dream_subspace.moe_split import moe_checkpoint_meta

    basis_id_map: dict[int, str] = {}
    bases_meta: dict[str, list[int]] = {}
    packed_meta: dict[str, dict] = {}
    packed_mod_ids: set[int] = set()

    for name, mod in model.named_modules():
        if isinstance(mod, RealPacked2BitLinear):
            packed_mod_ids.add(id(mod))
            bid = None
            r = 0
            if mod.shared_basis is not None:
                packed_mod_ids.add(id(mod.shared_basis))
                ptr = id(mod.shared_basis)
                if ptr not in basis_id_map:
                    basis_id_map[ptr] = f"b{len(basis_id_map)}"
                    bases_meta[basis_id_map[ptr]] = [int(x) for x in mod.shared_basis.U_q.shape]
                bid = basis_id_map[ptr]
                r = int(mod.A_s.numel()) if mod.A_q is not None else 0
            packed_meta[name] = {
                "d_out": int(mod.d_out),
                "d_in": int(mod.d_in),
                "group_size": int(mod.group_size),
                "has_bias": bool(mod.bias is not None),
                "basis_id": bid,
                "rank": int(r),
            }

    # Record dtype of non-packed floating-point parameters (embeddings, norms, lm_head)
    # so reloading onto an FP32 skeleton does NOT bloat VRAM!
    non_packed_dtype = "float16"
    for mod in model.modules():
        if id(mod) in packed_mod_ids:
            continue
        for p in mod.parameters(recurse=False):
            if p.is_floating_point():
                non_packed_dtype = str(p.dtype).replace("torch.", "")
                break
        else:
            continue
        break

    inferred_id = model_id or getattr(getattr(model, "config", None), "_name_or_path", None)
    moe_meta = moe_checkpoint_meta(model)
    payload = {
        # Dense checkpoints keep the v1 format, so older releases still read them
        "format": "dreamsplit_2bit_v2" if moe_meta else "dreamsplit_2bit_v1",
        "model_id": inferred_id,
        "non_packed_dtype": non_packed_dtype,
        "bases_meta": bases_meta,
        "packed_meta": packed_meta,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if moe_meta:
        payload["moe_meta"] = moe_meta
    torch.save(payload, str(path))


def load_dreamsplit_2bit(
    model_or_path: nn.Module | str | Path,
    path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Safely reconstruct `RealPacked2BitLinear` + shared `SharedInt8Basis` modules using `weights_only=True`.

    Supports two calling conventions:
      - `load_dreamsplit_2bit(model_skeleton, "ckpt.pt", device="cuda")`
      - `load_dreamsplit_2bit("ckpt.pt", device="cuda")` (builds skeleton from saved HF `model_id` config)
    """
    if isinstance(model_or_path, (str, Path)):
        ckpt_path = model_or_path
        model = None
    else:
        model = model_or_path
        ckpt_path = path
    if ckpt_path is None:
        raise ValueError("Checkpoint path must be provided to load_dreamsplit_2bit.")

    # Always use weights_only=True so loading a .pt checkpoint can never execute arbitrary pickle code!
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if payload.get("format") not in ("dreamsplit_2bit_v1", "dreamsplit_2bit_v2"):
        raise ValueError(f"Unrecognized DreamSplit checkpoint format: {payload.get('format')!r}")

    saved_dtype = _DTYPE_MAP.get(payload.get("non_packed_dtype", ""), None)
    if model is None:
        model_id = payload.get("model_id")
        if not model_id:
            raise ValueError(
                "Checkpoint has no saved `model_id`. Pass an initialized `model` skeleton: "
                "`load_dreamsplit_2bit(model, path, device=...)`."
            )
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_config(cfg)

    # Cast ONLY non-packed floating-point parameters (embeddings, norms, lm_head) to saved dtype,
    # preserving FP32 buffers such as RoPE inv_freq so rotary embeddings stay bit-exact!
    if saved_dtype is not None:
        for p in model.parameters():
            if p.is_floating_point():
                p.data = p.data.to(saved_dtype)

    if payload.get("moe_meta"):
        from dream_subspace.moe_split import install_packed_experts

        # Before the dense projections: a replaced block hands its shared expert over to its successor
        for mod_path, meta in payload["moe_meta"].items():
            install_packed_experts(model, mod_path, meta)

    bases = {bid: SharedInt8Basis(shape=tuple(sh)) for bid, sh in payload["bases_meta"].items()}
    for mod_path, meta in payload["packed_meta"].items():
        sb = bases[meta["basis_id"]] if meta["basis_id"] is not None else None
        packed = RealPacked2BitLinear(
            d_out=meta["d_out"],
            d_in=meta["d_in"],
            group_size=meta["group_size"],
            has_bias=meta["has_bias"],
            shared_basis=sb,
            rank=meta["rank"],
        )
        _set_submodule(model, mod_path, packed)

    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()


save_packed_2bit = save_dreamsplit_2bit
load_packed_2bit = load_dreamsplit_2bit
