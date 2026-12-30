"""DreamSplit & DreamSplit-MoE: Dual-Precision Sub-4-Bit Quantization with Shared INT8 <BOS> Core.

Splits each weight matrix W into:
    W_hat = A* U^T (INT8/FP16 <BOS> Core) + R_hat (2-bit or 3-bit Nullspace Residual)
with Exact Core Absorption A* = (W - R_hat) U (Proposition 1: exact zero error on span(U) in FP
before INT8 rounding) and shared core basis U across co-input projections & all MoE experts.

Includes REAL bit-packed `uint8` 2-bit storage (`RealPacked2BitLinear`, 4 weights per byte).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dream.bos import extract_bos_subspace, sample_bos_dreams
from dream.quant import fit_group_qparams_mse, gptq_apply_hinv, prepare_hinv


def quant_int8_per_col(M: torch.Tensor) -> torch.Tensor:
    """Symmetric per-column INT8 quantization for compact core factors A and U."""
    s = M.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(M / s).clamp(-127, 127) * s


class SharedInt8Basis(nn.Module):
    """Shared INT8 <BOS> core basis U (d_in x r) referenced across co-input projections or MoE experts."""

    def __init__(self, U_fp: torch.Tensor):
        super().__init__()
        s = U_fp.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.round(U_fp / s).clamp(-127, 127).to(torch.int8).contiguous()
        self.register_buffer("U_q", q)
        self.register_buffer("U_s", s.squeeze(0).to(torch.float16).contiguous())

    def project_x(self, x: torch.Tensor) -> torch.Tensor:
        u_fp = self.U_q.to(x.dtype) * self.U_s.to(x.dtype)
        return x @ u_fp


class RealPacked2BitLinear(nn.Module):
    """True bit-packed 2-bit linear layer (4 weights/byte uint8) + shared INT8 <BOS> Core A @ U^T."""

    def __init__(
        self,
        d_out: int,
        d_in: int,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        q_codes: torch.Tensor,
        bias: torch.Tensor | None = None,
        A_fp: torch.Tensor | None = None,
        shared_basis: SharedInt8Basis | None = None,
        group_size: int = 64,
    ):
        super().__init__()
        self.d_out = d_out
        self.d_in = d_in
        self.group_size = group_size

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
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float16).contiguous())
        else:
            self.bias = None

        self.shared_basis = shared_basis
        if A_fp is not None and shared_basis is not None:
            s_a = A_fp.abs().amax(dim=0, keepdim=True).clamp(min=1e-8) / 127.0
            q_a = torch.round(A_fp / s_a).clamp(-127, 127).to(torch.int8).contiguous()
            self.register_buffer("A_q", q_a)
            self.register_buffer("A_s", s_a.squeeze(0).to(torch.float16).contiguous())
        else:
            self.A_q = None
            self.A_s = None

    def unpack_residual(self, dtype: torch.dtype) -> torch.Tensor:
        b0 = (self.qweight & 0x03).to(dtype)
        b1 = ((self.qweight >> 2) & 0x03).to(dtype)
        b2 = ((self.qweight >> 4) & 0x03).to(dtype)
        b3 = ((self.qweight >> 6) & 0x03).to(dtype)
        q = torch.stack([b0, b1, b2, b3], dim=-1).reshape(self.d_out, -1)[:, : self.d_in]
        pad = (self.group_size - (self.d_in % self.group_size)) % self.group_size
        if pad > 0:
            q = F.pad(q, (0, pad))
        qg = q.view(self.d_out, -1, self.group_size)
        return ((qg - self.zeros.to(dtype).unsqueeze(-1)) * self.scales.to(dtype).unsqueeze(-1)).reshape(self.d_out, -1)[:, : self.d_in]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.unpack_residual(x.dtype)
        y = F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)
        if self.A_q is not None and self.shared_basis is not None:
            z = self.shared_basis.project_x(x)
            a_fp = self.A_q.to(x.dtype) * self.A_s.to(x.dtype)
            y = y + F.linear(z, a_fp)
        return y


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
    """Run DreamSplit alternating core-absorption + ridge-floored nullspace OBS on matrix W.

    Returns:
        W_hat: Reconstructed dual-precision weight matrix (R_hat + A_q @ U_q^T)
        R_hat: Quantized nullspace residual
        A: Absorbed core projection A* = (W - R_hat) U
        U: Orthonormal <BOS> core basis
    """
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
def _gptq_2bit_packable(W_in: torch.Tensor, H_in: torch.Tensor, group_size: int = 64):
    W = W_in.clone().float()
    H = H_in.clone().float()
    d_out, d_in = W.shape
    maxq = 3
    diag = torch.arange(d_in, device=W.device)
    dead = H[diag, diag] <= 0
    if dead.any():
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


@torch.no_grad()
def pack_model_dreamsplit_2bit(
    model: nn.Module,
    tokenizer,
    rank: int = 64,
    group_size: int = 64,
    n_dreams: int = 64,
    seq_len: int = 128,
    batch_size: int = 8,
    min_dim: int = 256,
) -> nn.Module:
    """Compress a HuggingFace CausalLM in-place into REAL bit-packed 2-bit + shared INT8 <BOS> Core."""
    device = next(model.parameters()).device
    dream_seqs = sample_bos_dreams(model, tokenizer, n_seqs=n_dreams, seq_len=seq_len, batch_size=min(16, n_dreams))
    layers = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.model.language_model.layers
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
        def forward(self, hidden_states, *args, **kwargs):
            captured.append((hidden_states.detach().cpu(), to_dev(args, "cpu"), to_dev(kwargs, "cpu")))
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

    def set_sub(root: nn.Module, path: str, val: nn.Module):
        parts = path.split(".")
        cur = root
        for p in parts[:-1]:
            cur = getattr(cur, p)
        setattr(cur, parts[-1], val)

    for layer in layers:
        targets = [(n, m) for n, m in layer.named_modules() if isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= min_dim]
        name_to_mod = dict(targets)
        ptr_to_g, proj_to_g, g_rep = {}, {}, {}
        ph = []
        for pn, mod in targets:
            def make_p(name):
                def hook(_m, inp, _o):
                    ptr = inp[0].data_ptr()
                    if ptr not in ptr_to_g:
                        gid = f"g{len(ptr_to_g)}"
                        ptr_to_g[ptr] = gid
                        g_rep[gid] = name
                    proj_to_g[name] = ptr_to_g[ptr]
                return hook
            ph.append(mod.register_forward_hook(make_p(pn)))
        h0, a0, kw0 = captured[0]
        layer(h0.to(device), *to_dev(a0, device), **to_dev(kw0, device))
        for h in ph:
            h.remove()

        H_acc, cnts = {}, {}
        hs = []
        for gid, rn in g_rep.items():
            def make_h(g):
                def hook(_m, inp, _o):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    h = x.T @ x
                    H_acc[g] = h if g not in H_acc else H_acc[g] + h
                    cnts[g] = cnts.get(g, 0) + x.shape[0]
                return hook
            hs.append(name_to_mod[rn].register_forward_hook(make_h(gid)))
        for hc, ac, kwc in captured:
            layer(hc.to(device), *to_dev(ac, device), **to_dev(kwc, device))
        for h in hs:
            h.remove()

        g_to_p: dict[str, list[str]] = {}
        for pn, _ in targets:
            g_to_p.setdefault(proj_to_g[pn], []).append(pn)

        for gid, pnames in g_to_p.items():
            H_sc = H_acc.pop(gid) * (2.0 / max(cnts[gid], 1))
            sub = extract_bos_subspace(H_sc, rank=min(rank, H_sc.shape[0] // 4))
            shared_basis = SharedInt8Basis(sub.U).to(device)
            for pn in pnames:
                mod = name_to_mod[pn]
                W = mod.weight.data.float()
                bias = mod.bias.data if mod.bias is not None else None
                A = W @ sub.U
                for _ in range(2):
                    R = W - A @ sub.U.T
                    R_hat, sc, zp, q_codes = _gptq_2bit_packable(R, sub.H_deflated, group_size=group_size)
                    A = (W - R_hat) @ sub.U
                packed = RealPacked2BitLinear(
                    W.shape[0], W.shape[1], sc, zp, q_codes, bias=bias, A_fp=A, shared_basis=shared_basis, group_size=group_size
                ).to(device)
                set_sub(layer, pn, packed)

        new_cap = []
        for hc, ac, kwc in captured:
            out = layer(hc.to(device), *to_dev(ac, device), **to_dev(kwc, device))
            h_next = out[0] if isinstance(out, tuple) else out
            new_cap.append((h_next.detach().cpu(), ac, kwc))
        captured = new_cap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return model
