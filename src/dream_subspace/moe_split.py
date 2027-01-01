"""Shared-core MoE: real 2-bit packed expert banks that share ONE <BOS> basis per layer (dream-llm v0.4.0).

    W_hat[e] = R_hat[e] (2-bit)  +  diag(A_scale[e]) A_q[e] (INT8)  @  U_shared^T (FP16, one per bank)

`RealPacked2BitSharedCoreMoE` stores a stack of E expert matrices. A layer needs two of them, bundled in
`SharedCoreMoEExperts`: `gate_up` reads the token itself (one `z = x @ U` for all its experts), `down` reads
the SwiGLU state of every routed (token, expert) pair, all projected on one layer-wide basis.

The basis and the nullspace Hessian come from ALL tokens that enter the layer, so an expert that receives
no token during the <BOS> excavation is quantized as safely as the others.

Hugging Face has changed its MoE blocks several times. `find_moe_experts` maps them to one interface,
`experts(hidden_states, top_k_index, top_k_weights)`:

- 3D `*Experts` modules (`gate_up_proj`, `down_proj`): Mixtral, Qwen2/3-MoE, OLMoE from transformers 5.0 and
  Granite-MoE from 5.14. They already have this interface, so only the experts module is replaced.
- `GraniteMoeParallelExperts` blocks (`input_linear`, `output_linear`): Granite-MoE before that.
- `nn.ModuleList` experts (`gate_proj/up_proj/down_proj` or `w1/w3/w2`): transformers 4.x.

The last two regroup tokens with host syncs and evaluate experts one by one, so the whole block is replaced
by `SharedCoreMoEBlock`. A replacement is only accepted if it reproduces the output of the original block.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from dream_subspace.bos import extract_bos_subspace
from dream_subspace.split import _gptq_2bit_packable, _set_submodule
from dream_subspace.triton_kernel import ROW_ALIGN, _dequantize_coalesced, triton_moe_2bit_shared_core_forward

_MAX_CHUNK_ELEMENTS = 1 << 26  # weights quantized at once (256 MB per FP32 copy)


class RealPacked2BitSharedCoreMoE(nn.Module):
    """E expert matrices `(d_out, d_in)` in 2-bit + INT8 core, sharing one basis `U_shared`.

    The buffers are always in the coalesced kernel layout (see `dream_subspace.triton_kernel`), on every device and in
    checkpoints. D is d_out rounded up to a multiple of `ROW_ALIGN`:

        U_shared (d_in, rank) fp16    W_q (E, n_words, D) int32     scales, zeros (E, n_groups, D) fp16
        A_q (E, rank, D) int8         A_scale (E, d_out) fp16
    """

    def __init__(
        self, num_experts: int, d_out: int, d_in: int, rank: int, group_size: int = 64, use_triton: bool = True
    ):
        super().__init__()
        if group_size % 16:
            raise ValueError(f"group_size must be a multiple of 16 for packed MoE experts, got {group_size}.")
        self.num_experts, self.d_out, self.d_in = int(num_experts), int(d_out), int(d_in)
        self.rank, self.group_size, self.use_triton = int(rank), int(group_size), bool(use_triton)
        n_groups = -(-self.d_in // self.group_size)
        rows = -(-self.d_out // ROW_ALIGN) * ROW_ALIGN
        E = self.num_experts
        self.register_buffer("U_shared", torch.zeros((self.d_in, self.rank), dtype=torch.float16))
        self.register_buffer("W_q", torch.zeros((E, n_groups * self.group_size // 16, rows), dtype=torch.int32))
        self.register_buffer("scales", torch.zeros((E, n_groups, rows), dtype=torch.float16))
        self.register_buffer("zeros", torch.zeros((E, n_groups, rows), dtype=torch.float16))
        self.register_buffer("A_q", torch.zeros((E, self.rank, rows), dtype=torch.int8))
        self.register_buffer("A_scale", torch.zeros((E, self.d_out), dtype=torch.float16))

    def extra_repr(self) -> str:
        return f"num_experts={self.num_experts}, d_out={self.d_out}, d_in={self.d_in}, rank={self.rank}"

    @property
    def config(self) -> list[int]:
        """Positional constructor arguments, stored in checkpoints."""
        return [self.num_experts, self.d_out, self.d_in, self.rank, self.group_size]

    @torch.no_grad()
    def set_experts(
        self, start: int, codes: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, A: torch.Tensor
    ) -> None:
        """Pack experts `start .. start + n` from row-major `(n, d_out, ...)` codes, qparams and FP core factors."""
        stop = start + codes.shape[0]
        pad_n = self.scales.shape[2] - self.d_out
        pad_k = self.scales.shape[1] * self.group_size - self.d_in
        lanes = F.pad(codes, (0, pad_k, 0, pad_n)).transpose(1, 2).unflatten(1, (-1, 16))
        words = torch.zeros_like(self.W_q[start:stop])
        for lane in range(16):
            words |= lanes[:, :, lane].to(torch.int32) << (2 * lane)
        self.W_q[start:stop] = words
        self.scales[start:stop] = F.pad(scales, (0, 0, 0, pad_n)).transpose(1, 2).half()
        self.zeros[start:stop] = F.pad(zeros, (0, 0, 0, pad_n)).transpose(1, 2).half()
        # Round against the stored FP16 scale, so that its own rounding does not add to the error
        a_scale = (A.abs().amax(dim=2) / 127.0).clamp(min=2.0**-24).half()
        a_q = torch.round(A / a_scale.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        self.A_scale[start:stop] = a_scale
        self.A_q[start:stop] = F.pad(a_q, (0, 0, 0, pad_n)).transpose(1, 2)

    @classmethod
    @torch.no_grad()
    def from_float(
        cls, weight: torch.Tensor, H: torch.Tensor, rank: int = 64, group_size: int = 64, n_iters: int = 2
    ) -> "RealPacked2BitSharedCoreMoE":
        """Quantize `(E, d_out, d_in)` weights with one layer-wide input Hessian H (DreamSplit-MoE)."""
        E, d_out, d_in = weight.shape
        sub = extract_bos_subspace(H, rank=max(1, min(rank, d_in // 4)))
        U = sub.U
        bank = cls(E, d_out, d_in, U.shape[1], group_size).to(weight.device)
        bank.U_shared.copy_(U)
        step = max(1, _MAX_CHUNK_ELEMENTS // (d_out * d_in))
        for e0 in range(0, E, step):
            W = weight[e0 : e0 + step].float().reshape(-1, d_in)
            A = W @ U
            for _ in range(n_iters):
                R_hat, scales, zeros, codes = _gptq_2bit_packable(W - A @ U.T, sub.H_deflated, group_size=group_size)
                A = (W - R_hat) @ U  # exact core absorption
            bank.set_experts(e0, *(t.view(-1, d_out, t.shape[1]) for t in (codes, scales, zeros, A)))
        return bank

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dense `(E, d_out, d_in)` weights including the core (for inspection and tests)."""
        U = self.U_shared.to(dtype)
        dense = []
        for e in range(self.num_experts):
            r = _dequantize_coalesced(self.W_q[e], self.scales[e], self.zeros[e], self.group_size, dtype)
            a = self.A_q[e].T[: self.d_out].to(dtype) * self.A_scale[e].to(dtype).unsqueeze(1)
            dense.append(r[: self.d_in, : self.d_out].T + a @ U.T)
        return torch.stack(dense)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """`z = x @ U_shared`, one cuBLAS call."""
        return F.linear(x, self.U_shared.T.to(x.dtype))

    def route(
        self, x: torch.Tensor, expert_ids: torch.Tensor, topk_weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Evaluate the routed experts of every token; see `triton_moe_2bit_shared_core_forward` for the shapes."""
        return triton_moe_2bit_shared_core_forward(
            x, self.project(x), expert_ids, self.W_q, self.scales, self.zeros, self.A_q, self.A_scale,
            self.group_size, topk_weights, use_triton=self.use_triton,
        )

    def forward(self, inputs: torch.Tensor, expert_size) -> torch.Tensor:
        """Drop-in for `GraniteMoeParallelExperts.forward`: rows grouped by expert, `expert_size[e]` rows each."""
        sizes = torch.as_tensor(expert_size, device=inputs.device)
        ids = torch.arange(self.num_experts, device=inputs.device)
        ids = ids.repeat_interleave(sizes, output_size=inputs.shape[0])
        return self.route(inputs, ids.unsqueeze(1)).squeeze(1)


class SharedCoreMoEExperts(nn.Module):
    """All SwiGLU experts of one layer: `down(act(gate(x)) * up(x))`, with gate and up packed as one bank.

    Drop-in for the `*Experts` modules of transformers 5.x. At decode this is two basis projections and two
    kernel launches per layer, whatever E and top_k are.
    """

    def __init__(self, gate_up: RealPacked2BitSharedCoreMoE, down: RealPacked2BitSharedCoreMoE, act_fn):
        super().__init__()
        self.gate_up, self.down, self.act_fn = gate_up, down, act_fn
        self.num_experts = gate_up.num_experts

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        gate, up = self.gate_up.route(hidden_states, top_k_index).chunk(2, dim=-1)
        if hidden_states.dtype == torch.float16:
            # Massive-activation layers (e.g., Granite-MoE layer 5) can briefly exceed FP16 max in SwiGLU
            h = (self.act_fn(gate.float()) * up.float()).clamp(-65000.0, 65000.0).to(torch.float16)
        else:
            h = self.act_fn(gate) * up
        out = self.down.route(h, top_k_index, top_k_weights)
        if hidden_states.dtype == torch.float16:
            out = out.clamp(-65000.0, 65000.0)
        return out


class _FloatExperts(nn.Module):
    """Unquantized experts with the same interface; stands in for them during calibration."""

    def __init__(self, gate_up_proj: torch.Tensor, down_proj: torch.Tensor, act_fn):
        super().__init__()
        self.gate_up_proj = nn.Parameter(gate_up_proj, requires_grad=False)
        self.down_proj = nn.Parameter(down_proj, requires_grad=False)
        self.act_fn = act_fn

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e, h, token, slot in _routed_hidden_states(self, hidden_states, top_k_index):
            out.index_add_(0, token, F.linear(h, self.down_proj[e]) * top_k_weights[token, slot, None])
        return out


def _routed_hidden_states(experts: nn.Module, x: torch.Tensor, top_k_index: torch.Tensor):
    """Yield `(expert, SwiGLU state of its tokens, token rows, routing slots)` for every expert that is hit."""
    for e in top_k_index.unique().tolist():
        if e < experts.gate_up_proj.shape[0]:  # larger ids are padding slots
            token, slot = torch.where(top_k_index == e)
            gate, up = F.linear(x[token], experts.gate_up_proj[e]).chunk(2, dim=-1)
            yield e, experts.act_fn(gate) * up, token, slot


class SharedCoreMoEBlock(nn.Module):
    """Sparse MoE block for the pre-5.x layouts, without their per-expert loops and host syncs.

    Keeps the original submodules (router, shared expert) under their names. `returns_router_logits` mirrors
    the return type of the replaced block, which depends on the transformers version.
    """

    def __init__(self, block: nn.Module, experts: nn.Module):
        super().__init__()
        self.is_granite = hasattr(block, "input_linear")
        if self.is_granite:
            self.router = block.router
            self.top_k = int(block.router.top_k)
        else:
            self.gate = block.gate
            self.top_k = int(block.top_k)
            self.norm_topk_prob = bool(getattr(block, "norm_topk_prob", True))  # Mixtral always normalizes
            if hasattr(block, "shared_expert"):
                self.shared_expert = block.shared_expert
                self.shared_expert_gate = block.shared_expert_gate
        self.experts = experts
        self.returns_router_logits = True

    @property
    def router_linear(self) -> nn.Linear:
        return self.router.layer if self.is_granite else self.gate

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same routing as the original block: `(router_logits, top_k_index, top_k_weights)`."""
        logits = self.router_linear(x)
        if self.is_granite:  # softmax over the selected logits only
            logits = logits.float()
            top, index = logits.topk(self.top_k, dim=-1)
            return logits, index, torch.softmax(top, dim=-1).to(x.dtype)
        weights, index = F.softmax(logits, dim=-1, dtype=torch.float).topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, index, weights.to(x.dtype)

    def forward(self, hidden_states: torch.Tensor):
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits, index, weights = self.route(x)
        out = self.experts(x, index, weights)
        if hasattr(self, "shared_expert"):
            out = out + F.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        out = out.reshape(hidden_states.shape)
        return (out, logits) if self.returns_router_logits else out


# --------------------------------------------------------------------------------------------------
# Recognizing Hugging Face blocks
# --------------------------------------------------------------------------------------------------
def _is_3d_experts(m: nn.Module) -> bool:
    """`*Experts` with concatenated `(E, 2 d_ff, d)` gate/up and `(E, d, d_ff)` down weights, and no biases."""
    params = dict(m.named_parameters())
    if set(params) != {"gate_up_proj", "down_proj"} or not hasattr(m, "act_fn"):
        return False
    gate_up, down = params["gate_up_proj"].shape, params["down_proj"].shape
    return len(down) == 3 and tuple(gate_up) == (down[0], 2 * down[2], down[1])


def _is_granite_block(m: nn.Module) -> bool:
    """`input_linear` / `output_linear` ParallelExperts plus a top-k gating module (and nothing else)."""
    shapes = {n: tuple(p.shape) for n, p in m.named_parameters()}
    if set(shapes) != {"input_linear.weight", "output_linear.weight", "router.layer.weight"}:
        return False
    gate_up, down = shapes["input_linear.weight"], shapes["output_linear.weight"]
    return len(down) == 3 and gate_up == (down[0], 2 * down[2], down[1]) and hasattr(m, "activation")


def _swiglu_linears(mlp: nn.Module) -> tuple[nn.Linear, nn.Linear, nn.Linear] | None:
    """The bias-free `(gate, up, down)` projections of one expert MLP."""
    for names in (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")):
        mods = tuple(getattr(mlp, n, None) for n in names)
        if all(isinstance(l, nn.Linear) and l.bias is None for l in mods) and hasattr(mlp, "act_fn"):
            return mods if len(list(mlp.parameters())) == 3 else None
    return None


def _is_module_list_block(m: nn.Module) -> bool:
    """`gate` Linear + ModuleList `experts` (+ gated `shared_expert`), i.e. Mixtral / Qwen2-MoE / Qwen3-MoE / OLMoE."""
    children = {n for n, _ in m.named_children()}
    shared = {"shared_expert", "shared_expert_gate"}
    return (
        children - shared == {"gate", "experts"}
        and children & shared in (set(), shared)
        and isinstance(m.gate, nn.Linear)
        and isinstance(m.experts, nn.ModuleList)
        and hasattr(m, "top_k")
        and all(_swiglu_linears(e) is not None for e in m.experts)
    )


def _float_experts(block: nn.Module) -> _FloatExperts:
    if _is_granite_block(block):
        return _FloatExperts(block.input_linear.weight.data, block.output_linear.weight.data, block.activation)
    linears = [_swiglu_linears(e) for e in block.experts]
    gate_up = torch.stack([torch.cat([g.weight.data, u.weight.data]) for g, u, _ in linears])
    return _FloatExperts(gate_up, torch.stack([d.weight.data for *_, d in linears]), block.experts[0].act_fn)


def _wrap_block(block: nn.Module, experts: nn.Module) -> SharedCoreMoEBlock:
    """Wrap a pre-5.x block and find out what it returns by calling it once."""
    wrapped = SharedCoreMoEBlock(block, experts).train(block.training)
    weight = wrapped.router_linear.weight
    out = block(torch.zeros((1, 1, weight.shape[1]), dtype=weight.dtype, device=weight.device))
    wrapped.returns_router_logits = isinstance(out, tuple)
    return wrapped


def _same_output(original: nn.Module, replacement: nn.Module, *args) -> bool:
    a, b = original(*args), replacement(*args)
    a, b = (t[0] if isinstance(t, tuple) else t for t in (a, b))
    return bool((a.float() - b.float()).norm() <= 2e-2 * a.float().norm())


@torch.no_grad()
def find_moe_experts(layer: nn.Module) -> dict[str, nn.Module]:
    """Return `{path: float experts module}` for the sparse MoE blocks of a decoder layer.

    Pre-5.x blocks are replaced in `layer` by an equivalent `SharedCoreMoEBlock` first. A block whose output
    the float replacement does not reproduce is left alone, with a warning.
    """
    found: dict[str, nn.Module] = {}
    for path, mod in list(layer.named_modules()):
        is_3d = _is_3d_experts(mod)
        if not (path and (is_3d or _is_granite_block(mod) or _is_module_list_block(mod))):
            continue
        weight = next(mod.parameters())
        E, dim = (mod.down_proj.shape[:2]) if is_3d else (None, weight.shape[-1])
        g = torch.Generator().manual_seed(0)
        x = torch.randn((8, dim), generator=g).to(weight)
        if is_3d:
            experts, target = mod, path
            idx = torch.stack([torch.randperm(E, generator=g)[: min(2, E)] for _ in range(8)]).to(weight.device)
            ok = _same_output(
                mod, _FloatExperts(mod.gate_up_proj.data, mod.down_proj.data, mod.act_fn),
                x, idx, torch.full(idx.shape, 0.5).to(weight),
            )
        else:
            experts, target = _float_experts(mod), f"{path}.experts"
            wrapped = _wrap_block(mod, experts)
            ok = _same_output(mod, wrapped, x[None])
            if ok:
                _set_submodule(layer, path, wrapped)
        if ok:
            found[target] = experts
        else:
            warnings.warn(
                f"{type(mod).__name__} at `{path}` looks like a supported MoE block but computes something "
                "else; its experts stay unquantized.",
                UserWarning,
                stacklevel=2,
            )
    return found


# --------------------------------------------------------------------------------------------------
# Compression and checkpoints (called from `dream_subspace.split`)
# --------------------------------------------------------------------------------------------------
class ExpertHessians:
    """Pre-forward hook that accumulates the two layer-wide input Hessians of a float experts module."""

    def __init__(self, experts: nn.Module):
        self.experts = experts
        self.H: dict[str, torch.Tensor] = {}
        self.count = {"gate_up": 0, "down": 0}
        self.handle = experts.register_forward_pre_hook(self, with_kwargs=True)

    def _add(self, key: str, x: torch.Tensor) -> None:
        x = x.float()
        h = x.T @ x
        self.H[key] = self.H[key] + h if key in self.H else h
        self.count[key] += x.shape[0]

    @torch.no_grad()
    def __call__(self, _module, args, kwargs) -> None:
        bound = dict(zip(("hidden_states", "top_k_index"), args), **kwargs)
        x = bound["hidden_states"].detach()
        if x.shape[0] == 0:
            return
        self._add("gate_up", x)
        for _, h, _, _ in _routed_hidden_states(self.experts, x, bound["top_k_index"]):
            self._add("down", h)

    def scaled(self, key: str) -> torch.Tensor:
        return self.H[key] * (2.0 / self.count[key])


def pack_experts(experts: nn.Module, hessians: ExpertHessians, rank: int, group_size: int) -> SharedCoreMoEExperts:
    """Quantize float experts into two shared-core banks."""
    gate_up, down = (
        RealPacked2BitSharedCoreMoE.from_float(w.data, hessians.scaled(key), rank, group_size)
        for key, w in (("gate_up", experts.gate_up_proj), ("down", experts.down_proj))
    )
    return SharedCoreMoEExperts(gate_up, down, experts.act_fn)


def moe_checkpoint_meta(model: nn.Module) -> dict[str, dict[str, list[int]]]:
    return {
        name: {"gate_up": mod.gate_up.config, "down": mod.down.config}
        for name, mod in model.named_modules()
        if isinstance(mod, SharedCoreMoEExperts)
    }


@torch.no_grad()
def install_packed_experts(model: nn.Module, path: str, meta: dict[str, list[int]]) -> None:
    """Put empty packed experts at `path` of a float skeleton (`load_state_dict` fills them)."""

    def packed(act_fn):
        gate_up, down = (RealPacked2BitSharedCoreMoE(*meta[k]) for k in ("gate_up", "down"))
        return SharedCoreMoEExperts(gate_up, down, act_fn)

    block_path = path.rpartition(".")[0]
    block = model.get_submodule(block_path)
    if _is_granite_block(block):
        _set_submodule(model, block_path, _wrap_block(block, packed(block.activation)))
    elif _is_module_list_block(block):
        _set_submodule(model, block_path, _wrap_block(block, packed(block.experts[0].act_fn)))
    elif isinstance(getattr(block, "experts", None), SharedCoreMoEExperts) or _is_3d_experts(model.get_submodule(path)):
        _set_submodule(model, path, packed(model.get_submodule(path).act_fn))
    else:
        raise ValueError(f"The model skeleton has no supported MoE block at `{block_path}`.")
