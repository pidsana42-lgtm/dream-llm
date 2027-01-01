"""Zero-data <BOS> self-excavation: sampling unconditional dreams and extracting core/nullspace bases."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable
import warnings

import torch
import torch.nn as nn


@dataclass
class SubspaceDecomposition:
    """Top-r <BOS> core basis U and ridge-floored deflated Hessian H_null."""
    U: torch.Tensor                # (d_in, r) orthonormal top-r eigenvectors of H_BOS
    eigenvalues_top: torch.Tensor  # (r,) top-r eigenvalues
    tail_floor: float              # lambda_{r+1} floor for numerical stability
    H_deflated: torch.Tensor       # (d_in, d_in) ridge-floored deflated Hessian for nullspace OBS


def get_decoder_layers(model: nn.Module, layer_path: str | None = None) -> nn.ModuleList:
    """Resolve a known decoder stack or a caller-specified dotted ModuleList path.

    Do not select arbitrary ModuleLists: a multimodal model may have a vision
    tower, and an encoder-decoder model may have both encoder and decoder blocks.
    """
    paths = (layer_path,) if layer_path is not None else (
        "model.layers", "model.language_model.layers", "model.language_model.model.layers",
        "language_model.model.layers", "language_model.layers",
        "model.llm.layers", "llm.model.layers", "text_model.layers",
        "transformer.h", "transformer.layers", "transformer.blocks",
        "model.decoder.layers", "decoder.layers", "gpt_neox.layers",
        "backbone.layers", "model.backbone.layers", "layers", "h",
    )
    for path in paths:
        try:
            cur = model.get_submodule(path)
        except (AttributeError, KeyError):
            continue
        if isinstance(cur, nn.ModuleList) and len(cur):
            return cur
    raise ValueError(
        f"Unsupported model architecture {type(model).__name__}: could not locate nonempty decoder ModuleList. "
        "Pass layer_path explicitly for a custom causal decoder."
    )


def projection_shape(module: nn.Module) -> tuple[int, int] | None:
    """Return (out_features, in_features) for ordinary Linear or HF Conv1D."""
    if isinstance(module, nn.Linear):
        return module.out_features, module.in_features
    # Transformers' Conv1D is a GPT-style affine layer, not torch.nn.Conv1d.
    from transformers.pytorch_utils import Conv1D
    if isinstance(module, Conv1D):
        return int(module.weight.shape[1]), int(module.weight.shape[0])
    return None


def projection_weight(module: nn.Module) -> torch.Tensor:
    """A writable (out_features, in_features) view of a supported projection."""
    if projection_shape(module) is None:
        raise TypeError(f"Unsupported projection {type(module).__name__}")
    return module.weight if isinstance(module, nn.Linear) else module.weight.T


def discover_decoder_projections(
    model: nn.Module, *, min_dim: int = 64, layer_path: str | None = None,
    include_conv1d: bool = False, exclude_routers: bool = True,
) -> dict[str, nn.Module]:
    """Discover affine decoder targets using actual module paths, excluding routing gates.

    Conv1D is opt-in to retain the default target set of older releases.
    Core APIs account for its transposed weight layout.
    No vision/encoder/head modules outside the decoder stack are returned.
    """
    if min_dim < 1:
        raise ValueError("min_dim must be positive")
    layers = get_decoder_layers(model, layer_path=layer_path)
    names = {id(m): n for n, m in model.named_modules()}
    result = {}
    for layer in layers:
        for local_name, mod in layer.named_modules():
            if not isinstance(mod, nn.Linear) and not include_conv1d:
                continue
            sh = projection_shape(mod)
            if sh is None or min(sh) < min_dim:
                continue
            low = local_name.lower()
            if exclude_routers and ("router" in low or low.endswith(".gate") or low == "gate"):
                continue
            result[names[id(mod)]] = mod
    return result


def discover_co_input_groups(
    layer: nn.Module,
    targets: list[tuple[str, nn.Linear]],
    sample_forward_fn,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Safely discover linear projections sharing the identical input tensor without allocator aliasing.

    Retains references to all observed input tensors for the duration of the probe forward pass so
    PyTorch's caching allocator cannot recycle a `data_ptr()` between distinct sub-blocks.
    """
    ptr_to_group: dict[int, str] = {}
    proj_to_group: dict[str, str] = {}
    group_rep: dict[str, str] = {}
    _keep_alive: list[torch.Tensor] = []  # prevents data_ptr reuse during probe!

    handles = []
    for pname, mod in targets:
        def make_probe(name: str):
            def hook(_m, inp, _o):
                t = inp[0]
                if t.numel() == 0:
                    return
                _keep_alive.append(t)
                ptr = t.data_ptr()
                if ptr not in ptr_to_group:
                    gid = f"g{len(ptr_to_group)}"
                    ptr_to_group[ptr] = gid
                    group_rep[gid] = name
                proj_to_group[name] = ptr_to_group[ptr]
            return hook
        handles.append(mod.register_forward_hook(make_probe(pname)))

    try:
        sample_forward_fn()
    finally:
        for h in handles:
            h.remove()
        _keep_alive.clear()

    group_to_projs: dict[str, list[str]] = {}
    for pname, _ in targets:
        if pname in proj_to_group:
            group_to_projs.setdefault(proj_to_group[pname], []).append(pname)
    return group_rep, group_to_projs


def resolve_bos_token_id(tokenizer) -> int:
    """Resolve the unconditional start-of-sequence seed token (<BOS> or <|endoftext|> fallback)."""
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        return int(bos)
    for tok_str in ("<|endoftext|>", "<|begin_of_text|>", "<s>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None):
            return int(tid)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos = tokenizer.eos_token_id
        return int(eos[0] if isinstance(eos, (list, tuple)) else eos)
    raise ValueError("Could not resolve a valid <BOS> or fallback seed token ID from tokenizer.")


@torch.no_grad()
def sample_bos_dreams(
    model: nn.Module,
    tokenizer,
    n_seqs: int = 64,
    seq_len: int = 128,
    batch_size: int = 16,
    temperature: float = 1.0,
    top_p: float = 0.95,
    seed: int | None = 42,
) -> list[torch.Tensor]:
    """Generate `n_seqs` unconditional rollouts seeded solely with <BOS> (zero external data).

    Sets a deterministic seed by default (`seed=42`) inside `torch.random.fork_rng(...)` so
    calibration is reproducible without mutating the caller's global PyTorch RNG state.
    """
    device = next(model.parameters()).device
    raw_bos = resolve_bos_token_id(tokenizer)
    if seq_len == 1:
        return [torch.tensor([raw_bos]) for _ in range(n_seqs)]
    was_training = model.training
    model.eval()

    def _run_generation() -> list[torch.Tensor]:
        out_seqs: list[torch.Tensor] = []
        remaining = n_seqs
        while remaining > 0:
            b = min(batch_size, remaining)
            inp = torch.full((b, 1), raw_bos, dtype=torch.long, device=device)
            out = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=seq_len - 1,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=raw_bos,
                eos_token_id=None,
                use_cache=True,
                return_dict_in_generate=False,
            )
            for row in out:
                out_seqs.append(row.detach().cpu())
            remaining -= b
        return out_seqs

    try:
        if seed is not None:
            cuda_devs = [device.index if device.index is not None else 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=cuda_devs):
                torch.manual_seed(seed)
                if cuda_devs:
                    torch.cuda.manual_seed(seed)
                seqs = _run_generation()
        else:
            seqs = _run_generation()
    finally:
        if was_training:
            model.train()
    return seqs


def extract_bos_subspace(
    H: torch.Tensor,
    rank: int = 64,
    min_floor: float = 1e-4,
) -> SubspaceDecomposition:
    """Extract top-r orthonormal <BOS> core basis U and ridge-floored deflated Hessian."""
    if not torch.isfinite(H).all():
        warnings.warn(
            "Non-finite values (NaN/Inf) detected in input Hessian H; replacing with 0 before "
            "eigendecomposition, which may yield a meaningless <BOS> core basis.",
            UserWarning,
            stacklevel=2,
        )
    H_f = torch.nan_to_num(H.float(), nan=0.0, posinf=0.0, neginf=0.0)
    H_sym = 0.5 * (H_f + H_f.T)
    scale = float(H_sym.abs().max().item())
    if scale > 0.0:
        H_norm = H_sym / scale
    else:
        H_norm = H_sym
    try:
        evals_n, evecs = torch.linalg.eigh(H_norm)
    except RuntimeError:
        # cuSOLVER syevd can fail to converge on rank-deficient or near-degenerate
        # FP32 matrices (e.g., Granite MoE SwiGLU Hessians); LAPACK FP64 on CPU is exact.
        evals_n64, evecs64 = torch.linalg.eigh(H_norm.cpu().double())
        evals_n = evals_n64.to(device=H_sym.device, dtype=torch.float32)
        evecs = evecs64.to(device=H_sym.device, dtype=torch.float32)
    evals = evals_n * (scale if scale > 0.0 else 1.0)
    d_in = evecs.shape[1]
    r_use = max(1, min(rank, d_in - 1))
    U = evecs[:, -r_use:].contiguous()
    top_e = evals[-r_use:].clamp(min=0.0)
    tail_floor = float(evals[-r_use - 1].clamp(min=min_floor).item())
    delta_e = (top_e - tail_floor).clamp(min=0.0)
    H_def = H_sym - (U * delta_e.unsqueeze(0)) @ U.T
    H_def = 0.5 * (H_def + H_def.T)
    return SubspaceDecomposition(
        U=U,
        eigenvalues_top=top_e,
        tail_floor=tail_floor,
        H_deflated=H_def,
    )


@torch.no_grad()
def collect_layer_hessians(
    model: nn.Module,
    dream_seqs: Iterable[torch.Tensor],
    target_modules: dict[str, nn.Linear],
    batch_size: int = 8,
    collect_abs_mean: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Accumulate scaled input Hessians H = (2/N) X^T X (and optional AWQ channel magnitudes)."""
    device = next(model.parameters()).device
    seqs = list(dream_seqs)
    seq_l = min(s.numel() for s in seqs)

    H_acc: dict[str, torch.Tensor] = {}
    abs_acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    handles = []

    for name, mod in target_modules.items():
        def make_hook(k: str):
            def hook(_m, inp, _out):
                if inp[0].numel() == 0:
                    return
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                h = x.T @ x
                if k not in H_acc:
                    H_acc[k] = h
                    counts[k] = x.shape[0]
                    if collect_abs_mean:
                        abs_acc[k] = x.abs().sum(dim=0)
                else:
                    H_acc[k] += h
                    counts[k] += x.shape[0]
                    if collect_abs_mean:
                        abs_acc[k] += x.abs().sum(dim=0)
            return hook
        handles.append(mod.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i : i + batch_size]
            inp = torch.stack([s[:seq_l] for s in batch], dim=0).to(device)
            model(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    H_scaled = {k: H_acc[k] * (2.0 / max(counts[k], 1)) for k in H_acc}
    s_mean = {k: abs_acc[k] / max(counts[k], 1) for k in abs_acc}
    return H_scaled, s_mean


@dataclass
class BOSBasis:
    """Basis-only decomposition; deliberately has no dense deflated Hessian."""
    U: torch.Tensor
    eigenvalues_top: torch.Tensor
    tail_floor: float
    n_samples: int
    method: str


@torch.no_grad()
def extract_bos_subspace_dual_gram(
    X: torch.Tensor, rank: int = 64, min_floor: float = 1e-4,
    *, gram_scale: float = 2.0,
) -> BOSBasis:
    """Extract top right singular vectors from uncentered activation rows X (N, d).

    For N < d, diagonalize X X^T / N (not X^T X), lift eigenvectors via X^T v,
    and normalize. Eigenvalues use gram_scale/N (default 2, matching
    collect_layer_hessians; pass 1 for conventional second moments).
    Returns only numerically supported directions, which may be fewer than rank.
    FP64 is preserved. Lower-precision floating-point input is promoted to FP32.
    For N >= d use the smaller primal Gram. Never constructs H_deflated.
    """
    if X.ndim != 2 or min(X.shape) < 1 or rank < 1:
        raise ValueError("Expected nonempty activation matrix (N, d) and positive rank")
    if not all(math.isfinite(v) and v > 0 for v in (gram_scale, min_floor)):
        raise ValueError("gram_scale and min_floor must be finite and positive")
    if not X.is_floating_point():
        raise ValueError("BOS activations must have a floating-point dtype")
    n, d = X.shape
    dtype = torch.float64 if X.dtype == torch.float64 else torch.float32
    x = X.detach().to(dtype=dtype)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("BOS activations must be finite")
    # Scale by max to avoid overflow/underflow before forming the Gram matrix.
    scale = float(x.abs().max().item())
    if not scale:
        raise ValueError("BOS activations have zero numerical rank")
    x = x / scale
    dual = n < d
    G = (x @ x.T if dual else x.T @ x) / n
    try:
        values, vectors = torch.linalg.eigh(G)
    except RuntimeError:
        values, vectors = torch.linalg.eigh(G.cpu().double())
        values, vectors = values.to(x), vectors.to(x)
    # A Gram matrix squares the condition number: discard unsupported directions.
    tol = torch.finfo(values.dtype).eps * max(G.shape) * values[-1].clamp_min(0)
    positive = int((values > tol).sum().item())
    r = min(rank, positive)
    if not r:
        raise ValueError("BOS activations have zero numerical rank")
    top = values[-r:]
    V = vectors[:, -r:]
    if dual:
        U = (x.T @ V) / (n * top).sqrt()
    else:
        U = V
    # Correct roundoff from lifting, retaining ascending eigenvalue ordering.
    U = torch.linalg.qr(U, mode="reduced").Q.contiguous()
    tail = float(values[-r-1].clamp_min(0)) * scale * scale * gram_scale if r < len(values) else 0.0
    eigenvalues = (top.double() * scale * scale * gram_scale).to(dtype)
    if not bool((torch.isfinite(eigenvalues) & (eigenvalues > 0)).all()):
        raise ValueError("BOS eigenvalues are not representable in the output dtype")
    return BOSBasis(U, eigenvalues, max(min_floor, tail), n,
                    "dual_gram" if dual else "primal_gram")


@torch.no_grad()
def collect_layer_bos_bases(
    model: nn.Module,
    dream_seqs: Iterable[torch.Tensor],
    target_modules: dict[str, nn.Linear],
    rank: int = 64,
    batch_size: int = 8,
    max_tokens: int = 512,
    *,
    solve_device: str | torch.device = "cpu",
    attention_masks: Iterable[torch.Tensor] | None = None,
) -> dict[str, BOSBasis]:
    """Collect a bounded prefix of flattened token activations per target and extract bases.

    Samples are capped *per target*, stored on CPU while running forwards, then solved
    one target at a time. For strict host-memory budgets, pass one layer/group at a time.
    This is a deterministic capped-prefix approximation if more tokens are available;
    the original dense Hessian collection remains available for OBS/quantization.
    Model forward memory and solver workspace are additional to the activation buffer.
    Optional 1D binary attention masks exclude padding for token-aligned projections.
    Sequences and masks are truncated to the shortest input length before batching.
    CPU/CUDA RNG state and individual module training flags are restored on exit.
    """
    if rank < 1 or batch_size < 1 or max_tokens < 1:
        raise ValueError("rank, batch_size and max_tokens must be positive")
    seqs = list(dream_seqs)
    if not seqs or any(s.ndim != 1 or not s.numel() for s in seqs):
        raise ValueError("dream_seqs must contain nonempty 1D sequences")
    masks = None if attention_masks is None else list(attention_masks)
    if masks is not None and (
        len(masks) != len(seqs) or any(
            mask.shape != seq.shape or not bool(((mask == 0) | (mask == 1)).all())
            for mask, seq in zip(masks, seqs)
        )
    ):
        raise ValueError("attention_masks must contain one matching 1D binary mask per sequence")
    if not target_modules:
        return {}
    device = next(model.parameters()).device
    seq_l = min(s.numel() for s in seqs)
    buffers = {k: [] for k in target_modules}
    counts = dict.fromkeys(target_modules, 0)
    handles = []
    active_mask = None

    def make_hook(key):
        def hook(_m, args, kwargs, _out):
            remaining = max_tokens - counts[key]
            activation = args[0] if args else kwargs.get("input")
            if remaining <= 0 or activation is None or not activation.numel():
                return
            x = activation.detach().reshape(-1, activation.shape[-1])
            if active_mask is not None:
                if x.shape[0] != active_mask.numel():
                    raise ValueError(f"Masked BOS collection requires token-aligned activations for {key!r}")
                selected = active_mask.reshape(-1).nonzero(as_tuple=True)[0][:remaining]
                x = x.index_select(0, selected.to(x.device))
            x = x[:remaining]
            if x.shape[0]:
                dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
                buffers[key].append(x.to(device="cpu", dtype=dtype, copy=True))
                counts[key] += x.shape[0]
        return hook

    modes = [(module, module.training) for module in model.modules()]
    cuda_devices = [device.index] if device.type == "cuda" else []
    try:
        model.eval()
        for k, module in target_modules.items():
            handles.append(module.register_forward_hook(make_hook(k), with_kwargs=True))
        with torch.random.fork_rng(devices=cuda_devices):
            for i in range(0, len(seqs), batch_size):
                inp = torch.stack([s[:seq_l] for s in seqs[i:i+batch_size]]).to(device)
                kwargs = {}
                if masks is not None:
                    active_mask = torch.stack([m[:seq_l] for m in masks[i:i+batch_size]]).to(device)
                    kwargs["attention_mask"] = active_mask
                model(input_ids=inp, use_cache=False, **kwargs)
                if all(n >= max_tokens for n in counts.values()):
                    break
    finally:
        for h in handles:
            h.remove()
        for module, training in modes:
            module.training = training
    result = {}
    for k in target_modules:
        chunks = buffers.pop(k)
        if not chunks:  # e.g. unrouted expert
            warnings.warn(f"No BOS activations for target {k!r}; skipping", UserWarning, stacklevel=2)
            continue
        x = torch.cat(chunks).to(solve_device)
        del chunks
        result[k] = extract_bos_subspace_dual_gram(x, rank=rank)
        del x
    return result
