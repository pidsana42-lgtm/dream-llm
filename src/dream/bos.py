"""Zero-data <BOS> self-excavation: sampling unconditional dreams and extracting core/nullspace bases."""
from __future__ import annotations

from dataclasses import dataclass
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


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder blocks across Llama/Qwen/Mistral, Multimodal, GPT-2, OPT, and GPT-NeoX."""
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "llm", "layers"),
        ("transformer", "h"),
        ("model", "decoder", "layers"),
        ("gpt_neox", "layers"),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise ValueError(
        f"Unsupported model architecture {type(model).__name__}: could not locate decoder ModuleList."
    )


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
