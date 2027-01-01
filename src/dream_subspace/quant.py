"""DreamQuant-BOS (Zero-Data GPTQ) & DreamAWQ-BOS (Zero-Data AWQ).

Uses unconditional <BOS> activations for Hessian-based OBS (GPTQ) and
activation-aware scaling (AWQ) without external calibration text.

Reference code and notices are listed in THIRD_PARTY_NOTICES.md. The GPTQ
update has been modified here for standalone matrix quantization, damped
Cholesky retries, and group scaling. The AWQ search here uses a Hessian-based
matrix objective and a different grid.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from dream_subspace.bos import discover_co_input_groups, get_decoder_layers, projection_shape, projection_weight, sample_bos_dreams


def fit_group_qparams_mse(W_blk: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Grid-search MSE-optimal asymmetric quantization scale and zero-point per output row."""
    maxq = (1 << bits) - 1
    orig_min = W_blk.amin(dim=1, keepdim=True)
    orig_max = W_blk.amax(dim=1, keepdim=True)
    mid = 0.5 * (orig_max + orig_min)
    half0 = 0.5 * (orig_max - orig_min)
    best_err = torch.full((W_blk.shape[0], 1), 1e18, device=W_blk.device, dtype=W_blk.dtype)
    best_s = torch.ones_like(best_err)
    best_z = torch.zeros_like(best_err)
    shrinks = (1.0, 0.90, 0.80, 0.72, 0.64, 0.56) if bits <= 2 else (1.0, 0.95, 0.90, 0.85, 0.80)
    for sh in shrinks:
        wmin = mid - half0 * sh
        wmax = mid + half0 * sh
        scale = ((wmax - wmin) / maxq).clamp(min=1e-8)
        zp = torch.round(-wmin / scale).clamp(0, maxq)
        cand = (torch.round(W_blk / scale + zp).clamp(0, maxq) - zp) * scale
        err = ((W_blk - cand) ** 2).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, scale, best_s)
        best_z = torch.where(better, zp, best_z)
    return best_s, best_z


def quant_dequant_group(
    w: torch.Tensor, bits: int, group_size: int = 128, mse_clip: bool = False
) -> torch.Tensor:
    """Group-wise asymmetric RTN / MSE-RTN quantization."""
    d_out, d_in = w.shape
    pad = (group_size - (d_in % group_size)) % group_size
    w_pad = F.pad(w.float(), (0, pad)) if pad > 0 else w.float()
    out = torch.empty_like(w_pad)
    maxq = (1 << bits) - 1
    for i1 in range(0, w_pad.shape[1], group_size):
        blk = w_pad[:, i1 : i1 + group_size]
        if mse_clip:
            s, z = fit_group_qparams_mse(blk, bits)
        else:
            wmin = blk.amin(dim=1, keepdim=True)
            wmax = blk.amax(dim=1, keepdim=True)
            s = ((wmax - wmin) / maxq).clamp(min=1e-8)
            z = torch.round(-wmin / s).clamp(0, maxq)
        out[:, i1 : i1 + group_size] = (torch.round(blk / s + z).clamp(0, maxq) - z) * s
    return out[:, :d_in]


@torch.no_grad()
def prepare_hinv(H_in: torch.Tensor, bits: int, actorder: bool = True):
    """Precompute Cholesky inverse factor Hinv and optional actorder permutation for OBS/GPTQ."""
    H = H_in.clone().float()
    d_in = H.shape[0]
    percdamp = 0.10 if bits <= 2 else 0.01
    diag = torch.arange(d_in, device=H.device)
    dead = H[diag, diag] <= 0
    if dead.any():
        H[dead, dead] = 1.0
    perm = invperm = None
    if actorder:
        perm = torch.argsort(H[diag, diag], descending=True)
        H = H[perm][:, perm]
        invperm = torch.argsort(perm)
    orig_diag = H[diag, diag].clone()
    damp = percdamp * torch.mean(orig_diag).clamp(min=1e-6)
    Hinv = None
    for mult in (1.0, 2.0, 5.0, 20.0, 100.0):
        try:
            H[diag, diag] = orig_diag + mult * damp
            L = torch.linalg.cholesky(H)
            H_inv_raw = torch.cholesky_inverse(L)
            del L
            Hinv = torch.linalg.cholesky(H_inv_raw, upper=True)
            del H_inv_raw
            break
        except RuntimeError:
            continue
    return Hinv, dead, perm, invperm


@torch.no_grad()
def gptq_apply_hinv(
    W_in: torch.Tensor, Hinv, dead, perm, invperm, bits: int, group_size: int = 128
) -> torch.Tensor:
    """Run stabilized blockwise Cholesky OBS using precomputed Hinv."""
    if Hinv is None:
        return quant_dequant_group(W_in.float(), bits, group_size, mse_clip=True)
    W = W_in.clone().float()
    if dead.any():
        W[:, dead] = 0.0
    if perm is not None:
        W = W[:, perm]
    d_out, d_in = W.shape
    maxq = (1 << bits) - 1
    Q = torch.zeros_like(W)
    for i1 in range(0, d_in, group_size):
        i2 = min(i1 + group_size, d_in)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        scale, zp = fit_group_qparams_mse(W1, bits)
        s, z = scale[:, 0], zp[:, 0]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i].clamp(min=1e-6)
            q = (torch.round(w / s + z).clamp(0, maxq) - z) * s
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        if i2 < d_in:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q[:, invperm] if invperm is not None else Q


@torch.no_grad()
def gptq_quantize_matrix(
    W_in: torch.Tensor, H_in: torch.Tensor, bits: int = 3, group_size: int = 128, actorder: bool = True
) -> torch.Tensor:
    """Stabilized Cholesky OBS / GPTQ quantization of a single weight matrix W given Hessian H."""
    Hinv, dead, perm, invperm = prepare_hinv(H_in, bits=bits, actorder=actorder)
    return gptq_apply_hinv(W_in, Hinv, dead, perm, invperm, bits=bits, group_size=group_size)


@torch.no_grad()
def awq_quantize_matrix(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    s_in: torch.Tensor,
    bits: int = 3,
    group_size: int = 128,
) -> torch.Tensor:
    """Activation-aware weight quantization (AWQ) using 11-point grid search over scaling exponent alpha."""
    W = W_in.float()
    H = H_in.float()
    s = s_in.float().clamp(min=1e-4)
    best_err, best_Q = float("inf"), None
    for i in range(11):
        alpha = i / 10.0
        scales = s.pow(alpha)
        scales = (scales / torch.sqrt(scales.max() * scales.min()).clamp(min=1e-6)).clamp(min=1e-4)
        Q_cand = quant_dequant_group(W * scales.unsqueeze(0), bits, group_size, mse_clip=False) / scales.unsqueeze(0)
        dW = W - Q_cand
        err = ((dW @ H) * dW).sum().item()
        del dW
        if err < best_err:
            best_err, best_Q = err, Q_cand
        else:
            del Q_cand
    return best_Q


@torch.no_grad()
def quantize_model_dream(
    model: nn.Module,
    tokenizer,
    bits: int = 3,
    group_size: int = 128,
    method: str = "dreamawq",
    n_dreams: int = 64,
    seq_len: int = 128,
    batch_size: int = 8,
    min_dim: int = 64,
    seed: int | None = 42,
    layer_path: str | None = None,
) -> nn.Module:
    """In-place zero-data layer-by-layer quantization via DreamQuant-BOS (`gptq`) or DreamAWQ-BOS (`dreamawq`)."""
    if method not in ("dreamquant", "dreamawq"):
        raise ValueError(f"method must be 'dreamquant' or 'dreamawq', got {method!r}")

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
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

    quantized_count = 0
    skipped_unrouted = 0
    has_3d_experts = False

    for layer in layers:
        if any(p.ndim == 3 for p in layer.parameters()):
            has_3d_experts = True
        targets = [(n, m) for n, m in layer.named_modules() if (sh := projection_shape(m)) is not None and min(sh) >= min_dim and not ("router" in n.lower() or n.lower().endswith(".gate") or n.lower() == "gate")]
        if not targets:
            continue
        name_to_mod = dict(targets)
        h0, a0, kw0 = captured[0]
        g_rep, g_to_p = discover_co_input_groups(
            layer, targets, lambda: layer(h0.to(device), *to_dev(a0, device), **to_dev(kw0, device))
        )
        seen_names = {pn for pnames in g_to_p.values() for pn in pnames}
        skipped_unrouted += len(targets) - len(seen_names)

        H_acc, abs_acc, cnts = {}, {}, {}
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
                    if method == "dreamawq":
                        a = x.abs().sum(dim=0)
                        abs_acc[g] = a if g not in abs_acc else abs_acc[g] + a
                return hook
            hs.append(name_to_mod[rn].register_forward_hook(make_h(gid)))
        for hc, ac, kwc in captured:
            layer(hc.to(device), *to_dev(ac, device), **to_dev(kwc, device))
        for h in hs:
            h.remove()

        for gid, pnames in g_to_p.items():
            if gid not in H_acc:
                skipped_unrouted += len(pnames)
                continue
            H = H_acc.pop(gid)
            c = max(cnts[gid], 1)
            H_sc = H * (2.0 / c)
            if method == "dreamquant":
                Hinv, dead, perm, invperm = prepare_hinv(H_sc, bits=bits, actorder=True)
                for pn in pnames:
                    mod = name_to_mod[pn]
                    Q = gptq_apply_hinv(projection_weight(mod).detach(), Hinv, dead, perm, invperm, bits=bits, group_size=group_size)
                    projection_weight(mod).copy_(Q.to(mod.weight.dtype))
                    quantized_count += 1
            else:
                s_vec = abs_acc.pop(gid) / c
                for pn in pnames:
                    mod = name_to_mod[pn]
                    Q = awq_quantize_matrix(projection_weight(mod).detach(), H, s_vec, bits=bits, group_size=group_size)
                    projection_weight(mod).copy_(Q.to(mod.weight.dtype))
                    quantized_count += 1

        new_cap = []
        for hc, ac, kwc in captured:
            out = layer(hc.to(device), *to_dev(ac, device), **to_dev(kwc, device))
            h_next = out[0] if isinstance(out, tuple) else out
            new_cap.append((h_next.detach().cpu(), ac, kwc))
        captured = new_cap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if quantized_count == 0:
        raise RuntimeError(
            f"quantize_model_dream quantized 0 layers on {type(model).__name__} (min_dim={min_dim}). "
            "Supported projections are standard nn.Linear and Hugging Face Conv1D."
        )
    if skipped_unrouted > 0 or has_3d_experts:
        warnings.warn(
            f"quantize_model_dream skipped {skipped_unrouted} unrouted projection(s) "
            f"(3D MoE expert tensors present={has_3d_experts}).",
            UserWarning,
            stacklevel=2,
        )

    return model
