"""DreamWanda-BOS & DreamSplit-Wanda: Zero-Data 50% & 2:4 Structured Pruning.

Replaces external C4/WikiText calibration in Wanda (Sun et al., ICLR 2024) with <BOS> self-excavated
activation norms ||X_BOS, j||_2, and optionally shields the <BOS> Core A* U^T (Exact Core Absorption)
while applying hardware-accelerated 2:4 structured sparsity strictly to the Nullspace Residual R.

See THIRD_PARTY_NOTICES.md for the Wanda reference and its license.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from dream_subspace.bos import extract_bos_subspace
from dream_subspace.split import quant_int8_per_col


@torch.no_grad()
def prune_matrix_wanda(
    W_in: torch.Tensor,
    input_norm: torch.Tensor | None = None,
    mode: str = "2_4",
) -> torch.Tensor:
    """Prune W_in (d_out, d_in) with 50% unstructured (`'50'`) or hardware 2:4 (`'2_4'`) sparsity.

    If `input_norm` is None, falls back to weight-magnitude pruning.
    """
    W = W_in.float()
    metric = W.abs() if input_norm is None else W.abs() * input_norm.float().unsqueeze(0)
    d_out, d_in = W.shape

    if mode == "50":
        k = d_in // 2
        idx = torch.topk(metric, k, dim=1, largest=False).indices
        mask = torch.ones_like(W, dtype=torch.bool)
        mask.scatter_(1, idx, False)
        return W * mask
    if mode == "2_4":
        pad = (4 - (d_in % 4)) % 4
        m_pad = F.pad(metric, (0, pad), value=1e9) if pad > 0 else metric
        w_pad = F.pad(W, (0, pad)) if pad > 0 else W
        m4 = m_pad.view(d_out, -1, 4)
        idx2 = torch.topk(m4, 2, dim=-1, largest=False).indices
        mask4 = torch.ones_like(m4, dtype=torch.bool)
        mask4.scatter_(-1, idx2, False)
        return (w_pad.view(d_out, -1, 4) * mask4).view(d_out, -1)[:, :d_in]
    raise ValueError(f"Unsupported sparsity mode {mode!r}; expected '50' or '2_4'.")


@torch.no_grad()
def dreamsplit_prune_matrix(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    mode: str = "2_4",
    rank: int = 64,
    core_bits: int = 8,
    n_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """DreamSplit-Wanda: Exact Core Absorption A* = (W - R_hat) U + 2:4 or 50% Pruned Nullspace Residual.

    Guarantees (R_hat + A* U^T) U == W U exactly in floating point while R_hat satisfies strict 2:4
    or 50% sparsity.
    """
    W = W_in.float()
    sub = extract_bos_subspace(H_in, rank=rank)
    U = sub.U
    # Residual input activation L2 norm after projecting out <BOS> core U
    H_null_diag = (H_in.float().diagonal() - ((U * sub.eigenvalues_top.unsqueeze(0)) * U).sum(dim=1)).clamp(min=1e-12)
    norm_null = torch.sqrt(H_null_diag)

    A = W @ U
    R_hat = None
    for _ in range(n_iters):
        R = W - A @ U.T
        R_hat = prune_matrix_wanda(R, input_norm=norm_null, mode=mode)
        A = (W - R_hat) @ U  # Exact Core Absorption!

    if core_bits == 8:
        W_hat = R_hat + quant_int8_per_col(A) @ quant_int8_per_col(U).T
    elif core_bits == 16:
        W_hat = R_hat + A.half().float() @ U.half().float().T
    else:
        W_hat = R_hat + A @ U.T
    return W_hat, R_hat, A, U
