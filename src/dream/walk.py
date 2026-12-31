"""DreamWalk: Zero-Collapse Nullspace Weight-Space Exploration for Pass@k & RL Rollouts.

Perturbs selected MLP/linear weight matrices strictly inside the <BOS> nullspace:
    W_walk = W + sigma * (E - (E U) U^T)
Uses exact weight-snapshot backup & restoration so repeated walks in FP16/BF16 suffer zero
floating-point drift.

Caveats:
  - Modifies weights in-place for the duration of the context (not thread-safe for concurrent serving).
  - Recommended starting scale: `sigma=0.05`–`0.15` (higher values up to `0.35`–`0.55` for hard reasoning).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from dream.bos import projection_weight


@torch.no_grad()
def apply_dreamwalk_noise(
    weight: torch.Tensor,
    U: torch.Tensor,
    sigma: float = 0.10,
    saliency_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Compute a nullspace weight perturbation dW = sigma * (E (I - U U^T)) scaled by row RMS."""
    w_f = weight.float()
    U_f = U.to(device=weight.device, dtype=torch.float32)
    noise = torch.randn(w_f.shape, device=weight.device, dtype=torch.float32, generator=generator)
    if saliency_mask is not None:
        noise = noise * saliency_mask.to(device=weight.device, dtype=torch.float32)
    noise_null = noise - (noise @ U_f) @ U_f.T
    w_rms = w_f.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    n_rms = noise_null.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    delta = (sigma * w_rms / n_rms) * noise_null
    return delta.to(dtype=weight.dtype)


class DreamWalkContext:
    """Context manager that temporarily perturbs weights in the <BOS> nullspace and restores bit-identically."""

    def __init__(
        self,
        modules: dict[str, nn.Linear],
        bases: dict[str, torch.Tensor],
        sigma: float = 0.10,
        seed: int | None = None,
        backup_on_cpu: bool = False,
    ):
        self.modules = modules
        self.bases = bases
        self.sigma = sigma
        self.seed = seed
        self.backup_on_cpu = backup_on_cpu
        self._backups: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def __enter__(self):
        gen = None
        if self.seed is not None:
            dev = next(iter(self.modules.values())).weight.device
            gen = torch.Generator(device=dev).manual_seed(self.seed)
        for name, mod in self.modules.items():
            if name not in self.bases:
                continue
            # Backup exact original tensor so FP16/BF16 restoration is bit-for-bit exact (zero drift!)
            bak = mod.weight.data.detach().clone()
            self._backups[name] = bak.cpu() if self.backup_on_cpu else bak
            weight = projection_weight(mod)
            delta = apply_dreamwalk_noise(weight, self.bases[name], sigma=self.sigma, generator=gen)
            weight.add_(delta)
        return self

    @torch.no_grad()
    def __exit__(self, exc_type, exc_val, exc_tb):
        for name, bak in self._backups.items():
            self.modules[name].weight.data.copy_(bak.to(self.modules[name].weight.device))
        self._backups.clear()
        return False


class BatchedDreamWalkContext:
    """Zero-mutation, low-memory batched low-rank forward-hook DreamWalk (Paper #4).

    Instead of mutating weights in-place or allocating full `(d_out, d_in)` noise matrices,
    injects `G` independent rank-`k` nullspace perturbations via forward hooks:
        B_tilde_g = (I - U U^T) B_g
        delta_y_g(x) = alpha_g * (x @ B_tilde_g) @ A_g
    where `alpha_g` matches exact target Frobenius norm `sigma * ||W||_F` via a tiny `k x k` trace.
    Guarantees 0.000000 weight drift and tiny O(G * k * (d_in + d_out)) memory overhead.
    """

    def __init__(
        self,
        modules: dict[str, nn.Linear],
        bases: dict[str, torch.Tensor],
        sigma: float = 0.10,
        rank: int = 16,
        batch_size: int = 1,
        seed: int | None = None,
    ):
        self.modules = modules
        self.bases = bases
        self.sigma = sigma
        self.rank = rank
        self.batch_size = batch_size
        self.seed = seed
        self._handles: list = []

    @torch.no_grad()
    def __enter__(self):
        gen = None
        if self.seed is not None:
            dev = next(iter(self.modules.values())).weight.device
            gen = torch.Generator(device=dev).manual_seed(self.seed)

        for name, mod in self.modules.items():
            if name not in self.bases:
                continue
            W = projection_weight(mod)
            d_out, d_in = W.shape
            dev, dt = W.device, W.dtype
            U_f = self.bases[name].to(device=dev, dtype=torch.float32)
            k = min(self.rank, d_in, d_out)
            G = self.batch_size

            # Low-rank factors: B (G, d_in, k), A (G, k, d_out)
            B = torch.randn((G, d_in, k), device=dev, dtype=torch.float32, generator=gen)
            A = torch.randn((G, k, d_out), device=dev, dtype=torch.float32, generator=gen)

            # Project B strictly into the <BOS> nullspace: B_tilde = (I - U U^T) B
            # U_f^T @ B -> (G, r, k) via einsum
            UtB = torch.einsum("dr,gdk->grk", U_f, B)
            B_tilde = B - torch.einsum("dr,grk->gdk", U_f, UtB)

            # Exact Frobenius norm ||A_g^T B_tilde_g^T||_F = sqrt(tr((A_g A_g^T)(B_tilde_g^T B_tilde_g)))
            AAt = torch.bmm(A, A.transpose(1, 2))             # (G, k, k)
            BtB = torch.bmm(B_tilde.transpose(1, 2), B_tilde)  # (G, k, k)
            frob_sq = (AAt * BtB).sum(dim=(1, 2)).clamp(min=1e-12)
            w_frob = W.float().norm().clamp(min=1e-8)
            alpha = (self.sigma * w_frob) / frob_sq.sqrt()     # (G,)
            A_scaled = (A * alpha.view(G, 1, 1)).to(dtype=dt)
            B_cast = B_tilde.to(dtype=dt)

            def _make_hook(B_mat: torch.Tensor, A_mat: torch.Tensor, n_walks: int):
                def _hook(_mod, inputs, output):
                    x = inputs[0]
                    orig_shape = x.shape
                    if x.dim() == 2:
                        x3 = x.unsqueeze(1)  # (B, 1, d_in)
                    else:
                        x3 = x.reshape(orig_shape[0], -1, orig_shape[-1])
                    bsz = x3.shape[0]
                    if n_walks == 1:
                        dy = torch.matmul(torch.matmul(x3, B_mat[0]), A_mat[0])
                    elif bsz == n_walks:
                        dy = torch.bmm(torch.bmm(x3, B_mat), A_mat)
                    elif bsz % n_walks == 0:
                        rep = bsz // n_walks
                        dy = torch.bmm(
                            torch.bmm(x3, B_mat.repeat_interleave(rep, dim=0)),
                            A_mat.repeat_interleave(rep, dim=0),
                        )
                    else:
                        raise ValueError(
                            f"Input batch size {bsz} is incompatible with BatchedDreamWalkContext batch_size={n_walks}."
                        )
                    dy = dy.reshape(*orig_shape[:-1], A_mat.shape[-1]).to(dtype=output.dtype)
                    return output + dy

                return _hook

            self._handles.append(mod.register_forward_hook(_make_hook(B_cast, A_scaled, G)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False
