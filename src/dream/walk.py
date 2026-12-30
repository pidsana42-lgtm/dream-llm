"""DreamWalk: Zero-Collapse Nullspace Weight-Space Exploration for Pass@k & RL Rollouts.

Perturbs selected MLP/linear weight matrices strictly inside the <BOS> nullspace:
    W_walk = W + sigma * (E - (E U) U^T)
yielding diverse reasoning trajectories even under pure greedy decoding (T=0) without
destroying language fluency or causing policy collapse.
"""
from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def apply_dreamwalk_noise(
    weight: torch.Tensor,
    U: torch.Tensor,
    sigma: float = 0.35,
    saliency_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Compute a nullspace weight perturbation dW = sigma * (E (I - U U^T)) scaled by row RMS.

    Args:
        weight: Target weight matrix W of shape (d_out, d_in).
        U: Orthonormal <BOS> core basis of shape (d_in, r).
        sigma: Relative perturbation scale (fraction of per-row weight RMS).
        saliency_mask: Optional binary/float mask (e.g. DreamWalk-Wanda low-saliency gate).
        generator: Optional torch.Generator for reproducible exploration trajectories.
    """
    w_f = weight.float()
    U_f = U.to(device=weight.device, dtype=torch.float32)
    noise = torch.randn(w_f.shape, device=weight.device, dtype=torch.float32, generator=generator)
    if saliency_mask is not None:
        noise = noise * saliency_mask.to(device=weight.device, dtype=torch.float32)
    # Project noise strictly into the orthogonal complement of span(U)
    noise_null = noise - (noise @ U_f) @ U_f.T
    # Match per-row RMS so sigma is scale-invariant across layers
    w_rms = w_f.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    n_rms = noise_null.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    delta = (sigma * w_rms / n_rms) * noise_null
    return delta.to(dtype=weight.dtype)


class DreamWalkContext:
    """Context manager that temporarily perturbs model weights in the <BOS> nullspace and restores cleanly."""

    def __init__(
        self,
        modules: dict[str, nn.Linear],
        bases: dict[str, torch.Tensor],
        sigma: float = 0.35,
        seed: int | None = None,
    ):
        self.modules = modules
        self.bases = bases
        self.sigma = sigma
        self.seed = seed
        self._deltas: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def __enter__(self):
        gen = None
        if self.seed is not None:
            dev = next(iter(self.modules.values())).weight.device
            gen = torch.Generator(device=dev).manual_seed(self.seed)
        for name, mod in self.modules.items():
            if name not in self.bases:
                continue
            delta = apply_dreamwalk_noise(mod.weight.data, self.bases[name], sigma=self.sigma, generator=gen)
            mod.weight.data.add_(delta)
            self._deltas[name] = delta
        return self

    @torch.no_grad()
    def __exit__(self, exc_type, exc_val, exc_tb):
        for name, delta in self._deltas.items():
            self.modules[name].weight.data.sub_(delta)
        self._deltas.clear()
        return False
