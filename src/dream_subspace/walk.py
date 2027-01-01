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

from dream_subspace.bos import projection_weight


def _walk_basis(weight, basis):
    if basis.ndim != 2 or basis.shape[0] != weight.shape[1] or not 0 < basis.shape[1] <= basis.shape[0]:
        raise ValueError("DreamWalk requires a basis with shape (input dimension, rank)")
    basis = basis.to(device=weight.device, dtype=torch.float32)
    if not bool(torch.isfinite(basis).all()):
        raise ValueError("DreamWalk requires a finite basis")
    return basis


def _walk_generator(generators, device, seed):
    if seed is None:
        return None
    if device not in generators:
        generators[device] = torch.Generator(device=device).manual_seed(seed)
    return generators[device]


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
    U_f = _walk_basis(weight, U)
    if sigma == 0 or U_f.shape[1] == w_f.shape[1]:
        return torch.zeros_like(weight)
    noise = torch.randn(w_f.shape, device=weight.device, dtype=torch.float32, generator=generator)
    if saliency_mask is not None:
        noise = noise * saliency_mask.to(device=weight.device, dtype=torch.float32)
    noise_null = noise - (noise @ U_f) @ U_f.T
    w_rms = w_f.pow(2).mean(dim=1, keepdim=True).sqrt()
    n_rms = noise_null.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    delta = (sigma * w_rms / n_rms) * noise_null
    return delta.to(dtype=weight.dtype)


class DreamWalkContext:
    """Temporarily perturb weights and restore their bytes at exit, including failed entry.

    All aliases of an in-place weight see the same perturbation. Parameters and
    buffers outside the targeted weights are outside the restoration scope.
    """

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
        self._backups: list[list[tuple[nn.Parameter, torch.Tensor]]] = []

    @torch.no_grad()
    def __enter__(self):
        backups = []
        self._backups.append(backups)
        generators = {}
        seen = {}
        try:
            for name, mod in self.modules.items():
                if name not in self.bases:
                    continue
                weight = projection_weight(mod)
                basis = _walk_basis(weight, self.bases[name])
                if self.sigma == 0 or basis.shape[1] == weight.shape[1]:
                    continue
                param = mod.weight
                if param in seen:
                    previous, transposed = seen[param]
                    if transposed != (not isinstance(mod, nn.Linear)) or not torch.equal(previous, basis):
                        raise ValueError(f"Conflicting DreamWalk basis or layout for shared weight {name!r}")
                    continue
                seen[param] = (basis, not isinstance(mod, nn.Linear))
                gen = _walk_generator(generators, weight.device, self.seed)
                delta = apply_dreamwalk_noise(weight, basis, sigma=self.sigma, generator=gen)
                dev = "cpu" if self.backup_on_cpu else param.device
                backups.append((param, param.detach().to(device=dev, copy=True)))
                weight.add_(delta)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    @torch.no_grad()
    def __exit__(self, exc_type, exc_val, exc_tb):
        for param, backup in reversed(self._backups.pop()):
            param.copy_(backup)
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
        if rank < 1 or batch_size < 1:
            raise ValueError("DreamWalk rank and batch_size must be positive")
        self._handles: list[list[torch.utils.hooks.RemovableHandle]] = []

    def _factors(self, weight, basis, generator):
        d_out, d_in = weight.shape
        k = min(self.rank, d_in, d_out)
        g = self.batch_size
        options = {"device": weight.device, "dtype": torch.float32, "generator": generator}
        b = torch.randn((g, d_in, k), **options)
        a = torch.randn((g, k, d_out), **options)
        b = b - basis @ (basis.T @ b)
        aat = a @ a.transpose(1, 2)
        btb = b.transpose(1, 2) @ b
        frob_sq = (aat * btb).sum(dim=(1, 2)).clamp(min=1e-12)
        alpha = (self.sigma * weight.float().norm()) / frob_sq.sqrt()
        return b.to(weight.dtype), (a * alpha[:, None, None]).to(weight.dtype)

    def _make_hook(self, b, a):
        walks = self.batch_size

        def hook(_module, args, kwargs, output):
            x = args[0] if args else kwargs["input"]
            if walks == 1:
                delta = (x @ b[0]) @ a[0]
            else:
                batch = x.shape[0] if x.ndim > 1 else 1
                if batch % walks:
                    raise ValueError(
                        f"Input batch size {batch} is incompatible with BatchedDreamWalkContext batch_size={walks}."
                    )
                repeat = batch // walks
                rows = x.flatten(1, -2) if x.ndim > 2 else x.unsqueeze(1)
                b_batch = b if repeat == 1 else b.repeat_interleave(repeat, dim=0)
                a_batch = a if repeat == 1 else a.repeat_interleave(repeat, dim=0)
                delta = (rows @ b_batch @ a_batch).reshape(output.shape)
            return output + delta.to(dtype=output.dtype)

        return hook

    @torch.no_grad()
    def __enter__(self):
        handles = []
        self._handles.append(handles)
        generators = {}
        seen = {}
        registered = set()
        try:
            for name, mod in self.modules.items():
                if name not in self.bases:
                    continue
                weight = projection_weight(mod)
                basis = _walk_basis(weight, self.bases[name])
                if self.sigma == 0 or basis.shape[1] == weight.shape[1]:
                    continue
                transposed = not isinstance(mod, nn.Linear)
                if mod.weight in seen:
                    previous, previous_layout, factors = seen[mod.weight]
                    if previous_layout != transposed or not torch.equal(previous, basis):
                        raise ValueError(f"Conflicting DreamWalk basis or layout for shared weight {name!r}")
                else:
                    gen = _walk_generator(generators, weight.device, self.seed)
                    factors = self._factors(weight, basis, gen)
                    seen[mod.weight] = basis, transposed, factors
                if mod not in registered:
                    handles.append(mod.register_forward_hook(self._make_hook(*factors), with_kwargs=True))
                    registered.add(mod)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for handle in self._handles.pop():
            handle.remove()
        return False
