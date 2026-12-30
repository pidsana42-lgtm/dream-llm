"""DreamNull: Zero-Data <BOS> Nullspace Gradient Projection for Continual SFT, GRPO, and OPD.

Projects parameter gradients G onto the orthogonal complement of the model's <BOS> core basis U:
    G_null = G (I - U U^T) = G - (G U) U^T
guaranteeing first-order invariance on pretrained/prior capabilities without replay buffers or
reference models (50% lower VRAM for continual RL / GRPO).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NullspaceProjector:
    """Memory-efficient right-nullspace projector P_null = I - U U^T stored via thin factor U (d_in x r)."""

    def __init__(self, U: torch.Tensor):
        if U.ndim != 2:
            raise ValueError(f"Expected 2D orthonormal basis U (d_in, r), got shape {tuple(U.shape)}")
        self.U = U.detach().contiguous()

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    @property
    def dim(self) -> int:
        return int(self.U.shape[0])

    @torch.no_grad()
    def project_grad(self, grad: torch.Tensor) -> torch.Tensor:
        """Project gradient G (d_out, d_in) -> G - (G U) U^T strictly into the <BOS> nullspace."""
        U = self.U.to(device=grad.device, dtype=grad.dtype)
        return grad - (grad @ U) @ U.T

    @torch.no_grad()
    def core_leakage(self, delta_w: torch.Tensor) -> float:
        """Measure relative Frobenius norm of weight update lying inside the protected core span(U)."""
        U = self.U.to(device=delta_w.device, dtype=torch.float32)
        dw = delta_w.float()
        denom = float(dw.norm().item())
        if denom == 0.0:
            return 0.0
        return float((dw @ U).norm().item()) / denom


def attach_nullspace_gradient_hooks(
    modules: dict[str, nn.Linear],
    bases: dict[str, torch.Tensor],
) -> list[torch.utils.hooks.RemovableHandle]:
    """Attach PyTorch backward gradient hooks that enforce G <- G (I - U U^T) on every step.

    Compatible with standard SFT, LoRA (attach to LoRA `lora_A.weight`), GRPO, and OPD.
    """
    handles: list[torch.utils.hooks.RemovableHandle] = []
    for name, mod in modules.items():
        if name not in bases:
            continue
        proj = NullspaceProjector(bases[name])

        def make_hook(p: NullspaceProjector):
            def hook(grad: torch.Tensor) -> torch.Tensor:
                return p.project_grad(grad)
            return hook

        handles.append(mod.weight.register_hook(make_hook(proj)))
    return handles
