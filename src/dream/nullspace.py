"""DreamNull: Zero-Data <BOS> Nullspace Projection for Continual SFT, GRPO, and OPD.

Includes BOTH:
  1. `attach_nullspace_gradient_hooks`: projects raw gradients G <- G (I - U U^T) (exact for SGD).
  2. `NullspaceOptimizerWrapper`: wraps ANY optimizer (including Adam / AdamW with adaptive
     second moments and decoupled weight decay!) and projects the ACTUAL weight update
     Delta_W = W_new - W_old <- Delta_W (I - U U^T) after every `step()`, guaranteeing exact
     zero leakage into the protected <BOS> core even under AdamW!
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
        """Project gradient or weight delta M (d_out, d_in) -> M - (M U) U^T into the <BOS> nullspace."""
        U = self.U.to(device=grad.device, dtype=torch.float32)
        m_f = grad.float()
        return (m_f - (m_f @ U) @ U.T).to(dtype=grad.dtype)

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
    """Attach PyTorch backward gradient hooks enforcing G <- G (I - U U^T).

    Note: For adaptive optimizers (Adam / AdamW with weight decay), prefer `NullspaceOptimizerWrapper`,
    which additionally projects the post-step weight update so adaptive scaling & weight decay cannot
    leak into span(U).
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


class NullspaceOptimizerWrapper:
    """AdamW-safe wrapper enforcing exact zero core leakage after every optimizer step.

    Adaptive optimizers (Adam/AdamW) rescale gradients coordinate-wise by 1/sqrt(v_t) and apply
    decoupled weight decay, both of which rotate a nullspace gradient back into span(U). Wrapping
    the optimizer with `NullspaceOptimizerWrapper` projects:
        1. Raw gradients (optional, keeps Adam momentum clean), AND
        2. The exact post-step parameter update Delta_W = W_after - W_before <- Delta_W (I - U U^T).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        modules: dict[str, nn.Linear],
        bases: dict[str, torch.Tensor],
        project_grads: bool = True,
    ):
        self.optimizer = optimizer
        self.projectors: list[tuple[nn.Parameter, NullspaceProjector]] = [
            (mod.weight, NullspaceProjector(bases[name]))
            for name, mod in modules.items()
            if name in bases
        ]
        self.project_grads = project_grads

    def zero_grad(self, set_to_none: bool = True):
        return self.optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        snapshots = []
        for param, proj in self.projectors:
            if not param.requires_grad:
                continue
            if self.project_grads and param.grad is not None:
                param.grad.copy_(proj.project_grad(param.grad))
            snapshots.append((param, proj, param.data.detach().clone()))

        loss = self.optimizer.step(closure) if closure is not None else self.optimizer.step()

        # Project the exact post-step update Delta_W = W_new - W_old strictly into the nullspace!
        for param, proj, w_old in snapshots:
            delta = param.data.float() - w_old.float()
            delta_null = proj.project_grad(delta)
            param.data.copy_((w_old.float() + delta_null).to(dtype=param.dtype))
        return loss

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        return self.optimizer.load_state_dict(state_dict)
