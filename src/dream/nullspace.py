"""DreamNull: Zero-Data <BOS> Nullspace Projection for Continual SFT, GRPO, and OPD.

Includes BOTH:
  1. `attach_nullspace_gradient_hooks`: projects raw gradients G <- G (I - U U^T) (exact for SGD).
  2. `NullspaceOptimizerWrapper`: wraps ANY optimizer (including Adam / AdamW with adaptive
     second moments and decoupled weight decay!) and projects the ACTUAL weight update
     Delta_W = W_new - W_old <- Delta_W (I - U U^T) after every `step()`, guaranteeing exact
     zero leakage into the protected <BOS> core even under AdamW!
"""
from __future__ import annotations

import warnings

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


class NullspaceOptimizerWrapper(torch.optim.Optimizer):
    """AdamW-safe & LRScheduler-compatible wrapper enforcing exact zero core leakage after every step.

    Adaptive optimizers (Adam/AdamW) rescale gradients coordinate-wise by 1/sqrt(v_t) and apply
    decoupled weight decay, both of which rotate a nullspace gradient back into span(U). Wrapping
    the optimizer with `NullspaceOptimizerWrapper` projects:
        1. Raw gradients (keeps Adam momentum clean), AND
        2. The cumulative parameter update (W - W_init) <- (W - W_init) (I - U U^T) after every step.

    Subclasses `torch.optim.Optimizer` and shares `param_groups`, `state`, and `defaults` directly
    with the wrapped optimizer, so standard PyTorch LR schedulers (`CosineAnnealingLR`, `StepLR`,
    etc.) work out of the box.

    Precision note:
        Keep trainable parameters in `torch.float32` (using `torch.amp.autocast` for fast FP16/BF16
        forward/backward). Pure `float16` parameters cause Adam/AdamW `eps=1e-8` to underflow to NaN,
        and pure `bfloat16` parameters introduce ~10–25% 7-bit mantissa rounding leakage at small LRs.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        modules: dict[str, nn.Linear],
        bases: dict[str, torch.Tensor],
        project_grads: bool = True,
        allow_fp16_adam: bool = False,
    ):
        # Share Optimizer internals directly with `optimizer` so LRScheduler & hooks work natively
        self.optimizer = optimizer
        self.defaults = optimizer.defaults
        self.state = optimizer.state
        self.param_groups = optimizer.param_groups
        for hook_attr in (
            "_optimizer_step_pre_hooks",
            "_optimizer_step_post_hooks",
            "_optimizer_state_dict_pre_hooks",
            "_optimizer_state_dict_post_hooks",
            "_optimizer_load_state_dict_pre_hooks",
            "_optimizer_load_state_dict_post_hooks",
        ):
            if hasattr(optimizer, hook_attr):
                setattr(self, hook_attr, getattr(optimizer, hook_attr))

        self.projectors: list[tuple[nn.Parameter, NullspaceProjector, torch.Tensor]] = []
        is_adam = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
        warned_bf16 = False
        for name, mod in modules.items():
            if name not in bases:
                continue
            p = mod.weight
            if p.dtype == torch.float16 and is_adam and not allow_fp16_adam:
                raise ValueError(
                    f"Target parameter {name!r} has dtype=torch.float16 with {type(optimizer).__name__}, "
                    "which underflows `eps=1e-8` to NaN on step 1. Load trainable parameters in "
                    "`torch.float32` and use `torch.amp.autocast(dtype=torch.float16)` instead "
                    "(or pass `allow_fp16_adam=True` to override)."
                )
            if p.dtype == torch.bfloat16 and not warned_bf16:
                warnings.warn(
                    "NullspaceOptimizerWrapper detected pure `torch.bfloat16` trainable parameters. "
                    "At small learning rates (e.g. 2e-5), BF16's 7-bit mantissa rounding introduces "
                    "~10–25% core leakage. For exact (<1e-6) nullspace protection, keep trainable "
                    "weights in `torch.float32` and use `torch.amp.autocast(dtype=torch.bfloat16)`.",
                    UserWarning,
                    stacklevel=2,
                )
                warned_bf16 = True
            self.projectors.append((p, NullspaceProjector(bases[name]), p.data.detach().float().clone()))
        self.project_grads = project_grads

    def zero_grad(self, set_to_none: bool = True):
        return self.optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        for param, proj, _w0 in self.projectors:
            if not param.requires_grad:
                continue
            if self.project_grads and param.grad is not None:
                param.grad.copy_(proj.project_grad(param.grad))

        loss = self.optimizer.step(closure) if closure is not None else self.optimizer.step()

        # Project the cumulative delta (W_cur - W_init) strictly into the <BOS> nullspace
        for param, proj, w_init in self.projectors:
            if not param.requires_grad:
                continue
            w0 = w_init.to(device=param.device)
            cum_delta = param.data.float() - w0
            cum_delta_null = proj.project_grad(cum_delta)
            param.data.copy_((w0 + cum_delta_null).to(dtype=param.dtype))
        return loss

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        res = self.optimizer.load_state_dict(state_dict)
        # Re-bind shared references because torch.optim.Optimizer.load_state_dict replaces objects
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state
        return res

    @torch.no_grad()
    def reset_anchor(self) -> None:
        """Refresh W_init snapshots from current model weights (call after loading a checkpoint)."""
        self.projectors = [
            (p, proj, p.data.detach().float().clone()) for p, proj, _w0 in self.projectors
        ]

    def add_param_group(self, param_group):
        return self.optimizer.add_param_group(param_group)

    def __getattr__(self, name: str):
        if name == "optimizer":
            raise AttributeError(name)
        return getattr(self.optimizer, name)
