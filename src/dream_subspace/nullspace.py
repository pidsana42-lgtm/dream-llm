"""DreamNull: Zero-Data <BOS> Nullspace Projection for Continual SFT, GRPO, and OPD.

Includes BOTH:
  1. `attach_nullspace_gradient_hooks`: projects raw gradients G <- G (I - U U^T) (exact for SGD).
  2. `NullspaceOptimizerWrapper`: wraps ANY optimizer (including Adam / AdamW with adaptive
     second moments and decoupled weight decay!) and projects the ACTUAL weight update
     into the protected subspace's complement after each step, up to floating-point error.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn

from dream_subspace.bos import projection_shape


class NullspaceProjector:
    """Memory-efficient right-nullspace projector P_null = I - U U^T stored via thin factor U (d_in x r)."""

    def __init__(self, U: torch.Tensor):
        if U.ndim != 2:
            raise ValueError(f"Expected 2D orthonormal basis U (d_in, r), got shape {tuple(U.shape)}")
        if U.device.type == "meta" or U.layout != torch.strided:
            raise ValueError("Expected a materialized dense basis")
        if not U.is_floating_point() or not 0 < U.shape[1] <= U.shape[0]:
            raise ValueError("Expected a floating-point basis with 0 < rank <= input dimension")
        if not bool(torch.isfinite(U).all()):
            raise ValueError("Expected a finite orthonormal basis")
        u = U.detach().float()
        identity = torch.eye(U.shape[1], dtype=u.dtype, device=u.device)
        tolerance = max(1e-4, 4 * torch.finfo(U.dtype).eps)
        if not torch.allclose(u.T @ u, identity, rtol=tolerance, atol=tolerance):
            raise ValueError("Expected an orthonormal basis")
        self.U = U.detach().contiguous().clone()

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

        shape = projection_shape(mod)
        if shape is None or proj.dim != shape[1]:
            raise ValueError(f"Unsupported projection or basis dimension mismatch for {name!r}")
        transposed = not isinstance(mod, nn.Linear)

        def make_hook(p: NullspaceProjector, transposed: bool):
            def hook(grad: torch.Tensor) -> torch.Tensor:
                return p.project_grad(grad.T).T if transposed else p.project_grad(grad)
            return hook

        handles.append(mod.weight.register_hook(make_hook(proj, transposed)))
    return handles


class NullspaceOptimizerWrapper(torch.optim.Optimizer):
    """Optimizer and LR scheduler wrapper for maintaining the protected core within rounding error.

    Adaptive optimizers (Adam/AdamW) rescale gradients coordinate-wise by 1/sqrt(v_t) and apply
    decoupled weight decay, both of which rotate a nullspace gradient back into span(U). Wrapping
    the optimizer with `NullspaceOptimizerWrapper` projects:
        1. Raw gradients (keeps Adam momentum clean), AND
        2. The cumulative parameter update (W - W_init) <- (W - W_init) (I - U U^T) after every step.

    Subclasses `torch.optim.Optimizer` and shares `param_groups`, `state`, and `defaults` directly
    with the wrapped optimizer, so standard PyTorch LR schedulers (`CosineAnnealingLR`, `StepLR`,
    etc.) work out of the box.

    Anchor modes: sketch (default) stores S_init = W_init U and reprojects W
    directly, using d_out*r FP32 elements rather than d_out*d_in. Full mode
    retains the legacy snapshot path. The ratio d_in/r concerns anchor storage
    only, not gradients, optimizer states, or total VRAM. Corrections are chunked.
    Save this wrapper's state_dict alongside model, scheduler and RNG state.
    Loading resumes with the saved basis and anchor. Legacy optimizer-only
    states require load_state_dict(..., reanchor=True) after model weights load.
    Call reset_anchor() to deliberately anchor to the current weights.

    Precision note:
        Keep trainable parameters in `torch.float32` (using `torch.amp.autocast` for fast FP16/BF16
        forward/backward). Pure `float16` parameters cause Adam/AdamW `eps=1e-8` to underflow to NaN,
        and pure `bfloat16` parameters introduce ~10–25% 7-bit mantissa rounding leakage at small LRs.
    """

    # GradScaler must check for overflow before calling this wrapper. Delegating
    # the fused optimizer's AMP flag would deliver found_inf to the wrong object.
    _step_supports_amp_scaling = False

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        modules: dict[str, nn.Linear],
        bases: dict[str, torch.Tensor],
        project_grads: bool = True,
        allow_fp16_adam: bool = False,
        anchor_mode: str = "sketch",
        chunk_rows: int = 256,
    ):
        # Share Optimizer internals directly with `optimizer` so LRScheduler & hooks work natively
        if anchor_mode not in ("sketch", "full") or chunk_rows < 1:
            raise ValueError("anchor_mode must be sketch or full; chunk_rows must be positive")
        self.anchor_mode = anchor_mode
        self.chunk_rows = chunk_rows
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
        self._transpose_params: set[int] = set()
        self._target_names: list[str] = []
        seen = {}
        optimized = self._parameter_slots()
        storage = {}
        for param in optimized:
            if param.layout == torch.strided:
                storage.setdefault(self._storage_key(param), []).append(param)
        is_adam = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
        warned_bf16 = False
        for name, mod in modules.items():
            if name not in bases:
                continue
            shape = projection_shape(mod)
            if shape is None:
                raise ValueError(f"Unsupported projection or basis dimension mismatch for {name!r}")
            p = mod.weight
            if p.layout != torch.strided or p.device.type == "meta" or not p.is_floating_point():
                raise ValueError(f"Target {name!r} needs a materialized dense floating-point parameter")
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
                    "BF16 weight rounding can increase protected-subspace leakage. Keep trainable "
                    "weights in `torch.float32` and use BF16 autocast for tighter projection accuracy.",
                    UserWarning,
                    stacklevel=2,
                )
                warned_bf16 = True
            proj = NullspaceProjector(bases[name])
            shape = projection_shape(mod)
            if shape is None or proj.dim != shape[1]:
                raise ValueError(f"Unsupported projection or basis dimension mismatch for {name!r}")
            transposed = not isinstance(mod, nn.Linear)
            if p not in optimized:
                if p.requires_grad:
                    raise ValueError(f"Target parameter {name!r} is absent from the optimizer")
                continue
            if len(storage[self._storage_key(p)]) > 1:
                raise ValueError(f"Target {name!r} has aliased optimizer parameter storage")
            if p in seen:
                if transposed != (id(p) in self._transpose_params) or not torch.equal(
                    proj.U, seen[p].U.to(device=proj.U.device)
                ):
                    raise ValueError(f"Shared target {name!r} has conflicting bases or layouts")
                continue
            seen[p] = proj
            if transposed:
                self._transpose_params.add(id(p))
            self._target_names.append(name)
            self.projectors.append((p, proj, self._make_anchor(p, proj)))
        self.project_grads = project_grads

    @staticmethod
    def _storage_key(param):
        return param.device, param.untyped_storage().data_ptr()

    def _parameter_slots(self):
        return {param: (g, i) for g, group in enumerate(self.param_groups)
                for i, param in enumerate(group["params"])}

    def _weight_view(self, param):
        return param.T if id(param) in self._transpose_params else param

    @torch.no_grad()
    def _make_anchor(self, param, proj):
        param = self._weight_view(param)
        if self.anchor_mode == "full":
            return param.detach().float().clone()
        U = proj.U.to(device=param.device, dtype=torch.float32)
        anchor = torch.empty((param.shape[0], proj.rank), device=param.device, dtype=torch.float32)
        for i in range(0, param.shape[0], self.chunk_rows):
            anchor[i:i+self.chunk_rows] = param.detach()[i:i+self.chunk_rows].float() @ U
        return anchor

    def zero_grad(self, set_to_none: bool = True):
        return self.optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _project_grads(self):
        for param, proj, _ in self.projectors:
            if param.requires_grad and param.grad is not None:
                grad = param.grad.T if id(param) in self._transpose_params else param.grad
                grad.copy_(proj.project_grad(grad))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is None:
            if self.project_grads:
                self._project_grads()
            loss = self.optimizer.step()
        else:
            def projected_closure():
                with torch.enable_grad():
                    result = closure()
                if self.project_grads:
                    self._project_grads()
                return result

            loss = self.optimizer.step(projected_closure)

        for param, proj, anchor in self.projectors:
            if not param.requires_grad or param.grad is None:
                continue
            weight = self._weight_view(param)
            U = proj.U.to(device=param.device, dtype=torch.float32)
            for i in range(0, weight.shape[0], self.chunk_rows):
                w = weight[i:i+self.chunk_rows]
                initial = anchor[i:i+self.chunk_rows].to(device=param.device)
                current = w.float()
                if self.anchor_mode == "sketch":
                    error = current @ U - initial
                else:
                    error = (current - initial) @ U
                w.copy_((current - error @ U.T).to(param.dtype))
        return loss

    def state_dict(self):
        slots = self._parameter_slots()
        state = self.optimizer.state_dict()
        return {
            **state,
            "dream_nullspace": {
                "version": 1,
                "optimizer_type": type(self.optimizer).__module__ + "." + type(self.optimizer).__qualname__,
                "anchor_mode": self.anchor_mode,
                "chunk_rows": self.chunk_rows,
                "project_grads": self.project_grads,
                "targets": {
                    name: {
                        "slot": slots[param],
                        "transposed": id(param) in self._transpose_params,
                        "param_dtype": str(param.dtype),
                        "basis": proj.U.clone(),
                        "anchor": anchor.clone(),
                    }
                    for name, (param, proj, anchor) in zip(self._target_names, self.projectors)
                },
            },
        }

    def load_state_dict(self, state_dict, *, reanchor=False):
        inner = dict(state_dict)
        schema = inner.pop("dream_nullspace", None)
        if "dream_nullspace" not in state_dict:
            if not reanchor:
                raise ValueError("Optimizer-only checkpoint requires explicit reanchor=True")
        else:
            restored = self._validate_checkpoint(schema)
        res = self.optimizer.load_state_dict(inner)
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state
        if schema is not None:
            self.projectors = restored
            self.chunk_rows = schema["chunk_rows"]
            self.project_grads = schema["project_grads"]
        if reanchor:
            self.reset_anchor()
        return res

    def _validate_checkpoint(self, schema):
        if not isinstance(schema, dict) or schema.get("version") != 1:
            raise ValueError("Unsupported DreamNull checkpoint version")
        optimizer_type = type(self.optimizer).__module__ + "." + type(self.optimizer).__qualname__
        if schema.get("optimizer_type") != optimizer_type:
            raise ValueError("DreamNull checkpoint optimizer type mismatch")
        if schema.get("anchor_mode") != self.anchor_mode:
            raise ValueError("DreamNull checkpoint anchor_mode mismatch")
        chunk = schema.get("chunk_rows")
        if type(chunk) is not int or chunk < 1 or type(schema.get("project_grads")) is not bool:
            raise ValueError("Invalid DreamNull checkpoint projection settings")
        targets = schema.get("targets")
        if not isinstance(targets, dict) or set(targets) != set(self._target_names):
            raise ValueError("DreamNull checkpoint targets do not match")
        slots = self._parameter_slots()
        restored = []
        for name, (param, proj, anchor) in zip(self._target_names, self.projectors):
            target = targets[name]
            if not isinstance(target, dict) or (
                target.get("slot") != slots[param]
                or target.get("transposed") is not (id(param) in self._transpose_params)
                or target.get("param_dtype") != str(param.dtype)
            ):
                raise ValueError(f"DreamNull checkpoint parameter layout or dtype mismatch for {name!r}")
            basis, saved = target.get("basis"), target.get("anchor")
            if not isinstance(basis, torch.Tensor) or basis.shape != proj.U.shape:
                raise ValueError(f"DreamNull checkpoint basis shape mismatch for {name!r}")
            if (not isinstance(saved, torch.Tensor) or saved.shape != anchor.shape
                or saved.dtype != anchor.dtype or not bool(torch.isfinite(saved).all())):
                raise ValueError(f"Invalid DreamNull checkpoint anchor for {name!r}")
            restored.append((param, NullspaceProjector(basis.to(param.device)),
                             saved.detach().to(param.device, copy=True)))
        return restored

    @torch.no_grad()
    def reset_anchor(self) -> None:
        """Deliberately refresh sketches or full anchors using the current model weights."""
        self.projectors = [
            (p, proj, self._make_anchor(p, proj)) for p, proj, _w0 in self.projectors
        ]

    def add_param_group(self, param_group):
        params = param_group["params"]
        params = [params] if isinstance(params, torch.Tensor) else list(params)
        protected = {self._storage_key(p) for p, _, _ in self.projectors}
        if any(p.layout == torch.strided and self._storage_key(p) in protected for p in params):
            raise ValueError("New optimizer group has aliased protected parameter storage")
        return self.optimizer.add_param_group({**param_group, "params": params})

    def __getattr__(self, name: str):
        if name == "optimizer":
            raise AttributeError(name)
        return getattr(self.optimizer, name)
