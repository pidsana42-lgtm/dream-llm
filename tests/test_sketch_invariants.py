from contextlib import nullcontext
import copy

import pytest
import torch
from torch import nn
from transformers.pytorch_utils import Conv1D

from dream_subspace import NullspaceOptimizerWrapper, projection_weight


@pytest.mark.parametrize("optimizer,chunk", [("SGD", 1), ("Adam", 3), ("AdamW", 256)])
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_1000_step_sketch_matches_full_and_dense_reference(optimizer, chunk, precision, record_property):
    dtype, leakage_limit, trajectory_limit = {
        "fp32": (torch.float32, 1e-5, 1e-4),
        "fp16": (torch.float16, 1e-3, 1e-2),
        "bf16": (torch.bfloat16, 8e-3, 8e-2),
    }[precision]
    rng = torch.Generator().manual_seed(123)
    basis = torch.linalg.qr(torch.randn(12, 3, generator=rng)).Q
    initial = torch.randn(7, 12, generator=rng).mul(.2).to(dtype)
    # Include transposed Conv1D / noncontiguous Linear storage.
    template = Conv1D(7, 12).to(dtype) if chunk == 3 else nn.Linear(12, 7, bias=False, dtype=dtype)
    template.weight = nn.Parameter(initial.T.contiguous() if chunk == 3 else initial.T.contiguous().T)
    layers = [copy.deepcopy(template) for _ in range(3)]
    opt_type = getattr(torch.optim, optimizer)
    kwargs = {"momentum": .85} if optimizer == "SGD" else {"eps": 1e-3}
    opts = [opt_type(layer.parameters(), lr=.004, weight_decay=.025, **kwargs) for layer in layers]
    checkpoints = {1, 10, 100, 1000}
    for i, mode in enumerate(("sketch", "full")):
        with pytest.warns(UserWarning, match="bfloat16") if dtype == torch.bfloat16 else nullcontext():
            opts[i] = NullspaceOptimizerWrapper(
                opts[i], {"w": layers[i]}, {"w": basis}, anchor_mode=mode, chunk_rows=chunk,
                allow_fp16_adam=True,
            )
        anchor = opts[i].projectors[0][2]
        record_property(f"{mode}_anchor_bytes", anchor.numel() * anchor.element_size())
        assert anchor.numel() * anchor.element_size() == 7 * (3 if mode == "sketch" else 12) * 4
    schedulers = [torch.optim.lr_scheduler.StepLR(opt, 250, gamma=.8) for opt in opts]
    anchor64 = initial.double() @ basis.double()
    p_null = torch.eye(12, dtype=torch.float64) - basis.double() @ basis.double().T
    denom = initial.double().norm()
    weights = [projection_weight(layer) for layer in layers]
    peaks = dict(leak=0., full=0., reference=0.)
    for step in range(1, 1001):
        grads = torch.randn(2, 7, 12, generator=rng) * .1
        for i, (layer, opt, scheduler) in enumerate(zip(layers, opts, schedulers)):
            opt.zero_grad()
            # Accumulate two gradients before clipping and the optimizer update.
            for grad in grads:
                delta = (grad.T if chunk == 3 else grad).to(dtype)
                if layer.weight.grad is None:
                    layer.weight.grad = delta.clone()
                else:
                    layer.weight.grad.add_(delta)
            nn.utils.clip_grad_norm_(layer.parameters(), .8)
            if i == 2:
                g = layer.weight.grad.T if chunk == 3 else layer.weight.grad
                g.copy_((g.double() @ p_null).to(dtype))
            opt.step()
            if i == 2:
                with torch.no_grad():
                    weights[i].copy_((initial.double() + (weights[i].double() - initial) @ p_null).to(dtype))
            scheduler.step()
        sketch, full, reference = (weight.detach().double() for weight in weights)
        errors = {
            "leak": float((sketch @ basis.double() - anchor64).norm() / denom),
            "full": float((sketch - full).norm() / denom),
            "reference": float((sketch - reference).norm() / denom),
        }
        for name, value in errors.items():
            peaks[name] = max(peaks[name], value)
        if step in checkpoints:
            for name, value in errors.items():
                record_property(f"step{step}_{name}", value)
        assert errors["leak"] <= leakage_limit
        assert errors["full"] <= trajectory_limit and errors["reference"] <= trajectory_limit
    for name, value in peaks.items():
        record_property(f"max_{name}", value)


def test_small_10000_step_stress(record_property):
    layer = nn.Linear(5, 3, bias=False)
    basis = torch.eye(5)[:, :2]
    wrapper = NullspaceOptimizerWrapper(torch.optim.SGD(layer.parameters(), lr=.01, momentum=.9),
                                        {"w": layer}, {"w": basis}, chunk_rows=1)
    initial = layer.weight.detach().clone()
    gen = torch.Generator().manual_seed(99)
    for _ in range(10000):
        layer.weight.grad = torch.randn(initial.shape, generator=gen)
        wrapper.step()
    leakage = float(((layer.weight.detach() - initial) @ basis).norm() / initial.norm())
    record_property("leakage", leakage)
    assert leakage <= 1e-5


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_amp_fp32_master_and_overflow(dtype, record_property):
    torch.manual_seed(43)
    layer = nn.Linear(8, 3, bias=False)
    initial = layer.weight.detach().clone()
    basis = torch.linalg.qr(torch.randn(8, 2)).Q
    optimizer = NullspaceOptimizerWrapper(torch.optim.AdamW(layer.parameters(), lr=.003, fused=True),
                                          {"w": layer}, {"w": basis})
    scaler = torch.amp.GradScaler("cpu", init_scale=8)
    for step in range(1000):
        optimizer.zero_grad()
        x = torch.randn(4, 8)
        with torch.autocast("cpu", dtype=dtype):
            y = layer(x)
            assert y.dtype == dtype
            loss = y.float().square().mean()
        scaler.scale(loss).backward()
        if step == 99:
            layer.weight.grad[0, 0] = torch.inf
        before = layer.weight.detach().clone()
        scaler.step(optimizer)
        scaler.update()
        if step == 99:
            assert torch.equal(before, layer.weight)
    leak = float(((layer.weight.detach() - initial) @ basis).norm() / initial.norm())
    record_property("fp32_master_leakage", leak)
    assert leak <= 1e-5


def test_shared_frozen_no_grad_and_closure():
    a, b, frozen, idle = [nn.Linear(4, 3, bias=False) for _ in range(4)]
    b.weight = a.weight
    frozen.requires_grad_(False)
    basis = torch.eye(4)[:, :2]
    base = torch.optim.SGD([{"params": [a.weight, idle.weight]}, {"params": frozen.parameters()}], lr=.1)
    targets = dict(a=a, b=b, frozen=frozen, idle=idle)
    opt = NullspaceOptimizerWrapper(base, targets, dict.fromkeys(targets, basis))
    assert len(opt.projectors) == 3
    with torch.no_grad():
        frozen.weight.add_(1)
        idle.weight.add_(1)
    frozen_initial, idle_initial = frozen.weight.clone(), idle.weight.clone()
    initial = a.weight.clone()

    def closure():
        opt.zero_grad()
        loss = a.weight.sum() + b.weight.sum()
        loss.backward()
        return loss

    loss = opt.step(closure)
    assert loss.requires_grad
    assert torch.count_nonzero(a.weight.grad[:, :2]) == 0
    assert torch.equal(a.weight[:, :2], initial[:, :2])
    assert not torch.equal(a.weight[:, 2:], initial[:, 2:])
    assert torch.equal(frozen.weight, frozen_initial) and torch.equal(idle.weight, idle_initial)


def test_rejects_conflicting_ties_and_storage_alias():
    a, b = nn.Linear(4, 3, bias=False), nn.Linear(4, 3, bias=False)
    b.weight = a.weight
    with pytest.raises(ValueError, match="conflicting"):
        NullspaceOptimizerWrapper(torch.optim.SGD(a.parameters(), lr=.1), {"a": a, "b": b},
                                  {"a": torch.eye(4)[:, :2], "b": torch.eye(4)[:, 2:]})
    b.weight = nn.Parameter(a.weight.detach())
    with pytest.raises(ValueError, match="aliased"):
        NullspaceOptimizerWrapper(torch.optim.SGD([a.weight, b.weight], lr=.1),
                                  {"a": a}, {"a": torch.eye(4)[:, :2]})


@pytest.mark.parametrize("basis", [torch.ones(4, 2), torch.empty(4, 0), torch.eye(3), torch.eye(4) * torch.nan, torch.empty(4, 2, device="meta")])
def test_invalid_basis_fails_before_step(basis):
    layer = nn.Linear(4, 3)
    with pytest.raises(ValueError, match="basis"):
        NullspaceOptimizerWrapper(torch.optim.SGD(layer.parameters(), lr=.1), {"w": layer}, {"w": basis})
