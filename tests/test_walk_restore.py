import copy

import pytest
import torch
from torch import nn

from dream_subspace import BatchedDreamWalkContext, DreamWalkContext, apply_dreamwalk_noise
from dream_subspace import sidefile


def bits_equal(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.detach().contiguous().reshape(-1).view(torch.uint8),
        b.detach().contiguous().reshape(-1).view(torch.uint8),
    ))


class WalkModel(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.target = nn.Linear(8, 8, bias=False, dtype=dtype)
        self.tied = nn.Linear(8, 8, bias=False, dtype=dtype)
        self.tied.weight = self.target.weight
        self.other = nn.Linear(8, 8, dtype=dtype).eval()
        self.register_buffer("inv_freq", torch.arange(8, dtype=torch.float32), persistent=False)
        self.register_buffer("counter", torch.tensor(3))

    def forward(self, x):
        return self.other(self.target(x) + self.tied(x))


def context(kind, modules, bases, **kwargs):
    if kind is DreamWalkContext:
        return kind(modules, bases, backup_on_cpu=True, **kwargs)
    return kind(modules, bases, batch_size=3, rank=3, **kwargs)


@pytest.mark.parametrize("kind", [DreamWalkContext, BatchedDreamWalkContext])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_restore_after_nested_repeat_early_exit_and_exception(kind, dtype):
    torch.manual_seed(93)
    model = WalkModel(dtype)
    modules = {"a": model.target, "alias": model.target, "tied": model.tied}
    basis = torch.linalg.qr(torch.randn(8, 2)).Q
    bases = dict.fromkeys(modules, basis)
    walk = context(kind, modules, bases, seed=13)
    x = torch.randn(3, 8).to(dtype)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rotary = model.inv_freq.clone()
    baseline = model(x)
    hook = model.target.register_forward_hook(lambda _, args, out: out)
    rng = torch.get_rng_state().clone()

    def early():
        with walk:
            return model(x)

    first = early()
    assert not bits_equal(first, baseline)
    assert bits_equal(early(), first)
    with pytest.raises(RuntimeError, match="body"):
        with walk:
            outer = model(x)
            with walk:
                assert torch.isfinite(model(x)).all()
            assert bits_equal(outer, model(x))
            with context(kind, modules, bases, seed=99):
                assert not bits_equal(outer, model(x))
            assert bits_equal(outer, model(x))
            raise RuntimeError("body")
    assert torch.equal(rng, torch.get_rng_state())
    assert model.training and not model.other.training
    assert model.target.weight is model.tied.weight
    assert bits_equal(model.inv_freq, rotary)
    assert all(bits_equal(before[k], v) for k, v in model.state_dict().items())
    assert list(model.target._forward_hooks) == [hook.id] and not model.tied._forward_hooks
    assert bits_equal(baseline, model(x))
    hook.remove()


@pytest.mark.parametrize("kind", [DreamWalkContext, BatchedDreamWalkContext])
def test_enter_failure_rolls_back(kind):
    torch.manual_seed(7)
    a, b = nn.Linear(8, 4), nn.Linear(6, 4)
    initial = a.weight.detach().clone()
    with pytest.raises((RuntimeError, ValueError)):
        with context(kind, {"a": a, "b": b}, dict.fromkeys(("a", "b"), torch.eye(8)[:, :2]), seed=11):
            pytest.fail("malformed second target should fail at entry")
    assert bits_equal(initial, a.weight)
    assert not a._forward_hooks and not b._forward_hooks


@pytest.mark.parametrize("kind", [DreamWalkContext, BatchedDreamWalkContext])
@pytest.mark.parametrize("zero_scale", [True, False])
def test_zero_or_full_rank_is_true_noop(kind, zero_scale):
    model = WalkModel(torch.float32)
    x = torch.ones(3, 8)
    rng = torch.get_rng_state().clone()
    model.target.weight.data[0, 0] = -0.0
    before = model.target.weight.clone()
    y = model(x)
    basis = torch.eye(8)[:, :2] if zero_scale else torch.linalg.qr(torch.randn(8, 8, generator=torch.Generator().manual_seed(13))).Q
    with context(kind, {"a": model.target}, {"a": basis}, sigma=0.0 if zero_scale else .1):
        assert bits_equal(model.target.weight, before)
        assert bits_equal(model(x), y)
        assert torch.equal(rng, torch.get_rng_state())


def test_single_norm_and_nullspace(record_property):
    gen = torch.Generator().manual_seed(7)
    w = torch.randn(6, 8, generator=gen)
    w[-1].zero_()
    u = torch.linalg.qr(torch.randn(8, 2, generator=gen)).Q
    expected = torch.randn(w.shape, generator=torch.Generator().manual_seed(41), dtype=w.dtype).double()
    expected = expected @ (torch.eye(8, dtype=torch.float64) - u.double() @ u.double().T)
    expected *= (.2 * w.double().norm(dim=1) / expected.norm(dim=1)).unsqueeze(1)
    delta = apply_dreamwalk_noise(w, u, .2, generator=torch.Generator().manual_seed(41)).double()
    error = float((delta - expected).norm() / expected.norm())
    leak = float((delta @ u.double()).norm() / delta.norm())
    record_property("relative_norm_and_direction_error", error)
    record_property("relative_leakage", leak)
    assert error <= 2e-6 and leak <= 2e-6
    assert torch.count_nonzero(delta[-1]) == 0


def test_batched_dense_reference_and_batch_error_cleanup(record_property):
    torch.manual_seed(11)
    layer = nn.Linear(8, 7, bias=False)
    u = torch.linalg.qr(torch.randn(8, 2)).Q
    x = torch.eye(8).expand(3, -1, -1)
    baseline = layer(x)
    rng = torch.Generator().manual_seed(51)
    b = torch.randn(3, 8, 3, generator=rng).double()
    a = torch.randn(3, 3, 7, generator=rng).double()
    raw = (torch.eye(8, dtype=torch.float64) - u.double() @ u.double().T) @ b @ a
    reference = raw * (.2 * layer.weight.detach().double().norm() /
                       raw.norm(dim=(1, 2)))[:, None, None]
    with BatchedDreamWalkContext({"a": layer}, {"a": u}, sigma=.2, batch_size=3, rank=3, seed=51):
        delta = (layer(x) - baseline).detach().double()
        err = float((delta - reference).norm() / reference.norm())
        leak = float((u.double().T @ delta).norm() / delta.norm())
        record_property("relative_dense_reference_error", err)
        record_property("relative_leakage", leak)
        assert err <= 2e-6 and leak <= 2e-6
        assert not torch.allclose(delta[0], delta[1])
        grouped = layer(x.repeat_interleave(2, dim=0))
        torch.testing.assert_close(grouped, (baseline + delta.float()).repeat_interleave(2, dim=0))
    with pytest.raises(ValueError, match="incompatible"):
        with BatchedDreamWalkContext({"a": layer}, {"a": u}, batch_size=3):
            layer(torch.zeros(2, 8))
    assert not layer._forward_hooks
    assert bits_equal(layer(x), baseline)


@pytest.mark.parametrize("delta_only", [True, False])
def test_sidefile_roundtrip_with_wrong_source_and_shape_rollback(tmp_path, delta_only):
    torch.manual_seed(21)
    model = WalkModel(torch.bfloat16)
    source = copy.deepcopy(model)
    with torch.no_grad():
        model.target.weight.add_(.1)
        model.target.weight[0, 0] = -0.0
        model.counter.add_(2)
    before = {k: v.clone() for k, v in source.state_dict().items()}
    path = tmp_path / "walk-restore.pt"
    torch.save(sidefile.make_restore_sidefile(source, model, delta_only=delta_only), path)
    package = torch.load(path, weights_only=True)
    if delta_only:
        assert set(package["tensors"]) == {"target.weight", "tied.weight", "counter"}
    bad = copy.deepcopy(package)
    bad["tensors"]["target.weight"] = torch.zeros(3, dtype=bad["tensors"]["target.weight"].dtype)
    with pytest.raises(ValueError, match="shape"):
        sidefile.apply_restore_sidefile(source, bad)
    assert all(bits_equal(v, source.state_dict()[k]) for k, v in before.items())
    bad = copy.deepcopy(package)
    bad["target_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="target checksum"):
        sidefile.apply_restore_sidefile(source, bad)
    assert all(bits_equal(v, source.state_dict()[k]) for k, v in before.items())
    with pytest.raises(ValueError, match="source checksum"):
        sidefile.apply_restore_sidefile(model, package)
    sidefile.apply_restore_sidefile(source, package)
    x = torch.randn(3, 8).bfloat16()
    assert all(bits_equal(v, source.state_dict()[k]) for k, v in model.state_dict().items())
    assert source.target.weight is source.tied.weight
    assert bits_equal(source(x), model(x))
    empty = sidefile.make_restore_sidefile(source, model)
    assert not empty["tensors"]
    sidefile.apply_restore_sidefile(source, empty)


def test_walk_builds_reversible_sidefile_and_rolls_back_conflicting_ties():
    torch.manual_seed(81)
    model = WalkModel(torch.float32)
    source = copy.deepcopy(model)
    with DreamWalkContext({"target": model.target}, {"target": torch.eye(8)[:, :2]}, seed=41):
        perturbed = copy.deepcopy(model)
        forward = sidefile.make_restore_sidefile(source, model)
        backward = sidefile.make_restore_sidefile(model, source)
    sidefile.apply_restore_sidefile(model, forward)
    assert bits_equal(model.target.weight, perturbed.target.weight)
    sidefile.apply_restore_sidefile(model, backward)
    assert bits_equal(model.target.weight, source.target.weight)

    incompatible = copy.deepcopy(perturbed)
    incompatible.tied.weight = nn.Parameter(source.tied.weight.detach().clone())
    bad = sidefile.make_restore_sidefile(source, incompatible, delta_only=False)
    with pytest.raises(ValueError, match="after writes"):
        sidefile.apply_restore_sidefile(model, bad)
    assert all(bits_equal(v, model.state_dict()[k]) for k, v in source.state_dict().items())
