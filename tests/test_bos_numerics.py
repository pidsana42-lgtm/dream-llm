import math

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from dream_subspace import collect_layer_bos_bases, extract_bos_subspace_dual_gram


def spectrum_matrix(n, d, singular, seed):
    rng = torch.Generator().manual_seed(seed)
    r = len(singular)
    left = torch.linalg.qr(torch.randn(n, r, generator=rng, dtype=torch.float64)).Q
    right = torch.linalg.qr(torch.randn(d, r, generator=rng, dtype=torch.float64)).Q
    return (left * torch.tensor(singular, dtype=left.dtype)) @ right.T


def check_svd(x, rank, record_property, cluster=None, expected_rank=None):
    n, _ = x.shape
    _, s, vh = torch.linalg.svd(x.double(), full_matrices=False)
    values = 2 * s.square() / n
    result = extract_bos_subspace_dual_gram(x, rank)
    u = result.U.double()
    r = expected_rank if expected_rank is not None else rank
    assert u.shape == (x.shape[1], r)
    assert result.method == ("dual_gram" if x.shape[0] < x.shape[1] else "primal_gram")
    assert result.U.dtype == (torch.float64 if x.dtype == torch.float64 else torch.float32)
    tol = 1e-10 if x.dtype == torch.float64 else 1e-4
    projected = x.double() @ u
    cu = x.double().T @ projected * (2 / n)
    ideal = vh[:r].T
    metrics = {
        "spectrum": (result.eigenvalues_top.double().flip(0) - values[:r]).norm() / values[:r].norm(),
        "orthogonality": (u.T @ u - torch.eye(r)).norm() / math.sqrt(r),
        "energy_error": abs(projected.square().sum() / s[:r].square().sum() - 1),
        "invariance_residual": (cu - u @ (u.T @ cu)).norm() / values[:r].norm(),
    }
    if cluster is None:
        metrics["projector"] = (u @ u.T - ideal @ ideal.T).norm() / math.sqrt(r)
    else:
        containing = vh[:cluster].T
        metrics["cluster_residual"] = (u - containing @ (containing.T @ u)).norm() / math.sqrt(r)
        metrics["leading_residual"] = (ideal[:, :1] - u @ (u.T @ ideal[:, :1])).norm()
    for name, value in metrics.items():
        record_property(name, float(value))
        assert value <= (max(tol, 1e-3) if tol == 1e-4 and
                         name in {"projector", "cluster_residual", "leading_residual"} else tol), name
    assert math.isfinite(result.tail_floor)
    return result


@pytest.mark.parametrize("seed", [31, 71, 131])
@pytest.mark.parametrize("shape", [(12, 24), (12, 12), (24, 12)])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16])
def test_isolated_top_subspace(shape, dtype, seed, record_property):
    x = spectrum_matrix(*shape, [5, 4, 3, 2, 1, .5], seed).to(dtype)
    check_svd(x, 3, record_property)


@pytest.mark.parametrize("near", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cutoff_cluster(near, dtype, record_property):
    x = spectrum_matrix(10, 24, [6, 3 + 1e-8 * near, 3, 3, 1], 9).to(dtype)
    check_svd(x, 2, record_property, cluster=4)


@pytest.mark.parametrize("singular,rank,expected", [
    ([5], 12, 1), ([5, 4, 3], 12, 3), (list(range(12, 0, -1)), 11, 11),
    (list(range(12, 0, -1)), 12, 12), ([5, .5, 1e-4, 1e-6, 1e-8], 12, 2),
])
def test_effective_rank(singular, rank, expected, record_property):
    check_svd(spectrum_matrix(14, 12, singular, 99).float(), rank, record_property,
              expected_rank=expected)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_is_rejected(bad):
    x = torch.eye(4)
    x[0, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        extract_bos_subspace_dual_gram(x)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0])
def test_invalid_gram_scale(value):
    with pytest.raises(ValueError, match="finite and positive"):
        extract_bos_subspace_dual_gram(torch.eye(4), gram_scale=value)


def test_extreme_finite_inputs():
    result = extract_bos_subspace_dual_gram(torch.eye(4, dtype=torch.float64) * 1e100, 2)
    torch.testing.assert_close(result.eigenvalues_top, torch.full((2,), 5e199, dtype=torch.float64))
    with pytest.raises(ValueError, match="representable"):
        extract_bos_subspace_dual_gram(torch.eye(4) * 1e30, 2)


class NoFeatureSquare(TorchDispatchMode):
    def __init__(self, width):
        self.width = width

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for value in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(value, torch.Tensor):
                assert value.shape[-2:] != (self.width, self.width)
        return out


@pytest.mark.parametrize("d", [14336, 28672])
@pytest.mark.parametrize("n", [128, 256, 512])
def test_wide_dual_grid(n, d, record_property):
    # Known singular vectors with disjoint support spread across every feature.
    rows = torch.arange(n)
    cols = torch.arange(d)
    x = torch.zeros(n, d)
    expected = torch.linspace(2, 1, n)
    x[cols % n, cols] = expected[cols % n] / math.sqrt(d / n)
    for rank in [16, 64, 128]:
        with NoFeatureSquare(d):
            basis = extract_bos_subspace_dual_gram(x, rank)
        u = basis.U
        spectrum = float(
            (basis.eigenvalues_top - 2 / n * expected[:rank].flip(0).square()).norm()
            / (2 / n * expected[:rank].square()).norm()
        )
        ortho = float((u.T @ u - torch.eye(rank)).norm() / math.sqrt(rank))
        # Thin overlap gives the same Frobenius projector distance without d-by-d allocations.
        truth = x[rows[:rank]].T.double() / expected[:rank].double()
        overlap = truth.T @ u.double()
        projector = float((u.double() - truth @ overlap).norm() * math.sqrt(2 / rank))
        record_property(f"rank_{rank}_spectrum_ortho_projector", f"{spectrum} {ortho} {projector}")
        assert spectrum <= 1e-4 and ortho <= 1e-4 and projector <= 1e-3


class MaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.eye(8))
        self.proj = nn.Linear(8, 4)
        self.unused = nn.Linear(8, 4)
        self.proj.eval()

    def forward(self, input_ids, use_cache, attention_mask=None):
        torch.rand(2)
        if attention_mask is not None:
            assert attention_mask.shape == input_ids.shape
        x = self.embed(input_ids)
        return self.proj(input=x) + self.proj(x)


def test_collection_mask_cap_modes_repeated_and_rng():
    model = MaskModel()
    rng = torch.get_rng_state().clone()
    with pytest.warns(UserWarning, match="unused"):
        result = collect_layer_bos_bases(
            model, [torch.tensor([0, 1, 2, 3]), torch.tensor([0, 4, 5, 6])],
            {"proj": model.proj, "unused": model.unused}, rank=4, max_tokens=4,
            attention_masks=[torch.tensor([0, 1, 1, 0]), torch.tensor([0, 1, 0, 0])],
        )
    basis = result["proj"]
    assert basis.n_samples == 4
    assert set(result) == {"proj"}
    torch.testing.assert_close(basis.U @ basis.U.T, torch.diag(torch.tensor([0., 1, 1, 0, 1, 0, 0, 0])))
    torch.testing.assert_close(basis.eigenvalues_top, torch.tensor([.5, .5, 1.]))
    assert torch.equal(rng, torch.get_rng_state())
    assert model.training and not model.proj.training and model.unused.training
    assert not model.proj._forward_hooks and not model.unused._forward_hooks


def test_collection_exception_and_empty():
    model = MaskModel()
    hook = model.proj.register_forward_hook(lambda *args: (_ for _ in ()).throw(RuntimeError("forward")))
    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="forward"):
        collect_layer_bos_bases(model, [torch.arange(4)], {"proj": model.proj})
    assert list(model.proj._forward_hooks) == [hook.id]
    assert model.training and not model.proj.training
    assert torch.equal(rng, torch.get_rng_state())
    with pytest.raises(ValueError, match="nonempty"):
        collect_layer_bos_bases(model, [], {"proj": model.proj})


def test_collection_all_padding_is_explicitly_skipped():
    model = MaskModel()
    with pytest.warns(UserWarning, match="No BOS activations"):
        result = collect_layer_bos_bases(
            model, [torch.tensor([1, 2])], {"proj": model.proj}, attention_masks=[torch.zeros(2)]
        )
    assert not result
    assert not model.proj._forward_hooks and not model.proj.training
