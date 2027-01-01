import copy
import pytest
import torch
from torch import nn
from dream_subspace import (extract_bos_subspace, extract_bos_subspace_dual_gram,
                   collect_layer_bos_bases, NullspaceOptimizerWrapper)


@pytest.mark.parametrize("shape", [(24, 128), (128, 24)])
def test_gram_agrees_with_dense_top_projector(shape):
    torch.manual_seed(27)
    x = torch.randn(*shape)
    dense = extract_bos_subspace(2 * x.T @ x / x.shape[0], rank=5)
    result = extract_bos_subspace_dual_gram(x, rank=5)
    assert result.U.shape == (shape[1], 5)
    torch.testing.assert_close(result.eigenvalues_top, dense.eigenvalues_top, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(result.U @ result.U.T, dense.U @ dense.U.T, rtol=1e-4, atol=1e-5)
    assert result.tail_floor == pytest.approx(dense.tail_floor, rel=2e-5)


def test_wide_rank_deficient():
    x = torch.randn(10, 14336)
    x[1:] = x[0]
    result = extract_bos_subspace_dual_gram(x, rank=64)
    assert result.method == "dual_gram"
    assert result.U.shape == (14336, 1)
    torch.testing.assert_close(result.U.T @ result.U, torch.eye(1), atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="zero numerical rank"):
        extract_bos_subspace_dual_gram(torch.zeros(4, 32))


def test_collect_bounded_and_restores_training():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(20, 32)
            self.proj = nn.Linear(32, 8)
        def forward(self, input_ids, use_cache=False):
            return self.proj(self.embed(input_ids))
    model = Model()
    seqs = [torch.arange(8), torch.arange(8, 16)]
    result = collect_layer_bos_bases(model, seqs, {"p": model.proj}, rank=3, max_tokens=5)
    assert result["p"].n_samples == 5
    assert model.training
    assert not model.proj._forward_hooks


@pytest.mark.parametrize("optimizer", [torch.optim.SGD, torch.optim.AdamW])
def test_sketch_matches_full_anchor(optimizer):
    torch.manual_seed(17)
    a = nn.Linear(64, 15, bias=False)
    b = copy.deepcopy(a)
    U = torch.linalg.qr(torch.randn(64, 4)).Q
    anchor = a.weight.detach() @ U
    sk = NullspaceOptimizerWrapper(optimizer(a.parameters(), lr=0.01, weight_decay=0.1),
                                  {"a": a}, {"a": U}, chunk_rows=3)
    fu = NullspaceOptimizerWrapper(optimizer(b.parameters(), lr=0.01, weight_decay=0.1),
                                  {"a": b}, {"a": U}, anchor_mode="full")
    assert sk.projectors[0][2].numel() * 16 == fu.projectors[0][2].numel()
    for _ in range(7):
        grad = torch.randn_like(a.weight)
        a.weight.grad = grad.clone()
        b.weight.grad = grad.clone()
        sk.step(); fu.step()
        torch.testing.assert_close(a.weight @ U, anchor, atol=3e-7, rtol=1e-5)
        torch.testing.assert_close(a.weight, b.weight, atol=1e-6, rtol=1e-5)
    with torch.no_grad():
        a.weight.add_(1)
    sk.reset_anchor()
    torch.testing.assert_close(sk.projectors[0][2], a.weight @ U)
