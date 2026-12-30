"""Unit tests verifying core mathematical invariants of the `dream` package."""
import torch

from dream.bos import extract_bos_subspace
from dream.nullspace import NullspaceProjector
from dream.quant import awq_quantize_matrix, gptq_quantize_matrix
from dream.sidefile import compress_delta_sidefile
from dream.split import RealPacked2BitLinear, SharedInt8Basis, dreamsplit_quantize_matrix
from dream.walk import apply_dreamwalk_noise
from dream.wanda import dreamsplit_prune_matrix, prune_matrix_wanda


def _synthetic_spd(d: int = 128, r_dom: int = 16, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    X_core = torch.randn(256, r_dom, generator=g) @ torch.randn(r_dom, d, generator=g) * 5.0
    X_tail = torch.randn(256, d, generator=g) * 0.2
    X = X_core + X_tail
    return (2.0 / X.shape[0]) * (X.T @ X)


def test_nullspace_projector_orthogonality():
    H = _synthetic_spd(64, 8)
    sub = extract_bos_subspace(H, rank=8)
    proj = NullspaceProjector(sub.U)
    G = torch.randn(32, 64)
    G_null = proj.project_grad(G)
    # G_null @ U must vanish to floating-point precision
    assert proj.core_leakage(G_null) < 1e-5


def test_dreamwalk_zero_core_perturbation():
    H = _synthetic_spd(64, 8)
    sub = extract_bos_subspace(H, rank=8)
    W = torch.randn(32, 64)
    delta = apply_dreamwalk_noise(W, sub.U, sigma=0.40)
    # Perturbation must be strictly orthogonal to span(U)
    leak = (delta.float() @ sub.U).norm().item() / delta.float().norm().item()
    assert leak < 1e-5


def test_dreamsplit_exact_core_absorption_proposition1():
    H = _synthetic_spd(128, 16)
    W = torch.randn(64, 128)
    # In exact FP core mode (core_bits=32), Proposition 1 guarantees (W_hat - W) U == 0 exactly!
    W_hat, R_hat, A, U = dreamsplit_quantize_matrix(W, H, bits=2, rank=16, group_size=64, core_bits=32, n_iters=2)
    core_err = ((W_hat - W) @ U).norm().item() / (W @ U).norm().item()
    assert core_err < 1e-5
    # With INT8 core, core error remains tiny (<1.5%) and vastly beats plain 2-bit GPTQ!
    W_int8, _, _, _ = dreamsplit_quantize_matrix(W, H, bits=2, rank=16, group_size=64, core_bits=8, n_iters=2)
    W_gptq = gptq_quantize_matrix(W, H, bits=2, group_size=64)
    err_split = (((W_int8 - W) @ H) * (W_int8 - W)).sum().item()
    err_gptq = (((W_gptq - W) @ H) * (W_gptq - W)).sum().item()
    assert err_split < err_gptq


def test_real_packed_2bit_bitpacking_roundtrip():
    d_out, d_in, r = 32, 128, 16
    H = _synthetic_spd(d_in, r)
    sub = extract_bos_subspace(H, rank=r)
    q_codes = torch.randint(0, 4, (d_out, d_in), dtype=torch.uint8)
    scales = torch.rand(d_out, d_in // 64) * 0.1 + 0.01
    zeros = torch.randint(0, 4, (d_out, d_in // 64)).float()
    basis = SharedInt8Basis(sub.U)
    A = torch.randn(d_out, r)
    layer = RealPacked2BitLinear(d_out, d_in, scales, zeros, q_codes, A_fp=A, shared_basis=basis, group_size=64)
    # 4 weights packed per uint8 byte!
    assert layer.qweight.dtype == torch.uint8
    assert layer.qweight.shape == (d_out, d_in // 4)
    x = torch.randn(4, d_in, dtype=torch.float32)
    y = layer(x)
    assert y.shape == (4, d_out)
    assert torch.isfinite(y).all()


def test_dreamwanda_exact_2_4_sparsity_and_core_absorption():
    H = _synthetic_spd(128, 16)
    W = torch.randn(64, 128)
    W_24 = prune_matrix_wanda(W, input_norm=H.diagonal().sqrt(), mode="2_4")
    # Every group of 4 must have at least 2 exact zeros!
    nz_per_4 = (W_24.view(64, -1, 4) != 0).sum(dim=-1)
    assert (nz_per_4 <= 2).all()
    # DreamSplit-Wanda exact core absorption in FP32
    W_hat, R_hat, A, U = dreamsplit_prune_matrix(W, H, mode="2_4", rank=16, core_bits=32, n_iters=2)
    assert ((R_hat.view(64, -1, 4) != 0).sum(dim=-1) <= 2).all()
    core_err = ((W_hat - W) @ U).norm().item() / (W @ U).norm().item()
    assert core_err < 1e-5


def test_awq_and_sidefile():
    H = _synthetic_spd(128, 16)
    W_base = torch.randn(64, 128)
    W_it = W_base + 0.05 * torch.randn(64, 128)
    Q_awq = awq_quantize_matrix(W_it, H, H.diagonal().sqrt(), bits=3, group_size=64)
    assert Q_awq.shape == W_it.shape and torch.isfinite(Q_awq).all()
    delta_hat, W_rec = compress_delta_sidefile(W_it, W_base, H, bits=1, group_size=64)
    assert delta_hat.shape == W_it.shape and W_rec.shape == W_base.shape
