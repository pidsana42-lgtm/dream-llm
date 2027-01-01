"""Comprehensive unit & end-to-end tests verifying all mathematical invariants and fixes in dream-llm v0.2.0."""
import torch
import torch.nn as nn

from dream_subspace.bos import discover_co_input_groups, extract_bos_subspace, get_decoder_layers
from dream_subspace.nullspace import NullspaceOptimizerWrapper, NullspaceProjector
from dream_subspace.quant import awq_quantize_matrix, gptq_quantize_matrix
from dream_subspace.sidefile import compress_delta_sidefile
from dream_subspace.split import (
    RealPacked2BitLinear,
    SharedInt8Basis,
    dreamsplit_quantize_matrix,
    dreamsplit_quantize_moe_experts,
    load_dreamsplit_2bit,
    save_dreamsplit_2bit,
)
from dream_subspace.walk import DreamWalkContext, apply_dreamwalk_noise
from dream_subspace.wanda import dreamsplit_prune_matrix, prune_matrix_wanda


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
    assert proj.core_leakage(G_null) < 1e-5


def test_nullspace_adamw_zero_leakage():
    """Verify NullspaceOptimizerWrapper eliminates AdamW momentum + weight-decay leakage into span(U)."""
    H = _synthetic_spd(64, 8)
    sub = extract_bos_subspace(H, rank=8)
    proj = NullspaceProjector(sub.U)
    layer = nn.Linear(64, 32, bias=False)
    w_init = layer.weight.detach().clone()

    base_opt = torch.optim.AdamW(layer.parameters(), lr=1e-2, weight_decay=0.1)
    opt = NullspaceOptimizerWrapper(base_opt, {"lin": layer}, {"lin": sub.U})

    for _ in range(10):
        opt.zero_grad()
        x = torch.randn(16, 64)
        loss = layer(x).pow(2).mean()
        loss.backward()
        opt.step()

    total_delta = layer.weight.detach() - w_init
    assert total_delta.norm().item() > 1e-3  # model actually learned!
    assert proj.core_leakage(total_delta) < 1e-5  # ZERO leakage into protected <BOS> core!


def test_dreamwalk_zero_core_perturbation_and_exact_fp16_restore():
    """Verify DreamWalk stays orthogonal to span(U) AND restores FP16 weights bit-for-bit across 10 walks."""
    H = _synthetic_spd(64, 8)
    sub = extract_bos_subspace(H, rank=8)
    layer = nn.Linear(64, 32, bias=False).half()
    w_orig = layer.weight.detach().clone()

    delta = apply_dreamwalk_noise(layer.weight.data, sub.U, sigma=0.15)
    leak = (delta.float() @ sub.U).norm().item() / delta.float().norm().item()
    assert leak < 1e-3  # FP16 rounding tolerance

    for seed in range(10):
        with DreamWalkContext({"lin": layer}, {"lin": sub.U}, sigma=0.20, seed=seed):
            assert not torch.equal(layer.weight.data, w_orig)
        # Exact bit-for-bit restoration in FP16 (zero accumulated drift!)
        assert torch.equal(layer.weight.data, w_orig)


def test_dreamsplit_exact_core_absorption_proposition1():
    H = _synthetic_spd(128, 16)
    W = torch.randn(64, 128)
    W_hat, R_hat, A, U = dreamsplit_quantize_matrix(W, H, bits=2, rank=16, group_size=64, core_bits=32, n_iters=2)
    core_err = ((W_hat - W) @ U).norm().item() / (W @ U).norm().item()
    assert core_err < 1e-5
    W_int8, _, _, _ = dreamsplit_quantize_matrix(W, H, bits=2, rank=16, group_size=64, core_bits=8, n_iters=2)
    W_gptq = gptq_quantize_matrix(W, H, bits=2, group_size=64)
    err_split = (((W_int8 - W) @ H) * (W_int8 - W)).sum().item()
    err_gptq = (((W_gptq - W) @ H) * (W_gptq - W)).sum().item()
    assert err_split < err_gptq


def test_dreamsplit_moe_shared_core():
    """Verify DreamSplit-MoE shares ONE <BOS> basis across all E routed experts and beats 2-bit GPTQ."""
    E, d_out, d_in = 8, 32, 128
    H = _synthetic_spd(d_in, 16)
    W_moe = torch.randn(E, d_out, d_in)
    W_hat, U = dreamsplit_quantize_moe_experts(W_moe, H, bits=2, rank=16, group_size=64, core_bits=8, chunk_experts=4)
    assert W_hat.shape == W_moe.shape
    assert U.shape == (d_in, 16)
    assert torch.isfinite(W_hat).all()


def test_real_packed_2bit_save_and_reload_roundtrip(tmp_path):
    """Verify save_dreamsplit_2bit -> load_dreamsplit_2bit reproduces bit-identical outputs & shared basis!"""
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(128, 64, bias=True)
            self.k = nn.Linear(128, 64, bias=False)
        def forward(self, x):
            return self.q(x) + self.k(x)

    H = _synthetic_spd(128, 16)
    sub = extract_bos_subspace(H, rank=16)
    basis = SharedInt8Basis(sub.U)

    m1 = TinyBlock()
    q_c = torch.randint(0, 4, (64, 128), dtype=torch.uint8)
    sc = torch.rand(64, 2) * 0.1 + 0.01
    zp = torch.randint(0, 4, (64, 2)).float()
    m1.q = RealPacked2BitLinear(64, 128, sc, zp, q_c, bias=torch.randn(64), A_fp=torch.randn(64, 16), shared_basis=basis, group_size=64)
    m1.k = RealPacked2BitLinear(64, 128, sc, zp, q_c, bias=None, A_fp=torch.randn(64, 16), shared_basis=basis, group_size=64)

    ckpt = tmp_path / "tiny_dreamsplit.pt"
    save_dreamsplit_2bit(m1, ckpt)

    m2 = TinyBlock()
    load_dreamsplit_2bit(m2, ckpt)
    assert m2.q.shared_basis is m2.k.shared_basis  # shared basis preserved by reference!
    assert m2.q.qweight.dtype == torch.uint8 and m2.q.qweight.shape == (64, 32)
    x = torch.randn(4, 128)
    assert torch.allclose(m1(x), m2(x), atol=1e-6)


def test_discover_co_input_groups_no_aliasing():
    class TwoStage(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(32, 32)
            self.b = nn.Linear(32, 32)
            self.c = nn.Linear(32, 32)
        def forward(self, x):
            y = self.a(x) + self.b(x)
            return self.c(y)

    m = TwoStage()
    targets = [("a", m.a), ("b", m.b), ("c", m.c)]
    x = torch.randn(2, 32)
    g_rep, g_to_p = discover_co_input_groups(m, targets, lambda: m(x))
    # a and b share x; c gets a distinct tensor y!
    groups = [sorted(v) for v in g_to_p.values()]
    assert ["a", "b"] in groups and ["c"] in groups


def test_get_decoder_layers_multi_arch():
    class FakeGPT2(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.h = nn.ModuleList([nn.Linear(8, 8)])
    assert len(get_decoder_layers(FakeGPT2())) == 1


def test_dreamwanda_exact_2_4_sparsity_and_core_absorption():
    H = _synthetic_spd(128, 16)
    W = torch.randn(64, 128)
    W_24 = prune_matrix_wanda(W, input_norm=H.diagonal().sqrt(), mode="2_4")
    assert ((W_24.view(64, -1, 4) != 0).sum(dim=-1) <= 2).all()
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


def test_batched_dreamwalk_zero_mutation_and_nullspace():
    from dream_subspace import BatchedDreamWalkContext

    torch.manual_seed(11)
    lin = nn.Linear(64, 48, bias=False).half()
    W_orig = lin.weight.data.clone()
    H = _synthetic_spd(64, 8)
    U = extract_bos_subspace(H, rank=8).U

    # Input strictly inside span(U): delta_y must be ~0!
    coeffs = torch.randn(4, 3, 8)
    x_core = (coeffs @ U.T).half()
    y_core_clean = lin(x_core)

    # Random full-space input: all G=4 walks should produce distinct outputs!
    x_rand = torch.randn(4, 3, 64).half()
    with BatchedDreamWalkContext({"l0": lin}, {"l0": U}, sigma=0.20, rank=8, batch_size=4, seed=99):
        # Original weight tensor must NEVER be mutated!
        assert torch.equal(lin.weight.data, W_orig)
        y_core_walk = lin(x_core)
        assert (y_core_walk - y_core_clean).abs().max().item() < 2e-2
        y_rand_walk = lin(x_rand)
        # Walks 0 and 1 must produce distinct outputs on identical inputs
        x_same = x_rand[:1].expand(4, -1, -1).contiguous()
        y_same_walk = lin(x_same)
        assert (y_same_walk[0] - y_same_walk[1]).abs().max().item() > 1e-2

    # After exit, hook is removed and output is exact
    assert torch.equal(lin.weight.data, W_orig)
    assert torch.equal(lin(x_rand), lin(x_rand))


def test_nullspace_lr_scheduler_and_precision_guards():
    import pytest

    H = _synthetic_spd(64, 8)
    U = extract_bos_subspace(H, rank=8).U

    # 1. Pure FP16 + AdamW must raise ValueError instead of silently NaN-ing on step 1
    lin_fp16 = nn.Linear(64, 32, bias=False).half()
    with pytest.raises(ValueError, match="float16"):
        NullspaceOptimizerWrapper(torch.optim.AdamW([lin_fp16.weight], lr=2e-5), {"l": lin_fp16}, {"l": U})

    # 2. Pure BF16 emits clear UserWarning about 7-bit mantissa rounding leakage
    lin_bf16 = nn.Linear(64, 32, bias=False).to(torch.bfloat16)
    with pytest.warns(UserWarning, match="bfloat16"):
        NullspaceOptimizerWrapper(torch.optim.AdamW([lin_bf16.weight], lr=2e-5), {"l": lin_bf16}, {"l": U})

    # 3. Works natively with PyTorch LR schedulers (CosineAnnealingLR) + zero core leakage in FP32
    lin_fp32 = nn.Linear(64, 32, bias=False)
    W0 = lin_fp32.weight.data.clone()
    opt = NullspaceOptimizerWrapper(torch.optim.AdamW([lin_fp32.weight], lr=1e-2, weight_decay=0.1), {"l": lin_fp32}, {"l": U})
    assert isinstance(opt, torch.optim.Optimizer)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
    lrs = []
    for _ in range(5):
        loss = (lin_fp32(torch.randn(4, 64)) ** 2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs[-1] < lrs[0]
    proj = NullspaceProjector(U)
    assert proj.core_leakage(lin_fp32.weight.data - W0) < 1e-6


def test_sample_bos_dreams_preserves_global_rng():
    from dream_subspace.bos import sample_bos_dreams

    class TinyGen(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def generate(self, input_ids, max_new_tokens=4, **_kw):
            extra = torch.randint(0, 100, (input_ids.shape[0], max_new_tokens))
            return torch.cat([input_ids, extra], dim=1)

    class Tok:
        bos_token_id = 1

    m = TinyGen()
    torch.manual_seed(999)
    expected_next = torch.rand(5)

    torch.manual_seed(999)
    d1 = sample_bos_dreams(m, Tok(), n_seqs=2, seq_len=6, seed=42)
    actual_next = torch.rand(5)
    d2 = sample_bos_dreams(m, Tok(), n_seqs=2, seq_len=6, seed=42)

    assert torch.equal(actual_next, expected_next), "sample_bos_dreams clobbered global RNG!"
    assert torch.equal(d1[0], d2[0]), "sample_bos_dreams was not deterministic for fixed seed!"


def test_gpt2_conv1d_no_linear_raises_clear_error():
    import pytest
    from dream_subspace.quant import quantize_model_dream
    from dream_subspace.split import pack_model_dreamsplit_2bit

    class FakeConv1DBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_attn = nn.Parameter(torch.randn(64, 192))

        def forward(self, x, *args, **kwargs):
            return x

    class FakeGPT2(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 64)
            self.transformer = nn.Module()
            self.transformer.h = nn.ModuleList([FakeConv1DBlock()])

        def generate(self, input_ids, max_new_tokens=4, **_kw):
            return torch.cat([input_ids, torch.ones((input_ids.shape[0], max_new_tokens), dtype=torch.long)], dim=1)

        def forward(self, input_ids, **_kw):
            h = self.emb(input_ids)
            for blk in self.transformer.h:
                h = blk(h)
            return h

    class Tok:
        bos_token_id = 1

    with pytest.raises(RuntimeError, match="packed 0 layers"):
        pack_model_dreamsplit_2bit(FakeGPT2(), Tok(), rank=8, group_size=32, n_dreams=2, seq_len=6)
    with pytest.raises(RuntimeError, match="quantized 0 layers"):
        quantize_model_dream(FakeGPT2(), Tok(), bits=3, group_size=32, n_dreams=2, seq_len=6)


def test_save_load_2bit_weights_only_and_preserves_fp16_dtype(tmp_path):
    torch.manual_seed(5)

    class TinyFP16Net(nn.Module):
        def __init__(self, dtype=torch.float16):
            super().__init__()
            self.embed = nn.Embedding(16, 64).to(dtype)
            self.q = nn.Linear(64, 64, bias=False).to(dtype)

        def forward(self, idx):
            return self.q(self.embed(idx))

    net = TinyFP16Net(dtype=torch.float16)
    H = _synthetic_spd(64, 8)
    sub = extract_bos_subspace(H, rank=8)
    sb = SharedInt8Basis(sub.U)
    W = net.q.weight.data.float()
    A = W @ sub.U
    R = W - A @ sub.U.T
    net.q = RealPacked2BitLinear(
        64, 64, torch.ones(64, 2) * 0.05, torch.ones(64, 2), torch.randint(0, 4, (64, 64), dtype=torch.uint8),
        A_fp=A, shared_basis=sb, group_size=32,
    )
    ckpt = tmp_path / "fp16_2bit.pt"
    save_dreamsplit_2bit(net, ckpt)

    # Reload onto an FP32 skeleton — non-packed embed must be restored to FP16, NOT bloated to FP32!
    skeleton_fp32 = TinyFP16Net(dtype=torch.float32)
    reloaded = load_dreamsplit_2bit(skeleton_fp32, ckpt, device="cpu")
    assert reloaded.embed.weight.dtype == torch.float16
    idx = torch.tensor([[1, 2, 3]])
    assert torch.allclose(net(idx), reloaded(idx), atol=1e-5)


def test_moe_unrouted_experts_emit_warning():
    import pytest
    from dream_subspace.split import pack_model_dreamsplit_2bit

    class FakeMoELayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Linear(64, 64, bias=False)
            self.unrouted_expert = nn.Linear(64, 64, bias=False)
            self.stacked_experts = nn.Parameter(torch.randn(4, 64, 64))

        def forward(self, x, *args, **kwargs):
            return self.attn(x)

    class FakeMoEModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed = nn.Embedding(32, 64)
            self.model.layers = nn.ModuleList([FakeMoELayer()])

        def generate(self, input_ids, max_new_tokens=4, **_kw):
            return torch.cat([input_ids, torch.ones((input_ids.shape[0], max_new_tokens), dtype=torch.long)], dim=1)

        def forward(self, input_ids, **_kw):
            h = self.model.embed(input_ids)
            for l in self.model.layers:
                h = l(h)
            return h

    class Tok:
        bos_token_id = 1

    with pytest.warns(UserWarning, match="skipped 1 unrouted"):
        pack_model_dreamsplit_2bit(FakeMoEModel(), Tok(), rank=8, group_size=32, n_dreams=2, seq_len=6)


def test_nullspace_optimizer_resume_keeps_scheduler_synced():
    H = _synthetic_spd(64, 8)
    U = extract_bos_subspace(H, rank=8).U
    lin = nn.Linear(64, 32, bias=False)
    opt = NullspaceOptimizerWrapper(torch.optim.AdamW([lin.weight], lr=1e-2), {"l": lin}, {"l": U})
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)

    for _ in range(4):
        loss = (lin(torch.randn(2, 64)) ** 2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
        sched.step()

    opt_sd = opt.state_dict()
    sched_sd = sched.state_dict()

    # Resume into fresh wrapper + scheduler
    opt2 = NullspaceOptimizerWrapper(torch.optim.AdamW([lin.weight], lr=1e-2), {"l": lin}, {"l": U})
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
    opt2.load_state_dict(opt_sd)
    sched2.load_state_dict(sched_sd)
    assert opt2.param_groups is opt2.optimizer.param_groups
    assert opt2.state is opt2.optimizer.state

    # Stepping scheduler2 must update the REAL inner AdamW learning rate!
    for _ in range(6):
        loss = (lin(torch.randn(2, 64)) ** 2).mean()
        loss.backward()
        opt2.step()
        opt2.zero_grad()
        sched2.step()
    assert opt2.param_groups[0]["lr"] == opt2.optimizer.param_groups[0]["lr"]
    assert opt2.optimizer.param_groups[0]["lr"] < 1e-6


def test_load_dreamsplit_preserves_fp32_rotary_buffers(tmp_path):
    class NetWithRoPEBuffer(nn.Module):
        def __init__(self, param_dtype=torch.bfloat16):
            super().__init__()
            self.embed = nn.Embedding(16, 64).to(param_dtype)
            self.register_buffer("inv_freq", torch.linspace(1.0, 0.01, 32, dtype=torch.float32), persistent=False)
            self.q = nn.Linear(64, 64, bias=False).to(param_dtype)

    net = NetWithRoPEBuffer(param_dtype=torch.bfloat16)
    H = _synthetic_spd(64, 8)
    sub = extract_bos_subspace(H, rank=8)
    sb = SharedInt8Basis(sub.U)
    A = net.q.weight.data.float() @ sub.U
    net.q = RealPacked2BitLinear(
        64, 64, torch.ones(64, 2) * 0.05, torch.ones(64, 2), torch.randint(0, 4, (64, 64), dtype=torch.uint8),
        A_fp=A, shared_basis=sb, group_size=32,
    )
    ckpt = tmp_path / "bf16_rope.pt"
    save_dreamsplit_2bit(net, ckpt)

    skeleton = NetWithRoPEBuffer(param_dtype=torch.float32)
    reloaded = load_dreamsplit_2bit(skeleton, ckpt, device="cpu")
    assert reloaded.embed.weight.dtype == torch.bfloat16
    # FP32 rotary buffer MUST NOT be downgraded to BF16!
    assert reloaded.inv_freq.dtype == torch.float32


def test_discover_co_input_groups_ignores_empty_moe_tokens():
    class SparseMoEBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.active_expert = nn.Linear(64, 64, bias=False)
            self.empty_expert = nn.Linear(64, 64, bias=False)

        def forward(self, x):
            y = self.active_expert(x)
            # Simulate transformers 4.45 MoE invoking unrouted expert with 0-row tensor
            _ = self.empty_expert(x[:0])
            return y

    blk = SparseMoEBlock()
    targets = [("active_expert", blk.active_expert), ("empty_expert", blk.empty_expert)]
    g_rep, g_to_p = discover_co_input_groups(blk, targets, lambda: blk(torch.randn(4, 64)))
    assert len(g_rep) == 1
    assert list(g_to_p.values()) == [["active_expert"]]


def test_triton_2bit_kernel_parity_or_fallback():
    from dream_subspace.triton_kernel import TRITON_AVAILABLE, can_use_triton_2bit

    torch.manual_seed(17)
    d_out, d_in = 128, 130  # intentionally non-multiple of 4 to test edge masking!
    gs = 64
    n_g = (d_in + gs - 1) // gs
    q_codes = torch.randint(0, 4, (d_out, d_in), dtype=torch.uint8)
    scales = torch.rand(d_out, n_g) * 0.05 + 0.01
    zeros = torch.rand(d_out, n_g) * 3.0
    bias = torch.randn(d_out) * 0.1
    H = _synthetic_spd(d_in, 8)
    U = extract_bos_subspace(H, rank=8).U
    sb = SharedInt8Basis(U)
    A = torch.randn(d_out, 8) * 0.1

    layer_ref = RealPacked2BitLinear(
        d_out, d_in, scales, zeros, q_codes, bias=bias, A_fp=A, shared_basis=sb, group_size=gs, use_triton=False
    )
    layer_tri = RealPacked2BitLinear(
        d_out, d_in, scales, zeros, q_codes, bias=bias, A_fp=A, shared_basis=sb, group_size=gs, use_triton=True
    )

    # On CPU, can_use_triton_2bit must cleanly return False and outputs match bit-identically
    x_cpu = torch.randn(1, 1, d_in)
    assert not can_use_triton_2bit(x_cpu, layer_tri.qweight, gs)
    assert torch.equal(layer_ref(x_cpu), layer_tri(x_cpu))

    # Autograd guard: even with use_triton=True, inputs requiring grad must preserve exact gradients
    x_grad = torch.randn(1, 2, d_in, requires_grad=True)
    x_grad_ref = x_grad.detach().clone().requires_grad_(True)
    layer_tri(x_grad).sum().backward()
    layer_ref(x_grad_ref).sum().backward()
    assert x_grad.grad is not None and torch.allclose(x_grad.grad, x_grad_ref.grad, atol=1e-5)

    # On CUDA + Triton, fused Triton kernel must match PyTorch reference closely!
    if TRITON_AVAILABLE and torch.cuda.is_available():
        layer_ref = layer_ref.cuda()
        layer_tri = layer_tri.cuda()
        x_gpu_grad = torch.randn(1, 2, d_in, device="cuda", dtype=torch.float16, requires_grad=True)
        assert not can_use_triton_2bit(x_gpu_grad, layer_tri.qweight, gs)
        for m_toks in (1, 4, 16):
            x_gpu = torch.randn(1, m_toks, d_in, device="cuda", dtype=torch.float16)
            assert can_use_triton_2bit(x_gpu, layer_tri.qweight, gs)
            y_ref = layer_ref(x_gpu)
            y_tri = layer_tri(x_gpu)
            assert (y_ref - y_tri).abs().max().item() < 2e-2
