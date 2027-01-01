"""Tests for the shared-core MoE 2-bit kernel, the packed expert banks and the MoE model compressor (v0.4.0).

As in `test_triton_fused.py`, `moe_cpu` runs the real kernel source through a torch-backed `tl` emulator. It
checks indexing, masking and arithmetic, not Triton compilation or speed; the `real_triton` tests at the end
do that on a CUDA machine. The mock blocks copy the forward code of transformers 4.x and 5.x.
"""
import copy
import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from test_triton_fused import _FakeKernel, _FakeTL, _rel

import dream_subspace
import dream_subspace.moe_split as moe
import dream_subspace.triton_kernel as tk
from dream_subspace.moe_split import RealPacked2BitSharedCoreMoE, SharedCoreMoEBlock, SharedCoreMoEExperts

needs_custom_op = pytest.mark.skipif(not tk.HAS_CUSTOM_OP, reason="torch.library.custom_op requires PyTorch >= 2.4")


@pytest.fixture
def fresh_compiler():
    """Dynamo limits recompilations per code object, and every test compiles new modules of the same classes."""
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.fixture
def moe_cpu(monkeypatch):
    tl = _FakeTL()
    env = types.SimpleNamespace(tl=tl, kernel=_FakeKernel(tk._fused_moe_2bit_gemv, tl))
    monkeypatch.setattr(tk, "tl", tl)
    monkeypatch.setattr(tk, "_fused_moe_2bit_gemv_kernel", env.kernel)
    monkeypatch.setattr(tk, "can_use_triton_moe", lambda x, ids, w: ids.numel() <= tk.MAX_MOE_TRITON_ROWS)
    return env


def _make_bank(E, d_out, d_in, rank=8, gs=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_g = -(-d_in // gs)
    bank = RealPacked2BitSharedCoreMoE(E, d_out, d_in, rank, gs)
    bank.U_shared.copy_(torch.linalg.qr(torch.randn(d_in, rank, generator=g))[0])
    parts = (
        torch.randint(0, 4, (E, d_out, d_in), dtype=torch.uint8, generator=g),
        torch.rand(E, d_out, n_g, generator=g) * 0.05 + 0.01,
        torch.rand(E, d_out, n_g, generator=g) * 3.0,
        torch.randn(E, d_out, rank, generator=g) * 0.05,
    )
    bank.set_experts(0, *parts)
    return bank, parts


def _routing(M, top_k, E, seed=0, dtype=torch.int64):
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(E, generator=g)[:top_k] for _ in range(M)]).to(dtype)


def _bank_args(bank):
    return bank.W_q, bank.scales, bank.zeros, bank.A_q, bank.A_scale


def _dense_route(bank, x, ids, weights=None):
    """Independent reference: explicit FP32 weights and one matrix-vector product per routed row."""
    W = bank.dequantize()
    y = torch.stack([
        torch.stack([W[int(e)] @ (x[m, k] if x.ndim == 3 else x[m]).float() for k, e in enumerate(row)])
        for m, row in enumerate(ids.clamp(max=bank.num_experts - 1))
    ])
    return y if weights is None else (y * weights.float().unsqueeze(-1)).sum(1)


# --- packing --------------------------------------------------------------------------------------


@pytest.mark.parametrize("d_out,d_in,gs", [(128, 256, 64), (40, 130, 64), (130, 96, 32), (16, 288, 96)])
def test_bank_stores_the_given_codes_and_core(d_out, d_in, gs):
    bank, (codes, scales, zeros, A) = _make_bank(3, d_out, d_in, gs=gs)
    group = torch.arange(d_in) // gs
    residual = (codes.float() - zeros.half().float()[:, :, group]) * scales.half().float()[:, :, group]
    core = bank.dequantize() - residual
    assert _rel(core, A @ bank.U_shared.float().T) < 1e-2  # INT8 rows
    assert bank.W_q.dtype == torch.int32 and bank.A_q.dtype == torch.int8
    assert bank.W_q.shape == (3, -(-d_in // gs) * gs // 16, -(-d_out // 128) * 128)
    assert (bank.W_q < 0).any()  # the 16th code of a word reaches the sign bit


@pytest.mark.parametrize(
    "E,d_out,d_in",
    [(32, 1024, 1024), (32, 1024, 512), (40, 1024, 2048), (40, 1024, 1536), (40, 1536, 512), (64, 2816, 2048), (64, 2048, 1408)],
)
def test_memory_is_at_least_3_5x_smaller_than_fp16(E, d_out, d_in):
    bank = RealPacked2BitSharedCoreMoE(E, d_out, d_in, rank=64)
    ratio = E * d_out * d_in * 2 / sum(b.nbytes for b in bank.buffers())
    assert ratio >= 3.5, ratio
    assert bank.U_shared.shape == (d_in, 64)  # one basis, whatever E is


# --- kernel math ----------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "E,d_out,d_in,gs,rank,M,top_k,per_expert,weighted",
    [
        (6, 64, 128, 64, 8, 1, 4, False, False),  # gate/up at decode
        (6, 64, 128, 64, 8, 1, 4, True, True),  # down at decode
        (5, 40, 130, 64, 5, 3, 2, False, True),  # odd rank, partial group, masked rows
        (5, 130, 96, 32, 12, 2, 3, True, False),  # two row blocks beyond ROW_ALIGN
        (4, 16, 288, 96, 4, 16, 1, False, False),  # grouped rows: top_k = 1
    ],
)
@torch.no_grad()
def test_kernel_matches_pytorch(moe_cpu, dtype, E, d_out, d_in, gs, rank, M, top_k, per_expert, weighted):
    bank, _ = _make_bank(E, d_out, d_in, rank, gs)
    g = torch.Generator().manual_seed(1)
    x = torch.randn((M, top_k, d_in) if per_expert else (M, d_in), generator=g).to(dtype)
    ids = _routing(M, top_k, E)
    w = torch.rand(M, top_k, generator=g).to(dtype) if weighted else None
    y = bank.route(x, ids, w)
    assert len(moe_cpu.kernel.launches) == 1  # all tokens and experts share ONE launch
    assert y.dtype == dtype and y.shape == ((M, d_out) if weighted else (M, top_k, d_out))
    ref, tol = _dense_route(bank, x, ids, w), 1.5e-2 if dtype == torch.bfloat16 else 5e-3
    assert _rel(y, ref) < tol
    assert not moe_cpu.tl.strided  # every block load reads consecutive addresses
    bank.use_triton = False
    assert _rel(bank.route(x, ids, w), ref) < 2 * tol
    args = (x, bank.project(x), ids, *_bank_args(bank), w, gs)
    assert _rel(tk._rowwise_moe(*args), ref) < tol
    assert len(moe_cpu.kernel.launches) == 1


@torch.no_grad()
def test_kernel_reads_only_routed_experts(moe_cpu):
    bank, _ = _make_bank(10, 128, 256, rank=16)
    bank.route(torch.randn(1, 256), torch.tensor([[7, 2, 5]]))
    for buf in (bank.W_q, bank.scales, bank.zeros, bank.A_q, bank.A_scale):
        assert moe_cpu.tl.loads[buf.data_ptr()] == 3 * buf[0].numel()  # 3 of 10 experts, each once


@torch.no_grad()
def test_block_n_choices_agree(moe_cpu):
    bank, _ = _make_bank(4, 200, 128)
    x, ids = torch.randn(2, 128), _routing(2, 2, 4)
    args = (x, bank.project(x), ids, *_bank_args(bank), None, 64)
    for block_n in (32, 64, 128):
        assert _rel(tk._launch_moe(*args, block_n=block_n), _dense_route(bank, x, ids)) < 1e-5
    # Granite: 8 experts x 1024 rows are a wide launch although a single expert is narrow
    bank = RealPacked2BitSharedCoreMoE(8, 1024, 16, rank=1, group_size=16)
    tk._launch_moe(torch.randn(1, 16), torch.randn(1, 1), torch.arange(8)[None], *_bank_args(bank), None, 16)
    assert moe_cpu.kernel.launches[-1][0] == (16, 8, 1) and moe_cpu.kernel.launches[-1][1]["BLOCK_N"] == 64


@pytest.mark.parametrize("use_triton", [True, False])
@torch.no_grad()
def test_padding_slots_and_id_dtypes(moe_cpu, use_triton):
    """Transformers marks unused routing slots with `num_experts` and weight 0."""
    bank, _ = _make_bank(4, 32, 64)
    bank.use_triton = use_triton
    x, w = torch.randn(2, 64), torch.tensor([[1.0, 0.0], [0.4, 0.6]])
    ids = torch.tensor([[3, 4], [0, 2]])
    y = bank.route(x, ids, w)
    assert torch.isfinite(y).all() and _rel(y, _dense_route(bank, x, ids, w)) < 1e-4
    assert torch.equal(bank.route(x, ids.int(), w), y)


@pytest.mark.parametrize("as_tensor", [False, True])
@pytest.mark.parametrize("sizes", [[2, 0, 5, 1], [0, 0, 3, 0], [0, 0, 0, 0], [50, 0, 90, 10]])
@torch.no_grad()
def test_parallel_experts_signature_with_variable_token_lists(moe_cpu, sizes, as_tensor):
    """`GraniteMoeParallelExperts.forward(inputs, expert_size)`, including experts without tokens."""
    bank, _ = _make_bank(4, 40, 64)
    inputs = torch.randn(sum(sizes), 64)
    y = bank(inputs, torch.tensor(sizes) if as_tensor else sizes)
    W = bank.dequantize()
    ref = torch.cat([F.linear(xe, W[e]) for e, xe in enumerate(inputs.split(sizes))])
    assert y.shape == ref.shape and torch.allclose(y, ref, atol=1e-4)
    assert len(moe_cpu.kernel.launches) == (0 < sum(sizes) <= tk.MAX_MOE_TRITON_ROWS)  # 150 rows: unpack + GEMM


def test_invalid_inputs_are_rejected():
    bank, _ = _make_bank(4, 32, 64)
    x, ids = torch.randn(2, 64), _routing(2, 2, 4)
    z = bank.project(x)
    call = tk.triton_moe_2bit_shared_core_forward
    with pytest.raises(ValueError, match="multiple of 16"):
        call(x, z, ids, *_bank_args(bank), 24)
    with pytest.raises(ValueError, match="expert_ids"):
        call(x, z, ids[:1], *_bank_args(bank), 64)
    with pytest.raises(ValueError, match="U_shared"):
        call(x, z[:, :3], ids, *_bank_args(bank), 64)
    with pytest.raises(ValueError, match="coalesced"):
        call(x, z, ids, bank.W_q, bank.scales[..., :32], bank.zeros, bank.A_q, bank.A_scale, 64)
    with pytest.raises(ValueError, match="multiple of 16"):
        RealPacked2BitSharedCoreMoE(4, 32, 64, 8, group_size=24)


# --- dispatch and autograd ------------------------------------------------------------------------


def test_can_use_triton_moe_guards(monkeypatch):
    x = types.SimpleNamespace(is_cuda=True, dtype=torch.float16)
    cpu, f64 = types.SimpleNamespace(is_cuda=False, dtype=torch.float16), types.SimpleNamespace(is_cuda=True, dtype=torch.float64)
    ids = torch.zeros(16, 8)
    monkeypatch.setattr(tk, "TRITON_AVAILABLE", False)
    assert not tk.can_use_triton_moe(x, ids, x)
    monkeypatch.setattr(tk, "TRITON_AVAILABLE", True)
    assert tk.can_use_triton_moe(x, ids, x)
    assert not tk.can_use_triton_moe(x, torch.zeros(17, 8), x)
    assert not tk.can_use_triton_moe(cpu, ids, x) and not tk.can_use_triton_moe(x, ids, cpu)
    assert not tk.can_use_triton_moe(f64, ids, x)


def test_autograd_uses_the_differentiable_path(moe_cpu):
    bank, _ = _make_bank(4, 32, 64)
    x, ids = torch.randn(3, 64, requires_grad=True), _routing(3, 2, 4)
    w = torch.rand(3, 2, requires_grad=True)
    bank.route(x, ids, w).square().sum().backward()
    x2, w2 = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    _dense_route(bank, x2, ids, w2).square().sum().backward()
    assert _rel(x.grad, x2.grad) < 1e-4 and _rel(w.grad, w2.grad) < 1e-4
    bank.route(x.detach(), ids, w).sum().backward()  # a trainable router alone also needs autograd
    assert not moe_cpu.kernel.launches
    with torch.no_grad():
        bank.route(x, ids, w)
    assert len(moe_cpu.kernel.launches) == 1


# --- quantization ---------------------------------------------------------------------------------


def _spiked_inputs(n, d, rank=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, rank, generator=g) @ torch.randn(rank, d, generator=g) * 3 + torch.randn(n, d, generator=g) * 0.3


@torch.no_grad()
def test_packed_bank_is_as_accurate_as_simulated_dreamsplit_moe():
    torch.manual_seed(0)
    W, x = torch.randn(5, 48, 128) * 0.02, _spiked_inputs(1024, 128)
    H = 2 / len(x) * x.T @ x
    bank = RealPacked2BitSharedCoreMoE.from_float(W, H, rank=16)
    simulated, _ = dream_subspace.dreamsplit_quantize_moe_experts(W, H, rank=16)
    y = x @ W.transpose(1, 2)
    err, err_sim = (_rel(x @ w.transpose(1, 2), y) for w in (bank.dequantize(), simulated))
    assert err < 1.1 * err_sim and err < 0.1, (err, err_sim)


@torch.no_grad()
def test_quantizing_in_chunks_changes_nothing(monkeypatch):
    W, x = torch.randn(5, 32, 64) * 0.02, _spiked_inputs(256, 64)
    whole = RealPacked2BitSharedCoreMoE.from_float(W, x.T @ x, rank=8)
    monkeypatch.setattr(moe, "_MAX_CHUNK_ELEMENTS", 2 * 32 * 64)
    chunked = RealPacked2BitSharedCoreMoE.from_float(W, x.T @ x, rank=8)
    assert torch.allclose(whole.dequantize(), chunked.dequantize(), atol=1e-4)


# --- Hugging Face block layouts -------------------------------------------------------------------
E, TOP_K, DIM, FFN = 6, 2, 64, 96


class ParallelExperts(nn.Module):  # GraniteMoeParallelExperts, transformers 4.45 - 5.12
    def __init__(self, num_experts, input_size, output_size):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, output_size, input_size) * 0.05)
        self.num_experts, self.input_size, self.output_size = num_experts, input_size, output_size

    def forward(self, inputs, expert_size):
        chunks = inputs.split(expert_size, dim=0)
        return torch.cat([F.linear(chunks[i], self.weight[i]) for i in range(self.num_experts)], dim=0)


class TopKGating(nn.Module):  # GraniteMoeTopKGating
    def __init__(self):
        super().__init__()
        self.num_experts, self.top_k = E, TOP_K
        self.layer = nn.Linear(DIM, E, bias=False)

    def forward(self, hidden_states):
        logits = self.layer(hidden_states).float()
        top_k_logits, top_k_indices = logits.topk(self.top_k, dim=1)
        top_k_gates = torch.softmax(top_k_logits, dim=1).type_as(hidden_states)
        gates = torch.zeros([top_k_gates.size(0), self.num_experts]).scatter(1, top_k_indices, 1)
        expert_size = gates.long().sum(0).tolist()
        _, index_sorted_experts = top_k_indices.flatten().sort(0)
        batch_index = index_sorted_experts.div(self.top_k, rounding_mode="trunc")
        return index_sorted_experts, batch_index, top_k_gates.flatten()[index_sorted_experts], expert_size, logits


class GraniteBlock(nn.Module):  # GraniteMoeMoE
    returns_tuple = True

    def __init__(self):
        super().__init__()
        self.activation = nn.SiLU()
        self.input_linear = ParallelExperts(E, DIM, 2 * FFN)
        self.output_linear = ParallelExperts(E, FFN, DIM)
        self.router = TopKGating()

    def forward(self, layer_input):
        bsz, length, emb_size = layer_input.size()
        layer_input = layer_input.reshape(-1, emb_size)
        _, batch_index, batch_gates, expert_size, router_logits = self.router(layer_input)
        gate, up = self.input_linear(layer_input[batch_index], expert_size).chunk(2, dim=-1)
        out = self.output_linear(self.activation(gate) * up, expert_size) * batch_gates[:, None]
        out = torch.zeros((bsz * length, DIM), dtype=out.dtype).index_add(0, batch_index, out).view(bsz, length, DIM)
        return (out, router_logits) if self.returns_tuple else out


class GraniteBlockV5(GraniteBlock):  # transformers 5.0 - 5.12 returns only the hidden states
    returns_tuple = False


class MLP(nn.Module):  # Qwen2MoeMLP / Qwen3MoeMLP
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(DIM, FFN, bias=False)
        self.up_proj = nn.Linear(DIM, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, DIM, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Top2MLP(nn.Module):  # MixtralBlockSparseTop2MLP
    def __init__(self):
        super().__init__()
        self.w1, self.w3 = nn.Linear(DIM, FFN, bias=False), nn.Linear(DIM, FFN, bias=False)
        self.w2 = nn.Linear(FFN, DIM, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.w2(self.act_fn(self.w1(x)) * self.w3(x))


class ModuleListBlock(nn.Module):  # Mixtral / Qwen2Moe / Qwen3Moe SparseMoeBlock, transformers 4.x
    def __init__(self, mlp=MLP, norm_topk_prob=None, shared=False):
        super().__init__()
        self.top_k, self.num_experts = TOP_K, E
        if norm_topk_prob is not None:
            self.norm_topk_prob = norm_topk_prob
        self.gate = nn.Linear(DIM, E, bias=False)
        self.experts = nn.ModuleList([mlp() for _ in range(E)])
        if shared:
            self.shared_expert, self.shared_expert_gate = MLP(), nn.Linear(DIM, 1, bias=False)

    def forward(self, hidden_states):
        shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, DIM)
        router_logits = self.gate(hidden_states)
        weights, selected = torch.topk(F.softmax(router_logits, dim=1, dtype=torch.float), self.top_k, dim=-1)
        if getattr(self, "norm_topk_prob", True):
            weights /= weights.sum(dim=-1, keepdim=True)
        weights = weights.to(hidden_states.dtype)
        out = torch.zeros_like(hidden_states)
        mask = F.one_hot(selected, num_classes=E).permute(2, 1, 0)
        for e in range(E):
            idx, top_x = torch.where(mask[e])
            out.index_add_(0, top_x, self.experts[e](hidden_states[top_x]) * weights[top_x, idx, None])
        if hasattr(self, "shared_expert"):
            out = out + F.sigmoid(self.shared_expert_gate(hidden_states)) * self.shared_expert(hidden_states)
        return out.reshape(shape), router_logits


class Experts3D(nn.Module):  # GraniteMoeExperts / MixtralExperts / Qwen3MoeExperts, transformers 5.x
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * FFN, DIM) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(E, DIM, FFN) * 0.05)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(E):
            token, slot = torch.where(top_k_index == e)
            gate, up = F.linear(hidden_states[token], self.gate_up_proj[e]).chunk(2, dim=-1)
            h = F.linear(self.act_fn(gate) * up, self.down_proj[e])
            out.index_add_(0, token, h * top_k_weights[token, slot, None])
        return out


class BlockV5(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(E, DIM) * 0.1)
        self.experts = Experts3D()

    def forward(self, x):
        flat = x.reshape(-1, DIM)
        top, idx = F.linear(flat, self.weight).float().topk(TOP_K, dim=-1)
        return self.experts(flat, idx, torch.softmax(top, -1).to(x.dtype)).view(x.shape)


BLOCKS = {
    "granite_4x": GraniteBlock,
    "granite_5.0": GraniteBlockV5,
    "mixtral_4x": lambda: ModuleListBlock(Top2MLP),
    "qwen2_4x": lambda: ModuleListBlock(norm_topk_prob=False, shared=True),
    "qwen3_4x": lambda: ModuleListBlock(norm_topk_prob=True),
    "hf_5x": BlockV5,
}


class Layer(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.attn = nn.Linear(DIM, DIM, bias=False)
        self.mlp = block

    def forward(self, x, **_kw):
        x = x + self.attn(x)
        y = self.mlp(x)
        return x + (y[0] if isinstance(y, tuple) else y)


class Model(nn.Module):
    def __init__(self, make_block, n_layers=2, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = nn.Module()
        self.model.embed = nn.Embedding(32, DIM)
        self.model.layers = nn.ModuleList([Layer(make_block()) for _ in range(n_layers)])

    def generate(self, input_ids, max_new_tokens=4, **_kw):
        return torch.cat([input_ids, torch.randint(0, 32, (input_ids.shape[0], max_new_tokens))], dim=1)

    def forward(self, input_ids, **_kw):
        h = self.model.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return h


class Tok:
    bos_token_id = 1


def _compress(model, **kw):
    kw = {"rank": 16, "group_size": 32, "n_dreams": 4, "seq_len": 24, "include_moe": True, **kw}
    return dream_subspace.compress_dreamsplit(model, Tok(), **kw)


def _packed_experts(model):
    return [m for m in model.modules() if isinstance(m, SharedCoreMoEExperts)]


@pytest.mark.parametrize("name", BLOCKS)
@torch.no_grad()
def test_float_replacement_reproduces_the_original_block(name):
    layer = Layer(BLOCKS[name]())
    original = copy.deepcopy(layer.mlp)
    assert list(moe.find_moe_experts(layer)) == ["mlp.experts"]
    x = torch.randn(3, 7, DIM)
    a, b = original(x), layer.mlp(x)
    assert type(a) is type(b)  # tuple in transformers 4.x, tensor in 5.x
    for t, u in zip(a, b) if isinstance(a, tuple) else [(a, b)]:
        assert torch.allclose(t, u, atol=1e-5)


@pytest.mark.parametrize("name", BLOCKS)
@torch.no_grad()
def test_compressed_model_end_to_end(name, tmp_path, moe_cpu):
    make = BLOCKS[name]
    model = Model(make)
    ids = torch.randint(0, 32, (2, 9))
    y_float = model(ids)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing may be skipped
        _compress(model)
    banks = _packed_experts(model)
    assert len(banks) == 2 and not any(p.ndim == 3 for p in model.parameters())
    assert all(b.gate_up.U_shared.shape == (DIM, 16) and b.down.U_shared.shape == (FFN, 16) for b in banks)

    y = model(ids)  # 18 tokens x top-2: fused kernel
    assert len(moe_cpu.kernel.launches) == 4  # gate+up and down, 2 layers
    assert _rel(y, y_float) < 0.5

    # The packed model computes exactly what the float block computes with the dequantized weights
    dense = copy.deepcopy(model)
    for layer in dense.model.layers:
        ex = layer.mlp.experts
        layer.mlp.experts = moe._FloatExperts(ex.gate_up.dequantize(), ex.down.dequantize(), ex.act_fn)
    assert _rel(y, dense(ids)) < 1e-4
    for b in banks:
        b.gate_up.use_triton = b.down.use_triton = False
    assert _rel(model(ids), y) < 1e-4

    # Checkpoint
    path = tmp_path / "moe.pt"
    dream_subspace.save_packed_2bit(model, path)
    payload = torch.load(path, weights_only=True)
    assert payload["format"] == "dreamsplit_2bit_v2" and len(payload["moe_meta"]) == 2
    loaded = dream_subspace.load_packed_2bit(Model(make, seed=1), path)
    assert set(loaded.state_dict()) == set(model.state_dict())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in loaded.state_dict().items())
    out_types = [type(m.model.layers[0].mlp(torch.randn(1, 2, DIM))) for m in (loaded, Model(make))]
    assert out_types[0] is out_types[1]
    assert torch.equal(loaded(ids), y)


@torch.no_grad()
def test_checkpoint_is_much_smaller_than_fp16(tmp_path):
    W = torch.randn(16, 512, 256) * 0.02
    bank = RealPacked2BitSharedCoreMoE.from_float(W, torch.eye(256), rank=32)
    torch.save({"w": W.half()}, tmp_path / "fp16.pt")
    torch.save(bank.state_dict(), tmp_path / "packed.pt")
    assert (tmp_path / "fp16.pt").stat().st_size > 3.5 * (tmp_path / "packed.pt").stat().st_size


@pytest.mark.parametrize("name", ["granite_4x", "qwen3_4x", "hf_5x"])
@torch.no_grad()
def test_experts_without_tokens_are_packed_safely(name):
    """A router that never selects experts 2.. must not degrade or break their quantization."""
    model = Model(BLOCKS[name], n_layers=1)
    block = model.model.layers[0].mlp
    ids = torch.randint(0, 32, (2, 9))
    router = {"granite_4x": lambda: block.router.layer.weight, "qwen3_4x": lambda: block.gate.weight, "hf_5x": lambda: block.weight}[name]()
    x = model.model.embed.weight + model.model.layers[0].attn(model.model.embed.weight)
    # Least squares: experts 0 and 1 win for every possible token, 2.. always lose
    target = torch.full((32, E), -20.0)
    target[:, :2] = 20.0
    router.copy_(torch.linalg.lstsq(x, target).solution.T)
    float_experts = copy.deepcopy(moe.find_moe_experts(copy.deepcopy(model.model.layers[0]))["mlp.experts"])
    hits = []
    _compress(model)
    packed = _packed_experts(model)[0]
    handle = packed.register_forward_pre_hook(lambda _m, args: hits.append(args[1].unique().tolist()))
    y = model(ids)
    handle.remove()
    assert hits == [[0, 1]] and torch.isfinite(y).all()

    probe = x[torch.randint(0, 32, (64,))]
    W, W_hat = float_experts.gate_up_proj, packed.gate_up.dequantize()
    errors = [_rel(probe @ W_hat[e].T, probe @ W[e].T) for e in range(E)]
    assert max(errors[2:]) < 1.5 * max(errors[:2]), errors  # starved experts are as good as the routed ones
    ids_all = torch.arange(E).view(3, 2)
    assert torch.isfinite(packed(probe[:3], ids_all, torch.full((3, 2), 0.5))).all()


@torch.no_grad()
def test_lookalike_blocks_are_left_alone():
    class ScaledExperts(Experts3D):
        def forward(self, *args):
            return 2.0 * super().forward(*args)

    model = Model(BlockV5, n_layers=1)
    model.model.layers[0].mlp.experts = ScaledExperts()
    before = copy.deepcopy(model.model.layers[0].mlp.state_dict())
    with pytest.warns(UserWarning) as record:
        _compress(model)
    messages = [str(w.message) for w in record]
    assert any("computes something else" in m for m in messages)
    assert any("not supported by `include_moe=True`" in m for m in messages)
    after = model.model.layers[0].mlp.state_dict()
    assert not _packed_experts(model) and all(torch.equal(after[k], v) for k, v in before.items())

    class BiasedMLP(MLP):
        def __init__(self):
            super().__init__()
            self.up_proj = nn.Linear(DIM, FFN, bias=True)

    assert not moe.find_moe_experts(Layer(ModuleListBlock(BiasedMLP)))


@torch.no_grad()
def test_include_moe_is_opt_in():
    model = Model(GraniteBlock, n_layers=1)
    with pytest.warns(UserWarning, match="Pass `include_moe=True`"):
        _compress(model, include_moe=False)
    assert isinstance(model.model.layers[0].mlp, GraniteBlock) and not _packed_experts(model)
    with pytest.raises(ValueError, match="multiple of 16"):
        _compress(Model(GraniteBlock), group_size=24)


@torch.no_grad()
def test_router_linear_is_never_packed():
    """With 64 or more experts, a ModuleList block's `gate` is as large as an ordinary projection."""
    model = Model(BLOCKS["qwen3_4x"], n_layers=1)
    _compress(model, min_dim=2)
    assert type(model.model.layers[0].mlp.gate) is nn.Linear
    assert isinstance(model.model.layers[0].attn, dream_subspace.RealPacked2BitLinear)


# --- torch.compile --------------------------------------------------------------------------------


@needs_custom_op
@pytest.mark.parametrize("name", BLOCKS)
@pytest.mark.parametrize("n_tokens", [1, 200])
@torch.no_grad()
def test_packed_block_compiles_to_two_custom_ops(name, n_tokens, fresh_compiler):
    block = Model(BLOCKS[name], n_layers=1)
    _compress(block)
    block = block.model.layers[0].mlp
    x = torch.randn(1, n_tokens, DIM)
    seen = []

    def backend(gm, _inputs):
        seen.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm

    def first(y):
        return y[0] if isinstance(y, tuple) else y

    y = first(block(x))
    assert torch.allclose(first(torch.compile(block, backend=backend, fullgraph=True)(x)), y, atol=1e-5)
    assert sum("moe_2bit_shared_core" in s for s in seen) == 2
    # aot_eager also runs the fake kernel
    assert torch.allclose(first(torch.compile(block, backend="aot_eager", fullgraph=True)(x)), y, atol=1e-5)


@needs_custom_op
def test_hf_granite_compiled_decode():
    """Real `GraniteMoeForCausalLM`: compress, reload, compiled StaticCache decode; see moe_decode_check.py."""
    script = Path(__file__).with_name("moe_decode_check.py")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300, env=env)
    assert run.returncode == 0 and "ALL CHECKS PASSED" in run.stdout, run.stdout + run.stderr


# --- real hardware --------------------------------------------------------------------------------

real_triton = pytest.mark.skipif(not (tk.TRITON_AVAILABLE and torch.cuda.is_available()), reason="needs CUDA + Triton")


@real_triton
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "E,d_out,d_in,rank,M,top_k,per_expert,weighted",
    [
        (40, 1024, 2048, 64, 1, 8, False, False),
        (40, 2048, 512, 64, 1, 8, True, True),
        (32, 1024, 1024, 64, 16, 8, False, True),
        (8, 130, 130, 5, 3, 2, True, False),
        (8, 256, 256, 8, 40, 1, False, False),
    ],
)
@torch.no_grad()
def test_real_triton_moe_parity(dtype, E, d_out, d_in, rank, M, top_k, per_expert, weighted):
    bank = _make_bank(E, d_out, d_in, rank)[0].cuda()
    x = torch.randn((M, top_k, d_in) if per_expert else (M, d_in), device="cuda", dtype=dtype)
    ids = _routing(M, top_k, E).cuda()
    w = torch.rand(M, top_k, device="cuda", dtype=dtype) if weighted else None
    assert tk.can_use_triton_moe(x, ids, bank.W_q)
    args = (x, bank.project(x), ids, *_bank_args(bank), w, 64)
    ref = tk._rowwise_moe(*args)
    assert _rel(bank.route(x, ids, w), ref) < 5e-3
    assert _rel(bank.route(x, ids.int(), w), ref) < 5e-3
    for block_n in (32, 64, 128):
        assert _rel(tk._launch_moe(*args, block_n=block_n), ref) < 5e-3


@real_triton
@pytest.mark.parametrize("name", ["granite_4x", "qwen2_4x", "hf_5x"])
@torch.no_grad()
def test_real_triton_moe_compiles_with_cuda_graphs(name, fresh_compiler):
    model = Model(BLOCKS[name], n_layers=1)
    _compress(model)
    block = model.model.layers[0].mlp.half().cuda()
    compiled = torch.compile(block, mode="reduce-overhead", fullgraph=True)
    for n_tokens in (1, 100):  # 200 routed rows: the custom op still launches Triton, no host sync
        x = torch.randn(1, n_tokens, DIM, device="cuda", dtype=torch.float16)
        ref = block(x)
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            y = compiled(x)
        y, ref = (t[0] if isinstance(t, tuple) else t for t in (y, ref))
        assert _rel(y, ref) < 1e-2
