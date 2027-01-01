"""CPU tests for the v0.3.2 fused 2-bit kernel, its coalesced layout, the shared-basis caches and torch.compile.

`triton_cpu` replaces the `tl` namespace and the jitted kernel with a small torch-backed emulator that
executes the *real* kernel function once per program of the launch grid. It checks indexing, masking,
int32 unpacking, core fusion and Split-K; it does not check Triton compilation or GPU performance.
"""
import copy
import gc
import inspect
import itertools
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import dream_subspace.split as split_mod
import dream_subspace.triton_kernel as tk
from dream_subspace.split import (
    RealPacked2BitLinear,
    SharedInt8Basis,
    load_dreamsplit_2bit,
    prepare_for_triton,
    save_dreamsplit_2bit,
)

LAYOUT_BUFFERS = ("qweight", "scales", "zeros", "A_q")


class _Ptr:
    """Typed pointer into a contiguous tensor; `+` moves it by element offsets, as in Triton."""

    def __init__(self, tensor, offset=0):
        assert tensor.is_contiguous()
        self.flat, self.offset = tensor.view(-1), offset
        self.dtype = types.SimpleNamespace(element_ty=tensor.dtype)

    def __add__(self, offset):
        return _Ptr(self.flat, self.offset + offset)


class _FakeTL:
    float32, int32 = torch.float32, torch.int32
    static_range = staticmethod(range)

    def __init__(self):
        self.pid = (0, 0, 0)
        self.loads = {}  # storage pointer -> elements actually read
        self.strided = []  # block loads whose addresses are not consecutive

    def program_id(self, axis):
        return self.pid[axis]

    @staticmethod
    def arange(start, end):
        n = end - start
        assert n > 0 and n & (n - 1) == 0, "Triton block sizes must be powers of two"
        return torch.arange(start, end, dtype=torch.int32)

    @staticmethod
    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=dtype)

    @staticmethod
    def _resolve(ptr, mask):
        offset = torch.as_tensor(ptr.offset)
        offset, mask = torch.broadcast_tensors(offset, torch.as_tensor(True if mask is None else mask))
        active = offset[mask].long()
        assert active.numel() == 0 or (0 <= active.min() and active.max() < ptr.flat.numel()), "out of bounds"
        return offset, mask, active

    def load(self, ptr, mask=None, other=0):
        offset, mask, active = self._resolve(ptr, mask)
        key = ptr.flat.data_ptr()
        self.loads[key] = self.loads.get(key, 0) + active.numel()
        if offset.ndim and not (offset.diff() == 1).all():
            self.strided.append(key)
        out = torch.full(offset.shape, other, dtype=ptr.flat.dtype)
        out[mask] = ptr.flat[active]
        return out

    def store(self, ptr, value, mask):
        _, mask, active = self._resolve(ptr, mask)
        assert value.dtype == ptr.flat.dtype
        ptr.flat[active] = value[mask]


class _FakeKernel:
    def __init__(self, fn, tl):
        self.fn, self.tl, self.launches = fn, tl, []
        self.params = set(inspect.signature(fn).parameters)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            meta = {k: v for k, v in kwargs.items() if k in self.params}
            assert set(kwargs) - set(meta) <= {"num_warps"}
            self.launches.append((grid, meta))
            args = [_Ptr(a) if torch.is_tensor(a) else a for a in args]
            for pid in itertools.product(*map(range, grid)):
                self.tl.pid = pid
                self.fn(*args, **meta)

        return launch


@pytest.fixture
def triton_cpu(monkeypatch):
    tl = _FakeTL()
    env = types.SimpleNamespace(tl=tl, gemv=_FakeKernel(tk._fused_2bit_gemv, tl))
    monkeypatch.setattr(tk, "tl", tl)
    monkeypatch.setattr(tk, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(tk, "_fused_2bit_gemv_kernel", env.gemv)
    # Same dispatch rules as on CUDA, minus the device checks
    monkeypatch.setattr(split_mod, "supports_triton_layout", lambda qw, gs: gs % 4 == 0)
    monkeypatch.setattr(
        split_mod,
        "can_use_triton_2bit",
        lambda x, qw, gs: not (torch.is_grad_enabled() and x.requires_grad)
        and x.numel() // x.shape[-1] <= tk.MAX_TRITON_ROWS,
    )
    return env


@pytest.fixture
def count_projections(monkeypatch):
    """Number of `x @ U` products computed (cache hits excluded)."""
    calls = []
    original = SharedInt8Basis.basis_fp
    monkeypatch.setattr(SharedInt8Basis, "basis_fp", lambda self, dtype: calls.append(1) or original(self, dtype))
    return calls


def _make_layer(d_out, d_in, gs=64, rank=8, bias=False, core=True, basis=None, use_triton=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_g = (d_in + gs - 1) // gs
    if core and basis is None:
        basis = SharedInt8Basis(torch.linalg.qr(torch.randn(d_in, rank, generator=g))[0])
    return RealPacked2BitLinear(
        d_out,
        d_in,
        torch.rand(d_out, n_g, generator=g) * 0.05 + 0.01,
        torch.rand(d_out, n_g, generator=g) * 3.0,
        torch.randint(0, 4, (d_out, d_in), dtype=torch.uint8, generator=g),
        bias=torch.randn(d_out, generator=g) if bias else None,
        A_fp=torch.randn(d_out, rank, generator=g) * 0.05 if core else None,
        shared_basis=basis if core else None,
        group_size=gs,
        use_triton=use_triton,
    )


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _reference(layer, x):
    """FP32 output of the pure-PyTorch path."""
    ref = copy.deepcopy(layer)
    ref.use_triton = False
    return ref(x.float())


def _buffers(layer):
    return {k: v.clone() for k, v in layer.state_dict().items()}


# --- coalesced layout -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "d_out,d_in,gs", [(256, 2048, 64), (24, 130, 64), (130, 300, 32), (16, 288, 96), (16, 96, 12), (8, 40, 256)]
)
def test_layout_roundtrip_is_exact(d_out, d_in, gs):
    layer = _make_layer(d_out, d_in, gs)
    row_major = {n: getattr(layer, n) for n in LAYOUT_BUFFERS}
    t = tk.to_triton_layout(**row_major, group_size=gs)
    d_pad = -(-d_out // tk.ROW_ALIGN) * tk.ROW_ALIGN
    assert all(v.is_contiguous() and v.shape[1] == d_pad for v in t.values())
    assert t["qweight"].dtype == (torch.int32 if gs % 16 == 0 else torch.uint8)
    back = tk.from_triton_layout(**t, d_out=d_out, d_in=d_in)
    for name, v in row_major.items():
        assert torch.equal(back[name], v) and back[name].dtype == v.dtype

    # A misaligned row-major source (e.g. a memory-mapped checkpoint) must convert as well
    qw = row_major["qweight"]
    shifted = torch.cat([torch.zeros(1, dtype=torch.uint8), qw.flatten()])[1:].view_as(qw)
    assert torch.equal(tk.to_triton_layout(**{**row_major, "qweight": shifted}, group_size=gs)["qweight"], t["qweight"])


def test_int32_words_match_codes_including_sign_bit():
    codes = torch.randint(0, 4, (32, 64), dtype=torch.uint8)
    codes[:, 15::16] = 3  # code 15 occupies the sign bit of the word
    layer = RealPacked2BitLinear(32, 64, torch.ones(32, 1), torch.zeros(32, 1), codes)
    words = tk.to_triton_layout(layer.qweight, layer.scales, layer.zeros, None, 64)["qweight"]
    assert words.shape == (4, 128) and (words[:, :32] < 0).all()
    unpacked = (words[:, :, None] >> (torch.arange(16, dtype=torch.int32) * 2)) & 3  # (word, row, lane)
    assert torch.equal(unpacked.permute(1, 0, 2).reshape(128, 64)[:32], codes.int())


@torch.no_grad()
def test_conversion_replaces_buffers_without_duplicating_memory(triton_cpu):
    layer = _make_layer(256, 2048, rank=64, bias=True)
    before, expected = {n: weakref.ref(getattr(layer, n)) for n in LAYOUT_BUFFERS}, _buffers(layer)
    n_bytes = sum(b.nbytes for b in layer.buffers())
    y = layer(torch.randn(1, 2048))
    gc.collect()
    assert layer._triton_layout and layer.qweight.shape == (2048 // 16, 256)
    assert all(ref() is None for ref in before.values())  # row-major copies are gone
    assert sum(b.nbytes for b in layer.buffers()) == n_bytes  # d_out is a multiple of ROW_ALIGN: no padding

    # Everything the layer holds beyond its buffers: U in the dtype of x, and the last z
    extra = [v for m in layer.modules() for v in vars(m).values() if torch.is_tensor(v)]
    assert [tuple(v.shape) for v in extra] == [(64, 2048)]

    state = layer.state_dict()
    assert set(state) == set(expected) and all(torch.equal(state[k], v) for k, v in expected.items())
    assert layer._triton_layout and y.shape == (1, 256)


@torch.no_grad()
def test_converted_layer_reloads_and_serves_the_pytorch_path(triton_cpu):
    layer, other = _make_layer(40, 300, bias=True), _make_layer(40, 300, bias=True, seed=7)
    x, x_prefill = torch.randn(1, 300), torch.randn(2, 12, 300)
    layer(x)
    assert layer._triton_layout
    dense = copy.deepcopy(layer).unpack_residual(torch.float32)
    assert torch.equal(dense, _make_layer(40, 300, bias=True).unpack_residual(torch.float32))

    launches = len(triton_cpu.gemv.launches)
    row_major = _make_layer(40, 300, bias=True, use_triton=False)
    assert torch.equal(layer(x_prefill), row_major(x_prefill))  # M = 24 > 16: dense path
    assert len(triton_cpu.gemv.launches) == launches

    layer.load_state_dict(other.state_dict(), strict=True)
    assert not layer._triton_layout
    assert _rel(layer(x), _reference(other, x)) < 1e-4 and layer._triton_layout


def test_first_call_in_inference_mode_leaves_normal_tensors(triton_cpu):
    layer = _make_layer(32, 128)
    with torch.inference_mode():
        layer(torch.randn(1, 128))
    assert layer._triton_layout and not any(b.is_inference() for b in layer.buffers())
    assert not layer.shared_basis._u_fp.is_inference()
    x = torch.randn(1, 128, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad is not None


# --- kernel math ----------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "d_out,d_in,gs,rank,bias,core,m",
    [
        (64, 256, 64, 8, True, True, 1),
        (64, 256, 64, 8, False, False, 1),
        (24, 512, 128, 100, False, True, 1),  # rank is not a multiple of the unroll factor
        (128, 130, 64, 8, True, True, 4),  # 33 bytes per row, partial last byte
        (20, 516, 64, 8, True, True, 1),  # d_out not a multiple of BLOCK_N
        (16, 300, 64, 5, False, True, 16),  # odd rank, partial last group
        (16, 200, 32, 4, True, True, 2),
        (16, 288, 96, 4, False, True, 1),  # group size is not a power of two
        (16, 96, 12, 4, False, True, 1),  # group smaller than one int32 word: uint8 words
        (8, 40, 256, 4, False, True, 1),  # single group larger than the row
        (260, 128, 64, 4, True, True, 1),  # several programs, the last one partially masked
    ],
)
@torch.no_grad()
def test_fused_kernel_matches_pytorch(triton_cpu, count_projections, dtype, d_out, d_in, gs, rank, bias, core, m):
    layer = _make_layer(d_out, d_in, gs, rank, bias, core)
    x = torch.randn(1, m, d_in, generator=torch.Generator().manual_seed(1)).to(dtype)
    y = layer(x)
    assert len(triton_cpu.gemv.launches) == 1  # residual, core and bias share ONE launch
    assert len(count_projections) == int(core)
    assert y.shape == (1, m, d_out) and y.dtype == dtype
    # z is computed in the dtype of x, exactly as on the PyTorch path; BF16 has only 8 bits of precision
    assert _rel(y, _reference(layer, x)) < (1e-2 if dtype == torch.bfloat16 else 5e-3)
    assert not triton_cpu.tl.strided  # every block load reads consecutive addresses


@torch.no_grad()
def test_each_weight_buffer_is_read_exactly_once(triton_cpu):
    layer = _make_layer(128, 512, rank=16)
    layer(torch.randn(1, 512))
    for name in LAYOUT_BUFFERS:  # one load per (row, group) and one per 16 weights
        buf = getattr(layer, name)
        assert triton_cpu.tl.loads[buf.data_ptr()] == buf.numel()


@torch.no_grad()
def test_block_n_and_split_k_overrides_match(triton_cpu):
    for d_in in (1024, 1000, 130):
        layer = _make_layer(200, d_in, bias=True)
        x = torch.randn(1, d_in).half()
        y_ref = _reference(layer, x)
        layer(x)  # converts the layout
        z = layer.shared_basis.project_x(x)
        args = (x, layer.qweight, layer.scales, layer.zeros, 200, 64, layer.bias, z, layer.A_q, layer.A_s)
        for block_n, split_k in [(32, 1), (64, 1), (128, 1), (None, 2), (None, 3), (128, 64)]:
            y = tk.triton_2bit_linear(*args, block_n=block_n, split_k=split_k)
            assert y.dtype == torch.float16
            assert _rel(y, y_ref) < 5e-3  # core and bias counted once, no group skipped or repeated


def test_plan_defaults_and_group_coverage():
    for d_out, block_n in [(256, 32), (2048, 32), (11008, 64), (14336, 64)]:
        plan = tk._plan_gemv(d_out, 32, 64)
        assert plan.split_k == 1 and plan.block_n == block_n and plan.grid_n * block_n >= d_out
    for n_groups, split_k in itertools.product((1, 3, 32, 172), (1, 2, 3, 8, 500)):
        plan = tk._plan_gemv(256, n_groups, 64, split_k=split_k)
        starts = [s * plan.groups_per_split for s in range(plan.split_k)]
        covered = [g for s in starts for g in range(s, min(s + plan.groups_per_split, n_groups))]
        assert covered == list(range(n_groups)) and starts[-1] < n_groups  # no empty program
    with pytest.raises(ValueError):
        tk._plan_gemv(256, 32, 64, block_n=16)


def test_row_major_buffers_are_rejected(triton_cpu):
    layer = _make_layer(32, 128, core=False)
    with pytest.raises(ValueError, match="coalesced layout"):
        tk.triton_2bit_linear(torch.randn(1, 128), layer.qweight, layer.scales, layer.zeros, 32, 64)


# --- shared basis caches --------------------------------------------------------------------------


@torch.no_grad()
def test_co_input_projections_share_one_basis_projection(triton_cpu, count_projections):
    q = _make_layer(64, 256)
    k = _make_layer(32, 256, basis=q.shared_basis, seed=1)
    v = _make_layer(32, 256, basis=q.shared_basis, seed=2)
    for step in range(3):
        x = torch.randn(1, 1, 256)
        outs = [layer(x) for layer in (q, k, v)]
        assert len(count_projections) == step + 1
        n = len(count_projections)
        for layer, y in zip((q, k, v), outs):
            assert _rel(y, _reference(layer, x)) < 1e-4
        del count_projections[n:]


@torch.no_grad()
def test_dequantized_basis_is_cached_and_invalidated():
    sb = SharedInt8Basis(torch.randn(64, 8))

    def fresh(dtype):
        return (sb.U_q.to(dtype) * sb.U_s.to(dtype)).T

    u = sb.basis_fp(torch.float16)
    assert u.shape == (8, 64) and u.dtype == torch.float16 and u.is_contiguous()
    assert sb.basis_fp(torch.float16) is u and torch.equal(u, fresh(torch.float16))
    u32 = sb.basis_fp(torch.float32)  # dtype change
    assert u32.dtype == torch.float32 and torch.equal(u32, fresh(torch.float32))

    sb.U_q[0] += 1  # in-place edits
    assert torch.equal(sb.basis_fp(torch.float32), fresh(torch.float32)) and sb.basis_fp(torch.float32) is not u32
    sb.U_s.mul_(2.0)
    assert torch.equal(sb.basis_fp(torch.float32), fresh(torch.float32))
    sb.U_q = sb.U_q.flip(0)  # replaced buffer
    assert torch.equal(sb.basis_fp(torch.float32), fresh(torch.float32))

    sb.load_state_dict(SharedInt8Basis(torch.randn(64, 8)).state_dict())
    assert sb._u_fp is None and torch.equal(sb.basis_fp(torch.float32), fresh(torch.float32))
    sb.to("cpu")
    assert sb._u_fp is None
    sb.basis_fp(torch.float32)
    assert set(sb.state_dict()) == {"U_q", "U_s"} and len(list(sb.buffers())) == 2


@torch.no_grad()
def test_cache_hits_only_for_same_unmodified_tensor():
    sb = SharedInt8Basis(torch.randn(64, 8))
    u = (sb.U_q.float() * sb.U_s.float()).T.contiguous()
    x = torch.randn(2, 64)
    z = sb.project_x(x)
    assert sb.project_x(x) is z

    twin = x.view(2, 64)  # equal data_ptr, shape and dtype, but a different tensor object
    assert twin.data_ptr() == x.data_ptr() and sb.project_x(twin) is not z

    z = sb.project_x(x)
    x[0].mul_(3.0)  # in-place edit through a view bumps the shared version counter
    z_new = sb.project_x(x)
    assert z_new is not z and torch.equal(z_new, nn.functional.linear(x, u))

    x.data = torch.randn(2, 64)
    assert torch.equal(sb.project_x(x), nn.functional.linear(x, u))

    sb.project_x(x).zero_()  # a caller corrupting the returned tensor must not poison the cache
    assert sb.project_x(x).abs().sum() > 0


@torch.no_grad()
def test_cache_survives_allocator_address_reuse():
    sb = SharedInt8Basis(torch.randn(64, 8))
    u = (sb.U_q.float() * sb.U_s.float()).T.contiguous()
    buf = torch.empty(4, 64)
    for i in range(50):
        x = torch.from_numpy(buf.numpy())  # new tensor object at the same address, version 0
        buf.numpy()[:] = i + 1.0  # written behind autograd's back
        assert x.data_ptr() == buf.data_ptr()
        assert torch.equal(sb.project_x(x), nn.functional.linear(x, u))
        del x


@torch.no_grad()
def test_cache_does_not_keep_input_alive_and_tracks_basis_changes():
    sb = SharedInt8Basis(torch.randn(64, 8))
    x = torch.randn(2, 64)
    alive = weakref.ref(x)
    sb.project_x(x)
    del x
    gc.collect()
    assert alive() is None

    x = torch.randn(2, 64)
    z = sb.project_x(x)
    sb.U_s.mul_(2.0)
    assert torch.allclose(sb.project_x(x), 2 * z)


def test_caches_under_grad_and_inference_mode():
    sb = SharedInt8Basis(torch.randn(64, 8))
    with torch.inference_mode():
        sb.project_x(torch.randn(2, 64))
    assert sb._cache is None
    x = torch.randn(2, 64, requires_grad=True)
    sb.project_x(x).sum().backward()  # reuses the U built under inference mode
    assert sb._cache is None
    assert torch.allclose(x.grad[0], (sb.U_q.float() * sb.U_s.float()).sum(1), atol=1e-6)


@torch.no_grad()
def test_cached_basis_can_be_copied_and_leaves_state_dict_unchanged():
    sb = SharedInt8Basis(torch.randn(64, 8))
    x = torch.randn(2, 64)
    z = sb.project_x(x)
    clone = copy.deepcopy(sb)
    assert clone._cache is None and clone._u_fp is None and torch.equal(clone.project_x(x), z)
    assert set(sb.state_dict()) == {"U_q", "U_s"}


# --- dispatch and checkpoints ---------------------------------------------------------------------


def test_autograd_guard_uses_differentiable_path(triton_cpu):
    layer = _make_layer(32, 128, bias=True)
    ref = _make_layer(32, 128, bias=True, use_triton=False)
    x = torch.randn(2, 128, requires_grad=True)
    layer(x).sum().backward()
    assert not triton_cpu.gemv.launches

    x_ref = x.detach().clone().requires_grad_(True)
    ref(x_ref).sum().backward()
    assert torch.equal(x.grad, x_ref.grad)


def test_can_use_triton_guards(monkeypatch):
    def fake_x(m=1, dtype=torch.float16, requires_grad=False, is_cuda=True):
        return types.SimpleNamespace(
            is_cuda=is_cuda, requires_grad=requires_grad, dtype=dtype, shape=(1, m, 64), ndim=3, numel=lambda: m * 64
        )

    qw = types.SimpleNamespace(is_cuda=True)
    monkeypatch.setattr(tk, "TRITON_AVAILABLE", False)
    assert not tk.can_use_triton_2bit(fake_x(), qw, 64) and not tk.supports_triton_layout(qw, 64)
    monkeypatch.setattr(tk, "TRITON_AVAILABLE", True)
    assert tk.can_use_triton_2bit(fake_x(), qw, 64) and tk.supports_triton_layout(qw, 64)
    assert tk.can_use_triton_2bit(fake_x(m=16), qw, 64)
    assert not tk.can_use_triton_2bit(fake_x(m=17), qw, 64)
    assert not tk.can_use_triton_2bit(fake_x(), qw, 30)
    assert not tk.can_use_triton_2bit(fake_x(is_cuda=False), qw, 64)
    assert not tk.can_use_triton_2bit(fake_x(dtype=torch.float64), qw, 64)
    assert not tk.can_use_triton_2bit(fake_x(requires_grad=True), qw, 64)
    with torch.no_grad():
        assert tk.can_use_triton_2bit(fake_x(requires_grad=True), qw, 64)


@torch.no_grad()
def test_v1_checkpoint_layout_roundtrip_feeds_fused_kernel(tmp_path, triton_cpu, count_projections):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(256, 64, bias=True)
            self.k = nn.Linear(256, 32, bias=False)

        def forward(self, x):
            return torch.cat([self.q(x), self.k(x)], dim=-1)

    src = Block()
    src.q = _make_layer(64, 256, bias=True)
    src.k = _make_layer(32, 256, basis=src.q.shared_basis, seed=1)
    expected = _buffers(src)
    x = torch.randn(1, 256)
    y = src(x)  # also converts the layout and fills the caches; none of it may leak into the checkpoint
    assert src.q._triton_layout and src.k._triton_layout
    path = tmp_path / "ckpt.pt"
    save_dreamsplit_2bit(src, path)

    # Exact on-disk layout of v0.2.x / v0.3.1 checkpoints
    payload = torch.load(path, weights_only=True)
    assert payload["format"] == "dreamsplit_2bit_v1"
    assert payload["packed_meta"]["k"] == {
        "d_out": 32, "d_in": 256, "group_size": 64, "has_bias": False, "basis_id": "b0", "rank": 8
    }
    state = payload["state_dict"]
    assert list(state) == list(expected)
    assert all(state[k].dtype == v.dtype and torch.equal(state[k], v) for k, v in expected.items())
    assert state["q.qweight"].dtype == torch.uint8 and state["q.qweight"].shape == (64, 64)

    dst = load_dreamsplit_2bit(Block(), path)
    assert dst.q.shared_basis is dst.k.shared_basis
    del count_projections[:]
    assert torch.equal(dst(x), y)
    assert len(count_projections) == 1


# --- torch.compile --------------------------------------------------------------------------------


@torch.no_grad()
def test_forward_compiles_without_graph_breaks():
    layer = _make_layer(32, 128, bias=True)
    x = torch.randn(1, 1, 128)
    expected = layer(x)
    assert layer.shared_basis._cache is not None  # a warm eager cache must not reach the graph
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    assert torch.allclose(compiled(x), expected, atol=1e-5)
    x2 = torch.randn(1, 1, 128)
    assert torch.allclose(compiled(x2), layer(x2), atol=1e-5)


@pytest.fixture
def traceable_triton(monkeypatch):
    """Trace the CUDA branch on CPU; at run time the custom op falls back to its PyTorch reference."""

    def gemv(x, qweight, scales, zeros, d_out, group_size, bias=None, z=None, A_q=None, A_s=None):
        return torch.ops.dream_subspace.fused_2bit_linear(
            x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size
        )

    monkeypatch.setattr(split_mod, "supports_triton_layout", lambda qw, gs: True)
    monkeypatch.setattr(split_mod, "can_use_triton_2bit", lambda x, qw, gs: x.numel() // x.shape[-1] <= 16)
    monkeypatch.setattr(split_mod, "triton_2bit_linear", gemv)


needs_custom_op = pytest.mark.skipif(not tk.HAS_CUSTOM_OP, reason="torch.library.custom_op requires PyTorch >= 2.4")


@needs_custom_op
@pytest.mark.parametrize("prepared", [True, False])
@torch.no_grad()
def test_fused_path_compiles_to_custom_op_without_graph_breaks(traceable_triton, prepared):
    layer = _make_layer(32, 130, bias=True)
    x = torch.randn(1, 1, 130).half()
    y_ref = _reference(layer, x)
    if prepared:
        prepare_for_triton(layer)
        assert layer._triton_layout and layer.shared_basis._u_fp.dtype == torch.float16
    seen = []

    def backend(gm, _inputs):
        seen.extend(str(n.target) for n in gm.graph.nodes if n.op in ("call_function", "call_method"))
        return gm

    y = torch.compile(layer, backend=backend, fullgraph=True)(x)
    assert _rel(y, y_ref) < 5e-3
    assert sum("fused_2bit_linear" in s for s in seen) == 1
    assert layer._triton_layout == prepared  # tracing never mutates the module
    if prepared:
        assert len(seen) == 2, seen  # F.linear(x, U) and the fused kernel: no conversion in the graph
    y_aot = torch.compile(layer, backend="aot_eager", fullgraph=True)(x)  # exercises the fake kernel
    assert y_aot.dtype == torch.float16 and torch.equal(y_aot, y)


@needs_custom_op
@torch.no_grad()
def test_reloading_weights_reaches_the_compiled_graph(traceable_triton):
    layer, other = _make_layer(32, 128), _make_layer(32, 128, seed=5)
    x = torch.randn(1, 1, 128)
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    layer(x)
    compiled(x)
    layer.load_state_dict(other.state_dict())
    assert _rel(compiled(x), _reference(other, x)) < 1e-4
    layer(x)
    assert _rel(compiled(x), _reference(other, x)) < 1e-4


@needs_custom_op
def test_benchmark_compiled_decode():
    """Compiled StaticCache decode == eager `generate`, one graph, no breaks; see compiled_decode_check.py."""
    script = Path(__file__).with_name("compiled_decode_check.py")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}  # the check emulates the CUDA branch on CPU
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300, env=env)
    assert run.returncode == 0 and "ALL CHECKS PASSED" in run.stdout, run.stdout + run.stderr


# --- real hardware --------------------------------------------------------------------------------


@pytest.mark.skipif(not (tk.TRITON_AVAILABLE and torch.cuda.is_available()), reason="needs CUDA + Triton")
@pytest.mark.parametrize(
    "d_out,d_in,bias,m", [(256, 2048, True, 1), (2048, 2048, False, 1), (11008, 2048, False, 1), (130, 130, True, 4)]
)
@torch.no_grad()
def test_real_triton_parity(d_out, d_in, bias, m):
    torch.compiler.reset()
    layer = _make_layer(d_out, d_in, rank=64 if d_in > 256 else 8, bias=bias).cuda()
    x = torch.randn(1, m, d_in, device="cuda", dtype=torch.float16)
    y_ref = _reference(layer, x)
    assert _rel(layer(x), y_ref) < 5e-3
    args = (x, layer.qweight, layer.scales, layer.zeros, d_out, 64, layer.bias, layer.shared_basis.project_x(x))
    for block_n, split_k in [(32, 1), (64, 1), (128, 1), (None, 2)]:
        y = tk.triton_2bit_linear(*args, A_q=layer.A_q, A_s=layer.A_s, block_n=block_n, split_k=split_k)
        assert _rel(y, y_ref) < 5e-3
    compiled = torch.compile(layer, mode="reduce-overhead", fullgraph=True)
    for _ in range(3):
        y = compiled(x).clone()
    assert _rel(y, y_ref) < 5e-3
    torch.compiler.reset()
