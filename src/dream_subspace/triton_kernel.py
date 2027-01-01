"""Fused Triton 2-Bit Dequant-GEMV Kernels: dense layers (v0.3.2) and shared-core MoE experts (v0.4.0).

One kernel launch evaluates residual + INT8 <BOS> core + bias, without materializing FP16 weights:

    y_n = sum_g s_gn * (sum_{j in g} c_jn * x_j  -  zp_gn * sum_{j in g} x_j)      (2-bit residual)
        + sum_r A_q[r, n] * (A_s[r] * z_r)  +  bias_n                              (INT8 core, bias)

where z = x @ U comes from `SharedInt8Basis.project_x` and is shared by co-input projections.

Coalesced layout. Checkpoints store every matrix row-major, `(d_out, ...)`. A program that handles
BLOCK_N output rows would read a few bytes from each of BLOCK_N distant rows and waste most of every
cache line. The kernel therefore works on transposed buffers (`to_triton_layout`), in which the output
rows are the contiguous dimension:

    qweight  (n_words, D)   int32, 16 codes per word (uint8, 4 codes, if group_size % 16 != 0)
    scales   (n_groups, D)  fp16
    zeros    (n_groups, D)  fp16
    A_q      (rank, D)      int8

D is d_out rounded up to a multiple of ROW_ALIGN and words are padded to whole groups, so weight loads
are contiguous and need no masks. Activations are scalars broadcast over the BLOCK_N rows.

Shared-core MoE. `triton_moe_2bit_shared_core_forward` evaluates every routed (token, expert) pair of a
bank of E packed matrices in one launch. The bank stacks the same coalesced layout along a leading expert
axis, all experts share ONE basis U (so z is computed once per token) and a program only touches the
weights of the expert it was routed to.

Degrades to pure PyTorch on CPU / Apple Silicon / Windows / environments without Triton.
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None
    tl = None
    TRITON_AVAILABLE = False


MAX_TRITON_ROWS = 16  # larger batches (prefill) amortize a full unpack + cuBLAS GEMM
MAX_MOE_TRITON_ROWS = 128  # the same limit in routed (token, expert) pairs: 16 tokens x top-8
ROW_ALIGN = 128  # output rows are padded to this multiple; every BLOCK_N divides it
_WIDE_LAYER = 8192  # from this d_out on, 64-row programs still give >= 3 warps per SM on a T4 (40 SMs)
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


# --------------------------------------------------------------------------------------------------
# Coalesced layout
# --------------------------------------------------------------------------------------------------
def _codes_per_word(group_size: int) -> int:
    return 16 if group_size % 16 == 0 else 4


def _transpose_rows(t: torch.Tensor) -> torch.Tensor:
    """(d_out, k) -> contiguous (k, D) with zero-padded output rows."""
    pad = -t.shape[0] % ROW_ALIGN
    return (F.pad(t, (0, 0, 0, pad)) if pad else t).T.contiguous()


def to_triton_layout(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    A_q: torch.Tensor | None,
    group_size: int,
) -> dict[str, torch.Tensor | None]:
    """Convert row-major checkpoint buffers to the coalesced kernel layout (always new tensors)."""
    word_bytes = _codes_per_word(group_size) // 4
    row_bytes = scales.shape[1] * group_size // 4  # whole groups
    q = F.pad(qweight, (0, row_bytes - qweight.shape[1], 0, -qweight.shape[0] % ROW_ALIGN))
    # Clone before viewing as int32: the clone owns aligned storage, whatever the source offset was.
    q = q.view(q.shape[0], -1, word_bytes).transpose(0, 1).clone(memory_format=torch.contiguous_format)
    return {
        "qweight": (q.view(torch.int32) if word_bytes == 4 else q).squeeze(-1),
        "scales": _transpose_rows(scales),
        "zeros": _transpose_rows(zeros),
        "A_q": None if A_q is None else _transpose_rows(A_q),
    }


def from_triton_layout(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    A_q: torch.Tensor | None,
    d_out: int,
    d_in: int,
) -> dict[str, torch.Tensor | None]:
    """Exact inverse of `to_triton_layout`: rebuild the row-major checkpoint buffers."""
    q = qweight.unsqueeze(-1).contiguous().view(torch.uint8).transpose(0, 1)
    return {
        "qweight": q.reshape(q.shape[0], -1)[:d_out, : (d_in + 3) // 4].contiguous(),
        "scales": scales.T[:d_out].contiguous(),
        "zeros": zeros.T[:d_out].contiguous(),
        "A_q": None if A_q is None else A_q.T[:d_out].contiguous(),
    }


# --------------------------------------------------------------------------------------------------
# Kernel. Defined as a plain function and wrapped with `triton.jit` below, so the CPU tests can run
# this exact source through an emulated `tl` namespace.
# --------------------------------------------------------------------------------------------------
def _fused_2bit_gemv(
    x_ptr,          # (M, d_x) fp16/bf16/fp32
    qw_ptr,         # (n_words, D) int32 (LANES=16) or uint8 (LANES=4)
    scales_ptr,     # (n_groups, D) fp16
    zeros_ptr,      # (n_groups, D) fp16
    bias_ptr,       # (d_out,) fp16, unused when HAS_BIAS=False
    core_z_ptr,     # (M, rank) projected input, unused when HAS_CORE=False
    core_aq_ptr,    # (rank, D) int8, unused when HAS_CORE=False
    core_as_ptr,    # (rank,) fp16, unused when HAS_CORE=False
    out_ptr,        # (splits, M, d_out): dtype of x when splits == 1, else fp32 partials
    M,
    d_out,
    stride_n,       # D
    d_x,            # d_in rounded up to whole groups
    n_groups,
    groups_per_split,
    rank,
    LANES: tl.constexpr,            # 2-bit codes per word
    WORDS_PER_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CORE_UNROLL: tl.constexpr,      # divides rank
    HAS_BIAS: tl.constexpr,
    HAS_CORE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < d_out
    x_row_ptr = x_ptr + pid_m * d_x

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    g_start = pid_s * groups_per_split
    g_end = min(g_start + groups_per_split, n_groups)
    for g in range(g_start, g_end):
        # One (scale, zero) load per group
        s = tl.load(scales_ptr + g * stride_n + offs_n).to(tl.float32)
        zp = tl.load(zeros_ptr + g * stride_n + offs_n).to(tl.float32)

        # The group is fully unrolled: each thread keeps its words in registers and sees every
        # activation as a scalar, so no reduction ever crosses threads.
        dot = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_sum = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for w in tl.static_range(0, WORDS_PER_GROUP):
            word = g * WORDS_PER_GROUP + w
            qw = tl.load(qw_ptr + word * stride_n + offs_n).to(tl.int32)
            for lane in tl.static_range(0, LANES):
                x = tl.load(x_row_ptr + word * LANES + lane).to(tl.float32)
                # `& 3` drops the sign extension of the arithmetic shift on int32
                dot += ((qw >> (lane * 2)) & 3).to(tl.float32) * x
                x_sum += x
        acc += s * (dot - zp * x_sum)

    # Core and bias must be counted once: only split 0 runs this loop / loads the bias.
    if HAS_CORE:
        for r0 in range(min(pid_s, 1) * rank, rank, CORE_UNROLL):
            for i in tl.static_range(0, CORE_UNROLL):
                r = r0 + i
                z = tl.load(core_z_ptr + pid_m * rank + r).to(tl.float32)
                a_s = tl.load(core_as_ptr + r).to(tl.float32)
                a_q = tl.load(core_aq_ptr + r * stride_n + offs_n).to(tl.float32)
                acc += a_q * (a_s * z)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n & (pid_s == 0), other=0.0).to(tl.float32)

    out_row_ptr = out_ptr + (pid_s * M + pid_m) * d_out
    tl.store(out_row_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


if TRITON_AVAILABLE:  # pragma: no cover - executed on CUDA GPUs
    _fused_2bit_gemv_kernel = triton.jit(_fused_2bit_gemv)

    @lru_cache(maxsize=None)
    def _dense_autotuner(device_index):
        # One tuning cache per GPU. The kernel overwrites all output elements each run.
        return triton.autotune(
            configs=[triton.Config({}, num_warps=w) for w in (1, 2, 4, 8)],
            key=["M", "d_out", "stride_n", "d_x", "n_groups", "groups_per_split",
                 "rank", "LANES", "WORDS_PER_GROUP", "BLOCK_N", "CORE_UNROLL",
                 "HAS_BIAS", "HAS_CORE"],
        )(_fused_2bit_gemv_kernel)
else:
    _fused_2bit_gemv_kernel = None


# --------------------------------------------------------------------------------------------------
# Launch planning
# --------------------------------------------------------------------------------------------------
class _GemvPlan(NamedTuple):
    lanes: int
    words_per_group: int
    block_n: int
    grid_n: int
    groups_per_split: int
    split_k: int


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


@lru_cache(maxsize=None)
def _plan_gemv(
    d_out: int, n_groups: int, group_size: int, block_n: int | None = None, split_k: int = 1
) -> _GemvPlan:
    """Choose the launch parameters for one layer shape (cached: runs once per shape).

    The legacy/capture fallback uses a single warp; eager CUDA tunes warp count. 32 rows of int32 words are exactly one 128-byte line per load, and
    keep enough warps in flight on narrow layers. Wide layers use 64 rows, which halves the number of
    activation loads. Split-K is off: on a T4 it made `k_proj` slower (0.077 -> 0.123 ms).
    """
    if block_n is None:
        block_n = 64 if d_out >= _WIDE_LAYER else 32
    if block_n < 32 or ROW_ALIGN % block_n:
        raise ValueError(f"block_n must be 32, 64 or 128, got {block_n}.")
    lanes = _codes_per_word(group_size)
    groups_per_split = _cdiv(n_groups, max(1, min(int(split_k), n_groups)))
    return _GemvPlan(
        lanes=lanes,
        words_per_group=group_size // lanes,
        block_n=block_n,
        grid_n=_cdiv(d_out, block_n),
        groups_per_split=groups_per_split,
        split_k=_cdiv(n_groups, groups_per_split),
    )


def _pad_to_groups(x: torch.Tensor, n_groups: int, group_size: int) -> torch.Tensor:
    pad = n_groups * group_size - x.shape[-1]
    return F.pad(x, (0, pad)) if pad else x


def _launch_gemv(
    x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size, block_n=None, split_k=1
) -> torch.Tensor:
    n_groups, stride_n = scales.shape
    x_2d = _pad_to_groups(x.reshape(-1, x.shape[-1]), n_groups, group_size).contiguous()
    m_rows, d_x = x_2d.shape
    plan = _plan_gemv(d_out, n_groups, group_size, block_n, split_k)

    split = plan.split_k
    out = torch.empty((split, m_rows, d_out), device=x.device, dtype=x.dtype if split == 1 else torch.float32)
    has_bias = bias is not None
    has_core = z is not None
    rank = A_q.shape[0] if has_core else 1

    # Pointers of disabled features are never dereferenced; `out` just stands in for them.
    # First-time tuning can synchronize; never benchmark inside CUDA graph capture.
    tune = TRITON_AVAILABLE and x.is_cuda and not torch.cuda.is_current_stream_capturing()
    kernel = _dense_autotuner(x.device.index) if tune else _fused_2bit_gemv_kernel
    launch_options = {} if tune else {"num_warps": 1}
    kernel[(plan.grid_n, m_rows, split)](
        x_2d,
        qweight,
        scales,
        zeros,
        bias if has_bias else out,
        z.reshape(-1, rank).contiguous() if has_core else out,
        A_q if has_core else out,
        A_s if has_core else out,
        out,
        m_rows,
        d_out,
        stride_n,
        d_x,
        n_groups,
        plan.groups_per_split,
        rank,
        LANES=plan.lanes,
        WORDS_PER_GROUP=plan.words_per_group,
        BLOCK_N=plan.block_n,
        CORE_UNROLL=min(8, rank & -rank),
        HAS_BIAS=has_bias,
        HAS_CORE=has_core,
        **launch_options,
    )
    if split > 1:
        out = out.sum(dim=0).to(x.dtype)
    return out.reshape(*x.shape[:-1], d_out)


# --------------------------------------------------------------------------------------------------
# torch.compile support: an opaque custom op (PyTorch >= 2.4), so tracing never enters the launcher
# --------------------------------------------------------------------------------------------------
def _dequantize_coalesced(qweight, scales, zeros, group_size: int, dtype: torch.dtype) -> torch.Tensor:
    """Dense `(n_groups * group_size, D)` residual (the transposed weight) of one coalesced matrix."""
    n_groups, stride_n = scales.shape
    shifts = torch.arange(_codes_per_word(group_size), device=qweight.device, dtype=torch.int32) * 2
    codes = (qweight.to(torch.int32).unsqueeze(-1) >> shifts) & 3  # (n_words, D, lanes)
    codes = codes.transpose(1, 2).reshape(n_groups, group_size, stride_n).to(dtype)
    return ((codes - zeros.to(dtype).unsqueeze(1)) * scales.to(dtype).unsqueeze(1)).flatten(0, 1)


def _reference_gemv(x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size) -> torch.Tensor:
    """FP32 PyTorch evaluation of the fused kernel; backs the custom op on devices without Triton."""
    w = _dequantize_coalesced(qweight, scales, zeros, group_size, torch.float32)
    y = _pad_to_groups(x.float(), scales.shape[0], group_size) @ w[:, :d_out]
    if z is not None:
        y = y + (z.float() * A_s.float()) @ A_q.float()[:, :d_out]
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


def _fused_op_impl(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bias: Optional[torch.Tensor],
    z: Optional[torch.Tensor],
    A_q: Optional[torch.Tensor],
    A_s: Optional[torch.Tensor],
    d_out: int,
    group_size: int,
) -> torch.Tensor:
    run = _launch_gemv if TRITON_AVAILABLE and x.is_cuda else _reference_gemv
    return run(x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size)


HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")
if HAS_CUSTOM_OP:
    _fused_op = torch.library.custom_op(
        "dream_subspace::fused_2bit_linear",
        _fused_op_impl,
        mutates_args=(),
        schema=(
            "(Tensor x, Tensor qweight, Tensor scales, Tensor zeros, Tensor? bias, Tensor? z, "
            "Tensor? A_q, Tensor? A_s, int d_out, int group_size) -> Tensor"
        ),
    )

    @_fused_op.register_fake
    def _fused_op_fake(x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size):
        return x.new_empty((*x.shape[:-1], d_out))


# --------------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------------
def supports_triton_layout(qweight: torch.Tensor, group_size: int) -> bool:
    """True when the layer's buffers should be kept in the coalesced layout (Triton + CUDA)."""
    return TRITON_AVAILABLE and qweight.is_cuda and group_size % 4 == 0


def can_use_triton_2bit(x: torch.Tensor, qweight: torch.Tensor, group_size: int) -> bool:
    """Return True when fused Triton 2-bit GEMV should run for this input tensor."""
    if not (supports_triton_layout(qweight, group_size) and x.is_cuda):
        return False
    if torch.is_grad_enabled() and x.requires_grad:
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if torch.compiler.is_compiling() and not HAS_CUSTOM_OP:
        return False
    # Fused GEMV shines for decode & small batches (M <= 16); large prefill uses cuBLAS GEMM
    m_rows = x.numel() // x.shape[-1] if x.ndim >= 2 else 1
    return 1 <= m_rows <= MAX_TRITON_ROWS


def triton_2bit_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    d_out: int,
    group_size: int,
    bias: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    A_q: torch.Tensor | None = None,
    A_s: torch.Tensor | None = None,
    block_n: int | None = None,
    split_k: int = 1,
) -> torch.Tensor:
    """Run the fused 2-bit GEMV (plus the INT8 core `(A_q * A_s) @ z` when `z` is given).

    `qweight`, `scales`, `zeros` and `A_q` must be in the coalesced layout of `to_triton_layout`.
    `block_n` and `split_k` override the launch plan (eager mode only; meant for benchmarking).
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available in this environment.")
    if z is not None and (A_q is None or A_s is None):
        raise ValueError("The fused INT8 core needs `z`, `A_q` and `A_s` together.")
    if scales.shape[1] % ROW_ALIGN or scales.shape[1] < d_out:
        raise ValueError("Buffers are not in the coalesced layout; convert them with `to_triton_layout` first.")
    if torch.compiler.is_compiling():
        return torch.ops.dream_subspace.fused_2bit_linear(
            x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size
        )
    return _launch_gemv(x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size, block_n, split_k)


# ==================================================================================================
# Shared-core MoE: one launch for all routed (token, expert) pairs
# ==================================================================================================
def _fused_moe_2bit_gemv(
    x_ptr,          # (M, d_x), or (M * top_k, d_x) when X_PER_EXPERT; fp16/bf16/fp32
    z_ptr,          # (M, rank), or (M * top_k, rank) when X_PER_EXPERT
    ids_ptr,        # (M, top_k) int32/int64
    qw_ptr,         # (E, n_words, D) int32, 16 codes per word
    scales_ptr,     # (E, n_groups, D) fp16
    zeros_ptr,      # (E, n_groups, D) fp16
    aq_ptr,         # (E, rank, D) int8
    as_ptr,         # (E, d_out) fp16
    tw_ptr,         # (M, top_k) routing weights, unused when HAS_WEIGHTS=False
    out_ptr,        # (M, top_k, d_out): dtype of x, or fp32 partials when HAS_WEIGHTS
    top_k,
    n_experts,
    d_out,
    stride_n,       # D
    d_x,            # d_in rounded up to whole groups
    n_groups,
    rank,
    WORDS_PER_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CORE_UNROLL: tl.constexpr,      # divides rank
    X_PER_EXPERT: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)

    row = pid_m * top_k + pid_k
    # Transformers marks unused routing slots with `num_experts` (and weight 0): keep them in bounds
    e = min(tl.load(ids_ptr + row).to(tl.int32), n_experts - 1)

    x_row = pid_m
    if X_PER_EXPERT:
        x_row = row
    x_row_ptr = x_ptr + x_row * d_x
    z_row_ptr = z_ptr + x_row * rank

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < d_out

    # First word / group / core row of expert e
    word_e = e * (n_groups * WORDS_PER_GROUP)
    group_e = e * n_groups
    core_e = e * rank

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for g in range(0, n_groups):
        s = tl.load(scales_ptr + (group_e + g) * stride_n + offs_n).to(tl.float32)
        zp = tl.load(zeros_ptr + (group_e + g) * stride_n + offs_n).to(tl.float32)

        # Same register-only group evaluation as in `_fused_2bit_gemv`
        dot = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_sum = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for w in tl.static_range(0, WORDS_PER_GROUP):
            word = g * WORDS_PER_GROUP + w
            qw = tl.load(qw_ptr + (word_e + word) * stride_n + offs_n)
            for lane in tl.static_range(0, 16):
                x = tl.load(x_row_ptr + word * 16 + lane).to(tl.float32)
                dot += ((qw >> (lane * 2)) & 3).to(tl.float32) * x
                x_sum += x
        acc += s * (dot - zp * x_sum)

    core = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for r0 in range(0, rank, CORE_UNROLL):
        for i in tl.static_range(0, CORE_UNROLL):
            r = r0 + i
            z = tl.load(z_row_ptr + r).to(tl.float32)
            core += tl.load(aq_ptr + (core_e + r) * stride_n + offs_n).to(tl.float32) * z
    acc += core * tl.load(as_ptr + e * d_out + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    if HAS_WEIGHTS:
        acc = acc * tl.load(tw_ptr + row).to(tl.float32)

    tl.store(out_ptr + row * d_out + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


if TRITON_AVAILABLE:  # pragma: no cover - executed on CUDA GPUs
    _fused_moe_2bit_gemv_kernel = triton.jit(_fused_moe_2bit_gemv)

    @lru_cache(maxsize=None)
    def _moe_autotuner(device_index):
        return triton.autotune(
            configs=[triton.Config({}, num_warps=w) for w in (1, 2, 4, 8)],
            key=["top_k", "n_experts", "d_out", "stride_n", "d_x", "n_groups",
                 "rank", "WORDS_PER_GROUP", "BLOCK_N", "CORE_UNROLL",
                 "X_PER_EXPERT", "HAS_WEIGHTS"],
        )(_fused_moe_2bit_gemv_kernel)
else:
    _fused_moe_2bit_gemv_kernel = None


def _launch_moe(
    x, z, expert_ids, W_q, scales, zeros, A_q, A_scale, topk_weights, group_size, block_n=None
) -> torch.Tensor:
    m_rows, top_k = expert_ids.shape
    n_experts, d_out = A_scale.shape
    _, n_groups, stride_n = scales.shape
    rank = A_q.shape[1]
    reduce = topk_weights is not None
    if m_rows == 0:
        return x.new_empty((0, d_out) if reduce else (0, top_k, d_out))

    x_2d = _pad_to_groups(x.reshape(-1, x.shape[-1]), n_groups, group_size).contiguous()
    if block_n is None:
        # As in `_plan_gemv`, but one token spreads `top_k * d_out` rows over the GPU
        block_n = 64 if top_k * d_out >= _WIDE_LAYER else 32
    plan = _plan_gemv(d_out, n_groups, group_size, block_n)
    out = torch.empty((m_rows, top_k, d_out), device=x.device, dtype=torch.float32 if reduce else x.dtype)

    tune = TRITON_AVAILABLE and x.is_cuda and not torch.cuda.is_current_stream_capturing()
    kernel = _moe_autotuner(x.device.index) if tune else _fused_moe_2bit_gemv_kernel
    launch_options = {} if tune else {"num_warps": 1}
    kernel[(plan.grid_n, top_k, m_rows)](
        x_2d,
        z.reshape(-1, rank).contiguous(),
        expert_ids.contiguous(),
        W_q,
        scales,
        zeros,
        A_q,
        A_scale,
        topk_weights.contiguous() if reduce else out,  # never dereferenced when HAS_WEIGHTS=False
        out,
        top_k,
        n_experts,
        d_out,
        stride_n,
        x_2d.shape[1],
        n_groups,
        rank,
        WORDS_PER_GROUP=plan.words_per_group,
        BLOCK_N=plan.block_n,
        CORE_UNROLL=min(8, rank & -rank),
        X_PER_EXPERT=x.ndim == 3,
        HAS_WEIGHTS=reduce,
        **launch_options,
    )
    # A program per (token, expert) keeps enough warps in flight at M=1. Reducing over the experts inside
    # the kernel would leave top_k times fewer, so the weighted fp32 partials are summed here instead.
    return out.sum(dim=1).to(x.dtype) if reduce else out


def _reduce_experts(y: torch.Tensor, topk_weights: torch.Tensor | None) -> torch.Tensor:
    return y if topk_weights is None else (y * topk_weights.to(y.dtype).unsqueeze(-1)).sum(dim=1)


def _expert_gemm(x, z, W_q, scales, zeros, A_q, A_scale, group_size) -> torch.Tensor:
    """`(n, d_in) -> (n, d_out)` through the dense weights of a single expert, in the dtype of x."""
    d_out = A_scale.shape[-1]
    w = _dequantize_coalesced(W_q, scales, zeros, group_size, x.dtype)[:, :d_out]
    # Scale A_q * A_scale in FP32 (unscaled int8 A_q in [-127, 127] overflows FP16 on large activations!)
    core = ((z.float() @ A_q[:, :d_out].float()) * A_scale.float()).to(x.dtype)
    return _pad_to_groups(x, scales.shape[0], group_size) @ w + core


def _pytorch_moe(x, z, expert_ids, W_q, scales, zeros, A_q, A_scale, topk_weights, group_size) -> torch.Tensor:
    """Differentiable fallback: group the routed tokens, then unpack each active expert once for all of them."""
    m_rows, top_k = expert_ids.shape
    n_experts, d_out = A_scale.shape
    if m_rows == 0:
        return x.new_zeros((0, d_out) if topk_weights is not None else (0, top_k, d_out))
    ids, order = expert_ids.reshape(-1).long().clamp(max=n_experts - 1).sort(stable=True)
    counts = torch.bincount(ids, minlength=n_experts).tolist()  # the only host sync
    rows = order if x.ndim == 3 else order // top_k
    xs = x.reshape(-1, x.shape[-1])[rows].split(counts)
    zs = z.reshape(-1, z.shape[-1])[rows].split(counts)
    y = torch.cat([
        _expert_gemm(xs[e], zs[e], W_q[e], scales[e], zeros[e], A_q[e], A_scale[e], group_size)
        for e, n in enumerate(counts)
        if n > 0  # experts without tokens cost nothing
    ])
    return _reduce_experts(y[order.argsort()].view(m_rows, top_k, d_out), topk_weights)


def _rowwise_moe(x, z, expert_ids, W_q, scales, zeros, A_q, A_scale, topk_weights, group_size) -> torch.Tensor:
    """FP32 reference without host syncs, one routed row at a time: usable while a CUDA graph is captured."""
    m_rows, top_k = expert_ids.shape
    n_experts, d_out = A_scale.shape
    y = torch.empty((m_rows, top_k, d_out), device=x.device, dtype=torch.float32)
    for m in range(m_rows):
        for k in range(top_k):
            e = expert_ids[m, k : k + 1].long().clamp(max=n_experts - 1)
            row = (m, k) if x.ndim == 3 else (m,)
            bank = (t.index_select(0, e)[0] for t in (W_q, scales, zeros, A_q, A_scale))
            y[m, k] = _expert_gemm(x[row][None].float(), z[row][None].float(), *bank, group_size)[0]
    return _reduce_experts(y, topk_weights).to(x.dtype)


def _moe_op_impl(
    x: torch.Tensor,
    z: torch.Tensor,
    expert_ids: torch.Tensor,
    W_q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    A_q: torch.Tensor,
    A_scale: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    group_size: int,
) -> torch.Tensor:
    if x.is_cuda:
        run = _launch_moe if TRITON_AVAILABLE else _rowwise_moe
    else:
        run = _pytorch_moe
    return run(x, z, expert_ids, W_q, scales, zeros, A_q, A_scale, topk_weights, group_size)


if HAS_CUSTOM_OP:
    _moe_op = torch.library.custom_op(
        "dream_subspace::moe_2bit_shared_core",
        _moe_op_impl,
        mutates_args=(),
        schema=(
            "(Tensor x, Tensor z, Tensor expert_ids, Tensor W_q, Tensor scales, Tensor zeros, Tensor A_q, "
            "Tensor A_scale, Tensor? topk_weights, int group_size) -> Tensor"
        ),
    )

    @_moe_op.register_fake
    def _moe_op_fake(x, z, expert_ids, W_q, scales, zeros, A_q, A_scale, topk_weights, group_size):
        m_rows, top_k = expert_ids.shape
        d_out = A_scale.shape[1]
        return x.new_empty((m_rows, top_k, d_out) if topk_weights is None else (m_rows, d_out))


def _needs_grad(*tensors: torch.Tensor | None) -> bool:
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)


def can_use_triton_moe(x: torch.Tensor, expert_ids: torch.Tensor, W_q: torch.Tensor) -> bool:
    """Return True when an eager call should run the fused MoE kernel (autograd is checked separately)."""
    return (
        TRITON_AVAILABLE
        and x.is_cuda
        and W_q.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
        and expert_ids.numel() <= MAX_MOE_TRITON_ROWS
    )


def triton_moe_2bit_shared_core_forward(
    x: torch.Tensor,
    z: torch.Tensor,
    expert_ids: torch.Tensor,
    W_q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    A_q: torch.Tensor,
    A_scale: torch.Tensor,
    group_size: int,
    topk_weights: torch.Tensor | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Evaluate `W_hat[e] @ x` for every routed (token, expert) pair of a shared-core 2-bit expert bank.

        y[m, k, n] = residual_2bit(e, n) . x[m]  +  A_scale[e, n] * sum_r A_q[e, r, n] * z[m, r],   e = expert_ids[m, k]

    Args:
        x: `(M, d_in)` when all experts of a token share its input, or `(M, top_k, d_in)` when every routed
            expert has its own (the down projection).
        z: `x @ U_shared`, `(M, rank)` or `(M, top_k, rank)`; computed once by the caller for all experts.
        expert_ids: `(M, top_k)` int32/int64. A variable-length token list per expert is the `top_k == 1`
            case: concatenate the lists and pass the expert of each row as `(n_rows, 1)`. Ids beyond the
            last expert (padding slots) are clamped and must carry a zero weight.
        W_q, scales, zeros: `(E, d_in / 16, D)` int32 and 2x `(E, n_groups, D)`, where D is d_out rounded up
            to a multiple of `ROW_ALIGN`.
        A_q, A_scale: INT8 core `(E, rank, D)` (coalesced, like the weights) and its row scales `(E, d_out)`.
        topk_weights: `(M, top_k)` routing weights. They are applied inside the kernel.
        use_triton: set to False to force the PyTorch path in eager mode.

    Returns:
        `(M, top_k, d_out)`, or the weighted sum over experts `(M, d_out)` when `topk_weights` is given.

    Eager calls use the PyTorch path on CPU, under autograd and above `MAX_MOE_TRITON_ROWS` routed rows, where
    unpacking each active expert once and calling cuBLAS is cheaper. Under `torch.compile` everything but
    autograd goes through one opaque custom op. It never syncs with the host on CUDA, so CUDA graphs can
    capture it for any M.
    """
    if group_size % 16:
        raise ValueError(f"The MoE kernel needs a group_size that is a multiple of 16, got {group_size}.")
    if expert_ids.ndim != 2 or x.shape[: x.ndim - 1] != expert_ids.shape[: x.ndim - 1] or x.ndim not in (2, 3):
        raise ValueError(
            f"Expected x (M, d_in) or (M, top_k, d_in) and expert_ids (M, top_k), got {tuple(x.shape)} "
            f"and {tuple(expert_ids.shape)}."
        )
    if z.shape != (*x.shape[:-1], A_q.shape[1]):
        raise ValueError(f"z must be x @ U_shared with shape {(*x.shape[:-1], A_q.shape[1])}, got {tuple(z.shape)}.")
    if scales.shape[2] % ROW_ALIGN or W_q.dtype != torch.int32:
        raise ValueError("The expert bank is not in the coalesced int32 layout.")
    args = (x, z, expert_ids, W_q, scales, zeros, A_q, A_scale, topk_weights, group_size)
    if _needs_grad(x, z, topk_weights):
        return _pytorch_moe(*args)
    if torch.compiler.is_compiling() and HAS_CUSTOM_OP:
        return torch.ops.dream_subspace.moe_2bit_shared_core(*args)
    if use_triton and not torch.compiler.is_compiling() and can_use_triton_moe(x, expert_ids, W_q):
        return _launch_moe(*args)
    return _pytorch_moe(*args)
