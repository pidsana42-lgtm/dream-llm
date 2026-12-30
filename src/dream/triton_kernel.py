"""Fused Triton 2-Bit Dequant-GEMV Kernel for `RealPacked2BitLinear` (dream-llm v0.3.2).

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

    Each program is a single warp. 32 rows of int32 words are exactly one 128-byte line per load, and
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
    _fused_2bit_gemv_kernel[(plan.grid_n, m_rows, split)](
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
        num_warps=1,
    )
    if split > 1:
        out = out.sum(dim=0).to(x.dtype)
    return out.reshape(*x.shape[:-1], d_out)


# --------------------------------------------------------------------------------------------------
# torch.compile support: an opaque custom op (PyTorch >= 2.4), so tracing never enters the launcher
# --------------------------------------------------------------------------------------------------
def _reference_gemv(x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size) -> torch.Tensor:
    """FP32 PyTorch evaluation of the fused kernel; backs the custom op on devices without Triton."""
    n_groups, stride_n = scales.shape
    shifts = torch.arange(_codes_per_word(group_size), device=qweight.device, dtype=torch.int32) * 2
    codes = (qweight.to(torch.int32).unsqueeze(-1) >> shifts) & 3  # (n_words, D, lanes)
    codes = codes.transpose(1, 2).reshape(n_groups, group_size, stride_n).float()
    w = (codes - zeros.float().unsqueeze(1)) * scales.float().unsqueeze(1)
    y = _pad_to_groups(x.float(), n_groups, group_size) @ w.flatten(0, 1)[:, :d_out]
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
        "dream_llm::fused_2bit_linear",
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
        return torch.ops.dream_llm.fused_2bit_linear(
            x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size
        )
    return _launch_gemv(x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size, block_n, split_k)
