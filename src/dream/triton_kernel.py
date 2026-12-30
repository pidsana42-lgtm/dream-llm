"""Fused Triton 2-Bit Dequant-GEMV Kernel for `RealPacked2BitLinear` (dream-llm v0.3.0).

Eliminates full-matrix VRAM materialization during autoregressive decoding (`M <= 16`) by reading
uint8-packed 2-bit weights (4 weights/byte) directly into GPU registers, unpacking via bit-shifts,
and computing the group-wise affine dot product using the algebraic identity:

    sum_{j in g} (c_j - z_g) * s_g * x_j  =  s_g * (sum_{j in g} c_j * x_j  -  z_g * sum_{j in g} x_j)

which halves register FMAs per weight while staying bit-accurate with the PyTorch reference.
Gracefully degrades to pure PyTorch on CPU / Apple Silicon / environments without Triton.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:  # pragma: no cover - executed on CUDA GPUs

    @triton.jit
    def _dreamsplit_2bit_gemv_kernel(
        x_ptr,          # (M, d_in) fp16/bf16/fp32
        qw_ptr,         # (d_out, packed_cols) uint8, row-major
        scales_ptr,     # (d_out, n_groups) fp16, row-major
        zeros_ptr,      # (d_out, n_groups) fp16, row-major
        bias_ptr,       # (d_out,) fp16 or dummy when HAS_BIAS=False
        out_ptr,        # (M, d_out) same dtype as x
        M,
        d_out,
        d_in,
        packed_cols,
        n_groups,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        BYTES_PER_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KB: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < d_out

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k0 in range(0, packed_cols, BLOCK_KB):
            kb = k0 + tl.arange(0, BLOCK_KB)
            mask_kb = kb < packed_cols

            # Load 4 contiguous activations per packed byte (masked cleanly at d_in)
            idx0 = kb * 4
            idx1 = idx0 + 1
            idx2 = idx0 + 2
            idx3 = idx0 + 3

            x_row_ptr = x_ptr + pid_m * stride_xm
            x0 = tl.load(x_row_ptr + idx0 * stride_xk, mask=idx0 < d_in, other=0.0).to(tl.float32)
            x1 = tl.load(x_row_ptr + idx1 * stride_xk, mask=idx1 < d_in, other=0.0).to(tl.float32)
            x2 = tl.load(x_row_ptr + idx2 * stride_xk, mask=idx2 < d_in, other=0.0).to(tl.float32)
            x3 = tl.load(x_row_ptr + idx3 * stride_xk, mask=idx3 < d_in, other=0.0).to(tl.float32)

            # Shared sum of activations per packed byte (computed ONCE for all BLOCK_N rows!)
            sum4 = x0 + x1 + x2 + x3

            # Coalesced uint8 load: (BLOCK_N, BLOCK_KB)
            qw_ptrs = qw_ptr + offs_n[:, None] * stride_qwn + kb[None, :] * stride_qwk
            qw = tl.load(qw_ptrs, mask=mask_n[:, None] & mask_kb[None, :], other=0)

            # In-register 2-bit unpack
            c0 = (qw & 3).to(tl.float32)
            c1 = ((qw >> 2) & 3).to(tl.float32)
            c2 = ((qw >> 4) & 3).to(tl.float32)
            c3 = ((qw >> 6) & 3).to(tl.float32)

            dot4 = c0 * x0[None, :] + c1 * x1[None, :] + c2 * x2[None, :] + c3 * x3[None, :]

            # Load per-group scales and zeros
            g_idx = kb // BYTES_PER_GROUP
            mask_g = mask_n[:, None] & (g_idx[None, :] < n_groups) & mask_kb[None, :]
            sz_offs = offs_n[:, None] * stride_sn + g_idx[None, :] * stride_sg
            s = tl.load(scales_ptr + sz_offs, mask=mask_g, other=0.0).to(tl.float32)
            z = tl.load(zeros_ptr + sz_offs, mask=mask_g, other=0.0).to(tl.float32)

            acc += tl.sum((dot4 - z * sum4[None, :]) * s, axis=1)

        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += b

        out_ptrs = out_ptr + pid_m * stride_om + offs_n * stride_on
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


def can_use_triton_2bit(x: torch.Tensor, qweight: torch.Tensor, group_size: int) -> bool:
    """Return True when fused Triton 2-bit GEMV should run for this input tensor."""
    if not TRITON_AVAILABLE:
        return False
    if not (x.is_cuda and qweight.is_cuda):
        return False
    if torch.is_grad_enabled() and x.requires_grad:
        return False
    if group_size % 4 != 0:
        return False
    # Fused GEMV shines for decode & small batches (M <= 16); large prefill uses cuBLAS GEMM
    m_rows = x.numel() // x.shape[-1] if x.ndim >= 2 else 1
    return 1 <= m_rows <= 16


def triton_2bit_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    d_in: int,
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused Triton 2-bit dequant-GEMV without materializing FP16 weights in VRAM."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available in this environment.")

    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    M = x_2d.shape[0]
    d_out, packed_cols = qweight.shape
    n_groups = scales.shape[1]

    out = torch.empty((M, d_out), device=x.device, dtype=x.dtype)
    bytes_per_group = group_size // 4
    block_n = 16 if d_out >= 1024 else 8
    block_kb = 64 if packed_cols >= 64 else 32
    num_warps = 4

    grid = (triton.cdiv(d_out, block_n), M)
    has_bias = bias is not None
    b_ptr = bias.contiguous() if has_bias else out  # unused when HAS_BIAS=False

    _dreamsplit_2bit_gemv_kernel[grid](
        x_2d,
        qweight,
        scales,
        zeros,
        b_ptr,
        out,
        M,
        d_out,
        d_in,
        packed_cols,
        n_groups,
        x_2d.stride(0),
        x_2d.stride(1),
        qweight.stride(0),
        qweight.stride(1),
        scales.stride(0),
        scales.stride(1),
        out.stride(0),
        out.stride(1),
        BYTES_PER_GROUP=bytes_per_group,
        BLOCK_N=block_n,
        BLOCK_KB=block_kb,
        HAS_BIAS=has_bias,
        num_warps=num_warps,
    )
    return out.reshape(*orig_shape[:-1], d_out)
