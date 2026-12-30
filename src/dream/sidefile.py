"""DreamSide: 1/2/3-Bit <BOS>-OBS Delta Side Files for Base-Model Recovery.

Compresses the dense post-training delta Delta = W_IT - W_Base via <BOS>-OBS so that rounding
errors divert into the <BOS> nullspace: (W_IT - Delta_hat) x_BOS ≈ W_Base x_BOS even at 1 bit.
"""
from __future__ import annotations

import torch

from dream.quant import gptq_quantize_matrix


@torch.no_grad()
def compress_delta_sidefile(
    W_it: torch.Tensor,
    W_base: torch.Tensor,
    H_bos: torch.Tensor,
    bits: int = 1,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress post-training delta Delta = W_IT - W_Base into a low-bit <BOS>-OBS side file.

    Returns:
        delta_hat: Quantized side-file delta
        W_recovered: Recovered base weight W_IT - delta_hat
    """
    delta = W_it.float() - W_base.float()
    delta_hat = gptq_quantize_matrix(delta, H_bos, bits=bits, group_size=group_size, actorder=True)
    W_recovered = (W_it.float() - delta_hat).to(dtype=W_it.dtype)
    return delta_hat.to(dtype=W_it.dtype), W_recovered
