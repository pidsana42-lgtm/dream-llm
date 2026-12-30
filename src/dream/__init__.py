"""dream — Unified Zero-Data <BOS> Self-Excavation & Nullspace Toolkit for LLMs.

One mathematical core — unconditional <BOS> self-excavation H_BOS = (2/N) X^T X —
powering seven zero-external-data algorithms across continual learning, exploration,
sub-4-bit quantization, structured pruning, and base-model recovery:

  - dream.bos        : Unconditional <BOS> self-dream sampling & subspace extraction
  - dream.nullspace  : DreamNull (SFT / GRPO / OPD Nullspace Gradient Projection)
  - dream.walk       : DreamWalk (Nullspace Weight-Space Exploration for Pass@k)
  - dream.quant      : DreamQuant-BOS (Zero-Data GPTQ) & DreamAWQ-BOS (Zero-Data AWQ)
  - dream.split      : DreamSplit & DreamSplit-MoE (INT8 <BOS> Core + 2/3-Bit Nullspace)
  - dream.wanda      : DreamWanda-BOS & DreamSplit-Wanda (Zero-Data 50% & 2:4 Pruning)
  - dream.sidefile   : DreamSide (1/2/3-Bit <BOS>-OBS Delta Side Files)
"""

__version__ = "0.1.0"

from dream.bos import (
    collect_layer_hessians,
    extract_bos_subspace,
    resolve_bos_token_id,
    sample_bos_dreams,
)
from dream.nullspace import NullspaceProjector, attach_nullspace_gradient_hooks
from dream.quant import awq_quantize_matrix, gptq_quantize_matrix, quantize_model_dream
from dream.sidefile import compress_delta_sidefile
from dream.split import (
    RealPacked2BitLinear,
    SharedInt8Basis,
    dreamsplit_quantize_matrix,
    pack_model_dreamsplit_2bit,
)
from dream.walk import DreamWalkContext, apply_dreamwalk_noise
from dream.wanda import dreamsplit_prune_matrix, prune_matrix_wanda

__all__ = [
    "__version__",
    "resolve_bos_token_id",
    "sample_bos_dreams",
    "collect_layer_hessians",
    "extract_bos_subspace",
    "NullspaceProjector",
    "attach_nullspace_gradient_hooks",
    "DreamWalkContext",
    "apply_dreamwalk_noise",
    "gptq_quantize_matrix",
    "awq_quantize_matrix",
    "quantize_model_dream",
    "SharedInt8Basis",
    "RealPacked2BitLinear",
    "dreamsplit_quantize_matrix",
    "pack_model_dreamsplit_2bit",
    "prune_matrix_wanda",
    "dreamsplit_prune_matrix",
    "compress_delta_sidefile",
]
