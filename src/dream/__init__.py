"""dream — Unified Zero-Data <BOS> Self-Excavation & Nullspace Toolkit for LLMs."""

__version__ = "0.3.2"

from dream.bos import (
    collect_layer_hessians,
    discover_co_input_groups,
    extract_bos_subspace,
    get_decoder_layers,
    resolve_bos_token_id,
    sample_bos_dreams,
)
from dream.nullspace import (
    NullspaceOptimizerWrapper,
    NullspaceProjector,
    attach_nullspace_gradient_hooks,
)
from dream.quant import awq_quantize_matrix, gptq_quantize_matrix, quantize_model_dream
from dream.sidefile import compress_delta_sidefile
from dream.split import (
    RealPacked2BitLinear,
    SharedInt8Basis,
    dreamsplit_quantize_matrix,
    dreamsplit_quantize_moe_experts,
    load_dreamsplit_2bit,
    pack_model_dreamsplit_2bit,
    prepare_for_triton,
    save_dreamsplit_2bit,
)
from dream.triton_kernel import TRITON_AVAILABLE, triton_2bit_linear
from dream.walk import BatchedDreamWalkContext, DreamWalkContext, apply_dreamwalk_noise
from dream.wanda import dreamsplit_prune_matrix, prune_matrix_wanda

__all__ = [
    "__version__",
    "get_decoder_layers",
    "discover_co_input_groups",
    "resolve_bos_token_id",
    "sample_bos_dreams",
    "collect_layer_hessians",
    "extract_bos_subspace",
    "NullspaceProjector",
    "NullspaceOptimizerWrapper",
    "attach_nullspace_gradient_hooks",
    "TRITON_AVAILABLE",
    "triton_2bit_linear",
    "BatchedDreamWalkContext",
    "DreamWalkContext",
    "apply_dreamwalk_noise",
    "gptq_quantize_matrix",
    "awq_quantize_matrix",
    "quantize_model_dream",
    "SharedInt8Basis",
    "RealPacked2BitLinear",
    "dreamsplit_quantize_matrix",
    "dreamsplit_quantize_moe_experts",
    "pack_model_dreamsplit_2bit",
    "prepare_for_triton",
    "save_dreamsplit_2bit",
    "load_dreamsplit_2bit",
    "prune_matrix_wanda",
    "dreamsplit_prune_matrix",
    "compress_delta_sidefile",
]
