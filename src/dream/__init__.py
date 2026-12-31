"""dream — Unified Zero-Data <BOS> Self-Excavation & Nullspace Toolkit for LLMs."""

__version__ = "0.5.0"

from dream.bos import (
    BOSBasis,
    collect_layer_bos_bases,
    extract_bos_subspace_dual_gram,
    collect_layer_hessians,
    discover_co_input_groups,
    extract_bos_subspace,
    get_decoder_layers,
    discover_decoder_projections,
    projection_shape,
    projection_weight,
    resolve_bos_token_id,
    sample_bos_dreams,
)
from dream.generate import clear_fast_generate_cache, fast_generate
from dream.moe_split import RealPacked2BitSharedCoreMoE, SharedCoreMoEBlock, SharedCoreMoEExperts
from dream.nullspace import (
    NullspaceOptimizerWrapper,
    NullspaceProjector,
    attach_nullspace_gradient_hooks,
)
from dream.quant import awq_quantize_matrix, gptq_quantize_matrix, quantize_model_dream
from dream.sidefile import apply_restore_sidefile, compress_delta_sidefile, make_restore_sidefile
from dream.split import (
    RealPacked2BitLinear,
    SharedInt8Basis,
    compress_dreamsplit,
    dreamsplit_quantize_matrix,
    dreamsplit_quantize_moe_experts,
    load_dreamsplit_2bit,
    load_packed_2bit,
    pack_model_dreamsplit_2bit,
    prepare_for_triton,
    save_dreamsplit_2bit,
    save_packed_2bit,
)
from dream.triton_kernel import TRITON_AVAILABLE, triton_2bit_linear, triton_moe_2bit_shared_core_forward
from dream.walk import BatchedDreamWalkContext, DreamWalkContext, apply_dreamwalk_noise
from dream.wanda import dreamsplit_prune_matrix, prune_matrix_wanda

__all__ = [
    "__version__",
    "get_decoder_layers",
    "discover_decoder_projections",
    "projection_shape",
    "projection_weight",
    "discover_co_input_groups",
    "resolve_bos_token_id",
    "sample_bos_dreams",
    "BOSBasis",
    "collect_layer_bos_bases",
    "extract_bos_subspace_dual_gram",
    "collect_layer_hessians",
    "extract_bos_subspace",
    "NullspaceProjector",
    "NullspaceOptimizerWrapper",
    "attach_nullspace_gradient_hooks",
    "TRITON_AVAILABLE",
    "triton_2bit_linear",
    "triton_moe_2bit_shared_core_forward",
    "fast_generate",
    "clear_fast_generate_cache",
    "BatchedDreamWalkContext",
    "DreamWalkContext",
    "apply_dreamwalk_noise",
    "gptq_quantize_matrix",
    "awq_quantize_matrix",
    "quantize_model_dream",
    "SharedInt8Basis",
    "RealPacked2BitLinear",
    "RealPacked2BitSharedCoreMoE",
    "SharedCoreMoEExperts",
    "SharedCoreMoEBlock",
    "dreamsplit_quantize_matrix",
    "dreamsplit_quantize_moe_experts",
    "pack_model_dreamsplit_2bit",
    "compress_dreamsplit",
    "prepare_for_triton",
    "save_dreamsplit_2bit",
    "load_dreamsplit_2bit",
    "save_packed_2bit",
    "load_packed_2bit",
    "prune_matrix_wanda",
    "dreamsplit_prune_matrix",
    "compress_delta_sidefile",
    "make_restore_sidefile",
    "apply_restore_sidefile",
]
