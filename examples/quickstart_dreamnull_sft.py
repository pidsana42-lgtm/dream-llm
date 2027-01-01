"""Quickstart: Zero-data DreamNull continual learning via AdamW-safe & LRScheduler-compatible projection."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dream_subspace import (
    NullspaceOptimizerWrapper,
    collect_layer_hessians,
    extract_bos_subspace,
    get_decoder_layers,
    sample_bos_dreams,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
# Keep trainable weights in FP32 (use torch.amp.autocast for fast BF16/FP16 forward/backward)
# so AdamW never underflows FP16 eps to NaN and BF16 rounding never leaks into the <BOS> core.
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(device)

# 1. Sample 64 unconditional <BOS> self-dreams (deterministic seed, preserves caller RNG state!)
dreams = sample_bos_dreams(model, tok, n_seqs=64, seq_len=128, seed=42)

# 2. Extract top-r <BOS> core basis U for target MLP down_proj layers
layers = get_decoder_layers(model)
targets = {f"l{i}": layer.mlp.down_proj for i, layer in enumerate(layers)}
H_map, _ = collect_layer_hessians(model, dreams, targets)
bases = {k: extract_bos_subspace(H, rank=64).U for k, H in H_map.items()}

# 3. Freeze non-target layers so only nullspace-protected weights update
target_params = {m.weight for m in targets.values()}
for p in model.parameters():
    p.requires_grad_(p in target_params)

# 4. Wrap AdamW with NullspaceOptimizerWrapper (subclass of Optimizer -> works with LR schedulers!)
base_opt = torch.optim.AdamW([m.weight for m in targets.values()], lr=2e-5, weight_decay=0.01)
opt = NullspaceOptimizerWrapper(base_opt, targets, bases)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
print(f"Ready: {len(targets)} layers protected with AdamW-safe DreamNull + CosineAnnealingLR.")
