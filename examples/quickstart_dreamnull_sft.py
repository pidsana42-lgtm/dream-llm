"""Quickstart: Zero-data DreamNull continual learning via <BOS> nullspace gradient projection."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dream import (
    attach_nullspace_gradient_hooks,
    collect_layer_hessians,
    extract_bos_subspace,
    sample_bos_dreams,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(device)

# 1. Sample 64 unconditional <BOS> self-dreams (zero replay buffer!)
dreams = sample_bos_dreams(model, tok, n_seqs=64, seq_len=128)

# 2. Extract top-r <BOS> core basis U for target MLP down_proj layers
targets = {f"l{i}": layer.mlp.down_proj for i, layer in enumerate(model.model.layers)}
H_map, _ = collect_layer_hessians(model, dreams, targets)
bases = {k: extract_bos_subspace(H, rank=64).U for k, H in H_map.items()}

# 3. Attach backward hooks enforcing G <- G (I - U U^T) on every SFT / GRPO / OPD step!
handles = attach_nullspace_gradient_hooks(targets, bases)
print(f"Attached {len(handles)} DreamNull nullspace gradient hooks.")
