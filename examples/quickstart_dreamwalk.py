"""Quickstart: DreamWalk zero-collapse greedy weight-space exploration in the <BOS> nullspace."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dream import (
    DreamWalkContext,
    collect_layer_hessians,
    extract_bos_subspace,
    sample_bos_dreams,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(device).eval()

dreams = sample_bos_dreams(model, tok, n_seqs=64, seq_len=128)
targets = {f"l{i}": layer.mlp.gate_proj for i, layer in enumerate(model.model.layers)}
H_map, _ = collect_layer_hessians(model, dreams, targets)
bases = {k: extract_bos_subspace(H, rank=64).U for k, H in H_map.items()}

prompt = "Explain why prime numbers are infinite in two sentences."
inp = tok(prompt, return_tensors="pt").to(device)

# Pure greedy (do_sample=False) yields diverse valid trajectories across nullspace seeds!
for seed in (1, 2, 3):
    with DreamWalkContext(targets, bases, sigma=0.35, seed=seed):
        out = model.generate(**inp, max_new_tokens=64, do_sample=False)
        print(f"[Seed {seed}] {tok.decode(out[0, inp['input_ids'].shape[1]:], skip_special_tokens=True)}\n")
