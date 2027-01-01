"""Quickstart: DreamWalk zero-drift batched nullspace exploration (no weight mutation!)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dream_subspace import (
    BatchedDreamWalkContext,
    collect_layer_hessians,
    extract_bos_subspace,
    get_decoder_layers,
    sample_bos_dreams,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device).eval()

dreams = sample_bos_dreams(model, tok, n_seqs=64, seq_len=128, seed=42)
layers = get_decoder_layers(model)
targets = {f"l{i}": layer.mlp.gate_proj for i, layer in enumerate(layers)}
H_map, _ = collect_layer_hessians(model, dreams, targets)
bases = {k: extract_bos_subspace(H, rank=64).U for k, H in H_map.items()}

prompt = "Explain why prime numbers are infinite in two sentences."
inp = tok([prompt] * 3, return_tensors="pt").to(device)

# Pure greedy (do_sample=False) with 3 independent nullspace policies in ONE forward batch!
# Start conservative (sigma=0.08–0.15); increase toward 0.25–0.30 for hard reasoning Pass@k.
with BatchedDreamWalkContext(targets, bases, sigma=0.10, rank=16, batch_size=3, seed=42):
    out = model.generate(**inp, max_new_tokens=64, do_sample=False)
    for i in range(3):
        text = tok.decode(out[i, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"[Walk {i + 1}] {text}\n")
