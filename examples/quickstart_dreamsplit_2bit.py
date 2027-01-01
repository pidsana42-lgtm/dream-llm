"""Quickstart: Compress any CausalLM to REAL bit-packed 2-bit + shared INT8 <BOS> Core with zero data."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dream_subspace import load_dreamsplit_2bit, pack_model_dreamsplit_2bit, save_dreamsplit_2bit

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
SAVE_PATH = "dreamsplit_3b_2bit.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
# Note: torch_dtype= works across transformers >=4.45 through 5.x
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(device).eval()

# 1. Zero external calibration data: excavates <BOS> core U, packs 4x 2-bit weights per uint8 byte!
pack_model_dreamsplit_2bit(model, tok, rank=64, group_size=64, n_dreams=64, seed=42)

# 2. Save compact uint8 + shared INT8 core checkpoint
save_dreamsplit_2bit(model, SAVE_PATH, model_id=MODEL_ID)

# 3. Reload later onto a fresh skeleton (even on CPU/smaller GPU!)
reloaded = load_dreamsplit_2bit(SAVE_PATH, device=device)

inp = tok("Write a Python function to check if a number is prime:", return_tensors="pt").to(device)
out = reloaded.generate(**inp, max_new_tokens=128, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
