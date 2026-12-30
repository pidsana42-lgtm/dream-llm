"""Quickstart: Compress any CausalLM to REAL bit-packed 2-bit + shared INT8 <BOS> Core with zero data."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dream import pack_model_dreamsplit_2bit

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(device).eval()

# Zero external calibration data: excavates <BOS> core U, packs 4x 2-bit weights per uint8 byte!
pack_model_dreamsplit_2bit(model, tok, rank=64, group_size=64, n_dreams=64)

inp = tok("Write a Python function to check if a number is prime:", return_tensors="pt").to(device)
out = model.generate(**inp, max_new_tokens=128, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
