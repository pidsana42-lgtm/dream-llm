# `dream-llm` — Unified Zero-Data `<BOS>` Self-Excavation & Nullspace Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1+-ee4c2c.svg)](https://pytorch.org/)

**One mathematical core — unconditional `<BOS>` self-excavation — powering continual learning, RL, distillation, weight-space exploration, sub-4-bit quantization (Dense & MoE), structured pruning, and base-model recovery with zero external data.**

---

## Core Idea

Seed any pretrained or unified LLM with **only its beginning-of-sequence token `<BOS>`** (or `<|endoftext|>` fallback) and sample $n=64$ unconditional rollouts (*self-dreams*, ~15–40 s on a single GPU). Accumulating layer input covariance $H_{\text{BOS}} = \frac{2}{N} X_{\text{BOS}}^\top X_{\text{BOS}}$ splits every linear layer's input space into two orthogonal zones:

1. **Protected Core** $\operatorname{span}(U)$ — the top-$r$ eigenvectors of $H_{\text{BOS}}$ ($\approx 1\text{--}4\%$ of dimensions), encoding the model's multi-domain language, code, and reasoning manifold.
2. **Nullspace** $P_\perp = I - U U^\top$ — the remaining $\approx 96\text{--}99\%$ orthogonal complement where gradients, exploration noise, quantization residuals, and pruning masks can operate without destroying prior capabilities.

---

## Algorithms Included

| Module | Algorithm | Purpose | External Data |
|---|---|---|---|
| `dream.bos` | **`<BOS>` Self-Excavation** | Unconditional rollout sampling, Hessian accumulation, ridge-floored subspace extraction | **Zero** |
| `dream.nullspace` | **`DreamNull`** (SFT / GRPO / OPD) | Nullspace gradient projection $G \leftarrow G(I - UU^\top)$ for continual learning & reference-free RL (`-50%` VRAM) | **Zero** |
| `dream.walk` | **`DreamWalk`** | Nullspace weight-space perturbation for diverse Pass@$k$ rollouts even at $T=0$ greedy | **Zero** |
| `dream.quant` | **`DreamQuant-BOS` & `DreamAWQ-BOS`** | Zero-data 3-bit/4-bit GPTQ & AWQ eliminating external calibration overfitting | **Zero** |
| `dream.split` | **`DreamSplit` & `DreamSplit-MoE`** | Dual-precision **INT8 `<BOS>` Core** (shared across co-input layers & all MoE experts) + **real bit-packed 2-bit/3-bit Nullspace Residual** with Exact Core Absorption $A^* = (W - \widehat{R})U$ | **Zero** |
| `dream.wanda` | **`DreamWanda-BOS` & `DreamSplit-Wanda`** | Zero-data 50% unstructured and hardware **2:4 structured pruning** with Exact Core Absorption | **Zero** |
| `dream.sidefile` | **`DreamSide`** | 1-bit / 2-bit / 3-bit `<BOS>`-OBS delta side files for base-model recovery (`-39%` 1-bit KL) | **Zero** |

---

## Installation

```bash
pip install git+https://github.com/pidsana42-lgtm/dream-llm.git
```

Or for local development:

```bash
git clone https://github.com/pidsana42-lgtm/dream-llm.git
cd dream-llm
pip install -e ".[dev]"
pytest -v
```

---

## Quickstart

### 1. Real Bit-Packed 2-Bit `DreamSplit` (CLI or Python)

```bash
# Compress any CausalLM to real uint8 2-bit + shared INT8 <BOS> Core
dream split --model Qwen/Qwen2.5-3B-Instruct --rank 64 --group-size 64 --save dreamsplit_3b.pt

# Or zero-data 3-bit DreamAWQ-BOS / DreamQuant-BOS
dream quant --model Qwen/Qwen2.5-7B-Instruct --method dreamawq --bits 3
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dream import pack_model_dreamsplit_2bit

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", dtype=torch.float16).cuda()

pack_model_dreamsplit_2bit(model, tok, rank=64, group_size=64, n_dreams=64)
```

### 2. `DreamNull` Continual Learning / Reference-Free GRPO

```python
from dream import sample_bos_dreams, collect_layer_hessians, extract_bos_subspace, attach_nullspace_gradient_hooks

dreams = sample_bos_dreams(model, tok, n_seqs=64, seq_len=128)
targets = {f"l{i}": layer.mlp.down_proj for i, layer in enumerate(model.model.layers)}
H_map, _ = collect_layer_hessians(model, dreams, targets)
bases = {k: extract_bos_subspace(H, rank=64).U for k, H in H_map.items()}
handles = attach_nullspace_gradient_hooks(targets, bases)
```

### 3. `DreamWalk` Zero-Collapse Greedy Exploration

```python
from dream import DreamWalkContext

for seed in (1, 2, 3):
    with DreamWalkContext(targets, bases, sigma=0.35, seed=seed):
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
```

---

## Key Verified Results

### Zero-Data 3-Bit Quantization across 7 Unified Models (`1B–7B`, `W3G128`, matched `8,192` tokens)

| Method (`W3G128`, 7-Model Mean) | Calibration Data | Wiki PPL ↓ | Code PPL ↓ | Math PPL ↓ | ARC-Easy ↑ | GSM8K ↑ |
|---|---|---:|---:|---:|---:|---:|
| RTN | None | 1123.21 | 2356.50 | 518.95 | 50.71% | 8.00% |
| Random-Token-GPTQ | Random IDs | 33.47 | 7.49 | 11.31 | 55.43% | 9.14% |
| WikiText-GPTQ | WikiText-2 | 23.46 | 7.83 | 9.13 | 54.71% | 10.57% |
| Code-GPTQ | MBPP Python | 47.22 | **5.10** | 9.88 | 55.86% | 14.00% |
| **DreamQuant-BOS (Ours)** | **Zero (`<BOS>`)** | 28.60 | 5.78 | 8.47 | 59.29% | 20.86% |
| WikiText-AWQ | WikiText-2 | 20.91 | 5.40 | 7.68 | **61.71%** | 17.71% |
| **DreamAWQ-BOS (Ours)** | **Zero (`<BOS>`)** | **20.83** | 5.29 | **7.56** | 60.86% | **23.43%** |

### Sub-3-Bit Dual-Precision `DreamSplit` (`W2G64` + Shared INT8 `<BOS>` Core)

- **`Qwen2.5-3B-Instruct` (`W2G64`, `2.81` eff. bits/param):** `DreamSplit-INT8` achieves **Code PPL `5.90`** (`3.98×` better than `WikiText-GPTQ 23.51`, `2.28×` better than iso-bitwidth `WikiSplit 13.43`) and **ARC-Easy `61.0%`** (`+14.0 pp` over `WikiSplit 47.0%`). At `W3G128` (`3.55b`), `DreamSplit` reaches **`32.0%` GSM8K**, exceeding the FP16 baseline (`30.0%`).
- **`IBM Granite-3.1-1B-A400M` (`768` MoE Experts, `W3G128`):** `<BOS>` self-dreams increase minimum expert hits **`7.1×`** over WikiText (`121` vs. `17`, `0.00%` starved `<50`), and `DreamSplit-MoE` recovers **`100.0%` of FP16 ARC-Easy (`60.0%`)** while cutting WikiText PPL `-26%` below `WikiText-GPTQ`.

---

## Repository Layout

```text
dream-llm/
├── pyproject.toml
├── LICENSE
├── README.md
├── src/dream/
│   ├── __init__.py       # Top-level exports
│   ├── bos.py            # Unconditional <BOS> self-excavation & subspace extraction
│   ├── nullspace.py      # DreamNull continual SFT / GRPO / OPD gradient hooks
│   ├── walk.py           # DreamWalk nullspace weight exploration
│   ├── quant.py          # DreamQuant-BOS (GPTQ) & DreamAWQ-BOS (AWQ)
│   ├── split.py          # DreamSplit & real uint8 bit-packed 2-bit + INT8 Core
│   ├── wanda.py          # DreamWanda-BOS & DreamSplit-Wanda (50% & 2:4 pruning)
│   ├── sidefile.py       # DreamSide 1/2/3-bit base-recovery delta side files
│   └── cli.py            # `dream` CLI entrypoint
├── examples/
│   ├── quickstart_dreamsplit_2bit.py
│   ├── quickstart_dreamnull_sft.py
│   └── quickstart_dreamwalk.py
└── tests/
    └── test_dream_core.py
```

---

## Author & Citation

**Pornsiri Thabunsri** — Independent Researcher, Thailand  
Email: `thabunsri42@gmail.com` · ORCID: [`0009-0007-4565-6221`](https://orcid.org/0009-0007-4565-6221)

```bibtex
@misc{thabunsri2026dreamllm,
  title  = {dream-llm: Unified Zero-Data <BOS> Self-Excavation and Nullspace Toolkit for LLMs},
  author = {Thabunsri, Pornsiri},
  year   = {2026},
  url    = {https://github.com/pidsana42-lgtm/dream-llm}
}
```
