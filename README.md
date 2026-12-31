# `dream-llm` — Unified Zero-Data `<BOS>` Self-Excavation & Nullspace Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![Release: v0.5.0](https://img.shields.io/badge/release-v0.5.0-purple.svg)](https://github.com/pidsana42-lgtm/dream-llm/releases/tag/v0.5.0)

**One mathematical core — unconditional `<BOS>` self-excavation — powering continual learning, RL, distillation, weight-space exploration, sub-4-bit quantization (Dense & MoE), structured pruning, and base-model recovery with zero external data.**

---

## Core Idea

Seed any pretrained or unified LLM with **only its beginning-of-sequence token `<BOS>`** (or `<|endoftext|>` fallback) and sample $n=64$ unconditional rollouts (*self-dreams*, ~15–40 s on a single GPU). Accumulating layer input covariance $H_{\text{BOS}} = \frac{2}{N} X_{\text{BOS}}^\top X_{\text{BOS}}$ splits every linear layer's input space into two orthogonal zones:

1. **Protected Core** $\operatorname{span}(U)$ — the top-$r$ eigenvectors of $H_{\text{BOS}}$ ($\approx 1\text{--}4\%$ of dimensions), encoding the model's dominant language, code, and reasoning manifold.
2. **Nullspace** $P_\perp = I - U U^\top$ — the remaining $\approx 96\text{--}99\%$ orthogonal complement where gradients, exploration noise, quantization residuals, and pruning masks can operate without destroying prior capabilities.

---

## Algorithms Included

| Module | Algorithm | Purpose | External Data |
|---|---|---|---|
| `dream.bos` | **`<BOS>` Self-Excavation** | Unconditional rollout sampling (`seed`-reproducible), multi-arch layer discovery (`Llama`/`Qwen`/`Mistral`/`GPT-2`/`OPT`/`GPT-NeoX`/multimodal), aliasing-safe co-input grouping, Hessian accumulation, ridge-floored subspace extraction | **Zero** |
| `dream.nullspace` | **`DreamNull`** (SFT / GRPO / OPD) | Nullspace gradient hooks + **`NullspaceOptimizerWrapper`** enforcing exact post-step $\Delta W \leftarrow \Delta W(I - UU^\top)$ (zero leakage even under Adam/AdamW weight decay & adaptive scaling) | **Zero** |
| `dream.walk` | **`DreamWalk`** | **`BatchedDreamWalkContext`** (zero weight mutation, low-rank forward hooks, `<15 MB` overhead, $G$ independent walks in one batch) + **`DreamWalkContext`** (exact bit-for-bit FP16/BF16 snapshot restore) | **Zero** |
| `dream.quant` | **`DreamQuant-BOS` & `DreamAWQ-BOS`** | Zero-data 3-bit/4-bit simulated GPTQ & AWQ eliminating external calibration overfitting | **Zero** |
| `dream.split` + `dream.moe_split` + `dream.triton_kernel` + `dream.generate` | **`DreamSplit` & `DreamSplit-MoE`** | Dual-precision **INT8 `<BOS>` Core** + **real `uint8` bit-packed 2-bit Residual** with **Fused Triton 2-Bit + INT8 Core Kernels** and **`fast_generate()`** (`StaticCache` + `torch.compile`) for both **Dense** (`Qwen2.5-3B`: `37.93 tok/s` = `2.16×` FP16 eager, `3.73×` less VRAM) and **Shared-Core MoE** (`Granite-3.1-3B-A800M`, 1,280 experts: `45.07 tok/s` = `2.59×` FP16 eager, `3.74×` less VRAM; autograd-safe, `weights_only=True` save/load) | **Zero** |
| `dream.wanda` | **`DreamWanda-BOS` & `DreamSplit-Wanda`** | Zero-data 50% unstructured and hardware **2:4 structured pruning** with Exact Core Absorption | **Zero** |
| `dream.sidefile` | **`DreamSide`** | 1-bit / 2-bit / 3-bit `<BOS>`-OBS delta side files for base-model recovery (`-39%` 1-bit KL) | **Zero** |

---

## Installation

Pin to a tagged release for reproducibility:

```bash
pip install "git+https://github.com/pidsana42-lgtm/dream-llm.git@v0.5.0"
```

Or for local development:

```bash
git clone https://github.com/pidsana42-lgtm/dream-llm.git
cd dream-llm
pip install -e ".[dev]"
pytest -v
```

---

## v0.5.0 engineering changes

- Basis-only Dual-Gram SVD: for N < d, diagonalize the N × N Gram and lift the
  eigenvectors into the input space. The capped-token collector solves on CPU by
  default, does not materialize a dense Hessian, and may return less than the
  requested rank when the data are rank deficient. The old full-Hessian API is
  retained for dense OBS and quantization. Runtime, model forward memory and
  calibration fidelity depend on the model and sample count; no 7B–70B VRAM or
  speed claim has been measured for this release.
- Sketch anchors are the default for the AdamW-safe wrapper: store W_init U and
  correct W U after each step in row chunks. Anchor storage alone is reduced by
  d_in/r (e.g. 3200/64 = 50×); full mode remains available.
- Dense and MoE eager CUDA Triton launches autotune 1/2/4/8 warps per shape/device;
  graph capture uses the legacy safe launch. First eager call includes tuning
  overhead. T4 results below predate autotuning; L4/A100/H100 require validation.
- Push/PR CPU CI runs the complete pytest suite; CUDA-only tests need CUDA hardware.

## Model architecture coverage

The model-level routines discover real decoder projections rather than requiring
a specific MLP attribute such as `mlp.down_proj`. This release expands decoder
paths and supports the transposed Hugging Face GPT-2 `Conv1D` affine layout.
Quantization keeps the original Conv1D checkpoint layout; real packing replaces
only the selected projections, so unmodified layers retain their original shape.

| Architecture | Basis / targets | Fake quant + real 2-bit pack | Validation |
|---|---|---|---|
| Llama, Mistral, Qwen2/Qwen3 | Standard Linear | Yes | Offline tiny-config CPU tests; historical Qwen results separate |
| Gemma2, Phi3, OLMo2 | Standard Linear | Yes | Offline tiny-config CPU tests |
| OPT, GPT-NeoX, Falcon, BLOOM | Standard Linear | Yes | Offline tiny-config CPU tests |
| GPT-2 | HF Conv1D, opt-in target discovery | Yes; transposed view | Offline CPU fake quant, packed roundtrip, sketch, both Walk contexts |
| Granite-MoE, Mixtral, Qwen2/3-MoE, OLMoE | Supported expert layouts; routers stay floating | Explicit `include_moe=True` for supported blocks | Existing CPU layout tests and historical T4 results; not all model versions benchmarked |
| Multimodal language decoders, custom causal decoders | Candidate known paths or explicit `layer_path` | Conditional on decoder forwarding and supported affine modules | Not end-to-end certified |
| DeepSeek-style novel fused experts/MLA, state-space/hybrid, encoder-decoder, vision/audio towers | Matrix-level primitives where applicable | Not automatically certified | Requires dedicated adapters and validation |

The tiny configurations use random weights (no pretrained model downloads),
and validate mechanics, not downstream quality, speed or CUDA performance.
Do not assume the fast compiled generation path or a specialized MoE layout works
with every model. Use normal `model.generate` first for a new architecture.
Single-device decoder-only forward replay is the supported model-level pipeline;
device sharding, arbitrary remote code, custom state caches and encoder inputs
require separate work.

```python
from dream import discover_decoder_projections, collect_layer_bos_bases

# Explicit target selection works across MLP naming conventions and GPT-2 Conv1D.
targets = discover_decoder_projections(model, min_dim=64, include_conv1d=True)
targets = {name: module for name, module in targets.items()
           if name.endswith(("down_proj", "fc2", "dense_4h_to_h", "mlp.c_proj"))}
bases = {k: v.U for k, v in
         collect_layer_bos_bases(model, dreams, targets, rank=64, max_tokens=512).items()}
```

Custom causal decoder: `dream quant --model /path/to/model --layer-path backbone.layers`
(or `dream split` with the same argument). The path must refer to a nonempty
`nn.ModuleList`; the library never silently selects an arbitrary vision tower.

## Quickstart

### 1. Real Bit-Packed 2-Bit `DreamSplit` — Compress, Save & Reload

```bash
# Compress a supported CausalLM to real uint8 2-bit + shared INT8 <BOS> Core and save checkpoint
dream split --model Qwen/Qwen2.5-3B-Instruct --rank 64 --group-size 64 --save dreamsplit_3b.pt

# Or zero-data 3-bit DreamAWQ-BOS / DreamQuant-BOS (simulated fake-quant evaluation)
dream quant --model Qwen/Qwen2.5-7B-Instruct --method dreamawq --bits 3
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dream import pack_model_dreamsplit_2bit, save_dreamsplit_2bit, load_dreamsplit_2bit, fast_generate

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype=torch.float16).cuda()

pack_model_dreamsplit_2bit(model, tok, rank=64, group_size=64, n_dreams=64, seed=42)
save_dreamsplit_2bit(model, "dreamsplit_3b.pt", model_id="Qwen/Qwen2.5-3B-Instruct")

# Reload later onto any device with real packed 2-bit weights & shared INT8 cores intact:
reloaded = load_dreamsplit_2bit("dreamsplit_3b.pt", device="cuda")

# Use `fast_generate` (StaticCache + torch.compile CUDA graphs) to get full Triton benchmark speed
# (plain `model.generate()` runs eagerly at ~12-18 tok/s due to Python launch overhead):
ids = tok("Write a clean Python function merge_intervals(intervals):", return_tensors="pt").input_ids.cuda()
out = fast_generate(reloaded, ids, max_new_tokens=128)
```

### 2. `DreamNull` Continual Learning (AdamW-Safe!)

```python
import torch
from dream import (
    sample_bos_dreams, get_decoder_layers, collect_layer_bos_bases,
    NullspaceOptimizerWrapper,
)

dreams = sample_bos_dreams(model, tok, n_seqs=64, seq_len=128, seed=42)
targets = {f"l{i}": layer.mlp.down_proj for i, layer in enumerate(get_decoder_layers(model))}
decompositions = collect_layer_bos_bases(model, dreams, targets, rank=64, max_tokens=512)
bases = {k: v.U for k, v in decompositions.items()}

# Freeze non-target layers so only nullspace-protected weights update
target_params = {m.weight for m in targets.values()}
for p in model.parameters():
    p.requires_grad_(p in target_params)

# NullspaceOptimizerWrapper subclasses Optimizer (works with LR schedulers!) and projects
# both gradients and cumulative weight deltas. Keep trainable weights in FP32 (+ autocast).
opt = NullspaceOptimizerWrapper(
    torch.optim.AdamW([m.weight for m in targets.values()], lr=2e-5, weight_decay=0.01),
    targets, bases, anchor_mode="sketch",
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
```

### 3. `DreamWalk` Zero-Drift Batched Exploration

```python
from dream import BatchedDreamWalkContext

# Zero weight mutation, <15 MB hook overhead, G=3 independent walks in ONE forward pass!
# Start conservative (sigma=0.08–0.15); raise to 0.25–0.30 for hard reasoning Pass@k.
inputs = tok([prompt] * 3, return_tensors="pt").to(model.device)
with BatchedDreamWalkContext(targets, bases, sigma=0.10, rank=16, batch_size=3, seed=42):
    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
```

---

## Key Verified Results

### 1. Zero-Data 3-Bit Quantization across 7 Unified Models (`1B–7B`, `W3G128`, matched `8,192` tokens)

| Method (`W3G128`, 7-Model Mean) | Calibration Data | Wiki PPL ↓ | Code PPL ↓ | Math PPL ↓ | ARC-Easy ↑ | GSM8K ↑ |
|---|---|---:|---:|---:|---:|---:|
| RTN | None | 1123.21 | 2356.50 | 518.95 | 50.71% | 8.00% |
| Random-Token-GPTQ | Random IDs | 33.47 | 7.49 | 11.31 | 55.43% | 9.14% |
| WikiText-GPTQ | WikiText-2 | 23.46 | 7.83 | 9.13 | 54.71% | 10.57% |
| Code-GPTQ | MBPP Python | 47.22 | **5.10** | 9.88 | 55.86% | 14.00% |
| **DreamQuant-BOS (Ours)** | **Zero (`<BOS>`)** | 28.60 | 5.78 | 8.47 | 59.29% | 20.86% |
| WikiText-AWQ | WikiText-2 | 20.91 | 5.40 | 7.68 | **61.71%** | 17.71% |
| **DreamAWQ-BOS (Ours)** | **Zero (`<BOS>`)** | **20.83** | 5.29 | **7.56** | 60.86% | **23.43%** |

### 2. Real Bit-Packed 2-Bit `DreamSplit` (`Qwen2.5-3B-Instruct`, NVIDIA T4)

| Arm | Transformer Layers VRAM | Total CUDA VRAM | Pure-PyTorch Speed | Qualitative Generation (`merge_intervals`, GSM8K, Science) |
|---|---:|---:|---:|---|
| FP16 Baseline | `5,549.5 MB` | `6,285.6 MB` | `22.15 tok/s` | Coherent code, math, Thai & science |
| Real Packed `W2G64` WikiText-GPTQ | `867.5 MB` (`6.40×`) | `1,498.9 MB` | `2.17 tok/s` | **Total collapse** (infinite repetition loops on 4/4 prompts) |
| **Real Packed `W2G64` DreamSplit (INT8 `r=64`)** | **`973.1 MB` (`5.70×`)** | **`1,605.4 MB` (`3.91×`)** | `2.12 tok/s` | **Coherent Python, step-by-step LaTeX math & science** (`+105.6 MB` core overhead) |

#### Coalesced Fused Triton 2-Bit + INT8 Core Kernel (`v0.3.2`, Verified on NVIDIA Tesla T4)

`RealPacked2BitLinear` automatically converts packed weights in-place on first CUDA forward to a coalesced `(words, d_out)` layout (zero duplicate VRAM, unchanged `.pt` checkpoint format) and executes **2-bit residual + INT8 `<BOS>` Core (`A_q @ z`) + bias** in a **single Triton kernel launch** (`int32` 16-weight loads, per-group scale/zero loads, shared co-input `z = U^T x` cache across `q/k/v` & `gate/up`, and PyTorch `custom_op` registration for `torch.compile(..., fullgraph=True)`). Verified **86/86 pytest tests passing on real Tesla T4 CUDA** (`torch 2.14.1+cu130`).

**1. End-to-End `Qwen2.5-3B-Instruct` Generation (`128` new tokens, greedy, dedicated Tesla T4 — [results_triton_v032_r2_t4.json](benchmarks/results_triton_v032_r2_t4.json)):**

| Backend (`Qwen2.5-3B-Instruct`) | Model Weights VRAM | End-to-End Speed | vs Pure-PyTorch 2-Bit | vs FP16 Eager |
|---|---:|---:|---:|---:|
| FP16 Baseline (Eager cuBLAS) | `6,271.0 MB` | `17.54 tok/s` | — | `1.00×` |
| FP16 Baseline (`torch.compile` + `StaticCache`, `fullgraph=True`) | `6,271.0 MB` | `8.75 tok/s` | — | `0.50×` |
| Pure-PyTorch 2-Bit (`W2G64` + INT8 Core `r=64`, Eager) | `1,601.9 MB` (`3.91×` less) | `1.92 tok/s` | `1.00×` | `0.11×` |
| Fused Triton 2-Bit (`v0.3.2`, Eager) | `1,679.5 MB` (`3.73×` less) | `12.23 tok/s` | `6.37×` | `0.70×` |
| **Fused Triton 2-Bit (`v0.3.2`, `torch.compile` + `StaticCache`, `fullgraph=True`)** | **`1,679.5 MB` (`3.73×` less)** | **`37.93 tok/s`** | **`19.76×` faster** | **`2.16×` faster** |

**2. Single-Layer & Co-Input Group Decode Latency (`M=1` token, dedicated Tesla T4, `W2G64` + INT8 Core `r=64`):**

| Layer / Co-Input Group | FP16 cuBLAS | Pure-PyTorch 2-Bit | **Fused Triton 2-Bit (`v0.3.2`, shared `U`)** | vs PyTorch 2-Bit | vs FP16 |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-3B k_proj` (`256 × 2048`) | `0.023 ms` | `0.441 ms` | `0.079 ms` | `5.59×` | `0.29×` |
| `Qwen2.5-3B q_proj` (`2048 × 2048`) | `0.051 ms` | `1.014 ms` | `0.081 ms` | `12.54×` | `0.62×` |
| `Qwen2.5-3B mlp.gate_proj` (`11008 × 2048`, excl. `x @ U`) | `0.181 ms` | `3.683 ms` | **`0.079 ms`** | **`46.79×`** | **`2.29×` faster** |
| `Qwen2.5-3B mlp.down_proj` (`2048 × 11008`, excl. `x @ U`) | `0.179 ms` | `3.656 ms` | `0.187 ms` | `19.52×` | `0.95×` |
| `Llama-3-8B mlp.gate_proj` (`14336 × 4096`, excl. `x @ U`) | `0.487 ms` | `9.535 ms` | **`0.181 ms`** | **`52.62×`** | **`2.69×` faster** |
| `Qwen2.5-3B gate_proj + up_proj` (incl. shared `x @ U`) | `0.404 ms` | — | **`0.243 ms`** | — | **`1.67×` faster** |
| `Qwen2.5-3B q/k/v` (incl. shared `x @ U`) | `0.070 ms` | — | `0.328 ms` | — | `0.21×` |

> **Honest note:** In eager mode (`model.generate()`), Python/kernel launch overhead on small `q/k/v` projections limits `Qwen2.5-3B` to `12.23 tok/s` (`0.70×` FP16 eager). Using **`fast_generate()`** (CUDA graphs via `torch.compile(mode="reduce-overhead", fullgraph=True)` + `StaticCache`) eliminates launch overhead and unlocks **`37.93 tok/s`** (**`2.16×` faster than FP16 eager `17.54 tok/s`**) at **`3.73×` lower model VRAM (`1.68 GB` vs `6.27 GB`)**. Note that in the same `StaticCache` benchmark FP16 compiled regressed to `8.75 tok/s`, so all headline speedups compare against the faster FP16 eager baseline (`17.54 tok/s`). Single-layer rows measure the fused Triton GEMV + INT8 core kernel given pre-projected `z = x @ U`; the co-input group rows (`gate_proj + up_proj` `1.67×`, `q/k/v` `0.21×`) include the shared `x @ U` cost. Reproduce with `python benchmarks/bench_triton_2bit.py --compile`.

#### Live Side-by-Side 2-Bit Output Contrast (Verbatim Greedy $T=0$, Real `uint8`-Packed `Qwen2.5-3B-Instruct`)

| Prompt | Real Packed 2-Bit `WikiText-GPTQ` (`1.50 GB` CUDA) | Real Packed 2-Bit `DreamSplit` (`1.61 GB` CUDA, Zero Data) |
|---|---|---|
| **Python:** `Write a clean Python function merge_intervals(intervals)...` | ````# # Python function\n # Python function\n # Python function...```` *(infinite loop)* | ````def merge_intervals(intervals): sorted_intervals = sorted(intervals) ...```` *(valid structured Python code)* |
| **GSM8K Math:** `Maya buys 4 boxes of 6 cupcakes, gives 9 away, bakes 15...` | *"Certainly, you is Qwen, the AI system that I created, not a user... Let me explain why I am not a user."* *(total collapse)* | *"1. Initial Setup: 4 boxes × 6 cupcakes = 24 initial cupcakes... 2. Remaining Cupcakes After Distribution..."* *(coherent step-by-step LaTeX)* |
| **Science:** `Why does ice float on liquid water, and why is it important for aquatic life?` | *"Your Qwen, the fictional character, is not Qwen... Let's assume that Qwen is a fictional character..."* *(persona hallucination loop)* | *"Ice floats on liquid water due to its crystallization properties... acts as a protective layer that keeps organisms from freezing..."* *(on-topic coherent answer)* |

> **Honest caveat (Tail Languages):** On a Thai prompt, `DreamSplit` 2-bit stayed polite and non-looping (unlike `WikiText-GPTQ`'s *"I am Qwen..."* loop) but switched to Chinese — because Thai is a small tail of `Qwen2.5-3B`'s unconditional `<BOS>` prior.

- **Benchmark metrics (`Qwen2.5-3B-Instruct`, `W2G64`, `2.81` eff. bits/param):** `DreamSplit-INT8` achieves **Code PPL `5.90`** (`3.98×` better than `WikiText-GPTQ 23.51`, `2.28×` better than iso-bitwidth `WikiSplit 13.43`) and **ARC-Easy `61.0%`** (`+14.0 pp` over `WikiSplit 47.0%`). At `W3G128` (`3.55b`), `DreamSplit` reaches **`32.0%` GSM8K** (exceeding FP16 `30.0%`).
- **MoE (`IBM Granite-3.1-1B-A400M`, `768` Experts, `W3G128`):** `<BOS>` self-dreams increase minimum expert hits **`7.1×`** over WikiText (`121` vs. `17`, `0.00%` starved `<50`), and `DreamSplit-MoE` recovers **`100.0%` of FP16 ARC-Easy (`60.0%`)** while cutting WikiText PPL `-26%` below `WikiText-GPTQ`.

#### Shared-Core MoE 2-Bit Fused Triton Kernel (`v0.4.0+`, Verified on NVIDIA Tesla T4)

`include_moe=True` packs all `E` experts of each sparse MoE layer into two real `uint8` bit-packed 2-bit banks (`gate+up` and `down`) that share **one** FP16 `<BOS>` basis `U_shared` per stage (Granite-MoE, Mixtral, Qwen2/3-MoE, OLMoE; `transformers 4.45–5.x`). At decode time, every MoE layer executes only two `z = x @ U_shared` projections and two fused Triton launches regardless of `E` and `top_k`, reading **only the routed experts' weights** (`k` of `E`). Basis and Hessian statistics come from all tokens entering the MoE block, eliminating expert starvation for unrouted experts. Passing `experts_only=True` keeps tiny attention layers in FP16 while packing 100% of MoE expert banks to 2-bit Shared-Core (`3.6×–3.7×` full-model VRAM reduction). Verified **`174/174` pytest tests passing on real Tesla T4 CUDA** (`torch 2.14.1+cu130`).

```python
from dream import pack_model_dreamsplit_2bit, save_dreamsplit_2bit, load_dreamsplit_2bit, fast_generate

# Pack all MoE experts (keeping tiny attention layers in FP16 for highest quality):
pack_model_dreamsplit_2bit(
    model, tok, rank=64, group_size=64, include_moe=True, experts_only=True
)
save_dreamsplit_2bit(model, "granite_3b_moe_2bit.pt")
model = load_dreamsplit_2bit("granite_3b_moe_2bit.pt", device="cuda")
out = fast_generate(model, ids, max_new_tokens=128)  # compiled CUDA-graph decode
```

**1. End-to-End Real Bit-Packed MoE Models (`128` new tokens, greedy, dedicated Tesla T4, `experts_only=True`, `rank=64`, `W2G64` — [3B JSON](benchmarks/results_moe_v040_3b_clean_t4.json), [1B JSON](benchmarks/results_moe_v040_1b_clean_t4.json)):**

| Model (`transformers 5.24.1`, T4) | Weights VRAM | Checkpoint Disk | FP16 Eager | PyTorch 2-Bit | Triton Eager (`generate()`) | **Triton Compiled (`fast_generate()`)** | WikiText-2 PPL (16k tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Granite-3.1-3B-A800M`** (`1,280` experts) | `6,607.5 → 1,764.8 MB` (**`3.74×` less**) | `1,877.4 MB` | `17.38 tok/s` | `3.02 tok/s` | `13.93 tok/s` (`0.80×`) | **`45.07 tok/s`** (**`2.59×` FP16**, `14.9×` PyTorch) | `19.099` *(FP16 `7.802`)* |
| **`Granite-3.1-1B-A400M`** (`768` experts) | `2,669.7 → 739.7 MB` (**`3.61×` less**) | `840.2 MB` | `24.47 tok/s` | `4.34 tok/s` | `18.10 tok/s` (`0.74×`) | **`69.07 tok/s`** (**`2.82×` FP16**, `15.9×` PyTorch) | `39.871` *(FP16 `9.121`)* |

> **Honest quality caveat for 2-bit MoE (`W2G64`):** Extreme 2-bit quantization of small sparse MoEs trades substantial perplexity for VRAM/speed (`Granite-3B` WikiText-2 PPL rises `7.802 → 19.099`; `Granite-1B` rises `9.121 → 39.871`). In the 128-token `merge_intervals` sample, `Granite-3B` outputs valid function signature, docstring, and sorting before truncating at the 128-token limit (prior to the merge loop, so functional correctness is unverified), while `Granite-1B` produces syntactically valid Python whose merge logic is **incorrect** (does not actually merge intervals). Use `W3G128` (`dream split` / simulated MoE or larger backbones) when higher fidelity is required.

**2. MoE Layer Microbenchmark (`M=1` token, rotating routed experts every step, basis projection included, dedicated Tesla T4):**

| MoE Expert Bank (`W2G64` + Shared INT8 Core `r=64`) | Bank Size (FP16 → 2-Bit) | `gate_up` Triton vs FP16 | `gate_up` vs PyTorch 2-Bit | Full Expert Stage vs FP16 | Full Stage vs PyTorch 2-Bit |
|---|---:|---:|---:|---:|---:|
| **`Granite-3.1-3B-A800M` (actual `E=40`, `k=8`, `1536/512`)** | `188.7 → 36.5 MB` (`5.17×`) | `1.23×–1.26×` | `26.4×–27.6×` | **`0.93×–0.96×`** *(slightly slower eager)* | `13.5×` |
| `Granite-3B-style` (`E=40`, `k=8`, `2048/512`) | `251.7 → 47.8 MB` (`5.27×`) | `1.41×–1.52×` | `28.4×–28.9×` | `1.15×–1.24×` | `12.3×–13.9×` |
| `Qwen-MoE-style` (`E=64`, `k=8`, `2048/1408`) | `1,107.3 → 194.0 MB` (`5.71×`) | **`3.25×–3.46×`** | `67.7×–68.1×` | **`1.71×–1.78×`** | `24.4×–24.6×` |
| `Large-MoE` (`E=128`, `k=8`, `4096/1536`) | `4,831.8 → 816.3 MB` (`5.92×`) | **`3.05×–3.93×`** | `66.9×–68.6×` | **`1.75×–2.83×`** | `33.9×–53.5×` |

> Note: On the tiny actual `Granite-3.1-3B-A800M` intermediate width (`1536/512`), eager microbench full-stage latency is `0.93×–0.96×` FP16 due to launch overhead, while end-to-end compiled decoding (`fast_generate()`) reaches `45.07 tok/s` (`2.59×` FP16 eager). Larger expert dimensions (`Qwen-MoE`, `Large-MoE`) win decisively even in eager mode.

Reproduce the microbenchmarks and end-to-end Granite-MoE measurements with:
```bash
python benchmarks/bench_moe_2bit.py --model ibm-granite/granite-3.1-3b-a800m-instruct --experts-only --ppl-tokens 16384
```

### 3. `DreamWalk` Zero-Drift Weight-Space Exploration

- **Stability (`DeepSeek-R1-Distill-Qwen-1.5B`, matched norm $\sigma=0.08$):** Cuts validation $\Delta$PPL by **`45×`** (`+0.005` vs. `+0.237` for isotropic PSN) and KL drift by **`40%`** (`0.0385` vs. `0.0639`), while principal-subspace noise diverges to `5.5 × 10^6` PPL at $\sigma=0.06$.
- **Hard Reasoning (`48` tasks: `24` Knights & Knaves + `24` MATH-500 L4–5, `Qwen2.5-1.5B-Instruct`, $K=8$):** At matched $\sigma=0.25$, `DreamWalk` achieves **`3.0×` higher Pass@8** (`37.50%` vs. `12.50%` isotropic PSN) and **`2.3×` lower collapse** (`0.78%` vs. `1.82%`). Pure greedy `DreamWalk` ($T=0$, $\sigma=0.30$) reaches **`33.33%` Pass@8** with the lowest collapse rate across all arms (`0.52%` vs. `1.56%` for standard $T=0.7$ sampling).
- **80-Problem GSM8K (`Qwen2.5-1.5B-Instruct`, $K=8$, pure greedy $T=0$):** Pure-greedy `Hard DreamWalk` ($r=64, \sigma=0.25$) reaches **`42.50%` Maj@8** (`+15.0 pp` over `T=0.7` `27.50%`), **`27.50%` Pass@1** (`+8.75 pp`), and **`68.75%` Pass@8** (`+7.50 pp`) with `0.00%` collapse; continuous **`Spectral DreamWalk`** ($\tau=0.20, \sigma=0.25$) reaches **`73.75%` Pass@8** (`+17.50 pp` over isotropic PSN `56.25%`, $p \approx 0.02$; `+12.50 pp` over `T=0.7` `61.25%`, $p \approx 0.09$ at $n=80$, so larger multi-seed sweeps of 300+ tasks are recommended to establish tighter confidence intervals against `T=0.7`) with `0.00%` collapse.
- **Online GRPO (`60` steps on hard K&K):** Cuts zero-variance rollout groups from `97.08%` (standard GRPO) and `92.50%` (PSN-GRPO) down to **`27.92%`** (`6.2%–7.5%` through step 40).

---

## Known Limitations & Design Notes

We prefer being transparent about current scope and trade-offs:

1. **Simulated vs. Real-Packed Quantization:** `dream quant` (`dream.quant`) performs *simulated* (fake-quantized FP16/BF16) GPTQ/AWQ for fast perplexity/accuracy benchmarking and does **not** reduce disk/VRAM footprint. Use `dream split` (`pack_model_dreamsplit_2bit` / `save_dreamsplit_2bit` / `load_dreamsplit_2bit`) for **real `uint8` 4×-packed 2-bit** VRAM and file-size reduction (`5.70×` transformer layer reduction).
2. **2-Bit Inference Backend (`Triton` vs. Pure PyTorch):** On Linux/WSL2/Colab CUDA GPUs with Triton installed, `RealPacked2BitLinear` automatically dispatches inference decoding (`M <= 16` tokens, non-autograd) to our coalesced single-launch fused Triton 2-bit + INT8 core kernel (reaching `37.93 tok/s` compiled / `2.16×` FP16 eager on Tesla T4). Standard Windows PyTorch builds do not bundle Triton (use Linux, WSL2, or Colab for Triton acceleration), and batches with `M > 16` active tokens or inputs requiring gradients (`requires_grad=True`, e.g. LoRA training) automatically fall back to the pure-PyTorch path so autograd remains exact.
3. **`<BOS>` Prior Tail Languages & Rare Domains:** `<BOS>` self-dreams protect capabilities proportionally to their prevalence in the model's unconditional prior. Low-frequency tail languages (e.g., Thai in a predominantly English/Chinese model such as `Qwen2.5-3B`) may degrade more at aggressive 2-bit compression than English/code/math.
4. **DreamWalk Concurrency & Noise Scale:** Use `BatchedDreamWalkContext` (forward hooks, zero weight mutation, `<15 MB` overhead) whenever running batched rollouts or avoiding memory duplication. In-place `DreamWalkContext` restores weights bit-identically via snapshot copy (pass `backup_on_cpu=True` to avoid GPU RAM duplication), but is not safe for concurrent multi-request serving. Start with conservative `sigma=0.05–0.15` before pushing to `0.25–0.30`.
5. **DreamNull Precision & Scope:** `NullspaceOptimizerWrapper` subclasses `torch.optim.Optimizer` (compatible with PyTorch LR schedulers), guards against pure-FP16 AdamW NaN underflow, and warns on pure-BF16 rounding leakage — keep trainable parameters in `torch.float32` (with `torch.amp.autocast` for fast FP16/BF16 forward/backward) for `<1e-6` core leakage. Freeze non-target layers manually if desired. Full GRPO/OPD training loops and paper benchmark reproduction scripts are released in the companion paper Zenodo archives.
6. **Architecture, MoE & Checkpoint Safety:** `pack_model_dreamsplit_2bit()` and `quantize_model_dream()` raise a clear `RuntimeError` if 0 `nn.Linear` layers are found (e.g., legacy `GPT-2` `Conv1D`) and warn if unrouted/3D MoE experts are skipped. `pack_model_dreamsplit_2bit(..., include_moe=True)` bit-packs the experts of sparse MoE blocks (Granite-MoE, Mixtral, Qwen2/3-MoE, OLMoE; transformers 4.45 through 5.x) and leaves unrecognized MoE layouts untouched with a warning; `dreamsplit_quantize_moe_experts()` remains available for simulated MoE quantization. MoE checkpoints must be reloaded with a transformers version that uses the same MoE block layout. Checkpoints saved via `save_dreamsplit_2bit()` reload via `torch.load(..., weights_only=True)` and preserve non-packed parameter dtypes (FP16/BF16) without FP32 VRAM bloat.

---

## Repository Layout

```text
dream-llm/
├── pyproject.toml
├── LICENSE
├── README.md
├── src/dream/
│   ├── __init__.py       # Top-level exports
│   ├── bos.py            # Unconditional <BOS> self-excavation, multi-arch & co-input grouping
│   ├── nullspace.py      # DreamNull gradient hooks + AdamW-safe NullspaceOptimizerWrapper
│   ├── walk.py           # BatchedDreamWalkContext (zero-mutation hooks) & DreamWalkContext
│   ├── quant.py          # DreamQuant-BOS (GPTQ) & DreamAWQ-BOS (AWQ)
│   ├── split.py          # DreamSplit, DreamSplit-MoE, real uint8 2-bit pack/save/load
│   ├── moe_split.py      # Shared-core MoE: packed 2-bit expert banks & HuggingFace MoE block adapters
│   ├── triton_kernel.py  # Fused Triton 2-bit dequant-GEMV kernels, dense & MoE (auto CUDA dispatch)
│   ├── generate.py       # `fast_generate`: StaticCache + torch.compile CUDA-graph decoding
│   ├── wanda.py          # DreamWanda-BOS & DreamSplit-Wanda (50% & 2:4 pruning)
│   ├── sidefile.py       # DreamSide 1/2/3-bit base-recovery delta side files
│   └── cli.py            # `dream` CLI entrypoint
├── examples/
│   ├── quickstart_dreamsplit_2bit.py
│   ├── quickstart_dreamnull_sft.py
│   └── quickstart_dreamwalk.py
├── benchmarks/
│   ├── bench_triton_2bit.py
│   └── bench_moe_2bit.py
└── tests/
    ├── test_dream_core.py
    ├── test_generate.py
    ├── test_triton_fused.py
    ├── test_moe_triton.py
    ├── compiled_decode_check.py
    └── moe_decode_check.py
```

---

## Related Work & Attribution

`dream-llm` builds directly on and extends several prior lines of work that should be credited alongside this repository:

- **BOS-Seeded Self-Calibration:** Williams, Chrysostomou & Aletras (*Self-calibration for Language Model Quantization and Pruning*, NAACL 2025, `arXiv:2410.17170`) introduced `<BOS>`-seeded model-generated calibration for GPTQ, AWQ, and pruning methods. `dream.quant` (`DreamQuant-BOS` / `DreamAWQ-BOS`) and `dream.wanda` evaluate and extend this mechanism; `DreamSplit` extends it with shared INT8 cores and real bit-packed dense/MoE Triton kernels.
- **Low-Rank + 2-Bit Decomposition:** **CALDERA** (Saha et al., 2024, `arXiv:2405.18886`) introduced $Q + LR$ 2-bit plus low-rank weight decomposition; `DreamSplit` anchors the basis to shared `<BOS>` self-excavation across co-input dense projections and across all $E$ MoE experts with closed-form Exact Core Absorption.
- **Nullspace Continual Learning:** **GPM** (Saha et al., ICLR 2021) and **Adam-NSCL** (Wang et al., CVPR 2021; `arXiv:2207.12061` and follow-ups such as **NSPO** ICLR 2026 / **OGE** 2026) pioneered orthogonal gradient projection to prevent forgetting; `DreamNull` eliminates external replay/old-task buffers by excavating the protected subspace solely from `<BOS>` self-dreams.
- **Weight-Space Exploration & Pruning:** **PSN-RLVR** (`arXiv:2602.02555`) introduced isotropic parameter-space noise for reasoning RLVR (`DreamWalk` restricts noise to the `<BOS>` nullspace/spectral filter with zero-mutation batched hooks); **Wanda** (Sun et al., ICLR 2024) and **REAP** (Lasby et al., 2025) underpin dense 2:4 and physical MoE expert pruning.

---

## Four Flagship Pillars (consolidation roadmap)

| Pillar | Research scope | Existing Zenodo concept DOI |
|---|---|---|
| 1 · DreamNull | Knowledge editing / protected subspaces | [10.5281/zenodo.25718335](https://doi.org/10.5281/zenodo.25718335) |
| 2 · DreamNull-Continual | GRPO + OPD + test-time training (TTT); distinct from editing | [10.5281/zenodo.25805254](https://doi.org/10.5281/zenodo.25805254) |
| 3 · DreamSplit | Split + Quant + Prune: dense and MoE compression | [10.5281/zenodo.25810092](https://doi.org/10.5281/zenodo.25810092) |
| 4 · DreamWalk | Zero-drift spectral exploration (not a training/compression claim) | [10.5281/zenodo.25810884](https://doi.org/10.5281/zenodo.25810884) |

Earlier OPD, Quant-BOS and Prune reports remain separate archival records; planned
v2 versions consolidate their results. TTT is being consolidated into Pillar 2,
not represented as a separate published paper. The DOI links above are existing
records, not a claim that the v2 versions are already published.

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
