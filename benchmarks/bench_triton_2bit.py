"""Correctness & Throughput Benchmark for the Fused Triton 2-Bit GEMV Kernel (dream-llm v0.3.2).

Benchmarks the FULL `RealPacked2BitLinear` (2-bit residual + fused INT8 core + shared U projection):
  [1] numerical parity vs the pure-PyTorch reference
  [2] single-layer decode latency vs FP16 cuBLAS, plus BLOCK_N and Split-K ablations of the bare kernel
  [3] co-input groups (q/k/v, gate/up) that share one U projection
  [4] end-to-end `Qwen2.5-3B-Instruct` greedy decode, eager and (`--compile`) torch.compile + StaticCache

The projection cache (`z = x @ U`) is cleared before every timed step, because in a real decode each
token brings a new input. Timing repeated calls on one `x` would hide the projection cost.

Usage: python benchmarks/bench_triton_2bit.py [--compile] [--skip-e2e] [--out results.json]
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import time
import traceback

import torch
import torch.nn as nn

import dream_subspace
from dream_subspace.split import RealPacked2BitLinear, SharedInt8Basis
from dream_subspace.triton_kernel import TRITON_AVAILABLE, _plan_gemv, can_use_triton_2bit, triton_2bit_linear

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
PROMPT = "Write a clean Python function `merge_intervals(intervals)` that merges overlapping intervals."
CO_INPUT_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def bench_ms(fn, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def random_basis(d_in: int, rank: int = 64) -> SharedInt8Basis:
    return SharedInt8Basis(torch.linalg.qr(torch.randn(d_in, rank, device="cuda"))[0]).cuda()


def random_layer(d_out, d_in, basis, group_size=64, bias=None, use_triton=True) -> RealPacked2BitLinear:
    n_g = (d_in + group_size - 1) // group_size
    return RealPacked2BitLinear(
        d_out,
        d_in,
        (torch.rand(d_out, n_g, device="cuda") * 0.05 + 0.01).half(),
        (torch.rand(d_out, n_g, device="cuda") * 3.0).half(),
        torch.randint(0, 4, (d_out, d_in), dtype=torch.uint8, device="cuda"),
        bias=bias,
        A_fp=torch.randn(d_out, basis.U_q.shape[1], device="cuda") * 0.05,
        shared_basis=basis,
        group_size=group_size,
        use_triton=use_triton,
    ).cuda()


def with_backend(layer: RealPacked2BitLinear, use_triton: bool):
    layer.use_triton = use_triton
    return layer


def check_parity() -> None:
    print("\n[1] Parity (fused Triton vs pure-PyTorch FP32 reference, FP16 inputs):")
    for d_out, d_in, gs, r, has_bias, m in [
        (2048, 2048, 64, 64, True, 1),
        (2048, 2048, 64, 64, False, 8),
        (11008, 2048, 64, 64, False, 1),
        (2048, 11008, 64, 64, False, 1),
        (256, 2048, 64, 64, True, 1),
        (4096, 4096, 128, 64, False, 1),
        (128, 130, 64, 8, True, 4),
        (128, 130, 64, 8, True, 1),
    ]:
        torch.manual_seed(0)
        bias = torch.randn(d_out, device="cuda").half() * 0.1 if has_bias else None
        layer = random_layer(d_out, d_in, random_basis(d_in, r), gs, bias)
        x = torch.randn(1, m, d_in, device="cuda", dtype=torch.float16)
        assert can_use_triton_2bit(x, layer.qweight, gs)
        y_ref = with_backend(layer, False)(x.float())
        y_tri = with_backend(layer, True)(x).float()
        max_diff = (y_ref - y_tri).abs().max().item()
        rel = ((y_ref - y_tri).norm() / y_ref.norm().clamp(min=1e-6)).item()
        plan = _plan_gemv(d_out, layer.scales.shape[0], gs)
        print(
            f"  ({d_out:5d}x{d_in:5d}, gs={gs:3d}, M={m}, bias={str(has_bias):5s}, block_n={plan.block_n:3d}, "
            f"split_k={plan.split_k}) max_diff={max_diff:.5f} rel={rel:.6f}"
        )
        assert rel < 5e-3, f"Parity failed: rel={rel}"


def bench_layers() -> dict:
    print("\n[2] Full RealPacked2BitLinear decode latency (M=1, U projection included):")
    results = {}
    for label, d_out, d_in in [
        ("Qwen3B_q_proj (2048x2048)", 2048, 2048),
        ("Qwen3B_k_proj (256x2048)", 256, 2048),
        ("Qwen3B_mlp_gate (11008x2048)", 11008, 2048),
        ("Qwen3B_mlp_down (2048x11008)", 2048, 11008),
        ("Llama3_8B_mlp_gate (14336x4096)", 14336, 4096),
    ]:
        basis = random_basis(d_in)
        layer = random_layer(d_out, d_in, basis)
        fp16 = nn.Linear(d_in, d_out, bias=False, device="cuda", dtype=torch.float16)
        x = torch.randn(1, 1, d_in, device="cuda", dtype=torch.float16)

        def cold():
            basis.clear_cache()
            return layer(x)

        ms_fp16 = bench_ms(lambda: fp16(x))
        with_backend(layer, False)
        ms_pt = bench_ms(cold, iters=50)
        with_backend(layer, True)
        ms_cold = bench_ms(cold)
        ms_shared = bench_ms(lambda: layer(x))  # cost of the 2nd/3rd projection of a co-input group

        # The layer now holds the coalesced layout, so its buffers feed the bare kernel directly
        args = (x, layer.qweight, layer.scales, layer.zeros, d_out, 64, None, basis.project_x(x), layer.A_q, layer.A_s)
        weight_bytes = sum(t.nbytes for t in (layer.qweight, layer.scales, layer.zeros, layer.A_q))
        ablation = {f"block_n_{n}": bench_ms(lambda: triton_2bit_linear(*args, block_n=n)) for n in (32, 64, 128)}
        ablation["split_k_2"] = bench_ms(lambda: triton_2bit_linear(*args, split_k=2))
        ms_project = bench_ms(lambda: (basis.clear_cache(), basis.project_x(x)))

        results[label] = {
            "fp16_ms": round(ms_fp16, 4),
            "pytorch_2bit_ms": round(ms_pt, 4),
            "triton_2bit_ms": round(ms_cold, 4),
            "triton_2bit_shared_u_ms": round(ms_shared, 4),
            "project_u_ms": round(ms_project, 4),
            "kernel_only_ms": {k: round(v, 4) for k, v in ablation.items()},
            "default_block_n": _plan_gemv(d_out, layer.scales.shape[0], 64).block_n,
            "weight_gb_per_s": round(weight_bytes / ms_shared / 1e6, 1),
            "speedup_vs_pytorch_2bit": round(ms_pt / ms_cold, 2),
            "speedup_vs_fp16": round(ms_fp16 / ms_cold, 2),
        }
        print(
            f"  {label:32s} | FP16={ms_fp16:.3f}ms | PyTorch-2b={ms_pt:.3f}ms | Triton-2b={ms_cold:.3f}ms "
            f"({ms_pt / ms_cold:.1f}x vs PT, {ms_fp16 / ms_cold:.2f}x vs FP16) | z cached={ms_shared:.3f}ms "
            f"({results[label]['weight_gb_per_s']} GB/s) | x@U={ms_project:.3f}ms\n"
            f"  {'':32s} |   kernel only: " + ", ".join(f"{k}={v:.3f}ms" for k, v in ablation.items())
        )
    return results


def bench_groups() -> dict:
    print("\n[3] Co-input groups sharing one U projection (M=1):")
    results = {}
    for label, d_in, d_outs in [
        ("Qwen3B_qkv", 2048, (2048, 256, 256)),
        ("Qwen3B_gate_up", 2048, (11008, 11008)),
    ]:
        basis = random_basis(d_in)
        layers = [random_layer(d_out, d_in, basis) for d_out in d_outs]
        fp16 = [nn.Linear(d_in, d_out, bias=False, device="cuda", dtype=torch.float16) for d_out in d_outs]
        x = torch.randn(1, 1, d_in, device="cuda", dtype=torch.float16)

        def step(share: bool):
            basis.clear_cache()
            for layer in layers:
                layer(x)
                if not share:
                    basis.clear_cache()

        ms_fp16 = bench_ms(lambda: [layer(x) for layer in fp16])
        ms_unshared = bench_ms(lambda: step(False))
        ms_shared = bench_ms(lambda: step(True))
        results[label] = {
            "fp16_ms": round(ms_fp16, 4),
            "triton_unshared_u_ms": round(ms_unshared, 4),
            "triton_shared_u_ms": round(ms_shared, 4),
            "speedup_vs_fp16": round(ms_fp16 / ms_shared, 2),
        }
        print(
            f"  {label:16s} | FP16={ms_fp16:.3f}ms | Triton-2b unshared U={ms_unshared:.3f}ms | "
            f"shared U={ms_shared:.3f}ms ({ms_fp16 / ms_shared:.2f}x vs FP16)"
        )
    return results


def pack_synthetic(model: nn.Module, rank: int = 64) -> None:
    """Swap every projection for a randomly filled packed layer: real memory layout and speed, no quality."""
    device = model.device
    for layer in model.model.layers:
        for group in CO_INPUT_GROUPS:
            basis = None
            for path in group:
                parent_name, name = path.split(".")
                parent = getattr(layer, parent_name)
                mod = getattr(parent, name)
                if basis is None:
                    basis = SharedInt8Basis(torch.randn(mod.in_features, rank, device=device) * 0.01)
                d_out, d_in = mod.out_features, mod.in_features
                n_g = (d_in + 63) // 64
                packed = RealPacked2BitLinear(
                    d_out,
                    d_in,
                    torch.full((d_out, n_g), 0.01, device=device, dtype=torch.float16),
                    torch.full((d_out, n_g), 1.5, device=device, dtype=torch.float16),
                    torch.randint(0, 4, (d_out, d_in), dtype=torch.uint8, device=device),
                    bias=mod.bias.data if mod.bias is not None else None,
                    A_fp=torch.randn(d_out, rank, device=device) * 0.01,
                    shared_basis=basis,
                    group_size=64,
                )
                setattr(parent, name, packed)


def generate_tok_s(model, inp, new_tokens: int = 128, warmup_tokens: int = 16, repeats: int = 1, **kw) -> float:
    """Tokens/s of greedy `generate` (prefill included). `min_new_tokens` stops early EOS from skewing it."""

    def run(n):
        return model.generate(**inp, max_new_tokens=n, min_new_tokens=n, do_sample=False, **kw)

    for _ in range(repeats):
        run(warmup_tokens)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = run(new_tokens)
    torch.cuda.synchronize()
    return round((out.shape[1] - inp["input_ids"].shape[1]) / (time.perf_counter() - t0), 2)


def make_static_cache(model, max_len: int):
    """Build a `StaticCache` on transformers 4.x and 5.x, whose constructors take different arguments."""
    from transformers import StaticCache

    accepted = inspect.signature(StaticCache.__init__).parameters
    kwargs = {"config": model.config, "max_cache_len": max_len, "device": model.device, "dtype": model.dtype}
    kwargs["max_batch_size" if "max_batch_size" in accepted else "batch_size"] = 1
    return StaticCache(**{k: v for k, v in kwargs.items() if k in accepted})


def make_decode_step(model):
    """Greedy `(tokens, positions, cache) -> next token`; the unit that gets compiled."""
    # Transformers 5.x dropped `cache_position`: its StaticCache counts the tokens it has seen
    takes_cache_position = "cache_position" in inspect.signature(type(model).forward).parameters

    def step(tok, pos, cache):
        extra = {"cache_position": pos} if takes_cache_position else {}
        out = model(input_ids=tok, position_ids=pos[None], past_key_values=cache, use_cache=True, **extra)
        return out.logits[:, -1:].argmax(-1)

    return step


def static_decode(model, input_ids, new_tokens: int, decode_step, cache) -> torch.Tensor:
    """Greedy decode: eager prefill (it also prepares the packed layers), then `decode_step` per token."""
    cache.reset()
    n_prompt = input_ids.shape[1]
    pos = torch.arange(n_prompt, device=input_ids.device)
    tokens = [make_decode_step(model)(input_ids, pos, cache)]
    pos = pos[-1:] + 1
    for _ in range(new_tokens - 1):
        torch.compiler.cudagraph_mark_step_begin()
        # Clone: the next CUDA graph run overwrites its output buffer
        tokens.append(decode_step(tokens[-1], pos, cache).clone())
        pos = pos + 1
    return torch.cat(tokens, dim=1)


def compiled_tok_s(model, inp, label: str, new_tokens: int = 128) -> tuple[float | None, str | None]:
    """Tokens/s (prefill included) with StaticCache + `torch.compile(mode="reduce-overhead")`, and any error.

    `fullgraph=True` turns graph breaks into errors. If it fails, the error is kept and the decode is
    retried with graph breaks allowed, so the run still yields a number.
    """
    error = None
    ids = inp["input_ids"]
    for fullgraph in (True, False):
        try:
            cache = make_static_cache(model, ids.shape[1] + new_tokens)
            step = torch.compile(make_decode_step(model), mode="reduce-overhead", fullgraph=fullgraph)
            static_decode(model, ids, new_tokens, step, cache)  # compile, record and warm up the CUDA graph
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            static_decode(model, ids, new_tokens, step, cache)
            torch.cuda.synchronize()
            tps = round(new_tokens / (time.perf_counter() - t0), 2)
            print(f"  {label:32s} | {tps:6.2f} tok/s (fullgraph={fullgraph})")
            return tps, error
        except Exception as e:  # optional path: report it and keep the eager results
            message = f"fullgraph={fullgraph}: {type(e).__name__}: {e}"
            error = message if error is None else f"{error}\n{message}"
            print(f"  {label:32s} | FAILED {message}")
            traceback.print_exc()
        finally:
            torch.compiler.reset()
    return None, error


def set_triton(model: nn.Module, enabled: bool) -> None:
    for mod in model.modules():
        if isinstance(mod, RealPacked2BitLinear):
            mod.use_triton = enabled


def bench_e2e(use_compile: bool) -> dict:
    print(f"\n[4] End-to-end {MODEL_ID} (128 new tokens, greedy):")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    inp = AutoTokenizer.from_pretrained(MODEL_ID)(PROMPT, return_tensors="pt").to("cuda")
    base = torch.cuda.memory_allocated()

    def load_fp16():
        return AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).cuda().eval()

    def vram_mb():
        gc.collect()
        torch.cuda.empty_cache()
        return round((torch.cuda.memory_allocated() - base) / 1e6, 1)

    def run_compiled(key, label):
        res[f"{key}_compiled_tok_s"], error = compiled_tok_s(model, inp, label)
        if error is not None:
            res.setdefault("compile_error", {})[key] = error

    model = load_fp16()
    res = {"fp16_vram_mb": vram_mb()}
    res["fp16_tok_s"] = generate_tok_s(model, inp)
    print(f"  {'FP16 eager':32s} | {res['fp16_tok_s']:6.2f} tok/s | VRAM={res['fp16_vram_mb']} MB")

    pack_synthetic(model)
    res["packed_2bit_vram_mb"] = vram_mb()
    set_triton(model, False)
    res["pytorch_2bit_tok_s"] = generate_tok_s(model, inp, new_tokens=64, warmup_tokens=8)
    print(f"  {'Pure-PyTorch 2-bit eager':32s} | {res['pytorch_2bit_tok_s']:6.2f} tok/s | VRAM={res['packed_2bit_vram_mb']} MB")
    set_triton(model, True)
    res["triton_2bit_tok_s"] = generate_tok_s(model, inp)
    res["triton_2bit_vram_mb"] = vram_mb()  # coalesced layout in place + cached FP16 U
    res["triton_vs_pytorch_speedup"] = round(res["triton_2bit_tok_s"] / res["pytorch_2bit_tok_s"], 2)
    res["triton_vs_fp16_speedup"] = round(res["triton_2bit_tok_s"] / res["fp16_tok_s"], 2)
    print(
        f"  {'Fused Triton 2-bit eager':32s} | {res['triton_2bit_tok_s']:6.2f} tok/s | "
        f"VRAM={res['triton_2bit_vram_mb']} MB | "
        f"{res['triton_vs_pytorch_speedup']}x vs PyTorch 2-bit, {res['triton_vs_fp16_speedup']}x vs FP16 eager"
    )
    assert res["triton_2bit_vram_mb"] < 2000, "The coalesced layout must not duplicate the packed weights"
    if use_compile:
        run_compiled("triton_2bit", "Fused Triton 2-bit compiled")
        # FP16 comes last, on a fresh model, so compiled FP16 state cannot distort the 2-bit VRAM numbers
        model = None
        vram_mb()
        model = load_fp16()
        run_compiled("fp16", "FP16 compiled + StaticCache")
        tps = res["triton_2bit_compiled_tok_s"]
        if tps and res["fp16_compiled_tok_s"]:
            res["compiled_triton_vs_compiled_fp16"] = round(tps / res["fp16_compiled_tok_s"], 2)
            print(f"  Compiled 2-bit vs compiled FP16: {res['compiled_triton_vs_compiled_fp16']}x")
    return res


@torch.no_grad()
def main():
    default_dir = "/content" if os.path.isdir("/content") else "."
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compile", action="store_true", help="also measure torch.compile + StaticCache decode")
    ap.add_argument("--skip-e2e", action="store_true", help="only run parity and layer benchmarks")
    ap.add_argument("--out", default=os.path.join(default_dir, "results_triton_bench.json"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required to benchmark Triton kernel."
    assert TRITON_AVAILABLE, "Triton must be installed."
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== dream-subspace v{dream_subspace.__version__} Fused Triton 2-Bit Benchmark on {gpu_name} (torch {torch.__version__}) ===")

    check_parity()
    results = {
        "gpu": gpu_name,
        "version": dream_subspace.__version__,
        "torch": torch.__version__,
        "layer_benchmarks": bench_layers(),
        "co_input_groups": bench_groups(),
    }
    if not args.skip_e2e:
        results["e2e_qwen3b"] = bench_e2e(args.compile)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
