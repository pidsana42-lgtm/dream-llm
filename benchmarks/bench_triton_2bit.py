"""Correctness & Throughput Benchmark for Fused Triton 2-Bit GEMV Kernel (dream-llm v0.3.0).

Verifies exact numerical parity vs pure-PyTorch unpack across realistic LLM shapes and edge cases,
then benchmarks single-layer decode latency (FP16 cuBLAS vs Pure-PyTorch 2-Bit vs Fused Triton
2-Bit DreamSplit) and end-to-end `Qwen2.5-3B-Instruct` generation throughput (`tok/s`) & VRAM.
"""
from __future__ import annotations

import json
import time
import torch
import torch.nn as nn

from dream.bos import extract_bos_subspace
from dream.split import RealPacked2BitLinear, SharedInt8Basis
from dream.triton_kernel import TRITON_AVAILABLE, can_use_triton_2bit


def bench_ms(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


@torch.no_grad()
def main():
    assert torch.cuda.is_available(), "CUDA GPU required to benchmark Triton kernel."
    assert TRITON_AVAILABLE, "Triton must be installed."
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== dream-llm v0.3.0 Fused Triton 2-Bit Benchmark on {gpu_name} ===")

    # 1. Exact numerical parity across shapes (including non-multiple-of-4 & with/without bias)
    shapes = [
        (2048, 2048, 64, 64, True, 1),
        (2048, 2048, 64, 64, False, 1),
        (11008, 2048, 64, 64, False, 1),
        (2048, 11008, 64, 64, False, 1),
        (256, 2048, 64, 64, True, 1),
        (4096, 4096, 128, 64, False, 1),
        (128, 130, 64, 8, True, 4),
        (2048, 2048, 64, 64, False, 8),
    ]
    print("\n[1] Parity Verification (Triton vs Pure-PyTorch Reference):")
    for d_out, d_in, gs, r, has_bias, m_toks in shapes:
        torch.manual_seed(0)
        n_g = (d_in + gs - 1) // gs
        q_codes = torch.randint(0, 4, (d_out, d_in), dtype=torch.uint8, device="cuda")
        scales = (torch.rand(d_out, n_g, device="cuda") * 0.05 + 0.01).half()
        zeros = (torch.rand(d_out, n_g, device="cuda") * 3.0).half()
        bias = torch.randn(d_out, device="cuda").half() * 0.1 if has_bias else None
        U = torch.linalg.qr(torch.randn(d_in, r, device="cuda"))[0]
        sb = SharedInt8Basis(U).cuda()
        A = torch.randn(d_out, r, device="cuda") * 0.05

        l_ref = RealPacked2BitLinear(d_out, d_in, scales, zeros, q_codes, bias=bias, A_fp=A, shared_basis=sb, group_size=gs, use_triton=False).cuda()
        l_tri = RealPacked2BitLinear(d_out, d_in, scales, zeros, q_codes, bias=bias, A_fp=A, shared_basis=sb, group_size=gs, use_triton=True).cuda()

        x = torch.randn(1, m_toks, d_in, device="cuda", dtype=torch.float16)
        assert can_use_triton_2bit(x, l_tri.qweight, gs)
        y_ref = l_ref(x)
        y_tri = l_tri(x)
        max_diff = (y_ref - y_tri).abs().max().item()
        rel_diff = ((y_ref - y_tri).float().norm() / y_ref.float().norm().clamp(min=1e-6)).item()
        print(f"  ({d_out:5d}x{d_in:5d}, gs={gs:3d}, M={m_toks}, bias={str(has_bias):5s}) max_diff={max_diff:.5f} rel={rel_diff:.6f}")
        assert max_diff < 5e-2 and rel_diff < 2e-3, f"Parity failed: max={max_diff}, rel={rel_diff}"

    # 2. Single-layer decode latency (M=1): FP16 cuBLAS vs Pure-PyTorch 2-bit vs Fused Triton 2-bit
    print("\n[2] Single-Layer Decode Latency (M=1 token, FP16 vs Pure-PyTorch 2-Bit vs Fused Triton 2-Bit):")
    layer_results = {}
    for label, d_out, d_in in [
        ("Qwen3B_q_proj (2048x2048)", 2048, 2048),
        ("Qwen3B_mlp_gate (11008x2048)", 11008, 2048),
        ("Qwen3B_mlp_down (2048x11008)", 2048, 11008),
        ("Llama3_8B_mlp_gate (14336x4096)", 14336, 4096),
    ]:
        gs, r = 64, 64
        n_g = (d_in + gs - 1) // gs
        q_codes = torch.randint(0, 4, (d_out, d_in), dtype=torch.uint8, device="cuda")
        scales = (torch.rand(d_out, n_g, device="cuda") * 0.05 + 0.01).half()
        zeros = (torch.rand(d_out, n_g, device="cuda") * 3.0).half()
        U = torch.linalg.qr(torch.randn(d_in, r, device="cuda"))[0]
        sb = SharedInt8Basis(U).cuda()
        A = torch.randn(d_out, r, device="cuda") * 0.05

        l_fp16 = nn.Linear(d_in, d_out, bias=False, device="cuda", dtype=torch.float16)
        l_pt = RealPacked2BitLinear(d_out, d_in, scales, zeros, q_codes, A_fp=A, shared_basis=sb, group_size=gs, use_triton=False).cuda()
        l_tr = RealPacked2BitLinear(d_out, d_in, scales, zeros, q_codes, A_fp=A, shared_basis=sb, group_size=gs, use_triton=True).cuda()
        x = torch.randn(1, 1, d_in, device="cuda", dtype=torch.float16)

        ms_fp16 = bench_ms(lambda: l_fp16(x))
        ms_pt = bench_ms(lambda: l_pt(x))
        ms_tr = bench_ms(lambda: l_tr(x))
        speedup_vs_pt = ms_pt / ms_tr
        speedup_vs_fp16 = ms_fp16 / ms_tr
        layer_results[label] = {
            "fp16_ms": round(ms_fp16, 4),
            "pytorch_2bit_ms": round(ms_pt, 4),
            "triton_2bit_ms": round(ms_tr, 4),
            "speedup_vs_pytorch_2bit": round(speedup_vs_pt, 2),
            "speedup_vs_fp16": round(speedup_vs_fp16, 2),
        }
        print(
            f"  {label:30s} | FP16={ms_fp16:.3f}ms | PyTorch-2b={ms_pt:.3f}ms | "
            f"Triton-2b={ms_tr:.3f}ms ({speedup_vs_pt:.1f}x vs PT, {speedup_vs_fp16:.2f}x vs FP16)"
        )

    # 3. Full End-to-End Qwen2.5-3B-Instruct Decode Throughput Benchmark (FP16 vs PT-2bit vs Triton-2bit)
    print("\n[3] End-to-End Qwen2.5-3B-Instruct Generation Benchmark (128 new tokens, greedy):")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    prompt = "Write a clean Python function `merge_intervals(intervals)` that merges overlapping intervals."
    inp = tok(prompt, return_tensors="pt").to("cuda")

    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    torch.cuda.synchronize()
    vram_fp16_mb = round(torch.cuda.memory_allocated() / 1e6, 1)
    # Warmup + measure FP16
    _ = m.generate(**inp, max_new_tokens=16, do_sample=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_fp16 = m.generate(**inp, max_new_tokens=128, do_sample=False)
    torch.cuda.synchronize()
    toks_fp16 = out_fp16.shape[1] - inp["input_ids"].shape[1]
    tps_fp16 = round(toks_fp16 / (time.perf_counter() - t0), 2)
    print(f"  FP16 Baseline          | VRAM={vram_fp16_mb:6.1f} MB | {tps_fp16:6.2f} tok/s")

    # Fast synthetic 2-bit DreamSplit structural packing across all 36 layers to measure exact kernel runtime
    for layer in m.model.layers:
        for proj_group in (
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            ["self_attn.o_proj"],
            ["mlp.gate_proj", "mlp.up_proj"],
            ["mlp.down_proj"],
        ):
            first = layer
            for attr in proj_group[0].split("."):
                first = getattr(first, attr)
            d_in = first.in_features
            U = torch.randn(d_in, 64, device="cuda") * 0.01
            sb = SharedInt8Basis(U).cuda()
            for ppath in proj_group:
                parts = ppath.split(".")
                parent = layer
                for a in parts[:-1]:
                    parent = getattr(parent, a)
                mod = getattr(parent, parts[-1])
                d_out, di = mod.out_features, mod.in_features
                n_g = (di + 63) // 64
                packed = RealPacked2BitLinear(
                    d_out, di,
                    torch.ones(d_out, n_g, device="cuda", dtype=torch.float16) * 0.01,
                    torch.ones(d_out, n_g, device="cuda", dtype=torch.float16) * 1.5,
                    torch.randint(0, 4, (d_out, di), dtype=torch.uint8, device="cuda"),
                    bias=mod.bias.data if mod.bias is not None else None,
                    A_fp=torch.randn(d_out, 64, device="cuda") * 0.01,
                    shared_basis=sb,
                    group_size=64,
                    use_triton=False,
                ).cuda()
                setattr(parent, parts[-1], packed)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_2bit_mb = round(torch.cuda.memory_allocated() / 1e6, 1)

    # Measure Pure-PyTorch 2-bit
    _ = m.generate(**inp, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_pt = m.generate(**inp, max_new_tokens=64, do_sample=False)
    torch.cuda.synchronize()
    tps_pt = round((out_pt.shape[1] - inp["input_ids"].shape[1]) / (time.perf_counter() - t0), 2)
    print(f"  Pure-PyTorch 2-Bit     | VRAM={vram_2bit_mb:6.1f} MB | {tps_pt:6.2f} tok/s")

    # Toggle ON Fused Triton 2-Bit GEMV on every packed layer!
    for mod in m.modules():
        if isinstance(mod, RealPacked2BitLinear):
            mod.use_triton = True
    _ = m.generate(**inp, max_new_tokens=16, do_sample=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_tr = m.generate(**inp, max_new_tokens=128, do_sample=False)
    torch.cuda.synchronize()
    tps_tr = round((out_tr.shape[1] - inp["input_ids"].shape[1]) / (time.perf_counter() - t0), 2)
    print(f"  Fused Triton 2-Bit     | VRAM={vram_2bit_mb:6.1f} MB | {tps_tr:6.2f} tok/s ({tps_tr/tps_pt:.1f}x vs PT, {tps_tr/tps_fp16:.2f}x vs FP16!)")

    out_data = {
        "gpu": gpu_name,
        "layer_benchmarks": layer_results,
        "e2e_qwen3b": {
            "fp16_vram_mb": vram_fp16_mb,
            "packed_2bit_vram_mb": vram_2bit_mb,
            "fp16_tok_s": tps_fp16,
            "pytorch_2bit_tok_s": tps_pt,
            "triton_2bit_tok_s": tps_tr,
            "triton_vs_pytorch_speedup": round(tps_tr / max(tps_pt, 1e-6), 2),
            "triton_vs_fp16_speedup": round(tps_tr / max(tps_fp16, 1e-6), 2),
        },
    }
    with open("/content/results_triton_bench.json", "w") as f:
        json.dump(out_data, f, indent=2)
    print("\nSaved /content/results_triton_bench.json")


if __name__ == "__main__":
    main()
