"""Benchmark for shared-core MoE 2-bit experts (dream-llm v0.4.0).

  [1] numerical parity of the fused MoE kernel vs the FP32 PyTorch reference
  [2] M=1 decode latency on synthetic expert banks: FP16 vs pure-PyTorch 2-bit vs fused Triton 2-bit, for the
      gate+up projection alone and for the whole expert stage (gate+up, SwiGLU, down, weighted sum)
  [3] a real Granite-MoE model: weight VRAM, tok/s over 128 tokens, WikiText-2 perplexity, sample output

FP16 is timed both as a loop over the experts and as a batched `bmm` over gathered weights; the faster one is
the baseline. Every timed step computes z = x @ U_shared again and moves to another set of experts, as a real
decode would. Timing one fixed set would leave its weights in the L2 cache.

Usage: python benchmarks/bench_moe_2bit.py [--model ibm-granite/granite-3.1-1b-a400m-instruct] [--skip-e2e]
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from bench_triton_2bit import bench_ms, compiled_tok_s, generate_tok_s, make_decode_step, make_static_cache, static_decode  # noqa: F401

import dream_subspace
import dream_subspace.triton_kernel as tk
from dream_subspace.moe_split import RealPacked2BitSharedCoreMoE, SharedCoreMoEExperts

DEFAULT_MODEL = "ibm-granite/granite-3.1-1b-a400m-instruct"
PROMPT = "Write a clean Python function `merge_intervals(intervals)` that merges overlapping intervals."
SHAPES = {  # label: (E, top_k, d_in, d_ff)
    "Granite-3B-style (E=40, 2048/512)": (40, 8, 2048, 512),
    "Granite-3.1-3B-A800M (E=40, 1536/512)": (40, 8, 1536, 512),  # hidden size of the released model
    "Qwen-MoE-style (E=64, 2048/1408)": (64, 8, 2048, 1408),
    "Large-MoE (E=128, 4096/1536)": (128, 8, 4096, 1536),
}


def random_bank(E: int, d_out: int, d_in: int, rank: int = 64) -> RealPacked2BitSharedCoreMoE:
    """Random codes with the memory layout of a real bank."""
    bank = RealPacked2BitSharedCoreMoE(E, d_out, d_in, rank).cuda()
    bank.U_shared.copy_(torch.linalg.qr(torch.randn(d_in, rank, device="cuda"))[0])
    bank.W_q.random_(-(2**31), 2**31 - 1)
    bank.scales.uniform_(0.005, 0.01)
    bank.zeros.uniform_(0.0, 3.0)
    bank.A_q.random_(-127, 128)
    bank.A_scale.fill_(1e-4)
    return bank


def set_triton(module: torch.nn.Module, enabled: bool) -> None:
    for m in module.modules():
        if hasattr(m, "use_triton"):
            m.use_triton = enabled


def buffer_mb(*tensors) -> float:
    return round(sum(t.nbytes for t in tensors) / 1e6, 1)


def random_routes(M: int, top_k: int, E: int) -> torch.Tensor:
    return torch.stack([torch.randperm(E, device="cuda")[:top_k] for _ in range(M)])


def check_parity() -> None:
    print("\n[1] Parity (fused MoE kernel vs FP32 reference, FP16 inputs):")
    for E, d_out, d_in, M, top_k, per_expert in [
        (40, 1024, 2048, 1, 8, False),
        (40, 2048, 512, 1, 8, True),
        (32, 1024, 1024, 16, 8, False),
        (64, 2816, 2048, 1, 8, False),
        (8, 130, 130, 4, 2, True),
    ]:
        torch.manual_seed(0)
        bank = random_bank(E, d_out, d_in, rank=min(64, d_in // 4))
        x = torch.randn((M, top_k, d_in) if per_expert else (M, d_in), device="cuda", dtype=torch.float16)
        ids = random_routes(M, top_k, E)
        assert tk.can_use_triton_moe(x, ids, bank.W_q)
        y = bank.route(x, ids).float()
        ref = tk._rowwise_moe(
            x.float(), bank.project(x).float(), ids, bank.W_q, bank.scales, bank.zeros, bank.A_q, bank.A_scale, None, 64
        )
        rel = ((y - ref).norm() / ref.norm()).item()
        print(f"  E={E:3d} ({d_out:4d}x{d_in:4d}) M={M:2d} top_k={top_k} per_expert_x={str(per_expert):5s} rel={rel:.6f}")
        assert rel < 5e-3, f"Parity failed: rel={rel}"


def fp16_loop(gate_up, down, x, ids, w):
    """One cuBLAS call per routed expert, as in the eager Hugging Face blocks (ids are Python ints here)."""
    out = 0
    for k, e in enumerate(ids):
        gate, up = F.linear(x, gate_up[e]).chunk(2, dim=-1)
        out = out + F.linear(F.silu(gate) * up, down[e]) * w[:, k : k + 1]
    return out


def fp16_batched(gate_up, down, x, ids, w):
    """The `batched_mm` path of transformers 5.x at M=1: gather the active weights, then `bmm`."""
    x = x.expand(ids.shape[1], -1).unsqueeze(-1)
    gate, up = torch.bmm(gate_up[ids[0]], x).chunk(2, dim=1)
    return (torch.bmm(down[ids[0]], F.silu(gate) * up).squeeze(-1) * w[0, :, None]).sum(0, keepdim=True)


def bench_banks() -> dict:
    print("\n[2] Expert stage at M=1 (basis projection included, new experts at every step):")
    results = {}
    for label, (E, top_k, d_in, d_ff) in SHAPES.items():
        torch.manual_seed(0)
        x = torch.randn(1, d_in, device="cuda", dtype=torch.float16)
        w = torch.full((1, top_k), 1.0 / top_k, device="cuda", dtype=torch.float16)
        routes = [random_routes(1, top_k, E) for _ in range(64)]
        gpu_ids, host_ids = itertools.cycle(routes), itertools.cycle([r[0].tolist() for r in routes])

        gate_up = torch.randn(E, 2 * d_ff, d_in, device="cuda", dtype=torch.float16) * 0.02
        down = torch.randn(E, d_in, d_ff, device="cuda", dtype=torch.float16) * 0.02
        fp16_mb = buffer_mb(gate_up, down)
        fp16_ms = {
            "gate_up": {
                "loop": bench_ms(lambda: [F.linear(x, gate_up[e]) for e in next(host_ids)]),
                "batched": bench_ms(lambda: torch.bmm(gate_up[next(gpu_ids)[0]], x.expand(top_k, -1).unsqueeze(-1))),
            },
            "experts": {
                "loop": bench_ms(lambda: fp16_loop(gate_up, down, x, next(host_ids), w)),
                "batched": bench_ms(lambda: fp16_batched(gate_up, down, x, next(gpu_ids), w)),
            },
        }
        del gate_up, down
        torch.cuda.empty_cache()

        experts = SharedCoreMoEExperts(random_bank(E, 2 * d_ff, d_in), random_bank(E, d_in, d_ff), F.silu)
        steps = {
            "gate_up": lambda: experts.gate_up.route(x, next(gpu_ids)),
            "experts": lambda: experts(x, next(gpu_ids), w),
        }
        set_triton(experts, False)
        ms_pt = {k: bench_ms(fn, warmup=5, iters=30) for k, fn in steps.items()}
        set_triton(experts, True)
        ms_tri = {k: bench_ms(fn) for k, fn in steps.items()}

        def active_bytes(bank):  # what one step reads: the routed experts and the basis
            per_expert = (bank.W_q, bank.scales, bank.zeros, bank.A_q, bank.A_scale)
            return sum(t.nbytes for t in per_expert) * top_k / E + bank.U_shared.nbytes

        read = {"gate_up": active_bytes(experts.gate_up)}
        read["experts"] = read["gate_up"] + active_bytes(experts.down)

        bank = experts.gate_up
        z = bank.project(x)
        args = (bank.W_q, bank.scales, bank.zeros, bank.A_q, bank.A_scale, None, 64)
        ablation = {
            f"block_n_{n}": round(bench_ms(lambda: tk._launch_moe(x, z, next(gpu_ids), *args, block_n=n)), 4)
            for n in (32, 64, 128)
        }

        packed_mb = buffer_mb(*experts.buffers())
        res = {"fp16_mb": fp16_mb, "packed_2bit_mb": packed_mb, "compression": round(fp16_mb / packed_mb, 2)}
        print(f"  {label}: FP16 {fp16_mb} MB -> 2-bit {packed_mb} MB ({res['compression']}x smaller)")
        for part in steps:
            fp16 = min(fp16_ms[part].values())
            res[part] = {
                "fp16_loop_ms": round(fp16_ms[part]["loop"], 4),
                "fp16_batched_ms": round(fp16_ms[part]["batched"], 4),
                "pytorch_2bit_ms": round(ms_pt[part], 4),
                "triton_2bit_ms": round(ms_tri[part], 4),
                "speedup_vs_pytorch_2bit": round(ms_pt[part] / ms_tri[part], 2),
                "speedup_vs_fp16": round(fp16 / ms_tri[part], 2),
                "effective_gb_per_s": round(read[part] / ms_tri[part] / 1e6, 1),
            }
            print(
                f"    {part:8s} | FP16={fp16:.3f}ms | PyTorch-2b={ms_pt[part]:.3f}ms | Triton-2b={ms_tri[part]:.3f}ms "
                f"({res[part]['speedup_vs_pytorch_2bit']}x vs PT, {res[part]['speedup_vs_fp16']}x vs FP16, "
                f"{res[part]['effective_gb_per_s']} GB/s)"
            )
        res["gate_up_kernel_only_ms"] = ablation
        print(f"    gate_up kernel only: {ablation}")
        results[label] = res
        del experts, bank, args, steps, z
        gc.collect()
        torch.cuda.empty_cache()
    return results


def perplexity(model, ids: torch.Tensor, window: int = 1024) -> float:
    """Perplexity over consecutive non-overlapping windows."""
    nll, count = 0.0, 0
    for i in range(0, ids.shape[1] - 1, window):
        chunk = ids[:, i : i + window]
        if chunk.shape[1] < 2:
            break
        logits = model(input_ids=chunk, use_cache=False).logits[0, :-1].float()
        nll += F.cross_entropy(logits, chunk[0, 1:], reduction="sum").item()
        count += chunk.shape[1] - 1
    return math.exp(nll / count)


def bench_e2e(model_id: str, ppl_tokens: int, n_dreams: int, rank: int, save: str | None, experts_only: bool = False) -> dict:
    print(f"\n[3] End-to-end {model_id} (128 new tokens, greedy):")
    import transformers
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt").to("cuda")
    wiki = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    wiki_ids = tok(wiki, return_tensors="pt").input_ids[:, :ppl_tokens].to("cuda")
    base = torch.cuda.memory_allocated()

    def vram_mb():
        gc.collect()
        torch.cuda.empty_cache()
        return round((torch.cuda.memory_allocated() - base) / 1e6, 1)

    def sample():
        out = model.generate(**inp, max_new_tokens=128, do_sample=False)
        return tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)

    def report(key, label):
        res[f"{key}_ppl"] = round(perplexity(model, wiki_ids), 3)
        res[f"{key}_sample"] = sample()
        print(f"  {label:28s} | {res[f'{key}_tok_s']:6.2f} tok/s | VRAM={res[f'{key}_vram_mb']} MB | PPL={res[f'{key}_ppl']}")

    res = {"model": model_id, "transformers": transformers.__version__, "ppl_tokens": wiki_ids.shape[1], "rank": rank}
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    res["fp16_vram_mb"] = vram_mb()
    res["fp16_tok_s"] = generate_tok_s(model, inp)
    report("fp16", "FP16 eager")

    t0 = time.perf_counter()
    dream_subspace.compress_dreamsplit(model, tok, rank=rank, n_dreams=n_dreams, include_moe=True, experts_only=experts_only)
    res["compress_s"] = round(time.perf_counter() - t0, 1)
    assert any(isinstance(m, SharedCoreMoEExperts) for m in model.modules()), "No MoE block was packed"
    res["triton_2bit_tok_s"] = generate_tok_s(model, inp)
    res["triton_2bit_vram_mb"] = vram_mb()
    report("triton_2bit", "Shared-core MoE 2-bit eager")
    if save:
        dream_subspace.save_packed_2bit(model, save, model_id=model_id)
        res["checkpoint_mb"] = round(os.path.getsize(save) / 1e6, 1)
    tps, error = compiled_tok_s(model, inp, "Shared-core MoE 2-bit compiled")
    res["triton_2bit_compiled_tok_s"] = tps
    if error is not None:
        res["compile_error"] = error

    set_triton(model, False)
    res["pytorch_2bit_tok_s"] = generate_tok_s(model, inp, new_tokens=32, warmup_tokens=4)
    print(f"  {'Pure-PyTorch 2-bit eager':28s} | {res['pytorch_2bit_tok_s']:6.2f} tok/s")
    res["vram_reduction"] = round(res["fp16_vram_mb"] / res["triton_2bit_vram_mb"], 2)
    res["eager_vs_fp16_eager"] = round(res["triton_2bit_tok_s"] / res["fp16_tok_s"], 2)
    if tps:
        res["compiled_vs_fp16_eager"] = round(tps / res["fp16_tok_s"], 2)
    print(f"  {res['vram_reduction']}x less weight VRAM; sample of the 2-bit model:\n{res['triton_2bit_sample']}")
    return res


@torch.no_grad()
def main():
    default_dir = "/content" if os.path.isdir("/content") else "."
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Granite-MoE model (1b-a400m or 3b-a800m)")
    ap.add_argument("--skip-e2e", action="store_true", help="only run parity and the microbenchmarks")
    ap.add_argument("--ppl-tokens", type=int, default=32768, help="WikiText-2 test tokens used for perplexity")
    ap.add_argument("--n-dreams", type=int, default=64)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--save", default=None, help="also save the packed checkpoint here and report its size")
    ap.add_argument("--experts-only", action="store_true", help="keep attention projections in FP16 and pack only MoE experts to 2-bit")
    ap.add_argument("--out", default=os.path.join(default_dir, "results_moe_bench.json"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required to benchmark the Triton kernel."
    assert tk.TRITON_AVAILABLE, "Triton must be installed."
    gpu = torch.cuda.get_device_name(0)
    print(f"=== dream-subspace v{dream_subspace.__version__} Shared-Core MoE 2-Bit Benchmark on {gpu} (torch {torch.__version__}) ===")

    results = {"gpu": gpu, "version": dream_subspace.__version__, "torch": torch.__version__}

    def write():
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    check_parity()
    results["moe_microbench"] = bench_banks()
    write()  # keep the microbenchmarks if the model run fails
    if not args.skip_e2e:
        results["e2e"] = bench_e2e(args.model, args.ppl_tokens, args.n_dreams, args.rank, args.save, experts_only=args.experts_only)
        write()
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
