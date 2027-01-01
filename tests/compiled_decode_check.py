"""Checks the compiled StaticCache decode of `benchmarks/bench_triton_2bit.py` on a tiny random Qwen2 (CPU).

Run by `test_triton_fused.py::test_benchmark_compiled_decode` in its own process: some installs crash
while the interpreter shuts down once transformers was imported, which would fail the whole pytest run.
A failed check still raises here and exits with status 1.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]

import bench_triton_2bit as bench  # noqa: E402
import torch  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

import dream_subspace.split as split_mod  # noqa: E402


def tiny_qwen2():
    config = Qwen2Config(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128, bos_token_id=None, eos_token_id=None, pad_token_id=None,
    )
    torch.manual_seed(0)
    return Qwen2ForCausalLM(config).eval()


def trace_cuda_branch_on_cpu():
    """Take the Triton branch; at run time the custom op falls back to its PyTorch reference."""

    def gemv(x, qweight, scales, zeros, d_out, group_size, bias=None, z=None, A_q=None, A_s=None):
        return torch.ops.dream_subspace.fused_2bit_linear(
            x, qweight, scales, zeros, bias, z, A_q, A_s, d_out, group_size
        )

    split_mod.supports_triton_layout = lambda qw, gs: True
    split_mod.can_use_triton_2bit = lambda x, qw, gs: x.numel() // x.shape[-1] <= 16
    split_mod.triton_2bit_linear = gemv


def check_compiled_decode(packed: bool):
    model = tiny_qwen2()
    if packed:
        bench.pack_synthetic(model, rank=8)
    ids = torch.randint(0, 97, (1, 20), generator=torch.Generator().manual_seed(0))  # 20 > 16: dense prefill
    expected = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, do_sample=False)[:, 20:]

    cache = bench.make_static_cache(model, 32)
    graphs = []

    def backend(gm, _inputs):
        graphs.append(gm)
        return gm

    step = torch.compile(bench.make_decode_step(model), backend=backend, fullgraph=True)
    for _ in range(2):  # the second run reuses the reset cache and the same graph
        out = bench.static_decode(model, ids, 12, step, cache)
        assert torch.equal(out, expected), (packed, out, expected)
    assert len(graphs) == 1, f"packed={packed}: {len(graphs)} graphs"
    n_fused = sum("fused_2bit_linear" in str(n.target) for n in graphs[0].graph.nodes)
    assert n_fused == (14 if packed else 0), n_fused  # 7 projections in each of the 2 layers


def check_errors_are_reported():
    def broken(*_args):
        raise RuntimeError("no graph today")

    bench.make_static_cache = broken
    tok_s, error = bench.compiled_tok_s(tiny_qwen2(), {"input_ids": torch.zeros(1, 4, dtype=torch.long)}, "x")
    assert tok_s is None and "no graph today" in error


if __name__ == "__main__":
    with torch.no_grad():
        trace_cuda_branch_on_cpu()
        check_compiled_decode(packed=False)
        check_compiled_decode(packed=True)
        check_errors_are_reported()
    print("ALL CHECKS PASSED", flush=True)
    os._exit(0)  # skip interpreter teardown, see the module docstring
