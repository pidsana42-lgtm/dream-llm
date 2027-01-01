"""Checks the MoE compressor and the compiled decode of the benchmarks on a tiny random Granite-MoE (CPU).

Run by `test_moe_triton.py::test_hf_granite_compiled_decode` in its own process, for the reason given in
`compiled_decode_check.py`. It uses whatever block layout the installed transformers has.
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]

import bench_moe_2bit as bench  # noqa: E402
import torch  # noqa: E402
from transformers import GraniteMoeConfig, GraniteMoeForCausalLM  # noqa: E402

import dream_subspace  # noqa: E402
from dream_subspace.moe_split import SharedCoreMoEExperts  # noqa: E402

CONFIG = GraniteMoeConfig(
    vocab_size=97, hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, max_position_embeddings=128, num_local_experts=6, num_experts_per_tok=2,
    bos_token_id=1, eos_token_id=None, pad_token_id=None,
)


class Tok:
    bos_token_id = 1


def main():
    torch.manual_seed(0)
    model = GraniteMoeForCausalLM(CONFIG).eval()
    dream_subspace.compress_dreamsplit(model, Tok(), rank=8, group_size=64, n_dreams=4, seq_len=16, include_moe=True)
    assert sum(isinstance(m, SharedCoreMoEExperts) for m in model.modules()) == 2
    ids = torch.randint(0, 97, (1, 20))

    with tempfile.TemporaryDirectory() as tmp:
        dream_subspace.save_packed_2bit(model, f"{tmp}/m.pt")
        loaded = dream_subspace.load_packed_2bit(GraniteMoeForCausalLM(CONFIG), f"{tmp}/m.pt")
    assert torch.equal(loaded(ids).logits, model(ids).logits)

    expected = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=12, do_sample=False)[:, 20:]
    graphs = []

    def backend(gm, _inputs):
        graphs.append(gm)
        return gm

    step = torch.compile(bench.make_decode_step(model), backend=backend, fullgraph=True)
    cache = bench.make_static_cache(model, 32)
    for _ in range(2):
        out = bench.static_decode(model, ids, 12, step, cache)
        assert torch.equal(out, expected), (out, expected)
    assert len(graphs) == 1, len(graphs)
    n_moe = sum("moe_2bit_shared_core" in str(n.target) for n in graphs[0].graph.nodes)
    assert n_moe == 4, n_moe  # gate+up and down, 2 layers

    ppl = bench.perplexity(model, torch.randint(0, 97, (1, 100)), window=32)
    assert 50 < ppl < 200, ppl  # a random model is close to uniform over 97 tokens


if __name__ == "__main__":
    with torch.no_grad():
        main()
    print("ALL CHECKS PASSED", flush=True)
    os._exit(0)
