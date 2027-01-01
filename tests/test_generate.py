"""CPU tests for `fast_generate` (Dense & MoE) and `extract_bos_subspace` non-finite warnings."""
import gc
import weakref

import pytest
import torch

transformers = pytest.importorskip("transformers")

import dream_subspace.generate as gen  # noqa: E402
from dream_subspace import (  # noqa: E402
    clear_fast_generate_cache,
    extract_bos_subspace,
    fast_generate,
    pack_model_dreamsplit_2bit,
)


class Tok:
    bos_token_id = 1
    eos_token_id = 2


def tiny(packed=False, eos=None):
    config = transformers.Qwen2Config(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, bos_token_id=None, eos_token_id=eos, pad_token_id=None,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(config).eval()
    if packed:
        pack_model_dreamsplit_2bit(model, Tok(), rank=8, group_size=32, n_dreams=2, seq_len=8)
    return model


def tiny_moe():
    config = transformers.GraniteMoeConfig(
        vocab_size=97, hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=512,
        bos_token_id=1, eos_token_id=None, pad_token_id=None,
    )
    torch.manual_seed(0)
    model = transformers.GraniteMoeForCausalLM(config).eval()
    pack_model_dreamsplit_2bit(
        model, Tok(), rank=8, group_size=32, n_dreams=2, seq_len=8, include_moe=True, experts_only=True
    )
    return model


def prompt(batch=1, n=9):
    return torch.randint(3, 97, (batch, n), generator=torch.Generator().manual_seed(1))


def reference(model, ids, n, **kw):
    return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False, **kw)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
def test_greedy_matches_generate(packed, batch):
    model, ids = tiny(packed), prompt(batch)
    assert torch.equal(fast_generate(model, ids, 20), reference(model, ids, 20))


def test_fast_generate_packed_moe_matches_generate():
    model, ids = tiny_moe(), prompt(1)
    assert torch.equal(fast_generate(model, ids, 12), reference(model, ids, 12))


@pytest.fixture
def fake_compile(monkeypatch):
    """Count compilations without a C++ or CUDA toolchain."""
    calls = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: calls.append(kw) or fn)
    return calls


def test_compiled_step_is_reused_and_cache_is_reset(fake_compile):
    model = tiny()
    a, b = prompt(1, 9), prompt(1, 30)
    first = fast_generate(model, a, 12, compile=True)
    assert torch.equal(fast_generate(model, b, 12, compile=True), reference(model, b, 12))
    assert torch.equal(fast_generate(model, a, 12, compile=True), first)
    assert fake_compile == [{"mode": "reduce-overhead", "fullgraph": True}]
    fast_generate(model, prompt(2), 12, compile=True)  # another batch size needs another graph
    assert len(fake_compile) == 2
    clear_fast_generate_cache(model)
    assert model not in gen._compiled


def test_step_traces_without_graph_breaks():
    model, ids, graphs = tiny(), prompt(), []
    cache = gen._make_static_cache(model, 1, 64)
    gen_step = gen._make_step(model)
    with torch.no_grad():
        tok = gen_step(ids, torch.arange(9), cache).argmax(-1, keepdim=True)
        step = torch.compile(gen_step, backend=lambda gm, _: graphs.append(gm) or gm, fullgraph=True)
        out = [tok]
        for i in range(9, 14):
            out.append(step(out[-1], torch.tensor([i]), cache).argmax(-1, keepdim=True))
    assert len(graphs) == 1
    assert torch.equal(torch.cat(out, 1), reference(model, ids, 6)[:, 9:])


def test_model_is_not_kept_alive(fake_compile):
    model = tiny()
    fast_generate(model, prompt(), 4, compile=True)
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("batch", [1, 4])
def test_stops_like_generate(batch):
    model, ids = tiny(), prompt(batch)
    free = reference(model, ids, 40)[:, 9:]
    eos = int(free[0, 5])
    expected = reference(model, ids, 40, eos_token_id=eos, pad_token_id=0)
    assert torch.equal(fast_generate(model, ids, 40, eos_token_id=eos, pad_token_id=0), expected)
    assert fast_generate(model, ids, 40, eos_token_id=[]).shape[1] == 49


def test_sampling_is_reproducible_and_respects_top_p():
    model, ids = tiny(), prompt()
    a = fast_generate(model, ids, 30, temperature=1.0, seed=3)
    assert torch.equal(a, fast_generate(model, ids, 30, temperature=1.0, seed=3))
    assert not torch.equal(a, fast_generate(model, ids, 30, temperature=1.0, seed=4))
    greedy = fast_generate(model, ids, 30)
    assert torch.equal(fast_generate(model, ids, 30, temperature=1.0, top_p=1e-6, seed=3), greedy)


def test_rejects_padding_and_restores_training_mode():
    model, ids = tiny(), prompt(2)
    mask = torch.ones_like(ids)
    mask[0, 0] = 0
    with pytest.raises(ValueError, match="padded"):
        fast_generate(model, ids, 4, attention_mask=mask)
    model.train()
    fast_generate(model, ids, 4)
    assert model.training
    assert torch.equal(fast_generate(model, ids, 0), ids)


def test_extract_bos_subspace_warns_on_nonfinite():
    H = torch.eye(16)
    H[0, 0] = float("nan")
    with pytest.warns(UserWarning, match="Non-finite"):
        dec = extract_bos_subspace(H, rank=4)
    assert torch.isfinite(dec.U).all()
