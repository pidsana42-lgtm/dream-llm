"""Unit tests for DreamTruthGate (zero-data hallucination detection & synthetic-data filtering)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dream_subspace import DreamTruthGate, DreamTruthScore


class TinyMLP(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 64):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyBlock(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 64):
        super().__init__()
        self.mlp = TinyMLP(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, inter: int = 64, n_layers: int = 4):
        super().__init__()
        self.config = SimpleNamespace(bos_token_id=1, eos_token_id=2, vocab_size=vocab)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([TinyBlock(hidden, inter) for _ in range(n_layers)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(x))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_p: float = 0.95,
        pad_token_id: int | None = None,
        eos_token_id: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        ids = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(ids).logits[:, -1, :]
            probs = torch.softmax(logits / max(temperature, 1e-4), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1) if do_sample else probs.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
        return ids


class TinyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = 3
    all_special_ids = [0, 1, 2, 3, 4, 5]

    _vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "<think>": 4, "</think>": 5}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        out = [self.bos_token_id] if add_special_tokens else []
        for word in text.strip().split():
            if word in self._vocab:
                out.append(self._vocab[word])
            else:
                out.append(6 + (sum(ord(c) for c in word) % 58))
        return out


@pytest.fixture
def tiny_setup():
    torch.manual_seed(0)
    model = TinyCausalLM(vocab=64, hidden=32, inter=64, n_layers=4).eval()
    tok = TinyTokenizer()
    return model, tok


def test_from_bos_and_score_response_invariants(tiny_setup):
    model, tok = tiny_setup
    w_before = [p.detach().clone() for p in model.parameters()]

    gate = DreamTruthGate.from_bos(
        model, tok, n_layers=2, rank=8, n_seqs=6, seq_len=12, batch_size=3, sigma=0.10, walk_rank=4, n_walks=4, seed=42
    )
    assert len(gate.target_modules) == 2
    assert len(gate.bases) == 2

    s1 = gate.score_response("Document alpha beta gamma", "the answer is forty two days", mode="grounded", seed=7)
    s2 = gate.score_response("Document alpha beta gamma", "the answer is forty two days", mode="grounded", seed=7)

    assert isinstance(s1, DreamTruthScore)
    assert s1.valid is True
    assert s1.n_tokens == 6
    assert math.isfinite(s1.walk_jsd) and s1.walk_jsd >= 0.0
    assert s1.peak_walk_jsd >= s1.walk_jsd - 1e-7
    assert 0.0 <= s1.null_ratio <= 1.0
    assert math.isfinite(s1.nll) and s1.nll >= 0.0
    assert math.isfinite(s1.entropy) and s1.entropy >= 0.0
    # Deterministic under identical seed
    assert abs(s1.walk_jsd - s2.walk_jsd) < 1e-6
    assert abs(s1.null_ratio - s2.null_ratio) < 1e-6

    # Model weights must remain bit-for-bit untouched after DreamTruth scoring
    for p_old, p_now in zip(w_before, model.parameters()):
        assert torch.equal(p_old, p_now)


def test_special_token_truncation_guard(tiny_setup):
    model, tok = tiny_setup
    gate = DreamTruthGate.from_bos(
        model, tok, n_layers=2, rank=8, n_seqs=4, seq_len=10, batch_size=2, walk_rank=4, n_walks=3, seed=42
    )
    # Bare <think> tag must be flagged invalid (regression guard for thinking models!)
    s_bad = gate.score_response("Document alpha", "<think>", min_content_tokens=3)
    assert s_bad.valid is False
    assert s_bad.n_tokens == 0
    assert math.isinf(s_bad.risk_score)

    # Empty response also invalid
    s_empty = gate.score_response("Document alpha", "", min_content_tokens=3)
    assert s_empty.valid is False


@pytest.mark.parametrize("mode", ["grounded", "universal", "think", "closed_book"])
def test_filter_synthetic_all_modes(tiny_setup, mode):
    model, tok = tiny_setup
    gate = DreamTruthGate.from_bos(
        model, tok, n_layers=2, rank=8, n_seqs=4, seq_len=10, batch_size=2, walk_rank=4, n_walks=3, seed=42
    )
    records = [
        {"p": "Doc one two", "a": "alpha beta gamma delta"},
        {"p": "Doc three four", "a": "epsilon zeta eta theta"},
        {"p": "Doc five six", "a": "iota kappa lambda mu"},
        {"p": "Doc seven eight", "a": "nu xi omicron pi"},
        {"p": "Doc nine ten", "a": "<think>"},  # invalid control-tag output -> MUST be dropped!
    ]
    kept, dropped, scores = gate.filter_synthetic(
        records,
        prompt_fn=lambda r: r["p"],
        response_fn=lambda r: r["a"],
        keep_ratio=0.60,
        mode=mode,
        min_content_tokens=3,
        seed=123,
    )
    assert len(scores) == len(records)
    assert len(kept) + len(dropped) == len(records)
    assert len(kept) == 3  # round(5 * 0.60) = 3, all valid
    assert all(r["a"] != "<think>" for r in kept)
    assert any(r["a"] == "<think>" for r in dropped)


def test_reuse_precomputed_bases_zero_recalibration(tiny_setup):
    model, tok = tiny_setup
    gate1 = DreamTruthGate.from_bos(
        model, tok, n_layers=2, rank=8, n_seqs=4, seq_len=10, batch_size=2, walk_rank=4, n_walks=3, seed=42
    )
    # Reuse bases directly without calling sample_bos_dreams again
    gate2 = DreamTruthGate.from_bos(
        model, tok, target_modules=gate1.target_modules, bases=gate1.bases, walk_rank=4, n_walks=3, seed=42
    )
    s1 = gate1.score_response("Doc a b", "one two three four", seed=99)
    s2 = gate2.score_response("Doc a b", "one two three four", seed=99)
    assert abs(s1.walk_jsd - s2.walk_jsd) < 1e-6
    assert abs(s1.null_ratio - s2.null_ratio) < 1e-6
