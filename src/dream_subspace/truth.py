"""DreamTruth: Zero-Data Hallucination Detection & Synthetic-Data Filtering via <BOS> Nullspace Geometry.

Reuses the exact <BOS> subspace excavated by `dream_subspace` (`collect_layer_bos_bases`) to detect
hallucinations without any labeled truth data, external verifiers, or multi-rollout decoding:

  1. `walk_jsd` / `peak_walk_jsd` (DreamTruth-Shake):
       Perturbs ONLY the <BOS> nullspace via `BatchedDreamWalkContext` in ONE batched forward pass
       and measures mean/peak Jensen-Shannon divergence against the clean distribution.
       Sign-invariant across tested architectures (Dense Transformers & Hybrid GatedDeltaNet) and
       effective for both closed-book truthfulness and Context-Grounded private data (`D_priv`) filtering.
  2. `null_ratio` (Logit-Free Internal Geometry):
       Measures the fraction of final-layer MLP input energy spilling outside the <BOS> core
       (`1 - ||k U||^2 / ||k||^2`). Excels on closed-book QA selective abstention and detecting
       "confidently wrong" reasoning errors inside `<think>` chains even when NLL fails.

Safety guard:
  Automatically ignores special control tokens (e.g. `<think>`, `</think>`, BOS/EOS/PAD) and marks
  responses with fewer than `min_content_tokens` non-special tokens as `valid=False` so truncated
  control-tag generations cannot poison batch filtering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from dream_subspace.bos import (
    BOSBasis,
    collect_layer_bos_bases,
    discover_decoder_projections,
    get_decoder_layers,
    sample_bos_dreams,
)
from dream_subspace.walk import BatchedDreamWalkContext

T = TypeVar("T")

VALID_MODES = ("grounded", "universal", "think", "closed_book")


@dataclass
class DreamTruthScore:
    """Zero-data faithfulness & stability metrics for a single (prompt, response) pair."""

    walk_jsd: float
    peak_walk_jsd: float
    null_ratio: float
    nll: float
    entropy: float
    n_tokens: int
    valid: bool
    risk_score: float
    mode: str = "grounded"


def _jsd_probs(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence between probability distributions p and q along the last dim."""
    m = 0.5 * (p + q)
    kl1 = (p * (p.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(dim=-1)
    kl2 = (q * (q.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(dim=-1)
    return 0.5 * (kl1 + kl2)


def _znorm(vals: list[float]) -> list[float]:
    if not vals:
        return []
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
    if sd < 1e-12:
        return [0.0 for _ in vals]
    return [(v - mu) / sd for v in vals]


def _default_down_proj_targets(model: nn.Module, n_layers: int) -> dict[str, nn.Module]:
    """Select the last `n_layers` MLP down-projection modules across standard decoder architectures."""
    layers = get_decoder_layers(model)
    n_total = len(layers)
    start = max(0, n_total - max(1, n_layers))
    targets: dict[str, nn.Module] = {}
    for i in range(start, n_total):
        layer = layers[i]
        mod = None
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for attr in ("down_proj", "c_proj", "fc2", "w2", "dense_4h_to_h"):
                cand = getattr(mlp, attr, None)
                if cand is not None:
                    mod = cand
                    break
        if mod is None:
            # Fallback to last discovered projection in this layer
            projs = discover_decoder_projections(layer)
            if projs:
                mod = list(projs.values())[-1]
        if mod is not None:
            targets[f"l{i}_down"] = mod
    if not targets:
        raise ValueError("DreamTruthGate could not discover MLP down-projection targets in model.")
    return targets


def _extract_special_token_ids(tokenizer: Any) -> set[int]:
    specials: set[int] = set()
    all_sp = getattr(tokenizer, "all_special_ids", None)
    if all_sp:
        specials.update(int(x) for x in all_sp if x is not None and int(x) >= 0)
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        tid = getattr(tokenizer, attr, None)
        if tid is not None and int(tid) >= 0:
            specials.add(int(tid))
    # Also filter common reasoning control tags like <think> / </think> if present in vocab
    vocab_getter = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(vocab_getter):
        for tag in ("<think>", "</think>", "<|im_start|>", "<|im_end|>"):
            try:
                tid = vocab_getter(tag)
                if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
                    specials.add(tid)
            except Exception:
                pass
    return specials


class DreamTruthGate:
    """Zero-Data Hallucination Detector & Synthetic-Data Filter powered by <BOS> nullspace geometry.

    Example:
        >>> gate = DreamTruthGate.from_bos(model, tokenizer, n_layers=8, rank=128)
        >>> score = gate.score_response(prompt, response, mode="grounded")
        >>> kept, dropped, scores = gate.filter_synthetic(
        ...     records, prompt_fn=lambda r: r["prompt"], response_fn=lambda r: r["answer"], keep_ratio=0.75
        ... )
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        target_modules: dict[str, nn.Module],
        bases: dict[str, torch.Tensor],
        *,
        sigma: float = 0.10,
        walk_rank: int = 16,
        n_walks: int = 6,
        default_seed: int = 42,
    ):
        if not target_modules or not bases:
            raise ValueError("DreamTruthGate requires non-empty target_modules and bases.")
        self.model = model
        self.tokenizer = tokenizer
        self.target_modules = dict(target_modules)
        self.bases: dict[str, torch.Tensor] = {
            k: (v.U if isinstance(v, BOSBasis) else v).detach().cpu()
            for k, v in bases.items()
            if k in self.target_modules
        }
        if not self.bases:
            raise ValueError("No overlapping keys between target_modules and bases.")
        self.sigma = float(sigma)
        self.walk_rank = int(walk_rank)
        self.n_walks = int(n_walks)
        self.default_seed = int(default_seed)
        self._last_key = list(self.bases.keys())[-1]
        self._special_ids = _extract_special_token_ids(tokenizer)

    @classmethod
    def from_bos(
        cls,
        model: nn.Module,
        tokenizer: Any,
        *,
        n_layers: int = 8,
        rank: int = 128,
        n_seqs: int = 24,
        seq_len: int = 64,
        batch_size: int = 8,
        max_tokens: int = 1024,
        sigma: float = 0.10,
        walk_rank: int = 16,
        n_walks: int = 6,
        seed: int = 42,
        solve_device: str | torch.device = "cpu",
        target_modules: dict[str, nn.Module] | None = None,
        bases: dict[str, torch.Tensor | BOSBasis] | None = None,
    ) -> "DreamTruthGate":
        """Build a zero-data DreamTruthGate directly from a model's own <BOS> self-dreams.

        If `bases` (e.g. already excavated for `BatchedDreamWalkContext`) are passed in,
        reuses them immediately with zero extra calibration cost.
        """
        mods = dict(target_modules) if target_modules is not None else _default_down_proj_targets(model, n_layers)
        if bases is not None:
            resolved_bases = {k: (v.U if isinstance(v, BOSBasis) else v) for k, v in bases.items()}
        else:
            dreams = sample_bos_dreams(
                model,
                tokenizer,
                n_seqs=n_seqs,
                seq_len=seq_len,
                batch_size=batch_size,
                temperature=1.0,
                top_p=0.95,
                seed=seed,
            )
            bos_map = collect_layer_bos_bases(
                model,
                dreams,
                mods,
                rank=rank,
                batch_size=batch_size,
                max_tokens=max_tokens,
                solve_device=solve_device,
            )
            resolved_bases = {k: v.U for k, v in bos_map.items()}
        return cls(
            model,
            tokenizer,
            mods,
            resolved_bases,
            sigma=sigma,
            walk_rank=walk_rank,
            n_walks=n_walks,
            default_seed=seed,
        )

    def _model_device(self) -> torch.device:
        for p in self.model.parameters():
            return p.device
        return torch.device("cpu")

    @staticmethod
    def _single_risk(mode: str, nll: float, ent: float, walk_jsd: float, peak_jsd: float, null_ratio: float) -> float:
        if mode == "grounded":
            return walk_jsd
        if mode == "universal":
            return walk_jsd
        if mode == "think":
            return null_ratio
        if mode == "closed_book":
            return ent + 0.35 * null_ratio
        raise ValueError(f"Unknown DreamTruth mode {mode!r}; expected one of {VALID_MODES}")

    @torch.no_grad()
    def score_response(
        self,
        prompt: str,
        response: str,
        *,
        mode: str = "grounded",
        min_content_tokens: int = 3,
        seed: int | None = None,
    ) -> DreamTruthScore:
        """Score a (prompt, response) pair using 1 clean pass + 1 batched <BOS> DreamWalk pass."""
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown DreamTruth mode {mode!r}; expected one of {VALID_MODES}")

        device = self._model_device()
        p_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        r_ids = self.tokenizer.encode(response, add_special_tokens=False)
        if not p_ids or not r_ids:
            return DreamTruthScore(
                walk_jsd=float("inf"),
                peak_walk_jsd=float("inf"),
                null_ratio=1.0,
                nll=float("inf"),
                entropy=float("inf"),
                n_tokens=0,
                valid=False,
                risk_score=float("inf"),
                mode=mode,
            )

        full_ids = p_ids + r_ids
        ans_start = len(p_ids)

        # Locate non-special content positions inside `r_ids` (guards against bare `<think>` / EOS tags!)
        content_offsets = [i for i, tid in enumerate(r_ids) if tid not in self._special_ids]
        n_content = len(content_offsets)
        if n_content < min_content_tokens:
            return DreamTruthScore(
                walk_jsd=float("inf"),
                peak_walk_jsd=float("inf"),
                null_ratio=1.0,
                nll=float("inf"),
                entropy=float("inf"),
                n_tokens=n_content,
                valid=False,
                risk_score=float("inf"),
                mode=mode,
            )

        ids = torch.tensor([full_ids], dtype=torch.long, device=device)
        sel_idx = torch.tensor(content_offsets, dtype=torch.long, device=device)

        # 1. Clean pass + capture last-layer MLP input activations for logit-free <BOS> null_ratio
        cap: dict[str, torch.Tensor] = {}
        last_mod = self.target_modules[self._last_key]

        def _cap_hook(_m, inp, _out):
            if inp and torch.is_tensor(inp[0]):
                cap["k"] = inp[0].detach()[0, ans_start - 1 : -1, :].float()

        handle = last_mod.register_forward_hook(_cap_hook)
        try:
            out_clean = self.model(ids, use_cache=False)
        finally:
            handle.remove()

        logits_all = out_clean["logits"] if isinstance(out_clean, dict) else out_clean.logits
        ans_logits = logits_all[0, ans_start - 1 : -1, :].float()[sel_idx]  # (T_c, V)
        ans_targets = ids[0, ans_start:][sel_idx]

        nll = float(F.cross_entropy(ans_logits, ans_targets).item())
        p_clean = F.softmax(ans_logits, dim=-1)
        entropy = float(-(p_clean * p_clean.clamp_min(1e-12).log()).sum(dim=-1).mean().item())

        U_last = self.bases[self._last_key].to(device=device, dtype=torch.float32)
        k_sel = cap["k"][sel_idx]
        core_e = (k_sel @ U_last).pow(2).sum(dim=-1)
        tot_e = k_sel.pow(2).sum(dim=-1).clamp_min(1e-12)
        null_ratio = float((1.0 - core_e / tot_e).clamp(0.0, 1.0).mean().item())

        # 2. DreamTruth-Shake: 1 batched forward pass of `n_walks` orthogonal <BOS> nullspace walks!
        walk_seed = self.default_seed if seed is None else int(seed)
        ids_rep = ids.expand(self.n_walks, -1)
        with BatchedDreamWalkContext(
            self.target_modules,
            self.bases,
            sigma=self.sigma,
            rank=self.walk_rank,
            batch_size=self.n_walks,
            seed=walk_seed,
        ):
            out_walk = self.model(ids_rep, use_cache=False)
        w_logits_all = out_walk["logits"] if isinstance(out_walk, dict) else out_walk.logits
        w_ans_logits = w_logits_all[:, ans_start - 1 : -1, :].float()[:, sel_idx, :]  # (W, T_c, V)
        p_walk = F.softmax(w_ans_logits, dim=-1)

        jsd_per_tok = _jsd_probs(p_clean.unsqueeze(0).expand(self.n_walks, -1, -1), p_walk).mean(dim=0)
        walk_jsd = float(jsd_per_tok.mean().item())
        peak_walk_jsd = float(jsd_per_tok.max().item())

        risk = self._single_risk(mode, nll, entropy, walk_jsd, peak_walk_jsd, null_ratio)
        return DreamTruthScore(
            walk_jsd=walk_jsd,
            peak_walk_jsd=peak_walk_jsd,
            null_ratio=null_ratio,
            nll=nll,
            entropy=entropy,
            n_tokens=n_content,
            valid=True,
            risk_score=risk,
            mode=mode,
        )

    @torch.no_grad()
    def filter_synthetic(
        self,
        records: Sequence[T],
        *,
        prompt_fn: Callable[[T], str],
        response_fn: Callable[[T], str],
        keep_ratio: float = 0.75,
        mode: str = "grounded",
        min_content_tokens: int = 3,
        seed: int | None = None,
    ) -> tuple[list[T], list[T], list[DreamTruthScore]]:
        """Filter a batch of Teacher-generated synthetic records without any labels.

        Returns `(kept, dropped, scores)` where `scores` aligns 1-to-1 with `records` and has
        batch-calibrated `risk_score` populated (lower = more truthful/faithful).
        Invalid items (`valid=False`) are always placed in `dropped`.
        """
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown DreamTruth mode {mode!r}; expected one of {VALID_MODES}")
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")

        base_seed = self.default_seed if seed is None else int(seed)
        scores = [
            self.score_response(
                prompt_fn(rec),
                response_fn(rec),
                mode=mode,
                min_content_tokens=min_content_tokens,
                seed=base_seed + idx,
            )
            for idx, rec in enumerate(records)
        ]

        valid_idxs = [i for i, s in enumerate(scores) if s.valid]
        if valid_idxs:
            z_nll = _znorm([scores[i].nll for i in valid_idxs])
            z_ent = _znorm([scores[i].entropy for i in valid_idxs])
            z_jsd = _znorm([scores[i].walk_jsd for i in valid_idxs])
            z_peak = _znorm([scores[i].peak_walk_jsd for i in valid_idxs])
            z_null = _znorm([scores[i].null_ratio for i in valid_idxs])

            for pos, i in enumerate(valid_idxs):
                if mode == "grounded":
                    # Empirically best on live D_priv RAG filtering (AUROC 0.9095 vs NLL 0.8235)
                    scores[i].risk_score = z_nll[pos] + 0.5 * z_peak[pos] + 0.5 * z_jsd[pos]
                elif mode == "universal":
                    scores[i].risk_score = z_jsd[pos]
                elif mode == "think":
                    scores[i].risk_score = z_null[pos]
                elif mode == "closed_book":
                    scores[i].risk_score = z_ent[pos] + 0.35 * z_null[pos]

        n_target_keep = min(len(valid_idxs), max(1, int(round(len(records) * keep_ratio)))) if valid_idxs else 0
        ranked_valid = sorted(valid_idxs, key=lambda i: scores[i].risk_score)
        keep_set = set(ranked_valid[:n_target_keep])

        kept = [rec for i, rec in enumerate(records) if i in keep_set]
        dropped = [rec for i, rec in enumerate(records) if i not in keep_set]
        return kept, dropped, scores
