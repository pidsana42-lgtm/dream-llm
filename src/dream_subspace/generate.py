"""`fast_generate`: compiled StaticCache decoding, so packed 2-bit models run at benchmark speed.

Plain `model.generate()` launches one GPU kernel per projection from Python, and on small layers that
launch overhead costs more than the arithmetic. `fast_generate` runs the prefill eagerly and then a
`torch.compile`d single-token step on a `StaticCache`, which lets CUDA graphs replay all launches at once.

Compiling takes a while on the first call. The compiled step and its cache are kept per model and reused
by later calls with the same batch size whose total length fits the same cache size.
"""
from __future__ import annotations

import inspect
import warnings
import weakref
from typing import Iterable

import torch
import torch.nn as nn

from dream_subspace.architecture import is_hybrid_qwen, is_speech_model
from dream_subspace.moe_split import RealPacked2BitSharedCoreMoE
from dream_subspace.split import RealPacked2BitLinear
from dream_subspace.triton_kernel import MAX_TRITON_ROWS

_CACHE_ROUND = 256  # cache lengths are rounded up to this multiple, so similar requests share one graph
_EOS_CHECK_EVERY = 16  # reading a stop flag synchronizes CPU and GPU, so it is not done on every token

_compiled: "weakref.WeakKeyDictionary[nn.Module, dict]" = weakref.WeakKeyDictionary()


def _make_static_cache(model: nn.Module, batch_size: int, max_len: int):
    """Build a `StaticCache` on transformers 4.x and 5.x, whose constructors take different arguments."""
    from transformers import StaticCache

    accepted = inspect.signature(StaticCache.__init__).parameters
    kwargs = {"config": model.config, "max_cache_len": max_len, "device": model.device, "dtype": model.dtype}
    kwargs["max_batch_size" if "max_batch_size" in accepted else "batch_size"] = batch_size
    return StaticCache(**{k: v for k, v in kwargs.items() if k in accepted})


def _make_step(model: nn.Module):
    """`(tokens, positions, cache) -> logits of the last position`."""
    # A weak reference: the step is stored in a dictionary keyed by the model and must not keep it alive.
    ref = weakref.ref(model)
    accepted = inspect.signature(type(model).forward).parameters
    takes_cache_position = "cache_position" in accepted
    cache_name = "past_key_values" if "past_key_values" in accepted else "cache"  # renamed in transformers 5.x

    def step(tok, pos, cache):
        extra = {"cache_position": pos} if takes_cache_position else {}
        out = ref()(
            input_ids=tok,
            position_ids=pos[None].expand(tok.shape[0], -1),
            use_cache=True,
            **{cache_name: cache},
            **extra,
        )
        return out.logits[:, -1]

    return step


def clear_fast_generate_cache(model: nn.Module | None = None) -> None:
    """Free the compiled steps and static caches of `model`, or of every model."""
    if model is None:
        _compiled.clear()
    else:
        _compiled.pop(model, None)


def _eos_ids(model: nn.Module, eos_token_id) -> list[int]:
    if eos_token_id is None:
        eos_token_id = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = getattr(model.config, "eos_token_id", None)
    if eos_token_id is None:
        return []
    return [int(i) for i in eos_token_id] if isinstance(eos_token_id, Iterable) else [int(eos_token_id)]


def _pick(logits: torch.Tensor, temperature: float, top_p: float, generator) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    probs, order = (logits.float() / temperature).softmax(-1).sort(-1, descending=True)
    # Drop tokens whose preceding cumulative mass already reached top_p; the first token always stays
    probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0.0)
    return order.gather(-1, torch.multinomial(probs, 1, generator=generator))


def _generate_hybrid(model, input_ids, max_new_tokens, attention_mask, temperature, top_p,
                     seed, eos_token_id, pad_token_id):
    options = {
        "attention_mask": attention_mask if attention_mask is not None else torch.ones_like(input_ids),
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "return_dict_in_generate": False,
    }
    if temperature > 0:
        options.update(temperature=temperature, top_p=top_p, top_k=0)
    if eos_token_id is not None:
        options["eos_token_id"] = eos_token_id
    if pad_token_id is not None:
        options["pad_token_id"] = pad_token_id
    was_training = model.training
    model.eval()
    try:
        if seed is None or temperature == 0:
            return model.generate(input_ids=input_ids, **options)
        devices = [input_ids.device.index] if input_ids.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(input_ids.device):
                    torch.cuda.manual_seed(seed)
            return model.generate(input_ids=input_ids, **options)
    finally:
        model.train(was_training)


@torch.no_grad()
def fast_generate(
    model: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    *,
    attention_mask: torch.Tensor | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int | None = None,
    compile: bool | None = None,
) -> torch.Tensor:
    """Generate up to `max_new_tokens` tokens and return `input_ids` followed by the new tokens.

    Args:
        temperature: 0 (default) decodes greedily; larger values sample, optionally with `top_p` and `seed`.
        eos_token_id: Stop token(s). Defaults to the model's generation config; pass `[]` to never stop.
        pad_token_id: Fills rows that stopped early. Defaults to the first stop token.
        compile: Defaults to True on CUDA and False elsewhere, where CUDA graphs do not apply.

    Hybrid Qwen models use native generation to manage their attention and
    recurrent caches. The compiled path for other models requires equal-length prompts.
    """
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError(f"`input_ids` must have shape (batch, length >= 1), got {tuple(input_ids.shape)}.")
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("`temperature` must be >= 0 and `top_p` in (0, 1].")
    if is_speech_model(model):
        raise ValueError("Speech inference requires the model's native generate or CTC forward with audio inputs")
    hybrid = is_hybrid_qwen(model)
    if not hybrid and attention_mask is not None and not bool(attention_mask.all()):
        raise ValueError("`fast_generate` does not support padded batches; use `model.generate` instead.")
    if max_new_tokens < 1:
        return input_ids
    if hybrid:
        if compile:
            raise ValueError("Compiled fast_generate is unavailable for hybrid Qwen caches; use native generation")
        return _generate_hybrid(model, input_ids, max_new_tokens, attention_mask, temperature,
                                top_p, seed, eos_token_id, pad_token_id)
    batch, n_prompt = input_ids.shape
    if batch > MAX_TRITON_ROWS and any(
        isinstance(m, (RealPacked2BitLinear, RealPacked2BitSharedCoreMoE)) for m in model.modules()
    ):
        warnings.warn(
            f"Batches above {MAX_TRITON_ROWS} rows use the slow pure-PyTorch 2-bit path; split the batch.",
            UserWarning,
            stacklevel=2,
        )
    if compile is None:
        compile = input_ids.is_cuda

    device = input_ids.device
    eos = _eos_ids(model, eos_token_id)
    eos_t = torch.tensor(eos, device=device, dtype=input_ids.dtype)
    pad = pad_token_id if pad_token_id is not None else (eos[0] if eos else 0)
    generator = None
    if temperature > 0 and seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    max_len = -(-(n_prompt + max_new_tokens) // _CACHE_ROUND) * _CACHE_ROUND
    limit = getattr(model.config, "max_position_embeddings", None)
    if limit is not None and n_prompt + max_new_tokens <= limit:
        max_len = min(max_len, limit)

    was_training = model.training
    model.eval()
    try:
        eager_step = _make_step(model)
        if compile:
            store = _compiled.setdefault(model, {})
            key = (batch, max_len, device, model.dtype)
            if key not in store:
                step = torch.compile(eager_step, mode="reduce-overhead", fullgraph=True)
                store[key] = (step, _make_static_cache(model, batch, max_len))
            step, cache = store[key]
            cache.reset()
        else:
            step, cache = eager_step, _make_static_cache(model, batch, max_len)

        pos = torch.arange(n_prompt, device=device)
        # The prefill stays eager: its length changes per call, and it prepares the packed layers
        tok = _pick(eager_step(input_ids, pos, cache), temperature, top_p, generator)
        pos = pos[-1:] + 1
        new = [tok]
        done = torch.isin(tok, eos_t)
        for i in range(1, max_new_tokens):
            if eos and i % _EOS_CHECK_EVERY == 0 and bool(done.all()):
                break
            if compile:
                torch.compiler.cudagraph_mark_step_begin()
            # `_pick` copies what it needs, so the next CUDA graph run may overwrite the logits
            tok = _pick(step(tok, pos, cache), temperature, top_p, generator)
            if eos:
                tok = tok.masked_fill(done, pad)
                done = done | torch.isin(tok, eos_t)
            new.append(tok)
            pos = pos + 1
    finally:
        model.train(was_training)

    out = torch.cat(new, dim=1)
    if eos:
        # Tokens decoded after every row had stopped (up to the next check) are dropped
        is_eos = torch.isin(out, eos_t)
        first = torch.where(is_eos.any(1), is_eos.int().argmax(1), out.shape[1] - 1)
        out = out[:, : int(first.max()) + 1]
    return torch.cat([input_ids, out.to(input_ids.dtype)], dim=1)
