"""Run projection calibration with the layer's native masks and state."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from time import monotonic

import torch

from dream_subspace.architecture import is_hybrid_qwen, is_speech_model, speech_layers
from dream_subspace.bos import get_decoder_layers, sample_bos_dreams
from dream_subspace.progress import ProgressCallback, ProgressUpdate


class _StopCalibration(Exception):
    pass


def _move(value, device):
    if torch.is_tensor(value):
        return value.detach().to(device)
    if isinstance(value, tuple):
        return tuple(_move(x, device) for x in value)
    if isinstance(value, list):
        return [_move(x, device) for x in value]
    if isinstance(value, dict):
        return {key: _move(x, device) for key, x in value.items()}
    return value


def _run_until(model, hook, batch):
    try:
        model(**batch)
    except _StopCalibration:
        return
    finally:
        hook.remove()
    raise ValueError("The calibration inputs did not reach the selected transformer block")


def _capture_first(model, layer, batches, device):
    captured = []

    def capture(_module, args, kwargs):
        captured.append((_move(args, "cpu"), _move(kwargs, "cpu")))
        raise _StopCalibration

    for batch in batches:
        kwargs = _move(batch, device)
        hook = layer.register_forward_pre_hook(capture, with_kwargs=True)
        _run_until(model, hook, kwargs)
    return captured


def _advance(layer, captured, device, repair_nonfinite):
    for args, kwargs in captured:
        out = layer(*_move(args, device), **_move(kwargs, device))
        hidden = _move(out[0] if isinstance(out, tuple) else out, "cpu")
        if repair_nonfinite and not torch.isfinite(hidden).all():
            hidden = torch.nan_to_num(hidden, nan=0.0, posinf=65000.0, neginf=-65000.0)
        yield ((hidden, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": hidden})


def _text_batches(model, tokenizer, n_dreams, seq_len, batch_size, seed):
    if tokenizer is None or min(n_dreams, seq_len, batch_size) < 1:
        raise ValueError("BOS calibration needs a tokenizer and positive sampling sizes")
    dreams = sample_bos_dreams(
        model, tokenizer, n_seqs=n_dreams, seq_len=seq_len, batch_size=min(16, n_dreams), seed=seed
    )
    for i in range(0, len(dreams), batch_size):
        rows = dreams[i:i + batch_size]
        width = min(seq_len, *(row.numel() for row in rows))
        yield {"input_ids": torch.stack([row[:width] for row in rows]), "use_cache": False}


def _native_layer_runs(model, layers, inputs, device):
    # Hybrid blocks can receive distinct masks or embeddings from the parent.
    # Speech decoders also depend on the current encoder state.
    def stop_after(*_):
        raise _StopCalibration

    def replay(layer, batch):
        kwargs = _move(batch, device)
        _run_until(model, layer.register_forward_hook(stop_after), kwargs)

    for layer in layers:
        yield layer, [lambda batch=batch, layer=layer: replay(layer, batch) for batch in inputs]


def _captured_layer_runs(layers, captured, device, repair_nonfinite):
    for i, layer in enumerate(layers):
        def run(args, kwargs, layer=layer):
            return layer(*_move(args, device), **_move(kwargs, device))

        yield layer, [lambda args=args, kwargs=kwargs, run=run: run(args, kwargs)
                      for args, kwargs in captured]
        if i + 1 < len(layers):
            captured = list(_advance(layer, captured, device, repair_nonfinite))


def calibration_layers(model, tokenizer, calibration_batches, *, layer_path,
                       n_dreams, seq_len, batch_size, seed, repair_nonfinite=False,
                       progress_callback: ProgressCallback | None = None, progress_phase="Processing blocks"):
    """Yield blocks and one callback per calibration input, in execution order."""
    speech = is_speech_model(model)
    if speech and calibration_batches is None:
        raise ValueError("Speech calibration needs audio inputs in calibration_batches")
    layers = (speech_layers(model) if speech and layer_path is None
              else tuple(get_decoder_layers(model, layer_path=layer_path)))
    if progress_callback is not None:
        progress_callback(ProgressUpdate("Preparing calibration data"))
    batches = (_text_batches(model, tokenizer, n_dreams, seq_len, batch_size, seed)
               if calibration_batches is None else calibration_batches)
    device = next(model.parameters()).device
    inputs = []
    supports_cache = "use_cache" in inspect.signature(model.forward).parameters
    for batch in batches:
        if not isinstance(batch, Mapping) or not batch:
            raise ValueError("Calibration batches must be nonempty model input mappings")
        kwargs = dict(batch)
        if supports_cache:
            kwargs["use_cache"] = False
        if kwargs.get("past_key_values") is not None or kwargs.get("cache") is not None:
            raise ValueError("Calibration batches must start without an existing generation cache")
        inputs.append(_move(kwargs, "cpu"))
    if not inputs:
        raise ValueError("Provide at least one calibration batch")

    if calibration_batches is not None or is_hybrid_qwen(model):
        layer_runs = _native_layer_runs(model, layers, inputs, device)
    else:
        captured = _capture_first(model, layers[0], inputs, device)
        layer_runs = _captured_layer_runs(layers, captured, device, repair_nonfinite)

    if progress_callback is None:
        yield from layer_runs
        return

    total = len(layers)
    progress_callback(ProgressUpdate(progress_phase, total=total))
    started = monotonic()
    for completed, layer_run in enumerate(layer_runs, start=1):
        yield layer_run
        remaining = (monotonic() - started) / completed * (total - completed)
        progress_callback(ProgressUpdate(progress_phase, completed, total, remaining))
