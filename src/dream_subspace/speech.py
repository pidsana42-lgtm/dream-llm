"""Build calibration batches from unlabeled PCM audio."""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np
import torch

from dream_subspace.architecture import is_speech_model, model_type


def _read_wave(path: str | Path, sampling_rate: int) -> np.ndarray:
    with wave.open(str(path), "rb") as audio:
        if audio.getsampwidth() != 2 or audio.getframerate() != sampling_rate:
            raise ValueError(f"{path}: expected a {sampling_rate} Hz 16-bit PCM WAV")
        channels = audio.getnchannels()
        pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    if not pcm.size:
        raise ValueError(f"{path}: calibration audio is empty")
    return pcm.reshape(-1, channels).astype(np.float32).mean(axis=1) / 32768


@torch.no_grad()
def speech_calibration_batches(model, processor, audio_paths, *, max_new_tokens=64):
    """Yield model kwargs for Whisper, Qwen3-ASR, or a supported CTC model.

    Audio inputs are unlabeled. Generative speech models supply their own decoder
    tokens from their native generation method. Each batch holds a single clip.
    """
    kind = model_type(model)
    if not is_speech_model(model):
        raise ValueError(f"Unsupported speech calibration model: {kind}")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    dtype = next(model.parameters()).dtype
    device = next(model.parameters()).device
    feature_extractor = getattr(processor, "feature_extractor", processor)
    sampling_rate = feature_extractor.sampling_rate
    for path in audio_paths:
        waveform = _read_wave(path, sampling_rate)
        if kind == "qwen3_asr":
            inputs = processor.apply_transcription_request(audio=waveform, return_tensors="pt")
        elif kind == "whisper":
            inputs = processor(waveform, sampling_rate=sampling_rate, return_tensors="pt",
                               return_attention_mask=True)
        else:
            inputs = feature_extractor(waveform, sampling_rate=sampling_rate, return_tensors="pt",
                                       return_attention_mask=True)
        batch = {key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
                 for key, value in inputs.items()}
        if kind in ("whisper", "qwen3_asr"):
            options = {"do_sample": False, "max_new_tokens": max_new_tokens}
            if kind == "qwen3_asr":
                suppressed = model.generation_config.suppress_tokens or []
                options["suppress_tokens"] = [*suppressed, model.config.audio_token_id]
            generated = model.generate(**batch, **options)
            sequences = generated.sequences if hasattr(generated, "sequences") else generated
            if kind == "whisper":
                start = sequences.new_full((sequences.shape[0], 1), model.config.decoder_start_token_id)
                batch["decoder_input_ids"] = (
                    sequences if torch.equal(sequences[:, :1], start) else torch.cat((start, sequences), dim=1)
                )
            else:
                prefix_mask = batch["attention_mask"]
                suffix_len = sequences.shape[1] - prefix_mask.shape[1]
                batch["input_ids"] = sequences
                batch["attention_mask"] = torch.cat(
                    (prefix_mask, prefix_mask.new_ones((prefix_mask.shape[0], suffix_len))), dim=1
                )
                batch.pop("mm_token_type_ids", None)
        yield batch
