"""Select native Transformers model classes and speech calibration stacks."""

from __future__ import annotations

from torch import nn


_QWEN_VISION = frozenset(("qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_moe", "qwen4_exp"))
_QWEN_HYBRID = _QWEN_VISION | {f"{name}_text" for name in _QWEN_VISION}
_CTC_STACKS = {
    "wav2vec2": "wav2vec2.encoder.layers",
    "wav2vec2-bert": "wav2vec2_bert.encoder.layers",
    "wav2vec2-conformer": "wav2vec2_conformer.encoder.layers",
    "hubert": "hubert.encoder.layers",
    "wavlm": "wavlm.encoder.layers",
}
_WHISPER_STACKS = ("model.encoder.layers", "model.decoder.layers")
_QWEN_ASR_STACKS = (
    ("model.audio_tower.layers", "model.language_model.layers"),
    ("thinker.audio_tower.layers", "thinker.model.layers"),
)


def model_type(model_or_config) -> str:
    return getattr(getattr(model_or_config, "config", model_or_config), "model_type", "")


def is_hybrid_qwen(model) -> bool:
    return model_type(model) in _QWEN_HYBRID


def is_speech_model(model) -> bool:
    return model_type(model) in _CTC_STACKS or model_type(model) in ("whisper", "qwen3_asr")


def auto_model_class(config):
    """Use a native HF Auto class that preserves the checkpoint's outer architecture."""
    import transformers

    kind = model_type(config)
    if kind in _QWEN_VISION and not getattr(config, "language_model_only", False):
        return transformers.AutoModelForImageTextToText
    if kind in _CTC_STACKS:
        return transformers.AutoModelForCTC
    if kind in ("whisper", "qwen3_asr"):
        return transformers.AutoModelForSpeechSeq2Seq
    return transformers.AutoModelForCausalLM


def speech_layers(model: nn.Module) -> tuple[nn.Module, ...]:
    kind = model_type(model)
    candidates = {
        "whisper": (_WHISPER_STACKS,),
        "qwen3_asr": _QWEN_ASR_STACKS,
    }.get(kind)
    if kind in _CTC_STACKS:
        candidates = ((_CTC_STACKS[kind],),)
    for paths in candidates or ():
        try:
            stacks = [model.get_submodule(path) for path in paths]
        except (AttributeError, KeyError):
            continue
        if all(isinstance(stack, nn.ModuleList) and len(stack) for stack in stacks):
            return tuple(layer for stack in stacks for layer in stack)
    raise ValueError(f"Could not locate speech transformer blocks in {type(model).__name__}")

def has_3d_expert_parameters(layer: nn.Module, packed_ids: set[int] | None = None) -> bool:
    """Detect unpacked expert tensors without mistaking Conv1d kernels for expert weights."""
    packed_ids = packed_ids or set()
    return any(
        param.ndim == 3 and id(param) not in packed_ids
        for module in layer.modules() if not isinstance(module, nn.Conv1d)
        for param in module.parameters(recurse=False)
    )
