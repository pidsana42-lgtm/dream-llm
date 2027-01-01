"""DreamSide: 1/2/3-Bit <BOS>-OBS Delta Side Files for Base-Model Recovery.

Compresses the dense post-training delta Delta = W_IT - W_Base via <BOS>-OBS so that rounding
errors divert into the <BOS> nullspace: (W_IT - Delta_hat) x_BOS ≈ W_Base x_BOS even at 1 bit.
"""
from __future__ import annotations

import hashlib
import json

import torch
from torch import nn

from dream_subspace.quant import gptq_quantize_matrix


@torch.no_grad()
def compress_delta_sidefile(
    W_it: torch.Tensor,
    W_base: torch.Tensor,
    H_bos: torch.Tensor,
    bits: int = 1,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress post-training delta Delta = W_IT - W_Base into a low-bit <BOS>-OBS side file.

    Returns:
        delta_hat: Quantized side-file delta
        W_recovered: Recovered base weight W_IT - delta_hat
    """
    delta = W_it.float() - W_base.float()
    delta_hat = gptq_quantize_matrix(delta, H_bos, bits=bits, group_size=group_size, actorder=True)
    W_recovered = (W_it.float() - delta_hat).to(dtype=W_it.dtype)
    return delta_hat.to(dtype=W_it.dtype), W_recovered


def _tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _state_checksum(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(memoryview(_tensor_bytes(tensor).numpy()))
    return digest.hexdigest()


def _model_state(model):
    state = model.state_dict()
    if any(not isinstance(t, torch.Tensor) or t.layout != torch.strided or
           t.is_quantized or t.device.type == "meta" for t in state.values()):
        raise ValueError("Restore sidefiles require materialized, dense, non-quantized state tensors")
    return state


def _check_layout(name, source, saved):
    if not isinstance(saved, torch.Tensor) or saved.layout != torch.strided or (
        source.shape != saved.shape or source.dtype != saved.dtype
    ):
        raise ValueError(f"Restore sidefile tensor shape or dtype mismatch for {name!r}")


def make_restore_sidefile(source: nn.Module, target: nn.Module, *, delta_only: bool = True) -> dict:
    """Make a source-bound lossless sidefile for model state tensors.

    Delta mode stores bytewise XOR for changed tensors. Full mode stores the
    complete target state. Persist this mapping with torch.save and read it with
    torch.load(..., weights_only=True). The separate OBS delta API is lossy.
    """
    if type(delta_only) is not bool:
        raise ValueError("delta_only must be a bool")
    old, new = _model_state(source), _model_state(target)
    if old.keys() != new.keys():
        raise ValueError("Restore sidefile model state keys must match")
    tensors = {}
    for name, tensor in new.items():
        _check_layout(name, old[name], tensor)
        if delta_only:
            after = _tensor_bytes(tensor)
            delta = _tensor_bytes(old[name]) ^ after
            if torch.count_nonzero(delta):
                tensors[name] = delta.reshape(tensor.shape + (tensor.element_size(),))
        else:
            tensors[name] = tensor.detach().to("cpu", copy=True)
    return {"version": 1, "delta_only": delta_only, "tensors": tensors,
            "source_sha256": _state_checksum(old), "target_sha256": _state_checksum(new)}


@torch.no_grad()
def apply_restore_sidefile(model: nn.Module, sidefile: dict) -> None:
    """Verify and apply a lossless sidefile in place, preserving parameter ties.

    Validates source and staged target state before writes. If the live layout
    cannot realize the staged state, roll back every written tensor.
    """
    if not isinstance(sidefile, dict) or sidefile.get("version") != 1:
        raise ValueError("Unsupported restore sidefile version")
    delta_only = sidefile.get("delta_only")
    tensors = sidefile.get("tensors")
    state = _model_state(model)
    if type(delta_only) is not bool or not isinstance(tensors, dict) or (
        not tensors.keys() <= state.keys() or (not delta_only and tensors.keys() != state.keys())
    ):
        raise ValueError("Invalid restore sidefile tensor keys or mode")
    if _state_checksum(state) != sidefile.get("source_sha256"):
        raise ValueError("Restore sidefile source checksum mismatch")

    changes = {}
    for name, saved in tensors.items():
        current = state[name]
        if delta_only:
            if (not isinstance(saved, torch.Tensor) or saved.layout != torch.strided
                or saved.shape != current.shape + (current.element_size(),) or saved.dtype != torch.uint8):
                raise ValueError(f"Restore sidefile delta shape or dtype mismatch for {name!r}")
            raw = _tensor_bytes(current) ^ saved.detach().cpu().reshape(-1)
            changes[name] = raw.view(current.dtype).reshape(current.shape)
        else:
            _check_layout(name, current, saved)
            changes[name] = saved.detach()
    if _state_checksum({**state, **changes}) != sidefile.get("target_sha256"):
        raise ValueError("Restore sidefile target checksum mismatch")

    backups = {name: state[name].clone() for name in changes}
    written = []
    try:
        for name, tensor in changes.items():
            state[name].copy_(tensor)
            written.append(name)
        if _state_checksum(_model_state(model)) != sidefile["target_sha256"]:
            raise ValueError("Restore sidefile target checksum mismatch after writes; check shared weights")
    except BaseException:
        for name in reversed(written):
            state[name].copy_(backups[name])
        raise
