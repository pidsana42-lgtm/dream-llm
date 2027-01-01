"""Progress events from model calibration and compression."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ProgressUpdate:
    """Current phase, optional block counts, and estimated seconds left in the phase."""

    phase: str
    completed: int = 0
    total: int | None = None
    eta_seconds: float | None = None


ProgressCallback = Callable[[ProgressUpdate], None]
