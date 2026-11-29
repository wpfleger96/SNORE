"""Domain exceptions for SNORE."""

from __future__ import annotations

__all__ = ["NotFoundError", "UnreadableWaveformError"]


class NotFoundError(ValueError):
    """Raised when a requested resource does not exist."""


class UnreadableWaveformError(ValueError):
    """Raised when a stored waveform blob cannot be decoded."""
