# ruff: noqa: CPY001
"""Higgs text-to-speech service for Pipecat."""

from .tts import BosonHttpTTSService, BosonTTSService


__all__ = ["BosonHttpTTSService", "BosonTTSService"]
