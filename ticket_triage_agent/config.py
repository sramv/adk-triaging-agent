"""Environment-driven configuration for the ADK 2.x ticket triaging agent."""

from __future__ import annotations

from dataclasses import dataclass
import os

DEFAULT_MODEL_NAME = "gemini-2.5-flash"
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_MAX_TICKET_LENGTH = 8_000


def _parse_float_env(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _parse_int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class TriageConfig:
    """Immutable runtime settings for the ticket triaging workflow."""

    model_name: str
    confidence_threshold: float
    max_ticket_length: int


def get_config() -> TriageConfig:
    """Loads validated settings from environment variables with safe defaults."""
    model_name = os.getenv("ADK_MODEL", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
    confidence_threshold = _parse_float_env(
        "TRIAGE_CONFIDENCE_THRESHOLD",
        DEFAULT_CONFIDENCE_THRESHOLD,
        minimum=0.0,
        maximum=1.0,
    )
    max_ticket_length = _parse_int_env(
        "TRIAGE_MAX_TICKET_LENGTH",
        DEFAULT_MAX_TICKET_LENGTH,
        minimum=256,
        maximum=32_000,
    )
    return TriageConfig(
        model_name=model_name,
        confidence_threshold=confidence_threshold,
        max_ticket_length=max_ticket_length,
    )


def get_model_name() -> str:
    """Returns the configured Gemini model identifier."""
    return get_config().model_name
