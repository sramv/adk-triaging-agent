"""Environment-driven configuration for the ADK 2.x ticket triaging agent.

Why this module exists:
Instead of hardcoding model names or routing thresholds inside agent definitions,
every agent and workflow node reads its settings through `get_config()` /
`get_model_name()`. Reading environment variables lazily at call time makes it
easy to switch models (via `ticket_triage_agent/.env` or shell exports) and
override thresholds during local testing or ADK evaluations.

Supported environment variables:
  - `ADK_MODEL`: Gemini model identifier passed to ADK `Agent(model=...)`.
  - `TRIAGE_CONFIDENCE_THRESHOLD`: Minimum classifier confidence in [0.0, 1.0]
    required before routing to a specialist queue (below this, ADK routes to
    the clarification fallback).
  - `TRIAGE_MAX_TICKET_LENGTH`: Maximum ticket character count kept before
    truncation in `ingest_ticket` (protects prompt budget and latency).
"""

from __future__ import annotations

from dataclasses import dataclass
import os

# Safe fallback values used whenever the corresponding environment variable is unset or invalid.
DEFAULT_MODEL_NAME = "gemini-2.5-flash"
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_MAX_TICKET_LENGTH = 8_000


def _parse_float_env(name: str, default: float, *, minimum: float, maximum: float) -> float:
    """Reads a float environment variable and clamps it to `[minimum, maximum]`.

    If the variable is missing, blank, or not a valid float, returns `default`
    rather than crashing agent startup.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    # Clamp out-of-range values so misconfigured env vars cannot break gating logic.
    return max(minimum, min(maximum, value))


def _parse_int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    """Reads an integer environment variable and clamps it to `[minimum, maximum]`.

    Falls back cleanly to `default` when the variable is missing or malformed.
    """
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
    """Immutable snapshot of runtime settings for the ticket triaging workflow.

    Using `frozen=True` guarantees workflow nodes cannot accidentally mutate
    shared configuration values during execution.
    """

    model_name: str
    confidence_threshold: float
    max_ticket_length: int


def get_config() -> TriageConfig:
    """Loads validated settings from environment variables with safe defaults.

    Called by workflow nodes (such as `ingest_ticket` and `route_ticket`) so
    runtime changes to environment variables take effect immediately.
    """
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
    """Convenience helper returning the Gemini model ID for ADK `Agent(model=...)`."""
    return get_config().model_name
