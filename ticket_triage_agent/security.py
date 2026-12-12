"""Input validation, sanitization, and PII/PCI redaction utilities.

All incoming ticket text is treated as untrusted external data. Card numbers
(PANs), CVV hints, and email addresses are masked before persisting to session
state, emitting logs, or forwarding to downstream payment tools.
"""

from __future__ import annotations

import re

# Matches candidate 13-to-19 digit payment card sequences with optional spaces or hyphens.
_PAN_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_CVV_RE = re.compile(r"(?i)\b(cvv|cvc|security\s*code)\s*[:=#-]?\s*\d{3,4}\b")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _passes_luhn(digits: str) -> bool:
    """Validates a digit string using the Luhn checksum algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def redact_sensitive_data(text: str) -> tuple[str, bool]:
    """Masks payment card numbers (PANs), CVV codes, and email addresses.

    Returns:
        A tuple of `(redacted_text, was_redacted)`.
    """
    was_redacted = False

    def _mask_pan(match: re.Match[str]) -> str:
        nonlocal was_redacted
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits):
            was_redacted = True
            return f"****-****-****-{digits[-4:]}"
        return raw

    sanitized = _PAN_CANDIDATE_RE.sub(_mask_pan, text)

    def _mask_cvv(match: re.Match[str]) -> str:
        nonlocal was_redacted
        was_redacted = True
        return f"{match.group(1)}: [REDACTED]"

    sanitized = _CVV_RE.sub(_mask_cvv, sanitized)

    def _mask_email(match: re.Match[str]) -> str:
        nonlocal was_redacted
        was_redacted = True
        return f"{match.group(1)}***@{match.group(2)}"

    sanitized = _EMAIL_RE.sub(_mask_email, sanitized)
    return sanitized, was_redacted


def sanitize_ticket_text(raw_text: str, *, max_length: int = 8_000) -> tuple[str, bool]:
    """Validates, strips unsafe control characters, bounds length, and masks PII/PCI.

    Args:
        raw_text: Untrusted raw ticket message from the user or upstream webhook.
        max_length: Maximum permitted character length after normalization.

    Returns:
        A tuple of `(sanitized_text, was_redacted)`.

    Raises:
        ValueError: If the ticket text is empty or whitespace-only.
    """
    if not isinstance(raw_text, str):
        raise ValueError("Ticket text must be a string.")

    cleaned = _CONTROL_CHARS_RE.sub("", raw_text).strip()
    if not cleaned:
        raise ValueError("Ticket text must not be empty.")

    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip() + " [TRUNCATED]"

    return redact_sensitive_data(cleaned)


def validate_safe_identifier(value: str | None, *, fallback: str = "UNKNOWN") -> str:
    """Validates an external identifier against a strict allow-list pattern."""
    if not value:
        return fallback
    candidate = value.strip()
    if _SAFE_ID_RE.match(candidate):
        return candidate
    return fallback
