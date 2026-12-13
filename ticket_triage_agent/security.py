"""Input validation, sanitization, and PII/PCI redaction utilities.

Why deterministic guardrails belong in an ADK workflow:
LLMs should never be the sole line of defense for privacy or input validation.
In this project, deterministic Python `@node` functions and tools call these
helpers BEFORE untrusted user text reaches an LLM prompt, session state, logs,
or downstream ticketing systems:
  - `sanitize_ticket_text(...)`: Runs first in `ingest_ticket` to strip control
    characters, bound input length, and mask PANs, CVVs, and email addresses.
  - `redact_sensitive_data(...)`: Also called inside ticket-creation tools and
    the payment compliance check as defense-in-depth, and reused by our custom
    ADK evaluation metric (`pii_pci_redaction_compliance`).
  - `validate_safe_identifier(...)`: Enforces an allow-list on extracted IDs
    (invoice IDs, service names, transaction IDs) before passing them to tools.
"""

from __future__ import annotations

import re

# Matches candidate 13-to-19 digit payment card sequences with optional spaces or hyphens.
# Candidates are further checked with `_passes_luhn` so ordinary numbers (like order IDs)
# are not falsely redacted.
_PAN_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# Matches explicit CVV/CVC/security-code mentions followed by 3 or 4 digits.
_CVV_RE = re.compile(r"(?i)\b(cvv|cvc|security\s*code)\s*[:=#-]?\s*\d{3,4}\b")

# Matches email addresses while capturing the first character and domain so we can
# preserve domain context (`a***@example.com`) without retaining personal identity.
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

# Matches non-printable ASCII control characters (preserving tabs/newlines `\t`, `\n`, `\r`).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Strict allow-list for external IDs passed into tools (blocks SQLi, path traversal, shell chars).
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _passes_luhn(digits: str) -> bool:
    """Validates a digit string using the Luhn checksum algorithm.

    Payment card Primary Account Numbers (PANs) of 13-19 digits satisfy the Luhn
    mod-10 check. Verifying this checksum reduces false positives on long numeric
    identifiers that are not real card numbers.
    """
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        # Double every second digit from the right; subtract 9 if the result is two digits.
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def redact_sensitive_data(text: str) -> tuple[str, bool]:
    """Masks payment card numbers (PANs), CVV codes, and email addresses.

    Returns:
        A tuple of `(redacted_text, was_redacted)` where `was_redacted` is True
        if at least one sensitive pattern was masked (stored in `ctx.state["pii_redacted"]`).
    """
    was_redacted = False

    def _mask_pan(match: re.Match[str]) -> str:
        """Replaces Luhn-valid card numbers while keeping only the last 4 digits."""
        nonlocal was_redacted
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits):
            was_redacted = True
            return f"****-****-****-{digits[-4:]}"
        return raw

    sanitized = _PAN_CANDIDATE_RE.sub(_mask_pan, text)

    def _mask_cvv(match: re.Match[str]) -> str:
        """Replaces CVV/CVC/security code digits with `[REDACTED]`."""
        nonlocal was_redacted
        was_redacted = True
        return f"{match.group(1)}: [REDACTED]"

    sanitized = _CVV_RE.sub(_mask_cvv, sanitized)

    def _mask_email(match: re.Match[str]) -> str:
        """Masks the local-part of email addresses (`alice@acme.com` -> `a***@acme.com`)."""
        nonlocal was_redacted
        was_redacted = True
        return f"{match.group(1)}***@{match.group(2)}"

    sanitized = _EMAIL_RE.sub(_mask_email, sanitized)
    return sanitized, was_redacted


def sanitize_ticket_text(raw_text: str, *, max_length: int = 8_000) -> tuple[str, bool]:
    """Validates, strips unsafe control characters, bounds length, and masks PII/PCI.

    Invoked by the entry `ingest_ticket` workflow node so every downstream ADK
    agent, tool, and session state entry operates strictly on sanitized text.

    Args:
        raw_text: Untrusted raw ticket message from the user or upstream webhook.
        max_length: Maximum permitted character length after normalization.

    Returns:
        A tuple of `(sanitized_text, was_redacted)`.

    Raises:
        ValueError: If the ticket text is not a string or is empty/whitespace-only.
    """
    if not isinstance(raw_text, str):
        raise ValueError("Ticket text must be a string.")

    # Remove invisible control bytes that can confuse parsers or obfuscate prompt injections.
    cleaned = _CONTROL_CHARS_RE.sub("", raw_text).strip()
    if not cleaned:
        raise ValueError("Ticket text must not be empty.")

    # Enforce a hard character cap to bound LLM token usage and prevent context flooding.
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip() + " [TRUNCATED]"

    # Mask sensitive payment/contact data before the text is persisted or sent to Gemini.
    return redact_sensitive_data(cleaned)


def validate_safe_identifier(value: str | None, *, fallback: str = "UNKNOWN") -> str:
    """Validates an external identifier against a strict allow-list pattern.

    LLM-extracted entities (`invoice_id`, `service_name`, `transaction_id`,
    `decline_code`) originate from untrusted user text. Calling this helper
    inside tools ensures only safe `[A-Za-z0-9_-]{1,64}` tokens are used for
    lookups or ticket records, returning `fallback` otherwise.
    """
    if not value:
        return fallback
    candidate = value.strip()
    if _SAFE_ID_RE.match(candidate):
        return candidate
    return fallback
