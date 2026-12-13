"""Unit tests for Pydantic schemas, input sanitization, and PII/PCI redaction.

Why test schemas and security helpers independently of ADK?
These functions and Pydantic models form the deterministic safety boundary
around our LLM agents. Testing them directly guarantees fast, 100% repeatable
verification of:
  - Strict Pydantic `Literal` / numeric bounds (`TicketClassification`, `SpecialistResolution`)
  - Control-character stripping and max-length truncation (`sanitize_ticket_text`)
  - Luhn-verified card PAN, CVV, and email redaction (`redact_sensitive_data`)
  - Strict allow-list identifier validation against injection/traversal (`validate_safe_identifier`)
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ticket_triage_agent.schemas import (
    SpecialistResolution,
    TicketClassification,
    TicketEntities,
    TriageWorkflowState,
)
from ticket_triage_agent.security import (
    redact_sensitive_data,
    sanitize_ticket_text,
    validate_safe_identifier,
)


def test_ticket_classification_validates_allowed_categories() -> None:
    """Ensures all four canonical TicketCategory values pass Pydantic validation."""
    for category in ("billing", "downtime", "payment", "unknown"):
        clf = TicketClassification(
            category=category,  # type: ignore[arg-type]
            severity="medium",
            confidence=0.88,
            summary="Sample ticket summary.",
            reasoning="Clear domain keywords matched.",
            extracted_entities=TicketEntities(invoice_id="INV-2026-1042"),
        )
        assert clf.category == category


def test_ticket_classification_rejects_invalid_category_or_confidence() -> None:
    """Verifies out-of-domain categories and out-of-range confidence scores raise ValidationError."""
    with pytest.raises(ValidationError):
        TicketClassification(
            category="shipping",  # type: ignore[arg-type]
            severity="low",
            confidence=0.9,
            summary="Invalid category",
            reasoning="Should fail validation.",
        )

    with pytest.raises(ValidationError):
        TicketClassification(
            category="billing",
            severity="low",
            confidence=1.5,
            summary="Out of range confidence",
            reasoning="Confidence > 1.0 should fail.",
        )


def test_sanitize_ticket_text_rejects_empty_and_strips_controls() -> None:
    """Confirms whitespace-only tickets fail fast and ASCII control bytes are stripped."""
    with pytest.raises(ValueError, match="must not be empty"):
        sanitize_ticket_text("   \n\t  ")

    cleaned, redacted = sanitize_ticket_text("  Hello\x00world\x07  ")
    assert cleaned == "Helloworld"
    assert redacted is False


def test_sanitize_ticket_text_truncates_oversized_payload() -> None:
    """Checks oversized tickets are bounded and tagged with `[TRUNCATED]` to protect prompt budgets."""
    oversized = "A" * 1000
    cleaned, _ = sanitize_ticket_text(oversized, max_length=256)
    assert cleaned.endswith("[TRUNCATED]")
    assert len(cleaned) <= 256 + len(" [TRUNCATED]")


def test_redact_sensitive_data_masks_luhn_pan_cvv_and_email() -> None:
    """Verifies PANs (preserving last 4 digits), CVVs, and emails are masked while invoice IDs remain intact."""
    # Standard Visa test card number (passes Luhn check)
    raw = (
        "Payment failed for card 4111 1111 1111 1111 with CVV: 123 "
        "for user alice@example.com on invoice INV-2026-1042."
    )
    sanitized, was_redacted = redact_sensitive_data(raw)
    assert was_redacted is True
    assert "4111 1111 1111 1111" not in sanitized
    assert "****-****-****-1111" in sanitized
    assert "123" not in sanitized
    assert "CVV: [REDACTED]" in sanitized
    assert "alice@example.com" not in sanitized
    assert "a***@example.com" in sanitized
    assert "INV-2026-1042" in sanitized


def test_validate_safe_identifier_rejects_traversal_and_injection() -> None:
    """Ensures path-traversal and SQL-injection payloads fall back instead of reaching tools."""
    assert validate_safe_identifier("INV-2026-1042") == "INV-2026-1042"
    assert validate_safe_identifier("../../etc/passwd", fallback="NONE") == "NONE"
    assert validate_safe_identifier("INV; DROP TABLE invoices;", fallback="NONE") == "NONE"


def test_state_and_resolution_models() -> None:
    """Checks default values and valid construction of `TriageWorkflowState` and `SpecialistResolution`."""
    state = TriageWorkflowState(ticket_id="TKT-1234", ticket_text="Invoice error")
    assert state.pii_redacted is False
    res = SpecialistResolution(
        category="billing",
        reference_ticket_id="BILL-ABC123",
        actions_taken=["Checked invoice"],
        next_steps=["Issue credit note"],
        customer_response="Your billing ticket has been created.",
    )
    assert res.category == "billing"
