"""Payment domain tools with strict PCI/PII redaction for ADK 2.x agents.

How ADK uses these functions:
  - Both `lookup_payment_decline_code` and `create_payment_ticket` are attached
    to `payment_specialist_agent` via `tools=[...]`.
  - `lookup_payment_decline_code` is ALSO called directly during parallel
    enrichment in `check_payment_gateway_status` (`workflows/payment_workflow.py`).
  - `tool_context: Context | None = None` is automatically injected by ADK at
    runtime (and excluded from the LLM's function declaration schema) so tickets
    can carry `source_ticket_id` from `ctx.state["ticket_id"]`.
  - `create_payment_ticket` re-runs `redact_sensitive_data` on the summary so
    even if an LLM ever passed raw card/CVV/email data as a tool argument, the
    tool scrubs it before storing or returning the confirmation payload.
"""

from __future__ import annotations

import secrets
from typing import Any

from google.adk import Context

from ..security import redact_sensitive_data, validate_safe_identifier

# Local mock payment-gateway decline catalog for development & offline testing.
# Replace with your payment processor's decline taxonomy / API in production.
_DECLINE_CODE_GUIDANCE: dict[str, dict[str, Any]] = {
    "insufficient_funds": {
        "code": "insufficient_funds",
        "retryable": True,
        "category": "issuer_decline",
        "recommended_action": "Ask customer to verify available balance or switch payment method.",
    },
    "do_not_honor": {
        "code": "do_not_honor",
        "retryable": False,
        "category": "issuer_decline",
        "recommended_action": "Advise customer to contact their issuing bank to authorize the merchant charge.",
    },
    "expired_card": {
        "code": "expired_card",
        "retryable": False,
        "category": "card_metadata",
        "recommended_action": "Direct customer to update card expiration date via the secure billing portal.",
    },
    "authentication_required": {
        "code": "authentication_required",
        "retryable": True,
        "category": "3ds_challenge",
        "recommended_action": "Have customer retry checkout and complete 3D Secure (3DS2) verification.",
    },
    "gateway_timeout": {
        "code": "gateway_timeout",
        "retryable": True,
        "category": "processor_transient",
        "recommended_action": "Verify idempotency key to prevent duplicate capture before retrying.",
    },
}


def lookup_payment_decline_code(
    decline_code: str,
    tool_context: Context | None = None,
) -> dict[str, Any]:
    """Resolves a payment gateway decline code into remediation guidance.

    Args:
        decline_code: Gateway decline reason code (e.g., do_not_honor, insufficient_funds).
        tool_context: Optional ADK 2.x execution context.

    Returns:
        Dictionary with retryability, decline category, and recommended customer action.
    """
    # Enforce safe identifier syntax before consulting the decline-code dictionary.
    safe_code = validate_safe_identifier(decline_code, fallback="").lower()
    if not safe_code:
        return {
            "found": False,
            "error": "Invalid decline_code format.",
        }

    # Return safe escalation guidance when an unrecognized processor decline code appears.
    guidance = _DECLINE_CODE_GUIDANCE.get(safe_code)
    if guidance is None:
        return {
            "found": False,
            "code": safe_code,
            "retryable": False,
            "recommended_action": "Escalate to Payments Operations with transaction ID (never full card PAN).",
        }

    return {
        "found": True,
        **guidance,
        "triage_ticket_id": (
            tool_context.state.get("ticket_id") if tool_context is not None else None
        ),
    }


def create_payment_ticket(
    summary: str,
    priority: str = "P2",
    transaction_id: str | None = None,
    tool_context: Context | None = None,
) -> dict[str, Any]:
    """Creates a PCI-redacted ticket in the Payments Operations queue.

    Args:
        summary: Short description of the payment failure, refund payout, or chargeback issue.
        priority: Queue priority level (P1, P2, P3, or P4).
        transaction_id: Optional transaction reference ID (never a raw card number).
        tool_context: Optional ADK 2.x execution context.

    Returns:
        Confirmation dictionary containing the newly created payment ticket reference.
    """
    # Normalize priority and apply defense-in-depth PCI/PII redaction on the summary string.
    allowed_priorities = {"P1", "P2", "P3", "P4"}
    normalized_priority = priority.upper() if priority.upper() in allowed_priorities else "P2"
    safe_summary, redacted = redact_sensitive_data(summary.strip()[:300])
    safe_txn = validate_safe_identifier(transaction_id, fallback="NONE")

    # Generate a unique Payments Operations ticket reference (`PAY-*`).
    ref_id = f"PAY-{secrets.token_hex(3).upper()}"

    return {
        "status": "created",
        "reference_ticket_id": ref_id,
        "queue": "payments-ops",
        "priority": normalized_priority,
        "transaction_id": safe_txn,
        "pci_redaction_applied": redacted,
        "summary": safe_summary,
        "source_ticket_id": (
            tool_context.state.get("ticket_id") if tool_context is not None else None
        ),
    }
