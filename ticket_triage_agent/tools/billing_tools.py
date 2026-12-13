"""Billing domain tools for ADK 2.x specialist agents.

How ADK uses these functions:
  - Both `lookup_invoice_status` and `create_billing_ticket` are registered in
    `billing_specialist_agent`'s `tools=[...]` list.
  - `lookup_invoice_status` is ALSO called directly by the `lookup_billing_context`
    workflow node in `workflows/billing_workflow.py` to prefetch invoice metadata
    in parallel before the LLM runs.
  - Notice `tool_context: Context | None = None`: ADK automatically injects the
    active execution `Context` when the LLM invokes the tool (and hides this
    parameter from Gemini), while defaulting to `None` lets direct Python calls
    and unit tests invoke the tool without mocking ADK context.
  - Keep function docstrings concise because ADK sends them directly to Gemini
    as the tool description.
"""

from __future__ import annotations

import secrets
from typing import Any

from google.adk import Context

from ..security import redact_sensitive_data, validate_safe_identifier

# Local mock invoice catalog for development & offline testing.
# Replace with an authenticated billing API client (e.g., Stripe/NetSuite) in production.
_MOCK_INVOICES: dict[str, dict[str, Any]] = {
    "INV-2026-1042": {
        "invoice_id": "INV-2026-1042",
        "status": "paid",
        "amount_usd": 499.00,
        "plan": "Enterprise Monthly",
        "duplicate_charge_flag": True,
        "billing_cycle": "2026-11-01 to 2026-11-30",
    },
    "INV-2026-2088": {
        "invoice_id": "INV-2026-2088",
        "status": "open",
        "amount_usd": 129.00,
        "plan": "Pro Monthly",
        "duplicate_charge_flag": False,
        "billing_cycle": "2026-12-01 to 2026-12-31",
    },
}


def lookup_invoice_status(
    invoice_id: str,
    tool_context: Context | None = None,
) -> dict[str, Any]:
    """Looks up invoice details and billing cycle metadata by invoice ID.

    Args:
        invoice_id: Alphanumeric invoice identifier (e.g., INV-2026-1042).
        tool_context: Optional ADK 2.x execution context.

    Returns:
        A dictionary containing invoice status, amount, plan, and anomaly flags.
    """
    # Validate the LLM-supplied identifier against a strict allow-list (`[A-Za-z0-9_-]`)
    # before querying any backend ledger; return an error dict instead of raising so
    # the LLM can explain or recover cleanly.
    safe_id = validate_safe_identifier(invoice_id, fallback="")
    if not safe_id:
        return {
            "found": False,
            "error": "Invalid invoice_id format. Expected alphanumeric ID such as INV-2026-1042.",
        }

    # Normalize case for ledger lookup; return explicit `found: False` on misses so
    # the specialist knows not to fabricate invoice amounts or plan names.
    record = _MOCK_INVOICES.get(safe_id.upper())
    if record is None:
        return {
            "found": False,
            "invoice_id": safe_id.upper(),
            "message": "Invoice not found in billing ledger; manual billing-ops verification required.",
        }

    # Correlate the lookup response with the root workflow's `ticket_id` when ADK
    # injected `tool_context` at runtime.
    return {
        "found": True,
        **record,
        "triage_ticket_id": (
            tool_context.state.get("ticket_id") if tool_context is not None else None
        ),
    }


def create_billing_ticket(
    summary: str,
    priority: str = "P3",
    invoice_id: str | None = None,
    tool_context: Context | None = None,
) -> dict[str, Any]:
    """Creates a ticket in the Billing Operations queue.

    Args:
        summary: Short description of the billing inquiry or discrepancy.
        priority: Queue priority level (P1, P2, P3, or P4).
        invoice_id: Optional invoice identifier related to this ticket.
        tool_context: Optional ADK 2.x execution context.

    Returns:
        Confirmation dictionary with the newly created billing ticket reference.
    """
    # Normalize priority to a known enum value in case the LLM passes lowercase or an unexpected tier.
    allowed_priorities = {"P1", "P2", "P3", "P4"}
    normalized_priority = priority.upper() if priority.upper() in allowed_priorities else "P3"

    # Defense-in-depth: re-redact PII/PCI and clamp summary length before persisting to a queue.
    safe_summary, _ = redact_sensitive_data(summary.strip()[:300])
    safe_invoice = validate_safe_identifier(invoice_id, fallback="NONE")

    # Generate a unique billing reference ID (`BILL-*`) used by downstream evals and replies.
    ref_id = f"BILL-{secrets.token_hex(3).upper()}"

    return {
        "status": "created",
        "reference_ticket_id": ref_id,
        "queue": "billing-ops",
        "priority": normalized_priority,
        "invoice_id": safe_invoice,
        "summary": safe_summary,
        "source_ticket_id": (
            tool_context.state.get("ticket_id") if tool_context is not None else None
        ),
    }
