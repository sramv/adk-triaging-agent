"""ADK 2.x nested sub-workflow for billing ticket enrichment and resolution."""

from __future__ import annotations

import json
from typing import Any

from google.adk import Context, Workflow
from google.adk.models.base_llm import BaseLlm
from google.adk.workflow import JoinNode, START, node

from ..agents.billing_agent import build_billing_specialist_agent
from ..schemas import RoutingPayload, SpecialistResolution
from ..tools.billing_tools import lookup_invoice_status


@node
def lookup_billing_context(node_input: RoutingPayload) -> dict[str, Any]:
    """Prefetches invoice context in parallel when an invoice_id was extracted."""
    invoice_id = node_input.classification.extracted_entities.invoice_id
    if not invoice_id:
        return {
            "invoice_prefetched": False,
            "invoice_id": None,
            "note": "No invoice_id extracted from ticket; specialist may ask customer if needed.",
        }
    return {
        "invoice_prefetched": True,
        "invoice_lookup": lookup_invoice_status(invoice_id),
    }


@node
def evaluate_billing_sla(node_input: RoutingPayload) -> dict[str, Any]:
    """Determines billing escalation flags and SLA targets in parallel."""
    severity = node_input.classification.severity
    requires_finance_approval = severity in {"high", "critical"}
    return {
        "queue": node_input.assigned_queue,
        "priority": node_input.priority,
        "sla_minutes": node_input.sla_minutes,
        "requires_finance_approval": requires_finance_approval,
    }


@node
def prepare_billing_brief(node_input: dict[str, Any], ctx: Context) -> str:
    """Combines parallel enrichment outputs into a structured prompt for the billing agent."""
    invoice_ctx = node_input.get("lookup_billing_context", {})
    sla_ctx = node_input.get("evaluate_billing_sla", {})
    ticket_id = ctx.state.get("ticket_id", "UNKNOWN")
    ticket_text = ctx.state.get("ticket_text", "")
    classification = ctx.state.get("triage_classification", {})

    return (
        f"Triage Ticket ID: {ticket_id}\n"
        f"Classification Metadata: {json.dumps(classification, sort_keys=True)}\n"
        f"Prefetched Invoice Context: {json.dumps(invoice_ctx, sort_keys=True)}\n"
        f"Billing SLA Policy: {json.dumps(sla_ctx, sort_keys=True)}\n\n"
        f"<ticket_content>\n{ticket_text}\n</ticket_content>\n\n"
        "Use the billing tools to verify any invoice and create a billing-ops ticket, "
        "then return your structured SpecialistResolution."
    )


def build_billing_workflow(model: str | BaseLlm | None = None) -> Workflow:
    """Constructs the ADK 2.x billing triage sub-workflow."""
    specialist = build_billing_specialist_agent(model=model)
    join_billing_context = JoinNode(name="join_billing_context")
    return Workflow(
        name="billing_triage_workflow",
        description=(
            "Parallel context enrichment and specialist resolution workflow for "
            "billing, invoice, and subscription tickets."
        ),
        output_schema=SpecialistResolution,
        edges=[
            (
                START,
                (lookup_billing_context, evaluate_billing_sla),
                join_billing_context,
                prepare_billing_brief,
                specialist,
            ),
        ],
    )


billing_workflow = build_billing_workflow()
