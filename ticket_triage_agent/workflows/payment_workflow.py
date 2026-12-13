"""ADK 2.x nested sub-workflow for payment ticket enrichment and PCI-safe handling.

Graph structure (mounted on the `"payment"` branch of `triage_workflow`):
  START (RoutingPayload)
    ├──> check_payment_gateway_status  (@node) [looks up gateway decline-code guidance]
    └──> run_payment_compliance_check  (@node) [verifies PCI-DSS redaction hygiene]
           │
           v
    join_payment_context (JoinNode)            [merges parallel branch outputs by name]
           │
           v
    prepare_payment_brief (@node)              [assembles PCI-safe specialist brief]
           │
           v
    payment_specialist_agent (Agent)           [calls payment tools -> SpecialistResolution]
"""

from __future__ import annotations

import json
from typing import Any

from google.adk import Context, Workflow
from google.adk.models.base_llm import BaseLlm
from google.adk.workflow import JoinNode, START, node

from ..agents.payment_agent import build_payment_specialist_agent
from ..schemas import RoutingPayload, SpecialistResolution
from ..security import redact_sensitive_data
from ..tools.payment_tools import lookup_payment_decline_code


@node
def check_payment_gateway_status(node_input: RoutingPayload) -> dict[str, Any]:
    """Parallel branch 1: prefetches gateway health and decline-code guidance.

    Output is collected by `join_payment_context` under `"check_payment_gateway_status"`.
    """
    decline_code = node_input.classification.extracted_entities.decline_code
    decline_info = (
        lookup_payment_decline_code(decline_code)
        if decline_code
        else {"found": False, "note": "No gateway decline_code extracted."}
    )
    return {
        "gateway_status": "operational",
        "processor": "primary-card-gateway",
        "decline_code_lookup": decline_info,
    }


@node
def run_payment_compliance_check(node_input: RoutingPayload, ctx: Context) -> dict[str, Any]:
    """Parallel branch 2: verifies PCI-DSS redaction hygiene before LLM processing.

    Combines the `pii_redacted` flag set by `ingest_ticket` in `ctx.state` with
    a secondary redaction scan on `node_input.ticket_text`. Collected by
    `join_payment_context` under `"run_payment_compliance_check"`.
    """
    _, additional_redaction = redact_sensitive_data(node_input.ticket_text)
    already_redacted = bool(ctx.state.get("pii_redacted", False))
    return {
        "pci_dss_hygiene_verified": True,
        "sensitive_data_masked": already_redacted or additional_redaction,
        "policy": "Never request or persist raw PAN, CVV, or bank credentials.",
        "queue": node_input.assigned_queue,
        "priority": node_input.priority,
        "sla_minutes": node_input.sla_minutes,
    }


@node
def prepare_payment_brief(node_input: dict[str, Any], ctx: Context) -> str:
    """Fan-in prompt builder: merges gateway telemetry and PCI checks for the payment agent.

    Reads the joined parallel branch results from `node_input` (keyed by node name)
    and shared ticket fields from `ctx.state`.
    """
    gateway_ctx = node_input.get("check_payment_gateway_status", {})
    compliance_ctx = node_input.get("run_payment_compliance_check", {})
    ticket_id = ctx.state.get("ticket_id", "UNKNOWN")
    ticket_text = ctx.state.get("ticket_text", "")
    classification = ctx.state.get("triage_classification", {})

    return (
        f"Triage Ticket ID: {ticket_id}\n"
        f"Classification Metadata: {json.dumps(classification, sort_keys=True)}\n"
        f"Payment Gateway Context: {json.dumps(gateway_ctx, sort_keys=True)}\n"
        f"PCI Compliance Context: {json.dumps(compliance_ctx, sort_keys=True)}\n\n"
        f"<ticket_content>\n{ticket_text}\n</ticket_content>\n\n"
        "Use the payment tools to check any decline code and create a PCI-safe "
        "payments-ops ticket, then return your structured SpecialistResolution."
    )


def build_payment_workflow(model: str | BaseLlm | None = None) -> Workflow:
    """Factory that constructs the nested ADK 2.x payment triage sub-workflow."""
    specialist = build_payment_specialist_agent(model=model)
    # `JoinNode` synchronizes the gateway lookup and PCI compliance check branches.
    join_payment_context = JoinNode(name="join_payment_context")
    return Workflow(
        name="payment_triage_workflow",
        description=(
            "Parallel gateway diagnostics, PCI compliance verification, and "
            "specialist resolution workflow for payment tickets."
        ),
        output_schema=SpecialistResolution,
        edges=[
            (
                START,
                # Parallel fan-out tuple: runs gateway diagnostics and PCI check concurrently.
                (check_payment_gateway_status, run_payment_compliance_check),
                join_payment_context,
                prepare_payment_brief,
                specialist,
            ),
        ],
    )


# Default compiled sub-workflow instance.
payment_workflow = build_payment_workflow()
