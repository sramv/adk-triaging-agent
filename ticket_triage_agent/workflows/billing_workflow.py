"""ADK 2.x nested sub-workflow for billing ticket enrichment and resolution.

How ADK 2.x nested sub-workflows and parallel fan-out/fan-in work:
In `triage_workflow.py`, this entire `Workflow` is plugged directly into the
`"billing"` branch of the parent's `RoutingMap`. When triggered, ADK passes
`route_ticket`'s `RoutingPayload` output into this sub-workflow's `START`:

  START (RoutingPayload)
    ├──> lookup_billing_context (@node)   [runs concurrently]
    └──> evaluate_billing_sla   (@node)   [runs concurrently]
           │
           v
    join_billing_context (JoinNode)       [waits for both; merges outputs into a dict]
           │
           v
    prepare_billing_brief (@node)         [formats consolidated prompt for the LLM]
           │
           v
    billing_specialist_agent (Agent)      [calls billing tools -> SpecialistResolution]

Declaring `output_schema=SpecialistResolution` on the sub-workflow guarantees
its final output matches what the parent workflow's `format_triage_response` expects.
"""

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
    """Parallel branch 1: prefetches invoice metadata when `invoice_id` was extracted.

    ADK deserializes the parent router's `RoutingPayload` dict into `node_input`.
    The returned dict is collected by `join_billing_context` under this function's
    name (`"lookup_billing_context"`).
    """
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
    """Parallel branch 2: computes billing escalation flags and SLA metadata.

    Runs concurrently with `lookup_billing_context`; its output is collected by
    `join_billing_context` under the key `"evaluate_billing_sla"`.
    """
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
    """Fan-in prompt builder: merges `JoinNode` outputs + `ctx.state` for the billing LLM.

    `JoinNode` hands this node a dict keyed by each upstream parallel node's name
    (`node_input["lookup_billing_context"]` and `node_input["evaluate_billing_sla"]`).
    The returned string becomes the prompt sent to `billing_specialist_agent`.
    """
    invoice_ctx = node_input.get("lookup_billing_context", {})
    sla_ctx = node_input.get("evaluate_billing_sla", {})
    # Read shared session fields saved earlier by `ingest_ticket` and `ticket_classifier_agent`.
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
    """Factory that constructs the nested ADK 2.x billing triage sub-workflow."""
    specialist = build_billing_specialist_agent(model=model)
    # `JoinNode` synchronizes parallel branches and aggregates their outputs into a single dict.
    join_billing_context = JoinNode(name="join_billing_context")
    return Workflow(
        name="billing_triage_workflow",
        description=(
            "Parallel context enrichment and specialist resolution workflow for "
            "billing, invoice, and subscription tickets."
        ),
        # Guarantees this sub-workflow returns a validated `SpecialistResolution` to the parent.
        output_schema=SpecialistResolution,
        edges=[
            (
                START,
                # A nested tuple inside `edges` tells ADK to fan out and run both nodes in parallel.
                (lookup_billing_context, evaluate_billing_sla),
                join_billing_context,
                prepare_billing_brief,
                specialist,
            ),
        ],
    )


# Default compiled sub-workflow instance.
billing_workflow = build_billing_workflow()
