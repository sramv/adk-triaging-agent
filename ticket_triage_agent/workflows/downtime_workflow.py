"""ADK 2.x nested sub-workflow for downtime/outage enrichment and SRE escalation.

Graph structure (mounted on the `"downtime"` branch of `triage_workflow`):
  START (RoutingPayload)
    ├──> check_service_health     (@node) [prefetches live service health telemetry]
    └──> assess_incident_severity (@node) [determines SRE paging & war-room flags]
           │
           v
    join_downtime_context (JoinNode)      [merges parallel branch outputs by node name]
           │
           v
    prepare_downtime_brief (@node)        [assembles enriched SRE brief prompt]
           │
           v
    downtime_specialist_agent (Agent)     [calls SRE tools -> SpecialistResolution]
"""

from __future__ import annotations

import json
from typing import Any

from google.adk import Context, Workflow
from google.adk.models.base_llm import BaseLlm
from google.adk.workflow import JoinNode, START, node

from ..agents.downtime_agent import build_downtime_specialist_agent
from ..schemas import RoutingPayload, SpecialistResolution
from ..tools.downtime_tools import get_service_status


@node
def check_service_health(node_input: RoutingPayload) -> dict[str, Any]:
    """Parallel branch 1: prefetches service health telemetry for any extracted `service_name`.

    Output is stored by `join_downtime_context` under `"check_service_health"`.
    """
    service_name = node_input.classification.extracted_entities.service_name
    if not service_name:
        return {
            "service_checked": False,
            "service_name": None,
            "note": "No specific service_name extracted; specialist should check ticket details.",
        }
    return {
        "service_checked": True,
        "health": get_service_status(service_name),
    }


@node
def assess_incident_severity(node_input: RoutingPayload) -> dict[str, Any]:
    """Parallel branch 2: computes deterministic SRE paging and incident-bridge policy.

    Output is stored by `join_downtime_context` under `"assess_incident_severity"`.
    """
    severity = node_input.classification.severity
    page_oncall = severity in {"high", "critical"}
    open_war_room = severity == "critical"
    return {
        "queue": node_input.assigned_queue,
        "priority": node_input.priority,
        "sla_minutes": node_input.sla_minutes,
        "page_oncall_sre": page_oncall,
        "open_incident_bridge": open_war_room,
    }


@node
def prepare_downtime_brief(node_input: dict[str, Any], ctx: Context) -> str:
    """Fan-in prompt builder: combines joined telemetry and policy for the SRE agent.

    Reads the two parallel branch outputs from `node_input` (keyed by node name)
    plus shared ticket metadata from `ctx.state`.
    """
    health_ctx = node_input.get("check_service_health", {})
    incident_ctx = node_input.get("assess_incident_severity", {})
    ticket_id = ctx.state.get("ticket_id", "UNKNOWN")
    ticket_text = ctx.state.get("ticket_text", "")
    classification = ctx.state.get("triage_classification", {})

    return (
        f"Triage Ticket ID: {ticket_id}\n"
        f"Classification Metadata: {json.dumps(classification, sort_keys=True)}\n"
        f"Service Health Telemetry: {json.dumps(health_ctx, sort_keys=True)}\n"
        f"Incident Escalation Policy: {json.dumps(incident_ctx, sort_keys=True)}\n\n"
        f"<ticket_content>\n{ticket_text}\n</ticket_content>\n\n"
        "Use the SRE incident tools to verify service status and register an incident "
        "ticket, then return your structured SpecialistResolution."
    )


def build_downtime_workflow(model: str | BaseLlm | None = None) -> Workflow:
    """Factory that constructs the nested ADK 2.x downtime triage sub-workflow."""
    specialist = build_downtime_specialist_agent(model=model)
    # `JoinNode` waits for both parallel enrichment branches before handing off to `prepare_downtime_brief`.
    join_downtime_context = JoinNode(name="join_downtime_context")
    return Workflow(
        name="downtime_triage_workflow",
        description=(
            "Parallel service health telemetry and SRE escalation workflow for "
            "outage, latency, and downtime tickets."
        ),
        output_schema=SpecialistResolution,
        edges=[
            (
                START,
                # Parallel fan-out tuple: runs health lookup and severity policy concurrently.
                (check_service_health, assess_incident_severity),
                join_downtime_context,
                prepare_downtime_brief,
                specialist,
            ),
        ],
    )


# Default compiled sub-workflow instance.
downtime_workflow = build_downtime_workflow()
