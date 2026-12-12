"""ADK 2.x nested sub-workflow for downtime/outage enrichment and SRE escalation."""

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
    """Prefetches service health telemetry in parallel for any extracted service_name."""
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
    """Determines SRE paging policy and incident bridge requirements in parallel."""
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
    """Combines service telemetry and escalation metadata for the downtime specialist."""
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
    """Constructs the ADK 2.x downtime triage sub-workflow."""
    specialist = build_downtime_specialist_agent(model=model)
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
                (check_service_health, assess_incident_severity),
                join_downtime_context,
                prepare_downtime_brief,
                specialist,
            ),
        ],
    )


downtime_workflow = build_downtime_workflow()
