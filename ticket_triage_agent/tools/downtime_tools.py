"""Downtime and SRE incident tools for ADK 2.x specialist agents.

How ADK uses these functions:
  - Both `get_service_status` and `create_incident_ticket` are attached to
    `downtime_specialist_agent` via `tools=[...]`.
  - `get_service_status` is ALSO invoked directly inside `check_service_health`
    (`workflows/downtime_workflow.py`) during parallel prefetching before the
    specialist LLM runs.
  - `tool_context: Context | None = None` is ADK's auto-injected runtime context
    (hidden from the LLM schema) so created incidents can link back to
    `tool_context.state["ticket_id"]`.
"""

from __future__ import annotations

import secrets
from typing import Any

from google.adk import Context

from ..security import redact_sensitive_data, validate_safe_identifier

# Local mock service status registry for development & offline testing.
# Replace with Cloud Monitoring / PagerDuty / Statuspage APIs in production.
_SERVICE_HEALTH: dict[str, dict[str, Any]] = {
    "checkout-api": {
        "service": "checkout-api",
        "status": "degraded",
        "active_incident": "INC-2026-884",
        "error_rate_pct": 14.2,
        "region": "us-central1",
        "summary": "Elevated HTTP 503 responses caused by upstream connection pool exhaustion.",
    },
    "auth-service": {
        "service": "auth-service",
        "status": "operational",
        "active_incident": None,
        "error_rate_pct": 0.02,
        "region": "global",
        "summary": "All authentication endpoints healthy.",
    },
    "dashboard-web": {
        "service": "dashboard-web",
        "status": "partial_outage",
        "active_incident": "INC-2026-889",
        "error_rate_pct": 8.5,
        "region": "asia-southeast1",
        "summary": "Intermittent 502 gateway errors on analytics dashboard queries.",
    },
}


def get_service_status(
    service_name: str,
    tool_context: Context | None = None,
) -> dict[str, Any]:
    """Checks current health, error rate, and active incident ID for a service.

    Args:
        service_name: Canonical service identifier (e.g., checkout-api, dashboard-web).
        tool_context: Optional ADK 2.x execution context.

    Returns:
        A dictionary describing current service health and any active incident.
    """
    # Sanitize the LLM-provided service identifier; on invalid or unknown services,
    # include `known_services` in the response so the LLM can self-correct if needed.
    safe_service = validate_safe_identifier(service_name, fallback="").lower()
    if not safe_service:
        return {
            "found": False,
            "status": "unknown",
            "known_services": sorted(_SERVICE_HEALTH.keys()),
            "message": "Invalid service_name format.",
        }

    record = _SERVICE_HEALTH.get(safe_service)
    if record is None:
        return {
            "found": False,
            "service": safe_service,
            "status": "unmonitored_or_unknown",
            "active_incident": None,
            "known_services": sorted(_SERVICE_HEALTH.keys()),
        }

    # Include `triage_ticket_id` from ADK session state when invoked via an Agent.
    return {
        "found": True,
        **record,
        "triage_ticket_id": (
            tool_context.state.get("ticket_id") if tool_context is not None else None
        ),
    }


def create_incident_ticket(
    summary: str,
    severity: str = "high",
    service_name: str | None = None,
    tool_context: Context | None = None,
) -> dict[str, Any]:
    """Creates an SRE downtime incident record and returns the incident reference.

    Args:
        summary: Short description of the service outage or degradation.
        severity: Incident severity level (low, medium, high, or critical).
        service_name: Optional affected service name.
        tool_context: Optional ADK 2.x execution context.

    Returns:
        Confirmation dictionary containing the incident ID, escalation tier, and SLA.
    """
    # Clamp unexpected severity strings to `"high"` (fail-safe bias for outage tickets).
    severity_norm = severity.lower()
    if severity_norm not in {"low", "medium", "high", "critical"}:
        severity_norm = "high"

    # Compute deterministic paging and SLA metadata matching `_QUEUE_POLICIES` in triage_workflow.py.
    pager_triggered = severity_norm in {"high", "critical"}
    sla_minutes = {"critical": 15, "high": 30, "medium": 120, "low": 240}[severity_norm]

    # Re-redact summary text and validate service name before creating the `INC-*` record.
    safe_summary, _ = redact_sensitive_data(summary.strip()[:300])
    safe_service = validate_safe_identifier(service_name, fallback="unspecified-service").lower()
    ref_id = f"INC-{secrets.token_hex(3).upper()}"

    return {
        "status": "created",
        "reference_ticket_id": ref_id,
        "queue": "sre-incident-response",
        "severity": severity_norm,
        "service": safe_service,
        "pager_triggered": pager_triggered,
        "sla_minutes": sla_minutes,
        "summary": safe_summary,
        "source_ticket_id": (
            tool_context.state.get("ticket_id") if tool_context is not None else None
        ),
    }
