"""Root ADK 2.x graph Workflow for support ticket classification and routing.

How this ADK 2.x graph executes a single ticket from start to finish:
  1. `START` passes the user's raw text message into `ingest_ticket` (`@node`).
  2. `ingest_ticket` runs deterministic sanitization & PII/PCI redaction, stores
     `ticket_id` / `ticket_text` / `pii_redacted` in `ctx.state`, and wraps the
     text in `<ticket_content>` tags for `ticket_classifier_agent`.
  3. `ticket_classifier_agent` (`Agent`) classifies the ticket using Gemini and
     outputs a validated `TicketClassification` JSON object (also saved to
     `ctx.state["triage_classification"]` via its `output_key`).
  4. `route_ticket` (`@node`) receives that `TicketClassification` object
     (auto-deserialized by ADK from the type hint!), applies the deterministic
     confidence threshold and SLA policy table, and returns `Event(route=..., output=...)`.
  5. ADK inspects `Event.route` against the `RoutingMap` dict in `edges` and
     dispatches to ONE branch: `billing_triage_workflow`, `downtime_triage_workflow`,
     `payment_triage_workflow`, or `DEFAULT_ROUTE` (`clarification_agent`).
  6. Whichever branch ran emits a `SpecialistResolution`, which flows into
     `format_triage_response` (`@node`) to build the final user-facing Markdown
     reply (`Event.message`) and structured `TriageResult` (`Event.output`).
"""

from __future__ import annotations

import logging
import secrets
from typing import Any

from google.adk import Context, Event, Workflow
from google.adk.models.base_llm import BaseLlm
from google.adk.workflow import DEFAULT_ROUTE, RetryConfig, START, node

from ..agents.clarification_agent import build_clarification_agent
from ..agents.classifier_agent import build_classifier_agent
from ..config import get_config
from ..schemas import (
    RoutedCategory,
    RoutingPayload,
    SpecialistResolution,
    TicketClassification,
    TriageResult,
    TriageWorkflowState,
)
from ..security import sanitize_ticket_text
from .billing_workflow import build_billing_workflow
from .downtime_workflow import build_downtime_workflow
from .payment_workflow import build_payment_workflow

logger = logging.getLogger(__name__)

# Categories eligible for direct specialist dispatch (if confidence meets threshold).
_ROUTABLE_CATEGORIES: frozenset[str] = frozenset({"billing", "downtime", "payment"})

# Deterministic business policy table mapping `(routed_category, severity)` to
# operational queue name, priority tier (P1-P4), and response SLA in minutes.
# Keeping SLA/priority policy in Python rather than in an LLM prompt makes it
# auditable, consistent, and impossible for prompt injection to tamper with.
_QUEUE_POLICIES: dict[str, dict[str, Any]] = {
    "billing": {
        "queue": "billing-ops",
        "sla_by_severity": {"critical": 60, "high": 120, "medium": 240, "low": 480},
        "priority_by_severity": {"critical": "P1", "high": "P2", "medium": "P3", "low": "P4"},
    },
    "downtime": {
        "queue": "sre-incident-response",
        "sla_by_severity": {"critical": 15, "high": 30, "medium": 120, "low": 240},
        "priority_by_severity": {"critical": "P1", "high": "P1", "medium": "P2", "low": "P3"},
    },
    "payment": {
        "queue": "payments-ops",
        "sla_by_severity": {"critical": 30, "high": 60, "medium": 180, "low": 360},
        "priority_by_severity": {"critical": "P1", "high": "P2", "medium": "P2", "low": "P3"},
    },
    "needs_clarification": {
        "queue": "general-triage",
        "sla_by_severity": {"critical": 60, "high": 120, "medium": 240, "low": 480},
        "priority_by_severity": {"critical": "P2", "high": "P3", "medium": "P3", "low": "P4"},
    },
}


# The `@node` decorator turns a plain Python function into a deterministic ADK
# Workflow step. `node_input` receives the previous node's output (here, the
# user's message string from `START`), and `ctx` gives access to `ctx.state`.
@node
def ingest_ticket(node_input: str, ctx: Context) -> str:
    """Validates, sanitizes, and redacts the raw ticket before LLM classification.

    Returning a `str` passes that formatted string as the prompt input to the
    next node in the graph (`ticket_classifier_agent`).
    """
    cfg = get_config()
    sanitized_text, was_redacted = sanitize_ticket_text(
        node_input, max_length=cfg.max_ticket_length
    )
    ticket_id = f"TKT-{secrets.token_hex(4).upper()}"

    # Persist sanitized metadata in `ctx.state` so downstream sub-workflows,
    # tools (`tool_context.state`), and the final formatter can read it.
    ctx.state["ticket_id"] = ticket_id
    ctx.state["ticket_text"] = sanitized_text
    ctx.state["pii_redacted"] = was_redacted

    # Log operational metadata only; never log raw ticket content or PII.
    logger.info(
        "Ingested ticket %s (length=%d, pii_redacted=%s)",
        ticket_id,
        len(sanitized_text),
        was_redacted,
    )

    # Wrap untrusted user input in explicit XML-style tags referenced by the classifier prompt.
    return (
        f"Ticket ID: {ticket_id}\n"
        f"<ticket_content>\n{sanitized_text}\n</ticket_content>"
    )


@node
def route_ticket(node_input: TicketClassification, ctx: Context) -> Event:
    """Applies deterministic confidence gating and emits an ADK 2.x routing `Event`.

    ADK automatically parses the classifier's JSON output into `TicketClassification`
    because of the `node_input: TicketClassification` type hint.

    Returning `Event(route=..., output=...)` is how an ADK `@node` tells a
    downstream `RoutingMap` dict which branch to activate AND what payload to
    pass into that branch.
    """
    cfg = get_config()
    ticket_id = str(ctx.state.get("ticket_id") or f"TKT-{secrets.token_hex(4).upper()}")
    ticket_text = str(ctx.state.get("ticket_text") or "")

    # Confidence gate: only dispatch to a specialist workflow when both the category
    # is known AND the classifier's confidence meets `TRIAGE_CONFIDENCE_THRESHOLD`.
    if (
        node_input.category in _ROUTABLE_CATEGORIES
        and node_input.confidence >= cfg.confidence_threshold
    ):
        routed_category: RoutedCategory = node_input.category  # type: ignore[assignment]
    else:
        # `"needs_clarification"` isn't in the RoutingMap keys, so ADK selects `DEFAULT_ROUTE`.
        routed_category = "needs_clarification"

    # Look up deterministic queue, priority, and SLA from `_QUEUE_POLICIES`.
    policy = _QUEUE_POLICIES[routed_category]
    assigned_queue = policy["queue"]
    priority = policy["priority_by_severity"][node_input.severity]
    sla_minutes = policy["sla_by_severity"][node_input.severity]

    # Store routing decisions in session state for `format_triage_response` and observability.
    ctx.state["routed_category"] = routed_category
    ctx.state["assigned_queue"] = assigned_queue
    ctx.state["priority"] = priority
    ctx.state["sla_minutes"] = sla_minutes

    # Bundle all context needed by the downstream specialist sub-workflow's parallel nodes.
    payload = RoutingPayload(
        ticket_id=ticket_id,
        ticket_text=ticket_text,
        routed_category=routed_category,
        assigned_queue=assigned_queue,
        priority=priority,
        sla_minutes=sla_minutes,
        classification=node_input,
    )

    logger.info(
        "Routed ticket %s -> route=%s queue=%s priority=%s confidence=%.2f",
        ticket_id,
        routed_category,
        assigned_queue,
        priority,
        node_input.confidence,
    )

    # `route` selects the edge in the RoutingMap; `output` becomes the branch's `node_input`.
    return Event(
        route=routed_category,
        output=payload.model_dump(),
    )


@node
def format_triage_response(node_input: SpecialistResolution, ctx: Context) -> Event:
    """Final fan-in node: builds the user-facing Markdown reply and structured `TriageResult`.

    Regardless of which branch ran (billing, downtime, payment, or clarification),
    ADK routes its `SpecialistResolution` output here so every ticket ends with a
    consistent Markdown summary (`Event.message`) and JSON payload (`Event.output`).
    """
    # Recover the classifier's output from `ctx.state` (saved via `output_key="triage_classification"`).
    raw_classification = ctx.state.get("triage_classification") or {}
    classification = TicketClassification.model_validate(raw_classification)

    ticket_id = str(ctx.state.get("ticket_id") or "TKT-UNKNOWN")
    routed_category: RoutedCategory = ctx.state.get("routed_category", node_input.category)
    assigned_queue = str(ctx.state.get("assigned_queue") or "general-triage")
    priority = str(ctx.state.get("priority") or "P3")
    sla_minutes = int(ctx.state.get("sla_minutes") or 240)

    # Assemble the unified machine-readable contract validated by Pydantic.
    result = TriageResult(
        ticket_id=ticket_id,
        category=routed_category,
        classifier_confidence=classification.confidence,
        severity=classification.severity,
        assigned_queue=assigned_queue,
        priority=priority,
        sla_minutes=sla_minutes,
        summary=classification.summary,
        reasoning=classification.reasoning,
        reference_ticket_id=node_input.reference_ticket_id,
        actions_taken=node_input.actions_taken,
        next_steps=node_input.next_steps,
        customer_response=node_input.customer_response,
    )
    result_dict = result.model_dump()
    ctx.state["triage_result"] = result_dict

    # Validate declared workflow state entries explicitly against TriageWorkflowState
    # while ignoring ADK-internal keys (e.g., `_RequestIntercepterPlugin`'s `__llm_request_key__`).
    TriageWorkflowState.model_validate(
        {
            field: ctx.state.get(field)
            for field in TriageWorkflowState.model_fields
            if field in ctx.state
        }
    )

    # Render the canonical Markdown layout verified by `triage_routing_and_format_accuracy`.
    actions_md = "\n".join(f"- {item}" for item in result.actions_taken) or "- None"
    next_steps_md = "\n".join(f"- {item}" for item in result.next_steps) or "- None"
    ref_line = (
        f"- **Specialist Reference ID**: `{result.reference_ticket_id}`\n"
        if result.reference_ticket_id
        else ""
    )

    message = (
        f"### Ticket Triage Summary (`{result.ticket_id}`)\n\n"
        f"- **Category**: `{result.category}` (confidence: {result.classifier_confidence:.0%})\n"
        f"- **Severity / Priority**: `{result.severity}` / `{result.priority}`\n"
        f"- **Assigned Queue**: `{result.assigned_queue}` (SLA: {result.sla_minutes} min)\n"
        f"{ref_line}"
        f"- **Issue Summary**: {result.summary}\n\n"
        f"#### Actions Taken\n{actions_md}\n\n"
        f"#### Recommended Next Steps\n{next_steps_md}\n\n"
        f"#### Customer Response\n{result.customer_response}"
    )

    # `message` is streamed to chat UIs (`adk run`/`adk web`) and eval `final_response`;
    # `output` is returned as structured JSON for programmatic callers (`scripts/run_local.py`).
    return Event(
        message=message,
        output=result_dict,
    )


def build_triage_workflow(model: str | BaseLlm | None = None) -> Workflow:
    """Factory that compiles the root ADK 2.x ticket triaging `Workflow` graph.

    Accepting an optional `model` lets unit tests inject a single offline
    `ScriptedLlm` (`BaseLlm`) across the classifier, all three specialist
    sub-workflows, and the clarification agent in one call.
    """
    classifier = build_classifier_agent(model=model)
    billing_sub = build_billing_workflow(model=model)
    downtime_sub = build_downtime_workflow(model=model)
    payment_sub = build_payment_workflow(model=model)
    clarification_sub = build_clarification_agent(model=model)

    return Workflow(
        name="ticket_triage_workflow",
        description=(
            "Root ADK 2.x ticket triaging workflow that ingests support tickets, "
            "classifies them into billing, downtime, or payment, routes to nested "
            "specialist workflows, and emits a unified triage resolution."
        ),
        # `RetryConfig` on the root Workflow propagates automatic exponential-backoff
        # retries (with jitter) to child nodes on transient API or network failures.
        retry_config=RetryConfig(
            max_attempts=3,
            initial_delay=0.5,
            max_delay=8.0,
            backoff_factor=2.0,
            jitter=0.5,
        ),
        # NOTE: `state_schema=TriageWorkflowState` is omitted because ADK 2.16.0's eval
        # `_RequestIntercepterPlugin` writes `"__llm_request_key__"` without a `:` scope
        # prefix, which Pydantic v2 cannot declare as a model field and triggers
        # `StateSchemaError` during `adk eval`. State is validated explicitly in
        # `format_triage_response` instead.
        #
        # `edges` declares the execution graph as a sequence of hops:
        #   START -> ingest -> classifier -> router -> {conditional branch} -> formatter
        # Putting a dict inside the tuple defines an ADK RoutingMap matched against
        # `route_ticket`'s `Event(route=...)`; all branches automatically converge
        # onto the next element (`format_triage_response`).
        edges=[
            (
                START,
                ingest_ticket,
                classifier,
                route_ticket,
                {
                    "billing": billing_sub,
                    "downtime": downtime_sub,
                    "payment": payment_sub,
                    DEFAULT_ROUTE: clarification_sub,
                },
                format_triage_response,
            ),
        ],
    )


# Default compiled root workflow instance imported by `ticket_triage_agent/agent.py`.
triage_workflow = build_triage_workflow()
