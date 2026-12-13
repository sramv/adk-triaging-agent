"""Pydantic v2 data contracts and ADK 2.x workflow state schema.

Why schemas matter in Google ADK:
ADK uses Pydantic models in three key places to keep multi-agent workflows
predictable and type-safe instead of passing fragile free-form text between steps:
  1. `Agent(output_schema=...)`: Tells Gemini to return strictly structured JSON
     matching the schema (e.g., `TicketClassification`, `SpecialistResolution`),
     which ADK automatically validates before passing to the next node.
  2. `@node` input typing: When a workflow node declares a typed parameter such as
     `def route_ticket(node_input: TicketClassification, ctx: Context)`, ADK
     automatically deserializes the upstream node's JSON/dict output into that
     Pydantic object for you.
  3. Session state validation (`TriageWorkflowState`): Documents and validates
     the keys stored in `ctx.state` across the lifetime of a triage run.

Data flow across these models:
  raw user text
    -> TicketClassification (with nested TicketEntities)  [classifier_agent]
    -> RoutingPayload                                     [route_ticket]
    -> SpecialistResolution                               [specialist sub-workflow / clarification]
    -> TriageResult                                       [format_triage_response]
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# Categories the LLM classifier is allowed to emit (`"unknown"` triggers clarification).
TicketCategory = Literal["billing", "downtime", "payment", "unknown"]
# Final routing buckets after deterministic confidence gating (`"unknown"` or low confidence
# becomes `"needs_clarification"`).
RoutedCategory = Literal["billing", "downtime", "payment", "needs_clarification"]
# Standardized impact levels used to derive queue priority (P1-P4) and SLA targets.
TicketSeverity = Literal["low", "medium", "high", "critical"]


class TicketEntities(BaseModel):
    """Structured identifiers extracted from a raw support ticket by the classifier.

    Downstream specialist sub-workflows read these fields to prefetch context in
    parallel (for example, looking up an invoice or checking service health)
    before the specialist LLM even starts reasoning.
    """

    # `extra="forbid"` rejects unexpected keys so LLM hallucinations fail fast.
    model_config = ConfigDict(extra="forbid")

    invoice_id: str | None = Field(
        default=None,
        description="Invoice identifier if mentioned (e.g., INV-2026-1042).",
    )
    transaction_id: str | None = Field(
        default=None,
        description="Payment or transaction reference if mentioned (e.g., TXN-9981).",
    )
    decline_code: str | None = Field(
        default=None,
        description="Payment gateway decline/error code if mentioned (e.g., insufficient_funds).",
    )
    service_name: str | None = Field(
        default=None,
        description="Affected service, API, or region if mentioned (e.g., checkout-api).",
    )
    account_id: str | None = Field(
        default=None,
        description="Customer account identifier if mentioned (e.g., ACCT-402).",
    )


class TicketClassification(BaseModel):
    """Structured output contract for `ticket_classifier_agent`.

    Passed as `output_schema=TicketClassification` on the classifier ADK `Agent`.
    Each `Field(description=...)` is sent inside the JSON schema to Gemini, helping
    guide the model on what values to populate.
    """

    model_config = ConfigDict(extra="forbid")

    category: TicketCategory = Field(
        description=(
            "Primary ticket classification: 'billing' (invoices, subscription plans, "
            "overcharges, tax/VAT, billing cycles, credit memos), 'downtime' (outages, "
            "5xx errors, service unavailability, latency degradation, incident alerts), "
            "'payment' (declined cards, failed charges, chargebacks, refund payouts, "
            "payment method updates), or 'unknown' if ambiguous/unrelated."
        )
    )
    severity: TicketSeverity = Field(
        description="Estimated operational or customer impact severity."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Classifier confidence score between 0.0 and 1.0.",
    )
    summary: str = Field(
        min_length=1,
        max_length=500,
        description="One-sentence summary of the customer's issue.",
    )
    reasoning: str = Field(
        min_length=1,
        max_length=1000,
        description="Brief justification explaining why this category was chosen.",
    )
    extracted_entities: TicketEntities = Field(
        default_factory=TicketEntities,
        description="Any domain-relevant identifiers extracted from the ticket text.",
    )


class RoutingPayload(BaseModel):
    """Normalized routing decision handed from `route_ticket` to downstream branches.

    Serialized into `Event(route=..., output=payload.model_dump())` by the router
    node and automatically re-hydrated into `RoutingPayload` by the parallel
    enrichment nodes inside each specialist sub-workflow.
    """

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    ticket_text: str
    routed_category: RoutedCategory
    assigned_queue: str
    priority: str
    sla_minutes: int
    classification: TicketClassification


class SpecialistResolution(BaseModel):
    """Common structured output contract for all specialist branches and clarification.

    Having every branch (billing, downtime, payment, and clarification) emit the
    exact same `SpecialistResolution` schema lets a single downstream node
    (`format_triage_response`) handle all four paths uniformly.
    """

    model_config = ConfigDict(extra="forbid")

    category: RoutedCategory = Field(
        description="Final confirmed category handled by this specialist."
    )
    reference_ticket_id: str | None = Field(
        default=None,
        description="External/internal queue ticket or incident ID created by specialist tools.",
    )
    actions_taken: list[str] = Field(
        default_factory=list,
        description="Concrete diagnostic or ticketing steps executed by the specialist.",
    )
    next_steps: list[str] = Field(
        default_factory=list,
        description="Recommended next actions for the support engineer or customer.",
    )
    customer_response: str = Field(
        min_length=1,
        description="Clear, polite response ready to send to the ticket requester.",
    )


class TriageResult(BaseModel):
    """Final unified output of the root ADK 2.x ticket triaging workflow.

    Combines deterministic routing/SLA metadata, LLM classification details, and
    the specialist's actions + customer reply into one machine-readable payload
    (returned in `Event.output` and stored in `ctx.state["triage_result"]`).
    """

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    category: RoutedCategory
    classifier_confidence: float
    severity: TicketSeverity
    assigned_queue: str
    priority: str
    sla_minutes: int
    summary: str
    reasoning: str
    reference_ticket_id: str | None = None
    actions_taken: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    customer_response: str


class TriageWorkflowState(BaseModel):
    """Canonical schema of all application keys stored in ADK's `ctx.state`.

    In ADK, `ctx.state` is a session-scoped key-value store shared across all
    nodes and sub-workflows in a turn (including `Agent(output_key=...)` writes).
    Each field here mirrors a key written during the triage pipeline:
      - `ingest_ticket`: writes `ticket_id`, `ticket_text`, `pii_redacted`
      - `ticket_classifier_agent`: writes `triage_classification` via `output_key`
      - `route_ticket`: writes `routed_category`, `assigned_queue`, `priority`, `sla_minutes`
      - specialist / clarification agent: writes `specialist_resolution` via `output_key`
      - `format_triage_response`: writes `triage_result` and validates all fields against this model
    """

    ticket_id: str | None = None
    ticket_text: str | None = None
    pii_redacted: bool = False
    triage_classification: dict[str, Any] | None = None
    routed_category: str | None = None
    assigned_queue: str | None = None
    priority: str | None = None
    sla_minutes: int | None = None
    specialist_resolution: dict[str, Any] | None = None
    triage_result: dict[str, Any] | None = None
