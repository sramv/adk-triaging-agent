"""Pydantic v2 data contracts and ADK 2.x workflow state schema."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TicketCategory = Literal["billing", "downtime", "payment", "unknown"]
RoutedCategory = Literal["billing", "downtime", "payment", "needs_clarification"]
TicketSeverity = Literal["low", "medium", "high", "critical"]


class TicketEntities(BaseModel):
    """Structured identifiers extracted from a raw support ticket."""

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
    """Structured output produced by the root triage classifier LlmAgent."""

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
    """Normalized routing decision handed from the router node to downstream branches."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    ticket_text: str
    routed_category: RoutedCategory
    assigned_queue: str
    priority: str
    sla_minutes: int
    classification: TicketClassification


class SpecialistResolution(BaseModel):
    """Structured response emitted by each specialist workflow or clarification agent."""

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
    """Final structured output of the root ADK 2.x ticket triaging workflow."""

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
    """ADK 2.x Workflow `state_schema` validating `ctx.state` across all nodes."""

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
