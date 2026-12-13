"""LLM agent definitions for ticket classification and specialist handling.

In ADK 2.x, an `Agent` (LLM agent) is the reasoning unit that calls a Gemini
model, optionally invokes Python `tools`, and returns either natural language
or structured JSON (`output_schema`).

This subpackage separates each LLM role into its own module:
  - `classifier_agent`: First-stage classifier (no tools; emits `TicketClassification`).
  - `billing_agent`, `downtime_agent`, `payment_agent`: Domain specialists that
    combine tool calling with structured `SpecialistResolution` output.
  - `clarification_agent`: Tool-free fallback for ambiguous/low-confidence tickets.

Each module exports both a factory function (`build_*_agent(model=...)`)—so
tests can inject an offline `BaseLlm` stub—and a ready-to-use default instance.
"""

from .billing_agent import billing_specialist_agent, build_billing_specialist_agent
from .clarification_agent import build_clarification_agent, clarification_agent
from .classifier_agent import build_classifier_agent, ticket_classifier_agent
from .downtime_agent import build_downtime_specialist_agent, downtime_specialist_agent
from .payment_agent import build_payment_specialist_agent, payment_specialist_agent

__all__ = [
    "billing_specialist_agent",
    "build_billing_specialist_agent",
    "build_clarification_agent",
    "build_classifier_agent",
    "build_downtime_specialist_agent",
    "build_payment_specialist_agent",
    "clarification_agent",
    "downtime_specialist_agent",
    "payment_specialist_agent",
    "ticket_classifier_agent",
]
