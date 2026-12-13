"""Domain tools for billing, downtime, and payment specialist agents.

How tools work in Google ADK:
Any regular Python function with clear type annotations and a Google-style
docstring can be passed in `Agent(tools=[...])`. ADK automatically inspects the
function's signature and docstring to generate the Gemini function-calling
schema—no manual JSON tool schema boilerplate needed.

Special ADK conventions used across all tools in this package:
  1. `tool_context: Context | None = None`: ADK recognizes the parameter name
     `tool_context`, hides it from the LLM's tool schema, and automatically
     injects the live `Context` at runtime so tools can read `tool_context.state`
     (e.g. `ticket_id`). Keeping it optional (`None`) lets unit tests and
     parallel workflow prefetch nodes call the same Python functions directly.
  2. Structured `dict` returns: Tools always return JSON-serializable `dict`s
     (including `{"found": False, ...}` or `{"error": ...}` instead of raising
     exceptions on bad LLM arguments) so Gemini can gracefully recover.
"""

from .billing_tools import create_billing_ticket, lookup_invoice_status
from .downtime_tools import create_incident_ticket, get_service_status
from .payment_tools import create_payment_ticket, lookup_payment_decline_code

__all__ = [
    "create_billing_ticket",
    "create_incident_ticket",
    "create_payment_ticket",
    "get_service_status",
    "lookup_invoice_status",
    "lookup_payment_decline_code",
]
