"""ADK 2.x graph workflows for ticket triaging and specialist resolution.

What is an ADK 2.x `Workflow`?
Unlike a single free-running LLM agent that decides every next step on its own,
an ADK `Workflow` lets you combine deterministic Python `@node` functions,
structured `Agent`s, conditional routing (`Event(route=...)`), parallel fan-out,
and `JoinNode` fan-in into a compiled execution graph (`edges=[...]`).

Workflow hierarchy in this package:
  - `triage_workflow` (root): `START -> ingest -> classify -> route -> [branch] -> format`
  - Nested specialist sub-workflows plugged into the root's routing branches:
      * `billing_workflow`
      * `downtime_workflow`
      * `payment_workflow`
"""

from .billing_workflow import billing_workflow, build_billing_workflow
from .downtime_workflow import build_downtime_workflow, downtime_workflow
from .payment_workflow import build_payment_workflow, payment_workflow
from .triage_workflow import build_triage_workflow, triage_workflow

__all__ = [
    "billing_workflow",
    "build_billing_workflow",
    "build_downtime_workflow",
    "build_payment_workflow",
    "build_triage_workflow",
    "downtime_workflow",
    "payment_workflow",
    "triage_workflow",
]
