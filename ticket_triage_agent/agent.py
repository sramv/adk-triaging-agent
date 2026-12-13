"""ADK 2.x entry point exposing `root_agent` and `app`.

In Google ADK, every runnable agent package has an `agent.py` module that
exposes two standard symbols:
  1. `root_agent`: The top-level agent or `Workflow` that handles user turns.
     Here, `root_agent` is our graph-based `triage_workflow`.
  2. `app`: An ADK `App` wrapper around `root_agent` that attaches app-level
     runtime settings such as its canonical `name` and resumability support.

Compatible with:
  - `adk run ticket_triage_agent`            (interactive CLI chat)
  - `adk web --host 127.0.0.1 .`             (local Developer Web UI)
  - `adk api_server --host 127.0.0.1 .`      (local FastAPI server)
  - `adk eval ticket_triage_agent ...`       (automated ADK evaluations)
  - Programmatic execution via `Runner(app=app, ...)`

TODO(security): Before exposing `adk api_server` beyond localhost in production,
place it behind an authenticated API gateway (OAuth 2.0 / OIDC + RBAC) with
per-client rate limiting, strict CORS allow-lists, and TLS 1.2+.
"""

from __future__ import annotations

from google.adk.apps import App, ResumabilityConfig

from .workflows.triage_workflow import build_triage_workflow, triage_workflow

# ADK looks for `root_agent` as the primary entry node to execute incoming messages.
# Unlike a single LLM agent, ours is an ADK 2.x `Workflow` graph that coordinates
# sanitization, classification, conditional routing, specialist sub-workflows, and formatting.
root_agent = triage_workflow

# Wrapping `root_agent` in an `App` lets ADK associate sessions, eval histories,
# and plugins with a stable application name (`"ticket_triage_agent"`).
# Setting `is_resumable=True` enables checkpointing so long-running or paused
# workflow executions can resume cleanly instead of restarting from scratch.
app = App(
    name="ticket_triage_agent",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
)

__all__ = ["app", "build_triage_workflow", "root_agent"]
