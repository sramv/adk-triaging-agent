"""ADK 2.x entry point exposing `root_agent` and `app`.

Compatible with:
  - `adk run ticket_triage_agent`
  - `adk web --host 127.0.0.1 .`
  - `adk api_server --host 127.0.0.1 .`
  - Programmatic execution via `Runner(app=app, ...)`

TODO(security): Before exposing `adk api_server` beyond localhost in production,
place it behind an authenticated API gateway (OAuth 2.0 / OIDC + RBAC) with
per-client rate limiting, strict CORS allow-lists, and TLS 1.2+.
"""

from __future__ import annotations

from google.adk.apps import App, ResumabilityConfig

from .workflows.triage_workflow import build_triage_workflow, triage_workflow

root_agent = triage_workflow

app = App(
    name="ticket_triage_agent",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
)

__all__ = ["app", "build_triage_workflow", "root_agent"]
