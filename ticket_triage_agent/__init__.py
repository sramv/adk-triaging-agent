"""ADK 2.x discoverable package for the Ticket Triaging Agent.

How Google ADK discovers your agent:
When you run CLI commands such as `adk run ticket_triage_agent`,
`adk web .`, or `adk eval ticket_triage_agent ...`, ADK's `AgentLoader`
imports this package and looks for a submodule named `agent` (which must
expose `root_agent` and optionally an `App` instance named `app`).

Re-exporting `agent`, `app`, `root_agent`, and `build_triage_workflow` here
makes both the ADK CLI discovery convention and direct Python imports
(e.g. `from ticket_triage_agent import app`) work cleanly.
"""

# Import the `agent` submodule explicitly so `ticket_triage_agent.agent`
# is always available to ADK's AgentLoader.
from . import agent as agent
from .agent import app, build_triage_workflow, root_agent

__all__ = ["agent", "app", "build_triage_workflow", "root_agent"]
