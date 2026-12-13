"""Programmatic ADK 2.x Runner CLI for triaging a support ticket locally.

How to run an ADK agent from your own Python code (instead of `adk run`/`adk web`):
  1. Load credentials and model config from `ticket_triage_agent/.env`.
  2. Create a session store—here `InMemorySessionService` for local single-run
     execution (in production, swap for a database-backed SessionService).
  3. Instantiate `Runner(app=app, session_service=..., auto_create_session=True)`
     using the `App` exported by `ticket_triage_agent/agent.py`.
  4. Wrap the user's string in a `google.genai.types.Content` message.
  5. Iterate over `runner.run_async(...)`, which yields ADK `Event` objects for
     every node step, tool call, model reply, and final structured `event.output`.

Usage:
  .venv/bin/python scripts/run_local.py "Invoice INV-2026-1042 shows a duplicate charge of $499."
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Ensure workspace root is importable when this file is executed directly (`python scripts/run_local.py`).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ticket_triage_agent import app  # noqa: E402


async def run_ticket(ticket_text: str) -> None:
    """Executes the ADK 2.x `ticket_triage_agent` App for a single support ticket."""
    # Load Gemini API key or Vertex AI project/location settings before model calls run.
    load_dotenv(_PROJECT_ROOT / "ticket_triage_agent" / ".env")

    # `InMemorySessionService` holds `ctx.state` and conversation history in RAM for this run.
    session_service = InMemorySessionService()

    # `Runner` is ADK's execution engine: it drives the compiled Workflow graph,
    # manages session state updates, invokes tools, and streams `Event`s back to us.
    runner = Runner(
        app=app,
        session_service=session_service,
        auto_create_session=True,
    )

    # ADK expects user turns as `google.genai.types.Content` objects.
    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=ticket_text)],
    )

    final_message = ""
    final_output = None

    # Stream every `Event` emitted across ingestion, classification, routing,
    # specialist tools, and `format_triage_response`.
    async for event in runner.run_async(
        user_id="local_cli_user",
        session_id="local_cli_session",
        new_message=user_message,
    ):
        # Capture visible text parts (skipping Gemini internal reasoning `p.thought` parts).
        if event.content and event.content.parts:
            text = "".join(
                p.text for p in event.content.parts if p.text and not p.thought
            )
            if text.strip():
                final_message = text
        # `format_triage_response` sets `event.output` to the structured `TriageResult` dict.
        if event.output is not None:
            final_output = event.output

    if final_message:
        print(final_message)
    if final_output is not None:
        print("\n--- Structured Workflow Output ---")
        print(json.dumps(final_output, indent=2))


def main() -> None:
    """CLI entrypoint parsing the ticket text argument and launching the async runner."""
    parser = argparse.ArgumentParser(
        description="Run the ADK 2.x Ticket Triaging Agent on a ticket string."
    )
    parser.add_argument(
        "ticket",
        help="Support ticket text to classify and route (billing, downtime, or payment).",
    )
    args = parser.parse_args()
    asyncio.run(run_ticket(args.ticket))


if __name__ == "__main__":
    main()
