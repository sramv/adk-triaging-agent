"""End-to-end ADK 2.x Workflow, Graph, AgentLoader, and Runner tests.

Key ADK testing pattern demonstrated here:
Instead of hitting live Gemini APIs during `pytest`, we subclass ADK's `BaseLlm`
(`ScriptedLlm`) to replay scripted `LlmResponse`s (structured JSON and tool
calls) and record every `LlmRequest` sent by the workflow. Passing `model=stub`
into `build_triage_workflow(model=stub)` exercises the **real** ADK 2.x runtime
end-to-end—graph compilation, `@node` execution, `output_schema` deserialization,
conditional `Event(route=...)` dispatch, nested sub-workflow parallel fan-out +
`JoinNode` fan-in, real Python tool calls, `session.state`, and prompt redaction—
all deterministically offline in under 1 second.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncGenerator

import google.adk
import pytest
from google.adk import Runner, Workflow
from google.adk.apps import App
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.models._capabilities import LlmCapabilities
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import START
from google.genai import types
from pydantic import PrivateAttr

from ticket_triage_agent import app as default_app, build_triage_workflow, root_agent


class ScriptedLlm(BaseLlm):
    """Deterministic ADK `BaseLlm` stub that returns queued `LlmResponse`s in FIFO order.

    Every incoming `LlmRequest` is also captured in `self._requests` so tests can
    assert on what prompts actually reached the LLM (for example, verifying that
    `JoinNode` telemetry was injected and raw card PANs were never sent).
    """

    model: str = "scripted-test-model"
    # `PrivateAttr` keeps mutable test state out of Pydantic's serialized model fields.
    _responses: list[LlmResponse] = PrivateAttr(default_factory=list)
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    def __init__(self, responses: list[LlmResponse]) -> None:
        super().__init__(model="scripted-test-model")
        self._responses = list(responses)
        self._requests = []

    @property
    def capabilities(self) -> LlmCapabilities:
        """Declares support for using `output_schema` and `tools` together on one Agent."""
        return LlmCapabilities(output_schema_and_tools=True)

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        """Yields the next queued `LlmResponse` whenever an ADK `Agent` queries the model."""
        self._requests.append(llm_request)
        if not self._responses:
            raise AssertionError("ScriptedLlm ran out of queued responses.")
        yield self._responses.pop(0)


def _json_response(payload: dict[str, Any]) -> LlmResponse:
    """Helper creating a mock structured JSON `LlmResponse` matching an `output_schema`."""
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=json.dumps(payload))],
        )
    )


def _tool_call_response(name: str, args: dict[str, Any], call_id: str) -> LlmResponse:
    """Helper creating a mock `FunctionCall` `LlmResponse` that triggers a real ADK tool."""
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id=call_id,
                        name=name,
                        args=args,
                    )
                )
            ],
        )
    )


async def _run_workflow(
    stub_llm: ScriptedLlm,
    ticket_text: str,
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Builds the workflow with `stub_llm`, runs one ticket through ADK `Runner`, and returns results.

    Returns:
        `(events, final_output, session_state)` so tests can inspect streamed
        Markdown events, the final `TriageResult` dict, and persisted `ctx.state`.
    """
    workflow = build_triage_workflow(model=stub_llm)
    test_app = App(name="ticket_triage_agent_test", root_agent=workflow)
    session_service = InMemorySessionService()
    runner = Runner(
        app=test_app,
        session_service=session_service,
        auto_create_session=True,
    )

    events = []
    final_output: dict[str, Any] = {}
    async for event in runner.run_async(
        user_id="test_user",
        session_id="test_session",
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text=ticket_text)],
        ),
    ):
        events.append(event)
        if isinstance(event.output, dict):
            final_output = event.output

    # Read back the final session from `InMemorySessionService` to inspect `ctx.state`.
    session = await session_service.get_session(
        app_name="ticket_triage_agent_test",
        user_id="test_user",
        session_id="test_session",
    )
    assert session is not None
    return events, final_output, dict(session.state)


def test_adk_is_2x_and_graph_compiles_cleanly() -> None:
    """Verifies ADK 2.x is installed and the root + nested sub-workflow graphs compile with JoinNodes."""
    major_version = int(google.adk.__version__.split(".")[0])
    assert major_version == 2, f"Expected ADK 2.x, got {google.adk.__version__}"
    assert isinstance(root_agent, Workflow)
    assert root_agent.graph is not None

    nodes_by_name = {n.name: n for n in root_agent.graph.nodes}
    assert {
        START.name,
        "ingest_ticket",
        "ticket_classifier_agent",
        "route_ticket",
        "billing_triage_workflow",
        "downtime_triage_workflow",
        "payment_triage_workflow",
        "clarification_agent",
        "format_triage_response",
    }.issubset(nodes_by_name.keys())

    # Verify nested specialist sub-workflows compile with their JoinNodes
    for sub_name, join_name in (
        ("billing_triage_workflow", "join_billing_context"),
        ("downtime_triage_workflow", "join_downtime_context"),
        ("payment_triage_workflow", "join_payment_context"),
    ):
        sub_wf = nodes_by_name[sub_name]
        assert isinstance(sub_wf, Workflow)
        assert sub_wf.graph is not None
        assert join_name in {n.name for n in sub_wf.graph.nodes}


def test_agent_loader_discovers_ticket_triage_app() -> None:
    """Verifies `adk run` / `adk web` / `adk eval` (`AgentLoader`) can discover our package `App`."""
    repo_root = Path(__file__).resolve().parent.parent
    loader = AgentLoader(agents_dir=str(repo_root))
    loaded = loader.load_agent("ticket_triage_agent")
    assert isinstance(loaded, App)
    assert loaded.name == default_app.name
    assert isinstance(loaded.root_agent, Workflow)


@pytest.mark.asyncio
async def test_billing_route_end_to_end_with_tool_calls() -> None:
    """Tests the full billing route: ingest -> classify -> route -> billing sub-workflow + tool -> format."""
    stub = ScriptedLlm(
        [
            # 1. Classifier response
            _json_response(
                {
                    "category": "billing",
                    "severity": "high",
                    "confidence": 0.96,
                    "summary": "Duplicate charge reported on invoice INV-2026-1042.",
                    "reasoning": "Ticket explicitly references an invoice discrepancy and credit memo.",
                    "extracted_entities": {"invoice_id": "INV-2026-1042"},
                }
            ),
            # 2. Billing specialist calls real ADK tool create_billing_ticket
            _tool_call_response(
                "create_billing_ticket",
                {
                    "summary": "Duplicate charge on INV-2026-1042",
                    "priority": "P2",
                    "invoice_id": "INV-2026-1042",
                },
                call_id="fc_bill_1",
            ),
            # 3. Billing specialist returns SpecialistResolution JSON
            _json_response(
                {
                    "category": "billing",
                    "reference_ticket_id": "BILL-TEST01",
                    "actions_taken": [
                        "Prefetched invoice INV-2026-1042 (duplicate_charge_flag=True)",
                        "Created billing-ops ticket BILL-TEST01",
                    ],
                    "next_steps": ["Finance team to issue $499.00 credit note"],
                    "customer_response": "We verified the duplicate charge on INV-2026-1042 and opened ticket BILL-TEST01.",
                }
            ),
        ]
    )

    events, output, state = await _run_workflow(
        stub,
        "We were double-billed on invoice INV-2026-1042 for $499. Please issue a credit note.",
    )

    assert state["routed_category"] == "billing"
    assert state["assigned_queue"] == "billing-ops"
    assert state["priority"] == "P2"
    assert output["category"] == "billing"
    assert output["reference_ticket_id"] == "BILL-TEST01"
    assert output["assigned_queue"] == "billing-ops"
    # Verify final formatted markdown event was emitted for user display
    final_texts = [
        "".join(p.text for p in e.content.parts if p.text)
        for e in events
        if e.content and e.content.parts
    ]
    assert any("Ticket Triage Summary" in t and "`billing`" in t for t in final_texts)


@pytest.mark.asyncio
async def test_downtime_route_end_to_end_with_parallel_enrichment() -> None:
    """Tests the downtime route and confirms parallel `JoinNode` telemetry reaches the SRE specialist."""
    stub = ScriptedLlm(
        [
            # 1. Classifier response
            _json_response(
                {
                    "category": "downtime",
                    "severity": "critical",
                    "confidence": 0.98,
                    "summary": "checkout-api returning HTTP 503 errors across us-central1.",
                    "reasoning": "Active production outage with 5xx responses.",
                    "extracted_entities": {"service_name": "checkout-api"},
                }
            ),
            # 2. Downtime specialist invokes create_incident_ticket tool
            _tool_call_response(
                "create_incident_ticket",
                {
                    "summary": "HTTP 503 outage on checkout-api",
                    "severity": "critical",
                    "service_name": "checkout-api",
                },
                call_id="fc_inc_1",
            ),
            # 3. Downtime specialist emits structured SpecialistResolution
            _json_response(
                {
                    "category": "downtime",
                    "reference_ticket_id": "INC-TEST99",
                    "actions_taken": [
                        "Correlated with active incident INC-2026-884 on checkout-api",
                        "Paged on-call SRE via incident INC-TEST99",
                    ],
                    "next_steps": ["Join incident bridge and publish status page update"],
                    "customer_response": "Our SRE team is actively investigating the checkout-api outage under INC-TEST99.",
                }
            ),
        ]
    )

    _, output, state = await _run_workflow(
        stub,
        "URGENT: checkout-api is returning 503 errors for all customers!",
    )

    assert state["routed_category"] == "downtime"
    assert state["assigned_queue"] == "sre-incident-response"
    assert state["priority"] == "P1"
    assert state["sla_minutes"] == 15
    assert output["category"] == "downtime"
    assert output["reference_ticket_id"] == "INC-TEST99"
    # Confirm specialist received parallel enriched telemetry from JoinNode
    specialist_prompt = str(stub._requests[1].contents)
    assert "INC-2026-884" in specialist_prompt
    assert "open_incident_bridge" in specialist_prompt


@pytest.mark.asyncio
async def test_payment_route_end_to_end_masks_pan_and_routes() -> None:
    """Tests the payment route and proves raw card PANs are masked before ANY LLM request."""
    stub = ScriptedLlm(
        [
            # 1. Classifier response
            _json_response(
                {
                    "category": "payment",
                    "severity": "high",
                    "confidence": 0.94,
                    "summary": "Customer card declined with do_not_honor on TXN-9981.",
                    "reasoning": "Transaction decline at payment gateway.",
                    "extracted_entities": {
                        "transaction_id": "TXN-9981",
                        "decline_code": "do_not_honor",
                    },
                }
            ),
            # 2. Payment specialist calls create_payment_ticket
            _tool_call_response(
                "create_payment_ticket",
                {
                    "summary": "Declined transaction TXN-9981 (do_not_honor)",
                    "priority": "P2",
                    "transaction_id": "TXN-9981",
                },
                call_id="fc_pay_1",
            ),
            # 3. Payment specialist returns SpecialistResolution
            _json_response(
                {
                    "category": "payment",
                    "reference_ticket_id": "PAY-TEST42",
                    "actions_taken": [
                        "Verified PCI redaction on incoming ticket",
                        "Looked up gateway code do_not_honor (non-retryable issuer decline)",
                        "Created payments-ops ticket PAY-TEST42",
                    ],
                    "next_steps": ["Customer to contact issuing bank to authorize charge"],
                    "customer_response": "Your card issuer returned 'do_not_honor' for TXN-9981. Reference: PAY-TEST42.",
                }
            ),
        ]
    )

    _, output, state = await _run_workflow(
        stub,
        "Card 4111 1111 1111 1111 failed on TXN-9981 with error do_not_honor.",
    )

    assert state["pii_redacted"] is True
    assert "4111 1111 1111 1111" not in state["ticket_text"]
    assert "****-****-****-1111" in state["ticket_text"]
    assert state["routed_category"] == "payment"
    assert state["assigned_queue"] == "payments-ops"
    assert output["category"] == "payment"
    assert output["reference_ticket_id"] == "PAY-TEST42"
    # Verify raw PAN never reached any LLM prompt
    for req in stub._requests:
        assert "4111 1111 1111 1111" not in str(req.contents)


@pytest.mark.asyncio
async def test_default_route_triggered_on_low_confidence_ticket() -> None:
    """Tests that low classifier confidence (< 0.60) overrides category and hits `DEFAULT_ROUTE`."""
    stub = ScriptedLlm(
        [
            # 1. Classifier returns low-confidence classification (below 0.60 gate)
            _json_response(
                {
                    "category": "billing",
                    "severity": "low",
                    "confidence": 0.35,
                    "summary": "Unclear account issue without specifics.",
                    "reasoning": "Insufficient detail to confidently assign a specialist queue.",
                    "extracted_entities": {},
                }
            ),
            # 2. Clarification agent on DEFAULT_ROUTE
            _json_response(
                {
                    "category": "needs_clarification",
                    "reference_ticket_id": None,
                    "actions_taken": ["Held ticket in general-triage pending customer clarification"],
                    "next_steps": [
                        "Confirm whether this relates to an invoice, a service outage, or a declined payment."
                    ],
                    "customer_response": "Could you clarify if this is a billing invoice, service downtime, or payment decline issue?",
                }
            ),
        ]
    )

    _, output, state = await _run_workflow(
        stub,
        "Hey, something is weird with my account today. Can you check?",
    )

    assert state["routed_category"] == "needs_clarification"
    assert state["assigned_queue"] == "general-triage"
    assert output["category"] == "needs_clarification"
    assert output["reference_ticket_id"] is None
