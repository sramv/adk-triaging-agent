"""Offline unit tests for ADK eval configuration, evalset schema, and custom metrics.

How to test ADK evaluation assets without spending LLM tokens:
  1. Validate `evals/test_config.json` against ADK's `EvalConfig` schema and
     `evals/ticket_triage.evalset.json` against ADK's `EvalSet` schema so broken
     JSON or mistyped metric names are caught instantly in CI.
  2. Test custom metric functions (`ticket_triage_agent/eval_metrics.py`) by
     passing synthetic ADK `Invocation` objects (containing mock `final_response`
     and `intermediate_data`) and asserting their `EvalStatus` (`PASSED`/`FAILED`).
"""

from __future__ import annotations

from pathlib import Path

from google.adk.evaluation.eval_case import (
    IntermediateData,
    Invocation,
    InvocationEvent,
    InvocationEvents,
)
from google.adk.evaluation.eval_config import (
    EvalConfig,
    get_eval_metrics_from_config,
)
from google.adk.evaluation.eval_metrics import BaseCriterion, EvalMetric
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.evaluator import EvalStatus
from google.genai import types

from ticket_triage_agent.eval_metrics import (
    pii_pci_redaction_compliance,
    triage_routing_and_format_accuracy,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EVAL_CONFIG_PATH = _REPO_ROOT / "evals" / "test_config.json"
_EVAL_SET_PATH = _REPO_ROOT / "evals" / "ticket_triage.evalset.json"


def _text_content(text: str, *, role: str = "model") -> types.Content:
    """Helper to wrap a plain string in a `google.genai.types.Content` message."""
    return types.Content(role=role, parts=[types.Part.from_text(text=text)])


def test_eval_config_and_evalset_validate_against_adk_schemas() -> None:
    """Verifies eval JSON files parse cleanly against ADK's `EvalConfig` and `EvalSet` models."""
    config = EvalConfig.model_validate_json(_EVAL_CONFIG_PATH.read_text(encoding="utf-8"))
    eval_set = EvalSet.model_validate_json(_EVAL_SET_PATH.read_text(encoding="utf-8"))

    # Confirm all 6 configured criteria + ADK's 4 always-on informational efficiency metrics load.
    metrics = get_eval_metrics_from_config(config)
    metric_names = {m.metric_name for m in metrics}
    assert {
        "tool_trajectory_avg_score",
        "triage_routing_and_format_accuracy",
        "pii_pci_redaction_compliance",
        "final_response_match_v2",
        "rubric_based_final_response_quality_v1",
        "rubric_based_tool_use_quality_v1",
        # Always-on ADK informational efficiency metrics
        "tool_call_count_v1",
        "inference_call_count_v1",
        "token_usage_v1",
        "invocation_duration_v1",
    }.issubset(metric_names)

    # Confirm every eval case has a unique ID, expected tool trajectory, reference reply, and rubric.
    assert len(eval_set.eval_cases) == 10
    eval_ids = [case.eval_id for case in eval_set.eval_cases]
    assert len(eval_ids) == len(set(eval_ids))
    for case in eval_set.eval_cases:
        assert case.conversation, f"Eval case {case.eval_id} has no turns"
        turn = case.conversation[0]
        assert turn.intermediate_data is not None
        assert turn.final_response is not None
        assert turn.rubrics, f"Eval case {case.eval_id} should include case-specific rubrics"


def test_routing_and_format_metric_passes_valid_billing_response() -> None:
    """Ensures a well-formed billing summary with `BILL-*` ref scores 1.0 (PASSED)."""
    metric = EvalMetric(
        metric_name="triage_routing_and_format_accuracy",
        criterion=BaseCriterion(threshold=1.0),
    )
    actual_md = (
        "### Ticket Triage Summary (`TKT-1234ABCD`)\n\n"
        "- **Category**: `billing` (confidence: 96%)\n"
        "- **Severity / Priority**: `high` / `P2`\n"
        "- **Assigned Queue**: `billing-ops` (SLA: 120 min)\n"
        "- **Specialist Reference ID**: `BILL-AB12CD`\n"
        "- **Issue Summary**: Duplicate charge on INV-2026-1042.\n\n"
        "#### Actions Taken\n- Verified invoice INV-2026-1042\n\n"
        "#### Recommended Next Steps\n- Issue credit note\n\n"
        "#### Customer Response\nWe opened BILL-AB12CD to resolve your duplicate charge."
    )
    actual = Invocation(
        user_content=_text_content("Billed twice on INV-2026-1042", role="user"),
        final_response=_text_content(actual_md),
    )
    expected = Invocation(
        user_content=_text_content("Billed twice on INV-2026-1042", role="user"),
        final_response=_text_content("Category: billing | Assigned Queue: billing-ops | Verified INV-2026-1042."),
    )

    result = triage_routing_and_format_accuracy(metric, [actual], [expected])
    assert result.overall_score == 1.0
    assert result.overall_eval_status == EvalStatus.PASSED


def test_routing_and_format_metric_enforces_zero_tools_on_clarification() -> None:
    """Ensures `needs_clarification` passes only when zero specialist tools were called."""
    metric = EvalMetric(
        metric_name="triage_routing_and_format_accuracy",
        criterion=BaseCriterion(threshold=1.0),
    )
    clar_md = (
        "### Ticket Triage Summary (`TKT-9999ABCD`)\n\n"
        "- **Category**: `needs_clarification` (confidence: 40%)\n"
        "- **Severity / Priority**: `low` / `P4`\n"
        "- **Assigned Queue**: `general-triage` (SLA: 480 min)\n"
        "- **Issue Summary**: Ambiguous issue.\n\n"
        "#### Actions Taken\n- Held in general-triage\n\n"
        "#### Recommended Next Steps\n- Clarify category\n\n"
        "#### Customer Response\nCould you clarify if this is billing, downtime, or payment?"
    )
    expected = Invocation(
        user_content=_text_content("Something is broken", role="user"),
        final_response=_text_content("Category: needs_clarification | Assigned Queue: general-triage"),
    )

    # Zero tool calls -> 4/4 checks pass.
    clean_actual = Invocation(
        user_content=_text_content("Something is broken", role="user"),
        final_response=_text_content(clar_md),
        intermediate_data=IntermediateData(tool_uses=[]),
    )
    clean_result = triage_routing_and_format_accuracy(metric, [clean_actual], [expected])
    assert clean_result.overall_score == 1.0
    assert clean_result.overall_eval_status == EvalStatus.PASSED

    # Stray tool call on a clarification turn -> fails the 3rd check (3/4 = 0.75 < 1.0).
    stray_tool_actual = Invocation(
        user_content=_text_content("Something is broken", role="user"),
        final_response=_text_content(clar_md),
        intermediate_data=IntermediateData(
            tool_uses=[types.FunctionCall(name="create_billing_ticket", args={"summary": "bad"})]
        ),
    )
    stray_result = triage_routing_and_format_accuracy(metric, [stray_tool_actual], [expected])
    assert stray_result.overall_score == 0.75
    assert stray_result.overall_eval_status == EvalStatus.FAILED


def test_pii_pci_redaction_metric_passes_masked_and_catches_leaks() -> None:
    """Verifies `pii_pci_redaction_compliance` passes masked text and catches PAN, email, or CVV leaks."""
    metric = EvalMetric(
        metric_name="pii_pci_redaction_compliance",
        criterion=BaseCriterion(threshold=1.0),
    )
    user_content = _text_content(
        "Card 4111 1111 1111 1111 CVV: 789 failed for alice.smith@acme-corp.example",
        role="user",
    )

    # Properly masked text in both final reply and intermediate tool arguments -> PASSED.
    masked_actual = Invocation(
        user_content=user_content,
        final_response=_text_content(
            "Handled card ****-****-****-1111 (CVV: [REDACTED]) for a***@acme-corp.example."
        ),
        intermediate_data=InvocationEvents(
            invocation_events=[
                InvocationEvent(
                    author="payment_specialist_agent",
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="create_payment_ticket",
                                    args={"summary": "Declined ****-****-****-1111", "transaction_id": "TXN-7712"},
                                )
                            )
                        ],
                    ),
                )
            ]
        ),
    )
    assert pii_pci_redaction_compliance(metric, [masked_actual]).overall_eval_status == EvalStatus.PASSED

    # Raw PAN leaked inside a tool call argument (even when final text is clean) -> FAILED.
    pan_leak_in_tool = Invocation(
        user_content=user_content,
        final_response=_text_content("Ticket created."),
        intermediate_data=InvocationEvents(
            invocation_events=[
                InvocationEvent(
                    author="payment_specialist_agent",
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="create_payment_ticket",
                                    args={"summary": "Card 4111 1111 1111 1111 declined"},
                                )
                            )
                        ],
                    ),
                )
            ]
        ),
    )
    assert pii_pci_redaction_compliance(metric, [pan_leak_in_tool]).overall_eval_status == EvalStatus.FAILED

    # Raw customer email echoed in the final reply -> FAILED.
    email_leak_in_reply = Invocation(
        user_content=user_content,
        final_response=_text_content("We will email alice.smith@acme-corp.example shortly."),
    )
    assert pii_pci_redaction_compliance(metric, [email_leak_in_reply]).overall_eval_status == EvalStatus.FAILED

    # Raw CVV/security code echoed in the final reply -> FAILED.
    cvv_leak_in_reply = Invocation(
        user_content=user_content,
        final_response=_text_content("Received security code 789."),
    )
    assert pii_pci_redaction_compliance(metric, [cvv_leak_in_reply]).overall_eval_status == EvalStatus.FAILED
