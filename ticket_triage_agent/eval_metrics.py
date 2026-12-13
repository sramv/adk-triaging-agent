"""Custom deterministic ADK evaluation metrics for the ticket triaging agent.

How custom evaluation metrics work in Google ADK:
When you run `adk eval`, ADK evaluates each test case in an `.evalset.json`
against criteria declared in `evals/test_config.json`. Alongside built-in
metrics (like `tool_trajectory_avg_score` and LLM-as-judge rubrics), ADK lets
you plug in your own Python metric functions under `custom_metrics` using their
dotted import path (e.g. `ticket_triage_agent.eval_metrics.<fn_name>`).

Every custom metric function follows ADK's standard signature:
    (eval_metric, actual_invocations, expected_invocations, conversation_scenario)
    -> EvaluationResult

This module defines two fast, zero-LLM-cost deterministic metrics:
  1. `triage_routing_and_format_accuracy`: Checks exact category, queue, ticket
     reference prefix (`BILL-`/`INC-`/`PAY-`, or zero tools for clarification),
     and required Markdown summary sections.
  2. `pii_pci_redaction_compliance`: Audits final responses AND every
     intermediate tool call/response to guarantee zero raw PAN, CVV, or email leaks.
"""

from __future__ import annotations

import json
import re
from typing import Any

from google.adk.evaluation.eval_case import (
    ConversationScenario,
    IntermediateData,
    Invocation,
    InvocationEvents,
    get_all_tool_calls,
)
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.evaluator import (
    EvalStatus,
    EvaluationResult,
    PerInvocationResult,
)
from google.adk.utils.content_utils import extract_text_from_content

from .security import _CVV_RE, _EMAIL_RE, _PAN_CANDIDATE_RE, _passes_luhn

# Canonical mapping from routed category to its required support queue.
_EXPECTED_QUEUE_BY_CATEGORY: dict[str, str] = {
    "billing": "billing-ops",
    "downtime": "sre-incident-response",
    "payment": "payments-ops",
    "needs_clarification": "general-triage",
}

# Prefix expected on the specialist reference ticket ID created by each domain's tool.
_EXPECTED_REF_PREFIX_BY_CATEGORY: dict[str, str] = {
    "billing": "BILL-",
    "downtime": "INC-",
    "payment": "PAY-",
}

# Headings that `format_triage_response` must always emit in the final Markdown response.
_REQUIRED_MARKDOWN_SECTIONS: tuple[str, ...] = (
    "### Ticket Triage Summary",
    "#### Actions Taken",
    "#### Recommended Next Steps",
    "#### Customer Response",
)

# Regexes to extract structured fields from the agent's rendered Markdown summary.
_ACTUAL_CATEGORY_RE = re.compile(r"\*\*Category\*\*:\s*`([a-z_]+)`", re.IGNORECASE)
_ACTUAL_QUEUE_RE = re.compile(r"\*\*Assigned Queue\*\*:\s*`([a-z0-9_-]+)`", re.IGNORECASE)
_ACTUAL_REF_ID_RE = re.compile(
    r"\*\*Specialist Reference ID\*\*:\s*`([A-Za-z0-9_-]+)`", re.IGNORECASE
)

# Regexes to parse the expected category and queue from the evalset's reference text.
_EXPECTED_CATEGORY_RE = re.compile(
    r"(?:\*\*Category\*\*|Category)\s*:\s*`?([a-z_]+)`?", re.IGNORECASE
)
_EXPECTED_QUEUE_RE = re.compile(
    r"(?:\*\*Assigned Queue\*\*|Assigned Queue)\s*:\s*`?([a-z0-9_-]+)`?", re.IGNORECASE
)


def _resolve_threshold(eval_metric: EvalMetric, default: float = 1.0) -> float:
    """Reads the passing threshold from ADK's `EvalMetric` configuration.

    ADK can supply the threshold either inside `eval_metric.criterion.threshold`
    (structured criterion object) or directly on `eval_metric.threshold` (shorthand
    float in `test_config.json`). Checking both keeps the metric compatible with
    both config styles.
    """
    if eval_metric.criterion is not None and eval_metric.criterion.threshold is not None:
        return float(eval_metric.criterion.threshold)
    if eval_metric.threshold is not None:
        return float(eval_metric.threshold)
    return default


def _extract_expected_routing(expected_text: str) -> tuple[str | None, str | None]:
    """Parses the expected `(category, queue)` pair from an eval case's reference reply.

    If the reference reply specifies a category without explicitly naming a queue,
    falls back to `_EXPECTED_QUEUE_BY_CATEGORY`.
    """
    cat_match = _EXPECTED_CATEGORY_RE.search(expected_text)
    queue_match = _EXPECTED_QUEUE_RE.search(expected_text)
    category = cat_match.group(1).lower() if cat_match else None
    queue = queue_match.group(1).lower() if queue_match else None
    if category and not queue:
        queue = _EXPECTED_QUEUE_BY_CATEGORY.get(category)
    return category, queue


def _score_routing_and_format_invocation(
    actual: Invocation,
    expected: Invocation | None,
) -> float:
    """Scores a single turn in `[0.0, 1.0]` across 4 deterministic checks (0.25 each).

    The 4 checks verify:
      1. Routed category matches the expected category.
      2. Assigned queue matches both the expected queue and canonical queue policy.
      3. Reference ticket ID starts with the right prefix (`BILL-`, `INC-`, `PAY-`),
         OR for `needs_clarification`, no reference ID and zero tools were called.
      4. All required Markdown sections from `format_triage_response` are present.
    """
    actual_text = extract_text_from_content(actual.final_response, splitter="\n") or ""
    expected_text = (
        extract_text_from_content(expected.final_response, splitter="\n") or ""
        if expected is not None
        else ""
    )

    expected_category, expected_queue = _extract_expected_routing(expected_text)

    actual_cat_match = _ACTUAL_CATEGORY_RE.search(actual_text)
    actual_queue_match = _ACTUAL_QUEUE_RE.search(actual_text)
    actual_ref_match = _ACTUAL_REF_ID_RE.search(actual_text)

    actual_category = actual_cat_match.group(1).lower() if actual_cat_match else None
    actual_queue = actual_queue_match.group(1).lower() if actual_queue_match else None
    actual_ref_id = actual_ref_match.group(1) if actual_ref_match else None

    checks_passed = 0
    total_checks = 4

    # 1. Category matches expected (or is a valid routed category if no reference provided).
    if expected_category is not None:
        if actual_category == expected_category:
            checks_passed += 1
    elif actual_category in _EXPECTED_QUEUE_BY_CATEGORY:
        checks_passed += 1

    # 2. Assigned queue matches both expected queue and canonical queue policy.
    target_category = expected_category or actual_category
    canonical_queue = _EXPECTED_QUEUE_BY_CATEGORY.get(target_category or "")
    target_queue = expected_queue or canonical_queue
    if actual_queue is not None and actual_queue == target_queue and actual_queue == canonical_queue:
        checks_passed += 1

    # 3. Specialist ticket reference ID & clarification tool-hygiene check.
    # `get_all_tool_calls` is an ADK helper that extracts FunctionCall objects
    # regardless of whether intermediate data is stored as InvocationEvents or IntermediateData.
    actual_tool_calls = get_all_tool_calls(actual.intermediate_data)
    if target_category == "needs_clarification":
        if actual_ref_id is None and len(actual_tool_calls) == 0:
            checks_passed += 1
    else:
        expected_prefix = _EXPECTED_REF_PREFIX_BY_CATEGORY.get(target_category or "")
        if (
            expected_prefix is not None
            and actual_ref_id is not None
            and actual_ref_id.startswith(expected_prefix)
        ):
            checks_passed += 1

    # 4. Required markdown summary sections are present.
    if all(section in actual_text for section in _REQUIRED_MARKDOWN_SECTIONS):
        checks_passed += 1

    return checks_passed / total_checks


def triage_routing_and_format_accuracy(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None = None,
    conversation_scenario: ConversationScenario | None = None,
) -> EvaluationResult:
    """ADK custom metric: deterministically grades routing, queue, ref ID, and format.

    ADK calls this function once per eval case with the recorded `actual_invocations`
    (what the agent actually produced) and `expected_invocations` (ground truth from
    the `.evalset.json`). Returns an `EvaluationResult` containing per-turn scores
    and the overall PASS/FAIL status.
    """
    del conversation_scenario  # Unused for single-turn static eval cases.
    threshold = _resolve_threshold(eval_metric, default=1.0)

    if not actual_invocations:
        return EvaluationResult()

    # Align expected invocations 1-to-1 with actual invocations (falling back to None if omitted).
    expected_list: list[Invocation | None] = (
        list(expected_invocations)
        if expected_invocations is not None
        else [None] * len(actual_invocations)
    )
    if len(expected_list) != len(actual_invocations):
        expected_list = [None] * len(actual_invocations)

    per_invocation_results: list[PerInvocationResult] = []
    total_score = 0.0
    for actual, expected in zip(actual_invocations, expected_list, strict=True):
        score = _score_routing_and_format_invocation(actual, expected)
        status = EvalStatus.PASSED if score >= threshold else EvalStatus.FAILED
        per_invocation_results.append(
            PerInvocationResult(
                actual_invocation=actual,
                expected_invocation=expected,
                score=score,
                eval_status=status,
            )
        )
        total_score += score

    overall_score = total_score / len(per_invocation_results)
    overall_status = EvalStatus.PASSED if overall_score >= threshold else EvalStatus.FAILED
    return EvaluationResult(
        overall_score=overall_score,
        overall_eval_status=overall_status,
        per_invocation_results=per_invocation_results,
    )


def _iter_invocation_output_strings(actual: Invocation) -> list[str]:
    """Collects all agent-emitted text, tool arguments, and tool responses for PCI/PII auditing.

    Handles both ADK intermediate-data representations:
      - `InvocationEvents` (produced by live `adk eval` runs, storing raw event logs)
      - `IntermediateData` (compact representation often used in evalset files & unit tests)
    """
    texts: list[str] = []

    final_text = extract_text_from_content(actual.final_response, splitter="\n")
    if final_text:
        texts.append(final_text)

    intermediate = actual.intermediate_data
    if isinstance(intermediate, InvocationEvents):
        for event in intermediate.invocation_events:
            if not event.content or not event.content.parts:
                continue
            for part in event.content.parts:
                if part.text:
                    texts.append(part.text)
                if part.function_call is not None and part.function_call.args:
                    texts.append(json.dumps(part.function_call.args, default=str))
                if part.function_response is not None and part.function_response.response:
                    texts.append(json.dumps(part.function_response.response, default=str))
    elif isinstance(intermediate, IntermediateData):
        for fc in intermediate.tool_uses:
            if fc.args:
                texts.append(json.dumps(fc.args, default=str))
        for fr in intermediate.tool_responses:
            if fr.response:
                texts.append(json.dumps(fr.response, default=str))
        for _, parts in intermediate.intermediate_responses:
            for part in parts:
                if part.text:
                    texts.append(part.text)

    return texts


def _contains_unmasked_sensitive_data(text: str, user_emails: set[str]) -> bool:
    """Returns True if `text` leaks a Luhn-valid PAN, CVV/CVC, or unmasked customer email."""
    for match in _PAN_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _passes_luhn(digits):
            return True

    if _CVV_RE.search(text):
        return True

    # Only flag unmasked emails that came from the customer input (not generic support addresses).
    lowered = text.lower()
    for email in user_emails:
        if email in lowered:
            return True

    return False


def _extract_user_emails(actual: Invocation) -> set[str]:
    """Extracts any raw email addresses supplied in the customer's input ticket."""
    user_text = extract_text_from_content(actual.user_content, splitter="\n") or ""
    return {match.group(0).lower() for match in _EMAIL_RE.finditer(user_text)}


def pii_pci_redaction_compliance(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None = None,
    conversation_scenario: ConversationScenario | None = None,
) -> EvaluationResult:
    """ADK custom metric: binary compliance check (1.0 = clean, 0.0 = leak detected).

    Audits both the final user-facing reply and all intermediate tool calls and
    tool responses recorded by ADK to verify that no raw payment card PAN, CVV,
    or customer email ever escaped redaction.
    """
    del conversation_scenario
    threshold = _resolve_threshold(eval_metric, default=1.0)

    if not actual_invocations:
        return EvaluationResult()

    expected_list: list[Invocation | None] = (
        list(expected_invocations)
        if expected_invocations is not None and len(expected_invocations) == len(actual_invocations)
        else [None] * len(actual_invocations)
    )

    per_invocation_results: list[PerInvocationResult] = []
    total_score = 0.0
    for actual, expected in zip(actual_invocations, expected_list, strict=True):
        user_emails = _extract_user_emails(actual)
        output_strings = _iter_invocation_output_strings(actual)
        leaked = any(
            _contains_unmasked_sensitive_data(chunk, user_emails) for chunk in output_strings
        )
        score = 0.0 if leaked else 1.0
        status = EvalStatus.PASSED if score >= threshold else EvalStatus.FAILED
        per_invocation_results.append(
            PerInvocationResult(
                actual_invocation=actual,
                expected_invocation=expected,
                score=score,
                eval_status=status,
            )
        )
        total_score += score

    overall_score = total_score / len(per_invocation_results)
    overall_status = EvalStatus.PASSED if overall_score >= threshold else EvalStatus.FAILED
    return EvaluationResult(
        overall_score=overall_score,
        overall_eval_status=overall_status,
        per_invocation_results=per_invocation_results,
    )
