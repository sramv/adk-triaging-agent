"""Automated offline test suite for the ADK 2.x Ticket Triaging Agent.

All tests in this package run completely offline (no Gemini API key or GCP
credentials required) across four layers:
  - `test_schemas_and_security.py`: Pydantic contracts & PII/PCI redaction unit tests.
  - `test_tools.py`: Direct unit tests of the billing, downtime, and payment tools.
  - `test_eval_metrics.py`: Validation of `evals/test_config.json`, evalset schema,
    and custom deterministic ADK eval metrics.
  - `test_triage_workflow.py`: Full end-to-end ADK 2.x `Workflow` + `Runner` tests
    using a deterministic `BaseLlm` stub (`ScriptedLlm`).
"""
