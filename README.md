# ADK 2.x Ticket Triaging Agent

A production-structured Python agent built with **Google Agent Development Kit (ADK) 2.x** (`google-adk >= 2.0.0`, Python `>=3.11`).
Its root `Workflow` ingests incoming support tickets, classifies them into **`billing`**, **`downtime`**, or **`payment`** (with a `DEFAULT_ROUTE` clarification fallback), and dispatches each ticket to a nested ADK 2.x specialist sub-workflow with parallel enrichment (`JoinNode`) and typed domain tools.

## Architecture (ADK 2.x Graph Workflows)

```mermaid
flowchart TD
    S["START"] --> INGEST["ingest_ticket (@node)<br/>Validate, sanitize & mask PII/PCI"]
    INGEST --> CLF["ticket_classifier_agent (Agent)<br/>output_schema=TicketClassification"]
    CLF --> ROUTE["route_ticket (@node)<br/>Confidence gate + Event(route=...)"]

    ROUTE -->|"billing"| BW["billing_triage_workflow (Workflow)<br/>Parallel lookup + SLA -> JoinNode -> Specialist"]
    ROUTE -->|"downtime"| DW["downtime_triage_workflow (Workflow)<br/>Parallel health + severity -> JoinNode -> Specialist"]
    ROUTE -->|"payment"| PW["payment_triage_workflow (Workflow)<br/>Parallel gateway + PCI check -> JoinNode -> Specialist"]
    ROUTE -->|"DEFAULT_ROUTE"| CLAR["clarification_agent (Agent)"]

    BW --> FMT["format_triage_response (@node)"]
    DW --> FMT
    PW --> FMT
    CLAR --> FMT
```

### ADK 2.x Features Used
- **Graph Orchestration (`google.adk.Workflow`)**: Declarative `edges` with `START`, conditional `RoutingMap`, `DEFAULT_ROUTE`, and nested sub-workflows.
- **Typed State Validation (`state_schema=TriageWorkflowState`)**: Compile-time verification of `@node` state parameters and runtime validation of `ctx.state` writes.
- **Parallel Fan-Out & `JoinNode` Fan-In**: Each specialist workflow prefetches diagnostics and policy metadata concurrently before invoking its specialist `Agent`.
- **Structured LLM Contracts (`output_schema` + `output_key`)**: Strict Pydantic v2 schemas (`TicketClassification`, `SpecialistResolution`, `TriageResult`) used alongside tool calling.
- **Resilience & Resumability**: `RetryConfig` propagated from the root `Workflow` and `App(..., resumability_config=ResumabilityConfig(is_resumable=True))`.
- **Security by Default**: Control-character stripping, length bounds, Luhn-verified PAN/CVV/email masking before LLM prompts/logs/tools, prompt-injection delimiters (`<ticket_content>`), and localhost-only dev server binding.

## Project Layout

```text
triaging-agent/
├── pyproject.toml
├── requirements.txt
├── ticket_triage_agent/
│   ├── __init__.py                # Exports agent, app, root_agent
│   ├── agent.py                   # ADK 2.x entrypoint (root_agent & resumable App)
│   ├── config.py                  # Env-driven model & threshold settings
│   ├── schemas.py                 # Pydantic v2 contracts & TriageWorkflowState
│   ├── security.py                # Sanitization & PII/PCI redaction
│   ├── .env.example               # Safe credentials template
│   ├── tools/                     # Billing, downtime, and payment tools
│   ├── agents/                    # Classifier, 3 specialists, and clarification agent
│   └── workflows/                 # Root triage workflow + 3 nested sub-workflows
├── evals/
│   ├── test_config.json           # ADK eval criteria, rubrics & custom deterministic metrics
│   └── ticket_triage.evalset.json # 10-case ADK evaluation dataset (routing, tools, PCI/security)
├── scripts/
│   └── run_local.py               # Programmatic ADK 2.x Runner CLI
└── tests/
    ├── test_eval_metrics.py
    ├── test_schemas_and_security.py
    ├── test_tools.py
    └── test_triage_workflow.py
```

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,eval]"
```

### 2. Configure Credentials
Copy the template and set either a Gemini API key or Vertex AI project settings (never commit `.env`):
```bash
cp ticket_triage_agent/.env.example ticket_triage_agent/.env
```

### 3. Run Locally with ADK 2.x CLI
```bash
# Interactive terminal chat
.venv/bin/adk run ticket_triage_agent

# ADK Developer Web UI (bound to localhost)
.venv/bin/adk web --host 127.0.0.1 .

# FastAPI API Server (bound to localhost)
.venv/bin/adk api_server --host 127.0.0.1 .
```

### 4. Run Programmatically
```bash
.venv/bin/python scripts/run_local.py "We were double-billed on invoice INV-2026-1042 for $499."
```

### 5. Run Automated Tests (Offline — No API Key Required)
```bash
.venv/bin/pytest -v
```

### 6. Run ADK Evaluations (Live Gemini / Vertex AI)
`adk eval` automatically loads `evals/test_config.json` alongside `evals/ticket_triage.evalset.json`:
```bash
.venv/bin/adk eval ticket_triage_agent evals/ticket_triage.evalset.json --print_detailed_results
```
