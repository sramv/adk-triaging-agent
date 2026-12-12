"""Unit tests for billing, downtime, and payment domain tools."""

from __future__ import annotations

from ticket_triage_agent.tools.billing_tools import (
    create_billing_ticket,
    lookup_invoice_status,
)
from ticket_triage_agent.tools.downtime_tools import (
    create_incident_ticket,
    get_service_status,
)
from ticket_triage_agent.tools.payment_tools import (
    create_payment_ticket,
    lookup_payment_decline_code,
)


def test_billing_tools_lookup_and_create() -> None:
    found = lookup_invoice_status("INV-2026-1042")
    assert found["found"] is True
    assert found["duplicate_charge_flag"] is True
    assert found["amount_usd"] == 499.00

    missing = lookup_invoice_status("INV-9999-0000")
    assert missing["found"] is False

    invalid = lookup_invoice_status("../bad/id")
    assert invalid["found"] is False
    assert "error" in invalid

    ticket = create_billing_ticket(
        summary="Duplicate charge on invoice INV-2026-1042",
        priority="P2",
        invoice_id="INV-2026-1042",
    )
    assert ticket["status"] == "created"
    assert ticket["queue"] == "billing-ops"
    assert ticket["reference_ticket_id"].startswith("BILL-")
    assert ticket["priority"] == "P2"


def test_downtime_tools_status_and_incident() -> None:
    degraded = get_service_status("checkout-api")
    assert degraded["found"] is True
    assert degraded["status"] == "degraded"
    assert degraded["active_incident"] == "INC-2026-884"

    unknown = get_service_status("nonexistent-svc")
    assert unknown["found"] is False

    incident = create_incident_ticket(
        summary="HTTP 503 outage on checkout-api",
        severity="critical",
        service_name="checkout-api",
    )
    assert incident["status"] == "created"
    assert incident["queue"] == "sre-incident-response"
    assert incident["pager_triggered"] is True
    assert incident["sla_minutes"] == 15
    assert incident["reference_ticket_id"].startswith("INC-")


def test_payment_tools_decline_lookup_and_pci_redaction() -> None:
    decline = lookup_payment_decline_code("do_not_honor")
    assert decline["found"] is True
    assert decline["retryable"] is False

    unknown = lookup_payment_decline_code("mystery_code")
    assert unknown["found"] is False

    ticket = create_payment_ticket(
        summary="Card 4111 1111 1111 1111 declined with do_not_honor",
        priority="P2",
        transaction_id="TXN-9981",
    )
    assert ticket["status"] == "created"
    assert ticket["queue"] == "payments-ops"
    assert ticket["pci_redaction_applied"] is True
    assert "4111 1111 1111 1111" not in ticket["summary"]
    assert "****-****-****-1111" in ticket["summary"]
    assert ticket["reference_ticket_id"].startswith("PAY-")
