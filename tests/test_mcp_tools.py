"""Exercise all 13 MCP tools directly (spec §46 MCP Tests)."""

import pytest

from errors import (
    InvalidIdentifierError,
    NotificationError,
    UnauthorizedFieldAccessError,
)


def test_banking_get_account_summary_valid():
    from mcp_servers.banking_server.server import get_account_summary

    result = get_account_summary(
        "ACC-20077", customer_id="CUS-20077", caller_scope="retrieval"
    )
    assert result["masked_account_id"] == "****0077"
    assert "available_balance" not in result


def test_banking_get_account_summary_invalid_id():
    from mcp_servers.banking_server.server import get_account_summary

    with pytest.raises(InvalidIdentifierError):
        get_account_summary("ACCOUNT1", customer_id="CUS-20077")


def test_banking_get_account_summary_unknown_id():
    from mcp_servers.banking_server.server import get_account_summary

    # Unknown and foreign accounts get the same refusal, so existence is not revealed.
    with pytest.raises(UnauthorizedFieldAccessError):
        get_account_summary("ACC-99999", customer_id="CUS-20077")


def test_banking_get_transaction_history():
    from mcp_servers.banking_server.server import get_transaction_history

    txns = get_transaction_history("ACC-20077", customer_id="CUS-20077", limit=2)
    assert len(txns) <= 2
    if len(txns) == 2:
        assert txns[0]["posted_at"] >= txns[1]["posted_at"]


def test_banking_get_linked_accounts():
    from mcp_servers.banking_server.server import get_linked_accounts

    accounts = get_linked_accounts("CUS-20077")
    assert len(accounts) >= 1
    assert all("masked_account_id" in a for a in accounts)


def test_insurance_get_policy_details():
    from mcp_servers.insurance_server.server import get_policy_details

    policy = get_policy_details("POL-IN-30091", customer_id="CUS-20077")
    assert policy["masked_policy_id"] == "****0091"
    assert policy["status"] == "active"


def test_insurance_check_coverage_clause_covered():
    from mcp_servers.insurance_server.server import check_coverage_clause

    result = check_coverage_clause(
        "POL-IN-30091", "auto_debit", customer_id="CUS-20077"
    )
    assert result["covered"] is True


def test_insurance_check_coverage_clause_not_covered():
    from mcp_servers.insurance_server.server import check_coverage_clause

    result = check_coverage_clause(
        "POL-AU-10044", "auto_debit", customer_id="CUS-30012"
    )
    assert result["covered"] is False


def test_insurance_get_claim_status():
    from mcp_servers.insurance_server.server import get_claim_status

    claim = get_claim_status("CLM-50011", customer_id="CUS-30012")
    assert claim["status"] == "under_review"


def test_wealth_get_portfolio_summary():
    from mcp_servers.wealth_server.server import get_portfolio_summary

    portfolio = get_portfolio_summary(
        "PORT-60033", customer_id="CUS-20077", caller_scope="retrieval"
    )
    assert portfolio["masked_portfolio_id"] == "****0033"
    assert "total_value" not in portfolio


def test_wealth_get_investment_product_details():
    from mcp_servers.wealth_server.server import get_investment_product_details

    product = get_investment_product_details("PROD-EQ-01")
    assert product["risk_level"] == "high"


def test_wealth_check_product_suitability_unsuitable():
    from mcp_servers.wealth_server.server import check_product_suitability

    result = check_product_suitability("PROD-EQ-01", "low")
    assert result["suitable"] is False


def test_wealth_check_product_suitability_suitable():
    from mcp_servers.wealth_server.server import check_product_suitability

    result = check_product_suitability("PROD-EQ-01", "high")
    assert result["suitable"] is True


def test_concierge_get_customer_kyc_status():
    from mcp_servers.concierge_ops_server.server import get_customer_kyc_status

    result = get_customer_kyc_status("CUS-20077")
    assert result["kyc_status"] == "verified"


def test_concierge_run_escalation_check_routine():
    from mcp_servers.concierge_ops_server.server import run_escalation_check

    result = run_escalation_check("CUS-20077", "none", 0.95)
    assert result["escalate"] is False


def test_concierge_run_escalation_check_low_confidence():
    from mcp_servers.concierge_ops_server.server import run_escalation_check

    result = run_escalation_check("CUS-20077", "none", 0.1)
    assert result["escalate"] is True


def test_concierge_run_escalation_check_hard_category_overrides_high_confidence():
    from mcp_servers.concierge_ops_server.server import run_escalation_check

    result = run_escalation_check("CUS-20077", "financial_hardship", 0.99)
    assert result["escalate"] is True
    assert "hard_escalation_category" in result["reason"]


def test_concierge_send_customer_notification_allowed():
    from mcp_servers.concierge_ops_server.server import send_customer_notification

    result = send_customer_notification(
        "CUS-20077", "email", "Your request has been received."
    )
    assert result["sent"] is True


def test_concierge_send_customer_notification_blocked_unverified_kyc():
    from mcp_servers.concierge_ops_server.server import send_customer_notification

    with pytest.raises(NotificationError):
        send_customer_notification("CUS-40055", "email", "Hello")


def test_concierge_write_audit_log():
    from mcp_servers.concierge_ops_server.server import write_audit_log

    result = write_audit_log("REQ-test123", "test", "unit_test_action", "{}")
    assert result["written"] is True
