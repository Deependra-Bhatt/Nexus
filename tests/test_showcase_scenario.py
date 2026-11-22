"""Showcase Scenario and retrieval-conflict regression tests against the real seeded database
and the real MCP tool implementations (spec §40, §42).

These run through the in-process MCP dispatcher so the genuine tool logic, guardrails and
reconciliation are exercised end to end, rather than mocked responses.
"""

import pytest

from retrieval.chroma_store import build_index
from retrieval.reconciliation import _text_suggests_auto_debit_permitted

SHOWCASE_MESSAGE = (
    "Can I set up auto-debit for my insurance premium POL-IN-30091 from my savings account "
    "ACC-20077, and is auto-debit actually covered under my policy's payment terms?"
)


@pytest.fixture(autouse=True)
def _real_mcp_in_process(monkeypatch):
    from mcp_servers.in_process import call_tool_in_process

    monkeypatch.setattr("retrieval.hybrid.call_tool_sync", call_tool_in_process)
    monkeypatch.setattr("agents.escalation.call_tool_sync", call_tool_in_process)
    monkeypatch.setattr("orchestrator.call_tool_sync", call_tool_in_process)
    build_index()


@pytest.mark.parametrize(
    "text,expected",
    [
        # Permissive with a negated condition -- must NOT read as a prohibition.
        (
            "Auto-debit is generally permitted provided the account is not flagged as restricted.",
            True,
        ),
        (
            "The account supports automatic debit authorizations, provided it is not restricted.",
            True,
        ),
        # Categorical prohibition.
        ("Premiums are payable via manual payment methods only.", False),
        ("Auto-debit is not enabled for this policy tier.", False),
    ],
)
def test_general_guidance_signal_reading(text, expected):
    assert _text_suggests_auto_debit_permitted(text) is expected


def test_showcase_scenario_resolves_with_no_human_escalation():
    """Spec §40: 'No human escalation should occur for the official scenario.'"""
    from orchestrator import process_request

    result = process_request(customer_id="CUS-20077", message=SHOWCASE_MESSAGE)

    assert result.state == "COMPLETED"
    assert result.error is None
    assert result.intake.product_line == "cross_product"
    assert result.grounded_context.conflicts == []
    assert result.validation.confidence >= 0.75
    assert (
        result.escalated is False
    ), f"showcase must resolve, got {result.escalation_reason}"
    assert "OUTPUT_FILTERED" in result.trace


def test_showcase_retrieves_from_banking_insurance_and_knowledge_base():
    """Spec §40 expected retrieval: banking account, insurance policy terms, KB wording."""
    from orchestrator import process_request

    result = process_request(customer_id="CUS-20077", message=SHOWCASE_MESSAGE)
    sources = {f.source for f in result.grounded_context.structured_facts}
    assert "banking_server" in sources
    assert "insurance_server" in sources
    assert len(result.grounded_context.unstructured_facts) > 0


def test_showcase_response_leaks_no_internal_sources_or_raw_ids():
    from orchestrator import process_request

    result = process_request(customer_id="CUS-20077", message=SHOWCASE_MESSAGE)
    message = result.message
    assert "banking_server" not in message
    assert "insurance_server" not in message
    assert "ACC-20077" not in message
    assert "POL-IN-30091" not in message


def test_retrieval_conflict_structured_wins_and_is_retained():
    """Spec §42: KB says generally permitted, live account is restricted -> conflict retained."""
    from orchestrator import process_request

    result = process_request(
        customer_id="CUS-30012",
        message="Is auto-debit generally permitted on my account ACC-30012?",
    )
    context = result.grounded_context

    restricted = {f.field: f.value for f in context.structured_facts}.get(
        "auto_debit_restricted"
    )
    assert restricted == "1", "fixture expects ACC-30012 to be auto-debit restricted"

    assert (
        len(context.conflicts) == 1
    ), f"expected one deduped conflict, got {context.conflicts}"
    conflict = context.conflicts[0]
    assert conflict.resolution == "structured_authoritative"
    assert conflict.structured_value == "False"
    assert conflict.unstructured_value == "True"

    # Neither source is silently discarded, and the Validation Agent is informed.
    assert context.structured_facts and context.unstructured_facts
    assert result.validation.conflict_present is True
