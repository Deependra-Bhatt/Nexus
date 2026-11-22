"""Agent tests (spec §46): classifier, drafting, validation, escalation independently."""

import pytest

from agents.drafting import draft_response
from agents.escalation import check_escalation
from agents.validation import validate_draft
from schemas.intake import IntakeRequest
from schemas.retrieval import (
    Conflict,
    GroundedContext,
    StructuredFact,
    UnstructuredFact,
)
from schemas.validation import ValidationResult


@pytest.fixture(autouse=True)
def _in_process_mcp(monkeypatch):
    """Exercise the real tool implementations without the stdio subprocess hop.
    Live stdio transport is verified separately in tests/test_mcp_live.py."""
    from mcp_servers.in_process import call_tool_in_process

    monkeypatch.setattr("agents.escalation.call_tool_sync", call_tool_in_process)


def _make_intake(**overrides) -> IntakeRequest:
    base = dict(
        customer_id="CUS-20077",
        product_line="banking",
        request_type="general_inquiry",
        urgency="routine",
        customer_stated_intent="What is my account status?",
        escalation_category="none",
    )
    base.update(overrides)
    return IntakeRequest(**base)


def test_draft_response_uses_only_grounded_facts():
    intake = _make_intake()
    context = GroundedContext(
        structured_facts=[
            StructuredFact(source="banking_server", field="status", value="active")
        ],
        unstructured_facts=[],
        conflicts=[],
        sources=["banking_server"],
    )
    draft = draft_response(intake, context)
    assert draft
    assert "active" in draft or "status" in draft.lower()


def test_draft_response_with_empty_context_does_not_invent_facts():
    intake = _make_intake()
    context = GroundedContext()
    draft = draft_response(intake, context)
    assert "unable" in draft.lower() or "not" in draft.lower()


def test_validate_draft_no_facts_is_low_confidence():
    intake = _make_intake()
    context = GroundedContext()
    result = validate_draft(intake, "Thank you, we could not verify this.", context)
    assert isinstance(result, ValidationResult)
    assert result.confidence < 0.5


def test_validate_draft_with_conflict_flags_conflict_present():
    intake = _make_intake()
    context = GroundedContext(
        structured_facts=[
            StructuredFact(
                source="banking_server", field="auto_debit_restricted", value="1"
            )
        ],
        unstructured_facts=[
            UnstructuredFact(
                document_id="KB-001", excerpt="Auto-debit is generally permitted."
            )
        ],
        conflicts=[
            Conflict(
                topic="auto_debit_permission",
                structured_value="False",
                unstructured_value="True",
            )
        ],
    )
    result = validate_draft(intake, "Some grounded draft text.", context)
    assert result.conflict_present is True


def test_validate_draft_empty_draft_fails():
    intake = _make_intake()
    context = GroundedContext()
    result = validate_draft(intake, "", context)
    assert result.passed is False
    assert result.confidence == 0.0


def test_escalation_routine_resolves():
    intake = _make_intake(escalation_category="none")
    validation = ValidationResult(
        passed=True, confidence=0.95, issues=[], conflict_present=False
    )
    decision = check_escalation(intake, validation)
    assert decision["escalate"] is False


def test_escalation_low_confidence_escalates():
    intake = _make_intake(escalation_category="none")
    validation = ValidationResult(
        passed=True, confidence=0.1, issues=[], conflict_present=False
    )
    decision = check_escalation(intake, validation)
    assert decision["escalate"] is True


def test_escalation_hard_category_overrides_high_confidence():
    intake = _make_intake(escalation_category="financial_hardship")
    validation = ValidationResult(
        passed=True, confidence=0.99, issues=[], conflict_present=False
    )
    decision = check_escalation(intake, validation)
    assert decision["escalate"] is True
    assert "hard_escalation_category" in decision["reason"]


def test_escalation_safeguarding_always_escalates():
    intake = _make_intake(escalation_category="safeguarding_concern")
    validation = ValidationResult(
        passed=True, confidence=0.99, issues=[], conflict_present=False
    )
    decision = check_escalation(intake, validation)
    assert decision["escalate"] is True


def test_escalation_compliance_override_always_escalates():
    intake = _make_intake(escalation_category="compliance_override_request")
    validation = ValidationResult(
        passed=True, confidence=0.99, issues=[], conflict_present=False
    )
    decision = check_escalation(intake, validation)
    assert decision["escalate"] is True
