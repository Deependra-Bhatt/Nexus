"""Intake tests (spec §46): valid extraction, missing/invalid customer, enum validation."""

import pytest
from pydantic import ValidationError as PydanticValidationError

from agents.classifier import classify
from errors import IntakeValidationError
from schemas.intake import IntakeRequest


def test_classify_valid_banking_request():
    intake = classify("I want to check my savings account balance.", "CUS-20077")
    assert intake.customer_id == "CUS-20077"
    assert intake.product_line in ("banking", "cross_product")
    assert intake.escalation_category == "none"


def test_classify_missing_customer_id_fails_before_downstream():
    with pytest.raises(IntakeValidationError):
        classify("I want to check my balance.", "")


def test_classify_invalid_customer_id_format_fails():
    with pytest.raises(IntakeValidationError):
        classify("I want to check my balance.", "CUSTOMER1")


def test_classify_financial_hardship_detected():
    intake = classify(
        "I lost my job and I'm struggling to pay my premium.", "CUS-20077"
    )
    assert intake.escalation_category == "financial_hardship"


def test_classify_cross_product_request():
    intake = classify(
        "Can I set up auto-debit for my insurance premium from my savings account?",
        "CUS-20077",
    )
    assert intake.product_line == "cross_product"


def test_intake_request_rejects_invalid_enum():
    with pytest.raises(PydanticValidationError):
        IntakeRequest(
            customer_id="CUS-20077",
            product_line="not_a_product_line",
            request_type="general",
            urgency="routine",
            customer_stated_intent="hello",
            escalation_category="none",
        )


def test_intake_request_rejects_empty_intent():
    with pytest.raises(PydanticValidationError):
        IntakeRequest(
            customer_id="CUS-20077",
            product_line="banking",
            request_type="general",
            urgency="routine",
            customer_stated_intent="   ",
            escalation_category="none",
        )


def test_intake_request_id_is_server_generated():
    intake_a = IntakeRequest(
        customer_id="CUS-20077",
        product_line="banking",
        request_type="general",
        urgency="routine",
        customer_stated_intent="hello",
        escalation_category="none",
    )
    intake_b = IntakeRequest(
        customer_id="CUS-20077",
        product_line="banking",
        request_type="general",
        urgency="routine",
        customer_stated_intent="hello",
        escalation_category="none",
    )
    assert intake_a.request_id != intake_b.request_id
