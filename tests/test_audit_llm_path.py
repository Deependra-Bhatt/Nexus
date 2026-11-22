"""AUDIT TESTS -- LLM integration path (TC-159 .. TC-164).

Before the audit every Claude call failed with `Messages.create() got an unexpected keyword
argument 'temperature'` (removed in the anthropic 1.x SDK) and the failure was swallowed into
the rule-based fallback at DEBUG level, so the "LLM-backed" agents never used the LLM. These
tests pin the request shape to the installed SDK and make degradation visible.
"""

import inspect
import io
import json
import logging
from types import SimpleNamespace

import pytest

from agents import anthropic_client
from config import model_config
from logging_config import _JsonFormatter


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _fake_client(text: str, stop_reason: str = "end_turn"):
    response = SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=None,
        content=[SimpleNamespace(type="text", text=text)],
    )
    messages = _FakeMessages(response)
    return SimpleNamespace(messages=messages), messages


def test_tc159_complete_json_uses_current_sdk_request_shape(monkeypatch):
    """TC-159 | LLM | anthropic_client.complete_json | no sampling params; output_config carries effort + json_schema format."""
    client, messages = _fake_client('{"a": 1}')
    monkeypatch.setattr(anthropic_client, "get_client", lambda: client)
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    out = anthropic_client.complete_json(
        system_prompt="s",
        user_prompt="u",
        model="m",
        max_tokens=100,
        effort="low",
        schema=schema,
    )
    assert out == {"a": 1}
    kw = messages.calls[0]
    assert not {"temperature", "top_p", "top_k"} & set(kw)
    assert kw["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": schema},
    }
    assert kw["model"] == "m" and kw["max_tokens"] == 100 and kw["system"] == "s"
    assert kw["messages"] == [{"role": "user", "content": "u"}]


def test_tc160_request_shape_is_accepted_by_installed_sdk():
    """TC-160 | LLM | anthropic SDK | every parameter we send exists on the installed Messages.create (guards against SDK drift)."""
    from anthropic.resources.messages import Messages

    params = set(inspect.signature(Messages.create).parameters)
    sent = set(anthropic_client._request_kwargs("s", "u", "m", 10, "low"))
    assert sent <= params, sent - params
    assert "output_config" in params


def test_tc161_refusal_truncation_and_empty_raise_so_callers_fall_back(monkeypatch):
    """TC-161 | LLM | anthropic_client / classifier | refusal, max_tokens and empty outputs raise; classifier falls back to rules."""
    refused, _ = _fake_client("partial", stop_reason="refusal")
    monkeypatch.setattr(anthropic_client, "get_client", lambda: refused)
    with pytest.raises(anthropic_client.ModelResponseError):
        anthropic_client.complete_text("s", "u", "m", 10)

    truncated, _ = _fake_client("{", stop_reason="max_tokens")
    monkeypatch.setattr(anthropic_client, "get_client", lambda: truncated)
    with pytest.raises(anthropic_client.ModelResponseError):
        anthropic_client.complete_json("s", "u", "m", 10)

    empty, _ = _fake_client("   ")
    monkeypatch.setattr(anthropic_client, "get_client", lambda: empty)
    with pytest.raises(anthropic_client.ModelResponseError):
        anthropic_client.complete_text("s", "u", "m", 10)

    from agents import classifier as clf

    monkeypatch.setattr(clf.anthropic_client, "is_configured", lambda: True)
    monkeypatch.setattr(clf.anthropic_client, "get_client", lambda: refused)
    intake = clf.classify("What is my savings balance?", "CUS-20077")
    assert intake.product_line == "banking" and intake.escalation_category == "none"


def test_tc162_llm_fallback_is_logged_at_warning_with_readable_message(monkeypatch):
    """TC-162 | LLM | agents/logging | an LLM failure is logged at WARNING with a message field and the error, never silently."""
    from agents import classifier as clf

    monkeypatch.setattr(clf.anthropic_client, "is_configured", lambda: True)
    monkeypatch.setattr(
        clf.anthropic_client,
        "complete_json",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    logger = logging.getLogger("nexus.agents.classifier")
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(_JsonFormatter())
    handler.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        clf.classify("What is my savings balance?", "CUS-20077")
    finally:
        handler.flush()
        logger.removeHandler(handler)

    events = [
        json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()
    ]
    warnings = [e for e in events if e.get("level") == "WARNING"]
    assert warnings, [e.get("event") for e in events]
    assert "rule-based" in warnings[0]["message"] and warnings[0]["error"] == "boom"
    assert warnings[0]["degraded"] == "classifier"


def test_tc163_model_config_uses_effort_not_temperature():
    """TC-163 | LLM | config.model_config | valid effort levels per agent, no legacy temperature constants, sane max_tokens."""
    valid = {"low", "medium", "high", "xhigh", "max"}
    assert {
        model_config.CLASSIFIER_EFFORT,
        model_config.DRAFTING_EFFORT,
        model_config.VALIDATION_EFFORT,
    } <= valid
    assert not [name for name in dir(model_config) if "TEMPERATURE" in name]
    assert (
        min(
            model_config.CLASSIFIER_MAX_TOKENS,
            model_config.DRAFTING_MAX_TOKENS,
            model_config.VALIDATION_MAX_TOKENS,
        )
        >= 1024
    )


def test_tc164_prompts_sent_to_the_model_carry_no_raw_identifiers(monkeypatch):
    """TC-164 | LLM | classifier/drafting/validation | identifiers are masked in every prompt sent to the provider."""
    from agents import classifier as clf, drafting, validation
    from schemas.intake import IntakeRequest
    from schemas.retrieval import GroundedContext, StructuredFact

    seen_prompts: list[str] = []

    def _spy_json(**kw):
        seen_prompts.append(kw["system_prompt"] + "\n" + kw["user_prompt"])
        raise RuntimeError("stop here")

    def _spy_text(**kw):
        seen_prompts.append(kw["system_prompt"] + "\n" + kw["user_prompt"])
        raise RuntimeError("stop here")

    for module in (clf, drafting, validation):
        monkeypatch.setattr(module.anthropic_client, "is_configured", lambda: True)
    monkeypatch.setattr(clf.anthropic_client, "complete_json", _spy_json)
    monkeypatch.setattr(validation.anthropic_client, "complete_json", _spy_json)
    monkeypatch.setattr(drafting.anthropic_client, "complete_text", _spy_text)

    text = "Status of my account ACC-20077 and policy POL-IN-30091 for customer CUS-20077, email a@b.com"
    intake = clf.classify(text, "CUS-20077")
    ctx = GroundedContext(
        structured_facts=[
            StructuredFact(
                source="banking_server", field="masked_account_id", value="****0077"
            )
        ]
    )
    drafting.draft_response(intake, ctx)
    validation.validate_draft(intake, "Your account ACC-20077 is active.", ctx)

    assert len(seen_prompts) == 3
    joined = "\n".join(seen_prompts)
    for raw in ("ACC-20077", "POL-IN-30091", "CUS-20077", "a@b.com"):
        assert raw not in joined, raw
    assert "****0077" in joined
