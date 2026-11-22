"""Observability checks (spec §32, §33): tools, resources, prompts and agent steps emit
structured JSON ENTER/EXIT/FAILED events, and PII is redacted in logs.

Log output is captured by attaching a handler with the production JSON formatter to the real
logger, rather than via capsys: the application handlers bind to sys.stderr when the logger is
first created, so a per-test captured stream would not see them.
"""

import io
import json
import logging

import pytest

from errors import InvalidIdentifierError
from logging_config import _JsonFormatter


class _LogCapture:
    def __init__(self, logger_name: str):
        self._logger = logging.getLogger(logger_name)
        self._buffer = io.StringIO()
        self._handler = logging.StreamHandler(self._buffer)
        self._handler.setFormatter(_JsonFormatter())
        self._handler.setLevel(logging.DEBUG)

    def __enter__(self):
        self._logger.addHandler(self._handler)
        return self

    def __exit__(self, *exc_info):
        self._handler.flush()
        self._logger.removeHandler(self._handler)

    def lines(self) -> list[str]:
        self._handler.flush()
        return [line for line in self._buffer.getvalue().splitlines() if line.strip()]

    def events(self) -> list[dict]:
        return [json.loads(line) for line in self.lines()]

    def find(self, event: str, function_fragment: str) -> dict:
        for item in self.events():
            if item.get("event") == event and function_fragment in item.get(
                "function", ""
            ):
                return item
        raise AssertionError(
            f"no {event} event for {function_fragment!r}; got {[(e.get('event'), e.get('function')) for e in self.events()]}"
        )


def test_tool_invocation_is_traced_and_redacts_pii():
    from mcp_servers.banking_server.server import get_account_summary

    with _LogCapture("nexus.banking_server") as capture:
        get_account_summary("ACC-20077", customer_id="CUS-20077")

    enter = capture.find("ENTER", "get_account_summary")
    assert (
        enter["args"]["account_id"] == "****0077"
    ), "account_id must be redacted in logs"
    assert "ACC-20077" not in json.dumps(
        capture.events()
    ), "raw identifier must not reach logs"
    assert "duration_ms" in capture.find("EXIT", "get_account_summary")


def test_tool_failure_emits_failed_event():
    from mcp_servers.banking_server.server import get_account_summary

    with _LogCapture("nexus.banking_server") as capture:
        with pytest.raises(InvalidIdentifierError):
            get_account_summary("BAD-ID", customer_id="CUS-20077")

    failed = capture.find("FAILED", "get_account_summary")
    assert failed["exception_type"] == "InvalidIdentifierError"
    assert "traceback" in failed
    assert "duration_ms" in failed


def test_resource_access_is_traced():
    from mcp_servers.insurance_server.server import policy_summary_resource

    with _LogCapture("nexus.insurance_server") as capture:
        policy_summary_resource("POL-IN-30091")

    capture.find("ENTER", "policy_summary_resource")
    capture.find("EXIT", "policy_summary_resource")


def test_prompt_retrieval_is_traced():
    from mcp_servers.concierge_ops_server.server import request_classification_prompt

    with _LogCapture("nexus.concierge_ops_server") as capture:
        text = request_classification_prompt(customer_message="Can I check my balance?")

    assert "Classifier" in text
    capture.find("ENTER", "request_classification_prompt")
    capture.find("EXIT", "request_classification_prompt")


def test_agent_step_is_traced():
    from agents.classifier import classify

    with _LogCapture("nexus.agents.classifier") as capture:
        classify("I want to check my savings account balance.", "CUS-20077")

    capture.find("ENTER", "classify")
    capture.find("EXIT", "classify")


def test_every_log_record_is_one_json_object_per_line():
    from mcp_servers.banking_server.server import get_linked_accounts

    with _LogCapture("nexus.banking_server") as capture:
        get_linked_accounts("CUS-20077")

    lines = capture.lines()
    assert lines, "expected log output"
    for line in lines:
        json.loads(line)  # raises if a record spans multiple lines or is not JSON
