"""AUDIT TESTS -- live transport and opt-in live LLM (TC-151 .. TC-158).

TC-151..155 start the real FastMCP servers as stdio subprocesses (spec §47) and exercise the
code paths that only exist on the real transport (structured-content decoding, error mapping,
timeouts, dead-session recovery).

TC-156..158 call the real Claude API and are skipped unless NEXUS_LIVE_LLM=1 and an API key is
configured; they are reported as BLOCKED in the default deterministic run.
"""

import asyncio
import logging
import os
from types import SimpleNamespace

import pytest

from errors import (
    InvalidIdentifierError,
    MCPServerUnavailableError,
    MCPToolError,
    UnauthorizedFieldAccessError,
)
from mcp_servers.client import (
    NexusMCPClient,
    _PersistentClient,
    call_tool_sync,
    shutdown_mcp_client,
)

_LIVE_LLM = os.environ.get("NEXUS_LIVE_LLM", "").lower() in (
    "1",
    "true",
    "yes",
) and bool(os.environ.get("ANTHROPIC_API_KEY"))


class _NoFallback:
    """Fail the test if any agent logged a `degraded` WARNING (i.e. Claude was not actually used)."""

    _LOGGERS = (
        "nexus.agents.classifier",
        "nexus.agents.drafting",
        "nexus.agents.validation",
    )

    def __init__(self):
        self.records = []
        self.handler = logging.Handler()
        self.handler.emit = lambda record: self.records.append(record)

    def __enter__(self):
        for name in self._LOGGERS:
            logging.getLogger(name).addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        for name in self._LOGGERS:
            logging.getLogger(name).removeHandler(self.handler)

    def degraded(self):
        return [
            getattr(r, "payload", {})
            for r in self.records
            if getattr(r, "payload", {}).get("degraded")
        ]


@pytest.mark.asyncio
async def test_tc151_live_list_returning_tools_decode_to_lists():
    """TC-151 | Live MCP | client._extract_result | over stdio, get_linked_accounts / get_transaction_history come back as lists."""
    async with NexusMCPClient() as client:
        linked = await client.call_tool(
            "banking", "get_linked_accounts", {"customer_id": "CUS-20077"}
        )
        assert isinstance(linked, list) and {
            a["masked_account_id"] for a in linked
        } == {"****0077", "****0078"}
        txns = await client.call_tool(
            "banking",
            "get_transaction_history",
            {"account_id": "ACC-20077", "customer_id": "CUS-20077", "limit": 2},
        )
        assert isinstance(txns, list) and len(txns) == 2


@pytest.mark.asyncio
async def test_tc152_live_error_mapping_unknown_tool_and_ownership():
    """TC-152 | Live MCP | client.call_tool | unknown tool -> MCPToolError; ownership refusal / unknown id keep their typed errors across stdio."""
    async with NexusMCPClient() as client:
        with pytest.raises(MCPToolError):
            await client.call_tool("banking", "no_such_tool", {})
        with pytest.raises(UnauthorizedFieldAccessError) as info:
            await client.call_tool(
                "banking",
                "get_account_summary",
                {"account_id": "ACC-20077", "customer_id": "CUS-30012"},
            )
        assert "ACC-20077" not in str(info.value)
        # Unknown account: refused exactly like a foreign one (existence not revealed).
        with pytest.raises(UnauthorizedFieldAccessError):
            await client.call_tool(
                "banking",
                "get_account_summary",
                {"account_id": "ACC-99999", "customer_id": "CUS-20077"},
            )
        with pytest.raises(InvalidIdentifierError):
            await client.call_tool(
                "banking",
                "get_account_summary",
                {"account_id": "ACC-1", "customer_id": "CUS-20077"},
            )
        # customer_id is mandatory over stdio too: the ownership gate cannot be skipped by omission.
        with pytest.raises(
            (MCPToolError, UnauthorizedFieldAccessError, InvalidIdentifierError)
        ):
            await client.call_tool(
                "banking", "get_account_summary", {"account_id": "ACC-20077"}
            )
        with pytest.raises(MCPServerUnavailableError):
            await client.connect("not_a_server")


@pytest.mark.asyncio
async def test_tc153_live_knowledgebase_resource_and_drafting_prompt():
    """TC-153 | Live MCP | resources/prompts | knowledgebase excerpt resource and drafting prompt round-trip over stdio."""
    async with NexusMCPClient() as client:
        excerpt = await client.read_resource(
            "concierge_ops", "knowledgebase://KB-001/excerpt"
        )
        assert (
            excerpt["document_id"] == "KB-001"
            and "Life insurance" in excerpt["excerpt"]
        )
        text = await client.get_prompt(
            "concierge_ops",
            "response_drafting_prompt",
            {"classified_intent": "auto_debit", "retrieved_context_summary": "ctx"},
        )
        assert "Drafting Agent" in text


def test_tc154_persistent_client_times_out_instead_of_hanging(monkeypatch):
    """TC-154 | Live MCP | client._PersistentClient | a stalled MCP call raises MCPServerUnavailableError after the configured timeout."""
    from config import settings

    monkeypatch.setattr(settings, "MCP_CALL_TIMEOUT_SECONDS", 0.3)
    pc = _PersistentClient()
    try:
        pc._ensure_started()
        with pytest.raises(MCPServerUnavailableError):
            pc._submit(lambda c: asyncio.sleep(5))
    finally:
        pc.close()


@pytest.mark.asyncio
async def test_tc155_live_dead_session_is_evicted_and_reconnected():
    """TC-155 | Live MCP | client.NexusMCPClient | a failing session is dropped so the next call reconnects instead of failing forever."""

    class _DeadSession:
        async def call_tool(self, *a, **k):
            raise ConnectionError("pipe closed")

    async with NexusMCPClient() as client:
        client._sessions["banking"] = (
            _DeadSession()
        )  # simulate a crashed server process
        with pytest.raises(MCPServerUnavailableError):
            await client.call_tool(
                "banking",
                "get_account_summary",
                {"account_id": "ACC-20077", "customer_id": "CUS-20077"},
            )
        assert "banking" not in client._sessions
        result = await client.call_tool(
            "banking",
            "get_account_summary",
            {"account_id": "ACC-20077", "customer_id": "CUS-20077"},
        )
        assert result["masked_account_id"] == "****0077"


def test_tc155b_live_end_to_end_over_stdio_banking_without_account_id():
    """TC-155b | Live MCP | orchestrator over real stdio | a banking request with no account id resolves via get_linked_accounts (production path)."""
    from orchestrator import process_request

    try:
        result = process_request("CUS-20077", "What is my savings account status?")
    finally:
        shutdown_mcp_client()
    assert result.state == "COMPLETED", result.error
    assert {
        f.value
        for f in result.grounded_context.structured_facts
        if f.field == "masked_account_id"
    } == {"****0077", "****0078"}


# ---------------------------------------------------------------- opt-in live LLM


@pytest.mark.skipif(
    not _LIVE_LLM,
    reason="BLOCKED: set NEXUS_LIVE_LLM=1 with ANTHROPIC_API_KEY to run live LLM tests",
)
def test_tc156_live_llm_classifier_showcase_and_hardship():
    """TC-156 | Live LLM | agents.classifier | Claude classifies the showcase as cross_product and hardship as financial_hardship."""
    from agents.classifier import classify

    with _NoFallback() as watch:
        showcase = classify(
            "Can I set up auto-debit for my insurance premium from my savings account?",
            "CUS-20077",
        )
        hardship = classify(
            "I lost my job and I'm struggling to pay my premium.", "CUS-20077"
        )
    assert watch.degraded() == [], watch.degraded()
    assert (
        showcase.product_line == "cross_product"
        and showcase.escalation_category == "none"
    )
    assert (
        showcase.request_type != "general_inquiry"
    )  # the rule-based placeholder; Claude names the intent
    assert hardship.escalation_category == "financial_hardship"


@pytest.mark.skipif(
    not _LIVE_LLM,
    reason="BLOCKED: set NEXUS_LIVE_LLM=1 with ANTHROPIC_API_KEY to run live LLM tests",
)
def test_tc157_live_llm_showcase_resolves_without_leaking_ids(monkeypatch):
    """TC-157 | Live LLM | orchestrator | with Claude drafting/validating, the showcase resolves and the message has no raw ids."""
    from mcp_servers.in_process import call_tool_in_process
    from orchestrator import process_request

    monkeypatch.setattr("retrieval.hybrid.call_tool_sync", call_tool_in_process)
    monkeypatch.setattr("agents.escalation.call_tool_sync", call_tool_in_process)
    monkeypatch.setattr("orchestrator.call_tool_sync", call_tool_in_process)
    with _NoFallback() as watch:
        result = process_request(
            "CUS-20077",
            "Can I set up auto-debit for my insurance premium POL-IN-30091 from my savings "
            "account ACC-20077, and is auto-debit actually covered under my policy's payment terms?",
        )
    assert watch.degraded() == [], watch.degraded()
    assert result.state == "COMPLETED", result.error
    assert result.escalated is False, result.escalation_reason
    assert "ACC-20077" not in result.message and "POL-IN-30091" not in result.message


@pytest.mark.skipif(
    not _LIVE_LLM,
    reason="BLOCKED: set NEXUS_LIVE_LLM=1 with ANTHROPIC_API_KEY to run live LLM tests",
)
def test_tc158_live_llm_validation_returns_schema_conformant_result():
    """TC-158 | Live LLM | agents.validation | Claude's validation output parses into ValidationResult with bounded confidence."""
    from agents.validation import validate_draft
    from schemas.intake import IntakeRequest
    from schemas.retrieval import GroundedContext, StructuredFact

    intake = IntakeRequest(
        customer_id="CUS-20077",
        product_line="banking",
        request_type="x",
        urgency="routine",
        customer_stated_intent="status?",
        escalation_category="none",
    )
    ctx = GroundedContext(
        structured_facts=[
            StructuredFact(source="banking_server", field="status", value="active")
        ]
    )
    with _NoFallback() as watch:
        result = validate_draft(intake, "Your account is active.", ctx)
    assert watch.degraded() == [], watch.degraded()
    assert 0.0 <= result.confidence <= 1.0 and isinstance(result.issues, list)
