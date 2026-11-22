"""Live MCP verification (spec §47): real FastMCP server started as an independent stdio
subprocess, with a real ClientSession performing tool/resource/prompt round trips."""

import pytest

from mcp_servers.client import NexusMCPClient

ALL_SERVERS = ["banking", "insurance", "wealth", "concierge_ops"]

EXPECTED_RESOURCE_URIS = {
    "account://{account_id}/summary",
    "policy://{policy_id}/summary",
    "customer://{customer_id}/profile",
    "knowledgebase://{document_id}/excerpt",
}


@pytest.mark.asyncio
async def test_live_registration_counts():
    """Spec Definition of Done: 13 tools, 4 resources, 2 prompts across four live servers."""
    tools: list[str] = []
    resources: set[str] = set()
    prompts: list[str] = []

    async with NexusMCPClient() as client:
        for name in ALL_SERVERS:
            session = await client.connect(name)
            tools += [t.name for t in (await session.list_tools()).tools]
            templates = (await session.list_resource_templates()).resource_templates
            resources |= {t.uri_template for t in templates}
            resources |= {
                str(r.uri) for r in (await session.list_resources()).resources
            }
            prompts += [p.name for p in (await session.list_prompts()).prompts]

    assert len(tools) == 13, f"expected 13 tools, got {len(tools)}: {sorted(tools)}"
    assert len(set(tools)) == 13, "tool names must be unique"
    assert resources == EXPECTED_RESOURCE_URIS
    assert sorted(prompts) == [
        "request_classification_prompt",
        "response_drafting_prompt",
    ]


@pytest.mark.asyncio
async def test_live_banking_server_tool_roundtrip():
    async with NexusMCPClient() as client:
        result = await client.call_tool(
            "banking",
            "get_account_summary",
            {"account_id": "ACC-20077", "customer_id": "CUS-20077"},
        )
        assert result["masked_account_id"] == "****0077"


@pytest.mark.asyncio
async def test_live_insurance_server_resource_roundtrip():
    async with NexusMCPClient() as client:
        result = await client.read_resource(
            "insurance", "policy://POL-IN-30091/summary"
        )
        assert result["masked_policy_id"] == "****0091"


@pytest.mark.asyncio
async def test_live_concierge_ops_prompt_roundtrip():
    async with NexusMCPClient() as client:
        text = await client.get_prompt(
            "concierge_ops",
            "request_classification_prompt",
            {"customer_message": "Hello, can I check my balance?"},
        )
        assert "Classifier" in text


@pytest.mark.asyncio
async def test_live_wealth_server_tool_roundtrip():
    async with NexusMCPClient() as client:
        result = await client.call_tool(
            "wealth",
            "check_product_suitability",
            {"product_id": "PROD-EQ-01", "risk_profile": "high"},
        )
        assert result["suitable"] is True
