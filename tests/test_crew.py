"""Verify the five required CrewAI agents exist and are wired in the required sequence (spec §15)."""

from agents.crew import build_agents, build_crew

EXPECTED_SEQUENCE = [
    "Classifier",
    "Retriever",
    "Drafting Agent",
    "Validation Agent",
    "Escalation Agent",
]


def test_five_agents_exist():
    agents = build_agents()
    assert len(agents) == 5
    assert {a.role for a in agents.values()} == set(EXPECTED_SEQUENCE)


def test_each_agent_has_its_tool():
    agents = build_agents()
    tool_names = {k: [t.name for t in a.tools] for k, a in agents.items()}
    assert tool_names["classifier"] == ["classify_request"]
    assert tool_names["retriever"] == ["retrieve_grounded_context"]
    assert tool_names["drafter"] == ["draft_customer_response"]
    assert tool_names["validator"] == ["validate_draft_response"]
    assert tool_names["escalation"] == ["check_escalation"]


def test_crew_task_order_matches_required_sequence():
    agents = build_agents()
    crew = build_crew(agents, "Can I set up auto-debit for my premium?", "CUS-20077")
    assert [t.agent.role for t in crew.tasks] == EXPECTED_SEQUENCE
    assert len(crew.agents) == 5


def test_agents_cannot_delegate():
    """Delegation would let an agent bypass its own deterministic gate."""
    agents = build_agents()
    assert all(a.allow_delegation is False for a in agents.values())
