import os
import tempfile

import pytest

_tmp_dir = tempfile.mkdtemp(prefix="nexus_test_")
os.environ["DATABASE_PATH"] = os.path.join(_tmp_dir, "meridian_test.db")
os.environ["CHROMA_PATH"] = os.path.join(_tmp_dir, "chroma_test")
os.environ["LOG_DIR"] = os.path.join(_tmp_dir, "logs")
# The observability tests read DEBUG-level ENTER/EXIT events; a developer's LOG_LEVEL must not change that.
os.environ["LOG_LEVEL"] = "DEBUG"
# Pin the tunables the assertions are written against so a developer's .env cannot skew results.
os.environ["RETRIEVAL_TOP_K"] = "4"
os.environ["CONFIDENCE_THRESHOLD"] = "0.75"
os.environ["MAX_INPUT_LENGTH"] = "4000"
# Use a cached embedding model if present, but never block the suite on a network download.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# The suite is deterministic by default: the Classifier/Drafting/Validation agents use their
# rule-based paths. Live Claude calls are opt-in (NEXUS_LIVE_LLM=1) so a normal `pytest` run is
# repeatable, free, and does not depend on network access. load_dotenv() never overrides an
# existing environment variable, so clearing the key here takes precedence over .env.
if os.environ.get("NEXUS_LIVE_LLM", "").lower() not in ("1", "true", "yes"):
    os.environ["ANTHROPIC_API_KEY"] = ""
# The orchestration/prompt/rate-limit toggles are pinned so a developer's .env cannot change
# which code path the assertions exercise (each mode has its own explicit tests).
os.environ.setdefault("NEXUS_ORCHESTRATION", "crewai_flow")
os.environ["NEXUS_MCP_PROMPTS"] = "0"
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"
os.environ["RATE_LIMIT_GLOBAL_PER_MINUTE"] = "0"
os.environ["MCP_PREWARM"] = "0"

from guardrails import scrub_secrets  # noqa: E402
from seed_data import seed  # noqa: E402


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Secret hygiene for test artefacts (junit XML, console, CI logs).

    A failing assertion prints the values it compared, and pytest captures stdout/stderr/log
    output of the test. Before any of that is rendered into a report, every API-key shape and
    the configured key value are replaced with a placeholder, so a test run can never leak the
    key into reports/ again (the TC-097 incident).
    """
    outcome = yield
    report = outcome.get_result()
    if report.longrepr is not None:
        text = str(report.longrepr)
        cleaned = scrub_secrets(text)
        if cleaned != text:
            report.longrepr = cleaned
    report.sections = [
        (title, scrub_secrets(content)) for title, content in report.sections
    ]


@pytest.fixture
def rule_based_agents(monkeypatch):
    """Pin the Classifier/Drafting/Validation agents to their deterministic path.

    For tests whose assertions ARE the rule-based behaviour (exact scores 0.92/0.6/0.55, the
    whitelisted draft wording, the no-LLM latency budget). In `NEXUS_LIVE_LLM=1` runs every other
    test still exercises Claude; the live-only behaviour is asserted in tests/test_audit_live.py.
    """
    from agents import anthropic_client

    monkeypatch.setattr(anthropic_client, "is_configured", lambda: False)


@pytest.fixture(scope="session", autouse=True)
def _seeded_db():
    seed()
    yield
