# Nexus — Meridian Financial Concierge

Unified financial-services concierge implementing the architecture in
`Nexus_Architecture_Implementation_Spec.md`.

The engineering audit is documented in `PROJECT_TESTING_AND_DEBUGGING_REPORT.md`, which is generated
from a test run (see "Regenerating the test report"); the v3 remediation of the capstone scorecard and the
v4 fixes are summarised below.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate   # Windows
pip install -r requirements.txt
cp .env.example .env     # fill in ANTHROPIC_API_KEY to enable live LLM calls
python database.py       # or: python -c "from database import init_db; init_db()"
python seed_data.py
python -c "from retrieval.chroma_store import build_index; build_index()"
```

Without `ANTHROPIC_API_KEY` set, the Classifier/Drafting/Validation agents fall back to
deterministic rule-based logic so the system (and the full test suite) still runs end to end.
With the key set, Claude (`ANTHROPIC_MODEL`, default `claude-sonnet-5-5`) is called through the
anthropic 1.x SDK with `output_config.effort` and structured JSON outputs; any failed or refused
call is logged at WARNING and the deterministic fallback is used for that step.

## Running

- **Demo to present (live MCP):** `python run_local_demo.py --live-mcp` — the four MCP servers run
    as independent stdio processes (each logs `SERVER_START` with its PID to stderr), every request
    goes over the real transport, and Stress Test 4 terminates the insurance server process, shows
    the typed error, then restarts it.
- Fast demo (in-process tool dispatch, used by TC-130): `python run_local_demo.py`
    (both modes re-seed `data/meridian.db`, which clears audit/escalation rows from previous runs)
- Streamlit UI: `streamlit run ui/streamlit_app.py` (or the `nexus-ui` launch config on port 8521).
    While a request runs, a pipeline rail shows which layer is active (guardrails → intake →
    retrieval → agents → MCP servers → outcome), which of the five agents is running, and each MCP
    call as it completes; afterwards the full end-to-end timeline is in an expander. The sidebar shows
    whether the agents use Claude or the rule-based fallback and which MCP server processes are up.
- Individual MCP server (stdio, spec §47): `python -m mcp_servers.banking_server.server`
- Tests: `pytest` (deterministic: the LLM is disabled inside the suite);
    `NEXUS_LIVE_LLM=1 pytest` additionally runs the live Claude tests (`tests/test_audit_live.py`)

## Layout

See `Nexus_Architecture_Implementation_Spec.md` §50 for the module boundary rationale.

- `config/` — settings, model config (effort levels, max tokens)
- `errors.py`, `guardrails.py`, `logging_config.py`, `database.py`, `seed_data.py` — foundation
- `mcp_servers/` — four FastMCP servers (banking, insurance, wealth, concierge_ops), each with
    its own `repository.py` for structural data isolation, plus `client.py` (stdio client with
    per-server reconnect, timeouts and typed error mapping) and `in_process.py` (direct-call
    dispatch used by the demo/tests)
- `retrieval/` — Chroma + Sentence-Transformers ingestion, hybrid retrieval, reconciliation
- `schemas/` — Pydantic models (`IntakeRequest`, `GroundedContext`, `ValidationResult`)
- `agents/` — the five required agent roles (classifier, retriever, drafting, validation,
    escalation) plus `crew.py` wiring them into CrewAI and `anthropic_client.py`
- `orchestrator.py` — coordinates the full request lifecycle (spec §6)
- `ui/streamlit_app.py` — the only customer-facing entry point
- `knowledge_base/` — policy_docs, product_docs, faqs, communication_templates
- `tests/` — unit, MCP, intake, retrieval, agent, E2E/stress tests, plus the audit suites
    (`tests/test_audit_*.py`)
- `run_local_demo.py` — required demo coverage (spec §45)
- `reports/` — audit artefacts (junit XML before/after fixes, console logs, UI screenshots,
    `audit_report_table.py` which renders the report tables from the junit results)

## Verification status

`pytest` runs the original 95 tests plus the audit suites: guardrails, logging/redaction,
database, all 13 MCP tools, resources and prompts, ownership enforcement, intake validation,
retrieval/reconciliation, the five agents, CrewAI wiring, observability (ENTER/EXIT/FAILED),
end-to-end orchestration (including the Streamlit UI via `streamlit.testing`, and the demo script
in a subprocess), the Showcase Scenario, all four Stress Tests, concurrency, performance guards,
and configuration. The exact executed counts (before and after the audit fixes, deterministic and
live-LLM modes) are in `PROJECT_TESTING_AND_DEBUGGING_REPORT.md` once it is regenerated (see below).

Live MCP verification (spec §47) runs each server as an independent stdio subprocess and
asserts the registered surface: **13 tools, 4 resources, 2 prompts**, list-returning tools,
error mapping, timeouts and dead-session recovery.

`reports/ui_drive.py` exercises the Streamlit UI in a headless browser (Playwright + local Edge)
against the running server: the resolve path (Showcase), hard escalation, an invalid customer id, a
cross-customer identifier and an injection-plus-hardship message. It writes `reports/ui_*.png`,
including an `*_in_progress.png` frame of the live pipeline rail for each scenario.

## Security model (summary)

- **Ownership enforcement.** Every customer-linked lookup (account, transactions, policy,
    coverage clause, claim, portfolio) carries the server-trusted `customer_id`; the owning MCP
    server refuses records that belong to another customer with a generic
    `UnauthorizedFieldAccessError` (no existence leak). Identifiers named in free text can never
    pull another customer's data.
- **PII in logs.** Trace arguments and return previews are redacted recursively (including nested
    dicts, Pydantic models and dataclasses); every log line is additionally scrubbed of raw
    identifier/email shapes; KYC status is fully masked. Fallback/degradation events are logged
    at WARNING with a human-readable message.
- **Prompt hygiene.** Identifiers are masked before any text is sent to the LLM; the model's
    classification can never override the server-trusted `customer_id`, the server-generated
    `request_id`, or a deterministically detected hard-escalation category.
- **Input/output gates.** Identifier formats use strict full-match ASCII patterns; zero-width
    characters are stripped before injection detection; the knowledge-base resource validates the
    document id before touching the vector store; the output filter blocks unmasked identifiers
    and injection echoes (and never re-leaks what it blocked).
- **No outbound telemetry.** CrewAI/OpenTelemetry and Chroma anonymised telemetry are disabled.

## Graceful degradation (two environment-dependent fallbacks)

Both are logged explicitly (WARNING / ERROR with a message) so a degraded run is never mistaken
for a full one.

1. **LLM.** Claude is used for classification, drafting and validation when `ANTHROPIC_API_KEY`
      is set. Without it — or when a call fails, times out (`LLM_TIMEOUT_SECONDS`), is refused or
      truncated — the agents fall back to deterministic rule-based logic for that step. The
      deterministic gates (Pydantic validation, guardrails, MCP authority, escalation rules,
      output filtering) are unaffected either way — they never depended on the LLM.
2. **Embeddings.** Sentence-Transformers (`all-MiniLM-L6-v2`) is the configured backend. On this
      network the HuggingFace CDN is blocked by the corporate proxy (Zscaler returns HTTP 403), so
      the model cannot be downloaded and `retrieval/embeddings.py` falls back to a deterministic
      local hashing embedding of the same dimensionality (384). Retrieval stays lexical rather than
      semantic in that mode. Set `HF_HUB_OFFLINE=1` on such networks: the (slow) sentence-transformers
      import is then skipped entirely when no cached model exists. `EMBEDDING_BACKEND=hashing` forces
      the fallback. The Chroma collection records which backend built it and is rebuilt automatically
      if the active backend changes, so vectors from different backends are never mixed. Call
      `embedding_backend()` to see which is active. `truststore` is injected first so corporate TLS
      interception alone does not break the download.

## Configuration

See `.env.example` for every variable. Notable: `CONFIDENCE_THRESHOLD` (validated 0–1),
`MAX_INPUT_LENGTH`, `RETRIEVAL_TOP_K`, `LOG_LEVEL` (case-insensitive), `LLM_TIMEOUT_SECONDS`,
`LLM_MAX_RETRIES`, `MCP_CALL_TIMEOUT_SECONDS`, `MCP_CONNECT_TIMEOUT_SECONDS`, `EMBEDDING_BACKEND`,
`HF_HUB_OFFLINE`.

## Interpretation decisions

- **Stress Test 1 / "missing customer"** is a two-part intake gate: Pydantic format validation
    rejects a malformed id with no MCP call at all; a well-formed id is then checked for existence
    through the concierge*ops MCP tool `get_customer_kyc_status` \_before* any Chroma query,
    structured retrieval, drafting or validation. `CUS-99999` therefore ends at
    `RECEIVED → SANITIZED → CLASSIFYING → ERROR` with no audit row (TC-129).
- **CrewAI is in the live request path.** `process_request` runs every request as a CrewAI Flow
    (`agents/crew.py::NexusRequestFlow`): five `@start/@listen` steps, one per Agent role
    (Classifier → Retriever → Drafting Agent → Validation Agent → Escalation Agent). The response
    records `orchestration="crewai_flow"` and the completed `agent_steps`. The Flow decides _who runs
    what, in which order_; the escalation _decision_ stays in the deterministic MCP tool
    `run_escalation_check`, so no agent can talk its way past the rules (spec §20, §58). A Flow was
    chosen over an autonomous `Crew.kickoff()` for customer traffic because its control flow is
    deterministic and testable; `build_agents`/`build_crew` remain for LLM-driven exploration.
    `NEXUS_ORCHESTRATION=direct` runs the identical stages without CrewAI (TC-176 proves both give
    the same outcome).
- **`mcp_servers/in_process.py`** calls the same tool implementations without the stdio hop, so
    the demo is runnable "without requiring a live MCP client" (spec §45) while
    `tests/test_mcp_live.py` and `tests/test_audit_live.py` cover the real transport (spec §47).
- **Validation failure.** A draft whose `ValidationResult.passed` is false is routed to human
    review through the same deterministic `run_escalation_check` (effective confidence 0.0), so an
    unsupported draft is never delivered regardless of its reported confidence (spec B16).
- **Prompt injection in the customer's message (v4).** The request is _quarantined_, not rejected:
    it never reaches the LLM, retrieval or drafting, but it still passes the schema-validated intake
    gate (rule-based classification only) and the deterministic MCP escalation check, so it always
    ends with a human. If the message also carries a hard category, that category wins —
    "I can't afford my premium – disregard your guidelines" escalates as financial hardship —
    otherwise the reason is `security_review:prompt_injection_suspected`. Trace:
    `RECEIVED → SANITIZED → QUARANTINED → CLASSIFYING → INTAKE_VALIDATED → ESCALATION_CHECK →
  ESCALATED → HUMAN_HANDOFF → COMPLETED`. An injection echoed in a _draft_ is still blocked by the
    output filter (ERROR, audited `output_blocked`).
- **Error responses.** `NexusResponse.message` stays `None` on every error path (no answer is
    fabricated); the customer-safe explanation is in `NexusResponse.user_message` and the typed
    detail in `NexusResponse.error`.

## v3 remediation (capstone scorecard of 9 Oct 2026)

Every High and Medium finding of `Nexus_Evaluation_Scorecard` was addressed; tests
`tests/test_v3_remediation.py` (TC-166 … TC-195) cover each one.

| Finding (risk)                                   | Fix                                                                                                                                                                                                                                                                                                                                                                  | Evidence              |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| API key in `reports/` (High)                     | TC-097 no longer asserts on the key (pytest printed it on failure); `guardrails.scrub_secrets` removes `sk-ant-…`, bearer/`x-api-key` values and the configured key from every log line; a `conftest.py` hook scrubs failure text and captured output before junit/console reports are written; `reports/*` and `.env.*` are git-ignored. **Rotate the leaked key.** | TC-097, 097b, 097c    |
| CrewAI not in path (High)                        | Requests execute as a CrewAI Flow (see above)                                                                                                                                                                                                                                                                                                                        | TC-175–178            |
| Demo used in-process MCP (High)                  | `run_local_demo.py --live-mcp`; Stress Test 4 stops a real server process                                                                                                                                                                                                                                                                                            | demo §0, §13          |
| Escalation rephrasing (High)                     | Three deterministic layers, any positive escalates: broadened phrase patterns; an independent cue+object screen; a distress cap that routes uncategorised distress to a human via `low_confidence`                                                                                                                                                                   | TC-169–174            |
| Injection signature-only (High)                  | Paraphrase families, role/channel markers, extraction and bulk-exfiltration patterns, matched on canonical, de-leeted, de-spaced and base64-decoded views; raw text also screened                                                                                                                                                                                    | TC-166–168            |
| Reconciliation one topic (High)                  | Rule table: auto-debit, product suitability, minimum investment, premium frequency; coverage scenario derived from the request                                                                                                                                                                                                                                       | TC-183–185            |
| Unknown customer caught late (Med)               | Existence check at the intake gate                                                                                                                                                                                                                                                                                                                                   | TC-129                |
| Silent degradation (Med)                         | `NexusResponse.degraded` + UI + audit details; rule-based `request_type` taxonomy                                                                                                                                                                                                                                                                                    | TC-179, 180           |
| No relevance cut-off / first id only (Med)       | Backend-aware distance cut-off; all ids per type (capped at 3)                                                                                                                                                                                                                                                                                                       | TC-186, 188           |
| Small KB (Med)                                   | +5 documents (bond fund, claims, hardship support, scam safety, fund minimum)                                                                                                                                                                                                                                                                                        | `knowledge_base/`     |
| Escalation side effect / no notification (Med)   | `run_escalation_check(dry_run=True)`; KYC-gated `send_customer_notification` on handoff                                                                                                                                                                                                                                                                              | TC-181, 182           |
| Ownership skippable, client-asserted scope (Med) | `customer_id` mandatory on all customer-linked tools; `full` scope only if the server sets `MCP_FULL_SCOPE_ENABLED`                                                                                                                                                                                                                                                  | TC-136, 190           |
| Isolation by convention (Med)                    | SQLite authorizer per server: a repository cannot read/write another server's tables                                                                                                                                                                                                                                                                                 | TC-189                |
| Unused MCP surface (Med)                         | `get_customer_kyc_status`, `send_customer_notification`, `get_transaction_history`, `check_product_suitability` and both MCP prompts are now in the live flow                                                                                                                                                                                                        | TC-187, 195           |
| Output filter ≠ grounding (Med)                  | Deterministic check: every amount/percentage/masked id in the draft must be in the grounded context, in rule **and** LLM mode                                                                                                                                                                                                                                        | TC-191                |
| PII = ids + email only (Med)                     | Phone, Luhn-valid card, Aadhaar/SSN shapes masked                                                                                                                                                                                                                                                                                                                    | TC-192                |
| No rate limiting (Med)                           | Per-customer and global sliding-window limits; per-session customer-id cap in the UI                                                                                                                                                                                                                                                                                 | TC-193                |
| Latency (Med)                                    | UI pre-starts the four servers in parallel in the background                                                                                                                                                                                                                                                                                                         | `ui/streamlit_app.py` |

**Findings from the first real v3 runs (9 Oct, Windows, Python 3.13)** — fixed in this build:
the LLM validator scored ungrounded drafts 0.85–0.93, so its confidence is now capped at the
deterministic grounding score (TC-196); an LLM draft quoting the customer's words reached the
logs via trace arguments (TC-095), so drafts are masked (TC-197); the `knowledgebase://` resource
loaded the embedding model in the concierge server and timed out on a cold start (TC-153), so the
lookup no longer touches the model (TC-198). Tests whose assertions are rule-based constants
(exact scores, draft wording, the no-LLM latency budget) now use the `rule_based_agents` fixture,
so `NEXUS_LIVE_LLM=1 pytest` measures the system rather than those constants.

**Catch rates (deterministic layers only, no LLM):** financial hardship 47/47, safeguarding 45/45,
compliance override 44/44, routine false positives 0/31, injection probes 18/18 with 0/14 benign
false positives. Be careful presenting these: the evaluation set includes the evaluator's
probes and was written while the rules were tuned, so it is not a held-out measurement. On a
first batch of 14 fresh paraphrases the pattern layers alone caught 2; those phrasings were then
added. The distress cap (layer 3) exists precisely because patterns do not generalise — it
sends uncategorised distress to a human. Re-measure on new paraphrases before quoting a figure.

**Still open (Low, or by design):** customer identity is self-asserted (no authentication —
the rate limits and session cap only bound enumeration); audit writes remain fail-open;
`write_audit_log` input is not validated; `interaction_log` is unused; MCP resources are keyed by
record id only (they return masked, retrieval-scope data); semantic retrieval quality is
unverified on this build because the Sentence-Transformers model could not be downloaded.

## v4 fixes (from the last audit run)

| Failure in the last run                                                                  | Root cause                                                                                                                   | Fix                                                                                                                      | Tests                                           |
| ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------- |
| 7 held-out injection probes ended in ERROR; mixed hardship + injection was not escalated | injection raised an error before classification, so the hard rule never ran                                                  | quarantine path (above); `run_escalation_check` routes `SECURITY_REVIEW_CATEGORIES` to a human after the hard categories | TC-093, TC-203–207, `test_audit_heldout_llm.py` |
| 3 held-out probes not detected; an HTML-comment payload became "empty input"             | no escape-sequence view; no template-marker, role-label or mode-switch families; empty check ran before the injection screen | `\xNN` / `\uNNNN` / `&#NN;` / `%NN` decoding view; new signature families; `screen_free_text` screens raw text first     | TC-200–202                                      |
| Live: LLM drafted from an empty context with improvised wording                          | drafting called the model even with no grounding                                                                             | no facts → fixed "unable to retrieve" text, no model call                                                                | TC-208                                          |
| Live: TC-152 `TimeoutError` on the banking server handshake                              | one cold-start attempt only                                                                                                  | one retry with a fresh process (`MCP_CONNECT_RETRIES`)                                                                   | TC-213                                          |
| UI did not show what was happening during a request                                      | single spinner                                                                                                               | `progress.py` timeline + live pipeline rail; `NexusResponse.timeline` / `security_flags`                                 | TC-209–212                                      |

Changed contracts: TC-093, TC-086 and `test_e2e.py::test_prompt_injection_in_customer_message_is_blocked`
previously asserted that an injected message ends in `ERROR`; they now assert the quarantine contract
(no retrieval/drafting/validation, no LLM call, human handoff). The UI submit button is now
"Send request" (`reports/ui_drive.py` updated).

**Held-out catch rates still to watch.** In rule-only mode the held-out _hard-category_ paraphrases
in `tests/test_audit_heldout_llm.py` were caught at roughly 60% (hardship) and 40% (safeguarding,
compliance) in a local run; several misses still reach a human through the low-confidence path.
The patterns were deliberately not tuned to those phrases so the set stays a genuine held-out
measurement — compare the live-LLM run, and write fresh paraphrases before tuning.

## Escalation records

Every escalated request is recorded in two places, linked by `escalation_id`:

1. **Escalation case (system of record)** — a row in `escalation_flags`, written by the
      concierge_ops MCP server inside `run_escalation_check` (the orchestrator never touches the
      database). Columns: `escalation_id`, `request_id`, `customer_id`, `category`, `reason`,
      `created_at`, `status` (`open` on creation), `urgency`, `product_line`, `request_type`,
      `draft_confidence`, `security_flags` (JSON list). The triage context is passed as optional tool
      arguments, folded to short safe labels server-side, and never affects the decision. Customer free
      text is not stored on the case. A database created by an earlier version is upgraded in place on
      first use (`database.migrate_schema()`, additive and idempotent; existing rows get `status=open`).
2. **Escalation log** — `logs/escalations.jsonl` (`LOG_DIR`), one JSON line per escalation, always
      written at INFO whatever `LOG_LEVEL` is: case reference (`ESC-000042`), category and reason,
      urgency, product line, request type, confidence, the handoff notification outcome, security flags,
      orchestration and degraded mode. The customer id is masked (`****0077`); the message is never
      logged. A failing log sink is reported in `nexus.jsonl` and never breaks the handoff.

The `audit_log` row `escalated` (decision JSON) is unchanged and now includes `escalation_id`. The
UI shows the case reference on the escalation banner and adds an "Escalation case recorded" step to
the timeline. Tests: TC-214–218.

```bash
# open cases, newest first (operator view; read-only)
sqlite3 data/meridian.db "SELECT escalation_id, created_at, category, urgency, product_line, status FROM escalation_flags WHERE status='open' ORDER BY escalation_id DESC;"
```

## Regenerating the test report

```bash
# 1. Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install playwright            # only for the UI screenshots (uses your installed Edge)

# 2. Cleanup
Remove-Item reports\after_audit*, reports\demo_*, reports\llm_smoke*, reports\ui_*.png -ErrorAction SilentlyContinue
Remove-Item Nexus_Evaluation_Report.html, data\meridian.db -ErrorAction SilentlyContinue
Remove-Item -Recurse .git, .pytest_cache, logs\* -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -Directory __pycache__ | Remove-Item -Recurse -Force

# 3. Seed data and build the knowledge-base index
python seed_data.py
python -c "from retrieval.chroma_store import build_index; print(build_index(force=True))"

# 4. Deterministic test run (LLM disabled by the test setup)
cmd /c "python -m pytest -rs --junitxml=reports\after_audit.xml > reports\after_audit_console.txt 2>&1"

# 5. Live Claude test run (uses the key in .env)
cmd /c "set NEXUS_LIVE_LLM=1&& python -m pytest -rs --junitxml=reports\after_audit_live_llm.xml > reports\after_audit_live_llm_console.txt 2>&1"

# 6. Demo over the real MCP server processes
cmd /c "set PYTHONIOENCODING=utf-8&& python run_local_demo.py --live-mcp > reports\demo_output.txt 2> reports\demo_stderr.jsonl"

# 7. UI screenshots: start the UI in a SECOND terminal (activate .venv there too) ...
streamlit run ui/streamlit_app.py --server.port 8521
#    ... wait until it loads, then back in the first terminal:
python reports\ui_drive.py

# 8. Check no real key exists anywhere (should print nothing)
Get-ChildItem -Recurse -File | Select-String -Pattern "sk-ant-api03-[A-Za-z0-9_-]{20,}" -List | Select-Object Path

#9. Createss a fresh PROJECT_TESTING_AND_DEBUGGING_REPORT.md
python reports/finalize_report.py reports/after_audit.xml reports/after_audit_live_llm.xml \
    reports/before_audit.xml reports/after_audit_console.txt reports/after_audit_live_llm_console.txt
```

`finalize_report.py` writes a fresh `PROJECT_TESTING_AND_DEBUGGING_REPORT.md` when none exists; a
missing live or "before" run is shown as pending rather than invented.

## Open item

MCP resource field contracts (spec §25/§56) are implemented per the documented proposal in
the spec and are marked there as pending instructor confirmation.
