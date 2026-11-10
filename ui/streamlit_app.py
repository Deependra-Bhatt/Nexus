"""Streamlit UI (spec §7). The only customer-facing entry point; no business logic here.

While a request runs, the page shows which phase is active: the request is processed on a worker
thread and every progress event (orchestrator.process_request(on_progress=...), see progress.py)
is drained on the script thread to redraw a live pipeline rail -- guardrails, intake, retrieval,
agents, MCP, outcome -- plus the five-agent stepper and the MCP calls being made.
"""

import html
import queue
import re
import sys
import threading
import time
from pathlib import Path

import streamlit as st

# `streamlit run ui/streamlit_app.py` executes this file as a plain script, so the project root
# is not on sys.path and a relative import would fail. Put the root first, then import.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import settings  # noqa: E402
from guardrails import scrub_identifiers  # noqa: E402
from orchestrator import STATE_INFO, escalation_reference, process_request  # noqa: E402

_GENERIC_ERROR = (
    "We could not process your request safely. Please try again or contact support."
)

# Lanes of the pipeline rail, in the order a request crosses them.
_LANES = [
    ("guardrails", "Guardrails", "Sanitise input, screen for injection, mask PII"),
    ("intake", "Intake", "Structured extraction, schema gate, customer check"),
    ("retrieval", "Retrieval", "Live records and knowledge base, reconciled"),
    ("agents", "Agents", "Classifier, Retriever, Drafting, Validation, Escalation"),
    ("mcp", "MCP servers", "Banking, insurance, wealth, concierge ops"),
    ("outcome", "Outcome", "Answer delivered or handed to a specialist"),
]
_AGENT_ROLES = [
    "Classifier",
    "Retriever",
    "Drafting Agent",
    "Validation Agent",
    "Escalation Agent",
]
_STATUS_WORDS = {
    "pending": "Waiting",
    "active": "Running",
    "done": "Done",
    "skipped": "Skipped",
    "error": "Stopped",
}

_CSS = """
<style>
.nx-rail{--ink:#1B2A41;--done:#2F6B4F;--active:#B7791F;--error:#9B2C2C;--pending:#8A96A8;--paper:#F7F8FA;
  font-family:"Segoe UI","Helvetica Neue",Arial,sans-serif;color:var(--ink);background:var(--paper);
  border:1px solid #DDE2EA;border-radius:6px;padding:14px 14px 10px;margin:4px 0 12px}
.nx-now{font-size:1.02rem;line-height:1.45;margin:0 0 12px}
.nx-now b{font-weight:600}
.nx-lanes{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px;list-style:none;margin:0;padding:0;counter-reset:lane}
.nx-lane{position:relative;padding:8px 8px 9px;border-top:4px solid var(--pending);background:#fff;min-height:84px}
.nx-lane::before{counter-increment:lane;content:counter(lane);font-size:.72rem;color:var(--pending)}
.nx-lane h4{font-size:.88rem;margin:2px 0 3px;font-weight:600;color:var(--ink)}
.nx-lane p{font-size:.72rem;line-height:1.3;margin:0;color:#4A5568}
.nx-lane .nx-st{display:block;font-size:.72rem;margin-top:5px;font-weight:600}
.nx-lane.done{border-top-color:var(--done)} .nx-lane.done .nx-st{color:var(--done)}
.nx-lane.active{border-top-color:var(--active);box-shadow:inset 0 0 0 1px var(--active)}
.nx-lane.active .nx-st{color:var(--active)}
.nx-lane.error{border-top-color:var(--error)} .nx-lane.error .nx-st{color:var(--error)}
.nx-lane.skipped{border-top-style:dashed} .nx-lane.skipped .nx-st{color:var(--pending)}
.nx-lane.pending .nx-st{color:var(--pending)}
@keyframes nxpulse{0%,100%{box-shadow:inset 0 0 0 1px var(--active)}50%{box-shadow:inset 0 0 0 3px var(--active)}}
.nx-lane.active.live{animation:nxpulse 1.2s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.nx-lane.active.live{animation:none}}
.nx-agents{display:flex;flex-wrap:wrap;gap:4px;margin:12px 0 4px;padding:0;list-style:none;font-size:.8rem}
.nx-agents li{padding:3px 8px;border:1px solid #CBD2DC;border-radius:3px;background:#fff}
.nx-agents li.done{border-color:var(--done);color:var(--done)}
.nx-agents li.active{border-color:var(--active);color:var(--active);font-weight:600}
.nx-agents li.skipped{color:var(--pending);text-decoration:line-through}
.nx-agents li.error{border-color:var(--error);color:var(--error)}
.nx-calls{font-size:.78rem;color:#4A5568;margin:6px 0 0;padding-left:18px}
.nx-calls li{margin:1px 0}
.nx-calls .err{color:var(--error)}
.nx-table{width:100%;border-collapse:collapse;font-size:.78rem}
.nx-table th,.nx-table td{text-align:left;padding:3px 6px;border-bottom:1px solid #E3E7EE;vertical-align:top}
.nx-table td.t{white-space:nowrap;color:#4A5568;font-variant-numeric:tabular-nums}
@media (max-width:760px){.nx-lanes{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
"""


def _as_plain_text(text: str) -> str:
    """Keep masked identifiers such as ****0077 and snake_case values literal under Markdown.

    Runs of three or more asterisks are masks (never emphasis) and underscores inside words
    (life_insurance) must not italicise; ordinary prose and short emphasis are left alone.
    """
    text = re.sub(r"\*{3,}", lambda m: "\\*" * len(m.group(0)), text)
    text = re.sub(r"(?<=\w)_(?=\w)", "\\_", text)
    return text.replace("`", "\\`")


def _esc(text) -> str:
    return html.escape(scrub_identifiers(str(text or "")))


# ------------------------------------------------------------------------------ pipeline state
def _pipeline_state(events: list[dict], running: bool, final_state: str | None) -> dict:
    """Derive lane / agent statuses and the "now" sentence from the progress events."""
    lanes = {key: "pending" for key, _, _ in _LANES}
    agents = {role: "pending" for role in _AGENT_ROLES}
    open_mcp: dict[str, dict] = {}
    current_phase = None
    for event in events:
        layer, status = event.get("layer"), event.get("status")
        if layer in lanes and lanes[layer] != "error":
            lanes[layer] = (
                "error"
                if status == "error" and layer not in ("mcp", "agents")
                else "done"
            )
        role = event.get("role")
        if (
            layer == "agents"
            and role in agents
            and status in ("start", "done", "skipped", "error")
        ):
            agents[role] = {"start": "active"}.get(status, status)
        if layer == "mcp":
            label = event.get("label", "")
            if status == "start":
                open_mcp[label] = event
            else:
                open_mcp.pop(label, None)
        if status == "phase":
            current_phase = event

    if any(status == "error" for status in agents.values()):
        lanes["agents"] = "error"
    if running:
        if current_phase is not None and current_phase.get("layer") in lanes:
            lanes[current_phase["layer"]] = "active"
        if any(status == "active" for status in agents.values()):
            lanes["agents"] = "active" if lanes["agents"] != "error" else "error"
        if open_mcp:
            lanes["mcp"] = "active"
    else:
        for key, status in lanes.items():
            if status == "pending":
                lanes[key] = "skipped"
        lanes["outcome"] = "error" if final_state == "ERROR" else "done"
        if final_state == "ERROR":
            # Attribute the stop to the lane whose phase was running when it happened (e.g. the
            # intake gate rejecting an unknown customer), not to the outcome lane alone.
            phases = [
                e
                for e in events
                if e.get("status") == "phase" and e.get("phase") != "ERROR"
            ]
            if phases and phases[-1].get("layer") in lanes:
                lanes[phases[-1]["layer"]] = "error"
            # MCP is only "stopped" for a transport/tool outage; a typed refusal (unknown id,
            # ownership) means the server answered correctly.
            if any(
                e.get("layer") == "mcp"
                and e.get("status") == "error"
                and e.get("detail") in ("MCPServerUnavailableError", "MCPToolError")
                for e in events
            ):
                lanes["mcp"] = "error"
        for role, status in agents.items():
            if status in ("pending", "active"):
                agents[role] = "skipped"

    if running and open_mcp:
        now = f"Calling MCP server: <b>{_esc(next(reversed(open_mcp)))}</b>"
    elif running and current_phase is not None:
        now = f"Now: <b>{_esc(current_phase.get('label'))}</b>"
    elif running:
        now = "Now: <b>starting</b>"
    elif final_state == "ERROR":
        now = "Finished: <b>stopped safely before an answer was produced</b>"
    elif any(e.get("phase") == "HUMAN_HANDOFF" for e in events):
        now = f"Finished: <b>{_esc(STATE_INFO['HUMAN_HANDOFF'][1].lower())}</b>"
    else:
        now = "Finished: <b>answer checked, filtered and delivered</b>"
    return {"lanes": lanes, "agents": agents, "now": now}


def _render_pipeline(
    events: list[dict], running: bool, final_state: str | None = None
) -> str:
    state = _pipeline_state(events, running, final_state)
    lanes_html = []
    for key, title, blurb in _LANES:
        status = state["lanes"][key]
        live = " live" if running and status == "active" else ""
        current = ' aria-current="step"' if status == "active" else ""
        lanes_html.append(
            f'<li class="nx-lane {status}{live}"{current}><h4>{title}</h4><p>{blurb}</p>'
            f'<span class="nx-st">{_STATUS_WORDS[status]}</span></li>'
        )
    agent_html = "".join(
        f'<li class="{status}" title="{_STATUS_WORDS[status]}">{_esc(role)}</li>'
        for role, status in state["agents"].items()
    )
    calls = [
        e
        for e in events
        if e.get("layer") == "mcp" and e.get("status") in ("done", "error")
    ][-6:]
    calls_html = "".join(
        f'<li class="{"err" if e["status"] == "error" else ""}">{_esc(e["label"])}'
        f' ({_esc(e.get("transport", "stdio"))}, {int(e.get("duration_ms") or 0)} ms'
        f'{", " + _esc(e.get("detail")) if e["status"] == "error" else ""})</li>'
        for e in calls
    )
    calls_block = (
        f'<ul class="nx-calls" aria-label="Recent MCP calls">{calls_html}</ul>'
        if calls_html
        else ""
    )
    return (
        f'<div class="nx-rail" role="status" aria-live="polite">'
        f'<p class="nx-now">{state["now"]}</p>'
        f'<ol class="nx-lanes">{"".join(lanes_html)}</ol>'
        f'<ul class="nx-agents" aria-label="Agent steps">{agent_html}</ul>'
        f"{calls_block}</div>"
    )


def _render_timeline_table(events: list[dict]) -> str:
    rows = "".join(
        f'<tr><td class="t">{int(e.get("t_ms", 0))} ms</td><td>{_esc(e.get("layer"))}</td>'
        f'<td>{_esc(e.get("status"))}</td><td>{_esc(e.get("label"))}</td><td>{_esc(e.get("detail"))}</td></tr>'
        for e in events
    )
    return (
        '<table class="nx-table"><thead><tr><th>Time</th><th>Layer</th><th>Status</th><th>Step</th>'
        f"<th>Detail</th></tr></thead><tbody>{rows}</tbody></table>"
    )


def _run_with_live_progress(customer_id: str, message: str, slot):
    """Run the request on a worker thread and redraw the pipeline rail as events arrive."""
    events_q: queue.Queue = queue.Queue()
    holder: dict = {}

    def _worker():
        try:
            holder["result"] = process_request(
                customer_id=customer_id, message=message, on_progress=events_q.put
            )
        except (
            Exception
        ) as exc:  # process_request never raises by design; belt and braces
            holder["error"] = exc

    worker = threading.Thread(target=_worker, name="nexus-request", daemon=True)
    worker.start()
    events: list[dict] = []
    slot.markdown(_render_pipeline(events, running=True), unsafe_allow_html=True)
    while worker.is_alive() or not events_q.empty():
        changed = False
        while True:
            try:
                events.append(events_q.get_nowait())
                changed = True
            except queue.Empty:
                break
        if changed:
            slot.markdown(
                _render_pipeline(events, running=True), unsafe_allow_html=True
            )
        time.sleep(0.08)
    worker.join()
    return holder.get("result"), events


# ------------------------------------------------------------------------------ background start
@st.cache_resource(show_spinner=False)
def _prewarm_mcp_servers() -> bool:
    """Start the four MCP server processes once per UI process, in parallel and in the background,
    so the page renders immediately and the first request does not pay four cold starts.
    """
    if not settings.MCP_PREWARM:
        return False

    def _warm():
        try:
            from mcp_servers.client import warm_up_mcp_servers

            warm_up_mcp_servers()
        except (
            Exception
        ):  # pre-warming is an optimisation; requests start servers lazily anyway
            pass

    threading.Thread(target=_warm, name="nexus-mcp-prewarm", daemon=True).start()
    return True


def _render_sidebar() -> None:
    with st.sidebar:
        st.subheader("System")
        try:
            from agents import anthropic_client

            llm = (
                "Claude (live)"
                if anthropic_client.is_configured()
                else "Rule-based (no API key)"
            )
        except Exception:
            llm = "unknown"
        st.write(f"Agents: {llm}")
        st.write(f"Orchestration: {settings.NEXUS_ORCHESTRATION.replace('_', ' ')}")
        try:
            from mcp_servers.client import running_mcp_servers

            running = running_mcp_servers()
        except Exception:
            running = []
        expected = ["banking", "concierge_ops", "insurance", "wealth"]
        lines = [
            f"{'Running' if name in running else 'Starting on first use'}: {name.replace('_', ' ')}"
            for name in expected
        ]
        st.write("MCP servers (stdio processes):")
        st.caption("\n\n".join(lines))


# ------------------------------------------------------------------------------ page
st.set_page_config(page_title="Nexus — Meridian Financial Concierge", page_icon="💬")
_prewarm_mcp_servers()
st.markdown(_CSS, unsafe_allow_html=True)
st.title("Nexus — Meridian Financial Concierge")
st.caption("Unified financial services concierge for Meridian Financial Group")
_render_sidebar()

with st.form("nexus_request_form"):
    customer_id = st.text_input("Customer ID", placeholder="CUS-20077")
    message = st.text_area(
        "How can we help you today?", placeholder="Describe your request..."
    )
    submitted = st.form_submit_button("Send request")

pipeline_slot = st.empty()

if submitted:
    customer_id = (customer_id or "").strip()
    if not customer_id or not (message or "").strip():
        st.session_state["result"] = None
        st.session_state["timeline"] = []
        st.session_state["form_error"] = (
            "Please provide both a customer ID and a message."
        )
    else:
        # Session binding: one browser session may only query a few distinct customer ids, which
        # (with the orchestrator's rate limits) bounds enumeration of other customers' records.
        seen = st.session_state.setdefault("customer_ids_seen", [])
        if (
            customer_id not in seen
            and len(seen) >= settings.UI_MAX_CUSTOMERS_PER_SESSION
        ):
            st.session_state["result"] = None
            st.session_state["timeline"] = []
            st.session_state["form_error"] = (
                "This session has reached its limit of customer IDs. Please start a new session to continue."
            )
        else:
            if customer_id not in seen:
                seen.append(customer_id)
            st.session_state["form_error"] = None
            result, events = _run_with_live_progress(
                customer_id, message, pipeline_slot
            )
            # Kept in session state so the result survives Streamlit reruns.
            st.session_state["result"] = result
            st.session_state["timeline"] = (
                (getattr(result, "timeline", None) or events) if result else events
            )

if st.session_state.get("form_error"):
    st.error(st.session_state["form_error"])

result = st.session_state.get("result")
if result is not None:
    timeline = st.session_state.get("timeline") or []
    pipeline_slot.markdown(
        _render_pipeline(timeline, running=False, final_state=result.state),
        unsafe_allow_html=True,
    )

    st.subheader("Status")
    st.write(f"Request state: `{result.state}`")

    if result.error:
        st.error(getattr(result, "user_message", None) or _GENERIC_ERROR)
        if result.request_id:
            st.caption(f"Reference: {result.request_id}")
        with st.expander("Technical detail (for support)"):
            # Error class + a short, identifier-scrubbed excerpt; full detail stays in the logs.
            st.code(scrub_identifiers(result.error)[:300])
    elif result.escalated:
        st.warning("This request has been escalated to a specialist.")
        if any(
            flag.startswith("prompt_injection")
            for flag in (getattr(result, "security_flags", None) or [])
        ):
            st.info(
                "Part of your message read like instructions to our system, so it was not processed "
                "automatically. A specialist will review it."
            )
        st.markdown(_as_plain_text(result.message or ""))
        case_ref = escalation_reference(getattr(result, "escalation_id", None))
        if case_ref:
            st.caption(f"Case reference: {case_ref} (request {result.request_id})")
        elif result.request_id:
            st.caption(f"Reference: {result.request_id}")
    else:
        st.success("Request resolved.")
        st.markdown(_as_plain_text(result.message or ""))

    with st.expander("Processing trace"):
        st.write(" → ".join(result.trace))
        if result.escalation_reason:
            # Internal routing detail (e.g. hard_escalation_category:…) stays out of the customer view.
            st.caption(f"Escalation reason: {result.escalation_reason}")
        st.caption(
            f"Orchestration: {getattr(result, 'orchestration', 'direct')} | "
            f"agents: {' → '.join(getattr(result, 'agent_steps', []) or ['—'])}"
        )
        degraded = getattr(result, "degraded", None)
        if degraded:
            # Degraded (rule-based / fallback) processing is visible, never silent.
            st.caption("Degraded mode: " + ", ".join(degraded))
        if getattr(result, "security_flags", None):
            st.caption("Security flags: " + ", ".join(result.security_flags))
        if getattr(result, "notification", None):
            st.caption(f"Handoff notification: {result.notification}")
        if result.validation is not None:
            st.caption(
                f"Validation confidence: {result.validation.confidence:.2f} | "
                f"conflict present: {result.validation.conflict_present}"
            )

    if timeline:
        with st.expander("End-to-end timeline (every layer, every MCP call)"):
            st.markdown(_render_timeline_table(timeline), unsafe_allow_html=True)
