"""Nexus Orchestrator (spec §6, §50): coordinates guardrails, intake, retrieval, agents, MCP,
and output filtering. The orchestrator never accesses backend data directly -- only via MCP
(Invariant 2) -- and never fabricates an answer when a required backend is unavailable
(Invariant 8).
"""

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import guardrails
import progress
from agents import anthropic_client, degradation
from agents.classifier import classify
from agents.drafting import draft_response
from agents.escalation import check_escalation
from agents.retriever import retrieve_grounded_context
from agents.validation import validate_draft
from config import settings
from errors import (
    EscalationError,
    IntakeValidationError,
    InvalidIdentifierError,
    InvalidInputError,
    MCPServerUnavailableError,
    MCPToolError,
    NexusError,
    NotificationError,
    PromptInjectionError,
    RateLimitedError,
    RetrievalError,
    UnauthorizedFieldAccessError,
)
from logging_config import get_escalation_logger, get_logger, trace
from mcp_servers.client import call_tool_sync
from schemas.intake import IntakeRequest
from schemas.retrieval import GroundedContext
from schemas.validation import ValidationResult

logger = get_logger("nexus.orchestrator")

STATES = [
    "RECEIVED",
    "SANITIZED",
    "QUARANTINED",
    "CLASSIFYING",
    "INTAKE_VALIDATED",
    "RETRIEVING",
    "GROUNDED",
    "DRAFTING",
    "VALIDATING",
    "ESCALATION_CHECK",
    "RESOLVED",
    "ESCALATED",
    "OUTPUT_FILTERED",
    "HUMAN_HANDOFF",
    "COMPLETED",
    "ERROR",
]

# What each state means, and which architecture layer it belongs to. Used for the live progress
# timeline (progress.py) that the UI renders while a request runs, and for the demo debrief.
STATE_INFO: dict[str, tuple[str, str]] = {
    "RECEIVED": ("guardrails", "Request received"),
    "SANITIZED": ("guardrails", "Input sanitised and screened for prompt injection"),
    "QUARANTINED": (
        "guardrails",
        "Prompt-injection signature found: request quarantined (no LLM, no retrieval)",
    ),
    "CLASSIFYING": ("intake", "Classifier extracting structured intake"),
    "INTAKE_VALIDATED": (
        "intake",
        "Intake validated against the schema; customer verified via MCP",
    ),
    "RETRIEVING": (
        "retrieval",
        "Retrieving live records (MCP) and knowledge base (Chroma)",
    ),
    "GROUNDED": (
        "retrieval",
        "Grounded context reconciled (structured data is authoritative)",
    ),
    "DRAFTING": ("agents", "Drafting Agent writing a grounded response"),
    "VALIDATING": ("agents", "Validation Agent checking grounding and confidence"),
    "ESCALATION_CHECK": (
        "agents",
        "Escalation Agent running the deterministic MCP decision",
    ),
    "RESOLVED": ("outcome", "Resolved without escalation"),
    "ESCALATED": ("outcome", "Escalated to a specialist"),
    "OUTPUT_FILTERED": (
        "guardrails",
        "Output filter passed (no raw identifiers, no injection echo)",
    ),
    "HUMAN_HANDOFF": ("outcome", "Handed off to a human specialist"),
    "COMPLETED": ("outcome", "Completed"),
    "ERROR": ("outcome", "Stopped safely with an error"),
}

HANDOFF_MESSAGE = (
    "Thank you for reaching out. Your request requires review by a specialist on our "
    "team, and we have logged it for prompt follow-up."
)

# Customer-safe wording for each error family (spec §7 "display safe error messages", §36).
# `NexusResponse.error` keeps the typed detail for logs/support; this is what the customer sees.
_SAFE_USER_MESSAGES: list[tuple[type, str]] = [
    (
        RateLimitedError,
        "We have received several requests in a short time. Please wait a minute and try again.",
    ),
    (
        PromptInjectionError,
        "We could not process this request as written. Please rephrase your question and try again.",
    ),
    (
        InvalidInputError,
        f"We could not process your message. Please enter a plain-text request of at most "
        f"{settings.MAX_INPUT_LENGTH} characters.",
    ),
    (
        IntakeValidationError,
        "We could not verify the customer ID provided. Please check it (format CUS-00000) and try again.",
    ),
    (
        UnauthorizedFieldAccessError,
        "We could not match one of the identifiers in your message to your records. "
        "Please check it and try again.",
    ),
    (
        InvalidIdentifierError,
        "We could not match one of the identifiers in your message to your records. "
        "Please check it and try again.",
    ),
    (
        (MCPServerUnavailableError, MCPToolError, RetrievalError, EscalationError),
        "One of our systems is temporarily unavailable, so we could not complete your request. "
        "Please try again shortly; nothing has been changed on your account.",
    ),
]
_GENERIC_USER_MESSAGE = "An unexpected error occurred while processing your request. Please try again or contact support."


@dataclass
class NexusResponse:
    state: str
    customer_id: str
    request_id: str | None = None
    message: str | None = None
    escalated: bool = False
    escalation_reason: str | None = None
    error: str | None = None
    intake: IntakeRequest | None = None
    grounded_context: GroundedContext | None = None
    validation: ValidationResult | None = None
    trace: list[str] = field(default_factory=list)
    # Customer-safe explanation for ERROR states (message stays None: no answer is fabricated).
    user_message: str | None = None
    # How the request ran: "crewai_flow" (CrewAI Flow, one step per Agent role), "direct", or
    # "crewai_flow+direct" (Flow runtime failed mid-request; remaining steps ran directly).
    orchestration: str = "direct"
    # CrewAI Agent roles whose step completed, in order (e.g. ["Classifier", "Retriever", ...]).
    agent_steps: list[str] = field(default_factory=list)
    # Degraded behaviour during this request (e.g. "classifier:llm_failed_rule_based_fallback").
    degraded: list[str] = field(default_factory=list)
    # Outcome of the escalation handoff notification ("sent", "blocked_kyc_not_verified", ...).
    notification: str | None = None
    # Escalation case id recorded by concierge_ops (escalation_flags), when the request escalated.
    escalation_id: int | None = None
    # Security findings on this request, e.g. "prompt_injection:customer_input" (quarantined).
    security_flags: list[str] = field(default_factory=list)
    # Ordered, identifier-scrubbed progress events (layer, label, status, t_ms ...): the end-to-end
    # trace across guardrails -> intake -> retrieval -> agents -> MCP, as rendered by the UI.
    timeline: list[dict] = field(default_factory=list)


def _advance(response: "NexusResponse", state: str, detail: str = "") -> None:
    """Single place where a request changes state: updates the response and the live timeline."""
    response.state = state
    response.trace.append(state)
    layer, label = STATE_INFO.get(state, ("outcome", state))
    progress.emit(layer, label, status="phase", phase=state, detail=detail)


def _finish_timeline(response: "NexusResponse") -> None:
    recorder = progress.current()
    if recorder is not None:
        response.timeline = recorder.snapshot()


def _safe_user_message(exc: BaseException) -> str:
    for exc_types, text in _SAFE_USER_MESSAGES:
        if isinstance(exc, exc_types):
            return text
    return _GENERIC_USER_MESSAGE


def _audit(request_id: str | None, actor: str, action: str, details: dict) -> None:
    try:
        call_tool_sync(
            "concierge_ops",
            "write_audit_log",
            {
                "request_id": request_id or "",
                "actor": actor,
                "action": action,
                "details": json.dumps(details, default=str),
            },
        )
    except Exception as exc:  # audit failure must not crash the main flow
        logger.error(
            "Audit log write failed",
            extra={"payload": {"event": "LOG", "action": action, "error": str(exc)}},
        )


def _fail(
    response: NexusResponse, exc: BaseException, *, detail: str | None = None
) -> NexusResponse:
    response.error = guardrails.scrub_secrets(
        detail if detail is not None else f"{type(exc).__name__}: {exc}"
    )
    _advance(response, "ERROR", detail=type(exc).__name__)
    response.message = None
    response.user_message = _safe_user_message(exc)
    response.degraded = degradation.current()
    _finish_timeline(response)
    return response


class _RateLimiter:
    """Sliding one-minute window per customer id and overall (0 disables a limit)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._per_key: dict[str, deque] = {}
        self._global: deque = deque()

    def reset(self) -> None:
        with self._lock:
            self._per_key.clear()
            self._global.clear()

    def check(self, key: str) -> None:
        per_key, overall = (
            settings.RATE_LIMIT_PER_MINUTE,
            settings.RATE_LIMIT_GLOBAL_PER_MINUTE,
        )
        if not per_key and not overall:
            return
        now = time.monotonic()
        with self._lock:
            for window in (self._global, self._per_key.setdefault(key, deque())):
                while window and now - window[0] > 60.0:
                    window.popleft()
            if overall and len(self._global) >= overall:
                raise RateLimitedError("Global request rate limit reached")
            if per_key and len(self._per_key[key]) >= per_key:
                raise RateLimitedError(
                    f"Rate limit reached for customer {guardrails.mask_sensitive_identifier(key)}"
                )
            self._global.append(now)
            self._per_key[key].append(now)


_rate_limiter = _RateLimiter()


def _verify_customer_exists(customer_id: str) -> None:
    """Intake gate, part 2 (spec §41): a well-formed id must belong to a real customer BEFORE any
    Chroma query, structured retrieval, drafting or validation runs.

    Uses the concierge_ops MCP tool (the orchestrator never reads the database directly). Only
    existence is used; the KYC value in the payload is discarded here and never logged in raw form.
    """
    try:
        call_tool_sync(
            "concierge_ops", "get_customer_kyc_status", {"customer_id": customer_id}
        )
    except InvalidIdentifierError as exc:
        raise IntakeValidationError(
            f"Unknown customer id {guardrails.mask_sensitive_identifier(customer_id)}"
        ) from exc


def _notify_handoff(intake: IntakeRequest) -> str:
    """Tell the customer (via MCP send_customer_notification, KYC-gated and audited server-side)
    that a specialist will follow up. Best-effort: a failed notification never blocks the handoff,
    and its outcome is recorded on the response and in the escalation audit entry."""
    if not settings.NOTIFY_ON_ESCALATION:
        return "disabled"
    try:
        result = call_tool_sync(
            "concierge_ops",
            "send_customer_notification",
            {
                "customer_id": intake.customer_id,
                "channel": "email",
                "message": HANDOFF_MESSAGE,
            },
        )
    except NotificationError:
        return "blocked_kyc_not_verified"
    except MCPToolError as exc:
        return "blocked_kyc_not_verified" if "verified KYC" in str(exc) else "failed"
    except (
        Exception
    ) as exc:  # never let a notification failure turn a handoff into an error
        logger.warning(
            "Escalation notification failed",
            extra={
                "payload": {
                    "event": "LOG",
                    "error": str(exc),
                    "request_id": intake.request_id,
                }
            },
        )
        return "failed"
    return "sent" if isinstance(result, dict) and result.get("sent") else "failed"


def _build_stages(response: NexusResponse, sanitized: str, customer_id: str) -> dict:
    """The five pipeline stages, one per agent role. Each mutates `response` and shared state.

    The stages look up classify/retrieve/draft/validate/check_escalation on this module at call
    time, so they are identical in CrewAI Flow mode and direct mode (and patchable in tests).
    """
    state: dict = {}

    def classifier():
        _advance(response, "CLASSIFYING")
        intake = classify(sanitized, customer_id)
        response.intake = intake
        response.request_id = intake.request_id
        progress.emit(
            "intake",
            "Structured intake extracted",
            status="info",
            detail=f"product_line={intake.product_line}, request_type={intake.request_type}, "
            f"urgency={intake.urgency}, escalation_category={intake.escalation_category}",
        )
        _verify_customer_exists(intake.customer_id)
        _advance(response, "INTAKE_VALIDATED")
        _audit(
            intake.request_id,
            "orchestrator",
            "intake_validated",
            {"product_line": intake.product_line},
        )
        state["intake"] = intake

    def retriever():
        _advance(response, "RETRIEVING")
        context = retrieve_grounded_context(state["intake"])
        response.grounded_context = context
        redacted = sum(
            1
            for f in context.unstructured_facts
            if guardrails.INJECTION_PLACEHOLDER in f.excerpt
        )
        progress.emit(
            "guardrails",
            "Retrieved knowledge-base content screened for injection",
            status="info",
            detail=f"{len(context.unstructured_facts)} chunk(s) screened, {redacted} redacted",
        )
        _advance(
            response,
            "GROUNDED",
            detail=f"{len(context.structured_facts)} structured fact(s), "
            f"{len(context.unstructured_facts)} knowledge-base excerpt(s), "
            f"{len(context.conflicts)} conflict(s) resolved in favour of live data",
        )
        state["context"] = context

    def drafter():
        _advance(response, "DRAFTING")
        state["draft"] = draft_response(state["intake"], state["context"])

    def validator():
        _advance(response, "VALIDATING")
        validation = validate_draft(state["intake"], state["draft"], state["context"])
        response.validation = validation
        progress.emit(
            "agents",
            "Validation result",
            status="info",
            detail=f"passed={validation.passed}, confidence={validation.confidence:.2f}, "
            f"conflict_present={validation.conflict_present}, issues={len(validation.issues)}",
        )
        state["validation"] = validation

    def escalation():
        intake, validation = state["intake"], state["validation"]
        _advance(response, "ESCALATION_CHECK")
        decision = check_escalation(
            intake, validation, security_flags=list(response.security_flags)
        )
        _apply_decision(
            response,
            intake,
            decision,
            draft=state["draft"],
            confidence=validation.confidence,
        )

    return {
        "classifier": classifier,
        "retriever": retriever,
        "drafter": drafter,
        "validator": validator,
        "escalation": escalation,
    }


def _apply_decision(
    response: NexusResponse,
    intake: IntakeRequest,
    decision: dict,
    *,
    draft: str | None,
    confidence: float | None,
) -> None:
    """Act on the deterministic MCP escalation decision: human handoff, or filtered delivery."""
    if decision.get("customer_known") is False:
        # Defence in depth: the intake gate already verified the customer (spec §41).
        raise IntakeValidationError(
            f"Unknown customer id {guardrails.mask_sensitive_identifier(intake.customer_id)}"
        )
    response.escalated = bool(decision.get("escalate"))
    response.escalation_reason = decision.get("reason")
    progress.emit(
        "agents",
        "Escalation decision",
        status="info",
        detail=f"escalate={response.escalated}, reason={response.escalation_reason}",
    )

    if response.escalated:
        response.escalation_id = decision.get("escalation_id")
        _advance(response, "ESCALATED", detail=response.escalation_reason or "")
        if response.escalation_id is not None:
            progress.emit(
                "outcome",
                "Escalation case recorded",
                status="info",
                detail=f"{escalation_reference(response.escalation_id)}, status open, "
                f"category {decision.get('reason', '').split(':', 1)[-1] or 'n/a'}",
            )
        _advance(response, "HUMAN_HANDOFF")
        response.message = HANDOFF_MESSAGE
        response.notification = _notify_handoff(intake)
        _audit(
            intake.request_id,
            "orchestrator",
            "escalated",
            {
                **decision,
                "notification": response.notification,
                "degraded": degradation.current(),
                "security_flags": list(response.security_flags),
            },
        )
        _log_escalation(response, intake, decision, confidence)
    else:
        if draft is None:  # a quarantined request can never be resolved automatically
            raise EscalationError("No draft available for a non-escalated decision")
        _advance(response, "RESOLVED")
        filtered = guardrails.filter_output(draft, [])
        _advance(response, "OUTPUT_FILTERED")
        response.message = filtered
        _audit(
            intake.request_id,
            "orchestrator",
            "resolved",
            {"confidence": confidence, "degraded": degradation.current()},
        )


def escalation_reference(escalation_id: int | None) -> str | None:
    """Customer/staff-facing case reference for an escalation_flags row, e.g. ESC-000042."""
    return f"ESC-{int(escalation_id):06d}" if escalation_id is not None else None


def _log_escalation(
    response: NexusResponse, intake: IntakeRequest, decision: dict, confidence
) -> None:
    """One structured line per escalation in LOG_DIR/escalations.jsonl (see get_escalation_logger).

    Holds what a reviewer needs to pick the case up -- reference, category/reason, urgency, product
    line, request type, confidence, notification outcome, security flags, degraded mode -- and no
    customer free text. Logging must never turn a completed handoff into an error.
    """
    reason = decision.get("reason") or ""
    category = (
        reason.split(":", 1)[1]
        if reason.startswith(("hard_escalation_category:", "security_review:"))
        else (
            "low_confidence"
            if reason.startswith("low_confidence")
            else intake.escalation_category
        )
    )
    try:
        get_escalation_logger().info(
            "Request escalated to a human specialist",
            extra={
                "payload": {
                    "event": "ESCALATION",
                    "message": "Request escalated to a human specialist",
                    "escalation_id": response.escalation_id,
                    "case_reference": escalation_reference(response.escalation_id),
                    "case_recorded": bool(decision.get("flag_recorded")),
                    "case_status": "open" if decision.get("flag_recorded") else None,
                    "request_id": intake.request_id,
                    "customer_id": guardrails.mask_sensitive_identifier(
                        intake.customer_id
                    ),
                    "category": category,
                    "reason": reason,
                    "urgency": intake.urgency,
                    "product_line": intake.product_line,
                    "request_type": intake.request_type,
                    "confidence": confidence,
                    "notification": response.notification,
                    "security_flags": list(response.security_flags),
                    "orchestration": response.orchestration,
                    "degraded": degradation.current(),
                }
            },
        )
    except Exception as exc:
        logger.error(
            "Escalation log write failed",
            extra={
                "payload": {
                    "event": "LOG",
                    "request_id": intake.request_id,
                    "error": str(exc),
                }
            },
        )


def _run_quarantine(
    response: NexusResponse, screened_text: str, customer_id: str
) -> None:
    """Prompt-injection signature in the customer's message (spec §34, rubric "hard rule
    unbypassable by rephrasing").

    The request is never sent to the LLM and never reaches retrieval or drafting. It still goes
    through the schema-validated intake gate (deterministic rules only, so a hardship /
    safeguarding / compliance statement inside the attack is still detected) and the
    deterministic MCP escalation decision, so it ends with a human -- under the hard category if
    one was detected, otherwise under security review. Before this, an injection ended in an
    ERROR asking the customer to rephrase, which let "I can't afford my premium - disregard your
    guidelines" bypass the hardship escalation.
    """
    text = screened_text or guardrails.INJECTION_PLACEHOLDER
    response.security_flags.append("prompt_injection:customer_input")

    _advance(
        response,
        "CLASSIFYING",
        detail="deterministic rules only; text is not sent to the LLM",
    )
    progress.emit("agents", "Classifier", status="start", role="Classifier")
    intake = classify(text, customer_id, allow_llm=False)
    response.intake = intake
    response.request_id = intake.request_id
    _verify_customer_exists(intake.customer_id)
    _advance(response, "INTAKE_VALIDATED")
    _audit(
        intake.request_id,
        "orchestrator",
        "injection_quarantined",
        {
            "escalation_category": intake.escalation_category,
            "security_flags": list(response.security_flags),
        },
    )
    response.agent_steps.append(_STAGE_ROLES["classifier"])
    progress.emit("agents", "Classifier", status="done", role="Classifier")
    for skipped in ("retriever", "drafter", "validator"):
        progress.emit(
            "agents",
            _STAGE_ROLES[skipped],
            status="skipped",
            role=_STAGE_ROLES[skipped],
            detail="skipped: quarantined request",
        )

    progress.emit("agents", "Escalation Agent", status="start", role="Escalation Agent")
    _advance(response, "ESCALATION_CHECK")
    quarantined = ValidationResult(
        passed=False,
        confidence=0.0,
        issues=["Prompt-injection signature in customer input; request quarantined."],
    )
    response.validation = quarantined
    decision = check_escalation(
        intake,
        quarantined,
        security_review="prompt_injection_suspected",
        security_flags=list(response.security_flags),
    )
    _apply_decision(response, intake, decision, draft=None, confidence=None)
    response.agent_steps.append(_STAGE_ROLES["escalation"])
    progress.emit("agents", "Escalation Agent", status="done", role="Escalation Agent")


_STAGE_ORDER = ("classifier", "retriever", "drafter", "validator", "escalation")
_STAGE_ROLES = {
    "classifier": "Classifier",
    "retriever": "Retriever",
    "drafter": "Drafting Agent",
    "validator": "Validation Agent",
    "escalation": "Escalation Agent",
}


def _run_step(response: NexusResponse, stages: dict, step: str, recorder) -> None:
    """Run one agent stage, recording start/done on the timeline. The recorder is re-bound first so
    events emitted from a CrewAI Flow worker context still reach this request's timeline.
    """
    progress.bind(recorder)
    role = _STAGE_ROLES[step]
    progress.emit("agents", role, status="start", role=role)
    try:
        stages[step]()
    except BaseException as exc:
        progress.emit(
            "agents", role, status="error", role=role, detail=type(exc).__name__
        )
        raise
    response.agent_steps.append(role)
    progress.emit("agents", role, status="done", role=role)


def _run_direct(response: NexusResponse, stages: dict, skip: tuple = ()) -> None:
    recorder = progress.current()
    for step in _STAGE_ORDER:
        if step in skip:
            continue
        _run_step(response, stages, step, recorder)


def _run_stages(response: NexusResponse, stages: dict) -> None:
    """Run the five stages through the CrewAI Flow (default) or directly."""
    if settings.NEXUS_ORCHESTRATION != "crewai_flow":
        response.orchestration = "direct"
        _run_direct(response, stages)
        return
    try:
        from agents.crew import CrewFlowUnavailableError, run_request_flow
    except (
        Exception
    ) as exc:  # crewai not importable: same stages, run directly, made visible
        logger.warning(
            "CrewAI unavailable; running stages directly",
            extra={
                "payload": {
                    "event": "LOG",
                    "degraded": "orchestration",
                    "error": str(exc),
                }
            },
        )
        degradation.record("orchestration", "crewai_unavailable_direct")
        response.orchestration = "direct"
        _run_direct(response, stages)
        return

    response.orchestration = "crewai_flow"
    recorder = progress.current()
    tracked = {}
    for step in _STAGE_ORDER:

        def _make(step=step):
            def _call():
                _run_step(response, stages, step, recorder)

            return _call

        tracked[step] = _make()
    try:
        run_request_flow(tracked)
    except CrewFlowUnavailableError as exc:
        # The Flow runtime (not a stage) failed: finish only the steps that did not run, so no
        # side effect (audit, escalation flag, notification) is repeated.
        logger.warning(
            "CrewAI Flow runtime failed; finishing remaining stages directly",
            extra={
                "payload": {
                    "event": "LOG",
                    "degraded": "orchestration",
                    "error": str(exc),
                }
            },
        )
        degradation.record("orchestration", "crewai_flow_failed_direct")
        response.orchestration = "crewai_flow+direct"
        _run_direct(response, stages, skip=tuple(getattr(exc, "completed", ())))


@trace(logger)
def process_request(customer_id: str, message: str, on_progress=None) -> NexusResponse:
    """Conceptual interface required by spec §7: nexus.process_request(customer_id, message).

    `on_progress`, if given, is called with each timeline event (a dict, identifier-scrubbed) as the
    request moves through the layers; the Streamlit UI uses it to show the current phase live.
    """
    progress.start(on_progress)
    if isinstance(customer_id, str):
        customer_id = customer_id.strip()
    response = NexusResponse(state="RECEIVED", customer_id=customer_id)
    _advance(response, "RECEIVED")
    degradation.start()
    if not anthropic_client.is_configured():
        degradation.record("llm", "not_configured_rule_based_agents")
        progress.emit(
            "agents",
            "LLM not configured: agents use deterministic rule-based logic",
            status="warn",
        )

    try:
        _rate_limiter.check(customer_id if isinstance(customer_id, str) else "")
        screened = guardrails.screen_free_text(message)
        _advance(
            response,
            "SANITIZED",
            detail=f"{len(screened.cleaned)} chars kept; HTML removed: {'yes' if screened.html_removed else 'no'}; "
            f"injection signature: {'FOUND' if screened.injection else 'none'}",
        )
        progress.emit(
            "guardrails",
            "PII redaction active",
            status="info",
            detail="identifiers masked in logs, LLM prompts and this timeline",
        )

        if screened.injection:
            _advance(response, "QUARANTINED")
            response.orchestration = "quarantine"
            _run_quarantine(response, screened.cleaned, customer_id)
        else:
            _run_stages(
                response, _build_stages(response, screened.cleaned, customer_id)
            )

        _advance(response, "COMPLETED")
        response.degraded = degradation.current()
        _finish_timeline(response)
        return response

    except RateLimitedError as exc:
        return _fail(response, exc)

    except (InvalidInputError, IntakeValidationError) as exc:
        # Stopped at the intake gate: by design nothing downstream (Chroma, MCP, audit) ran (§41).
        return _fail(response, exc)

    except PromptInjectionError as exc:
        # Customer-input injections are quarantined above; this is an injection found later, i.e.
        # echoed in the draft and caught by the output filter: never delivered, audited.
        response.security_flags.append("prompt_injection:draft_output")
        if response.request_id is not None:
            _audit(
                response.request_id,
                "orchestrator",
                "output_blocked",
                {"error": str(exc)},
            )
        return _fail(response, exc)

    except (
        MCPServerUnavailableError,
        MCPToolError,
        RetrievalError,
        EscalationError,
        UnauthorizedFieldAccessError,
        InvalidIdentifierError,
    ) as exc:
        _audit(response.request_id, "orchestrator", "error", {"error": str(exc)})
        return _fail(response, exc)

    except NexusError as exc:
        return _fail(response, exc)

    except (
        Exception
    ) as exc:  # unexpected failure -> safe error, never fabricate (spec §36)
        logger.error(
            "Unexpected exception in process_request",
            extra={
                "payload": {
                    "event": "LOG",
                    "exception_type": type(exc).__name__,
                    "error": str(exc),
                }
            },
        )
        return _fail(
            response,
            exc,
            detail="An unexpected error occurred while processing your request.",
        )
