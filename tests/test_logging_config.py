import json

from logging_config import get_logger, redact_for_logging, trace


def test_redact_for_logging_masks_pii_fields():
    redacted = redact_for_logging({"customer_id": "CUS-20077", "note": "hello"})
    assert redacted["customer_id"] == "****0077"
    assert redacted["note"] == "hello"


def test_trace_decorator_emits_enter_and_exit(capsys):
    logger = get_logger("test.trace.logger")

    @trace(logger)
    def add(a, b):
        return a + b

    result = add(2, 3)
    assert result == 5

    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if line.strip()]
    events = [
        json.loads(line)["event"] for line in lines if line.strip().startswith("{")
    ]
    assert "ENTER" in events
    assert "EXIT" in events


def test_trace_decorator_emits_failed_on_exception(capsys):
    logger = get_logger("test.trace.logger.fail")

    @trace(logger)
    def boom():
        raise ValueError("kaboom")

    try:
        boom()
    except ValueError:
        pass

    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if line.strip().startswith("{")]
    events = [json.loads(line)["event"] for line in lines]
    assert "FAILED" in events
