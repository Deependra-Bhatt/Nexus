"""Fill the placeholders in PROJECT_TESTING_AND_DEBUGGING_REPORT.md from the executed junit results.

Usage:
    python reports/finalize_report.py reports/after_audit.xml reports/after_audit_live_llm.xml \
        reports/before_audit.xml reports/after_audit_console.txt reports/after_audit_live_llm_console.txt [review_findings.md]

Nothing is inferred: every number is read from pytest's junit XML / console output.
"""
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "PROJECT_TESTING_AND_DEBUGGING_REPORT.md"


def counts(xml_path: Path) -> dict:
    root = ET.parse(xml_path).getroot()
    total = passed = failed = blocked = 0
    audit_total = audit_pass = audit_fail = audit_blocked = 0
    for case in root.iter("testcase"):
        total += 1
        is_audit = "test_audit_" in (case.get("classname") or "") or "test_audit_" in (case.get("file") or "")
        if is_audit:
            audit_total += 1
        if case.find("failure") is not None or case.find("error") is not None:
            failed += 1
            audit_fail += is_audit
        elif case.find("skipped") is not None:
            blocked += 1
            audit_blocked += is_audit
        else:
            passed += 1
            audit_pass += is_audit
    return {
        "total": total, "passed": passed, "failed": failed, "blocked": blocked,
        "audit_total": audit_total, "audit_pass": audit_pass, "audit_fail": audit_fail, "audit_blocked": audit_blocked,
    }


def duration(console_path: Path) -> str:
    text = console_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"in (\d+\.\d+)s(?: \(([^)]+)\))?", text)
    if not match:
        return "n/a"
    return f"{float(match.group(1)):.0f} s" + (f" ({match.group(2)})" if match.group(2) else "")


# Used when PROJECT_TESTING_AND_DEBUGGING_REPORT.md does not exist yet (fresh run after the old
# report was removed): every figure below is filled from the junit/console artefacts.
_SKELETON = """# Nexus — Project Testing & Debugging Report

Every figure in this document is read from the executed pytest junit XML / console output in `reports/`.

## 1. Executive summary

| Item | Value |
|---|---|
| Deterministic run (LLM disabled) | {{AFTER_TOTAL}} cases: {{AFTER_PASSED}} passed, {{AFTER_FAILED}} failed, {{AFTER_BLOCKED}} blocked ({{AFTER_TIME}}) |
| Pass rate / fail rate | {{AFTER_RATE}} / {{AFTER_FAIL_RATE}} |
| Live-LLM run (`NEXUS_LIVE_LLM=1`) | {{LIVE_TOTAL}} cases: {{LIVE_PASSED}} passed, {{LIVE_FAILED}} failed, {{LIVE_BLOCKED}} blocked ({{LIVE_TIME}}) |
| Live pass rate / fail rate | {{LIVE_RATE}} / {{LIVE_FAIL_RATE}} |
| Audit cases (designed TC-xxx) | {{AUDIT_CASES}}: {{AUDIT_AFTER_PASS}} passed, {{AUDIT_AFTER_FAIL}} failed, {{AUDIT_AFTER_BLOCKED}} blocked |

## 2. Testing summary by category

{{SUMMARY_TABLE}}

## 3. Detailed test results

{{DETAILED_TABLE}}

## 4. Review findings

{{REVIEW_FINDINGS}}
"""


def main() -> None:
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    after_xml, live_xml, before_xml, after_console, live_console = (Path(p) for p in sys.argv[1:6])
    review_md = Path(sys.argv[6]).read_text(encoding="utf-8") if len(sys.argv) > 6 else ""

    after = counts(after_xml)
    # The live-LLM artefacts were withdrawn (they contained a leaked API key, see README "v3
    # remediation"); until the live suite is re-run, the live columns say so instead of a number.
    live_available = live_xml.exists()
    pending = "re-run pending"
    live = counts(live_xml) if live_available else {k: pending for k in ("total", "passed", "failed", "blocked")}
    tables = subprocess.run(
        [sys.executable, str(ROOT / "reports" / "audit_report_table.py"), str(after_xml)]
        + ([str(before_xml)] if before_xml.exists() else []),  # "before" column only if that run exists
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    summary_table, detailed_table = tables.split("### Detailed test results", 1)
    summary_table = summary_table.replace("### Testing summary by category", "").strip()
    detailed_table = detailed_table.strip()

    def rate(n, d):
        if not isinstance(n, int) or not isinstance(d, int):
            return "n/a"
        return f"{(100.0 * n / d):.1f}%" if d else "n/a"

    values = {
        "AUDIT_CASES": after["audit_total"],
        "AFTER_TOTAL": after["total"], "AFTER_PASSED": after["passed"], "AFTER_FAILED": after["failed"],
        "AFTER_BLOCKED": after["blocked"], "AFTER_TIME": duration(after_console),
        "AFTER_RATE": rate(after["passed"], after["total"]), "AFTER_FAIL_RATE": rate(after["failed"], after["total"]),
        "LIVE_TOTAL": live["total"], "LIVE_PASSED": live["passed"], "LIVE_FAILED": live["failed"],
        "LIVE_BLOCKED": live["blocked"], "LIVE_TIME": duration(live_console) if live_console.exists() else pending,
        "LIVE_RATE": rate(live["passed"], live["total"]), "LIVE_FAIL_RATE": rate(live["failed"], live["total"]),
        "AUDIT_AFTER_PASS": after["audit_pass"], "AUDIT_AFTER_FAIL": after["audit_fail"],
        "AUDIT_AFTER_BLOCKED": after["audit_blocked"],
        "SUMMARY_TABLE": summary_table, "DETAILED_TABLE": detailed_table,
        "REVIEW_FINDINGS": review_md,
    }
    text = REPORT.read_text(encoding="utf-8") if REPORT.exists() else _SKELETON
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", text)
    REPORT.write_text(text, encoding="utf-8")
    print("report finalized;", "unfilled placeholders:", leftover or "none")
    print({k: v for k, v in values.items() if k not in ("SUMMARY_TABLE", "DETAILED_TABLE", "REVIEW_FINDINGS")})


if __name__ == "__main__":
    main()
