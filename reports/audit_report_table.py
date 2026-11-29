"""Generate the audit report tables from real pytest results.

Usage:
    python reports/audit_report_table.py reports/after_audit.xml [reports/before_audit.xml]

Reads the junit XML produced by `pytest --junitxml=...`, joins each test with the
"TC-xxx | Category | Component | purpose" docstring in tests/test_audit_*.py and tests/test_v*_remediation.py, and prints:
  1. a per-category summary table (planned / executed / passed / failed / blocked)
  2. the detailed per-test table
Only executed results are reported; nothing is inferred.
"""
import ast
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_FILES = sorted((ROOT / "tests").glob("test_audit_*.py")) + sorted((ROOT / "tests").glob("test_v*_remediation.py"))

CATEGORY_ORDER = ["Unit", "Integration", "API", "Validation", "Error", "Security", "Performance",
                  "Regression", "E2E", "Config", "Live MCP", "Live LLM"]
DEFAULT_SEVERITY = {"Unit": "Medium", "Integration": "Medium", "API": "Medium", "Validation": "Medium",
                    "Error": "High", "Security": "High", "Performance": "Medium", "Regression": "High",
                    "E2E": "High", "Config": "Low", "Live MCP": "High", "Live LLM": "Medium"}


def load_docstrings() -> "OrderedDict[str, dict]":
    meta: "OrderedDict[str, dict]" = OrderedDict()
    for path in TEST_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_tc"):
                doc = ast.get_docstring(node) or ""
                parts = [p.strip() for p in doc.split("|", 3)]
                if len(parts) == 4:
                    tc, category, component, purpose = parts
                else:
                    tc, category, component, purpose = node.name, "Unknown", "", doc
                meta[node.name] = {"id": tc, "category": category, "component": component,
                                   "purpose": purpose, "file": path.name}
    return meta


def load_results(xml_path: Path) -> dict:
    results: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for case in ET.parse(xml_path).getroot().iter("testcase"):
        name = case.get("name", "")
        base = name.split("[", 1)[0]
        status, message = "PASS", ""
        for tag, label in (("failure", "FAIL"), ("error", "ERROR"), ("skipped", "BLOCKED")):
            child = case.find(tag)
            if child is not None:
                status = label
                message = (child.get("message") or child.text or "").strip().splitlines()
                message = message[0] if message else ""
                break
        results[base].append((status, message))
    return results


def aggregate(statuses: list[tuple[str, str]]) -> tuple[str, str]:
    kinds = [s for s, _ in statuses]
    if any(k in ("FAIL", "ERROR") for k in kinds):
        msg = next(m for s, m in statuses if s in ("FAIL", "ERROR"))
        n_bad = sum(1 for k in kinds if k in ("FAIL", "ERROR"))
        suffix = f" ({n_bad}/{len(kinds)} cases)" if len(kinds) > 1 else ""
        return "FAIL", (msg[:140] + suffix)
    if all(k == "BLOCKED" for k in kinds):
        return "BLOCKED", statuses[0][1][:140]
    return "PASS", f"as expected ({len(kinds)} cases)" if len(kinds) > 1 else "as expected"


def md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def main() -> None:
    after = load_results(Path(sys.argv[1]))
    before = load_results(Path(sys.argv[2])) if len(sys.argv) > 2 else None
    meta = load_docstrings()

    rows = []
    per_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for func, info in meta.items():
        if func not in after:
            status, actual = "NOT RUN", ""
        else:
            status, actual = aggregate(after[func])
        before_status = aggregate(before[func])[0] if before and func in before else ("n/a" if before else "")
        cat = info["category"]
        per_cat[cat]["planned"] += 1
        if status != "NOT RUN":
            per_cat[cat]["executed"] += 1
        per_cat[cat][status.lower()] += 1
        rows.append((info, status, actual, before_status))

    print("### Testing summary by category\n")
    print("| Category | Planned | Executed | Passed | Failed | Blocked |")
    print("|---|---:|---:|---:|---:|---:|")
    totals = defaultdict(int)
    for cat in CATEGORY_ORDER + [c for c in per_cat if c not in CATEGORY_ORDER]:
        if cat not in per_cat:
            continue
        c = per_cat[cat]
        print(f"| {cat} | {c['planned']} | {c['executed']} | {c['pass']} | {c['fail']} | {c['blocked']} |")
        for k in ("planned", "executed", "pass", "fail", "blocked"):
            totals[k] += c[k]
    print(f"| **Total** | **{totals['planned']}** | **{totals['executed']}** | **{totals['pass']}** | "
          f"**{totals['fail']}** | **{totals['blocked']}** |")

    print("\n### Detailed test results\n")
    header = "| ID | Category | Component | Test | Expected | Actual | Status | Severity |"
    if before:
        header = header.replace("| Status |", "| Before fixes | Status (after) |")
    print(header)
    print("|---|---|---|---|---|---|---|---|" + ("---|" if before else ""))
    for info, status, actual, before_status in rows:
        sev = DEFAULT_SEVERITY.get(info["category"], "Medium")
        cells = [info["id"], info["category"], md_escape(info["component"]),
                 md_escape(info["purpose"].split(" | ")[0][:90]), md_escape(info["purpose"]),
                 md_escape(actual)]
        if before:
            cells.append(before_status)
        cells += [status, sev]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
