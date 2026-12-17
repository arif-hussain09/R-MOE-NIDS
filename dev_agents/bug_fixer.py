"""Agent 2: Development-time Bug Fixer workflow & regression verification gate.

Consumes a BugReport from ``dev_agents/reports/``, verifies fixes via ``pytest``,
triggers Bug Finder re-review, and blocks high-impact/merge actions without
explicit developer approval.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from dev_agents.bug_finder import BugReport, run_bug_finder


@dataclass(frozen=True)
class FixValidationReport:
    report_id: str
    validated_at: str
    tests_passed: bool
    test_output_tail: str
    rereview_report_id: str
    rereview_status: str
    developer_approval_required: bool
    ready_to_merge: bool


def verify_fix_and_rereview(
    bug_report_path: Path,
    repo_root: Path,
    reports_dir: Path,
    developer_approved: bool = False,
) -> FixValidationReport:
    """Run tests and invoke Bug Finder re-review for an implemented fix."""
    raw = json.loads(bug_report_path.read_text(encoding="utf-8"))
    target_paths = [Path(p) for p in raw.get("target_paths", [])]

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    output_lines = (proc.stdout or proc.stderr).strip().splitlines()
    tail = "\n".join(output_lines[-10:])
    tests_passed = proc.returncode == 0

    rereview: BugReport = run_bug_finder(
        target_paths=target_paths,
        repo_root=repo_root,
        reports_dir=reports_dir,
        run_tests=False,
    )
    ready = tests_passed and rereview.status == "PASS" and developer_approved

    fix_report = FixValidationReport(
        report_id=raw["report_id"],
        validated_at=datetime.now(timezone.utc).isoformat(),
        tests_passed=tests_passed,
        test_output_tail=tail,
        rereview_report_id=rereview.report_id,
        rereview_status=rereview.status,
        developer_approval_required=not developer_approved,
        ready_to_merge=ready,
    )
    out_path = reports_dir / f"{raw['report_id']}_fix_validation.json"
    out_path.write_text(json.dumps(asdict(fix_report), indent=2), encoding="utf-8")
    return fix_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a fix against a Bug Finder report.")
    parser.add_argument("report_json", type=Path, help="Path to Bug Finder JSON report.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--reports-dir", type=Path, default=Path("dev_agents/reports"))
    parser.add_argument(
        "--developer-approved",
        action="store_true",
        help="Explicit developer approval gate before marking ready_to_merge.",
    )
    args = parser.parse_args()

    res = verify_fix_and_rereview(
        bug_report_path=args.report_json,
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        developer_approved=args.developer_approved,
    )
    print(json.dumps(asdict(res), indent=2))


if __name__ == "__main__":
    main()
