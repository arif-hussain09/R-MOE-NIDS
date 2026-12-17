"""Agent 1: Development-time Bug Finder (read-only static, security & regression audit).

Strictly independent of the IDS runtime (imports nothing from ``rmoe.runtime``,
``rmoe.storage``, or ``rmoe.api``). Writes structured bug reports under
``dev_agents/reports/`` without modifying source files.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
Category = Literal["syntax", "logical", "runtime", "integration", "dependency", "security"]


@dataclass(frozen=True)
class BugFinding:
    finding_id: str
    severity: Severity
    category: Category
    file_path: str
    line: int
    title: str
    evidence: str
    recommended_fix: str


@dataclass(frozen=True)
class BugReport:
    report_id: str
    created_at: str
    target_paths: list[str]
    status: Literal["PASS", "ISSUES_FOUND"]
    findings: list[BugFinding]
    test_summary: str


def _scan_python_ast(py_path: Path) -> list[BugFinding]:
    findings: list[BugFinding] = []
    source = py_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(py_path))
    except SyntaxError as exc:
        findings.append(
            BugFinding(
                finding_id=f"bug_{uuid.uuid4().hex[:8]}",
                severity="CRITICAL",
                category="syntax",
                file_path=str(py_path),
                line=exc.lineno or 1,
                title="Python SyntaxError",
                evidence=f"{exc.msg}: {exc.text}",
                recommended_fix="Fix syntax error before committing or running tests.",
            )
        )
        return findings

    lines = source.splitlines()
    for node in ast.walk(tree):
        # 1. Bare except blocks hide KeyboardInterrupt/SystemExit and real bugs
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            findings.append(
                BugFinding(
                    finding_id=f"bug_{uuid.uuid4().hex[:8]}",
                    severity="MEDIUM",
                    category="logical",
                    file_path=str(py_path),
                    line=node.lineno,
                    title="Bare 'except:' handler swallows all exceptions",
                    evidence=lines[node.lineno - 1].strip() if node.lineno <= len(lines) else "except:",
                    recommended_fix="Catch a specific exception type (e.g., `except ValueError:`).",
                )
            )
        # 2. Mutable default arguments in function signatures
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    findings.append(
                        BugFinding(
                            finding_id=f"bug_{uuid.uuid4().hex[:8]}",
                            severity="HIGH",
                            category="logical",
                            file_path=str(py_path),
                            line=node.lineno,
                            title=f"Mutable default argument in `{node.name}`",
                            evidence=lines[node.lineno - 1].strip() if node.lineno <= len(lines) else node.name,
                            recommended_fix="Default to `None` and initialize inside the function body.",
                        )
                    )
        # 3. Dangerous eval/exec or shell=True subprocess calls
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                findings.append(
                    BugFinding(
                        finding_id=f"bug_{uuid.uuid4().hex[:8]}",
                        severity="HIGH",
                        category="security",
                        file_path=str(py_path),
                        line=node.lineno,
                        title=f"Unsafe dynamic code execution via `{node.func.id}()`",
                        evidence=lines[node.lineno - 1].strip() if node.lineno <= len(lines) else node.func.id,
                        recommended_fix="Replace `eval`/`exec` with `ast.literal_eval` or explicit parsing.",
                    )
                )
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    findings.append(
                        BugFinding(
                            finding_id=f"bug_{uuid.uuid4().hex[:8]}",
                            severity="HIGH",
                            category="security",
                            file_path=str(py_path),
                            line=node.lineno,
                            title="Subprocess invoked with shell=True",
                            evidence=lines[node.lineno - 1].strip() if node.lineno <= len(lines) else "shell=True",
                            recommended_fix="Pass argument list with `shell=False` to prevent command injection.",
                        )
                    )
    return findings


def discover_changed_python_files(repo_root: Path) -> list[Path]:
    """Collect modified/untracked Python files via git status, or fall back to src/ & tests/."""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            paths: list[Path] = []
            for line in proc.stdout.splitlines():
                rel = line[3:].strip().split(" -> ")[-1]
                p = repo_root / rel
                if p.suffix == ".py" and p.exists():
                    paths.append(p)
            if paths:
                return sorted(set(paths))
    except OSError:
        pass
    return sorted(
        list((repo_root / "src").rglob("*.py")) + list((repo_root / "tests").rglob("*.py"))
    )


def run_bug_finder(
    target_paths: list[Path],
    repo_root: Path,
    reports_dir: Path,
    run_tests: bool = False,
) -> BugReport:
    """Audit ``target_paths`` read-only and emit a structured JSON + Markdown bug report."""
    findings: list[BugFinding] = []
    for target in target_paths:
        if target.is_dir():
            for child in sorted(target.rglob("*.py")):
                findings.extend(_scan_python_ast(child))
        elif target.suffix == ".py" and target.exists():
            findings.extend(_scan_python_ast(target))

    test_summary = "skipped"
    if run_tests:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-q"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        test_summary = f"exit={proc.returncode}: {(proc.stdout or proc.stderr).strip().splitlines()[-1] if (proc.stdout or proc.stderr).strip() else ''}"
        if proc.returncode != 0:
            findings.append(
                BugFinding(
                    finding_id=f"bug_{uuid.uuid4().hex[:8]}",
                    severity="HIGH",
                    category="integration",
                    file_path="tests/",
                    line=1,
                    title="Automated test suite failure detected",
                    evidence=test_summary,
                    recommended_fix="Inspect failing pytest output and fix regressions.",
                )
            )

    report = BugReport(
        report_id=f"rep_{uuid.uuid4().hex[:10]}",
        created_at=datetime.now(timezone.utc).isoformat(),
        target_paths=[str(p) for p in target_paths],
        status="ISSUES_FOUND" if findings else "PASS",
        findings=findings,
        test_summary=test_summary,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"{report.report_id}.json"
    md_path = reports_dir / f"{report.report_id}.md"
    json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    md_lines = [
        f"# Bug Finder Report `{report.report_id}`",
        f"- **Created**: {report.created_at}",
        f"- **Status**: **{report.status}**",
        f"- **Test Check**: {report.test_summary}",
        "",
        "## Findings",
    ]
    if not findings:
        md_lines.append("No issues found.")
    else:
        for f in findings:
            md_lines.extend(
                [
                    f"### [{f.severity}] {f.title} (`{f.category}`)",
                    f"- **Location**: `{f.file_path}:{f.line}`",
                    f"- **Evidence**: `{f.evidence}`",
                    f"- **Recommended Fix**: {f.recommended_fix}",
                    "",
                ]
            )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run read-only Bug Finder audit.")
    parser.add_argument("paths", nargs="*", type=Path, help="Files/directories to audit.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--reports-dir", type=Path, default=Path("dev_agents/reports"))
    parser.add_argument("--run-tests", action="store_true")
    args = parser.parse_args()

    targets = args.paths or discover_changed_python_files(args.repo_root)
    report = run_bug_finder(
        target_paths=targets,
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        run_tests=args.run_tests,
    )
    print(f"BugReport {report.report_id}: {report.status} ({len(report.findings)} finding(s))")


if __name__ == "__main__":
    main()
