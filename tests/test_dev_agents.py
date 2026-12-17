"""Unit tests for independent development-time Bug Finder and Bug Fixer agents."""

from __future__ import annotations

import ast
from pathlib import Path

from dev_agents.bug_finder import run_bug_finder


def test_bug_finder_detects_issues_read_only_without_modifying_source(tmp_path: Path) -> None:
    bad_file = tmp_path / "sample_buggy.py"
    original_src = (
        "def bad_fn(items=[]):\n"
        "    try:\n"
        "        return eval('1+1')\n"
        "    except:\n"
        "        return items\n"
    )
    bad_file.write_text(original_src, encoding="utf-8")

    reports_dir = tmp_path / "reports"
    report = run_bug_finder(
        target_paths=[bad_file],
        repo_root=tmp_path,
        reports_dir=reports_dir,
        run_tests=False,
    )

    assert report.status == "ISSUES_FOUND"
    titles = {f.title for f in report.findings}
    assert any("Mutable default" in t for t in titles)
    assert any("eval" in t for t in titles)
    assert any("Bare 'except:'" in t for t in titles)
    # Bug Finder must never mutate source files
    assert bad_file.read_text(encoding="utf-8") == original_src
    assert (reports_dir / f"{report.report_id}.json").exists()
    assert (reports_dir / f"{report.report_id}.md").exists()


def test_dev_agents_are_isolated_from_ids_runtime() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    forbidden_prefixes = ("rmoe.runtime", "rmoe.storage", "rmoe.api")
    for agent_py in (repo_root / "dev_agents" / "bug_finder.py", repo_root / "dev_agents" / "bug_fixer.py"):
        tree = ast.parse(agent_py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes)
