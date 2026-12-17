# Development-Time AI Coding Agents (`Bug Finder` & `Bug Fixer`)

This directory contains **development-time** tooling strictly isolated from the live IDS runtime (`src/rmoe/runtime/`, `src/rmoe/storage/`, `src/rmoe/api/`).

## Collaboration Workflow

```text
Code Changes -> Bug Finder -> Bug Report -> Bug Fixer -> Code Fix -> Automated Tests -> Bug Finder Re-review -> Developer Approval -> Merge
```

## Usage

```powershell
# 1. Run read-only Bug Finder audit on changed files
uv run python -m dev_agents.bug_finder --run-tests

# 2. After fixing reported issues, validate fix + trigger Bug Finder re-review
uv run python -m dev_agents.bug_fixer dev_agents/reports/<report_id>.json
```
