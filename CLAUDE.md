CLAUDE.md
Project

ragdiff: a Python CLI that evaluates RAG systems against a golden dataset and tells whether a change is a real improvement, a real regression, or noise. Local-first (OpenAI-compatible local judges), CI-friendly, with first-class Bangla support.

The full spec is in PRD.md. Read it before starting any task.

Current milestone

M1 — see PRD §15. Do not start work from later milestones unless asked.

Commands
Install: uv sync
Tests: uv run pytest
Lint: uv run ruff check . && uv run ruff format --check .
Types: uv run mypy src
CLI: uv run ragdiff --help
Conventions
Python ≥ 3.11, src/ layout, pydantic v2 models, type hints everywhere.
Runtime deps limited to PRD §13; ask before adding any.
No network in tests; mock HTTP with respx.
One run-time failure on a case must never abort a whole run.
Hard rules
Never change the contracts in PRD §6 without asking first.
Tests first for src/ragdiff/stats/ and src/ragdiff/lang/bn.py.
Plan before coding; keep commits small and focused.
Don't build anything in PRD §4 non-goals.
If behaviour is unclear, ask instead of guessing.