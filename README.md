# ragdiff

Know if your RAG change actually helped, even with free local judges and non-English data.

`ragdiff` is a Python CLI that runs a golden dataset against any RAG system and tells you whether
the difference between two runs is a real improvement, a real regression, or noise.

**Status:** early development; not usable yet. See [PRD.md](PRD.md) for the full spec.

## Development

```
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run ragdiff --help
```

## License

Apache-2.0
