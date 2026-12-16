"""Print a run as JSON for other programs (PRD §12, D96)."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ragdiff.report.summary import summarize_run
from ragdiff.store.runs import Run, RunMeta


def run_to_json(run: Run) -> dict[str, Any]:
    """Return the run's settings, summary and every case, without the raw responses."""
    results = {result.case_id: result for result in run.results}
    return {
        "run": run.meta.model_dump(mode="json"),
        "summary": asdict(summarize_run(run)),
        "cases": [
            {
                "case_id": response.case_id,
                "error": response.error,
                "latency_ms": response.latency_ms,
                "checks": [
                    check.model_dump(mode="json") for check in results[response.case_id].checks
                ],
            }
            for response in run.responses
        ],
    }


def runs_to_json(runs: list[tuple[RunMeta, int]]) -> dict[str, Any]:
    """Return a list of runs with their case counts."""
    return {
        "runs": [
            {
                "tag": meta.tag,
                "run_id": meta.run_id,
                "created_at": meta.model_dump(mode="json")["created_at"],
                "cases": cases,
                "partial": bool(meta.filters),
                "filters": meta.filters,
            }
            for meta, cases in runs
        ]
    }


def write_json(data: dict[str, Any], file: Path | None = None) -> None:
    """Write UTF-8 to a file or standard output, whatever the console's code page is."""
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    # Half of a surrogate pair can't be UTF-8. Its backslash form is a valid JSON escape.
    content = text.encode("utf-8", "backslashreplace")
    if file is not None:
        file.write_bytes(content)
        return
    sys.stdout.flush()
    sys.stdout.buffer.write(content)
    sys.stdout.buffer.flush()
