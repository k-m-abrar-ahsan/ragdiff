"""Run the dataset against the target and store the results (PRD §6.3, §8, §13)."""

import asyncio
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ragdiff import __version__
from ragdiff.adapters.base import TargetError, TargetReply, TargetResponse
from ragdiff.adapters.create import create_adapter
from ragdiff.checks import citation, refusal
from ragdiff.checks.base import CheckResult, crashed, skipped
from ragdiff.checks.citation import check_citations
from ragdiff.checks.refusal import check_refusal
from ragdiff.checks.retrieval import check_retrieval
from ragdiff.config import Config, typed_secret_warnings
from ragdiff.dataset.loader import DatasetError, filter_by_tags, load_dataset
from ragdiff.dataset.schema import GoldenCase
from ragdiff.errors import describe_error, format_traceback
from ragdiff.languages import Languages
from ragdiff.redact import Redactor
from ragdiff.snapshot import config_snapshot, file_hashes, snapshot_hash
from ragdiff.store.runs import ResponseRecord, ResultRecord, Run, RunInfo, RunStore

STORE_FOLDER = ".ragdiff"


@dataclass(frozen=True)
class CaseOutcome:
    """What happened on one case. `tracebacks` are redacted, for --verbose only."""

    case: GoldenCase
    response: ResponseRecord
    result: ResultRecord
    tracebacks: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunReport:
    """A finished run, with the cases in dataset order."""

    run: Run
    outcomes: list[CaseOutcome]
    warnings: list[str]

    @property
    def errors(self) -> int:
        """How many cases the target failed on."""
        return sum(outcome.response.error is not None for outcome in self.outcomes)

    @property
    def all_failed(self) -> bool:
        """Whether there is nothing to report but errors, which is exit code 2 (D13)."""
        return self.errors == len(self.outcomes)


class Runner:
    """One run of the dataset. `folder` is where its results are, once it has started."""

    def __init__(
        self,
        config: Config,
        config_path: Path,
        environ: Mapping[str, str],
        *,
        tag: str,
        only_tags: Iterable[str] = (),
        overwrite: bool = False,
    ) -> None:
        """Prepare everything, so that mistakes are found before the first question is sent.

        Raises `StoreError`, `DatasetError`, `LanguageFileError` or `ConfigError`.
        """
        self._config = config
        self._folder = config_path.parent
        self._tag = tag
        self._filters = list(only_tags)
        self._overwrite = overwrite
        self._store = RunStore(self._folder / STORE_FOLDER)
        self.folder: Path | None = None
        self._store.check_tag(tag, overwrite=overwrite)

        self.dataset = load_dataset(config.dataset, config.default_lang)
        self.cases = filter_by_tags(self.dataset.cases, self._filters)
        if not self.cases:
            raise DatasetError(f"no case has any of the tags: {', '.join(self._filters)}")

        self._languages = Languages(config)
        for case in self.cases:
            self._languages.classifier(case.lang)  # reads the user's pattern files

        self._files = file_hashes(config, self._folder)

        self._redactor = Redactor(config, environ)
        self._adapter = create_adapter(config, self._folder, environ, self._redactor)

    def running_calls(self) -> int:
        """Return how many calls to the target are still running and can't be stopped."""
        return self._adapter.running_calls()

    async def run(self, on_case: Callable[[CaseOutcome], None] | None = None) -> RunReport:
        """Ask every question, check the answers and store the run.

        Each case is stored, then passed to `on_case`, as soon as it finishes. A case that
        fails never stops the others. Raises `StoreError` if results can't be saved.
        """
        # A timed-out sync call keeps its thread (D76). With Python's default limit, a few of
        # them would leave no threads, and every later case would time out waiting for one.
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(self._config.concurrency + len(self.cases))
        )
        slots = asyncio.Semaphore(self._config.concurrency)
        writer = self._store.start(self._info(), overwrite=self._overwrite)
        self.folder = writer.folder

        async def run_one(case: GoldenCase) -> CaseOutcome:
            async with slots:
                outcome = await self._run_case(case)
            writer.add(outcome.response, outcome.result)
            if on_case is not None:
                on_case(outcome)
            return outcome

        started = time.perf_counter()
        tasks = [asyncio.create_task(run_one(case)) for case in self.cases]
        try:
            outcomes = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._adapter.aclose()
        duration_s = round(time.perf_counter() - started, 3)
        run = writer.finish((case.id for case in self.cases), duration_s, self._redactor.counts)
        self.folder = writer.folder
        return RunReport(run, outcomes, typed_secret_warnings(self._config))

    async def _run_case(self, case: GoldenCase) -> CaseOutcome:
        reply: TargetReply | None = None
        problem: str | None = None
        tracebacks: list[str] = []
        started = time.perf_counter()
        try:
            reply = await self._adapter.ask(case.question, case.lang)
        except TargetError as error:
            problem = str(error)
            if error.traceback:
                tracebacks.append(error.traceback)
        except Exception as error:
            problem = f"unexpected error: {describe_error(error, self._redactor)}"
            tracebacks.append(format_traceback(error, self._redactor))
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        checks = self._check(case, reply.response if reply else None, tracebacks)
        return CaseOutcome(
            case,
            ResponseRecord(
                case_id=case.id,
                response=reply.raw if reply else None,
                latency_ms=latency_ms,
                error=problem,
            ),
            ResultRecord(case_id=case.id, checks=checks),
            tuple(tracebacks),
        )

    def _check(
        self, case: GoldenCase, response: TargetResponse | None, tracebacks: list[str]
    ) -> list[CheckResult]:
        settings = self._config.checks
        k = settings.retrieval.k
        checks: dict[str, Callable[[TargetResponse], CheckResult]] = {
            f"hit@{k}": lambda answer: check_retrieval(case, answer, k),
            citation.NAME: lambda answer: check_citations(
                case, answer, self._languages.registry, settings.citation
            ),
            refusal.NAME: lambda answer: check_refusal(
                case, answer, self._languages.classifier(case.lang)
            ),
        }
        if response is None:
            return [skipped(name, "target error") for name in checks]

        results = []
        for name, check in checks.items():
            try:
                results.append(check(response))
            except Exception as error:
                results.append(crashed(name, describe_error(error, self._redactor)))
                tracebacks.append(format_traceback(error, self._redactor))
        return results

    def _info(self) -> RunInfo:
        snapshot = config_snapshot(self._config, self._folder)
        return RunInfo(
            tag=self._tag,
            created_at=datetime.now(UTC),
            git_sha=_git_sha(self._folder),
            dataset_path=snapshot["dataset"],
            dataset_hash=self.dataset.hash,
            config_hash=snapshot_hash(snapshot, self._files),
            config_files=self._files,
            # Redacted too, in case a secret was typed somewhere unexpected.
            config=self._redactor.data(snapshot),
            ragdiff_version=__version__,
            filters=self._filters,
        )


def _git_sha(folder: Path) -> str | None:
    """Return the commit the project is at, or None if it isn't in a git repository."""
    try:
        result = subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None
