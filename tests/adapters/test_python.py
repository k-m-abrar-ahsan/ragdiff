import asyncio
import json
import sys
import textwrap
import threading
import time
import traceback
from collections.abc import Iterator
from pathlib import Path

import pytest

from ragdiff.adapters.base import TargetError, TargetReply
from ragdiff.adapters.python import PythonAdapter
from ragdiff.config import Config, ConfigError, PythonTarget, load_config
from ragdiff.redact import Redactor

counter = iter(range(1000))


@pytest.fixture(autouse=True)
def restore_imports() -> Iterator[None]:
    path, modules = sys.path.copy(), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - modules:
        del sys.modules[name]


def adapter_for(
    target: PythonTarget, folder: Path, environ: dict[str, str] | None = None
) -> PythonAdapter:
    config = Config.model_validate({"dataset": "d.jsonl", "target": target})
    return PythonAdapter(target, folder, Redactor(config, environ or {}))


def adapter(
    folder: Path,
    code: str,
    name: str = "answer",
    timeout_s: float = 60,
    environ: dict[str, str] | None = None,
) -> PythonAdapter:
    """Write `code` as a module in `folder` and load `name` from it."""
    module = f"user_rag_{next(counter)}"
    (folder / f"{module}.py").write_text(textwrap.dedent(code), encoding="utf-8")
    target = PythonTarget(type="python", callable=f"{module}:{name}", timeout_s=timeout_s)
    return adapter_for(target, folder, environ)


def ask(adapter: PythonAdapter) -> TargetReply:
    return asyncio.run(adapter.ask("কেন?", "bn"))


def error_for(adapter: PythonAdapter) -> str:
    with pytest.raises(TargetError) as error:
        ask(adapter)
    return str(error.value)


# Calling


@pytest.mark.parametrize("prefix", ["", "async "])
def test_sync_and_async_functions(tmp_path: Path, prefix: str) -> None:
    code = f"""
        {prefix}def answer(question, lang):
            return {{
                "answer": question + lang,
                "contexts": [{{"id": "a", "text": "t"}}],
                "citations": [{{"chunk_id": "a"}}],
                "extra": 1,
            }}
    """
    reply = ask(adapter(tmp_path, code))
    assert reply.response.answer == "কেন?bn"
    assert reply.response.contexts is not None and reply.response.contexts[0].id == "a"
    assert reply.response.citations is not None and reply.response.citations[0].quote is None
    assert reply.raw["extra"] == 1


@pytest.mark.parametrize(
    ("code", "name"),
    [
        pytest.param(
            "class R:\n def ask(self, q, l): return {'answer': q}\nrag = R()",
            "rag.ask",
            id="method",
        ),
        pytest.param(
            "class R:\n def __call__(self, q, l): return {'answer': q}\nrag = R()",
            "rag",
            id="object",
        ),
        pytest.param(
            "class R:\n async def __call__(self, q, l): return {'answer': q}\nrag = R()",
            "rag",
            id="async-object",
        ),
        pytest.param(
            "async def f(q, l): return {'answer': q}\ndef g(q, l): return f(q, l)",
            "g",
            id="returns-coroutine",
        ),
        pytest.param(
            "from functools import partial\ndef f(k, q, l): return {'answer': q}\n"
            "g = partial(f, 5)",
            "g",
            id="partial",
        ),
    ],
)
def test_other_callables(tmp_path: Path, code: str, name: str) -> None:
    assert ask(adapter(tmp_path, code, name)).response.answer == "কেন?"


def test_sync_calls_run_concurrently(tmp_path: Path) -> None:
    # Each call waits for the other, so this only finishes if they overlap.
    code = """
        import threading
        both = threading.Barrier(2, timeout=10)
        def answer(question, lang):
            both.wait()
            return {"answer": "a"}
    """
    rag = adapter(tmp_path, code)

    async def run() -> list[TargetReply]:
        return await asyncio.gather(rag.ask("1", "en"), rag.ask("2", "en"))

    assert len(asyncio.run(run())) == 2


def test_sync_function_does_not_block_the_event_loop(tmp_path: Path) -> None:
    code = "import threading\ndef answer(q, l): return {'answer': threading.current_thread().name}"
    assert ask(adapter(tmp_path, code)).response.answer != threading.current_thread().name


# Importing


def test_import_is_relative_to_the_config_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    for folder, label in ((project, "config folder"), (elsewhere, "working folder")):
        (folder / "shop").mkdir(parents=True)
        (folder / "shop" / "helper.py").write_text(f"NAME = {label!r}")
        # The helper is imported on the first call, not when the module loads.
        (folder / "shop" / "rag.py").write_text(
            "def answer(q, l):\n    from shop.helper import NAME\n    return {'answer': NAME}\n"
        )
    (project / "ragdiff.yaml").write_text(
        "dataset: d.jsonl\ntarget: {type: python, callable: 'shop.rag:answer'}\n"
    )
    monkeypatch.chdir(elsewhere)

    config_path = Path("../project/ragdiff.yaml")
    target = load_config(config_path).target
    assert isinstance(target, PythonTarget)
    rag = adapter_for(target, config_path.parent)
    monkeypatch.chdir(tmp_path)
    assert ask(rag).response.answer == "config folder"


@pytest.mark.parametrize(
    ("callable_path", "expected"),
    [
        (
            "no_such_module:f",
            "cannot import 'no_such_module': ModuleNotFoundError: No module named",
        ),
        ("broken:f", "cannot import 'broken': ValueError: bad setup"),
        ("exits:f", "cannot import 'exits': SystemExit: 3"),
        ("plain:missing", "'plain' has no 'missing'"),
        ("plain:VALUE", "'plain:VALUE' is not callable"),
    ],
)
def test_bad_callable_is_a_config_error(tmp_path: Path, callable_path: str, expected: str) -> None:
    (tmp_path / "broken.py").write_text("raise ValueError('bad setup')")
    (tmp_path / "exits.py").write_text("import sys; sys.exit(3)")
    (tmp_path / "plain.py").write_text("VALUE = 1")
    with pytest.raises(ConfigError) as error:
        adapter_for(PythonTarget(type="python", callable=callable_path), tmp_path)
    assert str(error.value).startswith(f"target.callable: {expected}")


# Failures on one case


@pytest.mark.parametrize("prefix", ["", "async "])
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("raise KeyError('question')", "callable raised KeyError: 'question'"),
        ("raise ValueError", "callable raised ValueError"),
        ("raise ValueError('a\\n  b' + 'x' * 300)", f"callable raised ValueError: a b{'x' * 197}…"),
        ("raise TimeoutError('db')", "callable raised TimeoutError: db"),
        ("raise StopIteration", "callable raised RuntimeError: coroutine raised StopIteration"),
        ("raise SystemExit(2)", "callable raised SystemExit: 2"),
        ("return 'text'", "callable should return a dict, got str"),
        ("return None", "callable should return a dict, got NoneType"),
        ("return {'text': 'a'}", "response has no 'answer'"),
        ("return {'answer': 'a', 'contexts': [{'id': 'x'}]}", "response has no 'contexts.0.text'"),
        (
            "return {'answer': 'a', (1, 2): 'b'}",
            "callable returned data that can't be saved as JSON",
        ),
        (
            "d = {'answer': 'a'}; d['d'] = d; return d",
            "callable returned data that can't be saved as JSON",
        ),
    ],
)
def test_failure_is_reported_for_the_case(
    tmp_path: Path, prefix: str, body: str, expected: str
) -> None:
    assert error_for(adapter(tmp_path, f"{prefix}def answer(q, l): {body}")) == expected


def test_values_that_are_not_json_are_stored_as_text(tmp_path: Path) -> None:
    code = """
        from pathlib import PurePosixPath
        def answer(q, l):
            contexts = ({"id": 7, "text": "t"},)
            return {"answer": "a", "contexts": contexts, "file": PurePosixPath("x/y")}
    """
    reply = ask(adapter(tmp_path, code))
    assert reply.raw == {"answer": "a", "contexts": [{"id": 7, "text": "t"}], "file": "x/y"}
    assert reply.response.contexts is not None and reply.response.contexts[0].id == "7"


# Timeouts

TIMED_OUT = "no response within 0.05 seconds (target.timeout_s)"


def test_async_timeout_cancels_the_call(tmp_path: Path) -> None:
    code = """
        import asyncio
        cancelled = []
        async def answer(q, l):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
    """
    rag = adapter(tmp_path, code, timeout_s=0.05)
    assert error_for(rag) == TIMED_OUT
    assert sys.modules[f"user_rag_{next(counter) - 1}"].cancelled == [True]


def test_sync_timeout_reports_at_once_and_the_call_finishes_in_the_background(
    tmp_path: Path,
) -> None:
    code = """
        import threading
        release, finished = threading.Event(), threading.Event()
        def answer(q, l):
            release.wait(10)
            finished.set()
            return {"answer": "late"}
    """
    rag = adapter(tmp_path, code, timeout_s=0.05)
    module = sys.modules[f"user_rag_{next(counter) - 1}"]

    async def run() -> None:
        started = time.monotonic()
        with pytest.raises(TargetError) as error:
            await rag.ask("q", "en")
        assert str(error.value) == TIMED_OUT
        assert time.monotonic() - started < 5
        assert not module.finished.is_set()
        module.release.set()

    asyncio.run(run())
    assert module.finished.wait(10)


# Secrets

SECRET = "s3cr3t-value-123"
ENV = {"OPENAI_API_KEY": SECRET}


@pytest.mark.parametrize("prefix", ["", "async "])
def test_secret_in_an_exception_is_redacted(tmp_path: Path, prefix: str) -> None:
    body = f"raise ValueError('x' * 190 + ' bad key {SECRET}')"
    rag = adapter(tmp_path, f"{prefix}def answer(q, l): {body}", environ=ENV)
    with pytest.raises(TargetError) as error:
        ask(rag)
    # The original exception and the source line in its traceback contain the secret too.
    shown = "".join(traceback.format_exception(error.value)) + repr(error.value.__context__)
    assert "callable raised ValueError" in shown
    assert "s3cr" not in shown


def test_secret_in_a_result_is_redacted(tmp_path: Path) -> None:
    code = f"def answer(q, l): return {{'answer': 'a {SECRET}', 'debug': {{'env': ['{SECRET}']}}}}"
    reply = ask(adapter(tmp_path, code, environ=ENV))
    assert reply.response.answer == "a ***"
    assert json.loads(json.dumps(reply.raw)) == {"answer": "a ***", "debug": {"env": ["***"]}}


def test_secret_in_an_import_error_is_redacted(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as error:
        adapter(tmp_path, f"raise ValueError('bad key {SECRET}')", environ=ENV)
    assert str(error.value).endswith("ValueError: bad key ***")
    assert SECRET not in "".join(traceback.format_exception(error.value))


# Tracebacks, shown only with --verbose


@pytest.mark.parametrize("prefix", ["", "async "])
def test_traceback_starts_in_the_users_code_and_is_redacted(tmp_path: Path, prefix: str) -> None:
    code = f"""
        def connect(key):
            raise ValueError("bad key " + key)
        {prefix}def answer(q, l):
            return connect("{SECRET}")
    """
    with pytest.raises(TargetError) as error:
        ask(adapter(tmp_path, code, environ=ENV))
    lines = (error.value.traceback or "").splitlines()
    assert lines[0] == "Traceback (most recent call last):"
    assert "user_rag_" in lines[1] and lines[1].endswith("in answer")
    assert 'return connect("***")' in lines[2]
    assert lines[-1] == "ValueError: bad key ***"
    assert SECRET not in "\n".join(lines)


def test_traceback_includes_the_redacted_cause(tmp_path: Path) -> None:
    code = f"""
        def answer(q, l):
            try:
                raise KeyError("{SECRET}")
            except KeyError as error:
                raise RuntimeError("\\x1b[31mlookup failed") from error
    """
    with pytest.raises(TargetError) as error:
        ask(adapter(tmp_path, code, environ=ENV))
    trace = error.value.traceback or ""
    assert "KeyError: '***'" in trace
    assert trace.endswith("RuntimeError: [31mlookup failed")
    assert SECRET not in trace


def test_import_error_has_a_redacted_traceback(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as error:
        adapter(tmp_path, f"raise ValueError('bad key {SECRET}')", environ=ENV)
    lines = (error.value.traceback or "").splitlines()
    assert "user_rag_" in lines[1]
    assert lines[-1] == "ValueError: bad key ***"
    assert SECRET not in "\n".join(lines)


def test_wrong_number_of_arguments_has_no_ragdiff_frames(tmp_path: Path) -> None:
    with pytest.raises(TargetError) as error:
        ask(adapter(tmp_path, "def answer(q): return {}"))
    trace = error.value.traceback or ""
    assert trace.startswith("TypeError: answer() takes 1 positional argument")


def test_timeout_has_no_traceback(tmp_path: Path) -> None:
    code = "import asyncio\nasync def answer(q, l): await asyncio.sleep(30)"
    with pytest.raises(TargetError) as error:
        ask(adapter(tmp_path, code, timeout_s=0.05))
    assert error.value.traceback is None


@pytest.mark.parametrize("prefix", ["", "async "])
def test_function_that_cancels_itself_only_fails_its_case(tmp_path: Path, prefix: str) -> None:
    code = f"import asyncio\n{prefix}def answer(q, l): raise asyncio.CancelledError"
    assert (
        error_for(adapter(tmp_path, code)) == "callable raised RuntimeError: the call was cancelled"
    )
