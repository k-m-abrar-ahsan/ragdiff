import asyncio
import json
import logging
import traceback
from collections.abc import Callable
from typing import Any

import httpx
import pytest
import respx

from ragdiff.adapters.base import TargetError, TargetReply
from ragdiff.adapters.http import HttpAdapter
from ragdiff.config import ConfigError, HttpTarget

URL = "http://rag.test/ask"
ANSWER = {"answer": "4 books"}
SECRET = "s3cr3t-value-123"
HEADERS = {"Authorization": "Bearer ${RAG_KEY}", "X-Api-Key": "${RAG_KEY}"}
ENV = {"RAG_KEY": SECRET}


def target(**fields: Any) -> HttpTarget:
    return HttpTarget.model_validate({"type": "http", "url": URL, **fields})


def ask(
    question: str = "How many?",
    lang: str = "en",
    environ: dict[str, str] | None = None,
    **fields: Any,
) -> TargetReply:
    async def run() -> TargetReply:
        async with HttpAdapter(target(**fields), environ or {}) as adapter:
            return await adapter.ask(question, lang)

    return asyncio.run(run())


def error_for(**fields: Any) -> str:
    with pytest.raises(TargetError) as error:
        ask(**fields)
    return str(error.value)


def sent_json(route: respx.Route) -> Any:
    return json.loads(route.calls.last.request.content)


# Requests


@respx.mock
def test_default_request_posts_the_question() -> None:
    route = respx.post(URL).respond(json=ANSWER)
    reply = ask("লাইসেন্স?")
    assert sent_json(route) == {"question": "লাইসেন্স?"}
    assert reply.response.answer == "4 books"
    assert reply.response.contexts is None
    assert reply.response.citations is None
    assert reply.raw == ANSWER


@respx.mock
def test_body_template_is_filled_at_any_depth() -> None:
    route = respx.post(URL).respond(json=ANSWER)
    body = {"q": "Q: {question}", "opts": [{"lang": "{lang}"}, 5, None, True], "x": "{other}"}
    ask("hi", "bn", body=body)
    assert sent_json(route) == {
        "q": "Q: hi",
        "opts": [{"lang": "bn"}, 5, None, True],
        "x": "{other}",
    }


@respx.mock
@pytest.mark.parametrize(
    "question", ['say "hi"', "a {lang} b", "{question}", "{}", "back\\slash\n"]
)
def test_question_text_is_sent_as_is(question: str) -> None:
    route = respx.post(URL).respond(json=ANSWER)
    ask(question)
    assert sent_json(route) == {"question": question}


@respx.mock
def test_get_sends_the_body_as_query_parameters_and_keeps_existing_ones() -> None:
    route = respx.get(url__startswith=URL).respond(json=ANSWER)
    ask("কী & কেন?", method="GET", url=f"{URL}?v=1", body={"q": "{question}", "k": 5})
    request = route.calls.last.request
    assert dict(request.url.params) == {"v": "1", "q": "কী & কেন?", "k": "5"}
    assert request.content == b""


@respx.mock
def test_headers_are_expanded_and_sent() -> None:
    route = respx.post(URL).respond(json=ANSWER)
    ask(headers=HEADERS, environ=ENV)
    sent = route.calls.last.request.headers
    assert sent["authorization"] == f"Bearer {SECRET}"
    assert sent["x-api-key"] == SECRET


# Response mapping


@respx.mock
def test_response_map_with_item_fields() -> None:
    respx.post(URL).respond(
        json={
            "data": {
                "answer": "a",
                "sources": [
                    {"meta": {"doc": "s1"}, "content": "t1"},
                    {"meta": {"doc": 2}, "content": "t2"},
                ],
                "refs": [{"doc": "s1", "excerpt": "q"}, {"doc": "s2"}],
            }
        }
    )
    reply = ask(
        response_map={
            "answer": "data.answer",
            "contexts": "data.sources",
            "contexts_item": {"id": "meta.doc", "text": "content"},
            "citations": "data.refs",
            "citations_item": {"chunk_id": "doc", "quote": "excerpt"},
        }
    )
    contexts, citations = reply.response.contexts, reply.response.citations
    assert contexts is not None and citations is not None
    assert [(c.id, c.text) for c in contexts] == [("s1", "t1"), ("2", "t2")]
    assert [(c.chunk_id, c.quote) for c in citations] == [("s1", "q"), ("s2", None)]


@respx.mock
def test_path_can_index_a_list() -> None:
    respx.post(URL).respond(json={"choices": [{"text": "a"}]})
    assert ask(response_map={"answer": "choices.0.text"}).response.answer == "a"


@respx.mock
def test_missing_null_and_empty_lists_are_told_apart() -> None:
    route = respx.post(URL)
    route.respond(json={**ANSWER, "contexts": None})
    assert ask().response.contexts is None
    route.respond(json={**ANSWER, "contexts": []})
    assert ask().response.contexts == []


@respx.mock
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"text": "a"}, "response has no 'answer' (set target.response_map.answer)"),
        ({"answer": None}, "response field 'answer' should be text, got null"),
        ({"answer": ["a"]}, "response field 'answer' should be text, got list"),
        (
            {**ANSWER, "contexts": {"a": 1}},
            "response field 'contexts' should be a list, got object",
        ),
        (
            {**ANSWER, "contexts": ["text"]},
            "response has no 'contexts.0.id' (set target.response_map.contexts_item.id)",
        ),
        (
            {**ANSWER, "contexts": [{"id": "a"}]},
            "response has no 'contexts.0.text' (set target.response_map.contexts_item.text)",
        ),
        (
            {**ANSWER, "citations": [{"quote": "q"}]},
            "response has no 'citations.0.chunk_id' "
            "(set target.response_map.citations_item.chunk_id)",
        ),
        (["a"], "response has no 'answer' (set target.response_map.answer)"),
    ],
)
def test_unexpected_shape_names_the_field(payload: Any, expected: str) -> None:
    respx.post(URL).respond(json=payload)
    assert error_for() == expected


# Failures


@respx.mock
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (500, "target returned HTTP 500 Internal Server Error"),
        (401, "target returned HTTP 401 Unauthorized (check target.headers)"),
        (307, "target returned HTTP 307 Temporary Redirect (redirects are not followed)"),
        (599, "target returned HTTP 599"),
    ],
)
def test_http_error(status: int, expected: str) -> None:
    respx.post(URL).respond(status, headers={"location": "http://other.test/"})
    assert error_for() == expected


@respx.mock
@pytest.mark.parametrize("content", [b"<html>", b"", b"\xff\xfe\xfa"])
def test_bad_json(content: bytes) -> None:
    respx.post(URL).respond(200, content=content)
    assert error_for() == "target response is not valid JSON"


@respx.mock
@pytest.mark.parametrize(
    ("exception", "expected"),
    [
        (httpx.ReadTimeout, "no response within 60 seconds (target.timeout_s)"),
        (httpx.ConnectError, "could not connect to rag.test"),
        (httpx.RemoteProtocolError, "request failed (RemoteProtocolError)"),
    ],
)
def test_transport_error(exception: type[httpx.HTTPError], expected: str) -> None:
    respx.post(URL).mock(side_effect=exception)
    assert error_for() == expected


@respx.mock
def test_timeout_covers_the_whole_request() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json=ANSWER)

    respx.post(URL).mock(side_effect=slow)
    assert error_for(timeout_s=0.05) == "no response within 0.05 seconds (target.timeout_s)"


# Secrets


def echo(request: httpx.Request) -> httpx.Response:
    """A debug page that repeats the request headers, as some frameworks do."""
    return httpx.Response(500, text=str(request.headers.raw))


def fail_with(message: str) -> Callable[[httpx.Request], httpx.Response]:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError(f"{message} {request.headers['x-api-key']}")

    return fail


@respx.mock
@pytest.mark.parametrize(
    "effect",
    [
        pytest.param(echo, id="500-echoing-headers"),
        pytest.param(fail_with("Illegal header value"), id="exception-with-the-value"),
        pytest.param(
            [httpx.Response(200, text=f"not json {SECRET}")], id="bad-json-with-the-value"
        ),
        pytest.param(httpx.ReadTimeout, id="timeout"),
    ],
)
def test_secret_never_appears_in_error_output(
    effect: Any, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG)
    respx.post(URL).mock(side_effect=effect)
    with pytest.raises(TargetError) as error:
        ask(headers=HEADERS, environ=ENV)

    logging.getLogger("test").error("case failed", exc_info=error.value)
    printed = capsys.readouterr()
    output = "".join(
        [
            str(error.value),
            repr(error.value),
            repr(error.value.__context__),
            repr(error.value.__cause__),
            "".join(traceback.format_exception(error.value)),
            caplog.text,
            printed.out,
            printed.err,
        ]
    )
    assert "case failed" in output
    assert SECRET not in output


@respx.mock
def test_secret_echoed_in_a_good_response_is_removed() -> None:
    respx.post(URL).respond(
        json={"answer": f"a {SECRET}", "debug": {SECRET: [f"Bearer {SECRET}", 1]}}
    )
    reply = ask(headers=HEADERS, environ=ENV)
    assert SECRET not in json.dumps(reply.raw) + repr(reply)
    assert reply.response.answer == "a ***"


@respx.mock
def test_url_credentials_are_not_in_errors() -> None:
    respx.post(url__startswith="http://").mock(side_effect=httpx.ConnectError)
    message = error_for(url=f"http://user:{SECRET}@rag.test:8000/ask?key={SECRET}")
    assert message == "could not connect to rag.test:8000"


@pytest.mark.parametrize("bad", ["\n", "\r", "é", "\x00"])
def test_value_that_cannot_be_a_header_is_rejected_without_showing_it(bad: str) -> None:
    with pytest.raises(ConfigError) as error:
        HttpAdapter(target(headers=HEADERS), {"RAG_KEY": SECRET + bad})
    assert str(error.value) == (
        "target.headers.Authorization: value has a line break or a character not allowed in headers"
    )
    assert error.value.__context__ is None


def test_unset_variable_fails_when_the_adapter_is_created() -> None:
    with pytest.raises(ConfigError, match="RAG_KEY is not set"):
        HttpAdapter(target(headers=HEADERS), {})


def test_adapter_repr_hides_the_secret() -> None:
    adapter = HttpAdapter(target(headers=HEADERS), ENV)
    assert SECRET not in repr(adapter)
    asyncio.run(adapter.aclose())
