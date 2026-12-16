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
from ragdiff.config import Config, ConfigError, HttpTarget
from ragdiff.redact import Redactor

URL = "http://rag.test/ask"
ANSWER = {"answer": "4 books"}
SECRET = "s3cr3t-value-123"
HEADERS = {"Authorization": "Bearer ${RAG_KEY}", "X-Api-Key": "${RAG_KEY}"}
ENV = {"RAG_KEY": SECRET}


def target(**fields: Any) -> HttpTarget:
    return HttpTarget.model_validate({"type": "http", "url": URL, **fields})


def adapter_for(target: HttpTarget, environ: dict[str, str]) -> HttpAdapter:
    config = Config.model_validate({"dataset": "d.jsonl", "target": target})
    return HttpAdapter(target, environ, Redactor(config, environ))


def ask(
    question: str = "How many?",
    lang: str = "en",
    environ: dict[str, str] | None = None,
    **fields: Any,
) -> TargetReply:
    async def run() -> TargetReply:
        async with adapter_for(target(**fields), environ or {}) as adapter:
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
        (304, "target returned HTTP 304 Not Modified"),
        (599, "target returned HTTP 599"),
    ],
)
def test_http_error(status: int, expected: str) -> None:
    respx.post(URL).respond(status)
    assert error_for() == expected


@respx.mock
@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (500, "KeyError: 'question'", "target returned HTTP 500: KeyError: 'question'"),
        (422, '{"detail": "bad"}', 'target returned HTTP 422: {"detail": "bad"}'),
        (401, "no key", "target returned HTTP 401 (check target.headers): no key"),
        (500, "  line one\n\n  line\ttwo ", "target returned HTTP 500: line one line two"),
        (500, "red \x1b[31mtext\x00", "target returned HTTP 500: red [31mtext"),
        (500, "ত্রুটি", "target returned HTTP 500: ত্রুটি"),
        (500, " \n ", "target returned HTTP 500 Internal Server Error"),
    ],
)
def test_error_body_is_shown(status: int, body: str, expected: str) -> None:
    respx.post(URL).respond(status, text=body)
    assert error_for() == expected


@respx.mock
def test_long_error_body_is_cut() -> None:
    respx.post(URL).respond(500, text="x" * 500)
    assert error_for() == f"target returned HTTP 500: {'x' * 200}…"


# Redirects


def redirect(status: int, location: str) -> httpx.Response:
    return httpx.Response(status, headers={"location": location})


@respx.mock
@pytest.mark.parametrize("status", [301, 302, 307, 308])
@pytest.mark.parametrize("location", ["/ask/", "http://rag.test/ask/", "http://RAG.test:80/ask/"])
def test_same_origin_redirect_keeps_method_body_and_headers(status: int, location: str) -> None:
    respx.post(URL).mock(return_value=redirect(status, location))
    final = respx.post("http://rag.test/ask/").respond(json=ANSWER)
    assert ask("hi", headers=HEADERS, environ=ENV).response.answer == "4 books"
    assert sent_json(final) == {"question": "hi"}
    assert final.calls.last.request.headers["x-api-key"] == SECRET


@respx.mock
def test_see_other_redirect_is_followed_with_get() -> None:
    respx.post(URL).mock(return_value=redirect(303, "/result/7"))
    final = respx.get("http://rag.test/result/7").respond(json=ANSWER)
    assert ask().response.answer == "4 books"
    assert final.calls.last.request.content == b""


@respx.mock
def test_http_to_https_on_the_same_host_is_followed() -> None:
    respx.post(URL).mock(return_value=redirect(301, "https://rag.test/ask"))
    final = respx.post("https://rag.test/ask").respond(json=ANSWER)
    assert ask("hi").response.answer == "4 books"
    assert sent_json(final) == {"question": "hi"}


@respx.mock
@pytest.mark.parametrize(
    ("url", "location", "named"),
    [
        pytest.param(URL, "http://other.test/ask", "other.test", id="other-host"),
        pytest.param(URL, "https://other.test/ask", "other.test", id="other-host-https"),
        pytest.param(URL, "//other.test/ask", "other.test", id="scheme-relative"),
        pytest.param(URL, "http://rag.test.evil.test/", "rag.test.evil.test", id="lookalike"),
        pytest.param(URL, "http://rag.test@evil.test/", "evil.test", id="userinfo-trick"),
        pytest.param(URL, "http://rag.test:8000/ask", "rag.test:8000", id="other-port"),
        pytest.param(URL, "https://rag.test:8443/ask", "rag.test:8443", id="https-other-port"),
        pytest.param("http://rag.test:8000/ask", "https://rag.test/ask", "rag.test", id="8000-443"),
        pytest.param("https://rag.test/ask", URL, "rag.test", id="https-to-http"),
    ],
)
def test_other_redirects_are_refused_without_sending_headers(
    url: str, location: str, named: str
) -> None:
    first = respx.post(url).mock(return_value=redirect(307, location))
    message = error_for(url=url, headers=HEADERS, environ=ENV)
    scheme = "https" if location.startswith("https") else "http"
    assert message == (
        f"target redirected to a different address, {scheme}://{named}, which is not followed "
        "(set target.url to the final address if you trust it)"
    )
    assert len(respx.calls) == first.call_count == 1


@respx.mock
def test_redirect_loop_stops() -> None:
    route = respx.post(URL).mock(return_value=redirect(307, "/ask"))
    assert error_for() == "target redirected more than 5 times"
    assert route.call_count == 6


@respx.mock
def test_redirect_without_a_usable_location() -> None:
    route = respx.post(URL)
    route.respond(307)
    assert error_for() == "target returned HTTP 307 Temporary Redirect"
    route.mock(return_value=redirect(307, "http://rag.test:abc/"))
    assert error_for() == "request failed (RemoteProtocolError)"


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
def test_secret_echoed_in_an_error_body_is_redacted() -> None:
    respx.post(URL).respond(500, text=f"bad headers: Authorization='Bearer {SECRET}' ({SECRET})")
    message = error_for(headers=HEADERS, environ=ENV)
    assert SECRET not in message
    assert message == "target returned HTTP 500: bad headers: Authorization='***' (***)"


@respx.mock
def test_secret_is_redacted_before_the_body_is_cut() -> None:
    respx.post(URL).respond(500, text="x" * 190 + SECRET)
    assert "s3cr" not in error_for(headers=HEADERS, environ=ENV)


@respx.mock
@pytest.mark.parametrize(
    "body",
    [
        pytest.param('{"key": "p\\"<a&b>/1"}', id="json"),
        pytest.param("key p&quot;&lt;a&amp;b&gt;/1", id="html"),
        pytest.param("?key=p%22%3Ca%26b%3E%2F1", id="url"),
    ],
)
def test_escaped_secret_in_an_error_body_is_redacted(body: str) -> None:
    respx.post(URL).respond(500, text=body)
    message = error_for(headers={"X": "${K}"}, environ={"K": 'p"<a&b>/1'})
    assert "***" in message
    assert "b" not in message.split(":", 1)[1].replace("***", "")


@respx.mock
def test_harmless_headers_stay_readable_in_error_bodies() -> None:
    respx.post(URL).respond(415, text=f"expected application/json v2, key {SECRET}")
    headers = {**HEADERS, "Content-Type": "application/json", "X-Version": "v2"}
    message = error_for(headers=headers, environ=ENV)
    assert message == "target returned HTTP 415: expected application/json v2, key ***"


@respx.mock
def test_other_secrets_in_the_environment_are_redacted() -> None:
    environ = {"OPENAI_API_KEY": SECRET}
    route = respx.post(URL)
    route.respond(500, text=f"openai rejected {SECRET}")
    assert error_for(environ=environ) == "target returned HTTP 500: openai rejected ***"
    route.respond(json={"answer": f"key {SECRET}"})
    assert ask(environ=environ).raw == {"answer": "key ***"}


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
        adapter_for(target(headers=HEADERS), {"RAG_KEY": SECRET + bad})
    assert str(error.value) == (
        "target.headers.Authorization: value has a line break or a character not allowed in headers"
    )
    assert error.value.__context__ is None


def test_unset_variable_fails_when_the_adapter_is_created() -> None:
    with pytest.raises(ConfigError, match="RAG_KEY is not set"):
        adapter_for(target(headers=HEADERS), {})


def test_adapter_repr_hides_the_secret() -> None:
    adapter = adapter_for(target(headers=HEADERS), ENV)
    assert SECRET not in repr(adapter)
    asyncio.run(adapter.aclose())
