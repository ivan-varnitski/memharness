"""Tests for the OpenAI-compatible client (`memh.models.client`). No test touches the network."""

import importlib
import inspect
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion

import memh.models
from memh.config import ModelEndpoint
from memh.models.base import ModelError, ModelReply
from memh.models.client import OpenAIClient
from memh.schema import Message, ToolCall, ToolSpec

BASE_URL = "http://model.invalid/v1"
KEY_VAR = "MEMH_TEST_KEY"
SECRET = "sk-test-9f3c1a7b5e2d4c6f8a0b"
REQUEST = httpx2.Request("POST", f"{BASE_URL}/chat/completions")

SEARCH = ToolSpec(
    name="search",
    description="Search memory.",
    parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
)
WRITE = ToolSpec(name="write", description="Write a file.", parameters={"type": "object"})


# Helpers


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's keys and proxies away from the SDK."""
    for name in ("OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.delenv(KEY_VAR, raising=False)


def endpoint(**changes: Any) -> ModelEndpoint:
    return ModelEndpoint(**{"base_url": BASE_URL, "model": "test-model", **changes})


def user(text: str) -> Message:
    return Message(role="user", content=text)


def function_call(call_id: str | None, name: str, arguments: str) -> dict[str, Any]:
    call: dict[str, Any] = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        call["id"] = call_id
    return call


def body(
    content: str | None = "ok",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = "stop",
    usage: tuple[int, int] | None = (11, 7),
) -> dict[str, Any]:
    """The JSON of a chat completion."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    data: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "served-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage is not None:
        data["usage"] = {
            "prompt_tokens": usage[0],
            "completion_tokens": usage[1],
            "total_tokens": usage[0] + usage[1],
        }
    return data


def completion(content: str | None = "ok", **kwargs: Any) -> ChatCompletion:
    """A completion as the SDK builds it: without validation."""
    return ChatCompletion.construct(**body(content, **kwargs))


class FakeSDK:
    """Stands in for `openai.OpenAI`; `answer` gets the arguments of each `create` call."""

    def __init__(self, answer: Callable[[dict[str, Any]], Any]) -> None:
        self.requests: list[dict[str, Any]] = []
        self._answer = answer
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        # Leaving an argument out and passing the SDK's "not given" marker are the same thing.
        sent = {
            name: value
            for name, value in kwargs.items()
            if not isinstance(value, (type(openai.NOT_GIVEN), type(openai.omit)))
        }
        self.requests.append(json.loads(json.dumps(sent)))
        result = self._answer(sent)
        if isinstance(result, Exception):
            raise result
        return result


def scripted(*results: Any) -> FakeSDK:
    remaining = iter(results)
    return FakeSDK(lambda request: next(remaining))


def make(sdk: Any, sleeps: list[float] | None = None, **endpoint_changes: Any) -> OpenAIClient:
    record = sleeps if sleeps is not None else []
    return OpenAIClient(endpoint(**endpoint_changes), sdk=sdk, sleep=record.append)


def status_error(
    status: int, cls: type[openai.APIStatusError] = openai.APIStatusError, text: str = "failed"
) -> openai.APIStatusError:
    return cls(text, response=httpx2.Response(status, request=REQUEST), body=None)


RETRYABLE: dict[str, Callable[[], Exception]] = {
    "rate-limit": lambda: status_error(429, openai.RateLimitError),
    "timeout": lambda: openai.APITimeoutError(request=REQUEST),
    "connection": lambda: openai.APIConnectionError(request=REQUEST),
    "500": lambda: status_error(500, openai.InternalServerError),
    "502": lambda: status_error(502, openai.InternalServerError),
    "503-plain": lambda: status_error(503),
    "599": lambda: status_error(599),
}


def send(messages: list[Message]) -> list[dict[str, Any]]:
    """Return the OpenAI messages the client sends for `messages`."""
    sdk = scripted(completion())
    make(sdk).chat(messages, [], seed=0)
    return sdk.requests[0]["messages"]


def receive(content: str | None = "ok", **kwargs: Any) -> ModelReply:
    sdk = scripted(completion(content, **kwargs))
    return make(sdk).chat([user("q")], [SEARCH], seed=0)


# Interface


def test_signatures() -> None:
    positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
    keyword = inspect.Parameter.KEYWORD_ONLY
    empty = inspect.Parameter.empty

    def shape(function: Callable[..., Any]) -> list[tuple[str, Any, Any]]:
        params = inspect.signature(function).parameters.values()
        return [(p.name, p.kind, p.default) for p in params]

    assert shape(OpenAIClient.__init__) == [
        ("self", positional, empty),
        ("endpoint", positional, empty),
        ("sdk", positional, None),
        ("sleep", positional, time.sleep),
        ("live", positional, None),
    ]
    assert shape(OpenAIClient.chat) == [
        ("self", positional, empty),
        ("messages", positional, empty),
        ("tools", positional, empty),
        ("seed", keyword, empty),
        ("max_tokens", keyword, None),
    ]


@pytest.mark.parametrize("name", ["qwen3-32b", "gpt-test-mini"])
def test_model_is_the_endpoints_model(name: str) -> None:
    assert make(scripted(), model=name).model == name


# Building the SDK


class Built:
    """What `openai.OpenAI` was built with; its requests go to `handler`, not the network."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.kwargs: list[dict[str, Any]] = []
        self.requests: list[httpx2.Request] = []
        self.handler: Callable[[httpx2.Request], httpx2.Response] = lambda request: httpx2.Response(
            200, json=body()
        )
        original = openai.OpenAI.__init__

        def init(sdk: openai.OpenAI, **kwargs: Any) -> None:
            self.kwargs.append(dict(kwargs))
            kwargs["http_client"] = httpx2.Client(transport=httpx2.MockTransport(self._handle))
            original(sdk, **kwargs)

        monkeypatch.setattr(openai.OpenAI, "__init__", init)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.handler(request)


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> Built:
    return Built(monkeypatch)


@pytest.mark.parametrize(
    ("base_url", "key"),
    [(BASE_URL, SECRET), ("https://other.invalid:8443/api/v1", "another-key-123456")],
)
def test_builds_the_sdk_from_the_endpoint(
    built: Built, monkeypatch: pytest.MonkeyPatch, base_url: str, key: str
) -> None:
    monkeypatch.setenv(KEY_VAR, key)
    client = OpenAIClient(endpoint(base_url=base_url, api_key_env=KEY_VAR))
    assert len(built.kwargs) == 1
    kwargs = built.kwargs[0]
    assert kwargs["base_url"] == base_url
    assert kwargs["api_key"] == key
    assert kwargs["max_retries"] == 0
    assert kwargs["timeout"] == 600

    assert client.chat([user("q")], [], seed=1).message.content == "ok"
    (request,) = built.requests
    assert str(request.url) == f"{base_url}/chat/completions"
    assert request.headers["authorization"] == f"Bearer {key}"


def test_api_key_env_none_sends_a_placeholder(
    built: Built, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NONE", "must-not-be-read")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
    client = OpenAIClient(endpoint(api_key_env="NONE"))
    assert built.kwargs[0]["api_key"] == "none"
    client.chat([user("q")], [], seed=1)
    assert built.requests[0].headers["authorization"] == "Bearer none"


@pytest.mark.parametrize("variable", [KEY_VAR, "SOME_OTHER_PROVIDER_KEY"])
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_missing_key_raises_and_names_the_variable(
    built: Built, monkeypatch: pytest.MonkeyPatch, variable: str, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, value)
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)  # no fallback to the SDK's own variable
    with pytest.raises(ModelError) as excinfo:
        OpenAIClient(endpoint(api_key_env=variable))
    assert variable in str(excinfo.value)
    assert SECRET not in str(excinfo.value) + repr(excinfo.value)
    assert built.requests == []


# The request


@pytest.mark.parametrize(("temperature", "seed"), [(0.0, 0), (0.7, 12345)])
def test_minimal_request(temperature: float, seed: int) -> None:
    sdk = scripted(completion())
    make(sdk, temperature=temperature, model="m-1").chat([user("hi")], [], seed=seed)
    (request,) = sdk.requests
    assert request.pop("stream", False) is False
    assert request == {
        "model": "m-1",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": temperature,
        "seed": seed,
    }


@pytest.mark.parametrize("max_tokens", [1, 4096])
def test_tools_and_max_tokens_are_sent_when_given(max_tokens: int) -> None:
    sdk = scripted(completion())
    make(sdk).chat([user("hi")], [SEARCH, WRITE], seed=3, max_tokens=max_tokens)
    request = sdk.requests[0]
    assert request.pop("stream", False) is False
    assert set(request) == {"model", "messages", "temperature", "seed", "tools", "max_tokens"}
    assert request["max_tokens"] == max_tokens
    assert request["tools"] == [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in (SEARCH, WRITE)
    ]


def test_plain_messages() -> None:
    sent = send(
        [
            Message(role="system", content="Be brief."),
            user("What day?\nTell me ✓"),
            Message(role="assistant", content="Friday."),
            user(""),
        ]
    )
    assert sent == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What day?\nTell me ✓"},
        {"role": "assistant", "content": "Friday."},
        {"role": "user", "content": ""},
    ]


@pytest.mark.parametrize(("content", "sent_content"), [("", None), ("Looking.", "Looking.")])
def test_assistant_message_with_tool_calls(content: str, sent_content: str | None) -> None:
    first = {"q": "deploy ✓", "k": 5, "tags": ["a", "b"], "opts": {"x": None, "y": True}}
    message = Message(
        role="assistant",
        content=content,
        tool_calls=[
            ToolCall(id="abc", name="search", args=first),
            ToolCall(id="call-2", name="write", args={}),
        ],
    )
    (sent,) = send([message])
    assert set(sent) == {"role", "content", "tool_calls"}
    assert sent["role"] == "assistant"
    assert sent["content"] == sent_content
    calls = sent["tool_calls"]
    assert [(c["id"], c["type"], c["function"]["name"]) for c in calls] == [
        ("abc", "function", "search"),
        ("call-2", "function", "write"),
    ]
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [first, {}]


def test_tool_messages() -> None:
    sent = send(
        [
            Message(role="tool", content="two hits", tool_call_id="abc"),
            Message(role="tool", content="", tool_call_id="call-2"),
        ]
    )
    assert sent == [
        {"role": "tool", "content": "two hits", "tool_call_id": "abc"},
        {"role": "tool", "content": "", "tool_call_id": "call-2"},
    ]


# The reply


@pytest.mark.parametrize(("content", "expected"), [("Friday", "Friday"), ("", ""), (None, "")])
def test_text_reply(content: str | None, expected: str) -> None:
    reply = receive(content)
    assert isinstance(reply, ModelReply)
    assert reply.message == Message(role="assistant", content=expected)


def test_only_the_first_choice_is_used() -> None:
    data = body("first", finish_reason="length")
    data["choices"].append(
        {"index": 1, "message": {"role": "assistant", "content": "second"}, "finish_reason": "stop"}
    )
    sdk = scripted(ChatCompletion.construct(**data))
    reply = make(sdk).chat([user("q")], [], seed=0)
    assert reply.message.content == "first"
    assert reply.finish_reason == "length"


def test_tool_calls_are_parsed() -> None:
    reply = receive(
        None,
        tool_calls=[
            function_call("id-x", "search", '{"q": "a ✓", "k": 3}'),
            function_call("id-y", "write", '{ "lines": [1, 2],\n "meta": {"n": null} }'),
        ],
    )
    assert reply.message == Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(id="id-x", name="search", args={"q": "a ✓", "k": 3}),
            ToolCall(id="id-y", name="write", args={"lines": [1, 2], "meta": {"n": None}}),
        ],
    )


INVALID = [
    "not json",
    '{"q": "unterminated',
    "{'q': 'single quotes'}",
    '{"a": 1} trailing',
    "[1, 2]",
    "[]",
    "3",
    '"a string"',
    "true",
    "null",
]


@pytest.mark.parametrize("raw", INVALID)
def test_arguments_that_are_not_an_object(raw: str) -> None:
    reply = receive(tool_calls=[function_call("id-1", "search", raw)])
    assert reply.message.tool_calls == [ToolCall(id="id-1", name="search", args={"_invalid": raw})]


@pytest.mark.parametrize("arguments", ["", "{}"])
def test_empty_arguments(arguments: str) -> None:
    reply = receive(tool_calls=[function_call("id-1", "done", arguments)])
    assert reply.message.tool_calls == [ToolCall(id="id-1", name="done", args={})]


@pytest.mark.parametrize("raw", INVALID + ["  [1,\n\t2 ]  ", "ünï {"])
def test_invalid_arguments_are_sent_back_unchanged(raw: str) -> None:
    sdk = scripted(completion(tool_calls=[function_call("id-1", "search", raw)]), completion())
    client = make(sdk)
    history = [user("q")]
    history.append(client.chat(history, [SEARCH], seed=0).message)
    history.append(Message(role="tool", content="bad arguments", tool_call_id="id-1"))
    client.chat(history, [SEARCH], seed=0)
    assert sdk.requests[1]["messages"][1]["tool_calls"][0]["function"]["arguments"] == raw


def test_invalid_arguments_are_sent_back_by_any_client() -> None:
    raw = '{"q": oops}'
    message = Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(id="a", name="search", args={"_invalid": raw}),
            ToolCall(id="b", name="search", args={"q": "fine"}),
        ],
    )
    calls = send([message])[0]["tool_calls"]
    assert calls[0]["function"]["arguments"] == raw
    assert json.loads(calls[1]["function"]["arguments"]) == {"q": "fine"}


@pytest.mark.parametrize("missing", [None, ""], ids=["absent", "empty"])
def test_tool_calls_without_ids_are_numbered(missing: str | None) -> None:
    calls = [function_call(missing, name, "{}") for name in ("search", "write", "search")]
    sdk = scripted(completion(tool_calls=calls), completion(tool_calls=calls[:2]))
    client = make(sdk)
    first = client.chat([user("q")], [SEARCH], seed=0)
    second = client.chat([user("q")], [SEARCH], seed=0)
    assert [c.id for c in first.message.tool_calls] == ["call-1", "call-2", "call-3"]
    assert [c.id for c in second.message.tool_calls] == ["call-1", "call-2"]  # starts again


def test_given_id_is_kept_next_to_a_missing_one() -> None:
    reply = receive(
        tool_calls=[function_call(None, "search", "{}"), function_call("srv-9", "write", "{}")]
    )
    assert [c.id for c in reply.message.tool_calls] == ["call-1", "srv-9"]


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("stop", "stop"),
        ("length", "length"),
        ("tool_calls", "tool_calls"),
        ("content_filter", "content_filter"),
        (None, "stop"),
    ],
)
def test_finish_reason(given: str | None, expected: str) -> None:
    assert receive(finish_reason=given).finish_reason == expected


# Lone surrogates


def assert_storable(reply: ModelReply) -> None:
    json.dumps(reply.model_dump(), ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\ud800", "\ufffd"),
        ("a\udfffb", "a\ufffdb"),
        ("end \udbff", "end \ufffd"),
        ("\udc00\ud800", "\ufffd\ufffd"),  # wrong order: two lone surrogates, not a pair
        ("😀 \ud83d ✓ \ude00 👩‍💻", "😀 \ufffd ✓ \ufffd 👩‍💻"),
    ],
)
def test_lone_surrogates_in_text(text: str, expected: str) -> None:
    reply = receive(text)
    assert reply.message.content == expected
    assert_storable(reply)


VALID_TEXT = "😀🏳️‍🌈 ünï 中文 \x00\t\n \ud7ff\ue000\ufffd\U0010ffff \\ud800"


def test_valid_text_is_unchanged() -> None:
    arguments = {VALID_TEXT: [VALID_TEXT, {"k": VALID_TEXT}]}
    reply = receive(
        VALID_TEXT,
        tool_calls=[
            function_call("id-😀", "tool-✓", json.dumps(arguments)),  # emoji as escaped pairs
            function_call("id-2", "search", json.dumps(arguments, ensure_ascii=False)),
            function_call("id-3", "search", "not json " + VALID_TEXT),
        ],
    )
    assert reply.message.content == VALID_TEXT
    assert reply.message.tool_calls == [
        ToolCall(id="id-😀", name="tool-✓", args=arguments),
        ToolCall(id="id-2", name="search", args=arguments),
        ToolCall(id="id-3", name="search", args={"_invalid": "not json " + VALID_TEXT}),
    ]


def test_lone_surrogates_in_tool_names_and_ids() -> None:
    reply = receive(tool_calls=[function_call("id\ud800-1", "sea\udc00rch", "{}")])
    assert reply.message.tool_calls == [ToolCall(id="id\ufffd-1", name="sea\ufffdrch", args={})]
    assert_storable(reply)


@pytest.mark.parametrize("ensure_ascii", [True, False], ids=["escaped", "literal"])
def test_lone_surrogates_in_argument_keys_and_values(ensure_ascii: bool) -> None:
    given = {
        "k\ud800": "v\udfff",
        "list": ["\udc00", ["deep \ud812", 3, None, True]],
        "outer": {"mid\udabc": [{"inner\udddd": "x\ud800y 😀"}]},
    }
    raw = json.dumps(given, ensure_ascii=ensure_ascii)
    reply = receive(tool_calls=[function_call("id-1", "write", raw)])
    assert reply.message.tool_calls[0].args == {
        "k\ufffd": "v\ufffd",
        "list": ["\ufffd", ["deep \ufffd", 3, None, True]],
        "outer": {"mid\ufffd": [{"inner\ufffd": "x\ufffdy 😀"}]},
    }
    assert_storable(reply)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("not json \ud800", "not json \ufffd"),
        ('["\udfff", "😀"]', '["\ufffd", "😀"]'),
    ],
)
def test_lone_surrogates_in_invalid_arguments(raw: str, expected: str) -> None:
    reply = receive(tool_calls=[function_call("id-1", "search", raw)])
    assert reply.message.tool_calls[0].args == {"_invalid": expected}
    assert_storable(reply)


def test_lone_surrogates_in_an_http_response() -> None:
    data = body(
        "a\ud800 😀",
        tool_calls=[function_call("i\udc00", "n\ud800", '{"\\ud800": ["\\udfff"]}')],
    )
    # `json.dumps` writes surrogates as \uXXXX escapes, as a server would.
    response = httpx2.Response(
        200, content=json.dumps(data).encode(), headers={"content-type": "application/json"}
    )
    sdk, _ = real_sdk(response)
    reply = make(sdk).chat([user("q")], [SEARCH], seed=0)
    assert reply.message == Message(
        role="assistant",
        content="a\ufffd 😀",
        tool_calls=[ToolCall(id="i\ufffd", name="n\ufffd", args={"\ufffd": ["\ufffd"]})],
    )
    assert_storable(reply)


# Usage


@pytest.mark.parametrize("usage", [(11, 7), (90210, 1), (0, 0)])
def test_usage_is_taken_from_the_endpoint(usage: tuple[int, int]) -> None:
    reply = receive("some longer reply text", usage=usage)
    assert (reply.tokens_in, reply.tokens_out) == usage
    assert reply.usage_estimated is False


# All counted lengths below are multiples of 4, so rounding per piece or over the joined text
# gives the same number.


def test_missing_usage_is_estimated_for_text() -> None:
    messages = [
        Message(role="system", content="s" * 40),  # 10
        user("u" * 8),  # 2
        user(""),  # 0
    ]
    sdk = scripted(completion("r" * 20, usage=None))  # 5
    long_tool = ToolSpec(name="t", description="d" * 400, parameters={"type": "object"})
    reply = make(sdk).chat(messages, [long_tool], seed=0)
    assert reply.tokens_in == 12  # 10 + 2 + 0; tool specs are not message contents
    assert reply.tokens_out == 5
    assert reply.usage_estimated is True


def test_missing_usage_counts_tool_arguments_of_the_reply() -> None:
    history = [
        user("u" * 16),  # 4
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="a", name="search", args={"q": "h" * 400})],
        ),
        Message(role="tool", content="t" * 24, tool_call_id="a"),  # 6
    ]
    first = '{"q": "abcdefg"}'  # 16 characters -> 4
    second = '{"p": "' + "z" * 31 + '"}'  # 7 + 31 + 2 = 40 characters -> 10
    reply_body = completion(
        "c" * 12,  # 3
        tool_calls=[
            function_call("b", "a_tool_with_a_long_name", first),
            function_call("c", "another_long_tool_name", second),
        ],
        usage=None,
    )
    reply = make(scripted(reply_body)).chat(history, [SEARCH], seed=0)
    assert reply.tokens_in == 10  # 4 + 0 + 6; contents only
    assert reply.tokens_out == 17  # 3 + 4 + 10
    assert reply.usage_estimated is True


# Retries


@pytest.mark.parametrize("kind", RETRYABLE)
@pytest.mark.parametrize(
    ("failures", "expected_sleeps"),
    [(1, [1]), (2, [1, 2]), (3, [1, 2, 4]), (4, [1, 2, 4, 8])],
)
def test_retries_until_success(kind: str, failures: int, expected_sleeps: list[int]) -> None:
    sdk = scripted(*[RETRYABLE[kind]() for _ in range(failures)], completion("done"))
    sleeps: list[float] = []
    reply = make(sdk, sleeps).chat([user("q")], [SEARCH], seed=5, max_tokens=9)
    assert reply.message.content == "done"
    assert sleeps == expected_sleeps
    assert len(sdk.requests) == failures + 1
    assert all(request == sdk.requests[0] for request in sdk.requests)


@pytest.mark.parametrize("kind", RETRYABLE)
def test_gives_up_after_four_retries(kind: str) -> None:
    errors = [RETRYABLE[kind]() for _ in range(5)]
    sdk = scripted(*errors, completion())
    sleeps: list[float] = []
    with pytest.raises(ModelError) as excinfo:
        make(sdk, sleeps).chat([user("q")], [], seed=0)
    assert excinfo.value.__cause__ is errors[-1]
    assert len(sdk.requests) == 5
    assert sleeps == [1, 2, 4, 8]


def test_mixed_errors_share_one_retry_budget() -> None:
    errors = [RETRYABLE[k]() for k in ("timeout", "rate-limit", "500", "connection", "599")]
    sdk = scripted(*errors, completion())
    sleeps: list[float] = []
    with pytest.raises(ModelError) as excinfo:
        make(sdk, sleeps).chat([user("q")], [], seed=0)
    assert excinfo.value.__cause__ is errors[-1]
    assert sleeps == [1, 2, 4, 8]


def test_each_call_has_its_own_retry_budget() -> None:
    failing = [RETRYABLE["500"]() for _ in range(5)]
    again = [RETRYABLE["500"]() for _ in range(4)]
    sdk = scripted(*failing, *again, completion("recovered"))
    sleeps: list[float] = []
    client = make(sdk, sleeps)
    with pytest.raises(ModelError):
        client.chat([user("q")], [], seed=0)
    assert client.chat([user("q")], [], seed=0).message.content == "recovered"
    assert sleeps == [1, 2, 4, 8, 1, 2, 4, 8]


@pytest.mark.parametrize(
    ("status", "cls"),
    [
        (400, openai.BadRequestError),
        (401, openai.AuthenticationError),
        (403, openai.PermissionDeniedError),
        (404, openai.NotFoundError),
        (408, openai.APIStatusError),
        (409, openai.ConflictError),
        (422, openai.UnprocessableEntityError),
        (499, openai.APIStatusError),
    ],
)
def test_other_status_errors_are_not_retried(status: int, cls: type[openai.APIStatusError]) -> None:
    sdk = scripted(status_error(status, cls), completion())
    sleeps: list[float] = []
    with pytest.raises(ModelError):
        make(sdk, sleeps).chat([user("q")], [], seed=0)
    assert len(sdk.requests) == 1
    assert sleeps == []


def test_non_retryable_error_after_a_retry_stops_at_once() -> None:
    sdk = scripted(RETRYABLE["500"](), status_error(400, openai.BadRequestError), completion())
    sleeps: list[float] = []
    with pytest.raises(ModelError):
        make(sdk, sleeps).chat([user("q")], [], seed=0)
    assert len(sdk.requests) == 2
    assert sleeps == [1]


@pytest.mark.parametrize("choices", [[], None], ids=["empty", "null"])
def test_reply_without_choices(choices: list[Any] | None) -> None:
    data = body()
    data["choices"] = choices
    sdk = scripted(ChatCompletion.construct(**data), completion())
    sleeps: list[float] = []
    with pytest.raises(ModelError):
        make(sdk, sleeps).chat([user("q")], [], seed=0)
    assert len(sdk.requests) == 1
    assert sleeps == []


# Latency


class Clock:
    """A fake for every clock in `time`; it moves only when told to."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        for name in ("time", "monotonic", "perf_counter"):
            monkeypatch.setattr(time, name, lambda: self.now)
            monkeypatch.setattr(time, f"{name}_ns", lambda: round(self.now * 1e9))

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize(("failures", "duration"), [(0, 0.25), (0, 3.5), (2, 0.125), (4, 2.0)])
def test_latency_covers_the_successful_request_only(
    monkeypatch: pytest.MonkeyPatch, failures: int, duration: float
) -> None:
    clock = Clock(monkeypatch)
    # Import again, so that names bound with `from time import ...` see the fake clock too.
    monkeypatch.setattr(memh.models, "client", sys.modules["memh.models.client"])
    monkeypatch.delitem(sys.modules, "memh.models.client")
    module = importlib.import_module("memh.models.client")

    outcomes = [RETRYABLE["500"]() for _ in range(failures)] + [completion()]

    def answer(request: dict[str, Any]) -> Any:
        outcome = outcomes.pop(0)
        clock.advance(duration if isinstance(outcome, ChatCompletion) else 30.0)
        return outcome

    client = module.OpenAIClient(endpoint(), sdk=FakeSDK(answer), sleep=clock.advance)
    clock.advance(50.0)  # time between building the client and using it
    reply = client.chat([user("q")], [], seed=0)
    assert reply.latency_ms == pytest.approx(duration * 1000, abs=0.01)


# Through the real SDK


def real_sdk(*responses: httpx2.Response | type[Exception]) -> tuple[openai.OpenAI, list[Any]]:
    remaining = iter(responses)
    seen: list[Any] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        response = next(remaining)
        if isinstance(response, type):
            raise response("boom", request=request)
        return response

    sdk = openai.OpenAI(
        base_url=BASE_URL,
        api_key="none",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )
    return sdk, seen


def test_round_trip_through_the_real_sdk() -> None:
    sdk, seen = real_sdk(
        httpx2.Response(
            200,
            json=body(
                None,
                tool_calls=[function_call(None, "search", "{bad")],
                finish_reason=None,
                usage=None,
            ),
        ),
        httpx2.Response(200, json=body("Friday", usage=(33, 4))),
    )
    client = make(sdk)
    history = [user("u" * 8)]
    first = client.chat(history, [SEARCH], seed=7)
    assert first.message.tool_calls == [
        ToolCall(id="call-1", name="search", args={"_invalid": "{bad"})
    ]
    assert first.message.content == ""
    assert first.finish_reason == "stop"
    assert (first.tokens_in, first.tokens_out, first.usage_estimated) == (2, 1, True)

    history += [first.message, Message(role="tool", content="error", tool_call_id="call-1")]
    second = client.chat(history, [], seed=8, max_tokens=64)
    assert second.message == Message(role="assistant", content="Friday")
    assert (second.tokens_in, second.tokens_out, second.usage_estimated) == (33, 4, False)

    assert not seen[0].get("stream", False)
    assert "max_tokens" not in seen[0]
    assert seen[0]["seed"] == 7
    assert "tools" not in seen[1]
    assert seen[1]["max_tokens"] == 64
    assistant = seen[1]["messages"][1]
    assert assistant["content"] is None
    assert assistant["tool_calls"] == [
        {"id": "call-1", "type": "function", "function": {"name": "search", "arguments": "{bad"}}
    ]


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ConnectError,
        httpx2.ReadTimeout,
        httpx2.Response(429, json={"error": {"message": "slow down"}}),
        httpx2.Response(503, text="unavailable"),
    ],
    ids=["connect", "timeout", "429", "503"],
)
def test_real_sdk_errors_are_retried(failure: httpx2.Response | type[Exception]) -> None:
    sdk, seen = real_sdk(failure, httpx2.Response(200, json=body("back")))
    sleeps: list[float] = []
    assert make(sdk, sleeps).chat([user("q")], [], seed=0).message.content == "back"
    assert len(seen) == 2
    assert sleeps == [1]


def test_the_built_sdk_does_not_retry_by_itself(built: Built) -> None:
    built.handler = lambda request: httpx2.Response(500, text="broken")
    sleeps: list[float] = []
    client = OpenAIClient(endpoint(), sleep=sleeps.append)
    with pytest.raises(ModelError) as excinfo:
        client.chat([user("q")], [], seed=0)
    assert isinstance(excinfo.value.__cause__, openai.InternalServerError)
    assert len(built.requests) == 5
    assert sleeps == [1, 2, 4, 8]


# The key stays secret


@pytest.mark.parametrize(
    "status", [200, 400, 401, 429, 500], ids=["no-choices", "400", "401", "429", "500"]
)
def test_errors_and_reprs_do_not_contain_the_key(
    built: Built, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setenv(KEY_VAR, SECRET)
    echo = {"error": {"message": f"Incorrect API key provided: {SECRET}"}}
    built.handler = lambda request: httpx2.Response(status, json=echo)
    client = OpenAIClient(endpoint(api_key_env=KEY_VAR), sleep=lambda seconds: None)
    assert SECRET not in repr(client) + str(client)
    with pytest.raises(ModelError) as excinfo:
        client.chat([user("q")], [], seed=0)
    error = excinfo.value
    assert SECRET not in str(error)
    assert SECRET not in repr(error)
    assert SECRET not in repr(client) + str(client)


# Threads


def test_one_client_serves_several_threads() -> None:
    workers = 8
    attempts: dict[str, int] = {}
    lock = threading.Lock()

    def answer(request: dict[str, Any]) -> Any:
        text = request["messages"][0]["content"]
        with lock:
            attempts[text] = attempts.get(text, 0) + 1
            attempt = attempts[text]
        time.sleep(0)  # hand over to another thread
        if attempt <= 4:
            return RETRYABLE["500"]()
        number = int(text)
        return completion(
            f"reply to {text}",
            tool_calls=[function_call(None, "search", json.dumps({"n": number}))],
            usage=(number, number + 1),
        )

    client = make(FakeSDK(answer))
    start = threading.Barrier(workers)

    def run(worker: int) -> list[tuple[int, ModelReply]]:
        start.wait(timeout=10)
        numbers = range(worker * 10, worker * 10 + 10)
        return [(n, client.chat([user(str(n))], [SEARCH], seed=n)) for n in numbers]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [pair for batch in pool.map(run, range(workers)) for pair in batch]

    assert len(results) == 80
    for number, reply in results:
        assert reply.message.content == f"reply to {number}"
        assert reply.message.tool_calls == [
            ToolCall(id="call-1", name="search", args={"n": number})
        ]
        assert (reply.tokens_in, reply.tokens_out) == (number, number + 1)
    assert set(attempts.values()) == {5}


# Added after review


def test_a_missing_id_is_numbered_by_position() -> None:
    reply = receive(
        tool_calls=[function_call("srv-9", "search", "{}"), function_call(None, "write", "{}")]
    )
    assert [c.id for c in reply.message.tool_calls] == ["srv-9", "call-2"]


def assert_strict(reply: ModelReply) -> None:
    """The reply survives `model_dump_json` unchanged and holds nothing strict JSON rejects."""
    assert ModelReply.model_validate_json(reply.model_dump_json()) == reply
    json.dumps(reply.model_dump(), allow_nan=False, ensure_ascii=False).encode("utf-8")


def parsed(arguments: str) -> dict[str, Any]:
    reply = receive(tool_calls=[function_call("id-1", "search", arguments)])
    assert_strict(reply)
    return reply.message.tool_calls[0].args


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
@pytest.mark.parametrize(
    "template", ['{"x": @}', '{"a": {"b": [1, @]}}', '{"ok": 1, "x": [[{"y": @}]]}', "@"]
)
def test_numbers_that_are_not_finite(template: str, number: str) -> None:
    raw = template.replace("@", number)
    assert parsed(raw) == {"_invalid": raw}


def test_finite_numbers_and_their_names_as_text_are_valid() -> None:
    args = {"big": 1e308, "small": -1e308, "s": ["NaN", "Infinity", "-Infinity", "1e999"]}
    assert parsed(json.dumps(args)) == args


def nested(depth: int, kind: str) -> str:
    """Arguments nested `depth` levels deep; the arguments object is level 1."""
    opening, core, closing = ("[", "", "]") if kind == "list" else ('{"k": ', "1", "}")
    return '{"a": ' + opening * (depth - 1) + core + closing * (depth - 1) + "}"


@pytest.mark.parametrize("kind", ["list", "dict"])
@pytest.mark.parametrize("depth", [2, 89, 90] if sys.platform == "win32" else [2, 99, 100])
def test_nesting_up_to_100_levels(kind: str, depth: int) -> None:
    raw = nested(depth, kind)
    assert parsed(raw) == json.loads(raw)


@pytest.mark.parametrize("kind", ["list", "dict"])
@pytest.mark.parametrize("depth", [101, 500, 100_000])
def test_nesting_beyond_100_levels(kind: str, depth: int) -> None:
    raw = nested(depth, kind)
    assert parsed(raw) == {"_invalid": raw}


def test_brackets_in_strings_and_siblings_do_not_add_depth() -> None:
    args = {"s": "[{" * 200, "many": [[] for _ in range(200)]}
    assert parsed(json.dumps(args)) == args


def with_arguments(arguments: Any, **kwargs: Any) -> ChatCompletion:
    call = {"id": "id-1", "type": "function", "function": {"name": "s", "arguments": arguments}}
    return completion(tool_calls=[call], **kwargs)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({}, {}),
        ({"q": "a ✓", "n": [1, {"m": None}]}, {"q": "a ✓", "n": [1, {"m": None}]}),
        ({"k\ud800": "v\udfff"}, {"k\ufffd": "v\ufffd"}),
    ],
)
def test_arguments_sent_as_an_object(given: dict[str, Any], expected: dict[str, Any]) -> None:
    reply = make(scripted(with_arguments(given))).chat([user("q")], [SEARCH], seed=0)
    assert reply.message.tool_calls == [ToolCall(id="id-1", name="s", args=expected)]
    assert_strict(reply)


@pytest.mark.parametrize(
    "given", [{"x": float("nan")}, {"x": [float("inf")]}, json.loads(nested(101, "list"))]
)
def test_bad_arguments_sent_as_an_object(given: dict[str, Any]) -> None:
    reply = make(scripted(with_arguments(given))).chat([user("q")], [SEARCH], seed=0)
    args = reply.message.tool_calls[0].args
    assert list(args) == ["_invalid"]
    # the spacing of the JSON text is open; its value is not
    assert repr(json.loads(args["_invalid"])) == repr(given)
    assert_strict(reply)


def test_object_arguments_through_the_real_sdk() -> None:
    call = {
        "id": "a",
        "type": "function",
        "function": {"name": "s", "arguments": {"q": "abcdefg"}},
    }
    response = httpx2.Response(200, json=body("", tool_calls=[call], usage=None))
    sdk, _ = real_sdk(response)
    reply = make(sdk).chat([user("u" * 8)], [SEARCH], seed=0)
    assert reply.message.tool_calls == [ToolCall(id="a", name="s", args={"q": "abcdefg"})]
    assert reply.tokens_out == 4  # the JSON text has 15 or 16 characters


@pytest.mark.parametrize(
    "usage",
    [
        {},
        {"prompt_tokens": None, "completion_tokens": 999},
        {"prompt_tokens": 999, "completion_tokens": None},
        {"prompt_tokens": None, "completion_tokens": None},
        {"completion_tokens": 999},
        {"prompt_tokens": 999},
    ],
)
def test_incomplete_usage_is_estimated(usage: dict[str, Any]) -> None:
    data = body("r" * 20, usage=None)  # 5
    data["usage"] = usage
    sdk = scripted(ChatCompletion.construct(**data))
    reply = make(sdk).chat([user("u" * 40)], [], seed=0)  # 10
    assert (reply.tokens_in, reply.tokens_out, reply.usage_estimated) == (10, 5, True)


@pytest.mark.parametrize(
    "value",
    [f"  {SECRET}", f"{SECRET}\n", f"{SECRET}\r\n", f"\t {SECRET}  \n"],
    ids=["leading", "newline", "crlf", "both-sides"],
)
def test_whitespace_around_the_key_is_stripped(
    built: Built, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(KEY_VAR, value)
    client = OpenAIClient(endpoint(api_key_env=KEY_VAR))
    assert built.kwargs[0]["api_key"] == SECRET
    client.chat([user("q")], [], seed=0)
    assert built.requests[0].headers["authorization"] == f"Bearer {SECRET}"


@pytest.mark.parametrize(
    "value",
    [
        "   ",
        "\r\n",
        "sk-head1234 tail5678",
        "sk-head1234\ttail5678",
        "sk-head1234\ntail5678\n",
        "sk-head1234\r\ntail5678",
        "sk-head1234-ключ-tail5678",
        "sk-head1234é",
        "sk-head1234\u00a0tail5678",
    ],
)
def test_unusable_key_names_the_variable_and_hides_the_key(
    built: Built, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(KEY_VAR, value)
    with pytest.raises(ModelError) as excinfo:
        OpenAIClient(endpoint(api_key_env=KEY_VAR)).chat([user("q")], [], seed=0)
    assert KEY_VAR in str(excinfo.value)
    shown = "".join(traceback.format_exception(excinfo.value)) + repr(excinfo.value)
    for part in ("sk-head1234", "tail5678", "ключ"):
        assert part not in shown
    assert built.requests == []


UNREADABLE: dict[str, bytes] = {
    "truncated": json.dumps(body()).encode()[:40],
    "empty": b"",
}


def with_message(**message: Any) -> bytes:
    data = body()
    data["choices"][0]["message"] = {"role": "assistant", **message}
    return json.dumps(data).encode()


def with_null_message() -> bytes:
    data = body()
    data["choices"][0]["message"] = None
    return json.dumps(data).encode()


UNREADABLE |= {
    "null-message": with_null_message(),
    "no-function": with_message(content=None, tool_calls=[{"id": "a", "type": "function"}]),
    "null-function": with_message(
        content=None, tool_calls=[{"id": "a", "type": "function", "function": None}]
    ),
    "no-name": with_message(
        content=None,
        tool_calls=[{"id": "a", "type": "function", "function": {"arguments": "{}"}}],
    ),
    "null-name": with_message(
        content=None,
        tool_calls=[function_call("a", None, "{}")],  # type: ignore[arg-type]
    ),
    "list-content": with_message(content=[{"type": "text", "text": "hi"}]),
    "empty-list-content": with_message(content=[]),
}


@pytest.mark.parametrize("case", UNREADABLE)
def test_unreadable_success_response(case: str) -> None:
    bad = httpx2.Response(
        200, content=UNREADABLE[case], headers={"content-type": "application/json"}
    )
    sdk, seen = real_sdk(bad, httpx2.Response(200, json=body()))
    sleeps: list[float] = []
    with pytest.raises(ModelError):
        make(sdk, sleeps).chat([user("q")], [SEARCH], seed=0)
    assert len(seen) == 1
    assert sleeps == []
