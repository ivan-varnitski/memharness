"""Tests for the streamed replies of `memh.models.client`. No test touches the network."""

import importlib
import json
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk

import memh.models
from memh.config import ModelEndpoint
from memh.models.base import ModelError, ModelReply
from memh.models.client import OpenAIClient
from memh.schema import Message, ToolSpec

BASE_URL = "http://model.invalid/v1"
SECRET = "sk-test-9f3c1a7b5e2d4c6f8a0b"
REQUEST = httpx2.Request("POST", f"{BASE_URL}/chat/completions")
SEARCH = ToolSpec(name="search", description="Search.", parameters={"type": "object"})
ASKED = [Message(role="user", content="u" * 40)]
# (id, name, arguments)
Call = tuple[str | None, str, str]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


class Live:
    """Stands in for `LiveFile`: keeps what the client tells it."""

    def __init__(self) -> None:
        self.told: list[tuple[str, str | None] | None] = []  # None for `done`

    def wrote(self, text: str, tool: str | None) -> None:
        self.told.append((text, tool))

    def done(self) -> None:
        self.told.append(None)

    def states(self) -> list[tuple[str, str | None]]:
        """What was shown, without pieces that changed nothing and without the empty start."""
        found: list[tuple[str, str | None]] = []
        for one in self.told:
            if one is not None and one != ("", None) and found[-1:] != [one]:
                found.append(one)
        return found

    def is_done(self) -> bool:
        return self.told[-1:] == [None]


def chunk(
    delta: dict[str, Any] | None = None,
    finish: str | None = None,
    usage: tuple[int, int] | None = None,
    *,
    choice: bool = True,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "served-model",
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choice else [],
        "usage": None,
    }
    if usage is not None:
        data["usage"] = dict(zip(("prompt_tokens", "completion_tokens"), usage, strict=True))
        data["usage"]["total_tokens"] = sum(usage)
    return data


def text_piece(text: str) -> dict[str, Any]:
    return chunk({"content": text})


def call_start(index: int, call_id: str | None, name: str) -> dict[str, Any]:
    call: dict[str, Any] = {
        "index": index,
        "type": "function",
        "function": {"name": name, "arguments": ""},
    }
    if call_id is not None:
        call["id"] = call_id
    return chunk({"tool_calls": [call]})


def call_piece(index: int, arguments: str, **more: Any) -> dict[str, Any]:
    function = {"arguments": arguments, **more.pop("function", {})}
    return chunk({"tool_calls": [{"index": index, "function": function, **more}]})


def every(text: str, size: int) -> list[str]:
    return [text[start : start + size] for start in range(0, len(text), size)]


def streamed(
    content: str | None = "ok",
    calls: Iterable[Call] = (),
    finish: str = "stop",
    usage: tuple[int, int] | None = (11, 7),
    size: int = 3,
) -> list[dict[str, Any]]:
    """A reply in pieces of `size` characters, as servers send it."""
    pieces = [chunk({"role": "assistant", "content": ""})]
    pieces += [text_piece(part) for part in every(content or "", size)]
    for index, (call_id, name, arguments) in enumerate(calls):
        pieces.append(call_start(index, call_id, name))
        pieces += [call_piece(index, part) for part in every(arguments, size)]
    pieces.append(chunk(finish=finish))
    if usage is not None:
        pieces.append(chunk(usage=usage, choice=False))
    return pieces


def completion_body(
    content: str | None = "ok",
    calls: Iterable[Call] = (),
    finish: str = "stop",
    usage: tuple[int, int] | None = (11, 7),
) -> dict[str, Any]:
    """The same reply as one JSON."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    made = [
        {"type": "function", "function": {"name": name, "arguments": arguments}}
        | ({} if call_id is None else {"id": call_id})
        for call_id, name, arguments in calls
    ]
    if made:
        message["tool_calls"] = made
    data = chunk(usage=usage, choice=False) | {"object": "chat.completion"}
    data["choices"] = [{"index": 0, "message": message, "finish_reason": finish}]
    return data


def completion(*args: Any, **kwargs: Any) -> ChatCompletion:
    return ChatCompletion.construct(**completion_body(*args, **kwargs))


class FakeStream(openai.Stream):  # type: ignore[type-arg]
    """The SDK's stream over given pieces; an exception is raised in place, a function called."""

    def __init__(self, pieces: Iterable[Any]) -> None:
        self.response = httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, request=REQUEST
        )
        self._pieces = pieces

    def __stream__(self) -> Iterator[Any]:
        for piece in self._pieces:
            if isinstance(piece, BaseException):
                raise piece
            if callable(piece):
                piece()
                continue
            yield ChatCompletionChunk.construct(**piece)


def is_streamed(request: dict[str, Any]) -> bool:
    if request.get("stream") is True:
        assert request["stream_options"] == {"include_usage": True}
        return True
    assert not {"stream", "stream_options"} & set(request)
    return False


class FakeSDK:
    """Stands in for `openai.OpenAI`; a list is answered as a stream of its pieces."""

    def __init__(self, *results: Any) -> None:
        self.requests: list[dict[str, Any]] = []
        self._results = iter(results)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        sent = {
            name: value
            for name, value in kwargs.items()
            if not isinstance(value, (type(openai.NOT_GIVEN), type(openai.omit)))
        }
        self.requests.append(json.loads(json.dumps(sent)))
        result = next(self._results)
        if isinstance(result, Exception):
            raise result
        if not isinstance(result, list):
            return result
        assert sent.get("stream") is True, "a plain request cannot be answered in pieces"
        return FakeStream(result)

    def streams(self) -> list[bool]:
        """Which requests asked for pieces; the others have neither of the two fields."""
        return [is_streamed(request) for request in self.requests]


def endpoint() -> ModelEndpoint:
    return ModelEndpoint(base_url=BASE_URL, model="test-model")


def make(sdk: Any, live: Any, sleeps: list[float] | None = None) -> OpenAIClient:
    record = sleeps if sleeps is not None else []
    return OpenAIClient(endpoint(), sdk=sdk, sleep=record.append, live=live)


def ask(client: OpenAIClient) -> ModelReply:
    return client.chat(ASKED, [SEARCH], seed=3, max_tokens=50)


def same(reply: ModelReply) -> dict[str, Any]:
    return reply.model_dump(exclude={"latency_ms"})


def plain(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """The reply that is not streamed, as the client maps it."""
    return same(ask(make(FakeSDK(completion(*args, **kwargs)), None)))


class Body(httpx2.SyncByteStream):
    """Server-sent events; `error` breaks the connection after them."""

    def __init__(self, pieces: list[dict[str, Any]], error: Exception | None) -> None:
        self._pieces, self._error = pieces, error

    def __iter__(self) -> Iterator[bytes]:
        for piece in self._pieces:
            yield f"data: {json.dumps(piece)}\n\n".encode()
        if self._error is not None:
            raise self._error
        yield b"data: [DONE]\n\n"


def sse(pieces: list[dict[str, Any]], error: Exception | None = None) -> httpx2.Response:
    return httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, stream=Body(pieces, error)
    )


def real_sdk(
    answer: Callable[[dict[str, Any]], httpx2.Response],
) -> tuple[openai.OpenAI, list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return answer(seen[-1])

    sdk = openai.OpenAI(
        base_url=BASE_URL,
        api_key=SECRET,
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )
    return sdk, seen


def one_by_one(*responses: httpx2.Response) -> tuple[openai.OpenAI, list[dict[str, Any]]]:
    remaining = iter(responses)
    return real_sdk(lambda request: next(remaining))


# The request


def test_with_live_the_reply_is_asked_for_in_pieces() -> None:
    sdk = FakeSDK(streamed(), completion())
    ask(make(sdk, Live()))
    ask(make(sdk, None))

    with_live, without = sdk.requests
    assert without.pop("stream", False) is False
    assert with_live == without | {"stream": True, "stream_options": {"include_usage": True}}


# The same reply, however it comes

CALLS: list[Call] = [
    ("id-a", "search", '{"q": "deploy ✓ 😀", "k": [1, 2]}'),
    ("id-b", "write", '{ "text": "a\\nb",\n "meta": {"n": null} }'),
]
REPLIES: dict[str, dict[str, Any]] = {
    "text": {"content": "The door is green. ✓ 😀\nSince Friday."},
    "two-calls": {"content": None, "calls": CALLS, "finish": "tool_calls"},
    "text-and-call": {"content": "Let me look.", "calls": CALLS[:1], "finish": "tool_calls"},
    "empty": {"content": ""},
    "null-content": {"content": None, "usage": (40, 0)},
    "no-usage": {"content": "r" * 23, "usage": None},
    "no-usage-calls": {"content": "c" * 9, "calls": CALLS, "usage": None},
    "length": {"content": "It was on the", "finish": "length"},
    "other-finish": {"content": "x", "finish": "eos_token"},
    "no-ids": {"calls": [(None, "search", "{}"), (None, "write", "")], "content": None},
    "invalid-arguments": {"calls": [("i", "search", '{"q": oops}')], "content": None},
    "lone-surrogate": {"content": "a\ud800b \udfff"},
}


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
@pytest.mark.parametrize("name", REPLIES)
def test_the_streamed_reply_equals_the_whole_one(name: str, size: int) -> None:
    live = Live()
    sdk = FakeSDK(streamed(size=size, **REPLIES[name]))

    reply = ask(make(sdk, live))

    assert same(reply) == plain(**REPLIES[name])
    assert len(sdk.requests) == 1
    assert live.is_done()


@pytest.mark.parametrize("name", REPLIES)
def test_the_same_through_the_real_sdk(name: str) -> None:
    sdk, seen = one_by_one(sse(streamed(size=1, **REPLIES[name])))

    reply = ask(make(sdk, Live()))

    assert same(reply) == plain(**REPLIES[name])
    assert len(seen) == 1
    assert seen[0]["stream"] is True
    assert seen[0]["stream_options"] == {"include_usage": True}


def test_arguments_of_two_calls_cut_at_any_place() -> None:
    first, second = CALLS[0][2], CALLS[1][2]
    expected = plain(None, CALLS, "tool_calls")
    for cut in range(max(len(first), len(second)) + 1):
        pieces = [
            call_start(0, "id-a", "search"),
            call_start(1, "id-b", "write"),
            # The two calls take turns.
            call_piece(0, first[:cut]),
            call_piece(1, second[:cut]),
            call_piece(0, first[cut:]),
            call_piece(1, second[cut:]),
            chunk(finish="tool_calls"),
            chunk(usage=(11, 7), choice=False),
        ]
        assert same(ask(make(FakeSDK(pieces), Live()))) == expected, cut


@pytest.mark.parametrize("repeated", ["", None], ids=["empty", "null"])
def test_id_and_name_are_those_of_the_first_piece_that_has_them(repeated: str | None) -> None:
    pieces = [
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"q"'}}]}),
        call_piece(0, ": ", id="id-7", function={"name": "search"}),
        call_piece(0, "1}", id=repeated, function={"name": repeated}),
        chunk(finish="tool_calls"),
        chunk(usage=(11, 7), choice=False),
    ]

    reply = ask(make(FakeSDK(pieces), Live()))

    assert same(reply) == plain(None, [("id-7", "search", '{"q": 1}')], "tool_calls")


@pytest.mark.parametrize("real", [False, True], ids=["fake-sdk", "real-sdk"])
def test_a_surrogate_pair_cut_in_half_is_one_character(real: bool) -> None:
    # U+1F600 is the pair D83D DE00; each half comes in a piece of its own.
    high, low = "\ud83d", "\ude00"
    pieces = [
        text_piece("a" + high),
        text_piece(low + "b" + high),  # the second high half stays alone
        call_start(0, "id-1", "write"),
        call_piece(0, '{"t": "' + high),
        call_piece(0, low + '"}'),
        chunk(finish="tool_calls"),
    ]
    sdk: Any = one_by_one(sse(pieces))[0] if real else FakeSDK(pieces)

    reply = ask(make(sdk, Live()))

    assert reply.message.content == "a😀b\ufffd"
    assert reply.message.tool_calls[0].args == {"t": "😀"}
    expected = plain("a😀b\ud83d", [("id-1", "write", '{"t": "😀"}')], "tool_calls", None)
    assert same(reply) == expected


def test_the_finish_reason_is_that_of_the_last_piece_that_has_one() -> None:
    pieces = [
        chunk({"content": "a"}, finish="stop"),
        chunk({"content": "b"}, finish="length"),
        chunk({"content": "c"}),
        chunk(usage=(5, 3), choice=False),
    ]

    reply = ask(make(FakeSDK(pieces), Live()))

    assert (reply.message.content, reply.finish_reason) == ("abc", "length")
    assert (reply.tokens_in, reply.tokens_out, reply.usage_estimated) == (5, 3, False)


@pytest.mark.parametrize("usage", [(5, 3), (90210, 1), (0, 0)])
def test_usage_may_come_in_a_piece_with_or_without_choices(usage: tuple[int, int]) -> None:
    with_choice = [text_piece("a"), chunk(finish="stop", usage=usage)]
    without = [chunk(choice=False), text_piece("a"), chunk(finish="stop")]
    without.append(chunk(usage=usage, choice=False))

    for pieces in (with_choice, without):
        reply = ask(make(FakeSDK(pieces), Live()))
        assert reply.message.content == "a"
        assert (reply.tokens_in, reply.tokens_out, reply.usage_estimated) == (*usage, False)


# What the live file is told


def test_the_whole_reply_so_far_is_told_at_each_piece() -> None:
    live = Live()
    pieces = [text_piece("Hel"), text_piece("lo "), text_piece("you"), chunk(finish="stop")]

    ask(make(FakeSDK(pieces), live))

    assert live.states() == [("Hel", None), ("Hello ", None), ("Hello you", None)]
    assert live.is_done()


def test_a_tool_call_is_told_as_soon_as_it_begins() -> None:
    live = Live()
    pieces = [
        text_piece("Let me"),
        text_piece(" look."),
        call_start(0, "id-1", "search"),
        call_piece(0, '{"q": '),
        call_piece(0, '"boat"}'),
        chunk(finish="tool_calls"),
    ]

    ask(make(FakeSDK(pieces), live))

    assert live.states() == [
        ("Let me", None),
        ("Let me look.", None),
        ("", "search"),
        ('{"q": ', "search"),
        ('{"q": "boat"}', "search"),
    ]
    assert live.is_done()


def test_each_piece_is_told_while_the_reply_comes() -> None:
    live = Live()
    seen: list[list[tuple[str, str | None]]] = []

    def look() -> None:
        seen.append(live.states())

    pieces = [text_piece("a"), look, text_piece("b"), look, chunk(finish="stop")]

    ask(make(FakeSDK(pieces), live))

    assert seen == [[("a", None)], [("a", None), ("ab", None)]]


def test_the_live_file_shows_the_reply_and_loses_it_at_the_end(tmp_path: Any) -> None:
    from memh.livefile import LiveFile, read_live

    ticks = iter(range(100, 10_000))
    seen: list[tuple[str, str, str | None, str]] = []

    def look() -> None:
        (entry,) = read_live(tmp_path)
        seen.append((entry["probe"], entry["doing"], entry["tool"], entry["text"]))

    pieces = [
        text_piece("Hm."),
        look,
        call_start(0, "id-1", "search"),
        call_piece(0, "{}"),
        look,
        chunk(finish="tool_calls"),
    ]
    with LiveFile(tmp_path, clock=lambda: float(next(ticks))) as live:
        with live.job(instance="i", arm="a", probe="p-4"):
            ask(make(FakeSDK(pieces), live))
            assert read_live(tmp_path) == []
        # Outside of a job the client works and nothing is shown.
        assert ask(make(FakeSDK(streamed("fine")), live)).message.content == "fine"
        assert read_live(tmp_path) == []

    assert seen == [("p-4", "write", None, "Hm."), ("p-4", "call", "search", "{}")]


# A connection that breaks

BREAKS: dict[str, Callable[[], Exception]] = {
    "read": lambda: httpx2.ReadError(f"reset {SECRET}", request=REQUEST),
    "protocol": lambda: httpx2.RemoteProtocolError(f"closed {SECRET}", request=REQUEST),
    "timeout": lambda: httpx2.ReadTimeout(f"slow {SECRET}", request=REQUEST),
    "sdk-connection": lambda: openai.APIConnectionError(request=REQUEST),
    "sdk-timeout": lambda: openai.APITimeoutError(request=REQUEST),
    # What the SDK raises for an error that the server sends inside a stream.
    "error-event": lambda: openai.APIError(
        f"overloaded {SECRET}", request=REQUEST, body={"message": SECRET}
    ),
}


def broken(kind: str) -> list[Any]:
    """Pieces of a reply that must leave no trace."""
    return [
        text_piece("LOST"),
        call_start(0, "lost-id", "lost_tool"),
        call_piece(0, '{"lost": 1'),
        chunk(usage=(999, 999), choice=False),
        BREAKS[kind](),
    ]


@pytest.mark.parametrize("kind", BREAKS)
def test_a_break_in_the_middle_is_asked_again_from_the_start(kind: str) -> None:
    live = Live()
    sdk = FakeSDK(broken(kind), streamed("Good", usage=None))
    sleeps: list[float] = []

    reply = ask(make(sdk, live, sleeps))

    assert same(reply) == plain("Good", usage=None)
    assert sleeps == [1]
    assert len(sdk.requests) == 2
    assert sdk.requests[0] == sdk.requests[1]
    assert live.states()[-1] == ("Good", None)
    assert live.is_done()


@pytest.mark.parametrize(
    "error",
    [httpx2.ReadError, httpx2.RemoteProtocolError, httpx2.ReadTimeout],
)
def test_a_break_of_the_real_sdk_is_asked_again(error: type[httpx2.RequestError]) -> None:
    sdk, seen = one_by_one(
        sse([text_piece("LOST")], error("boom")),
        sse([text_piece("LOST too")], error("boom")),
        sse(streamed("back")),
    )
    sleeps: list[float] = []

    reply = ask(make(sdk, Live(), sleeps))

    assert same(reply) == plain("back")
    assert sleeps == [1, 2]
    assert len(seen) == 3


def test_a_break_after_the_finish_reason_is_still_a_break() -> None:
    first = [text_piece("LOST"), chunk(finish="stop"), BREAKS["read"]()]
    sleeps: list[float] = []

    reply = ask(make(FakeSDK(first, streamed("Good")), Live(), sleeps))

    assert reply.message.content == "Good"
    assert sleeps == [1]


@pytest.mark.parametrize(
    "pieces",
    [[], [text_piece("half a rep")], [call_start(0, "i", "search"), chunk(usage=(1, 1))]],
    ids=["nothing", "text", "call"],
)
@pytest.mark.parametrize("real", [False, True], ids=["fake-sdk", "real-sdk"])
def test_pieces_without_a_finish_reason_are_a_failure(
    pieces: list[dict[str, Any]], real: bool
) -> None:
    sdk: Any = (
        one_by_one(sse(pieces), sse(streamed("whole")))[0]
        if real
        else FakeSDK(list(pieces), streamed("whole"))
    )
    sleeps: list[float] = []

    reply = ask(make(sdk, Live(), sleeps))

    assert same(reply) == plain("whole")
    assert sleeps == [1]


def failed_stream(kind: str) -> list[Any]:
    return [text_piece("LOST")] if kind == "none" else broken(kind)


def server_error(status: int = 500) -> openai.InternalServerError:
    response = httpx2.Response(status, request=REQUEST)
    return openai.InternalServerError(SECRET, response=response, body=None)


ENDINGS = ["read", "protocol", "sdk-connection", "error-event", "none"]


@pytest.mark.parametrize("kind", ENDINGS)
def test_breaks_until_the_retries_are_used_up(kind: str) -> None:
    live = Live()
    # The last retry is not streamed, and here the server fails it too.
    sdk = FakeSDK(*[failed_stream(kind) for _ in range(4)], server_error(), streamed())
    sleeps: list[float] = []
    client = make(sdk, live, sleeps)

    with pytest.raises(ModelError) as excinfo:
        ask(client)

    assert sleeps == [1, 2, 4, 8]
    assert sdk.streams() == [True, True, True, True, False]
    assert SECRET not in str(excinfo.value) + repr(excinfo.value)
    assert "LOST" not in str(excinfo.value)
    assert live.is_done()

    # Nothing worked without streaming, so it stays on.
    assert ask(client).message.content == "ok"
    assert sdk.streams()[-1] is True


@pytest.mark.parametrize("kind", ENDINGS)
def test_the_last_retry_is_not_streamed_and_then_nothing_is(kind: str) -> None:
    live = Live()
    failed = [failed_stream(kind) for _ in range(4)]
    sdk = FakeSDK(*failed, completion("whole"), completion("again"))
    sleeps: list[float] = []
    client = make(sdk, live, sleeps)

    reply = ask(client)

    assert same(reply) == plain("whole")
    assert sleeps == [1, 2, 4, 8]
    assert sdk.streams() == [True, True, True, True, False]
    assert live.is_done()
    assert ask(client).message.content == "again"
    assert sdk.streams()[5:] == [False]
    assert sleeps == [1, 2, 4, 8]


def test_the_last_retry_is_not_streamed_after_refused_requests_either() -> None:
    errors = [server_error(), server_error(503), server_error(), server_error(502)]
    sdk = FakeSDK(*errors, completion("whole"), completion("again"))
    client = make(sdk, Live(), [])

    assert ask(client).message.content == "whole"
    assert ask(client).message.content == "again"
    assert sdk.streams() == [True, True, True, True, False, False]


@pytest.mark.parametrize("failures", [1, 3])
def test_an_earlier_retry_is_still_streamed(failures: int) -> None:
    failed = [broken("read") for _ in range(failures)]
    sdk = FakeSDK(*failed, streamed("Good"), streamed("more"))
    client = make(sdk, Live(), [])

    assert ask(client).message.content == "Good"
    assert ask(client).message.content == "more"
    assert sdk.streams() == [True] * (failures + 2)


@pytest.mark.parametrize("how", ["break", "error-event", "no-finish"])
def test_a_server_whose_streams_always_fail_still_answers(how: str) -> None:
    def answer(request: dict[str, Any]) -> httpx2.Response:
        if not is_streamed(request):
            return httpx2.Response(200, json=completion_body(f"reply {request['seed']}"))
        if how == "break":
            return sse([text_piece("LOST")], httpx2.ReadError("boom"))
        if how == "error-event":
            return sse([text_piece("LOST"), {"error": {"message": SECRET}}])
        return sse([text_piece("LOST")])

    sdk, seen = real_sdk(answer)
    sleeps: list[float] = []
    client = make(sdk, Live(), sleeps)

    assert client.chat(ASKED, [], seed=1).message.content == "reply 1"
    assert client.chat(ASKED, [], seed=2).message.content == "reply 2"

    assert [is_streamed(request) for request in seen] == [True] * 4 + [False] * 2
    assert sleeps == [1, 2, 4, 8]


def test_breaks_and_refused_requests_share_the_retries() -> None:
    sdk = FakeSDK(
        server_error(),
        broken("read"),
        [text_piece("no end")],
        broken("error-event"),
        openai.APIConnectionError(request=REQUEST),
        streamed(),
    )
    sleeps: list[float] = []

    with pytest.raises(ModelError):
        ask(make(sdk, Live(), sleeps))

    assert sleeps == [1, 2, 4, 8]
    assert len(sdk.requests) == 5


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_refused_request_ends_at_once(status: int) -> None:
    error = openai.APIStatusError(
        SECRET, response=httpx2.Response(status, request=REQUEST), body=None
    )
    live = Live()
    sdk = FakeSDK(error, streamed())
    sleeps: list[float] = []

    with pytest.raises(ModelError) as excinfo:
        ask(make(sdk, live, sleeps))

    assert (len(sdk.requests), sleeps) == (1, [])
    assert SECRET not in str(excinfo.value)
    assert live.is_done()


FAILED_EVENT = {"error": {"message": f"Incorrect API key provided: {SECRET}"}}


def test_an_error_sent_within_the_stream_is_asked_again() -> None:
    sdk, seen = one_by_one(sse([text_piece("LOST"), FAILED_EVENT]), sse(streamed("back")))
    sleeps: list[float] = []
    live = Live()

    reply = ask(make(sdk, live, sleeps))

    assert same(reply) == plain("back")
    assert sleeps == [1]
    assert len(seen) == 2
    assert seen[0] == seen[1]
    assert live.is_done()


def test_errors_within_every_stream_do_not_show_their_text() -> None:
    def answer(request: dict[str, Any]) -> httpx2.Response:
        if is_streamed(request):
            return sse([text_piece("a"), FAILED_EVENT])
        return httpx2.Response(500, json=FAILED_EVENT)

    sdk, seen = real_sdk(answer)
    sleeps: list[float] = []
    live = Live()

    with pytest.raises(ModelError) as excinfo:
        ask(make(sdk, live, sleeps))

    assert SECRET not in str(excinfo.value) + repr(excinfo.value)
    assert sleeps == [1, 2, 4, 8]
    assert len(seen) == 5
    assert live.is_done()


@pytest.mark.parametrize("status", [200, 400, 401, 429, 500])
def test_errors_do_not_contain_the_key(status: int) -> None:
    echo = {"error": {"message": f"Incorrect API key provided: {SECRET}"}}
    sdk, _ = real_sdk(lambda request: httpx2.Response(status, json=echo))

    with pytest.raises(ModelError) as excinfo:
        ask(make(sdk, Live()))

    assert SECRET not in str(excinfo.value) + repr(excinfo.value)


# Servers that do not stream


@pytest.mark.parametrize("name", ["text", "two-calls", "no-usage", "empty", "length"])
def test_a_server_that_answers_with_a_completion_works(name: str) -> None:
    sdk, seen = one_by_one(httpx2.Response(200, json=completion_body(**REPLIES[name])))
    live = Live()
    sleeps: list[float] = []

    reply = ask(make(sdk, live, sleeps))

    assert same(reply) == plain(**REPLIES[name])
    assert (len(seen), sleeps) == (1, [])
    assert live.is_done()


# What a server may answer to a request it does not like; the client reads none of it.
REFUSALS = {
    "names-it": {"error": {"message": "Unrecognized argument: stream_options", "param": "x"}},
    "other-words": {"error": {"message": "maximum context length exceeded", "param": "messages"}},
    "no-words": {},
}


@pytest.mark.parametrize("words", REFUSALS)
@pytest.mark.parametrize("status", [400, 422])
def test_a_refused_streamed_request_is_sent_once_more_without(status: int, words: str) -> None:
    def answer(request: dict[str, Any]) -> httpx2.Response:
        if is_streamed(request):
            return httpx2.Response(status, json=REFUSALS[words])
        return httpx2.Response(200, json=completion_body(f"reply {request['seed']}"))

    sdk, seen = real_sdk(answer)
    live = Live()
    sleeps: list[float] = []
    client = make(sdk, live, sleeps)

    first = client.chat(ASKED, [SEARCH], seed=1, max_tokens=9)

    assert first.message.content == "reply 1"
    assert len(seen) == 2
    refused, again = seen
    assert is_streamed(refused)
    assert again == {
        key: value for key, value in refused.items() if key not in ("stream", "stream_options")
    }
    assert live.is_done()

    second = client.chat(ASKED, [SEARCH], seed=2)

    assert second.message.content == "reply 2"
    assert [is_streamed(request) for request in seen] == [True, False, False]
    assert sleeps == []


@pytest.mark.parametrize("status", [400, 422])
def test_a_request_that_is_refused_both_ways_is_an_error(status: int) -> None:
    too_long = {"error": {"message": f"context too long {SECRET}"}}

    def answer(request: dict[str, Any]) -> httpx2.Response:
        if request["seed"] == 1:
            return httpx2.Response(status, json=too_long)
        return sse(streamed("fine"))

    sdk, seen = real_sdk(answer)
    live = Live()
    sleeps: list[float] = []
    client = make(sdk, live, sleeps)

    with pytest.raises(ModelError) as excinfo:
        client.chat(ASKED, [], seed=1)

    assert f"HTTP {status}" in str(excinfo.value)
    assert SECRET not in str(excinfo.value) + repr(excinfo.value)
    assert [is_streamed(request) for request in seen] == [True, False]
    assert live.is_done()
    # The streaming was not the reason, so it stays on.
    assert client.chat(ASKED, [], seed=2).message.content == "fine"
    assert is_streamed(seen[-1])
    assert sleeps == []


@pytest.mark.parametrize("status", [400, 422])
def test_a_refusal_after_a_retry_is_sent_again_without_waiting(status: int) -> None:
    response = httpx2.Response(status, request=REQUEST)
    refused = openai.APIStatusError("no", response=response, body=None)
    sdk = FakeSDK(server_error(), refused, completion("plain"), completion("again"))
    sleeps: list[float] = []
    client = make(sdk, Live(), sleeps)

    assert ask(client).message.content == "plain"
    assert ask(client).message.content == "again"
    assert sdk.streams() == [True, True, False, False]
    assert sleeps == [1]


# A stream without token counts


@pytest.mark.parametrize("real", [False, True], ids=["fake-sdk", "real-sdk"])
def test_a_stream_without_usage_is_used_and_then_nothing_is_streamed(real: bool) -> None:
    pieces = streamed("r" * 23, usage=None)
    counted = completion_body("next", usage=(70, 8))
    sdk: Any
    if real:
        sdk, seen = one_by_one(sse(pieces), httpx2.Response(200, json=counted))
    else:
        sdk = FakeSDK(pieces, ChatCompletion.construct(**counted))
        seen = sdk.requests
    sleeps: list[float] = []
    client = make(sdk, Live(), sleeps)

    first = ask(client)
    second = ask(client)

    assert same(first) == plain("r" * 23, usage=None)
    assert first.usage_estimated is True
    assert (second.tokens_in, second.tokens_out, second.usage_estimated) == (70, 8, False)
    assert [is_streamed(request) for request in seen] == [True, False]
    assert sleeps == []


def test_a_stream_with_usage_keeps_the_streaming_on() -> None:
    sdk = FakeSDK(streamed("a", usage=(0, 0)), streamed("b"), streamed("c"))
    client = make(sdk, Live())

    assert [ask(client).message.content for _ in range(3)] == ["a", "b", "c"]
    assert sdk.streams() == [True, True, True]


# Calls that share an index


def whole_call(call_id: str | None, name: str | None, arguments: str, index: int | None) -> Any:
    call: dict[str, Any] = {"function": {"arguments": arguments}}
    if name is not None:
        call["function"]["name"] = name
    if call_id is not None:
        call |= {"id": call_id, "type": "function"}
    if index is not None:
        call["index"] = index
    return chunk({"tool_calls": [call]})


TWO_CALLS: list[Call] = [("id-b", "search", '{"q": "boat"}'), ("id-a", "write", '{"t": 1}')]


def reply_of(pieces: list[Any], real: bool) -> ModelReply:
    pieces = [*pieces, chunk(finish="tool_calls"), chunk(usage=(11, 7), choice=False)]
    sdk: Any = one_by_one(sse(pieces))[0] if real else FakeSDK(pieces)
    return ask(make(sdk, Live()))


@pytest.mark.parametrize("real", [False, True], ids=["fake-sdk", "real-sdk"])
@pytest.mark.parametrize("index", [0, None], ids=["index-0", "no-index"])
def test_two_complete_calls_with_the_same_index_stay_two(index: int | None, real: bool) -> None:
    pieces = [whole_call(*call, index) for call in TWO_CALLS]

    reply = reply_of(pieces, real)

    assert same(reply) == plain(None, TWO_CALLS, "tool_calls")


@pytest.mark.parametrize("real", [False, True], ids=["fake-sdk", "real-sdk"])
@pytest.mark.parametrize("index", [0, None], ids=["index-0", "no-index"])
@pytest.mark.parametrize("repeated", [False, True], ids=["id-once", "id-repeated"])
def test_calls_at_one_index_in_several_pieces(
    repeated: bool, index: int | None, real: bool
) -> None:
    pieces = []
    for call_id, name, arguments in TWO_CALLS:
        pieces.append(whole_call(call_id, name, arguments[:3], index))
        for part in every(arguments[3:], 2):
            pieces.append(whole_call(call_id if repeated else None, None, part, index))

    reply = reply_of(pieces, real)

    assert same(reply) == plain(None, TWO_CALLS, "tool_calls")


def test_pieces_without_an_index_belong_to_index_0() -> None:
    pieces = [
        whole_call("id-1", "search", '{"q"', 0),
        whole_call(None, None, ": 2", None),
        whole_call("id-1", None, "}", None),
    ]

    reply = reply_of(pieces, False)

    assert same(reply) == plain(None, [("id-1", "search", '{"q": 2}')], "tool_calls")


# Latency


class Clock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        for name in ("time", "monotonic", "perf_counter"):
            monkeypatch.setattr(time, name, lambda: self.now)
            monkeypatch.setattr(time, f"{name}_ns", lambda: round(self.now * 1e9))

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize("wait", [0.125, 2.0])
def test_latency_lasts_until_the_last_piece_of_the_successful_request(
    monkeypatch: pytest.MonkeyPatch, wait: float
) -> None:
    clock = Clock(monkeypatch)
    # Import again, so that names bound with `from time import ...` see the fake clock too.
    monkeypatch.setattr(memh.models, "client", sys.modules["memh.models.client"])
    monkeypatch.delitem(sys.modules, "memh.models.client")
    module = importlib.import_module("memh.models.client")

    def slow(seconds: float) -> Callable[[], None]:
        return lambda: clock.advance(seconds)

    failed = [slow(30.0), text_piece("x"), slow(30.0), BREAKS["read"]()]
    good = [slow(wait), text_piece("a"), slow(wait), text_piece("b"), slow(wait)]
    good.append(chunk(finish="stop"))
    client = module.OpenAIClient(
        endpoint(), sdk=FakeSDK(failed, good), sleep=clock.advance, live=Live()
    )
    clock.advance(50.0)

    reply = client.chat(ASKED, [], seed=0)

    # Three waits before the last piece.
    assert reply.latency_ms == pytest.approx(3 * wait * 1000, abs=0.01)
