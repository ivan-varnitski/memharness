"""Tests for the model client interface (`memh.models.base`) and the scripted fake."""

import dataclasses
import inspect
import re
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

import memh.models
from memh.models.base import ModelClient, ModelError, ModelReply
from memh.models.fake import FakeCall, FakeModel, say, use
from memh.schema import Message, ToolCall, ToolSpec

SEARCH = ToolSpec(name="search", description="Search memory.", parameters={"type": "object"})
WRITE = ToolSpec(name="write", description="Write a file.", parameters={"type": "object"})


def user(text: str) -> Message:
    return Message(role="user", content=text)


def reply_fields() -> dict[str, Any]:
    return {
        "message": say("hi"),
        "tokens_in": 12,
        "tokens_out": 1,
        "latency_ms": 3.5,
        "finish_reason": "length",
    }


# Package and base interface


def test_models_package_holds_only_a_docstring() -> None:
    assert (memh.models.__doc__ or "").strip()
    public = {
        name
        for name, value in vars(memh.models).items()
        if not name.startswith("_") and not inspect.ismodule(value)
    }
    assert public == set()


@pytest.mark.parametrize("text", ["", "gave up after 4 retries"])
def test_model_error_is_an_exception(text: str) -> None:
    assert issubclass(ModelError, Exception)
    with pytest.raises(ModelError) as excinfo:
        raise ModelError(text)
    assert str(excinfo.value) == text


def test_model_reply_keeps_its_values() -> None:
    assert issubclass(ModelReply, BaseModel)
    reply = ModelReply(**reply_fields())
    assert reply.message == say("hi")
    assert reply.tokens_in == 12
    assert reply.tokens_out == 1
    assert reply.latency_ms == 3.5
    assert reply.finish_reason == "length"
    assert reply.usage_estimated is False
    assert ModelReply(**reply_fields(), usage_estimated=True).usage_estimated is True


def test_model_reply_has_exactly_the_specified_fields() -> None:
    assert set(ModelReply.model_fields) == {
        "message",
        "tokens_in",
        "tokens_out",
        "latency_ms",
        "finish_reason",
        "usage_estimated",
    }


@pytest.mark.parametrize(
    "field", ["message", "tokens_in", "tokens_out", "latency_ms", "finish_reason"]
)
def test_model_reply_required_fields(field: str) -> None:
    kwargs = reply_fields()
    del kwargs[field]
    with pytest.raises(ValidationError):
        ModelReply(**kwargs)


def test_model_reply_is_frozen() -> None:
    reply = ModelReply(**reply_fields())
    with pytest.raises(ValidationError):
        reply.tokens_in = 99
    with pytest.raises(ValidationError):
        reply.message = say("other")
    assert reply.tokens_in == 12
    assert reply.message == say("hi")


def test_model_reply_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ModelReply(**reply_fields(), cost_usd=0.1)


@pytest.mark.parametrize("cls", [ModelClient, FakeModel])
def test_chat_signature(cls: type) -> None:
    params = inspect.signature(cls.chat).parameters
    positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
    keyword = inspect.Parameter.KEYWORD_ONLY
    empty = inspect.Parameter.empty
    assert [(p.name, p.kind, p.default) for p in params.values()] == [
        ("self", positional, empty),
        ("messages", positional, empty),
        ("tools", positional, empty),
        ("seed", keyword, empty),
        ("max_tokens", keyword, None),
    ]


def test_model_client_is_a_protocol() -> None:
    assert getattr(ModelClient, "_is_protocol", False)
    assert "model" in ModelClient.__annotations__


# say and use


@pytest.mark.parametrize("text", ["", "Friday", "two\nlines ✓", "x" * 500])
def test_say(text: str) -> None:
    message = say(text)
    assert isinstance(message, Message)
    assert message.role == "assistant"
    assert message.content == text
    assert message.tool_calls == []
    assert message.tool_call_id is None


def test_use_single_call() -> None:
    message = use(("search", {"q": "deploy", "k": 5}))
    assert isinstance(message, Message)
    assert message.role == "assistant"
    assert message.tool_call_id is None
    assert message.tool_calls == [
        ToolCall(id="call-1", name="search", args={"q": "deploy", "k": 5})
    ]


def test_use_numbers_calls_in_order() -> None:
    message = use(
        ("search", {"q": "a"}),
        ("write", {"path": "n.md", "lines": [1, 2]}),
        ("search", {"q": "a"}),
        ("done", {}),
    )
    assert [(c.id, c.name, c.args) for c in message.tool_calls] == [
        ("call-1", "search", {"q": "a"}),
        ("call-2", "write", {"path": "n.md", "lines": [1, 2]}),
        ("call-3", "search", {"q": "a"}),
        ("call-4", "done", {}),
    ]


def test_use_numbering_starts_again_in_each_message() -> None:
    first = use(("search", {}), ("write", {}))
    second = use(("done", {}))
    assert [c.id for c in first.tool_calls] == ["call-1", "call-2"]
    assert [c.id for c in second.tool_calls] == ["call-1"]


# Replaying a script


@pytest.mark.parametrize("as_type", [list, tuple])
def test_sequence_is_replayed_in_order(as_type: type) -> None:
    script = [say("one"), use(("search", {"q": "x"})), say("three"), say("one")]
    fake = FakeModel(as_type(script))
    for i, expected in enumerate(script):
        reply = fake.chat([user(f"turn {i}")], [SEARCH], seed=i)
        assert isinstance(reply, ModelReply)
        assert reply.message == expected


def test_model_name() -> None:
    assert FakeModel([]).model == "fake"
    assert FakeModel([], model="qwen-test").model == "qwen-test"
    assert FakeModel(lambda messages: say("x"), "other").model == "other"


@pytest.mark.parametrize(
    "error",
    [
        ModelError("endpoint down"),
        ValueError("bad value"),
        TimeoutError("slow"),
        KeyError("k"),
    ],
)
def test_exception_entry_is_raised_and_the_script_goes_on(error: Exception) -> None:
    fake = FakeModel([say("before"), error, say("after")])
    assert fake.chat([user("a")], [], seed=1).message == say("before")
    with pytest.raises(type(error)) as excinfo:
        fake.chat([user("b")], [WRITE], seed=2, max_tokens=8)
    assert excinfo.value is error
    assert fake.chat([user("c")], [], seed=3).message == say("after")
    assert [c.seed for c in fake.calls] == [1, 2, 3]
    assert fake.calls[1] == FakeCall((user("b"),), (WRITE,), 2, 8)


@pytest.mark.parametrize("length", [0, 1, 3, 7, 13])
def test_running_past_the_script_fails_and_names_its_length(length: int) -> None:
    fake = FakeModel([say("r") for _ in range(length)])
    for _ in range(length):
        fake.chat([user("q")], [], seed=0)
    # it keeps failing, and the failed calls are recorded too
    for extra in (1, 2):
        with pytest.raises(AssertionError) as excinfo:
            fake.chat([user("q")], [], seed=100 + extra)
        assert re.search(rf"(?<!\d){length}(?!\d)", str(excinfo.value)), str(excinfo.value)
        assert len(fake.calls) == length + extra
        assert fake.calls[-1].seed == 100 + extra


# A callable script


def test_callable_receives_the_messages_and_returns_the_reply() -> None:
    seen: list[list[Message]] = []

    def answer(messages: list[Message]) -> Message:
        seen.append(list(messages))
        return say(f"{len(messages)}:{messages[-1].content}")

    fake = FakeModel(answer)
    first = [user("alpha")]
    second = [Message(role="system", content="s"), user("beta")]
    assert fake.chat(first, [], seed=1).message == say("1:alpha")
    assert fake.chat(second, [SEARCH], seed=2).message == say("2:beta")
    assert seen == [first, second]


def test_callable_can_be_called_any_number_of_times() -> None:
    fake = FakeModel(lambda messages: say(messages[0].content.upper()))
    for i in range(50):
        assert fake.chat([user(f"item {i}")], [], seed=i).message == say(f"ITEM {i}")
    assert len(fake.calls) == 50


def test_call_is_recorded_before_the_callable_runs() -> None:
    counts: list[int] = []

    def answer(messages: list[Message]) -> Message:
        counts.append(len(fake.calls))
        return say("ok")

    fake = FakeModel(answer)
    for _ in range(3):
        fake.chat([user("q")], [], seed=0)
    assert counts == [1, 2, 3]


def test_call_is_recorded_when_the_callable_raises() -> None:
    error = ModelError("boom")

    def fail(messages: list[Message]) -> Message:
        raise error

    fake = FakeModel(fail)
    with pytest.raises(ModelError) as excinfo:
        fake.chat([user("q")], [SEARCH], seed=4)
    assert excinfo.value is error
    assert fake.calls == [FakeCall((user("q"),), (SEARCH,), 4, None)]


# Recorded calls


def test_calls_record_every_argument() -> None:
    fake = FakeModel([say("a"), say("b")])
    assert fake.calls == []
    history = [Message(role="system", content="rules"), user("hello")]
    fake.chat(history, [SEARCH, WRITE], seed=7, max_tokens=256)
    fake.chat(messages=[user("again")], tools=[], seed=-3)
    assert isinstance(fake.calls, list)
    first, second = fake.calls
    assert isinstance(first, FakeCall)
    assert first.messages == tuple(history)
    assert first.tools == (SEARCH, WRITE)
    assert first.seed == 7
    assert first.max_tokens == 256
    assert second.messages == (user("again"),)
    assert second.tools == ()
    assert second.seed == -3
    assert second.max_tokens is None
    for call in fake.calls:
        assert type(call.messages) is tuple
        assert type(call.tools) is tuple


def test_later_changes_to_the_callers_lists_do_not_alter_recorded_calls() -> None:
    fake = FakeModel([say("a"), say("b")])
    messages = [user("first")]
    tools = [SEARCH]
    fake.chat(messages, tools, seed=1)
    messages.append(user("second"))
    tools.append(WRITE)
    fake.chat(messages, tools, seed=2)
    messages.clear()
    tools.clear()
    assert fake.calls[0].messages == (user("first"),)
    assert fake.calls[0].tools == (SEARCH,)
    assert fake.calls[1].messages == (user("first"), user("second"))
    assert fake.calls[1].tools == (SEARCH, WRITE)


def test_each_fake_has_its_own_calls() -> None:
    first = FakeModel([say("a")])
    second = FakeModel([say("b")])
    first.chat([user("q")], [], seed=0)
    assert len(first.calls) == 1
    assert second.calls == []


def test_fake_call_is_a_frozen_dataclass() -> None:
    assert dataclasses.is_dataclass(FakeCall)
    assert [f.name for f in dataclasses.fields(FakeCall)] == [
        "messages",
        "tools",
        "seed",
        "max_tokens",
    ]
    call = FakeCall((user("q"),), (SEARCH,), 1, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        call.seed = 2  # type: ignore[misc]
    assert call.seed == 1


# Reply accounting


@pytest.mark.parametrize(
    ("contents", "tokens_in"),
    [
        # tokens = sum over messages of ceil(len(content) / 4)
        ([], 0),
        ([""], 0),
        (["abcd"], 1),  # 4/4 = 1
        (["abcde"], 2),  # 5/4 -> 2
        (["a", "b", "c"], 3),  # 1 + 1 + 1 (not ceil(3/4) = 1)
        (["x" * 9, "", "y" * 8], 5),  # 3 + 0 + 2
        (["z" * 401, "w" * 40, "abcde", "q"], 114),  # 101 + 10 + 2 + 1
    ],
)
def test_tokens_in(contents: list[str], tokens_in: int) -> None:
    fake = FakeModel([say("ok")])
    reply = fake.chat([user(c) for c in contents], [SEARCH, WRITE], seed=0)
    assert reply.tokens_in == tokens_in


def test_tokens_in_counts_every_role() -> None:
    messages = [
        Message(role="system", content="s" * 10),  # 10/4 -> 3
        user("u" * 6),  # 6/4 -> 2
        Message(role="assistant", content="a" * 13),  # 13/4 -> 4
        Message(role="tool", content="t" * 21, tool_call_id="call-1"),  # 21/4 -> 6
    ]
    reply = FakeModel([say("ok")]).chat(messages, [], seed=0)
    assert reply.tokens_in == 15  # 3 + 2 + 4 + 6


@pytest.mark.parametrize(
    ("text", "tokens_out"),
    [("", 0), ("abc", 1), ("abcd", 1), ("abcde", 2), ("m" * 1001, 251)],  # ceil(len / 4)
)
def test_tokens_out_latency_and_stop_for_a_text_reply(text: str, tokens_out: int) -> None:
    reply = FakeModel([say(text)]).chat([user("q")], [], seed=0)
    assert reply.tokens_out == tokens_out
    assert reply.latency_ms == 0.0
    assert reply.finish_reason == "stop"


def test_finish_reason_and_tokens_out_with_tool_calls() -> None:
    # 17 characters of content -> ceil(17 / 4) = 5; the tool call arguments are not counted
    message = Message(
        role="assistant",
        content="let me look it up",
        tool_calls=[ToolCall(id="call-1", name="search", args={"q": "z" * 100})],
    )
    reply = FakeModel([message]).chat([user("q")], [SEARCH], seed=0)
    assert reply.message == message
    assert reply.tokens_out == 5
    assert reply.latency_ms == 0.0
    assert reply.finish_reason == "tool_calls"


def test_callable_replies_are_accounted_the_same_way() -> None:
    replies = iter([say("abcdefghi"), use(("search", {}))])
    fake = FakeModel(lambda messages: next(replies))
    first = fake.chat([user("abcde"), user("a")], [], seed=0)
    assert (first.tokens_in, first.tokens_out) == (3, 3)  # 2 + 1; ceil(9 / 4) = 3
    assert (first.latency_ms, first.finish_reason) == (0.0, "stop")
    second = fake.chat([user("")], [], seed=0)
    assert second.tokens_in == 0
    assert second.finish_reason == "tool_calls"


# Threads


class YieldingScript(Sequence[Message]):
    """A script that hands over to other threads on every access, to expose races."""

    def __init__(self, length: int) -> None:
        self.items = [say(f"reply-{i}") for i in range(length)]

    def __len__(self) -> int:
        time.sleep(0)  # yields the GIL only
        return len(self.items)

    def __getitem__(self, index: Any) -> Any:
        time.sleep(0)
        return self.items[index]


@pytest.fixture
def fast_switching() -> Iterator[None]:
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(before)


def test_each_reply_is_used_exactly_once_across_threads(fast_switching: None) -> None:
    workers, per_worker, length = 8, 50, 300
    fake = FakeModel(YieldingScript(length))
    start = threading.Barrier(workers)

    def run(worker: int) -> tuple[list[str], int]:
        start.wait(timeout=10)
        got: list[str] = []
        exhausted = 0
        for i in range(per_worker):
            try:
                reply = fake.chat([user("q")], [], seed=worker * per_worker + i)
                got.append(reply.message.content)
            except AssertionError:
                exhausted += 1
        return got, exhausted

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, range(workers)))

    used = [content for got, _ in results for content in got]
    assert sorted(used) == sorted(f"reply-{i}" for i in range(length))
    assert sum(exhausted for _, exhausted in results) == 100  # 8 * 50 - 300
    assert sorted(c.seed for c in fake.calls) == list(range(400))
