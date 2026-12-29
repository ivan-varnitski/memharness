"""Tests for memh.agent.loop: the one tool-calling loop of every arm and benchmark."""

import dataclasses
import inspect
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from memh.agent.loop import AgentLoop, LoopResult, Terminal, ToolHost
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.schema import Message, StepContext, ToolCall, ToolResult, ToolSpec
from memh.trace import Recorder, TraceWriter

INVALID_ARGS_TEXT = "ERROR: arguments were not a valid JSON object"


# Fakes


def spec(name: str) -> ToolSpec:
    return ToolSpec(name=name, description=f"{name} tool", parameters={"type": "object"})


class FakeHost:
    """A tool host. Each tool has a queue of results; the last one repeats."""

    def __init__(
        self,
        *names: str,
        results: dict[str, list[ToolResult | Exception]] | None = None,
        on_call: Callable[[], None] | None = None,
    ) -> None:
        self.names = names
        self.results = {name: list(queue) for name, queue in (results or {}).items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.on_call = on_call

    def tools(self) -> list[ToolSpec]:
        return [spec(name) for name in self.names]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        assert tool in self.names, f"{tool!r} was routed to a host that does not offer it"
        self.calls.append((tool, args))
        if self.on_call:
            self.on_call()
        queue = self.results.get(tool) or [ToolResult(content="ok")]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item


class FakeMemory(FakeHost):
    """A memory with tools and a push channel. `injections` maps step number to messages."""

    def __init__(
        self,
        *names: str,
        injections: dict[int, list[Message]] | None = None,
        injection_error: Exception | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*names, **kwargs)
        self.name = "fake-memory"
        self.version = "1"
        self.injections = injections or {}
        self.injection_error = injection_error
        self.steps: list[StepContext] = []

    def context_injection(self, step: StepContext) -> list[Message]:
        self.steps.append(step)
        if self.injection_error:
            raise self.injection_error
        return list(self.injections.get(step.step, []))


class SpyRecorder(Recorder):
    """A real Recorder that also keeps what it was given."""

    def __init__(self, traces_dir: Path) -> None:
        super().__init__(TraceWriter(traces_dir), "stream", {})
        self.models: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []

    def model_call(self, **kwargs: Any) -> None:
        self.models.append(
            kwargs | {"messages": list(kwargs["messages"]), "tools": list(kwargs["tools"])}
        )
        super().model_call(**kwargs)

    def tool_call(self, **kwargs: Any) -> None:
        self.tools.append(dict(kwargs))
        super().tool_call(**kwargs)


class Validator:
    """Rejects arguments that hold `bad`, with that value as the error message."""

    def __init__(self, returns: object = None) -> None:
        self.seen: list[dict[str, Any]] = []
        self.returns = returns

    def __call__(self, args: dict[str, Any]) -> object:
        self.seen.append(args)
        if "bad" in args:
            raise ValueError(args["bad"])
        return self.returns


def terminal(name: str = "submit_answer", validate: Validator | None = None) -> Terminal:
    return Terminal(spec=spec(name), validate=validate or Validator())


# Builders


def system(content: str) -> Message:
    return Message(role="system", content=content)


def user(content: str) -> Message:
    return Message(role="user", content=content)


def tool_message(content: str, call_id: str = "call-1") -> Message:
    return Message(role="tool", content=content, tool_call_id=call_id)


def reply(out_tokens: int, *calls: tuple[str, dict[str, Any]]) -> Message:
    """A reply that FakeModel counts as `out_tokens` output tokens (4 characters each)."""
    return use(*calls).model_copy(update={"content": "x" * (4 * out_tokens)})


START = [system("rules"), user("question?")]


@pytest.fixture
def recorder(tmp_path: Path) -> SpyRecorder:
    return SpyRecorder(tmp_path / "traces")


def run(
    client: FakeModel,
    recorder: Recorder,
    memory: FakeMemory | None = None,
    **kwargs: Any,
) -> LoopResult:
    values: dict[str, Any] = {
        "messages": list(START),
        "phase": "answer",
        "max_steps": 8,
        "seed": 7,
    }
    return AgentLoop(client, recorder).run(
        memory=memory or FakeMemory("search", "write"), **(values | kwargs)
    )


# Interface


def test_terminal_is_a_frozen_dataclass() -> None:
    end = terminal()
    assert dataclasses.is_dataclass(end)
    with pytest.raises(dataclasses.FrozenInstanceError):
        end.spec = spec("other")  # type: ignore[misc]


def test_loop_result_is_a_frozen_pydantic_model(recorder: SpyRecorder) -> None:
    result = run(FakeModel([say("done")]), recorder)
    assert isinstance(result, BaseModel)
    with pytest.raises(ValidationError):
        result.turns = 5


def test_default_clock_and_tool_host_exist() -> None:
    parameters = inspect.signature(AgentLoop.__init__).parameters
    assert parameters["clock"].default is time.perf_counter
    assert {"tools", "call"} <= set(dir(ToolHost))


# Tool collection


def test_tools_are_offered_as_memory_then_extra_then_terminal(recorder: SpyRecorder) -> None:
    client = FakeModel([use(("search", {})), use(("submit_answer", {}))])
    run(
        client,
        recorder,
        FakeMemory("search", "write"),
        extra_tools=FakeHost("look", "move"),
        terminal=terminal(),
    )
    expected = tuple(spec(n) for n in ["search", "write", "look", "move", "submit_answer"])
    assert [call.tools for call in client.calls] == [expected, expected]


@pytest.mark.parametrize(
    ("memory_names", "extra_names", "terminal_name", "clash"),
    [
        (("search", "look"), ("look",), None, "look"),
        (("search", "finish"), (), "finish", "finish"),
        (("search",), ("move", "act"), "act", "act"),
        (("grep", "grep"), (), None, "grep"),
        (("search",), ("hop", "hop"), None, "hop"),
    ],
)
def test_a_tool_name_used_twice_raises_before_any_model_call(
    recorder: SpyRecorder,
    memory_names: tuple[str, ...],
    extra_names: tuple[str, ...],
    terminal_name: str | None,
    clash: str,
) -> None:
    client = FakeModel([say("never")])
    with pytest.raises(ValueError, match=clash):
        run(
            client,
            recorder,
            FakeMemory(*memory_names),
            extra_tools=FakeHost(*extra_names) if extra_names else None,
            terminal=terminal(terminal_name) if terminal_name else None,
        )
    assert client.calls == []


# A whole run, worked out by hand


def full_run(recorder: SpyRecorder) -> tuple[FakeModel, FakeMemory, FakeHost, LoopResult]:
    memory = FakeMemory(
        "search",
        "write",
        injections={
            1: [system("tray!")],
            3: [system("tray!"), user("notes now")],
        },
        results={
            "search": [
                ToolResult(content="0123456789", source_ids=["s2", "s1"], duration_ms=1.5),
                ToolResult(content="ab", source_ids=["s1", "s3"], duration_ms=0.25),
            ],
            "write": [ToolResult(content="disk full", is_error=True, duration_ms=2.25)],
        },
    )
    env = FakeHost(
        "look",
        results={"look": [ToolResult(content="observed", source_ids=["zz"], duration_ms=100.0)]},
    )
    client = FakeModel(
        [
            reply(2, ("search", {"q": "one"}), ("look", {"at": "door"})),
            reply(0, ("write", {"text": "t"}), ("search", {"q": "two"})),
            reply(1, ("submit_answer", {"answer": "42"})),
        ],
        model="agent-model",
    )
    result = run(client, recorder, memory, extra_tools=env, terminal=terminal(), phase="env")
    return client, memory, env, result


def full_run_conversation() -> list[Message]:
    """Everything the model has been shown by its third call."""
    first = reply(2, ("search", {"q": "one"}), ("look", {"at": "door"}))
    second = reply(0, ("write", {"text": "t"}), ("search", {"q": "two"}))
    return [
        *START,
        system("tray!"),  # injected at step 1
        first,
        tool_message("0123456789", "call-1"),
        tool_message("observed", "call-2"),
        second,  # nothing was injected at step 2
        tool_message("ERROR: disk full", "call-1"),
        tool_message("ab", "call-2"),
        system("tray!"),  # injected at step 3
        user("notes now"),
    ]


def test_the_model_sees_the_whole_conversation_in_order(recorder: SpyRecorder) -> None:
    client, memory, env, _ = full_run(recorder)
    conversation = full_run_conversation()
    assert [list(call.messages) for call in client.calls] == [
        conversation[:3],
        conversation[:6],
        conversation,
    ]
    assert memory.calls == [
        ("search", {"q": "one"}),
        ("write", {"text": "t"}),
        ("search", {"q": "two"}),
    ]
    assert env.calls == [("look", {"at": "door"})]


def test_context_injection_is_asked_once_per_step_with_the_messages_so_far(
    recorder: SpyRecorder,
) -> None:
    _, memory, _, _ = full_run(recorder)
    conversation = full_run_conversation()
    assert [(s.phase, s.step) for s in memory.steps] == [("env", 1), ("env", 2), ("env", 3)]
    assert [s.messages for s in memory.steps] == [
        conversation[:2],
        conversation[:6],
        conversation[:9],
    ]


def test_counts_of_a_whole_run(recorder: SpyRecorder) -> None:
    _, _, _, result = full_run(recorder)
    assert result.stop == "terminal"
    assert result.terminal_args == {"answer": "42"}
    assert result.turns == 3
    # Replies hold 8, 0 and 4 characters: 2 + 0 + 1.
    assert result.tokens_out == 3
    # FakeModel counts ceil(len / 4) per message sent.
    # call 1: "rules" 2 + "question?" 3 + "tray!" 2 = 7
    # call 2: 7 + reply 2 + "0123456789" 3 + "observed" 2 = 14
    # call 3: 14 + reply 0 + "ERROR: disk full" 4 + "ab" 1 + "tray!" 2 + "notes now" 3 = 24
    assert result.tokens_in == 7 + 14 + 24
    # Memory only, each once: "tray!" 2 + "0123456789" 3 + "ERROR: disk full" 4 (16 characters,
    # as shown) + "ab" 1 + "tray!" 2 + "notes now" 3. The "look" result does not count.
    assert result.memory_injected_tokens == 15
    # 1.5 + 2.25 + 0.25, without the 100 of "look".
    assert result.memory_tool_ms == 4.0
    # "zz" came from an extra tool.
    assert result.retrieved_source_ids == ["s2", "s1", "s3"]


def test_every_reply_is_recorded_with_what_was_sent(recorder: SpyRecorder) -> None:
    client, _, _, _ = full_run(recorder)
    assert [(r["phase"], r["step"]) for r in recorder.models] == [
        ("env", 1),
        ("env", 2),
        ("env", 3),
    ]
    assert [r["model"] for r in recorder.models] == ["agent-model"] * 3
    assert [r["messages"] for r in recorder.models] == [list(c.messages) for c in client.calls]
    assert [r["tools"] for r in recorder.models] == [list(c.tools) for c in client.calls]
    assert [r["reply"].tokens_in for r in recorder.models] == [7, 14, 24]
    assert [r["reply"].tokens_out for r in recorder.models] == [2, 0, 1]


def test_every_tool_call_is_recorded_with_its_phase_and_step(recorder: SpyRecorder) -> None:
    full_run(recorder)
    seen = [(r["phase"], r["step"], r["call"].name, r["call"].id) for r in recorder.tools]
    assert seen == [
        ("env", 1, "search", "call-1"),
        ("env", 1, "look", "call-2"),
        ("env", 2, "write", "call-1"),
        ("env", 2, "search", "call-2"),
        ("env", 3, "submit_answer", "call-1"),
    ]
    results = [r["result"] for r in recorder.tools]
    assert [r.is_error for r in results] == [False, False, True, False, False]
    assert results[0].content == "0123456789"
    assert results[0].source_ids == ["s2", "s1"]
    assert results[1].content == "observed"
    assert "disk full" in results[2].content
    assert [r.duration_ms for r in results[:4]] == [1.5, 100.0, 2.25, 0.25]


def test_the_callers_messages_are_not_changed(recorder: SpyRecorder) -> None:
    messages = list(START)
    client = FakeModel([use(("search", {})), say("hm"), say("hm")])
    memory = FakeMemory("search", injections={1: [system("tray")]})
    run(client, recorder, memory, messages=messages, terminal=terminal())
    assert messages == START


@pytest.mark.parametrize("seed", [0, 981234567])
def test_the_seed_reaches_every_model_call(recorder: SpyRecorder, seed: int) -> None:
    client = FakeModel([use(("search", {})), use(("write", {})), say("done")])
    run(client, recorder, seed=seed)
    assert [call.seed for call in client.calls] == [seed, seed, seed]


# Tool errors


@pytest.mark.parametrize("name", ["delete", "rm_rf"])
def test_unknown_tool_gets_an_error_and_the_loop_goes_on(recorder: SpyRecorder, name: str) -> None:
    memory = FakeMemory("search")
    client = FakeModel([use((name, {"a": 1})), say("done")])
    result = run(client, recorder, memory, phase="internalize")

    assert client.calls[1].messages[-1] == tool_message(f"ERROR: unknown tool '{name}'")
    assert (result.stop, result.turns) == ("no_tool_call", 2)
    assert memory.calls == []
    assert result.memory_injected_tokens == 0
    [row] = recorder.tools
    assert (row["phase"], row["step"], row["call"].name) == ("internalize", 1, name)
    assert row["result"].is_error


def test_the_terminal_name_is_unknown_without_a_terminal(recorder: SpyRecorder) -> None:
    client = FakeModel([use(("submit_answer", {})), say("done")])
    result = run(client, recorder)
    assert client.calls[1].messages[-1] == tool_message("ERROR: unknown tool 'submit_answer'")
    assert (result.stop, result.terminal_args) == ("no_tool_call", None)


@pytest.mark.parametrize("name", ["search", "look", "submit_answer"])
def test_invalid_json_args_are_not_run(recorder: SpyRecorder, name: str) -> None:
    memory = FakeMemory("search")
    env = FakeHost("look")
    validate = Validator()
    client = FakeModel([use((name, {"_invalid": "{oops"})), use(("submit_answer", {"n": 1}))])
    result = run(client, recorder, memory, extra_tools=env, terminal=terminal(validate=validate))

    assert client.calls[1].messages[-1] == tool_message(INVALID_ARGS_TEXT)
    assert memory.calls == [] and env.calls == []
    assert validate.seen == [{"n": 1}]
    assert (result.stop, result.terminal_args, result.turns) == ("terminal", {"n": 1}, 2)
    assert [(r["step"], r["call"].name) for r in recorder.tools] == [
        (1, name),
        (2, "submit_answer"),
    ]
    assert recorder.tools[0]["result"].is_error


def test_an_error_from_an_extra_tool_is_prefixed_and_not_counted(recorder: SpyRecorder) -> None:
    env = FakeHost(
        "look", results={"look": [ToolResult(content="wall", is_error=True, duration_ms=9.0)]}
    )
    client = FakeModel([use(("look", {})), say("done")])
    result = run(client, recorder, extra_tools=env)
    assert client.calls[1].messages[-1] == tool_message("ERROR: wall")
    assert (result.memory_injected_tokens, result.memory_tool_ms) == (0, 0.0)
    assert recorder.tools[0]["result"].is_error


# Exceptions pass through


@pytest.mark.parametrize("error", [RuntimeError("boom-memory"), ValueError("boom-value")])
def test_exceptions_from_memory_tools_are_not_caught(
    recorder: SpyRecorder, error: Exception
) -> None:
    memory = FakeMemory("search", results={"search": [error]})
    client = FakeModel([use(("search", {})), say("never")])
    with pytest.raises(type(error)) as raised:
        run(client, recorder, memory, terminal=terminal())
    assert raised.value is error
    assert len(client.calls) == 1
    # The reply that asked for the call was recorded.
    assert len(recorder.models) == 1


@pytest.mark.parametrize("error", [KeyError("boom-env"), ValueError("boom-env")])
def test_exceptions_from_extra_tools_are_not_caught(
    recorder: SpyRecorder, error: Exception
) -> None:
    env = FakeHost("look", results={"look": [error]})
    client = FakeModel([use(("look", {})), say("never")])
    with pytest.raises(type(error)) as raised:
        run(client, recorder, extra_tools=env)
    assert raised.value is error


@pytest.mark.parametrize("error", [ModelError("down"), ValueError("bad reply")])
def test_exceptions_from_the_client_are_not_caught(recorder: SpyRecorder, error: Exception) -> None:
    client = FakeModel([use(("search", {})), error])
    with pytest.raises(type(error)) as raised:
        run(client, recorder)
    assert raised.value is error
    assert len(recorder.models) == 1
    assert len(recorder.tools) == 1


@pytest.mark.parametrize("error", [RuntimeError("tray"), ValueError("tray")])
def test_exceptions_from_context_injection_are_not_caught(
    recorder: SpyRecorder, error: Exception
) -> None:
    client = FakeModel([say("never")])
    with pytest.raises(type(error)) as raised:
        run(client, recorder, FakeMemory("search", injection_error=error))
    assert raised.value is error
    assert client.calls == []


# The terminal call


@pytest.mark.parametrize("returns", [None, 0, False, "parsed"])
def test_a_terminal_call_stops_whatever_validate_returns(
    recorder: SpyRecorder, returns: object
) -> None:
    validate = Validator(returns)
    client = FakeModel([use(("env_step", {"action": "go"})), say("never")])
    result = run(client, recorder, terminal=terminal("env_step", validate), phase="env")
    assert (result.stop, result.turns) == ("terminal", 1)
    assert result.terminal_args == {"action": "go"}
    assert validate.seen == [{"action": "go"}]
    assert len(client.calls) == 1
    [row] = recorder.tools
    assert (row["phase"], row["step"], row["call"].name) == ("env", 1, "env_step")
    assert row["call"].args == {"action": "go"}
    assert not row["result"].is_error


def test_calls_after_the_terminal_call_are_not_run(recorder: SpyRecorder) -> None:
    memory = FakeMemory("write", results={"write": [ToolResult(content="saved", duration_ms=1.0)]})
    env = FakeHost("look")
    client = FakeModel(
        [
            use(
                ("write", {"n": 1}),
                ("submit_answer", {"pick": "first"}),
                ("write", {"n": 2}),
                ("look", {}),
                ("submit_answer", {"pick": "second"}),
            )
        ]
    )
    result = run(client, recorder, memory, extra_tools=env, terminal=terminal())
    assert result.terminal_args == {"pick": "first"}
    assert memory.calls == [("write", {"n": 1})]
    assert env.calls == []
    # "saved" is 5 characters: 2 tokens, counted although the model is not called again.
    assert result.memory_injected_tokens == 2
    assert result.memory_tool_ms == 1.0
    assert [r["call"].name for r in recorder.tools][:2] == ["write", "submit_answer"]


@pytest.mark.parametrize("message", ["answer: field required", "confidence: too high"])
def test_a_failed_terminal_call_is_shown_as_an_error(recorder: SpyRecorder, message: str) -> None:
    client = FakeModel(
        [use(("submit_answer", {"bad": message})), use(("submit_answer", {"good": 1}))]
    )
    result = run(client, recorder, terminal=terminal())

    assert client.calls[1].messages[-1] == tool_message(f"ERROR: {message}")
    assert (result.stop, result.turns, result.terminal_args) == ("terminal", 2, {"good": 1})
    assert result.memory_injected_tokens == 0
    assert [(r["step"], r["result"].is_error) for r in recorder.tools] == [(1, True), (2, False)]
    assert message in recorder.tools[0]["result"].content


def test_calls_after_a_failed_terminal_call_still_run(recorder: SpyRecorder) -> None:
    memory = FakeMemory("write")
    client = FakeModel(
        [
            use(
                ("submit_answer", {"bad": "no"}),
                ("write", {"n": 1}),
                ("submit_answer", {"v": 2}),
                ("write", {"n": 2}),
            )
        ]
    )
    result = run(client, recorder, memory, terminal=terminal())
    assert (result.stop, result.turns, result.terminal_args) == ("terminal", 1, {"v": 2})
    assert memory.calls == [("write", {"n": 1})]
    assert [r["call"].name for r in recorder.tools][:3] == [
        "submit_answer",
        "write",
        "submit_answer",
    ]


# Replies without a tool call


def test_without_a_terminal_a_text_reply_ends_the_run(recorder: SpyRecorder) -> None:
    client = FakeModel([say("all noted"), say("never")])
    result = run(client, recorder, phase="internalize")
    assert (result.stop, result.turns, result.terminal_args) == ("no_tool_call", 1, None)
    assert len(client.calls) == 1
    # "all noted" is 9 characters; START is 2 + 3 tokens.
    assert (result.tokens_in, result.tokens_out) == (5, 3)
    assert result.memory_injected_tokens == 0
    assert result.memory_tool_ms == 0.0
    assert result.retrieved_source_ids is None


@pytest.mark.parametrize("name", ["submit_answer", "env_step"])
def test_the_model_is_reminded_once(recorder: SpyRecorder, name: str) -> None:
    client = FakeModel([say("I think 4"), say("It is 4"), say("never")])
    memory = FakeMemory("search", injections={2: [system("tray")]})
    result = run(client, recorder, memory, terminal=terminal(name))

    assert (result.stop, result.turns, result.terminal_args) == ("no_tool_call", 2, None)
    assert len(client.calls) == 2
    assert list(client.calls[1].messages) == [
        *START,
        say("I think 4"),
        user(f"Finish by calling {name}."),
        system("tray"),
    ]
    assert [s.step for s in memory.steps] == [1, 2]
    # The reminder is not memory: only "tray" counts.
    assert result.memory_injected_tokens == 1


def test_the_reminder_can_lead_to_a_terminal_call(recorder: SpyRecorder) -> None:
    client = FakeModel([say("hm"), use(("submit_answer", {"a": 1}))])
    result = run(client, recorder, terminal=terminal())
    assert (result.stop, result.turns, result.terminal_args) == ("terminal", 2, {"a": 1})
    assert [r["step"] for r in recorder.models] == [1, 2]
    assert [r["step"] for r in recorder.tools] == [2]


def test_the_reminder_is_given_once_per_run_not_once_in_a_row(recorder: SpyRecorder) -> None:
    client = FakeModel([say("hm"), use(("search", {})), say("hm again"), say("never")])
    result = run(client, recorder, terminal=terminal())
    assert (result.stop, result.turns) == ("no_tool_call", 3)
    reminder = user("Finish by calling submit_answer.")
    assert client.calls[2].messages.count(reminder) == 1


def test_each_run_has_its_own_reminder(recorder: SpyRecorder) -> None:
    client = FakeModel([say("a"), say("b"), say("c"), say("d")])
    loop = AgentLoop(client, recorder)
    for _ in range(2):
        result = loop.run(
            memory=FakeMemory(),
            messages=list(START),
            phase="answer",
            max_steps=5,
            seed=1,
            terminal=terminal(),
        )
        assert (result.stop, result.turns) == ("no_tool_call", 2)


# The step limit


@pytest.mark.parametrize("max_steps", [1, 3, 5])
def test_max_steps_stops_after_running_the_last_calls(
    recorder: SpyRecorder, max_steps: int
) -> None:
    memory = FakeMemory("write", results={"write": [ToolResult(content="saved", duration_ms=0.5)]})
    client = FakeModel([use(("write", {"n": n})) for n in range(1, 7)])
    result = run(client, recorder, memory, max_steps=max_steps)

    assert (result.stop, result.turns, result.terminal_args) == ("max_steps", max_steps, None)
    assert len(client.calls) == max_steps
    assert len(memory.steps) == max_steps
    assert [args["n"] for _, args in memory.calls] == list(range(1, max_steps + 1))
    assert len(recorder.tools) == max_steps
    # "saved" is 2 tokens, once per call however often it is resent.
    assert result.memory_injected_tokens == 2 * max_steps
    assert result.memory_tool_ms == 0.5 * max_steps


def test_all_calls_of_the_last_reply_are_run(recorder: SpyRecorder) -> None:
    memory = FakeMemory("write")
    client = FakeModel([use(("write", {"n": 1}), ("write", {"n": 2}), ("write", {"n": 3}))])
    result = run(client, recorder, memory, max_steps=1, terminal=terminal())
    assert result.stop == "max_steps"
    assert [args["n"] for _, args in memory.calls] == [1, 2, 3]


@pytest.mark.parametrize("max_steps", [1, 3])
def test_a_terminal_call_in_the_last_allowed_reply_counts(
    recorder: SpyRecorder, max_steps: int
) -> None:
    script = [use(("search", {}))] * (max_steps - 1) + [use(("submit_answer", {"a": 2}))]
    result = run(FakeModel(script), recorder, max_steps=max_steps, terminal=terminal())
    assert (result.stop, result.turns, result.terminal_args) == ("terminal", max_steps, {"a": 2})


def test_a_failed_terminal_call_in_the_last_reply_is_max_steps(recorder: SpyRecorder) -> None:
    client = FakeModel([use(("search", {})), use(("submit_answer", {"bad": "no"}))])
    result = run(client, recorder, max_steps=2, terminal=terminal())
    assert (result.stop, result.turns, result.terminal_args) == ("max_steps", 2, None)
    assert len(client.calls) == 2


def test_a_first_text_reply_at_the_step_limit_is_max_steps(recorder: SpyRecorder) -> None:
    client = FakeModel([say("hm"), say("never")])
    result = run(client, recorder, max_steps=1, terminal=terminal())
    assert (result.stop, result.turns) == ("max_steps", 1)
    assert len(client.calls) == 1


@pytest.mark.parametrize("end", [None, "submit_answer"])
def test_a_final_text_reply_at_the_step_limit_is_no_tool_call(
    recorder: SpyRecorder, end: str | None
) -> None:
    # With a terminal it takes two text replies to stop, without one it takes one.
    script = [say("hm"), say("hm")] if end else [say("hm")]
    result = run(
        FakeModel(script),
        recorder,
        max_steps=len(script),
        terminal=terminal(end) if end else None,
    )
    assert (result.stop, result.turns) == ("no_tool_call", len(script))


# The token limit


def test_without_a_token_limit_the_client_gets_none(recorder: SpyRecorder) -> None:
    client = FakeModel([reply(500, ("search", {})), say("done")])
    result = run(client, recorder)
    assert [call.max_tokens for call in client.calls] == [None, None]
    assert result.stop == "no_tool_call"


def test_a_limit_for_one_reply_applies_to_every_call(recorder: SpyRecorder) -> None:
    client = FakeModel([reply(30, ("search", {})), reply(30, ("search", {})), say("done")])
    result = run(client, recorder, max_reply_tokens=30)
    # A reply that was cut off does not end the run.
    assert [call.max_tokens for call in client.calls] == [30, 30, 30]
    assert result.stop == "no_tool_call"


def test_the_smaller_of_both_token_limits_applies(recorder: SpyRecorder) -> None:
    client = FakeModel(
        [reply(10, ("search", {})), reply(10, ("search", {})), reply(5, ("search", {}))]
    )
    result = run(client, recorder, max_tokens=25, max_reply_tokens=12)
    assert [call.max_tokens for call in client.calls] == [12, 12, 5]
    assert (result.stop, result.tokens_out) == ("max_tokens", 25)


def test_each_call_gets_what_remains_and_zero_left_stops(recorder: SpyRecorder) -> None:
    memory = FakeMemory("write")
    sizes = [10, 10, 4, 1, 1]
    client = FakeModel([reply(size, ("write", {"size": size})) for size in sizes])
    result = run(client, recorder, memory, max_tokens=25)

    # 25, then 25-10, 15-10, 5-4; the fourth reply uses the last token.
    assert [call.max_tokens for call in client.calls] == [25, 15, 5, 1]
    assert (result.stop, result.turns, result.tokens_out) == ("max_tokens", 4, 25)
    assert len(memory.calls) == 4
    assert len(memory.steps) == 4


def test_a_reply_over_the_limit_stops_after_its_calls(recorder: SpyRecorder) -> None:
    memory = FakeMemory("write")
    client = FakeModel(
        [reply(10, ("write", {"n": 1})), reply(10, ("write", {"n": 2}), ("write", {"n": 3}))]
    )
    result = run(client, recorder, memory, max_tokens=15, terminal=terminal())
    assert [call.max_tokens for call in client.calls] == [15, 5]
    assert (result.stop, result.turns, result.tokens_out) == ("max_tokens", 2, 20)
    assert [args["n"] for _, args in memory.calls] == [1, 2, 3]


def test_one_token_left_still_calls_the_model(recorder: SpyRecorder) -> None:
    client = FakeModel([reply(10, ("search", {})), reply(1, ("submit_answer", {}))])
    result = run(client, recorder, max_tokens=11, terminal=terminal())
    assert [call.max_tokens for call in client.calls] == [11, 1]
    assert (result.stop, result.terminal_args) == ("terminal", {})


@pytest.mark.parametrize("limit", [10, 6])
def test_a_terminal_call_that_uses_up_the_tokens_still_counts(
    recorder: SpyRecorder, limit: int
) -> None:
    memory = FakeMemory("write")
    client = FakeModel([reply(10, ("write", {}), ("submit_answer", {"a": 3}))])
    result = run(client, recorder, memory, max_tokens=limit, terminal=terminal())
    assert (result.stop, result.turns, result.terminal_args) == ("terminal", 1, {"a": 3})
    assert len(memory.calls) == 1


def test_a_failed_terminal_call_with_no_tokens_left_is_max_tokens(
    recorder: SpyRecorder,
) -> None:
    memory = FakeMemory("write")
    client = FakeModel([reply(8, ("submit_answer", {"bad": "no"}), ("write", {})), say("never")])
    result = run(client, recorder, memory, max_tokens=8, terminal=terminal())
    assert (result.stop, result.turns, result.terminal_args) == ("max_tokens", 1, None)
    assert len(client.calls) == 1
    assert len(memory.calls) == 1
    assert [r["call"].name for r in recorder.tools] == ["submit_answer", "write"]


def test_no_reminder_call_is_made_with_no_tokens_left(recorder: SpyRecorder) -> None:
    client = FakeModel([reply(5), say("never")])
    result = run(client, recorder, max_tokens=5, terminal=terminal())
    assert (result.stop, result.turns) == ("max_tokens", 1)
    assert len(client.calls) == 1


def test_the_reminded_call_gets_what_remains(recorder: SpyRecorder) -> None:
    client = FakeModel([reply(10), use(("submit_answer", {}))])
    result = run(client, recorder, max_tokens=30, terminal=terminal())
    assert [call.max_tokens for call in client.calls] == [30, 20]
    assert result.stop == "terminal"


def test_running_out_of_tokens_on_the_last_step_is_max_tokens(recorder: SpyRecorder) -> None:
    client = FakeModel([reply(9, ("search", {}))])
    result = run(client, recorder, max_steps=1, max_tokens=9)
    assert result.stop == "max_tokens"


# Memory accounting and sources


def test_each_injected_message_and_memory_result_is_rounded_and_counted_once(
    recorder: SpyRecorder,
) -> None:
    long_text = "y" * 10_001
    memory = FakeMemory(
        "read",
        injections={step: [system("abcde"), system("abcde")] for step in (1, 2, 3)},
        results={"read": [ToolResult(content=long_text)]},
    )
    client = FakeModel([use(("read", {})), use(("read", {})), say("done")])
    result = run(client, recorder, memory)

    # The model sees the whole result, not the trace's shortened copy.
    assert client.calls[1].messages[-3] == tool_message(long_text)
    # 6 injected messages of ceil(5/4) = 2, and 2 results of ceil(10001/4) = 2501.
    assert result.memory_injected_tokens == 6 * 2 + 2 * 2501


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ([None, None], None),
        ([["b", "a", "b"], None, ["c", "a"]], ["b", "a", "c"]),
        ([None, ["z9"], ["a1", "z9"]], ["z9", "a1"]),
        ([[]], []),
    ],
)
def test_retrieved_source_ids(
    recorder: SpyRecorder,
    reported: list[list[str] | None],
    expected: list[str] | None,
) -> None:
    memory = FakeMemory(
        "search",
        results={"search": [ToolResult(content="r", source_ids=ids) for ids in reported]},
    )
    client = FakeModel([use(("search", {}))] * len(reported) + [say("done")])
    result = run(client, recorder, memory)
    assert result.retrieved_source_ids == expected


# Wall time


def test_wall_ms_is_measured_with_the_clock(recorder: SpyRecorder) -> None:
    now = [100.0]

    def advance(seconds: float) -> None:
        now[0] += seconds

    replies = iter([use(("search", {}), ("look", {})), say("done")])

    def answer(messages: list[Message]) -> Message:
        advance(0.5)
        return next(replies)

    memory = FakeMemory(
        "search",
        results={"search": [ToolResult(content="r", duration_ms=3.0)]},
        on_call=lambda: advance(0.25),
    )
    env = FakeHost("look", on_call=lambda: advance(2.0))
    result = AgentLoop(FakeModel(answer), recorder, clock=lambda: now[0]).run(
        memory=memory,
        messages=list(START),
        phase="env",
        max_steps=4,
        seed=1,
        extra_tools=env,
    )
    # Seconds: 0.5 + 0.25 + 2.0 + 0.5 = 3.25.
    assert result.wall_ms == 3250.0
    # Reported durations, not clock time.
    assert result.memory_tool_ms == 3.0


def test_a_terminal_reply_is_recorded_once(recorder: SpyRecorder) -> None:
    call = ToolCall(id="abc-123", name="submit_answer", args={"a": 1})
    message = Message(role="assistant", content="", tool_calls=[call])
    run(FakeModel([message]), recorder, terminal=terminal(), phase="tta")
    assert [(r["phase"], r["step"]) for r in recorder.models] == [("tta", 1)]
    assert [(r["phase"], r["step"], r["call"]) for r in recorder.tools] == [("tta", 1, call)]


# The conversation in the result


def test_the_result_holds_the_whole_conversation(recorder: SpyRecorder) -> None:
    # Given and injected messages, replies and tool results, up to the terminal call's result.
    _, _, _, result = full_run(recorder)
    assert result.messages == [
        *full_run_conversation(),
        reply(1, ("submit_answer", {"answer": "42"})),
        tool_message("", "call-1"),
    ]


def test_the_result_holds_the_reminder_and_the_last_text_reply(recorder: SpyRecorder) -> None:
    client = FakeModel([say("first"), say("second")])
    result = run(client, recorder, FakeMemory(), terminal=terminal())
    assert result.messages == [
        *START,
        say("first"),
        user("Finish by calling submit_answer."),
        say("second"),
    ]


@pytest.mark.parametrize("max_steps", [1, 2])
def test_the_result_of_a_run_out_of_steps_ends_with_tool_results(
    recorder: SpyRecorder, max_steps: int
) -> None:
    client = FakeModel(lambda messages: use(("search", {})))
    given = list(START)
    result = run(client, recorder, FakeMemory("search"), messages=given, max_steps=max_steps)
    assert result.stop == "max_steps"
    assert result.messages == START + [use(("search", {})), tool_message("ok")] * max_steps
    assert given == START


NOT_RUN = "not run: the step had ended"


@pytest.mark.parametrize(
    "limits",
    [{}, {"max_steps": 1}, {"max_tokens": 1}],
    ids=["within-limits", "last-step", "tokens-used-up"],
)
def test_calls_left_after_the_terminal_call_are_answered_and_count_as_none(
    recorder: SpyRecorder, limits: dict[str, int]
) -> None:
    result_of_search = ToolResult(content="found", source_ids=["s1"], duration_ms=5.0)
    memory = FakeMemory("search", results={"search": [result_of_search]})
    env = FakeHost("look")
    validate = Validator()
    last = reply(
        1,
        ("submit_answer", {"pick": "first"}),
        ("search", {}),
        ("look", {}),
        ("no_such_tool", {}),
        ("search", {"_invalid": "{oops"}),
        ("submit_answer", {"pick": "second"}),
    )

    result = run(
        FakeModel([last]),
        recorder,
        memory,
        extra_tools=env,
        terminal=terminal(validate=validate),
        **limits,
    )

    assert result.messages == [
        *START,
        last,
        tool_message("", "call-1"),
        *[tool_message(NOT_RUN, f"call-{number}") for number in range(2, 7)],
    ]
    assert (result.stop, result.terminal_args) == ("terminal", {"pick": "first"})
    assert memory.calls == [] and env.calls == []
    assert validate.seen == [{"pick": "first"}]
    assert [r["call"].name for r in recorder.tools] == ["submit_answer"]
    assert (result.memory_injected_tokens, result.memory_tool_ms) == (0, 0.0)
    assert result.retrieved_source_ids is None


def test_calls_before_the_terminal_call_run_and_those_after_are_answered_in_order(
    recorder: SpyRecorder,
) -> None:
    memory = FakeMemory("search", "write")
    last = use(("search", {}), ("submit_answer", {}), ("write", {}))

    result = run(FakeModel([last]), recorder, memory, terminal=terminal())

    assert result.messages == [
        *START,
        last,
        tool_message("ok", "call-1"),
        tool_message("", "call-2"),
        tool_message(NOT_RUN, "call-3"),
    ]
    assert memory.calls == [("search", {})]
    assert [r["call"].name for r in recorder.tools] == ["search", "submit_answer"]
    # "ok" of the one call that ran.
    assert result.memory_injected_tokens == 1
