"""Tests for the events that an environment job writes."""

import json
import math
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from memh.agent.loop import AgentLoop, LoopResult, Terminal
from memh.config import Limits
from memh.envrun import EnvJob, run_env_instance
from memh.envs.base import EnvInstance, Observation, UnitOutcome
from memh.memory.folder import FolderMemory
from memh.models.base import ModelError
from memh.models.fake import FakeModel, use
from memh.qa import QADeps
from memh.schema import Answer, Message, Probe, ToolResult, ToolSpec
from memh.store import ResultStore
from memh.trace import TraceWriter

ARM = "folder-raw"
INSTANCE = "pm-77"
WHO = {"kind", "benchmark", "instance", "arm"}
ASKED = WHO | {"probe", "repeat"}
ANSWERED = ASKED | {"tokens", "turns", "seconds", "error"}

# The unit of each step, None for a step of no unit. u-mon comes back after u-tue.
SCRIPT: list[str | None] = [None, "u-mon", None, "u-tue", "u-mon", None, "u-wed"]
UNITS = ["u-mon", "u-tue", "u-wed", "u-never"]
# How many model calls each step takes: the first ones only look.
CALLS = [1, 2, 1, 1, 3, 1, 2]
# The loop's wall time of each step, in ms; a real clock gives no fixed numbers.
WALL = [10.0, 200.0, 30.0, 4000.0, 500.0, 60.0, 7000.0]


class Sink:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.seen: Callable[[dict[str, Any]], None] = lambda event: None

    def write(self, kind: str, **fields: Any) -> None:
        event = json.loads(json.dumps({"kind": kind, **fields}))
        self.events.append(event)
        self.seen(event)

    def of(self, *kinds: str) -> list[dict[str, Any]]:
        return [event for event in self.events if event["kind"] in kinds]


def text_of(step: int) -> str:
    return f"Observation number {step}."


def step_of(messages: Sequence[Message]) -> int:
    texts = [text_of(step) for step in range(len(SCRIPT))]
    return next(
        texts.index(message.content)
        for message in reversed(messages)
        if message.role == "user" and message.content in texts
    )


def agent(messages: list[Message]) -> Message:
    step = step_of(messages)
    start = max(i for i, m in enumerate(messages) if m.content == text_of(step))
    done = sum(message.role == "assistant" for message in messages[start:])
    if done + 1 < CALLS[step]:
        return use(("look", {}))
    return use(("act", {})).model_copy(update={"content": "a" * (4 * (step + 1))})


def outcomes() -> dict[str, UnitOutcome]:
    said = Answer(status="answered", answer="went home", confidence=0.5)
    return {
        # Own answer and scores: the judge labels it, not the environment.
        "u-mon": UnitOutcome(answer=said, scores={"tp": 1.0, "fp": 0.0, "fn": 0.0}),
        # tp=3, fp=1, fn=2: accuracy [6, 9], false statements [1, 4].
        "u-tue": UnitOutcome(scores={"tp": 3.0, "fp": 1.0, "fn": 2.0}),
        # No tp, fp or fn: no label.
        "u-wed": UnitOutcome(scores={"precision": 0.5}),
        # Nothing right: accuracy [0, 4], false statements [3, 3].
        "u-never": UnitOutcome(scores={"tp": 0.0, "fp": 3.0, "fn": 1.0}),
    }


class Walk:
    def __init__(self) -> None:
        self.index = 0

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="look", description="Look.", parameters={"type": "object"})]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content="a door", duration_ms=1.0)

    def prompt_section(self) -> str:
        return "You walk."

    def terminal(self) -> Terminal:
        spec = ToolSpec(name="act", description="Act.", parameters={"type": "object"})
        return Terminal(spec=spec, validate=lambda args: None)

    def _observe(self) -> Observation:
        return Observation(text=text_of(self.index), unit=SCRIPT[self.index], segment=0)

    def reset(self) -> Observation:
        return self._observe()

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        self.index += 1
        return self._observe() if self.index < len(SCRIPT) else None

    def outcomes(self) -> dict[str, UnitOutcome]:
        return outcomes()

    def close(self) -> None:
        pass


class Bench:
    def __init__(self, root: Path, store: ResultStore) -> None:
        self.root = root
        self.store = store
        self.sink = Sink()
        self.client = FakeModel(agent)
        # For each model call: its step and how many events there were then.
        self.asked: list[tuple[int, int]] = []

    def run(
        self,
        reply: Callable[[list[Message]], Message] = agent,
        *,
        repeats: int = 1,
        broken_memory: set[int] | None = None,
    ) -> None:
        made: list[None] = []

        def noted(messages: list[Message]) -> Message:
            self.asked.append((step_of(messages), len(self.sink.events)))
            return reply(messages)

        def make_memory() -> FolderMemory:
            made.append(None)
            if len(made) in (broken_memory or set()):
                raise RuntimeError("no memory today")
            return FolderMemory("raw", self.root / "work")

        units = [
            Probe(
                probe_id=unit,
                instance_id=INSTANCE,
                question=f"What was done in {unit}?",
                gold_answers=["gold"],
                answer_kind="free",
                category="day",
                trust_tags=[],
            )
            for unit in UNITS
        ]
        self.client = FakeModel(noted)
        job = EnvJob(
            run_id="run-1",
            benchmark="pm",
            arm=ARM,
            instance_id=INSTANCE,
            instance=EnvInstance(units=units, make_env=Walk, context_reset="none"),
            repeats=repeats,
            seed=11,
            limits=Limits(),
        )
        deps = QADeps(
            store=self.store,
            client=self.client,
            traces=TraceWriter(self.root / "traces"),
            snapshots_dir=self.root / "snapshots",
            make_memory=make_memory,
            events=self.sink,
        )
        run_env_instance(job, deps)

    def rows(self) -> dict[tuple[str, int], dict[str, Any]]:
        found = self.store.query("SELECT * FROM attempts")
        return {(row["probe_id"], row["repeat"]): row for row in found}


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    original = AgentLoop.run

    def timed(self: AgentLoop, **kwargs: Any) -> LoopResult:
        step = step_of(list(kwargs["messages"]))
        result = original(self, **kwargs)
        return result.model_copy(update={"wall_ms": WALL[step]})

    monkeypatch.setattr(AgentLoop, "run", timed)
    with ResultStore(tmp_path / "store") as store:
        yield Bench(tmp_path, store)


def tokens_of(client: FakeModel, step: int) -> int:
    """What the model calls of one step took, in and out."""
    total = 0
    for call in client.calls:
        if step_of(call.messages) != step:
            continue
        total += sum(math.ceil(len(message.content) / 4) for message in call.messages)
        total += math.ceil(len(agent(list(call.messages)).content) / 4)
    return total


def named(events: list[dict[str, Any]], unit: str) -> list[dict[str, Any]]:
    return [event for event in events if event["probe"] == unit]


def test_a_step_of_no_unit_is_reading(bench: Bench) -> None:
    bench.run(repeats=2)

    reading = bench.sink.of("reading")
    assert [event["position"] for event in reading] == [1, 2, 3] * 2  # steps 0, 2 and 5
    for event in reading:
        assert set(event) == WHO | {"source", "position", "of"}
        assert (event["benchmark"], event["instance"], event["arm"]) == ("pm", INSTANCE, ARM)
        assert (event["source"], event["of"]) == (None, 0)
    # Each is written before its step is worked on.
    events = bench.sink.events
    firsts = {}
    for step, count in bench.asked[: len(bench.asked) // 2]:
        firsts.setdefault(step, events[:count])
    for step, position in ((0, 1), (2, 2), (5, 3)):
        before = [event for event in firsts[step] if event["kind"] == "reading"]
        assert before[-1]["position"] == position


def test_a_unit_is_started_when_it_is_first_seen(bench: Bench) -> None:
    bench.run(repeats=2)

    started = bench.sink.of("answer_started")
    assert [(event["probe"], event["repeat"]) for event in started] == [
        (unit, repeat) for repeat in (0, 1) for unit in ("u-mon", "u-tue", "u-wed")
    ]
    assert all(set(event) == ASKED for event in started)
    half = bench.asked[: len(bench.asked) // 2]
    for unit, step in (("u-mon", 1), ("u-tue", 3), ("u-wed", 6)):
        count = next(count for at, count in half if at == step)
        before = bench.sink.events[:count]
        assert unit in [event["probe"] for event in before if event["kind"] == "answer_started"]


def test_a_unit_is_answered_when_the_next_begins_and_with_the_final_numbers(bench: Bench) -> None:
    bench.run()

    answered = bench.sink.of("answered")
    assert all(set(event) == ANSWERED and event["error"] is False for event in answered)
    turns = {unit: [event["turns"] for event in named(answered, unit)] for unit in UNITS}
    # u-mon: step 1 (2 calls) when u-tue begins; steps 1 and 4 (2 + 3) when u-wed begins, and
    # again at the end. u-tue: step 3 (1 call), and at the end. u-wed: step 6 (2 calls), twice.
    # u-never is only reported when the repeat is stored.
    assert turns == {"u-mon": [2, 5, 5], "u-tue": [1, 1], "u-wed": [2, 2], "u-never": [0]}
    seconds = {unit: [event["seconds"] for event in named(answered, unit)] for unit in UNITS}
    # 200 ms, then 200 + 500; 4000 ms; 7000 ms.
    assert seconds == {
        "u-mon": pytest.approx([0.2, 0.7, 0.7]),
        "u-tue": pytest.approx([4.0, 4.0]),
        "u-wed": pytest.approx([7.0, 7.0]),
        "u-never": pytest.approx([0.0]),
    }
    one, four = tokens_of(bench.client, 1), tokens_of(bench.client, 4)
    tue, wed = tokens_of(bench.client, 3), tokens_of(bench.client, 6)
    tokens = {unit: [event["tokens"] for event in named(answered, unit)] for unit in UNITS}
    assert tokens == {
        "u-mon": [one, one + four, one + four],
        "u-tue": [tue, tue],
        "u-wed": [wed, wed],
        "u-never": [0],
    }
    for (unit, _), row in bench.rows().items():
        last = named(answered, unit)[-1]
        assert last["tokens"] == row["tokens_in"] + row["tokens_out"]
        assert last["turns"] == row["turns"]
        assert last["seconds"] == pytest.approx(row["wall_ms"] / 1000)


def test_a_unit_is_answered_as_soon_as_another_begins(bench: Bench) -> None:
    bench.run()

    def done_before(step: int) -> list[str]:
        count = next(count for at, count in bench.asked if at == step)
        return [
            event["probe"] for event in bench.sink.events[:count] if event["kind"] == "answered"
        ]

    assert done_before(2) == []  # a step of no unit ends none
    assert done_before(3) == ["u-mon"]  # u-tue begins
    assert done_before(4) == ["u-mon", "u-tue"]  # u-mon is back
    assert done_before(5) == ["u-mon", "u-tue"]
    assert done_before(6) == ["u-mon", "u-tue", "u-mon"]


def test_the_final_numbers_come_after_the_repeat_is_stored(bench: Bench) -> None:
    stored: list[tuple[str, bool]] = []

    def look(event: dict[str, Any]) -> None:
        if event["kind"] == "answered":
            stored.append((event["probe"], (event["probe"], 0) in bench.rows()))

    bench.sink.seen = look

    bench.run()

    for unit, earlier in (("u-mon", 2), ("u-tue", 1), ("u-wed", 1), ("u-never", 0)):
        flags = [was for probe, was in stored if probe == unit]
        assert flags == [False] * earlier + [True]


def test_a_unit_scored_by_the_environment_is_judged(bench: Bench) -> None:
    stored: list[bool] = []

    def look(event: dict[str, Any]) -> None:
        if event["kind"] == "judged":
            stored.append((event["probe"], event["repeat"]) in bench.rows())

    bench.sink.seen = look

    bench.run(repeats=2)

    judged = bench.sink.of("judged")
    assert stored == [True] * 4
    assert all(set(event) == ASKED | {"label", "cells"} for event in judged)
    found = {
        (event["probe"], event["repeat"]): (event["label"], event["cells"]) for event in judged
    }
    tue = ("partial", {"accuracy": [6, 9], "false_statement_rate": [1, 4]})
    never = ("incorrect", {"accuracy": [0, 4], "false_statement_rate": [3, 3]})
    assert found == {
        ("u-tue", 0): tue,
        ("u-tue", 1): tue,
        ("u-never", 0): never,
        ("u-never", 1): never,
    }
    assert bench.sink.of("dropped") == []


@pytest.mark.parametrize("failing_step", [0, 4], ids=["at once", "late"])
def test_a_failed_repeat_answers_every_unit_with_an_error(bench: Bench, failing_step: int) -> None:
    seen: list[None] = []

    def reply(messages: list[Message]) -> Message:
        if step_of(messages) == failing_step and not seen:
            seen.append(None)
            raise ModelError("agent unreachable")
        return agent(messages)

    bench.run(reply, repeats=2)

    answered = bench.sink.of("answered")
    for unit in UNITS:
        first = [event for event in named(answered, unit) if event["repeat"] == 0]
        second = [event for event in named(answered, unit) if event["repeat"] == 1]
        assert first[-1]["error"] is True
        assert second[-1]["error"] is False
    assert {event["repeat"] for event in bench.sink.of("judged")} == {1}
    assert bench.sink.of("dropped") == []
    assert "unreachable" not in json.dumps(bench.sink.events)


def test_a_repeat_whose_memory_cannot_be_made_is_answered_with_errors(bench: Bench) -> None:
    bench.run(broken_memory={1})

    answered = bench.sink.of("answered")
    assert sorted(event["probe"] for event in answered) == sorted(UNITS)
    assert all(event["error"] is True for event in answered)
    assert bench.sink.of("answer_started", "reading", "judged") == []
