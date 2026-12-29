"""Tests for delivery: the agent receives the sources one after another and saves what it wants."""

import dataclasses
import hashlib
import json
import re
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import FrozenInstanceError, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import memh.qa
from memh.agent.answer import SUBMIT_ANSWER
from memh.agent.loop import AgentLoop
from memh.agent.prompts import INTERNALIZE_TASK, build_system_prompt, source_message
from memh.benchmarks.base import LoadedEpisode
from memh.config import Arm, ExternalArm, FolderArm, Limits, NoneArm
from memh.memory.base import RunContext
from memh.memory.folder import FolderMemory
from memh.models.base import ModelError
from memh.models.fake import FakeCall, FakeModel, say, use
from memh.qa import Delivery, QADeps, QAJob, attempt_seed, delivery_for, run_qa_instance
from memh.schema import (
    Message,
    Probe,
    QAEpisode,
    QuiesceStatus,
    Scope,
    Source,
    StepContext,
    ToolResult,
    ToolSpec,
    estimate_tokens,
)
from memh.store import ResultStore
from memh.trace import TraceWriter

INSTANCE = "lme-q31_abs"
ARM = "folder-curated"

HARNESS = Delivery(harness_writes=True, agent_curates=False)
AGENT = Delivery(harness_writes=False, agent_curates=True)
BOTH = Delivery(harness_writes=True, agent_curates=True)
NEITHER = Delivery(harness_writes=False, agent_curates=False)

# Not in sorted order: only the list order of the sources counts.
IDS = ["src-7", "src-2", "src-9", "src-1", "src-4"]
# probe id -> asked_after_source. The groups end at positions 0 (src-7), 1 (src-2) and 4 (src-4),
# so the groups hold 1, 1 and 3 sources.
PROBES: dict[str, str | None] = {"probe-a": None, "probe-b": "src-2", "probe-c": "src-7"}
VISIBLE = {"probe-a": set(IDS), "probe-b": {"src-7", "src-2"}, "probe-c": {"src-7"}}


def question(probe_id: str) -> str:
    return f"What does {probe_id[-1]} stand for?"


def make_sources() -> list[Source]:
    start = datetime(2023, 5, 8, 13, 56, tzinfo=UTC)
    return [
        Source(
            source_id=source_id,
            instance_id=INSTANCE,
            timestamp=start + timedelta(days=index),
            platform="chat",
            channel="SECRET-channel",
            participants=["Ann", "Bob"],
            content=f"Text of {source_id}.",
            meta={"hint": "SECRET-meta"},
        )
        for index, source_id in enumerate(IDS)
    ]


def make_loaded(probes: dict[str, str | None] = PROBES) -> LoadedEpisode:
    sources = make_sources()
    built = [
        Probe(
            probe_id=probe_id,
            instance_id=INSTANCE,
            question=question(probe_id),
            asked_after_source=after,
            gold_answers=["GOLD"],
            answer_kind="short",
            category="single",
            trust_tags=[],
        )
        for probe_id, after in probes.items()
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=INSTANCE, sources=sources, probes=built),
        source_map={source_id: f"data-{source_id}" for source_id in IDS},
    )


def arriving(source_id: str) -> Message:
    """The user message that delivers one of the sources."""
    source = make_sources()[IDS.index(source_id)]
    return Message(role="user", content=source_message(source))


def delivered_source(messages: Sequence[Message]) -> str | None:
    """The source that arrived last in this conversation, or None when answering."""
    for message in reversed(messages):
        if message.role == "user" and message.content.startswith("New material arrived"):
            found = re.search(r"source_id: (src-\d+)", message.content)
            assert found is not None
            return found[1]
    return None


def submit(answer: str = "done") -> Message:
    args = {"status": "answered", "answer": answer, "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


class Notebook:
    """A small memory with one tool and no `write_sources`."""

    name = "notebook"
    version = "1"

    def __init__(
        self, log: list[tuple[str, Any]], faults: dict[str, tuple[int, BaseException]]
    ) -> None:
        self.log = log
        self.faults = faults
        self.counts: dict[str, int] = {}
        self.notes: list[str] = []

    def _event(self, name: str, detail: Any = None) -> None:
        self.log.append((name, detail))
        self.counts[name] = self.counts.get(name, 0) + 1
        if name in self.faults:
            number, error = self.faults[name]
            if number == self.counts[name]:
                raise error

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        self._event("open", instance_id)

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="note", description="Keep a note.", parameters={"type": "object"})]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        self._event("call", args)
        self.notes.append(args["text"])
        return ToolResult(content=f"saved {len(self.notes)}")

    def prompt_section(self) -> str:
        return "Your memory is a notebook. Tools: note."

    def context_injection(self, step: StepContext) -> list[Message]:
        self._event("context_injection", step.phase)
        return []

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        self._event("quiesce", timeout_s)
        return QuiesceStatus(done=True, pending=0, waited_s=0.0)

    def pending(self) -> int:
        return 0

    def usage(self) -> list[Any]:
        return []

    def snapshot(self, path: Path) -> None:
        self._event("snapshot", list(self.notes))
        path.mkdir()
        (path / "notes.json").write_text(json.dumps(self.notes), encoding="utf-8")

    def restore(self, path: Path, pause_background: bool = False) -> None:
        self._event("restore")
        self.notes = json.loads((path / "notes.json").read_text(encoding="utf-8"))

    def close(self) -> None:
        self._event("close")


class WritableNotebook(Notebook):
    def write_sources(self, sources: Sequence[Source]) -> None:
        self._event("write", [source.source_id for source in sources])
        self.written = getattr(self, "written", []) + list(sources)


class SpyTraceWriter(TraceWriter):
    def __init__(self, traces_dir: Path) -> None:
        super().__init__(traces_dir)
        self.records: list[tuple[str, dict[str, Any]]] = []

    def write(self, stream: str, record: dict[str, Any]) -> None:
        self.records.append((stream, record))
        super().write(stream, record)


def note_then_ok(messages: list[Message]) -> Message:
    """Save one note about each source, then say so; answer at once."""
    source_id = delivered_source(messages)
    if source_id is None:
        return submit()
    if messages[-1].role == "user":
        return use(("note", {"text": f"saw {source_id}"}))
    return say(f"ok {source_id}")


def segment(source_id: str) -> list[Message]:
    """What `note_then_ok` adds to a conversation for one source."""
    number = IDS.index(source_id) + 1  # the notebook holds one note for each source so far
    return [
        arriving(source_id),
        use(("note", {"text": f"saw {source_id}"})),
        Message(role="tool", content=f"saved {number}", tool_call_id="call-1"),
        say(f"ok {source_id}"),
    ]


@dataclass
class Env:
    root: Path
    store: ResultStore
    traces: SpyTraceWriter
    log: list[tuple[str, Any]] = field(default_factory=list)
    memories: list[Any] = field(default_factory=list)

    def run(
        self,
        reply: Callable[[list[Message]], Message] = note_then_ok,
        *,
        delivery: Delivery = AGENT,
        context_reset: str = "session",
        limits: Limits | None = None,
        loaded: LoadedEpisode | None = None,
        faults: dict[str, tuple[int, BaseException]] | None = None,
        make_memory: Callable[[], Any] | None = None,
        repeats: int = 1,
        seed: int = 17,
    ) -> FakeModel:
        self.log.clear()
        self.memories.clear()

        def logged(messages: list[Message]) -> Message:
            source_id = delivered_source(messages)
            if source_id is not None:
                self.log.append(("chat", source_id))
            return reply(messages)

        def make() -> Any:
            if make_memory is not None:
                memory = make_memory()
            else:
                kind = WritableNotebook if delivery.harness_writes else Notebook
                memory = kind(self.log, faults or {})
            self.memories.append(memory)
            return memory

        client = FakeModel(logged)
        job = QAJob(
            run_id="run-3",
            benchmark="lme",
            arm=ARM,
            loaded=loaded or make_loaded(),
            repeats=repeats,
            seed=seed,
            limits=limits or Limits(),
            delivery=delivery,
            context_reset=context_reset,
        )
        deps = QADeps(
            store=self.store,
            client=client,
            traces=self.traces,
            snapshots_dir=self.root / "snapshots",
            make_memory=make,
        )
        run_qa_instance(job, deps)
        return client

    def attempts(self) -> list[dict[str, Any]]:
        return self.store.query("SELECT * FROM attempts ORDER BY probe_id")

    def events(self, *names: str) -> list[tuple[str, Any]]:
        return [event for event in self.log if event[0] in names]


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    with ResultStore(tmp_path / "store") as store:
        yield Env(root=tmp_path, store=store, traces=SpyTraceWriter(tmp_path / "traces"))


def internalize_calls(client: FakeModel) -> list[FakeCall]:
    return [call for call in client.calls if delivered_source(call.messages) is not None]


def answer_calls(client: FakeModel) -> list[FakeCall]:
    return [call for call in client.calls if delivered_source(call.messages) is None]


def internalize_system(section: str) -> Message:
    built = build_system_prompt(section, task_section=INTERNALIZE_TASK, answering=False)
    assert isinstance(built, str)
    return Message(role="system", content=built)


NOTEBOOK_SECTION = "Your memory is a notebook. Tools: note."


# Who delivers


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        (FolderArm(type="folder", variant="raw"), HARNESS),
        (FolderArm(type="folder", variant="curated"), AGENT),
        (FolderArm(type="folder", variant="curated+raw"), BOTH),
        (FolderArm(type="folder", variant="raw", semantic_search=True), HARNESS),
        (FolderArm(type="folder", variant="curated", semantic_search=True), AGENT),
        (FolderArm(type="folder", variant="curated+raw", semantic_search=True), BOTH),
        (ExternalArm(type="external", name="brain", mcp="stdio:x", control="http://x"), AGENT),
        (NoneArm(type="none"), NEITHER),
    ],
)
def test_delivery_of_each_arm(arm: Arm, expected: Delivery) -> None:
    assert delivery_for(arm) == expected


def test_delivery_is_a_frozen_dataclass() -> None:
    delivery = Delivery(harness_writes=False, agent_curates=True)

    assert dataclasses.is_dataclass(delivery)
    with pytest.raises(FrozenInstanceError):
        delivery.agent_curates = False  # type: ignore[misc]


def test_a_job_is_written_by_the_harness_and_reset_per_source_by_default() -> None:
    job = QAJob(
        run_id="r",
        benchmark="lme",
        arm=ARM,
        loaded=make_loaded(),
        repeats=1,
        seed=0,
        limits=Limits(),
    )

    assert job.delivery == HARNESS
    assert job.context_reset == "session"


# What the agent gets


def test_each_source_is_one_user_message_in_a_new_conversation(env: Env) -> None:
    client = env.run(lambda messages: submit() if delivered_source(messages) is None else say("ok"))

    assert [list(call.messages) for call in internalize_calls(client)] == [
        [internalize_system(NOTEBOOK_SECTION), arriving(source_id)] for source_id in IDS
    ]


def test_only_the_memory_tools_are_offered_and_only_each_reply_is_limited(env: Env) -> None:
    client = env.run(limits=Limits(max_tokens_answer=999, max_tokens_reply=1500))

    calls = internalize_calls(client)
    assert len(calls) == 10  # five sources, two steps each
    for call in calls:
        assert [spec.name for spec in call.tools] == ["note"]
        assert call.max_tokens == 1500
    assert {call.max_tokens for call in answer_calls(client)} == {999}
    assert set(env.events("context_injection")) == {
        ("context_injection", "internalize"),
        ("context_injection", "answer"),
    }


@pytest.mark.parametrize("seed", [0, 17, 99])
@pytest.mark.parametrize("context_reset", ["session", "none"])
def test_the_seed_belongs_to_the_instance_and_source(
    env: Env, seed: int, context_reset: str
) -> None:
    client = env.run(seed=seed, context_reset=context_reset)

    assert [call.seed for call in internalize_calls(client)] == [
        attempt_seed(seed, f"{INSTANCE}/{source_id}", 0) for source_id in IDS for _ in range(2)
    ]


def test_the_agent_sees_nothing_else_of_the_sources_or_the_instance(env: Env) -> None:
    client = env.run(context_reset="none")

    assert len(internalize_calls(client)) == 10
    shown = repr([call.messages for call in client.calls])
    for secret in ("SECRET", INSTANCE, "data-src", "GOLD", "inst-"):
        assert secret not in shown


def test_the_agent_alone_works_with_a_memory_the_harness_cannot_write(env: Env) -> None:
    env.run()

    assert not hasattr(env.memories[0], "write_sources")
    assert [row["error"] for row in env.attempts()] == [None] * 3
    notes = [detail for _, detail in env.events("snapshot")]
    assert notes == [
        ["saw src-7"],
        ["saw src-7", "saw src-2"],
        [f"saw {source_id}" for source_id in IDS],
    ]


def test_sources_after_the_last_probe_are_not_delivered(env: Env) -> None:
    client = env.run(loaded=make_loaded({"probe-b": "src-2"}))

    assert [delivered_source(call.messages) for call in internalize_calls(client)] == [
        "src-7",
        "src-7",
        "src-2",
        "src-2",
    ]


# Order of writing, curating and snapshots


def test_with_both_each_source_is_written_before_the_agent_gets_it(env: Env) -> None:
    env.run(delivery=BOTH)

    delivery = env.events("write", "chat", "quiesce", "snapshot")
    seen = [(name, detail) if name in ("write", "chat") else name for name, detail in delivery]

    def one(source_id: str) -> list[Any]:
        return [("write", [source_id]), ("chat", source_id), ("chat", source_id)]

    assert seen == [
        *one("src-7"),
        "quiesce",
        "snapshot",
        *one("src-2"),
        "quiesce",
        "snapshot",
        *one("src-9"),
        *one("src-1"),
        *one("src-4"),
        "quiesce",
        "snapshot",
    ]
    memory = env.memories[0]
    hashed = f"inst-{hashlib.sha256(INSTANCE.encode()).hexdigest()[:12]}"
    assert {source.instance_id for source in memory.written} == {hashed}
    assert [source.content for source in memory.written] == [f"Text of {i}." for i in IDS]


def test_the_harness_alone_writes_each_group_at_once_and_asks_nothing(env: Env) -> None:
    client = env.run(delivery=HARNESS)

    assert internalize_calls(client) == []
    assert [detail for _, detail in env.events("write")] == [
        ["src-7"],
        ["src-2"],
        ["src-9", "src-1", "src-4"],
    ]
    rows = env.store.internalizations(INSTANCE, ARM)
    assert [(r.tokens_in, r.tokens_out, r.exhausted_sources) for r in rows] == [(0, 0, 0)] * 3


def test_with_neither_nothing_is_delivered(env: Env) -> None:
    client = env.run(delivery=NEITHER)

    assert env.events("write", "call", "chat") == []
    assert internalize_calls(client) == []
    assert [row["error"] for row in env.attempts()] == [None] * 3


@pytest.mark.parametrize("delivery", [HARNESS, BOTH])
def test_writing_to_a_memory_without_write_sources_is_a_setup_failure(
    env: Env, delivery: Delivery
) -> None:
    client = env.run(delivery=delivery, make_memory=lambda: Notebook(env.log, {}))

    assert client.calls == []
    errors = [row["error"] for row in env.attempts()]
    assert len(errors) == 3
    assert all(error.startswith("memory setup failed: ") for error in errors)


# Context reset


@pytest.mark.parametrize(
    ("context_reset", "conversations"),
    [
        ("session", [[0], [1], [2], [3], [4]]),
        ("n_sources:1", [[0], [1], [2], [3], [4]]),
        # Both cross the group boundaries after positions 0 and 1.
        ("n_sources:2", [[0, 1], [2, 3], [4]]),
        ("n_sources:3", [[0, 1, 2], [3, 4]]),
        ("n_sources:12", [[0, 1, 2, 3, 4]]),
        ("none", [[0, 1, 2, 3, 4]]),
    ],
)
@pytest.mark.parametrize("delivery", [AGENT, BOTH])
def test_context_reset(
    env: Env, context_reset: str, conversations: list[list[int]], delivery: Delivery
) -> None:
    client = env.run(context_reset=context_reset, delivery=delivery)

    expected: list[list[Message]] = []
    for positions in conversations:
        earlier = [internalize_system(NOTEBOOK_SECTION)]
        for position in positions:
            whole = segment(IDS[position])
            # The first call shows the source, the second also the reply and its result.
            expected.append(earlier + whole[:1])
            expected.append(earlier + whole[:3])
            earlier = earlier + whole
    assert [list(call.messages) for call in internalize_calls(client)] == expected


def test_after_running_out_of_steps_the_next_source_just_follows(env: Env) -> None:
    def always_note(messages: list[Message]) -> Message:
        source_id = delivered_source(messages)
        if source_id is None:
            return submit()
        return use(("note", {"text": source_id}))

    client = env.run(
        always_note,
        context_reset="none",
        limits=Limits(max_steps_internalize=1),
        loaded=make_loaded({"probe-b": "src-2"}),
    )

    first, second = internalize_calls(client)
    assert list(second.messages) == [
        *first.messages,
        use(("note", {"text": "src-7"})),
        Message(role="tool", content="saved 1", tool_call_id="call-1"),
        arriving("src-2"),
    ]


@pytest.mark.parametrize("context_reset", ["session", "none"])
def test_answering_starts_from_the_snapshot_in_a_fresh_conversation(
    env: Env, context_reset: str
) -> None:
    client = env.run(context_reset=context_reset, repeats=2)

    built = build_system_prompt(NOTEBOOK_SECTION)
    assert isinstance(built, str)
    system = Message(role="system", content=built)
    calls = answer_calls(client)
    assert len(calls) == 6
    for call in calls:
        assert len(call.messages) == 2
        assert call.messages[0] == system
        assert call.messages[1].content in {question(probe_id) for probe_id in PROBES}
        assert SUBMIT_ANSWER.name in [spec.name for spec in call.tools]


# Step budget


@pytest.mark.parametrize("max_steps", [1, 3, 8])
def test_a_source_out_of_steps_is_counted_and_delivery_goes_on(env: Env, max_steps: int) -> None:
    def never_done_with_some(messages: list[Message]) -> Message:
        source_id = delivered_source(messages)
        if source_id is None:
            return submit()
        if source_id in {"src-2", "src-1", "src-4"}:
            return use(("note", {"text": source_id}))
        return say("ok")

    client = env.run(never_done_with_some, limits=Limits(max_steps_internalize=max_steps))

    sources = [delivered_source(call.messages) for call in internalize_calls(client)]
    assert [sources.count(source_id) for source_id in IDS] == [
        1,
        max_steps,
        1,
        max_steps,
        max_steps,
    ]
    rows = env.store.internalizations(INSTANCE, ARM)
    # Group of src-7: none; of src-2: itself; of src-9, src-1, src-4: two.
    assert [row.exhausted_sources for row in rows] == [0, 1, 2]
    assert [row["error"] for row in env.attempts()] == [None] * 3


def test_a_reply_without_a_call_at_the_last_step_is_not_exhausted(env: Env) -> None:
    env.run(limits=Limits(max_steps_internalize=2))  # a note, then "ok"

    rows = env.store.internalizations(INSTANCE, ARM)
    assert [row.exhausted_sources for row in rows] == [0, 0, 0]


def test_the_default_budget_is_eight_steps(env: Env) -> None:
    def always_note(messages: list[Message]) -> Message:
        if delivered_source(messages) is None:
            return submit()
        return use(("note", {"text": "again"}))

    client = env.run(always_note, loaded=make_loaded({"probe-c": "src-7"}))

    assert len(internalize_calls(client)) == 8
    assert [r.exhausted_sources for r in env.store.internalizations(INSTANCE, ARM)] == [1]


# What is recorded


@pytest.mark.parametrize("context_reset", ["session", "none"])
def test_tokens_are_summed_by_group(env: Env, context_reset: str) -> None:
    def reply(messages: list[Message]) -> Message:
        if delivered_source(messages) is None:
            return submit()
        if messages[-1].role == "user":
            return use(("note", {"text": "n"}))
        return say("x" * 40)  # 10 tokens; the reply with the tool call has no text, so 0

    client = env.run(reply, context_reset=context_reset)

    def tokens_in(source_ids: set[str]) -> int:
        # The fake model counts ceil(len / 4) for every message it is sent.
        return sum(
            estimate_tokens(message.content)
            for call in internalize_calls(client)
            if delivered_source(call.messages) in source_ids
            for message in call.messages
        )

    rows = env.store.internalizations(INSTANCE, ARM)
    assert [row.tokens_in for row in rows] == [
        tokens_in({"src-7"}),
        tokens_in({"src-2"}),
        tokens_in({"src-9", "src-1", "src-4"}),
    ]
    # 1, 1 and 3 sources at 10 tokens each.
    assert [row.tokens_out for row in rows] == [10, 10, 30]
    # None of it belongs to an attempt.
    for row in env.attempts():
        [own] = [
            call
            for call in answer_calls(client)
            if call.messages[1].content == question(row["probe_id"])
        ]
        assert row["tokens_in"] == sum(estimate_tokens(m.content) for m in own.messages)
        assert row["tokens_out"] == 0
        assert row["turns"] == 1


@pytest.mark.parametrize(
    ("delivery", "walls"),
    [
        # Each source: two model calls of 5 s and a tool call of 1 s, and 2 s to write it.
        # Groups of 1, 1 and 3 sources.
        (AGENT, [11000, 11000, 33000]),
        (BOTH, [13000, 13000, 39000]),
    ],
)
def test_wall_time_covers_writing_and_the_agent_only(
    env: Env, monkeypatch: pytest.MonkeyPatch, delivery: Delivery, walls: list[float]
) -> None:
    now = [1000.0]

    def seconds() -> float:
        return now[0]

    def nanoseconds() -> int:
        return int(now[0] * 1e9)

    for name in ("perf_counter", "monotonic", "time"):
        for suffix, fake in (("", seconds), ("_ns", nanoseconds)):
            real = getattr(time, name + suffix)
            for attribute, value in list(vars(memh.qa).items()):
                if value is real:
                    monkeypatch.setattr(memh.qa, attribute, fake)
            monkeypatch.setattr(time, name + suffix, fake)
    # The loop's default clock was bound when it was defined.
    monkeypatch.setattr(AgentLoop.__init__, "__defaults__", (seconds,))

    class Slow(WritableNotebook):
        def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
            now[0] += 7
            super().open(ctx, instance_id, scope)

        def write_sources(self, sources: Sequence[Source]) -> None:
            now[0] += 2 * len(sources)
            super().write_sources(sources)

        def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
            now[0] += 1
            return super().call(tool, args)

        def quiesce(self, timeout_s: float) -> QuiesceStatus:
            now[0] += 0.5
            return super().quiesce(timeout_s)

        def snapshot(self, path: Path) -> None:
            now[0] += 100
            super().snapshot(path)

    def reply(messages: list[Message]) -> Message:
        now[0] += 5
        return note_then_ok(messages)

    env.run(reply, delivery=delivery, make_memory=lambda: Slow(env.log, {}))

    rows = env.store.internalizations(INSTANCE, ARM)
    assert [row.wall_ms for row in rows] == pytest.approx(walls)
    assert [row.quiesce_ms for row in rows] == pytest.approx([500, 500, 500])


def test_calls_are_traced_with_the_source_and_are_no_attempt_rows(env: Env) -> None:
    env.run()

    traced = [(s, r) for s, r in env.traces.records if r["phase"] == "internalize"]
    for stream, record in traced:
        assert stream == f"{INSTANCE}__{ARM}"
        assert (record["benchmark"], record["instance_id"], record["arm"]) == (
            "lme",
            INSTANCE,
            ARM,
        )
        assert "probe_id" not in record
        assert "repeat" not in record
    # Each source: two model calls and one tool call, in this order.
    assert [(record["source_id"], record["kind"]) for _, record in traced] == [
        (source_id, kind) for source_id in IDS for kind in ("model_call", "tool_call", "model_call")
    ]
    assert {r["phase"] for _, r in env.traces.records} == {"internalize", "answer"}
    # Only the three attempts have rows: one model call and submit_answer each.
    model_rows = env.store.query("SELECT * FROM model_calls")
    tool_rows = env.store.query("SELECT * FROM tool_calls")
    assert [row["phase"] for row in model_rows] == ["answer"] * 3
    assert [row["tool"] for row in tool_rows] == [SUBMIT_ANSWER.name] * 3


# Failures and resuming


def failing_at(source_id: str, error: BaseException) -> Callable[[list[Message]], Message]:
    def reply(messages: list[Message]) -> Message:
        if delivered_source(messages) == source_id:
            raise error
        return note_then_ok(messages)

    return reply


@pytest.mark.parametrize("source_id", ["src-7", "src-9"])
def test_a_model_error_during_delivery_is_a_setup_failure(env: Env, source_id: str) -> None:
    client = env.run(failing_at(source_id, ModelError("down")), repeats=2)

    attempts = env.attempts()
    assert len(attempts) == 6
    assert {row["error"] for row in attempts} == {"memory setup failed: ModelError: down"}
    assert answer_calls(client) == []
    assert env.log[-1][0] == "close"


@pytest.mark.parametrize(
    ("method", "number", "delivery"),
    [
        ("call", 1, AGENT),
        ("call", 4, BOTH),
        ("context_injection", 3, AGENT),
        ("write", 3, BOTH),
        ("quiesce", 2, AGENT),
        ("snapshot", 3, BOTH),
    ],
)
def test_a_memory_error_during_delivery_is_a_setup_failure(
    env: Env, method: str, number: int, delivery: Delivery
) -> None:
    client = env.run(delivery=delivery, faults={method: (number, RuntimeError("no room"))})

    attempts = env.attempts()
    assert len(attempts) == 3
    assert {row["error"] for row in attempts} == {"memory setup failed: RuntimeError: no room"}
    assert answer_calls(client) == []
    assert env.log[-1][0] == "close"


def test_an_interrupt_during_delivery_passes_through(env: Env) -> None:
    with pytest.raises(KeyboardInterrupt):
        env.run(failing_at("src-2", KeyboardInterrupt()))

    assert env.log[-1][0] == "close"
    assert env.attempts() == []


def test_a_resume_with_all_snapshots_delivers_nothing_again(env: Env) -> None:
    def fails_on_b(messages: list[Message]) -> Message:
        if delivered_source(messages) is None and messages[1].content == question("probe-b"):
            raise ModelError("down")
        return note_then_ok(messages)

    env.run(fails_on_b, delivery=BOTH)

    client = env.run(delivery=BOTH)

    assert env.events("write", "call", "quiesce", "snapshot") == []
    assert internalize_calls(client) == []
    assert len(client.calls) == 1
    assert [row["error"] for row in env.attempts()] == [None] * 3


# The real folder


def curate(messages: list[Message]) -> Message:
    """List the folder and note the source; answer with a listing of the folder."""
    source_id = delivered_source(messages)
    if source_id is None:
        if messages[-1].role == "user":
            return use(("glob", {"pattern": "**/*"}))
        return submit(messages[-1].content)
    if messages[-1].role == "user":
        return use(
            ("glob", {"pattern": "**/*"}),
            ("write_file", {"path": f"notes/{source_id}.md", "content": "noted"}),
        )
    return say("saved")


def raw_files(listing: str) -> set[str]:
    return set(re.findall(r"__(src-\d+)\.md", listing))


def note_files(listing: str) -> set[str]:
    return set(re.findall(r"notes/(src-\d+)\.md", listing))


@pytest.mark.parametrize(
    ("variant", "delivery"), [("curated", AGENT), ("curated+raw", BOTH)], ids=["curated", "both"]
)
def test_a_real_folder_is_filled_by_the_agent(env: Env, variant: Any, delivery: Delivery) -> None:
    client = env.run(
        curate,
        delivery=delivery,
        make_memory=lambda: FolderMemory(variant, env.root / "work"),
    )

    raw = variant == "curated+raw"
    # What the agent listed when each source arrived, before writing its note.
    listings = [
        next(m.content for m in call.messages if m.role == "tool")
        for call in internalize_calls(client)
        if call.messages[-1].role == "tool"
    ]
    assert len(listings) == 5
    for position, listing in enumerate(listings):
        assert raw_files(listing) == (set(IDS[: position + 1]) if raw else set())
        assert note_files(listing) == set(IDS[:position])
    attempts = env.attempts()
    assert len(attempts) == 3
    for row in attempts:
        visible = VISIBLE[row["probe_id"]]
        assert row["error"] is None
        assert note_files(row["answer_text"]) == visible
        assert raw_files(row["answer_text"]) == (visible if raw else set())
    section = FolderMemory(variant, env.root / "unused").prompt_section()
    assert internalize_calls(client)[0].messages[0] == internalize_system(section)


def test_delivery_of_the_todo_ledger_arm() -> None:
    from memh.config import LedgerArm

    assert delivery_for(LedgerArm(type="todo-ledger")) == AGENT
