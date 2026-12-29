"""Tests for memh.qa: one instance on one arm, every attempt from the same snapshot."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import FrozenInstanceError, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import memh.qa
from memh.agent.answer import SUBMIT_ANSWER
from memh.agent.prompts import build_system_prompt
from memh.benchmarks.base import LoadedEpisode
from memh.config import Limits
from memh.memory.base import RunContext
from memh.memory.folder import FolderMemory
from memh.models.base import ModelError
from memh.models.fake import FakeModel, use
from memh.qa import Delivery, QADeps, QAJob, attempt_seed, run_qa_instance
from memh.schema import (
    Message,
    Probe,
    QAEpisode,
    QuiesceStatus,
    Scope,
    Source,
    StepContext,
    ToolResult,
    estimate_tokens,
)
from memh.store import ResultStore
from memh.trace import TraceWriter

ARM = "folder-raw"
INSTANCE = "lme-q77_abs"

# The ids are deliberately not in sorted order: only the list order of the sources counts.
SOURCE_IDS = ["src-7", "src-2", "src-9", "src-1", "src-4"]

# probe id -> (question, asked_after_source). Positions of the groups in SOURCE_IDS:
# src-7 is 0, src-2 is 1, src-4 is 4 (the last one, so the same group as None).
PROBES: dict[str, tuple[str, str | None]] = {
    "probe-a": ("Which colour is the door?", None),
    "probe-b": ("Who owns the boat?", "src-2"),
    "probe-c": ("When is the meeting?", "src-7"),
    "probe-d": ("Where is the key kept?", "src-4"),
    "probe-e": ("How many chairs are there?", "src-2"),
}
POSITION_OF = {"probe-a": 4, "probe-b": 1, "probe-c": 0, "probe-d": 4, "probe-e": 1}
VISIBLE_AT = {
    0: {"src-7"},
    1: {"src-7", "src-2"},
    4: {"src-7", "src-2", "src-9", "src-1", "src-4"},
}
BATCHES = [["src-7"], ["src-2"], ["src-9", "src-1", "src-4"]]


# Builders


def memory_id(instance: str) -> str:
    """What the memory system is told instead of the instance ID."""
    return f"inst-{hashlib.sha256(instance.encode()).hexdigest()[:12]}"


def make_loaded(
    probes: dict[str, tuple[str, str | None]] = PROBES,
    instance: str = INSTANCE,
    source_ids: Sequence[str] = SOURCE_IDS,
) -> LoadedEpisode:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sources = [
        Source(
            source_id=source_id,
            instance_id=instance,
            timestamp=start + timedelta(days=index),
            platform="chat",
            participants=["ann", "bo"],
            content=f"Text of {source_id}.",
        )
        for index, source_id in enumerate(source_ids)
    ]
    built = [
        Probe(
            probe_id=probe_id,
            instance_id=instance,
            question=question,
            asked_after_source=after,
            gold_answers=["GOLD-zebra"],
            answer_kind="short",
            category="single",
            trust_tags=[],
        )
        for probe_id, (question, after) in probes.items()
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=instance, sources=sources, probes=built),
        source_map={source_id: f"dataset-{source_id}" for source_id in source_ids},
    )


def submit(answer: str = "done", **changes: Any) -> Message:
    args: dict[str, Any] = {
        "status": "answered",
        "answer": answer,
        "citations": [],
        "confidence": 0.5,
    }
    return use((SUBMIT_ANSWER.name, args | changes))


def submit_at_once(messages: list[Message]) -> Message:
    return submit()


def look_then_write(messages: list[Message]) -> Message:
    """List the memory and dirty it, then answer with what the listing showed."""
    if messages[-1].role == "user":
        return use(
            ("glob", {"pattern": "**/*"}),
            ("write_file", {"path": "scribble.md", "content": "left by an attempt"}),
        )
    listing = next(message.content for message in messages if message.role == "tool")
    return submit(listing)


def question_of(messages: Sequence[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def failing_on(question: str, error: BaseException) -> Callable[[list[Message]], Message]:
    def reply(messages: list[Message]) -> Message:
        if question_of(messages) == question:
            raise error
        return submit()

    return reply


class SpyTraceWriter(TraceWriter):
    def __init__(self, traces_dir: Path) -> None:
        super().__init__(traces_dir)
        self.records: list[tuple[str, dict[str, Any]]] = []

    def write(self, stream: str, record: dict[str, Any]) -> None:
        self.records.append((stream, record))
        super().write(stream, record)


class RecordingMemory(FolderMemory):
    """The real raw folder, noting what reaches it and failing on request.

    ``faults`` maps a method name to ``(call number or None for every call, exception)``.
    """

    def __init__(
        self,
        work_dir: Path,
        log: list[tuple[str, Any]],
        faults: dict[str, tuple[int | None, BaseException]],
    ) -> None:
        super().__init__("raw", work_dir)
        self.log = log
        self.faults = faults
        self.counts: dict[str, int] = {}

    def _event(self, name: str, detail: Any = None) -> None:
        self.log.append((name, detail))
        self.counts[name] = self.counts.get(name, 0) + 1
        if name in self.faults:
            number, error = self.faults[name]
            if number is None or number == self.counts[name]:
                raise error

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        self._event("open", (ctx, instance_id, scope))
        super().open(ctx, instance_id, scope)

    def write_sources(self, sources: Sequence[Source]) -> None:
        self._event("write_sources", list(sources))
        super().write_sources(sources)

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        self._event("quiesce", timeout_s)
        return super().quiesce(timeout_s)

    def snapshot(self, path: Path) -> None:
        self._event("snapshot", path)
        super().snapshot(path)

    def restore(self, path: Path, pause_background: bool = False) -> None:
        self._event("restore", path)
        super().restore(path, pause_background)

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        self._event("call", (tool, args))
        return super().call(tool, args)

    def context_injection(self, step: StepContext) -> list[Message]:
        self._event("context_injection", step.model_dump_json())
        return super().context_injection(step)

    def close(self) -> None:
        self._event("close")
        super().close()


@dataclass
class Env:
    """One run directory: the store, traces and snapshots that several jobs share."""

    root: Path
    store: ResultStore
    traces: SpyTraceWriter
    log: list[tuple[str, Any]] = field(default_factory=list)
    memories: list[Any] = field(default_factory=list)

    @property
    def snapshots(self) -> Path:
        return self.root / "snapshots"

    def snapshot_dir(self, position: int, instance: str = INSTANCE, arm: str = ARM) -> Path:
        return self.snapshots / memory_id(instance) / arm / str(position)

    def run(
        self,
        reply: Callable[[list[Message]], Message] = submit_at_once,
        *,
        loaded: LoadedEpisode | None = None,
        arm: str = ARM,
        repeats: int = 2,
        seed: int = 11,
        limits: Limits | None = None,
        keep_snapshots: bool = False,
        faults: dict[str, tuple[int | None, BaseException]] | None = None,
        make_memory: Callable[[], Any] | None = None,
        job_changes: dict[str, Any] | None = None,
    ) -> FakeModel:
        """Run one job with a fresh log and a fresh model, and return the model."""
        self.log.clear()
        self.memories.clear()
        client = FakeModel(reply)

        def make() -> Any:
            if make_memory is not None:
                memory = make_memory()
            else:
                memory = RecordingMemory(self.root / "work", self.log, faults or {})
            self.memories.append(memory)
            return memory

        job = QAJob(
            run_id="run-9",
            benchmark="lme",
            arm=arm,
            loaded=loaded or make_loaded(),
            repeats=repeats,
            seed=seed,
            limits=limits or Limits(),
            keep_snapshots=keep_snapshots,
            **(job_changes or {}),
        )
        deps = QADeps(
            store=self.store,
            client=client,
            traces=self.traces,
            snapshots_dir=self.snapshots,
            make_memory=make,
        )
        run_qa_instance(job, deps)
        return client

    def rows(self, table: str = "attempts") -> list[dict[str, Any]]:
        return self.store.query(f"SELECT * FROM {table}")

    def attempts(self, arm: str = ARM) -> dict[tuple[str, int], dict[str, Any]]:
        found = self.store.query("SELECT * FROM attempts WHERE arm = ?", [arm])
        by_unit = {(row["probe_id"], row["repeat"]): row for row in found}
        assert len(by_unit) == len(found)
        return by_unit

    def events(self, *names: str) -> list[tuple[str, Any]]:
        return [event for event in self.log if event[0] in names]

    def names(self) -> list[str]:
        return [name for name, _ in self.log]

    def batches(self) -> list[list[str]]:
        return [
            [source.source_id for source in detail] for _, detail in self.events("write_sources")
        ]

    def everything_stored(self) -> str:
        tables = ["attempts", "model_calls", "tool_calls", "internalizations"]
        text = repr([self.rows(table) for table in tables])
        for path in sorted((self.root / "traces").rglob("*")):
            if path.is_file():
                text += path.read_text(encoding="utf-8")
        return text


@pytest.fixture
def env(tmp_path: Path) -> Any:
    with ResultStore(tmp_path / "store") as store:
        yield Env(root=tmp_path, store=store, traces=SpyTraceWriter(tmp_path / "traces"))


def units(repeats: int = 2, probes: Sequence[str] = tuple(PROBES)) -> set[tuple[str, int]]:
    return {(probe_id, repeat) for probe_id in probes for repeat in range(repeats)}


def seen_sources(listing: str) -> set[str]:
    return set(re.findall(r"__(src-\d+)\.md", listing))


# The job


def test_job_is_frozen_and_does_not_keep_snapshots_by_default() -> None:
    job = QAJob(
        run_id="run-9",
        benchmark="lme",
        arm=ARM,
        loaded=make_loaded(),
        repeats=1,
        seed=0,
        limits=Limits(),
    )

    assert job.keep_snapshots is False
    with pytest.raises(FrozenInstanceError):
        job.repeats = 2  # type: ignore[misc]


# Seeds


def test_attempt_seed_is_stable_in_range_and_differs_between_repeats() -> None:
    for seed in (0, 1, 42, -5, 2**40):
        for probe_id in ("probe-a", "lme-q77_abs-q0", "ünï"):
            values = [attempt_seed(seed, probe_id, repeat) for repeat in range(20)]
            assert values == [attempt_seed(seed, probe_id, repeat) for repeat in range(20)]
            assert len(set(values)) == 20
            assert all(isinstance(value, int) and 0 <= value <= 2**31 - 1 for value in values)


def test_attempt_seed_uses_the_run_seed_and_the_probe() -> None:
    assert len({attempt_seed(seed, "probe-a", 0) for seed in range(20)}) > 1
    assert len({attempt_seed(3, f"probe-{n}", 0) for n in range(20)}) > 1


def test_attempt_seed_is_the_same_in_every_process() -> None:
    script = "from memh.qa import attempt_seed; print(attempt_seed(42, 'probe-a', 1))"
    package_parent = str(Path(memh.qa.__file__).resolve().parents[1])
    for hash_seed in ("1", "2"):
        environment = os.environ | {"PYTHONHASHSEED": hash_seed, "PYTHONPATH": package_parent}
        output = subprocess.run(
            [sys.executable, "-c", script],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert int(output) == attempt_seed(42, "probe-a", 1)


# The episode


def test_every_probe_and_repeat_is_stored_once(env: Env) -> None:
    env.run(repeats=3, seed=5)

    attempts = env.attempts()
    assert set(attempts) == units(3)  # 5 probes x 3 repeats = 15
    for (probe_id, repeat), row in attempts.items():
        assert row["instance_id"] == INSTANCE
        assert row["benchmark"] == "lme"
        assert row["tta_offset"] == -1
        assert row["seed"] == attempt_seed(5, probe_id, repeat)
        assert (row["status"], row["answer_text"], row["error"]) == ("answered", "done", None)
        assert row["budget_exhausted"] is False
        assert row["carried"] is False


def test_instance_probes_and_source_map_are_recorded(env: Env) -> None:
    env.run(repeats=1)

    assert {row["probe_id"] for row in env.rows("probes")} == set(PROBES)
    assert {(row["source_id"], row["dataset_id"]) for row in env.rows("source_map")} == {
        (source_id, f"dataset-{source_id}") for source_id in SOURCE_IDS
    }


def test_each_attempt_sees_exactly_the_sources_of_its_group(env: Env) -> None:
    env.run(look_then_write, repeats=3)

    attempts = env.attempts()
    assert set(attempts) == units(3)
    for (probe_id, _), row in attempts.items():
        listing = row["answer_text"]
        assert seen_sources(listing) == VISIBLE_AT[POSITION_OF[probe_id]]
        # What an earlier attempt wrote is gone.
        assert "scribble" not in listing


def test_sources_are_written_once_per_group_in_list_order(env: Env) -> None:
    env.run()

    assert env.batches() == BATCHES
    delivery = [
        name for name in env.names() if name in {"open", "write_sources", "quiesce", "snapshot"}
    ]
    assert delivery == ["open"] + ["write_sources", "quiesce", "snapshot"] * 3
    assert len(env.memories) == 1
    assert env.names()[-1] == "close"
    assert env.names().count("close") == 1


def test_written_sources_keep_their_content(env: Env) -> None:
    env.run()

    written = [source for _, batch in env.events("write_sources") for source in batch]
    expected = make_loaded().episode.sources
    assert [source.model_dump(exclude={"instance_id"}) for source in written] == [
        source.model_dump(exclude={"instance_id"}) for source in expected
    ]
    assert {source.instance_id for source in written} == {memory_id(INSTANCE)}


@pytest.mark.parametrize(
    ("after", "batches"),
    [
        (["src-7"], [["src-7"]]),
        (["src-2"], [["src-7", "src-2"]]),
        (["src-9", "src-7"], [["src-7"], ["src-2", "src-9"]]),
    ],
)
def test_sources_after_the_last_group_are_not_delivered(
    env: Env, after: list[str], batches: list[list[str]]
) -> None:
    probes = {f"probe-{n}": (f"Question {n}?", source) for n, source in enumerate(after)}

    env.run(loaded=make_loaded(probes))

    assert env.batches() == batches


@pytest.mark.parametrize("unknown", ["src-99", ""])
def test_unknown_asked_after_source_is_refused_before_anything_is_stored(
    env: Env, unknown: str
) -> None:
    loaded = make_loaded({"probe-a": ("One?", "src-2"), "probe-b": ("Two?", unknown)})

    with pytest.raises(ValueError):
        env.run(loaded=loaded)

    assert env.memories == []
    for table in ("instances", "probes", "source_map", "attempts", "internalizations"):
        assert env.rows(table) == []


def test_attempts_run_by_group_then_probe_then_repeat(env: Env) -> None:
    # Probe ids and questions are in no sorted order.
    loaded = make_loaded(
        {
            "probe-z": ("Z?", None),
            "probe-y": ("Y?", "src-2"),
            "probe-c": ("C?", "src-7"),
            "probe-a": ("A?", "src-4"),
            "probe-b": ("B?", "src-2"),
        }
    )

    client = env.run(loaded=loaded, repeats=3, seed=4)

    order = [
        ("C?", "probe-c"),  # position 0
        ("Y?", "probe-y"),  # position 1, episode order
        ("B?", "probe-b"),
        ("Z?", "probe-z"),  # position 4: None and src-4 together, episode order
        ("A?", "probe-a"),
    ]
    assert [(question_of(call.messages), call.seed) for call in client.calls] == [
        (question, attempt_seed(4, probe_id, repeat))
        for question, probe_id in order
        for repeat in range(3)
    ]


def test_later_sources_are_not_in_the_snapshot_of_an_early_probe(env: Env) -> None:
    loaded = make_loaded({"probe-c": ("When is the meeting?", "src-2")})

    env.run(look_then_write, loaded=loaded, keep_snapshots=True)

    names = sorted(path.name for path in env.snapshot_dir(1).rglob("*.md"))
    assert seen_sources(" ".join(names)) == {"src-7", "src-2"}
    assert env.batches() == [["src-7", "src-2"]]
    assert [row.position for row in env.store.internalizations(INSTANCE, ARM)] == [1]
    for row in env.attempts().values():
        assert seen_sources(row["answer_text"]) == {"src-7", "src-2"}


@pytest.mark.parametrize("after", [None, "src-4"])
def test_probes_of_one_position_share_one_delivery(env: Env, after: str | None) -> None:
    loaded = make_loaded({"probe-a": ("One?", after), "probe-b": ("Two?", after)})

    env.run(loaded=loaded)

    assert env.batches() == [SOURCE_IDS]
    assert len(env.events("snapshot")) == 1
    assert [row.position for row in env.store.internalizations(INSTANCE, ARM)] == [4]


def test_every_attempt_restores_the_snapshot_of_its_group(env: Env) -> None:
    def reply(messages: list[Message]) -> Message:
        probe_id = next(k for k, (q, _) in PROBES.items() if q == question_of(messages))
        env.log.append(("chat", probe_id))
        return submit()

    env.run(reply, repeats=2)

    steps = env.events("restore", "chat")
    assert [name for name, _ in steps] == ["restore", "chat"] * 10
    for (_, path), (_, probe_id) in zip(steps[0::2], steps[1::2], strict=True):
        assert path == env.snapshot_dir(POSITION_OF[probe_id])


def test_all_groups_are_recorded_before_the_first_attempt(env: Env) -> None:
    recorded: list[list[int]] = []

    def reply(messages: list[Message]) -> Message:
        rows = env.store.internalizations(INSTANCE, ARM)
        recorded.append([row.position for row in rows])
        return submit()

    env.run(reply)

    assert recorded == [[0, 1, 4]] * 10
    last_snapshot = max(i for i, name in enumerate(env.names()) if name == "snapshot")
    assert last_snapshot < env.names().index("restore")


def test_internalization_rows_say_what_was_done(env: Env) -> None:
    class Busy(RecordingMemory):
        def quiesce(self, timeout_s: float) -> QuiesceStatus:
            super().quiesce(timeout_s)
            # 3, 2, 1 left over after the three groups.
            return QuiesceStatus(done=False, pending=4 - self.counts["quiesce"], waited_s=1.0)

    env.run(
        limits=Limits(quiesce_timeout_s=123.0),
        keep_snapshots=True,
        make_memory=lambda: Busy(env.root / "work", env.log, {}),
    )

    assert [timeout for _, timeout in env.events("quiesce")] == [123.0] * 3
    rows = env.store.internalizations(INSTANCE, ARM)
    assert [(row.position, row.pending) for row in rows] == [(0, 3), (1, 2), (4, 1)]
    for row in rows:
        assert (row.benchmark, row.instance_id, row.arm) == ("lme", INSTANCE, ARM)
        assert (row.tokens_in, row.tokens_out) == (0, 0)
        assert row.wall_ms >= 0
        assert row.quiesce_ms >= 0
        assert Path(row.snapshot_path) == env.snapshot_dir(row.position)
        assert env.snapshot_dir(row.position).is_dir()


def test_delivery_and_quiesce_are_timed_separately(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fake clock that only the memory moves."""
    now = [1000.0]

    def seconds() -> float:
        return now[0]

    def nanoseconds() -> int:
        return int(now[0] * 1e9)

    for name in ("perf_counter", "monotonic", "time"):
        for suffix, fake in (("", seconds), ("_ns", nanoseconds)):
            real = getattr(time, name + suffix)
            # Also covers `from time import ...` in the module under test.
            for attribute, value in list(vars(memh.qa).items()):
                if value is real:
                    monkeypatch.setattr(memh.qa, attribute, fake)
            monkeypatch.setattr(time, name + suffix, fake)

    class Slow(RecordingMemory):
        def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
            now[0] += 7
            super().open(ctx, instance_id, scope)

        def write_sources(self, sources: Sequence[Source]) -> None:
            super().write_sources(sources)
            now[0] += 2 * len(sources)

        def quiesce(self, timeout_s: float) -> QuiesceStatus:
            now[0] += 0.5
            return super().quiesce(timeout_s)

        def snapshot(self, path: Path) -> None:
            now[0] += 100
            super().snapshot(path)

        def restore(self, path: Path, pause_background: bool = False) -> None:
            now[0] += 1000
            super().restore(path, pause_background)

    env.run(make_memory=lambda: Slow(env.root / "work", env.log, {}))

    rows = env.store.internalizations(INSTANCE, ARM)
    # Batches of 1, 1 and 3 sources at 2 s a source; quiesce takes 0.5 s.
    assert [row.wall_ms for row in rows] == pytest.approx([2000, 2000, 6000])
    assert [row.quiesce_ms for row in rows] == pytest.approx([500, 500, 500])
    # A restore takes 1,000 s; none of it belongs to an attempt.
    for row in env.attempts().values():
        assert row["wall_ms"] < 100_000
        assert row["memory_tool_ms"] == 0


def test_snapshot_paths_are_made_safe_and_leftovers_removed(env: Env) -> None:
    instance = "lme: q/1_abs"
    arm = "folder-raw+semantic.v2"
    base = env.snapshots / memory_id(instance) / "folder-raw_semantic.v2"
    for position in (0, 1, 4):
        (base / str(position)).mkdir(parents=True)
        (base / str(position) / "leftover.md").write_text("from an interrupted run")

    env.run(look_then_write, loaded=make_loaded(instance=instance), arm=arm, keep_snapshots=True)

    rows = env.store.internalizations(instance, arm)
    assert [Path(row.snapshot_path) for row in rows] == [base / "0", base / "1", base / "4"]
    assert not list(env.snapshots.rglob("leftover.md"))
    for row in env.attempts(arm).values():
        assert row["error"] is None
        assert "leftover" not in row["answer_text"]


def test_conversation_is_fresh_and_uses_the_limits(env: Env) -> None:
    client = env.run(repeats=2, seed=8, limits=Limits(max_tokens_answer=999))

    folder = FolderMemory("raw", env.root / "unused")
    system = build_system_prompt(folder.prompt_section())
    assert isinstance(system, str)
    names = [spec.name for spec in folder.tools()] + [SUBMIT_ANSWER.name]
    assert len(client.calls) == 10
    expected = sorted(
        (question, attempt_seed(8, probe_id, repeat))
        for probe_id, (question, _) in PROBES.items()
        for repeat in range(2)
    )
    assert sorted((question_of(c.messages), c.seed) for c in client.calls) == expected
    for call in client.calls:
        assert list(call.messages) == [
            Message(role="system", content=system),
            Message(role="user", content=question_of(call.messages)),
        ]
        assert sorted(spec.name for spec in call.tools) == sorted(names)
        assert call.max_tokens == 999
    assert {row["phase"] for row in env.rows("model_calls")} == {"answer"}


def test_loop_counts_are_copied_to_the_attempt_with_its_calls(env: Env) -> None:
    class Talkative(RecordingMemory):
        def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
            return ToolResult(content="r" * 9, duration_ms=7.5, source_ids=["src-9", "src-2"])

        def context_injection(self, step: StepContext) -> list[Message]:
            return [Message(role="user", content="i" * 8)]

    def reply(messages: list[Message]) -> Message:
        if not any(message.role == "tool" for message in messages):
            return use(("list_dir", {})).model_copy(update={"content": "x" * 10})
        return submit("teal", citations=["src-2"], confidence=0.25)

    client = env.run(
        reply,
        repeats=1,
        loaded=make_loaded({"probe-a": ("One?", None)}),
        make_memory=lambda: Talkative(env.root / "work", env.log, {}),
    )

    row = env.attempts()["probe-a", 0]
    assert row["turns"] == 2
    assert row["tokens_in"] == sum(
        estimate_tokens(message.content) for call in client.calls for message in call.messages
    )
    assert row["tokens_out"] == 3  # ceil(10 / 4), then an empty reply
    # Two injections of ceil(8 / 4) = 2 and one result of ceil(9 / 4) = 3.
    assert row["memory_injected_tokens"] == 7
    assert row["memory_tool_ms"] == 7.5
    assert row["wall_ms"] >= 0
    assert json.loads(row["retrieved_source_ids"]) == ["src-9", "src-2"]
    answer = json.loads(row["answer_json"])
    assert (answer["answer"], answer["citations"], answer["confidence"]) == (
        "teal",
        ["src-2"],
        0.25,
    )
    assert sorted(call["step"] for call in env.rows("model_calls")) == [1, 2]
    assert sorted(call["tool"] for call in env.rows("tool_calls")) == [
        "list_dir",
        "submit_answer",
    ]


def test_invalid_submission_goes_back_to_the_model(env: Env) -> None:
    def reply(messages: list[Message]) -> Message:
        if messages[-1].role == "tool":
            return submit("second try")
        return submit("", status="answered")  # an empty answer is rejected

    env.run(reply, repeats=1)

    for row in env.attempts().values():
        assert (row["answer_text"], row["turns"], row["error"]) == ("second try", 2, None)


@pytest.mark.parametrize("max_steps", [1, 3])
def test_running_out_of_steps_abstains(env: Env, max_steps: int) -> None:
    env.run(
        lambda messages: use(("list_dir", {})),
        repeats=1,
        limits=Limits(max_steps_answer=max_steps),
    )

    attempts = env.attempts()
    assert set(attempts) == units(1)
    for row in attempts.values():
        assert (row["status"], row["answer_text"]) == ("abstained", "")
        assert row["budget_exhausted"] is True
        assert row["turns"] == max_steps
        assert row["error"] is None


def test_each_attempt_has_its_own_recorder_and_rows(env: Env) -> None:
    env.run(look_then_write)

    for stream, record in env.traces.records:
        assert stream == f"{INSTANCE}__{ARM}"
        assert (record["benchmark"], record["instance_id"], record["arm"]) == (
            "lme",
            INSTANCE,
            ARM,
        )
    traced = [
        (record["probe_id"], record["repeat"], record["kind"]) for _, record in env.traces.records
    ]
    for probe_id, repeat in units():
        # Two replies; three tool calls (glob, write_file, submit_answer).
        assert traced.count((probe_id, repeat, "model_call")) == 2
        assert traced.count((probe_id, repeat, "tool_call")) == 3
        for table, count in (("model_calls", 2), ("tool_calls", 3)):
            found = env.store.query(
                f'SELECT * FROM {table} WHERE probe_id = ? AND "repeat" = ? AND arm = ?',
                [probe_id, repeat, ARM],
            )
            assert len(found) == count


def test_memory_learns_no_instance_probe_dataset_ids_or_gold(env: Env) -> None:
    env.run(look_then_write)

    assert [detail for _, detail in env.events("open")] == [
        (RunContext(run_id="run-9", arm=ARM), memory_id(INSTANCE), None)
    ]
    received: list[str] = []
    for name, detail in env.log:
        if name == "write_sources":
            received += [source.model_dump_json() for source in detail]
        elif name in {"open", "call", "context_injection"}:
            received.append(repr(detail))
        elif name in {"snapshot", "restore"}:
            # Relative: the temporary directory is named by the test runner.
            received.append(detail.relative_to(env.snapshots).as_posix())
    assert len(env.events("snapshot", "restore")) == 13  # 3 groups, 10 attempts
    text = "\n".join(received)
    for secret in (INSTANCE, "probe-", "GOLD-zebra", "dataset-"):
        assert secret not in text


def test_instance_hash_differs_between_instances(env: Env) -> None:
    for instance in ("lme-1", "lme-2_abs"):
        env.run(loaded=make_loaded({f"{instance}-p": ("One?", None)}, instance=instance))

        assert [detail[1] for _, detail in env.events("open")] == [memory_id(instance)]


def test_arms_get_the_same_seeds_and_are_done_separately(env: Env) -> None:
    env.run(arm="folder-raw")
    env.run(arm="brain")

    first, second = env.attempts("folder-raw"), env.attempts("brain")
    assert set(first) == set(second) == units()
    assert {unit: row["seed"] for unit, row in first.items()} == {
        unit: row["seed"] for unit, row in second.items()
    }


# Snapshot clean-up


def test_snapshots_are_deleted_when_every_unit_is_done(env: Env) -> None:
    neighbours = [
        env.snapshot_dir(0, arm="other-arm"),
        env.snapshot_dir(0, instance="other-instance"),
    ]
    for path in neighbours:
        path.mkdir(parents=True)

    env.run()

    assert not any(env.snapshot_dir(position).exists() for position in (0, 1, 4))
    assert all(path.is_dir() for path in neighbours)


def test_snapshots_are_kept_on_request(env: Env) -> None:
    env.run(keep_snapshots=True)

    assert all(env.snapshot_dir(position).is_dir() for position in (0, 1, 4))


# Errors during attempts


@pytest.mark.parametrize(
    ("error", "stored"),
    [
        (ModelError("endpoint down"), "ModelError: endpoint down"),
        (ValueError("bad reply"), "ValueError: bad reply"),
    ],
)
def test_a_failed_attempt_is_stored_and_the_rest_run(
    env: Env, error: Exception, stored: str
) -> None:
    env.run(failing_on(PROBES["probe-b"][0], error))

    attempts = env.attempts()
    assert set(attempts) == units()
    for (probe_id, repeat), row in attempts.items():
        if probe_id == "probe-b":
            assert row["error"] == stored
            assert (row["status"], row["answer_text"], row["answer_json"]) == (None, None, None)
            assert row["seed"] == attempt_seed(11, probe_id, repeat)
        else:
            assert (row["error"], row["answer_text"]) == (None, "done")
    assert all(env.snapshot_dir(position).is_dir() for position in (0, 1, 4))
    assert env.names()[-1] == "close"


def test_a_failed_attempt_keeps_the_calls_made_so_far(env: Env) -> None:
    def reply(messages: list[Message]) -> Message:
        if messages[-1].role == "user":
            return use(("list_dir", {}))
        raise ModelError("lost")

    env.run(reply, repeats=1, loaded=make_loaded({"probe-a": ("One?", None)}))

    assert env.attempts()["probe-a", 0]["error"] == "ModelError: lost"
    assert [row["step"] for row in env.rows("model_calls")] == [1]
    assert [row["tool"] for row in env.rows("tool_calls")] == ["list_dir"]


def test_a_failed_restore_fails_only_that_attempt(env: Env) -> None:
    client = env.run(faults={"restore": (2, OSError("disk gone"))})

    errors = [row["error"] for row in env.attempts().values()]
    assert len(errors) == 10
    assert errors.count("OSError: disk gone") == 1
    assert errors.count(None) == 9
    assert len(client.calls) == 9  # no model call without a restored memory


def test_neither_traceback_nor_cause_is_stored(env: Env) -> None:
    def reply(messages: list[Message]) -> Message:
        try:
            raise KeyError("sk-SECRET-KEY")
        except KeyError as cause:
            raise ModelError("request failed") from cause

    env.run(reply)

    assert {row["error"] for row in env.attempts().values()} == {"ModelError: request failed"}
    stored = env.everything_stored()
    assert "SECRET" not in stored
    assert "Traceback" not in stored


# Setup errors


@pytest.mark.parametrize(
    ("method", "number"),
    [("open", 1), ("write_sources", 1), ("write_sources", 2), ("quiesce", 3), ("snapshot", 2)],
)
def test_setup_failure_marks_every_unit(env: Env, method: str, number: int) -> None:
    error = RuntimeError("no room")
    error.__cause__ = KeyError("sk-SECRET-KEY")

    client = env.run(faults={method: (number, error)})

    attempts = env.attempts()
    assert set(attempts) == units()
    for (probe_id, repeat), row in attempts.items():
        assert row["error"] == "memory setup failed: RuntimeError: no room"
        assert row["status"] is None
        assert row["seed"] == attempt_seed(11, probe_id, repeat)
    assert client.calls == []
    assert env.names().count("close") == 1
    assert "SECRET" not in env.everything_stored()


def test_failure_to_create_the_memory_marks_every_unit(env: Env) -> None:
    def broken() -> Any:
        raise ConnectionError("unreachable")

    env.run(make_memory=broken)

    attempts = env.attempts()
    assert set(attempts) == units()
    assert {row["error"] for row in attempts.values()} == {
        "memory setup failed: ConnectionError: unreachable"
    }


def test_a_memory_the_harness_cannot_write_is_a_setup_error(env: Env) -> None:
    closed: list[bool] = []

    class SelfCurating:
        """A MemorySystem without write_sources."""

        name = "curator"
        version = "1"

        def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
            pass

        def tools(self) -> list[Any]:
            return []

        def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
            return ToolResult(content="")

        def prompt_section(self) -> str:
            return "Memory."

        def context_injection(self, step: StepContext) -> list[Message]:
            return []

        def quiesce(self, timeout_s: float) -> QuiesceStatus:
            return QuiesceStatus(done=True, pending=0, waited_s=0)

        def pending(self) -> int:
            return 0

        def usage(self) -> list[Any]:
            return []

        def snapshot(self, path: Path) -> None:
            path.mkdir()

        def restore(self, path: Path, pause_background: bool = False) -> None:
            pass

        def close(self) -> None:
            closed.append(True)

    client = env.run(make_memory=SelfCurating)

    attempts = env.attempts()
    assert set(attempts) == units()
    assert all(row["error"].startswith("memory setup failed: ") for row in attempts.values())
    assert client.calls == []
    assert closed == [True]


# Error texts that cannot be encoded


@pytest.mark.parametrize("surrogate", ["\udcff", "\ud800"])
def test_a_lone_surrogate_in_an_attempt_error_is_replaced(env: Env, surrogate: str) -> None:
    env.run(failing_on(PROBES["probe-b"][0], ModelError(f"bad {surrogate} byte")))

    attempts = env.attempts()
    assert set(attempts) == units()
    for (probe_id, _), row in attempts.items():
        if probe_id == "probe-b":
            assert row["error"].startswith("ModelError: bad ")
            assert row["error"].endswith(" byte")
            assert surrogate not in row["error"]
        else:
            assert row["error"] is None


def test_a_lone_surrogate_in_a_setup_error_is_replaced(env: Env) -> None:
    env.run(faults={"write_sources": (1, RuntimeError("no \udc80 room"))})

    attempts = env.attempts()
    assert set(attempts) == units()
    for row in attempts.values():
        assert row["error"].startswith("memory setup failed: RuntimeError: no ")
        assert row["error"].endswith(" room")
        assert "\udc80" not in row["error"]


# Errors that are not caught


class StoreBroke(Exception):
    pass


@pytest.mark.parametrize("method", ["add_instance", "add_internalization", "add_attempt"])
def test_store_errors_pass_through(env: Env, monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise StoreBroke(method)

    monkeypatch.setattr(env.store, method, broken)

    with pytest.raises(StoreBroke):
        env.run()

    if method == "add_instance":  # it comes first, before there is a memory
        assert env.memories == []
    else:
        assert env.names()[-1] == "close"


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(3)])
def test_interrupt_during_an_attempt_passes_through(env: Env, error: BaseException) -> None:
    with pytest.raises(type(error)):
        env.run(failing_on(PROBES["probe-b"][0], error))

    assert env.names()[-1] == "close"
    assert all(row["error"] is None for row in env.attempts().values())
    # probe-c, in the group before, is done; probe-b is the first of the next group.
    assert set(env.attempts()) == units(probes=["probe-c"])


@pytest.mark.parametrize("method", ["open", "write_sources", "snapshot"])
def test_interrupt_during_setup_passes_through(env: Env, method: str) -> None:
    with pytest.raises(KeyboardInterrupt):
        env.run(faults={method: (1, KeyboardInterrupt())})

    assert env.names()[-1] == "close"
    assert env.attempts() == {}


@pytest.mark.parametrize(
    "faults",
    [
        {},
        {"write_sources": (1, ValueError("full"))},  # setup errors are stored, not on their way
    ],
)
def test_an_error_from_close_passes_through(
    env: Env, faults: dict[str, tuple[int | None, BaseException]]
) -> None:
    with pytest.raises(OSError, match="cannot close"):
        env.run(faults=faults | {"close": (1, OSError("cannot close"))})

    assert set(env.attempts()) == units()


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(3)])
def test_an_interrupt_wins_over_an_error_from_close(env: Env, error: BaseException) -> None:
    with pytest.raises(type(error)):
        env.run(
            failing_on(PROBES["probe-b"][0], error),
            faults={"close": (1, OSError("cannot close"))},
        )

    assert env.names()[-1] == "close"


def test_a_store_error_wins_over_an_error_from_close(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise StoreBroke("disk")

    monkeypatch.setattr(env.store, "add_attempt", broken)

    with pytest.raises(StoreBroke):
        env.run(faults={"close": (1, OSError("cannot close"))})

    assert env.names()[-1] == "close"


# Resuming


def test_nothing_missing_creates_no_memory(env: Env) -> None:
    env.run()
    before = env.attempts()

    client = env.run()

    assert env.memories == []
    assert client.calls == []
    assert env.attempts() == before


def test_resume_reuses_the_snapshots_and_runs_only_what_is_missing(env: Env) -> None:
    env.run(failing_on(PROBES["probe-b"][0], ModelError("down")))
    before = env.attempts()
    rows = env.store.internalizations(INSTANCE, ARM)

    client = env.run(look_then_write)

    assert env.events("write_sources", "quiesce", "snapshot") == []
    assert [path for _, path in env.events("restore")] == [env.snapshot_dir(1)] * 2
    assert {question_of(call.messages) for call in client.calls} == {PROBES["probe-b"][0]}
    assert len(client.calls) == 4  # two repeats of two steps
    after = env.attempts()
    assert set(after) == units()
    for unit, row in after.items():
        if unit[0] == "probe-b":
            assert row["error"] is None
            assert seen_sources(row["answer_text"]) == VISIBLE_AT[1]
        else:
            assert row == before[unit]
    assert env.store.internalizations(INSTANCE, ARM) == rows
    assert env.names()[-1] == "close"
    assert not any(env.snapshot_dir(position).exists() for position in (0, 1, 4))


def test_resume_after_an_interrupt_finishes_the_rest(env: Env) -> None:
    with pytest.raises(KeyboardInterrupt):
        env.run(failing_on(PROBES["probe-b"][0], KeyboardInterrupt()))
    done = env.attempts()

    client = env.run()

    assert env.events("write_sources") == []
    assert len(client.calls) == 10 - len(done)
    assert set(env.attempts()) == units()


def test_more_repeats_reuse_kept_snapshots(env: Env) -> None:
    env.run(repeats=1, keep_snapshots=True)

    client = env.run(repeats=3, keep_snapshots=True)

    assert env.events("write_sources") == []
    assert len(client.calls) == 10  # repeats 1 and 2 of five probes
    assert set(env.attempts()) == units(3)


@pytest.mark.parametrize("lost", [0, 1, 4])
def test_a_missing_snapshot_redoes_everything(env: Env, lost: int) -> None:
    env.run(arm="brain")
    env.run(failing_on(PROBES["probe-b"][0], ModelError("down")))
    other_arm = env.attempts("brain")
    snapshot = env.snapshot_dir(lost)
    for path in sorted(snapshot.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    snapshot.rmdir()

    client = env.run(lambda messages: submit("again"))

    assert env.batches() == BATCHES
    assert len(client.calls) == 10
    attempts = env.attempts()
    assert set(attempts) == units()
    assert {row["answer_text"] for row in attempts.values()} == {"again"}
    assert len(env.rows("model_calls")) == 20  # ten per arm: nothing old is left over
    assert [row.position for row in env.store.internalizations(INSTANCE, ARM)] == [0, 1, 4]
    assert env.attempts("brain") == other_arm


def test_resume_after_partial_delivery_delivers_everything_again(env: Env) -> None:
    env.run(faults={"write_sources": (2, RuntimeError("full"))})

    client = env.run(look_then_write)

    assert env.batches() == BATCHES
    assert len(client.calls) == 20
    attempts = env.attempts()
    assert set(attempts) == units()
    for (probe_id, _), row in attempts.items():
        assert row["error"] is None
        assert seen_sources(row["answer_text"]) == VISIBLE_AT[POSITION_OF[probe_id]]


def test_setup_failure_on_resume_leaves_done_units_alone(env: Env) -> None:
    env.run(failing_on(PROBES["probe-b"][0], ModelError("down")))
    before = env.attempts()

    env.run(faults={"open": (1, RuntimeError("locked"))})

    after = env.attempts()
    assert set(after) == units()
    for unit, row in after.items():
        if unit[0] == "probe-b":
            assert row["error"] == "memory setup failed: RuntimeError: locked"
        else:
            assert row == before[unit]
    assert env.names().count("close") == 1


# Protocols

TASK_SECTION = "Always answer in at most five words."


def test_a_job_is_a_trust_one_without_a_task_section_unless_told(env: Env) -> None:
    job = QAJob(
        run_id="run-9",
        benchmark="lme",
        arm=ARM,
        loaded=make_loaded(),
        repeats=1,
        seed=0,
        limits=Limits(),
    )
    assert (job.protocol, job.task_section) == ("trust", "")

    env.run(repeats=1)

    assert [row["protocol"] for row in env.rows("instances")] == ["trust"]


@pytest.mark.parametrize(
    "fault", [{}, {"open": (1, RuntimeError("locked"))}], ids=["answered", "setup-failed"]
)
def test_a_native_job_stores_its_protocol(
    env: Env, fault: dict[str, tuple[int | None, BaseException]]
) -> None:
    env.run(
        repeats=1,
        faults=fault,
        job_changes={"protocol": "native", "task_section": TASK_SECTION},
    )

    assert [row["protocol"] for row in env.rows("instances")] == ["native"]


def test_the_task_section_is_given_when_answering_and_not_before(env: Env) -> None:
    both = {"delivery": Delivery(harness_writes=True, agent_curates=True)}
    native = {"protocol": "native", "task_section": TASK_SECTION}

    def reply(messages: list[Message]) -> Message:
        if question_of(messages).startswith("New material arrived"):
            return Message(role="assistant", content="saved")
        return submit()

    trust_calls = env.run(
        reply, loaded=make_loaded(instance="one"), repeats=1, job_changes=both
    ).calls
    native_calls = env.run(
        reply,
        loaded=make_loaded(instance="two"),
        arm="brain",
        repeats=1,
        job_changes=both | native,
    ).calls

    # Five sources, then five probes.
    assert len(trust_calls) == len(native_calls) == 10
    assert [c.messages for c in native_calls[:5]] == [c.messages for c in trust_calls[:5]]
    for call in trust_calls:
        assert all(TASK_SECTION not in message.content for message in call.messages)
    plain = trust_calls[5].messages[0].content
    for call in native_calls[5:]:
        system, user = call.messages
        assert system.role == "system"
        assert TASK_SECTION in system.content
        assert TASK_SECTION not in user.content
        # Only the section is added; blank lines may differ around it.
        lines = [line for line in system.content.splitlines() if line]
        lines.remove(TASK_SECTION)
        assert lines == [line for line in plain.splitlines() if line]


# The memory section of the arm


class SectionMemory(RecordingMemory):
    """The raw folder with a memory section of its own, or with none to give."""

    def __init__(self, env: Env, section: str | Exception) -> None:
        super().__init__(env.root / "work", env.log, {})
        self.section = section

    def prompt_section(self) -> str:
        if isinstance(self.section, Exception):
            raise self.section
        return self.section


def sections(env: Env) -> list[tuple[str, str, str]]:
    found = env.store.query("SELECT arm, sha256, text FROM memory_sections ORDER BY rowid")
    return [(row["arm"], row["sha256"], row["text"]) for row in found]


def section_row(arm: str, text: str) -> tuple[str, str, str]:
    return (arm, hashlib.sha256(text.encode("utf-8")).hexdigest(), text)


def another_instance(instance: str) -> LoadedEpisode:
    # Probes of its own: a probe that was answered before would not be run again.
    return make_loaded({f"probe-{instance}": ("Which way?", None)}, instance)


def test_the_memory_section_of_each_arm_is_stored_once(env: Env) -> None:
    section = FolderMemory("raw", env.root / "unused").prompt_section()

    env.run()
    env.run(loaded=another_instance("two"))
    assert len(env.memories) == 1
    env.run(arm="brain")

    assert sections(env) == [section_row(ARM, section), section_row("brain", section)]


def test_another_section_in_another_session_is_another_row(env: Env) -> None:
    for instance, section in [("one", "Memory B."), ("two", "Memory A."), ("three", "Memory B.")]:
        env.run(
            loaded=another_instance(instance),
            make_memory=lambda section=section: SectionMemory(env, section),
        )

    assert sections(env) == [section_row(ARM, "Memory B."), section_row(ARM, "Memory A.")]


@pytest.mark.parametrize("method", ["write_sources", "snapshot"])
def test_the_section_is_stored_as_soon_as_the_memory_is_open(env: Env, method: str) -> None:
    section = FolderMemory("raw", env.root / "unused").prompt_section()

    env.run(faults={method: (1, RuntimeError("no room"))})

    assert sections(env) == [section_row(ARM, section)]


def test_a_memory_that_gives_no_section_is_a_setup_failure(env: Env) -> None:
    client = env.run(make_memory=lambda: SectionMemory(env, RuntimeError("no words")))

    attempts = env.attempts()
    assert set(attempts) == units()
    assert {row["error"] for row in attempts.values()} == {
        "memory setup failed: RuntimeError: no words"
    }
    assert client.calls == []
    assert env.events("write_sources") == []
    assert env.names().count("close") == 1
    assert sections(env) == []
