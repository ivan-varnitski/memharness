"""Tests for time-to-answerable in memh.qa: pauses during delivery and attempts from the copies.

Time is a fake clock. Only its `sleep`, and the fake memory and model, move it.
"""

import hashlib
import json
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import memh.qa
from memh.agent.answer import SUBMIT_ANSWER
from memh.agent.loop import AgentLoop
from memh.benchmarks.base import LoadedEpisode
from memh.config import Limits
from memh.memory.base import RunContext
from memh.memory.folder import FolderMemory
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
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
    ToolSpec,
    UsageRecord,
)
from memh.store import ResultStore
from memh.trace import TraceWriter

INSTANCE = "lme-77_abs"
MEMORY_ID = f"inst-{hashlib.sha256(INSTANCE.encode()).hexdigest()[:12]}"
ARM = "slow-mem"
START = 1000.0

HARNESS = Delivery(harness_writes=True, agent_curates=False)
AGENT = Delivery(harness_writes=False, agent_curates=True)
BOTH = Delivery(harness_writes=True, agent_curates=True)
NEITHER = Delivery(harness_writes=False, agent_curates=False)

# Positions 0 to 5; the order is not the sorted one.
IDS = ["src-7", "src-2", "src-9", "src-1", "src-4", "src-8"]
# probe id -> (asked_after_source, evidence). The groups end at positions 3 (p-c) and 5.
# With p-a and p-b selected, the stops are at position 1 (src-2, inside the first group) and at
# position 3 (src-1, the end of the first group). src-9, the evidence of p-c, is no stop.
PROBES: dict[str, tuple[str | None, list[str]]] = {
    "p-a": (None, ["src-2"]),
    "p-b": (None, ["src-1", "src-1"]),
    "p-c": ("src-1", ["src-9"]),
}
# The set of a run holds the chosen probes of the whole benchmark, so also foreign ones.
SELECTED = frozenset({"p-a", "p-b", "elsewhere-9"})
OFFSETS = (0, 10, 60, 600)

# What the memory has processed at each TTA snapshot when an item takes 25 s:
# stop 1: src-7 is done at 25 and src-2 at 50, so nothing at 0 and 10, both at 60.
# stop 3 (starts at 60): src-9 is done at 85 and src-1 at 110, so two at 60 and 70, four at 120.
TWO = "src-7,src-2"
FOUR = "src-7,src-2,src-9,src-1"
HAVE = {
    ("p-a", 0): "",
    ("p-a", 10): "",
    ("p-a", 60): TWO,
    ("p-a", 600): TWO,
    ("p-b", 0): TWO,
    ("p-b", 10): TWO,
    ("p-b", 60): FOUR,
    ("p-b", 600): FOUR,
}


def question(probe_id: str) -> str:
    return f"What is {probe_id}?"


def make_loaded(table: dict[str, tuple[str | None, list[str]]] = PROBES) -> LoadedEpisode:
    sources = [
        Source(
            source_id=source_id,
            instance_id=INSTANCE,
            platform="chat",
            participants=["ann"],
            content=f"Text of {source_id}.",
        )
        for source_id in IDS
    ]
    probes = [
        Probe(
            probe_id=probe_id,
            instance_id=INSTANCE,
            question=question(probe_id),
            asked_after_source=after,
            gold_answers=["gold"],
            answer_kind="short",
            category="single",
            trust_tags=[],
            evidence_source_ids=evidence,
        )
        for probe_id, (after, evidence) in table.items()
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=INSTANCE, sources=sources, probes=probes),
        source_map={source_id: source_id for source_id in IDS},
    )


@dataclass
class World:
    """The fake clock, how long things take, and everything the memories saw."""

    item_s: float = 25.0  # background work per source, one source after the other
    write_s: float = 0.0  # per source
    pending_s: float = 0.0
    snapshot_s: float = 0.0
    now: float = START
    log: list[tuple[int, str, Any]] = field(default_factory=list)
    memories: list["SlowMemory"] = field(default_factory=list)
    # (method, snapshot name or None) -> raise when called
    faults: set[tuple[str, str | int]] = field(default_factory=set)
    # (snapshot name, paused) of the last restore
    restored: tuple[str, bool] = ("", False)

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0, f"negative sleep: {seconds}"
        self.now += seconds

    def at(self) -> float:
        return self.now - START


class SlowMemory:
    """A memory that finishes one source every `item_s` fake seconds, in the order received."""

    name = "slow"
    version = "1"

    def __init__(self, world: World) -> None:
        self.world = world
        if ("make", len(world.memories) + 1) in world.faults:
            raise RuntimeError("no more memories")
        world.memories.append(self)
        self.number = len(world.memories)
        self.queue: list[tuple[str, float]] = []  # (source ID, when it is processed)
        self.spent = 0
        self.pending_calls = 0

    def _log(self, name: str, detail: Any = None) -> None:
        self.world.log.append((self.number, name, detail))

    def _add(self, source_id: str) -> None:
        if source_id not in [one for one, _ in self.queue]:
            start = max([self.world.now, *(finish for _, finish in self.queue)])
            self.queue.append((source_id, start + self.world.item_s))

    def _done(self) -> list[str]:
        return [source_id for source_id, finish in self.queue if finish <= self.world.now]

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        self._log("open", (ctx, instance_id, scope))
        if ("open", self.number) in self.world.faults:
            raise RuntimeError("no more memories")

    def tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(name=name, description=name, parameters={"type": "object"})
            for name in ("note", "recall")
        ]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        if tool == "note":
            self._log("note", (args["text"], self.world.at()))
            self._add(args["text"])
            return ToolResult(content="noted")
        self._log("recall")
        self.spent += 5
        done = self._done()
        return ToolResult(content=",".join(done), source_ids=done)

    def prompt_section(self) -> str:
        return "Your memory takes notes and recalls them."

    def context_injection(self, step: StepContext) -> list[Message]:
        self._log("inject", step.phase)
        return []

    def write_sources(self, sources: Sequence[Source]) -> None:
        if not sources:
            return
        self.world.now += self.world.write_s * len(sources)
        self._log("write", ([source.source_id for source in sources], self.world.at()))
        for source in sources:
            self._add(source.source_id)

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        self._log("quiesce", self.world.at())
        self.world.now = max([self.world.now, *(finish for _, finish in self.queue)])
        return QuiesceStatus(done=True, pending=0, waited_s=0.0)

    def pending(self) -> int:
        self._log("pending", self.world.at())
        self.pending_calls += 1
        if ("pending", self.pending_calls) in self.world.faults:
            raise RuntimeError("no count")
        count = len(self.queue) - len(self._done())
        self.world.now += self.world.pending_s
        return count

    def usage(self) -> list[UsageRecord]:
        if not self.spent:
            return []
        return [UsageRecord(model="m", tokens_in=self.spent, tokens_out=0, calls=1, wall_s=0.0)]

    def snapshot(self, path: Path) -> None:
        self._log("snapshot", (path.name, self.world.at()))
        if ("snapshot", path.name) in self.world.faults:
            raise RuntimeError("disk full")
        path.mkdir()
        (path / "done.json").write_text(json.dumps(self._done()), encoding="utf-8")
        self.world.now += self.world.snapshot_s

    def restore(self, path: Path, pause_background: bool = False) -> None:
        self._log("restore", (path.name, pause_background))
        self.world.restored = (path.name, pause_background)
        if pause_background and ("restore", path.name) in self.world.faults:
            raise RuntimeError("bad copy")
        done = json.loads((path / "done.json").read_text(encoding="utf-8"))
        self.queue = [(source_id, 0.0) for source_id in done]
        self.spent = 0

    def close(self) -> None:
        self._log("close")


def delivered_source(messages: Sequence[Message]) -> str | None:
    """The source that arrived last in this conversation, or None when answering."""
    for message in reversed(messages):
        if message.role == "user" and message.content.startswith("New material arrived"):
            return next(
                source_id for source_id in IDS if f"Text of {source_id}." in message.content
            )
    return None


def asked(messages: Sequence[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def submit(answer: str) -> Message:
    args = {"status": "answered", "answer": answer, "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


class Agent:
    """Notes each source; to answer, recalls once and submits what it got and a running number."""

    def __init__(self) -> None:
        self.answers = 0

    def __call__(self, messages: list[Message]) -> Message:
        source_id = delivered_source(messages)
        if source_id is not None:
            if messages[-1].role == "user":
                return use(("note", {"text": source_id}))
            return say("ok")
        if messages[-1].role != "tool":
            return use(("recall", {}))
        self.answers += 1
        return submit(f"have:{messages[-1].content}#{self.answers}")


def had(answer_text: str) -> str:
    """The sources named in an answer of `Agent`, without its running number."""
    return answer_text.removeprefix("have:").split("#")[0]


@dataclass
class Env:
    root: Path
    store: ResultStore
    traces: TraceWriter
    world: World = field(default_factory=World)

    @property
    def snapshot_root(self) -> Path:
        return self.root / "snapshots" / MEMORY_ID / ARM

    def run(
        self,
        reply: Callable[[list[Message]], Message] | None = None,
        *,
        delivery: Delivery = HARNESS,
        probes: frozenset[str] = SELECTED,
        offsets: tuple[int, ...] = OFFSETS,
        repeats: int = 1,
        seed: int = 17,
        limits: Limits | None = None,
        keep: bool = False,
        context_reset: str = "session",
        make_memory: Callable[[], Any] | None = None,
        table: dict[str, tuple[str | None, list[str]]] = PROBES,
    ) -> FakeModel:
        self.world.log.clear()
        self.world.memories.clear()
        self.world.now = START
        client = FakeModel(reply or Agent())
        job = QAJob(
            run_id="run-t",
            benchmark="lme",
            arm=ARM,
            loaded=make_loaded(table),
            repeats=repeats,
            seed=seed,
            limits=limits or Limits(),
            keep_snapshots=keep,
            delivery=delivery,
            context_reset=context_reset,
            tta_probes=probes,
            tta_offsets=offsets,
        )
        deps = QADeps(
            store=self.store,
            client=client,
            traces=self.traces,
            snapshots_dir=self.root / "snapshots",
            make_memory=make_memory or (lambda: SlowMemory(self.world)),
            clock=self.world.clock,
            sleep=self.world.sleep,
        )
        run_qa_instance(job, deps)
        return client

    def events(self, *names: str) -> list[tuple[str, Any]]:
        return [(name, detail) for _, name, detail in self.world.log if name in names]

    def rows(self) -> list[tuple[int, int, int, float]]:
        found = self.store.tta_snapshots(INSTANCE, ARM)
        return [(row.position, row.tta_offset, row.pending, row.late_s) for row in found]

    def attempts(self, *, tta: bool) -> dict[tuple[str, int, int], dict[str, Any]]:
        """The TTA or the exam attempts, by probe, offset and repeat."""
        found = self.store.query("SELECT * FROM attempts")
        by_key = {(row["probe_id"], row["tta_offset"], row["repeat"]): row for row in found}
        assert len(by_key) == len(found)
        return {key: row for key, row in by_key.items() if (key[1] != -1) == tta}


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    with ResultStore(tmp_path / "store") as store:
        yield Env(root=tmp_path, store=store, traces=TraceWriter(tmp_path / "traces"))


def units(offsets: Sequence[int] = OFFSETS, repeats: int = 1) -> set[tuple[str, int, int]]:
    return {(p, o, r) for p in ("p-a", "p-b") for o in offsets for r in range(repeats)}


# Defaults


def test_a_job_has_no_tta_and_the_real_clock_by_default(tmp_path: Path) -> None:
    job = QAJob(
        run_id="r",
        benchmark="lme",
        arm=ARM,
        loaded=make_loaded(),
        repeats=1,
        seed=0,
        limits=Limits(),
    )
    with ResultStore(tmp_path) as store:
        deps = QADeps(
            store=store,
            client=FakeModel([]),
            traces=TraceWriter(tmp_path / "traces"),
            snapshots_dir=tmp_path,
            make_memory=lambda: SlowMemory(World()),
        )

    assert job.tta_probes == frozenset()
    assert job.tta_offsets == ()
    assert deps.clock is time.monotonic
    assert deps.sleep is time.sleep


# Snapshots during delivery


def test_delivery_pauses_after_the_evidence_of_each_selected_probe(env: Env) -> None:
    env.run()

    delivery = env.events("write", "pending", "snapshot", "quiesce")
    assert delivery == [
        ("write", (["src-7", "src-2"], 0)),
        ("pending", 0),
        ("snapshot", ("tta-1-0", 0)),
        ("pending", 10),
        ("snapshot", ("tta-1-10", 10)),
        ("pending", 60),  # nothing is pending: 600 is not waited for
        ("snapshot", ("tta-1-60", 60)),
        ("write", (["src-9", "src-1"], 60)),
        ("pending", 60),
        ("snapshot", ("tta-3-0", 60)),
        ("pending", 70),
        ("snapshot", ("tta-3-10", 70)),
        ("pending", 120),
        ("snapshot", ("tta-3-60", 120)),
        # Position 3 also ends a group: the exam snapshot comes after the TTA snapshots.
        ("quiesce", 120),
        ("snapshot", ("3", 120)),
        ("write", (["src-4", "src-8"], 120)),
        ("quiesce", 120),
        ("snapshot", ("5", 170)),  # src-4 is done at 145 and src-8 at 170
    ]


@pytest.mark.parametrize("delivery", [AGENT, BOTH], ids=["agent", "both"])
def test_a_curated_source_is_curated_before_the_pause(env: Env, delivery: Delivery) -> None:
    env.run(delivery=delivery)

    seen = [
        (name, detail[0] if name in ("note", "snapshot") else None)
        for name, detail in env.events("note", "snapshot", "quiesce")
    ]
    quiesce = ("quiesce", None)

    def noted(source_id: str) -> tuple[str, str]:
        return ("note", source_id)

    def copied(name: str) -> tuple[str, str]:
        return ("snapshot", name)

    assert seen == [
        noted("src-7"),
        noted("src-2"),
        *[copied(f"tta-1-{offset}") for offset in (0, 10, 60)],
        noted("src-9"),
        noted("src-1"),
        *[copied(f"tta-3-{offset}") for offset in (0, 10, 60)],
        quiesce,
        copied("3"),
        noted("src-4"),
        noted("src-8"),
        quiesce,
        copied("5"),
    ]
    written = [detail[0] for _, detail in env.events("write")]
    assert written == ([[source_id] for source_id in IDS] if delivery.harness_writes else [])
    assert [(row[0], row[1], row[2]) for row in env.rows()] == [
        (1, 0, 2),
        (1, 10, 2),
        (1, 60, 0),
        (3, 0, 2),
        (3, 10, 2),
        (3, 60, 0),
    ]


@pytest.mark.parametrize(
    ("item_s", "offsets", "expected"),
    [
        (25, OFFSETS, [(1, 0, 2), (1, 10, 2), (1, 60, 0), (3, 0, 2), (3, 10, 2), (3, 60, 0)]),
        # Stop 1 at 0: done at 5 and 10. Stop 3 starts at 10: done at 15 and 20.
        (5, OFFSETS, [(1, 0, 2), (1, 10, 0), (3, 0, 2), (3, 10, 0)]),
        (0, OFFSETS, [(1, 0, 0), (3, 0, 0)]),
        (0, (10, 60), [(1, 10, 0), (3, 10, 0)]),
        # Stop 1 ends at 600 with nothing done. Stop 3 starts at 600; the four sources are done
        # at 1000, 2000, 3000 and 4000, so one of them by 1200.
        (
            1000,
            OFFSETS,
            [(1, o, 2) for o in OFFSETS] + [(3, 0, 4), (3, 10, 4), (3, 60, 4), (3, 600, 3)],
        ),
        (1000, (5, 7), [(1, 5, 2), (1, 7, 2), (3, 5, 4), (3, 7, 4)]),
    ],
)
def test_each_snapshot_is_recorded_with_its_pending_count(
    env: Env, item_s: float, offsets: tuple[int, ...], expected: list[tuple[int, int, int]]
) -> None:
    env.world.item_s = item_s

    env.run(offsets=offsets, keep=True)

    assert env.rows() == [(*row, 0.0) for row in expected]
    for row in env.store.tta_snapshots(INSTANCE, ARM):
        assert (row.benchmark, row.instance_id, row.arm) == ("lme", INSTANCE, ARM)
        path = env.snapshot_root / f"tta-{row.position}-{row.tta_offset}"
        assert row.snapshot_path == str(path)
        assert path.is_dir()
    copies = {path.name for path in env.snapshot_root.iterdir() if path.name.startswith("tta-")}
    assert copies == {f"tta-{position}-{offset}" for position, offset, _ in expected}
    # Also the offsets without a snapshot have an attempt.
    assert set(env.attempts(tta=True)) == units(offsets)


def test_offsets_count_from_the_end_of_the_delivery(env: Env) -> None:
    env.world.write_s = 7
    env.world.item_s = 1000

    env.run(offsets=(0, 10))

    # src-7 and src-2 are written by 14; src-9 and src-1 take another 14 from 24.
    assert [detail for _, detail in env.events("snapshot")][:4] == [
        ("tta-1-0", 14),
        ("tta-1-10", 24),
        ("tta-3-0", 38),
        ("tta-3-10", 48),
    ]


def test_a_snapshot_that_overruns_makes_the_next_one_late(env: Env) -> None:
    env.world.item_s = 1000
    env.world.snapshot_s = 15

    env.run(offsets=(0, 10, 60))

    # Snapshot 0 takes until 15, so 10 starts 5 s late, without sleeping; 60 is on time again.
    # The second stop starts when the last copy of the first is made, at 75.
    assert [detail for _, detail in env.events("snapshot")][:6] == [
        ("tta-1-0", 0),
        ("tta-1-10", 15),
        ("tta-1-60", 60),
        ("tta-3-0", 75),
        ("tta-3-10", 90),
        ("tta-3-60", 135),
    ]
    assert [row[3] for row in env.rows()] == [0, 5, 0, 0, 5, 0]


def test_pending_is_read_before_the_snapshot_and_counts_as_lateness(env: Env) -> None:
    env.world.item_s = 1000
    env.world.pending_s = 3

    env.run(offsets=(0, 10))

    assert env.events("pending", "snapshot")[:4] == [
        ("pending", 0),
        ("snapshot", ("tta-1-0", 3)),
        ("pending", 10),
        ("snapshot", ("tta-1-10", 13)),
    ]
    assert [row[3] for row in env.rows()] == [3, 3, 3, 3]


@pytest.mark.parametrize(
    ("delivery", "walls"),
    [
        # 2 s to write a source; groups of 4 and 2 sources.
        (HARNESS, [8000, 4000]),
        # Also two model calls of 5 s for each source.
        (BOTH, [48000, 24000]),
    ],
    ids=["harness", "both"],
)
def test_pauses_and_copies_are_not_internalization_time(
    env: Env, monkeypatch: pytest.MonkeyPatch, delivery: Delivery, walls: list[float]
) -> None:
    world = env.world
    world.write_s, world.pending_s, world.snapshot_s, world.item_s = 2, 3, 4, 1000

    def nanoseconds() -> int:
        return int(world.now * 1e9)

    # Whatever clock the runner measures with shows the fake time.
    for name in ("perf_counter", "monotonic", "time"):
        for suffix, fake in (("", world.clock), ("_ns", nanoseconds)):
            real = getattr(time, name + suffix)
            for attribute, value in list(vars(memh.qa).items()):
                if value is real:
                    monkeypatch.setattr(memh.qa, attribute, fake)
            monkeypatch.setattr(time, name + suffix, fake)
    monkeypatch.setattr(AgentLoop.__init__, "__defaults__", (world.clock,))
    agent = Agent()

    def slow(messages: list[Message]) -> Message:
        world.now += 5
        return agent(messages)

    env.run(slow, delivery=delivery)

    rows = env.store.internalizations(INSTANCE, ARM)
    assert [row.wall_ms for row in rows] == pytest.approx(walls)


@pytest.mark.parametrize("context_reset", ["session", "none", "n_sources:3"])
def test_a_pause_leaves_the_curating_conversation_alone(env: Env, context_reset: str) -> None:
    def internalize_calls(client: FakeModel) -> list[tuple[Message, ...]]:
        return [call.messages for call in client.calls if delivered_source(call.messages)]

    def spent() -> list[tuple[int, int, int, int]]:
        return [
            (row.position, row.tokens_in, row.tokens_out, row.exhausted_sources)
            for row in env.store.internalizations(INSTANCE, ARM)
        ]

    with_tta = env.run(delivery=AGENT, context_reset=context_reset)
    assert env.rows() != []
    spent_with_tta = spent()
    env.store.drop_attempts(INSTANCE, ARM)
    without = env.run(delivery=AGENT, context_reset=context_reset, probes=frozenset())

    assert len(internalize_calls(with_tta)) == 12
    assert internalize_calls(with_tta) == internalize_calls(without)
    # A group that a stop splits still counts the agent's work on all its sources.
    assert spent_with_tta == spent()
    assert [row[0] for row in spent_with_tta] == [3, 5]
    assert all(row[1] > 0 and row[2] > 0 for row in spent_with_tta)


def test_probes_with_the_same_evidence_share_one_stop(env: Env) -> None:
    table: dict[str, tuple[str | None, list[str]]] = {
        "p-a": (None, ["src-2"]),
        "p-d": (None, ["src-2"]),
    }

    env.run(probes=frozenset(table), table=table)

    assert [detail[0] for name, detail in env.events("snapshot") if detail[0] != "5"] == [
        "tta-1-0",
        "tta-1-10",
        "tta-1-60",
    ]
    assert env.rows() == [(1, 0, 2, 0.0), (1, 10, 2, 0.0), (1, 60, 0, 0.0)]
    found = env.attempts(tta=True)
    assert set(found) == {(probe, offset, 0) for probe in table for offset in OFFSETS}
    for (_, offset, _), row in found.items():
        assert had(row["answer_text"]) == HAVE["p-a", offset]


@pytest.mark.parametrize("probes", [frozenset(), frozenset({"elsewhere-1"})])
def test_without_a_selected_probe_there_is_no_pause_and_no_second_memory(
    env: Env, probes: frozenset[str]
) -> None:
    env.run(probes=probes)

    assert env.events("pending") == []
    assert [detail[0] for _, detail in env.events("snapshot")] == ["3", "5"]
    assert len(env.world.memories) == 1
    assert env.rows() == []
    assert env.attempts(tta=True) == {}
    assert len(env.attempts(tta=False)) == 3


def test_an_arm_that_gets_nothing_has_no_stops_and_no_tta_attempts(env: Env) -> None:
    env.run(delivery=NEITHER)

    assert env.events("pending") == []
    assert len(env.world.memories) == 1
    assert env.rows() == []
    assert env.attempts(tta=True) == {}
    assert [row["error"] for row in env.attempts(tta=False).values()] == [None] * 3
    assert not env.snapshot_root.exists()

    client = env.run(delivery=NEITHER)  # finished: nothing is left to do
    assert client.calls == []
    assert env.world.memories == []


def test_resume_of_an_arm_that_gets_nothing_needs_no_tta_snapshots(env: Env) -> None:
    agent = Agent()

    def reply(messages: list[Message]) -> Message:
        if asked(messages) == question("p-c"):
            raise ModelError("down")
        return agent(messages)

    env.run(reply, delivery=NEITHER)

    client = env.run(delivery=NEITHER)

    # The exam snapshot is reused: only the failed attempt runs, from it.
    assert env.events("quiesce", "snapshot") == []
    assert env.events("restore") == [("restore", ("3", False))]
    assert len(client.calls) == 2
    assert env.attempts(tta=True) == {}


@pytest.mark.parametrize(
    ("fault", "recorded"),
    [
        (("snapshot", "tta-1-0"), 0),
        (("snapshot", "tta-3-10"), 4),
        # With items of 1000 s the first stop reads the count four times.
        (("pending", 2), 0),
        (("pending", 6), 4),
    ],
)
def test_an_error_while_taking_a_snapshot_is_a_setup_failure(
    env: Env, fault: tuple[str, str | int], recorded: int
) -> None:
    env.world.item_s = 1000
    env.world.faults = {fault}

    client = env.run()

    exam = env.attempts(tta=False)
    assert len(exam) == 3
    for row in exam.values():
        assert row["error"].startswith("memory setup failed: RuntimeError: ")
    assert all(row["error"] is not None for row in env.attempts(tta=True).values())
    assert [delivered_source(call.messages) for call in client.calls] == []
    assert env.events("quiesce") == []
    assert env.world.log[-1][1] == "close"
    # Only a stop whose offsets are all done has rows.
    assert env.rows() == [(1, offset, 2, 0.0) for offset in OFFSETS[:recorded]]

    env.world.faults = set()
    env.run(keep=True)  # from the start again, over the copies that the failed run left

    assert len(env.rows()) == 8
    assert set(env.attempts(tta=True)) == units()
    for tta in (False, True):
        assert [row["error"] for row in env.attempts(tta=tta).values()] == [None] * (
            8 if tta else 3
        )


# The attempts


@pytest.mark.parametrize("seed", [0, 17])
def test_every_offset_is_answered_from_its_own_copy(env: Env, seed: int) -> None:
    client = env.run(repeats=2, seed=seed)

    found = env.attempts(tta=True)
    assert set(found) == units(repeats=2)
    for (probe, offset, repeat), row in found.items():
        assert row["error"] is None
        assert had(row["answer_text"]) == HAVE[probe, offset]
        assert (row["benchmark"], row["instance_id"], row["arm"]) == ("lme", INSTANCE, ARM)
        assert row["carried"] is (offset == 600)
        if offset != 600:
            assert row["seed"] == attempt_seed(seed, f"{probe}@{offset}", repeat)
            assert row["turns"] == 2
    # Two calls for each attempt that was made: 3 exam probes x 2, and 2 probes x 3 offsets x 2.
    assert len(client.calls) == (6 + 12) * 2
    made = [attempt_seed(seed, probe, r) for probe in PROBES for r in range(2)]
    made += [attempt_seed(seed, f"{p}@{o}", r) for p, o, r in units((0, 10, 60), 2)]
    assert sorted(call.seed for call in client.calls) == sorted(made * 2)
    exam = env.attempts(tta=False)
    assert set(exam) == {(probe, -1, repeat) for probe in PROBES for repeat in range(2)}
    assert had(exam["p-c", -1, 0]["answer_text"]) == FOUR
    assert had(exam["p-a", -1, 1]["answer_text"]) == ",".join(IDS)


def test_a_carried_attempt_repeats_the_numbers_of_the_last_copy(env: Env) -> None:
    env.world.item_s = 5  # nothing is pending at 10, so 60 and 600 are carried

    env.run(repeats=2)

    found = env.attempts(tta=True)
    assert set(found) == units(repeats=2)
    for (probe, offset, repeat), row in found.items():
        assert row["carried"] is (offset > 10)
        if offset > 10:
            source = found[probe, 10, repeat]
            apart = {"tta_offset", "carried", "seed"}
            assert {k: v for k, v in row.items() if k not in apart} == {
                k: v for k, v in source.items() if k not in apart
            }
            assert row["tokens_in"] > 0
    # The repeats differ, so a carried attempt cannot be that of another repeat.
    assert found["p-a", 600, 0]["answer_text"] != found["p-a", 600, 1]["answer_text"]


def test_carried_attempts_have_no_calls_and_no_usage(env: Env) -> None:
    env.run()

    for table in ("model_calls", "tool_calls"):
        found = env.store.query(f"SELECT * FROM {table} WHERE tta_offset != -1")
        assert {row["phase"] for row in found} == {"tta"}
        # Two calls of each kind for 2 probes x 3 offsets.
        assert sorted((row["probe_id"], row["tta_offset"]) for row in found) == sorted(
            (p, o) for p, o, _ in units((0, 10, 60)) for _ in range(2)
        )
    usage = env.store.query("SELECT * FROM usage_background WHERE tta_offset != -1")
    assert sorted(
        (row["probe_id"], row["tta_offset"], row["tokens_in"]) for row in usage
    ) == sorted((p, o, 5) for p, o, _ in units((0, 10, 60)))


def test_tta_attempts_run_after_the_exam_in_a_second_memory(env: Env) -> None:
    env.run()

    assert len(env.world.memories) == 2
    log = env.world.log
    first = [(name, detail) for number, name, detail in log if number == 1]
    second = [(name, detail) for number, name, detail in log if number == 2]
    opened = (RunContext(run_id="run-t", arm=ARM), MEMORY_ID, None)
    assert first[0] == ("open", opened)
    assert second[0] == ("open", opened)
    assert second[-1] == ("close", None)
    assert ("close", None) in first
    last_exam = max(
        index for index, (number, name, _) in enumerate(log) if (number, name) == (1, "restore")
    )
    assert log.index((2, "open", opened)) > last_exam
    # The live memory is never restored paused; the second one only ever paused.
    assert {detail[1] for name, detail in first if name == "restore"} == {False}
    # Nothing is delivered to the copies or waited for.
    names = {name for name, _ in second} - {"pending"}
    assert names == {"open", "restore", "inject", "recall", "close"}
    assert {detail for name, detail in second if name == "inject"} == {"tta"}
    # One restore before every attempt, of the copy of its stop and offset.
    steps = [name for name, _ in second if name in ("restore", "recall")]
    assert steps == ["restore", "recall"] * 6
    restores = [detail for name, detail in second if name == "restore"]
    assert sorted(restores) == sorted(
        (f"tta-{position}-{offset}", True) for position in (1, 3) for offset in (0, 10, 60)
    )


def test_a_tta_attempt_is_asked_like_an_exam_attempt(env: Env) -> None:
    client = env.run(limits=Limits(max_tokens_answer=321))

    calls = [call for call in client.calls if asked(call.messages) == question("p-a")]
    firsts = [call for call in calls if len(call.messages) == 2]
    assert len(firsts) == 4  # the exam and the offsets 0, 10 and 60
    for call in firsts:
        assert call.messages == firsts[0].messages
        assert call.tools == firsts[0].tools
    assert {call.max_tokens for call in firsts} == {321}
    # Later steps get what is left of the limit, as in the exam.
    assert all(call.max_tokens is not None and 0 < call.max_tokens <= 321 for call in calls)
    assert SUBMIT_ANSWER.name in [spec.name for spec in firsts[0].tools]


@pytest.mark.parametrize("max_steps", [2, 4])
def test_the_step_limit_of_an_answer_applies(env: Env, max_steps: int) -> None:
    def never_done(messages: list[Message]) -> Message:
        return use(("recall", {}))

    env.run(never_done, limits=Limits(max_steps_answer=max_steps))

    found = env.attempts(tta=True)
    assert set(found) == units()
    for row in found.values():
        assert (row["turns"], row["budget_exhausted"]) == (max_steps, True)


def test_an_errored_attempt_is_stored_and_the_others_go_on(env: Env) -> None:
    env.world.faults = {("restore", "tta-1-10")}

    env.run(repeats=2)

    found = env.attempts(tta=True)
    assert set(found) == units(repeats=2)
    failed = {key for key, row in found.items() if row["error"] is not None}
    assert failed == {("p-a", 10, 0), ("p-a", 10, 1)}
    for _, offset, repeat in failed:
        row = found["p-a", offset, repeat]
        assert row["error"] == "RuntimeError: bad copy"
        assert row["seed"] == attempt_seed(17, "p-a@10", repeat)
        assert row["carried"] is False
    assert all(row["error"] is None for row in env.attempts(tta=False).values())


def fails_at(env: Env, probe_id: str, *copies: str) -> Callable[[list[Message]], Message]:
    """The model fails when it is asked about a probe from one of these TTA copies."""
    agent = Agent()

    def reply(messages: list[Message]) -> Message:
        name, paused = env.world.restored
        if paused and name in copies and asked(messages) == question(probe_id):
            raise ModelError("down")
        return agent(messages)

    return reply


def test_nothing_is_carried_from_a_failed_attempt_until_it_succeeds(env: Env) -> None:
    env.run(fails_at(env, "p-a", "tta-1-60"))

    found = env.attempts(tta=True)
    assert set(found) == units() - {("p-a", 600, 0)}
    assert found["p-a", 60, 0]["error"] == "ModelError: down"
    # Unfinished, so every snapshot stays.
    assert (env.snapshot_root / "tta-1-60").is_dir()
    assert (env.snapshot_root / "3").is_dir()

    client = env.run()

    assert env.events("write", "pending", "snapshot", "quiesce") == []
    assert env.events("restore") == [("restore", ("tta-1-60", True))]
    assert len(client.calls) == 2
    found = env.attempts(tta=True)
    assert set(found) == units()
    assert found["p-a", 60, 0]["error"] is None
    assert found["p-a", 600, 0]["carried"] is True
    assert found["p-a", 600, 0]["answer_text"] == found["p-a", 60, 0]["answer_text"]
    assert had(found["p-a", 600, 0]["answer_text"]) == TWO
    assert not env.snapshot_root.exists()


# A second memory that cannot be had


@pytest.mark.parametrize("fault", ["make", "open"])
def test_without_a_second_memory_every_tta_attempt_gets_its_error(env: Env, fault: str) -> None:
    env.world.faults = {(fault, 2)}

    env.run(repeats=2)

    found = env.attempts(tta=True)
    # Also the offset 600, which would have been carried.
    assert set(found) == units(repeats=2)
    for (probe, offset, repeat), row in found.items():
        assert "RuntimeError: no more memories" in row["error"]
        assert row["seed"] == attempt_seed(17, f"{probe}@{offset}", repeat)
        assert row["carried"] is False
    exam = env.attempts(tta=False)
    assert len(exam) == 6
    assert {row["error"] for row in exam.values()} == {None}
    assert (env.snapshot_root / "tta-1-0").is_dir()

    env.world.faults = set()
    client = env.run(repeats=2)

    # Only the TTA attempts run again, from the copies of the first run.
    assert env.events("write", "pending", "snapshot", "quiesce") == []
    assert len(client.calls) == 12 * 2
    found = env.attempts(tta=True)
    assert set(found) == units(repeats=2)
    for (probe, offset, _), row in found.items():
        assert row["error"] is None
        assert had(row["answer_text"]) == HAVE[probe, offset]
    assert not env.snapshot_root.exists()


def test_a_missing_second_memory_leaves_the_successful_tta_attempts_alone(env: Env) -> None:
    broken = fails_at(env, "p-a", "tta-1-60")

    def exam_fails_too(messages: list[Message]) -> Message:
        if not env.world.restored[1] and asked(messages) == question("p-c"):
            raise ModelError("down")
        return broken(messages)

    env.run(exam_fails_too)
    before = env.attempts(tta=True)

    # The exam attempt of p-c needs the first memory, so the second one is for TTA.
    env.world.faults = {("make", 2)}
    env.run()

    found = env.attempts(tta=True)
    assert set(found) == units()
    for key, row in found.items():
        if key in (("p-a", 60, 0), ("p-a", 600, 0)):
            assert "RuntimeError: no more memories" in row["error"]
        else:
            assert row == before[key]
    exam = env.attempts(tta=False)
    assert {row["error"] for row in exam.values()} == {None}


# Evidence that is never delivered, or only after the question


@pytest.mark.parametrize("evidence", ["src-4", "src-8", "src-404"])
def test_evidence_that_is_not_delivered_gives_no_stop_and_no_attempt(
    env: Env, evidence: str
) -> None:
    # All probes are asked after src-1 (position 3), so src-4 and src-8 never arrive.
    table: dict[str, tuple[str | None, list[str]]] = {
        "p-a": ("src-1", ["src-2"]),
        "p-late": ("src-1", [evidence]),
    }

    env.run(probes=frozenset(table), table=table, keep=True)

    assert [detail[0] for _, detail in env.events("write")] == [
        ["src-7", "src-2"],
        ["src-9", "src-1"],
    ]
    assert [detail[0] for _, detail in env.events("snapshot")] == [
        "tta-1-0",
        "tta-1-10",
        "tta-1-60",
        "3",
    ]
    assert set(env.attempts(tta=True)) == {("p-a", offset, 0) for offset in OFFSETS}
    assert sorted(env.attempts(tta=False)) == [("p-a", -1, 0), ("p-late", -1, 0)]

    client = env.run(probes=frozenset(table), table=table)

    # The instance is finished: nothing runs again and its snapshots are deleted.
    assert client.calls == []
    assert env.world.log == []
    assert not env.snapshot_root.exists()


def test_a_resume_does_not_wait_for_a_probe_without_delivered_evidence(env: Env) -> None:
    table: dict[str, tuple[str | None, list[str]]] = {"p-late": ("src-1", ["src-4"])}
    agent = Agent()

    def reply(messages: list[Message]) -> Message:
        if asked(messages) == question("p-late"):
            raise ModelError("down")
        return agent(messages)

    env.run(reply, probes=frozenset(table), table=table)
    assert len(env.world.memories) == 1
    assert env.events("pending") == []

    client = env.run(probes=frozenset(table), table=table)

    assert env.events("write", "pending", "quiesce", "snapshot") == []
    assert env.events("restore") == [("restore", ("3", False))]
    assert len(env.world.memories) == 1
    assert len(client.calls) == 2
    assert env.attempts(tta=True) == {}
    assert not env.snapshot_root.exists()


def test_a_probe_asked_before_its_evidence_arrives_is_asked_at_the_offsets_too(env: Env) -> None:
    table: dict[str, tuple[str | None, list[str]]] = {
        "p-early": ("src-7", ["src-4"]),
        "p-end": (None, ["src-9"]),
    }

    env.run(probes=frozenset({"p-early"}), table=table)

    # src-7 is quiesced at 25. The stop after src-4 (position 4) starts there, with four items
    # done at 50, 75, 100 and 125.
    assert env.rows() == [(4, 0, 4, 0.0), (4, 10, 4, 0.0), (4, 60, 2, 0.0), (4, 600, 0, 0.0)]
    found = env.attempts(tta=True)
    assert {offset: had(row["answer_text"]) for (_, offset, _), row in found.items()} == {
        0: "src-7",
        10: "src-7",
        60: "src-7,src-2,src-9",
        600: "src-7,src-2,src-9,src-1,src-4",
    }
    assert had(env.attempts(tta=False)["p-early", -1, 0]["answer_text"]) == "src-7"


# Finishing and resuming


def test_the_snapshots_of_a_finished_instance_are_deleted_and_nothing_runs_again(
    env: Env,
) -> None:
    env.run(repeats=2)

    assert len(env.attempts(tta=True)) == 16
    assert not env.snapshot_root.exists()

    client = env.run(repeats=2)

    assert client.calls == []
    assert env.world.log == []


@pytest.mark.parametrize("gone", ["tta-1-60", "3"])
def test_a_lost_snapshot_that_is_needed_starts_the_instance_again(env: Env, gone: str) -> None:
    exam_fails = gone == "3"
    agent = Agent()

    def reply(messages: list[Message]) -> Message:
        name, paused = env.world.restored
        if asked(messages) == question("p-c" if exam_fails else "p-a"):
            if (name, paused) == (("3", False) if exam_fails else ("tta-1-60", True)):
                raise ModelError("down")
        return agent(messages)

    env.run(reply)
    shutil.rmtree(env.snapshot_root / gone)

    env.run(keep=True)

    assert len(env.events("write")) == 3
    # Everything was dropped, so all attempts were made again: 3 exam and 6 TTA.
    assert len(env.events("restore")) == 9
    assert len(env.rows()) == 6
    assert set(env.attempts(tta=True)) == units()
    assert all(row["error"] is None for row in env.attempts(tta=True).values())
    assert len(env.attempts(tta=False)) == 3


def test_snapshots_whose_attempts_are_done_are_not_needed(env: Env) -> None:
    agent = Agent()

    def reply(messages: list[Message]) -> Message:
        if asked(messages) == question("p-c"):
            raise ModelError("down")
        return agent(messages)

    env.run(reply)
    for copy in env.snapshot_root.glob("tta-*"):
        shutil.rmtree(copy)

    client = env.run()

    assert env.events("write", "pending", "snapshot", "quiesce") == []
    assert env.events("restore") == [("restore", ("3", False))]
    assert len(env.world.memories) == 1  # nothing to ask of a second one
    assert len(client.calls) == 2
    assert set(env.attempts(tta=True)) == units()
    assert not env.snapshot_root.exists()


def test_offsets_that_were_never_waited_for_need_no_snapshot_on_resume(env: Env) -> None:
    env.world.item_s = 5  # nothing is pending at 10, so 60 and 600 have no copy

    env.run(fails_at(env, "p-a", "tta-1-10"))

    # The attempt at 10 failed, so nothing is carried for the offsets after it.
    assert set(env.attempts(tta=True)) == units() - {("p-a", 60, 0), ("p-a", 600, 0)}

    client = env.run()

    assert env.events("write", "pending", "snapshot", "quiesce") == []
    assert env.events("restore") == [("restore", ("tta-1-10", True))]
    assert len(client.calls) == 2
    found = env.attempts(tta=True)
    assert set(found) == units()
    for offset in (60, 600):
        assert found["p-a", offset, 0]["carried"] is True
        assert found["p-a", offset, 0]["answer_text"] == found["p-a", 10, 0]["answer_text"]
    assert not env.snapshot_root.exists()


def test_exam_snapshots_alone_are_not_reused_if_tta_snapshots_are_unrecorded(env: Env) -> None:
    env.run(probes=frozenset(), keep=True)
    assert (env.snapshot_root / "5").is_dir()

    env.run(keep=True)

    assert len(env.events("write")) == 3
    assert len(env.rows()) == 6
    assert set(env.attempts(tta=True)) == units()
    assert len(env.attempts(tta=False)) == 3


# The real folder, which never has anything pending


def test_a_folder_never_waits_and_each_copy_holds_what_had_arrived(env: Env) -> None:
    def look(messages: list[Message]) -> Message:
        if messages[-1].role != "tool":
            return use(("glob", {"pattern": "**/*"}))
        return submit(messages[-1].content)

    env.run(look, make_memory=lambda: FolderMemory("raw", env.root / "work"))

    assert env.world.now == START
    assert env.rows() == [(1, 0, 0, 0.0), (3, 0, 0, 0.0)]
    found = env.attempts(tta=True)
    assert set(found) == units()
    for (probe, offset, _), row in found.items():
        arrived = IDS[:2] if probe == "p-a" else IDS[:4]
        assert {s for s in IDS if f"__{s}.md" in row["answer_text"]} == set(arrived)
        assert row["carried"] is (offset > 0)


# The memory section: the TTA attempts have a memory, and so a session, of their own


class NumberedMemory(SlowMemory):
    """Each memory gives its own section; the one numbered ``silent`` gives none."""

    silent = 0

    def prompt_section(self) -> str:
        if self.number == self.silent:
            raise RuntimeError("no words")
        return f"Notes, session {self.number}."


def test_the_section_of_the_memory_for_tta_is_stored_too(env: Env) -> None:
    env.run(make_memory=lambda: NumberedMemory(env.world))

    found = env.store.query("SELECT arm, text FROM memory_sections ORDER BY rowid")
    assert [(row["arm"], row["text"]) for row in found] == [
        (ARM, "Notes, session 1."),
        (ARM, "Notes, session 2."),
    ]


def test_a_tta_memory_that_gives_no_section_is_a_setup_failure(env: Env) -> None:
    class Silent(NumberedMemory):
        silent = 2

    env.run(make_memory=lambda: Silent(env.world))

    found = env.attempts(tta=True)
    assert set(found) == units()
    assert {row["error"] for row in found.values()} == {
        "memory setup failed: RuntimeError: no words"
    }
    assert {row["error"] for row in env.attempts(tta=False).values()} == {None}
