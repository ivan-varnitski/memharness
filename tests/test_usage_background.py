"""Tests for what a memory system spends by itself: the table usage_background and memh.qa."""

import json
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import pytest

import memh.qa
from memh.agent.answer import SUBMIT_ANSWER
from memh.agent.loop import AgentLoop
from memh.benchmarks.base import LoadedEpisode
from memh.config import Limits
from memh.memory.base import RunContext
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.qa import Delivery, QADeps, QAJob, run_qa_instance
from memh.schema import (
    Answer,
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
from memh.store import Attempt, Internalization, ResultStore
from memh.trace import TraceWriter

COLUMNS = {
    "benchmark",
    "instance_id",
    "arm",
    "phase",
    "position",
    "probe_id",
    "repeat",
    "tta_offset",
    "model",
    "tokens_in",
    "tokens_out",
    "calls",
    "wall_s",
    "gpu_s",
}

# A row without its benchmark, instance and arm, in this order.
Row = tuple[Any, ...]
ROW_FIELDS = (
    "phase",
    "position",
    "probe_id",
    "repeat",
    "tta_offset",
    "model",
    "tokens_in",
    "tokens_out",
    "calls",
    "wall_s",
    "gpu_s",
)


def usage_rows(store: ResultStore) -> list[dict[str, Any]]:
    return store.query("SELECT * FROM usage_background")


def as_rows(found: list[dict[str, Any]]) -> list[Row]:
    return sorted((tuple(row[name] for name in ROW_FIELDS) for row in found), key=repr)


def ordered(rows: list[Row]) -> list[Row]:
    return sorted(rows, key=repr)


# The store


def record(model: str, tokens_in: int, gpu_s: float | None = None) -> UsageRecord:
    return UsageRecord(
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_in + 1,
        calls=tokens_in + 2,
        wall_s=tokens_in / 8,
        gpu_s=gpu_s,
    )


def values(one: UsageRecord) -> Row:
    return (one.model, one.tokens_in, one.tokens_out, one.calls, one.wall_s, one.gpu_s)


def make_attempt(
    probe_id: str = "p1",
    *,
    instance_id: str = "lme-1",
    arm: str = "brain",
    repeat: int = 0,
    tta_offset: int = -1,
    error: str | None = None,
) -> Attempt:
    answer = Answer(status="answered", answer="blue", confidence=0.5)
    return Attempt(
        probe_id=probe_id,
        instance_id=instance_id,
        benchmark="lme",
        arm=arm,
        repeat=repeat,
        tta_offset=tta_offset,
        seed=7,
        answer=None if error else answer,
        error=error,
    )


def make_internalization(
    position: int = 0, *, instance_id: str = "lme-1", arm: str = "brain"
) -> Internalization:
    return Internalization(
        benchmark="lme",
        instance_id=instance_id,
        arm=arm,
        position=position,
        wall_ms=1.0,
        quiesce_ms=1.0,
        pending=0,
        snapshot_path=f"/snapshots/{position}",
    )


def test_usage_of_an_attempt_is_stored_under_its_key(tmp_path: Path) -> None:
    usage = [record("extract", 3, gpu_s=0.5), record("embed", 40)]
    with ResultStore(tmp_path) as store:
        store.add_attempt(make_attempt("p9", repeat=2, tta_offset=600), usage=usage)

        found = usage_rows(store)

    assert all(set(row) == COLUMNS for row in found)
    assert {(row["benchmark"], row["instance_id"], row["arm"]) for row in found} == {
        ("lme", "lme-1", "brain")
    }
    assert as_rows(found) == ordered(
        [("answer", None, "p9", 2, 600, *values(one)) for one in usage]
    )


def test_usage_of_an_internalization_is_stored_under_its_position(tmp_path: Path) -> None:
    usage = [record("extract", 3), record("embed", 40, gpu_s=2.25)]
    with ResultStore(tmp_path) as store:
        store.add_internalization(make_internalization(4), usage=usage)

        found = usage_rows(store)

    assert all(set(row) == COLUMNS for row in found)
    assert {(row["benchmark"], row["instance_id"], row["arm"]) for row in found} == {
        ("lme", "lme-1", "brain")
    }
    assert as_rows(found) == ordered(
        [("internalize", 4, None, None, None, *values(one)) for one in usage]
    )


def test_without_usage_there_are_no_rows(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_attempt(make_attempt())
        store.add_internalization(make_internalization())
        store.add_attempt(make_attempt("p2"), usage=[])
        store.add_internalization(make_internalization(1), usage=[])

        assert usage_rows(store) == []


def test_an_errored_attempt_takes_its_usage_with_it_when_replaced(tmp_path: Path) -> None:
    others = [
        make_attempt("p1", repeat=1),
        make_attempt("p1", arm="other"),
        make_attempt("p1", tta_offset=60),
        make_attempt("p2"),
    ]
    with ResultStore(tmp_path) as store:
        store.add_attempt(make_attempt("p1", error="boom"), usage=[record("extract", 1000)])
        for number, attempt in enumerate(others):
            store.add_attempt(attempt, usage=[record("extract", number)])
        store.add_internalization(make_internalization(), usage=[record("extract", 50)])

        store.add_attempt(make_attempt("p1"), usage=[record("embed", 7)])

        found = usage_rows(store)

    assert sorted(row["tokens_in"] for row in found) == [0, 1, 2, 3, 7, 50]


def test_a_refused_attempt_or_internalization_adds_no_usage(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_attempt(make_attempt(), usage=[record("extract", 1)])
        store.add_internalization(make_internalization(), usage=[record("extract", 2)])

        with pytest.raises(ValueError):
            store.add_attempt(make_attempt(), usage=[record("extract", 100)])
        with pytest.raises(ValueError):
            store.add_internalization(make_internalization(), usage=[record("extract", 200)])

        assert sorted(row["tokens_in"] for row in usage_rows(store)) == [1, 2]


def test_usage_that_cannot_be_written_takes_the_whole_write_with_it(tmp_path: Path) -> None:
    bad = UsageRecord.model_construct(
        model="extract", tokens_in="many", tokens_out=1, calls=1, wall_s=1.0, gpu_s=None
    )
    with ResultStore(tmp_path) as store:
        with pytest.raises(Exception, match="many"):
            store.add_attempt(make_attempt(), usage=[record("embed", 1), bad])
        with pytest.raises(Exception, match="many"):
            store.add_internalization(make_internalization(), usage=[record("embed", 2), bad])

        assert store.query("SELECT * FROM attempts") == []
        assert store.query("SELECT * FROM internalizations") == []
        assert usage_rows(store) == []


def test_drop_attempts_removes_the_usage_of_that_instance_and_arm(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_attempt(make_attempt("p1"), usage=[record("m", 1)])
        store.add_attempt(make_attempt("p2", error="boom"), usage=[record("m", 2)])
        store.add_internalization(make_internalization(), usage=[record("m", 3)])
        store.add_attempt(make_attempt("p1", arm="other"), usage=[record("m", 4)])
        store.add_internalization(make_internalization(arm="other"), usage=[record("m", 5)])
        store.add_attempt(make_attempt("q1", instance_id="lme-2"), usage=[record("m", 6)])
        store.add_internalization(make_internalization(instance_id="lme-2"), usage=[record("m", 7)])

        assert store.drop_attempts("lme-1", "brain") == 2

        assert sorted(row["tokens_in"] for row in usage_rows(store)) == [4, 5, 6, 7]


def test_drop_attempts_removes_internalization_usage_without_attempts(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_internalization(make_internalization(), usage=[record("m", 3)])

        assert store.drop_attempts("lme-1", "brain") == 0

        assert usage_rows(store) == []


def test_a_store_from_before_the_table_opens_and_gets_it(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_attempt(make_attempt("p1"))
    database = duckdb.connect(str(tmp_path / "results.duckdb"))
    database.execute("DROP TABLE IF EXISTS usage_background")
    database.close()

    with ResultStore(tmp_path) as store:
        tables = store.query("SELECT table_name FROM information_schema.tables")
        assert "usage_background" in {row["table_name"] for row in tables}
        assert usage_rows(store) == []
        store.add_attempt(make_attempt("p2"), usage=[record("m", 3)])

        assert [row["probe_id"] for row in usage_rows(store)] == ["p2"]
        assert len(store.query("SELECT * FROM attempts")) == 2


# The fake memory

# The model the agent uses is called "fake"; a memory may use one of the same name.
EXTRACT, EMBED, RERANK = "fake", "embed-model", "rerank-model"


class Meter:
    """A memory whose usage grows on ``write_sources``, on ``quiesce`` and on ``call``."""

    name = "meter"
    version = "1"

    def __init__(
        self,
        log: list[str],
        fails: Callable[["Meter"], bool],
        distorts: Callable[["Meter", list[UsageRecord]], list[UsageRecord]],
    ) -> None:
        self.log = log
        self.fails = fails
        self.distorts = distorts
        # model -> [tokens_in, tokens_out, calls, wall_s, gpu_s]
        self.totals: dict[str, list[Any]] = {}
        self.quiesces = 0
        self.restores = 0
        self.reads_since_restore = 0

    def _spend(
        self, model: str, tokens_in: int, tokens_out: int, wall_s: float, gpu_s: float | None = None
    ) -> None:
        total = self.totals.setdefault(model, [0, 0, 0, 0.0, None])
        total[0] += tokens_in
        total[1] += tokens_out
        total[2] += 1
        total[3] += wall_s
        if gpu_s is not None:
            total[4] = (total[4] or 0.0) + gpu_s

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        self.totals = {}

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="search", description="Search.", parameters={"type": "object"})]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        self.log.append("call")
        self._spend(RERANK, 30, 3, 0.5)
        self._spend(EMBED, 5, 0, 0.25, 0.125)
        return ToolResult(content="nothing", duration_ms=3.0)

    def prompt_section(self) -> str:
        return "Your memory can be searched."

    def context_injection(self, step: StepContext) -> list[Message]:
        return []

    def write_sources(self, sources: Sequence[Source]) -> None:
        self.log.append("write")
        for _ in sources:
            self._spend(EXTRACT, 100, 10, 0.5)

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        self.log.append("quiesce")
        self.quiesces += 1
        self._spend(EMBED, 7, 0, 0.25, 0.125)
        return QuiesceStatus(done=True, pending=0, waited_s=0.0)

    def pending(self) -> int:
        return 0

    def usage(self) -> list[UsageRecord]:
        self.log.append("usage")
        self.reads_since_restore += 1
        if self.fails(self):
            raise RuntimeError("meter broke")
        records = [
            UsageRecord(
                model=model,
                tokens_in=total[0],
                tokens_out=total[1],
                calls=total[2],
                wall_s=total[3],
                gpu_s=total[4],
            )
            for model, total in self.totals.items()
        ]
        return self.distorts(self, records)

    def snapshot(self, path: Path) -> None:
        self.log.append("snapshot")
        path.mkdir()
        (path / "totals.json").write_text(json.dumps(self.totals), encoding="utf-8")

    def restore(self, path: Path, pause_background: bool = False) -> None:
        self.log.append("restore")
        self.restores += 1
        self.reads_since_restore = 0
        self.totals = json.loads((path / "totals.json").read_text(encoding="utf-8"))

    def close(self) -> None:
        self.log.append("close")


# The job: five sources and three probes, asked after sources 0, 2 and 4.

# probe id -> (question, asked_after_source, searches the agent makes when asked)
PROBES: dict[str, tuple[str, str | None, int]] = {
    "probe-a": ("Which colour is the door?", None, 2),
    "probe-b": ("Who owns the boat?", "src-2", 1),
    "probe-c": ("When is the meeting?", "src-0", 0),
}


def make_loaded() -> LoadedEpisode:
    sources = [
        Source(
            source_id=f"src-{index}",
            instance_id="lme-u",
            platform="chat",
            participants=["ann"],
            content=f"Text number {index}.",
        )
        for index in range(5)
    ]
    probes = [
        Probe(
            probe_id=probe_id,
            instance_id="lme-u",
            question=question,
            asked_after_source=after,
            gold_answers=["gold"],
            answer_kind="short",
            category="single",
            trust_tags=[],
        )
        for probe_id, (question, after, _) in PROBES.items()
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance="lme-u", sources=sources, probes=probes),
        source_map={source.source_id: source.source_id for source in sources},
    )


def question_of(messages: Sequence[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def searches_then_answers(messages: list[Message]) -> Message:
    """Search once for each source; when asked, search as often as the probe says."""
    question = question_of(messages)
    done = sum(message.role == "tool" for message in messages)
    if question.startswith("New material arrived"):
        return say("ok") if done else use(("search", {}))
    wanted = next(searches for text, _, searches in PROBES.values() if text == question)
    if done < wanted:
        return use(("search", {}))
    args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


HARNESS = Delivery(harness_writes=True, agent_curates=False)


def never(memory: Meter) -> bool:
    return False


def faithful(memory: Meter, records: list[UsageRecord]) -> list[UsageRecord]:
    return records


def shrunk(how: str, records: list[UsageRecord]) -> list[UsageRecord]:
    """EMBED with a total lower than before, or not reported any more."""
    if how == "gone":
        return [one for one in records if one.model != EMBED]
    return [
        one.model_copy(update={"tokens_in": 0}) if one.model == EMBED else one for one in records
    ]


@dataclass
class Env:
    root: Path
    store: ResultStore
    traces: TraceWriter
    log: list[str] = field(default_factory=list)

    def run(
        self,
        reply: Callable[[list[Message]], Message] = searches_then_answers,
        *,
        delivery: Delivery = HARNESS,
        repeats: int = 2,
        fails: Callable[[Meter], bool] = never,
        distorts: Callable[[Meter, list[UsageRecord]], list[UsageRecord]] = faithful,
    ) -> FakeModel:
        self.log.clear()
        client = FakeModel(reply)
        job = QAJob(
            run_id="run-u",
            benchmark="lme",
            arm="brain",
            loaded=make_loaded(),
            repeats=repeats,
            seed=3,
            limits=Limits(),
            delivery=delivery,
        )
        deps = QADeps(
            store=self.store,
            client=client,
            traces=self.traces,
            snapshots_dir=self.root / "snapshots",
            make_memory=lambda: Meter(self.log, fails, distorts),
        )
        run_qa_instance(job, deps)
        return client

    def usage(self, phase: str) -> list[Row]:
        return as_rows([row for row in usage_rows(self.store) if row["phase"] == phase])

    def errors(self) -> dict[tuple[str, int], str | None]:
        found = self.store.query("SELECT * FROM attempts")
        return {(row["probe_id"], row["repeat"]): row["error"] for row in found}


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    with ResultStore(tmp_path / "store") as store:
        yield Env(root=tmp_path, store=store, traces=TraceWriter(tmp_path / "traces"))


def internalized(position: int, model: str, *spent: Any) -> Row:
    return ("internalize", position, None, None, None, model, *spent)


def answered(probe_id: str, repeat: int, model: str, *spent: Any) -> Row:
    return ("answer", None, probe_id, repeat, -1, model, *spent)


# The groups deliver 1, 2 and 2 sources. A source costs (100, 10, 1 call, 0.5 s) of EXTRACT and a
# quiesce (7, 0, 1 call, 0.25 s, 0.125 gpu s) of EMBED. EXTRACT never reports GPU time.
WRITTEN = ordered(
    [
        internalized(0, EXTRACT, 100, 10, 1, 0.5, None),
        internalized(0, EMBED, 7, 0, 1, 0.25, 0.125),
        internalized(2, EXTRACT, 200, 20, 2, 1.0, None),
        internalized(2, EMBED, 7, 0, 1, 0.25, 0.125),
        internalized(4, EXTRACT, 200, 20, 2, 1.0, None),
        internalized(4, EMBED, 7, 0, 1, 0.25, 0.125),
    ]
)


def answer_rows(probe_id: str, repeat: int) -> list[Row]:
    """A search costs (30, 3, 1, 0.5) of RERANK and (5, 0, 1, 0.25, 0.125) of EMBED."""
    n = PROBES[probe_id][2]
    if n == 0:
        return []
    return [
        answered(probe_id, repeat, RERANK, 30 * n, 3 * n, n, 0.5 * n, None),
        answered(probe_id, repeat, EMBED, 5 * n, 0, n, 0.25 * n, 0.125 * n),
    ]


def all_answer_rows(repeats: int = 2) -> list[Row]:
    return ordered(
        [row for probe in PROBES for repeat in range(repeats) for row in answer_rows(probe, repeat)]
    )


# memh.qa


def test_each_group_is_charged_what_it_added(env: Env) -> None:
    env.run()

    assert env.usage("internalize") == WRITTEN
    found = usage_rows(env.store)
    assert {(row["benchmark"], row["instance_id"], row["arm"]) for row in found} == {
        ("lme", "lme-u", "brain")
    }


def test_each_attempt_is_charged_only_what_it_added_to_its_snapshot(env: Env) -> None:
    env.run(repeats=3)

    # probe-c spends nothing, so it has no rows.
    assert env.usage("answer") == all_answer_rows(3)


def test_the_agents_own_work_while_curating_is_part_of_the_group(env: Env) -> None:
    env.run(delivery=Delivery(harness_writes=False, agent_curates=True), repeats=1)

    # One search for each source, then the quiesce. For n sources RERANK is (30n, 3n, n, 0.5n)
    # and EMBED (5n + 7, 0, n + 1, 0.25n + 0.25, 0.125n + 0.125).
    assert env.usage("internalize") == ordered(
        [
            internalized(0, RERANK, 30, 3, 1, 0.5, None),
            internalized(0, EMBED, 12, 0, 2, 0.5, 0.25),
            internalized(2, RERANK, 60, 6, 2, 1.0, None),
            internalized(2, EMBED, 17, 0, 3, 0.75, 0.375),
            internalized(4, RERANK, 60, 6, 2, 1.0, None),
            internalized(4, EMBED, 17, 0, 3, 0.75, 0.375),
        ]
    )
    # RERANK already has a total in the snapshots, which the attempts are not charged.
    assert env.usage("answer") == all_answer_rows(1)


def test_usage_is_read_after_quiesce_and_around_each_answer(env: Env) -> None:
    env.run(repeats=1)

    log = [name for name in env.log if name != "close"]
    first_restore = log.index("restore")
    delivery, answering = log[:first_restore], log[first_restore:]
    between = [name for name in delivery if name in {"quiesce", "usage", "snapshot"}]
    # A reading before the first quiesce is allowed.
    between = between[between.index("quiesce") :]
    assert between == ["quiesce", "usage", "snapshot"] * 3
    # The attempts in the order of their groups: probe-c, probe-b, probe-a.
    assert answering == [
        *["restore", "usage", "usage"],
        *["restore", "usage", "call", "usage"],
        *["restore", "usage", "call", "call", "usage"],
    ]


def test_the_memorys_usage_is_not_counted_for_the_agent(env: Env) -> None:
    client = env.run(repeats=1)

    # The memory did use models, one of them with the agent's model name.
    assert env.usage("internalize") == WRITTEN
    assert env.usage("answer") == all_answer_rows(1)
    calls = env.store.query("SELECT * FROM model_calls")
    assert len(calls) == len(client.calls) == 6  # (0 + 1) + (1 + 1) + (2 + 1)
    for attempt in env.store.query("SELECT * FROM attempts"):
        own = [call for call in calls if call["probe_id"] == attempt["probe_id"]]
        assert attempt["tokens_in"] == sum(call["tokens_in"] for call in own)
        assert attempt["tokens_out"] == sum(call["tokens_out"] for call in own)
    for row in env.store.internalizations("lme-u", "brain"):
        assert (row.tokens_in, row.tokens_out) == (0, 0)


def test_reading_usage_is_not_timed(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fake clock that only ``usage()`` moves."""
    now = [1000.0]

    def seconds() -> float:
        return now[0]

    for name in ("perf_counter", "monotonic", "time"):
        real = getattr(time, name)
        for attribute, value in list(vars(memh.qa).items()):
            if value is real:
                monkeypatch.setattr(memh.qa, attribute, seconds)
        monkeypatch.setattr(time, name, seconds)
    # The loop's clock was bound when it was defined.
    monkeypatch.setattr(AgentLoop.__init__, "__defaults__", (seconds,))
    spend = Meter.usage

    def slow_usage(memory: Meter) -> list[UsageRecord]:
        now[0] += 1000
        return spend(memory)

    monkeypatch.setattr(Meter, "usage", slow_usage)

    env.run(repeats=1)

    assert env.usage("internalize") == WRITTEN
    assert env.usage("answer") == all_answer_rows(1)
    for one in env.store.internalizations("lme-u", "brain"):
        assert (one.wall_ms, one.quiesce_ms) == (0, 0)
    attempts = env.store.query("SELECT * FROM attempts")
    assert len(attempts) == 3
    for row in attempts:
        assert row["wall_ms"] == 0
        assert row["memory_tool_ms"] == 3.0 * PROBES[row["probe_id"]][2]


def fails_on(question: str) -> Callable[[list[Message]], Message]:
    """Raise once the searches of this question are done, so that usage has grown."""

    def reply(messages: list[Message]) -> Message:
        message = searches_then_answers(messages)
        searched = message.tool_calls and message.tool_calls[0].name == SUBMIT_ANSWER.name
        if searched and question_of(messages) == question:
            raise ModelError("down")
        return message

    return reply


def test_an_attempt_that_ends_with_an_error_stores_no_usage(env: Env) -> None:
    env.run(fails_on(PROBES["probe-b"][0]))

    errors = env.errors()
    assert [errors["probe-b", repeat] for repeat in range(2)] == ["ModelError: down"] * 2
    expected = [row for row in all_answer_rows() if row[2] != "probe-b"]
    assert env.usage("answer") == expected
    assert env.usage("internalize") == WRITTEN


@pytest.mark.parametrize("read", [1, 2])
def test_a_failing_usage_while_answering_is_the_attempts_error(env: Env, read: int) -> None:
    # The first reading after the second restore, or the one after the agent has finished.
    env.run(fails=lambda memory: memory.restores == 2 and memory.reads_since_restore == read)

    errors = env.errors()
    assert len(errors) == 6
    failed = [unit for unit, error in errors.items() if error is not None]
    assert len(failed) == 1
    assert errors[failed[0]] == "RuntimeError: meter broke"
    probe_id, repeat = failed[0]
    lost = answer_rows(probe_id, repeat)
    assert env.usage("answer") == [row for row in all_answer_rows() if row not in lost]


def breaks_in_the_second_group(memory: Meter) -> bool:
    return memory.quiesces == 2 and memory.restores == 0


def test_a_failing_usage_while_internalizing_is_a_setup_failure(env: Env) -> None:
    client = env.run(fails=breaks_in_the_second_group)

    errors = env.errors()
    assert len(errors) == 6
    assert set(errors.values()) == {"memory setup failed: RuntimeError: meter broke"}
    assert client.calls == []
    assert env.log.count("close") == 1
    assert [row.position for row in env.store.internalizations("lme-u", "brain")] == [0]
    assert as_rows(usage_rows(env.store)) == [row for row in WRITTEN if row[1] == 0]


@pytest.mark.parametrize("how", ["lower", "gone"])
def test_totals_that_shrink_while_internalizing_are_a_setup_failure(env: Env, how: str) -> None:
    def distorts(memory: Meter, records: list[UsageRecord]) -> list[UsageRecord]:
        return shrunk(how, records) if breaks_in_the_second_group(memory) else records

    client = env.run(distorts=distorts)

    errors = env.errors()
    assert len(errors) == 6
    for error in errors.values():
        assert error is not None
        assert error.startswith("memory setup failed: ValueError: ")
        assert EMBED in error
    assert client.calls == []
    assert env.log.count("close") == 1
    assert [row.position for row in env.store.internalizations("lme-u", "brain")] == [0]
    assert as_rows(usage_rows(env.store)) == [row for row in WRITTEN if row[1] == 0]


@pytest.mark.parametrize("how", ["lower", "gone"])
def test_totals_that_shrink_while_answering_are_the_attempts_error(env: Env, how: str) -> None:
    def distorts(memory: Meter, records: list[UsageRecord]) -> list[UsageRecord]:
        # The reading after the agent has finished, for the second attempt.
        second = memory.restores == 2 and memory.reads_since_restore == 2
        return shrunk(how, records) if second else records

    env.run(distorts=distorts)

    errors = env.errors()
    assert len(errors) == 6
    failed = [unit for unit, error in errors.items() if error is not None]
    assert len(failed) == 1
    error = errors[failed[0]]
    assert error is not None
    assert error.startswith("ValueError: ")
    assert EMBED in error
    probe_id, repeat = failed[0]
    lost = answer_rows(probe_id, repeat)
    assert env.usage("answer") == [row for row in all_answer_rows() if row not in lost]


def test_a_usage_list_that_is_changed_in_place_is_counted_the_same(env: Env) -> None:
    shared: list[UsageRecord] = []

    def same_list(memory: Meter, records: list[UsageRecord]) -> list[UsageRecord]:
        shared[:] = records
        return shared

    env.run(distorts=same_list)

    assert set(env.errors().values()) == {None}
    assert env.usage("internalize") == WRITTEN
    assert env.usage("answer") == all_answer_rows()


def test_internalizing_again_replaces_the_usage(env: Env) -> None:
    env.run(fails=breaks_in_the_second_group)

    env.run()

    assert env.usage("internalize") == WRITTEN
    assert env.usage("answer") == all_answer_rows()


@pytest.mark.parametrize("snapshots_lost", [False, True])
def test_a_resume_does_not_count_anything_twice(env: Env, snapshots_lost: bool) -> None:
    env.run(fails_on(PROBES["probe-a"][0]))
    if snapshots_lost:
        shutil.rmtree(env.root / "snapshots")

    env.run()

    assert ("write" in env.log) is snapshots_lost
    assert set(env.errors().values()) == {None}
    assert env.usage("internalize") == WRITTEN
    assert env.usage("answer") == all_answer_rows()
