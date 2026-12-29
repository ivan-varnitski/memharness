"""Tests for the events that a QA job writes."""

import dataclasses
import json
import shutil
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import LoadedEpisode
from memh.config import Limits
from memh.events import NoEvents
from memh.memory.folder import FolderMemory
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.qa import Delivery, QADeps, QAJob, run_qa_instance
from memh.schema import Message, Probe, QAEpisode, Source
from memh.store import ResultStore
from memh.trace import TraceWriter

ARM = "folder-raw"
INSTANCE = "lme-q1"
SOURCE_IDS = ["src-7", "src-2", "src-9", "src-1"]
# probe -> (question, asked after). p-b is asked after the second source, the others at the end.
PROBES: dict[str, tuple[str, str | None]] = {
    "p-a": ("Which colour is the door?", None),
    "p-b": ("Who owns the boat?", "src-2"),
    "p-c": ("When is the meeting?", None),
}
EVIDENCE = {"p-a": "src-9", "p-b": "src-7", "p-c": "src-1"}
UNITS = {(probe, repeat) for probe in PROBES for repeat in range(2)}
CURATES = Delivery(harness_writes=False, agent_curates=True)
BOTH = Delivery(harness_writes=True, agent_curates=True)
WHO = {"kind", "benchmark", "instance", "arm"}
ASKED = WHO | {"probe", "repeat"}
ANSWERED = ASKED | {"tokens", "turns", "seconds", "error"}


class Sink:
    """Keeps the events as they would come back from the file; `seen` looks at each at once."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.seen: Callable[[dict[str, Any]], None] = lambda event: None

    def write(self, kind: str, **fields: Any) -> None:
        event = json.loads(json.dumps({"kind": kind, **fields}))
        self.events.append(event)
        self.seen(event)

    def of(self, *kinds: str) -> list[dict[str, Any]]:
        return [event for event in self.events if event["kind"] in kinds]


def loaded() -> LoadedEpisode:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sources = [
        Source(
            source_id=source_id,
            instance_id=INSTANCE,
            timestamp=start + timedelta(days=index),
            platform="chat",
            participants=["ann"],
            content=f"Text of {source_id}.",
        )
        for index, source_id in enumerate(SOURCE_IDS)
    ]
    probes = [
        Probe(
            probe_id=probe_id,
            instance_id=INSTANCE,
            question=question,
            asked_after_source=after,
            gold_answers=["gold"],
            answer_kind="short",
            category="single",
            trust_tags=[],
            evidence_source_ids=[EVIDENCE[probe_id]],
        )
        for probe_id, (question, after) in PROBES.items()
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=INSTANCE, sources=sources, probes=probes),
        source_map={source_id: f"dataset-{source_id}" for source_id in SOURCE_IDS},
    )


def question_of(messages: list[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def submit() -> Message:
    args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def agent(messages: list[Message]) -> Message:
    """Saves what arrives; looks once before it answers about the door."""
    question = question_of(messages)
    if question.startswith("New material arrived"):
        return say("saved")
    if question == PROBES["p-a"][0] and messages[-1].role == "user":
        return use(("glob", {"pattern": "**/*"}))
    return submit()


def failing_on(probe: str) -> Callable[[list[Message]], Message]:
    def reply(messages: list[Message]) -> Message:
        if question_of(messages) == PROBES[probe][0]:
            raise ModelError("agent unreachable")
        return agent(messages)

    return reply


class Bench:
    def __init__(self, root: Path, store: ResultStore) -> None:
        self.root = root
        self.store = store
        self.snapshots = root / "snapshots"
        self.made = 0

    def run(
        self,
        reply: Callable[[list[Message]], Message] = agent,
        *,
        sink: Sink | None = None,
        broken_memory: set[int] | None = None,
        **changes: Any,
    ) -> Sink:
        """Run the job; `broken_memory` numbers the memories of this run that cannot be made."""
        sink = sink or Sink()
        self.made = 0

        def make_memory() -> FolderMemory:
            self.made += 1
            if self.made in (broken_memory or set()):
                raise RuntimeError("no memory today")
            return FolderMemory("raw", self.root / "work")

        values: dict[str, Any] = {
            "run_id": "run-1",
            "benchmark": "lme",
            "arm": ARM,
            "loaded": loaded(),
            "repeats": 2,
            "seed": 11,
            "limits": Limits(),
        }
        deps = QADeps(
            store=self.store,
            client=FakeModel(reply),
            traces=TraceWriter(self.root / "traces"),
            snapshots_dir=self.snapshots,
            make_memory=make_memory,
            clock=lambda: 0.0,
            sleep=lambda seconds: None,
            events=sink,
        )
        run_qa_instance(QAJob(**(values | changes)), deps)
        return sink

    def rows(self, offset: int = -1) -> dict[tuple[str, int], dict[str, Any]]:
        found = self.store.query("SELECT * FROM attempts WHERE tta_offset = ?", [offset])
        return {(row["probe_id"], row["repeat"]): row for row in found}


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Bench]:
    with ResultStore(tmp_path / "store") as store:
        yield Bench(tmp_path, store)


def units_of(events: list[dict[str, Any]]) -> list[tuple[str, int]]:
    return [(event["probe"], event["repeat"]) for event in events]


def assert_answers_match_the_store(bench: Bench, sink: Sink) -> None:
    rows = bench.rows()
    for event in sink.of("answered"):
        assert set(event) == ANSWERED
        assert (event["benchmark"], event["instance"], event["arm"]) == ("lme", INSTANCE, ARM)
        row = rows[event["probe"], event["repeat"]]
        assert event["tokens"] == row["tokens_in"] + row["tokens_out"]
        assert event["turns"] == row["turns"]
        assert event["seconds"] == pytest.approx(row["wall_ms"] / 1000)
        assert event["error"] is (row["error"] is not None)


def test_the_events_of_the_dependencies_are_off_by_default() -> None:
    events, live = dataclasses.fields(QADeps)[-2:]

    assert (events.name, live.name) == ("events", "live")
    assert isinstance(events.default, NoEvents)


def test_each_exam_attempt_is_started_and_answered(bench: Bench) -> None:
    sink = Sink()
    stored_when_answered: list[bool] = []

    def look(event: dict[str, Any]) -> None:
        if event["kind"] == "answered":
            stored_when_answered.append((event["probe"], event["repeat"]) in bench.rows())

    sink.seen = look

    bench.run(sink=sink)

    attempts = sink.of("answer_started", "answered")
    assert [event["kind"] for event in attempts] == ["answer_started", "answered"] * 6
    for started, answered in zip(attempts[::2], attempts[1::2], strict=True):
        assert set(started) == ASKED
        assert units_of([started]) == units_of([answered])
    assert set(units_of(sink.of("answered"))) == UNITS
    assert stored_when_answered == [True] * 6
    assert_answers_match_the_store(bench, sink)
    turns = {(event["probe"], event["turns"]) for event in sink.of("answered")}
    assert turns == {("p-a", 2), ("p-b", 1), ("p-c", 1)}
    assert all(event["tokens"] > 0 and event["error"] is False for event in sink.of("answered"))
    # The harness writes the raw folder: no agent reads anything.
    assert sink.of("reading") == []


def test_an_attempt_is_announced_before_the_model_is_asked(bench: Bench) -> None:
    sink = Sink()
    last: list[tuple[str, str]] = []

    def reply(messages: list[Message]) -> Message:
        event = sink.events[-1]
        assert PROBES[event["probe"]][0] == question_of(messages)
        last.append((event["kind"], event["probe"]))
        return agent(messages)

    bench.run(reply, sink=sink)

    assert len(last) == 8  # two calls for each repeat of p-a, one for the others
    assert {kind for kind, _ in last} == {"answer_started"}


@pytest.mark.parametrize("delivery", [CURATES, BOTH], ids=["curated", "curated+raw"])
def test_an_agent_that_reads_reports_each_source_before_it_gets_it(
    bench: Bench, delivery: Delivery
) -> None:
    sink = Sink()
    given: list[tuple[str, int]] = []

    def reply(messages: list[Message]) -> Message:
        if question_of(messages).startswith("New material arrived"):
            event = sink.events[-1]
            assert event["kind"] == "reading"
            assert f"Text of {event['source']}." in question_of(messages)
            given.append((event["source"], event["position"]))
        return agent(messages)

    bench.run(reply, sink=sink, delivery=delivery)

    assert given == [("src-7", 1), ("src-2", 2), ("src-9", 3), ("src-1", 4)]
    reading = sink.of("reading")
    assert len(reading) == 4
    for event in reading:
        assert set(event) == WHO | {"source", "position", "of"}
        assert (event["benchmark"], event["instance"], event["arm"]) == ("lme", INSTANCE, ARM)
        assert event["of"] == 4
    # All is read before the first probe is asked at the end; p-b comes after two sources.
    kinds = [event["kind"] for event in sink.of("reading", "answer_started")]
    assert kinds == ["reading"] * 4 + ["answer_started"] * 6


def test_the_number_of_sources_is_that_of_the_episode(bench: Bench) -> None:
    episode = loaded().episode
    only_early = QAEpisode(
        instance=INSTANCE, sources=episode.sources, probes=[episode.probes[1]]
    )  # p-b, asked after the second source

    sink = bench.run(
        loaded=LoadedEpisode(episode=only_early, source_map=loaded().source_map), delivery=CURATES
    )

    assert [(event["position"], event["of"]) for event in sink.of("reading")] == [(1, 4), (2, 4)]


def test_a_failed_attempt_is_answered_with_an_error(bench: Bench) -> None:
    sink = bench.run(failing_on("p-b"))

    assert len(sink.of("answer_started")) == 6
    errors = {(event["probe"], event["repeat"]): event["error"] for event in sink.of("answered")}
    assert errors == {(probe, repeat): probe == "p-b" for probe, repeat in UNITS}
    assert_answers_match_the_store(bench, sink)
    assert "unreachable" not in json.dumps(sink.events)


def test_a_memory_that_cannot_be_made_answers_every_attempt_with_an_error(bench: Bench) -> None:
    sink = bench.run(broken_memory={1}, delivery=CURATES)

    assert sink.of("answer_started", "reading") == []
    answered = sink.of("answered")
    assert sorted(units_of(answered)) == sorted(UNITS)
    assert all(event["error"] is True for event in answered)
    assert_answers_match_the_store(bench, sink)
    assert "today" not in json.dumps(sink.events)


def test_a_delivery_that_fails_answers_every_attempt_with_an_error(bench: Bench) -> None:
    def reply(messages: list[Message]) -> Message:
        if "Text of src-2." in question_of(messages):
            raise ModelError("agent unreachable")
        return agent(messages)

    sink = bench.run(reply, delivery=CURATES)

    assert [event["position"] for event in sink.of("reading")] == [1, 2]
    assert sink.of("answer_started") == []
    assert sorted(units_of(sink.of("answered"))) == sorted(UNITS)
    assert all(event["error"] is True for event in sink.of("answered"))


def test_a_resume_from_the_snapshots_drops_and_reads_nothing(bench: Bench) -> None:
    bench.run(failing_on("p-b"), delivery=CURATES)

    sink = bench.run(delivery=CURATES)

    assert sink.of("dropped", "reading") == []
    assert sorted(units_of(sink.of("answer_started"))) == [("p-b", 0), ("p-b", 1)]
    assert sorted(units_of(sink.of("answered"))) == [("p-b", 0), ("p-b", 1)]
    assert all(event["error"] is False for event in sink.of("answered"))


def test_a_resume_without_snapshots_voids_the_earlier_answers(bench: Bench) -> None:
    bench.run(failing_on("p-b"), delivery=CURATES)
    shutil.rmtree(bench.snapshots)

    sink = bench.run(delivery=CURATES)

    (dropped,) = sink.of("dropped")
    assert dropped == {"kind": "dropped", "benchmark": "lme", "instance": INSTANCE, "arm": ARM}
    assert sink.events[0] == dropped
    assert [event["position"] for event in sink.of("reading")] == [1, 2, 3, 4]
    assert sorted(units_of(sink.of("answered"))) == sorted(UNITS)


def test_a_native_instance_writes_the_same_events(bench: Bench) -> None:
    sink = bench.run(delivery=CURATES, protocol="native", task_section="Be brief.")

    assert len(sink.of("reading")) == 4
    assert sorted(units_of(sink.of("answer_started"))) == sorted(UNITS)
    assert_answers_match_the_store(bench, sink)
    assert sink.of("judged", "judge_started") == []


@pytest.mark.parametrize("delivery", [Delivery(True, False), CURATES], ids=["raw", "curated"])
def test_tta_attempts_write_nothing(bench: Bench, delivery: Delivery) -> None:
    sink = bench.run(delivery=delivery, tta_probes=frozenset({"p-a", "p-b"}), tta_offsets=(0, 60))

    assert set(bench.rows(0)) == {(probe, repeat) for probe in ("p-a", "p-b") for repeat in (0, 1)}
    assert len(bench.rows(60)) == 4
    assert len(sink.of("answer_started")) == 6
    assert sorted(units_of(sink.of("answered"))) == sorted(UNITS)
    positions = [event["position"] for event in sink.of("reading")]
    assert positions == ([1, 2, 3, 4] if delivery.agent_curates else [])


def test_failed_tta_attempts_write_nothing(bench: Bench) -> None:
    # The second memory is the one for the TTA copies.
    sink = bench.run(tta_probes=frozenset({"p-a"}), tta_offsets=(0,), broken_memory={2})

    assert [row["error"] is not None for row in bench.rows(0).values()] == [True, True]
    assert sorted(units_of(sink.of("answered"))) == sorted(UNITS)
    assert all(event["error"] is False for event in sink.of("answered"))
