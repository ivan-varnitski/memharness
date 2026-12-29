"""Tests for the events and the stop points of grading."""

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memh.benchmarks.base import UnknownBenchmarkError
from memh.benchmarks.native import NativeProtocol, NativeScore, get_native, register_native
from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.judge.base import JudgeError
from memh.judge.grading import grade_run
from memh.judge.native import grade_native
from memh.models.base import ModelClient
from memh.models.fake import FakeModel, say
from memh.schema import Answer, Judgment, Probe
from memh.scoring.envs import trust_table
from memh.scoring.table import value
from memh.store import Attempt, ResultStore, RunMeta
from memh.trace import Recorder, TraceWriter

BENCH = "t1107-grade"
NATIVE = "t1107-native"
ARM = "folder-raw"
INSTANCE = "i1"
ASKED = {"kind", "benchmark", "instance", "arm", "probe", "repeat"}

# probe -> the (status, label) of each repeat. The judge below takes the label from the answer.
# accuracy: p1 2, p2 1, p3 0, p4 1, p5 0 = 4 of 10.
# false statements: p2 1, p5 2 = 3; not abstained: p1, p2, p3, p5 with 2 each = 8.
LABELS = {
    "p1": [("answered", "correct"), ("answered", "correct")],
    "p2": [("answered", "incorrect"), ("answered", "correct")],
    "p3": [("answered", "partial"), ("answered", "partial")],
    "p4": [("abstained", "abstained_ok"), ("abstained", "abstained_bad")],
    "p5": [("answered", "hallucinated_premise"), ("answered", "incorrect")],
    "p6": [("answered", "fail"), ("answered", "fail")],
}
CELLS = {
    "correct": ([1, 1], [0, 1]),
    "incorrect": ([0, 1], [1, 1]),
    "partial": ([0, 1], [0, 1]),
    "abstained_ok": ([1, 1], [0, 0]),
    "abstained_bad": ([0, 1], [0, 0]),
    "hallucinated_premise": ([0, 1], [1, 1]),
}


class Sink:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.seen: Callable[[dict[str, Any]], None] = lambda event: None

    def write(self, kind: str, **fields: Any) -> None:
        event = json.loads(json.dumps({"kind": kind, **fields}))
        self.events.append(event)
        self.seen(event)


class FakeJudge:
    """Labels an answer with its text; `before` sees each call."""

    def __init__(self) -> None:
        self.calls = 0
        self.before: Callable[[Probe], None] = lambda probe: None

    def grade(self, benchmark: str, probe: Probe, answer: Answer, recorder: Recorder) -> Judgment:
        self.calls += 1
        self.before(probe)
        if answer.answer == "fail":
            raise JudgeError("the judge talked nonsense")
        return Judgment(label=answer.answer, rationale="r", method="llm")  # type: ignore[arg-type]


def make_config() -> RunConfig:
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model="judge")
    return RunConfig(
        run_name="grading",
        models=Models(agent=endpoint.model_copy(update={"model": "agent"}), judge=endpoint),
        arms=[FolderArm(type="folder", variant="raw")],
        benchmarks={BENCH: {}},
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "run") as made:
        created = datetime(2026, 3, 1, 12, tzinfo=UTC)
        made.begin_run(
            make_config(), RunMeta(run_id="r", created_at=created, harness_version="0.1.0")
        )
        yield made


@pytest.fixture
def traces(tmp_path: Path) -> TraceWriter:
    return TraceWriter(tmp_path / "run" / "traces")


def fill(
    store: ResultStore,
    labels: dict[str, list[tuple[str, str]]],
    benchmark: str = BENCH,
    protocol: Any = "trust",
    offset: int = -1,
) -> None:
    probes = [
        Probe(
            probe_id=name,
            instance_id=INSTANCE,
            question=f"What is {name}?",
            gold_answers=["gold"],
            answer_kind="short",
            category="single",
            trust_tags=[],
        )
        for name in labels
    ]
    if offset == -1:
        store.add_instance(benchmark, INSTANCE, probes, {}, protocol=protocol)
    for name, repeats in labels.items():
        for repeat, (status, text) in enumerate(repeats):
            answer = Answer(status=status, answer=text, confidence=0.5)  # type: ignore[arg-type]
            store.add_attempt(
                Attempt(
                    probe_id=name,
                    instance_id=INSTANCE,
                    benchmark=benchmark,
                    arm=ARM,
                    repeat=repeat,
                    tta_offset=offset,
                    seed=1,
                    answer=answer,
                )
            )


def judgment_keys(store: ResultStore) -> set[tuple[str, int, int]]:
    rows = store.query("SELECT * FROM judgments")
    return {(row["probe_id"], row["repeat"], row["tta_offset"]) for row in rows}


def test_each_answer_is_announced_judged_and_reported(
    store: ResultStore, traces: TraceWriter
) -> None:
    fill(store, LABELS)
    sink, judge = Sink(), FakeJudge()

    def announced(probe: Probe) -> None:
        assert sink.events[-1]["kind"] == "judge_started"
        assert sink.events[-1]["probe"] == probe.probe_id

    def stored(event: dict[str, Any]) -> None:
        if event["kind"] == "judged":
            assert (event["probe"], event["repeat"], -1) in judgment_keys(store)

    judge.before, sink.seen = announced, stored

    grade_run(store, traces, judge, "judge", events=sink)  # type: ignore[arg-type]

    assert [event["kind"] for event in sink.events] == ["judge_started", "judged"] * 12
    for started, judged in zip(sink.events[::2], sink.events[1::2], strict=True):
        assert set(started) == ASKED
        assert set(judged) == ASKED | {"label", "cells"}
        assert (judged["benchmark"], judged["instance"], judged["arm"]) == (BENCH, INSTANCE, ARM)
        assert (started["probe"], started["repeat"]) == (judged["probe"], judged["repeat"])
        label = LABELS[judged["probe"]][judged["repeat"]][1]
        if label == "fail":
            assert (judged["label"], judged["cells"]) == (None, None)
        else:
            accuracy, false_rate = CELLS[label]
            assert judged["label"] == label
            assert judged["cells"] == {"accuracy": accuracy, "false_statement_rate": false_rate}
    assert "nonsense" not in json.dumps(sink.events)


def test_the_sums_of_the_cells_are_the_numbers_of_the_report(
    store: ResultStore, traces: TraceWriter
) -> None:
    fill(store, LABELS)
    sink = Sink()

    grade_run(store, traces, FakeJudge(), "judge", concurrency=3, events=sink)  # type: ignore[arg-type]

    cells = [event["cells"] for event in sink.events if event.get("cells")]
    assert len(cells) == 10
    table = trust_table(store, ARM)
    for metric, expected in (("accuracy", 4 / 10), ("false_statement_rate", 3 / 8)):
        num = sum(one[metric][0] for one in cells)
        den = sum(one[metric][1] for one in cells)
        assert num / den == pytest.approx(expected)
        assert value(table, metric) == pytest.approx(expected)


def test_tta_answers_are_graded_without_events(store: ResultStore, traces: TraceWriter) -> None:
    labels = {"p1": [("answered", "correct")]}
    fill(store, labels)
    fill(store, labels, offset=0)
    fill(store, labels, offset=60)
    sink, checks = Sink(), []

    grade_run(
        store,
        traces,
        FakeJudge(),  # type: ignore[arg-type]
        "judge",
        events=sink,
        before_each=lambda: checks.append(None),
    )

    assert judgment_keys(store) == {("p1", 0, -1), ("p1", 0, 0), ("p1", 0, 60)}
    assert [event["kind"] for event in sink.events] == ["judge_started", "judged"]
    assert len(checks) == 3


class Halt(Exception):
    pass


def test_what_the_check_before_an_answer_raises_ends_the_grading(
    store: ResultStore, traces: TraceWriter
) -> None:
    fill(store, LABELS)
    judge, checks = FakeJudge(), []

    def check() -> None:
        checks.append(None)
        if len(checks) == 3:
            raise Halt

    with pytest.raises(Halt):
        grade_run(store, traces, judge, "judge", before_each=check)  # type: ignore[arg-type]

    assert judge.calls == 2
    assert len(judgment_keys(store)) == 2


def _score(probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder) -> NativeScore:
    judge.chat([say(answer.answer)], [], seed=0)
    return NativeScore(values={"one": 1.0}, prompt_hash="h")


def test_native_scoring_is_stopped_by_the_check(store: ResultStore, traces: TraceWriter) -> None:
    try:
        get_native(NATIVE)
    except UnknownBenchmarkError:
        register_native(NativeProtocol(NATIVE, "Be brief.", _score))
    fill(store, {name: LABELS[name] for name in ("p1", "p2")}, NATIVE, "native")
    client = FakeModel(lambda messages: say("ok"), model="judge")
    checks: list[None] = []

    def check() -> None:
        checks.append(None)
        if len(checks) == 2:
            raise Halt

    with pytest.raises(Halt):
        grade_native(store, traces, client, before_each=check)

    assert len(client.calls) == 1
    assert len(store.query("SELECT * FROM native_scores")) == 1
    summary = grade_native(store, traces, client, before_each=lambda: checks.append(None))
    assert (summary.judged, summary.failed) == (3, 0)
    assert len(checks) == 5  # 2 above, then one for each of the 3 answers left
