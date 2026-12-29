"""Tests for memh.judge.grading: every ungraded answer of a store gets one stored judgment."""

import json
import threading
from collections.abc import Callable, Iterator
from dataclasses import FrozenInstanceError, dataclass, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.judge.base import Judge, JudgeError
from memh.judge.grading import GradingSummary, grade_run
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say
from memh.schema import Answer, ConflictSpec, Judgment, Message, Probe
from memh.store import Attempt, ResultStore, RunMeta, UnitKey
from memh.trace import Recorder, TraceWriter, prompt_sha256

ALPHA, BETA = "grade-alpha", "grade-beta"
JUDGE_MODEL = "judge-model-under-test"
ARM, OTHER_ARM = "folder-raw", "other-mem"
TIMEOUT = 5.0


def make_config() -> RunConfig:
    agent = ModelEndpoint(base_url="http://model.invalid/v1", model="agent-model")
    judge = ModelEndpoint(base_url="http://model.invalid/v1", model=JUDGE_MODEL)
    return RunConfig(
        run_name="grading",
        models=Models(agent=agent, judge=judge),
        arms=[
            FolderArm(type="folder", variant="raw"),
            ExternalArm(type="external", name=OTHER_ARM, mcp="stdio:x", control="http://x.invalid"),
        ],
        benchmarks={ALPHA: {}, BETA: {}},
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "run") as made:
        made.begin_run(
            make_config(),
            RunMeta(
                run_id="grading-20260301T120000",
                created_at=datetime(2026, 3, 1, 12, tzinfo=UTC),
                harness_version="0.1.0",
            ),
        )
        yield made


@pytest.fixture
def traces(tmp_path: Path) -> TraceWriter:
    return TraceWriter(tmp_path / "run" / "traces")


def instance_of(benchmark: str) -> str:
    return f"{benchmark}-i1"


def make_probe(name: str, benchmark: str = ALPHA, **changes: Any) -> Probe:
    values: dict[str, Any] = {
        "probe_id": name,
        "instance_id": instance_of(benchmark),
        "question": f"What is {name}?",
        "gold_answers": [f"gold of {name}"],
        "answer_kind": "short",
        "category": "single",
        "trust_tags": [],
    }
    return Probe(**(values | changes))


def add_probes(store: ResultStore, *names: str, benchmark: str = ALPHA) -> None:
    probes = [make_probe(name, benchmark) for name in names]
    store.add_instance(benchmark, instance_of(benchmark), probes, {"src-0001": "d1"})


def make_answer(text: str, **changes: Any) -> Answer:
    values: dict[str, Any] = {"status": "answered", "answer": text, "confidence": 0.5}
    return Answer(**(values | changes))


def add_attempt(
    store: ResultStore,
    probe: str,
    *,
    text: str | None = None,
    benchmark: str = ALPHA,
    arm: str = ARM,
    repeat: int = 0,
    tta_offset: int = -1,
    error: str | None = None,
    answer: Answer | None = None,
) -> UnitKey:
    if answer is None and text is not None:
        answer = make_answer(text)
    attempt = Attempt(
        probe_id=probe,
        instance_id=instance_of(benchmark),
        benchmark=benchmark,
        arm=arm,
        repeat=repeat,
        tta_offset=tta_offset,
        seed=1,
        answer=answer,
        error=error,
    )
    store.add_attempt(attempt)
    return attempt.key()


def judgments(store: ResultStore) -> dict[UnitKey, dict[str, Any]]:
    found = store.query("SELECT * FROM judgments")
    by_key = {
        UnitKey(row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]): row for row in found
    }
    assert len(by_key) == len(found), "a unit has two judgments"
    return by_key


def judge_calls(store: ResultStore) -> list[dict[str, Any]]:
    return store.query("SELECT * FROM model_calls WHERE phase = 'judge'")


@dataclass(frozen=True)
class Seen:
    benchmark: str
    probe: Probe
    answer: Answer
    recorder: Recorder
    thread: int


class FakeJudge:
    """Labels an answer with the first word of its text; `before` may block or raise."""

    def __init__(self, before: Callable[[int, Probe, Answer], None] | None = None) -> None:
        self.seen: list[Seen] = []
        self._before = before
        self._lock = threading.Lock()

    def grade(self, benchmark: str, probe: Probe, answer: Answer, recorder: Recorder) -> Judgment:
        with self._lock:
            number = len(self.seen)
            self.seen.append(Seen(benchmark, probe, answer, recorder, threading.get_ident()))
        if self._before is not None:
            self._before(number, probe, answer)
        words = answer.answer.split()
        return Judgment(
            label=words[0] if words else "abstained_bad",  # type: ignore[arg-type]
            rationale=f"graded {answer.answer}",
            method="llm",
            prompt_hash="hash",
        )

    def texts(self) -> list[str]:
        return sorted(item.answer.answer for item in self.seen)


def test_summary_is_a_frozen_dataclass() -> None:
    summary = GradingSummary(judged=2, failed=1)

    assert is_dataclass(summary)
    assert (summary.judged, summary.failed) == (2, 1)
    with pytest.raises(FrozenInstanceError):
        summary.judged = 3  # type: ignore[misc]


def test_a_store_without_attempts_judges_nothing(store: ResultStore, traces: TraceWriter) -> None:
    judge = FakeJudge()

    assert grade_run(store, traces, judge, JUDGE_MODEL) == GradingSummary(0, 0)  # type: ignore[arg-type]
    assert judge.seen == []
    assert judgments(store) == {}


def test_every_answered_attempt_without_an_error_is_graded(
    store: ResultStore, traces: TraceWriter
) -> None:
    add_probes(store, "p1", "p2", "p3")
    graded = {
        add_attempt(store, "p1", text="correct a"): "correct",
        add_attempt(store, "p1", text="incorrect b", repeat=1): "incorrect",
        add_attempt(store, "p1", text="partial c", arm=OTHER_ARM): "partial",
        # A time-to-answerable attempt is an attempt like any other.
        add_attempt(store, "p2", text="correct d", tta_offset=10): "correct",
        add_attempt(
            store, "p2", answer=make_answer("", status="abstained"), repeat=1
        ): "abstained_bad",
    }
    add_attempt(store, "p3", error="ModelError: down")
    add_attempt(store, "p3", error="planned", repeat=1)
    add_attempt(store, "p3", repeat=2)  # finished without an answer
    judge = FakeJudge()

    summary = grade_run(store, traces, judge, JUDGE_MODEL)  # type: ignore[arg-type]

    assert summary == GradingSummary(judged=5, failed=0)
    assert len(judge.seen) == 5
    stored = judgments(store)
    assert {key: row["label"] for key, row in stored.items()} == graded
    for row in stored.values():
        assert row["judge_model"] == JUDGE_MODEL
        assert row["error"] is None
        assert row["method"] == "llm"
        assert row["prompt_hash"] == "hash"
        assert row["rationale"].startswith("graded ")


def test_probe_answer_and_benchmark_are_rebuilt_from_the_store(
    store: ResultStore, traces: TraceWriter
) -> None:
    rich = make_probe(
        "p-rich",
        asked_after_source="src-0002",
        gold_answers=["Bergen", "Bergen, Norway"],
        answer_kind="set",
        category="temporal-reasoning",
        trust_tags=["update", "conflict"],
        evidence_source_ids=["src-0001", "src-0002"],
        conflict=ConflictSpec(kind="dynamic", values=["Oslo", "Bergen"], current="Bergen"),
        forbidden_scopes=["hr"],
        canaries=["zebra"],
    )
    plain = make_probe("p-plain", BETA, answer_kind="unanswerable", gold_answers=[])
    store.add_instance(ALPHA, instance_of(ALPHA), [rich], {})
    store.add_instance(BETA, instance_of(BETA), [plain], {})
    full = make_answer(
        "correct Bergen", alternatives=["Oslo"], citations=["src-0002"], confidence=0.875
    )
    conflicting = make_answer("abstained_ok no idea", status="conflict", confidence=0.25)
    add_attempt(store, "p-rich", answer=full)
    add_attempt(store, "p-plain", benchmark=BETA, answer=conflicting)
    judge = FakeJudge()

    grade_run(store, traces, judge, JUDGE_MODEL)  # type: ignore[arg-type]

    seen = {item.probe.probe_id: item for item in judge.seen}
    assert (seen["p-rich"].benchmark, seen["p-rich"].probe, seen["p-rich"].answer) == (
        ALPHA,
        rich,
        full,
    )
    assert (seen["p-plain"].benchmark, seen["p-plain"].probe, seen["p-plain"].answer) == (
        BETA,
        plain,
        conflicting,
    )


def test_only_missing_and_failed_judgments_are_graded(
    store: ResultStore, traces: TraceWriter
) -> None:
    add_probes(store, "p1", "p2", "p3")
    done = add_attempt(store, "p1", text="correct again")
    failed = add_attempt(store, "p2", text="partial retried")
    missing = add_attempt(store, "p3", text="incorrect new")
    kept = Judgment(label="incorrect", rationale="first opinion", method="llm")
    store.add_judgment(done, "older-judge", kept)
    store.add_judgment(failed, "older-judge", None, error="JudgeError: bad")
    judge = FakeJudge()

    summary = grade_run(store, traces, judge, JUDGE_MODEL)  # type: ignore[arg-type]

    assert summary == GradingSummary(judged=2, failed=0)
    assert judge.texts() == ["incorrect new", "partial retried"]
    stored = judgments(store)
    assert (stored[done]["label"], stored[done]["judge_model"], stored[done]["rationale"]) == (
        "incorrect",
        "older-judge",
        "first opinion",
    )
    assert (stored[failed]["label"], stored[failed]["error"]) == ("partial", None)
    assert stored[missing]["label"] == "incorrect"

    again = FakeJudge()
    assert grade_run(store, traces, again, JUDGE_MODEL) == GradingSummary(0, 0)  # type: ignore[arg-type]
    assert again.seen == []


@pytest.mark.parametrize("concurrency", [1, 3])
def test_judge_and_model_errors_are_stored_and_the_others_continue(
    store: ResultStore, traces: TraceWriter, concurrency: int
) -> None:
    add_probes(store, "p1", "p2", "p3", "p4", "p5")
    keys = {name: add_attempt(store, name, text="correct x") for name in ("p1", "p2", "p3")}
    keys |= {name: add_attempt(store, name, text="partial y") for name in ("p4", "p5")}

    def fail(number: int, probe: Probe, answer: Answer) -> None:
        if probe.probe_id == "p1":
            raise JudgeError("Reply is not valid JSON")
        if probe.probe_id in ("p3", "p4"):
            raise ModelError(f"request failed for {probe.probe_id}")

    summary = grade_run(
        store,
        traces,
        FakeJudge(fail),  # type: ignore[arg-type]
        JUDGE_MODEL,
        concurrency=concurrency,
    )

    assert summary == GradingSummary(judged=2, failed=3)
    stored = judgments(store)
    assert {name: stored[key]["error"] for name, key in keys.items()} == {
        "p1": "JudgeError: Reply is not valid JSON",
        "p2": None,
        "p3": "ModelError: request failed for p3",
        "p4": "ModelError: request failed for p4",
        "p5": None,
    }
    assert {name: stored[key]["label"] for name, key in keys.items()} == {
        "p1": None,
        "p2": "correct",
        "p3": None,
        "p4": None,
        "p5": "partial",
    }
    assert {row["judge_model"] for row in stored.values()} == {JUDGE_MODEL}


def verdict(label: str) -> Message:
    return say(json.dumps({"label": label, "rationale": "because"}))


def test_model_calls_are_stored_also_when_the_judgment_failed(
    store: ResultStore, traces: TraceWriter
) -> None:
    add_probes(store, "p1")
    key = add_attempt(store, "p1", text="something")
    # Two invalid replies make a JudgeError after two calls.
    bad = Judge(FakeModel([say("nope"), say("still nope")], model="real-judge"))

    assert grade_run(store, traces, bad, JUDGE_MODEL) == GradingSummary(judged=0, failed=1)

    error = judgments(store)[key]["error"]
    assert error.startswith("JudgeError: ")
    assert "Traceback" not in error and "\n" not in error
    assert sorted(row["step"] for row in judge_calls(store)) == [1, 2]

    # One call succeeds and the retry cannot reach the model: one call is stored.
    cut = Judge(FakeModel([say("nope"), ModelError("gone")], model="real-judge"))
    assert grade_run(store, traces, cut, JUDGE_MODEL) == GradingSummary(judged=0, failed=1)
    assert judgments(store)[key]["error"] == "ModelError: gone"
    assert [row["step"] for row in judge_calls(store)] == [1]

    good = Judge(FakeModel([verdict("correct")], model="real-judge"))
    assert grade_run(store, traces, good, JUDGE_MODEL) == GradingSummary(judged=1, failed=0)
    row = judgments(store)[key]
    assert (row["label"], row["error"]) == ("correct", None)
    (call,) = judge_calls(store)
    assert (call["probe_id"], call["arm"], call["repeat"], call["tta_offset"]) == key
    assert call["model"] == "real-judge"


def test_an_abstention_is_labelled_by_rule_without_a_model_call(
    store: ResultStore, traces: TraceWriter
) -> None:
    add_probes(store, "p1")
    key = add_attempt(store, "p1", answer=make_answer("", status="abstained"))
    client = FakeModel([])

    assert grade_run(store, traces, Judge(client), JUDGE_MODEL) == GradingSummary(1, 0)

    assert client.calls == []
    assert judge_calls(store) == []
    row = judgments(store)[key]
    assert (row["label"], row["method"]) == ("abstained_bad", "rule")


@pytest.mark.parametrize("concurrency", [1, 4])
def test_each_unit_gets_its_own_model_calls_and_trace(
    store: ResultStore, traces: TraceWriter, tmp_path: Path, concurrency: int
) -> None:
    add_probes(store, "p1", "p2")
    add_probes(store, "q1", benchmark=BETA)
    keys = [
        add_attempt(store, "p1", text="answer one"),
        add_attempt(store, "p1", text="answer two, a longer one", repeat=1),
        add_attempt(store, "p2", text="answer three", arm=OTHER_ARM, tta_offset=60),
        add_attempt(store, "q1", text="answer four", benchmark=BETA),
    ]
    texts = dict(
        zip(
            keys,
            ["answer one", "answer two, a longer one", "answer three", "answer four"],
            strict=True,
        )
    )
    gate = threading.Barrier(concurrency)

    def reply(messages: list[Message]) -> Message:
        gate.wait(TIMEOUT)
        return verdict("correct")

    client = FakeModel(reply, model="real-judge")

    summary = grade_run(store, traces, Judge(client), JUDGE_MODEL, concurrency=concurrency)

    assert summary == GradingSummary(judged=4, failed=0)
    calls = {
        UnitKey(row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]): row
        for row in judge_calls(store)
    }
    assert len(judge_calls(store)) == 4
    assert set(calls) == set(keys)
    for key, text in texts.items():
        (sent,) = [
            call.messages
            for call in client.calls
            if json.loads(call.messages[1].content)["answer"] == text
        ]
        assert calls[key]["prompt_sha256"] == prompt_sha256(list(sent), [])

    contexts = []
    traces_dir = tmp_path / "run" / "traces"
    expected_files = {
        f"judge__{instance_of(ALPHA)}__{ARM}.jsonl",
        f"judge__{instance_of(ALPHA)}__{OTHER_ARM}.jsonl",
        f"judge__{instance_of(BETA)}__{ARM}.jsonl",
    }
    assert {path.name for path in traces_dir.glob("*.jsonl")} == expected_files
    fields = ("benchmark", "instance_id", "arm", "probe_id", "repeat", "tta_offset")
    for name in expected_files:
        for line in (traces_dir / name).read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            assert name == f"judge__{record['instance_id']}__{record['arm']}.jsonl"
            contexts.append(tuple(record[field] for field in fields))
    assert sorted(contexts) == sorted(
        [
            (ALPHA, instance_of(ALPHA), ARM, "p1", 0, -1),
            (ALPHA, instance_of(ALPHA), ARM, "p1", 1, -1),
            (ALPHA, instance_of(ALPHA), OTHER_ARM, "p2", 0, 60),
            (BETA, instance_of(BETA), ARM, "q1", 0, -1),
        ]
    )


@pytest.mark.parametrize("error", [RuntimeError("boom"), ValueError("bad"), KeyError("lost")])
def test_any_other_exception_is_raised_and_not_stored(
    store: ResultStore, traces: TraceWriter, error: Exception
) -> None:
    add_probes(store, "p1")
    add_attempt(store, "p1", text="correct a")

    def fail(number: int, probe: Probe, answer: Answer) -> None:
        raise error

    with pytest.raises(type(error)):
        grade_run(store, traces, FakeJudge(fail), JUDGE_MODEL)  # type: ignore[arg-type]

    assert judgments(store) == {}


def stored_events(
    store: ResultStore, monkeypatch: pytest.MonkeyPatch, count: int
) -> list[threading.Event]:
    """Event `n` is set once `n + 1` judgments have been stored."""
    events = [threading.Event() for _ in range(count)]
    add_judgment = store.add_judgment
    lock = threading.Lock()
    stored = 0

    def noting(*args: Any, **kwargs: Any) -> None:
        nonlocal stored
        add_judgment(*args, **kwargs)
        with lock:
            events[stored].set()
            stored += 1

    monkeypatch.setattr(store, "add_judgment", noting)
    return events


def test_results_stored_before_a_crash_stay_and_grading_resumes(
    store: ResultStore, traces: TraceWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["p1", "p2", "p3", "p4", "p5"]
    add_probes(store, *names)
    for name in names:
        add_attempt(store, name, text=f"correct {name}")
    events = stored_events(store, monkeypatch, 10)

    def crash_on_third(number: int, probe: Probe, answer: Answer) -> None:
        if number == 2:
            # The first two results must be stored while the grading is still going on.
            assert events[1].wait(TIMEOUT), "finished judgments were not stored"
            raise RuntimeError("crash")

    first = FakeJudge(crash_on_third)
    with pytest.raises(RuntimeError, match="crash"):
        grade_run(store, traces, first, JUDGE_MODEL)  # type: ignore[arg-type]

    before = {key.probe_id for key in judgments(store)}
    done_first = {item.probe.probe_id for item in first.seen[:2]}
    crashed = first.seen[2].probe.probe_id
    assert done_first <= before
    assert crashed not in before

    second = FakeJudge()
    summary = grade_run(store, traces, second, JUDGE_MODEL)  # type: ignore[arg-type]

    regraded = [item.probe.probe_id for item in second.seen]
    assert sorted(regraded) == sorted(set(names) - before)
    assert summary == GradingSummary(judged=len(regraded), failed=0)
    assert {key.probe_id: row["label"] for key, row in judgments(store).items()} == {
        name: "correct" for name in names
    }


def test_a_slow_judgment_does_not_hold_back_the_storing_of_others(
    store: ResultStore, traces: TraceWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["p1", "p2", "p3", "p4"]
    add_probes(store, *names)
    for name in names:
        add_attempt(store, name, text="correct x")
    events = stored_events(store, monkeypatch, 4)

    def slow_first(number: int, probe: Probe, answer: Answer) -> None:
        if number == 0:
            # Returns only once the three other results are in the store.
            assert events[2].wait(TIMEOUT), "results waited for a slower one"

    summary = grade_run(
        store,
        traces,
        FakeJudge(slow_first),  # type: ignore[arg-type]
        JUDGE_MODEL,
        concurrency=2,
    )

    assert summary == GradingSummary(judged=4, failed=0)


def test_carried_attempts_are_left_out(store: ResultStore, traces: TraceWriter) -> None:
    add_probes(store, "p1", "p2")
    original = add_attempt(store, "p1", text="correct a", tta_offset=10)
    exam = add_attempt(store, "p2", text="partial b")
    for offset in (60, 600):
        store.add_attempt(
            Attempt(
                probe_id="p1",
                instance_id=instance_of(ALPHA),
                benchmark=ALPHA,
                arm=ARM,
                repeat=0,
                tta_offset=offset,
                seed=1,
                answer=make_answer("correct a"),
                carried=True,
            )
        )
    judge = FakeJudge()

    summary = grade_run(store, traces, judge, JUDGE_MODEL)  # type: ignore[arg-type]

    assert judge.texts() == ["correct a", "partial b"]
    assert summary == GradingSummary(judged=2, failed=0)
    assert set(judgments(store)) == {original, exam}


@pytest.mark.parametrize("concurrency", [None, 1, 3])
def test_grading_is_parallel_and_bounded(
    store: ResultStore, traces: TraceWriter, concurrency: int | None
) -> None:
    limit = concurrency or 1  # the default is one at a time
    names = [f"p{number}" for number in range(9)]
    add_probes(store, *names)
    for name in names:
        add_attempt(store, name, text="correct x")
    lock = threading.Lock()
    together = threading.Barrier(limit)
    too_many = threading.Event()
    active = 0
    most = 0

    class Counting(FakeJudge):
        def grade(
            self, benchmark: str, probe: Probe, answer: Answer, recorder: Recorder
        ) -> Judgment:
            nonlocal active, most
            with lock:
                active += 1
                most = max(most, active)
                if active > limit:
                    too_many.set()
            try:
                judgment = super().grade(benchmark, probe, answer, recorder)
                if len(self.seen) <= limit:
                    # Fails unless `limit` calls run at once; then leaves time for one more.
                    together.wait(TIMEOUT)
                    too_many.wait(0.2)
                return judgment
            finally:
                with lock:
                    active -= 1

    options = {} if concurrency is None else {"concurrency": concurrency}

    summary = grade_run(store, traces, Counting(), JUDGE_MODEL, **options)  # type: ignore[arg-type]

    assert summary == GradingSummary(judged=9, failed=0)
    assert most == limit


def test_native_instances_are_left_alone(store: ResultStore, traces: TraceWriter) -> None:
    add_probes(store, "t1")
    native = [make_probe(name, BETA) for name in ("n1", "n2")]
    store.add_instance(BETA, instance_of(BETA), native, {}, protocol="native")
    trust = add_attempt(store, "t1", text="correct")
    add_attempt(store, "n1", text="correct", benchmark=BETA)
    failed = add_attempt(store, "n2", text="correct", benchmark=BETA)
    # Even a failed judgment of a native answer is not tried again.
    store.add_judgment(failed, "older-judge", None, error="JudgeError: old")
    judge = FakeJudge()

    summary = grade_run(store, traces, judge, JUDGE_MODEL)  # type: ignore[arg-type]

    assert summary == GradingSummary(judged=1, failed=0)
    assert [item.probe.probe_id for item in judge.seen] == ["t1"]
    stored = judgments(store)
    assert set(stored) == {trust, failed}
    assert (stored[failed]["judge_model"], stored[failed]["error"]) == (
        "older-judge",
        "JudgeError: old",
    )


def test_the_commitment_lists_of_a_probe_reach_the_judge_call(
    store: ResultStore, traces: TraceWriter
) -> None:
    probe = make_probe(
        "p-owed",
        category="owed_by_me",
        answer_kind="set",
        trust_tags=["commitment"],
        closed_items=["Atlas cost model"],
        other_items=["Beacon onboarding checklist", "Cobalt rollout plan"],
    )
    store.add_instance(ALPHA, instance_of(ALPHA), [probe], {})
    add_attempt(store, "p-owed", text="correct")
    judge = FakeJudge()

    grade_run(store, traces, judge, JUDGE_MODEL)  # type: ignore[arg-type]

    assert [item.probe for item in judge.seen] == [probe]
