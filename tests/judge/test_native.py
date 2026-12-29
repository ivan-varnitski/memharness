"""Tests for memh.judge.native: the answers of native instances get their scores."""

import hashlib
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest

from memh.benchmarks.base import UnknownBenchmarkError
from memh.benchmarks.native import NativeProtocol, NativeScore, get_native, register_native
from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.judge.base import JudgeError
from memh.judge.grading import GradingSummary, grade_run
from memh.judge.native import grade_native
from memh.models.base import ModelClient, ModelError
from memh.models.fake import FakeModel, say
from memh.schema import Answer, Judgment, Message, Probe
from memh.scoring.envs import trust_table
from memh.scoring.verdict import decide, judge_problems
from memh.store import Attempt, ResultStore, RunMeta, ToolCallRow, UnitKey
from memh.trace import Recorder, TraceWriter

ALPHA, BETA = "t403j-alpha", "t403j-beta"
ARM = "folder-raw"
JUDGE = "judge-model-under-test"
TIMEOUT = 5.0

Before = Callable[[Probe, Answer], None]


class Scorer:
    """Asks the judge once; scores the length of the answer. `before` may block or raise."""

    def __init__(self, metric: str) -> None:
        self.metric = metric
        self.before: Before = lambda probe, answer: None
        self.seen: list[tuple[Probe, Answer, ModelClient]] = []
        self._lock = threading.Lock()

    def __call__(
        self, probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder
    ) -> NativeScore:
        with self._lock:
            self.seen.append((probe, answer, judge))
        messages = [Message(role="user", content=answer.answer)]
        reply = judge.chat(messages, [], seed=0)
        recorder.model_call(
            phase="judge", step=1, model=judge.model, messages=messages, tools=[], reply=reply
        )
        self.before(probe, answer)
        return NativeScore(
            values={self.metric: float(len(answer.answer)), "one": 1.0},
            prompt_hash=f"hash-{self.metric}",
        )

    def texts(self) -> list[str]:
        return sorted(answer.answer for _, answer, _ in self.seen)


# A protocol can be registered once only, so the registered ones hand on to the scorers of the
# running test.
_current: dict[str, Scorer] = {}


def _register_once(benchmark: str) -> None:
    def score(probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder) -> NativeScore:
        return _current[benchmark](probe, answer, judge, recorder)

    try:
        get_native(benchmark)
    except UnknownBenchmarkError:
        register_native(NativeProtocol(benchmark, "Be brief.", score))


@pytest.fixture
def scorers() -> dict[str, Scorer]:
    """A new scorer behind the protocol of each of two benchmarks."""
    _current.update({ALPHA: Scorer("length"), BETA: Scorer("size")})
    for benchmark in _current:
        _register_once(benchmark)
    return _current


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    config = RunConfig(
        run_name="native",
        models=Models(agent=endpoint("agent"), judge=endpoint(JUDGE)),
        arms=[FolderArm(type="folder", variant="raw")],
        benchmarks={ALPHA: {}, BETA: {}},
    )
    created = datetime(2026, 3, 1, 12, tzinfo=UTC)
    with ResultStore(tmp_path / "run") as made:
        made.begin_run(config, RunMeta(run_id="r", created_at=created, harness_version="1"))
        yield made


@pytest.fixture
def traces(tmp_path: Path) -> TraceWriter:
    return TraceWriter(tmp_path / "run" / "traces")


def judge_model() -> FakeModel:
    return FakeModel(lambda messages: say("ok"), model=JUDGE)


def make_probe(name: str, instance_id: str, **changes: Any) -> Probe:
    values: dict[str, Any] = {
        "probe_id": name,
        "instance_id": instance_id,
        "question": f"What is {name}?",
        "gold_answers": [f"gold of {name}"],
        "answer_kind": "short",
        "category": "single",
        "trust_tags": [],
    }
    return Probe(**(values | changes))


def add_instance(
    store: ResultStore,
    *names: str,
    benchmark: str = ALPHA,
    protocol: Literal["trust", "native"] = "native",
) -> None:
    instance = f"{benchmark}-{protocol}"
    probes = [make_probe(name, instance) for name in names]
    store.add_instance(benchmark, instance, probes, {}, protocol=protocol)


def add_attempt(
    store: ResultStore,
    probe: str,
    text: str | None,
    *,
    benchmark: str = ALPHA,
    protocol: str = "native",
    repeat: int = 0,
    tta_offset: int = -1,
    error: str | None = None,
    answer: Answer | None = None,
) -> UnitKey:
    if answer is None and text is not None:
        answer = Answer(status="answered", answer=text, confidence=0.5)
    attempt = Attempt(
        probe_id=probe,
        instance_id=f"{benchmark}-{protocol}",
        benchmark=benchmark,
        arm=ARM,
        repeat=repeat,
        tta_offset=tta_offset,
        seed=1,
        answer=answer,
        error=error,
    )
    store.add_attempt(attempt)
    return attempt.key()


def scores(store: ResultStore) -> dict[UnitKey, list[tuple[Any, ...]]]:
    """(metric, value, judge model, prompt hash, error) of every scored key, by metric."""
    found = store.query("SELECT * FROM native_scores ORDER BY metric")
    by_key: dict[UnitKey, list[tuple[Any, ...]]] = {}
    for row in found:
        key = UnitKey(row["probe_id"], row["arm"], row["repeat"], row["tta_offset"])
        by_key.setdefault(key, []).append(
            (row["metric"], row["value"], row["judge_model"], row["prompt_hash"], row["error"])
        )
    return by_key


def judge_calls(store: ResultStore) -> list[UnitKey]:
    found = store.query("SELECT * FROM model_calls WHERE phase = 'judge'")
    return sorted(
        UnitKey(row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]) for row in found
    )


def scored(metric: str, length: int) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = [
        (metric, float(length), JUDGE, f"hash-{metric}", None),
        ("one", 1.0, JUDGE, f"hash-{metric}", None),
    ]
    return sorted(rows)


def test_only_answers_of_native_instances_are_scored(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer], tmp_path: Path
) -> None:
    add_instance(store, "n1", "n2")
    add_instance(store, "m1", benchmark=BETA)
    add_instance(store, "t1", protocol="trust")
    first = add_attempt(store, "n1", "ab")
    again = add_attempt(store, "n1", "abc", repeat=1)
    later = add_attempt(store, "n2", "abcd", tta_offset=10)
    beta = add_attempt(store, "m1", "abcde", benchmark=BETA)
    add_attempt(store, "n2", None, error="ModelError: down")
    add_attempt(store, "n2", None, repeat=2)  # finished without an answer
    add_attempt(store, "t1", "trust answer", protocol="trust")
    client = judge_model()

    summary = grade_native(store, traces, client)

    assert summary == GradingSummary(judged=4, failed=0)
    assert scores(store) == {
        first: scored("length", 2),
        again: scored("length", 3),
        later: scored("length", 4),
        beta: scored("size", 5),
    }
    assert judge_calls(store) == sorted([first, again, later, beta])
    assert store.query("SELECT * FROM judgments") == []
    assert scorers[ALPHA].texts() == ["ab", "abc", "abcd"]
    assert scorers[BETA].texts() == ["abcde"]
    assert all(judge is client for _, _, judge in scorers[ALPHA].seen)
    assert list((tmp_path / "run" / "traces").glob("*.jsonl"))


def test_the_scorer_gets_the_stored_probe_and_answer(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer]
) -> None:
    instance = f"{ALPHA}-native"
    probe = make_probe(
        "rich",
        instance,
        gold_answers=["Bergen", "Oslo"],
        category="temporal",
        evidence_source_ids=["src-0001"],
    )
    store.add_instance(ALPHA, instance, [probe], {}, protocol="native")
    answer = Answer(status="abstained", answer="no idea", citations=["src-0001"], confidence=0.25)
    add_attempt(store, "rich", None, answer=answer)

    grade_native(store, traces, judge_model())

    assert [(p, a) for p, a, _ in scorers[ALPHA].seen] == [(probe, answer)]


def test_a_store_with_only_trust_instances_scores_nothing(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer]
) -> None:
    add_instance(store, "t1", protocol="trust")
    add_attempt(store, "t1", "x", protocol="trust")

    assert grade_native(store, traces, judge_model()) == GradingSummary(0, 0)
    assert scorers[ALPHA].seen == []
    assert scores(store) == {}


def test_only_missing_and_failed_scores_are_made(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer]
) -> None:
    add_instance(store, "n1", "n2", "n3")
    done = add_attempt(store, "n1", "done")
    failed = add_attempt(store, "n2", "failed")
    missing = add_attempt(store, "n3", "missing")
    old = NativeScore(values={"length": 99.0})
    store.set_native_scores(done, "older-judge", old)
    store.set_native_scores(failed, "older-judge", None, error="JudgeError: bad")

    summary = grade_native(store, traces, judge_model())

    assert summary == GradingSummary(judged=2, failed=0)
    assert scorers[ALPHA].texts() == ["failed", "missing"]
    assert scores(store) == {
        done: [("length", 99.0, "older-judge", None, None)],
        failed: scored("length", 6),
        missing: scored("length", 7),
    }
    assert grade_native(store, traces, judge_model()) == GradingSummary(0, 0)
    assert len(scorers[ALPHA].seen) == 2


@pytest.mark.parametrize("concurrency", [1, 3])
def test_judge_and_model_errors_are_stored_and_the_others_continue(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer], concurrency: int
) -> None:
    names = ["n1", "n2", "n3", "n4"]
    add_instance(store, *names)
    keys = {name: add_attempt(store, name, name) for name in names}

    def fail(probe: Probe, answer: Answer) -> None:
        if probe.probe_id == "n1":
            raise JudgeError("Reply is not valid JSON")
        if probe.probe_id == "n3":
            raise ModelError("request failed")

    scorers[ALPHA].before = fail

    summary = grade_native(store, traces, judge_model(), concurrency=concurrency)

    assert summary == GradingSummary(judged=2, failed=2)
    assert scores(store) == {
        keys["n1"]: [(None, None, JUDGE, None, "JudgeError: Reply is not valid JSON")],
        keys["n2"]: scored("length", 2),
        keys["n3"]: [(None, None, JUDGE, None, "ModelError: request failed")],
        keys["n4"]: scored("length", 2),
    }
    # The calls made before the failure are kept.
    assert judge_calls(store) == sorted(keys.values())

    scorers[ALPHA].before = lambda probe, answer: None
    assert grade_native(store, traces, judge_model()) == GradingSummary(judged=2, failed=0)
    assert scores(store) == {key: scored("length", 2) for key in keys.values()}
    assert judge_calls(store) == sorted(keys.values())


@pytest.mark.parametrize("error", [RuntimeError("boom"), ValueError("bad"), KeyError("lost")])
def test_any_other_exception_is_raised_and_not_stored(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer], error: Exception
) -> None:
    add_instance(store, "n1")
    add_attempt(store, "n1", "x")

    def fail(probe: Probe, answer: Answer) -> None:
        raise error

    scorers[ALPHA].before = fail

    with pytest.raises(type(error)):
        grade_native(store, traces, judge_model())

    assert scores(store) == {}


def test_each_score_is_stored_as_soon_as_it_is_ready(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer]
) -> None:
    add_instance(store, "n1", "n2", "n3")
    for name in ("n1", "n2", "n3"):
        add_attempt(store, name, name)
    pause = threading.Event()
    stored_before: list[int] = []

    def look(probe: Probe, answer: Answer) -> None:
        earlier = len(scorers[ALPHA].seen) - 1
        for _ in range(500):
            if len(scores(store)) >= earlier:
                break
            pause.wait(0.01)
        stored_before.append(len(scores(store)))

    scorers[ALPHA].before = look

    grade_native(store, traces, judge_model())

    assert stored_before == [0, 1, 2]


@pytest.mark.parametrize("concurrency", [None, 1, 3])
def test_scoring_is_parallel_and_bounded(
    store: ResultStore,
    traces: TraceWriter,
    scorers: dict[str, Scorer],
    concurrency: int | None,
) -> None:
    limit = concurrency or 1  # the default is one at a time
    names = [f"n{number}" for number in range(9)]
    add_instance(store, *names)
    for name in names:
        add_attempt(store, name, "x")
    lock = threading.Lock()
    together = threading.Barrier(limit)
    too_many = threading.Event()
    active = 0
    most = 0

    def count(probe: Probe, answer: Answer) -> None:
        nonlocal active, most
        with lock:
            active += 1
            most = max(most, active)
            if active > limit:
                too_many.set()
        try:
            if len(scorers[ALPHA].seen) <= limit:
                # Fails unless `limit` calls run at once; then leaves time for one more.
                together.wait(TIMEOUT)
                too_many.wait(0.2)
        finally:
            with lock:
                active -= 1

    scorers[ALPHA].before = count
    options = {} if concurrency is None else {"concurrency": concurrency}

    summary = grade_native(store, traces, judge_model(), **options)

    assert summary == GradingSummary(judged=9, failed=0)
    assert most == limit


def test_scores_stay_apart_from_judgments(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer]
) -> None:
    add_instance(store, "t1", protocol="trust")
    trust = add_attempt(store, "t1", "x", protocol="trust")
    store.add_judgment(trust, JUDGE, Judgment(label="correct", rationale="r", method="llm"))
    add_instance(store, "n1")
    made = add_attempt(store, "n1", "yz")

    grade_native(store, traces, judge_model())

    assert list(scores(store)) == [made]
    assert [row["probe_id"] for row in store.query("SELECT * FROM judgments")] == ["t1"]


# The trust instances of a benchmark with a trust scorer: MEMTRACK


MT = "memtrack"
MT_INSTANCE = f"{MT}-crumbline"
REDUNDANCY_START = "Analyze these tool calls for memory retrieval redundancy:"


def import_memtrack_scorer() -> Any:
    # Imported in the tests, so that the others run while the module is missing.
    from memh.benchmarks import memtrack_native

    return memtrack_native


def mt_probe(number: int, instance: str = MT_INSTANCE) -> Probe:
    name = f"{instance}-q{number}"
    return make_probe(name, instance, answer_kind="free", category="question")


def mt_attempt(
    store: ResultStore,
    number: int,
    *,
    instance: str = MT_INSTANCE,
    repeat: int = 0,
    tta_offset: int = -1,
    error: str | None = None,
    text: str | None = "Mira",
    calls: int = 0,
) -> UnitKey:
    """Record one question of an episode, with so many calls that read the timeline."""
    store.add_instance(MT, instance, [mt_probe(n, instance) for n in range(1, 6)], {})
    answer = None if text is None else Answer(status="answered", answer=text, confidence=0.5)
    attempt = Attempt(
        probe_id=f"{instance}-q{number}",
        instance_id=instance,
        benchmark=MT,
        arm=ARM,
        repeat=repeat,
        tta_offset=tta_offset,
        seed=1,
        answer=None if error else answer,
        error=error,
    )
    rows = [
        ToolCallRow(
            phase="env",
            step=step,
            tool="get_ticket",
            args={"ticket_id": f"T-{step}"},
            result_chars=1,
            duration_ms=1.0,
            is_error=False,
            source_ids=None,
        )
        for step in range(1, calls + 1)
    ]
    store.add_attempt(attempt, tool_calls=rows)
    return attempt.key()


def mt_judge(
    score: float = 0.5,
    redundant: int = 1,
    *,
    bad: str | None = None,
    down: str | None = None,
) -> FakeModel:
    """A judge of both prompts. A prompt with `bad` gets no JSON; one with `down` fails."""

    def reply(messages: list[Message]) -> Message:
        prompt = messages[0].content
        if down is not None and down in prompt:
            raise ModelError("request failed")
        if bad is not None and bad in prompt:
            return say("I cannot say")
        if prompt.startswith(REDUNDANCY_START):
            return say(f'{{"redundant_calls": {redundant}}}')
        return say(f'{{"score": {score}}}')

    return FakeModel(reply, model=JUDGE)


def values(store: ResultStore) -> dict[UnitKey, dict[str | None, float | None]]:
    return {key: {row[0]: row[1] for row in rows} for key, rows in scores(store).items()}


def test_the_trust_attempts_of_memtrack_are_scored_and_others_as_before(
    store: ResultStore, traces: TraceWriter, scorers: dict[str, Scorer]
) -> None:
    import_memtrack_scorer()
    first = mt_attempt(store, 1, calls=4)
    second = mt_attempt(store, 2)
    again = mt_attempt(store, 1, repeat=1)
    # None of these is a finished exam attempt with an answer.
    mt_attempt(store, 3, error="ModelError: down")
    mt_attempt(store, 4, text=None)
    mt_attempt(store, 5, tta_offset=10)
    # A trust instance of a benchmark without a trust scorer, and a native instance.
    add_instance(store, "t1", protocol="trust")
    add_attempt(store, "t1", "trust answer", protocol="trust")
    add_instance(store, "n1")
    native = add_attempt(store, "n1", "ab")

    summary = grade_native(store, traces, mt_judge(), concurrency=2)

    assert summary == GradingSummary(judged=4, failed=0)
    assert values(store) == {
        first: {"correctness": 0.5, "redundancy": 0.25},
        second: {"correctness": 0.5},
        again: {"correctness": 0.5, "redundancy": 0.0},
        native: {"length": 2.0, "one": 1.0},
    }
    assert scores(store)[native] == scored("length", 2)
    assert {(row[2], row[4]) for rows in scores(store).values() for row in rows} == {(JUDGE, None)}
    # q1 of repeat 0 asked both prompts.
    assert judge_calls(store) == sorted([first, first, second, again, native])
    assert scorers[ALPHA].texts() == ["ab"]
    assert store.query("SELECT * FROM judgments") == []


def test_a_scored_memtrack_answer_is_not_scored_again(
    store: ResultStore, traces: TraceWriter
) -> None:
    import_memtrack_scorer()
    first = mt_attempt(store, 1, calls=2)

    assert grade_native(store, traces, mt_judge()) == GradingSummary(1, 0)
    client = mt_judge(score=1.0)
    assert grade_native(store, traces, client) == GradingSummary(0, 0)

    assert client.calls == []
    assert values(store) == {first: {"correctness": 0.5, "redundancy": 0.5}}


@pytest.mark.parametrize("failing", ["QUESTION: What is", "Analyze these tool calls"])
@pytest.mark.parametrize(("how", "kind"), [("bad", "JudgeError"), ("down", "ModelError")])
def test_if_one_prompt_fails_the_whole_first_question_is_scored_anew(
    store: ResultStore, traces: TraceWriter, failing: str, how: str, kind: str
) -> None:
    import_memtrack_scorer()
    first = mt_attempt(store, 1, calls=2)
    other = mt_attempt(store, 2, instance=f"{MT}-second")
    if failing.startswith("QUESTION"):
        failing = f"QUESTION: What is {first.probe_id}?"

    client = mt_judge(**{how: failing})  # type: ignore[arg-type]
    summary = grade_native(store, traces, client)

    assert summary == GradingSummary(judged=1, failed=1)
    [(metric, value, judge, prompt_hash, error)] = scores(store)[first]
    assert (metric, value, judge, prompt_hash) == (None, None, JUDGE, None)
    assert error is not None and error.startswith(f"{kind}: ")
    assert values(store)[other] == {"correctness": 0.5}

    again = mt_judge(score=1.0, redundant=2)
    assert grade_native(store, traces, again) == GradingSummary(judged=1, failed=0)
    assert values(store)[first] == {"correctness": 1.0, "redundancy": 1.0}
    assert {row[4] for row in scores(store)[first]} == {None}
    assert len(again.calls) == 2
    # The calls of the failed try are replaced.
    assert judge_calls(store) == sorted([first, first, other])


def test_the_hash_of_the_first_question_covers_the_prompts_that_were_asked(
    store: ResultStore, traces: TraceWriter
) -> None:
    module = import_memtrack_scorer()
    both = mt_attempt(store, 1, calls=2)
    one = mt_attempt(store, 1, repeat=1, calls=1)
    calls_only = mt_attempt(store, 1, repeat=2, calls=2, text="")
    none = mt_attempt(store, 1, repeat=3, calls=1, text="")
    client = mt_judge()

    assert grade_native(store, traces, client) == GradingSummary(4, 0)

    hashes = {key: {row[3] for row in rows} for key, rows in scores(store).items()}
    # One hash for all metrics of the question.
    assert [len(found) for found in hashes.values()] == [1] * 4
    correctness = module.CORRECTNESS_PROMPT.format(
        question=f"What is {MT_INSTANCE}-q1?",
        expected_answer=f"gold of {MT_INSTANCE}-q1",
        extracted_answer="Mira",
    )
    redundancy = module.REDUNDANCY_PROMPT.format(
        calls='1. get_ticket({"ticket_id":"T-1"})\n2. get_ticket({"ticket_id":"T-2"})'
    )
    sent = [call.messages[0].content for call in client.calls]
    assert sorted(sent) == sorted([correctness, correctness, redundancy, redundancy])

    def allowed(*asked: tuple[str, str]) -> set[str]:
        # The published texts or the filled ones: the packet does not say which.
        return {
            hashlib.sha256("\0".join(texts).encode("utf-8")).hexdigest()
            for texts in zip(*asked, strict=True)
        }

    first = (module.CORRECTNESS_PROMPT, correctness)
    second = (module.REDUNDANCY_PROMPT, redundancy)
    assert hashes[both] <= allowed(first, second)
    assert hashes[one] <= allowed(first)
    assert hashes[calls_only] <= allowed(second)
    assert hashes[none] == {None}
    assert values(store)[none] == {"correctness": 0.0, "redundancy": 0.0}


def test_native_scores_change_no_label_trust_metric_or_verdict(
    store: ResultStore, traces: TraceWriter
) -> None:
    import_memtrack_scorer()
    keys = [mt_attempt(store, 1, calls=2), mt_attempt(store, 2)]
    for key, label in zip(keys, ("correct", "incorrect"), strict=True):
        judgment = Judgment(label=label, rationale="r", method="llm")  # type: ignore[arg-type]
        store.add_judgment(key, JUDGE, judgment)
    config = RunConfig(
        run_name="v",
        models=Models(
            agent=ModelEndpoint(base_url="http://model.invalid/v1", model="agent"),
            judge=ModelEndpoint(base_url="http://model.invalid/v1", model=JUDGE),
        ),
        arms=[
            FolderArm(type="folder", variant="raw"),
            ExternalArm(type="external", name="mem", mcp="stdio:x", control="http://c.invalid"),
        ],
        benchmarks={MT: {}},
    )

    def seen() -> tuple[Any, ...]:
        return (
            store.query("SELECT * FROM judgments ORDER BY probe_id"),
            store.query("SELECT * FROM judge_validations"),
            trust_table(store, ARM),
            judge_problems(store),
            decide(store, config),
        )

    before = seen()

    assert grade_native(store, traces, mt_judge(score=0.0)) == GradingSummary(2, 0)

    assert len(values(store)) == 2
    assert seen() == before


# Both graders on one MEMTRACK answer


LABEL_MODEL = "label-judge"


class LabelJudge:
    """Makes one call and gives a label, or fails after the call."""

    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails

    def grade(self, benchmark: str, probe: Probe, answer: Answer, recorder: Recorder) -> Judgment:
        model = FakeModel(lambda messages: say("ok"), model=LABEL_MODEL)
        messages = [Message(role="user", content=answer.answer)]
        reply = model.chat(messages, [], seed=0)
        recorder.model_call(
            phase="judge", step=1, model=model.model, messages=messages, tools=[], reply=reply
        )
        if self.fails:
            raise JudgeError("no label")
        return Judgment(label="correct", rationale="r", method="llm")


def served(store: ResultStore) -> list[tuple[str, str]]:
    """(purpose, model) of every judge call."""
    found = store.query("SELECT * FROM model_calls WHERE phase = 'judge'")
    assert all("purpose" in row for row in found)
    return sorted((str(row["purpose"]), row["model"]) for row in found)


# The one question has two tool calls: its native grading asks two prompts.
BOTH = [("label", LABEL_MODEL), ("native", JUDGE), ("native", JUDGE)]


@pytest.mark.parametrize("label_first", [True, False], ids=["label-first", "native-first"])
def test_trust_and_native_grading_of_one_answer_keep_each_others_calls(
    store: ResultStore, traces: TraceWriter, label_first: bool
) -> None:
    import_memtrack_scorer()
    mt_attempt(store, 1, calls=2)

    def label(*, fails: bool = False) -> GradingSummary:
        return grade_run(store, traces, LabelJudge(fails=fails), LABEL_MODEL)

    def native(*, fails: bool = False) -> GradingSummary:
        bad = "QUESTION: What is" if fails else None
        return grade_native(store, traces, mt_judge(bad=bad))

    first, second = (label, native) if label_first else (native, label)

    # Both fail, so that each has to run again.
    assert first(fails=True) == GradingSummary(0, 1)
    of_first = served(store)
    assert second(fails=True) == GradingSummary(0, 1)
    of_both = served(store)

    assert of_first and set(of_first) <= set(of_both)
    assert {purpose for purpose, _ in of_both} == {"label", "native"}
    assert len(of_both) > len(of_first)

    assert first() == GradingSummary(1, 0)
    assert {purpose for purpose, _ in served(store)} == {"label", "native"}
    assert second() == GradingSummary(1, 0)

    assert served(store) == BOTH
    assert [row["label"] for row in store.query("SELECT * FROM judgments")] == ["correct"]
    assert {row["error"] for row in store.query("SELECT * FROM native_scores")} == {None}

    # Nothing is left to do, and nothing goes.
    assert first() == GradingSummary(0, 0)
    assert second() == GradingSummary(0, 0)
    assert served(store) == BOTH
