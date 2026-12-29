"""Tests for storing judgments in memh.store."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import duckdb
import pytest

from memh.schema import Answer, Judgment, NativeScore
from memh.store import Attempt, ModelCallRow, ResultStore, ToolCallRow, UnitKey

KEY = UnitKey("p1", "folder-raw", 0, -1)
COLUMNS = {
    "probe_id",
    "arm",
    "repeat",
    "tta_offset",
    "label",
    "rationale",
    "surfaced_conflict",
    "method",
    "judge_model",
    "prompt_hash",
    "error",
}


def make_attempt(key: UnitKey = KEY, **changes: Any) -> Attempt:
    values: dict[str, Any] = {
        "probe_id": key.probe_id,
        "arm": key.arm,
        "repeat": key.repeat,
        "tta_offset": key.tta_offset,
        "instance_id": "inst-1",
        "benchmark": "locomo",
        "seed": 7,
        "answer": Answer(status="answered", answer="blue", confidence=0.5),
    }
    return Attempt(**(values | changes))


def call(step: int = 1, phase: str = "judge", **changes: Any) -> ModelCallRow:
    values: dict[str, Any] = {
        "phase": phase,
        "step": step,
        "model": "judge-model",
        "prompt_sha256": f"hash-{step}",
        "tokens_in": 100 + step,
        "tokens_out": 20,
        "latency_ms": 1.5,
        "finish_reason": "stop",
        "usage_estimated": False,
    }
    return ModelCallRow(**(values | changes))


def tool_call() -> ToolCallRow:
    return ToolCallRow(
        phase="answer",
        step=1,
        tool="grep",
        args={},
        result_chars=3,
        duration_ms=0.5,
        is_error=False,
        source_ids=None,
    )


def make_judgment(label: str = "correct", **changes: Any) -> Judgment:
    values: dict[str, Any] = {
        "label": label,
        "rationale": f"why {label}",
        "method": "llm",
        "prompt_hash": "abc123",
    }
    return Judgment.model_validate(values | changes)


def add_answered(store: ResultStore, key: UnitKey = KEY) -> None:
    store.add_attempt(make_attempt(key), [call(1, "answer")], [tool_call()])


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    result = ResultStore(tmp_path)
    yield result
    result.close()


def judgments(store: ResultStore) -> list[dict[str, Any]]:
    return store.query('SELECT * FROM judgments ORDER BY probe_id, arm, "repeat", tta_offset')


def calls(store: ResultStore, key: UnitKey = KEY) -> list[tuple[str, int]]:
    found = store.query(
        "SELECT phase, step FROM model_calls "
        'WHERE probe_id = ? AND arm = ? AND "repeat" = ? AND tta_offset = ? '
        "ORDER BY phase, step",
        list(key),
    )
    return [(row["phase"], row["step"]) for row in found]


def untouched(store: ResultStore) -> tuple[list[dict[str, Any]], ...]:
    """Everything that judging must leave alone."""
    return (
        store.query('SELECT * FROM attempts ORDER BY probe_id, arm, "repeat", tta_offset'),
        store.query("SELECT * FROM model_calls WHERE phase <> 'judge' ORDER BY probe_id, arm"),
        store.query("SELECT * FROM tool_calls ORDER BY probe_id, arm"),
    )


# Writing


def test_table_has_the_columns(store: ResultStore) -> None:
    found = store.query(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'judgments'"
    )
    assert COLUMNS <= {row["column_name"] for row in found}


@pytest.mark.parametrize(
    ("judgment", "surfaced"),
    [
        (make_judgment("partial", surfaced_conflict=True), True),
        (make_judgment("incorrect", surfaced_conflict=False), False),
        (make_judgment("abstained_bad", method="rule", prompt_hash=None), None),
    ],
)
def test_judgment_is_stored(store: ResultStore, judgment: Judgment, surfaced: bool | None) -> None:
    key = UnitKey("p9", "brain", 2, 600)
    add_answered(store, key)
    before = untouched(store)
    store.add_judgment(key, "judge-x", judgment, model_calls=[call(1), call(2)])

    [row] = judgments(store)
    assert (row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]) == key
    assert row["label"] == judgment.label
    assert row["rationale"] == judgment.rationale
    assert row["surfaced_conflict"] is surfaced
    assert row["method"] == judgment.method
    assert row["prompt_hash"] == judgment.prompt_hash
    assert row["judge_model"] == "judge-x"
    assert row["error"] is None
    assert calls(store, key) == [("answer", 1), ("judge", 1), ("judge", 2)]
    [stored] = store.query("SELECT * FROM model_calls WHERE phase = 'judge' AND step = 2")
    for name in ModelCallRow.model_fields:
        assert stored[name] == getattr(call(2), name), name
    assert untouched(store) == before


def test_unjudged_attempt_is_stored_with_its_error(store: ResultStore) -> None:
    add_answered(store)
    store.add_judgment(KEY, "judge-x", None, "two invalid replies", [call(1), call(2)])
    [row] = judgments(store)
    assert row["error"] == "two invalid replies"
    assert row["judge_model"] == "judge-x"
    for name in ["label", "rationale", "surfaced_conflict", "method", "prompt_hash"]:
        assert row[name] is None, name
    assert calls(store) == [("answer", 1), ("judge", 1), ("judge", 2)]


def test_attempt_without_answer_or_error_can_be_judged(store: ResultStore) -> None:
    store.add_attempt(make_attempt(answer=None, budget_exhausted=True))
    store.add_judgment(KEY, "j", make_judgment("abstained_bad", method="rule"))
    assert [row["label"] for row in judgments(store)] == ["abstained_bad"]


# Refusals


@pytest.mark.parametrize(("judgment", "error"), [(None, None), (make_judgment(), "also an error")])
def test_exactly_one_of_judgment_and_error(
    store: ResultStore, judgment: Judgment | None, error: str | None
) -> None:
    add_answered(store)
    with pytest.raises(ValueError):
        store.add_judgment(KEY, "j", judgment, error, [call(1)])
    assert judgments(store) == []
    assert calls(store) == [("answer", 1)]

    store.add_judgment(KEY, "j", make_judgment("partial"), model_calls=[call(2)])
    with pytest.raises(ValueError):
        store.add_judgment(KEY, "j2", judgment, error, [call(1)])
    assert [(row["label"], row["judge_model"]) for row in judgments(store)] == [("partial", "j")]
    assert calls(store) == [("answer", 1), ("judge", 2)]


@pytest.mark.parametrize(
    "missing",
    [
        UnitKey("p2", "folder-raw", 0, -1),
        UnitKey("p1", "brain", 0, -1),
        UnitKey("p1", "folder-raw", 1, -1),
        UnitKey("p1", "folder-raw", 0, 60),
    ],
)
def test_attempt_must_exist(store: ResultStore, missing: UnitKey) -> None:
    add_answered(store)
    with pytest.raises(ValueError):
        store.add_judgment(missing, "j", make_judgment(), model_calls=[call(1)])
    assert judgments(store) == []
    assert calls(store, missing) == []


@pytest.mark.parametrize("judgment", [make_judgment(), None])
def test_errored_attempt_cannot_be_judged(store: ResultStore, judgment: Judgment | None) -> None:
    store.add_attempt(make_attempt(answer=None, error="timeout"))
    error = None if judgment else "judge failed"
    with pytest.raises(ValueError):
        store.add_judgment(KEY, "j", judgment, error, [call(1)])
    assert judgments(store) == []
    assert calls(store) == []


@pytest.mark.parametrize("phase", ["internalize", "answer", "tta", "env", "gen"])
def test_only_judge_calls_are_accepted(store: ResultStore, phase: str) -> None:
    add_answered(store)
    store.add_judgment(KEY, "j", make_judgment("partial"), model_calls=[call(1)])
    before = (judgments(store), store.query("SELECT * FROM model_calls ORDER BY phase, step"))
    with pytest.raises(ValueError):
        store.add_judgment(KEY, "j2", make_judgment(), model_calls=[call(2), call(3, phase=phase)])
    after = (judgments(store), store.query("SELECT * FROM model_calls ORDER BY phase, step"))
    assert after == before


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("judged_before", [False, True])
def test_failed_write_changes_nothing(store: ResultStore, judged_before: bool) -> None:
    add_answered(store)
    if judged_before:
        store.add_judgment(KEY, "j", make_judgment("partial"), model_calls=[call(1)])
    before = (judgments(store), calls(store))
    # A row the database cannot take: text where a count belongs.
    bad = ModelCallRow.model_construct(**(dict(call(3)) | {"tokens_in": "not-a-number"}))
    with pytest.raises((duckdb.Error, ValueError, TypeError)):
        store.add_judgment(KEY, "j2", make_judgment(), model_calls=[call(2), bad])
    assert (judgments(store), calls(store)) == before

    store.add_judgment(KEY, "j3", make_judgment("incorrect"), model_calls=[call(4)])
    assert [row["label"] for row in judgments(store)] == ["incorrect"]
    assert calls(store) == [("answer", 1), ("judge", 4)]


# Judging again


def test_judging_again_replaces_the_row_and_its_judge_calls(store: ResultStore) -> None:
    add_answered(store)
    before = untouched(store)

    store.add_judgment(KEY, "j1", make_judgment("partial"), model_calls=[call(1), call(2)])
    store.add_judgment(KEY, "j2", make_judgment("incorrect"), model_calls=[call(3)])
    assert [(r["label"], r["judge_model"]) for r in judgments(store)] == [("incorrect", "j2")]
    assert calls(store) == [("answer", 1), ("judge", 3)]

    store.add_judgment(KEY, "j3", None, "failed", [call(4), call(5)])
    [row] = judgments(store)
    assert (row["label"], row["rationale"], row["error"]) == (None, None, "failed")
    assert calls(store) == [("answer", 1), ("judge", 4), ("judge", 5)]

    # A judgment by rule has no calls, so the old ones still go.
    store.add_judgment(KEY, "j4", make_judgment("abstained_bad", method="rule", prompt_hash=None))
    [row] = judgments(store)
    assert (row["label"], row["error"], row["prompt_hash"]) == ("abstained_bad", None, None)
    assert calls(store) == [("answer", 1)]
    assert untouched(store) == before


def test_judging_one_key_leaves_the_others(store: ResultStore) -> None:
    others = [
        UnitKey("p2", "folder-raw", 0, -1),
        UnitKey("p1", "brain", 0, -1),
        UnitKey("p1", "folder-raw", 1, -1),
        UnitKey("p1", "folder-raw", 0, 60),
    ]
    for key in [KEY, *others]:
        add_answered(store, key)
        store.add_judgment(key, "old", make_judgment("partial"), model_calls=[call(1)])
    store.add_judgment(KEY, "new", make_judgment("correct"), model_calls=[call(2)])

    stored = {
        (r["probe_id"], r["arm"], r["repeat"], r["tta_offset"]): r["judge_model"]
        for r in judgments(store)
    }
    assert len(judgments(store)) == 5
    assert stored == {tuple(KEY): "new"} | {tuple(key): "old" for key in others}
    for key in others:
        assert calls(store, key) == [("answer", 1), ("judge", 1)]


# Dropping and replacing attempts


def test_drop_attempts_removes_judgments(store: ResultStore) -> None:
    dropped = [KEY, UnitKey("p2", "folder-raw", 1, -1)]
    kept = [UnitKey("p1", "brain", 0, -1), UnitKey("q1", "folder-raw", 0, -1)]
    for key in dropped + kept:
        instance = "inst-2" if key.probe_id == "q1" else "inst-1"
        store.add_attempt(make_attempt(key, instance_id=instance))
        store.add_judgment(key, "j", make_judgment(), model_calls=[call(1)])

    assert store.drop_attempts("inst-1", "folder-raw") == 2

    assert {(r["probe_id"], r["arm"]) for r in judgments(store)} == {
        ("p1", "brain"),
        ("q1", "folder-raw"),
    }
    assert [calls(store, key) for key in dropped] == [[], []]
    assert [calls(store, key) for key in kept] == [[("judge", 1)], [("judge", 1)]]

    # The same key added again starts unjudged.
    store.add_attempt(make_attempt())
    assert len(judgments(store)) == 2


def test_replacing_an_attempt_removes_its_judgment(store: ResultStore) -> None:
    store.add_attempt(make_attempt(answer=None, error="timeout"))
    # add_judgment refuses an errored attempt, and only an errored attempt can be replaced,
    # so the leftover row is written directly.
    store.query(
        'INSERT INTO judgments (probe_id, arm, "repeat", tta_offset, judge_model, error) '
        "VALUES (?, ?, ?, ?, 'j', 'left over')",
        list(KEY),
    )
    assert len(judgments(store)) == 1
    store.add_attempt(make_attempt())
    assert judgments(store) == []


def test_refused_attempt_keeps_the_judgment(store: ResultStore) -> None:
    add_answered(store)
    store.add_judgment(KEY, "j", make_judgment(), model_calls=[call(1)])
    with pytest.raises(ValueError):
        store.add_attempt(make_attempt())
    assert [row["label"] for row in judgments(store)] == ["correct"]
    assert calls(store) == [("answer", 1), ("judge", 1)]


# Files and threads


def test_judgments_survive_reopening(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as first:
        add_answered(first)
        first.add_judgment(KEY, "j", make_judgment("partial"), model_calls=[call(1)])
    with ResultStore(tmp_path) as second:
        assert [row["label"] for row in judgments(second)] == ["partial"]
        second.add_judgment(KEY, "j", make_judgment("correct"), model_calls=[call(2)])
        assert [row["label"] for row in judgments(second)] == ["correct"]
        assert calls(second) == [("answer", 1), ("judge", 2)]


def test_opening_a_file_without_the_table_adds_it(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as first:
        add_answered(first)
    connection = duckdb.connect(str(tmp_path / "results.duckdb"))
    connection.execute("DROP TABLE IF EXISTS judgments")
    connection.close()

    with ResultStore(tmp_path) as second:
        assert judgments(second) == []
        assert second.done_units() == {KEY}
        second.add_judgment(KEY, "j", make_judgment("partial"))
        assert [row["label"] for row in judgments(second)] == ["partial"]


def test_concurrent_judging(store: ResultStore) -> None:
    workers = 8
    rounds = 10
    for worker in range(workers):
        add_answered(store, UnitKey(f"w{worker}", "folder-raw", 0, -1))
    add_answered(store)
    barrier = Barrier(workers)

    def work(worker: int) -> None:
        own = UnitKey(f"w{worker}", "folder-raw", 0, -1)
        for _ in range(rounds):
            barrier.wait(timeout=10)
            store.add_judgment(own, "j", make_judgment(), model_calls=[call(1)])
            store.add_judgment(KEY, "j", make_judgment(), model_calls=[call(1), call(2)])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, range(workers)))

    # One row per key: the 8 own keys and the shared one.
    assert len(judgments(store)) == 9
    assert calls(store) == [("answer", 1), ("judge", 1), ("judge", 2)]
    # Shared key: 2 judge calls; own keys: 1 each. 2 + 8 = 10.
    [row] = store.query("SELECT count(*) AS n FROM model_calls WHERE phase = 'judge'")
    assert row["n"] == 10


# What a judge call served


def test_judging_keeps_the_calls_of_the_native_scores(store: ResultStore) -> None:
    add_answered(store)
    native = NativeScore(values={"j": 1.0})
    store.set_native_scores(KEY, "n", native, model_calls=[call(7, model="native-judge")])

    store.add_judgment(KEY, "j1", make_judgment("partial"), model_calls=[call(1)])
    store.add_judgment(KEY, "j2", None, "JudgeError: no", [call(2), call(3)])

    assert calls(store) == [("answer", 1), ("judge", 2), ("judge", 3), ("judge", 7)]
    found = store.query("SELECT * FROM model_calls ORDER BY phase, step")
    assert "purpose" in found[0]
    assert [row["purpose"] for row in found] == [None, "label", "label", "native"]
    assert [row["phase"] for row in found] == ["answer", "judge", "judge", "judge"]
