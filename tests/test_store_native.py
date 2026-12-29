"""Tests for the protocol of an instance and for native scores in memh.store."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pytest

from memh.benchmarks.native import NativeScore
from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.report.build import build_report
from memh.schema import Answer, Judgment, Probe
from memh.store import (
    DB_NAME,
    Attempt,
    ModelCallRow,
    ResultStore,
    RunMeta,
    ToolCallRow,
    UnitKey,
    UnitRecord,
)

KEY = UnitKey("p1", "folder-raw", 0, -1)
COLUMNS = {
    "probe_id",
    "arm",
    "repeat",
    "tta_offset",
    "metric",
    "value",
    "judge_model",
    "prompt_hash",
    "error",
}


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path) as made:
        yield made


def add_answered(store: ResultStore, key: UnitKey = KEY, instance_id: str = "inst-1") -> None:
    attempt = Attempt(
        probe_id=key.probe_id,
        arm=key.arm,
        repeat=key.repeat,
        tta_offset=key.tta_offset,
        instance_id=instance_id,
        benchmark="locomo",
        seed=7,
        answer=Answer(status="answered", answer="blue", confidence=0.5),
    )
    store.add_attempt(attempt, [call(1, "answer")])


def call(step: int = 1, phase: str = "judge", model: str = "judge-model") -> ModelCallRow:
    return ModelCallRow.model_validate(
        {
            "phase": phase,
            "step": step,
            "model": model,
            "prompt_sha256": f"hash-{step}",
            "tokens_in": 100,
            "tokens_out": 20,
            "latency_ms": 1.5,
            "finish_reason": "stop",
            "usage_estimated": False,
        }
    )


def scores(store: ResultStore, key: UnitKey = KEY) -> list[tuple[Any, ...]]:
    """(metric, value, judge model, prompt hash, error) of one key, by metric."""
    found = store.query(
        "SELECT * FROM native_scores "
        'WHERE probe_id = ? AND arm = ? AND "repeat" = ? AND tta_offset = ? ORDER BY metric',
        list(key),
    )
    return [
        (row["metric"], row["value"], row["judge_model"], row["prompt_hash"], row["error"])
        for row in found
    ]


def calls(store: ResultStore, key: UnitKey = KEY) -> list[tuple[str, int, str]]:
    found = store.query(
        "SELECT phase, step, model FROM model_calls "
        'WHERE probe_id = ? AND arm = ? AND "repeat" = ? AND tta_offset = ? '
        "ORDER BY phase, step",
        list(key),
    )
    return [(row["phase"], row["step"], row["model"]) for row in found]


def protocols(store: ResultStore) -> dict[str, str | None]:
    found = store.query("SELECT * FROM instances")
    return {row["instance_id"]: row.get("protocol") for row in found}


def make_probe(name: str, instance_id: str) -> Probe:
    return Probe(
        probe_id=name,
        instance_id=instance_id,
        question="q?",
        gold_answers=["g"],
        answer_kind="short",
        category="single",
        trust_tags=[],
    )


# The protocol of an instance


def test_an_instance_stores_its_protocol(store: ResultStore) -> None:
    store.add_instance("locomo", "a", [make_probe("p-a", "a")], {})
    store.add_instance("locomo", "b", [make_probe("p-b", "b")], {}, protocol="native")
    store.add_instance("locomo", "c", [make_probe("p-c", "c")], {}, protocol="trust")

    assert protocols(store) == {"a": "trust", "b": "native", "c": "trust"}


def test_a_store_from_before_holds_trust_instances(tmp_path: Path) -> None:
    db = duckdb.connect(str(tmp_path / DB_NAME))
    db.execute("CREATE TABLE instances (benchmark VARCHAR, instance_id VARCHAR)")
    db.execute("INSERT INTO instances VALUES ('locomo', 'old-1'), ('beam', 'old-2')")
    db.close()

    with ResultStore(tmp_path) as store:
        assert protocols(store) == {"old-1": "trust", "old-2": "trust"}
        store.add_instance("locomo", "new", [], {}, protocol="native")
        add_answered(store)
        store.set_native_scores(KEY, "judge-model", NativeScore(values={"j": 1.0}))

    with ResultStore(tmp_path) as store:  # and it opens again
        assert protocols(store) == {"old-1": "trust", "old-2": "trust", "new": "native"}
        assert scores(store) == [("j", 1.0, "judge-model", None, None)]


# Native scores


def test_one_row_per_metric(store: ResultStore) -> None:
    key = UnitKey("p9", "brain", 2, 600)
    add_answered(store, key)

    store.set_native_scores(
        key,
        "judge-x",
        NativeScore(values={"j": 1.0, "f1": 0.25, "other": 0.0}, prompt_hash="ph"),
        model_calls=[call(1), call(2)],
    )

    assert scores(store, key) == [
        ("f1", 0.25, "judge-x", "ph", None),
        ("j", 1.0, "judge-x", "ph", None),
        ("other", 0.0, "judge-x", "ph", None),
    ]
    assert set(store.query("SELECT * FROM native_scores")[0]) == COLUMNS
    assert calls(store, key) == [
        ("answer", 1, "judge-model"),
        ("judge", 1, "judge-model"),
        ("judge", 2, "judge-model"),
    ]
    assert store.query("SELECT * FROM judgments") == []


def test_an_error_has_neither_metric_nor_value(store: ResultStore) -> None:
    add_answered(store)

    store.set_native_scores(KEY, "judge-x", None, error="JudgeError: no", model_calls=[call(1)])

    assert scores(store) == [(None, None, "judge-x", None, "JudgeError: no")]
    assert calls(store) == [("answer", 1, "judge-model"), ("judge", 1, "judge-model")]


def test_setting_again_replaces_everything_of_the_key(store: ResultStore) -> None:
    other = UnitKey("p1", "folder-raw", 1, -1)
    add_answered(store)
    add_answered(store, other)
    kept = NativeScore(values={"j": 1.0})
    store.set_native_scores(other, "judge-x", kept, model_calls=[call(1)])
    store.set_native_scores(
        KEY,
        "old-judge",
        None,
        error="ModelError: down",
        model_calls=[call(1, model="old"), call(2, model="old")],
    )

    store.set_native_scores(
        KEY,
        "judge-x",
        NativeScore(values={"j": 0.0, "f1": 0.5}),
        model_calls=[call(1, model="new")],
    )

    assert scores(store) == [
        ("f1", 0.5, "judge-x", None, None),
        ("j", 0.0, "judge-x", None, None),
    ]
    assert calls(store) == [("answer", 1, "judge-model"), ("judge", 1, "new")]

    # Fewer metrics than before and no calls: nothing old stays.
    store.set_native_scores(KEY, "judge-x", NativeScore(values={"j": 1.0}))

    assert scores(store) == [("j", 1.0, "judge-x", None, None)]
    assert calls(store) == [("answer", 1, "judge-model")]
    assert scores(store, other) == [("j", 1.0, "judge-x", None, None)]
    assert calls(store, other) == [("answer", 1, "judge-model"), ("judge", 1, "judge-model")]


@pytest.mark.parametrize(
    ("score", "error"),
    [(None, None), (NativeScore(values={"j": 0.0}), "JudgeError: no")],
    ids=["neither", "both"],
)
def test_exactly_one_of_score_and_error(
    store: ResultStore, score: NativeScore | None, error: str | None
) -> None:
    add_answered(store)
    store.set_native_scores(KEY, "judge-x", NativeScore(values={"j": 1.0}), model_calls=[call(1)])

    with pytest.raises(ValueError):
        store.set_native_scores(KEY, "judge-y", score, error=error)

    assert scores(store) == [("j", 1.0, "judge-x", None, None)]
    assert calls(store) == [("answer", 1, "judge-model"), ("judge", 1, "judge-model")]


def test_a_failure_midway_leaves_what_was_there(store: ResultStore) -> None:
    add_answered(store)
    store.set_native_scores(KEY, "judge-x", NativeScore(values={"j": 1.0}), model_calls=[call(1)])
    # The second call cannot be written: its token count is not a number.
    unwritable = ModelCallRow.model_construct(**(dict(call(2)) | {"tokens_in": "many"}))

    with pytest.raises(Exception, match="many"):
        store.set_native_scores(
            KEY,
            "judge-y",
            NativeScore(values={"f1": 0.5}),
            model_calls=[call(1, model="new"), unwritable],
        )

    assert scores(store) == [("j", 1.0, "judge-x", None, None)]
    assert calls(store) == [("answer", 1, "judge-model"), ("judge", 1, "judge-model")]


def test_scores_go_when_their_attempt_goes(store: ResultStore) -> None:
    repeat = UnitKey("p1", "folder-raw", 1, -1)
    other_arm = UnitKey("p1", "none", 0, -1)
    other_instance = UnitKey("p2", "folder-raw", 0, -1)
    add_answered(store)
    add_answered(store, repeat)
    add_answered(store, other_arm)
    add_answered(store, other_instance, "inst-2")
    for key in (KEY, repeat, other_arm, other_instance):
        store.set_native_scores(key, "judge-x", NativeScore(values={"j": 1.0, "f1": 0.5}))

    assert store.drop_attempts("inst-1", "folder-raw") == 2

    assert scores(store, KEY) == []
    assert scores(store, repeat) == []
    assert len(scores(store, other_arm)) == 2
    assert len(scores(store, other_instance)) == 2


# What a judge call served


LABEL = Judgment(label="correct", rationale="r", method="llm")
SCORE = NativeScore(values={"j": 1.0})


def model_call_columns(store: ResultStore) -> list[tuple[str, str]]:
    found = store.query(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_name = 'model_calls' ORDER BY ordinal_position"
    )
    return [(row["column_name"], row["data_type"]) for row in found]


def purposes(store: ResultStore, key: UnitKey = KEY) -> list[tuple[str, str, str | None]]:
    """(phase, model, purpose) of the calls of one key, by phase and model."""
    assert "purpose" in [name for name, _ in model_call_columns(store)]
    found = store.query(
        "SELECT * FROM model_calls "
        'WHERE probe_id = ? AND arm = ? AND "repeat" = ? AND tta_offset = ?',
        list(key),
    )
    return sorted(
        ((row["phase"], row["model"], row["purpose"]) for row in found),
        key=lambda one: (one[0], one[1], str(one[2])),
    )


def grade_label(
    store: ResultStore, model: str, key: UnitKey = KEY, *, error: str | None = None
) -> None:
    judgment = None if error else LABEL
    store.add_judgment(key, "j", judgment, error, [call(1, model=model)])


def grade_scores(
    store: ResultStore, model: str, key: UnitKey = KEY, *, error: str | None = None
) -> None:
    score = None if error else SCORE
    calls_made = [call(1, model=model), call(2, model=model)]
    store.set_native_scores(key, "j", score, error, calls_made)


ANSWER_CALL = ("answer", "judge-model", None)


def labelled(model: str) -> list[tuple[str, str, str | None]]:
    return [("judge", model, "label")]


def natived(model: str) -> list[tuple[str, str, str | None]]:
    return [("judge", model, "native")] * 2


def test_the_purpose_is_the_last_column_of_model_calls(store: ResultStore) -> None:
    columns = model_call_columns(store)

    assert columns[-1] == ("purpose", "VARCHAR")
    assert [name for name, _ in columns[-2:]] == ["usage_estimated", "purpose"]


@pytest.mark.parametrize("label_first", [True, False], ids=["label-first", "native-first"])
def test_each_grading_keeps_the_calls_of_the_other(store: ResultStore, label_first: bool) -> None:
    add_answered(store)
    steps = [lambda: grade_label(store, "lab"), lambda: grade_scores(store, "nat")]

    for step in steps if label_first else reversed(steps):
        step()

    assert sorted(calls(store)) == [
        ("answer", 1, "judge-model"),
        ("judge", 1, "lab"),
        ("judge", 1, "nat"),
        ("judge", 2, "nat"),
    ]
    assert purposes(store) == [ANSWER_CALL, *labelled("lab"), *natived("nat")]
    assert [row["label"] for row in store.query("SELECT * FROM judgments")] == ["correct"]
    assert scores(store) == [("j", 1.0, "j", None, None)]


@pytest.mark.parametrize("error", [None, "JudgeError: no"], ids=["result", "error"])
def test_each_grading_replaces_only_its_own_calls(store: ResultStore, error: str | None) -> None:
    other = UnitKey("p1", "folder-raw", 1, -1)
    add_answered(store)
    add_answered(store, other)
    for key in (KEY, other):
        grade_label(store, "lab-1", key)
        grade_scores(store, "nat-1", key)

    grade_label(store, "lab-2", error=error)

    assert purposes(store) == [ANSWER_CALL, *labelled("lab-2"), *natived("nat-1")]

    grade_scores(store, "nat-2", error=error)

    assert purposes(store) == [ANSWER_CALL, *labelled("lab-2"), *natived("nat-2")]

    grade_label(store, "lab-3")

    assert purposes(store) == [ANSWER_CALL, *labelled("lab-3"), *natived("nat-2")]
    assert purposes(store, other) == [ANSWER_CALL, *labelled("lab-1"), *natived("nat-1")]


def test_grading_again_without_calls_removes_only_its_own(store: ResultStore) -> None:
    add_answered(store)
    grade_label(store, "lab")
    grade_scores(store, "nat")

    store.add_judgment(KEY, "j", LABEL)

    assert purposes(store) == [ANSWER_CALL, *natived("nat")]

    grade_label(store, "lab")
    store.set_native_scores(KEY, "j", SCORE)

    assert purposes(store) == [ANSWER_CALL, *labelled("lab")]


def test_a_failed_grading_leaves_the_calls_of_both(store: ResultStore) -> None:
    add_answered(store)
    grade_label(store, "lab")
    grade_scores(store, "nat")
    unwritable = ModelCallRow.model_construct(**(dict(call(2)) | {"tokens_in": "many"}))
    before = [ANSWER_CALL, *labelled("lab"), *natived("nat")]

    with pytest.raises(Exception, match="many"):
        store.add_judgment(KEY, "j", LABEL, model_calls=[call(1, model="new"), unwritable])
    assert purposes(store) == before

    with pytest.raises(Exception, match="many"):
        store.set_native_scores(KEY, "j", SCORE, model_calls=[call(1, model="new"), unwritable])
    assert purposes(store) == before


def test_calls_of_attempts_and_units_have_no_purpose(store: ResultStore) -> None:
    add_answered(store)
    unit = Attempt(
        probe_id="e1", arm="folder-raw", repeat=0, instance_id="i", benchmark="b", seed=1
    )
    env_calls = [call(1, "env"), call(2, "env")]
    store.add_units([UnitRecord(unit, {}, env_calls, list[ToolCallRow](), [])])

    assert purposes(store) == [ANSWER_CALL]
    assert purposes(store, unit.key()) == [("env", "judge-model", None)] * 2


def test_dropping_attempts_removes_the_calls_of_every_purpose(store: ResultStore) -> None:
    other = UnitKey("p2", "folder-raw", 0, -1)
    add_answered(store)
    add_answered(store, other, "inst-2")
    for key in (KEY, other):
        grade_label(store, "lab", key)
        grade_scores(store, "nat", key)
    both = [ANSWER_CALL, *labelled("lab"), *natived("nat")]
    assert purposes(store) == both

    assert store.drop_attempts("inst-1", "folder-raw") == 1

    assert purposes(store) == []
    assert purposes(store, other) == both


@pytest.mark.parametrize("anew", ["add_attempt", "add_units"])
def test_storing_an_attempt_anew_removes_the_calls_of_every_purpose(
    store: ResultStore, anew: str
) -> None:
    errored = Attempt(
        probe_id=KEY.probe_id,
        arm=KEY.arm,
        repeat=KEY.repeat,
        instance_id="inst-1",
        benchmark="locomo",
        seed=7,
        error="ModelError: down",
    )
    store.add_attempt(errored, [call(1, "answer")])
    grade_scores(store, "nat", error="JudgeError: x")
    assert purposes(store) == [ANSWER_CALL, *natived("nat")]
    # add_judgment refuses an errored attempt, so its call is written directly.
    store.query(
        'INSERT INTO model_calls (probe_id, arm, "repeat", tta_offset, phase, model, purpose) '
        "VALUES (?, ?, ?, ?, 'judge', 'lab', 'label')",
        list(KEY),
    )
    new = errored.model_copy(update={"error": None})

    if anew == "add_attempt":
        store.add_attempt(new, [call(1, "answer", model="again")])
    else:
        store.add_units([UnitRecord(new, {}, [call(1, "answer", model="again")], [], [])])

    assert purposes(store) == [("answer", "again", None)]


# A run from before the column


def make_config() -> RunConfig:
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model="m")
    return RunConfig(
        run_name="old",
        models=Models(agent=endpoint, judge=endpoint.model_copy(update={"model": "other"})),
        arms=[FolderArm(type="folder", variant="raw")],
        benchmarks={"locomo": {}},
    )


def make_old_store(run_dir: Path, keys: list[UnitKey]) -> list[dict[str, Any]]:
    """A graded run without the column `purpose`; returns its model calls."""
    with ResultStore(run_dir) as store:
        created = datetime(2026, 3, 1, 12, tzinfo=UTC)
        store.begin_run(
            make_config(), RunMeta(run_id="old-1", created_at=created, harness_version="1")
        )
        store.add_instance("locomo", "inst-1", [make_probe(k.probe_id, "inst-1") for k in keys], {})
        for key in keys:
            add_answered(store, key)
        grade_scores(store, "old-nat", keys[0])
        grade_label(store, "old-lab", keys[1])
    db = duckdb.connect(str(run_dir / DB_NAME))
    db.execute("ALTER TABLE model_calls DROP COLUMN IF EXISTS purpose")
    db.close()
    db = duckdb.connect(str(run_dir / DB_NAME))
    cursor = db.execute("SELECT * FROM model_calls ORDER BY ALL")
    names = [column[0] for column in cursor.description]
    found = [dict(zip(names, values, strict=True)) for values in cursor.fetchall()]
    db.close()
    return found


def all_calls(store: ResultStore) -> list[dict[str, Any]]:
    return store.query("SELECT * FROM model_calls ORDER BY ALL")


def test_opening_an_older_run_adds_the_column_and_keeps_every_row(tmp_path: Path) -> None:
    keys = [KEY, UnitKey("p2", "folder-raw", 0, -1)]
    before = make_old_store(tmp_path, keys)
    assert len(before) == 5  # 2 answer calls, 2 native and 1 label

    with ResultStore(tmp_path) as store:
        assert model_call_columns(store)[-1] == ("purpose", "VARCHAR")
        assert all_calls(store) == [row | {"purpose": None} for row in before]

    with ResultStore(tmp_path) as store:  # opening it again changes nothing
        assert [name for name, _ in model_call_columns(store)].count("purpose") == 1
        assert all_calls(store) == [row | {"purpose": None} for row in before]

    assert build_report(tmp_path).is_file()


@pytest.mark.parametrize("label_first", [True, False], ids=["label-first", "native-first"])
def test_either_grading_replaces_the_judge_calls_of_an_older_run(
    tmp_path: Path, label_first: bool
) -> None:
    keys = [KEY, UnitKey("p2", "folder-raw", 0, -1)]
    make_old_store(tmp_path, keys)

    with ResultStore(tmp_path) as store:
        # keys[0] has the old calls of a native grading, keys[1] those of a label.
        for key in keys:
            if label_first:
                grade_label(store, "lab", key)
                assert purposes(store, key) == [ANSWER_CALL, *labelled("lab")]
                grade_scores(store, "nat", key)
            else:
                grade_scores(store, "nat", key)
                assert purposes(store, key) == [ANSWER_CALL, *natived("nat")]
                grade_label(store, "lab", key)
            assert purposes(store, key) == [ANSWER_CALL, *labelled("lab"), *natived("nat")]

    with ResultStore(tmp_path) as store:  # opening again keeps the purposes
        for key in keys:
            assert purposes(store, key) == [ANSWER_CALL, *labelled("lab"), *natived("nat")]

    assert build_report(tmp_path).is_file()
