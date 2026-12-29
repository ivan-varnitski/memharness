"""Tests for ResultStore.add_units, drop_units and the table env_native_scores."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import duckdb
import pytest

from memh.schema import Answer, Judgment, UsageRecord
from memh.store import (
    Attempt,
    HumanLabel,
    Internalization,
    ModelCallRow,
    ResultStore,
    ToolCallRow,
    UnitKey,
    UnitRecord,
)

# Every table that holds something belonging to a unit.
TABLES = ("attempts", "model_calls", "tool_calls", "judgments", "usage_background")
SCORES = "env_native_scores"
ALL_TABLES = (*TABLES, SCORES)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path) as opened:
        yield opened


def model_call(step: int, tokens_in: int) -> ModelCallRow:
    return ModelCallRow(
        phase="env",
        step=step,
        model="fake",
        prompt_sha256="ab" * 32,
        tokens_in=tokens_in,
        tokens_out=1,
        latency_ms=0.0,
        finish_reason="stop",
        usage_estimated=False,
    )


def tool_call(step: int, tool: str) -> ToolCallRow:
    return ToolCallRow(
        phase="env",
        step=step,
        tool=tool,
        args={"n": step},
        result_chars=3,
        duration_ms=1.0,
        is_error=False,
        source_ids=None,
    )


def usage(tokens_in: int) -> UsageRecord:
    return UsageRecord(model="extract", tokens_in=tokens_in, tokens_out=2, calls=1, wall_s=0.5)


def unit(
    probe_id: str,
    *,
    repeat: int = 0,
    arm: str = "brain",
    mark: int = 1,
    error: str | None = None,
    scores: dict[str, float] | None = None,
) -> UnitRecord:
    """One unit; `mark` shows up in every row that belongs to it."""
    answer = Answer(status="answered", answer=f"a{mark}", confidence=0.5)
    attempt = Attempt(
        probe_id=probe_id,
        instance_id="inst-1",
        benchmark="pm",
        arm=arm,
        repeat=repeat,
        seed=mark,
        answer=None if error else answer,
        turns=mark,
        error=error,
    )
    if error:
        return UnitRecord(attempt=attempt, scores={}, model_calls=[], tool_calls=[], usage=[])
    return UnitRecord(
        attempt=attempt,
        scores={"recall": mark / 8, "precision": mark / 16} if scores is None else scores,
        model_calls=[model_call(1, mark), model_call(2, mark + 1)],
        tool_calls=[tool_call(1, f"tool-{mark}")],
        usage=[usage(mark)],
    )


def key(probe_id: str, repeat: int = 0, arm: str = "brain") -> UnitKey:
    return UnitKey(probe_id, arm, repeat, -1)


def rows(store: ResultStore, table: str) -> list[dict[str, Any]]:
    return store.query(f"SELECT * FROM {table}")


def of(store: ResultStore, table: str, wanted: UnitKey) -> list[dict[str, Any]]:
    return store.query(
        f'SELECT * FROM {table} WHERE probe_id = ? AND arm = ? AND "repeat" = ? AND tta_offset = ?',
        list(wanted),
    )


def scores_of(store: ResultStore, wanted: UnitKey) -> dict[str, float]:
    found = of(store, SCORES, wanted)
    by_name = {row["name"]: row["value"] for row in found}
    assert len(by_name) == len(found)
    return by_name


def counts(store: ResultStore, wanted: UnitKey) -> tuple[int, ...]:
    """Rows of one unit in ALL_TABLES."""
    return tuple(len(of(store, table, wanted)) for table in ALL_TABLES)


def test_unit_record_is_a_frozen_dataclass() -> None:
    record = unit("u1")

    with pytest.raises(FrozenInstanceError):
        record.scores = {}  # type: ignore[misc]


def test_the_scores_table_has_the_unit_key_name_and_value(store: ResultStore) -> None:
    store.add_units([unit("u1", repeat=3, mark=4)])

    found = rows(store, SCORES)

    assert all(
        set(row) == {"probe_id", "arm", "repeat", "tta_offset", "name", "value"} for row in found
    )
    # recall = 4 / 8, precision = 4 / 16
    assert sorted(tuple(row.values()) for row in found) == [
        ("u1", "brain", 3, -1, "precision", 0.25),
        ("u1", "brain", 3, -1, "recall", 0.5),
    ]


def test_add_units_writes_everything_of_every_unit(store: ResultStore) -> None:
    store.add_units([unit("u1", mark=2), unit("u2", mark=6), unit("u3", mark=1, scores={})])

    for probe_id, mark in (("u1", 2), ("u2", 6), ("u3", 1)):
        (attempt,) = of(store, "attempts", key(probe_id))
        assert (attempt["turns"], attempt["answer_text"]) == (mark, f"a{mark}")
        assert (attempt["instance_id"], attempt["benchmark"]) == ("inst-1", "pm")
        calls = of(store, "model_calls", key(probe_id))
        assert sorted(row["tokens_in"] for row in calls) == [mark, mark + 1]
        assert [row["tool"] for row in of(store, "tool_calls", key(probe_id))] == [f"tool-{mark}"]
        spent = of(store, "usage_background", key(probe_id))
        assert [(row["model"], row["tokens_in"]) for row in spent] == [("extract", mark)]
        assert {(row["instance_id"], row["benchmark"]) for row in spent} == {("inst-1", "pm")}
    assert scores_of(store, key("u1")) == {"recall": 0.25, "precision": 0.125}
    assert scores_of(store, key("u2")) == {"recall": 0.75, "precision": 0.375}
    assert scores_of(store, key("u3")) == {}


def test_add_units_replaces_errored_attempts(store: ResultStore) -> None:
    store.add_units([unit("u1", error="boom"), unit("u2", error="boom")])
    assert counts(store, key("u1")) == (1, 0, 0, 0, 0, 0)

    store.add_units([unit("u1", mark=2), unit("u2", mark=3)])

    assert len(rows(store, "attempts")) == 2
    assert {row["error"] for row in rows(store, "attempts")} == {None}
    assert counts(store, key("u1")) == (1, 2, 1, 0, 1, 2)
    assert counts(store, key("u2")) == (1, 2, 1, 0, 1, 2)


def test_add_units_stores_answers_with_lone_surrogates(store: ResultStore) -> None:
    plain = unit("u1", mark=2)
    answer = Answer(
        status="answered",
        answer="day\ud83d one",
        alternatives=["\udc00", "kept \U0001f600"],
        citations=["c\udfff"],
        confidence=0.5,
    )
    broken = unit("u2", mark=3)
    attempt = broken.attempt.model_copy(update={"answer": answer})
    call = tool_call(1, "act").model_copy(update={"args": {"log": ["day\ud83d one"]}})

    store.add_units([plain, UnitRecord(attempt, {"recall": 0.5}, [], [call], [])])

    (row,) = of(store, "attempts", key("u2"))
    assert row["answer_text"] == "day? one"
    assert Answer.model_validate_json(row["answer_json"]) == Answer(
        status="answered",
        answer="day? one",
        alternatives=["?", "kept \U0001f600"],
        citations=["c?"],
        confidence=0.5,
    )
    assert len(of(store, "tool_calls", key("u2"))) == 1
    assert of(store, "attempts", key("u1"))[0]["answer_text"] == "a2"
    # The caller's attempt is left as it was.
    assert attempt.answer is not None
    assert attempt.answer.answer == "day\ud83d one"
    assert attempt.answer.alternatives == ["\udc00", "kept \U0001f600"]


@pytest.mark.parametrize("position", [0, 2])
def test_add_units_refuses_a_succeeded_key_and_writes_nothing(
    store: ResultStore, position: int
) -> None:
    store.add_units([unit("u1", mark=1)])
    store.add_units([unit("u2", error="boom")])
    batch = [unit("u2", mark=5), unit("u3", mark=6)]
    batch.insert(position, unit("u1", mark=7))

    with pytest.raises(ValueError):
        store.add_units(batch)

    assert counts(store, key("u1")) == (1, 2, 1, 0, 1, 2)
    assert of(store, "attempts", key("u1"))[0]["answer_text"] == "a1"
    assert of(store, "attempts", key("u2"))[0]["error"] == "boom"
    assert counts(store, key("u3")) == (0, 0, 0, 0, 0, 0)


def refuse_inserts(store: ResultStore, table: str) -> None:
    """Leave only the columns that find a unit's rows: deletes work, inserts fail."""
    store.query(f"DROP TABLE IF EXISTS {table}")
    store.query(
        f'CREATE TABLE {table} (probe_id VARCHAR, arm VARCHAR, "repeat" BIGINT, '
        "tta_offset BIGINT, instance_id VARCHAR, benchmark VARCHAR, position BIGINT)"
    )


@pytest.mark.parametrize("broken", ["model_calls", "tool_calls", "usage_background", SCORES])
def test_add_units_is_one_transaction(store: ResultStore, broken: str) -> None:
    refuse_inserts(store, broken)
    bare = UnitRecord(
        attempt=unit("u1").attempt, scores={}, model_calls=[], tool_calls=[], usage=[]
    )

    # The first unit needs no row in the broken table; the second does.
    with pytest.raises(duckdb.Error):
        store.add_units([bare, unit("u2")])

    for table in ALL_TABLES:
        if table != broken:
            assert rows(store, table) == [], table


def judge(store: ResultStore, wanted: UnitKey) -> None:
    judgment = Judgment(label="correct", rationale="r", method="rule")
    store.add_judgment(wanted, "judge-model", judgment, model_calls=[])


def four_units(store: ResultStore) -> list[UnitKey]:
    store.add_units(
        [unit("u1", mark=1), unit("u1", repeat=1, mark=2), unit("u1", arm="other", mark=3)]
    )
    store.add_units([unit("u2", mark=4)])
    keys = [key("u1"), key("u1", 1), key("u1", arm="other"), key("u2")]
    for one in keys:
        judge(store, one)
    return keys


def test_drop_units_removes_everything_of_the_named_units_only(store: ResultStore) -> None:
    keys = four_units(store)
    before = {one: counts(store, one) for one in keys}
    assert set(before.values()) == {(1, 2, 1, 1, 1, 2)}

    # A key without anything stored does no harm.
    store.drop_units([keys[0], keys[3], key("never-stored")])

    assert counts(store, keys[0]) == (0, 0, 0, 0, 0, 0)
    assert counts(store, keys[3]) == (0, 0, 0, 0, 0, 0)
    assert counts(store, keys[1]) == before[keys[1]]
    assert counts(store, keys[2]) == before[keys[2]]


def test_drop_units_removes_the_human_labels_of_those_units(store: ResultStore) -> None:
    store.add_units([unit("u1"), unit("u2")])
    store.set_human_labels(
        [HumanLabel(**key(name)._asdict(), label="correct") for name in ("u1", "u2")]
    )

    store.drop_units([key("u1")])

    assert [row["probe_id"] for row in rows(store, "human_labels")] == ["u2"]


def test_a_dropped_unit_can_be_added_again(store: ResultStore) -> None:
    store.add_units([unit("u1", mark=1)])

    store.drop_units([key("u1")])
    store.add_units([unit("u1", mark=2)])

    assert scores_of(store, key("u1")) == {"recall": 0.25, "precision": 0.125}


@pytest.mark.parametrize("broken", ALL_TABLES)
def test_drop_units_is_one_transaction(store: ResultStore, broken: str) -> None:
    keys = four_units(store)
    others = [table for table in ALL_TABLES if table != broken]
    before = {table: len(rows(store, table)) for table in others}
    store.query(f"DROP TABLE {broken}")

    with pytest.raises(duckdb.Error):
        store.drop_units(keys[:2])

    assert {table: len(rows(store, table)) for table in others} == before


def summed(
    position: int, *, instance: str = "inst-1", arm: str = "brain", tokens_in: int = 7
) -> Internalization:
    """The internalization of one repeat: its position is the repeat."""
    return Internalization(
        benchmark="pm",
        instance_id=instance,
        arm=arm,
        position=position,
        tokens_in=tokens_in,
        tokens_out=3,
        wall_ms=12.0,
        quiesce_ms=4.0,
        pending=1,
        snapshot_path="",
    )


def internalization_usage(store: ResultStore) -> list[tuple[Any, ...]]:
    """(instance, arm, position, tokens in) of the usage that belongs to no unit."""
    found = store.query(
        "SELECT instance_id, arm, position, tokens_in FROM usage_background "
        "WHERE probe_id IS NULL ORDER BY ALL"
    )
    return [tuple(row.values()) for row in found]


def stored_positions(store: ResultStore) -> list[tuple[Any, ...]]:
    found = store.query("SELECT instance_id, arm, position FROM internalizations ORDER BY ALL")
    return [tuple(row.values()) for row in found]


def test_add_units_writes_the_internalization_and_its_usage(store: ResultStore) -> None:
    store.add_units([unit("u1", mark=2)], summed(0, tokens_in=41), [usage(100), usage(200)])
    store.add_units(
        [unit("u1", repeat=1)], internalization=summed(1), internalization_usage=[usage(300)]
    )

    assert store.internalizations("inst-1", "brain") == [summed(0, tokens_in=41), summed(1)]
    assert internalization_usage(store) == [
        ("inst-1", "brain", 0, 100),
        ("inst-1", "brain", 0, 200),
        ("inst-1", "brain", 1, 300),
    ]
    # The units keep their own usage.
    assert [row["tokens_in"] for row in of(store, "usage_background", key("u1"))] == [2]


def test_a_refused_unit_leaves_no_internalization(store: ResultStore) -> None:
    store.add_units([unit("u1")])

    with pytest.raises(ValueError):
        store.add_units([unit("u1", mark=2)], summed(0), [usage(100)])

    assert stored_positions(store) == []
    assert internalization_usage(store) == []


def test_a_refused_internalization_leaves_no_unit(store: ResultStore) -> None:
    store.add_units([unit("u1")], summed(0), [usage(100)])

    with pytest.raises(ValueError):
        store.add_units([unit("u2")], summed(0), [usage(200)])

    assert counts(store, key("u2")) == (0, 0, 0, 0, 0, 0)
    assert internalization_usage(store) == [("inst-1", "brain", 0, 100)]


@pytest.mark.parametrize("broken", ["internalizations", "usage_background"])
def test_units_are_not_written_without_their_internalization(
    store: ResultStore, broken: str
) -> None:
    refuse_inserts(store, broken)
    bare = UnitRecord(
        attempt=unit("u1").attempt, scores={}, model_calls=[], tool_calls=[], usage=[]
    )

    with pytest.raises(duckdb.Error):
        store.add_units([bare], summed(0), [usage(100)])

    assert rows(store, "attempts") == []
    if broken != "internalizations":
        assert rows(store, "internalizations") == []


def four_internalizations(store: ResultStore) -> None:
    store.add_units([unit("u1", mark=1)], summed(0), [usage(100)])
    store.add_units([unit("u1", repeat=1, mark=2)], summed(1), [usage(200)])
    store.add_units([unit("u1", arm="other", mark=3)], summed(1, arm="other"), [usage(300)])
    store.add_internalization(summed(1, instance="inst-2"), [usage(400)])


def test_drop_units_removes_the_named_internalization_only(store: ResultStore) -> None:
    four_internalizations(store)

    store.drop_units([key("u1", 1)], internalization=("inst-1", "brain", 1))

    assert stored_positions(store) == [
        ("inst-1", "brain", 0),
        ("inst-1", "other", 1),
        ("inst-2", "brain", 1),
    ]
    assert internalization_usage(store) == [
        ("inst-1", "brain", 0, 100),
        ("inst-1", "other", 1, 300),
        ("inst-2", "brain", 1, 400),
    ]
    assert counts(store, key("u1", 1)) == (0, 0, 0, 0, 0, 0)
    assert counts(store, key("u1")) == (1, 2, 1, 0, 1, 2)
    assert counts(store, key("u1", arm="other")) == (1, 2, 1, 0, 1, 2)


def test_drop_units_without_an_internalization_keeps_them_all(store: ResultStore) -> None:
    four_internalizations(store)

    store.drop_units([key("u1", 1)])

    assert len(stored_positions(store)) == 4
    assert len(internalization_usage(store)) == 4


def test_drop_units_drops_an_internalization_without_units_and_ignores_a_missing_one(
    store: ResultStore,
) -> None:
    four_internalizations(store)

    store.drop_units([], internalization=("inst-2", "brain", 1))
    store.drop_units([], internalization=("inst-9", "brain", 0))

    assert len(stored_positions(store)) == 3
    assert [row[0] for row in internalization_usage(store)] == ["inst-1"] * 3
    assert len(rows(store, "attempts")) == 3


@pytest.mark.parametrize("broken", ["internalizations", "usage_background"])
def test_drop_units_and_the_internalization_are_one_transaction(
    store: ResultStore, broken: str
) -> None:
    four_internalizations(store)
    others = [name for name in (*ALL_TABLES, "internalizations") if name != broken]
    before = {table: len(rows(store, table)) for table in others}
    store.query(f"DROP TABLE {broken}")

    with pytest.raises(duckdb.Error):
        store.drop_units([key("u1", 1)], internalization=("inst-1", "brain", 1))

    assert {table: len(rows(store, table)) for table in others} == before


def test_drop_attempts_removes_the_scores_of_that_instance_and_arm(store: ResultStore) -> None:
    store.add_units([unit("u1", mark=1), unit("u1", repeat=1), unit("u1", arm="other", mark=4)])

    assert store.drop_attempts("inst-1", "brain") == 2

    # recall = 4 / 8, precision = 4 / 16
    assert {(row["arm"], row["name"], row["value"]) for row in rows(store, SCORES)} == {
        ("other", "recall", 0.5),
        ("other", "precision", 0.25),
    }
    assert len(rows(store, SCORES)) == 2


def test_a_store_from_before_the_scores_table_gets_it(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as first:
        first.add_attempt(unit("u1").attempt)
    database = duckdb.connect(str(tmp_path / "results.duckdb"))
    database.execute(f"DROP TABLE IF EXISTS {SCORES}")
    database.close()

    with ResultStore(tmp_path) as again:
        assert rows(again, SCORES) == []
        again.add_units([unit("u2", mark=2)])

        assert len(rows(again, SCORES)) == 2
        assert len(rows(again, "attempts")) == 2
