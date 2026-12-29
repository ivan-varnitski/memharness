"""Tests for the internalization records of memh.store."""

from pathlib import Path
from typing import Any

import duckdb
import pytest
from pydantic import ValidationError

from memh.schema import Answer
from memh.store import Attempt, Internalization, ResultStore

FIELDS = {
    "benchmark",
    "instance_id",
    "arm",
    "position",
    "tokens_in",
    "tokens_out",
    "exhausted_sources",
    "wall_ms",
    "quiesce_ms",
    "pending",
    "snapshot_path",
}


def make_row(position: int = 0, **changes: Any) -> Internalization:
    values: dict[str, Any] = {
        "benchmark": "lme",
        "instance_id": "lme-1",
        "arm": "folder-raw",
        "position": position,
        "wall_ms": 12.5,
        "quiesce_ms": 0.25,
        "pending": 0,
        "snapshot_path": f"/snapshots/lme-1/folder-raw/{position}",
    }
    return Internalization(**(values | changes))


def make_attempt(instance_id: str = "lme-1", arm: str = "folder-raw", repeat: int = 0) -> Attempt:
    return Attempt(
        probe_id=f"{instance_id}-p",
        instance_id=instance_id,
        benchmark="lme",
        arm=arm,
        repeat=repeat,
        seed=7,
        answer=Answer(status="answered", answer="blue", confidence=0.5),
    )


def test_internalization_token_counts_default_to_zero() -> None:
    row = make_row()

    assert (row.tokens_in, row.tokens_out) == (0, 0)


def test_exhausted_sources_default_to_zero_and_are_stored(tmp_path: Path) -> None:
    assert make_row().exhausted_sources == 0
    rows = [make_row(0), make_row(1, exhausted_sources=3, tokens_in=8, pending=2)]
    with ResultStore(tmp_path) as store:
        for row in rows:
            store.add_internalization(row)

        assert store.internalizations("lme-1", "folder-raw") == rows
        found = store.query("SELECT exhausted_sources FROM internalizations ORDER BY position")

    assert found == [{"exhausted_sources": 0}, {"exhausted_sources": 3}]


def test_internalization_is_frozen() -> None:
    row = make_row()

    with pytest.raises(ValidationError):
        row.pending = 4  # type: ignore[misc]


def test_rows_come_back_equal_and_ordered_by_position(tmp_path: Path) -> None:
    # 10 sorts before 2 as text, so this also asks for numeric order.
    rows = {
        5: make_row(5, tokens_in=100, tokens_out=40, pending=3, wall_ms=1500.5),
        0: make_row(0),
        10: make_row(10, quiesce_ms=600000.0),
        2: make_row(2, benchmark="locomo", snapshot_path="/elsewhere/x y"),
    }
    with ResultStore(tmp_path) as store:
        for row in rows.values():
            store.add_internalization(row)

        found = store.internalizations("lme-1", "folder-raw")

    assert found == [rows[0], rows[2], rows[5], rows[10]]


def test_rows_are_listed_per_instance_and_arm(tmp_path: Path) -> None:
    mine = make_row(1)
    other_arm = make_row(1, arm="brain", pending=1)
    other_instance = make_row(1, instance_id="lme-2", pending=2)
    with ResultStore(tmp_path) as store:
        for row in (mine, other_arm, other_instance):
            store.add_internalization(row)

        assert store.internalizations("lme-1", "folder-raw") == [mine]
        assert store.internalizations("lme-1", "brain") == [other_arm]
        assert store.internalizations("lme-2", "folder-raw") == [other_instance]
        assert store.internalizations("lme-2", "brain") == []


def test_table_is_named_internalizations_and_has_the_fields(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_internalization(make_row(3, tokens_in=8, tokens_out=9, pending=2))

        found = store.query("SELECT * FROM internalizations")

    assert len(found) == 1
    assert FIELDS <= set(found[0])
    assert (found[0]["position"], found[0]["tokens_in"], found[0]["pending"]) == (3, 8, 2)


def test_rows_survive_reopening(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_internalization(make_row(4, pending=6))

    with ResultStore(tmp_path) as store:
        assert store.internalizations("lme-1", "folder-raw") == [make_row(4, pending=6)]


@pytest.mark.parametrize("changes", [{}, {"pending": 9, "wall_ms": 1.0}, {"benchmark": "beam"}])
def test_second_row_for_the_same_key_is_refused(tmp_path: Path, changes: dict[str, Any]) -> None:
    with ResultStore(tmp_path) as store:
        store.add_internalization(make_row(2))

        with pytest.raises(ValueError):
            store.add_internalization(make_row(2, **changes))

        assert store.internalizations("lme-1", "folder-raw") == [make_row(2)]
        # The store stays usable after the refusal.
        store.add_internalization(make_row(3))
        assert len(store.internalizations("lme-1", "folder-raw")) == 2


def test_drop_attempts_removes_internalizations_of_that_instance_and_arm(tmp_path: Path) -> None:
    other_arm = make_row(0, arm="brain")
    other_instance = make_row(0, instance_id="lme-2")
    with ResultStore(tmp_path) as store:
        for row in (make_row(0), make_row(1), make_row(2), other_arm, other_instance):
            store.add_internalization(row)
        store.add_attempt(make_attempt(repeat=0))
        store.add_attempt(make_attempt(repeat=1))
        store.add_attempt(make_attempt(arm="brain"))

        removed = store.drop_attempts("lme-1", "folder-raw")

        assert removed == 2  # two attempts; the three internalizations are not counted
        assert store.internalizations("lme-1", "folder-raw") == []
        assert store.internalizations("lme-1", "brain") == [other_arm]
        assert store.internalizations("lme-2", "folder-raw") == [other_instance]
        store.add_internalization(make_row(1, pending=5))
        assert store.internalizations("lme-1", "folder-raw") == [make_row(1, pending=5)]


def test_drop_attempts_without_attempts_still_removes_internalizations(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_internalization(make_row(0))

        assert store.drop_attempts("lme-1", "folder-raw") == 0
        assert store.internalizations("lme-1", "folder-raw") == []


def test_file_from_before_the_table_opens_and_gains_it(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_attempt(make_attempt())
    database = duckdb.connect(str(tmp_path / "results.duckdb"))
    database.execute("DROP TABLE IF EXISTS internalizations")
    database.close()

    with ResultStore(tmp_path) as store:
        assert store.internalizations("lme-1", "folder-raw") == []
        assert {key.probe_id for key in store.done_units()} == {"lme-1-p"}
        store.add_internalization(make_row(0))
        assert store.internalizations("lme-1", "folder-raw") == [make_row(0)]
