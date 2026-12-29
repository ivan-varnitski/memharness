"""Tests for the TTA snapshot rows of memh.store."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memh.store import Attempt, ResultStore, TTASnapshot


def make_row(position: int = 1, tta_offset: int = 0, **changes: Any) -> TTASnapshot:
    values: dict[str, Any] = {
        "benchmark": "lme",
        "instance_id": "lme-1",
        "arm": "brain",
        "position": position,
        "tta_offset": tta_offset,
        "pending": 3,
        "late_s": 0.25,
        "snapshot_path": f"/snapshots/tta-{position}-{tta_offset}",
    }
    return TTASnapshot(**(values | changes))


def test_rows_come_back_by_position_and_offset(tmp_path: Path) -> None:
    ordered = [
        make_row(2, 0, pending=4, late_s=0.0),
        make_row(2, 10, pending=1, late_s=2.5),
        make_row(2, 600, pending=0),
        make_row(10, 0),
        make_row(10, 60),
    ]
    with ResultStore(tmp_path) as store:
        store.add_tta_snapshots([ordered[4], ordered[2]])
        store.add_tta_snapshots([ordered[3], ordered[1], ordered[0]])

        assert store.tta_snapshots("lme-1", "brain") == ordered

    with ResultStore(tmp_path) as store:
        assert store.tta_snapshots("lme-1", "brain") == ordered


def test_the_table_has_these_columns(tmp_path: Path) -> None:
    row = make_row(3, 60, pending=2, late_s=1.5)
    with ResultStore(tmp_path) as store:
        store.add_tta_snapshots([row])

        assert store.query("SELECT * FROM tta_snapshots") == [
            {
                "benchmark": "lme",
                "instance_id": "lme-1",
                "arm": "brain",
                "position": 3,
                "tta_offset": 60,
                "pending": 2,
                "late_s": 1.5,
                "snapshot_path": "/snapshots/tta-3-60",
            }
        ]


def test_only_the_rows_of_the_instance_and_arm_are_returned(tmp_path: Path) -> None:
    own = make_row()
    other_arm = make_row(arm="folder-raw")
    other_instance = make_row(instance_id="lme-2")
    with ResultStore(tmp_path) as store:
        store.add_tta_snapshots([other_arm, own, other_instance])

        assert store.tta_snapshots("lme-1", "brain") == [own]
        assert store.tta_snapshots("lme-1", "folder-raw") == [other_arm]
        assert store.tta_snapshots("lme-2", "brain") == [other_instance]
        assert store.tta_snapshots("lme-2", "folder-raw") == []


def test_no_rows_is_allowed(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_tta_snapshots([])

        assert store.tta_snapshots("lme-1", "brain") == []


def test_the_rows_of_one_call_are_stored_together_or_not_at_all(tmp_path: Path) -> None:
    bad = TTASnapshot.model_construct(**(dict(make_row(1, 10)) | {"pending": "many"}))
    with ResultStore(tmp_path) as store:
        with pytest.raises(Exception, match="many"):
            store.add_tta_snapshots([make_row(1, 0), bad])

        assert store.tta_snapshots("lme-1", "brain") == []


def test_a_row_is_frozen_and_takes_no_unknown_field() -> None:
    with pytest.raises(ValidationError):
        make_row(extra=1)
    with pytest.raises(ValidationError):
        make_row().pending = 0


def test_drop_attempts_removes_the_tta_rows_of_that_instance_and_arm(tmp_path: Path) -> None:
    attempt = Attempt(
        probe_id="p1",
        instance_id="lme-1",
        benchmark="lme",
        arm="brain",
        repeat=0,
        tta_offset=10,
        seed=1,
    )
    with ResultStore(tmp_path) as store:
        store.add_attempt(attempt)
        store.add_tta_snapshots(
            [make_row(1, 0), make_row(1, 10), make_row(arm="other"), make_row(instance_id="lme-2")]
        )

        assert store.drop_attempts("lme-1", "brain") == 1

        assert store.tta_snapshots("lme-1", "brain") == []
        assert store.tta_snapshots("lme-1", "other") == [make_row(arm="other")]
        assert store.tta_snapshots("lme-2", "brain") == [make_row(instance_id="lme-2")]


def test_drop_attempts_removes_tta_rows_without_attempts(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_tta_snapshots([make_row()])

        assert store.drop_attempts("lme-1", "brain") == 0

        assert store.tta_snapshots("lme-1", "brain") == []
