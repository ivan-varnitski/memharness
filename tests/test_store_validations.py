"""Tests for storing judge validations in memh.store."""

from pathlib import Path
from typing import Any

import pytest

from memh.judge.validate import Validation
from memh.store import ResultStore

COLUMNS = {
    "benchmark",
    "judge_model",
    "status",
    "reason",
    "n_near_miss",
    "false_accepts",
    "n_gold",
    "false_rejects",
    "prompt_hash",
    "set_hash",
}


def row(benchmark: str, status: str = "passed", **changes: Any) -> Validation:
    values: dict[str, Any] = {
        "benchmark": benchmark,
        "judge_model": "judge-model",
        "status": status,
    }
    return Validation(**(values | changes))


def stored(store: ResultStore) -> list[Validation]:
    found = store.query("SELECT * FROM judge_validations ORDER BY benchmark")
    return [Validation(**values) for values in found]


def test_rows_are_stored_with_every_field_and_kept(tmp_path: Path) -> None:
    beam = row(
        "beam",
        "failed",
        reason="false accepts 14.0% > 10.0%",
        n_near_miss=50,
        false_accepts=7,
        n_gold=49,
        false_rejects=2,
        prompt_hash="ph",
        set_hash="sh",
    )
    locomo = row("locomo", "not_run", reason="no generator model")
    with ResultStore(tmp_path) as store:
        store.set_judge_validations([locomo, beam])

    with ResultStore(tmp_path) as store:
        found = store.query("SELECT * FROM judge_validations")
        assert all(set(values) == COLUMNS for values in found)
        assert stored(store) == [beam, locomo]


def test_rows_of_the_same_benchmarks_are_replaced(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.set_judge_validations([row("beam", "failed"), row("locomo"), row("memconflict")])

        store.set_judge_validations(
            [row("beam", judge_model="other"), row("memconflict", "not_run")]
        )

        assert stored(store) == [
            row("beam", judge_model="other"),
            row("locomo"),
            row("memconflict", "not_run"),
        ]


@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")
def test_an_error_leaves_the_old_rows(tmp_path: Path) -> None:
    old = [row("beam", "failed"), row("locomo")]
    values: dict[str, Any] = row("locomo").model_dump() | {"n_gold": "not a number"}
    unstorable = Validation.model_construct(**values)
    with ResultStore(tmp_path) as store:
        store.set_judge_validations(old)

        with pytest.raises(Exception, match="not a number|n_gold"):
            store.set_judge_validations([row("beam"), unstorable])

        assert stored(store) == old
        store.set_judge_validations([row("beam")])  # no transaction is left open
        assert stored(store) == [row("beam"), row("locomo")]
