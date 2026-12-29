"""Tests for storing verdicts in memh.store."""

from pathlib import Path

import duckdb
import pytest

from memh.store import ResultStore

# Not in the sorted order, so that the given order shows.
ROWS = [
    ("zeta-mem", "WIN", '{"arm": "zeta-mem"}'),
    ("alpha-mem", "WITHHELD", '{"arm": "alpha-mem", "reasons": ["it\'s \\"odd\\"\\n"]}'),
    ("mid-mem", "LOSS", "{}"),
    ("beta-mem", "INCONCLUSIVE", '{"n": 1.5}'),
]


def test_a_new_store_has_no_verdicts(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        assert store.verdicts() == []


def test_rows_come_back_as_given_and_are_kept(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.set_verdicts(ROWS)
        assert store.verdicts() == ROWS

    with ResultStore(tmp_path) as store:
        assert store.verdicts() == ROWS
        columns = store.query("SELECT * FROM verdicts")
        assert all(set(row) >= {"arm", "outcome", "detail"} for row in columns)


def test_new_rows_replace_all_old_ones(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.set_verdicts(ROWS)

        store.set_verdicts([("other", "WIN", "{}"), ("alpha-mem", "LOSS", "[]")])
        assert store.verdicts() == [("other", "WIN", "{}"), ("alpha-mem", "LOSS", "[]")]

        store.set_verdicts([])
        assert store.verdicts() == []


def test_an_error_leaves_the_old_rows(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.set_verdicts(ROWS)

        # A row of two values: unpacking it or binding it fails.
        with pytest.raises((TypeError, ValueError, IndexError, KeyError, duckdb.Error)):
            store.set_verdicts([("new", "WIN", "{}"), ("short", "LOSS")])  # type: ignore[list-item]

        assert store.verdicts() == ROWS
        store.set_verdicts(ROWS[:1])  # no transaction is left open
        assert store.verdicts() == ROWS[:1]
