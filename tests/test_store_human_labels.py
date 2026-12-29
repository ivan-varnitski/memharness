"""Tests for storing human audit labels in memh.store."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pytest
from pydantic import ValidationError

from memh.schema import Answer, Judgment
from memh.store import Attempt, HumanLabel, ResultStore, UnitKey

KEY = UnitKey("p1", "folder-raw", 0, -1)
# Each differs from KEY in one part only.
NEIGHBOURS = [
    UnitKey("p2", "folder-raw", 0, -1),
    UnitKey("p1", "brain", 0, -1),
    UnitKey("p1", "folder-raw", 1, -1),
    UnitKey("p1", "folder-raw", 0, 60),
]
COLUMNS = {"probe_id", "arm", "repeat", "tta_offset", "label", "note"}


def make_label(key: UnitKey = KEY, **changes: Any) -> HumanLabel:
    values: dict[str, Any] = key._asdict() | {"label": "correct"}
    return HumanLabel(**(values | changes))


def add_attempt(
    store: ResultStore, key: UnitKey, instance_id: str = "inst-1", error: str | None = None
) -> None:
    store.add_attempt(
        Attempt(
            **key._asdict(),
            instance_id=instance_id,
            benchmark="locomo",
            seed=7,
            answer=Answer(status="answered", answer="blue", confidence=0.5),
            error=error,
        )
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path) as made:
        for key in [KEY, *NEIGHBOURS]:
            add_attempt(made, key)
        yield made


def stored(store: ResultStore) -> dict[tuple[str, str, int, int], tuple[str, str]]:
    found = store.query("SELECT * FROM human_labels")
    by_key = {
        (row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]): (row["label"], row["note"])
        for row in found
    }
    assert len(by_key) == len(found), "a key is stored twice"
    return by_key


def test_human_label_fields_and_default_note() -> None:
    label = make_label()
    assert (label.probe_id, label.arm, label.repeat, label.tta_offset) == KEY
    assert (label.label, label.note) == ("correct", "")
    assert make_label(note="unsure").note == "unsure"


def test_human_label_is_frozen_and_strict() -> None:
    with pytest.raises(ValidationError):
        make_label().label = "partial"
    with pytest.raises(ValidationError):
        make_label(label="right")
    with pytest.raises(ValidationError):
        make_label(extra="no")


def test_table_has_the_columns(store: ResultStore) -> None:
    found = store.query(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'human_labels'"
    )
    assert COLUMNS <= {row["column_name"] for row in found}


def test_labels_are_stored(store: ResultStore) -> None:
    labels = [
        make_label(KEY, label="partial", note='half of it,\nand "quoted" ü'),
        make_label(NEIGHBOURS[0], label="abstained_ok"),
        make_label(NEIGHBOURS[3], label="hallucinated_premise", note="made up"),
    ]
    store.set_human_labels(labels)

    assert stored(store) == {
        tuple(KEY): ("partial", 'half of it,\nand "quoted" ü'),
        tuple(NEIGHBOURS[0]): ("abstained_ok", ""),
        tuple(NEIGHBOURS[3]): ("hallucinated_premise", "made up"),
    }


def test_setting_again_replaces_the_same_keys_and_keeps_the_others(store: ResultStore) -> None:
    store.set_human_labels([make_label(key, note="old") for key in [KEY, *NEIGHBOURS]])

    store.set_human_labels([make_label(KEY, label="incorrect")])

    expected = {tuple(key): ("correct", "old") for key in NEIGHBOURS}
    assert stored(store) == expected | {tuple(KEY): ("incorrect", "")}


def test_setting_nothing_changes_nothing(store: ResultStore) -> None:
    store.set_human_labels([])
    assert stored(store) == {}
    store.set_human_labels([make_label()])
    store.set_human_labels([])
    assert stored(store) == {tuple(KEY): ("correct", "")}


def test_a_failed_write_stores_none_of_the_batch(store: ResultStore) -> None:
    store.set_human_labels([make_label(KEY, label="partial", note="kept")])
    # A row the database cannot take: text where a number belongs.
    bad = HumanLabel.model_construct(
        probe_id="p2", arm="folder-raw", repeat="x", tta_offset=-1, label="correct", note=""
    )

    with pytest.raises((duckdb.Error, ValueError, TypeError)):
        store.set_human_labels([make_label(KEY, label="incorrect"), make_label(NEIGHBOURS[1]), bad])

    assert stored(store) == {tuple(KEY): ("partial", "kept")}
    store.set_human_labels([make_label(NEIGHBOURS[1])])
    assert len(stored(store)) == 2


def test_dropping_attempts_drops_their_labels(store: ResultStore) -> None:
    elsewhere = UnitKey("z1", "folder-raw", 0, -1)
    add_attempt(store, elsewhere, instance_id="inst-2")
    store.set_human_labels([make_label(key) for key in [KEY, *NEIGHBOURS, elsewhere]])

    store.drop_attempts("inst-1", "folder-raw")

    # What stays: the other arm of the instance, and the other instance.
    assert set(stored(store)) == {tuple(NEIGHBOURS[1]), tuple(elsewhere)}


def test_replacing_an_errored_attempt_drops_its_label(store: ResultStore) -> None:
    failed = UnitKey("p5", "folder-raw", 0, -1)
    add_attempt(store, failed, error="timeout")
    store.set_human_labels([make_label(failed), make_label(KEY, note="kept")])

    add_attempt(store, failed)

    assert stored(store) == {tuple(KEY): ("correct", "kept")}


def test_a_refused_attempt_keeps_the_label(store: ResultStore) -> None:
    store.set_human_labels([make_label()])

    with pytest.raises(ValueError):
        add_attempt(store, KEY)

    assert stored(store) == {tuple(KEY): ("correct", "")}


def test_judging_again_keeps_the_label(store: ResultStore) -> None:
    store.set_human_labels([make_label(note="mine")])

    for label in ("partial", "incorrect"):
        judgment = Judgment.model_validate({"label": label, "rationale": "r", "method": "llm"})
        store.add_judgment(KEY, "judge-model", judgment)
    store.add_judgment(KEY, "judge-model", None, "failed")

    assert stored(store) == {tuple(KEY): ("correct", "mine")}


def test_labels_survive_reopening(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as first:
        add_attempt(first, KEY)
        first.set_human_labels([make_label(label="partial", note="n")])
    with ResultStore(tmp_path) as second:
        assert stored(second) == {tuple(KEY): ("partial", "n")}


def test_opening_a_store_without_the_table_adds_it(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as first:
        add_attempt(first, KEY)
    connection = duckdb.connect(str(tmp_path / "results.duckdb"))
    connection.execute("DROP TABLE IF EXISTS human_labels")
    connection.close()

    with ResultStore(tmp_path) as second:
        assert stored(second) == {}
        assert second.done_units() == {KEY}
        second.set_human_labels([make_label()])
        assert stored(second) == {tuple(KEY): ("correct", "")}
