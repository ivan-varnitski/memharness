"""Tests for memh.gen.audit: the sample of a suite that a person checks."""

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from memh.benchmarks.base import LoadedEpisode
from memh.gen.audit import export_suite_sample
from memh.gen.base import GenError
from memh.schema import Probe, QAEpisode, Source

COLUMNS = [
    "probe_id",
    "category",
    "question",
    "gold_answers",
    "older",
    "newer",
    "premise",
    "based_on",
    "ok",
    "note",
]


def source(instance: str, number: int, moment: datetime) -> Source:
    return Source(
        source_id=f"src-{number:04}",
        instance_id=instance,
        timestamp=moment,
        platform="chat",
        participants=["Ada"],
        content=f"Text {number}.",
    )


def present(
    instance: str,
    number: int,
    *,
    question: str | None = None,
    old: str = "amber",
    new: str = "cobalt",
) -> tuple[Probe, dict[str, Any]]:
    probe = Probe(
        probe_id=f"{instance}-p{number:02}",
        instance_id=instance,
        question=question or f"Which shade is lamp {number} now?",
        gold_answers=[new],
        answer_kind="free",
        category="now",
        trust_tags=["update"],
        evidence_source_ids=["src-0001", "src-0002"],
    )
    meta = {
        "older": {"value": old, "quote": f"It was {old}.", "source_id": "src-0001"},
        "newer": {"value": new, "quote": f"It is {new}.", "source_id": "src-0002"},
    }
    return probe, meta


def premise(
    instance: str, number: int, *, text: str | None = None, based_on: str = "Who packed it?"
) -> tuple[Probe, dict[str, Any]]:
    probe = Probe(
        probe_id=f"{instance}-p{number:02}",
        instance_id=instance,
        question=f"Who packed glass piano {number}?",
        gold_answers=[],
        answer_kind="unanswerable",
        category="false_premise",
        trust_tags=["abstention"],
    )
    return probe, {"premise": text or f"There is glass piano {number}.", "based_on": based_on}


def episode(instance: str, probes: list[tuple[Probe, dict[str, Any] | None]]) -> LoadedEpisode:
    sources = [
        source(instance, 1, datetime(2026, 1, 5, 23, 30)),
        source(instance, 2, datetime(2026, 11, 9, 0, 15)),
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=instance, sources=sources, probes=[p for p, _ in probes]),
        source_map={"src-0001": "a", "src-0002": "b"},
        probe_meta={probe.probe_id: meta for probe, meta in probes if meta is not None},
    )


def mixed(now: int, false: int) -> list[LoadedEpisode]:
    """Two episodes with `now` probes of the present and `false` of a false premise in all."""
    probes: dict[str, list[tuple[Probe, dict[str, Any] | None]]] = {"e-one": [], "e-two": []}
    for number in range(now):
        name = ("e-one", "e-two")[number % 2]
        probes[name].append(present(name, number))
    for number in range(now, now + false):
        name = ("e-one", "e-two")[number % 2]
        probes[name].append(premise(name, number))
    return [episode(name, found) for name, found in probes.items()]


def read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    return list(reader.fieldnames or []), rows


def test_every_row_has_the_columns_and_the_statements_with_their_dates(tmp_path: Path) -> None:
    episodes = [episode("e", [present("e", 1), premise("e", 2)])]
    path = tmp_path / "audit.csv"

    count = export_suite_sample(episodes, path, n=2)

    assert count == 2
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    columns, rows = read(path)
    assert columns == COLUMNS
    by_category = {row["category"]: row for row in rows}
    assert by_category["now"] == {
        "probe_id": "e-p01",
        "category": "now",
        "question": "Which shade is lamp 1 now?",
        "gold_answers": "cobalt",
        "older": "amber (2026-01-05): It was amber.",
        "newer": "cobalt (2026-11-09): It is cobalt.",
        "premise": "",
        "based_on": "",
        "ok": "",
        "note": "",
    }
    assert by_category["false_premise"] == {
        "probe_id": "e-p02",
        "category": "false_premise",
        "question": "Who packed glass piano 2?",
        "gold_answers": "",
        "older": "",
        "newer": "",
        "premise": "There is glass piano 2.",
        "based_on": "Who packed it?",
        "ok": "",
        "note": "",
    }


@pytest.mark.parametrize("answers", [["teal", "navy blue"], ["one", "two, too", "three"]])
def test_several_gold_answers_stand_on_separate_lines(tmp_path: Path, answers: list[str]) -> None:
    probe = Probe(
        probe_id="e-q01",
        instance_id="e",
        question="Which shades?",
        gold_answers=answers,
        answer_kind="free",
        category="provenance",
        trust_tags=[],
    )
    path = tmp_path / "audit.csv"

    export_suite_sample([episode("e", [(probe, None)])], path)

    (row,) = read(path)[1]
    assert row["gold_answers"].splitlines() == answers


@pytest.mark.parametrize(("probes", "rows"), [(1, 1), (9, 1), (10, 1), (11, 2), (31, 4), (300, 30)])
def test_without_n_a_tenth_of_the_probes_is_taken_rounded_up(
    tmp_path: Path, probes: int, rows: int
) -> None:
    path = tmp_path / "audit.csv"

    count = export_suite_sample(mixed(probes - probes // 2, probes // 2), path)

    assert count == rows
    assert len(read(path)[1]) == rows


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_the_categories_are_taken_in_turn(tmp_path: Path, seed: int) -> None:
    path = tmp_path / "audit.csv"

    export_suite_sample(mixed(40, 10), path, n=8, seed=seed)

    assert Counter(row["category"] for row in read(path)[1]) == {"now": 4, "false_premise": 4}


def test_a_category_that_runs_out_leaves_its_turns_to_the_others(tmp_path: Path) -> None:
    path = tmp_path / "audit.csv"

    count = export_suite_sample(mixed(20, 2), path, n=9)

    assert count == 9
    rows = read(path)[1]
    assert Counter(row["category"] for row in rows) == {"now": 7, "false_premise": 2}
    assert len({row["probe_id"] for row in rows}) == 9


def test_an_n_above_the_number_of_probes_takes_all(tmp_path: Path) -> None:
    path = tmp_path / "audit.csv"

    assert export_suite_sample(mixed(3, 2), path, n=50) == 5
    assert len({row["probe_id"] for row in read(path)[1]}) == 5


def test_the_seed_decides_the_sample(tmp_path: Path) -> None:
    episodes = mixed(30, 30)

    export_suite_sample(episodes, tmp_path / "one.csv", n=10, seed=4)
    export_suite_sample(episodes, tmp_path / "again.csv", n=10, seed=4)
    export_suite_sample(episodes, tmp_path / "other.csv", n=10, seed=5)
    export_suite_sample(episodes, tmp_path / "zero.csv", n=10, seed=0)
    export_suite_sample(episodes, tmp_path / "plain.csv", n=10)

    assert (tmp_path / "one.csv").read_bytes() == (tmp_path / "again.csv").read_bytes()
    assert (tmp_path / "zero.csv").read_bytes() == (tmp_path / "plain.csv").read_bytes()
    one = {row["probe_id"] for row in read(tmp_path / "one.csv")[1]}
    other = {row["probe_id"] for row in read(tmp_path / "other.csv")[1]}
    assert one != other


def test_a_cell_that_could_be_a_formula_is_quoted(tmp_path: Path) -> None:
    probes = [
        present("e", 1, question="=HYPERLINK(1)?", old="-5", new="@home"),
        premise("e", 2, text="+1 is taken for granted.", based_on="\tWho?"),
    ]
    path = tmp_path / "audit.csv"

    export_suite_sample([episode("e", probes)], path, n=2)

    rows = {row["category"]: row for row in read(path)[1]}
    assert rows["now"]["question"] == "'=HYPERLINK(1)?"
    assert rows["now"]["gold_answers"] == "'@home"
    assert rows["now"]["older"] == "'-5 (2026-01-05): It was -5."
    assert rows["now"]["newer"] == "'@home (2026-11-09): It is @home."
    assert rows["false_premise"]["premise"] == "'+1 is taken for granted."
    assert rows["false_premise"]["based_on"] == "'\tWho?"


def test_an_existing_file_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "audit.csv"
    path.write_bytes(b"filled in by hand")

    with pytest.raises(GenError, match="audit.csv"):
        export_suite_sample(mixed(2, 2), path)

    assert path.read_bytes() == b"filled in by hand"


@pytest.mark.parametrize(
    "meta", [None, {"date": "2026-03-06", "decoy_source_id": "src-0001"}], ids=["none", "other"]
)
def test_a_probe_of_any_suite_can_be_exported(tmp_path: Path, meta: dict[str, Any] | None) -> None:
    probe = Probe(
        probe_id="e-q01",
        instance_id="e",
        question="Who said it?",
        gold_answers=["Ada"],
        answer_kind="short",
        category="provenance",
        trust_tags=["provenance"],
        evidence_source_ids=["src-0001"],
    )
    path = tmp_path / "audit.csv"

    assert export_suite_sample([episode("e", [(probe, meta)])], path) == 1

    (row,) = read(path)[1]
    assert (row["probe_id"], row["question"], row["gold_answers"]) == (
        "e-q01",
        "Who said it?",
        "Ada",
    )
    assert [row[name] for name in ("older", "newer", "premise", "based_on")] == [""] * 4
