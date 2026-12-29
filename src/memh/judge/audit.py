"""Human audit: export judged answers for a person to label, and compare the labels."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from memh.judge.base import ANSWERABLE_LABELS, UNANSWERABLE_LABELS
from memh.judge.grading import load_probes
from memh.schema import Answer, ConflictSpec, Probe
from memh.store import HumanLabel, ResultStore, UnitKey

_COLUMNS = (
    "sample_id",
    "benchmark",
    "category",
    "question",
    "unanswerable",
    "gold_answers",
    "conflict",
    "status",
    "answer",
    "alternatives",
    "human_label",
    "note",
)
# A spreadsheet may run a cell that starts with one of these as a formula.
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")

_ANSWERS = """
SELECT a.*, j.label AS judge_label, j.method = 'llm' AND j.error IS NULL AS eligible
FROM attempts a
LEFT JOIN judgments j
    ON j.probe_id = a.probe_id AND j.arm = a.arm
    AND j."repeat" = a."repeat" AND j.tta_offset = a.tta_offset
WHERE a.tta_offset = -1 AND a.error IS NULL AND a.answer_json IS NOT NULL
"""

_AGREEMENT = """
SELECT a.benchmark, count(*) AS labelled, count(*) FILTER (WHERE h.label = j.label) AS agreed
FROM human_labels h
JOIN attempts a
    ON a.probe_id = h.probe_id AND a.arm = h.arm
    AND a."repeat" = h."repeat" AND a.tta_offset = h.tta_offset
JOIN judgments j
    ON j.probe_id = h.probe_id AND j.arm = h.arm
    AND j."repeat" = h."repeat" AND j.tta_offset = h.tta_offset
WHERE a.error IS NULL AND j.error IS NULL
GROUP BY a.benchmark
ORDER BY a.benchmark
"""


class AuditError(ValueError):
    """The sample cannot be exported or the labels cannot be imported; the text says why."""


class _Result(BaseModel):
    """Frozen base that rejects unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Agreement(_Result):
    """How often the human labels equal the judge's; the rate is None without labels."""

    labelled: int
    agreed: int
    rate: float | None


class ImportResult(_Result):
    """The agreement over all stored labels, and the rows of the file without a label."""

    overall: Agreement
    by_benchmark: dict[str, Agreement]
    skipped: int


@dataclass(frozen=True)
class _Item:
    """One answer that a person can label, as rebuilt from the store."""

    sample_id: str
    key: UnitKey
    benchmark: str
    probe: Probe
    answer: Answer
    judge_label: str | None
    eligible: bool


def sample_id(run_id: str, key: UnitKey, answer_json: str) -> str:
    """Return the ID that stands for one answer of one run in the file.

    `answer_json` is the answer as the store holds it: a new answer of the same key has a new ID.
    """
    digest = hashlib.sha256(json.dumps([run_id, *key, answer_json]).encode()).hexdigest()
    # The prefix keeps spreadsheets from reading an ID as a number.
    return f"s-{digest[:16]}"


def export_sample(store: ResultStore, path: Path, *, n: int = 100, seed: int = 0) -> int:
    """Write up to `n` answers judged by the model to a new CSV file; return their number.

    The sample is stratified by benchmark and judge label and does not show the label or the arm.

    Raises:
        AuditError: `n` is below 1, there is no run or nothing to audit, or the file exists.
    """
    if n < 1:
        raise AuditError(f"n must be at least 1, got {n}")
    run_id = _run_id(store)
    sample = _draw([item for item in _items(store, run_id) if item.eligible], n, seed)
    if not sample:
        raise AuditError(f"run {run_id!r} has no answer judged by the model")
    write_csv(path, _COLUMNS, map(_cells, sample))
    return len(sample)


def guard_formula(cell: str) -> str:
    """Return the cell with a leading "'" if a spreadsheet may run it as a formula."""
    return f"'{cell}" if cell.startswith(_FORMULA_STARTS) else cell


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Sequence[str]]) -> None:
    """Write a new CSV file for a spreadsheet, in which no cell of `rows` is run as a formula.

    Raises:
        AuditError: the file exists.
    """
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(columns)
    for row in rows:
        writer.writerow(map(guard_formula, row))
    # Encoded first, so that a failure leaves no file behind.
    data = text.getvalue().encode("utf-8-sig")
    try:
        with path.open("xb") as handle:
            handle.write(data)
    except FileExistsError:
        raise AuditError(f"{path} already exists and is not overwritten") from None


def draw_in_turn[T](strata: Mapping[tuple[str, ...], Sequence[T]], n: int, seed: int) -> list[T]:
    """Take one item from each stratum in turn, up to `n`, and shuffle what was taken."""
    shuffled = []
    for stratum in sorted(strata):
        members = list(strata[stratum])
        random.Random(":".join([str(seed), *stratum])).shuffle(members)
        shuffled.append(members)
    # Tuples of one, so that any item can be told from the filling.
    rounds = zip_longest(*([(item,) for item in members] for members in shuffled))
    taken = [cell[0] for cells in rounds for cell in cells if cell is not None][:n]
    random.Random(f"{seed}:rows").shuffle(taken)
    return taken


def import_labels(store: ResultStore, path: Path) -> ImportResult:
    """Store the labels of a filled-in file and return the agreement over all stored labels.

    Raises:
        AuditError: there is no run, or the file or any of its rows is invalid; nothing is stored.
    """
    items = {item.sample_id: item for item in _items(store, _run_id(store))}
    labels, skipped = _read_labels(path, items)
    store.set_human_labels(labels)
    return agreement(store).model_copy(update={"skipped": skipped})


def agreement(store: ResultStore) -> ImportResult:
    """Compare the stored human labels with the judge's present ones."""
    rows = store.query(_AGREEMENT)
    return ImportResult(
        overall=_agreement(
            sum(row["labelled"] for row in rows), sum(row["agreed"] for row in rows)
        ),
        by_benchmark={row["benchmark"]: _agreement(row["labelled"], row["agreed"]) for row in rows},
        skipped=0,
    )


def _agreement(labelled: int, agreed: int) -> Agreement:
    return Agreement(labelled=labelled, agreed=agreed, rate=agreed / labelled if labelled else None)


def _run_id(store: ResultStore) -> str:
    rows = store.query("SELECT run_id FROM runs")
    if not rows:
        raise AuditError("the store holds no run")
    return str(rows[0]["run_id"])


def _items(store: ResultStore, run_id: str) -> list[_Item]:
    probes = load_probes(store)
    rows = [
        (UnitKey(row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]), row)
        for row in store.query(_ANSWERS)
    ]
    return [
        _Item(
            sample_id=sample_id(run_id, key, row["answer_json"]),
            key=key,
            benchmark=row["benchmark"],
            probe=probes[row["instance_id"], row["probe_id"]],
            answer=Answer.model_validate_json(row["answer_json"]),
            judge_label=row["judge_label"],
            # Null without a judgment.
            eligible=bool(row["eligible"]),
        )
        for key, row in rows
    ]


def _draw(items: Sequence[_Item], n: int, seed: int) -> list[_Item]:
    """Draw up to `n` items, stratified by benchmark and judge label."""
    strata: dict[tuple[str, ...], list[_Item]] = {}
    for item in sorted(items, key=lambda item: item.key):
        strata.setdefault((item.benchmark, str(item.judge_label)), []).append(item)
    return draw_in_turn(strata, n, seed)


def _cells(item: _Item) -> list[str]:
    """The row of one item, in the order of the columns."""
    probe, answer = item.probe, item.answer
    return [
        item.sample_id,
        item.benchmark,
        probe.category,
        probe.question,
        "yes" if probe.answer_kind == "unanswerable" else "no",
        "\n".join(probe.gold_answers),
        "" if probe.conflict is None else _conflict_text(probe.conflict),
        answer.status,
        answer.answer,
        "\n".join(answer.alternatives),
        "",
        "",
    ]


def _conflict_text(conflict: ConflictSpec) -> str:
    text = f"{conflict.kind}: {' | '.join(conflict.values)}"
    if conflict.current is not None:
        text += f"; current: {conflict.current}"
    if conflict.condition is not None:
        text += f"; condition: {conflict.condition}"
    return text


def _read_labels(path: Path, items: dict[str, _Item]) -> tuple[list[HumanLabel], int]:
    """Return the labels in the file and the number of rows without one.

    Raises:
        AuditError: the file is not valid, or some rows are not; it lists all of these.
    """
    header, *rows = _read_records(path) or [[]]
    for name in ("sample_id", "human_label"):
        if name not in header:
            raise AuditError(f"{path}: row 1: no column {name!r}")
    labels: list[HumanLabel] = []
    skipped = 0
    problems: list[str] = []
    seen: dict[str, int] = {}
    for number, row in enumerate(rows, start=2):
        # Spreadsheets leave blank rows behind; they stand for no answer.
        if not any(cell.strip() for cell in row):
            continue
        # A short row lacks its last cells.
        cells = dict(zip_longest(header, row[: len(header)], fillvalue=""))
        identifier = cells["sample_id"].strip()
        first = seen.setdefault(identifier, number)
        item = items.get(identifier)
        if item is None:
            problems.append(f"row {number}: unknown sample_id {identifier!r}")
        elif first != number:
            problems.append(f"row {number}: repeats the sample_id of row {first}")
        elif not (text := cells["human_label"].strip().lower()):
            skipped += 1
        else:
            unanswerable = item.probe.answer_kind == "unanswerable"
            allowed = UNANSWERABLE_LABELS if unanswerable else ANSWERABLE_LABELS
            label = next((one for one in allowed if one == text), None)
            if label is None:
                problems.append(
                    f"row {number}: label {text!r} is not one of {', '.join(allowed)}, "
                    f"which fit this {'unanswerable' if unanswerable else 'answerable'} item"
                )
            else:
                note = cells.get("note", "")
                labels.append(HumanLabel(**item.key._asdict(), label=label, note=note))
    if problems:
        raise AuditError("\n".join([f"{path}: nothing is imported", *problems]))
    return labels, skipped


def _read_records(path: Path) -> list[list[str]]:
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise AuditError(f"{path} is not UTF-8; save it as CSV UTF-8") from None
    # An exported cell can be longer than the default limit, which is global to the process.
    before = csv.field_size_limit()
    try:
        csv.field_size_limit(max(before, len(text)))
        # Strict, because an unclosed quote would otherwise swallow the rows after it.
        return list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as error:
        raise AuditError(f"{path} is not a valid CSV file: {error}") from None
    finally:
        csv.field_size_limit(before)
