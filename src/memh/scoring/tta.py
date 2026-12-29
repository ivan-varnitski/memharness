"""Time-to-answerable: how soon after a source arrives an arm can answer from it."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from typing import Any

from memh.schema import Label
from memh.store import ResultStore

_QUERY = """
SELECT a.benchmark, a.probe_id, a."repeat", a.tta_offset, a.carried, a.error, j.label
FROM attempts a
LEFT JOIN judgments j ON j.probe_id = a.probe_id AND j.arm = a.arm
    AND j."repeat" = a."repeat" AND j.tta_offset = a.tta_offset AND j.error IS NULL
WHERE a.arm = ? AND a.tta_offset >= 0
ORDER BY a.benchmark, a.probe_id, a."repeat", a.tta_offset
"""


@dataclass(frozen=True)
class TTARow:
    """The labels of one probe and repeat at every offset it was asked at."""

    benchmark: str
    probe_id: str
    repeat: int
    labels: dict[int, Label]  # by offset, ascending

    @property
    def tta(self) -> int | None:
        """The first offset labelled `correct`, None without one."""
        return next((offset for offset, label in self.labels.items() if label == "correct"), None)


@dataclass(frozen=True)
class OffsetPoint:
    """What the rows that have one offset show at it."""

    offset: int
    n: int
    correct: float  # share labelled correct at this offset
    answered_by: float  # share with a correct answer at this offset or earlier
    false_statements: float | None  # share of the answers that are not abstentions


@dataclass(frozen=True)
class TTASummary:
    """The median time-to-answerable and the curve over the offsets."""

    n: int
    n_missing: int  # rows without a correct answer at any offset
    median: float | None  # None if it falls on a missing one
    curve: list[OffsetPoint]


def tta_rows(store: ResultStore, arm: str) -> list[TTARow]:
    """Return one row per probe and repeat of *arm* whose TTA attempts all have a label."""
    rows: list[TTARow] = []
    found = store.query(_QUERY, [arm])
    for (benchmark, probe_id, repeat), attempts in groupby(
        found, key=itemgetter("benchmark", "probe_id", "repeat")
    ):
        labels = _labels(list(attempts))
        if labels is not None:
            rows.append(TTARow(benchmark, probe_id, repeat, labels))
    return rows


def _labels(attempts: list[dict[str, Any]]) -> dict[int, Label] | None:
    """Return the labels of *attempts*, sorted by offset, or None if one has no label.

    A carried attempt has the label of the last one before it that is not carried.
    """
    labels: dict[int, Label] = {}
    label: Label | None = None
    for attempt in attempts:
        if not attempt["carried"]:
            label = attempt["label"]
        if label is None or attempt["error"] is not None:
            return None
        labels[attempt["tta_offset"]] = label
    return labels


def summarise(rows: Sequence[TTARow]) -> TTASummary | None:
    """Summarise *rows*, None without any.

    The median counts a missing TTA as later than every offset.
    """
    if not rows:
        return None
    ttas = [math.inf if row.tta is None else row.tta for row in rows]
    median = float(statistics.median(ttas))
    offsets = sorted({offset for row in rows for offset in row.labels})
    return TTASummary(
        n=len(rows),
        n_missing=ttas.count(math.inf),
        median=median if math.isfinite(median) else None,
        curve=[_point(rows, offset) for offset in offsets],
    )


def false_counts(rows: Sequence[TTARow]) -> dict[int, tuple[int, int]]:
    """Return (false statements, answers that are not abstentions) by offset, ascending."""
    offsets = sorted({offset for row in rows for offset in row.labels})
    return {
        offset: _false_count([row.labels[offset] for row in rows if offset in row.labels])
        for offset in offsets
    }


def _false_count(labels: Sequence[Label]) -> tuple[int, int]:
    n_false = sum(label in ("incorrect", "hallucinated_premise") for label in labels)
    n_answers = sum(label not in ("abstained_ok", "abstained_bad") for label in labels)
    return n_false, n_answers


def _point(rows: Sequence[TTARow], offset: int) -> OffsetPoint:
    """Return the point of the curve at *offset*, over the rows that have it."""
    having = [row for row in rows if offset in row.labels]
    labels = [row.labels[offset] for row in having]
    n_false, n_answers = _false_count(labels)
    return OffsetPoint(
        offset=offset,
        n=len(having),
        correct=labels.count("correct") / len(having),
        answered_by=sum(row.tta is not None and row.tta <= offset for row in having) / len(having),
        false_statements=n_false / n_answers if n_answers else None,
    )
