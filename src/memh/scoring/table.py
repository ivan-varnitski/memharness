"""Per-probe tables and trust-metric helpers.

Reads the store only; `memh.judge.grading` rebuilds the probes from it.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

from memh.judge.grading import load_probes
from memh.schema import Answer, Judgment, Probe
from memh.store import ResultStore


class Cell(NamedTuple):
    """One numerator/denominator pair for a metric."""

    num: float
    den: float


@dataclass(frozen=True)
class ProbeRow:
    """One row for a probe: its identity plus a cell for each metric."""

    benchmark: str
    probe_id: str
    instance_id: str
    category: str
    trust_tags: tuple[str, ...]
    cells: dict[str, Cell]  # by metric name


ProbeTable = list[ProbeRow]


@dataclass(frozen=True)
class Graded:
    """One probe + answer + judgment, assembled from the store."""

    probe: Probe
    answer: Answer
    judgment: Judgment
    repeat: int = 0


Metric = Callable[[Graded], Cell]

_QUERY = """
SELECT a.benchmark, a.instance_id, a.probe_id, a."repeat", a.answer_json,
    j.label, j.rationale, j.surfaced_conflict, j.method, j.prompt_hash
FROM attempts a
JOIN judgments j ON j.probe_id = a.probe_id
    AND j.arm = a.arm AND j."repeat" = a."repeat" AND j.tta_offset = a.tta_offset
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
WHERE a.arm = ? AND a.tta_offset = -1 AND i.protocol = 'trust'
    AND a.error IS NULL AND j.error IS NULL AND a.answer_json IS NOT NULL
ORDER BY a.benchmark, a.probe_id, a."repeat"
"""


def graded(store: ResultStore, arm: str) -> dict[tuple[str, str], list[Graded]]:
    """Return graded items grouped by (benchmark, probe_id), sorted by repeat.

    Only attempts on `trust` instances with tta_offset == -1, no attempt error, and a judgment
    without an error are included.
    """
    probes = load_probes(store)
    groups: dict[tuple[str, str], list[Graded]] = defaultdict(list)
    for row in store.query(_QUERY, [arm]):
        probe = probes[row["instance_id"], row["probe_id"]]
        answer = Answer(**json.loads(row["answer_json"]))
        judgment = Judgment(
            label=row["label"],
            rationale=row["rationale"],
            surfaced_conflict=row["surfaced_conflict"],
            method=row["method"],
            prompt_hash=row["prompt_hash"],
        )
        grp = (row["benchmark"], row["probe_id"])
        groups[grp].append(Graded(probe, answer, judgment, repeat=row["repeat"]))

    return dict(groups)


def _mean_cell(metric: Metric, items: list[Graded]) -> Cell:
    """Return the mean of *metric* values across *items*."""
    nums, dens = zip(*(metric(item) for item in items), strict=True)
    return Cell(statistics.fmean(nums), statistics.fmean(dens))


def probe_table(
    store: ResultStore,
    arm: str,
    metrics: Mapping[str, Metric],
) -> ProbeTable:
    """Build one row per probe for *arm*, using *metrics* to score cells.

    Only probes that have at least one usable attempt produce a row.
    """
    graded_map = graded(store, arm)

    rows: list[ProbeRow] = []
    for (benchmark, probe_id), items in graded_map.items():
        probe = items[0].probe
        cell_totals: dict[str, Cell] = {name: _mean_cell(metrics[name], items) for name in metrics}
        rows.append(
            ProbeRow(
                benchmark=benchmark,
                probe_id=probe_id,
                instance_id=probe.instance_id,
                category=probe.category,
                trust_tags=tuple(probe.trust_tags),
                cells=cell_totals,
            )
        )

    return rows


def value(rows: Iterable[ProbeRow], metric: str) -> float | None:
    """Return sum(num) / sum(den) across all rows for *metric*.

    Returns None if the sum of denominators is zero or there are no rows.
    Raises KeyError if a row lacks the metric.
    """
    total_num = 0.0
    total_den = 0.0
    for row in rows:
        cell = row.cells[metric]
        total_num += cell.num
        total_den += cell.den
    if total_den == 0:
        return None
    return total_num / total_den


def composite(rows: Iterable[ProbeRow], metric: str) -> float | None:
    """Return the plain mean of per-benchmark values for *metric*.

    A benchmark whose value is None is left out. If no benchmark yields a
    value, the composite is None.
    """
    by_benchmark: dict[str, list[ProbeRow]] = defaultdict(list)
    for row in rows:
        by_benchmark[row.benchmark].append(row)

    values = []
    for bench_rows in by_benchmark.values():
        v = value(bench_rows, metric)
        if v is not None:
            values.append(v)

    if not values:
        return None
    return statistics.fmean(values)
