"""Per-probe tokens, turns and times of the answer phase."""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable, Sequence

from memh.scoring.table import Cell, ProbeRow, ProbeTable
from memh.store import ResultStore

# What each metric is for one attempt, as SQL.
_PER_ATTEMPT = {
    "agent_tokens_total": "a.tokens_in + a.tokens_out",
    "agent_tokens_in": "a.tokens_in",
    "agent_tokens_out": "a.tokens_out",
    "memory_injected_tokens": "a.memory_injected_tokens",
    "turns": "a.turns",
    "memory_tool_ms": "a.memory_tool_ms",
    "wall_ms": "a.wall_ms",
}

EFFICIENCY_METRICS: tuple[str, ...] = tuple(_PER_ATTEMPT)

# Name in the goalpost -> name of the cell.
MEDIAN_METRICS: dict[str, str] = {
    "agent_tokens_total_median": "agent_tokens_total",
    "turns_median": "turns",
}

_MEANS = ", ".join(f"avg({sql}) AS {name}" for name, sql in _PER_ATTEMPT.items())

_QUERY = f"""
SELECT a.benchmark, a.probe_id, a.instance_id, p.category, p.trust_tags, {_MEANS}
FROM attempts a
JOIN probes p ON p.probe_id = a.probe_id AND p.instance_id = a.instance_id
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
WHERE a.arm = ? AND a.tta_offset = -1 AND a.error IS NULL AND i.protocol = 'trust'
GROUP BY a.benchmark, a.probe_id, a.instance_id, p.category, p.trust_tags
ORDER BY a.benchmark, a.probe_id
"""


def efficiency_table(store: ResultStore, arm: str) -> ProbeTable:
    """Build one row per probe for *arm*, with the mean of each metric over its repeats.

    Every exam attempt on a `trust` instance without an error counts, whether judged or not.
    """
    return [
        ProbeRow(
            benchmark=row["benchmark"],
            probe_id=row["probe_id"],
            instance_id=row["instance_id"],
            category=row["category"],
            trust_tags=tuple(json.loads(row["trust_tags"])),
            cells={name: Cell(row[name], 1.0) for name in EFFICIENCY_METRICS},
        )
        for row in store.query(_QUERY, [arm])
    ]


def median(rows: Iterable[ProbeRow], metric: str) -> float | None:
    """Return the median of num / den over the rows with den > 0, None without any.

    Raises KeyError if a row lacks the metric.
    """
    cells = [row.cells[metric] for row in rows]
    values = [cell.num / cell.den for cell in cells if cell.den > 0]
    return statistics.median(values) if values else None


def quartiles(values: Sequence[float]) -> tuple[float, float]:
    """Return the lower and the upper quartile of one or more values."""
    if len(values) == 1:
        return values[0], values[0]
    low, _, high = statistics.quantiles(values, n=4, method="inclusive")
    return low, high


def from_memory(rows: Iterable[ProbeRow]) -> float | None:
    """Return the share of the tokens read that came out of the memory, None without any token."""
    cells = [row.cells for row in rows]
    injected = sum(one["memory_injected_tokens"].num for one in cells)
    tokens_in = sum(one["agent_tokens_in"].num for one in cells)
    return injected / tokens_in if tokens_in else None
