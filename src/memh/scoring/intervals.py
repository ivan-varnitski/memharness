"""The value of one arm on a metric with its confidence interval.

The value is that of the verdict's composite: every benchmark weighs the same.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby

import numpy as np
from pydantic import BaseModel, ConfigDict

from memh.scoring.compare import Floats, by_probe, check_options, draws, generator, ratio
from memh.scoring.table import ProbeTable, composite
from memh.stats import wilson_interval


class Estimate(BaseModel):
    """A value with its confidence interval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float
    low: float
    high: float
    n: int  # the probes that count: their denominator is above 0


def estimates(
    table: ProbeTable,
    metrics: Sequence[str],
    *,
    alpha: float = 0.05,
    resamples: int = 2_000,
    seed: int,
) -> dict[str, Estimate | None]:
    """Return the value of each metric with its bootstrap interval at the level 1 - *alpha*.

    A metric is None if no row counts, or if every round of the bootstrap is undefined. Raises
    ValueError for a probe that is twice in the table, KeyError for a row without one of the
    metrics.
    """
    check_options(alpha, resamples)
    rows = _sorted(table)
    rng = generator(seed)
    # Per metric, the values in every round of each benchmark that counts.
    rounds: dict[str, list[Floats]] = {metric: [] for metric in metrics}
    for _, group in groupby(rows, key=lambda row: row.benchmark):
        members = list(group)
        cells = {
            metric: np.array([row.cells[metric] for row in members], dtype=np.float64)
            for metric in rounds
        }
        counting = {metric: pairs for metric, pairs in cells.items() if pairs[:, 1].any()}
        chunks: dict[str, list[Floats]] = {metric: [] for metric in counting}
        # Drawn even if no metric counts here: the draws depend on the rows and the seed only.
        for drawn in draws(len(members), resamples, rng):
            for metric, pairs in counting.items():
                chunks[metric].append(ratio(pairs[drawn, 0], pairs[drawn, 1]))
        for metric, parts in chunks.items():
            rounds[metric].append(np.concatenate(parts))
    return {metric: _estimate(rows, metric, found, alpha) for metric, found in rounds.items()}


def accuracy_estimate(rows: ProbeTable, *, alpha: float = 0.05, seed: int) -> Estimate | None:
    """Return the accuracy over rows of one benchmark with its Wilson interval.

    Where a row is not one trial, such as a day of PM-Bench with its set F1, the interval is that
    of `estimates`. None if no row counts.
    """
    cells = [row.cells["accuracy"] for row in _sorted(rows)]
    counting = [cell for cell in cells if cell.den > 0]
    if not counting:
        return None
    if any(cell.den != 1 for cell in counting):
        return estimates(rows, ["accuracy"], alpha=alpha, seed=seed)["accuracy"]
    right, n = sum(cell.num for cell in counting), len(counting)
    low, high = wilson_interval(right, n, 1 - alpha)
    return Estimate(value=right / n, low=low, high=high, n=n)


def _sorted(table: ProbeTable) -> ProbeTable:
    """Return the rows by benchmark and probe ID, so that their order in *table* is irrelevant."""
    return [row for _, row in sorted(by_probe(table).items(), key=lambda item: item[0])]


def _estimate(
    rows: ProbeTable, metric: str, benchmarks: list[Floats], alpha: float
) -> Estimate | None:
    """Return the estimate from the values in every round of each benchmark that counts."""
    value = composite(rows, metric)
    if value is None:
        return None
    rounds = np.stack(benchmarks)
    rounds = rounds[:, ~np.isnan(rounds).any(axis=0)]
    if rounds.shape[1] == 0:
        return None
    low, high = np.quantile(rounds.mean(axis=0), [alpha / 2, 1 - alpha / 2])
    return Estimate(
        value=value,
        low=float(low),
        high=float(high),
        n=sum(row.cells[metric].den > 0 for row in rows),
    )
