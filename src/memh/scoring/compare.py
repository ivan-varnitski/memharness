"""Paired bootstrap comparison of two arms on one metric.

Every benchmark is resampled on its own and weighs the same in the composite. An undefined value
is NaN here and in `memh.scoring.intervals`, which shares the helpers without an underscore; no
result of either module holds one.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from memh.scoring.efficiency import EFFICIENCY_METRICS, MEDIAN_METRICS
from memh.scoring.table import Cell, ProbeRow, ProbeTable
from memh.scoring.trust import LOWER_IS_BETTER

Statistic = Literal["ratio", "median"]

Floats = NDArray[np.float64]

# Rounds drawn at once. Bounds the memory; changing it changes the draws for a given seed.
_CHUNK_ROUNDS = 100

# Differences this small relative to the values are rounding error of the sums, not a difference.
# Without this an interval that ends at 0 could seem to exclude it.
_ROUNDING = 1e-12


class Comparison(BaseModel):
    """Arm a against arm b on one metric, with the confidence interval of the difference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    a: float
    b: float
    delta: float  # a - b
    ci_low: float
    ci_high: float
    better: bool  # a is significantly better than b
    worse: bool  # a is significantly worse than b
    n_pairs: int
    benchmarks: list[str]  # the benchmarks that count, sorted


@dataclass(frozen=True)
class MetricSpec:
    """How a metric is compared."""

    cell: str  # its name in the tables
    statistic: Statistic
    lower_is_better: bool


def metric_spec(metric: str) -> MetricSpec:
    """Return how *metric* is compared."""
    if metric in MEDIAN_METRICS:
        return MetricSpec(MEDIAN_METRICS[metric], "median", lower_is_better=True)
    lower_is_better = metric in EFFICIENCY_METRICS or metric in LOWER_IS_BETTER
    return MetricSpec(metric, "ratio", lower_is_better)


def compare_arms(
    a: ProbeTable, b: ProbeTable, spec: MetricSpec, *, alpha: float, seed: int
) -> tuple[Comparison | None, dict[str, Comparison]]:
    """Return the comparison over all benchmarks and that of each benchmark alone."""
    overall = paired_bootstrap(
        a,
        b,
        spec.cell,
        statistic=spec.statistic,
        lower_is_better=spec.lower_is_better,
        alpha=alpha,
        seed=seed,
    )
    by_benchmark = compare_benchmarks(
        a,
        b,
        spec.cell,
        statistic=spec.statistic,
        lower_is_better=spec.lower_is_better,
        alpha=alpha,
        seed=seed,
    )
    return overall, by_benchmark


def paired_bootstrap(
    a: ProbeTable,
    b: ProbeTable,
    metric: str,
    *,
    statistic: Statistic = "ratio",
    lower_is_better: bool = False,
    alpha: float = 0.05,
    resamples: int = 10_000,
    seed: int,
) -> Comparison | None:
    """Compare *a* with *b* on *metric* over the probes that are in both tables.

    Returns None if no benchmark has a defined value for both arms, or if every round of the
    bootstrap is undefined. Raises ValueError for a probe that is twice in one table, KeyError for
    a row without the metric.
    """
    check_options(alpha, resamples)

    benchmarks, points = _defined_pairs(a, b, metric, statistic)
    if not benchmarks:
        return None

    rng = generator(seed)
    rounds = np.mean(
        [_resampled_values(pairs, statistic, resamples, rng) for pairs in benchmarks.values()],
        axis=0,
    )
    rounds = rounds[:, ~np.isnan(rounds).any(axis=0)]
    if rounds.shape[1] == 0:
        return None

    composite = np.mean(points, axis=0)
    low, high = np.quantile(_difference(rounds), [alpha / 2, 1 - alpha / 2])
    above, below = bool(low > 0), bool(high < 0)
    return Comparison(
        metric=metric,
        a=float(composite[0, 0]),
        b=float(composite[1, 0]),
        delta=float(_difference(composite)[0]),
        ci_low=float(low),
        ci_high=float(high),
        better=below if lower_is_better else above,
        worse=above if lower_is_better else below,
        n_pairs=sum(len(pairs) for pairs in benchmarks.values()),
        benchmarks=list(benchmarks),
    )


def defined_benchmarks(
    a: ProbeTable, b: ProbeTable, metric: str, *, statistic: Statistic = "ratio"
) -> list[str]:
    """Return the benchmarks that count in `paired_bootstrap`: the metric is defined for both."""
    benchmarks, _ = _defined_pairs(a, b, metric, statistic)
    return list(benchmarks)


def composites(
    a: ProbeTable, b: ProbeTable, metric: str, *, statistic: Statistic = "ratio"
) -> tuple[float, float] | None:
    """Return the values of both arms as `paired_bootstrap` has them, without the bootstrap.

    None if no benchmark has a defined value for both arms.
    """
    _, points = _defined_pairs(a, b, metric, statistic)
    if not points:
        return None
    composite = np.mean(points, axis=0)
    return float(composite[0, 0]), float(composite[1, 0])


def compare_benchmarks(
    a: ProbeTable,
    b: ProbeTable,
    metric: str,
    *,
    statistic: Statistic = "ratio",
    lower_is_better: bool = False,
    alpha: float = 0.05,
    resamples: int = 10_000,
    seed: int,
) -> dict[str, Comparison]:
    """Return `paired_bootstrap` for each benchmark alone, sorted by name, without the Nones."""
    check_options(alpha, resamples)
    comparisons: dict[str, Comparison] = {}
    for benchmark in sorted({row.benchmark for row in [*a, *b]}):
        comparison = paired_bootstrap(
            [row for row in a if row.benchmark == benchmark],
            [row for row in b if row.benchmark == benchmark],
            metric,
            statistic=statistic,
            lower_is_better=lower_is_better,
            alpha=alpha,
            resamples=resamples,
            seed=seed,
        )
        if comparison is not None:
            comparisons[benchmark] = comparison
    return comparisons


def check_options(alpha: float, resamples: int) -> None:
    """Raise ValueError if a bootstrap cannot be done with these options."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")


def generator(seed: int) -> np.random.Generator:
    """Return the random generator for a seed, which may be negative."""
    return np.random.default_rng(seed % 2**64 if seed < 0 else seed)


def draws(n: int, resamples: int, rng: np.random.Generator) -> Iterator[NDArray[np.int64]]:
    """Yield the rounds of a bootstrap in chunks: (round, n) indexes of the *n* probes drawn."""
    for start in range(0, resamples, _CHUNK_ROUNDS):
        size = min(_CHUNK_ROUNDS, resamples - start)
        yield rng.integers(n, size=(size, n))


def by_probe(table: ProbeTable) -> dict[tuple[str, str], ProbeRow]:
    """Return the rows by (benchmark, probe ID). Raises ValueError for a probe that is twice."""
    rows: dict[tuple[str, str], ProbeRow] = {}
    for row in table:
        key = (row.benchmark, row.probe_id)
        if key in rows:
            raise ValueError(f"probe {row.probe_id!r} of {row.benchmark!r} is twice in one table")
        rows[key] = row
    return rows


def _cells(table: ProbeTable, metric: str) -> dict[tuple[str, str], Cell]:
    """Return the cells of *metric* by (benchmark, probe ID)."""
    return {key: row.cells[metric] for key, row in by_probe(table).items()}


def _paired_cells(a: ProbeTable, b: ProbeTable, metric: str) -> dict[str, Floats]:
    """Return an array (pair, [num_a, den_a, num_b, den_b]) per benchmark, everything sorted."""
    cells_a, cells_b = _cells(a, metric), _cells(b, metric)
    pairs: dict[str, list[tuple[float, float, float, float]]] = {}
    for key in sorted(cells_a.keys() & cells_b.keys()):
        cell_a, cell_b = cells_a[key], cells_b[key]
        pairs.setdefault(key[0], []).append((cell_a.num, cell_a.den, cell_b.num, cell_b.den))
    return {benchmark: np.array(rows, dtype=np.float64) for benchmark, rows in pairs.items()}


def _defined_pairs(
    a: ProbeTable, b: ProbeTable, metric: str, statistic: Statistic
) -> tuple[dict[str, Floats], list[Floats]]:
    """Return the pairs and the (arm, 1) values of each benchmark that defines both arms."""
    benchmarks: dict[str, Floats] = {}
    points: list[Floats] = []
    for benchmark, pairs in _paired_cells(a, b, metric).items():
        point = _arm_values(pairs[np.newaxis], statistic)
        if not np.isnan(point).any():
            benchmarks[benchmark] = pairs
            points.append(point)
    return benchmarks, points


def _resampled_values(
    pairs: Floats, statistic: Statistic, resamples: int, rng: np.random.Generator
) -> Floats:
    """Return the values of both arms in every round, as (arm, round)."""
    chunks = [_arm_values(pairs[drawn], statistic) for drawn in draws(len(pairs), resamples, rng)]
    return np.concatenate(chunks, axis=1)


def _arm_values(drawn: Floats, statistic: Statistic) -> Floats:
    """Return (arm, round) values of (round, pair, [num_a, den_a, num_b, den_b]) cells."""
    value = {"ratio": ratio, "median": _median}[statistic]
    return np.stack([value(drawn[..., arm], drawn[..., arm + 1]) for arm in (0, 2)])


def ratio(num: Floats, den: Floats) -> Floats:
    """Return sum(num) / sum(den) per row, NaN where the denominators sum to 0."""
    total_num, total_den = num.sum(axis=1), den.sum(axis=1)
    return np.divide(
        total_num, total_den, out=np.full_like(total_num, np.nan), where=total_den != 0
    )


def _median(num: Floats, den: Floats) -> Floats:
    """Return the median of num / den per row over the cells with den > 0, NaN without any."""
    counted = den > 0
    values = np.divide(num, den, out=np.full_like(num, np.nan), where=counted)
    values.sort(axis=1)  # NaN goes last, so the counted values come first
    count = counted.sum(axis=1)
    row = np.arange(len(values))
    # Without any counted value both positions hold NaN.
    middle: Floats = (values[row, (count - 1) // 2] + values[row, count // 2]) / 2
    return middle


def _difference(values: Floats) -> Floats:
    """Return arm a minus arm b for (arm, round) values, with mere rounding error set to 0."""
    difference = values[0] - values[1]
    noise = np.abs(difference) <= _ROUNDING * np.abs(values).max(axis=0)
    return np.where(noise, 0.0, difference)
