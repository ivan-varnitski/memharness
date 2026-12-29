"""Tests for memh.scoring.intervals: the value of one arm on one metric with its interval.

Exact intervals are expected only where no draw can change them: all probes of a benchmark are
equal, there is one probe, or every round that is not left out has the same value.
"""

import inspect
import math
import random
import statistics
import time
import tracemalloc
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from memh.scoring.intervals import Estimate, accuracy_estimate, estimates
from memh.scoring.table import Cell, ProbeRow, ProbeTable, composite, value

ALPHA, BETA, GAMMA = "int-alpha", "int-beta", "int-gamma"
TOL = 1e-9


def row(benchmark: str, probe_id: str, **cells: tuple[float, float]) -> ProbeRow:
    return ProbeRow(
        benchmark=benchmark,
        probe_id=probe_id,
        instance_id=f"{benchmark}-i1",
        category="single",
        trust_tags=(),
        cells={name: Cell(*pair) for name, pair in cells.items()},
    )


def rows_of(pairs: list[tuple[float, float]], bench: str = ALPHA) -> ProbeTable:
    """A table of the metric `accuracy`, one (num, den) per probe."""
    return [row(bench, f"p{i:05d}", accuracy=pair) for i, pair in enumerate(pairs)]


def noisy(bench: str, n: int, data_seed: int) -> ProbeTable:
    """Continuous values, so that different draws give different intervals."""
    rng = random.Random(data_seed)
    return rows_of([(rng.random(), 1.0) for _ in range(n)], bench)


def one(table: ProbeTable, metric: str = "accuracy", **options: Any) -> Estimate:
    found = estimates(table, [metric], **({"seed": 7} | options))
    assert list(found) == [metric]
    result = found[metric]
    assert result is not None
    return result


def numbers(result: Estimate) -> tuple[float, float, float, int]:
    return result.value, result.low, result.high, result.n


def assert_is(result: Estimate, value_: float, low: float, high: float, n: int) -> None:
    assert numbers(result) == pytest.approx((value_, low, high, n), rel=0, abs=TOL)


# --- the types and signatures ---


def test_estimate_is_a_frozen_model_with_four_fields() -> None:
    result = one(rows_of([(1, 1), (1, 1)]))

    assert isinstance(result, BaseModel)
    assert result.model_dump() == {"value": 1.0, "low": 1.0, "high": 1.0, "n": 2}
    assert isinstance(result.n, int)
    with pytest.raises(ValidationError):
        result.value = 0.5  # type: ignore[misc]


def test_the_signatures_and_defaults_are_those_of_the_interface() -> None:
    def shape(function: Any) -> list[tuple[str, bool, Any]]:
        return [
            (p.name, p.kind is p.KEYWORD_ONLY, None if p.default is p.empty else p.default)
            for p in inspect.signature(function).parameters.values()
        ]

    assert shape(estimates) == [
        ("table", False, None),
        ("metrics", False, None),
        ("alpha", True, 0.05),
        ("resamples", True, 2000),
        ("seed", True, None),
    ]
    assert shape(accuracy_estimate) == [
        ("rows", False, None),
        ("alpha", True, 0.05),
        ("seed", True, None),
    ]


# --- intervals that are certain ---


@pytest.mark.parametrize(
    ("pair", "count", "expected"),
    [((1, 1), 5, 1.0), ((0, 1), 9, 0.0), ((2, 8), 4, 0.25), ((0.5, 1), 40, 0.5)],
)
def test_equal_probes_give_an_interval_of_one_point(
    pair: tuple[float, float], count: int, expected: float
) -> None:
    result = one(rows_of([pair] * count))

    assert_is(result, expected, expected, expected, count)


@pytest.mark.parametrize(("pair", "expected"), [((1, 1), 1.0), ((0, 1), 0.0), ((6, 10), 0.6)])
def test_one_probe_gives_an_interval_of_one_point(
    pair: tuple[float, float], expected: float
) -> None:
    result = one(rows_of([pair]))

    assert_is(result, expected, expected, expected, 1)


def test_two_benchmarks_weigh_the_same_whatever_their_sizes() -> None:
    # Per benchmark 1.0 and 0.25, mean 0.625; pooled it would be (3 + 75) / 303 = 0.257.
    # Each benchmark is resampled on its own, so no round differs.
    table = rows_of([(1, 1)] * 3, ALPHA) + rows_of([(1, 4)] * 300, BETA)

    result = one(table)

    assert_is(result, 0.625, 0.625, 0.625, 303)


def test_three_benchmarks_give_the_plain_mean_of_the_three() -> None:
    # (1 + 0 + 0.5) / 3 = 0.5
    table = rows_of([(1, 1)] * 2, ALPHA) + rows_of([(0, 1)] * 50, BETA)
    table += rows_of([(1, 2)] * 7, GAMMA)

    result = one(table)

    assert_is(result, 0.5, 0.5, 0.5, 59)


# --- n, the value and undefined rounds ---


def test_n_counts_the_rows_with_a_denominator_above_zero() -> None:
    table = rows_of([(1, 1)] * 6 + [(0, 0)] * 4 + [(1 / 3, 1 / 3)] * 2)

    result = one(table)

    # 6 + 2 = 8 rows count; every defined round has the value 1.
    assert_is(result, 1.0, 1.0, 1.0, 8)


def test_rounds_without_a_counting_row_are_left_out() -> None:
    # One counting probe among ten: about 35 % of the rounds miss it and are undefined.
    # All other rounds have 1 / 4.
    table = rows_of([(1, 4)] + [(0, 0)] * 9)

    result = one(table)

    assert_is(result, 0.25, 0.25, 0.25, 1)


def test_a_benchmark_without_a_counting_row_does_not_count() -> None:
    table = rows_of([(0, 0)] * 20, "aaa-empty") + rows_of([(1, 2)] * 3, ALPHA)

    result = one(table)

    assert_is(result, 0.5, 0.5, 0.5, 3)


def test_a_metric_without_any_counting_row_is_none() -> None:
    table = [row(ALPHA, f"p{i}", hit=(1, 1), none=(0, 0)) for i in range(5)]

    result = estimates(table, ["hit", "none"], seed=1)

    assert list(result) == ["hit", "none"]
    assert result["none"] is None
    assert result["hit"] is not None and result["hit"].n == 5


def test_an_empty_table_gives_none_for_every_metric() -> None:
    assert estimates([], ["accuracy", "other"], seed=1) == {"accuracy": None, "other": None}


def test_the_estimate_is_none_if_every_round_is_left_out() -> None:
    # 40 benchmarks, each with one counting probe among 50. A round defines one benchmark with
    # probability 1 - (49/50)^50 = 0.64, all forty with 0.64^40 = 1e-8: never in 2,000 rounds.
    # The metric "all" of the same call is defined in every round and keeps its interval.
    table = [
        row(f"int-{b:02d}", f"p{i:02d}", rare=(1, 1) if i == 0 else (0, 0), all=(1, 2))
        for b in range(40)
        for i in range(50)
    ]

    result = estimates(table, ["rare", "all"], seed=3)

    assert result["rare"] is None
    assert result["all"] is not None
    assert_is(result["all"], 0.5, 0.5, 0.5, 2000)


@pytest.mark.parametrize("data_seed", [1, 2, 3])
def test_no_number_is_ever_nan(data_seed: int) -> None:
    rng = random.Random(data_seed)
    table = [
        row(
            bench,
            f"p{i}",
            a=(1, 1) if rng.random() < 0.1 else (0, 0),
            b=(rng.random(), 1) if rng.random() < 0.5 else (0, 0),
        )
        for bench in (ALPHA, BETA)
        for i in range(6)
    ]

    for seed in range(5):
        for result in estimates(table, ["a", "b"], seed=seed).values():
            if result is not None:
                assert all(math.isfinite(x) for x in numbers(result))


@pytest.mark.parametrize("data_seed", [4, 5])
def test_the_value_is_the_composite_of_the_ratios(data_seed: int) -> None:
    rng = random.Random(data_seed)

    def cells() -> dict[str, tuple[float, float]]:
        dens = [rng.choice([0, 0.5, 1, 3]) for _ in range(2)]
        return {name: (rng.random() * den, den) for name, den in zip("ab", dens, strict=True)}

    table = [row(ALPHA, f"p{i}", **cells()) for i in range(30)]
    alone = list(table)
    table += [row(BETA, f"p{i}", **cells()) for i in range(70)]

    for metric in ("a", "b"):
        assert one(table, metric).value == pytest.approx(composite(table, metric), abs=TOL)
        assert one(alone, metric).value == pytest.approx(value(alone, metric), abs=TOL)
        assert one(table, metric).n == sum(r.cells[metric].den > 0 for r in table)


# --- properties of the interval ---


@pytest.mark.parametrize("data_seed", [1, 2, 3])
def test_the_value_lies_inside_an_interval_with_a_width(data_seed: int) -> None:
    result = one(noisy(ALPHA, 35, data_seed) + noisy(BETA, 80, data_seed + 50))

    assert 0 <= result.low < result.value < result.high <= 1


def test_more_probes_give_a_narrower_interval() -> None:
    few = one(rows_of([(1, 1), (0, 1)] * 10))
    many = one(rows_of([(1, 1), (0, 1)] * 400))

    assert few.value == many.value == 0.5
    assert few.low < 0.5 < few.high
    # The widths are about 0.43 and 0.07.
    assert many.high - many.low < (few.high - few.low) / 3


def test_the_seed_decides() -> None:
    table = noisy(ALPHA, 50, 9) + noisy(BETA, 30, 10)

    first = one(table, seed=1)

    assert one(table, seed=1) == first
    others = [one(table, seed=seed) for seed in (2, 3, 4)]
    assert all((other.low, other.high) != (first.low, first.high) for other in others)
    assert all(other.value == first.value for other in others)


def test_the_order_of_the_rows_does_not_matter() -> None:
    table = noisy(ALPHA, 40, 11) + noisy(BETA, 25, 12) + noisy(GAMMA, 13, 13)
    expected = one(table)

    for shuffle_seed in (1, 2, 3):
        shuffled = random.Random(shuffle_seed).sample(table, len(table))
        assert one(shuffled) == expected
    assert one(table[::-1]) == expected


def test_all_metrics_of_a_call_use_the_same_draws() -> None:
    rng = random.Random(14)
    table = []
    for i in range(60):
        x = rng.random()
        table.append(row(ALPHA, f"p{i}", first=(x, 1), other=(rng.random(), 1), again=(x, 1)))

    result = estimates(table, ["first", "other", "again"], seed=5)

    assert result["first"] is not None
    assert result["first"] == result["again"]
    assert result["first"] != result["other"]


def test_alpha_sets_the_width() -> None:
    table = noisy(ALPHA, 40, 15)

    wide, default, narrow = one(table, alpha=0.001), one(table), one(table, alpha=0.6)

    assert wide.low < default.low < narrow.low < narrow.high < default.high < wide.high
    assert one(table, alpha=0.05) == default


def test_one_resample_gives_one_point() -> None:
    table = noisy(ALPHA, 40, 16)

    result = one(table, resamples=1)

    assert result.low == result.high
    assert result.value == pytest.approx(value(table, "accuracy"), abs=TOL)


def plain_bootstrap(groups: list[ProbeTable], rounds: int) -> tuple[float, float]:
    """The 2.5 % and 97.5 % points, in plain Python."""
    rng = random.Random(20260101)
    found = []
    for _ in range(rounds):
        values = []
        for group in groups:
            cells = [r.cells["accuracy"] for r in group]
            drawn = rng.choices(cells, k=len(cells))
            values.append(sum(c.num for c in drawn) / sum(c.den for c in drawn))
        found.append(statistics.fmean(values))
    found.sort()
    return found[int(0.025 * rounds)], found[int(0.975 * rounds)]


def test_the_interval_agrees_with_an_independent_bootstrap() -> None:
    # A ratio metric with denominators 0 and 1, in benchmarks of 40 and 160 probes.
    rng = random.Random(17)

    def cell(rate: float) -> tuple[float, float]:
        if rng.random() < 0.3:
            return (0, 0)
        return (float(rng.random() < rate), 1)

    small = rows_of([cell(0.7) for _ in range(40)], ALPHA)
    large = rows_of([cell(0.2) for _ in range(160)], BETA)
    low, high = plain_bootstrap([small, large], 20_000)

    result = one(small + large)

    # The width is about 0.17 and the noise of a bound at 2,000 rounds about 0.003.
    assert (result.low, result.high) == pytest.approx((low, high), abs=0.014)


# --- errors ---


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_alpha_outside_the_open_unit_interval_raises(alpha: float) -> None:
    with pytest.raises(ValueError):
        estimates(rows_of([(1, 1)]), ["accuracy"], alpha=alpha, seed=1)


@pytest.mark.parametrize("resamples", [0, -1, -2000])
def test_fewer_than_one_resample_raises(resamples: int) -> None:
    with pytest.raises(ValueError):
        estimates(rows_of([(1, 1)]), ["accuracy"], resamples=resamples, seed=1)


def test_a_row_without_a_metric_is_a_key_error() -> None:
    table = [row(ALPHA, "p1", a=(1, 1), b=(1, 1)), row(ALPHA, "p2", a=(1, 1))]

    with pytest.raises(KeyError):
        estimates(table, ["a", "b"], seed=1)
    with pytest.raises(KeyError):
        estimates(table, ["unknown"], seed=1)


# --- speed and memory ---


def many_metrics(count: int) -> tuple[ProbeTable, list[str]]:
    rng = random.Random(18)
    names = [f"m{i}" for i in range(10)]
    table = [
        row(
            (ALPHA, BETA, GAMMA)[i % 3],
            f"p{i}",
            **{name: (rng.random(), rng.choice([0, 1, 1])) for name in names},
        )
        for i in range(count)
    ]
    return table, names


def test_300_probes_and_10_metrics_are_fast() -> None:
    table, names = many_metrics(300)

    started = time.perf_counter()
    result = estimates(table, names, seed=1)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0
    assert list(result) == names
    assert all(found is not None and found.low < found.high for found in result.values())


def test_the_rounds_are_drawn_in_chunks() -> None:
    table, names = many_metrics(3000)

    tracemalloc.start()
    try:
        result = estimates(table, names, seed=1)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # All rounds at once would take 2,000 x 3,000 x 10 x 2 x 8 bytes = 960 MB.
    assert peak < 300 * 10**6
    assert len(result) == 10


# --- accuracy_estimate ---

# Wilson: the roots in π of (n + z²) π² - (2s + z²) π + s²/n = 0, p = s / n.
# z = 1.959963984540054 at 95 %, 1.281551565544601 at 80 %.


def test_accuracy_has_the_wilson_interval() -> None:
    # 8 of 10 right: the interval of tests/test_stats.py.
    table = rows_of([(1, 1)] * 8 + [(0, 1)] * 2)

    result = accuracy_estimate(table, seed=1)

    assert result is not None
    assert_is(result, 0.8, 0.49016247153664205, 0.9433178485456247, 10)


def test_wilson_takes_shares_of_right_repeats() -> None:
    # s = 1 + 2/3 + 0 + 1/3 + 1 + 1 + 1/2 = 4.5, n = 7, z² = 3.841458820694124:
    #   10.841458820694124 π² - 12.841458820694124 π + 2.892857142857143 = 0
    #   π = 0.302560029813928, 0.881916988738448
    shares = [1, 2 / 3, 0, 1 / 3, 1, 1, 1 / 2]
    table = rows_of([(share, 1) for share in shares])

    result = accuracy_estimate(table, seed=1)

    assert result is not None
    assert_is(result, 4.5 / 7, 0.30256002981392754, 0.8819169887384475, 7)


def test_the_level_of_the_wilson_interval_is_one_minus_alpha() -> None:
    # s = 4.5, n = 7, z² = 1.642374415149818:
    #   8.642374415149818 π² - 10.642374415149818 π + 2.892857142857143 = 0
    table = rows_of([(1, 1)] * 4 + [(0.5, 1)] + [(0, 1)] * 2)

    result = accuracy_estimate(table, alpha=0.2, seed=1)

    assert result is not None
    assert_is(result, 4.5 / 7, 0.40507166636169567, 0.826346217651066, 7)


def test_all_right_keeps_a_width() -> None:
    # low = n / (n + z²) = 30 / 33.841458820694124 = 0.886486606826; a bootstrap would say 1.
    result = accuracy_estimate(rows_of([(1, 1)] * 30), seed=1)

    assert result is not None
    assert_is(result, 1.0, 0.8864866068260314, 1.0, 30)


def test_accuracy_leaves_out_rows_that_do_not_count() -> None:
    table = rows_of([(1, 1)] * 8 + [(0, 1)] * 2 + [(0, 0)] * 5)

    result = accuracy_estimate(table, seed=1)

    assert result is not None
    assert_is(result, 0.8, 0.49016247153664205, 0.9433178485456247, 10)


def test_accuracy_without_a_counting_row_is_none() -> None:
    assert accuracy_estimate([], seed=1) is None
    assert accuracy_estimate(rows_of([(0, 0)] * 3), seed=1) is None


def test_one_day_has_no_wilson_interval() -> None:
    result = accuracy_estimate(rows_of([(6, 10)]), seed=1)

    assert result is not None
    assert_is(result, 0.6, 0.6, 0.6, 1)


@pytest.mark.parametrize("extra", [[], [(1, 1), (0, 1)]])
def test_days_have_the_bootstrap_interval(extra: list[tuple[float, float]]) -> None:
    # A single denominator that is neither 0 nor 1 is enough.
    rng = random.Random(19)
    days = [(rng.uniform(0, 14), 14.0) for _ in range(25)]
    table = rows_of(days + extra)

    for alpha, seed in ((0.05, 1), (0.2, 2)):
        result = accuracy_estimate(table, alpha=alpha, seed=seed)

        assert result == one(table, alpha=alpha, seed=seed)
        assert result is not None
        assert result.value == pytest.approx(value(table, "accuracy"), abs=TOL)


def test_a_fractional_denominator_means_the_bootstrap() -> None:
    result = accuracy_estimate(rows_of([(0.5, 0.5)] * 4), seed=1)

    assert result is not None
    assert_is(result, 1.0, 1.0, 1.0, 4)
