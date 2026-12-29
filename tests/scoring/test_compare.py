"""Tests for memh.scoring.compare: the paired bootstrap of one metric between two arms.

Where an exact interval is expected, the table is tiny and every possible resample is enumerated in
a comment. The requested quantiles sit many standard errors away from any jump of the distribution,
so every order of random draws gives the same value.
"""

import random
import time
import tracemalloc
from typing import Any

import pytest
from pydantic import ValidationError

from memh.scoring.compare import Comparison, compare_benchmarks, paired_bootstrap
from memh.scoring.table import Cell, ProbeRow, ProbeTable

METRIC = "accuracy"
ALPHA, BETA, GAMMA = "cmp-alpha", "cmp-beta", "cmp-gamma"

CellSpec = tuple[float, float]  # (num, den)


def row(benchmark: str, probe_id: str, num: float, den: float = 1, **more: Any) -> ProbeRow:
    cells = {METRIC: Cell(num, den)}
    return ProbeRow(
        benchmark=benchmark,
        probe_id=probe_id,
        instance_id=more.get("instance_id", f"{benchmark}-i1"),
        category="single",
        trust_tags=(),
        cells=more.get("cells", cells),
    )


def tables(*pairs: tuple[CellSpec, CellSpec], bench: str = ALPHA) -> tuple[ProbeTable, ProbeTable]:
    """One (cell of a, cell of b) per probe."""
    a = [row(bench, f"p{i:04d}", *cell) for i, (cell, _) in enumerate(pairs)]
    b = [row(bench, f"p{i:04d}", *cell) for i, (_, cell) in enumerate(pairs)]
    return a, b


def values(a: list[float], b: list[float], bench: str = ALPHA) -> tuple[ProbeTable, ProbeTable]:
    """Tables with den 1 everywhere."""
    return tables(*(((x, 1), (y, 1)) for x, y in zip(a, b, strict=True)), bench=bench)


def join(*parts: tuple[ProbeTable, ProbeTable]) -> tuple[ProbeTable, ProbeTable]:
    return [r for a, _ in parts for r in a], [r for _, b in parts for r in b]


def run(a: ProbeTable, b: ProbeTable, **kwargs: Any) -> Comparison:
    result = paired_bootstrap(a, b, METRIC, **({"seed": 7} | kwargs))
    assert result is not None
    return result


def interval(result: Comparison) -> tuple[float, float]:
    return result.ci_low, result.ci_high


def noisy(bench: str, n: int, data_seed: int) -> tuple[ProbeTable, ProbeTable]:
    """Continuous values, so that different draws give different intervals."""
    rng = random.Random(data_seed)
    return values(
        [rng.uniform(0, 100) for _ in range(n)], [rng.uniform(0, 100) for _ in range(n)], bench
    )


# --- the result object ---


def test_result_has_exactly_the_stated_fields() -> None:
    a, b = values([1, 1, 1], [0, 0, 0])
    result = run(a, b)
    assert isinstance(result, Comparison)
    assert result.model_dump() == {
        "metric": METRIC,
        "a": 1.0,
        "b": 0.0,
        "delta": 1.0,
        "ci_low": 1.0,
        "ci_high": 1.0,
        "better": True,
        "worse": False,
        "n_pairs": 3,
        "benchmarks": [ALPHA],
    }


def test_comparison_is_frozen_and_rejects_unknown_fields() -> None:
    a, b = values([1, 0], [0, 0])
    result = run(a, b)
    with pytest.raises(ValidationError):
        result.delta = 3.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Comparison(**result.model_dump(), extra_field=1)


def test_the_requested_metric_is_compared() -> None:
    def two(probe: str, first: float, second: float) -> ProbeRow:
        cells = {"first": Cell(first, 1), "second": Cell(second, 1)}
        return row(ALPHA, probe, 0, cells=cells)

    a = [two("p1", 1, 5), two("p2", 1, 5)]
    b = [two("p1", 0, 9), two("p2", 0, 9)]
    for metric, expected in (("first", (1.0, 0.0)), ("second", (5.0, 9.0))):
        result = paired_bootstrap(a, b, metric, seed=1)
        assert result is not None
        assert (result.metric, result.a, result.b) == (metric, *expected)


# --- point values ---


def test_ratio_is_sum_of_num_over_sum_of_den() -> None:
    # a = (1 + 0 + 2) / (1 + 3 + 4) = 3/8; b = (1 + 3 + 1) / (1 + 3 + 1) = 1.
    # (The mean of the per-probe ratios would give a = 0.5.)
    a, b = tables(((1, 1), (1, 1)), ((0, 3), (3, 3)), ((2, 4), (1, 1)))
    result = run(a, b)
    assert result.a == pytest.approx(3 / 8)
    assert result.b == pytest.approx(1.0)
    assert result.delta == pytest.approx(-5 / 8)
    assert result.n_pairs == 3


def test_median_of_an_odd_number_of_probes() -> None:
    # a: 1/2, 9/10, 6/8 -> 0.75; the den 0 probe is not counted in the median.
    # b: 1/4, 1/5, 2/5 -> 0.25.
    a, b = tables(
        ((1, 2), (1, 4)),
        ((9, 10), (1, 5)),
        ((6, 8), (2, 5)),
        ((7, 0), (7, 0)),
    )
    result = run(a, b, statistic="median")
    assert result.a == pytest.approx(0.75)
    assert result.b == pytest.approx(0.25)
    assert result.delta == pytest.approx(0.5)
    assert result.n_pairs == 4


def test_median_of_an_even_number_is_the_mean_of_the_middle_two() -> None:
    # a sorted: 0, 2, 6, 100 -> 4; b sorted: 1, 3, 4, 5 -> 3.5.
    a, b = values([100, 0, 6, 2], [4, 1, 5, 3])
    result = run(a, b, statistic="median")
    assert (result.a, result.b, result.delta) == pytest.approx((4.0, 3.5, 0.5))


def test_median_is_taken_over_each_arms_own_probes_with_a_denominator() -> None:
    # a has den > 0 on p0 and p1: values 2, 4 -> 3. b has it on p1 and p2: values 10, 20 -> 15.
    a, b = tables(((2, 1), (0, 0)), ((4, 1), (10, 1)), ((0, 0), (20, 1)))
    result = run(a, b, statistic="median")
    assert (result.a, result.b) == pytest.approx((3.0, 15.0))
    assert result.n_pairs == 3


# --- pairing ---


def test_only_probes_in_both_tables_count_matched_by_benchmark_and_id() -> None:
    a = [
        row(ALPHA, "shared-1", 1),
        row(ALPHA, "shared-2", 1, instance_id="one"),
        row(ALPHA, "only-a", 50),
        row(ALPHA, "crossed", 60),
        row(BETA, "shared-1", 0),
    ]
    b = [
        row(BETA, "shared-1", 0),
        row(ALPHA, "only-b", 70),
        row(BETA, "crossed", 80),
        row(ALPHA, "shared-2", 0, instance_id="two"),
        row(ALPHA, "shared-1", 0),
    ]
    result = run(a, b)
    # alpha pairs: shared-1, shared-2 (a = 1, b = 0); beta: shared-1 (0, 0). Composite a = 0.5.
    assert (result.a, result.b, result.delta) == (0.5, 0.0, 0.5)
    assert result.n_pairs == 3
    assert result.benchmarks == [ALPHA, BETA]
    assert interval(result) == (0.5, 0.5)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([], []),
        ([row(ALPHA, "p1", 1)], []),
        ([], [row(ALPHA, "p1", 1)]),
        ([row(ALPHA, "p1", 1)], [row(ALPHA, "p2", 1)]),
        ([row(ALPHA, "p1", 1)], [row(BETA, "p1", 1)]),
    ],
)
def test_no_pairs_gives_none(a: ProbeTable, b: ProbeTable) -> None:
    assert paired_bootstrap(a, b, METRIC, seed=1) is None
    assert paired_bootstrap(a, b, METRIC, statistic="median", seed=1) is None


@pytest.mark.parametrize("duplicated", ["a", "b"])
def test_a_pair_twice_in_one_table_is_an_error(duplicated: str) -> None:
    a, b = values([1, 0, 1], [0, 0, 1])
    target = a if duplicated == "a" else b
    target.append(row(ALPHA, "p0001", 1))
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, METRIC, seed=1)


def test_the_same_probe_id_in_two_benchmarks_is_not_a_duplicate() -> None:
    a, b = join(values([1, 1], [0, 0], ALPHA), values([1, 1], [0, 0], BETA))
    assert run(a, b).n_pairs == 4


@pytest.mark.parametrize("lacking", ["a", "b"])
def test_a_row_without_the_metric_is_a_key_error(lacking: str) -> None:
    a, b = values([1, 0], [0, 0])
    target = a if lacking == "a" else b
    target[1] = row(ALPHA, "p0001", 0, cells={"other": Cell(1, 1)})
    with pytest.raises(KeyError):
        paired_bootstrap(a, b, METRIC, seed=1)


# --- benchmarks that are left out ---


@pytest.mark.parametrize("statistic", ["ratio", "median"])
@pytest.mark.parametrize("undefined_arm", ["a", "b"])
def test_a_benchmark_undefined_for_either_arm_is_left_out(
    statistic: str, undefined_arm: str
) -> None:
    empty, full = (0, 0), (9, 1)
    bad = (empty, full) if undefined_arm == "a" else (full, empty)
    a, b = join(
        tables(bad, bad, bad, bench=ALPHA),
        # beta: one den 0 pair, which still counts in n_pairs
        tables(((1, 1), (0, 1)), ((1, 1), (0, 1)), (empty, empty), bench=BETA),
    )
    result = run(a, b, statistic=statistic)
    assert result.benchmarks == [BETA]
    assert result.n_pairs == 3
    assert (result.a, result.b, result.delta) == (1.0, 0.0, 1.0)
    assert interval(result) == (1.0, 1.0)


@pytest.mark.parametrize("statistic", ["ratio", "median"])
def test_none_when_no_benchmark_is_defined_for_both(statistic: str) -> None:
    a, b = join(
        tables(((0, 0), (1, 1)), ((0, 0), (1, 1)), bench=ALPHA),
        tables(((1, 1), (0, 0)), bench=BETA),
    )
    assert paired_bootstrap(a, b, METRIC, statistic=statistic, seed=1) is None


# --- composite ---


def test_every_benchmark_weighs_the_same() -> None:
    # alpha (8 pairs): 1 - 0; beta (2 pairs): 1 - 1. Composite delta 0.5; pooled it would be 0.8.
    a, b = join(values([1] * 8, [0] * 8, ALPHA), values([1] * 2, [1] * 2, BETA))
    result = run(a, b)
    assert (result.a, result.b, result.delta) == (1.0, 0.5, 0.5)
    # Within each benchmark every draw gives the same values, so the interval is a point.
    assert interval(result) == (0.5, 0.5)
    assert result.better and not result.worse


def test_benchmarks_are_listed_sorted() -> None:
    a, b = join(
        values([3], [1], GAMMA), values([6], [1], ALPHA), values([3], [1], BETA)
    )  # deltas 2, 5, 2 -> composite 3
    result = run(a, b)
    assert result.benchmarks == [ALPHA, BETA, GAMMA]
    assert (result.a, result.b, result.delta) == pytest.approx((4.0, 1.0, 3.0))
    assert interval(result) == pytest.approx((3.0, 3.0))


def test_composite_of_medians() -> None:
    # alpha medians: a 2, b 1; beta medians: a 10, b 3.
    a, b = join(values([1, 2, 90], [0, 1, 80], ALPHA), values([10], [3], BETA))
    result = run(a, b, statistic="median")
    assert (result.a, result.b, result.delta) == pytest.approx((6.0, 2.0, 4.0))


def test_each_benchmark_is_resampled_on_its_own() -> None:
    # Each benchmark: deltas {0, 1}, so its count of ones k is Binomial(2, 1/2). Independent draws
    # make k1 + k2 Binomial(4, 1/2), delta = (k1 + k2) / 4, cumulative 1/16, 5/16, 11/16, 15/16, 1.
    # alpha 0.2 -> the 0.1 and 0.9 quantiles are 0.25 and 0.75.
    # alpha 0.05 -> 0.025 and 0.975 are inside the end masses (0.0625): 0 and 1.
    a, b = join(values([0, 1], [0, 0], ALPHA), values([0, 1], [0, 0], BETA))
    assert interval(run(a, b, alpha=0.2)) == (0.25, 0.75)
    assert interval(run(a, b)) == (0.0, 1.0)


# --- enumerated intervals and significance ---


@pytest.mark.parametrize("sign", [1, -1])
def test_an_interval_that_touches_zero_is_not_significant(sign: int) -> None:
    # deltas {0, sign}: resample means 0, sign/2, sign with probability 1/4, 1/2, 1/4.
    a, b = values([0, sign], [0, 0])
    result = run(a, b)
    assert result.delta == sign * 0.5
    assert interval(result) == (min(0.0, sign), max(0.0, sign))
    assert not result.better and not result.worse


def test_alpha_sets_the_quantiles() -> None:
    a, b = values([0, 1], [0, 0])  # means 0, 0.5, 1 with probability 1/4, 1/2, 1/4
    narrow = run(a, b, alpha=0.6)  # 0.3 and 0.7 quantiles
    assert interval(narrow) == (0.5, 0.5)
    assert narrow.better and not narrow.worse
    wide = run(a, b, alpha=0.4)  # 0.2 and 0.8 quantiles
    assert interval(wide) == (0.0, 1.0)
    assert not wide.better


def test_three_pairs_enumerated() -> None:
    # deltas {0, 0, 1}: number of ones is Binomial(3, 1/3): 8, 12, 6, 1 out of 27.
    # cumulative: .296, .741, .963, 1.
    a, b = values([0, 0, 1], [0, 0, 0])
    assert interval(run(a, b)) == pytest.approx((0.0, 1.0))  # .975 is past .963
    assert interval(run(a, b, alpha=0.1)) == pytest.approx((0.0, 2 / 3))  # .95 is below .963


def test_ratio_is_recomputed_from_sums_in_every_round() -> None:
    # a = (1, 1), (0, 3); b = (0, 1), (0, 3). Draws: p0 p0 -> 1; mixed -> 1/4; p1 p1 -> 0.
    # Probabilities 1/4, 1/2, 1/4.
    a, b = tables(((1, 1), (0, 1)), ((0, 3), (0, 3)))
    assert interval(run(a, b, alpha=0.6)) == pytest.approx((0.25, 0.25))
    assert interval(run(a, b)) == pytest.approx((0.0, 1.0))


def test_median_is_recomputed_in_every_round() -> None:
    # Median of 3 draws from {0, 1, 5}: 0 with probability 7/27, 5 with 7/27, else 1.
    a, b = values([5, 0, 1], [0, 0, 0])
    wide = run(a, b, statistic="median")
    assert wide.delta == 1.0
    assert interval(wide) == (0.0, 5.0)
    assert not wide.better
    narrow = run(a, b, statistic="median", alpha=0.8)  # 0.4 and 0.6 quantiles
    assert interval(narrow) == (1.0, 1.0)
    assert narrow.better


def test_median_in_a_round_skips_drawn_probes_without_a_denominator() -> None:
    # Probes: A (0 vs 0), B (4 vs 0), C (den 0). 27 draws of 3: only C (1) is discarded;
    # one each of A and B with C (6) -> 2; more A than B (10) -> 0; more B than A (10) -> 4.
    # Of 26: cumulative .385 (0), .615 (2), 1 (4).
    a, b = tables(((0, 1), (0, 1)), ((4, 1), (0, 1)), ((0, 0), (0, 0)))
    assert interval(run(a, b, statistic="median")) == (0.0, 4.0)
    assert interval(run(a, b, statistic="median", alpha=0.9)) == (2.0, 2.0)


@pytest.mark.parametrize("statistic", ["ratio", "median"])
def test_rounds_with_an_undefined_value_are_discarded(statistic: str) -> None:
    # A quarter of the rounds draws only the den 0 pair. All other rounds give delta 2.
    a, b = tables(((3, 1), (1, 1)), ((0, 0), (0, 0)))
    result = run(a, b, statistic=statistic)
    assert interval(result) == (2.0, 2.0)
    assert result.better
    assert result.n_pairs == 2


@pytest.mark.parametrize("statistic", ["ratio", "median"])
def test_a_round_is_discarded_when_one_arm_alone_is_undefined(statistic: str) -> None:
    # p0 has a denominator only in a, p1 only in b: only the mixed draws define both (delta 3).
    a, b = tables(((5, 1), (0, 0)), ((0, 0), (2, 1)))
    result = run(a, b, statistic=statistic)
    assert interval(result) == (3.0, 3.0)


@pytest.mark.parametrize("statistic", ["ratio", "median"])
def test_an_undefined_benchmark_discards_the_round_not_the_benchmark(statistic: str) -> None:
    # alpha: delta 1 when defined, undefined in a quarter of the rounds; beta: delta 0.
    # The composite is over both benchmarks in every kept round, so always 0.5.
    a, b = join(
        tables(((1, 1), (0, 1)), ((0, 0), (0, 0)), bench=ALPHA),
        tables(((0, 1), (0, 1)), bench=BETA),
    )
    result = run(a, b, statistic=statistic)
    assert result.delta == 0.5
    assert interval(result) == (0.5, 0.5)


def test_quantiles_are_interpolated_linearly() -> None:
    # With 2 rounds giving m <= M, the q quantile is m + q (M - m): the interval's width is
    # (1 - alpha) (M - m) around the same centre.
    a, b = noisy(ALPHA, 40, data_seed=11)
    wide = run(a, b, resamples=2, alpha=0.2)
    narrow = run(a, b, resamples=2, alpha=0.6)
    width = wide.ci_high - wide.ci_low
    assert width > 0
    assert narrow.ci_high - narrow.ci_low == pytest.approx(width / 2)
    assert narrow.ci_high + narrow.ci_low == pytest.approx(wide.ci_high + wide.ci_low)


def test_one_round_gives_a_point() -> None:
    a, b = noisy(ALPHA, 30, data_seed=12)
    result = run(a, b, resamples=1)
    assert result.ci_low == result.ci_high


@pytest.mark.parametrize("statistic", ["ratio", "median"])
def test_identical_arms(statistic: str) -> None:
    rng = random.Random(3)
    a: ProbeTable = []
    for bench, n in ((ALPHA, 25), (BETA, 9)):
        a += [row(bench, f"p{i}", rng.randint(0, 5), rng.randint(1, 5)) for i in range(n)]
    for lower in (False, True):
        result = run(a, list(a), statistic=statistic, lower_is_better=lower)
        assert result.a == result.b
        assert result.delta == 0.0
        assert interval(result) == (0.0, 0.0)
        assert not result.better and not result.worse
        assert result.n_pairs == 34


@pytest.mark.parametrize("statistic", ["ratio", "median"])
@pytest.mark.parametrize("shift", [0.25, -3.0])
def test_a_constant_difference_gives_a_point_interval(statistic: str, shift: float) -> None:
    # Both arms get the same drawn pairs, so their difference is `shift` in every round.
    rng = random.Random(4)
    base = [rng.uniform(0, 100) for _ in range(31)]
    a, b = values([x + shift for x in base], base)
    result = run(a, b, statistic=statistic)
    assert result.delta == pytest.approx(shift)
    assert interval(result) == pytest.approx((shift, shift))
    assert (result.better, result.worse) == (shift > 0, shift < 0)


@pytest.mark.parametrize("shift", [2, -2])
def test_lower_is_better_swaps_better_and_worse_only(shift: int) -> None:
    a, b = values([10 + shift] * 4, [10] * 4)
    higher = run(a, b)
    lower = run(a, b, lower_is_better=True)
    assert (higher.better, higher.worse) == (shift > 0, shift < 0)
    assert (lower.better, lower.worse) == (shift < 0, shift > 0)
    same = {"better", "worse"}
    assert higher.model_dump(exclude=same) == lower.model_dump(exclude=same)
    assert lower.delta == shift


def test_interval_matches_the_paired_standard_error() -> None:
    # 400 pairs: 100 (1, 0), 40 (0, 1), 100 (1, 1), 160 (0, 0). a = .5, b = .35, delta = .15.
    # Variance of a pair's difference: 140/400 - .15^2 = .3275; se = sqrt(.3275 / 400) = .02861.
    # 95%: .15 -/+ 1.96 se = (.0939, .2061). 68%: .15 -/+ .9945 se = (.1215, .1785).
    # Lattice step 1/400 and Monte Carlo error below .001. Resampling the arms separately would
    # give se .0346 and a 95% interval of (.082, .218).
    pairs = (
        [((1, 1), (0, 1))] * 100
        + [((0, 1), (1, 1))] * 40
        + [((1, 1), (1, 1))] * 100
        + [((0, 1), (0, 1))] * 160
    )
    a, b = tables(*pairs)
    result = run(a, b)
    assert (result.a, result.b, result.delta) == pytest.approx((0.5, 0.35, 0.15))
    assert result.ci_low == pytest.approx(0.0939, abs=0.008)
    assert result.ci_high == pytest.approx(0.2061, abs=0.008)
    assert result.better and not result.worse
    inner = run(a, b, alpha=0.32)
    assert inner.ci_low == pytest.approx(0.1215, abs=0.007)
    assert inner.ci_high == pytest.approx(0.1785, abs=0.007)


# --- determinism ---


@pytest.mark.parametrize("statistic", ["ratio", "median"])
def test_same_seed_and_any_row_order_give_the_same_result(statistic: str) -> None:
    a, b = join(noisy(BETA, 23, data_seed=1), noisy(ALPHA, 17, data_seed=2))
    first = run(a, b, statistic=statistic, seed=5)
    assert run(a, b, statistic=statistic, seed=5) == first
    shuffler = random.Random(9)
    for _ in range(3):
        shuffled_a, shuffled_b = list(a), list(b)
        shuffler.shuffle(shuffled_a)
        shuffler.shuffle(shuffled_b)
        assert run(shuffled_a, shuffled_b, statistic=statistic, seed=5) == first


def test_the_seed_drives_the_draws() -> None:
    a, b = noisy(ALPHA, 50, data_seed=6)
    intervals = {interval(run(a, b, seed=seed)) for seed in range(5)}
    assert len(intervals) > 1


@pytest.mark.parametrize("seed", [-1, -12345, -(2**70) - 3])
def test_negative_seeds_are_taken_modulo_2_to_the_64(seed: int) -> None:
    a, b = noisy(ALPHA, 20, data_seed=8)
    assert run(a, b, seed=seed) == run(a, b, seed=seed % 2**64)


# --- arguments ---


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.05, 1.5])
def test_alpha_outside_the_open_unit_interval_is_an_error(alpha: float) -> None:
    a, b = values([1, 0], [0, 0])
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, METRIC, alpha=alpha, seed=1)


@pytest.mark.parametrize("resamples", [0, -10])
def test_fewer_than_one_resample_is_an_error(resamples: int) -> None:
    a, b = values([1, 0], [0, 0])
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, METRIC, resamples=resamples, seed=1)


def test_seed_is_required_and_options_are_keyword_only() -> None:
    a, b = values([1, 0], [0, 0])
    with pytest.raises(TypeError):
        paired_bootstrap(a, b, METRIC)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        paired_bootstrap(a, b, METRIC, "ratio", seed=1)  # type: ignore[misc]


# --- compare_benchmarks ---


def mixed() -> tuple[ProbeTable, ProbeTable]:
    """Three usable benchmarks in unsorted order, one undefined for a, one without pairs."""
    a, b = join(
        noisy(GAMMA, 12, data_seed=21),
        noisy(ALPHA, 15, data_seed=22),
        tables(((0, 0), (1, 1)), bench="cmp-undefined"),
        noisy(BETA, 9, data_seed=23),
    )
    a.append(row("cmp-only-a", "p1", 1))
    b.append(row("cmp-only-b", "p1", 1))
    return a, b


@pytest.mark.parametrize(
    "options",
    [
        {"seed": 3},
        {"seed": -3, "statistic": "median", "lower_is_better": True},
        {"seed": 4, "alpha": 0.4, "resamples": 500},
    ],
)
def test_compare_benchmarks_is_each_benchmark_alone(options: dict[str, Any]) -> None:
    a, b = mixed()
    result = compare_benchmarks(a, b, METRIC, **options)
    assert list(result) == [ALPHA, BETA, GAMMA]
    for bench, comparison in result.items():
        alone_a = [r for r in a if r.benchmark == bench]
        alone_b = [r for r in b if r.benchmark == bench]
        assert comparison == paired_bootstrap(alone_a, alone_b, METRIC, **options)
        assert comparison.benchmarks == [bench]


def test_compare_benchmarks_values() -> None:
    a, b = join(values([5, 5], [1, 1], BETA), values([1, 1, 1], [2, 2, 2], ALPHA))
    result = compare_benchmarks(a, b, METRIC, lower_is_better=True, seed=1)
    assert list(result) == [ALPHA, BETA]
    assert (result[ALPHA].delta, result[ALPHA].n_pairs, result[ALPHA].better) == (-1.0, 3, True)
    assert (result[BETA].delta, result[BETA].n_pairs, result[BETA].worse) == (4.0, 2, True)


def test_compare_benchmarks_with_nothing_to_compare_is_empty() -> None:
    a, b = tables(((0, 0), (1, 1)))
    assert compare_benchmarks(a, b, METRIC, seed=1) == {}
    assert compare_benchmarks([], [], METRIC, seed=1) == {}


# --- size ---


@pytest.mark.parametrize("statistic", ["ratio", "median"])
def test_ten_thousand_rounds_over_two_thousand_probes_is_fast_and_small(statistic: str) -> None:
    # The limit is 5 s; 10 s here leaves room for a slow machine.
    rng = random.Random(31)
    pairs = []
    for _ in range(2000):
        den = rng.choice([0, 1, 1, 1])
        low = rng.random()
        pairs.append(((den * (low + 0.5 + 0.1 * rng.random()), den), (den * low, den)))
    a, b = tables(*pairs)

    tracemalloc.start()
    try:
        started = time.perf_counter()
        result = run(a, b, statistic=statistic)
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert elapsed < 10
    assert peak < 500 * 10**6
    assert result.n_pairs == 2000
    assert result.ci_low <= result.delta <= result.ci_high
    assert result.ci_low < result.ci_high
    assert result.better
