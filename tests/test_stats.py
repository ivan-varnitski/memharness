import ast
import sys
import typing
from pathlib import Path

import pytest

from memh import stats

# Expected values are the two roots in π of (p - π)² = z² π(1-π)/n, with p = s/n, i.e.
#     (n + z²) π² - (2s + z²) π + s²/n = 0
# which is algebraically the same interval as centre ∓ half.
#
# z is the two-sided normal quantile:
#     0.50 -> 0.674489750196082
#     0.80 -> 1.281551565544601
#     0.90 -> 1.644853626951472
#     0.95 -> 1.959963984540054
#     0.99 -> 2.575829303548901
#
# Worked example, s=5, n=10, 0.95: z² = 3.841458820694124, 1 + z²/n = 1.384145882069412
#     centre = (0.5 + 0.192072941034706) / 1.384145882069412 = 0.5
#     half = z / 1.384145882069412 * sqrt(0.25/10 + z²/400)
#          = 1.416030...  * sqrt(0.034603647051735) = 0.263406909487...
#     low, high = 0.236593090512564, 0.763406909487436
CASES_95 = [
    (5, 10, 0.23659309051256414, 0.7634069094874358),
    (8, 10, 0.49016247153664205, 0.9433178485456245),
    (2, 10, 0.05668215145437528, 0.5098375284633582),  # mirror of 8/10
    (0, 10, 0.0, 0.2775327998628891),  # high = z² / (n + z²)
    (10, 10, 0.722467200137111, 1.0),  # low = n / (n + z²)
    (0, 1, 0.0, 0.7934506856227624),
    (1, 1, 0.2065493143772376, 1.0),
    (1, 3, 0.06149194472039632, 0.7923403991979521),
    (29, 30, 0.8332960900859088, 0.994091409618387),
    (437, 1000, 0.40655624686835756, 0.46792592470082234),
]

CASES_OTHER_CONFIDENCE = [
    (8, 10, 0.5, 0.7024907301860294, 0.8714008514721691),
    (3, 7, 0.8, 0.22598811161452573, 0.6583029463790934),
    (8, 10, 0.9, 0.5407928056874879, 0.9314420122624681),
    (8, 10, 0.99, 0.4008186965216718, 0.9598688474953834),
]

# Tight enough to reject a rounded z such as 1.96.
TOL = 1e-10


def wilson_interval(successes: int, n: int, *args: float, **kwargs: float) -> tuple[float, float]:
    return stats.wilson_interval(successes, n, *args, **kwargs)


@pytest.mark.parametrize(("successes", "n", "low", "high"), CASES_95)
def test_default_confidence_is_95_percent(successes: int, n: int, low: float, high: float) -> None:
    result = wilson_interval(successes, n)

    assert isinstance(result, tuple)
    assert result == pytest.approx((low, high), rel=0, abs=TOL)


@pytest.mark.parametrize(("successes", "n", "low", "high"), CASES_95)
def test_explicit_95_percent_matches(successes: int, n: int, low: float, high: float) -> None:
    result = wilson_interval(successes, n, confidence=0.95)

    assert result == pytest.approx((low, high), rel=0, abs=TOL)


@pytest.mark.parametrize(("successes", "n", "confidence", "low", "high"), CASES_OTHER_CONFIDENCE)
def test_other_confidence_levels(
    successes: int, n: int, confidence: float, low: float, high: float
) -> None:
    result = wilson_interval(successes, n, confidence)

    assert result == pytest.approx((low, high), rel=0, abs=TOL)


@pytest.mark.parametrize("confidence", [0.5, 0.8, 0.9, 0.95, 0.99, 0.999])
def test_endpoints_are_exact_and_bounds_stay_in_range(confidence: float) -> None:
    for n in range(1, 201):
        none_low, none_high = wilson_interval(0, n, confidence)
        all_low, all_high = wilson_interval(n, n, confidence)

        assert none_low == 0.0, f"n={n}"
        assert all_high == 1.0, f"n={n}"
        assert 0.0 < none_high < 1.0, f"n={n}"
        assert 0.0 < all_low < 1.0, f"n={n}"


def test_interval_is_ordered_and_contains_the_proportion() -> None:
    for n in range(1, 61):
        for successes in range(n + 1):
            low, high = wilson_interval(successes, n)

            assert 0.0 <= low < high <= 1.0, f"{successes}/{n}"
            assert low - TOL <= successes / n <= high + TOL, f"{successes}/{n}"


# With one failure in a huge n, the true `high` is just below 1 and rounding in centre + half can
# land one ulp above it. Each case is checked together with its mirror, n - successes.
@pytest.mark.parametrize(
    ("successes", "n", "confidence"),
    [
        (10**16 - 1, 10**16, 0.9999999999999998),
        (10**17 - 2, 10**17, 0.9999999999999998),
        (10**17 - 1, 10**17, 0.9999999999999998),
        (2**53 - 2, 2**53, 0.999),
    ],
)
def test_bounds_are_clamped_between_the_endpoints(
    successes: int, n: int, confidence: float
) -> None:
    for s in (successes, n - successes):
        low, high = wilson_interval(s, n, confidence)

        assert 0.0 <= low <= high <= 1.0, f"{s}/{n}"


@pytest.mark.parametrize(
    ("successes", "n"),
    [(0, 0), (1, 0), (0, -1), (-1, -5), (-1, 10), (-10, 10), (11, 10), (2, 1)],
)
def test_invalid_counts_raise(successes: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, n)


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, -0.95, 1.5, 95.0])
def test_confidence_outside_open_unit_interval_raises(confidence: float) -> None:
    with pytest.raises(ValueError):
        wilson_interval(5, 10, confidence)


# Successes may be a sum of shares, such as 2 of 3 repeats right. Same quadratic as above;
# z² = 3.841458820694124 at 0.95 and 1.642374415149818 at 0.80. For s = 4.5, n = 7, 0.95:
#     10.841458820694124 π² - 12.841458820694124 π + 2.892857142857143 = 0
@pytest.mark.parametrize(
    ("successes", "n", "confidence", "low", "high"),
    [
        (4.5, 7, 0.95, 0.30256002981392754, 0.8819169887384475),
        (0.5, 1, 0.95, 0.05462075552885192, 0.9453792444711481),
        (2 / 3, 1, 0.95, 0.09418601510558017, 0.974663756353499),
        (22 / 3, 11, 0.95, 0.37984896086524866, 0.8672067168120742),
        (4.5, 7, 0.8, 0.40507166636169567, 0.826346217651066),
        (22 / 3, 11, 0.8, 0.47373229763918584, 0.8162976086316464),
    ],
)
def test_successes_need_not_be_a_whole_number(
    successes: float, n: int, confidence: float, low: float, high: float
) -> None:
    # The values come out today too; what is new is that the signature allows them.
    hint = typing.get_type_hints(stats.wilson_interval)["successes"]
    assert hint is float or float in typing.get_args(hint), hint

    result = stats.wilson_interval(successes, n, confidence)

    assert result == pytest.approx((low, high), rel=0, abs=TOL)


def test_uses_normal_dist_and_no_third_party_dependency() -> None:
    tree = ast.parse(Path(stats.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])

    assert "statistics" in imported
    assert imported <= sys.stdlib_module_names | {"__future__", "memh"}
