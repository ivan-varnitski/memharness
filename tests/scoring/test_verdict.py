"""Tests for memh.scoring.verdict: does an arm beat the folder baseline?"""

import json
import random
from collections.abc import Callable, Collection, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memh.config import (
    ExternalArm,
    FolderArm,
    Goalpost,
    ModelEndpoint,
    Models,
    NoneArm,
    RunConfig,
    SecondaryRule,
    TrustRule,
)
from memh.schema import Answer, Judgment, Probe, Validation
from memh.scoring.compare import Comparison, compare_benchmarks, paired_bootstrap
from memh.scoring.efficiency import EFFICIENCY_METRICS, MEDIAN_METRICS, efficiency_table
from memh.scoring.envs import trust_table
from memh.scoring.table import Cell, ProbeRow, ProbeTable
from memh.scoring.trust import TRUST_METRICS
from memh.store import Attempt, ResultStore, RunMeta, UnitKey, UnitRecord

ARM, RAW, CURATED = "mem", "folder-raw", "folder-curated"
ALPHA, BETA, GAMMA = "alpha", "beta", "gamma"
TOKENS, TURNS = "agent_tokens_total_median", "turns_median"
ACC, FSR, CONFLICT = "accuracy", "false_statement_rate", "contradiction_surfacing"
METRICS = (ACC, FSR, CONFLICT, TOKENS, TURNS)
SEED = 11

NO_TRUST = "no trust metric is significantly better"
NO_SECONDARY = "no secondary metric is significantly better"


def verdict_module() -> Any:
    # Imported in the tests, so that each one fails for itself while the module is missing.
    from memh.scoring import verdict

    return verdict


def goalpost(
    trust: Sequence[str] = (ACC, FSR, CONFLICT),
    secondary: Sequence[str] = (TOKENS, TURNS),
    alpha: float = 0.05,
) -> Goalpost:
    return Goalpost(
        baseline="best_folder_per_metric",
        trust=TrustRule(metrics=list(trust), rule="none_worse_and_one_better"),
        secondary=SecondaryRule(any_of=list(secondary), rule="significantly_better"),
        alpha=alpha,
    )


# Hand-made tables. Probe `i` of a benchmark is `<benchmark>-i`, so that arms can be paired.

Which = int | Collection[int]  # a number stands for the first that many of the probes


def members(which: Which) -> Collection[int]:
    return range(which) if isinstance(which, int) else which


def row(benchmark: str, index: int, cells: dict[str, Cell]) -> ProbeRow:
    probe_id = f"{benchmark}-{index:03d}"
    return ProbeRow(benchmark, probe_id, f"{benchmark}-i", "single", (), cells)


def trust(
    n: int = 40,
    *,
    right: Which,
    wrong: Which | None = None,
    surfaced: Which | None = None,
    abstains: bool = False,
    benchmark: str = ALPHA,
    start: int = 0,
) -> ProbeTable:
    """`right` probes are accurate; `wrong` (by default the last 8) state something false.

    Without `surfaced` no probe is a conflict probe. With `abstains` the false statement rate
    is undefined.
    """
    false = range(start + n - 8, start + n) if wrong is None else members(wrong)
    table = []
    for i in range(start, start + n):
        cells = dict.fromkeys(TRUST_METRICS, Cell(0.0, 0.0))
        cells[ACC] = Cell(float(i in members(right)), 1.0)
        cells[FSR] = Cell(0.0, 0.0) if abstains else Cell(float(i in false), 1.0)
        if surfaced is not None:
            cells[CONFLICT] = Cell(float(i in members(surfaced)), 1.0)
        table.append(row(benchmark, i, cells))
    return table


def cost(
    n: int = 40,
    *,
    tokens: float | Callable[[int], float] = 1000,
    turns: float = 6,
    benchmark: str = ALPHA,
    start: int = 0,
) -> ProbeTable:
    """An efficiency table. A fixed number of tokens varies a little between probes."""
    table = []
    for i in range(start, start + n):
        used = tokens(i) if callable(tokens) else tokens + i % 5
        cells = dict.fromkeys(EFFICIENCY_METRICS, Cell(1.0, 1.0))
        cells["agent_tokens_total"] = Cell(used, 1.0)
        cells["turns"] = Cell(turns + i % 2, 1.0)
        table.append(row(benchmark, i, cells))
    return table


GOOD = trust(right=36, wrong=2, surfaced=36)
BASE = trust(right=20, wrong=16, surfaced=12)
BAD = trust(right=4, wrong=30, surfaced=1)
CHEAP = cost(tokens=100, turns=2)
MID = cost(tokens=1000, turns=6)
DEAR = cost(tokens=5000, turns=11)


def decide_tables(
    arm_trust: ProbeTable,
    arm_cost: ProbeTable,
    base_trust: ProbeTable = BASE,
    base_cost: ProbeTable = MID,
    post: Goalpost | None = None,
    **kwargs: Any,
) -> Any:
    """The verdict of the arm against folder-raw alone."""
    return verdict_module().verdict(
        {ARM: arm_trust, RAW: base_trust},
        {ARM: arm_cost, RAW: base_cost},
        ARM,
        post or goalpost(),
        seed=SEED,
        **kwargs,
    )


def by_metric(result: Any) -> dict[str, Any]:
    found = {one.metric: one for one in result.results}
    assert len(found) == len(result.results), "a metric is listed twice"
    return found


def baselines(result: Any) -> dict[str, str | None]:
    return {name: one.baseline for name, one in by_metric(result).items()}


def better(metric: str, baseline: str = RAW) -> str:
    return f"{metric} is significantly better than {baseline}"


def worse(metric: str, baseline: str = RAW) -> str:
    return f"{metric} is significantly worse than {baseline}"


def unmeasured(metric: str) -> str:
    return f"{metric} was not measured"


def missing_probes(n: int, baseline: str) -> str:
    return f"{n} probes of {baseline} have no answer from {ARM}"


def unmatched_probes(n: int, baseline: str) -> str:
    """The arm's probes that the baseline has no answer for."""
    return f"{n} probes of {ARM} have no answer from {baseline}"


def assert_reasons(reasons: list[str], *groups: Sequence[str]) -> None:
    """The reasons are these groups in this order; inside a group the order is free."""
    rest = list(reasons)
    for group in groups:
        found, rest = rest[: len(group)], rest[len(group) :]
        assert sorted(found) == sorted(group), reasons
    assert rest == [], reasons


def numbers(comparison: Comparison | None) -> dict[str, Any] | None:
    """A comparison without its metric name, which for a median may be the cell's."""
    return None if comparison is None else comparison.model_dump(exclude={"metric"})


# The goalpost


@pytest.mark.parametrize(
    ("trust_metrics", "secondary"),
    [
        ((ACC, FSR, CONFLICT), (TOKENS, TURNS)),
        (tuple(TRUST_METRICS), tuple(MEDIAN_METRICS) + tuple(EFFICIENCY_METRICS)),
        (("attribution_accuracy",), ("wall_ms",)),
    ],
)
def test_every_known_metric_is_accepted(
    trust_metrics: tuple[str, ...], secondary: tuple[str, ...]
) -> None:
    verdict_module().check_goalpost(goalpost(trust_metrics, secondary))


@pytest.mark.parametrize("name", ["acuracy", "turns", "turns_median", "agent_tokens_total"])
def test_an_unknown_trust_metric_is_named_with_its_place(name: str) -> None:
    module = verdict_module()

    with pytest.raises(ValueError) as raised:
        module.check_goalpost(goalpost(trust=[ACC, name]))

    assert name in str(raised.value)
    assert "goalpost.trust.metrics" in str(raised.value)


@pytest.mark.parametrize("name", ["turn_median", "accuracy", "memory_tool_ms_median", "tokens"])
def test_an_unknown_secondary_metric_is_named_with_its_place(name: str) -> None:
    module = verdict_module()

    with pytest.raises(ValueError) as raised:
        module.check_goalpost(goalpost(secondary=[TURNS, name]))

    assert name in str(raised.value)
    assert "goalpost.secondary.any_of" in str(raised.value)


@pytest.mark.parametrize(
    "post",
    [
        goalpost(trust=[ACC, FSR, ACC]),
        goalpost(secondary=[TURNS, TURNS]),
        goalpost(trust=[]),
        goalpost(secondary=[]),
    ],
)
def test_a_repeated_metric_or_an_empty_list_is_an_error(post: Goalpost) -> None:
    module = verdict_module()

    with pytest.raises(ValueError):
        module.check_goalpost(post)


# The outcome


def test_a_win_with_its_numbers() -> None:
    result = decide_tables(GOOD, CHEAP)

    assert (result.arm, result.outcome) == (ARM, "WIN")
    assert sorted((one.metric, one.role) for one in result.results) == sorted(
        [(ACC, "trust"), (FSR, "trust"), (CONFLICT, "trust")]
        + [(TOKENS, "secondary"), (TURNS, "secondary")]
    )
    assert baselines(result) == dict.fromkeys(METRICS, RAW)
    assert_reasons(result.reasons, [better(name) for name in METRICS])
    found = by_metric(result)
    # 36 and 20 of 40 are accurate; 2 and 16 of 40 state something false.
    assert found[ACC].comparison.a == pytest.approx(0.9)
    assert found[ACC].comparison.b == pytest.approx(0.5)
    assert found[FSR].comparison.a == pytest.approx(0.05)
    assert found[FSR].comparison.b == pytest.approx(0.4)
    assert found[FSR].comparison.better and not found[FSR].comparison.worse
    # Tokens 100..104 and 1000..1004, eight of each: medians 102 and 1002.
    assert found[TOKENS].comparison.a == pytest.approx(102)
    assert found[TOKENS].comparison.b == pytest.approx(1002)
    # Turns 2 or 3 and 6 or 7, half each: medians 2.5 and 6.5.
    assert found[TURNS].comparison.a == pytest.approx(2.5)
    assert found[TURNS].comparison.b == pytest.approx(6.5)


@pytest.mark.parametrize(
    ("arm_trust", "arm_cost", "outcome", "worse_ones", "better_ones", "lacking"),
    [
        pytest.param(BAD, CHEAP, "LOSS", [ACC, FSR, CONFLICT], [TOKENS, TURNS], [], id="loss"),
        pytest.param(BASE, DEAR, "INCONCLUSIVE", [TOKENS, TURNS], [], [NO_TRUST, NO_SECONDARY],
                     id="only-secondary-worse"),
        pytest.param(BASE, MID, "INCONCLUSIVE", [], [], [NO_TRUST, NO_SECONDARY], id="equal"),
        pytest.param(BASE, CHEAP, "INCONCLUSIVE", [], [TOKENS, TURNS], [NO_TRUST],
                     id="only-cheaper"),
        pytest.param(GOOD, MID, "INCONCLUSIVE", [], [ACC, FSR, CONFLICT], [NO_SECONDARY],
                     id="only-better-answers"),
        pytest.param(GOOD, DEAR, "INCONCLUSIVE", [TOKENS, TURNS], [ACC, FSR, CONFLICT],
                     [NO_SECONDARY], id="better-and-dearer"),
        pytest.param(trust(right=36, wrong=30, surfaced=12), CHEAP, "LOSS", [FSR],
                     [ACC, TOKENS, TURNS], [], id="one-trust-worse-outweighs"),
        pytest.param(trust(right=2, wrong=16, surfaced=12), CHEAP, "LOSS", [ACC],
                     [TOKENS, TURNS], [], id="accuracy-alone-worse"),
        pytest.param(trust(right=20, wrong=16, surfaced=0), MID, "LOSS", [CONFLICT], [], [],
                     id="conflicts-alone-worse"),
        pytest.param(trust(right=36, wrong=16, surfaced=12), CHEAP, "WIN", [],
                     [ACC, TOKENS, TURNS], [], id="accuracy-alone-better"),
        pytest.param(trust(right=20, wrong=1, surfaced=12), CHEAP, "WIN", [],
                     [FSR, TOKENS, TURNS], [], id="false-statements-alone-better"),
        pytest.param(trust(right=20, wrong=16, surfaced=39), CHEAP, "WIN", [],
                     [CONFLICT, TOKENS, TURNS], [], id="conflicts-alone-better"),
        pytest.param(GOOD, cost(tokens=5000, turns=2), "WIN", [TOKENS],
                     [ACC, FSR, CONFLICT, TURNS], [], id="only-turns-better"),
        pytest.param(GOOD, cost(tokens=100, turns=11), "WIN", [TURNS],
                     [ACC, FSR, CONFLICT, TOKENS], [], id="only-tokens-better"),
    ],
)  # fmt: skip
def test_the_outcome_follows_from_what_is_significant(
    arm_trust: ProbeTable,
    arm_cost: ProbeTable,
    outcome: str,
    worse_ones: list[str],
    better_ones: list[str],
    lacking: list[str],
) -> None:
    result = decide_tables(arm_trust, arm_cost)

    assert result.outcome == outcome
    found = by_metric(result)
    assert {name for name in METRICS if found[name].comparison.worse} == set(worse_ones)
    assert {name for name in METRICS if found[name].comparison.better} == set(better_ones)
    assert_reasons(
        result.reasons,
        [worse(name) for name in worse_ones],
        [better(name) for name in better_ones],
        *[[line] for line in lacking],
    )


@pytest.mark.parametrize(
    ("arm_trust", "arm_cost"), [(GOOD, CHEAP), (BAD, CHEAP), (BASE, MID)], ids=["win", "loss", "no"]
)
def test_an_untrusted_judge_withholds_any_verdict_but_keeps_the_numbers(
    arm_trust: ProbeTable, arm_cost: ProbeTable
) -> None:
    problems = [
        "judge not validated for beta: no validation",
        "judge not validated for alpha: false accepts 14.0% > 10.0%",
    ]
    trusted = decide_tables(arm_trust, arm_cost)

    result = decide_tables(arm_trust, arm_cost, judge_problems=problems)

    assert result.outcome == "WITHHELD"
    assert result.reasons[:2] == problems  # as they were given, ahead of everything else
    assert result.results == trusted.results
    significant = [one for one in trusted.reasons if "significantly" in one and "no " not in one]
    assert result.reasons[2 : 2 + len(significant)] == significant


def test_the_models_are_frozen() -> None:
    result = decide_tables(GOOD, CHEAP)

    with pytest.raises(ValidationError):
        result.outcome = "LOSS"
    with pytest.raises(ValidationError):
        result.results[0].baseline = None


# Significance


@pytest.mark.parametrize(("alpha", "significant"), [(0.5, True), (0.001, False)])
def test_significance_is_at_the_alpha_of_the_goalpost(alpha: float, significant: bool) -> None:
    # Of 40 probes, 7 only one side gets right and 2 only the other: a difference of 0.125 with
    # a standard error of about 0.072, that is 1.7 of them. The 50% interval ends 0.67 errors
    # from the middle and the 99.9% one 3.3.
    more = trust(right=27, surfaced=12)
    less = trust(right={*range(20), 27, 28}, surfaced=12)
    post = goalpost(alpha=alpha)

    up = decide_tables(more, CHEAP, less, post=post)
    down = decide_tables(less, CHEAP, more, post=post)

    assert up.outcome == ("WIN" if significant else "INCONCLUSIVE")
    assert down.outcome == ("LOSS" if significant else "INCONCLUSIVE")
    expected = paired_bootstrap(more, less, ACC, alpha=alpha, seed=SEED)
    assert by_metric(up)[ACC].comparison == expected
    assert by_metric(up)[ACC].by_benchmark == compare_benchmarks(
        more, less, ACC, alpha=alpha, seed=SEED
    )


def test_comparisons_are_the_paired_bootstrap_with_the_run_seed() -> None:
    def tables(n: int, benchmark: str, shift: int) -> tuple[ProbeTable, ProbeTable]:
        scored = trust(
            n,
            right={i for i in range(n) if (i + shift) % 3},
            wrong={i for i in range(n) if (i + shift) % 5 == 0},
            surfaced={i for i in range(n) if (i + shift) % 2},
            benchmark=benchmark,
        )
        used = cost(
            n, tokens=lambda i: 1000 + (i * 37 + shift * 211) % 401, turns=3, benchmark=benchmark
        )
        return scored, used

    arm_a, arm_b = tables(30, ALPHA, 0), tables(45, BETA, 1)
    base_a, base_b = tables(30, ALPHA, 2), tables(45, BETA, 3)
    arm_trust, arm_cost = arm_a[0] + arm_b[0], arm_a[1] + arm_b[1]
    base_trust, base_cost = base_a[0] + base_b[0], base_a[1] + base_b[1]
    post = goalpost(secondary=[TOKENS, "agent_tokens_total"])

    result = decide_tables(arm_trust, arm_cost, base_trust, base_cost, post=post)

    found = by_metric(result)
    for name in (ACC, FSR, CONFLICT):
        options: dict[str, Any] = {"lower_is_better": name == FSR, "seed": SEED}
        assert found[name].comparison == paired_bootstrap(arm_trust, base_trust, name, **options)
        assert found[name].by_benchmark == compare_benchmarks(
            arm_trust, base_trust, name, **options
        )
    for name, statistic in ((TOKENS, "median"), ("agent_tokens_total", "ratio")):
        options = {"statistic": statistic, "lower_is_better": True, "seed": SEED}
        cell = "agent_tokens_total"
        expected = paired_bootstrap(arm_cost, base_cost, cell, **options)
        assert numbers(found[name].comparison) == numbers(expected)
        assert list(found[name].by_benchmark) == [ALPHA, BETA]
        for benchmark, comparison in compare_benchmarks(
            arm_cost, base_cost, cell, **options
        ).items():
            assert numbers(found[name].by_benchmark[benchmark]) == numbers(comparison)


@pytest.mark.parametrize(("metric", "is_better"), [(TOKENS, True), ("agent_tokens_total", False)])
def test_a_median_metric_takes_the_median_and_any_other_the_mean(
    metric: str, is_better: bool
) -> None:
    # 35 probes of 100 tokens and 5 of 100000: median 100, mean 12587.5. The baseline has 1000.
    arm_cost = cost(tokens=lambda i: 100_000 if i % 8 == 0 else 100)
    base_cost = cost(tokens=lambda i: 1000)

    result = decide_tables(GOOD, arm_cost, base_cost=base_cost, post=goalpost(secondary=[metric]))

    comparison = by_metric(result)[metric].comparison
    assert comparison.a == pytest.approx(100 if is_better else 12587.5)
    assert (comparison.better, comparison.worse) == (is_better, not is_better)
    assert result.outcome == ("WIN" if is_better else "INCONCLUSIVE")


# Across benchmarks


@pytest.mark.parametrize("mirrored", [False, True], ids=["small-win", "small-lose"])
def test_a_large_benchmark_does_not_outweigh_small_ones(mirrored: bool) -> None:
    # alpha: 300 probes, 150 against 240 right (-0.3). beta and gamma: 30 probes, 30 against 9
    # right (+0.7). Composite: (-0.3 + 0.7 + 0.7) / 3 = +0.367. Pooled: 210 against 258 of 360.
    def side(big: int, small: int) -> ProbeTable:
        return (
            trust(300, right=big)
            + trust(30, right=small, benchmark=BETA)
            + trust(30, right=small, benchmark=GAMMA)
        )

    first, second = side(150, 30), side(240, 9)
    arm, base = (second, first) if mirrored else (first, second)
    used = cost(300) + cost(30, benchmark=BETA) + cost(30, benchmark=GAMMA)
    cheap = (
        cost(300, tokens=100)
        + cost(30, tokens=100, benchmark=BETA)
        + cost(30, tokens=100, benchmark=GAMMA)
    )

    result = decide_tables(arm, cheap, base, used, post=goalpost(trust=[ACC]))

    assert result.outcome == ("LOSS" if mirrored else "WIN")
    found = by_metric(result)[ACC]
    assert found.comparison.delta == pytest.approx((-1 if mirrored else 1) * 1.1 / 3)
    assert found.comparison.benchmarks == [ALPHA, BETA, GAMMA]
    # The large benchmark alone says the opposite, and is shown.
    assert list(found.by_benchmark) == [ALPHA, BETA, GAMMA]
    assert found.by_benchmark[ALPHA].delta == pytest.approx(0.3 if mirrored else -0.3)
    assert found.by_benchmark == compare_benchmarks(arm, base, ACC, seed=SEED)


# The baseline


def with_candidates(
    arm: tuple[ProbeTable, ProbeTable],
    raw: tuple[ProbeTable, ProbeTable],
    curated: tuple[ProbeTable, ProbeTable],
    others: dict[str, tuple[ProbeTable, ProbeTable]] | None = None,
    post: Goalpost | None = None,
) -> Any:
    sides = {ARM: arm, RAW: raw, CURATED: curated} | (others or {})
    return verdict_module().verdict(
        {name: side[0] for name, side in sides.items()},
        {name: side[1] for name, side in sides.items()},
        ARM,
        post or goalpost(),
        seed=SEED,
    )


def test_the_baseline_is_chosen_for_each_metric() -> None:
    # raw is better at accuracy, conflicts and turns; curated at false statements and tokens.
    raw = (trust(right=30, wrong=20, surfaced=30), cost(tokens=2000, turns=3))
    curated = (trust(right=20, wrong=4, surfaced=10), cost(tokens=500, turns=8))
    arm = (trust(right=38, wrong=0, surfaced=39), cost(tokens=100, turns=1))

    result = with_candidates(arm, raw, curated)

    assert baselines(result) == {
        ACC: RAW,
        CONFLICT: RAW,
        TURNS: RAW,
        FSR: CURATED,
        TOKENS: CURATED,
    }
    found = by_metric(result)
    assert found[ACC].comparison.b == pytest.approx(30 / 40)
    assert found[FSR].comparison.b == pytest.approx(4 / 40)
    assert found[TOKENS].comparison.b == pytest.approx(502)
    assert found[TURNS].comparison.b == pytest.approx(3.5)
    assert result.outcome == "WIN"
    assert_reasons(
        result.reasons,
        [better(ACC), better(CONFLICT), better(TURNS), better(FSR, CURATED),
         better(TOKENS, CURATED)],
    )  # fmt: skip


def test_beating_only_the_weaker_folder_is_not_enough() -> None:
    weak = (BAD, DEAR)
    strong = (GOOD, CHEAP)

    for raw, curated in ((weak, strong), (strong, weak)):
        result = with_candidates((BASE, MID), raw, curated)

        assert result.outcome == "LOSS"
        assert set(baselines(result).values()) == {CURATED if raw is weak else RAW}


def test_a_tie_takes_the_curated_folder() -> None:
    # The same shares on different probes.
    raw = (trust(right=20, wrong=10, surfaced=20), MID)
    curated = (trust(right=range(20, 40), wrong=range(10), surfaced=range(20, 40)), MID)

    result = with_candidates((GOOD, CHEAP), raw, curated)

    assert baselines(result) == dict.fromkeys(METRICS, CURATED)
    expected = paired_bootstrap(GOOD, curated[0], ACC, seed=SEED)
    assert by_metric(result)[ACC].comparison == expected


@pytest.mark.parametrize("defined", [RAW, CURATED])
def test_a_folder_without_the_metric_leaves_it_to_the_other(defined: str) -> None:
    states = (trust(right=20, wrong=16), MID)
    silent = (trust(right=25, abstains=True), MID)
    raw, curated = (states, silent) if defined == RAW else (silent, states)

    result = with_candidates((GOOD, CHEAP), raw, curated)

    found = by_metric(result)[FSR]
    assert found.baseline == defined
    assert found.comparison.b == pytest.approx(16 / 40)
    assert found.comparison.better


@pytest.mark.parametrize("winner", [RAW, CURATED])
def test_the_folders_are_ranked_on_the_probes_that_all_have(winner: str) -> None:
    # The arm has probes 0-39. One folder has them all, the other only 0-19. On 0-19 the full one
    # is better (16 against 12 right, 102 against 202 tokens); over all it is worse (16 of 40).
    full = (
        trust(right=16, surfaced=16),
        cost(tokens=lambda i: 100 + i % 5 if i < 20 else 9000, turns=6),
    )
    part = (trust(20, right=12, surfaced=12), cost(20, tokens=200, turns=6))
    arm = (trust(right=36, surfaced=36), cost(tokens=10, turns=2))
    # An arm that is no candidate does not narrow the probes.
    others = {"none": (trust(1, right=1), cost(1))}
    raw, curated = (full, part) if winner == RAW else (part, full)

    result = with_candidates(arm, raw, curated, others)

    found = by_metric(result)
    for name in (ACC, CONFLICT, TOKENS):
        assert found[name].baseline == winner, name
    # The comparison itself is over every probe that the arm shares with the baseline.
    assert found[ACC].comparison.n_pairs == 40
    assert found[ACC].comparison.b == pytest.approx(16 / 40)
    assert found[TOKENS].comparison.n_pairs == 40


def test_the_probes_of_the_arm_limit_the_ranking() -> None:
    # On the arm's probes 0-19 raw is better (16 against 10 right); over 0-39 curated is
    # (16 against 30).
    raw = (trust(right=16), MID)
    curated = (trust(right={*range(10), *range(20, 40)}), DEAR)
    arm = (trust(20, right=20), cost(20, tokens=100, turns=2))

    result = with_candidates(arm, raw, curated, post=goalpost([ACC], [TOKENS]))

    found = by_metric(result)[ACC]
    assert found.baseline == RAW
    assert found.comparison.n_pairs == 20
    assert found.comparison.b == pytest.approx(16 / 20)
    assert missing_probes(20, RAW) in result.reasons
    assert not any(CURATED in reason for reason in result.reasons)


def test_a_folder_that_shares_no_probe_with_the_arm_is_passed_over() -> None:
    elsewhere = (trust(10, right=10, start=100), cost(10, tokens=1, start=100))

    result = with_candidates((GOOD, CHEAP), (BASE, MID), elsewhere)

    assert baselines(result) == dict.fromkeys(METRICS, RAW)
    assert result.outcome == "WIN"


def test_the_folders_are_ranked_by_the_composite_over_benchmarks() -> None:
    # raw: 180 of 200 and 2 of 20, composite (0.9 + 0.1) / 2 = 0.5, pooled 0.83.
    # curated: 120 of 200 and 12 of 20, composite and pooled 0.6.
    raw = (
        trust(200, right=180) + trust(20, right=2, benchmark=BETA),
        cost(200) + cost(20, benchmark=BETA),
    )
    curated = (
        trust(200, right=120) + trust(20, right=12, benchmark=BETA),
        cost(200) + cost(20, benchmark=BETA),
    )
    arm = (
        trust(200, right=195) + trust(20, right=19, benchmark=BETA),
        cost(200, tokens=100) + cost(20, tokens=100, benchmark=BETA),
    )

    result = with_candidates(arm, raw, curated, post=goalpost(trust=[ACC]))

    found = by_metric(result)[ACC]
    assert found.baseline == CURATED
    assert found.comparison.b == pytest.approx(0.6)


# Folders with gaps


def costs_of(scored: ProbeTable, tokens: float) -> ProbeTable:
    """An efficiency row for each probe of a trust table."""
    cells = cost(1, tokens=tokens)[0].cells
    return [
        ProbeRow(one.benchmark, one.probe_id, one.instance_id, "single", (), cells)
        for one in scored
    ]


def conflict_side(
    *, right: int, surfaced: int, used: float, separate: bool, gap: bool = False
) -> tuple[ProbeTable, ProbeTable]:
    """10 conflict probes, with `separate` in a benchmark of their own, and 30 other probes.

    Of each part the given share out of 10 is accurate. With `gap` the conflict probes are absent.
    """
    name = GAMMA if separate else ALPHA
    scored = trust(10, right=right, wrong=10 - right, surfaced=surfaced, benchmark=name) + trust(
        30, right=range(10, 10 + 3 * right), wrong=range(10 + 3 * right, 40), start=10
    )
    costs = cost(10, tokens=used, benchmark=name) + cost(30, tokens=used, start=10)
    if gap:
        return scored[10:], costs[10:]
    return scored, costs


@pytest.mark.parametrize("separate", [False, True], ids=["one-benchmark", "own-benchmark"])
@pytest.mark.parametrize("gappy", [RAW, CURATED])
def test_a_folder_that_lacks_the_conflict_probes_does_not_hide_a_loss(
    gappy: str, separate: bool
) -> None:
    full_name = CURATED if gappy == RAW else RAW
    arm = conflict_side(right=10, surfaced=0, used=100, separate=separate)
    sides = {
        full_name: conflict_side(right=5, surfaced=10, used=1000, separate=separate),
        gappy: conflict_side(right=5, surfaced=10, used=1000, separate=separate, gap=True),
    }

    result = with_candidates(arm, sides[RAW], sides[CURATED])

    found = by_metric(result)[CONFLICT]
    assert found.baseline == full_name
    assert (found.comparison.a, found.comparison.b) == (0.0, 1.0)
    # Pairs are all the shared probes of the benchmarks that count, with the metric or without.
    assert found.comparison.n_pairs == (10 if separate else 40)
    assert found.comparison.worse
    assert result.outcome == "LOSS"
    assert worse(CONFLICT, full_name) in result.reasons
    assert unmeasured(CONFLICT) not in result.reasons


@pytest.mark.parametrize("gappy", [RAW, CURATED])
def test_the_folder_with_more_benchmarks_is_the_baseline_whatever_the_scores(gappy: str) -> None:
    # alpha: the arm has 38 of 40 right, the full folder 20, the gappy one 22. beta: the arm none,
    # the full folder all 40. Against the full one: (0.95 + 0) / 2 and (0.5 + 1) / 2.
    full_name = CURATED if gappy == RAW else RAW

    def side(alpha: int, beta: int | None, used: float) -> tuple[ProbeTable, ProbeTable]:
        scored, costs = trust(right=alpha), cost(tokens=used)
        if beta is not None:
            scored += trust(right=beta, benchmark=BETA)
            costs += cost(tokens=used, benchmark=BETA)
        return scored, costs

    sides = {full_name: side(20, 40, 1000), gappy: side(22, None, 1000)}

    result = with_candidates(
        side(38, 0, 100), sides[RAW], sides[CURATED], post=goalpost([ACC], [TOKENS])
    )

    assert baselines(result) == {ACC: full_name, TOKENS: full_name}
    comparison = by_metric(result)[ACC].comparison
    assert comparison.benchmarks == [ALPHA, BETA]
    assert comparison.a == pytest.approx(0.475)
    assert comparison.b == pytest.approx(0.75)
    assert result.outcome == "LOSS"
    assert_reasons(result.reasons, [worse(ACC, full_name)], [better(TOKENS, full_name)])


def test_folders_that_share_different_probes_with_the_arm_leave_the_curated_one() -> None:
    # raw has probes 0-19, all right; curated has 20-39, half right.
    raw = (trust(20, right=20), cost(20))
    curated = (trust(20, right=range(20, 30), start=20), cost(20, start=20))

    result = with_candidates((GOOD, CHEAP), raw, curated, post=goalpost([ACC], [TOKENS]))

    assert baselines(result) == {ACC: CURATED, TOKENS: CURATED}
    comparison = by_metric(result)[ACC].comparison
    assert comparison.n_pairs == 20
    assert comparison.b == pytest.approx(0.5)
    assert unmeasured(ACC) not in result.reasons
    assert unmatched_probes(20, CURATED) in result.reasons


@pytest.mark.parametrize("better_one", [RAW, CURATED])
def test_with_as_many_benchmarks_the_common_probes_still_decide(better_one: str) -> None:
    # On the arm's 40 probes of alpha and of beta one folder has 24 right of each and the other
    # 16. The other one has 60 more probes of alpha, all right, and a benchmark the arm never ran:
    # neither a probe nor such a benchmark counts towards having more.
    def side(*tables: ProbeTable) -> tuple[ProbeTable, ProbeTable]:
        scored = [one for table in tables for one in table]
        return scored, costs_of(scored, 1000)

    stronger = side(trust(right=24), trust(right=24, benchmark=BETA))
    bigger = side(
        trust(100, right={*range(16), *range(40, 100)}),
        trust(right=16, benchmark=BETA),
        trust(right=40, benchmark=GAMMA),
    )
    arm = (
        GOOD + trust(right=36, benchmark=BETA),
        cost(tokens=1) + cost(tokens=1, benchmark=BETA),
    )
    raw, curated = (stronger, bigger) if better_one == RAW else (bigger, stronger)

    result = with_candidates(arm, raw, curated, post=goalpost([ACC], [TOKENS]))

    assert by_metric(result)[ACC].baseline == better_one
    assert by_metric(result)[ACC].comparison.b == pytest.approx(0.6)


def test_probes_that_a_baseline_did_not_answer_are_counted_after_its_other_line() -> None:
    def side(scored: ProbeTable, used: float, only_cost: Collection[int] = ()) -> Any:
        """Efficiency rows for every scored probe, and for probes whose judgment failed."""
        extra = [one for i in only_cost for one in cost(1, tokens=used, start=i)]
        return scored, costs_of(scored, used) + extra

    # The arm: probes 0-39 of alpha and 0-9 of beta, and probe 40, whose judgment failed.
    arm = side(trust(right=38) + trust(10, right=9, benchmark=BETA), 100, only_cost=[40])
    # raw, the more accurate: lacks 37-39 of the arm's alpha, and so 4 with probe 40. It has 5
    # probes that the arm lacks.
    raw = side(
        trust(37, right=30) + trust(5, right=1, start=60) + trust(10, right=5, benchmark=BETA),
        2000,
    )
    # curated, the cheaper: lacks 2 of the arm's beta, and probe 40; nothing the arm lacks.
    curated = side(trust(right=10) + trust(8, right=2, benchmark=BETA), 500)

    result = with_candidates(arm, raw, curated, post=goalpost([ACC], [TOKENS]))

    assert baselines(result) == {ACC: RAW, TOKENS: CURATED}
    assert_reasons(
        result.reasons,
        [better(ACC), better(TOKENS, CURATED)],
        [missing_probes(5, RAW), unmatched_probes(4, RAW), unmatched_probes(3, CURATED)],
    )
    first = result.reasons.index(missing_probes(5, RAW))
    assert result.reasons[first + 1] == unmatched_probes(4, RAW)


VARIANTS = ("folder-curated+raw","folder-curated+semantic", "folder-raw+semantic", "none",
            "todo-ledger", "other-mem")  # fmt: skip


def test_only_the_two_folders_can_be_the_baseline() -> None:
    best = (trust(right=40, wrong=0, surfaced=40), cost(tokens=1, turns=1))
    others = dict.fromkeys(VARIANTS, best)

    result = with_candidates((GOOD, CHEAP), (BASE, MID), (BAD, DEAR), others)

    assert baselines(result) == dict.fromkeys(METRICS, RAW)
    assert result.outcome == "WIN"


@pytest.mark.parametrize("empty_folders", [False, True])
def test_without_a_folder_nothing_is_measured(empty_folders: bool) -> None:
    sides = dict.fromkeys(VARIANTS, (BASE, MID)) | {ARM: (GOOD, CHEAP)}
    if empty_folders:  # tables of arms that were not run; neither shares a probe
        sides |= {RAW: ([], []), CURATED: ([], [])}

    result = verdict_module().verdict(
        {name: side[0] for name, side in sides.items()},
        {name: side[1] for name, side in sides.items()},
        ARM,
        goalpost(),
        seed=SEED,
    )

    assert result.outcome == "INCONCLUSIVE"
    for one in result.results:
        assert (one.comparison, one.by_benchmark) == (None, {}), one.metric
        if not empty_folders:
            assert one.baseline is None
    assert_reasons(
        result.reasons, [unmeasured(name) for name in METRICS], [NO_TRUST], [NO_SECONDARY]
    )


# Missing metrics


def test_a_metric_without_probes_is_neither_better_nor_worse() -> None:
    arm = trust(right=36, wrong=2)  # no conflict probes on either side
    base = trust(right=20, wrong=16)

    result = decide_tables(arm, CHEAP, base)

    assert result.outcome == "WIN"
    found = by_metric(result)[CONFLICT]
    assert (found.comparison, found.by_benchmark) == (None, {})
    assert_reasons(
        result.reasons,
        [better(name) for name in (ACC, FSR, TOKENS, TURNS)],
        [unmeasured(CONFLICT)],
    )


def test_a_metric_that_the_arm_does_not_define_is_not_measured() -> None:
    silent = trust(right=36, abstains=True, surfaced=36)  # it never states anything

    result = decide_tables(silent, CHEAP)

    assert by_metric(result)[FSR].comparison is None
    assert unmeasured(FSR) in result.reasons
    assert result.outcome == "WIN"


def test_without_any_trust_metric_a_cheaper_arm_does_not_win() -> None:
    nothing = trust(right=36, wrong=2)

    result = decide_tables(nothing, CHEAP, post=goalpost(trust=[CONFLICT]))

    assert result.outcome == "INCONCLUSIVE"
    assert_reasons(
        result.reasons,
        [better(TOKENS), better(TURNS)],
        [unmeasured(CONFLICT)],
        [NO_TRUST],
    )


def test_without_efficiency_numbers_there_is_no_win() -> None:
    result = decide_tables(GOOD, [], base_cost=[])

    assert result.outcome == "INCONCLUSIVE"
    assert_reasons(
        result.reasons,
        [better(ACC), better(FSR), better(CONFLICT)],
        [unmeasured(TOKENS), unmeasured(TURNS)],
        [NO_SECONDARY],
    )


# Probes without an answer


def test_probes_that_the_arm_did_not_answer_are_counted_for_each_baseline() -> None:
    def side(right: int, used: float, extra: int) -> tuple[ProbeTable, ProbeTable]:
        """The arm's 40 probes of alpha and 10 of beta, and `extra` more of alpha."""
        n = 40 + extra
        return (
            trust(n, right=right, wrong=8) + trust(10, right=5, benchmark=BETA),
            cost(n, tokens=used) + cost(10, tokens=used, benchmark=BETA),
        )

    arm = side(38, 100, 0)
    # raw: more accurate, 3 more in alpha and 2 more in beta, and a benchmark the arm never ran.
    raw_trust, raw_cost = side(30, 2000, 3)
    raw = (
        raw_trust
        + trust(2, right=1, benchmark=BETA, start=10)
        + trust(25, right=5, benchmark=GAMMA),
        raw_cost + cost(2, benchmark=BETA, start=10) + cost(25, benchmark=GAMMA),
    )
    # curated: cheaper, 4 more probes, with other IDs than raw's.
    curated_trust, curated_cost = side(10, 500, 0)
    curated = (
        curated_trust + trust(4, right=1, start=60),
        curated_cost + cost(4, tokens=500, start=60),
    )

    result = with_candidates(arm, raw, curated, post=goalpost([ACC], [TOKENS]))

    assert baselines(result) == {ACC: RAW, TOKENS: CURATED}
    assert result.outcome == "WIN"
    assert_reasons(
        result.reasons,
        [better(ACC), better(TOKENS, CURATED)],
        [missing_probes(5, RAW), missing_probes(4, CURATED)],
    )


# The arm answered nothing of beta or gamma. The baseline has 3 more probes of alpha than the arm,
# 12 of beta and 7 of gamma.
@pytest.mark.parametrize(
    ("attempted", "count"),
    [
        (None, 3),
        ([ALPHA], 3),
        ([], 3),  # alpha is in the arm's tables, so it counts all the same
        ([ALPHA, BETA], 3 + 12),
        ([BETA], 3 + 12),
        ({BETA, GAMMA}, 3 + 12 + 7),
        ([ALPHA, "delta"], 3),  # nobody has a probe of it
    ],
)
def test_a_benchmark_that_the_arm_failed_completely_counts_all_its_probes(
    attempted: Collection[str] | None, count: int
) -> None:
    base_trust = (
        trust(43, right=20, wrong=16)
        + trust(12, right=6, benchmark=BETA)
        + trust(7, right=3, wrong=1, benchmark=GAMMA)
    )
    base_cost = cost(43) + cost(12, benchmark=BETA) + cost(7, benchmark=GAMMA)
    post = goalpost([ACC], [TOKENS])
    plain = decide_tables(GOOD, CHEAP, base_trust, base_cost, post=post)

    result = decide_tables(GOOD, CHEAP, base_trust, base_cost, post=post, attempted=attempted)

    assert result.outcome == plain.outcome == "WIN"
    assert result.results == plain.results
    assert_reasons(result.reasons, [better(ACC), better(TOKENS)], [missing_probes(count, RAW)])


def test_reasons_come_in_their_order() -> None:
    problem = "judge not validated for alpha: no validation"
    base = (trust(45, right=20, wrong=16), cost(45))

    result = verdict_module().verdict(
        {ARM: trust(right=2, wrong=1), RAW: base[0]},
        {ARM: DEAR, RAW: base[1]},
        ARM,
        goalpost(),
        judge_problems=[problem],
        seed=SEED,
    )

    assert result.outcome == "WITHHELD"
    assert_reasons(
        result.reasons,
        [problem],
        [worse(ACC), worse(TOKENS), worse(TURNS)],
        [better(FSR)],
        [unmeasured(CONFLICT)],
        [missing_probes(5, RAW)],
    )


# Determinism


def test_the_same_input_and_seed_give_the_same_verdict_in_any_order() -> None:
    def noisy(shift: int) -> tuple[ProbeTable, ProbeTable]:
        scored, used = [], []
        for benchmark, n in ((ALPHA, 40), (BETA, 25)):
            scored += trust(
                n,
                right={i for i in range(n) if (i + shift) % 3},
                surfaced={i for i in range(n) if (i + shift) % 4},
                benchmark=benchmark,
            )
            step = 131 + 29 * shift  # so that the differences from probe to probe vary
            used += cost(
                n,
                tokens=lambda i, step=step: 900 + (i * step + shift * 17) % 307,
                benchmark=benchmark,
            )
        return scored, used

    sides = {ARM: noisy(0), RAW: noisy(1), CURATED: noisy(2)}
    post = goalpost(secondary=["agent_tokens_total", TURNS])
    rng = random.Random(3)

    def run(names: Sequence[str], seed: int, shuffle: bool) -> Any:
        trusts, costs = {}, {}
        for name in names:
            scored, used = (list(table) for table in sides[name])
            if shuffle:
                rng.shuffle(scored)
                rng.shuffle(used)
            trusts[name], costs[name] = scored, used
        return verdict_module().verdict(trusts, costs, ARM, post, seed=seed)

    first = run([ARM, RAW, CURATED], SEED, False)
    again = run([ARM, RAW, CURATED], SEED, False)
    shuffled = run([CURATED, RAW, ARM], SEED, True)
    reseeded = run([ARM, RAW, CURATED], SEED + 1, False)

    assert first.model_dump_json() == again.model_dump_json()
    assert first.model_dump_json() == shuffled.model_dump_json()
    one = by_metric(first)["agent_tokens_total"].comparison
    two = by_metric(reseeded)["agent_tokens_total"].comparison
    assert (one.ci_low, one.ci_high) != (two.ci_low, two.ci_high)


# From a store

PROBES = 30
JUDGE = "judge-model"


def run_config(*externals: str, **changes: Any) -> RunConfig:
    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    arms: list[Any] = [
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated"),
        *[
            ExternalArm(type="external", name=name, mcp="stdio:x", control="http://x.invalid")
            for name in externals
        ],
        NoneArm(type="none"),
    ]
    values: dict[str, Any] = {
        "run_name": "verdict",
        "models": Models(agent=endpoint("agent"), judge=endpoint(JUDGE)),
        "arms": arms,
        "benchmarks": {ALPHA: {}, BETA: {}},
        "seed": SEED,
    }
    return RunConfig(**(values | changes))


def begin(store: ResultStore, config: RunConfig) -> None:
    created = datetime(2026, 3, 1, 12, tzinfo=UTC)
    store.begin_run(config, RunMeta(run_id="r", created_at=created, harness_version="1"))


def add_probe(store: ResultStore, benchmark: str, probe_id: str) -> None:
    probe = Probe(
        probe_id=probe_id,
        instance_id=f"{probe_id}-i",
        question="q?",
        gold_answers=["g"],
        answer_kind="short",
        category="single",
        trust_tags=[],
    )
    store.add_instance(benchmark, probe.instance_id, [probe], {})


def add_answer(
    store: ResultStore,
    benchmark: str,
    probe_id: str,
    arm: str,
    *,
    label: str = "correct",
    method: str = "llm",
    judge_model: str = JUDGE,
    judge_error: str | None = None,
    tta_offset: int = -1,
    turns: int = 6,
    tokens: int = 1000,
) -> None:
    attempt = Attempt(
        probe_id=probe_id,
        instance_id=f"{probe_id}-i",
        benchmark=benchmark,
        arm=arm,
        repeat=0,
        tta_offset=tta_offset,
        seed=1,
        answer=Answer(status="answered", answer="a", confidence=0.5),
        turns=turns,
        tokens_in=tokens,
        tokens_out=10,
    )
    store.add_attempt(attempt)
    key = UnitKey(probe_id, arm, 0, tta_offset)
    if judge_error is not None:
        store.add_judgment(key, judge_model, None, error=judge_error)
    else:
        judgment = Judgment(label=label, rationale="r", method=method)  # type: ignore[arg-type]
        store.add_judgment(key, judge_model, judgment)


def validation(benchmark: str, status: str = "passed", **changes: Any) -> Validation:
    values: dict[str, Any] = {"benchmark": benchmark, "judge_model": JUDGE, "status": status}
    return Validation(**(values | changes))


# Arm: (how many of each benchmark's probes are right, turns, tokens).
ANSWERS = {
    RAW: (15, 6, 1000),
    CURATED: (10, 8, 1500),
    "mem-w": (29, 2, 100),
    "mem-l": (1, 2, 100),
    "mem-i": (15, 6, 1000),  # what raw does
    "none": (30, 1, 1),
}
EXTERNALS = ("mem-w", "mem-l", "mem-i")


def fill(store: ResultStore, *, reverse: bool = False) -> RunConfig:
    config = run_config(*EXTERNALS)
    begin(store, config)
    order = -1 if reverse else 1
    probes = [(benchmark, i) for benchmark in (ALPHA, BETA) for i in range(PROBES)]
    for benchmark, i in probes[::order]:
        probe_id = f"{benchmark}-{i:03d}"
        add_probe(store, benchmark, probe_id)
        for arm, (right, turns, tokens) in list(ANSWERS.items())[::order]:
            spread = (i * 37) % 101 if arm != "mem-w" else (i * 53) % 97
            add_answer(
                store,
                benchmark,
                probe_id,
                arm,
                label="correct" if i < right else "incorrect",
                turns=turns,
                tokens=tokens + spread,
            )
    return config


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "run") as made:
        yield made


def test_decide_gives_and_stores_a_verdict_for_each_external_arm(store: ResultStore) -> None:
    module = verdict_module()
    config = fill(store)
    store.set_judge_validations([validation(ALPHA), validation(BETA)])
    store.set_verdicts([("gone", "WIN", "{}")])

    results = module.decide(store, config)

    assert [(one.arm, one.outcome) for one in results] == [
        ("mem-w", "WIN"),
        ("mem-l", "LOSS"),
        ("mem-i", "INCONCLUSIVE"),
    ]
    rows = store.verdicts()
    assert [(arm, outcome) for arm, outcome, _ in rows] == [
        (one.arm, one.outcome) for one in results
    ]
    assert [module.Verdict.model_validate_json(detail) for _, _, detail in rows] == results
    names = (RAW, CURATED, *EXTERNALS)
    trusts = {name: trust_table(store, name) for name in names}
    costs = {name: efficiency_table(store, name) for name in names}
    for one in results:
        expected = module.verdict(trusts, costs, one.arm, config.goalpost, seed=SEED)
        assert one == expected
        assert set(baselines(one).values()) <= {RAW, CURATED, None}
        assert by_metric(one)[ACC].baseline == RAW
        assert by_metric(one)[ACC].comparison.n_pairs == 2 * PROBES


def test_decide_withholds_every_verdict_without_a_validated_judge(store: ResultStore) -> None:
    module = verdict_module()
    config = fill(store)
    store.set_judge_validations([validation(ALPHA), validation(BETA, "failed", reason="too lax")])

    results = module.decide(store, config)

    assert [one.outcome for one in results] == ["WITHHELD"] * 3
    assert [outcome for _, outcome, _ in store.verdicts()] == ["WITHHELD"] * 3
    for one in results:
        assert one.reasons[0] == f"judge not validated for {BETA}: too lax"
        assert by_metric(one)[ACC].comparison is not None


def test_decide_follows_the_goalpost_of_the_config(store: ResultStore) -> None:
    module = verdict_module()
    config = fill(store)
    store.set_judge_validations([validation(ALPHA), validation(BETA)])
    post = goalpost(trust=[FSR], secondary=["agent_tokens_out"], alpha=0.2)

    results = module.decide(store, config.model_copy(update={"goalpost": post}))

    # Every attempt has 10 tokens out, so nothing is cheaper.
    assert [one.outcome for one in results] == ["INCONCLUSIVE", "LOSS", "INCONCLUSIVE"]
    assert sorted(by_metric(results[0])) == ["agent_tokens_out", FSR]
    expected = paired_bootstrap(
        trust_table(store, "mem-w"),
        trust_table(store, RAW),
        FSR,
        lower_is_better=True,
        alpha=0.2,
        seed=SEED,
    )
    assert by_metric(results[0])[FSR].comparison == expected


def test_decide_counts_a_benchmark_on_which_every_exam_attempt_failed(store: ResultStore) -> None:
    module = verdict_module()
    config = run_config("mem-w", "mem-t")
    begin(store, config)
    for benchmark in (ALPHA, BETA):
        for i in range(PROBES):
            probe_id = f"{benchmark}-{i:03d}"
            add_probe(store, benchmark, probe_id)
            add_answer(store, benchmark, probe_id, RAW, label="correct" if i < 15 else "incorrect")
            for arm in ("mem-w", "mem-t"):
                if benchmark == ALPHA:
                    add_answer(store, benchmark, probe_id, arm, turns=2, tokens=100)
            if benchmark == BETA:
                # mem-w fails every exam question; mem-t was only asked while time passed.
                for arm, offset, error in (("mem-w", -1, "boom"), ("mem-t", 0, "boom")):
                    attempt = Attempt(
                        probe_id=probe_id,
                        instance_id=f"{probe_id}-i",
                        benchmark=benchmark,
                        arm=arm,
                        repeat=0,
                        tta_offset=offset,
                        seed=1,
                        error=error,
                    )
                    store.add_attempt(attempt)
                add_answer(store, benchmark, probe_id, "mem-t", tta_offset=60)
    store.set_judge_validations([validation(ALPHA), validation(BETA)])

    failed, timed = module.decide(store, config)

    line = f"{PROBES} probes of {RAW} have no answer from "
    assert line + "mem-w" in failed.reasons
    assert not any("have no answer" in reason for reason in timed.reasons)
    # Only the line is added: both arms did the same on alpha and are compared on it alone.
    assert failed.results == timed.results
    assert failed.outcome == timed.outcome
    assert by_metric(failed)[ACC].comparison.benchmarks == [ALPHA]
    assert json.loads(store.verdicts()[0][2])["reasons"] == failed.reasons


def test_decide_without_an_external_arm_gives_nothing(store: ResultStore) -> None:
    config = run_config()
    begin(store, config)

    assert verdict_module().decide(store, config) == []
    assert store.verdicts() == []


def test_the_stored_detail_is_the_same_whatever_order_the_rows_came_in(tmp_path: Path) -> None:
    module = verdict_module()
    details = []
    for name, reverse in (("one", False), ("two", True)):
        with ResultStore(tmp_path / name) as made:
            config = fill(made, reverse=reverse)
            module.decide(made, config)
            first = made.verdicts()
            module.decide(made, config)
            assert made.verdicts() == first
            details.append(first)

    assert details[0] == details[1]


def test_decide_counts_the_days_of_an_environment_without_a_judge(store: ResultStore) -> None:
    module = verdict_module()
    config = run_config("mem-w", benchmarks={"pmbench": {}})
    begin(store, config)
    days = {RAW: (2, 3, 3, 6), "mem-w": (5, 0, 0, 2)}  # tp, fp, fn, turns
    for i in range(PROBES):
        probe_id = f"day-{i:03d}"
        add_probe(store, "pmbench", probe_id)
        for arm, (tp, fp, fn, turns) in days.items():
            attempt = Attempt(
                probe_id=probe_id,
                instance_id=f"{probe_id}-i",
                benchmark="pmbench",
                arm=arm,
                repeat=0,
                seed=1,
                turns=turns,
                tokens_in=turns * 100,
            )
            scores = {"tp": float(tp), "fp": float(fp), "fn": float(fn)}
            store.add_units([UnitRecord(attempt, scores, [], [], [])])

    assert module.judge_problems(store) == []
    (result,) = module.decide(store, config)

    assert result.outcome == "WIN"
    found = by_metric(result)
    # F1 of a day: 2*2 / (2*2+3+3) = 0.4, and 1. False choices: 3 of 5, and none.
    assert found[ACC].comparison.b == pytest.approx(0.4)
    assert found[ACC].comparison.a == pytest.approx(1.0)
    assert found[FSR].comparison.b == pytest.approx(0.6)
    assert found[CONFLICT].comparison is None


# The judge


def judged_store(store: ResultStore, *rows: tuple[str, dict[str, Any]]) -> None:
    """One probe of a benchmark with one answer for each row."""
    for index, (benchmark, changes) in enumerate(rows):
        probe_id = f"{benchmark}-{index}"
        add_probe(store, benchmark, probe_id)
        add_answer(store, benchmark, probe_id, changes.pop("arm", RAW), **changes)


def test_a_judge_without_a_validation_is_a_problem(store: ResultStore) -> None:
    module = verdict_module()
    assert module.judge_problems(store) == []
    judged_store(
        store,
        ("zeta", {}),
        ("alpha", {}),
        ("mu", {"arm": "mem-w"}),
        ("mu", {"arm": CURATED}),
        ("beta", {}),
    )
    store.set_judge_validations([validation("beta"), validation("unused", "failed", reason="x")])

    # "unused" has no answers, but its failed validation counts all the same.
    assert module.judge_problems(store) == [
        "judge not validated for alpha: no validation",
        "judge not validated for mu: no validation",
        "judge not validated for unused: x",
        "judge not validated for zeta: no validation",
    ]


# Answers of a benchmark of which none was judged by a model: (arm, changes) of each.
NOT_JUDGED_BY_A_MODEL: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "no-answers": [],
    "failed-gradings": [(RAW, {"judge_error": "not json"}), ("mem-w", {"judge_error": "timeout"})],
    "rule-graded": [(RAW, {"method": "rule"}), ("mem-w", {"method": "rule"})],
    "later-offsets": [(RAW, {"tta_offset": 0}), ("mem-w", {"tta_offset": 60})],
}


@pytest.mark.parametrize("answers", NOT_JUDGED_BY_A_MODEL.values(), ids=NOT_JUDGED_BY_A_MODEL)
@pytest.mark.parametrize(
    ("reason", "shown"),
    [("false rejects 7.0% > 5.0%", "false rejects 7.0% > 5.0%"), ("", "no validation")],
    ids=["reason", "empty-reason"],
)
def test_a_failed_validation_withholds_without_an_answer_that_a_model_judged(
    store: ResultStore, answers: list[tuple[str, dict[str, Any]]], reason: str, shown: str
) -> None:
    module = verdict_module()
    config = run_config("mem-w")
    begin(store, config)
    judged_store(store, *[(BETA, {"arm": arm, **changes}) for arm, changes in answers])
    store.set_judge_validations([validation(ALPHA), validation(BETA, "failed", reason=reason)])
    sentence = f"judge not validated for {BETA}: {shown}"

    assert module.judge_problems(store) == [sentence]
    (result,) = module.decide(store, config)

    assert result.outcome == "WITHHELD"
    assert result.reasons[0] == sentence
    assert [outcome for _, outcome, _ in store.verdicts()] == ["WITHHELD"]


def test_each_benchmark_with_a_problem_has_one_sentence_in_order(store: ResultStore) -> None:
    module = verdict_module()
    judged_store(
        store,
        # alpha: judged by a model twice, and failed.
        ("alpha", {}),
        ("alpha", {"arm": "mem-w"}),
        # beta: judged by a model, never validated.
        ("beta", {}),
        # delta and mu: graded by rules or not at all.
        ("delta", {"method": "rule"}),
        ("delta", {"judge_error": "not json"}),
        ("mu", {"method": "rule"}),
    )
    store.set_judge_validations(
        [
            validation("zeta", "failed", reason="z"),
            validation("delta", "not_run", reason="no generator model"),
            validation("mu", "failed", reason="m"),
            validation("gamma"),  # passed, without answers
            validation("eta", "not_run", reason="no gold answers"),  # without answers
            validation("alpha", "failed", reason="a"),
        ]
    )

    assert module.judge_problems(store) == [
        "judge not validated for alpha: a",
        "judge not validated for beta: no validation",
        "judge not validated for mu: m",
        "judge not validated for zeta: z",
    ]


def test_a_failed_row_of_another_model_than_judged_gives_one_sentence(store: ResultStore) -> None:
    module = verdict_module()
    judged_store(store, (ALPHA, {"judge_model": "new-judge"}))
    # A benchmark has one row. It is of the old model, so both rules hold for alpha.
    store.set_judge_validations([validation(ALPHA, "failed", reason="too lax")])

    assert module.judge_problems(store) == [f"judge not validated for {ALPHA}: too lax"]


def test_the_sentences_come_in_the_order_of_their_benchmarks(store: ResultStore) -> None:
    module = verdict_module()
    # "-" and "." sort before the ":" after a name, so whole sentences would sort differently.
    store.set_judge_validations(
        [
            validation("a-b", "failed", reason="second"),
            validation("a.1", "failed", reason="third"),
            validation("a", "failed", reason="first"),
        ]
    )

    assert module.judge_problems(store) == [
        "judge not validated for a: first",
        "judge not validated for a-b: second",
        "judge not validated for a.1: third",
    ]


@pytest.mark.parametrize(
    ("status", "reason", "shown"),
    [
        ("failed", "false accepts 14.0% > 10.0%", "false accepts 14.0% > 10.0%"),
        ("not_run", "no generator model", "no generator model"),
        ("not_run", "", "no validation"),
    ],
)
def test_a_validation_that_did_not_pass_gives_its_reason(
    store: ResultStore, status: str, reason: str, shown: str
) -> None:
    module = verdict_module()
    judged_store(store, (ALPHA, {}))
    store.set_judge_validations([validation(ALPHA, status, reason=reason)])

    assert module.judge_problems(store) == [f"judge not validated for {ALPHA}: {shown}"]


def test_a_pass_counts_only_for_the_model_that_judged(store: ResultStore) -> None:
    module = verdict_module()
    judged_store(store, (ALPHA, {}), (ALPHA, {"judge_model": "new-judge"}), (BETA, {}))
    store.set_judge_validations([validation(ALPHA), validation(BETA, judge_model="new-judge")])

    assert module.judge_problems(store) == [
        f"judge not validated for {name}: no validation" for name in (ALPHA, BETA)
    ]

    store.set_judge_validations([validation(ALPHA, judge_model="new-judge"), validation(BETA)])
    # alpha has answers of both models, and only one of them passed now.
    assert module.judge_problems(store) == [f"judge not validated for {ALPHA}: no validation"]


@pytest.mark.parametrize(
    "changes",
    [{"method": "rule"}, {"judge_error": "not json"}, {"tta_offset": 0}, {"tta_offset": 60}],
    ids=["rule", "failed-judgment", "tta-0", "tta-60"],
)
def test_only_exam_answers_that_a_model_judged_need_a_validation(
    store: ResultStore, changes: dict[str, Any]
) -> None:
    module = verdict_module()
    judged_store(store, (ALPHA, dict(changes)), (BETA, {}))

    assert module.judge_problems(store) == [f"judge not validated for {BETA}: no validation"]
