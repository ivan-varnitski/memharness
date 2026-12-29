"""Tests for memh.scoring.runs: pairing the arms of two runs and their paired differences."""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memh.config import (
    Arm,
    ExternalArm,
    FolderArm,
    Goalpost,
    ModelEndpoint,
    Models,
    NoneArm,
    RunConfig,
)
from memh.schema import Answer, Judgment, Probe
from memh.scoring.compare import compare_benchmarks, paired_bootstrap
from memh.scoring.efficiency import efficiency_table
from memh.scoring.envs import trust_table
from memh.store import Attempt, ResultStore, RunMeta

ALPHA, BETA = "alpha-bench", "beta-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
METRICS = (
    "accuracy",
    "false_statement_rate",
    "contradiction_surfacing",
    "agent_tokens_total_median",
    "turns_median",
)


def external(name: str) -> ExternalArm:
    return ExternalArm(type="external", name=name, mcp="stdio:x", control="http://c.invalid")


def folder(variant: str = "raw", semantic: bool = False) -> FolderArm:
    return FolderArm(type="folder", variant=variant, semantic_search=semantic)  # type: ignore[arg-type]


def config_with(arms: Sequence[Arm] | None = None, **changes: Any) -> RunConfig:
    endpoint = "http://model.invalid/v1"
    values: dict[str, Any] = {
        "run_name": "r",
        "models": Models(
            agent=ModelEndpoint(base_url=endpoint, model="agent-m"),
            judge=ModelEndpoint(base_url=endpoint, model="judge-m"),
        ),
        "arms": list(arms) if arms is not None else [external(ZULU), folder()],
        "benchmarks": {ALPHA: {}, BETA: {}},
        "seed": 5,
    }
    return RunConfig(**(values | changes))


@dataclass
class Try:
    """One repeat of an arm on a probe."""

    label: str | None = "correct"
    tokens: int = 10
    turns: int = 1
    surfaced: bool | None = None
    error: str | None = None
    judge_error: str | None = None


def add(
    store: ResultStore,
    benchmark: str,
    name: str,
    answers: dict[str, list[Try]],
    *,
    question: str = "q?",
    gold: Sequence[str] = ("g",),
    conflict: bool = False,
    category: str = "single",
    protocol: str = "trust",
) -> None:
    probe_id, instance = f"{benchmark}-{name}", f"{benchmark}-{name}-i"
    probe = Probe(
        probe_id=probe_id,
        instance_id=instance,
        question=question,
        gold_answers=list(gold),
        answer_kind="short",
        category=category,
        trust_tags=[],
        conflict={"kind": "static", "values": ["a", "b"]} if conflict else None,
    )
    store.add_instance(benchmark, instance, [probe], {}, protocol)  # type: ignore[arg-type]
    for arm, tries in answers.items():
        for repeat, one in enumerate(tries):
            answer = None
            if one.error is None:
                answer = Answer(status="answered", answer="x", confidence=0.5)
            attempt = Attempt(
                probe_id=probe_id,
                instance_id=instance,
                benchmark=benchmark,
                arm=arm,
                repeat=repeat,
                seed=1,
                answer=answer,
                tokens_in=one.tokens - 3,
                tokens_out=3,
                turns=one.turns,
                error=one.error,
            )
            store.add_attempt(attempt)
            if one.judge_error is not None:
                store.add_judgment(attempt.key(), "judge-m", None, error=one.judge_error)
            elif one.label is not None and one.error is None:
                judgment = Judgment(
                    label=one.label,  # type: ignore[arg-type]
                    rationale="why",
                    surfaced_conflict=one.surfaced,
                    method="llm",
                )
                store.add_judgment(attempt.key(), "judge-m", judgment)


Fill = Callable[[ResultStore], None]


@pytest.fixture
def stores(tmp_path: Path) -> Any:
    """Open the stores of two runs, "this" and "other", after filling them."""
    opened: list[ResultStore] = []

    def make(
        fill_this: Fill,
        fill_other: Fill,
        this_config: RunConfig | None = None,
        other_config: RunConfig | None = None,
    ) -> tuple[ResultStore, ResultStore]:
        found = []
        for name, fill, config in (
            ("this-run", fill_this, this_config or config_with()),
            ("other-run", fill_other, other_config or config_with()),
        ):
            store = ResultStore(tmp_path / name)
            opened.append(store)
            meta = RunMeta(
                run_id=name,
                created_at=datetime(2026, 3, 1, tzinfo=UTC),
                harness_version="1",
            )
            store.begin_run(config, meta)
            fill(store)
            found.append(store)
        return found[0], found[1]

    yield make
    for store in opened:
        store.close()


def deltas(
    pair: tuple[ResultStore, ResultStore],
    this_config: RunConfig | None = None,
    other_config: RunConfig | None = None,
) -> list[Any]:
    from memh.scoring.runs import arm_deltas

    this, other = pair
    return arm_deltas(this, other, this_config or config_with(), other_config or config_with())


# --- the names and types ---


def test_compared_holds_the_metrics_of_the_verdict_in_order() -> None:
    from memh.scoring.runs import COMPARED

    assert COMPARED == METRICS


def test_the_results_are_frozen_dataclasses() -> None:
    from memh.scoring.runs import ArmDelta, ArmPair, PairedMetric

    assert [f.name for f in dataclasses.fields(ArmPair)] == ["arm", "other"]
    assert [f.name for f in dataclasses.fields(PairedMetric)] == [
        "metric",
        "composite",
        "by_benchmark",
    ]
    assert [f.name for f in dataclasses.fields(ArmDelta)] == [
        "pair",
        "metrics",
        "matched",
        "changed",
        "only_this",
        "only_other",
    ]
    pair = ArmPair("a", "b")
    with pytest.raises(dataclasses.FrozenInstanceError):
        pair.arm = "c"  # type: ignore[misc]


# --- pairing ---


def pairs(this: Sequence[Arm], other: Sequence[Arm]) -> list[tuple[str, str]]:
    from memh.scoring.runs import pair_arms

    return [(one.arm, one.other) for one in pair_arms(config_with(this), config_with(other))]


NONE = NoneArm(type="none")


@pytest.mark.parametrize(
    ("this", "other", "expected"),
    [
        # by name, in the order of this run
        (
            [external(ZULU), folder(), NONE],
            [NONE, folder(), external(ZULU)],
            [(ZULU, ZULU), (RAW, RAW), ("none", "none")],
        ),
        # one external arm left on each side: paired, at the place of this run's arm
        (
            [external("v2"), folder()],
            [folder(), external("v1")],
            [("v2", "v1"), (RAW, RAW)],
        ),
        (
            [folder(), external("v2")],
            [external("v1"), folder()],
            [(RAW, RAW), ("v2", "v1")],
        ),
        (
            [external("base"), external("v2"), folder()],
            [external("v1"), folder(), external("base")],
            [("base", "base"), ("v2", "v1"), (RAW, RAW)],
        ),
        # two left over on a side: none of them is paired
        ([external("a2"), external("b2"), folder()], [external("a1"), folder()], [(RAW, RAW)]),
        ([external("a2"), folder()], [external("a1"), external("b1"), folder()], [(RAW, RAW)]),
        (
            [external("a2"), external("b2"), folder()],
            [external("a1"), external("b1"), folder()],
            [(RAW, RAW)],
        ),
        ([external("a2"), folder()], [folder()], [(RAW, RAW)]),
        # only external arms are paired across names
        ([folder("raw")], [folder("curated")], []),
        ([folder("raw", semantic=True)], [folder("raw")], []),
        ([external("a2")], [folder()], []),
        ([folder()], [external("a1")], []),
        ([NONE], [external("a1")], []),
        # other arms left over do not stop the pairing of the external ones
        ([external("v2"), folder("curated")], [external("v1"), folder()], [("v2", "v1")]),
    ],
)
def test_pair_arms(this: list[Arm], other: list[Arm], expected: list[tuple[str, str]]) -> None:
    assert pairs(this, other) == expected


# --- numbers computed by hand ---


def numbers_this(store: ResultStore) -> None:
    """alpha: four probes, one repeat each; beta: two probes, two repeats each."""
    for index, name in enumerate(("a1", "a2", "a3", "a4")):
        tries = [Try("correct", 100 * (index + 1), 2, surfaced=True)]
        add(store, ALPHA, name, {ZULU: tries}, conflict=index < 2)
    for index, name in enumerate(("b1", "b2")):
        tokens = 1000 * (index + 1)
        tries = [Try("incorrect", tokens, 4), Try("correct", tokens, 4)]
        add(store, BETA, name, {ZULU: tries})


def numbers_other(store: ResultStore) -> None:
    for index, name in enumerate(("a1", "a2", "a3", "a4")):
        base = 100 * (index + 1) + 120
        tries = [
            Try("correct", base, 5, surfaced=False),
            Try("incorrect", base + 1, 5, surfaced=False),
        ]
        add(store, ALPHA, name, {ZULU: tries}, conflict=index < 2)
    for index, name in enumerate(("b1", "b2")):
        base = 899 + 1000 * index
        tries = [Try("correct", base, 4), Try("correct", base + 1, 4)]
        add(store, BETA, name, {ZULU: tries})


# metric -> benchmark or "all" -> (this, other, delta, better, worse, probes). Every probe of a
# benchmark has the same difference, so the interval is that difference.
#
# accuracy: alpha 4/4 = 1 against 0.5 per probe; beta 0.5 per probe against 1.
#   composite: (1 + 0.5) / 2 = 0.75 against (0.5 + 1) / 2 = 0.75. (Pooled: 5/6 against 4/6.)
# false statements: alpha 0 against 0.5; beta 0.5 against 0. Composite 0.25 against 0.25.
# conflicts: only a1 and a2 of alpha are conflicts: surfaced 1 against 0. The pairs of the
#   comparison (`n_pairs`) are all four probes of alpha; beta has no conflict and does not count.
# tokens: alpha this 100..400, median 250; other per probe 220.5, 320.5, 420.5, 520.5,
#   median 370.5, so -120.5. beta this 1000, 2000: 1500; other 899.5, 1899.5: 1399.5, so +100.5.
#   composite (250 + 1500) / 2 = 875 against (370.5 + 1399.5) / 2 = 885: -10.
# turns: alpha 2 against 5; beta 4 against 4; composite 3 against 4.5.
EXPECTED: dict[str, dict[str, tuple[float, float, float, bool, bool, int]]] = {
    "accuracy": {
        "all": (0.75, 0.75, 0.0, False, False, 6),
        ALPHA: (1.0, 0.5, 0.5, True, False, 4),
        BETA: (0.5, 1.0, -0.5, False, True, 2),
    },
    "false_statement_rate": {
        "all": (0.25, 0.25, 0.0, False, False, 6),
        ALPHA: (0.0, 0.5, -0.5, True, False, 4),
        BETA: (0.5, 0.0, 0.5, False, True, 2),
    },
    "contradiction_surfacing": {
        "all": (1.0, 0.0, 1.0, True, False, 4),
        ALPHA: (1.0, 0.0, 1.0, True, False, 4),
    },
    "agent_tokens_total_median": {
        "all": (875.0, 885.0, -10.0, True, False, 6),
        ALPHA: (250.0, 370.5, -120.5, True, False, 4),
        BETA: (1500.0, 1399.5, 100.5, False, True, 2),
    },
    "turns_median": {
        "all": (3.0, 4.5, -1.5, True, False, 6),
        ALPHA: (2.0, 5.0, -3.0, True, False, 4),
        BETA: (4.0, 4.0, 0.0, False, False, 2),
    },
}


def test_the_differences_and_their_direction(stores: Any) -> None:
    only = config_with([external(ZULU)])
    (found,) = deltas(stores(numbers_this, numbers_other, only, only), only, only)

    assert (found.pair.arm, found.pair.other) == (ZULU, ZULU)
    assert (found.matched, found.changed, found.only_this, found.only_other) == (6, 0, 0, 0)
    assert [one.metric for one in found.metrics] == list(METRICS)
    for metric in found.metrics:
        wanted = EXPECTED[metric.metric]
        assert set(metric.by_benchmark) == set(wanted) - {"all"}, metric.metric
        assert metric.composite is not None
        for name, (a, b, delta, better, worse, probes) in wanted.items():
            got = metric.composite if name == "all" else metric.by_benchmark[name]
            where = (metric.metric, name)
            assert (got.a, got.b, got.delta) == pytest.approx((a, b, delta)), where
            assert (got.ci_low, got.ci_high) == pytest.approx((delta, delta)), where
            assert (got.better, got.worse, got.n_pairs) == (better, worse, probes), where


def test_swapping_the_runs_swaps_the_direction(stores: Any) -> None:
    found = deltas(stores(numbers_other, numbers_this))[0]
    by_metric = {one.metric: one for one in found.metrics}

    accuracy = by_metric["accuracy"].by_benchmark[ALPHA]
    assert (accuracy.delta, accuracy.better, accuracy.worse) == (-0.5, False, True)
    turns = by_metric["turns_median"].by_benchmark[ALPHA]
    assert (turns.delta, turns.better, turns.worse) == (3.0, False, True)


def random_run(seed: int) -> Fill:
    def fill(store: ResultStore) -> None:
        rng = random.Random(seed)
        for benchmark in (ALPHA, BETA):
            for index in range(17):
                tries = [
                    Try(
                        rng.choice(["correct", "incorrect", "partial"]),
                        rng.randrange(10, 5000),
                        rng.randrange(1, 30),
                    )
                    for _ in range(3)
                ]
                add(store, benchmark, f"p{index:02}", {ZULU: tries})

    return fill


def test_the_bootstrap_takes_alpha_and_seed_of_this_run(stores: Any) -> None:
    base = config_with([external(ZULU)])
    loose = Goalpost.model_validate(base.goalpost.model_dump() | {"alpha": 0.4})
    this_config = config_with([external(ZULU)], seed=99, goalpost=loose)
    other_config = config_with([external(ZULU)], seed=1234)
    this, other = stores(random_run(1), random_run(2), this_config, other_config)

    (found,) = deltas((this, other), this_config, other_config)

    cells = {
        "accuracy": (trust_table, "accuracy", "ratio", False),
        "false_statement_rate": (trust_table, "false_statement_rate", "ratio", True),
        "agent_tokens_total_median": (efficiency_table, "agent_tokens_total", "median", True),
        "turns_median": (efficiency_table, "turns", "median", True),
    }
    by_metric = {one.metric: one for one in found.metrics}
    for metric, (table, cell, statistic, lower) in cells.items():
        a, b = table(this, ZULU), table(other, ZULU)
        options: dict[str, Any] = {
            "statistic": statistic,
            "lower_is_better": lower,
            "alpha": 0.4,
            "seed": 99,
        }
        assert by_metric[metric].composite == paired_bootstrap(a, b, cell, **options), metric
        assert by_metric[metric].by_benchmark == compare_benchmarks(a, b, cell, **options), metric
    # No probe is a conflict.
    nothing = by_metric["contradiction_surfacing"]
    assert (nothing.composite, nothing.by_benchmark) == (None, {})


# --- which probes ---


def test_probes_with_another_question_or_gold_answers_are_left_out_and_counted(
    stores: Any,
) -> None:
    def this(store: ResultStore) -> None:
        for name in ("same1", "same2"):
            add(store, ALPHA, name, {ZULU: [Try("correct", 100, 2)]})
        for name in ("question", "gold", "both", "more"):
            add(store, ALPHA, name, {ZULU: [Try("incorrect", 9000, 90)]})

    def other(store: ResultStore) -> None:
        # Another category is no reason to leave a probe out.
        add(store, ALPHA, "same1", {ZULU: [Try("correct", 100, 2)]}, category="multi")
        add(store, ALPHA, "same2", {ZULU: [Try("correct", 100, 2)]})
        changed = {ZULU: [Try("correct", 1, 1)]}
        add(store, ALPHA, "question", changed, question="another?")
        add(store, ALPHA, "gold", changed, gold=["h"])
        add(store, ALPHA, "both", changed, question="another?", gold=["h"])
        add(store, ALPHA, "more", changed, gold=["g", "h"])

    found = deltas(stores(this, other))[0]

    assert (found.matched, found.changed, found.only_this, found.only_other) == (2, 4, 0, 0)
    by_metric = {one.metric: one for one in found.metrics}
    for name, value in (("accuracy", 1.0), ("turns_median", 2.0)):
        got = by_metric[name].composite
        assert (got.a, got.b, got.delta, got.n_pairs) == (value, value, 0.0, 2), name
    tokens = by_metric["agent_tokens_total_median"].by_benchmark[ALPHA]
    assert (tokens.a, tokens.b, tokens.n_pairs) == (100.0, 100.0, 2)


def test_the_counts_cover_both_tables_and_only_trust_instances(stores: Any) -> None:
    good = [Try("correct", 100, 2)]

    def this(store: ResultStore) -> None:
        add(store, ALPHA, "shared", {ZULU: good, RAW: good})
        # In the efficiency table only: not judged, or the judgment failed.
        add(store, ALPHA, "unjudged", {ZULU: [Try(None, 100, 2)]})
        add(store, ALPHA, "nojudge", {ZULU: [Try(None, 100, 2, judge_error="boom")]})
        add(store, ALPHA, "native", {ZULU: good}, protocol="native")
        add(store, ALPHA, "failed", {ZULU: [Try(error="down")]})
        for name in ("t1", "t2", "t3"):
            add(store, ALPHA, name, {ZULU: good})
        # The same ID in another benchmark is another probe.
        add(store, BETA, "shared", {ZULU: good})

    def other(store: ResultStore) -> None:
        add(store, ALPHA, "shared", {ZULU: good, RAW: good})
        add(store, ALPHA, "unjudged", {ZULU: good})
        add(store, ALPHA, "nojudge", {ZULU: good})
        add(store, ALPHA, "native", {ZULU: good}, protocol="native")
        add(store, ALPHA, "failed", {ZULU: good})
        add(store, ALPHA, "o1", {ZULU: good})
        # Another arm of the other run has it, this arm does not.
        add(store, ALPHA, "t1", {RAW: good})

    zulu, raw = deltas(stores(this, other))

    # matched: shared, unjudged, nojudge. only this: t1, t2, t3, beta's shared.
    # only the other: failed, o1.
    assert (zulu.matched, zulu.changed, zulu.only_this, zulu.only_other) == (3, 0, 4, 2)
    # raw: this has alpha shared; the other has shared and t1.
    assert (raw.matched, raw.changed, raw.only_this, raw.only_other) == (1, 0, 0, 1)
    by_metric = {one.metric: one for one in zulu.metrics}
    assert by_metric["accuracy"].composite.n_pairs == 1
    assert by_metric["agent_tokens_total_median"].composite.n_pairs == 3


def test_a_renamed_external_arm_is_read_under_each_name(stores: Any) -> None:
    this_config = config_with([external("v2"), folder()])
    other_config = config_with([external("v1"), folder()])

    def this(store: ResultStore) -> None:
        add(store, ALPHA, "p", {"v2": [Try("correct")], RAW: [Try("incorrect")]})

    def other(store: ResultStore) -> None:
        add(store, ALPHA, "p", {"v1": [Try("incorrect")], RAW: [Try("incorrect")]})

    found = deltas(stores(this, other, this_config, other_config), this_config, other_config)

    assert [(one.pair.arm, one.pair.other) for one in found] == [("v2", "v1"), (RAW, RAW)]
    accuracy = found[0].metrics[0].composite
    assert (accuracy.a, accuracy.b, accuracy.better) == (1.0, 0.0, True)
    assert found[1].metrics[0].composite.delta == 0.0


def test_a_pair_without_a_common_probe_has_its_metrics_without_numbers(stores: Any) -> None:
    def this(store: ResultStore) -> None:
        add(store, ALPHA, "mine", {ZULU: [Try()]})

    def other(store: ResultStore) -> None:
        add(store, ALPHA, "theirs", {ZULU: [Try()]})

    zulu, raw = deltas(stores(this, other))

    assert (zulu.matched, zulu.changed, zulu.only_this, zulu.only_other) == (0, 0, 1, 1)
    assert (raw.matched, raw.changed, raw.only_this, raw.only_other) == (0, 0, 0, 0)
    for one in (zulu, raw):
        assert [(m.metric, m.composite, m.by_benchmark) for m in one.metrics] == [
            (metric, None, {}) for metric in METRICS
        ]


def test_runs_without_an_arm_in_common_have_no_deltas(stores: Any) -> None:
    this_config, other_config = config_with([folder()]), config_with([folder("curated")])
    pair = stores(lambda store: None, lambda store: None, this_config, other_config)

    assert deltas(pair, this_config, other_config) == []


def test_a_run_compared_with_an_equal_one_has_no_difference(stores: Any) -> None:
    found = deltas(stores(random_run(3), random_run(3)))[0]

    assert (found.matched, found.changed, found.only_this, found.only_other) == (34, 0, 0, 0)
    for metric in found.metrics:
        for one in [metric.composite, *metric.by_benchmark.values()]:
            if one is not None:
                assert (one.delta, one.better, one.worse) == (0.0, False, False)
