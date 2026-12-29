"""Tests for memh.scoring.efficiency: tokens, turns and times per probe."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.schema import Answer, Judgment, Probe
from memh.scoring.compare import compare_benchmarks, paired_bootstrap
from memh.scoring.efficiency import EFFICIENCY_METRICS, MEDIAN_METRICS, efficiency_table, median
from memh.scoring.table import Cell, ProbeRow
from memh.store import Attempt, ResultStore, RunMeta

ALPHA, BETA = "eff-alpha", "eff-beta"
ARM, OTHER = "folder-raw", "other-mem"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    config = RunConfig(
        run_name="efficiency",
        models=Models(agent=endpoint("agent"), judge=endpoint("judge")),
        arms=[
            FolderArm(type="folder", variant="raw"),
            ExternalArm(type="external", name=OTHER, mcp="stdio:x", control="http://x.invalid"),
        ],
        benchmarks={ALPHA: {}, BETA: {}},
    )
    created = datetime(2026, 3, 1, 12, tzinfo=UTC)
    with ResultStore(tmp_path / "run") as made:
        made.begin_run(config, RunMeta(run_id="r", created_at=created, harness_version="1"))
        yield made


def add_probes(store: ResultStore, *names: str, benchmark: str = ALPHA, **changes: Any) -> None:
    """Store probes, all of them in one instance of the benchmark."""
    instance = f"{benchmark}-i1"
    values: dict[str, Any] = {
        "instance_id": instance,
        "question": "q?",
        "gold_answers": ["g"],
        "answer_kind": "short",
        "category": "single",
        "trust_tags": [],
    }
    probes = [Probe(probe_id=name, **(values | changes)) for name in names]
    store.add_instance(benchmark, instance, probes, {})


def add(
    store: ResultStore,
    probe: str,
    *,
    benchmark: str = ALPHA,
    arm: str = ARM,
    repeat: int = 0,
    tta_offset: int = -1,
    label: str | None = "correct",
    judge_error: str | None = None,
    error: str | None = None,
    answered: bool = True,
    instance: str | None = None,
    **numbers: Any,
) -> None:
    """Store one attempt; a label of None leaves it unjudged."""
    answer = None
    if answered and error is None:
        answer = Answer(status="answered", answer="a", confidence=0.5)
    attempt = Attempt(
        probe_id=probe,
        instance_id=instance or f"{benchmark}-i1",
        benchmark=benchmark,
        arm=arm,
        repeat=repeat,
        tta_offset=tta_offset,
        seed=1,
        answer=answer,
        error=error,
        **numbers,
    )
    store.add_attempt(attempt)
    if judge_error is not None:
        store.add_judgment(attempt.key(), "judge", None, error=judge_error)
    elif label is not None and answer is not None:
        judgment = Judgment(label=label, rationale="r", method="llm")  # type: ignore[arg-type]
        store.add_judgment(attempt.key(), "judge", judgment)


def cells(
    total: float,
    tokens_in: float,
    tokens_out: float,
    injected: float,
    turns: float,
    tool_ms: float,
    wall_ms: float,
) -> dict[str, Cell]:
    return {
        "agent_tokens_total": Cell(total, 1.0),
        "agent_tokens_in": Cell(tokens_in, 1.0),
        "agent_tokens_out": Cell(tokens_out, 1.0),
        "memory_injected_tokens": Cell(injected, 1.0),
        "turns": Cell(turns, 1.0),
        "memory_tool_ms": Cell(tool_ms, 1.0),
        "wall_ms": Cell(wall_ms, 1.0),
    }


def numbers(
    tokens_in: int, tokens_out: int, injected: int, turns: int, tool_ms: float, wall_ms: float
) -> dict[str, Any]:
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "memory_injected_tokens": injected,
        "turns": turns,
        "memory_tool_ms": tool_ms,
        "wall_ms": wall_ms,
    }


def row(probe: str, num: float, den: float = 1.0, benchmark: str = ALPHA) -> ProbeRow:
    return ProbeRow(
        benchmark=benchmark,
        probe_id=probe,
        instance_id="i",
        category="c",
        trust_tags=(),
        cells={"m": Cell(num, den)},
    )


def test_the_metric_names() -> None:
    assert EFFICIENCY_METRICS == (
        "agent_tokens_total",
        "agent_tokens_in",
        "agent_tokens_out",
        "memory_injected_tokens",
        "turns",
        "memory_tool_ms",
        "wall_ms",
    )
    assert MEDIAN_METRICS == {
        "agent_tokens_total_median": "agent_tokens_total",
        "turns_median": "turns",
    }


def test_every_cell_is_the_mean_over_the_repeats(store: ResultStore) -> None:
    add_probes(store, "p1", "p2")
    add(store, "p1", **numbers(100, 10, 7, 2, 1.5, 100.0))
    add(store, "p1", repeat=1, **numbers(200, 20, 8, 3, 2.5, 200.0))
    add(store, "p1", repeat=2, **numbers(600, 60, 30, 10, 8.0, 900.0))
    add(store, "p2", **numbers(41, 3, 0, 1, 0.0, 12.5))

    first, second = efficiency_table(store, ARM)

    # (110 + 220 + 660) / 3 = 330; in 900 / 3; out 90 / 3; injected 45 / 3; turns 15 / 3;
    # tool 12 / 3; wall 1200 / 3. The median of the repeats would differ in every one.
    assert first.cells == cells(330.0, 300.0, 30.0, 15.0, 5.0, 4.0, 400.0)
    assert second.cells == cells(44.0, 41.0, 3.0, 0.0, 1.0, 0.0, 12.5)
    assert all(isinstance(cell, Cell) for cell in first.cells.values())


def test_a_row_describes_its_probe_and_rows_are_sorted(store: ResultStore) -> None:
    add_probes(store, "a2", "a1", benchmark=BETA)
    add_probes(store, "z2", category="temporal", trust_tags=["temporal", "update"])
    store.add_instance(
        "eff-gamma",
        "eff-gamma-i1",
        [
            Probe(
                probe_id="day-3",
                instance_id="eff-gamma-i1",
                question="q?",
                gold_answers=[],
                answer_kind="set",
                category="pm",
                trust_tags=["commitment"],
            )
        ],
        {},
    )
    add(store, "day-3", benchmark="eff-gamma")
    for name in ("a2", "a1"):
        add(store, name, benchmark=BETA)
    add(store, "z2")

    rows = efficiency_table(store, ARM)

    assert [(r.benchmark, r.probe_id, r.instance_id, r.category, r.trust_tags) for r in rows] == [
        (ALPHA, "z2", f"{ALPHA}-i1", "temporal", ("temporal", "update")),
        (BETA, "a1", f"{BETA}-i1", "single", ()),
        (BETA, "a2", f"{BETA}-i1", "single", ()),
        ("eff-gamma", "day-3", "eff-gamma-i1", "pm", ("commitment",)),
    ]


def test_judgments_do_not_matter_and_exhausted_budgets_count(store: ResultStore) -> None:
    add_probes(store, "unjudged", "judge-failed", "wrong", "exhausted", "silent")
    add(store, "unjudged", label=None, tokens_in=1)
    add(store, "judge-failed", judge_error="JudgeError: bad", tokens_in=2)
    add(store, "wrong", label="incorrect", tokens_in=3)
    add(store, "exhausted", tokens_in=10, turns=4)
    add(store, "exhausted", repeat=1, budget_exhausted=True, tokens_in=990, turns=30)
    # No answer and no error.
    add(store, "silent", answered=False, budget_exhausted=True, tokens_in=7)

    found = {r.probe_id: r.cells for r in efficiency_table(store, ARM)}

    assert {name: c["agent_tokens_total"].num for name, c in found.items()} == {
        "exhausted": 500.0,  # (10 + 990) / 2
        "judge-failed": 2.0,
        "silent": 7.0,
        "unjudged": 1.0,
        "wrong": 3.0,
    }
    assert found["exhausted"]["turns"] == Cell(17.0, 1.0)  # (4 + 30) / 2


def test_errors_dry_runs_tta_attempts_and_other_arms_do_not_count(store: ResultStore) -> None:
    add_probes(store, "ok", "errored", "planned", "only-tta", "other-arm")
    add(store, "ok", tokens_in=10, tokens_out=2, turns=3)
    add(store, "ok", repeat=1, error="ModelError: down", tokens_in=5000, turns=50)
    add(store, "ok", repeat=2, error="planned")
    add(store, "ok", tta_offset=0, tokens_in=7000, turns=70)
    add(store, "ok", tta_offset=600, tokens_in=8000, turns=80)
    add(store, "ok", arm=OTHER, tokens_in=9000, turns=90)
    add(store, "errored", error="ModelError: down", tokens_in=4)
    add(store, "planned", error="planned")
    add(store, "only-tta", tta_offset=0, tokens_in=6)
    add(store, "other-arm", arm=OTHER, tokens_in=8)

    [found] = efficiency_table(store, ARM)

    assert found.probe_id == "ok"
    assert found.cells == cells(12.0, 10.0, 2.0, 0.0, 3.0, 0.0, 0.0)
    assert [r.probe_id for r in efficiency_table(store, OTHER)] == ["ok", "other-arm"]
    assert efficiency_table(store, OTHER)[0].cells["agent_tokens_total"] == Cell(9000.0, 1.0)
    assert efficiency_table(store, "no-such-arm") == []


def test_an_empty_store_gives_no_rows(store: ResultStore) -> None:
    assert efficiency_table(store, ARM) == []
    add_probes(store, "p1")
    assert efficiency_table(store, ARM) == []


def test_native_instances_are_left_out(store: ResultStore) -> None:
    add_probes(store, "t1")
    add_probes(store, "b1", benchmark=BETA)
    # One benchmark with both protocols, and one with native instances only.
    for benchmark, name in ((ALPHA, "n1"), ("eff-native-only", "n2")):
        probe = Probe(
            probe_id=name,
            instance_id=f"{benchmark}-native",
            question="q?",
            gold_answers=["g"],
            answer_kind="short",
            category="single",
            trust_tags=[],
        )
        store.add_instance(benchmark, probe.instance_id, [probe], {}, protocol="native")
    add(store, "t1", tokens_in=10, turns=2)
    add(store, "b1", benchmark=BETA, tokens_in=30, turns=4)
    add(store, "n1", instance=f"{ALPHA}-native", tokens_in=5000, turns=50)
    add(
        store,
        "n2",
        benchmark="eff-native-only",
        instance="eff-native-only-native",
        tokens_in=7000,
        turns=70,
    )
    # An arm that has native attempts only.
    add(store, "n1", instance=f"{ALPHA}-native", arm=OTHER, tokens_in=9000)

    rows = efficiency_table(store, ARM)

    assert [(r.benchmark, r.probe_id) for r in rows] == [(ALPHA, "t1"), (BETA, "b1")]
    assert median(rows, "agent_tokens_total") == 20.0  # 10 and 30
    assert median(rows, "turns") == 3.0  # 2 and 4
    assert efficiency_table(store, OTHER) == []


def test_the_median_is_over_probes_and_not_over_attempts(store: ResultStore) -> None:
    add_probes(store, "p1", "p2", "p3")
    for repeat in range(3):
        add(store, "p1", repeat=repeat, tokens_in=90, tokens_out=10, turns=1)
    add(store, "p1", repeat=3, error="ModelError: down")
    add(store, "p2", tokens_in=450, tokens_out=50, turns=4)
    add(store, "p2", repeat=1, error="ModelError: down")
    add(store, "p2", repeat=2, error="ModelError: down")
    add(store, "p3", tokens_in=800, tokens_out=100, turns=9)

    rows = efficiency_table(store, ARM)

    # Per probe 100, 500, 900; over the five attempts the median would be 100.
    assert median(rows, "agent_tokens_total") == 500.0
    assert median(rows, "turns") == 4.0  # per probe 1, 4, 9; over attempts 1
    assert median(rows, "agent_tokens_in") == 450.0
    assert median(rows, "agent_tokens_out") == 50.0


def test_median_of_num_over_den_leaves_out_rows_without_a_denominator() -> None:
    odd = [row("a", 10), row("b", 6, 2), row("skipped", 7, 0), row("c", 4, 4)]

    assert median(odd, "m") == 3.0  # 1, 3, 10
    assert median([*odd, row("d", 100)], "m") == 6.5  # 1, 3, 10, 100
    assert median(iter(odd), "m") == 3.0
    assert median([row("a", 0), row("b", 0), row("c", 5)], "m") == 0.0
    assert median([row("a", 9, 2)], "m") == 4.5


def test_median_pools_the_rows_of_all_benchmarks() -> None:
    rows = [row("a", 1), row("b", 2), row("c", 3), row("d", 10, benchmark=BETA)]

    assert median(rows, "m") == 2.5  # not the mean of 2 and 10


def test_median_without_a_counted_row_is_none() -> None:
    assert median([], "m") is None
    assert median([row("a", 0, 0), row("b", 3, 0)], "m") is None


def test_median_of_a_missing_metric_is_a_key_error() -> None:
    with pytest.raises(KeyError):
        median([row("a", 1)], "nope")
    other = ProbeRow(ALPHA, "b", "i", "c", (), {"other": Cell(1.0, 1.0)})
    with pytest.raises(KeyError):
        median([row("a", 1), other], "m")


def test_the_paired_bootstrap_sees_the_same_medians(store: ResultStore) -> None:
    add_probes(store, "a1", "a2", "a3")
    add_probes(store, "b1", "b2", "b3", "b4", benchmark=BETA)
    values: dict[str, dict[str, list[int]]] = {
        ARM: {
            "a1": [10, 30],  # mean 20
            "a2": [100],
            "a3": [1000],
            "b1": [4],
            "b2": [8],
            "b3": [20],
            "b4": [1000],
        },
        OTHER: {
            "a1": [50],
            "a2": [60],
            "a3": [70],
            "b1": [1],
            "b2": [2],
            "b3": [3],
            "b4": [4],
        },
    }
    for arm, probes in values.items():
        for probe, repeats in probes.items():
            benchmark = ALPHA if probe.startswith("a") else BETA
            for repeat, v in enumerate(repeats):
                add(
                    store,
                    probe,
                    benchmark=benchmark,
                    arm=arm,
                    repeat=repeat,
                    tokens_in=v,
                    tokens_out=v,
                    turns=v,
                )
    a, b = efficiency_table(store, ARM), efficiency_table(store, OTHER)
    # Medians of the benchmarks: ARM 100 and 14, OTHER 60 and 2.5. Total tokens are twice that.
    expected = {
        "agent_tokens_total_median": {ALPHA: (200.0, 120.0), BETA: (28.0, 5.0)},
        "turns_median": {ALPHA: (100.0, 60.0), BETA: (14.0, 2.5)},
    }

    for goal, metric in MEDIAN_METRICS.items():
        per_benchmark = compare_benchmarks(a, b, metric, statistic="median", seed=3, resamples=50)
        for benchmark, (ours, theirs) in expected[goal].items():
            assert median([r for r in a if r.benchmark == benchmark], metric) == ours
            assert median([r for r in b if r.benchmark == benchmark], metric) == theirs
            assert per_benchmark[benchmark].a == pytest.approx(ours)
            assert per_benchmark[benchmark].b == pytest.approx(theirs)
        both = paired_bootstrap(a, b, metric, statistic="median", seed=3, resamples=50)
        assert both is not None
        assert both.n_pairs == 7
        assert both.a == pytest.approx(sum(ours for ours, _ in expected[goal].values()) / 2)
        assert both.b == pytest.approx(sum(theirs for _, theirs in expected[goal].values()) / 2)
