"""Tests for the category panel of the report: accuracy by category within each benchmark.

Wilson bounds are the roots in π of (n + z²) π² - (2s + z²) π + s²/n = 0 for s successes in n
probes, with z² = 3.841458820694124 at 95 % and 1.642374415149818 at 80 %.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.config import ExternalArm, FolderArm
from memh.report.context import ReportContext
from memh.scoring.envs import trust_table
from memh.store import Attempt, ResultStore, UnitRecord

ALPHA, BETA, GAMMA, PM = "alpha-bench", "beta-bench", "gamma-bench", "pm-bench"
ZULU, RAW, CURATED = "zulu-mem", "folder-raw", "folder-curated"
DASH = "–"  # an en dash
NO = (DASH, False)


def grey(share: str, low: str, high: str, n: int) -> tuple[str, bool]:
    return (f"{share}% ({low} to {high}), n {n}", True)


def plain(*texts: str) -> list[tuple[str, bool]]:
    return [(text, False) for text in texts]


def line(category: str, *cells: tuple[str, bool]) -> list[tuple[str, bool]]:
    return [(category, False), *cells]


def context(config: Any) -> ReportContext:
    return ReportContext(
        run_id="zeta-20260301T120005",
        created_at=datetime(2026, 3, 1, 12, 0, 5),
        harness_version="9.8.7-test",
        git_commit=None,
        dataset_hashes={},
        config=config,
        notes={},
        run_dir=Path("unused-run"),
    )


def section(page: Any) -> Any:
    found = page.by_id("categories")
    assert found.tag == "section"
    return found


def render_panel(run_dir: Path, config: Any) -> Markup:
    from memh.report.panels import categories

    with ResultStore(run_dir) as store:
        rendered = categories.render(store, context(config))
    assert isinstance(rendered, Markup)
    return rendered


def arms_with_curated(*limited_to: str) -> list[Any]:
    return [
        ExternalArm(type="external", name=ZULU, mcp="stdio:x", control="http://control.invalid"),
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated", benchmarks=list(limited_to)),
    ]


def repeats(right: int, of: int) -> list[str]:
    return ["correct"] * right + ["incorrect"] * (of - right)


@pytest.fixture
def exact_run(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    add_case: Callable[..., None],
) -> Path:
    config = config_of(benchmarks=[BETA, ALPHA, GAMMA], arms=arms_with_curated(ALPHA, GAMMA))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        # single-hop: zulu has 1 + 2/3 + 0 + 1/3 + 1 + 1 + 1/2 = 4.5 of 7, folder-raw 3 of 7,
        # folder-curated 2 of the 2 it was asked.
        shares = [(1, 1), (2, 3), (0, 1), (1, 3), (1, 1), (3, 3), (1, 2)]
        for i, (right, of) in enumerate(shares):
            answers = {ZULU: repeats(right, of), RAW: repeats(int(i < 3), 1)}
            if i < 2:
                answers[CURATED] = ["correct"]
            add_case(store, ALPHA, f"s{i}", answers, category="single-hop")
        for i in range(3):
            answers = {ZULU: ["correct"], RAW: ["incorrect"]}
            add_case(store, ALPHA, f"m{i}", answers, category="multi-hop")
        for i in range(2):
            add_case(store, ALPHA, f"a{i}", {RAW: repeats(1 - i, 1)}, category="adversarial")
        add_case(store, BETA, "t1", {ZULU: ["correct"]}, category="temporal")
        add_case(store, BETA, "t2", {ZULU: ["incorrect"]}, category="temporal")
        add_case(store, BETA, "o1", {ZULU: ["abstained_ok"]}, category="open")
        # One category only: no table.
        add_case(store, GAMMA, "g1", {ZULU: ["correct"]}, category="only")
        add_case(store, GAMMA, "g2", {RAW: ["correct"]}, category="only")
    return run_dir


def test_one_table_per_benchmark_with_the_categories_and_arms(
    exact_run: Path,
    read_report: Callable[[Path], Any],
    tables_of: Callable[[Any], Any],
) -> None:
    tables = tables_of(section(read_report(exact_run)))

    assert list(tables) == [BETA, ALPHA]
    # folder-raw covers beta and has no data; folder-curated does not cover it.
    assert tables[BETA] == [
        plain("Category", ZULU, RAW),
        line("open", grey("100.0", "20.7", "100.0", 1), NO),
        line("temporal", grey("50.0", "9.5", "90.5", 2), NO),
    ]
    # 4.5 of 7 -> (30.3, 88.2); 3 of 7 -> (15.8, 75.0); 2 of 2 -> (34.2, 100);
    # 3 of 3 -> (43.9, 100); 0 of 3 -> (0, 56.1); 1 of 2 -> (9.5, 90.5).
    assert tables[ALPHA] == [
        plain("Category", ZULU, RAW, CURATED),
        line("adversarial", NO, grey("50.0", "9.5", "90.5", 2), NO),
        line(
            "multi-hop",
            grey("100.0", "43.9", "100.0", 3),
            grey("0.0", "0.0", "56.1", 3),
            NO,
        ),
        line(
            "single-hop",
            grey("64.3", "30.3", "88.2", 7),
            grey("42.9", "15.8", "75.0", 7),
            grey("100.0", "34.2", "100.0", 2),
        ),
    ]


def test_the_panel_renders_one_section_and_explains_the_numbers(
    exact_run: Path,
    config_of: Callable[..., Any],
    parse_html: Callable[[str], Any],
) -> None:
    config = config_of(benchmarks=[BETA, ALPHA, GAMMA], arms=arms_with_curated(ALPHA, GAMMA))

    root = parse_html(render_panel(exact_run, config))

    top = [child for child in root.children if not isinstance(child, str)]
    assert [(node.tag, node.attrs.get("id")) for node in top] == [("section", "categories")]
    text = top[0].outside_tables.lower()
    assert "interval" in text
    assert re.search(r"gr[ae]y", text) and "30" in text


def test_the_level_of_the_interval_is_one_minus_the_goalposts_alpha(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    goalpost = config_of().goalpost.model_copy(update={"alpha": 0.2})
    run_dir = new_run(config_of(benchmarks=[ALPHA], goalpost=goalpost))
    with ResultStore(run_dir) as store:
        for i in range(7):
            add_case(store, ALPHA, f"a{i}", {ZULU: repeats(int(i < 3), 1)}, category="first")
        add_case(store, ALPHA, "b", {RAW: ["correct"]}, category="second")

    tables = tables_of(section(read_report(run_dir)))

    # 3 of 7 at 80 % -> (22.6, 65.8). 1 of 1: low = 1 / (1 + 1.642374415149818) = 37.8 %.
    assert tables == {
        ALPHA: [
            plain("Category", ZULU, RAW),
            line("first", grey("42.9", "22.6", "65.8", 7), NO),
            line("second", NO, grey("100.0", "37.8", "100.0", 1)),
        ]
    }


def test_29_probes_are_grey_and_30_are_not(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    run_dir = new_run(config_of(benchmarks=[ALPHA]))
    with ResultStore(run_dir) as store:
        for i in range(30):
            answers = {ZULU: ["correct", "correct"], RAW: ["correct"] if i < 29 else []}
            add_case(store, ALPHA, f"a{i:02d}", answers, category="big")
        add_case(store, ALPHA, "b", {ZULU: ["correct"]}, category="tiny")

    tables = tables_of(section(read_report(run_dir)))

    # n / (n + z²): 30 / 33.8415 = 88.6 %, 29 / 32.8415 = 88.3 %.
    assert tables.get(ALPHA, [])[1:2] == [
        line(
            "big",
            ("100.0% (88.6 to 100.0), n 30", False),
            ("100.0% (88.3 to 100.0), n 29", True),
        )
    ]


def day(name: str, arm: str, tp: int, fp: int, fn: int) -> UnitRecord:
    attempt = Attempt(
        probe_id=f"{PM}-{name}",
        instance_id=f"{PM}-{name}-i",
        benchmark=PM,
        arm=arm,
        repeat=0,
        seed=1,
    )
    scores = {"tp": float(tp), "fp": float(fp), "fn": float(fn)}
    return UnitRecord(attempt, scores, [], [], [])


def test_the_days_of_pm_bench_are_in_the_panel(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    run_dir = new_run(config_of(benchmarks=[PM]))
    with ResultStore(run_dir) as store:
        for name, category in (("d1", "time-cued"), ("d2", "event-cued"), ("d3", "event-cued")):
            add_case(store, PM, name, {}, category=category)
        # One day: F1 = 6 / 7. Two equal days of (1, 1, 1): F1 = 2 / 4 each. An interval of one
        # point, which Wilson would never give.
        store.add_units(
            [
                day("d1", ZULU, 3, 1, 0),
                day("d2", ZULU, 1, 1, 1),
                day("d3", ZULU, 1, 1, 1),
                day("d1", RAW, 1, 0, 8),
            ]
        )

    tables = tables_of(section(read_report(run_dir)))

    assert tables == {
        PM: [
            plain("Category", ZULU, RAW),
            line("event-cued", grey("50.0", "50.0", "50.0", 2), NO),
            line(
                "time-cued",
                grey("85.7", "85.7", "85.7", 1),
                grey("20.0", "20.0", "20.0", 1),
            ),
        ]
    }


@pytest.mark.parametrize("seed", [11, -3])
def test_the_cells_are_the_accuracy_estimates_of_scoring(
    seed: int,
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    from memh.scoring.intervals import accuracy_estimate

    goalpost = config_of().goalpost.model_copy(update={"alpha": 0.2})
    run_dir = new_run(config_of(benchmarks=[ALPHA, PM], seed=seed, goalpost=goalpost))
    rng = random.Random(29)
    with ResultStore(run_dir) as store:
        for i in range(70):
            answers = {arm: repeats(rng.randint(0, 3), 3) for arm in (ZULU, RAW)}
            add_case(store, ALPHA, f"p{i:02d}", answers, category="xy"[i % 2])
        units = []
        for i in range(66):
            add_case(store, PM, f"d{i:02d}", {}, category=("event", "time")[i % 2])
            for arm in (ZULU, RAW):
                units.append(day(f"d{i:02d}", arm, *(rng.randint(1, 30) for _ in range(3))))
        store.add_units(units)

    tables = tables_of(section(read_report(run_dir)))

    with ResultStore(run_dir) as store:
        rows = {arm: trust_table(store, arm) for arm in (ZULU, RAW)}

    def cell(arm: str, benchmark: str, category: str, level: float, draw: int) -> tuple[str, bool]:
        wanted = [r for r in rows[arm] if (r.benchmark, r.category) == (benchmark, category)]
        found = accuracy_estimate(wanted, alpha=level, seed=draw)
        assert found is not None
        low, high = f"{found.low * 100:.1f}", f"{found.high * 100:.1f}"
        return (f"{found.value * 100:.1f}% ({low} to {high}), n {found.n}", found.n < 30)

    wanted = {ALPHA: ("x", "y"), PM: ("event", "time")}
    assert list(tables) == list(wanted)
    for benchmark, names in wanted.items():
        assert tables[benchmark] == [
            plain("Category", ZULU, RAW),
            *(
                line(name, *(cell(arm, benchmark, name, 0.2, seed) for arm in (ZULU, RAW)))
                for name in names
            ),
        ], benchmark
    # The bootstrap of the days depends on the seed, so the run's seed must have been used.
    days = [(arm, name) for arm in (ZULU, RAW) for name in wanted[PM]]
    assert any(
        cell(arm, PM, name, 0.2, seed) != cell(arm, PM, name, 0.2, seed + 1) for arm, name in days
    )


def test_native_instances_and_tta_attempts_are_not_in_the_tables(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    run_dir = new_run(config_of(benchmarks=[ALPHA]))
    late = {"label": "incorrect", "tta_offset": 10}
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "p1", {ZULU: ["correct", late]}, category="one")
        add_case(store, ALPHA, "p2", {RAW: ["correct"]}, category="two")
        add_case(store, ALPHA, "p3", {ZULU: [late]}, category="late-only")
        add_case(store, ALPHA, "n1", {ZULU: ["incorrect"]}, category="native", protocol="native")

    tables = tables_of(section(read_report(run_dir)))

    one_of_one = grey("100.0", "20.7", "100.0", 1)
    assert tables == {
        ALPHA: [
            plain("Category", ZULU, RAW),
            line("one", one_of_one, NO),
            line("two", NO, one_of_one),
        ]
    }


def test_a_run_without_judgments_or_with_one_category_has_no_panel(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of()
    run_dir = new_run(config)
    assert render_panel(run_dir, config) == ""

    with ResultStore(run_dir) as store:
        both = {ZULU: ["correct"], RAW: ["correct"]}
        add_case(store, ALPHA, "p1", both, category="one", judged=False)
        add_case(store, ALPHA, "p2", both, category="two", judged=False)
        add_case(store, BETA, "p1", both, category="single")
        add_case(store, BETA, "p2", both, category="single")

    assert render_panel(run_dir, config) == ""


def test_names_and_categories_are_escaped(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    add_case: Callable[..., None],
    parse_html: Callable[[str], Any],
    tables_of: Callable[[Any], Any],
) -> None:
    benchmark, arm = 'a<b>&"c', "<em>x&y"
    categories = ["<i>one</i>", 'two & "three"']
    # Arm names are validated, so this one is made without validation.
    odd = ExternalArm.model_construct(
        type="external", name=arm, mcp="stdio:x", control="http://control.invalid", benchmarks=None
    )
    config = config_of(benchmarks=[benchmark]).model_copy(update={"arms": [odd]})
    run_dir = new_run(config_of(benchmarks=[benchmark]))
    with ResultStore(run_dir) as store:
        for i, category in enumerate(categories):
            add_case(store, benchmark, f"p{i}", {arm: ["correct"]}, category=category)

    root = parse_html(render_panel(run_dir, config))

    assert root.all("em", "b", "i") == []
    tables = tables_of(root)
    assert list(tables) == [benchmark]
    assert [row[0][0] for row in tables[benchmark]] == ["Category", *categories]
    assert tables[benchmark][0] == plain("Category", arm)
