"""Tests that native results stay out of the benchmark tables."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.config import RunConfig
from memh.report.context import ReportContext
from memh.report.panels import benchmarks, efficiency
from memh.store import Attempt, ResultStore

ALPHA, BETA, GAMMA = "alpha-bench", "beta-bench", "gamma-bench"
ZULU, RAW = "zulu-mem", "folder-raw"

NATIVE_OPTIONS: list[dict[str, Any]] = [
    {"protocol": "native"},
    {"protocols": ["native"]},
]


def context(config: RunConfig) -> ReportContext:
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


def with_options(config: RunConfig, **options: dict[str, Any]) -> RunConfig:
    found = {name: options.get(name.split("-")[0], {}) for name in config.benchmarks}
    return config.model_copy(update={"benchmarks": found})


def stopped(
    add_case: Callable[..., None],
    store: ResultStore,
    benchmark: str,
    name: str,
    arm: str,
    error: str,
    protocol: str = "trust",
) -> None:
    add_case(store, benchmark, name, {}, protocol=protocol)
    store.add_attempt(
        Attempt(
            probe_id=f"{benchmark}-{name}",
            instance_id=f"{benchmark}-{name}-i",
            benchmark=benchmark,
            arm=arm,
            repeat=0,
            seed=1,
            error=error,
        )
    )


def test_the_counts_leave_the_attempts_of_native_instances_out(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
) -> None:
    config = with_options(config_of((ALPHA,)), alpha={"protocols": ["trust", "native"]})
    run_dir = new_run(config)
    native: dict[str, Any] = {"protocol": "native", "judged": False}
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "t1", {ZULU: ["correct"], RAW: ["correct"]})
        add_case(store, ALPHA, "t2", {ZULU: ["correct"]}, judged=False)
        stopped(add_case, store, ALPHA, "t3", ZULU, "ModelError: x")
        stopped(add_case, store, ALPHA, "t4", ZULU, "planned")
        add_case(store, ALPHA, "n1", {ZULU: ["correct"] * 3, RAW: ["correct"] * 2}, **native)
        stopped(add_case, store, ALPHA, "n2", ZULU, "ModelError: x", protocol="native")
        stopped(add_case, store, ALPHA, "n3", ZULU, "planned", protocol="native")
        stopped(add_case, store, ALPHA, "n4", RAW, "planned", protocol="native")

    section = read_report(run_dir).by_id("benchmarks")

    (table,) = section.all("table")
    records = {one["Arm"]: one for one in table.records()}
    wanted = ("Finished", "Errors", "Not judged", "Planned")
    assert [records[ZULU][name] for name in wanted] == ["2", "1", "1", "1"]
    assert [records[RAW][name] for name in wanted] == ["1", "0", "0", "0"]
    assert "not judged: 1." in section.outside_tables


def test_only_native_attempts_unjudged_or_planned_leave_no_trace(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((ALPHA,))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "t1", {ZULU: ["correct"]})
        add_case(store, ALPHA, "n1", {ZULU: ["correct"]}, protocol="native", judged=False)
        stopped(add_case, store, ALPHA, "n2", RAW, "planned", protocol="native")

    section = read_report(run_dir).by_id("benchmarks")

    (table,) = section.all("table")
    assert "Planned" not in table.rows()[0]
    assert [one["Finished"] for one in table.records()] == ["1", "0"]
    assert "Finished attempts that are not judged" not in section.text


@pytest.mark.parametrize("options", NATIVE_OPTIONS)
def test_a_native_only_benchmark_has_no_table_and_no_part_in_the_composite(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    options: dict[str, Any],
) -> None:
    config = with_options(config_of((ALPHA, BETA, GAMMA)), beta=options)
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a1", {ZULU: ["correct"], RAW: ["correct"]})
        add_case(store, ALPHA, "a2", {ZULU: ["incorrect"], RAW: ["correct"]})
        add_case(store, BETA, "b1", {ZULU: ["correct"]}, protocol="native", judged=False)
        add_case(store, GAMMA, "g1", {ZULU: ["correct"], RAW: ["incorrect"]})

    page = read_report(run_dir)

    found = {t.one("caption").text: t for t in page.by_id("benchmarks").all("table")}
    assert list(found) == ["Composite", ALPHA, GAMMA]
    # Alpha 50% and 100%, gamma 100% and 0%.
    assert found["Composite"].rows()[1:] == [[ZULU, "75.0%"], [RAW, "50.0%"]]
    assert "Finished attempts that are not judged" not in page.by_id("benchmarks").text
    captions = [t.one("caption").text for t in page.by_id("efficiency").all("table")]
    assert captions == [ALPHA, GAMMA]


def test_a_native_only_benchmark_is_not_in_the_efficiency_charts(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    charts: Any,
) -> None:
    config = with_options(config_of((ALPHA, BETA, GAMMA)), beta={"protocols": ["native"]})
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a1", {ZULU: ["correct"], RAW: ["correct"]})
        add_case(store, BETA, "b1", {ZULU: ["correct"]}, protocol="native", judged=False)
        add_case(store, GAMMA, "g1", {ZULU: ["correct"], RAW: ["correct"]})

    found = charts.read(read_report(run_dir).by_id("efficiency"))

    assert list(found) == ["tokens", "turns"]
    for chart in found.values():
        assert ALPHA in chart["raw"] and GAMMA in chart["raw"]
        assert BETA not in chart["raw"]


def test_one_benchmark_left_has_no_composite_and_none_leaves_the_panel_empty(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    add_case: Callable[..., None],
) -> None:
    native = {"protocols": ["native"]}
    one_left = with_options(config_of((ALPHA, BETA)), beta=native)
    none_left = with_options(config_of((ALPHA, BETA)), alpha=native, beta=native)
    run_dir = new_run(one_left)
    with ResultStore(run_dir) as store:
        add_case(store, BETA, "b1", {ZULU: ["correct"]}, protocol="native", judged=False)

        left = parse_html(benchmarks.render(store, context(one_left)))
        nothing = benchmarks.render(store, context(none_left))
        costs = efficiency.render(store, context(none_left))

    assert [t.one("caption").text for t in left.all("table")] == [ALPHA]
    assert isinstance(nothing, Markup) and nothing == Markup("")
    assert costs == Markup("")
