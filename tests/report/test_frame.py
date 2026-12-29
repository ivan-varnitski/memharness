"""Tests for the frame of panels and for the tables taken from memh.scoring."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.report import build
from memh.report.context import ReportContext, number, percent
from memh.report.panels import benchmarks, metadata, verdict
from memh.scoring.compare import Comparison
from memh.scoring.verdict import MetricResult, Verdict
from memh.store import Attempt, ResultStore, UnitRecord

ALPHA, PM = "alpha-bench", "pm-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
RUN_ID = "zeta-20260301T120005"
DASH = "–"  # an en dash


@pytest.mark.parametrize(
    ("share", "shown"),
    [(0.4444, "44.4%"), (1.0, "100.0%"), (0.0, "0.0%"), (2 / 3, "66.7%"), (None, DASH)],
)
def test_percent(share: float | None, shown: str) -> None:
    assert percent(share) == shown


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        (170.0, "170"),
        (2.25, "2.2"),
        (9.96, "10"),
        (-12.5, "-12.5"),
        (0.0, "0"),
        (1234567.0, "1234567"),
        (None, DASH),
    ],
)
def test_number(value: float | None, shown: str) -> None:
    assert number(value) == shown


def test_the_context_is_a_frozen_dataclass(config_of: Callable[..., Any]) -> None:
    config = config_of()
    moment = datetime(2026, 3, 1, tzinfo=UTC)

    ctx = ReportContext(
        run_id="r1",
        created_at=moment,
        harness_version="1.0",
        git_commit=None,
        dataset_hashes={"a": "b"},
        config=config,
        notes={},
        run_dir=Path("r1"),
    )

    assert {field.name for field in dataclasses.fields(ctx)} >= {
        "run_id",
        "created_at",
        "harness_version",
        "git_commit",
        "dataset_hashes",
        "config",
        "notes",
        "run_dir",
        "compare",
    }
    assert [field.name for field in dataclasses.fields(ctx)][-2:] == ["run_dir", "compare"]
    assert ctx.compare is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.run_id = "other"  # type: ignore[misc]


def test_the_other_run_is_a_frozen_dataclass_of_a_store_and_a_context(
    config_of: Callable[..., Any], tmp_path: Path
) -> None:
    from memh.report.context import OtherRun

    ctx = ReportContext(
        run_id="r2",
        created_at=datetime(2026, 3, 1, tzinfo=UTC),
        harness_version="1.0",
        git_commit=None,
        dataset_hashes={},
        config=config_of(),
        notes={},
        run_dir=tmp_path,
    )
    with ResultStore(tmp_path) as store:
        other = OtherRun(store=store, ctx=ctx)
        with_other = dataclasses.replace(ctx, compare=other)

    assert [field.name for field in dataclasses.fields(OtherRun)] == ["store", "ctx"]
    assert with_other.compare is other
    with pytest.raises(dataclasses.FrozenInstanceError):
        other.ctx = ctx  # type: ignore[misc]


def test_the_panels_are_the_verdict_the_benchmarks_and_the_metadata() -> None:
    wanted = (verdict.render, benchmarks.render, metadata.render)
    # Later tasks add panels of their own; these three keep their order.
    assert tuple(panel for panel in build.PANELS if panel in wanted) == wanted


@pytest.mark.parametrize(
    ("panel", "name"), [(verdict, "verdict"), (benchmarks, "benchmarks"), (metadata, "metadata")]
)
def test_a_panel_renders_one_section_as_markup(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    parse_html: Callable[[str], Any],
    panel: Any,
    name: str,
) -> None:
    config = config_of()
    run_dir = new_run(config)
    ctx = ReportContext(
        run_id=RUN_ID,
        created_at=datetime(2026, 3, 1, 12, 0, 5),
        harness_version="9.8.7-test",
        git_commit=None,
        dataset_hashes={},
        config=config,
        notes={},
        run_dir=run_dir,
    )

    with ResultStore(run_dir) as store:
        rendered = panel.render(store, ctx)

    assert isinstance(rendered, Markup)
    root = parse_html(rendered)
    children = [child for child in root.children if not isinstance(child, str)]
    assert len(children) == 1, rendered
    (top,) = children
    assert (top.tag, top.attrs.get("id")) == ("section", name)


def test_the_page_has_the_heading_then_the_sections_in_order(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    page = read_report(new_run())

    wanted = ["verdict", "benchmarks", "metadata"]
    assert [name for name in page.section_ids() if name in wanted] == wanted
    order = list(page.walk())
    heading = page.one("h1")
    assert "Nightly zeta" in heading.text and RUN_ID in heading.text
    assert order.index(heading) < order.index(page.by_id("verdict"))
    # The facts and hashes have moved into the metadata section.
    section = page.by_id("metadata")
    for fact in ("agent-model-x1", "9.8.7-test", "424242", "1f2e3d4c5b6a"):
        assert fact in section.text, fact
    body = page.one("body")
    assert not [node for node in body.children if getattr(node, "tag", "") == "dl"]


def test_a_panel_added_to_panels_appears_in_its_place_and_an_empty_one_leaves_nothing(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_of()
    run_dir = new_run(config)
    seen: list[ReportContext] = []

    def extra(store: ResultStore, ctx: ReportContext) -> Markup:
        seen.append(ctx)
        # The store is open while the panels render.
        (row,) = store.query("SELECT run_id FROM runs")
        return Markup('<section id="extra"><p>{}</p></section>').format("extra " + row["run_id"])

    def empty(store: ResultStore, ctx: ReportContext) -> Markup:
        return Markup("")

    monkeypatch.setattr(build, "PANELS", (metadata.render, extra, verdict.render))
    without = read_report(run_dir)
    monkeypatch.setattr(build, "PANELS", (empty, metadata.render, extra, empty, verdict.render))
    page = read_report(run_dir)

    assert page.section_ids() == ["metadata", "extra", "verdict"]
    assert page.by_id("extra").text == f"extra {RUN_ID}"
    assert page.text == without.text
    assert [node.tag for node in page.walk()] == [node.tag for node in without.walk()]

    ctx = seen[-1]
    assert ctx.run_id == RUN_ID
    assert ctx.created_at.replace(tzinfo=None) == datetime(2026, 3, 1, 12, 0, 5)
    assert ctx.harness_version == "9.8.7-test"
    assert ctx.git_commit == "abc123def4567890abc123def4567890abc12345"
    assert ctx.dataset_hashes == {"alpha-bench/data.json": "1f2e3d4c5b6a" + "0" * 52}
    assert ctx.config == config


def test_a_directory_without_a_run_is_refused_before_any_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def panel(store: ResultStore, ctx: ReportContext) -> Markup:
        raise AssertionError("no panel may render")

    monkeypatch.setattr(build, "PANELS", (panel,))
    with pytest.raises(FileNotFoundError):
        build.build_report(tmp_path / "nothing")
    empty = tmp_path / "empty"
    with ResultStore(empty):
        pass
    with pytest.raises(ValueError):
        build.build_report(empty)


def test_the_report_only_reads(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    add_probes: Callable[..., None],
    add_qa: Callable[..., None],
) -> None:
    run_dir = new_run()
    tables = ("runs", "attempts", "judgments", "verdicts", "judge_validations", "model_calls")

    def counts() -> list[int]:
        with ResultStore(run_dir) as store:
            return [len(store.query(f"SELECT * FROM {table}")) for table in tables]

    with ResultStore(run_dir) as store:
        add_probes(store, ALPHA, "p1")
        add_qa(store, ALPHA, ZULU, "p1", "correct")
        add_qa(store, ALPHA, RAW, "p1", "incorrect")
    before = counts()

    page = read_report(run_dir)

    assert counts() == before
    assert page.articles() == []  # enough is stored to decide, but the report does not


def test_the_whole_page_makes_no_request(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    run_dir = new_run()
    result = MetricResult(
        metric="accuracy",
        role="trust",
        baseline=RAW,
        comparison=Comparison(
            metric="accuracy",
            a=0.5,
            b=0.25,
            delta=0.25,
            ci_low=0.1,
            ci_high=0.4,
            better=True,
            worse=False,
            n_pairs=4,
            benchmarks=[ALPHA],
        ),
        by_benchmark={},
    )
    stored = Verdict(arm=ZULU, outcome="WIN", results=[result], reasons=["r"])
    with ResultStore(run_dir) as store:
        store.set_verdicts([(ZULU, "WIN", stored.model_dump_json())])

    page = read_report(run_dir)

    assert len(page.articles()) == 1
    for node in page.walk():
        for name in ("src", "srcset", "poster", "background", "data", "action", "xlink:href"):
            value = node.attrs.get(name, "")
            assert not value or value.startswith(("data:", "#")), (node.tag, value)
        if node.tag == "link":
            assert node.attrs.get("href", "").startswith(("data:", "#"))
        assert node.tag not in ("iframe", "frame", "embed", "object")
    assert "@import" not in page.source
    assert not re.search(r"url\(\s*['\"]?(https?:|//)", page.source)


# Environment units, such as the days of PM-Bench


def day(
    repeat: int,
    name: str,
    arm: str,
    scores: dict[str, float],
    tokens: int = 10,
    turns: int = 1,
    error: str | None = None,
) -> UnitRecord:
    """A unit with scores and without an answer or a judgment."""
    attempt = Attempt(
        probe_id=f"{PM}-{name}",
        instance_id=f"{PM}-i1",
        benchmark=PM,
        arm=arm,
        repeat=repeat,
        seed=1,
        tokens_in=tokens,
        turns=turns,
        error=error,
    )
    return UnitRecord(attempt, scores, [], [], [])


def counts_of(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {"tp": float(tp), "fp": float(fp), "fn": float(fn)}


def arm_row(page: Any, benchmark: str, arm: str) -> dict[str, str]:
    """The row of an arm in the table of a benchmark."""
    tables = [
        table
        for table in page.by_id("benchmarks").all("table")
        if benchmark in table.one("caption").text
    ]
    assert len(tables) == 1, f"{len(tables)} tables of {benchmark}"
    found = tables[0].rows()
    assert found, f"the table of {benchmark} is empty"
    header, *rows = found
    matches = [row for row in rows if row[:1] == [arm]]
    assert len(matches) == 1 and len(matches[0]) == len(header), (arm, found)
    (row,) = matches
    return dict(zip([name.lower() for name in header], row, strict=True))


def composite_of(page: Any, arm: str) -> str:
    tables = [
        table
        for table in page.by_id("benchmarks").all("table")
        if "composite" in table.one("caption").text.lower()
    ]
    assert len(tables) == 1, f"{len(tables)} composite tables"
    rows = [row for row in tables[0].rows() if row[:1] == [arm]]
    assert len(rows) == 1 and len(rows[0]) == 2, (arm, tables[0].rows())
    return rows[0][1]


def test_the_accuracy_of_environment_days_is_their_set_f1(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
    add_probes: Callable[..., None],
    add_qa: Callable[..., None],
) -> None:
    # F1 of a day is 2tp / (2tp + fp + fn), both averaged over its repeats; the benchmark's is
    # the sum of the numerators over the sum of the denominators.
    #   zulu-mem   d1: (3,1,0) -> 6/7 and (1,1,2) -> 2/5, mean 4/6;  d2: (1,0,8) -> 2/10
    #              (4 + 2) / (6 + 10) = 6/16 = 37.5 %  (mean of the two days would be 43.3 %)
    #   folder-raw d1: (4,0,0) twice -> 8/8;  d2: (0,2,2) -> 0/4;  8/12 = 66.7 %
    # Composite with alpha-bench: zulu-mem (100 + 37.5) / 2 = 68.75 -> "68.8";
    # folder-raw (0 + 66.667) / 2 = 33.3.
    # Tokens of zulu-mem: d1 (100 + 300) / 2 = 200, d2 40, median 120; turns 3 and 9, median 6.
    run_dir = new_run(config_of(benchmarks=[ALPHA, PM]))
    with ResultStore(run_dir) as store:
        add_probes(store, ALPHA, "p1")
        add_qa(store, ALPHA, ZULU, "p1", "correct")
        add_qa(store, ALPHA, RAW, "p1", "incorrect")
        add_probes(store, PM, "d1", "d2", "d3")
        store.add_units(
            [
                day(0, "d1", ZULU, counts_of(3, 1, 0), tokens=100, turns=2),
                day(1, "d1", ZULU, counts_of(1, 1, 2), tokens=300, turns=4),
                day(0, "d2", ZULU, counts_of(1, 0, 8), tokens=40, turns=9),
                day(0, "d3", ZULU, {}, error="ModelError: down"),
                day(0, "d1", RAW, counts_of(4, 0, 0)),
                day(1, "d1", RAW, counts_of(4, 0, 0)),
                day(0, "d2", RAW, counts_of(0, 2, 2)),
            ]
        )

    page = read_report(run_dir)

    zulu, raw = arm_row(page, PM, ZULU), arm_row(page, PM, RAW)
    assert zulu.get("accuracy") == "37.5%"
    assert raw.get("accuracy") == "66.7%"
    assert (zulu.get("probes judged"), raw.get("probes judged")) == ("2", "2")
    assert (zulu.get("finished"), zulu.get("errors"), zulu.get("not judged")) == ("3", "1", "0")
    assert (raw.get("finished"), raw.get("errors"), raw.get("not judged")) == ("3", "0", "0")
    assert (zulu.get("tokens"), zulu.get("turns")) == ("120", "6")
    assert composite_of(page, ZULU) == "68.8%"
    assert composite_of(page, RAW) == "33.3%"
    outside = page.by_id("benchmarks").outside_tables
    assert not re.search(r"not judged|unjudged", outside, re.IGNORECASE)


def test_any_environment_score_means_the_attempt_is_not_waiting_for_a_judge(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
    add_probes: Callable[..., None],
) -> None:
    run_dir = new_run(config_of(benchmarks=[PM]))
    with ResultStore(run_dir) as store:
        add_probes(store, PM, "d1", "d2")
        store.add_units(
            [
                day(0, "d1", ZULU, {"success": 1.0}),  # scored, but not by tp, fp and fn
                day(1, "d1", ZULU, {}),  # not scored: only this one is not judged
                day(0, "d2", ZULU, {}),  # nor this
                day(0, "d1", RAW, counts_of(1, 0, 0)),
            ]
        )

    page = read_report(run_dir)

    zulu, raw = arm_row(page, PM, ZULU), arm_row(page, PM, RAW)
    assert (zulu.get("finished"), zulu.get("not judged"), zulu.get("probes judged")) == (
        "3",
        "2",
        "0",
    )
    assert zulu.get("accuracy") == DASH
    assert (raw.get("finished"), raw.get("not judged"), raw.get("accuracy")) == ("1", "0", "100.0%")
    notice = page.by_id("benchmarks").outside_tables
    assert "not judged" in notice
    assert "2" in re.findall(r"\d+", notice)
    assert "3" not in re.findall(r"\d+", notice)
