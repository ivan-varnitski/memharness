"""Tests for the TTA panel: how soon after its source an arm can answer a probe.

The store of `exact_run`; C = correct, I = incorrect, H = hallucinated premise, P = partial,
a = abstained (bad), A = abstained (ok), ^ = carried from the offset before.

    alpha      offset   0   10   60   600   TTA
    zulu-mem   r1       a   C    ^    ^     10
    zulu-mem   r2       I   H    C    C     60
    zulu-mem   r3       A   a    P    I     never
    zulu-mem   r4       I   ^    ^    ^     never
    folder-raw s1       C   C                0
    folder-raw s2       a   a                never
    folder-raw s3       a   C                10
    beta
    zulu-mem   b1       a   C    C    C      10
    zulu-mem   b2       a   a    C    C      60

alpha, zulu-mem: n 4, 2 never; median of 10, 60, never, never falls on a never: not reached.
  answered by 0, 10, 60, 600: 0, 1/4, 2/4, 2/4.
  false statements of the answers: 2 of 2 (r2, r4), 2 of 3 (r2, r4; r1 is right),
  1 of 4 (r4; partial is none), 2 of 4 (r3, r4).
alpha, folder-raw: n 3, 1 never; median of 0, 10, never is 10. By 0: 1/3, by 10: 2/3; no rows
  at 60 and 600. False: 0 of 1, 0 of 2.
beta, zulu-mem: n 2, median (10 + 60) / 2 = 35. By: 0, 1/2, 1, 1. False: no answer at 0, then
  0 of 1, 0 of 2, 0 of 2.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.config import ExternalArm, FolderArm
from memh.report.context import ReportContext
from memh.schema import Answer, Judgment, Probe
from memh.scoring.tta import summarise, tta_rows
from memh.store import Attempt, ResultStore

ALPHA, BETA, GAMMA = "alpha-bench", "beta-bench", "gamma-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
DASH = "–"  # an en dash
OFFSETS = (0, 10, 60, 600)
LABELS = {
    "C": "correct",
    "I": "incorrect",
    "H": "hallucinated_premise",
    "P": "partial",
    "a": "abstained_bad",
    "A": "abstained_ok",
}
SUMMARY_HEADER = ["Arm", "Probes and repeats", "Never answered", "Median (s)"]
BY = [f"By {offset} s" for offset in OFFSETS]
AT = [f"At {offset} s" for offset in OFFSETS]


def add_row(
    store: ResultStore,
    benchmark: str,
    arm: str,
    name: str,
    labels: Sequence[str],
    offsets: Sequence[int] = OFFSETS,
) -> None:
    """One probe with one repeat; each label is a letter of LABELS, or "^" for carried."""
    instance = f"{benchmark}-{name}-i"
    probe = Probe(
        probe_id=f"{benchmark}-{name}",
        instance_id=instance,
        question="q?",
        gold_answers=["g"],
        answer_kind="short",
        category="single",
        trust_tags=[],
    )
    store.add_instance(benchmark, instance, [probe], {})
    for offset, label in zip(offsets, labels, strict=True):
        attempt = Attempt(
            probe_id=probe.probe_id,
            instance_id=instance,
            benchmark=benchmark,
            arm=arm,
            repeat=0,
            tta_offset=offset,
            seed=1,
            answer=Answer(status="answered", answer="a", confidence=0.5),
            carried=label == "^",
        )
        store.add_attempt(attempt)
        if label != "^":
            judgment = Judgment(label=LABELS[label], rationale="r", method="llm")  # type: ignore[arg-type]
            store.add_judgment(attempt.key(), "judge-model-y2", judgment)


def fill(store: ResultStore) -> None:
    add_row(store, ALPHA, ZULU, "r1", "aC^^")
    add_row(store, ALPHA, ZULU, "r2", "IHCC")
    add_row(store, ALPHA, ZULU, "r3", "AaPI")
    add_row(store, ALPHA, ZULU, "r4", "I^^^")
    add_row(store, ALPHA, RAW, "s1", "CC", (0, 10))
    add_row(store, ALPHA, RAW, "s2", "aa", (0, 10))
    add_row(store, ALPHA, RAW, "s3", "aC", (0, 10))
    add_row(store, BETA, ZULU, "b1", "aCCC")
    add_row(store, BETA, ZULU, "b2", "aaCC")


@pytest.fixture
def exact_run(new_run: Callable[..., Path], config_of: Callable[..., Any]) -> Path:
    # gamma has no TTA rows and comes first: it has no chart and no number.
    run_dir = new_run(config_of(benchmarks=[GAMMA, BETA, ALPHA]))
    with ResultStore(run_dir) as store:
        fill(store)
    return run_dir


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


def render_panel(run_dir: Path, config: Any) -> Markup:
    from memh.report.panels import tta

    with ResultStore(run_dir) as store:
        rendered = tta.render(store, context(config))
    assert isinstance(rendered, Markup)
    return rendered


def tables(section: Any) -> dict[str, list[list[str]]]:
    found: dict[str, list[list[str]]] = {}
    for table in section.all("table"):
        caption = table.one("caption").text
        assert caption not in found, caption
        found[caption] = table.rows()
    return found


def lines(charts: Any, chart: Any) -> dict[str, list[tuple[str, float]]]:
    found = {
        name: charts.points(trace)
        for name, trace in zip(charts.labels(chart), chart["data"], strict=True)
    }
    return {name: points for name, points in found.items() if points}


def test_the_tables_with_the_numbers(exact_run: Path, read_report: Callable[[Path], Any]) -> None:
    section = read_report(exact_run).by_id("tta")

    assert section.tag == "section"
    found = tables(section)
    assert list(found) == [BETA, f"False statements: {BETA}", ALPHA, f"False statements: {ALPHA}"]
    assert found[ALPHA] == [
        [*SUMMARY_HEADER, *BY],
        [ZULU, "4", "2", "not reached", "0.0%", "25.0%", "50.0%", "50.0%"],
        [RAW, "3", "1", "10", "33.3%", "66.7%", DASH, DASH],
    ]
    assert found[f"False statements: {ALPHA}"] == [
        ["Arm", *AT],
        [ZULU, "2 of 2", "2 of 3", "1 of 4", "2 of 4"],
        [RAW, "0 of 1", "0 of 2", DASH, DASH],
    ]
    beta = found[BETA]
    assert beta[0] == [*SUMMARY_HEADER, *BY]
    assert beta[1] == [ZULU, "2", "0", "35", "0.0%", "50.0%", "100.0%", "100.0%"]
    # folder-raw covers beta and has no rows there.
    assert beta[2][0] == RAW
    assert beta[2][1] in ("0", DASH) and beta[2][2] in ("0", DASH)
    assert beta[2][3:] == [DASH] * 5
    assert found[f"False statements: {BETA}"] == [
        ["Arm", *AT],
        [ZULU, DASH, "0 of 1", "0 of 2", "0 of 2"],
        [RAW, *[DASH] * 4],
    ]


def test_one_curve_chart_per_benchmark_with_rows(
    exact_run: Path, read_report: Callable[[Path], Any], charts: Any
) -> None:
    section = read_report(exact_run).by_id("tta")

    found = charts.read(section)

    assert list(found) == ["tta-1", "tta-2"]
    beta, alpha = found["tta-1"], found["tta-2"]
    assert lines(charts, beta) == {ZULU: [("0 s", 0), ("10 s", 50), ("60 s", 100), ("600 s", 100)]}
    zulu = lines(charts, alpha)[ZULU]
    assert [x for x, _ in zulu] == ["0 s", "10 s", "60 s", "600 s"]
    assert [y for _, y in zulu] == pytest.approx([0, 25, 50, 50])
    raw = lines(charts, alpha)[RAW]
    assert [x for x, _ in raw] == ["0 s", "10 s"]
    assert [y for _, y in raw] == pytest.approx([100 / 3, 200 / 3])
    assert list(lines(charts, alpha)) == [ZULU, RAW]
    for chart in (beta, alpha):
        assert charts.categories(chart) == ["0 s", "10 s", "60 s", "600 s"]
        for trace in chart["data"]:
            assert set(trace["mode"].split("+")) >= {"lines", "markers"}
        axis = chart["layout"].get("yaxis", {})
        assert axis.get("type", "linear") == "linear"
        if "range" in axis:
            assert axis["range"][0] <= 0 and 100 <= axis["range"][1] <= 115


def test_each_chart_comes_before_its_two_tables(
    exact_run: Path, read_report: Callable[[Path], Any]
) -> None:
    section = read_report(exact_run).by_id("tta")

    order = list(section.walk())
    places = [order.index(node) for node in section.all("table")]
    first, second = (order.index(section.by_id(f"chart-tta-{n}")) for n in (1, 2))
    assert first < places[0] < places[1] < second < places[2] < places[3]


def test_the_numbers_are_those_of_the_scoring(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any], charts: Any
) -> None:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        for index in range(17):
            labels = ["CIHPaA"[(index * 5 + place * (index % 4)) % 6] for place in range(4)]
            add_row(store, ALPHA, ZULU, f"q{index}", labels)
        summary = summarise(tta_rows(store, ZULU))
    assert summary is not None

    section = read_report(run_dir).by_id("tta")

    shown = lines(charts, charts.read(section)["tta-1"])[ZULU]
    assert [y for _, y in shown] == pytest.approx([p.answered_by * 100 for p in summary.curve])
    row = tables(section)[ALPHA][1]
    assert row[1:3] == [str(summary.n), str(summary.n_missing)]
    assert row[4:] == [f"{p.answered_by * 100:.1f}%" for p in summary.curve]


def test_an_arm_without_rows_or_missing_from_a_chart_keeps_the_colours(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    charts: Any,
) -> None:
    def external(name: str) -> ExternalArm:
        return ExternalArm(type="external", name=name, mcp="stdio:x", control="http://x.invalid")

    arms = [external("one"), external("two"), external("three")]
    run_dir = new_run(config_of(arms=arms))
    with ResultStore(run_dir) as store:
        for arm in ("one", "two", "three"):
            add_row(store, ALPHA, arm, f"a-{arm}", "aCCC")
        for arm in ("one", "three"):
            add_row(store, BETA, arm, f"b-{arm}", "aCCC")

    found = charts.read(read_report(run_dir).by_id("tta"))

    alpha, beta = found["tta-1"], found["tta-2"]
    assert list(lines(charts, beta)) == ["one", "three"]
    for arm in ("one", "three"):
        assert charts.style(charts.trace(beta, arm)) == charts.style(charts.trace(alpha, arm))
    three, two = (charts.trace(alpha, name) for name in ("three", "two"))
    assert charts.style(three) != charts.style(two)


def test_arms_follow_the_config_and_only_those_that_cover_a_benchmark_have_rows(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    charts: Any,
) -> None:
    arms = [
        FolderArm(type="folder", variant="raw", benchmarks=[ALPHA]),
        ExternalArm(type="external", name=ZULU, mcp="stdio:x", control="http://control.invalid"),
    ]
    run_dir = new_run(config_of(arms=arms))
    with ResultStore(run_dir) as store:
        fill(store)

    section = read_report(run_dir).by_id("tta")

    found = tables(section)
    assert [row[0] for row in found[ALPHA][1:]] == [RAW, ZULU]
    assert [row[0] for row in found[f"False statements: {ALPHA}"][1:]] == [RAW, ZULU]
    assert [row[0] for row in found[BETA][1:]] == [ZULU]
    assert [row[0] for row in found[f"False statements: {BETA}"][1:]] == [ZULU]
    assert list(lines(charts, charts.read(section)["tta-1"])) == [RAW, ZULU]


def test_the_sentences_of_the_panel(exact_run: Path, read_report: Callable[[Path], Any]) -> None:
    section = read_report(exact_run).by_id("tta")

    text = section.outside_tables.lower()
    assert re.search(r"without waiting|still (be )?working", text)
    assert re.search(r"abstention|abstaining", text) and "false statement" in text
    assert "stale" in text
    assert re.search(r"(several|more than one|multiple) offsets", text)
    assert re.search(r"repeat", text) and "pending" in text


@pytest.mark.parametrize("what", ["nothing", "only exam attempts"])
def test_without_rows_the_panel_is_empty(
    what: str,
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
) -> None:
    config = config_of()
    run_dir = new_run(config)
    if what == "only exam attempts":
        with ResultStore(run_dir) as store:
            add_row(store, ALPHA, ZULU, "p1", "C", (-1,))

    assert render_panel(run_dir, config) == Markup("")
    assert "tta" not in read_report(run_dir).section_ids()


def test_benchmark_names_are_escaped(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    charts: Any,
) -> None:
    benchmark = "<x-bench>&amp;</script><b>"
    run_dir = new_run(config_of(benchmarks=[benchmark]))
    with ResultStore(run_dir) as store:
        add_row(store, benchmark, ZULU, "p1", "aCCC")

    page = read_report(run_dir)

    assert not [node.tag for node in page.walk() if node.tag.startswith("x-")]
    section = page.by_id("tta")
    assert section.all("b") == []
    assert list(tables(section)) == [benchmark, f"False statements: {benchmark}"]
    (chart,) = charts.read(section).values()  # no <, > or & in the JSON
    assert lines(charts, chart)[ZULU][-1] == ("600 s", 100)
