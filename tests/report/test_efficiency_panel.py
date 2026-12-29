"""Tests for the efficiency panel: tokens and turns per probe of every arm.

The store of `exact_run`, probe by probe, as the mean over the repeats that count:

    benchmark  arm         probe  tokens  turns  input  injected
    alpha      zulu-mem    p1     100     1.5    90     20
    alpha      zulu-mem    p2     200     3      180    30
    alpha      zulu-mem    p3     300     4      270    0
    alpha      zulu-mem    p4     800     10     760    100
    alpha      folder-raw  p1     50      2      0      0
    beta       zulu-mem    b1     1000    2      990    100
    beta       zulu-mem    b2     3000    6      2990   200

folder-raw has nothing in beta. A failed attempt, a TTA attempt and a native instance, all
with huge numbers, do not count.

alpha, zulu-mem:
  tokens 100 200 300 800: median 250, mean 1400 / 4 = 350.
    Inclusive quartiles of n = 4 lie at the places 0.75 and 2.25, counted from 0:
    100 + 0.75 * 100 = 175 and 300 + 0.25 * 500 = 425.
  turns 1.5 3 4 10: median 3.5, mean 18.5 / 4 = 4.625 -> "4.6";
    1.5 + 0.75 * 1.5 = 2.625 -> "2.6" and 4 + 0.25 * 6 = 5.5.
  from memory: (20 + 30 + 0 + 100) / (90 + 180 + 270 + 760) = 150 / 1300 = 11.5%.
    (The mean of the four shares would be 12.8%.)
beta, zulu-mem:
  tokens 1000 3000: median and mean 2000, quartiles 1500 and 2500.
  turns 2 6: median and mean 4, quartiles 3 and 5.
  from memory: 300 / 3980 = 7.5%.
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
from memh.schema import Answer, Probe
from memh.scoring.efficiency import efficiency_table
from memh.store import Attempt, ResultStore

ALPHA, BETA = "alpha-bench", "beta-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
DASH = "–"  # an en dash
HEADER = [
    "Arm",
    "Probes",
    "Tokens median",
    "Tokens mean",
    "Tokens 25 to 75%",
    "Turns median",
    "Turns mean",
    "Turns 25 to 75%",
    "From memory",
]
NOTHING = [DASH] * 7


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


def add_instance(
    store: ResultStore,
    benchmark: str,
    names: Sequence[str],
    instance: str = "i1",
    protocol: str = "trust",
) -> None:
    probes = [
        Probe(
            probe_id=f"{benchmark}-{name}",
            instance_id=f"{benchmark}-{instance}",
            question="q?",
            gold_answers=["g"],
            answer_kind="short",
            category="single",
            trust_tags=[],
        )
        for name in names
    ]
    store.add_instance(benchmark, f"{benchmark}-{instance}", probes, {}, protocol)  # type: ignore[arg-type]


def attempt(
    store: ResultStore,
    benchmark: str,
    arm: str,
    name: str,
    tokens_in: int,
    tokens_out: int,
    turns: int,
    injected: int = 0,
    *,
    repeat: int = 0,
    offset: int = -1,
    instance: str = "i1",
    error: str | None = None,
) -> None:
    store.add_attempt(
        Attempt(
            probe_id=f"{benchmark}-{name}",
            instance_id=f"{benchmark}-{instance}",
            benchmark=benchmark,
            arm=arm,
            repeat=repeat,
            tta_offset=offset,
            seed=1,
            answer=None if error else Answer(status="answered", answer="a", confidence=0.5),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            turns=turns,
            memory_injected_tokens=injected,
            error=error,
        )
    )


def fill(store: ResultStore) -> None:
    add_instance(store, ALPHA, ["p1", "p2", "p3", "p4"])
    add_instance(store, ALPHA, ["n1"], instance="native", protocol="native")
    add_instance(store, BETA, ["b1", "b2"])
    attempt(store, ALPHA, ZULU, "p1", 80, 10, 1, 10)
    attempt(store, ALPHA, ZULU, "p1", 100, 10, 2, 30, repeat=1)
    attempt(store, ALPHA, ZULU, "p1", 90000, 1, 99, 9000, repeat=2, error="ModelError: x")
    attempt(store, ALPHA, ZULU, "p2", 180, 20, 3, 30)
    attempt(store, ALPHA, ZULU, "p2", 70000, 1, 99, 9000, offset=10)
    attempt(store, ALPHA, ZULU, "p3", 270, 30, 4, 0)
    attempt(store, ALPHA, ZULU, "p4", 760, 40, 10, 100)
    attempt(store, ALPHA, ZULU, "n1", 60000, 1, 99, 9000, instance="native")
    attempt(store, ALPHA, RAW, "p1", 0, 50, 2)
    attempt(store, BETA, ZULU, "b1", 990, 10, 2, 100)
    attempt(store, BETA, ZULU, "b2", 2990, 10, 6, 200)


@pytest.fixture
def exact_run(new_run: Callable[..., Path]) -> Path:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        fill(store)
    return run_dir


def render_panel(run_dir: Path, config: Any) -> Markup:
    from memh.report.panels import efficiency

    with ResultStore(run_dir) as store:
        rendered = efficiency.render(store, context(config))
    assert isinstance(rendered, Markup)
    return rendered


def tables(section: Any) -> dict[str, list[list[str]]]:
    found: dict[str, list[list[str]]] = {}
    for table in section.all("table"):
        caption = table.one("caption").text
        assert caption not in found, caption
        found[caption] = table.rows()
    return found


def by_arm(charts: Any, chart: Any) -> dict[str, list[tuple[str, float]]]:
    found = {
        name: sorted(charts.points(trace))
        for name, trace in zip(charts.labels(chart), chart["data"], strict=True)
    }
    return {name: points for name, points in found.items() if points}


def test_one_table_per_benchmark_with_the_numbers(
    exact_run: Path, read_report: Callable[[Path], Any]
) -> None:
    section = read_report(exact_run).by_id("efficiency")

    assert section.tag == "section"
    found = tables(section)
    assert list(found) == [ALPHA, BETA]  # config order
    assert found[ALPHA] == [
        HEADER,
        [ZULU, "4", "250", "350", "175 to 425", "3.5", "4.6", "2.6 to 5.5", "11.5%"],
        # One value: both quartiles are that value. No input tokens: no share.
        [RAW, "1", "50", "50", "50 to 50", "2", "2", "2 to 2", DASH],
    ]
    assert found[BETA] == [
        HEADER,
        [ZULU, "2", "2000", "2000", "1500 to 2500", "4", "4", "3 to 5", "7.5%"],
        [RAW, "0", *NOTHING],
    ]


def test_the_charts_hold_one_raw_value_per_probe(
    exact_run: Path, read_report: Callable[[Path], Any], charts: Any
) -> None:
    section = read_report(exact_run).by_id("efficiency")

    found = charts.read(section)

    assert list(found) == ["tokens", "turns"]
    tokens, turns = found["tokens"], found["turns"]
    assert by_arm(charts, tokens) == {
        ZULU: [
            (ALPHA, 100),
            (ALPHA, 200),
            (ALPHA, 300),
            (ALPHA, 800),
            (BETA, 1000),
            (BETA, 3000),
        ],
        RAW: [(ALPHA, 50)],
    }
    assert by_arm(charts, turns) == {
        ZULU: [(ALPHA, 1.5), (ALPHA, 3), (ALPHA, 4), (ALPHA, 10), (BETA, 2), (BETA, 6)],
        RAW: [(ALPHA, 2)],
    }
    for chart in (tokens, turns):
        assert charts.labels(chart) == [ZULU, RAW]
        assert all(trace["type"] == "box" for trace in chart["data"])
        assert charts.categories(chart) == [ALPHA, BETA]
    assert charts.axis(tokens, "value").get("type") == "log"
    turns_axis = charts.axis(turns, "value")
    assert turns_axis.get("type", "linear") == "linear"
    assert turns_axis.get("rangemode") == "tozero" or turns_axis.get("range", [None])[0] == 0
    for zulu_tokens, zulu_turns in zip(tokens["data"], turns["data"], strict=True):
        assert charts.colours(zulu_tokens) == charts.colours(zulu_turns)


def test_the_chart_numbers_are_those_of_the_efficiency_table(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any], charts: Any
) -> None:
    run_dir = new_run()
    names = [f"q{index}" for index in range(23)]
    with ResultStore(run_dir) as store:
        add_instance(store, ALPHA, names)
        for index, name in enumerate(names):
            for repeat in range(1 + index % 3):
                value = 17 + (index * 37 + repeat * 11) % 101
                attempt(store, ALPHA, ZULU, name, value, 3, 1 + index % 5, repeat=repeat)
        expected = efficiency_table(store, ZULU)

    found = charts.read(read_report(run_dir).by_id("efficiency"))

    for chart, metric in (("tokens", "agent_tokens_total"), ("turns", "turns")):
        shown = sorted(value for _, value in by_arm(charts, found[chart])[ZULU])
        assert shown == pytest.approx(sorted(row.cells[metric].num for row in expected))


def test_each_chart_is_followed_by_a_table(
    exact_run: Path, read_report: Callable[[Path], Any]
) -> None:
    section = read_report(exact_run).by_id("efficiency")

    order = list(section.walk())
    last_table = max(order.index(node) for node in section.all("table"))
    for name in ("chart-tokens", "chart-turns"):
        assert order.index(section.by_id(name)) < last_table


def test_the_order_of_benchmarks_and_arms_is_that_of_the_config(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    charts: Any,
) -> None:
    arms = [
        FolderArm(type="folder", variant="raw"),
        ExternalArm(type="external", name=ZULU, mcp="stdio:x", control="http://control.invalid"),
    ]
    # The first arm has nothing in beta, the first benchmark.
    run_dir = new_run(config_of(benchmarks=[BETA, ALPHA], arms=arms))
    with ResultStore(run_dir) as store:
        fill(store)

    section = read_report(run_dir).by_id("efficiency")

    found = tables(section)
    assert list(found) == [BETA, ALPHA]
    assert [row[0] for row in found[ALPHA][1:]] == [RAW, ZULU]
    for chart in charts.read(section).values():
        assert charts.labels(chart) == [RAW, ZULU]
        assert charts.categories(chart) == [BETA, ALPHA]


def test_an_arm_that_does_not_cover_a_benchmark_has_no_row_there(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    charts: Any,
) -> None:
    arms = [
        ExternalArm(type="external", name=ZULU, mcp="stdio:x", control="http://control.invalid"),
        FolderArm(type="folder", variant="raw", benchmarks=[ALPHA]),
    ]
    run_dir = new_run(config_of(arms=arms))
    with ResultStore(run_dir) as store:
        fill(store)

    section = read_report(run_dir).by_id("efficiency")

    found = tables(section)
    assert [row[0] for row in found[ALPHA][1:]] == [ZULU, RAW]
    assert [row[0] for row in found[BETA][1:]] == [ZULU]
    assert by_arm(charts, charts.read(section)["tokens"])[RAW] == [(ALPHA, 50)]


def zero_run(new_run: Callable[..., Path], zeros: bool) -> Path:
    """Three probes with 0 tokens over all arms and benchmarks, or with 7 in their place."""
    low = 0 if zeros else 7
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        add_instance(store, ALPHA, ["a", "b", "c", "d"])
        add_instance(store, BETA, ["e", "f"])
        attempt(store, ALPHA, ZULU, "a", low, 0, 1)
        attempt(store, ALPHA, ZULU, "a", low, 0, 1, repeat=1)
        attempt(store, ALPHA, ZULU, "b", low, 0, 1)
        # One repeat with 0 and one with 40: the probe's mean, 20, is shown.
        attempt(store, ALPHA, ZULU, "c", 0, 0, 1)
        attempt(store, ALPHA, ZULU, "c", 30, 10, 1, repeat=1)
        attempt(store, ALPHA, ZULU, "d", 90, 10, 1)
        attempt(store, BETA, RAW, "e", low, 0, 0)
        attempt(store, BETA, RAW, "f", 60, 0, 1)
    return run_dir


def sentences(section: Any) -> set[str]:
    texts = [node.text for node in section.all("p", "li")]
    return {part for text in texts for part in re.split(r"(?<=[.!?])\s+", text) if part}


def test_zero_tokens_are_left_out_of_the_logarithmic_chart_and_counted(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    charts: Any,
    tmp_path: Path,
    config_of: Callable[..., Any],
) -> None:
    run_dir = zero_run(new_run, zeros=True)

    section = read_report(run_dir).by_id("efficiency")

    found = charts.read(section)
    assert by_arm(charts, found["tokens"]) == {
        ZULU: [(ALPHA, 20), (ALPHA, 100)],
        RAW: [(BETA, 60)],
    }
    # A turn count of 0 stands on a linear axis.
    assert by_arm(charts, found["turns"])[RAW] == [(BETA, 0), (BETA, 1)]
    # The table counts all values: 0, 0, 20, 100 has the median 10 and the mean 30.
    assert tables(section)[ALPHA][1][1:4] == ["4", "10", "30"]
    assert any(re.search(r"\b(3|three)\b", sentence, re.I) for sentence in sentences(section))


def test_the_sentence_about_zeros_appears_only_with_zeros(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    parse_html: Callable[[str], Any],
    read_report: Callable[[Path], Any],
) -> None:
    run_dir = zero_run(new_run, zeros=True)
    with_zeros = sentences(read_report(run_dir).by_id("efficiency"))
    with ResultStore(run_dir) as store:
        store.query("UPDATE attempts SET tokens_in = 7 WHERE tokens_in + tokens_out = 0")

    without = sentences(read_report(run_dir).by_id("efficiency"))

    added = with_zeros - without
    assert any(re.search(r"\b(3|three)\b", sentence, re.I) for sentence in added), added
    assert without <= with_zeros


def test_a_sentence_explains_the_share_from_memory(
    exact_run: Path, read_report: Callable[[Path], Any]
) -> None:
    section = read_report(exact_run).by_id("efficiency")

    text = section.outside_tables.lower()
    assert "input tokens" in text
    assert "estimated" in text and "length" in text
    assert "again" in text  # later turns send the results again, which is not counted


@pytest.mark.parametrize("what", ["nothing", "nothing that counts"])
def test_without_data_the_panel_is_empty(
    what: str,
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
) -> None:
    config = config_of()
    run_dir = new_run(config)
    if what == "nothing that counts":
        with ResultStore(run_dir) as store:
            add_instance(store, ALPHA, ["p1"])
            add_instance(store, ALPHA, ["n1"], instance="native", protocol="native")
            attempt(store, ALPHA, ZULU, "p1", 5, 5, 1, error="ModelError: x")
            attempt(store, ALPHA, ZULU, "p1", 5, 5, 1, repeat=1, error="planned")
            attempt(store, ALPHA, ZULU, "p1", 5, 5, 1, offset=0)
            attempt(store, ALPHA, RAW, "n1", 5, 5, 1, instance="native")

    assert render_panel(run_dir, config) == Markup("")
    assert "efficiency" not in read_report(run_dir).section_ids()


def test_benchmark_names_are_escaped(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    charts: Any,
) -> None:
    benchmark = "<x-bench> a&amp;b </script><b>"
    run_dir = new_run(config_of(benchmarks=[benchmark]))
    with ResultStore(run_dir) as store:
        add_instance(store, benchmark, ["p1"])
        attempt(store, benchmark, ZULU, "p1", 40, 2, 3)

    page = read_report(run_dir)

    assert not {node.tag for node in page.walk() if node.tag.startswith("x-")}
    section = page.by_id("efficiency")
    assert section.all("b") == []
    assert list(tables(section)) == [benchmark]
    found = charts.read(section)
    assert by_arm(charts, found["tokens"]) == {ZULU: [(benchmark, 42)]}
    for chart in found.values():
        assert charts.categories(chart) == [benchmark]
        values = [value for trace in chart["data"] for value in trace.get("x", [])]
        assert all("<" not in str(value) for value in values)
