"""Tests for memh.report.charts and for how the page draws the charts."""

from __future__ import annotations

import dataclasses
import html
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup
from plotly.offline import get_plotlyjs

from memh.report import build

# Names that would be read as HTML by the page or by Plotly.
BAD_BENCHMARK = "<x-bench> a&amp;b </script><b>"
BAD_ARM = "<a href='http://evil.invalid'>arm</a> & </script>"


@cache
def plotly_js() -> str:
    return get_plotlyjs().strip()


def arm_names(count: int) -> list[str]:
    return [f"arm-{index:02d}" for index in range(1, count + 1)]


def box(
    series: Mapping[str, Mapping[str, Sequence[float]]], arms: Sequence[str], name: str = "tokens"
) -> Any:
    from memh.report import charts as module

    return module.box_chart(name, "A title", series, arms=arms, unit="widgets")


def curve(
    series: Mapping[str, Sequence[tuple[int, float]]], arms: Sequence[str], name: str = "tta-1"
) -> Any:
    from memh.report import charts as module

    return module.curve_chart(name, "A title", series, arms=arms)


def box_of(arms: Sequence[str], present: Sequence[str] | None = None) -> Any:
    present = arms if present is None else present
    series = {arm: {"alpha": [1.0 + arms.index(arm), 7.0]} for arm in present}
    return box(series, arms)


def curve_of(arms: Sequence[str], present: Sequence[str] | None = None) -> Any:
    present = arms if present is None else present
    series = {arm: [(0, 0.5), (10, 0.75)] for arm in present}
    return curve(series, arms)


@pytest.fixture
def drawn(charts: Any, parse_html: Callable[[str], Any]) -> Callable[[Any], dict[str, Any]]:
    """The JSON of a `Chart` as it goes into the page."""

    def read(chart: Any) -> dict[str, Any]:
        from memh.report.charts import chart_html

        return charts.read(parse_html(chart_html(chart)))[chart.name]

    return read


# --- the interface and the HTML of a chart ---


def test_the_series_are_s1_to_s8() -> None:
    from memh.report import charts as module

    assert module.SERIES == ("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8")


def test_a_chart_is_a_frozen_dataclass_and_keeps_name_and_title() -> None:
    from memh.report.charts import Chart

    made = box({"one": {"alpha": [1.0]}}, ["one"], name="turns")

    assert isinstance(made, Chart)
    assert [field.name for field in dataclasses.fields(Chart)] == [
        "name",
        "title",
        "data",
        "layout",
    ]
    assert (made.name, made.title) == ("turns", "A title")
    with pytest.raises(dataclasses.FrozenInstanceError):
        made.name = "other"  # type: ignore[misc]


@pytest.mark.parametrize("name", ["tokens", "tta-12"])
def test_chart_html_is_a_div_and_its_json(
    name: str, charts: Any, parse_html: Callable[[str], Any]
) -> None:
    from memh.report.charts import Chart, chart_html

    data = [{"type": "box", "name": "n", "x": ["a", "b"], "y": [1.5, 2]}]
    layout = {"yaxis": {"type": "log"}, "showlegend": False}

    rendered = chart_html(Chart(name, "T", data, layout))

    assert isinstance(rendered, Markup)
    root = parse_html(rendered)
    (div,) = root.all("div")
    assert div.attrs.get("id") == f"chart-{name}"
    assert "chart" in div.attrs.get("class", "").split()
    (script,) = root.all("script")
    assert script.attrs.get("data-chart") == f"chart-{name}"
    found = charts.read(root)[name]
    assert (found["data"], found["layout"]) == (data, layout)


def test_no_text_can_end_the_script_element(charts: Any, parse_html: Callable[[str], Any]) -> None:
    from memh.report.charts import Chart, chart_html

    text = "</script><img src=x onerror=alert(1)>&lt;<!--"
    chart = Chart("c", "T", [{"name": text, "x": [text]}], {"title": {"text": text}})

    rendered = chart_html(chart)

    root = parse_html(rendered)
    assert root.all("img") == []
    assert len(root.all("script")) == 1
    found = charts.read(root)["c"]  # also checks that no <, > or & is left in the JSON
    assert "\\u003c" in found["raw"]
    assert "\\u003e" in found["raw"]
    assert "\\u0026" in found["raw"]
    # As given, or with the entities that labels get; nothing else is lost or added.
    for value in (found["data"][0]["x"][0], found["layout"]["title"]["text"]):
        assert value == text or html.unescape(value) == text


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_no_nan_or_infinity_gets_into_the_json(
    bad: float, charts: Any, parse_html: Callable[[str], Any]
) -> None:
    from memh.report.charts import Chart, box_chart, chart_html, curve_chart

    makers: list[Callable[[], Any]] = [
        lambda: Chart("c", "T", [{"name": "n", "y": [1.0, bad]}], {}),
        lambda: Chart("c", "T", [], {"yaxis": {"range": [0, bad]}}),
        lambda: box_chart("c", "T", {"n": {"a": [1.0, bad]}}, arms=["n"], unit="u"),
        lambda: curve_chart("c", "T", {"n": [(0, bad), (5, 0.5)]}, arms=["n"]),
    ]
    for make in makers:
        # Refusing with a ValueError is as good as leaving the value out.
        try:
            rendered = chart_html(make())
        except ValueError:
            continue
        charts.read(parse_html(rendered))  # fails on NaN and Infinity


# --- box charts ---


def test_a_box_chart_has_one_box_series_per_arm_with_the_raw_values(
    drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    series = {
        "two": {"alpha": [5.0, 5.0, 9.5], "beta": [1000.0]},
        "one": {"alpha": [3.0], "beta": [4.0, 2.0]},
    }

    found = drawn(box(series, ["one", "two"]))

    assert charts.labels(found) == ["one", "two"]  # the order of `arms`
    assert [trace["type"] for trace in found["data"]] == ["box", "box"]
    assert sorted(charts.points(found["data"][0])) == [
        ("alpha", 3.0),
        ("beta", 2.0),
        ("beta", 4.0),
    ]
    assert sorted(charts.points(found["data"][1])) == [
        ("alpha", 5.0),
        ("alpha", 5.0),
        ("alpha", 9.5),
        ("beta", 1000.0),
    ]


def test_labels_reach_plotly_with_entities(
    drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    made = box({BAD_ARM: {BAD_BENCHMARK: [1.0, 2.0]}}, [BAD_ARM])

    found = drawn(made)

    (trace,) = found["data"]
    assert charts.labels(found) == [BAD_ARM]
    assert charts.categories(found) == [BAD_BENCHMARK]
    assert {category for category, _ in charts.points(trace)} == {BAD_BENCHMARK}
    labels = [trace["name"], *trace["y" if trace.get("orientation") == "h" else "x"]]
    for label in labels:
        assert "<" not in label, label
        assert not re.search(r"&(?!lt;|amp;|gt;)", label), label


def test_labels_of_a_curve_chart_reach_plotly_with_entities(
    drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    found = drawn(curve({BAD_ARM: [(0, 0.5)]}, [BAD_ARM]))

    (trace,) = found["data"]
    assert charts.labels(found) == [BAD_ARM]
    assert "<" not in trace["name"]
    assert "&lt;a href" in trace["name"]


# --- curve charts ---


def test_a_curve_chart_has_a_line_with_markers_per_arm(
    drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    series = {"two": [(5, 0.25), (45, 0.5)], "one": [(0, 0.0), (600, 1.0)]}

    found = drawn(curve(series, ["one", "two", "three"]))

    present = [trace for trace in found["data"] if charts.points(trace)]
    assert [html.unescape(trace["name"]) for trace in present] == ["one", "two"]
    for trace in present:
        assert trace.get("type", "scatter") == "scatter"
        assert set(trace["mode"].split("+")) >= {"lines", "markers"}
    # Categories in the order of the offsets, although no arm has all of them.
    assert charts.categories(found) == ["0 s", "5 s", "45 s", "600 s"]
    for name, points in series.items():
        shown = charts.points(charts.trace(found, name))
        assert [x for x, _ in shown] == [f"{offset} s" for offset, _ in points]
        values = [value for _, value in points]
        # The function takes shares or percentages; the panel must end with percentages.
        assert [y for _, y in shown] in (values, [value * 100 for value in values])


# --- colours, legend and hovering ---


@pytest.mark.parametrize("make", [box_of, curve_of], ids=["box", "curve"])
def test_the_first_eight_arms_differ_and_are_plain(
    make: Callable[..., Any], drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    arms = arm_names(8)

    found = drawn(make(arms))

    styles = [charts.style(charts.trace(found, arm)) for arm in arms]
    assert len({json.dumps(style, sort_keys=True) for style in styles}) == 8
    for style in styles:
        assert style.get("line", {}).get("dash") in (None, "solid")
        assert style.get("marker", {}).get("symbol") in (None, "circle", 0)


@pytest.mark.parametrize("make", [box_of, curve_of], ids=["box", "curve"])
def test_after_eight_arms_the_colours_repeat_with_another_dash_and_symbol(
    make: Callable[..., Any], drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    arms = arm_names(10)

    found = drawn(make(arms))

    for first, again in (("arm-01", "arm-09"), ("arm-02", "arm-10")):
        plain = charts.trace(found, first)
        other = charts.trace(found, again)
        assert charts.colours(plain) == charts.colours(other)
        for part in ("marker", "line"):
            assert plain.get(part, {}).get("color") == other.get(part, {}).get("color")
        assert other["marker"]["symbol"] not in (None, "circle", 0)
        if make is curve_of:  # a box has no dashed line in Plotly
            assert other["line"]["dash"] not in (None, "solid")


@pytest.mark.parametrize("make", [box_of, curve_of], ids=["box", "curve"])
def test_an_arm_keeps_its_colour_when_others_are_missing(
    make: Callable[..., Any], drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    arms = arm_names(10)
    full = drawn(make(arms))

    for present in (["arm-02"], ["arm-03", "arm-08", "arm-10"], arms[1:]):
        part = drawn(make(arms, present))
        for arm in present:
            assert charts.style(charts.trace(part, arm)) == charts.style(charts.trace(full, arm))


@pytest.mark.parametrize("make", [box_of, curve_of], ids=["box", "curve"])
def test_the_colour_follows_the_place_in_arms_and_not_the_name(
    make: Callable[..., Any], drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    one = drawn(make(["zed", "abc", "mid"]))
    two = drawn(make(["abc", "mid", "zed"]))

    for first, second in (("zed", "abc"), ("abc", "mid"), ("mid", "zed")):
        assert charts.style(charts.trace(one, first)) == charts.style(charts.trace(two, second))


def test_box_and_curve_charts_give_an_arm_the_same_colour(
    drawn: Callable[[Any], dict[str, Any]], charts: Any
) -> None:
    arms = arm_names(10)
    boxes, curves = drawn(box_of(arms, arms[2:])), drawn(curve_of(arms))

    for arm in arms[2:]:
        assert charts.colours(charts.trace(boxes, arm)) == charts.colours(charts.trace(curves, arm))


@pytest.mark.parametrize("make", [box_of, curve_of], ids=["box", "curve"])
def test_a_legend_for_several_arms_and_values_on_hovering(
    make: Callable[..., Any], drawn: Callable[[Any], dict[str, Any]]
) -> None:
    several = drawn(make(["one", "two"]))
    single = drawn(make(["one"]))

    # Plotly shows a legend for several traces unless told not to, and none for one.
    assert several["layout"].get("showlegend") is not False
    assert all(trace.get("showlegend") is not False for trace in several["data"])
    assert single["layout"].get("showlegend") is not True
    for found in (several, single):
        assert found["layout"].get("hovermode") is not False
        assert all(t.get("hoverinfo") not in ("skip", "none") for t in found["data"])


# --- the page ---


def panel_of(*made: Any) -> Callable[..., Markup]:
    def render(store: Any, ctx: Any) -> Markup:
        from memh.report.charts import chart_html

        inner = Markup("").join(chart_html(chart) for chart in made)
        return Markup('<section id="extra-{}">{}</section>').format(made[0].name, inner)

    return render


def script_text(node: Any) -> str:
    return "".join(child for child in node.children if isinstance(child, str))


def parts(page: Any) -> tuple[list[Any], list[Any]]:
    """The scripts that are Plotly's own, and those of the panels that run.

    The scripts that draw the page, which are the same in the interface, are in neither.
    """
    scripts = page.all("script")
    plotly = [s for s in scripts if script_text(s).strip() == plotly_js()]
    static = files("memh.ui") / "static"
    names = ("metrics.js", "core.js", "trace.js", "report.js")
    shared = {(static / name).read_text(encoding="utf-8").strip() for name in names}
    ours = [
        s
        for s in scripts
        if s not in plotly
        and s.attrs.get("type") != "application/json"
        and script_text(s).strip() not in shared
    ]
    return plotly, ours


@pytest.fixture
def chart_page(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """A page with two panels that hold three charts."""
    panels = (
        panel_of(box_of(["one", "two"]), curve_of(["one"])),
        panel_of(box({"one": {BAD_BENCHMARK: [2.0]}}, ["one"], name="turns")),
    )
    monkeypatch.setattr(build, "PANELS", panels)
    return read_report(new_run())


def test_plotly_is_in_the_page_once_after_the_panels(chart_page: Any, charts: Any) -> None:
    plotly, ours = parts(chart_page)

    assert len(plotly) == 1
    assert len(ours) == 1
    order = list(chart_page.walk())
    end_of_panels = max(order.index(node) for node in chart_page.all("section")[-1].walk())
    assert end_of_panels < order.index(plotly[0]) < order.index(ours[0])
    assert list(charts.read(chart_page)) == ["tokens", "tta-1", "turns"]


def test_our_script_draws_the_charts_as_the_packet_says(chart_page: Any) -> None:
    _, (ours,) = parts(chart_page)
    code = script_text(ours)

    assert "Plotly" in code
    assert "data-chart" in code or "dataset.chart" in code
    # The colours are read from the CSS variables, and again when light and dark change.
    assert "getComputedStyle" in code
    assert "prefers-color-scheme" in code
    # Logo and cloud button are off; both are on by default in this Plotly.
    for name in ("displaylogo", "showSendToCloud"):
        assert re.search(rf"{name}[\"']?\s*[:=]\s*(false|!1)", code), name


def test_the_page_with_charts_loads_nothing_from_the_network(chart_page: Any) -> None:
    _, (ours,) = parts(chart_page)

    for node in chart_page.walk():
        for name in ("src", "srcset", "poster", "background", "data", "action", "xlink:href"):
            value = node.attrs.get(name, "")
            assert not value or value.startswith(("data:", "#")), (node.tag, name, value)
        assert node.tag not in ("link", "iframe", "frame", "embed", "object"), node.tag
    assert not re.search(
        r"fetch\(|XMLHttpRequest|WebSocket|sendBeacon|EventSource|import\(|new Image|https?://",
        script_text(ours),
    )


def test_the_colours_are_css_variables_for_light_and_dark(chart_page: Any, charts: Any) -> None:
    css = " ".join(script_text(node) for node in chart_page.all("style")).lower()

    for light, dark in charts.palette:
        assert re.search(rf"--[\w-]+\s*:\s*(light-dark\(\s*)?{light}", css), light
        paired = re.search(rf"light-dark\(\s*{light}\s*,\s*{dark}\s*\)", css)
        assert paired or (dark in css and "prefers-color-scheme" in css), (light, dark)


@pytest.mark.parametrize("panels", ["empty", "without charts", "of an empty run"])
def test_a_page_without_charts_holds_no_plotly_and_no_script_for_it(
    panels: str,
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from memh.report import charts as module  # noqa: F401  (the feature must exist)
    from memh.report.panels import efficiency, internalization, tta

    if panels == "empty":
        monkeypatch.setattr(build, "PANELS", ())
    elif panels == "without charts":
        monkeypatch.setattr(
            build, "PANELS", (lambda store, ctx: Markup('<section id="x">chart</section>'),)
        )
    else:
        assert {efficiency.render, internalization.render, tta.render} <= set(build.PANELS)

    page = read_report(new_run())

    plotly, _ = parts(page)
    assert plotly == []
    assert not [s for s in page.all("script") if "Plotly" in script_text(s)]
