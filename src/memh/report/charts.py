"""The charts of the report as plain Plotly traces; the page draws them (see `report.html.j2`)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from markupsafe import Markup

from memh.report.context import render_template, script_json

# A trace names its colour by one of these; the page has a CSS variable for each.
SERIES: tuple[str, ...] = ("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8")

# Line dash and marker symbol of the first 8 arms, of the next 8, and so on.
_STYLES = (("solid", "circle"), ("dash", "diamond"), ("dot", "square"), ("dashdot", "x"))

# In pixels. A legend on a phone needs up to one line for each arm.
_LINE = 20
_AXIS = 60
_CURVE = 260


@dataclass(frozen=True)
class Chart:
    """A chart with its Plotly traces and layout; the title is plain text."""

    name: str
    title: str
    data: list[dict[str, Any]]
    layout: dict[str, Any]


def box_chart(
    name: str,
    title: str,
    series: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    arms: Sequence[str],
    unit: str,
) -> Chart:
    """Draw a box for each arm and benchmark from the raw values: arm -> benchmark -> values.

    The boxes lie on their side, so that a phone has room for many of them. The benchmarks are in
    the order in which `series` names them, also those without a value.
    """
    benchmarks = list(dict.fromkeys(one for found in series.values() for one in found))
    data = []
    for arm in _present(series, arms):
        points = [(_label(one), value) for one, values in series[arm].items() for value in values]
        data.append(
            {
                "type": "box",
                "orientation": "h",
                "name": _label(arm),
                "x": [value for _, value in points],
                "y": [benchmark for benchmark, _ in points],
                "quartilemethod": "inclusive",
                "hoverinfo": "x+name",  # the benchmark at each number would hide the chart
                "marker": {"color": _colour(arm, arms), "symbol": _style(arm, arms)[1], "size": 4},
                "line": {"width": 1.5},
            }
        )
    layout = _layout(arms, height=_AXIS + _LINE * len(arms) * (len(benchmarks) + 1)) | {
        "boxmode": "group",
        "boxgap": 0.15,
        "boxgroupgap": 0.2,
        "hovermode": "closest",
        "xaxis": {"title": {"text": _label(unit)}, "hoverformat": ".1~f", "fixedrange": True},
        "yaxis": _categories(map(_label, benchmarks))
        # The first benchmark on top, with a line between two benchmarks.
        | {"range": [len(benchmarks) - 0.5, -0.5], "tickson": "boundaries", "showgrid": True},
    }
    return Chart(name, title, data, layout)


def curve_chart(
    name: str,
    title: str,
    series: Mapping[str, Sequence[tuple[int, float]]],
    *,
    arms: Sequence[str],
) -> Chart:
    """Draw a line for each arm from its points: arm -> (offset in seconds, percentage)."""
    offsets = sorted({offset for points in series.values() for offset, _ in points})
    data = []
    for arm in _present(series, arms):
        dash, symbol = _style(arm, arms)
        data.append(
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": _label(arm),
                "x": [_seconds(offset) for offset, _ in series[arm]],
                "y": [value for _, value in series[arm]],
                "cliponaxis": False,  # a marker at 0 or 100 is drawn whole
                "marker": {"color": _colour(arm, arms), "symbol": symbol, "size": 8},
                "line": {"dash": dash, "width": 2},
            }
        )
    layout = _layout(arms, height=_AXIS + _CURVE + _LINE * len(arms)) | {
        "hovermode": "x unified",  # lines can lie on each other
        "xaxis": _categories(map(_seconds, offsets))
        | {
            "title": {"text": "Time after the source arrived"},
            "showspikes": False,
        },
        "yaxis": {
            "range": [0, 100],
            "ticksuffix": "%",
            "hoverformat": ".1f",
            "fixedrange": True,
        },
    }
    return Chart(name, title, data, layout)


def chart_html(chart: Chart) -> Markup:
    """Return the place of the chart and its JSON, which the script of the page draws there.

    Raises:
        ValueError: the chart holds NaN or an infinity.
    """
    value = {"data": chart.data, "layout": chart.layout}
    return render_template("chart.html.j2", chart=chart, json=script_json(value))


def _present(series: Mapping[str, object], arms: Sequence[str]) -> list[str]:
    return [arm for arm in arms if arm in series]


def _colour(arm: str, arms: Sequence[str]) -> str:
    return SERIES[arms.index(arm) % len(SERIES)]


def _style(arm: str, arms: Sequence[str]) -> tuple[str, str]:
    """The line dash and the marker symbol of an arm."""
    return _STYLES[arms.index(arm) // len(SERIES) % len(_STYLES)]


def _label(text: str) -> str:
    """Return the text as Plotly must get it: it reads some HTML in labels."""
    return text.replace("&", "&amp;").replace("<", "&lt;")


def _seconds(offset: int) -> str:
    return f"{offset} s"


def _categories(names: Iterable[str]) -> dict[str, Any]:
    """An axis with these categories in this order; the type keeps "2024" from being a number."""
    return {
        "type": "category",
        "categoryorder": "array",
        "categoryarray": list(names),
        "automargin": True,
        "fixedrange": True,
    }


def _layout(arms: Sequence[str], *, height: int) -> dict[str, Any]:
    """What all charts share. Without dragging, a finger on a chart scrolls the page."""
    return {
        "height": height,
        "margin": {"l": 45, "r": 15, "t": 30, "b": 45},
        "dragmode": False,
        "showlegend": len(arms) > 1,
        "legend": {"orientation": "h", "x": 0, "y": 1, "yanchor": "bottom"},
        "hoverlabel": {"namelength": -1},
    }
