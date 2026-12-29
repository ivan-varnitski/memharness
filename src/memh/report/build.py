"""Build the self-contained HTML report of one run from its results, and its CSV exports."""

from __future__ import annotations

import base64
import re
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from markupsafe import Markup
from plotly.offline import get_plotlyjs  # type: ignore[import-untyped]  # ships no types

from memh.benchmarks.fetch import replacing
from memh.report.context import ReportContext, render_template, script_json
from memh.report.export import export_failures, export_tables
from memh.report.panels import (
    benchmarks,
    categories,
    efficiency,
    failures,
    internalization,
    judge,
    metadata,
    native,
    trust,
    tta,
    verdict,
)
from memh.report.panels import compare as compare_panel
from memh.report.results import open_results
from memh.report.summary import summary
from memh.store import ResultStore

# In the order on the page. A panel with nothing to show returns empty Markup.
PANELS: tuple[Callable[[ResultStore, ReportContext], Markup], ...] = (
    verdict.render,
    compare_panel.render,
    benchmarks.render,
    trust.render,
    efficiency.render,
    internalization.render,
    tta.render,
    native.render,
    categories.render,
    failures.render,
    judge.render,
    metadata.render,
)

# Of the page without Plotly. Above it, traces are left out.
MOST_BYTES = 20_000_000

# The parts of the interface that draw the first four tabs, in the order in which they are loaded.
_STATIC = files("memh.ui") / "static"
_SCRIPTS = ("metrics.js", "core.js", "trace.js", "report.js")


# How a run ends, in the words of its last event.
type Outcome = Literal["finished", "stopped", "failed"]


def build_report(
    run_dir: Path, compare: Path | None = None, *, outcome: Outcome | None = None
) -> Path:
    """Write `run_dir/report.html` from the results of the run and return its path.

    The tables of the report are also written to `run_dir/exports/`, in place of the CSV files of
    an earlier report. `compare` is the directory of another run to compare this one with, in
    which nothing is written. `outcome` is how the run ends, for a report that is built before its
    last event says so.

    Raises:
        FileNotFoundError: one of the directories holds no results.
        ValueError: the results hold no run, or the run would be compared with itself.
    """
    with open_results(run_dir, compare) as (store, ctx):
        # Computed once, for the panel and for the export.
        listed = failures.listed_failures(store, ctx)
        panels = [
            failures.render(store, ctx, listed) if panel is failures.render else panel(store, ctx)
            for panel in PANELS
        ]
        # The panels take the place of the tables, which would be those of an older report.
        state = summary(store, ctx, with_tables=False)
    if outcome is not None:
        state["run"]["state"] = outcome
    page = _page(ctx, panels, state)
    exports = run_dir / "exports"
    exports.mkdir(exist_ok=True)
    for old in exports.glob("*.csv"):
        old.unlink()
    export_tables("\n".join(panels), exports)
    found, _ = listed
    export_failures(found, exports)

    # Last, because a report that is newer than the results counts as complete with its tables.
    path = run_dir / "report.html"
    with replacing(path) as partial:
        partial.write_bytes(_encoded(page))
    return path


def _page(ctx: ReportContext, panels: list[Markup], state: dict[str, Any]) -> str:
    """Return the source of the page, without the last traces of `state` if it is too large."""
    # Escaped text cannot hold this, as its quotes are written as entities.
    has_chart = any('data-chart="' in panel for panel in panels)
    plotly_js = Markup(get_plotlyjs()) if has_chart else None

    def render() -> str:
        return render_template(
            "report.html.j2",
            run_name=ctx.config.run_name,
            run_id=ctx.run_id,
            styles=[_static("tokens.css"), _fonts(), _static("app.css")],
            panels=panels,
            state=script_json(state),
            scripts=[_static(name) for name in _SCRIPTS],
            plotly_js=plotly_js,
        )

    page = render()
    excess = len(_encoded(page)) - len(_encoded(plotly_js or "")) - MOST_BYTES
    if excess <= 0:
        return page
    _leave_out_traces(state, excess)
    return render()


def _leave_out_traces(state: dict[str, Any], excess: int) -> None:
    """Remove traces from the end of the disagreements until `excess` bytes are saved."""
    for item in reversed(state["disagreements"]["items"]):
        traces = item["traces"]
        for arm in reversed(list(traces)):
            if excess <= 0:
                return
            # None stays: it says that the run has no trace, and takes no room.
            if traces[arm] is not None:
                excess -= len(script_json({arm: traces.pop(arm)})) - len("{}")


def _static(name: str) -> Markup:
    """Return a script or style of the interface as it is."""
    return Markup((_STATIC / name).read_text(encoding="utf-8"))


def _fonts() -> Markup:
    """Return the style of the fonts with the fonts in it."""

    def embedded(address: re.Match[str]) -> str:
        font = base64.b64encode((_STATIC / address[1]).read_bytes()).decode("ascii")
        return f'url("data:font/woff2;base64,{font}")'

    return Markup(re.sub(r'url\("(fonts/[^"]+)"\)', embedded, _static("fonts.css")))


def _encoded(text: str) -> bytes:
    # A trace may hold a lone surrogate, which UTF-8 cannot encode; it becomes "?".
    return text.encode("utf-8", errors="replace")
