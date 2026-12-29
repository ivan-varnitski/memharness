"""How many tokens and turns every arm needs to answer a probe."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import fmean, median

from markupsafe import Markup

from memh.report.charts import box_chart, chart_html
from memh.report.context import (
    NO_DATA,
    ReportContext,
    Table,
    efficiency_rows,
    number,
    percent,
    render_template,
    trust_benchmarks,
)
from memh.scoring.efficiency import from_memory, quartiles
from memh.scoring.table import ProbeTable
from memh.store import ResultStore

_TOKENS = "agent_tokens_total"
_TURNS = "turns"

_HEADER = ["Arm", "Probes"]
_HEADER += ["Tokens median", "Tokens mean", "Tokens 25 to 75%"]
_HEADER += ["Turns median", "Turns mean", "Turns 25 to 75%", "From memory"]

# The probes by arm, then by benchmark; an arm has only the benchmarks it covers.
_ByArm = Mapping[str, Mapping[str, ProbeTable]]


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render the two charts and a table for each benchmark, or nothing without any probe."""
    benchmarks = trust_benchmarks(ctx.config)
    rows = efficiency_rows(store, ctx.config)
    if not any(table for found in rows.values() for table in found.values()):
        return Markup("")

    tokens, turns = _series(rows, benchmarks, _TOKENS), _series(rows, benchmarks, _TURNS)
    # A logarithmic axis has no place for 0.
    shown = {
        arm: {name: [value for value in values if value > 0] for name, values in found.items()}
        for arm, found in tokens.items()
    }
    arms = list(rows)
    tokens_chart = box_chart(
        "tokens", "Tokens per probe", shown, arms=arms, unit="Tokens per probe, logarithmic"
    )
    tokens_chart.layout["xaxis"] |= {"type": "log", "tickformat": "~s"}
    turns_chart = box_chart("turns", "Turns per probe", turns, arms=arms, unit="Turns per probe")
    turns_chart.layout["xaxis"] |= {"type": "linear", "rangemode": "tozero"}
    return render_template(
        "efficiency.html.j2",
        tokens=chart_html(tokens_chart),
        turns=chart_html(turns_chart),
        zeros=_count(tokens) - _count(shown),
        tables=[_table(name, rows) for name in benchmarks],
    )


def _series(
    rows: _ByArm, benchmarks: Sequence[str], metric: str
) -> dict[str, dict[str, list[float]]]:
    """Return the values by arm and benchmark, with every benchmark, so that all charts agree."""
    return {
        arm: {name: _values(found.get(name, []), metric) for name in benchmarks}
        for arm, found in rows.items()
    }


def _values(rows: ProbeTable, metric: str) -> list[float]:
    return [row.cells[metric].num for row in rows]


def _count(series: Mapping[str, Mapping[str, Sequence[float]]]) -> int:
    return sum(len(values) for found in series.values() for values in found.values())


def _table(benchmark: str, rows: _ByArm) -> Table:
    return Table(
        benchmark,
        _HEADER,
        [[arm, *_cells(found[benchmark])] for arm, found in rows.items() if benchmark in found],
    )


def _cells(rows: ProbeTable) -> list[str]:
    """The cells after the arm."""
    if not rows:
        return ["0", *[NO_DATA] * (len(_HEADER) - 2)]
    return [
        str(len(rows)),
        *_distribution(_values(rows, _TOKENS)),
        *_distribution(_values(rows, _TURNS)),
        percent(from_memory(rows)),
    ]


def _distribution(values: Sequence[float]) -> list[str]:
    """The median, the mean and the quartiles."""
    low, high = quartiles(values)
    return [number(median(values)), number(fmean(values)), f"{number(low)} to {number(high)}"]
