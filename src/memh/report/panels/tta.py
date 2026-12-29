"""How soon after a source arrives every arm can answer from it, and what it says before that."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from markupsafe import Markup

from memh.config import RunConfig, arm_name
from memh.report.charts import chart_html, curve_chart
from memh.report.context import (
    NO_DATA,
    ReportContext,
    Table,
    covers,
    number,
    percent,
    render_template,
)
from memh.scoring.tta import TTARow, false_counts, summarise, tta_rows
from memh.store import ResultStore

# The rows of each arm that covers a benchmark, in config order.
_ByArm = Mapping[str, Sequence[TTARow]]


@dataclass(frozen=True)
class _Part:
    """What is shown of one benchmark."""

    title: str
    chart: Markup
    summary: Table
    false_statements: Table


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render a chart and two tables for each benchmark with rows, or nothing without any."""
    config = ctx.config
    found = {name: arms for name, arms in _rows(store, config).items() if any(arms.values())}
    if not found:
        return Markup("")
    names = [arm_name(arm) for arm in config.arms]
    parts = [
        _part(index, benchmark, arms, names)
        for index, (benchmark, arms) in enumerate(found.items(), start=1)
    ]
    return render_template("tta.html.j2", parts=parts)


def _rows(store: ResultStore, config: RunConfig) -> dict[str, _ByArm]:
    by_arm = {arm_name(arm): tta_rows(store, arm_name(arm)) for arm in config.arms}
    return {
        benchmark: {
            arm_name(arm): [row for row in by_arm[arm_name(arm)] if row.benchmark == benchmark]
            for arm in config.arms
            if covers(arm, benchmark)
        }
        for benchmark in config.benchmarks
    }


def _part(index: int, benchmark: str, arms: _ByArm, names: Sequence[str]) -> _Part:
    offsets = sorted({offset for rows in arms.values() for row in rows for offset in row.labels})
    curves = {
        arm: [(point.offset, point.answered_by * 100) for point in summary.curve]
        for arm, rows in arms.items()
        if (summary := summarise(rows)) is not None
    }
    title = f"Answered correctly by each offset: {benchmark}"
    header = ["Arm", "Probes and repeats", "Never answered", "Median (s)"]
    return _Part(
        title=title,
        chart=chart_html(curve_chart(f"tta-{index}", title, curves, arms=names)),
        summary=Table(
            benchmark,
            [*header, *(f"By {offset} s" for offset in offsets)],
            [[arm, *_summary_cells(rows, offsets)] for arm, rows in arms.items()],
        ),
        false_statements=Table(
            f"False statements: {benchmark}",
            ["Arm", *(f"At {offset} s" for offset in offsets)],
            [[arm, *_false_cells(rows, offsets)] for arm, rows in arms.items()],
        ),
    )


def _summary_cells(rows: Sequence[TTARow], offsets: Sequence[int]) -> list[str]:
    summary = summarise(rows)
    if summary is None:
        return ["0", *[NO_DATA] * (2 + len(offsets))]
    answered = {point.offset: point.answered_by for point in summary.curve}
    return [
        str(summary.n),
        str(summary.n_missing),
        "not reached" if summary.median is None else number(summary.median),
        *(percent(answered.get(offset)) for offset in offsets),
    ]


def _false_cells(rows: Sequence[TTARow], offsets: Sequence[int]) -> list[str]:
    counts = false_counts(rows)
    found = [counts.get(offset, (0, 0)) for offset in offsets]
    return [f"{false} of {answers}" if answers else NO_DATA for false, answers in found]
