"""The arms of this run against those of another run, and what else differs between the two."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from markupsafe import Markup

from memh.config import RunConfig, arm_name
from memh.report.context import (
    ReportContext,
    Table,
    TableCell,
    interval_level,
    number,
    percent,
    render_template,
)
from memh.report.differences import changed_datasets, setting_differences
from memh.scoring.compare import Comparison
from memh.scoring.efficiency import MEDIAN_METRICS
from memh.scoring.runs import ArmDelta, arm_deltas
from memh.scoring.verdict import judge_problems
from memh.store import ResultStore

_NAMES = {
    "accuracy": "Accuracy",
    "false_statement_rate": "False statements",
    "contradiction_surfacing": "Conflicts surfaced",
    "agent_tokens_total_median": "Tokens per probe, median",
    "turns_median": "Turns per probe, median",
}
_HEADER = ["Metric", "Benchmark", "This run", "Other run", "Difference", "Interval"]
_HEADER += ["Probes", "Result"]
_MINUS = "\u2212"


@dataclass(frozen=True)
class _Shown:
    """A pair of arms as shown."""

    delta: ArmDelta
    table: Table
    composite_rows: list[int]  # indexes into the rows of the table


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render the paired differences, or nothing if the run is compared with no other."""
    if ctx.compare is None:
        return Markup("")
    other_store, other = ctx.compare.store, ctx.compare.ctx
    deltas = arm_deltas(store, other_store, ctx.config, other.config)
    runs = [("this run", ctx.run_id, store), ("the other run", other.run_id, other_store)]
    paired = {delta.pair.arm for delta in deltas}
    other_paired = {delta.pair.other for delta in deltas}
    return render_template(
        "compare.html.j2",
        other_id=other.run_id,
        level=interval_level(ctx.config),
        judges=[(run, run_id) for run, run_id, results in runs if judge_problems(results)],
        pairs=[_shown(delta, ctx.config) for delta in deltas],
        # The run, its ID and the arms that only it has.
        unpaired=[
            ("this run", ctx.run_id, _arms_without(ctx.config, paired)),
            ("the other run", other.run_id, _arms_without(other.config, other_paired)),
        ],
        differences=setting_differences(ctx, other),
        datasets=changed_datasets(ctx, other),
    )


def _arms_without(config: RunConfig, paired: set[str]) -> list[str]:
    return [name for name in map(arm_name, config.arms) if name not in paired]


def _shown(delta: ArmDelta, config: RunConfig) -> _Shown:
    pair = delta.pair
    caption = pair.arm if pair.arm == pair.other else f"{pair.arm} against {pair.other}"
    table = Table(caption, _HEADER, [])
    composite_rows: list[int] = []
    for metric in delta.metrics:
        if metric.composite is not None and len(metric.composite.benchmarks) > 1:
            composite_rows.append(len(table.rows))
            table.rows.append(_row(metric.metric, "All", metric.composite))
        table.rows.extend(
            _row(metric.metric, benchmark, metric.by_benchmark[benchmark])
            for benchmark in config.benchmarks
            if benchmark in metric.by_benchmark
        )
    return _Shown(delta, table, composite_rows)


def _row(metric: str, benchmark: str, one: Comparison) -> list[str | TableCell]:
    show: Callable[[float | None], str]
    show, unit = (number, "") if metric in MEDIAN_METRICS else (percent, " points")
    delta, low, high = (_signed(value, show) for value in (one.delta, one.ci_low, one.ci_high))
    return [
        _NAMES[metric],
        benchmark,
        show(one.a),
        show(one.b),
        f"{delta}{unit}",
        f"{low} to {high}",
        str(one.n_pairs),
        "better" if one.better else "worse" if one.worse else "no clear difference",
    ]


def _signed(value: float, show: Callable[[float | None], str]) -> str:
    """Show a difference without a unit, and with a minus sign unless it rounds to zero."""
    text = show(abs(value)).removesuffix("%")
    return f"{_MINUS}{text}" if value < 0 and float(text) else text
