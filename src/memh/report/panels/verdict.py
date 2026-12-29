"""The verdict card: the stored outcome of each system under test and the numbers behind it."""

from __future__ import annotations

from dataclasses import dataclass

from markupsafe import Markup

from memh.config import ExternalArm
from memh.report.context import NO_DATA, ReportContext, number, percent, render_template
from memh.scoring.compare import Comparison
from memh.scoring.verdict import MetricResult, Role, Verdict, judge_problems, stored_verdicts
from memh.store import ResultStore

_ALL_BENCHMARKS = "all, equal weight"


@dataclass(frozen=True)
class _Card:
    """A verdict with its table as shown."""

    verdict: Verdict
    header: list[str]
    rows: list[list[str]]
    composite_rows: list[int]  # indexes into `rows`


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render the stored verdicts, or say why there is none."""
    level = f"{100 * (1 - ctx.config.goalpost.alpha):.10g}"
    return render_template(
        "verdict.html.j2",
        problems=judge_problems(store),
        cards=[_card(verdict, level) for verdict in stored_verdicts(store)],
        has_system=any(isinstance(arm, ExternalArm) for arm in ctx.config.arms),
    )


def _card(verdict: Verdict, level: str) -> _Card:
    header = ["Metric", "Role", "Benchmark", verdict.arm, "Baseline", "Baseline value"]
    header += ["Difference", f"{level}% interval", "Pairs", "Result"]
    rows: list[list[str]] = []
    composite_rows: list[int] = []
    for result in verdict.results:
        composite_rows.append(len(rows))
        rows += _rows(result)
    return _Card(verdict, header, rows, composite_rows)


def _rows(result: MetricResult) -> list[list[str]]:
    """The composite, then every benchmark; a single row if nothing was compared."""
    baseline = result.baseline or NO_DATA
    if result.comparison is None:
        dashes = [NO_DATA] * 4
        measured = [NO_DATA, NO_DATA, baseline, *dashes, "not measured"]
        return [[result.metric, result.role, *measured]]
    compared = [(_ALL_BENCHMARKS, result.comparison), *sorted(result.by_benchmark.items())]
    return [
        [result.metric, result.role, benchmark, *_cells(one, baseline, result.role)]
        for benchmark, one in compared
    ]


def _cells(one: Comparison, baseline: str, role: Role) -> list[str]:
    """The cells after the benchmark."""
    differences = (one.delta, one.ci_low, one.ci_high)
    if role == "trust":  # shares, compared in percentage points
        values = [percent(one.a), percent(one.b)]
        delta, low, high = (_signed(share * 100) for share in differences)
        unit = " pp"
    else:
        values = [number(one.a), number(one.b)]
        delta, low, high = (_signed(value).removesuffix(".0") for value in differences)
        unit = ""
    outcome = "better" if one.better else "worse" if one.worse else "not significant"
    return [
        values[0],
        baseline,
        values[1],
        f"{delta}{unit}",
        f"{low} to {high}{unit}",
        str(one.n_pairs),
        outcome,
    ]


def _signed(value: float) -> str:
    """One decimal and a sign, but no sign for what rounds to zero."""
    text = f"{value:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text
