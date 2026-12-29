"""The results of every arm: the composite and one table for each benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

from markupsafe import Markup

from memh.config import RunConfig, arm_name
from memh.report.context import (
    ReportContext,
    covers,
    number,
    percent,
    render_template,
    trust_benchmarks,
)
from memh.scoring.attempts import AttemptCounts, attempt_counts
from memh.scoring.efficiency import efficiency_table, median
from memh.scoring.envs import trust_table
from memh.scoring.table import value
from memh.store import ResultStore


@dataclass(frozen=True)
class _Stats:
    """What one arm did in one benchmark; None where there is no data."""

    accuracy: float | None
    probes_judged: int
    tokens: float | None
    turns: float | None
    counts: AttemptCounts


@dataclass(frozen=True)
class _Table:
    """A table as shown: the header, then one row of cells per arm."""

    caption: str
    header: list[str]
    rows: list[list[str]]


# By arm, then by benchmark; an arm has only the benchmarks it covers. Both in config order.
_ByArm = dict[str, dict[str, _Stats]]


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render the composite, if there are several benchmarks, and the table of each benchmark.

    A benchmark with native instances only does not count; without any other, nothing is rendered.
    """
    benchmarks = trust_benchmarks(ctx.config)
    if not benchmarks:
        return Markup("")
    stats = _collect(store, ctx.config, benchmarks)
    return render_template(
        "benchmarks.html.j2",
        unjudged=sum(one.counts.unjudged for found in stats.values() for one in found.values()),
        composite=_composite(stats) if len(benchmarks) > 1 else None,
        tables=[_benchmark_table(name, stats) for name in benchmarks],
    )


def _collect(store: ResultStore, config: RunConfig, benchmarks: Sequence[str]) -> _ByArm:
    counts = attempt_counts(store)
    stats: _ByArm = {}
    for arm in config.arms:
        name = arm_name(arm)
        trust, efficiency = trust_table(store, name), efficiency_table(store, name)
        stats[name] = {}
        for benchmark in benchmarks:
            if not covers(arm, benchmark):
                continue
            judged = [row for row in trust if row.benchmark == benchmark]
            finished = [row for row in efficiency if row.benchmark == benchmark]
            stats[name][benchmark] = _Stats(
                accuracy=value(judged, "accuracy"),
                probes_judged=len(judged),
                tokens=median(finished, "agent_tokens_total"),
                turns=median(finished, "turns"),
                counts=counts.get((benchmark, name), AttemptCounts()),
            )
    return stats


def _benchmark_table(benchmark: str, stats: _ByArm) -> _Table:
    arms = {arm: found[benchmark] for arm, found in stats.items() if benchmark in found}
    header = ["Arm", "Accuracy", "Probes judged", "Tokens", "Turns", "Finished", "Errors"]
    header.append("Not judged")
    with_planned = any(one.counts.planned for one in arms.values())
    if with_planned:
        header.append("Planned")
    rows = []
    for arm, one in arms.items():
        cells = [
            arm,
            percent(one.accuracy),
            str(one.probes_judged),
            number(one.tokens),
            number(one.turns),
            str(one.counts.finished),
            str(one.counts.errors),
            str(one.counts.unjudged),
        ]
        if with_planned:
            cells.append(str(one.counts.planned))
        rows.append(cells)
    return _Table(benchmark, header, rows)


def _composite(stats: _ByArm) -> _Table:
    rows = []
    for arm, found in stats.items():
        known = [one.accuracy for one in found.values() if one.accuracy is not None]
        mean = fmean(known) if known and len(known) == len(found) else None
        rows.append([arm, percent(mean)])
    return _Table("Composite", ["Arm", "Composite"], rows)
