"""The trust metrics of every arm with their intervals, by benchmark and by trust tag."""

from __future__ import annotations

from collections.abc import Mapping
from typing import get_args

from markupsafe import Markup

from memh.config import RunConfig
from memh.report.context import (
    SMALL_N,
    ReportContext,
    Table,
    estimate_cell,
    interval_level,
    render_template,
    trust_rows,
)
from memh.schema import TrustTag
from memh.scoring.intervals import estimates
from memh.scoring.table import ProbeTable
from memh.store import ResultStore

# The columns in order: metric -> name.
_COLUMNS = {
    "accuracy": "Accuracy",
    "false_statement_rate": "False statements",
    "contradiction_surfacing": "Conflicts surfaced",
    "abstention_f1": "Abstention F1",
    "citation_precision": "Citation precision",
    "citation_recall": "Citation recall",
    "attribution_accuracy": "Attribution",
}


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render a table for each benchmark and each trust tag, or nothing without any number."""
    config = ctx.config
    rows = trust_rows(store, config)
    by_benchmark = [
        _table(name, {arm: found[name] for arm, found in rows.items() if name in found}, config)
        for name in config.benchmarks
    ]
    by_tag = [_table(f"Tag: {tag}", _tagged(rows, tag), config) for tag in get_args(TrustTag)]
    benchmark_tables = [table for table in by_benchmark if table is not None]
    if not benchmark_tables:  # then no tag has a number either
        return Markup("")
    return render_template(
        "trust.html.j2",
        benchmark_tables=benchmark_tables,
        tag_tables=[table for table in by_tag if table is not None],
        level=interval_level(config),
        small_n=SMALL_N,
    )


def _tagged(rows: Mapping[str, Mapping[str, ProbeTable]], tag: str) -> dict[str, ProbeTable]:
    """Return the rows with a tag of each arm that covers a benchmark with such rows."""
    benchmarks = {
        benchmark
        for found in rows.values()
        for benchmark, table in found.items()
        if any(tag in row.trust_tags for row in table)
    }
    return {
        arm: [row for table in found.values() for row in table if tag in row.trust_tags]
        for arm, found in rows.items()
        if benchmarks & found.keys()
    }


def _table(caption: str, arms: Mapping[str, ProbeTable], config: RunConfig) -> Table | None:
    """Return the table with a row for each arm and the columns that have a number, if any."""
    found = {
        arm: estimates(rows, list(_COLUMNS), alpha=config.goalpost.alpha, seed=config.seed)
        for arm, rows in arms.items()
    }
    shown = [metric for metric in _COLUMNS if any(one[metric] for one in found.values())]
    if not shown:
        return None
    return Table(
        caption,
        ["Arm", *(_COLUMNS[metric] for metric in shown)],
        [[arm, *(estimate_cell(one[metric]) for metric in shown)] for arm, one in found.items()],
    )
