"""The accuracy of every arm by category within each benchmark, with its interval."""

from __future__ import annotations

from collections.abc import Mapping

from markupsafe import Markup

from memh.config import RunConfig
from memh.report.context import (
    SMALL_N,
    ReportContext,
    Table,
    TableCell,
    estimate_cell,
    interval_level,
    render_template,
    trust_rows,
)
from memh.scoring.intervals import accuracy_estimate
from memh.scoring.table import ProbeTable
from memh.store import ResultStore


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render a table for each benchmark with several categories, or nothing without any."""
    config = ctx.config
    rows = trust_rows(store, config)
    found = [
        _table(name, {arm: tables[name] for arm, tables in rows.items() if name in tables}, config)
        for name in config.benchmarks
    ]
    tables = [table for table in found if table is not None]
    if not tables:
        return Markup("")
    return render_template(
        "categories.html.j2", tables=tables, level=interval_level(config), small_n=SMALL_N
    )


def _table(benchmark: str, arms: Mapping[str, ProbeTable], config: RunConfig) -> Table | None:
    """Return the table with a column for each arm; None without several categories or a number."""
    categories = sorted({row.category for rows in arms.values() for row in rows})
    if len(categories) < 2:
        return None
    estimates = [
        [
            accuracy_estimate(
                [row for row in rows if row.category == category],
                alpha=config.goalpost.alpha,
                seed=config.seed,
            )
            for rows in arms.values()
        ]
        for category in categories
    ]
    if not any(one for line in estimates for one in line):
        return None
    cells: list[list[str | TableCell]] = [
        [category, *map(estimate_cell, line)]
        for category, line in zip(categories, estimates, strict=True)
    ]
    return Table(benchmark, ["Category", *arms], cells)
