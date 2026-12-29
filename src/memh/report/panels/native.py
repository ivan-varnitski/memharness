"""The published metrics of each benchmark, labelled with what they can be compared with."""

from __future__ import annotations

from dataclasses import dataclass, replace

from markupsafe import Markup

from memh.config import RunConfig, arm_name
from memh.report.context import (
    SMALL_N,
    ReportContext,
    Table,
    TableCell,
    covers,
    estimate_cell,
    interval_level,
    render_template,
)
from memh.scoring.intervals import Estimate, estimates
from memh.scoring.native import NATIVE_TABLES, NativeScoreRows, NativeTable
from memh.scoring.table import Cell
from memh.store import ResultStore


@dataclass(frozen=True)
class _Shown:
    """A table as shown, with the text around it."""

    benchmark: str
    label: str
    table: Table
    judges: list[str]


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render the tables of each benchmark in config order, or nothing without any table."""
    config = ctx.config
    found = [
        _shown(store, table, config)
        for benchmark in config.benchmarks
        for table in NATIVE_TABLES
        if table.benchmark == benchmark
    ]
    tables = [one for one in found if one is not None]
    if not tables:
        return Markup("")
    return render_template(
        "native.html.j2",
        tables=tables,
        level=interval_level(config),
        small_n=SMALL_N,
        by_instance=any(one.benchmark == "memtrack" for one in tables),
    )


def _shown(store: ResultStore, native: NativeTable, config: RunConfig) -> _Shown | None:
    """Return the table with the columns that have a number, or None if it has nothing to say."""
    arms = [arm_name(arm) for arm in config.arms if covers(arm, native.benchmark)]
    found = {arm: _estimates(store, native, arm, config) for arm in arms}
    metrics = [metric for metric in native.metrics if any(one[metric] for one in found.values())]
    header = ["Arm", *(native.metrics[metric] for metric in metrics)]
    rows: list[list[str | TableCell]] = [
        [arm, *(estimate_cell(one[metric]) for metric in metrics)] for arm, one in found.items()
    ]
    judges: set[str] = set()
    unscored: list[int] = []
    if isinstance(native.rows, NativeScoreRows):
        header.append("Not scored")
        for arm, row in zip(arms, rows, strict=True):
            unscored.append(native.rows.unscored(store, arm))
            row.append(str(unscored[-1]))
            judges |= native.rows.judges(store, arm)
    if not metrics and not any(unscored):
        return None
    caption = f"{native.benchmark}: {native.title}"
    return _Shown(native.benchmark, native.label, Table(caption, header, rows), sorted(judges))


def _estimates(
    store: ResultStore, native: NativeTable, arm: str, config: RunConfig
) -> dict[str, Estimate | None]:
    """Return the estimate of each metric of the table; one that no row of the arm has is None."""
    empty = dict.fromkeys(native.metrics, Cell(0.0, 0.0))
    rows = [replace(row, cells=empty | row.cells) for row in native.rows(store, arm)]
    return estimates(rows, list(native.metrics), alpha=config.goalpost.alpha, seed=config.seed)
