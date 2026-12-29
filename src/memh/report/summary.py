"""What the tabs of the report show, as one JSON object; None stands for no data.

`summary_numbers` has the numbers of the arms, `summary_disagreements` the questions with traces.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC
from pathlib import Path
from typing import Any

from memh.config import ExternalArm
from memh.report.context import ReportContext, is_judged
from memh.report.differences import changed_datasets, setting_differences
from memh.report.export import page_tables
from memh.report.summary_disagreements import disagreements
from memh.report.summary_numbers import RunTables, matrix, metric_id, numbers, types
from memh.scoring.attempts import attempt_counts
from memh.scoring.verdict import MetricResult, Verdict, stored_verdicts
from memh.sizes import SIZED
from memh.store import ResultStore
from memh.timing import NEVER_JUDGED, Timings
from memh.ui.live import LiveRun, common_size

# The tables of the store that the context of a run and `summary` read.
TABLES = (
    "runs",
    "instances",
    "probes",
    "attempts",
    "internalizations",
    "judgments",
    "usage_background",
    "env_native_scores",
    "judge_validations",
    "verdicts",
)


def summary(store: ResultStore, ctx: ReportContext, *, with_tables: bool = True) -> dict[str, Any]:
    """Return all that the tabs of the report show, ready for `json.dumps`; build nothing.

    `with_tables` adds those of the stored report, which is not read without it.
    """
    config = ctx.config
    tables = RunTables.load(store, config)
    benchmarks = [name for name in config.benchmarks if tables.arms_of(name)]
    external = {arm.name for arm in config.arms if isinstance(arm, ExternalArm)}
    judged = is_judged(store)
    return {
        "run": _run(store, ctx, judged),
        "arms": tables.arms,
        "external": [arm for arm in tables.arms if arm in external],
        "benchmarks": [_benchmark(name, len(tables.probes(name))) for name in benchmarks],
        "verdicts": [_verdict(one, config.goalpost.alpha) for one in stored_verdicts(store)],
        "numbers": numbers(store, config, tables, tables.arms),
        "matrix": matrix(config, tables, benchmarks),
        "types": types(tables, benchmarks),
        "disagreements": disagreements(store, ctx.run_dir, tables, benchmarks),
        "judge": _judge(store, benchmarks, judged),
        "compare": _compare(ctx, tables.arms),
        "tables": _tables(ctx.run_dir) if with_tables else None,
    }


def _run(store: ResultStore, ctx: ReportContext, judged: bool) -> dict[str, Any]:
    config = ctx.config
    progress = _progress(ctx.run_dir)
    return {
        "id": ctx.run_id,
        "name": config.run_name,
        "state": progress.get("state"),
        "size": common_size({name: one.get("size") for name, one in config.benchmarks.items()}),
        "started": ctx.created_at.replace(tzinfo=UTC).isoformat(),
        "took_s": progress.get("elapsed_s"),
        "share": progress.get("share"),
        "agent": config.models.agent.model,
        "judge": config.models.judge.model,
        "seed": config.seed,
        "repeats": config.repeats,
        "judging": config.judging if judged else None,
        "version": ctx.harness_version,
        "at": str(ctx.run_dir),
        "errors": sum(one.errors for one in attempt_counts(store).values()),
        "notes": [note for name in config.benchmarks for note in ctx.notes.get(name, [])],
    }


def _progress(run_dir: Path) -> Mapping[str, Any]:
    """Return what the events say of the run; nothing for a run without them."""
    live = LiveRun(run_dir, Timings.load(run_dir.parent))
    live.refresh()
    state = live.state()
    return {} if state is None else state["run"]


def _benchmark(name: str, questions: int) -> dict[str, Any]:
    sized = SIZED.get(name)
    return {
        "id": name,
        "name": name if sized is None else sized.name,
        "unit": "questions" if sized is None else sized.unit,
        "questions": questions,
    }


def _verdict(verdict: Verdict, alpha: float) -> dict[str, Any]:
    """Return a verdict without the reasons about one metric, because its row says the same."""
    about_a_metric = tuple(f"{result.metric} " for result in verdict.results)
    return {
        "arm": verdict.arm,
        "outcome": verdict.outcome,
        "reasons": [one for one in verdict.reasons if not one.startswith(about_a_metric)],
        "level": round(1 - alpha, 6),  # of the intervals in the rows
        "rows": [_verdict_row(result) for result in verdict.results],
    }


def _verdict_row(result: MetricResult) -> dict[str, Any]:
    """Return the comparison over all benchmarks; without one the numbers are None."""
    one = result.comparison
    return {
        "metric": metric_id(result.metric),
        "value": None if one is None else one.a,
        "base": None if one is None else one.b,
        "base_arm": result.baseline,
        "difference": None if one is None else one.delta,
        "low": None if one is None else one.ci_low,
        "high": None if one is None else one.ci_high,
        "better": one is not None and one.better,
        "worse": one is not None and one.worse,
    }


def _judge(store: ResultStore, benchmarks: Sequence[str], judged: bool) -> list[dict[str, Any]]:
    """Return how the check of the judge ended for each benchmark, None where there was none.

    In a run that was not judged only the stored checks and the benchmarks without a judge count.
    """
    stored = {row["benchmark"]: row for row in store.query("SELECT * FROM judge_validations")}
    return [
        _check(name, stored.get(name))
        for name in benchmarks
        if judged or name in stored or name in NEVER_JUDGED
    ]


def _check(benchmark: str, row: Mapping[str, Any] | None) -> dict[str, Any]:
    by_rule = benchmark in NEVER_JUDGED  # the check is stored there too, as one that was not run
    if by_rule or row is None:
        return {
            "benchmark": benchmark,
            "status": "by_rule" if by_rule else None,
            "false_accept": None,
            "false_reject": None,
            "reason": None,
        }
    return {
        "benchmark": benchmark,
        "status": row["status"],
        "false_accept": _rate(row["false_accepts"], row["n_near_miss"]),
        "false_reject": _rate(row["false_rejects"], row["n_gold"]),
        "reason": row["reason"] or None,
    }


def _rate(wrong: int, n: int) -> float | None:
    return wrong / n if n else None


def _compare(ctx: ReportContext, arms: Sequence[str]) -> dict[str, Any] | None:
    """Return the numbers of the other run for the arms that both have, and what else differs."""
    if ctx.compare is None:
        return None
    store, other = ctx.compare.store, ctx.compare.ctx
    tables = RunTables.load(store, other.config)
    shared = [arm for arm in arms if arm in tables.arms]
    return {
        "run": other.run_id,
        "name": other.config.run_name,
        "numbers": numbers(store, other.config, tables, shared),
        "differences": _differences(ctx, other),
    }


def _differences(this: ReportContext, other: ReportContext) -> list[str]:
    """Return a text for each entry that the compare panel lists."""
    texts = [
        f"{name}: {mine}, compared with {its}"
        for name, mine, its in setting_differences(this, other)
    ]
    datasets = changed_datasets(this, other)
    return [*texts, f"Datasets with other content: {', '.join(datasets)}"] if datasets else texts


def _tables(run_dir: Path) -> list[dict[str, Any]] | None:
    """Return the tables of the built report, None if it was not built."""
    try:
        page = (run_dir / "report.html").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return [
        {"section": table.section, "caption": table.caption, "rows": table.rows}
        for table in page_tables(page)
    ]
