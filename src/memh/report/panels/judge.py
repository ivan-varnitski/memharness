"""How often the judge was wrong on answers of known truth, and how often people agreed with it."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from markupsafe import Markup

from memh.config import RunConfig
from memh.judge.audit import Agreement, agreement
from memh.report.context import (
    NO_DATA,
    ReportContext,
    Table,
    is_judged,
    percent,
    render_template,
    trust_benchmarks,
)
from memh.scoring.verdict import judge_problems
from memh.store import ResultStore

_HEADER = ["Benchmark", "Judge", "Result", "False accepts", "False rejects", "Reason"]
_AGREEMENT_HEADER = ["Benchmark", "Labelled", "Agreed", "Agreement"]

_LABELS = "SELECT count(*) AS n FROM human_labels"

# Benchmarks with an answer, or where every attempt failed. An attempt without an answer and without
# an error, such as a day of PM-Bench, needs no judge, and neither does a failed one beside it.
_WITH_RESULTS = """
SELECT a.benchmark
FROM attempts a
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
WHERE i.protocol = 'trust' AND a.error IS DISTINCT FROM 'planned'
GROUP BY a.benchmark
HAVING count(a.answer_json) > 0 OR count(a.error) = count(*)
"""


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render the validations and the human agreement, or nothing if nothing was judged."""
    config = ctx.config
    validations = {row["benchmark"]: row for row in store.query("SELECT * FROM judge_validations")}
    has_labels = int(store.query(_LABELS)[0]["n"]) > 0
    if not validations and not has_labels and not is_judged(store):
        return Markup("")
    with_results = {row["benchmark"] for row in store.query(_WITH_RESULTS)}
    limits = config.judge_validation
    return render_template(
        "judge.html.j2",
        withheld=bool(judge_problems(store)),
        not_validated=[
            name
            for name in trust_benchmarks(config)
            if name in with_results and name not in validations
        ],
        max_false_accept=percent(limits.max_false_accept),
        max_false_reject=percent(limits.max_false_reject),
        validations=_validation_table(validations, config) if validations else None,
        agreement=_agreement_table(store, config),
        has_labels=has_labels,
    )


def _in_config_order(names: Collection[str], config: RunConfig) -> list[str]:
    """Return the names in config order, then those that the config does not have."""
    known = [name for name in config.benchmarks if name in names]
    return known + sorted(set(names) - set(known))


def _validation_table(validations: dict[str, dict[str, Any]], config: RunConfig) -> Table:
    rows = [validations[name] for name in _in_config_order(validations, config)]
    return Table(
        "Judge validation",
        _HEADER,
        [
            [
                row["benchmark"],
                row["judge_model"],
                row["status"].replace("_", " "),
                _rate(row["false_accepts"], row["n_near_miss"]),
                _rate(row["false_rejects"], row["n_gold"]),
                row["reason"] or NO_DATA,
            ]
            for row in rows
        ],
    )


def _rate(wrong: int, n: int) -> str:
    """Show the share of the items as "4.5% of 200", and an en dash without items."""
    return f"{percent(wrong / n)} of {n}" if n else NO_DATA


def _agreement_table(store: ResultStore, config: RunConfig) -> Table | None:
    """Return the table with a total if there are several benchmarks; None without any label."""
    found = agreement(store)
    names = _in_config_order(found.by_benchmark, config)
    if not names:
        return None
    rows = [_agreement_row(name, found.by_benchmark[name]) for name in names]
    if len(names) > 1:
        rows.append(_agreement_row("All", found.overall))
    return Table("Human agreement", _AGREEMENT_HEADER, rows)


def _agreement_row(name: str, one: Agreement) -> list[Any]:
    return [name, str(one.labelled), str(one.agreed), percent(one.rate)]
