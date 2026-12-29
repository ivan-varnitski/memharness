"""The numbers of the summary: of every arm, by benchmark, and by type of question."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from memh.config import RunConfig
from memh.report.context import efficiency_rows, trust_rows
from memh.scoring.efficiency import MEDIAN_METRICS, from_memory, median, quartiles
from memh.scoring.internalization import internalization_costs
from memh.scoring.intervals import estimates
from memh.scoring.table import ProbeTable, value
from memh.sizes import ordered_types, type_name
from memh.store import ResultStore

_SHARES = (
    "accuracy",
    "false_statement_rate",
    "contradiction_surfacing",
    "abstention_f1",
    "citation_precision",
    "citation_recall",
)
# Name of a median in the goalpost -> ID for the page.
_MEDIAN_IDS = {"agent_tokens_total_median": "tokens", "turns_median": "turns"}
# ID of a median for the page -> name of its cell.
_MEDIANS = {_MEDIAN_IDS[name]: cell for name, cell in MEDIAN_METRICS.items()}
_METRICS = (*_SHARES, *_MEDIANS, "from_memory", "reading_tokens", "reading_time")


def metric_id(metric: str) -> str:
    """Return the ID by which the page knows a metric of the goalpost."""
    return _MEDIAN_IDS.get(metric, metric)


@dataclass(frozen=True)
class RunTables:
    """The rows of every probe by arm and benchmark, in config order, only where there are any.

    Where nothing was judged the trust table is empty.
    """

    trust: dict[str, dict[str, ProbeTable]]
    efficiency: dict[str, dict[str, ProbeTable]]

    @classmethod
    def load(cls, store: ResultStore, config: RunConfig) -> RunTables:
        """Read the rows of all exam attempts on `trust` instances that ended without an error."""
        efficiency = {
            arm: {benchmark: rows for benchmark, rows in found.items() if rows}
            for arm, found in efficiency_rows(store, config).items()
        }
        efficiency = {arm: found for arm, found in efficiency.items() if found}
        trust = trust_rows(store, config)
        return cls(
            trust={
                arm: {benchmark: trust[arm][benchmark] for benchmark in found}
                for arm, found in efficiency.items()
            },
            efficiency=efficiency,
        )

    @property
    def arms(self) -> list[str]:
        """The arms with data."""
        return list(self.efficiency)

    def arms_of(self, benchmark: str) -> list[str]:
        """Return the arms with data in a benchmark."""
        return [arm for arm, found in self.efficiency.items() if benchmark in found]

    def probes(self, benchmark: str) -> dict[str, str]:
        """Return the category of each probe that an arm answered, by its ID."""
        return {
            row.probe_id: row.category
            for found in self.efficiency.values()
            for row in found.get(benchmark, [])
        }


def numbers(
    store: ResultStore, config: RunConfig, tables: RunTables, arms: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Return every metric of some arms over all benchmarks, each of which weighs the same."""
    found = {arm: _numbers_of(store, config, tables, arm) for arm in arms}
    return {metric: {arm: found[arm][metric] for arm in arms} for metric in _METRICS}


def _numbers_of(
    store: ResultStore, config: RunConfig, tables: RunTables, arm: str
) -> dict[str, dict[str, float | None]]:
    judged = [row for rows in tables.trust[arm].values() for row in rows]
    answered = tables.efficiency[arm].values()
    tokens, seconds = _reading(store, config, arm)
    return {
        **_shares(judged, _SHARES, config),
        **{metric: _number(_mean_median(answered, cell)) for metric, cell in _MEDIANS.items()},
        "from_memory": _number(from_memory(row for rows in answered for row in rows)),
        "reading_tokens": _number(tokens),
        "reading_time": _number(seconds),
    }


def _number(
    value: float | None, low: float | None = None, high: float | None = None
) -> dict[str, float | None]:
    return {"value": value, "low": low, "high": high}


def _shares(
    rows: ProbeTable, metrics: Sequence[str], config: RunConfig
) -> dict[str, dict[str, float | None]]:
    """Return shares with their intervals, as the trust panel computes them."""
    found = estimates(rows, metrics, alpha=config.goalpost.alpha, seed=config.seed)
    return {
        metric: _number(None) if one is None else _number(one.value, one.low, one.high)
        for metric, one in found.items()
    }


def _mean_median(tables: Iterable[ProbeTable], cell: str) -> float | None:
    """Return the mean over the benchmarks of their medians."""
    found = [one for one in (median(rows, cell) for rows in tables) if one is not None]
    return fmean(found) if found else None


def _reading(store: ResultStore, config: RunConfig, arm: str) -> tuple[int | None, float | None]:
    """Return the tokens and the seconds in which the agent read; None twice if it never did."""
    costs = internalization_costs(store, arm, agent_model=config.models.agent.model, prices=None)
    tokens = sum(cost.agent.tokens_in + cost.agent.tokens_out for cost in costs)
    return (tokens, sum(cost.wall_s for cost in costs)) if tokens else (None, None)


def matrix(config: RunConfig, tables: RunTables, benchmarks: Sequence[str]) -> list[dict[str, Any]]:
    """Return accuracy, tokens and turns of every arm in each benchmark it has data in."""
    entries = []
    for benchmark in benchmarks:
        by_arm = {
            arm: _cells(config, tables.trust[arm][benchmark], tables.efficiency[arm][benchmark])
            for arm in tables.arms_of(benchmark)
        }
        entries += [
            {"benchmark": benchmark, "metric": metric, "arm": arm, **cells[metric]}
            for metric in ("accuracy", *_MEDIANS)
            for arm, cells in by_arm.items()
        ]
    return entries


def _cells(
    config: RunConfig, judged: ProbeTable, answered: ProbeTable
) -> dict[str, dict[str, float | None]]:
    """Return accuracy with its interval, and the medians with the quartiles over the probes."""
    spreads = {
        metric: _number(
            median(answered, cell), *quartiles([row.cells[cell].num for row in answered])
        )
        for metric, cell in _MEDIANS.items()
    }
    return _shares(judged, ["accuracy"], config) | spreads


def types(tables: RunTables, benchmarks: Sequence[str]) -> list[dict[str, Any]]:
    """Return the accuracy of every arm by type of question, for each benchmark."""
    return [
        {"benchmark": benchmark, "rows": _type_rows(tables, benchmark)} for benchmark in benchmarks
    ]


def _type_rows(tables: RunTables, benchmark: str) -> list[dict[str, Any]]:
    probes: dict[str, int] = defaultdict(int)
    for category in tables.probes(benchmark).values():
        probes[type_name(benchmark, category)] += 1
    judged: dict[tuple[str, str], ProbeTable] = defaultdict(list)
    for arm, found in tables.trust.items():
        for row in found.get(benchmark, []):
            judged[type_name(benchmark, row.category), arm].append(row)
    return [
        {
            "name": name,
            "n": probes[name],
            "values": {arm: value(judged[name, arm], "accuracy") for arm in tables.arms},
        }
        for name in ordered_types(benchmark, probes)
    ]
