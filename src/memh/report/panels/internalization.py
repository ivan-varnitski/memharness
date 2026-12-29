"""What filling the memory of every arm cost, by benchmark and by model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from markupsafe import Markup

from memh.benchmarks.base import adapter_names, get_adapter
from memh.config import arm_name
from memh.models.prices import PriceError, PriceTable
from memh.report.context import (
    NO_DATA,
    ReportContext,
    Table,
    TableCell,
    covers,
    number,
    render_template,
    trust_benchmarks,
)
from memh.scoring.internalization import InternalizationCost, ModelUse, internalization_costs
from memh.store import ResultStore

_UNKNOWN = "unknown"

# The benchmarks whose memories were copied at TTA offsets, before the measured waiting.
_OFFSETS = "SELECT DISTINCT benchmark FROM tta_snapshots"

_HEADER = ["Arm", "Instances", "Agent tokens", "Background tokens", "Cost"]
_HEADER += ["Filling (s)", "Waiting (s)", "Longest wait (s)"]
_HEADER += ["Still pending", "Sources out of steps"]

_MODEL_HEADER = ["Benchmark", "Arm", "Model", "Used by"]
_MODEL_HEADER += ["Tokens in", "Tokens out", "GPU-seconds", "Cost"]

# The costs by arm; None where an arm that covers the benchmark has no data.
_ByArm = Mapping[str, InternalizationCost | None]


def render(store: ResultStore, ctx: ReportContext) -> Markup:
    """Render a table for each benchmark and one by model, or nothing without any data."""
    config = ctx.config
    benchmarks = trust_benchmarks(config)
    prices, problem = _prices(config.prices)
    found = {
        (arm_name(arm), cost.benchmark): cost
        for arm in config.arms
        for cost in internalization_costs(
            store, arm_name(arm), agent_model=config.models.agent.model, prices=prices
        )
    }
    by_benchmark: dict[str, _ByArm] = {
        benchmark: {
            arm_name(arm): found.get((arm_name(arm), benchmark))
            for arm in config.arms
            if covers(arm, benchmark)
        }
        for benchmark in benchmarks
    }
    known = [cost for arms in by_benchmark.values() for cost in arms.values() if cost is not None]
    if not known:
        return Markup("")
    has_prices = prices is not None
    model_rows = [row for cost in known for row in _model_rows(cost)]
    return render_template(
        "internalization.html.j2",
        price_problem=problem,
        tables=[_table(name, arms, has_prices) for name, arms in by_benchmark.items()],
        by_model=Table("By model", _MODEL_HEADER, model_rows) if model_rows else None,
        with_pmbench="pmbench" in benchmarks,
        with_environment=any(map(_is_environment, benchmarks)),
        with_offsets=any(row["benchmark"] in benchmarks for row in store.query(_OFFSETS)),
    )


def _prices(path: Path | None) -> tuple[PriceTable | None, Literal["missing", "unusable"] | None]:
    """Read the prices, or say why there are none; a `PriceError` would show the path."""
    if path is None:
        return None, "missing"
    try:
        return PriceTable.load(path), None
    except PriceError:
        return None, "unusable"


def _table(benchmark: str, arms: _ByArm, has_prices: bool) -> Table:
    return Table(
        benchmark, _HEADER, [[arm, *_cells(cost, has_prices)] for arm, cost in arms.items()]
    )


def _cells(cost: InternalizationCost | None, has_prices: bool) -> list[str]:
    """The cells after the arm."""
    if cost is None:
        return [NO_DATA] * (len(_HEADER) - 1)
    used = [use for use in (cost.agent, *cost.background) if _is_used(use)]
    return [
        str(cost.instances),
        str(_tokens([cost.agent])),
        str(_tokens(cost.background)),
        # Without prices no cost is shown, not even that of an arm that used nothing.
        _money(_total(used)) if has_prices else _UNKNOWN,
        number(cost.wall_s),
        number(cost.quiesce_s),
        number(cost.quiesce_max_s),
        str(cost.pending),
        str(cost.exhausted_sources),
    ]


def _model_rows(cost: InternalizationCost) -> list[list[str | TableCell]]:
    """A row for each model that was used, the agent's first."""
    users = [("agent", cost.agent), *(("memory system", use) for use in cost.background)]
    return [
        [
            cost.benchmark,
            cost.arm,
            use.model,
            user,
            str(use.tokens_in),
            str(use.tokens_out),
            number(use.gpu_s),
            _money(use.cost_usd),
        ]
        for user, use in users
        if _is_used(use)
    ]


def _is_used(use: ModelUse) -> bool:
    return bool(use.tokens_in or use.tokens_out or use.gpu_s or use.calls)


def _is_environment(benchmark: str) -> bool:
    """Say whether its instances are environments; an unknown benchmark counts as none."""
    return benchmark in adapter_names() and get_adapter(benchmark).kind == "env"


def _tokens(uses: Sequence[ModelUse]) -> int:
    return sum(use.tokens_in + use.tokens_out for use in uses)


def _total(uses: Sequence[ModelUse]) -> float | None:
    """Return the sum of the costs, None if one is not known: the rest alone would mislead."""
    costs = [use.cost_usd for use in uses if use.cost_usd is not None]
    return sum(costs) if len(costs) == len(uses) else None


def _money(usd: float | None) -> str:
    if usd is None:
        return _UNKNOWN
    return "<$0.01" if 0 < usd < 0.01 else f"${usd:.2f}"
