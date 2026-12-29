"""What filling the memory of an arm cost: tokens, money and time, before any probe is asked."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from memh.models.prices import PriceTable
from memh.schema import UsageRecord
from memh.store import ResultStore

# A native instance receives the same sources again, so only trust instances count.
# In an environment, whose rows have no snapshot, every position is a repeat with its own memory,
# so each of them is the last state of one.
_ROWS = """
SELECT n.*,
    n.snapshot_path = ''
        OR n.position = max(n.position) OVER (PARTITION BY n.benchmark, n.instance_id) AS is_last
FROM internalizations n
JOIN instances i ON i.benchmark = n.benchmark AND i.instance_id = n.instance_id
WHERE n.arm = ? AND i.protocol = 'trust'
"""

_TOTALS = f"""
SELECT benchmark,
    count(DISTINCT instance_id) AS instances,
    sum(tokens_in) AS tokens_in,
    sum(tokens_out) AS tokens_out,
    sum(wall_ms) / 1000 AS wall_s,
    sum(quiesce_ms) / 1000 AS quiesce_s,
    max(quiesce_ms) / 1000 AS quiesce_max_s,
    sum(CASE WHEN is_last THEN pending ELSE 0 END) AS pending,
    sum(exhausted_sources) AS exhausted_sources
FROM ({_ROWS})
GROUP BY benchmark
ORDER BY benchmark
"""

_BACKGROUND = """
SELECT u.benchmark, u.model,
    sum(u.tokens_in) AS tokens_in,
    sum(u.tokens_out) AS tokens_out,
    sum(u.gpu_s) AS gpu_s,
    sum(u.calls) AS calls,
    count(*) = count(u.gpu_s) AS gpu_s_complete
FROM usage_background u
JOIN instances i ON i.benchmark = u.benchmark AND i.instance_id = u.instance_id
WHERE u.arm = ? AND u.phase = 'internalize' AND i.protocol = 'trust'
GROUP BY u.benchmark, u.model
ORDER BY u.benchmark, u.model
"""


class ModelUse(BaseModel):
    """What one model did in total, and its cost if that is known."""

    model_config = ConfigDict(frozen=True)

    model: str
    tokens_in: int
    tokens_out: int
    gpu_s: float | None  # the sum of the known values, None without any
    calls: int  # 0 for the agent, whose calls are not recorded
    cost_usd: float | None  # None if it is not known, never 0 for that


class InternalizationCost(BaseModel):
    """What filling the memory of one arm took in one benchmark."""

    model_config = ConfigDict(frozen=True)

    benchmark: str
    arm: str
    instances: int
    agent: ModelUse
    background: list[ModelUse]  # the models of the memory system, by name
    wall_s: float
    quiesce_s: float
    quiesce_max_s: float  # the longest wait after one group of sources
    pending: int  # still open at the end, over all memories
    exhausted_sources: int  # sources whose step budget ran out


def internalization_costs(
    store: ResultStore, arm: str, *, agent_model: str, prices: PriceTable | None
) -> list[InternalizationCost]:
    """Return what filling the memory of *arm* took in each benchmark, sorted by benchmark."""
    background: dict[str, list[ModelUse]] = {}
    for row in store.query(_BACKGROUND, [arm]):
        background.setdefault(row["benchmark"], []).append(_background_use(row, prices))
    return [
        InternalizationCost(
            benchmark=row["benchmark"],
            arm=arm,
            instances=row["instances"],
            agent=_agent_use(agent_model, row["tokens_in"], row["tokens_out"], prices),
            background=background.get(row["benchmark"], []),
            wall_s=row["wall_s"],
            quiesce_s=row["quiesce_s"],
            quiesce_max_s=row["quiesce_max_s"],
            pending=row["pending"],
            exhausted_sources=row["exhausted_sources"],
        )
        for row in store.query(_TOTALS, [arm])
    ]


def _agent_use(model: str, tokens_in: int, tokens_out: int, prices: PriceTable | None) -> ModelUse:
    unused = tokens_in == 0 and tokens_out == 0
    return ModelUse(
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        gpu_s=None,
        calls=0,
        cost_usd=0.0 if unused else _cost(prices, model, tokens_in, tokens_out, None),
    )


def _background_use(row: dict[str, Any], prices: PriceTable | None) -> ModelUse:
    model, tokens_in, tokens_out = row["model"], row["tokens_in"], row["tokens_out"]
    # A sum that lacks a value would price only a part of the work.
    whole_gpu_s = row["gpu_s"] if row["gpu_s_complete"] else None
    return ModelUse(
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        gpu_s=row["gpu_s"],
        calls=row["calls"],
        cost_usd=_cost(prices, model, tokens_in, tokens_out, whole_gpu_s),
    )


def _cost(
    prices: PriceTable | None, model: str, tokens_in: int, tokens_out: int, gpu_s: float | None
) -> float | None:
    if prices is None:
        return None
    # The number of calls and their time have no price.
    usage = UsageRecord(
        model=model, tokens_in=tokens_in, tokens_out=tokens_out, calls=0, wall_s=0, gpu_s=gpu_s
    )
    return prices.cost_usd(usage)
