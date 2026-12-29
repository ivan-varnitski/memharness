"""The estimate of a dry run: the tokens and the cost of the models a run would call."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from memh.models.prices import PriceTable
from memh.schema import UsageRecord

# Rough assumptions, not measurements of the run at hand. They come from the first live run:
# seven LongMemEval S questions on `folder-raw`.

# One attempt of the agent, all its model calls together.
ATTEMPT_TOKENS_IN = 21_000
ATTEMPT_TOKENS_OUT = 500
# One source given to an agent that curates: each call reads the prompt, the tools and the source.
CURATION_CALLS = 3
CURATION_PROMPT_TOKENS = 1_500  # per call, without the source
CURATION_TOKENS_OUT = 600  # all calls together
# One judgment. One per attempt is an upper bound: some environments are not judged.
JUDGMENT_TOKENS_IN = 1_500
JUDGMENT_TOKENS_OUT = 150

_NOT_COUNTED = (
    "not in the estimate: judge validation, time-to-answerable, "
    "and what memory systems spend themselves"
)


@dataclass(frozen=True)
class Estimate:
    """What one model is expected to use; `cost_usd` is None if it is not known."""

    model: str
    role: str
    tokens_in: int
    tokens_out: int
    cost_usd: float | None


def estimate(
    *,
    agent: str,
    judge: str | None,
    attempts: int,
    curated_sources: int,
    curated_tokens: int,
    prices: PriceTable | None,
    native_judgments: int = 0,
) -> list[Estimate]:
    """Estimate the use of the agent model and, unless it is None, of the judge model.

    `curated_sources` and `curated_tokens` count the sources, and their tokens, that a job gives
    to an agent that curates; they are summed over the jobs. `native_judgments` counts the judge
    calls besides the one for each attempt.
    """
    curation_in = CURATION_CALLS * (CURATION_PROMPT_TOKENS * curated_sources + curated_tokens)
    estimates = [
        _priced(
            agent,
            "agent",
            attempts * ATTEMPT_TOKENS_IN + curation_in,
            attempts * ATTEMPT_TOKENS_OUT + curated_sources * CURATION_TOKENS_OUT,
            prices,
        )
    ]
    if judge is not None:
        judgments = attempts + native_judgments
        tokens_in, tokens_out = judgments * JUDGMENT_TOKENS_IN, judgments * JUDGMENT_TOKENS_OUT
        estimates.append(_priced(judge, "judge", tokens_in, tokens_out, prices))
    return estimates


def estimate_lines(estimates: Sequence[Estimate]) -> list[str]:
    """The estimate as text: one line per model, the total, and what is left out."""
    lines = [
        f"estimate {one.role} {one.model}: tokens in {one.tokens_in:,}, "
        f"out {one.tokens_out:,}, cost {_dollars(one.cost_usd)}"
        for one in estimates
    ]
    costs = [one.cost_usd for one in estimates if one.cost_usd is not None]
    unpriced = [one.model for one in estimates if one.cost_usd is None]
    total = f"n/a (no price for {', '.join(unpriced)})" if unpriced else _dollars(sum(costs))
    return [*lines, f"estimated cost: {total}", _NOT_COUNTED]


def _priced(
    model: str, role: str, tokens_in: int, tokens_out: int, prices: PriceTable | None
) -> Estimate:
    cost = None
    if prices is not None:
        # No GPU-seconds: tokens say nothing about them, so such a price gives no cost.
        usage = UsageRecord(
            model=model, tokens_in=tokens_in, tokens_out=tokens_out, calls=0, wall_s=0.0
        )
        cost = prices.cost_usd(usage)
    return Estimate(model, role, tokens_in, tokens_out, cost)


def _dollars(cost: float | None) -> str:
    if cost is None:
        return "n/a"
    return "<$0.01" if 0 < cost < 0.01 else f"${cost:,.2f}"
