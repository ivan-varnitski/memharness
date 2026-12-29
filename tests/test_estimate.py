"""Tests for memh.estimate: the judge calls besides one for each attempt."""

from pathlib import Path

import pytest

from memh.estimate import Estimate, estimate
from memh.models.prices import PriceTable

# One judgment is 1,500 tokens in and 150 out; one attempt 21,000 and 500.


def estimated(
    judge: str | None, attempts: int, prices: PriceTable | None = None, **more: int
) -> list[Estimate]:
    return estimate(
        agent="a",
        judge=judge,
        attempts=attempts,
        curated_sources=0,
        curated_tokens=0,
        prices=prices,
        **more,
    )


@pytest.mark.parametrize(
    ("attempts", "native", "tokens_in", "tokens_out"),
    [
        (6, 9, 22_500, 2_250),  # 15 judgments
        (24, 32, 84_000, 8_400),  # 56
        (10, 1, 16_500, 1_650),  # 11
        (0, 4, 6_000, 600),
        (7, 0, 10_500, 1_050),
    ],
)
def test_native_judgments_add_to_the_judge_only(
    attempts: int, native: int, tokens_in: int, tokens_out: int
) -> None:
    agent, judge = estimated("j", attempts, native_judgments=native)

    assert (judge.role, judge.model) == ("judge", "j")
    assert (judge.tokens_in, judge.tokens_out) == (tokens_in, tokens_out)
    assert (agent.tokens_in, agent.tokens_out) == (attempts * 21_000, attempts * 500)


def test_the_cost_counts_the_native_judgments(tmp_path: Path) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text("models:\n  j: {input: 2.0, output: 8.0}\n", encoding="utf-8")

    _, judge = estimated("j", 24, PriceTable.load(path), native_judgments=32)

    # 84,000 x 2/1e6 + 8,400 x 8/1e6 = 0.168 + 0.0672
    assert judge.cost_usd == pytest.approx(0.2352)


def test_without_a_judge_native_judgments_have_no_effect() -> None:
    found = estimated(None, 6, native_judgments=9)

    assert found == estimated(None, 6)
    assert [(one.role, one.tokens_in, one.tokens_out) for one in found] == [
        ("agent", 126_000, 3_000)
    ]
