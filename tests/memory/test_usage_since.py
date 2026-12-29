"""Tests for memh.memory.base.usage_since: what was used between two usage readings."""

from typing import Any

import pytest

from memh.memory.base import usage_since
from memh.schema import UsageRecord

# Times are multiples of 1/8, so that their differences are exact.


def record(
    model: str,
    tokens_in: int = 0,
    tokens_out: int = 0,
    calls: int = 0,
    wall_s: float = 0.0,
    gpu_s: float | None = None,
) -> UsageRecord:
    return UsageRecord(
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        calls=calls,
        wall_s=wall_s,
        gpu_s=gpu_s,
    )


def test_every_field_is_the_difference() -> None:
    before = [record("extract", 100, 10, 2, 1.5, 0.5)]
    after = [record("extract", 175, 31, 5, 4.25, 2.0)]

    # 175-100, 31-10, 5-2, 4.25-1.5, 2.0-0.5
    assert usage_since(before, after) == [record("extract", 75, 21, 3, 2.75, 1.5)]


def test_models_are_matched_by_name_and_come_in_the_order_of_after() -> None:
    before = [record("b", 20, 2, 1, 0.5), record("a", 10, 1, 1, 0.25)]
    after = [
        record("c", 7, 3, 1, 0.125),
        record("a", 15, 4, 2, 1.0),
        record("b", 50, 8, 4, 2.0),
    ]

    assert usage_since(before, after) == [
        record("c", 7, 3, 1, 0.125),  # not in before: counts from zero
        record("a", 5, 3, 1, 0.75),  # 15-10, 4-1, 2-1, 1.0-0.25
        record("b", 30, 6, 3, 1.5),  # 50-20, 8-2, 4-1, 2.0-0.5
    ]


def test_with_nothing_before_the_totals_are_the_difference() -> None:
    after = [record("x", 4, 5, 6, 7.5, 8.0), record("y", 1, 0, 1, 0.5)]

    assert usage_since([], after) == after


def test_nothing_after_nothing_is_nothing() -> None:
    assert usage_since([], []) == []


def test_models_that_did_not_change_are_left_out() -> None:
    before = [record("idle", 9, 9, 9, 9.0), record("idle-gpu", 3, 3, 3, 3.0, 1.0)]
    after = [
        record("idle", 9, 9, 9, 9.0),
        record("busy", 1, 0, 1, 0.0),
        record("idle-gpu", 3, 3, 3, 3.0, 1.0),
        record("never-used"),
        record("never-used-gpu", gpu_s=0.0),
    ]

    assert usage_since(before, after) == [record("busy", 1, 0, 1, 0.0)]


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ({"tokens_in": 6}, record("m", tokens_in=1)),
        ({"tokens_out": 8}, record("m", tokens_out=2)),
        ({"calls": 8}, record("m", calls=1)),
        ({"wall_s": 8.5}, record("m", wall_s=0.5)),
    ],
)
def test_one_changed_field_keeps_the_model(changed: dict[str, Any], expected: UsageRecord) -> None:
    fields: dict[str, Any] = {"tokens_in": 5, "tokens_out": 6, "calls": 7, "wall_s": 8.0}
    before = [record("m", **fields)]
    after = [record("m", **(fields | changed))]

    assert usage_since(before, after) == [expected]


def test_a_change_of_gpu_time_alone_keeps_the_model() -> None:
    before = [record("m", 5, 6, 7, 8.0, 1.0)]
    after = [record("m", 5, 6, 7, 8.0, 1.25)]

    assert usage_since(before, after) == [record("m", gpu_s=0.25)]


def test_gpu_time_unknown_before_counts_as_zero() -> None:
    before = [record("m", 1, 1, 1, 1.0, None)]
    after = [record("m", 2, 1, 2, 1.0, 3.5)]

    assert usage_since(before, after) == [record("m", 1, 0, 1, 0.0, 3.5)]


@pytest.mark.parametrize("before_gpu", [None, 2.0])
def test_gpu_time_unknown_after_stays_unknown(before_gpu: float | None) -> None:
    before = [record("m", 1, 1, 1, 1.0, before_gpu)]
    after = [record("m", 4, 2, 2, 1.5, None)]

    assert usage_since(before, after) == [record("m", 3, 1, 1, 0.5, None)]


@pytest.mark.parametrize(
    "lower",
    [
        {"tokens_in": 9},
        {"tokens_out": 9},
        {"calls": 9},
        {"wall_s": 9.875},
        {"gpu_s": 9.875},
    ],
)
def test_a_total_that_went_down_is_an_error_naming_the_model(lower: dict[str, Any]) -> None:
    fields: dict[str, Any] = {
        "tokens_in": 10,
        "tokens_out": 10,
        "calls": 10,
        "wall_s": 10.0,
        "gpu_s": 10.0,
    }
    # The other fields go up, so only the lowered one can be the reason.
    higher = {name: value + 5 for name, value in fields.items()}
    before = [record("steady", 1), record("shrinking-model", **fields)]
    after = [record("steady", 2), record("shrinking-model", **(higher | lower))]

    with pytest.raises(ValueError, match="shrinking-model"):
        usage_since(before, after)


@pytest.mark.parametrize("after", [[], [record("steady", 5, 1, 1, 1.0)]])
def test_a_model_that_disappeared_is_an_error_naming_it(after: list[UsageRecord]) -> None:
    before = [record("steady", 1, 1, 1, 1.0), record("vanished-model", 3, 1, 1, 0.5)]

    with pytest.raises(ValueError, match="vanished-model"):
        usage_since(before, after)


STEADY = record("steady", 1, 1, 1, 1.0)
TWICE = record("doubled-model", 3, 2, 1, 0.5)
GROWN = record("doubled-model", 8, 4, 2, 1.0)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # Nothing changed.
        ([TWICE, TWICE], [TWICE]),
        ([TWICE], [TWICE, TWICE]),
        ([STEADY, TWICE, TWICE], [STEADY, TWICE, TWICE]),
        # Something changed, and no total went down whichever entry is taken.
        ([TWICE, STEADY, TWICE], [STEADY, GROWN]),
        ([STEADY, TWICE], [GROWN, STEADY, GROWN]),
        ([], [TWICE, GROWN]),
    ],
)
def test_a_model_twice_in_one_reading_is_an_error_naming_it(
    before: list[UsageRecord], after: list[UsageRecord]
) -> None:
    with pytest.raises(ValueError, match="doubled-model"):
        usage_since(before, after)
