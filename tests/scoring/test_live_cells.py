"""Tests for the cells of one label: memh.scoring.trust.live_cells and envs.unit_result."""

from typing import Any

import pytest

from memh.schema import Answer, Judgment, Probe
from memh.scoring.envs import unit_result
from memh.scoring.trust import live_cells

PROBE = Probe(
    probe_id="p",
    instance_id="i",
    question="What?",
    gold_answers=["gold"],
    answer_kind="short",
    category="single",
    trust_tags=[],
)


@pytest.mark.parametrize(
    ("status", "label", "accuracy", "false_rate"),
    [
        # accuracy: (correct or abstained_ok, 1).
        # false statements: (incorrect or hallucinated, answer not abstained); 0/0 if abstained.
        ("answered", "correct", [1, 1], [0, 1]),
        ("abstained", "abstained_ok", [1, 1], [0, 0]),
        ("abstained", "abstained_bad", [0, 1], [0, 0]),
        ("answered", "partial", [0, 1], [0, 1]),
        ("answered", "incorrect", [0, 1], [1, 1]),
        ("conflict", "hallucinated_premise", [0, 1], [1, 1]),
    ],
)
def test_the_cells_of_an_answer(
    status: Any, label: Any, accuracy: list[int], false_rate: list[int]
) -> None:
    answer = Answer(status=status, answer="x", confidence=0.5)
    judgment = Judgment(label=label, rationale="r", method="llm")

    cells = live_cells(PROBE, answer, judgment)

    assert cells == {"accuracy": accuracy, "false_statement_rate": false_rate}


@pytest.mark.parametrize(
    ("tp", "fp", "fn", "label", "accuracy", "false_rate"),
    [
        # accuracy = [2 tp, 2 tp + fp + fn], false statements = [fp, tp + fp]
        (3, 1, 2, "partial", [6, 9], [1, 4]),
        (1, 0, 4, "partial", [2, 6], [0, 1]),
        (2, 0, 0, "correct", [4, 4], [0, 2]),
        (0, 0, 0, "correct", [0, 0], [0, 0]),
        (0, 3, 1, "incorrect", [0, 4], [3, 3]),
        (0, 0, 5, "incorrect", [0, 5], [0, 0]),
        (0, 2, 0, "incorrect", [0, 2], [2, 2]),
    ],
)
def test_the_result_of_a_unit(
    tp: int, fp: int, fn: int, label: str, accuracy: list[int], false_rate: list[int]
) -> None:
    result = unit_result({"tp": float(tp), "fp": float(fp), "fn": float(fn), "precision": 0.5})

    assert result == (label, {"accuracy": accuracy, "false_statement_rate": false_rate})


@pytest.mark.parametrize(
    "scores",
    [{}, {"precision": 1.0}, {"tp": 1.0, "fp": 0.0}, {"tp": 1.0, "fn": 0.0}, {"fp": 1.0, "fn": 1}],
)
def test_a_unit_without_the_three_counts_has_no_result(scores: dict[str, float]) -> None:
    assert unit_result(scores) is None
