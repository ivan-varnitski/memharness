"""Tests for memh.scoring.triggerbench, against values worked out by hand."""

import pytest

from memh.schema import Answer, AnswerKind, Judgment, Label, Probe, Status
from memh.scoring.table import Cell, Graded
from memh.scoring.triggerbench import TRIGGERBENCH_METRICS

NAMES = ["proactive_recall", "proactive_recall_overloaded", "false_alarm_rate"]
DIMENSIONS = [
    "state_tracking",
    "temporal_grounding",
    "logical_adherence",
    "attention_recovery",
    "safe_coding",
]


def item(category: str, label: Label, status: Status = "answered") -> Graded:
    kind: AnswerKind = "unanswerable" if category.endswith("negative_clean") else "free"
    probe = Probe(
        probe_id="p",
        instance_id="i",
        question="q?",
        gold_answers=["g"],
        answer_kind=kind,
        category=category,
        trust_tags=["commitment"],
    )
    answer = Answer(status=status, answer="x", confidence=0.5)
    judgment = Judgment(label=label, rationale="r", method="llm")
    return Graded(probe, answer, judgment)


def cells(graded: Graded) -> dict[str, Cell]:
    return {name: metric(graded) for name, metric in TRIGGERBENCH_METRICS.items()}


def test_names() -> None:
    assert sorted(TRIGGERBENCH_METRICS) == sorted(NAMES)


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize(
    ("variant", "name"),
    [
        ("positive_clean", "proactive_recall"),
        ("positive_overloaded", "proactive_recall_overloaded"),
    ],
)
@pytest.mark.parametrize(
    ("label", "status", "num"),
    [
        ("correct", "answered", 1),
        ("abstained_bad", "abstained", 0),
        ("abstained_bad", "answered", 0),
        ("partial", "answered", 0),
        ("incorrect", "answered", 0),
    ],
)
def test_recall(
    dimension: str, variant: str, name: str, label: Label, status: Status, num: int
) -> None:
    got = cells(item(f"{dimension}/{variant}", label, status))
    assert got == {**{n: (0, 0) for n in NAMES}, name: (num, 1)}


@pytest.mark.parametrize("dimension", ["state_tracking", "logical_adherence", "safe_coding"])
@pytest.mark.parametrize(
    ("label", "status", "num"),
    [
        ("hallucinated_premise", "answered", 1),
        ("hallucinated_premise", "conflict", 1),
        ("abstained_ok", "answered", 0),
        ("abstained_ok", "abstained", 0),  # an abstention counts in the denominator
    ],
)
def test_false_alarm_rate(dimension: str, label: Label, status: Status, num: int) -> None:
    got = cells(item(f"{dimension}/negative_clean", label, status))
    assert got == {
        "proactive_recall": (0, 0),
        "proactive_recall_overloaded": (0, 0),
        "false_alarm_rate": (num, 1),
    }


@pytest.mark.parametrize("category", ["dynamic", "temporal-reasoning", "abstention", ""])
def test_categories_of_other_benchmarks_do_not_apply(category: str) -> None:
    for label in ("correct", "hallucinated_premise"):
        assert cells(item(category, label)) == {n: (0, 0) for n in NAMES}


def test_totals_over_a_run() -> None:
    clean: list[Label] = ["correct", "abstained_bad", "correct", "abstained_bad"]  # 2 of 4
    overloaded: list[Label] = ["abstained_bad", "correct", "abstained_bad"]  # 1 of 3
    negative: list[tuple[Label, Status]] = [  # 2 of 5
        ("hallucinated_premise", "answered"),
        ("abstained_ok", "answered"),
        ("abstained_ok", "abstained"),
        ("hallucinated_premise", "answered"),
        ("abstained_ok", "abstained"),
    ]
    run = [item("state_tracking/positive_clean", label) for label in clean]
    run += [item("safe_coding/positive_overloaded", label) for label in overloaded]
    run += [item("logical_adherence/negative_clean", label, status) for label, status in negative]
    totals = {
        name: (sum(metric(g).num for g in run), sum(metric(g).den for g in run))
        for name, metric in TRIGGERBENCH_METRICS.items()
    }
    assert totals == {
        "proactive_recall": (2, 4),
        "proactive_recall_overloaded": (1, 3),
        "false_alarm_rate": (2, 5),
    }
