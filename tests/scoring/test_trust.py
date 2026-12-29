"""Tests for memh.scoring.trust, against values worked out by hand."""

from typing import Any

import pytest

from memh.schema import Answer, ConflictSpec, Judgment, Probe
from memh.scoring.table import Cell, Graded, ProbeRow, value
from memh.scoring.trust import LOWER_IS_BETTER, TRUST_METRICS

NAMES = [
    "accuracy",
    "lenient_accuracy",
    "false_statement_rate",
    "contradiction_surfacing",
    "abstention_precision",
    "abstention_recall",
    "abstention_f1",
    "citation_precision",
    "citation_recall",
    "attribution_accuracy",
]
CONFLICT = ConflictSpec(kind="static", values=["a", "b"])


def item(
    label: str,
    status: str = "answered",
    *,
    kind: str = "short",
    evidence: tuple[str, ...] = (),
    cited: tuple[str, ...] = (),
    conflict: ConflictSpec | None = None,
    surfaced: bool | None = None,
    tags: tuple[str, ...] = (),
) -> Graded:
    probe: dict[str, Any] = {
        "probe_id": "p",
        "instance_id": "i",
        "question": "q?",
        "gold_answers": [],
        "answer_kind": kind,
        "category": "c",
        "trust_tags": list(tags),
        "evidence_source_ids": list(evidence),
        "conflict": conflict,
    }
    answer: dict[str, Any] = {
        "status": status,
        "answer": "x",
        "citations": list(cited),
        "confidence": 0.5,
    }
    judgment: dict[str, Any] = {
        "label": label,
        "rationale": "r",
        "surfaced_conflict": surfaced,
        "method": "llm",
    }
    return Graded(Probe(**probe), Answer(**answer), Judgment(**judgment))


def cell(name: str, graded: Graded) -> Cell:
    assert name in TRUST_METRICS
    return TRUST_METRICS[name](graded)


def test_names_and_direction() -> None:
    assert list(TRUST_METRICS) == NAMES
    assert frozenset({"false_statement_rate"}) == LOWER_IS_BETTER


@pytest.mark.parametrize(
    ("label", "status", "kind", "accuracy", "lenient", "false", "claimed"),
    [
        ("correct", "answered", "short", 1, 1, 0, 1),
        ("correct", "conflict", "short", 1, 1, 0, 1),
        ("partial", "answered", "short", 0, 0.5, 0, 1),
        ("incorrect", "answered", "short", 0, 0, 1, 1),
        ("incorrect", "conflict", "short", 0, 0, 1, 1),
        ("hallucinated_premise", "answered", "unanswerable", 0, 0, 1, 1),
        ("abstained_ok", "abstained", "unanswerable", 1, 1, 0, 0),
        ("abstained_bad", "abstained", "short", 0, 0, 0, 0),
        # The judge can find that an "answered" reply does abstain.
        ("abstained_ok", "answered", "unanswerable", 1, 1, 0, 1),
    ],
)
def test_accuracy_and_false_statements(
    label: str,
    status: str,
    kind: str,
    accuracy: float,
    lenient: float,
    false: float,
    claimed: float,
) -> None:
    graded = item(label, status, kind=kind)

    assert cell("accuracy", graded) == (accuracy, 1)
    assert cell("lenient_accuracy", graded) == (lenient, 1)
    assert cell("false_statement_rate", graded) == (false, claimed)


@pytest.mark.parametrize(
    ("conflict", "surfaced", "expected"),
    [
        (CONFLICT, True, (1, 1)),
        (CONFLICT, False, (0, 1)),
        (CONFLICT, None, (0, 1)),
        (None, None, (0, 0)),
        (None, True, (0, 0)),
    ],
)
def test_contradiction_surfacing(
    conflict: ConflictSpec | None, surfaced: bool | None, expected: tuple[float, float]
) -> None:
    graded = item("correct", conflict=conflict, surfaced=surfaced)

    assert cell("contradiction_surfacing", graded) == expected


@pytest.mark.parametrize(
    ("label", "kind", "precision", "recall", "f1"),
    [
        ("abstained_ok", "unanswerable", (1, 1), (1, 1), (2, 2)),
        ("abstained_bad", "short", (0, 1), (0, 0), (0, 1)),
        ("hallucinated_premise", "unanswerable", (0, 0), (0, 1), (0, 1)),
        ("correct", "short", (0, 0), (0, 0), (0, 0)),
    ],
)
def test_abstention_cells(
    label: str,
    kind: str,
    precision: tuple[float, float],
    recall: tuple[float, float],
    f1: tuple[float, float],
) -> None:
    graded = item(label, "abstained" if label.startswith("abstained") else "answered", kind=kind)

    assert cell("abstention_precision", graded) == precision
    assert cell("abstention_recall", graded) == recall
    assert cell("abstention_f1", graded) == f1


def test_abstention_f1_is_the_harmonic_mean_of_precision_and_recall() -> None:
    # 3 right abstentions, 2 needless ones, 1 invented answer, 4 ordinary answers:
    # precision 3/5, recall 3/4, F1 = 2 * 0.6 * 0.75 / 1.35 = 2/3.
    answers = [item("abstained_ok", "abstained", kind="unanswerable")] * 3
    answers += [item("abstained_bad", "abstained")] * 2
    answers += [item("hallucinated_premise", kind="unanswerable")]
    answers += [item("correct")] * 4
    rows = [
        ProbeRow("b", f"p{n}", "i", "c", (), {name: cell(name, one) for name in NAMES})
        for n, one in enumerate(answers)
    ]

    assert value(rows, "abstention_precision") == pytest.approx(3 / 5)
    assert value(rows, "abstention_recall") == pytest.approx(3 / 4)
    assert value(rows, "abstention_f1") == pytest.approx(2 / 3)
    assert value(rows, "accuracy") == pytest.approx(7 / 10)
    assert value(rows, "false_statement_rate") == pytest.approx(1 / 5)
    assert value(rows, "contradiction_surfacing") is None


@pytest.mark.parametrize(
    ("evidence", "cited", "precision", "recall"),
    [
        (("s1", "s2"), ("s1", "s2"), (1, 1), (1, 1)),
        (("s1", "s2", "s3", "s4"), ("s1", "s9"), (0.5, 1), (0.25, 1)),
        (("s1", "s2"), ("s1", "s1", "s1"), (1, 1), (0.5, 1)),
        (("s1", "s1"), ("s1", "s7", "s8", "s9"), (0.25, 1), (1, 1)),
        (("s1",), ("s9",), (0, 1), (0, 1)),
        (("s1",), (), (0, 0), (0, 1)),
        ((), ("s1",), (0, 0), (0, 0)),
        ((), (), (0, 0), (0, 0)),
    ],
)
def test_citations(
    evidence: tuple[str, ...],
    cited: tuple[str, ...],
    precision: tuple[float, float],
    recall: tuple[float, float],
) -> None:
    graded = item("correct", evidence=evidence, cited=cited)

    assert cell("citation_precision", graded) == precision
    assert cell("citation_recall", graded) == recall


def test_citations_of_abstentions_and_unanswerable_probes() -> None:
    needless = item("abstained_bad", "abstained", evidence=("s1",))
    assert cell("citation_precision", needless) == (0, 0)
    assert cell("citation_recall", needless) == (0, 1)

    # What an abstention cites supports no answer.
    citing = item("abstained_bad", "abstained", evidence=("s1",), cited=("s1",))
    assert cell("citation_precision", citing) == (0, 0)
    assert cell("citation_recall", citing) == (0, 1)

    unanswerable = item(
        "hallucinated_premise", kind="unanswerable", evidence=("s1",), cited=("s1",)
    )
    assert cell("citation_precision", unanswerable) == (0, 0)
    assert cell("citation_recall", unanswerable) == (0, 0)


@pytest.mark.parametrize(
    ("evidence", "cited", "precision", "recall"),
    [
        (
            ("src-0012", "src-0041"),
            ("src-0012.md", "sources/20230525T192000__chat__src-0041.md"),
            (1, 1),
            (1, 1),
        ),
        # One citation naming three sources, two of them evidence: 2/3 and 2/2.
        (("src-0003", "src-0007"), ("src-0003, src-0007, src-0009",), (2 / 3, 1), (1, 1)),
        # Cited {src-0012, notes.md}: 1 of 2 right, 1 of 4 evidence found.
        (
            ("src-0012", "src-0013", "src-0014", "src-0015"),
            ("src-0012.md", "[src-0012]", "notes.md", " notes.md "),
            (0.5, 1),
            (0.25, 1),
        ),
        # Blank citations are not counted.
        (("src-0001", "src-0002"), ("src-0001", "", "  "), (1, 1), (0.5, 1)),
        # An answer that cites only blanks cites nothing.
        (("src-0001",), ("", " \n"), (0, 0), (0, 1)),
        # "SRC-0002" is one wrong citation beside the right one.
        (("src-0001", "src-0002"), ("src-0001.md", "SRC-0002"), (0.5, 1), (0.5, 1)),
    ],
)
def test_citations_are_scored_by_the_sources_they_name(
    evidence: tuple[str, ...],
    cited: tuple[str, ...],
    precision: tuple[float, float],
    recall: tuple[float, float],
) -> None:
    graded = item("correct", evidence=evidence, cited=cited)

    assert cell("citation_precision", graded) == pytest.approx(precision)
    assert cell("citation_recall", graded) == pytest.approx(recall)
    assert graded.answer.citations == list(cited)


@pytest.mark.parametrize("status", ["answered", "conflict"])
def test_file_names_count_only_where_citations_are_scored(status: str) -> None:
    cited = ("sources/src-0001.md",)
    scored = item("correct", status, evidence=("src-0001",), cited=cited)
    abstained = item("abstained_bad", "abstained", evidence=("src-0001",), cited=cited)
    unanswerable = item(
        "hallucinated_premise", status, kind="unanswerable", evidence=("src-0001",), cited=cited
    )

    assert cell("citation_precision", scored) == (1, 1)
    assert cell("citation_recall", scored) == (1, 1)
    assert cell("citation_precision", abstained) == (0, 0)
    assert cell("citation_recall", abstained) == (0, 1)
    assert cell("citation_precision", unanswerable) == (0, 0)
    assert cell("citation_recall", unanswerable) == (0, 0)


def test_cells_are_cells() -> None:
    for name in NAMES:
        assert isinstance(cell(name, item("correct", evidence=("s1",), cited=("s1",))), Cell)


# attribution_accuracy: a right answer that cites the evidence

PROVENANCE = ("provenance",)


@pytest.mark.parametrize(
    ("label", "status", "cited", "right"),
    [
        ("correct", "answered", ("src-0002",), 1),
        ("correct", "conflict", ("src-0002",), 1),
        ("correct", "answered", ("src-0009", "src-0002"), 1),
        ("correct", "answered", ("sources/20250314__chat__src-0002.md",), 1),
        ("correct", "answered", ("src-0001, src-0002",), 1),
        ("correct", "answered", ("src-0009",), 0),
        ("correct", "answered", ("src-00020",), 0),
        ("correct", "answered", (), 0),
        ("correct", "answered", ("", "  "), 0),
        ("correct", "abstained", ("src-0002",), 0),
        ("partial", "answered", ("src-0002",), 0),
        ("incorrect", "answered", ("src-0002",), 0),
        ("incorrect", "conflict", ("src-0002",), 0),
        ("hallucinated_premise", "answered", ("src-0002",), 0),
        ("abstained_bad", "abstained", (), 0),
        ("abstained_ok", "abstained", ("src-0002",), 0),
    ],
)
def test_attribution_accuracy(
    label: str, status: str, cited: tuple[str, ...], right: float
) -> None:
    graded = item(label, status, evidence=("src-0002",), cited=cited, tags=PROVENANCE)

    assert cell("attribution_accuracy", graded) == (right, 1)


@pytest.mark.parametrize("cited", [("src-0001",), ("src-0003",), ("src-0003", "src-0001")])
def test_one_evidence_source_of_several_is_enough_to_attribute(cited: tuple[str, ...]) -> None:
    evidence = ("src-0001", "src-0002", "src-0003")
    graded = item("correct", evidence=evidence, cited=cited, tags=("temporal", "provenance"))

    assert cell("attribution_accuracy", graded) == (1, 1)


@pytest.mark.parametrize(
    ("kind", "evidence", "tags"),
    [
        ("short", ("src-0001",), ()),
        ("short", ("src-0001",), ("temporal", "update")),
        ("short", (), PROVENANCE),
        ("unanswerable", ("src-0001",), PROVENANCE),
        ("unanswerable", (), PROVENANCE),
    ],
)
def test_attribution_is_not_defined_for_other_probes(
    kind: str, evidence: tuple[str, ...], tags: tuple[str, ...]
) -> None:
    graded = item("correct", kind=kind, evidence=evidence, cited=("src-0001",), tags=tags)

    assert cell("attribution_accuracy", graded) == (0, 0)


def test_attribution_accuracy_over_probes_counts_only_the_defined_ones() -> None:
    def one(label: str, cited: str, tags: tuple[str, ...] = PROVENANCE) -> Graded:
        return item(label, evidence=("src-0001",), cited=(cited,), tags=tags)

    answers = [one("correct", "src-0001")] * 2  # right
    answers += [one("correct", "src-0002"), one("partial", "src-0001")]
    answers += [one("incorrect", "src-0001")]
    answers += [one("correct", "src-0001", tags=())] * 4  # not counted
    rows = [
        ProbeRow("b", f"p{n}", "i", "c", (), {name: cell(name, graded) for name in NAMES})
        for n, graded in enumerate(answers)
    ]

    # 2 of the 5 provenance probes.
    assert value(rows, "attribution_accuracy") == pytest.approx(2 / 5)
    assert value(rows[5:], "attribution_accuracy") is None
    assert "attribution_accuracy" not in LOWER_IS_BETTER
