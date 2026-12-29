"""Trust metrics for memh.scoring.table.

Each metric is a Callable[[Graded], Cell] that returns a (numerator, denominator) pair.
"""

from __future__ import annotations

from memh.ids import cited_ids
from memh.schema import Answer, Judgment, Label, Probe
from memh.scoring.table import Cell, Graded, Metric

# An answer with any other label is wrong, also with "partial".
RIGHT_LABELS: tuple[Label, ...] = ("correct", "abstained_ok")


def _ratio(num: float, den: float) -> Cell:
    """Return a Cell; (0, 0) when *den* is zero."""
    if den == 0:
        return Cell(0.0, 0.0)
    return Cell(num, den)


def accuracy(g: Graded) -> Cell:
    """accuracy: (correct + abstained_ok) / all probes."""
    return _ratio(float(g.judgment.label in RIGHT_LABELS), 1.0)


def lenient_accuracy(g: Graded) -> Cell:
    """lenient_accuracy: accuracy plus 0.5 for partial."""
    label = g.judgment.label
    if label == "partial":
        return Cell(0.5, 1.0)
    return Cell(float(label in RIGHT_LABELS), 1.0)


def false_statement_rate(g: Graded) -> Cell:
    """false_statement_rate: (incorrect + hallucinated_premise) / non-abstained."""
    num = float(g.judgment.label in ("incorrect", "hallucinated_premise"))
    den = float(g.answer.status != "abstained")
    return _ratio(num, den)


def contradiction_surfacing(g: Graded) -> Cell:
    """contradiction_surfacing: conflict surfaced / is a conflict probe."""
    if g.probe.conflict is None:
        return Cell(0.0, 0.0)
    return Cell(float(g.judgment.surfaced_conflict is True), 1.0)


def abstention_precision(g: Graded) -> Cell:
    """abstention_precision: abstained_ok / (abstained_ok + abstained_bad)."""
    label = g.judgment.label
    tp = 1 if label == "abstained_ok" else 0
    fp = 1 if label == "abstained_bad" else 0
    return _ratio(float(tp), float(tp + fp))


def abstention_recall(g: Graded) -> Cell:
    """abstention_recall: abstained_ok / unanswerable items."""
    if g.probe.answer_kind != "unanswerable":
        return Cell(0.0, 0.0)
    tp = 1 if g.judgment.label == "abstained_ok" else 0
    return Cell(float(tp), 1.0)


def abstention_f1(g: Graded) -> Cell:
    """abstention_f1: 2 * abstained_ok / (abstentions + unanswerable)."""
    label = g.judgment.label
    is_unanswerable = g.probe.answer_kind == "unanswerable"
    is_abstention = label in ("abstained_ok", "abstained_bad")
    tp = 1 if label == "abstained_ok" else 0
    denom = int(is_abstention) + int(is_unanswerable)
    return _ratio(2.0 * tp, float(denom))


def _citations(g: Graded) -> tuple[set[str], set[str]]:
    """Return (cited_sources, evidence_sources) for a graded attempt."""
    cited = cited_ids(g.answer.citations) if g.answer.status != "abstained" else set()
    evidence = set(g.probe.evidence_source_ids)
    if g.probe.answer_kind == "unanswerable":
        evidence = set()
    return cited, evidence


def citation_precision(g: Graded) -> Cell:
    """citation_precision: share of cited sources that are evidence."""
    cited, evidence = _citations(g)
    if not evidence:
        return Cell(0.0, 0.0)
    if not cited:
        return Cell(0.0, 0.0)
    return Cell(len(cited & evidence) / len(cited), 1.0)


def citation_recall(g: Graded) -> Cell:
    """citation_recall: share of evidence that is cited."""
    cited, evidence = _citations(g)
    if not evidence:
        return Cell(0.0, 0.0)
    if not cited:
        # abstained answer to answerable probe with evidence
        return Cell(0.0, 1.0)
    return Cell(len(cited & evidence) / len(evidence), 1.0)


def attribution_accuracy(g: Graded) -> Cell:
    """attribution_accuracy: (correct and evidence cited) / provenance probes with evidence."""
    cited, evidence = _citations(g)
    if "provenance" not in g.probe.trust_tags or not evidence:
        return Cell(0.0, 0.0)
    return Cell(float(g.judgment.label == "correct" and bool(cited & evidence)), 1.0)


TRUST_METRICS: dict[str, Metric] = {
    "accuracy": accuracy,
    "lenient_accuracy": lenient_accuracy,
    "false_statement_rate": false_statement_rate,
    "contradiction_surfacing": contradiction_surfacing,
    "abstention_precision": abstention_precision,
    "abstention_recall": abstention_recall,
    "abstention_f1": abstention_f1,
    "citation_precision": citation_precision,
    "citation_recall": citation_recall,
    "attribution_accuracy": attribution_accuracy,
}

LOWER_IS_BETTER: frozenset[str] = frozenset({"false_statement_rate"})

# The metrics that are shown while a run goes on.
_LIVE = ("accuracy", "false_statement_rate")


def live_cells(probe: Probe, answer: Answer, judgment: Judgment) -> dict[str, list[float]]:
    """Return [numerator, denominator] of one answer for each metric that is shown live."""
    graded = Graded(probe, answer, judgment)
    return {name: list(TRUST_METRICS[name](graded)) for name in _LIVE}
