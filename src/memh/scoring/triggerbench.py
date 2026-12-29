"""TriggerBench metrics for the evaluation harness.

Metrics look only at the variant part (after the ``/``) in the category.
Each metric is a ``Callable[[Graded], Cell]`` returning ``(numerator, denominator)``.
"""

from __future__ import annotations

from memh.schema import Label
from memh.scoring.table import Cell, Graded, Metric


def _share(variant: str, label: Label) -> Metric:
    """Return the metric for the share of *variant* probes labelled *label*."""

    def metric(g: Graded) -> Cell:
        if g.probe.category.rsplit("/", 1)[-1] != variant:
            return Cell(0.0, 0.0)
        return Cell(float(g.judgment.label == label), 1.0)

    return metric


TRIGGERBENCH_METRICS: dict[str, Metric] = {
    "proactive_recall": _share("positive_clean", "correct"),
    "proactive_recall_overloaded": _share("positive_overloaded", "correct"),
    # An abstention counts in the denominator.
    "false_alarm_rate": _share("negative_clean", "hallucinated_premise"),
}
