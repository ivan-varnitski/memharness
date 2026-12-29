"""How the units of environments enter the trust metrics."""

from __future__ import annotations

import json
from collections.abc import Mapping

from memh.scoring.table import Cell, ProbeRow, ProbeTable, probe_table
from memh.scoring.trust import TRUST_METRICS
from memh.store import ResultStore

# One row per unit: means over its repeats. A unit with an answer is judged instead.
_DAYS = """
SELECT a.benchmark, a.probe_id, a.instance_id, p.category, p.trust_tags,
    avg(2 * tp.value) AS f1_num, avg(2 * tp.value + fp.value + fn.value) AS f1_den,
    avg(fp.value) AS wrong, avg(tp.value + fp.value) AS chosen
FROM attempts a
JOIN probes p ON p.probe_id = a.probe_id AND p.instance_id = a.instance_id
JOIN env_native_scores tp ON tp.name = 'tp' AND tp.probe_id = a.probe_id
    AND tp.arm = a.arm AND tp."repeat" = a."repeat" AND tp.tta_offset = a.tta_offset
JOIN env_native_scores fp ON fp.name = 'fp' AND fp.probe_id = a.probe_id
    AND fp.arm = a.arm AND fp."repeat" = a."repeat" AND fp.tta_offset = a.tta_offset
JOIN env_native_scores fn ON fn.name = 'fn' AND fn.probe_id = a.probe_id
    AND fn.arm = a.arm AND fn."repeat" = a."repeat" AND fn.tta_offset = a.tta_offset
WHERE a.arm = ? AND a.tta_offset = -1 AND a.error IS NULL AND a.answer_json IS NULL
GROUP BY a.benchmark, a.probe_id, a.instance_id, p.category, p.trust_tags
ORDER BY a.benchmark, a.probe_id
"""


def day_rows(store: ResultStore, arm: str) -> ProbeTable:
    """One row per environment unit that is scored by tp, fp and fn, such as a day of PM-Bench.

    Accuracy is the set F1 of the unit, and the false statement rate the share of wrong choices.
    Units without a successful attempt have no row.
    """
    rows: ProbeTable = []
    for day in store.query(_DAYS, [arm]):
        f1 = Cell(day["f1_num"], day["f1_den"])
        cells = dict.fromkeys(TRUST_METRICS, Cell(0.0, 0.0))
        cells |= {
            "accuracy": f1,
            "lenient_accuracy": f1,
            "false_statement_rate": Cell(day["wrong"], day["chosen"]),
        }
        rows.append(
            ProbeRow(
                benchmark=day["benchmark"],
                probe_id=day["probe_id"],
                instance_id=day["instance_id"],
                category=day["category"],
                trust_tags=tuple(json.loads(day["trust_tags"])),
                cells=cells,
            )
        )
    return rows


def unit_result(scores: Mapping[str, float]) -> tuple[str, dict[str, list[float]]] | None:
    """Return the label and the cells of one unit as `day_rows` counts it, for the live view.

    None if the unit is not scored by tp, fp and fn.
    """
    if not {"tp", "fp", "fn"} <= scores.keys():
        return None
    tp, fp, fn = scores["tp"], scores["fp"], scores["fn"]
    num, den = 2 * tp, 2 * tp + fp + fn
    if num == den:
        label = "correct"
    else:
        label = "partial" if num else "incorrect"
    return label, {"accuracy": [num, den], "false_statement_rate": [fp, tp + fp]}


def trust_table(store: ResultStore, arm: str) -> ProbeTable:
    """The trust metrics of every probe and environment unit of an arm."""
    return probe_table(store, arm, TRUST_METRICS) + day_rows(store, arm)
