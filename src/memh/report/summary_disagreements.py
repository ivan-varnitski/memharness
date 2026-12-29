"""The questions that one arm gets right and another one wrong, with what each arm did."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from itertools import zip_longest
from pathlib import Path
from typing import Any

from memh.report.summary_numbers import RunTables
from memh.scoring.trust import RIGHT_LABELS
from memh.sizes import ordered_types, type_name
from memh.store import ResultStore
from memh.ui.trace import Judged, TraceFiles

_MOST_ITEMS = 200
_WITH_TRACES = 60  # the first ones, because a trace is large

# A row for each question on each arm, with the label of its first judged repeat.
_LABELS = """
SELECT a.benchmark, a.instance_id, a.probe_id, a.arm,
    any_value(p.category) AS category,
    any_value(p.question) AS question,
    any_value(p.gold_answers) AS gold,
    min(a."repeat") AS "repeat",
    arg_min(j.label, a."repeat") AS label,
    arg_min(j.rationale, a."repeat") AS why,
    arg_min(j.method, a."repeat") AS method,
    bool_and(list_contains(?, j.label)) AS always_right,
    bool_or(list_contains(?, j.label)) AS ever_right
FROM attempts a
JOIN judgments j ON j.probe_id = a.probe_id
    AND j.arm = a.arm AND j."repeat" = a."repeat" AND j.tta_offset = a.tta_offset
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
JOIN probes p ON p.probe_id = a.probe_id AND p.instance_id = a.instance_id
WHERE a.tta_offset = -1 AND i.protocol = 'trust'
    AND a.error IS NULL AND j.error IS NULL AND a.answer_json IS NOT NULL
GROUP BY a.benchmark, a.instance_id, a.probe_id, a.arm
ORDER BY a.benchmark, a.instance_id, a.probe_id
"""

# The rows of one question by arm.
type _Question = dict[str, dict[str, Any]]


def disagreements(
    store: ResultStore, run_dir: Path, tables: RunTables, benchmarks: Sequence[str]
) -> dict[str, Any]:
    """Count the questions with an arm that is always right and one that is always wrong.

    The first ones are listed: one of each benchmark in turn, and within a benchmark one of each
    type in turn. A question counts only if every arm with data in its benchmark has a label for
    it.
    """
    questions = _questions(store)
    by_benchmark = []
    for benchmark in benchmarks:
        arms = tables.arms_of(benchmark)
        disputed = [one for one in questions[benchmark] if _disagree(one, arms)]
        by_benchmark.append(_types_in_turn(benchmark, disputed))
    found = _in_turn(by_benchmark)
    files = TraceFiles(run_dir)
    return {
        "count": len(found),
        "items": [
            _item(one, tables.arms, files if index < _WITH_TRACES else None)
            for index, one in enumerate(found[:_MOST_ITEMS])
        ],
    }


def _questions(store: ResultStore) -> dict[str, list[_Question]]:
    """Return the judged questions by benchmark."""
    found: dict[tuple[str, str, str], _Question] = defaultdict(dict)
    right = list(RIGHT_LABELS)
    for row in store.query(_LABELS, [right, right]):
        found[row["benchmark"], row["instance_id"], row["probe_id"]][row["arm"]] = row
    by_benchmark: dict[str, list[_Question]] = defaultdict(list)
    for (benchmark, _, _), question in found.items():
        by_benchmark[benchmark].append(question)
    return by_benchmark


def _disagree(question: _Question, arms: Sequence[str]) -> bool:
    return (
        all(arm in question for arm in arms)
        and any(row["always_right"] for row in question.values())
        and any(not row["ever_right"] for row in question.values())
    )


def _type(question: _Question) -> str:
    row = next(iter(question.values()))
    return type_name(row["benchmark"], row["category"])


def _types_in_turn(benchmark: str, questions: Sequence[_Question]) -> list[_Question]:
    """Return the questions so that the first few are of different types."""
    by_type: dict[str, list[_Question]] = defaultdict(list)
    for question in questions:
        by_type[_type(question)].append(question)
    return _in_turn([by_type[name] for name in ordered_types(benchmark, by_type)])


def _in_turn(groups: Sequence[Sequence[_Question]]) -> list[_Question]:
    """Return one question of each group in turn, passing over those that have none left."""
    rounds = zip_longest(*groups)
    return [question for one_of_each in rounds for question in one_of_each if question is not None]


def _item(question: _Question, arms: Sequence[str], files: TraceFiles | None) -> dict[str, Any]:
    """Return one question with the label of every arm, and the traces if there are files."""
    rows = [question[arm] for arm in arms if arm in question]
    gold: list[str] = json.loads(rows[0]["gold"])
    return {
        "benchmark": rows[0]["benchmark"],
        "type": _type(question),
        "question": rows[0]["question"],
        "gold": gold,
        "answers": [
            {
                "arm": row["arm"],
                "label": row["label"],
                "key": f"{row['instance_id']}|{row['arm']}|{row['probe_id']}|{row['repeat']}",
            }
            for row in rows
        ],
        "traces": {} if files is None else {row["arm"]: _trace(files, row, gold) for row in rows},
    }


def _trace(files: TraceFiles, row: dict[str, Any], gold: Sequence[str]) -> dict[str, Any] | None:
    judged = Judged(row["label"], row["why"], tuple(gold), by_rule=row["method"] == "rule")
    return files.question(
        row["instance_id"], row["arm"], row["probe_id"], row["repeat"], judged=judged
    )
