"""Grade every answer of a run that has no judgment yet."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from memh.events import EventSink, NoEvents
from memh.judge.base import Judge, JudgeError
from memh.models.base import ModelError
from memh.pool import run_pool
from memh.schema import Answer, Judgment, Probe
from memh.store import ResultStore, UnitKey
from memh.trace import Recorder, TraceWriter

_NO_EVENTS = NoEvents()

_JSON_PROBE_FIELDS = (
    "gold_answers",
    "trust_tags",
    "evidence_source_ids",
    "conflict",
    "forbidden_scopes",
    "canaries",
    "closed_items",
    "other_items",
)

_UNGRADED = """
SELECT a.* FROM attempts a
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
LEFT JOIN judgments j
    ON j.probe_id = a.probe_id AND j.arm = a.arm
    AND j."repeat" = a."repeat" AND j.tta_offset = a.tta_offset
WHERE i.protocol = 'trust'
    AND a.error IS NULL AND a.answer_json IS NOT NULL
    AND NOT a.carried  -- its label is that of the attempt it repeats
    AND (j.probe_id IS NULL OR j.error IS NOT NULL)
    -- null takes every instance or arm
    AND a.instance_id = coalesce(?, a.instance_id) AND a.arm = coalesce(?, a.arm)
ORDER BY a.benchmark, a.instance_id, a.arm, a.probe_id, a."repeat", a.tta_offset
"""

# A native scoring has a row for each metric, but counts once.
_COUNT_GRADED = """
SELECT
    count(*) FILTER (WHERE error IS NULL) AS judged,
    count(*) FILTER (WHERE error IS NOT NULL) AS failed
FROM (
    SELECT probe_id, arm, "repeat", tta_offset, error FROM judgments
    UNION ALL
    SELECT DISTINCT probe_id, arm, "repeat", tta_offset, error FROM native_scores
)
"""


@dataclass(frozen=True)
class GradingSummary:
    """How many answers got a judgment, and how many could not be judged."""

    judged: int
    failed: int


@dataclass(frozen=True)
class StoredAnswer:
    """One answer to grade, as rebuilt from the store."""

    key: UnitKey
    benchmark: str
    probe: Probe
    answer: Answer

    def recorder(self, traces: TraceWriter) -> Recorder:
        """Return a recorder for the judge calls about this answer."""
        instance, arm = self.probe.instance_id, self.key.arm
        context = {
            "benchmark": self.benchmark,
            "instance_id": instance,
            "arm": arm,
            "probe_id": self.key.probe_id,
            "repeat": self.key.repeat,
            "tta_offset": self.key.tta_offset,
        }
        return Recorder(traces, f"judge__{instance}__{arm}", context)

    def names(self) -> dict[str, Any]:
        """Return the fields that name this answer in an event."""
        return {
            "benchmark": self.benchmark,
            "instance": self.probe.instance_id,
            "arm": self.key.arm,
            "probe": self.key.probe_id,
            "repeat": self.key.repeat,
        }


def grade_run(
    store: ResultStore,
    traces: TraceWriter,
    judge: Judge,
    judge_model: str,
    *,
    concurrency: int = 1,
    events: EventSink = _NO_EVENTS,
    before_each: Callable[[], None] = lambda: None,
    instance: str | None = None,
    arm: str | None = None,
) -> GradingSummary:
    """Grade the ungraded and failed answers and store each result as soon as it is ready.

    `instance` and `arm` keep only the answers of that instance and on that arm. The answers of TTA
    attempts have no events. Exceptions other than `JudgeError` and `ModelError` are raised, also
    those of `before_each`, which is called before each answer.
    """

    def grade(item: StoredAnswer) -> bool:
        before_each()
        # What the live view shows are the exam answers.
        sink = events if item.key.tta_offset == -1 else _NO_EVENTS
        return _grade(item, store, traces, judge, judge_model, sink)

    items = stored_answers(store, _UNGRADED, [instance, arm], instance=instance)
    failed = run_pool(items, concurrency, grade)
    return GradingSummary(judged=failed.count(False), failed=failed.count(True))


def count_graded(store: ResultStore) -> GradingSummary:
    """Count the answers of the whole run that are graded now, and those whose grading failed.

    An answer with a judgment and native scores counts twice, once for each grading.
    """
    [row] = store.query(_COUNT_GRADED)
    return GradingSummary(**row)


def load_probes(store: ResultStore, instance: str | None = None) -> dict[tuple[str, str], Probe]:
    """Rebuild the probes of the run, or of one instance, by instance ID and probe ID."""
    rows = store.query(
        "SELECT * FROM probes WHERE instance_id = coalesce(?, instance_id)", [instance]
    )
    return {(probe.instance_id, probe.probe_id): probe for probe in map(_to_probe, rows)}


def stored_answers(
    store: ResultStore, sql: str, params: Sequence[Any] = (), *, instance: str | None = None
) -> list[StoredAnswer]:
    """Rebuild the answers of the attempts that a query selects with all their columns.

    With `instance` the query must select no other, and only its probes are loaded.
    """
    probes = load_probes(store, instance)
    return [
        StoredAnswer(
            key=UnitKey(row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]),
            benchmark=row["benchmark"],
            probe=probes[row["instance_id"], row["probe_id"]],
            answer=Answer.model_validate_json(row["answer_json"]),
        )
        for row in store.query(sql, params)
    ]


def _to_probe(row: dict[str, Any]) -> Probe:
    decoded = {name: json.loads(row[name]) for name in _JSON_PROBE_FIELDS if row[name] is not None}
    return Probe(**(row | decoded))


def _grade(
    item: StoredAnswer,
    store: ResultStore,
    traces: TraceWriter,
    judge: Judge,
    judge_model: str,
    events: EventSink,
) -> bool:
    """Judge one answer and store the outcome; True if it could not be judged."""
    events.write("judge_started", **item.names())
    recorder = item.recorder(traces)
    judgment, failure = None, None
    try:
        judgment = judge.grade(item.benchmark, item.probe, item.answer, recorder)
    except (JudgeError, ModelError) as error:
        # No traceback: it may echo an API key.
        failure = f"{type(error).__name__}: {error}"
    model_calls, _ = recorder.drain()
    store.add_judgment(item.key, judge_model, judgment, failure, model_calls)
    _write_judged(events, item, judgment)
    return failure is not None


def _write_judged(events: EventSink, item: StoredAnswer, judgment: Judgment | None) -> None:
    from memh.scoring.trust import live_cells  # here, because the scoring imports this module

    label, cells = None, None
    if judgment is not None:
        label, cells = judgment.label, live_cells(item.probe, item.answer, judgment)
    events.write("judged", **item.names(), label=label, cells=cells)
