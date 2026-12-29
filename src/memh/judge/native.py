"""Score every answer that has no native scores yet but should have them."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from memh.benchmarks.native import get_native, trust_scorers
from memh.judge.base import JudgeError
from memh.judge.grading import GradingSummary, StoredAnswer, stored_answers
from memh.models.base import ModelClient, ModelError
from memh.pool import run_pool
from memh.schema import NativeScore
from memh.store import ResultStore
from memh.trace import Recorder, TraceWriter

# A failed scoring has one row, so no answer comes twice.
_UNSCORED = """
SELECT a.* FROM attempts a
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
LEFT JOIN native_scores s
    ON s.probe_id = a.probe_id AND s.arm = a.arm
    AND s."repeat" = a."repeat" AND s.tta_offset = a.tta_offset
WHERE {selected}
    AND a.error IS NULL AND a.answer_json IS NOT NULL
    AND (s.probe_id IS NULL OR s.error IS NOT NULL)
ORDER BY a.benchmark, a.instance_id, a.arm, a.probe_id, a."repeat", a.tta_offset
"""

_NATIVE = _UNSCORED.format(selected="i.protocol = 'native'")

# The exam attempts on the trust instances of a benchmark.
_TRUST = _UNSCORED.format(selected="i.protocol = 'trust' AND a.benchmark = ? AND a.tta_offset = -1")


def grade_native(
    store: ResultStore,
    traces: TraceWriter,
    client: ModelClient,
    *,
    concurrency: int = 1,
    before_each: Callable[[], None] = lambda: None,
) -> GradingSummary:
    """Score the unscored and failed answers and store each result as soon as it is ready.

    They are the answers of native instances, and the exam answers of trust instances of the
    benchmarks with a trust scorer. Exceptions other than `JudgeError` and `ModelError` are raised,
    also those of `before_each`, which is called before each answer.
    """
    items = [(item, False) for item in stored_answers(store, _NATIVE)]
    for benchmark in trust_scorers():
        items += [(item, True) for item in stored_answers(store, _TRUST, [benchmark])]
    score = partial(_score, store=store, traces=traces, client=client, before=before_each)
    failed = run_pool(items, concurrency, score)
    return GradingSummary(judged=failed.count(False), failed=failed.count(True))


def _score(
    selected: tuple[StoredAnswer, bool],
    *,
    store: ResultStore,
    traces: TraceWriter,
    client: ModelClient,
    before: Callable[[], None],
) -> bool:
    """Score one answer and store the outcome; True if it could not be scored."""
    before()
    item, trust = selected
    recorder = item.recorder(traces)
    score, failure = None, None
    try:
        score = _ask_scorer(item, trust, store, client, recorder)
    except (JudgeError, ModelError) as error:
        # No traceback: it may echo an API key.
        failure = f"{type(error).__name__}: {error}"
    model_calls, _ = recorder.drain()
    store.set_native_scores(item.key, client.model, score, failure, model_calls)
    return failure is not None


def _ask_scorer(
    item: StoredAnswer, trust: bool, store: ResultStore, client: ModelClient, recorder: Recorder
) -> NativeScore:
    """Score one answer with the trust scorer or the native protocol of its benchmark."""
    if trust:
        scorer = trust_scorers()[item.benchmark]
        return scorer(store, item.key, item.probe, item.answer, client, recorder)
    return get_native(item.benchmark).score(item.probe, item.answer, client, recorder)
