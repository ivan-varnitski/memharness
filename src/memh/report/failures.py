"""The probes on which the arms disagree, with what each arm answered and did."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from memh.agent.answer import SUBMIT_ANSWER
from memh.config import RunConfig
from memh.scoring.table import Graded, graded
from memh.scoring.trust import RIGHT_LABELS
from memh.store import ResultStore
from memh.trace import ToolCallsByAttempt, exam_tool_calls

PER_BENCHMARK = 150  # entries at most

_TOOLS_SHOWN = 8
_ARGS_LIMIT = 300
_RESULT_LIMIT = 400


@dataclass(frozen=True)
class ToolUse:
    """One tool call as shown, with long texts cut."""

    tool: str
    args: str  # compact JSON
    result: str
    is_error: bool


@dataclass(frozen=True)
class ArmAnswer:
    """How often an arm was right on a probe, and the details of one of its repeats."""

    arm: str
    right: float  # share of the judged repeats
    repeats: int  # judged ones
    repeat: int  # the one shown: the first wrong one, or the first if all are right
    label: str
    status: str
    answer: str
    alternatives: list[str]
    citations: list[str]
    rationale: str
    tools: list[ToolUse]  # the last ones, without the submission
    tools_total: int


@dataclass(frozen=True)
class Failure:
    """A probe on which at least two arms have different shares of right answers."""

    benchmark: str
    probe_id: str
    category: str
    trust_tags: list[str]
    question: str
    gold_answers: list[str]
    unanswerable: bool
    evidence: list[str]
    answers: list[ArmAnswer]  # without the arms that have no judged repeat


class _Traces:
    """The tool calls of the exam attempts; each trace file is read at most once."""

    def __init__(self, traces_dir: Path) -> None:
        self._dir = traces_dir
        self._read: dict[str, ToolCallsByAttempt] = {}

    def tools(self, arm: str, item: Graded) -> list[ToolUse]:
        """Return all calls of the attempt but the submission."""
        stream = f"{item.probe.instance_id}__{arm}"
        if stream not in self._read:
            self._read[stream] = exam_tool_calls(self._dir, stream)
        return [
            ToolUse(
                tool=record["tool"],
                args=_cut(_compact_json(record["args"]), _ARGS_LIMIT),
                result=_cut(record["result"], _RESULT_LIMIT),
                is_error=record["is_error"],
            )
            for record in self._read[stream].get((item.probe.probe_id, item.repeat), [])
            if record["tool"] != SUBMIT_ANSWER.name
        ]


def failures(
    store: ResultStore, traces_dir: Path, arms: Sequence[str]
) -> tuple[list[Failure], dict[str, int]]:
    """Return the probes on which the arms disagree, and how many each benchmark has.

    The benchmarks are in config order. Each has its probes with the largest difference between
    two arms first, and at most `PER_BENCHMARK` of them; the numbers count all.
    """
    judged: dict[tuple[str, str], dict[str, list[Graded]]] = defaultdict(dict)
    for arm in arms:
        for key, items in graded(store, arm).items():
            judged[key][arm] = items

    ranked: dict[str, list[tuple[Fraction, str]]] = defaultdict(list)
    for (benchmark, probe_id), by_arm in judged.items():
        shares = [_right_share(items) for items in by_arm.values()]
        difference = max(shares) - min(shares)
        if difference:
            ranked[benchmark].append((-difference, probe_id))

    traces = _Traces(traces_dir)
    found: list[Failure] = []
    counts: dict[str, int] = {}
    for benchmark in _benchmarks(store):
        if benchmark not in ranked:
            continue
        probes = sorted(ranked[benchmark])
        counts[benchmark] = len(probes)
        found += [
            _failure(benchmark, judged[benchmark, probe_id], traces)
            for _, probe_id in probes[:PER_BENCHMARK]
        ]
    return found, counts


def _benchmarks(store: ResultStore) -> list[str]:
    [run] = store.query("SELECT config FROM runs")
    return list(RunConfig.model_validate_json(run["config"]).benchmarks)


def _is_right(item: Graded) -> bool:
    return item.judgment.label in RIGHT_LABELS


def _right_share(items: Sequence[Graded]) -> Fraction:
    # Exact, so that equal differences are ties: as floats, 1 - 2/3 is not 1/3.
    return Fraction(sum(map(_is_right, items)), len(items))


def _failure(benchmark: str, by_arm: Mapping[str, Sequence[Graded]], traces: _Traces) -> Failure:
    probe = next(iter(by_arm.values()))[0].probe
    return Failure(
        benchmark=benchmark,
        probe_id=probe.probe_id,
        category=probe.category,
        trust_tags=list(probe.trust_tags),
        question=probe.question,
        gold_answers=probe.gold_answers,
        unanswerable=probe.answer_kind == "unanswerable",
        evidence=probe.evidence_source_ids,
        answers=[_arm_answer(arm, items, traces) for arm, items in by_arm.items()],
    )


def _arm_answer(arm: str, items: Sequence[Graded], traces: _Traces) -> ArmAnswer:
    shown = next((item for item in items if not _is_right(item)), items[0])
    tools = traces.tools(arm, shown)
    return ArmAnswer(
        arm=arm,
        right=float(_right_share(items)),
        repeats=len(items),
        repeat=shown.repeat,
        label=shown.judgment.label,
        status=shown.answer.status,
        answer=shown.answer.answer,
        alternatives=shown.answer.alternatives,
        citations=shown.answer.citations,
        rationale=shown.judgment.rationale,
        tools=tools[-_TOOLS_SHOWN:],
        tools_total=len(tools),
    )


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
