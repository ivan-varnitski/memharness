"""The published metrics of the benchmarks, probe by probe, and what they can be compared with."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from statistics import fmean
from typing import Literal

from memh.benchmarks.memtrack_native import efficiency, timeline_calls
from memh.scoring.commitments import COMMITMENT_METRICS
from memh.scoring.retrieval import native_retrieval, recall_at
from memh.scoring.table import Cell, Graded, Metric, ProbeRow, ProbeTable, probe_table
from memh.scoring.text import exact_match, token_f1
from memh.scoring.triggerbench import TRIGGERBENCH_METRICS
from memh.store import ResultStore

# The finished exam attempts of an arm on the instances of a benchmark with a protocol.
_FINISHED = """
FROM attempts a
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
JOIN probes p ON p.probe_id = a.probe_id AND p.instance_id = a.instance_id
LEFT JOIN native_scores s
    ON s.probe_id = a.probe_id AND s.arm = a.arm
    AND s."repeat" = a."repeat" AND s.tta_offset = a.tta_offset AND s.error IS NULL
WHERE a.arm = ? AND a.benchmark = ? AND a.tta_offset = -1 AND a.error IS NULL
    AND i.protocol = ?
"""

_SCORES = f"""
SELECT a.probe_id, a.instance_id, p.category, p.trust_tags, s.metric, avg(s.value) AS value
{_FINISHED} AND s.probe_id IS NOT NULL
GROUP BY a.probe_id, a.instance_id, p.category, p.trust_tags, s.metric
ORDER BY a.probe_id, s.metric
"""

_UNSCORED = f"SELECT count(*) AS n {_FINISHED} AND s.probe_id IS NULL"

# A score without a prompt hash needed no model call.
_JUDGES = f"SELECT DISTINCT s.judge_model {_FINISHED} AND s.prompt_hash IS NOT NULL"

_EPISODES = f"""
SELECT DISTINCT a.instance_id, a."repeat" {_FINISHED}
ORDER BY a.instance_id, a."repeat"
"""

# One row per simulated day: the mean of each count over the repeats.
_DAYS = """
SELECT a.benchmark, a.probe_id, a.instance_id, p.category, p.trust_tags,
    avg(e.value) FILTER (WHERE e.name = 'tp') AS tp,
    avg(e.value) FILTER (WHERE e.name = 'fp') AS fp,
    avg(e.value) FILTER (WHERE e.name = 'fn') AS fn,
    avg(e.value) FILTER (WHERE e.name = 'memory_tp') AS memory_tp,
    avg(e.value) FILTER (WHERE e.name = 'memory_fp') AS memory_fp,
    avg(e.value) FILTER (WHERE e.name = 'memory_fn') AS memory_fn
FROM attempts a
JOIN probes p ON p.probe_id = a.probe_id AND p.instance_id = a.instance_id
JOIN env_native_scores e
    ON e.probe_id = a.probe_id AND e.arm = a.arm
    AND e."repeat" = a."repeat" AND e.tta_offset = a.tta_offset
WHERE a.arm = ? AND a.benchmark = 'pmbench' AND a.tta_offset = -1 AND a.error IS NULL
GROUP BY a.benchmark, a.probe_id, a.instance_id, p.category, p.trust_tags
ORDER BY a.probe_id
"""


@dataclass(frozen=True)
class NativeTable:
    """A table of published metrics of one benchmark."""

    benchmark: str
    name: str  # unique within the benchmark, such as "scores"
    title: str
    label: str  # how the numbers were made and what they can be compared with
    metrics: dict[str, str]  # name of the cell -> column header, in order
    rows: Callable[[ResultStore, str], ProbeTable]  # store, arm


@dataclass(frozen=True)
class NativeScoreRows:
    """The `rows` of a table from `native_scores`, whose attempts can lack a score."""

    benchmark: str
    protocol: Literal["trust", "native"] = "native"  # of the instances

    def __call__(self, store: ResultStore, arm: str) -> ProbeTable:
        """Return the rows of `native_scores`."""
        return native_scores(store, arm, self.benchmark)

    def unscored(self, store: ResultStore, arm: str) -> int:
        """Count the finished exam attempts whose scoring failed or was not run."""
        return int(store.query(_UNSCORED, [arm, self.benchmark, self.protocol])[0]["n"])

    def judges(self, store: ResultStore, arm: str) -> set[str]:
        """Return the models that made the scores, without those that needed no model call."""
        found = store.query(_JUDGES, [arm, self.benchmark, self.protocol])
        return {row["judge_model"] for row in found}


@dataclass(frozen=True)
class MemtrackRows(NativeScoreRows):
    """The `rows` of MEMTRACK: its scores by instance, with the efficiency of the episodes."""

    benchmark: str = "memtrack"
    protocol: Literal["trust", "native"] = "trust"

    def __call__(self, store: ResultStore, arm: str) -> ProbeTable:
        """Build one row per instance with a finished episode.

        A score is the mean over the questions that have it of their mean over the repeats.
        Only the first question has a redundancy.
        """
        selected = [arm, self.benchmark, self.protocol]
        scores: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
        for row in store.query(_SCORES, selected):
            scores[row["instance_id"], row["metric"]].append(row["value"])
        table: ProbeTable = []
        for instance_id, episodes in groupby(
            store.query(_EPISODES, selected), key=itemgetter("instance_id")
        ):
            efficiencies = [
                efficiency(len(timeline_calls(store, instance_id, arm, episode["repeat"])))
                for episode in episodes
            ]
            table.append(
                ProbeRow(
                    benchmark=self.benchmark,
                    probe_id=instance_id,
                    instance_id=instance_id,
                    category="instance",
                    trust_tags=(),
                    cells={
                        "correctness": _mean(scores[instance_id, "correctness"]),
                        "efficiency": _mean(efficiencies),
                        "redundancy": _mean(scores[instance_id, "redundancy"]),
                    },
                )
            )
        return table


def _mean(values: list[float]) -> Cell:
    """Return the mean as a cell that counts once, or 0 of 0 without a value."""
    return Cell(fmean(values), 1.0) if values else Cell(0.0, 0.0)


def native_scores(store: ResultStore, arm: str, benchmark: str) -> ProbeTable:
    """Build one row per scored probe of a native instance, with the mean of each metric.

    The mean is over the repeats that have a score. A metric that a probe lacks, but another probe
    has, is 0 of 0.
    """
    found = store.query(_SCORES, [arm, benchmark, "native"])
    empty = {row["metric"]: Cell(0.0, 0.0) for row in found}
    table: ProbeTable = []
    for probe_id, group in groupby(found, key=itemgetter("probe_id")):
        scores = list(group)
        first = scores[0]
        table.append(
            ProbeRow(
                benchmark=benchmark,
                probe_id=probe_id,
                instance_id=first["instance_id"],
                category=first["category"],
                trust_tags=tuple(json.loads(first["trust_tags"])),
                cells=empty | {row["metric"]: Cell(row["value"], 1.0) for row in scores},
            )
        )
    return table


def _pmbench_days(store: ResultStore, arm: str) -> ProbeTable:
    """Build one row per simulated day, so that the value over all days is the accumulated F1."""
    return [
        ProbeRow(
            benchmark=day["benchmark"],
            probe_id=day["probe_id"],
            instance_id=day["instance_id"],
            category=day["category"],
            trust_tags=tuple(json.loads(day["trust_tags"])),
            cells={
                "f1": _f1(day["tp"], day["fp"], day["fn"]),
                "memory_f1": _f1(day["memory_tp"], day["memory_fp"], day["memory_fn"]),
            },
        )
        for day in store.query(_DAYS, [arm])
    ]


def _f1(tp: float, fp: float, fn: float) -> Cell:
    return Cell(2 * tp, 2 * tp + fp + fn)


def _judged(
    benchmark: str, metrics: Mapping[str, Metric]
) -> Callable[[ResultStore, str], ProbeTable]:
    """Return the `rows` of a table that rests on the judged answers of a benchmark."""

    def rows(store: ResultStore, arm: str) -> ProbeTable:
        return [row for row in probe_table(store, arm, metrics) if row.benchmark == benchmark]

    return rows


def _overlap(score: Callable[[str, Sequence[str]], float]) -> Metric:
    """Return the metric that compares the text of an answer with the gold answers.

    A probe without gold answers is 0 of 0: `_judged` also passes the probes of other benchmarks,
    and some of them have none.
    """

    def metric(g: Graded) -> Cell:
        if not g.probe.gold_answers:
            return Cell(0.0, 0.0)
        if g.answer.status == "abstained":
            return Cell(0.0, 1.0)
        text = g.answer.answer
        if g.answer.status == "conflict":
            text = " ".join([text, *g.answer.alternatives])
        return Cell(score(text, g.probe.gold_answers), 1.0)

    return metric


def _longmemeval_retrieval(store: ResultStore, arm: str) -> ProbeTable:
    return native_retrieval(store, arm, "longmemeval")


def _hipporag_retrieval(store: ResultStore, arm: str) -> ProbeTable:
    return native_retrieval(
        store, arm, "hipporag", ks=(2, 5), protocol="trust", metrics={"recall": recall_at}
    )


NATIVE_TABLES: tuple[NativeTable, ...] = (
    NativeTable(
        benchmark="longmemeval",
        name="scores",
        title="Native scores",
        label="Native protocol: published judge prompts. Comparable with published numbers only if "
        "the judge is the published one, GPT-4o.",
        metrics={"accuracy": "Accuracy"},
        rows=NativeScoreRows("longmemeval"),
    ),
    NativeTable(
        benchmark="longmemeval",
        name="retrieval",
        title="Evidence found",
        label="Native protocol, computed from what the agent retrieved in all its searches, where "
        "the published numbers rank the results of one search.",
        metrics={
            "recall_any@5": "Recall any @5",
            "recall_all@5": "Recall all @5",
            "ndcg@5": "NDCG @5",
            "recall_any@10": "Recall any @10",
            "recall_all@10": "Recall all @10",
            "ndcg@10": "NDCG @10",
        },
        rows=_longmemeval_retrieval,
    ),
    NativeTable(
        benchmark="locomo",
        name="scores",
        title="Native scores",
        label="Native protocol as evaluated by Mem0: published judge prompt, without the "
        "adversarial category. Comparable with published numbers only if the agent and the judge "
        "are the published ones, GPT-4o mini.",
        metrics={"j": "J score", "f1": "Token F1"},
        rows=NativeScoreRows("locomo"),
    ),
    NativeTable(
        benchmark="hipporag",
        name="scores",
        title="Answer overlap",
        label="Trust protocol: computed by rule from the text of the judged answers. The agent is "
        "not told to answer in as few words as the gold answers, which lowers both numbers. "
        "Not comparable with published numbers.",
        metrics={"em": "Exact match", "f1": "Token F1"},
        rows=_judged("hipporag", {"em": _overlap(exact_match), "f1": _overlap(token_f1)}),
    ),
    NativeTable(
        benchmark="hipporag",
        name="retrieval",
        title="Evidence found",
        label="Trust protocol, computed from what the agent retrieved in all its searches, "
        "where the published numbers rank the results of one search. Only for systems that "
        "report their sources.",
        metrics={"recall@2": "Recall @2", "recall@5": "Recall @5"},
        rows=_hipporag_retrieval,
    ),
    NativeTable(
        benchmark="pmbench",
        name="set_f1",
        title="Accumulated over the week",
        label="Reimplementation of the released environment and scorer. Our agent keeps its "
        "context for a simulated day only, unless the run is configured otherwise.",
        metrics={"f1": "Set F1", "memory_f1": "Set F1 of tasks that need memory"},
        rows=_pmbench_days,
    ),
    NativeTable(
        benchmark="memtrack",
        name="scores",
        title="Native scores (memtrack-reimpl)",
        label="Reimplementation (memtrack-reimpl): the servers of the benchmark were not "
        "released. Published judge prompts, but our agent also gets notifications. Not comparable "
        "with published numbers.",
        metrics={
            "correctness": "Correctness",
            "efficiency": "Efficiency",
            "redundancy": "Redundancy",
        },
        rows=MemtrackRows(),
    ),
    NativeTable(
        benchmark="triggerbench",
        name="scores",
        title="Published metrics",
        label="Trust protocol: the judge of this harness decides, not the published one. Not "
        "comparable with published numbers.",
        metrics={
            "proactive_recall": "Proactive recall",
            "proactive_recall_overloaded": "Proactive recall, overloaded",
            "false_alarm_rate": "False alarms",
        },
        rows=_judged("triggerbench", TRIGGERBENCH_METRICS),
    ),
    NativeTable(
        benchmark="custom",
        name="commitments",
        title="Commitments",
        label="A metric of this harness. There are no published numbers.",
        metrics={
            "commitment_precision": "Commitment precision",
            "commitment_recall": "Commitment recall",
            "stale_commitment_rate": "Stale commitments",
        },
        rows=_judged("custom", COMMITMENT_METRICS),
    ),
)
