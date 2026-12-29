"""Evidence recall@k and NDCG@k for retrieval evaluation."""

import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from itertools import groupby
from math import log2
from operator import itemgetter
from typing import Literal

from memh.scoring.table import Cell, ProbeRow, ProbeTable
from memh.store import ResultStore


def recall_at(retrieved: Sequence[str], evidence: Sequence[str], k: int) -> float:
    """Share of the distinct *evidence* found among the first *k* distinct items of *retrieved*.

    Items are counted in order of first appearance.  Empty evidence or ``k < 1`` is
    a ``ValueError``.
    """
    if not evidence:
        raise ValueError("evidence must not be empty")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")

    evidence_set = set(evidence)
    seen: set[str] = set()
    distinct_count = 0
    found = 0

    for item in retrieved:
        if item in seen:
            continue
        seen.add(item)
        distinct_count += 1
        if item in evidence_set:
            found += 1
        if distinct_count == k:
            break

    return found / len(evidence_set)


def recall_any_at(retrieved: Sequence[str], evidence: Sequence[str], k: int) -> float:
    """1 if any of the *evidence* is among the items that `recall_at` looks at, else 0.

    Raises ValueError as `recall_at` does.
    """
    return float(recall_at(retrieved, evidence, k) > 0)


def recall_all_at(retrieved: Sequence[str], evidence: Sequence[str], k: int) -> float:
    """1 if all of the *evidence* is among the items that `recall_at` looks at, else 0.

    Raises ValueError as `recall_at` does.
    """
    return float(recall_at(retrieved, evidence, k) == 1)


def ndcg_at(retrieved: Sequence[str], evidence: Sequence[str], k: int) -> float:
    """NDCG with binary relevance over the items that `recall_at` looks at.

    It is computed as the authors of LongMemEval do, who do not discount the second place.
    Raises ValueError as `recall_at` does.
    """
    if recall_at(retrieved, evidence, k) == 0:  # also checks the arguments
        return 0.0
    relevant = set(evidence)
    ranked = list(dict.fromkeys(retrieved))[:k]
    found = [rank for rank, item in enumerate(ranked, start=1) if item in relevant]
    ideal = range(1, min(k, len(relevant)) + 1)
    return _dcg(found) / _dcg(ideal)


def _dcg(ranks: Sequence[int]) -> float:
    """Return the DCG of relevant items at these ranks, which start at 1."""
    return sum(1.0 if rank == 1 else 1 / log2(rank) for rank in ranks)


_METRICS = {"recall_any": recall_any_at, "recall_all": recall_all_at, "ndcg": ndcg_at}

# `retrieved_source_ids` is null if the memory system does not report sources, but also if the
# agent did not search. Any attempt of the arm in the whole store with a list, even an empty one,
# shows that the system reports them; a null then means that nothing was found.
_QUERY = """
SELECT a.benchmark, a.probe_id, a.instance_id,
    coalesce(a.retrieved_source_ids, '[]') AS retrieved_source_ids,
    p.category, p.trust_tags, p.evidence_source_ids
FROM attempts a
JOIN probes p ON p.probe_id = a.probe_id AND p.instance_id = a.instance_id
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
WHERE a.arm = ? AND a.benchmark = ? AND a.tta_offset = -1 AND a.error IS NULL
    AND i.protocol = ?
    AND EXISTS (
        SELECT 1 FROM attempts r WHERE r.arm = a.arm AND r.retrieved_source_ids IS NOT NULL
    )
ORDER BY a.probe_id, a."repeat"
"""


def native_retrieval(
    store: ResultStore,
    arm: str,
    benchmark: str,
    ks: Sequence[int] = (5, 10),
    *,
    protocol: Literal["trust", "native"] = "native",
    metrics: Mapping[str, Callable[[Sequence[str], Sequence[str], int], float]] = _METRICS,
) -> ProbeTable:
    """Build one row per probe with evidence under a protocol: each metric's mean over its repeats.

    The cells are named `<name>@<k>` for each name in *metrics* and each *k* in *ks*. Every
    exam attempt without an error counts; one that retrieved nothing scores 0. An arm that reports
    sources in none of its attempts, of any kind and benchmark, has no rows.
    """
    table: ProbeTable = []
    found = store.query(_QUERY, [arm, benchmark, protocol])
    for probe_id, group in groupby(found, key=itemgetter("probe_id")):
        attempts = list(group)
        first = attempts[0]
        evidence = json.loads(first["evidence_source_ids"])
        if not evidence:
            continue
        retrieved = [json.loads(attempt["retrieved_source_ids"]) for attempt in attempts]
        table.append(
            ProbeRow(
                benchmark=first["benchmark"],
                probe_id=probe_id,
                instance_id=first["instance_id"],
                category=first["category"],
                trust_tags=tuple(json.loads(first["trust_tags"])),
                cells={
                    f"{name}@{k}": Cell(
                        statistics.fmean(metric(ids, evidence, k) for ids in retrieved), 1.0
                    )
                    for k in ks
                    for name, metric in metrics.items()
                },
            )
        )
    return table
