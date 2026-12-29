"""How the exam attempts of every arm ended."""

from __future__ import annotations

from dataclasses import dataclass

from memh.store import ResultStore

# An attempt with environment scores needs no judge.
_COUNTS = """
SELECT a.benchmark, a.arm,
    count(*) FILTER (WHERE a.error IS NULL) AS finished,
    count(*) FILTER (WHERE a.error <> 'planned') AS errors,
    count(*) FILTER (WHERE a.error = 'planned') AS planned,
    count(*) FILTER (WHERE a.error IS NULL AND j.label IS NULL AND s.probe_id IS NULL) AS unjudged
FROM attempts a
JOIN instances i ON i.benchmark = a.benchmark AND i.instance_id = a.instance_id
LEFT JOIN judgments j
    ON j.probe_id = a.probe_id AND j.arm = a.arm
    AND j."repeat" = a."repeat" AND j.tta_offset = a.tta_offset
LEFT JOIN (SELECT DISTINCT probe_id, arm, "repeat", tta_offset FROM env_native_scores) s
    ON s.probe_id = a.probe_id AND s.arm = a.arm
    AND s."repeat" = a."repeat" AND s.tta_offset = a.tta_offset
WHERE a.tta_offset = -1 AND i.protocol = 'trust'
GROUP BY a.benchmark, a.arm
"""


@dataclass(frozen=True)
class AttemptCounts:
    """How many attempts of one arm in one benchmark ended in which way."""

    finished: int = 0
    errors: int = 0
    planned: int = 0
    unjudged: int = 0


def attempt_counts(store: ResultStore) -> dict[tuple[str, str], AttemptCounts]:
    """Count the exam attempts on `trust` instances by benchmark and arm."""
    return {
        (row["benchmark"], row["arm"]): AttemptCounts(
            row["finished"], row["errors"], row["planned"], row["unjudged"]
        )
        for row in store.query(_COUNTS)
    }
