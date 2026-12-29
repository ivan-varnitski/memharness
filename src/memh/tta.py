"""Time-to-answerable: which probes are also asked soon after their evidence has arrived."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from memh.schema import Probe


def eligible(probe: Probe) -> bool:
    """True for an answerable probe with exactly one distinct evidence source."""
    return probe.answer_kind != "unanswerable" and len(set(probe.evidence_source_ids)) == 1


def select(probes: Mapping[str, Sequence[Probe]], n: int, seed: int) -> dict[str, frozenset[str]]:
    """Choose up to `n` eligible probes of each benchmark and return their IDs."""
    chosen: dict[str, frozenset[str]] = {}
    for benchmark, candidates in probes.items():
        ids = sorted(probe.probe_id for probe in candidates if eligible(probe))
        # A generator per benchmark, so that benchmarks do not affect each other.
        rng = random.Random(f"{seed}:{benchmark}:tta")
        chosen[benchmark] = frozenset(rng.sample(ids, min(n, len(ids))))
    return chosen
