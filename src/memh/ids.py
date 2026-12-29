"""Assign opaque source IDs to QAEpisodes."""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime

from memh.schema import QAEpisode, Source

# A source ID: 'src-' preceded by no letter/digit, followed by 4+ digits.
_SRC_RE = re.compile(r"(?<![A-Za-z0-9])(src-\d{4,})")


def assign(episode: QAEpisode) -> tuple[QAEpisode, dict[str, str]]:
    """Return a new episode with opaque source IDs and the opaque→dataset mapping.

    Sources are ordered by ascending timestamp (stable sort; ties keep input order).
    If any source lacks a timestamp, the whole episode stays in input order.

    Raises
    ------
    ValueError
        On duplicate dataset IDs, mixed aware/naive timestamps, or a probe
        referencing an unknown source.

    Returns
    -------
    A tuple of (new episode with opaque IDs, mapping from opaque ID to dataset ID).
    """
    sources = episode.sources

    # Duplicate dataset IDs?
    seen: set[str] = set()
    for src in sources:
        dsid = src.source_id
        if dsid in seen:
            raise ValueError(f"duplicate source ID '{dsid}'")
        seen.add(dsid)

    # Mixed timezone-aware and naive timestamps?
    has_aware = any(s.timestamp is not None and s.timestamp.tzinfo is not None for s in sources)
    has_naive = any(s.timestamp is not None and s.timestamp.tzinfo is None for s in sources)
    if has_aware and has_naive:
        raise ValueError("mixing timezone-aware and naive timestamps")

    # If any source has no timestamp, keep input order.
    has_none = any(s.timestamp is None for s in sources)

    if not has_none:

        def _ts_key(s: Source) -> datetime:
            assert s.timestamp is not None
            return s.timestamp

        sorted_sources = sorted(sources, key=_ts_key)
    else:
        sorted_sources = list(sources)

    # Assign opaque IDs.
    mapping: dict[str, str] = {}
    opaque_map: dict[str, str] = {}
    for idx, src in enumerate(sorted_sources, start=1):
        opaque = f"src-{idx:04d}"
        mapping[opaque] = src.source_id
        opaque_map[src.source_id] = opaque

    # Validate probe references.
    for p in episode.probes:
        for ref in p.evidence_source_ids:
            if ref not in opaque_map:
                raise ValueError(f"probe '{p.probe_id}' refers to unknown source '{ref}'")
        if p.asked_after_source is not None and p.asked_after_source not in opaque_map:
            raise ValueError(
                f"probe '{p.probe_id}' refers to unknown source '{p.asked_after_source}'"
            )

    # Build new sources with opaque IDs.
    new_sources = [
        s.model_copy(update={"source_id": f"src-{i + 1:04d}"}) for i, s in enumerate(sorted_sources)
    ]

    # Build new probes with translated references.
    new_probes = []
    for p in episode.probes:
        new_probes.append(
            p.model_copy(
                update={
                    "evidence_source_ids": [opaque_map[ref] for ref in p.evidence_source_ids],
                    "asked_after_source": opaque_map[p.asked_after_source]
                    if p.asked_after_source is not None
                    else None,
                }
            )
        )

    # Build new episode.
    new_ep = episode.model_copy(update={"sources": new_sources, "probes": new_probes})
    return new_ep, mapping


def cited_ids(citations: Iterable[str]) -> set[str]:
    """Return the set of source IDs named by *citations*.

    Each citation is scanned for source IDs matching ``src-`` followed by
    four or more digits, with no letter or digit directly before ``src``.

    A citation that contains no source ID stands for itself (whitespace
    stripped).  Empty or whitespace-only citations produce nothing.
    """
    result: set[str] = set()

    for citation in citations:
        # Empty or whitespace-only → produces nothing.
        if not citation.strip():
            continue

        ids = _SRC_RE.findall(citation)
        if ids:
            result.update(ids)
        else:
            # No source ID found; the citation stands for itself (stripped).
            result.add(citation.strip())

    return result
