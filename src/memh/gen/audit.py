"""Human audit of a generated suite: export a sample of its probes for a person to check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from memh.benchmarks.base import LoadedEpisode
from memh.gen.base import GenError
from memh.judge.audit import AuditError, draw_in_turn, write_csv
from memh.schema import Probe, Source

_COLUMNS = (
    "probe_id",
    "category",
    "question",
    "gold_answers",
    "older",
    "newer",
    "premise",
    "based_on",
    "ok",
    "note",
)


def export_suite_sample(
    episodes: Sequence[LoadedEpisode], path: Path, *, n: int | None = None, seed: int = 0
) -> int:
    """Write up to `n` probes to a new CSV file and return their number.

    Without `n`, 10% of the probes are taken, rounded up. The categories are taken in turn.

    Raises:
        GenError: `n` is below 1, there are no probes, or the file exists.
    """
    if n is not None and n < 1:
        raise GenError(f"n must be at least 1, got {n}")
    strata: dict[tuple[str, ...], list[tuple[LoadedEpisode, Probe]]] = {}
    for loaded in episodes:
        for probe in loaded.episode.probes:
            strata.setdefault((probe.category,), []).append((loaded, probe))
    total = sum(map(len, strata.values()))
    if not total:
        raise GenError("there are no probes to export")
    sample = draw_in_turn(strata, (total + 9) // 10 if n is None else n, seed)
    try:
        write_csv(path, _COLUMNS, [_cells(loaded, probe) for loaded, probe in sample])
    except AuditError as error:
        raise GenError(str(error)) from error
    return len(sample)


def _cells(loaded: LoadedEpisode, probe: Probe) -> list[str]:
    """The row of one probe, in the order of the columns."""
    meta = loaded.probe_meta.get(probe.probe_id, {})
    sources = {source.source_id: source for source in loaded.episode.sources}
    return [
        probe.probe_id,
        probe.category,
        probe.question,
        "\n".join(probe.gold_answers),
        _statement(meta.get("older"), sources),
        _statement(meta.get("newer"), sources),
        meta.get("premise", ""),
        meta.get("based_on", ""),
        "",
        "",
    ]


def _statement(statement: dict[str, Any] | None, sources: dict[str, Source]) -> str:
    """A value with the date of its source and its quote; empty if there is none."""
    if statement is None:
        return ""
    moment = sources[statement["source_id"]].timestamp
    day = "no date" if moment is None else moment.date().isoformat()
    return f"{statement['value']} ({day}): {statement['quote']}"
