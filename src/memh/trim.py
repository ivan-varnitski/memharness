"""Cut a run down to a few instances, probes and sources, so that it ends soon.

A `Trim` is set by hand for a whole run. A `Cut` belongs to the size of one benchmark and keeps
the question types in balance and the whole length of a history.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from pathlib import Path

from memh.benchmarks.base import BenchmarkAdapter, InstanceRef, LoadedEpisode
from memh.config import RunConfig, Trim
from memh.schema import Probe, Source
from memh.sizes import Cut


def trim_refs(refs: Sequence[InstanceRef], trim: Trim, seed: int) -> list[InstanceRef]:
    """Keep a seeded sample of the instances of each protocol, in the order given."""
    return _sample_refs(refs, trim.instances, seed, lambda ref: ref.protocol)


def cut_refs(refs: Sequence[InstanceRef], cut: Cut, seed: int) -> list[InstanceRef]:
    """Keep a seeded sample of the instances of each protocol and stratum, in the order given."""
    if cut.instances is None:
        return list(refs)
    return _sample_refs(refs, cut.instances, seed, lambda ref: f"{ref.protocol}:{ref.stratum}")


def trim_episode(loaded: LoadedEpisode, trim: Trim, seed: int) -> LoadedEpisode:
    """Keep a seeded sample of the probes, the sources they need and the latest of the others.

    The needed sources are kept even if they alone are more than the limit.
    """
    episode = loaded.episode
    probes = _sample_probes(episode.probes, trim.probes, f"{seed}:{episode.instance}")
    sources = _needed_and_others(episode.sources, probes, trim.sources, _latest)
    return _with_only(loaded, sources, probes)


def cut_episode(loaded: LoadedEpisode, cut: Cut, seed: int) -> LoadedEpisode:
    """Keep as many probes of every category, the sources they need and others spread evenly.

    The needed sources are kept even if they alone are more than the limit.
    """
    episode = loaded.episode
    probes = _balanced_probes(episode.probes, cut.probes, f"{seed}:{episode.instance}")
    sources = _needed_and_others(episode.sources, probes, cut.sources, _spread)
    return _with_only(loaded, sources, probes)


def load_episode(
    adapter: BenchmarkAdapter, data_root: Path, ref: InstanceRef, config: RunConfig
) -> LoadedEpisode:
    """Load an instance as the run uses it: trimmed, or cut to the size of its benchmark."""
    loaded = adapter.load(data_root / ref.benchmark, ref)
    if config.trim is not None:
        return trim_episode(loaded, config.trim, config.seed)
    cut = config.cut(ref.benchmark) if ref.benchmark in config.benchmarks else None
    return loaded if cut is None else cut_episode(loaded, cut, config.seed)


def _sample_refs(
    refs: Sequence[InstanceRef], limit: int, seed: int, group_of: Callable[[InstanceRef], str]
) -> list[InstanceRef]:
    """Keep a seeded sample of each group, in the order given."""
    groups: dict[str, list[InstanceRef]] = {}
    for ref in sorted(refs, key=lambda ref: ref.instance_id):
        groups.setdefault(group_of(ref), []).append(ref)
    kept: set[InstanceRef] = set()
    for group, members in groups.items():
        # A generator per group, so that groups do not affect each other.
        rng = random.Random(f"{seed}:{group}")
        kept.update(rng.sample(members, min(limit, len(members))))
    return [ref for ref in refs if ref in kept]


def _with_only(loaded: LoadedEpisode, sources: list[Source], probes: list[Probe]) -> LoadedEpisode:
    """A copy of the episode with these sources and probes and what belongs to them."""
    source_ids = {source.source_id for source in sources}
    probe_ids = {probe.probe_id for probe in probes}
    return loaded.model_copy(
        update={
            "episode": loaded.episode.model_copy(update={"sources": sources, "probes": probes}),
            "source_map": {
                key: value for key, value in loaded.source_map.items() if key in source_ids
            },
            "probe_meta": {
                key: value for key, value in loaded.probe_meta.items() if key in probe_ids
            },
        }
    )


def _sample_probes(probes: list[Probe], limit: int | None, seed: str) -> list[Probe]:
    if limit is None or len(probes) <= limit:
        return probes
    kept = sorted(random.Random(seed).sample(range(len(probes)), limit))
    return [probes[position] for position in kept]


def _balanced_probes(probes: list[Probe], limit: int | None, seed: str) -> list[Probe]:
    """Take one probe of each category in turn until there are `limit`."""
    if limit is None or len(probes) <= limit:
        return probes
    by_category: dict[str, list[int]] = {}
    for position, probe in enumerate(probes):
        by_category.setdefault(probe.category, []).append(position)
    rng = random.Random(seed)
    categories = sorted(by_category)
    # The first ones get the places that are left when the others already have their share.
    rng.shuffle(categories)
    turns: list[tuple[int, int, int]] = []  # round, place of the category, position of the probe
    for place, category in enumerate(categories):
        positions = by_category[category]
        rng.shuffle(positions)
        turns.extend((number, place, position) for number, position in enumerate(positions))
    return [probes[position] for position in sorted(turn[2] for turn in sorted(turns)[:limit])]


def _needed_and_others(
    sources: list[Source],
    probes: list[Probe],
    limit: int | None,
    choose: Callable[[list[int], int], list[int]],
) -> list[Source]:
    """The sources that the probes need; `choose` fills the free places with others."""
    if limit is None or len(sources) <= limit:
        return sources
    needed_ids = {one for probe in probes for one in probe.evidence_source_ids}
    needed_ids |= {probe.asked_after_source for probe in probes if probe.asked_after_source}
    needed: list[int] = []
    others: list[int] = []
    for position, source in enumerate(sources):
        (needed if source.source_id in needed_ids else others).append(position)
    room = limit - len(needed)
    chosen = choose(others, room) if room > 0 else []
    return [sources[position] for position in sorted(needed + chosen)]


def _latest(others: list[int], room: int) -> list[int]:
    return others[-room:]


def _spread(others: list[int], room: int) -> list[int]:
    """The middle one of each of `room` equal parts."""
    return [others[(2 * i + 1) * len(others) // (2 * room)] for i in range(room)]
