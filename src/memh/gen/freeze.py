"""The frozen file of a generated suite: a header line, then one episode per line."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from memh.benchmarks.base import LoadedEpisode
from memh.benchmarks.fetch import replacing
from memh.gen.base import GenError, Suite


class FrozenInfo(BaseModel):
    """The header; `sha256` is the hash of all bytes after the header line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suite: str
    version: int
    seed: int
    model: str
    checker: str | None = None  # the model that checked the probes, if one did
    episodes: int
    probes: int
    fallbacks: int
    sha256: str


def frozen_path(data_root: Path, suite: str, seed: int) -> Path:
    """Where the frozen file of a suite and seed is."""
    return data_root / "custom" / f"{suite}-s{seed}.jsonl"


def freeze(
    path: Path,
    episodes: Iterable[LoadedEpisode],
    *,
    suite: str,
    version: int,
    seed: int,
    model: str,
    fallbacks: Callable[[], int],
    checker: str | None = None,
) -> FrozenInfo:
    """Write the episodes to `path`, which appears only once it is complete.

    `fallbacks` is called after the last episode.

    Raises:
        GenError: there are no episodes, or one of them cannot be used.
    """
    prefix = f"custom-{suite}-s{seed}-"
    lines: list[bytes] = []
    instances: set[str] = set()
    probes: set[str] = set()
    for loaded in episodes:
        _check_episode(loaded, prefix, instances, probes)
        line = _line(loaded.model_dump(mode="json"))
        # A set, for one, has no fixed order, so the hash would differ from run to run.
        if LoadedEpisode.model_validate_json(line) != loaded:
            raise GenError(
                f"{loaded.episode.instance}: holds values that JSON cannot give back, "
                "such as a set or a tuple"
            )
        lines.append(line)
    if not lines:
        raise GenError(f"suite {suite!r} generated no episodes")

    body = b"".join(lines)
    info = FrozenInfo(
        suite=suite,
        version=version,
        seed=seed,
        model=model,
        checker=checker,
        episodes=len(instances),
        probes=len(probes),
        fallbacks=fallbacks(),
        sha256=hashlib.sha256(body).hexdigest(),
    )
    with replacing(path) as temporary:
        temporary.write_bytes(_line(info.model_dump()) + body)
    return info


def load_frozen(path: Path) -> tuple[FrozenInfo, list[LoadedEpisode]]:
    """Read a frozen file and check its hash and counts.

    Raises:
        GenError: the file is damaged.
        FileNotFoundError: there is no such file.
    """
    header, _, body = path.read_bytes().partition(b"\n")
    try:
        info = FrozenInfo.model_validate_json(header)
    except ValidationError as error:
        raise GenError(f"{path}: the header cannot be read") from error
    if hashlib.sha256(body).hexdigest() != info.sha256:
        raise GenError(f"{path}: the content does not match the hash in the header")
    try:
        episodes = [LoadedEpisode.model_validate_json(line) for line in body.split(b"\n")[:-1]]
    except ValidationError as error:
        raise GenError(f"{path}: an episode cannot be read: {error}") from error
    probes = sum(len(loaded.episode.probes) for loaded in episodes)
    if (len(episodes), probes) != (info.episodes, info.probes):
        raise GenError(
            f"{path}: the header counts {info.episodes} episodes and {info.probes} probes, "
            f"the file holds {len(episodes)} and {probes}"
        )
    return info, episodes


def load_suite(data_root: Path, suite: Suite, seed: int) -> tuple[FrozenInfo, list[LoadedEpisode]]:
    """Load the frozen file of a suite and seed, which must fit both and the suite's version.

    Raises:
        GenError: the file is damaged or holds another suite, seed or version.
        FileNotFoundError: the suite is not frozen with this seed.
    """
    path = frozen_path(data_root, suite.name, seed)
    try:
        info, episodes = load_frozen(path)
        if (info.suite, info.seed) != (suite.name, seed):
            raise GenError(f"{path}: the header says suite {info.suite!r} and seed {info.seed}")
        if info.version != suite.version:
            raise GenError(f"{path}: has version {info.version}, the suite has {suite.version}")
    except GenError as error:
        raise GenError(
            f"{error}; move the file away and run `memh gen {suite.name}` with seed {seed}"
        ) from error
    return info, episodes


def _check_episode(
    loaded: LoadedEpisode, prefix: str, instances: set[str], probes: set[str]
) -> None:
    """Check one episode and add its IDs to those seen before."""
    episode = loaded.episode
    instance = episode.instance
    if not instance.startswith(prefix):
        raise GenError(f"instance ID {instance!r} does not start with {prefix!r}")
    if instance in instances:
        raise GenError(f"two episodes have the instance ID {instance!r}")
    instances.add(instance)
    if not episode.probes:
        raise GenError(f"{instance}: the episode has no probes")
    sources = {source.source_id for source in episode.sources}
    for probe in episode.probes:
        if probe.probe_id in probes:
            raise GenError(f"{instance}: two probes have the ID {probe.probe_id!r}")
        probes.add(probe.probe_id)
        unknown = [one for one in probe.evidence_source_ids if one not in sources]
        if unknown:
            raise GenError(f"{probe.probe_id}: evidence is not a source of the episode: {unknown}")


def _line(value: dict[str, Any]) -> bytes:
    """One line of canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return text.encode("utf-8") + b"\n"
