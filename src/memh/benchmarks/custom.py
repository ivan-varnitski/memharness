"""The `custom` adapter: runs the suites that `memh gen` has frozen."""

import importlib
import pkgutil
import random
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

import memh.gen
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.gen.base import get_suite
from memh.gen.freeze import FrozenInfo, frozen_path, load_suite

# A suite module registers its suites when it is imported.
for _module in pkgutil.iter_modules(memh.gen.__path__):
    importlib.import_module(f"memh.gen.{_module.name}")

_INSTANCE_ID = re.compile(r"custom-([a-z][a-z0-9_]*)-s(-?[0-9]+)-.*", re.DOTALL)


class CustomOptions(BaseModel):
    """Options of the `custom` benchmark; without a seed, that of the run is used."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suites: list[str] = Field(min_length=1)
    seed: int | None = None
    episodes: int | None = Field(default=None, ge=1)  # of each suite; None for all

    @field_validator("suites")
    @classmethod
    def _known_and_no_repeats(cls, suites: list[str]) -> list[str]:
        for name in suites:
            get_suite(name)
        if len(set(suites)) != len(suites):
            raise ValueError("must not repeat a suite")
        return suites


class Custom:
    """Adapter for the generated suites."""

    name = "custom"
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """Nothing: the files are generated, not downloaded."""
        return []

    def prepare(self, data_dir: Path) -> None:
        """Do nothing."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """The episodes of the chosen suites, in the order of the options and the files."""
        return [
            InstanceRef(
                benchmark=self.name, instance_id=loaded.episode.instance, stratum=info.suite
            )
            for info, episodes in _chosen(data_dir, opts, seed)
            for loaded in episodes
        ]

    def generators(self, data_dir: Path, opts: dict[str, Any], seed: int) -> set[str]:
        """The models that generated the chosen suites."""
        return {info.model for info, _ in _chosen(data_dir, opts, seed)}

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Load one episode as it was frozen."""
        match = _INSTANCE_ID.fullmatch(ref.instance_id)
        if match:
            _, episodes = _load(data_dir, match[1], int(match[2]))
            for loaded in episodes:
                if loaded.episode.instance == ref.instance_id:
                    return loaded
        raise ValueError(f"unknown instance: {ref.instance_id!r}")


def _chosen(
    data_dir: Path, opts: dict[str, Any], seed: int
) -> list[tuple[FrozenInfo, list[LoadedEpisode]]]:
    """The frozen files that the options choose, in their order, with the episodes to run."""
    options = CustomOptions(**opts)
    suite_seed = seed if options.seed is None else options.seed
    chosen: list[tuple[FrozenInfo, list[LoadedEpisode]]] = []
    for suite in options.suites:
        info, episodes = _load(data_dir, suite, suite_seed)
        if options.episodes is not None:
            episodes = _most_categories(episodes, options.episodes, f"{suite_seed}:{suite}")
        chosen.append((info, episodes))
    return chosen


def _most_categories(episodes: list[LoadedEpisode], count: int, seed: str) -> list[LoadedEpisode]:
    """Take the episode that adds the most new categories, again and again; keep the order."""
    held = [{probe.category for probe in loaded.episode.probes} for loaded in episodes]
    left = list(range(len(episodes)))
    random.Random(seed).shuffle(left)
    covered: set[str] = set()
    kept: list[int] = []
    while left and len(kept) < count:
        added = [len(held[position] - covered) for position in left]
        best = left.pop(added.index(max(added)))  # the first of equals
        covered.update(held[best])
        kept.append(best)
    return [episodes[position] for position in sorted(kept)]


def _load(data_dir: Path, suite: str, seed: int) -> tuple[FrozenInfo, list[LoadedEpisode]]:
    """One frozen file, checked."""
    data_root = data_dir.parent
    try:
        return load_suite(data_root, get_suite(suite), seed)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{frozen_path(data_root, suite, seed)} is missing; make it with: "
            f"memh gen {suite} --config <run.yaml> --seed {seed} --data-dir {data_root}"
        ) from None


register(Custom())
