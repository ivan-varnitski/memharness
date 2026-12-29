"""What a benchmark adapter is, the adapter registry and stratified sampling."""

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from memh.envs.base import EnvInstance
from memh.schema import QAEpisode


class DataFile(BaseModel):
    """One file of a benchmark's data; `path` is relative to the benchmark's data directory."""

    model_config = ConfigDict(frozen=True)

    url: str
    sha256: str
    path: str
    licence: str
    size: int | None = None


class InstanceRef(BaseModel):
    """Names one instance of a benchmark."""

    model_config = ConfigDict(frozen=True)

    benchmark: str
    instance_id: str
    protocol: Literal["trust", "native"] = "trust"
    stratum: str = ""


class LoadedEpisode(BaseModel):
    """An episode and the map from its opaque source ids to dataset ids."""

    model_config = ConfigDict(frozen=True)

    episode: QAEpisode
    source_map: dict[str, str]
    probe_meta: dict[str, dict[str, Any]] = {}
    # by probe ID; facts for scoring only, never given to a model or a memory


@runtime_checkable
class BenchmarkAdapter(Protocol):
    """What the harness needs from a benchmark."""

    name: str
    kind: Literal["qa", "env"]

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """The data files needed for these options."""
        ...

    def prepare(self, data_dir: Path) -> None:
        """Process downloaded files; may do nothing."""
        ...

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """The instances to run."""
        ...

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Load one instance."""
        ...


@runtime_checkable
class EnvAdapter(Protocol):
    """What the harness needs from a benchmark whose instances are environments."""

    name: str
    kind: Literal["qa", "env"]  # "env"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """The data files needed for these options."""
        ...

    def prepare(self, data_dir: Path) -> None:
        """Process downloaded files; may do nothing."""
        ...

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """The instances to run."""
        ...

    def load_env(self, data_dir: Path, ref: InstanceRef) -> EnvInstance:
        """Load one instance."""
        ...


AnyAdapter = BenchmarkAdapter | EnvAdapter


@runtime_checkable
class Generated(Protocol):
    """An adapter whose questions were written by models, which must not answer them."""

    def generators(self, data_dir: Path, opts: dict[str, Any], seed: int) -> set[str]:
        """The models that wrote the data used with these options."""
        ...


@runtime_checkable
class Noted(Protocol):
    """An adapter with remarks for the report, such as which answer key is used."""

    def notes(self, opts: dict[str, Any]) -> list[str]:
        """The remarks that apply with these options; may be empty."""
        ...


class UnknownBenchmarkError(KeyError):
    """No adapter is registered under the given name."""


_adapters: dict[str, AnyAdapter] = {}


def register(adapter: AnyAdapter) -> None:
    """Add an adapter to the registry; its name must be new."""
    if adapter.name in _adapters:
        raise ValueError(f"benchmark already registered: {adapter.name}")
    _adapters[adapter.name] = adapter


def get_adapter(name: str) -> AnyAdapter:
    """Return the adapter registered under `name`."""
    if name not in _adapters:
        known = ", ".join(adapter_names()) or "none"
        raise UnknownBenchmarkError(f"unknown benchmark {name!r}; known: {known}")
    return _adapters[name]


def adapter_names() -> list[str]:
    """Registered names, sorted."""
    return sorted(_adapters)


def stratified_sample(
    refs: Sequence[InstanceRef], n_per_stratum: int, seed: int
) -> list[InstanceRef]:
    """Take up to `n_per_stratum` refs from each stratum, sorted by stratum and instance id."""
    if n_per_stratum < 1:
        raise ValueError(f"n_per_stratum must be at least 1, got {n_per_stratum}")
    strata: dict[str, list[InstanceRef]] = {}
    for ref in sorted(refs, key=lambda r: (r.stratum, r.instance_id, r.benchmark)):
        strata.setdefault(ref.stratum, []).append(ref)
    sample: list[InstanceRef] = []
    for stratum, members in strata.items():
        # A generator per stratum, so strata do not affect each other. A str seed is stable
        # across processes, unlike hash().
        rng = random.Random(f"{seed}:{stratum}")
        picked = rng.sample(members, min(n_per_stratum, len(members)))
        sample.extend(sorted(picked, key=lambda r: (r.instance_id, r.benchmark)))
    return sample
