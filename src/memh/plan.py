"""The plan of a run: which instance runs on which arm, in which order."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import memh.benchmarks
from memh.benchmarks.base import Generated, InstanceRef, UnknownBenchmarkError, get_adapter
from memh.config import Arm, FolderArm, RunConfig, arm_name
from memh.scoring.verdict import check_goalpost
from memh.trim import cut_refs, trim_refs

# A benchmark module registers its adapter when it is imported.
for _module in pkgutil.iter_modules(memh.benchmarks.__path__):
    importlib.import_module(f"memh.benchmarks.{_module.name}")


@dataclass(frozen=True)
class Job:
    """One instance to run on one arm."""

    ref: InstanceRef
    arm: Arm
    arm_name: str


class PlanError(ValueError):
    """The run cannot be planned."""


def build_plan(
    config: RunConfig,
    data_root: Path,
    *,
    only: Sequence[str] = (),
    arms: Sequence[str] = (),
) -> list[Job]:
    """Return the jobs of a run: benchmarks in config order, all arms of an instance together.

    `only` keeps the named benchmarks and `arms` the named arms. A config with `trim` keeps a
    sample of the instances of each benchmark, and so does the size of a benchmark.

    Raises:
        PlanError: a name, benchmark, option or goalpost cannot be used, the agent model
            wrote the questions of a benchmark, or nothing is left to run.
        FileNotFoundError: the data of a benchmark is missing.
    """
    try:
        check_goalpost(config.goalpost)
    except ValueError as error:
        raise PlanError(str(error)) from error
    _check_names(only, list(config.benchmarks), "benchmark")
    _check_names(arms, [arm_name(arm) for arm in config.arms], "arm")
    selected = [arm for arm in config.arms if not arms or arm_name(arm) in arms]

    jobs: list[Job] = []
    for benchmark in config.benchmarks:
        if only and benchmark not in only:
            continue
        covering = [
            arm for arm in selected if arm.benchmarks is None or benchmark in arm.benchmarks
        ]
        if arms and not covering:
            continue
        try:
            adapter = get_adapter(benchmark)
        except UnknownBenchmarkError as error:
            raise PlanError(error.args[0]) from error
        try:
            options, cut = config.options(benchmark), config.cut(benchmark)
            refs = adapter.instances(data_root / benchmark, options, config.seed)
            writers: set[str] = set()
            if isinstance(adapter, Generated):
                writers = adapter.generators(data_root / benchmark, options, config.seed)
        except ValueError as error:
            raise PlanError(f"cannot plan benchmark {benchmark!r}: {error}") from error
        agent = config.models.agent.model
        if agent in writers:
            raise PlanError(
                f"benchmark {benchmark!r}: the agent model {agent!r} generated its questions"
            )
        if config.trim is not None:
            refs = trim_refs(refs, config.trim, config.seed)
        elif cut is not None:
            refs = cut_refs(refs, cut, config.seed)
        jobs.extend(Job(ref, arm, arm_name(arm)) for ref in refs for arm in covering)
    if not jobs:
        raise PlanError("there are no jobs to run")
    return jobs


def needs_embedder(arm: Arm) -> bool:
    """True if the arm searches with the embedding model."""
    return isinstance(arm, FolderArm) and arm.semantic_search


def _check_names(given: Sequence[str], configured: list[str], kind: str) -> None:
    unknown = [name for name in given if name not in configured]
    if unknown:
        raise PlanError(
            f"not a configured {kind}: {', '.join(unknown)}; configured: {', '.join(configured)}"
        )
