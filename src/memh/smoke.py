"""The configuration of `memh smoke`: a tiny run over every benchmark whose data is there."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import ValidationError

import memh.plan  # noqa: F401  (registers the benchmarks and the suites)
from memh.benchmarks.base import get_adapter
from memh.config import (
    ConfigError,
    FolderArm,
    JudgeValidation,
    ModelEndpoint,
    Models,
    RunConfig,
    Trim,
    describe,
)
from memh.gen.base import suite_names
from memh.gen.freeze import frozen_path
from memh.trim import trim_episode, trim_refs

__all__ = ["SMOKE_OPTIONS", "SMOKE_TRIM", "smoke_config", "trim_episode", "trim_refs"]

SMOKE_TRIM = Trim(instances=1, probes=2, sources=5)

# In run order. `smoke_config` adds the `suites` of `custom`, which depend on the frozen files.
SMOKE_OPTIONS: dict[str, dict[str, Any]] = {
    "longmemeval": {"setting": "S", "n_per_type": 1},
    "locomo": {},
    "memconflict": {"personas": 2, "n_per_type": 1},
    "beam": {"tiers": ["100k"]},
    "evermembench": {"topics": ["01"], "n": 10},
    "hipporag": {"datasets": ["musique"], "n": 10},
    "triggerbench": {"n_per_dimension": 1},
    "pmbench": {},
    # Uncut and never cleared, its conversation grows past 100k tokens.
    "memtrack": {"n": 1, "context_reset": "n_steps:4", "max_events": 12},
    "custom": {},
}


def smoke_config(
    agent: ModelEndpoint,
    judge: ModelEndpoint | None,
    gen: ModelEndpoint | None,
    data_root: Path,
    *,
    benchmarks: Sequence[str] = (),
    seed: int = 0,
) -> tuple[RunConfig, dict[str, str]]:
    """Return the config of the smoke run and why each skipped benchmark is skipped.

    `benchmarks` limits the choice.

    Raises:
        ValueError: a benchmark is unknown, none can be used, or the agent model would also
            judge or generate.
    """
    unknown = [name for name in benchmarks if name not in SMOKE_OPTIONS]
    if unknown:
        raise ValueError(
            f"unknown benchmark: {', '.join(unknown)}; known: {', '.join(SMOKE_OPTIONS)}"
        )
    used: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    for name, fixed in SMOKE_OPTIONS.items():
        if benchmarks and name not in benchmarks:
            continue
        options = deepcopy(fixed)
        if name == "custom":
            options["suites"] = _frozen_suites(data_root, seed)
        reason = _why_unusable(name, options, data_root, seed)
        if reason is None:
            used[name] = options
        else:
            skipped[name] = reason
    if not used:
        reasons = "; ".join(f"{name}: {reason}" for name, reason in skipped.items())
        raise ValueError(f"no benchmark can be run: {reasons}")
    try:
        config = RunConfig(
            run_name="smoke",
            models=Models(
                agent=agent,
                # A config must have a judge; this one is never called.
                judge=judge or agent.model_copy(update={"model": "unset-judge"}),
                gen=gen,
            ),
            arms=[
                FolderArm(type="folder", variant="raw"),
                FolderArm(type="folder", variant="curated"),
            ],
            benchmarks=used,
            repeats=1,
            concurrency=1,
            seed=seed,
            judge_validation=JudgeValidation(n=5),
            trim=SMOKE_TRIM,
        )
    except ValidationError as error:
        raise ConfigError(describe(error)) from error
    return config, skipped


def _frozen_suites(data_root: Path, seed: int) -> list[str]:
    return [suite for suite in suite_names() if frozen_path(data_root, suite, seed).is_file()]


def _why_unusable(name: str, options: dict[str, Any], data_root: Path, seed: int) -> str | None:
    """One line on why a benchmark cannot be run, or None if it can."""
    if name == "custom" and not options["suites"]:
        return f"no suite is frozen with seed {seed}; make one with `memh gen`"
    adapter = get_adapter(name)
    data_dir = data_root / name
    try:
        # An adapter may name its instances without looking at its data.
        for file in adapter.files(options):
            if not (data_dir / file.path).is_file():
                return f"{file.path} is missing; run `memh fetch-data`"
        if not adapter.instances(data_dir, options, seed):
            return "it has no instances"
    except (FileNotFoundError, ValueError) as error:
        lines = str(error).splitlines()
        return lines[0] if lines else type(error).__name__
    return None
