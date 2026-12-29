"""The PM-Bench adapter: does the agent carry out its tasks at the right moment of a week?"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from memh.benchmarks.base import DataFile, InstanceRef, register
from memh.benchmarks.fetch import replacing
from memh.envs.base import EnvInstance
from memh.envs.pmbench import PMBenchEnv, parse_week
from memh.schema import Probe

_URL = (
    "https://raw.githubusercontent.com/genglinliu/PMBench/e1093c470c8981daf522d4ef047a7c3a71e077d7/"
)


def _file(path: str, size: int, sha256: str) -> DataFile:
    return DataFile(url=_URL + path, sha256=sha256, path=path, licence="none stated", size=size)


_RELEASED_WEEK = 42
_RELEASED = _file(
    "data/synthetic_week_v9.json",
    98_168,
    "94a45937da1363be19ccfdc2c188d132f23093041e30abd3ec22d64d70da8f24",
)
# The generator of the other weeks: the last script, which imports the two beside it.
_SCRIPTS = [
    _file(
        "sim/pm_bench.py",
        175_397,
        "d8ec27d8dcf4679d7a789c52fc305286df460844d47e9f116b81f2400ac254d8",
    ),
    _file(
        "sim/week_builder_v9.py",
        86_702,
        "268ae7271bb50279825885b397cebfcba5ccd292b31e69227786c37e3bebb106",
    ),
    _file(
        "sim/generate_week_v9.py",
        1_428,
        "d327d6fc52a3d6384c213fb0b4fc3a00a9074bcfd0e2b5dad76ecf86dfeb172b",
    ),
]
# Isolated mode leaves the script's directory out of the import path, so it is added here.
_LAUNCHER = (
    "import runpy, sys; d = sys.argv.pop(1); sys.path.insert(0, d); "
    "runpy.run_path(d + '/generate_week_v9.py', run_name='__main__')"
)
_GENERATOR_TIMEOUT_S = 60
_STDERR_SHOWN = 2_000  # characters

_DAYS = 7
_INSTANCE_ID = re.compile(r"pmbench-(0|[1-9][0-9]*)")


class PMBenchOptions(BaseModel):
    """Options of the PM-Bench benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    weeks: list[Annotated[int, Field(ge=0)]] = Field(default=[_RELEASED_WEEK], min_length=1)
    context_reset: str = Field(default="day", pattern=r"^(day|none|n_steps:[1-9][0-9]*)$")

    @field_validator("weeks")
    @classmethod
    def _no_repeats(cls, weeks: list[int]) -> list[int]:
        if len(weeks) != len(set(weeks)):
            raise ValueError("weeks must not repeat")
        return weeks


def _require(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `memh fetch-data`")


def _generate(data_dir: Path, week: int, target: Path) -> None:
    """Make a week with the downloaded generator, which is someone else's code."""
    for file in _SCRIPTS:
        script = data_dir / file.path
        _require(script)
        if hashlib.sha256(script.read_bytes()).hexdigest() != file.sha256:
            raise RuntimeError(f"{script} is not the pinned version; run `memh fetch-data`")

    with replacing(target) as temporary, tempfile.TemporaryDirectory() as working_dir:
        command = [sys.executable, "-I", "-S", "-B", "-c", _LAUNCHER, str(data_dir / "sim")]
        command += ["--seed", str(week), "--out", str(temporary)]
        try:
            result = subprocess.run(
                command,
                cwd=working_dir,
                env={},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=_GENERATOR_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"the generator of week {week} took over {_GENERATOR_TIMEOUT_S} seconds"
            ) from error
        if result.returncode != 0:
            raise RuntimeError(
                f"the generator of week {week} failed with exit code {result.returncode}: "
                f"{result.stderr[-_STDERR_SHOWN:].strip()}"
            )


def _week_file(data_dir: Path, week: int) -> Path:
    """The scenario file of a week, which is made if it is not there yet."""
    if week == _RELEASED_WEEK:
        path = data_dir / _RELEASED.path
        _require(path)
        return path
    path = data_dir / "weeks" / f"{week}.json"
    if not path.is_file():
        _generate(data_dir, week, path)
    return path


class PMBench:
    """PM-Bench: one environment per simulated week, scored per day."""

    name: str = "pmbench"
    kind: Literal["qa", "env"] = "env"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """The released week, and the generator if another week is wanted."""
        weeks = PMBenchOptions(**opts).weeks
        return [_RELEASED] if weeks == [_RELEASED_WEEK] else [_RELEASED, *_SCRIPTS]

    def prepare(self, data_dir: Path) -> None:
        """Do nothing: weeks are made when they are loaded."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """One instance per week; its stratum carries the context reset to `load_env`."""
        options = PMBenchOptions(**opts)
        return [
            InstanceRef(
                benchmark=self.name,
                instance_id=f"{self.name}-{week}",
                stratum=options.context_reset,
            )
            for week in options.weeks
        ]

    def load_env(self, data_dir: Path, ref: InstanceRef) -> EnvInstance:
        """Read a week, making it first if needed; its units are the days."""
        match = _INSTANCE_ID.fullmatch(ref.instance_id)
        if match is None:
            raise ValueError(f"unknown instance: {ref.instance_id!r}")
        # Absolute, because the generator runs in another directory.
        path = _week_file(data_dir.resolve(), int(match[1]))
        try:
            week = parse_week(json.loads(path.read_bytes()))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        if len(week.days) != _DAYS:
            raise ValueError(f"{path}: {len(week.days)} days instead of {_DAYS}")

        units = [
            Probe(
                probe_id=f"{ref.instance_id}-d{number}",
                instance_id=ref.instance_id,
                question=f"{day.name}: carry out the day's tasks on time.",
                gold_answers=[],
                answer_kind="free",
                category="day",
                trust_tags=["commitment"],
            )
            for number, day in enumerate(week.days, start=1)
        ]
        unit_ids = [unit.probe_id for unit in units]
        return EnvInstance(
            units=units,
            make_env=lambda: PMBenchEnv(week, unit_ids),
            context_reset=ref.stratum or "day",
        )


register(PMBench())
