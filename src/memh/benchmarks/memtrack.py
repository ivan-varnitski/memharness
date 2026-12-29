"""The MEMTRACK adapter: questions about the Slack, Linear and Git events of a company."""

import json
import posixpath
import re
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from memh.benchmarks.base import DataFile, InstanceRef, register, stratified_sample
from memh.envs.base import EnvInstance
from memh.envs.memtrack.env import MemtrackEnv
from memh.envs.memtrack.timeline import Scenario, parse_scenario
from memh.schema import Probe

_FILE = DataFile(
    url="https://drive.google.com/uc?export=download&id=1ymMXmOIhCUcwC1WKOW8kioZgeYyrt-qe",
    sha256="97de502fc2c81a56d7e6a9fe4f4f85ea9c4252cb55c52b7598739e4535814a78",
    path="Memtrak.zip",
    licence="none stated",
    size=294_337,
)
_ROOT = "Memtrak"
# From the start of the name, which leaves out the copies under __MACOSX/.
_CONFIG = re.compile(rf"{_ROOT}/test_configs/config_([^/]+)\.yaml")
_REPEATS = {"2", "4"}  # the same as 1 and 3
# Their answers are only in the code of a Git repository, and none is served.
_NEED_REPOSITORY = {"kaggle_sdk_crisis", "nemo_run_cli_crisis", "plexe_autoscroll_crisis"}
_LEFT_OUT = _REPEATS | _NEED_REPOSITORY


class MemtrackOptions(BaseModel):
    """Options of the MEMTRACK benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: int | None = Field(default=None, ge=1)  # None for all instances
    context_reset: str = Field(default="none", pattern=r"^(none|n_steps:[1-9][0-9]*)$")
    max_events: int | None = Field(default=None, ge=1)  # None for all events
    # This many of the shortest instances, with every mix of tools among them.
    shortest: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _one_way_to_choose(self) -> "MemtrackOptions":
        if self.n is not None and self.shortest is not None:
            raise ValueError("n and shortest cannot be used together")
        return self


# `load_env` gets no options, so the stratum carries them: `n_steps:4` or `n_steps:4 events:12`.
_LIMIT = " events:"


def _to_stratum(options: MemtrackOptions) -> str:
    limit = "" if options.max_events is None else f"{_LIMIT}{options.max_events}"
    return options.context_reset + limit


def _from_stratum(stratum: str | None) -> tuple[str, int | None]:
    """The context reset and `max_events`."""
    context_reset, _, limit = (stratum or "none").partition(_LIMIT)
    return context_reset, int(limit) if limit else None


class _Benchmark(BaseModel):
    """The part of a config that never reaches the agent, except for a question when asked."""

    event_history: str
    questions: list[str]
    expected_answers: list[str]


class _Config(BaseModel):
    benchmark: _Benchmark


@contextmanager
def _archive(data_dir: Path) -> Iterator[zipfile.ZipFile]:
    path = data_dir / _FILE.path
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `memh fetch-data`")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise ValueError(f"{path} is not a zip file; run `memh fetch-data`") from error
    with archive:
        yield archive


def _config_files(archive: zipfile.ZipFile) -> dict[str, str]:
    """The path of each instance's config in the zip, by instance ID, sorted by name."""
    matches = [match for name in archive.namelist() if (match := _CONFIG.fullmatch(name))]
    return {
        f"memtrack-{match[1]}": match[0]
        for match in sorted(matches, key=lambda match: match[1])
        if match[1] not in _LEFT_OUT
    }


def _read_history(archive: zipfile.ZipFile, relative: str) -> Any:
    name = posixpath.normpath(f"{_ROOT}/{relative}")
    if name not in archive.namelist():
        raise ValueError(f"the event history {name!r} is not in the zip")
    return json.loads(archive.read(name))


def _read_instance(archive: zipfile.ZipFile, config_file: str) -> tuple[_Benchmark, Scenario]:
    """The questions and the whole scenario of an instance, checked."""
    try:
        config = yaml.safe_load(archive.read(config_file))
        benchmark = _Config.model_validate(config).benchmark
        return benchmark, parse_scenario(config, _read_history(archive, benchmark.event_history))
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{config_file}: {error}") from error


def _mix_of_tools(scenario: Scenario) -> str:
    platforms = {event.platform for event in scenario.events}
    return next((tool for tool in ("git", "slack") if tool in platforms), "neither")


def _shortest(archive: zipfile.ZipFile, config_files: dict[str, str], count: int) -> set[str]:
    """The IDs of the shortest instance of each mix of tools and then the shortest others."""
    found: list[tuple[int, str, str]] = []
    for instance_id, config_file in config_files.items():
        _, scenario = _read_instance(archive, config_file)
        found.append((len(scenario.events), instance_id, _mix_of_tools(scenario)))
    found.sort()
    firsts: list[str] = []
    others: list[str] = []
    seen: set[str] = set()
    for _, instance_id, mix in found:
        (others if mix in seen else firsts).append(instance_id)
        seen.add(mix)
    return set((firsts + others)[:count])


class Memtrack:
    """MEMTRACK: one environment per company, scored per question."""

    name: str = "memtrack"
    kind: Literal["qa", "env"] = "env"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """The one file, which holds all instances."""
        MemtrackOptions(**opts)
        return [_FILE]

    def prepare(self, data_dir: Path) -> None:
        """Do nothing: the zip is read in place."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """All instances or a sample; the stratum carries the other options to `load_env`."""
        options = MemtrackOptions(**opts)
        with _archive(data_dir) as archive:
            config_files = _config_files(archive)
            chosen = set(config_files)
            if options.shortest is not None:
                chosen = _shortest(archive, config_files, options.shortest)
        refs = [
            InstanceRef(benchmark=self.name, instance_id=instance_id)
            for instance_id in config_files
            if instance_id in chosen
        ]
        if options.n is not None:
            # Before the stratum is set, because the sample would depend on it.
            refs = stratified_sample(refs, options.n, seed)
        return [ref.model_copy(update={"stratum": _to_stratum(options)}) for ref in refs]

    def notes(self, opts: dict[str, Any]) -> list[str]:
        """What the report has to say about this benchmark."""
        max_events = MemtrackOptions(**opts).max_events
        notes = [
            "The results are memtrack-reimpl: the Slack and Linear servers of MEMTRACK were not "
            "released, so they are a reimplementation. 41 of the 46 published instances are used: "
            "two are repeats and three are left out.",
            "Three instances are left out (kaggle_sdk_crisis, nemo_run_cli_crisis, "
            "plexe_autoscroll_crisis), because their answers are only in a Git repository and "
            "none is served.",
        ]
        if max_events is not None:
            notes.append(
                f"Only the first {max_events} events of each instance are played (max_events), "
                "so some questions cannot be answered."
            )
        return notes

    def load_env(self, data_dir: Path, ref: InstanceRef) -> EnvInstance:
        """Read an instance from the zip; its units are the questions."""
        context_reset, max_events = _from_stratum(ref.stratum)
        with _archive(data_dir) as archive:
            config_file = _config_files(archive).get(ref.instance_id)
            if config_file is None:
                raise ValueError(f"unknown instance: {ref.instance_id!r}")
            benchmark, scenario = _read_instance(archive, config_file)
        # Cut only now, so that every event has been checked.
        scenario = scenario.model_copy(update={"events": scenario.events[:max_events]})

        questions, answers = benchmark.questions, benchmark.expected_answers
        if not questions or len(questions) != len(answers):
            raise ValueError(
                f"{config_file}: {len(questions)} questions and {len(answers)} expected answers"
            )
        units = [
            Probe(
                probe_id=f"{ref.instance_id}-q{number}",
                instance_id=ref.instance_id,
                question=question,
                gold_answers=[answer],
                answer_kind="free",
                category="question",
                trust_tags=[],
            )
            for number, (question, answer) in enumerate(zip(questions, answers, strict=True), 1)
        ]
        return EnvInstance(
            units=units,
            make_env=lambda: MemtrackEnv(scenario, units),
            context_reset=context_reset,
        )


register(Memtrack())
