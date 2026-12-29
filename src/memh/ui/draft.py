"""New run: what can be chosen, what a draft would take, and the configuration that it stands for.

A draft is what the page sends: `{name, sizes: {benchmark: size}, arms: [name], repeats, judging}`,
where `sizes` holds only the benchmarks that are chosen.
"""

from __future__ import annotations

import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from memh.benchmarks.base import get_adapter
from memh.benchmarks.custom import CustomOptions
from memh.benchmarks.fetch import dataset_hashes
from memh.config import (
    Arm,
    ConfigError,
    ExternalArm,
    FolderArm,
    JudgeValidation,
    LedgerArm,
    ModelEndpoint,
    NoneArm,
    RunConfig,
    arm_name,
    describe,
)
from memh.gen.base import suite_names
from memh.gen.freeze import frozen_path
from memh.qa import delivery_for
from memh.sizes import SIZE_NAMES, SIZED, Size, split_size
from memh.timing import SMALL_CHECKS, Parts, Timings, is_environment
from memh.ui.backend import RUN_IN_PROGRESS
from memh.ui.endpoints import ModelServers, answers, without_secrets

_SIZES = [
    {
        "id": "small",
        "name": "Small",
        "time": "about 30 min each",
        "text": "A few questions of every type. Shows where a memory breaks, not who wins.",
    },
    {
        "id": "medium",
        "name": "Medium",
        "time": "up to 1 h each",
        "text": "Twice the breadth or depth. Good for comparing two versions of a memory.",
    },
    {
        "id": "large",
        "name": "Large",
        "time": "up to 3 h each",
        "text": "Enough questions for a verdict, with longer histories. Run it overnight.",
    },
    {
        "id": "full",
        "name": "Full",
        "time": "hours to days each",
        "text": "Everything in the benchmark, nothing cut. For results you want to publish.",
    },
]

# The two folders are always offered, and first.
_FOLDERS: list[Arm] = [
    FolderArm(type="folder", variant="raw"),
    FolderArm(type="folder", variant="curated"),
]
_FOLDER_TEXTS = {
    "folder-raw": "Every source is saved as a file. The agent only searches.",
    "folder-curated": "The agent reads everything and writes its own notes.",
}
_EXTERNAL_TEXT = "Your memory system, connected over MCP."
_OTHER_TEXT = "From the configuration."

_NO_CONFIG = "Start memh ui with a run.yaml, which names the models."
_NO_BENCHMARK = "Choose a benchmark."
_NO_MEMORY = "Choose a memory."
_NO_PART = "The chosen memories do not take part in the chosen benchmarks."
_NOT_GENERATED = "The own suites are not generated yet. Run memh gen once."
_NO_VERDICT = "No verdict without a memory of your own, only a comparison of the folders."
_SHORTENED = "Shortened histories are easier. Do not compare with published results."

_MAX_NAME = 80
_MB = 1_000_000

DataState = Literal["ready", "missing", "not_generated"]


class _Draft(BaseModel):
    """A draft whose fields have the right types; `_read` checks the names in it."""

    model_config = ConfigDict(frozen=True, strict=True)

    name: str
    sizes: dict[str, str]
    arms: list[str]
    repeats: int = Field(ge=1, le=3)
    judging: Literal["during", "after"]


@dataclass(frozen=True)
class _Choice:
    """A draft that was checked, with its benchmarks and arms in the order they are offered."""

    name: str
    sizes: dict[str, Size]
    arms: list[Arm]
    repeats: int
    judging: Literal["during", "after"]


@dataclass(frozen=True)
class _Data:
    """Whether the data of a benchmark is there for a size."""

    state: DataState
    missing_bytes: int | None = 0  # None if the size of a missing file is not known


class NewRun:
    """What the screen New run shows and makes; safe to use from several threads."""

    def __init__(
        self,
        config: RunConfig | None,
        data_root: Path,
        runs_root: Path,
        *,
        reachable: Callable[[ModelEndpoint], bool] = answers,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """`reachable` says whether a model server answers; by default the server is asked.

        Raises:
            ConfigError: a benchmark in the configuration has options that it does not know.
        """
        self._config = config
        self._data_root = data_root
        self._runs_root = runs_root
        self._arms = _offered(config)
        self._servers = ModelServers(config, reachable=reachable, clock=clock) if config else None
        self._check_options()

    def models(self) -> dict[str, Any] | None:
        """`{"agent": {name, at, ok}, "judge": {…}}`, or None without a configuration."""
        return self._servers.state() if self._servers else None

    def state(self, active: str | None) -> dict[str, Any]:
        """Everything that can be chosen, and a first draft with its plan.

        `active` is the run that is going on.
        """
        hashes = dataset_hashes(self._data_root)
        benchmarks = [self._benchmark(name, hashes) for name in SIZED]
        ready = [one["id"] for one in benchmarks if one["data"] == "ready"]
        draft = self._first_draft(ready)
        return {
            "sizes": _SIZES,
            "benchmarks": benchmarks,
            "arms": [_arm_row(name, arm) for name, arm in self._arms.items()],
            "models": self.models(),
            "active": active,
            "draft": draft,
            "plan": self.plan(draft, active),
        }

    def plan(self, draft: Mapping[str, Any], active: str | None) -> dict[str, Any]:
        """What a run of *draft* would take, and whether it can start while *active* goes on.

        Raises:
            ValueError: the draft is wrong.
        """
        choice = self._read(draft)
        hashes = dataset_hashes(self._data_root)
        data = {name: self._data(name, size, hashes) for name, size in choice.sizes.items()}
        text, problem = "", None
        try:
            config = self._make(choice)
        except ValueError as error:
            problem = str(error)
        else:
            text = to_yaml(without_secrets(config))
        reason = self._obstacle(active, problem, data)
        seconds = self._seconds(choice)
        return {
            "seconds": {name: _parts(parts) for name, parts in seconds.items()},
            "sum": _parts(_sum(seconds[name] for name in choice.sizes)),
            "questions": sum(SIZED[n].plans[size].questions for n, size in choice.sizes.items()),
            "download_mb": _megabytes(data.values()),
            "yaml": text,
            "notices": _notices(choice),
            "start": {"ok": reason is None, "reason": reason},
        }

    def configure(self, draft: Mapping[str, Any]) -> RunConfig:
        """The configuration of a run of *draft*, with the addresses as they were given.

        Raises:
            ValueError: the draft is wrong, or nothing can be run with it.
        """
        return self._make(self._read(draft))

    def options(self, benchmark: str, size: str) -> dict[str, Any]:
        """The options for the adapter of a benchmark that is run at a size.

        Raises:
            ValueError: the benchmark or the size is unknown.
        """
        return split_size(benchmark, self._entry(benchmark, size))[0]

    def _check_options(self) -> None:
        """Raise a ConfigError now for options that would fail at every later call."""
        for name in self._config.benchmarks if self._config else ():
            if name not in SIZED:
                continue
            options = self.options(name, "small")
            try:
                if name != "custom":
                    get_adapter(name).files(options)
                elif "suites" in self._kept(name):
                    CustomOptions(**options)
            except ValidationError as error:
                raise ConfigError(f"benchmarks.{name}: {_one_line(error)}") from None

    # The configuration

    def _read(self, draft: Mapping[str, Any]) -> _Choice:
        """Check a draft."""
        try:
            given = _Draft.model_validate(dict(draft))
        except ValidationError as error:
            raise ValueError(_one_line(error)) from None
        _check_name(given.name)
        for benchmark, size in given.sizes.items():
            if benchmark not in SIZED:
                raise ValueError(f"sizes: unknown benchmark {benchmark!r}")
            if size not in SIZE_NAMES:
                raise ValueError(f"sizes.{benchmark}: unknown size {size!r}")
        for name in given.arms:
            if name not in self._arms:
                raise ValueError(f"arms: unknown arm {name!r}")
        return _Choice(
            name=given.name,
            sizes={name: cast(Size, given.sizes[name]) for name in SIZED if name in given.sizes},
            arms=[arm for name, arm in self._arms.items() if name in given.arms],
            repeats=given.repeats,
            judging=given.judging,
        )

    def _make(self, choice: _Choice) -> RunConfig:
        """Turn a draft into a configuration; a ValueError says why there is none."""
        config = self._config
        if config is None:
            raise ValueError(_NO_CONFIG)
        if not choice.sizes:
            raise ValueError(_NO_BENCHMARK)
        if not choice.arms:
            raise ValueError(_NO_MEMORY)
        sizes = choice.sizes
        arms = [_limited(arm, sizes) for arm in choice.arms if _takes_part(arm, sizes)]
        if not arms:
            raise ValueError(_NO_PART)
        settings = {name: getattr(config, name) for name in config.model_fields_set}
        settings |= {
            "run_name": choice.name,
            "arms": arms,
            "benchmarks": {name: self._entry(name, size) for name, size in sizes.items()},
            "repeats": choice.repeats,
            "judging": choice.judging,
            "judge_validation": config.judge_validation.model_copy(
                update={"n": self._checks(choice)}
            ),
            "stream": config.stream if "stream" in config.model_fields_set else True,
            "tta": None,
            "trim": None,
        }
        try:
            return RunConfig.model_validate(settings)
        except ValidationError as error:  # its own text quotes the values, also addresses
            raise ValueError(_one_line(error)) from None

    def _entry(self, benchmark: str, size: str) -> dict[str, Any]:
        """What the configuration of a run says about a benchmark."""
        entry = self._kept(benchmark)
        if benchmark == "custom":
            entry["suites"] = self._suites()
        return entry | {"size": size}

    def _kept(self, benchmark: str) -> dict[str, Any]:
        """The options in the configuration that do not choose a sample."""
        if self._config is None or benchmark not in SIZED:
            return {}
        dropped = SIZED[benchmark].sampling | {"size"}
        given = self._config.benchmarks.get(benchmark, {})
        return {name: value for name, value in given.items() if name not in dropped}

    def _checks(self, choice: _Choice) -> int:
        """On how many probes the judge is checked."""
        configured = (self._config.judge_validation if self._config else JudgeValidation()).n
        if any(size in ("large", "full") for size in choice.sizes.values()):
            return configured
        return min(SMALL_CHECKS, configured)

    # The data

    def _suites(self) -> Any:
        """The own suites to run: those that the configuration names, or else all frozen ones."""
        named = self._kept("custom").get("suites")
        return [name for name in suite_names() if self._is_frozen(name)] if named is None else named

    def _is_frozen(self, suite: str) -> bool:
        """True if a suite was generated for the seed of the run."""
        seed = self._kept("custom").get("seed")  # which wins over that of the run
        if seed is None:
            seed = self._config.seed if self._config else RunConfig.model_fields["seed"].default
        return frozen_path(self._data_root, suite, seed).is_file()

    def _data(self, benchmark: str, size: str, hashes: Mapping[str, str]) -> _Data:
        """Look which files are there and recorded, without reading them."""
        if benchmark == "custom":
            suites = self._suites()
            ready = bool(suites) and all(map(self._is_frozen, suites))
            return _Data("ready" if ready else "not_generated")
        missing = [
            file.size
            for file in get_adapter(benchmark).files(self.options(benchmark, size))
            if hashes.get(f"{benchmark}/{file.path}") != file.sha256.lower()
            or not (self._data_root / benchmark / file.path).is_file()
        ]
        if not missing:
            return _Data("ready")
        known = [one for one in missing if one is not None]
        return _Data("missing", sum(known) if len(known) == len(missing) else None)

    # What the page shows

    def _benchmark(self, name: str, hashes: Mapping[str, str]) -> dict[str, Any]:
        """One benchmark with its sizes."""
        sized = SIZED[name]
        sizes: dict[str, dict[str, Any]] = {}
        for size, plan in sized.plans.items():
            data = self._data(name, size, hashes)
            sizes[size] = {
                "questions": plan.questions,
                "sources": plan.sources,
                "how": plan.how,
                "data": data.state,
                "download_mb": _megabytes([data]),
            }
        return {
            "id": name,
            "name": sized.name,
            "tests": sized.tests,
            "unit": sized.unit,
            "types": list(dict.fromkeys(sized.types.values())),
            "data": sizes["small"]["data"],
            "sizes": sizes,
        }

    def _first_draft(self, ready: Iterable[str]) -> dict[str, Any]:
        """The draft that the page begins with: all that is ready, at the smallest size."""
        return {
            "name": _usable_name(self._config.run_name if self._config else ""),
            "sizes": dict.fromkeys(ready, "small"),
            "arms": [
                name for name, arm in self._arms.items() if not isinstance(arm, NoneArm | LedgerArm)
            ],
            "repeats": 1,
            "judging": "during",
        }

    def _seconds(self, choice: _Choice) -> dict[str, Parts]:
        """Estimate every benchmark, one that is not chosen as small."""
        timings = Timings.load(self._runs_root)
        agent = self._config.models.agent.model if self._config else None
        checks = self._checks(choice)
        found: dict[str, Parts] = {}
        for name in SIZED:
            arms = [arm for arm in choice.arms if _takes_part(arm, [name])]
            found |= timings.estimate(
                {name: choice.sizes.get(name, "small")},
                agent=agent,
                arms=len(arms),
                readers=sum(delivery_for(arm).agent_curates for arm in arms),
                repeats=choice.repeats,
                judged=True,
                checks=checks,
            )
        return found

    def _obstacle(
        self, active: str | None, problem: str | None, data: Mapping[str, _Data]
    ) -> str | None:
        """The first reason why a run cannot start; the servers are asked only if none is left.

        `problem` says why there is no configuration.
        """
        if self._config is None:
            return _NO_CONFIG
        if active is not None:
            return RUN_IN_PROGRESS
        if problem is not None:
            return problem
        missing = [SIZED[name].name for name, one in data.items() if one.state == "missing"]
        if missing:
            return f"The data of {', '.join(missing)} is missing. Download it first."
        if any(one.state == "not_generated" for one in data.values()):
            return _NOT_GENERATED
        for role, model in (self.models() or {}).items():
            if not model["ok"]:
                return f"The {role} cannot be reached at {model['at']}."
        return None


def to_yaml(config: RunConfig) -> str:
    """Write a configuration as `run.yaml`, without what has its default.

    `load_config` reads an equal one back. It holds the addresses as they are, with passwords.
    """
    data = config.model_dump(exclude_defaults=True)
    # Pydantic does not compare with a default that a function makes.
    if config.goalpost == RunConfig.model_fields["goalpost"].get_default(call_default_factory=True):
        data.pop("goalpost", None)
    if config.prices is not None:
        data["prices"] = str(config.prices)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=1000)


# The arms


def _offered(config: RunConfig | None) -> dict[str, Arm]:
    """The arms by name: the two folders, as configured if they are, and then the others."""
    configured = {arm_name(arm): arm for arm in (config.arms if config else [])}
    return {arm_name(arm): arm for arm in _FOLDERS} | configured


def _arm_row(name: str, arm: Arm) -> dict[str, Any]:
    """One arm for the page."""
    external = isinstance(arm, ExternalArm)
    return {
        "id": name,
        "text": _EXTERNAL_TEXT if external else _FOLDER_TEXTS.get(name, _OTHER_TEXT),
        "external": external,
        "reads": delivery_for(arm).agent_curates,
    }


def _takes_part(arm: Arm, benchmarks: Iterable[str]) -> bool:
    """True if an arm runs on any of these benchmarks."""
    return any(arm.benchmarks is None or name in arm.benchmarks for name in benchmarks)


def _limited(arm: Arm, benchmarks: Iterable[str]) -> Arm:
    """The arm without the benchmarks that are not run."""
    if arm.benchmarks is None:
        return arm
    chosen = set(benchmarks)
    return arm.model_copy(update={"benchmarks": [b for b in arm.benchmarks if b in chosen]})


# The name of a run


def _check_name(name: str) -> None:
    """Raise a ValueError for a name that a run of the page cannot have."""
    if not any(map(str.isalnum, name)):
        raise ValueError("The name needs a letter or a digit.")
    if name.startswith("."):
        raise ValueError("The name cannot begin with a dot.")
    if any(map(_is_control, name)):
        raise ValueError("The name cannot hold line breaks or other control characters.")
    if len(name) > _MAX_NAME:
        raise ValueError(f"The name can have at most {_MAX_NAME} characters.")


def _usable_name(name: str) -> str:
    """The closest name that `_check_name` accepts."""
    kept = "".join(char for char in name if not _is_control(char)).lstrip(".")[:_MAX_NAME]
    return kept if any(map(str.isalnum, kept)) else "run"


def _is_control(char: str) -> bool:
    """True for a control character, and for half a character, which no file can hold."""
    return unicodedata.category(char) in ("Cc", "Cs")


# Numbers and texts


def _notices(choice: _Choice) -> list[str]:
    """What to know about the results of a draft before it runs."""
    notices = []
    external = [arm for arm in choice.arms if isinstance(arm, ExternalArm)]
    if choice.sizes:  # before that, any of them may still take part
        external = [arm for arm in external if _takes_part(arm, choice.sizes)]
    if not external:
        notices.append(_NO_VERDICT)
    if any(size != "full" and not is_environment(name) for name, size in choice.sizes.items()):
        notices.append(_SHORTENED)
    return notices


def _megabytes(data: Iterable[_Data]) -> int | None:
    """What is left to download, rounded up; None if it is not known."""
    total = 0
    for one in data:
        if one.missing_bytes is None:
            return None
        total += one.missing_bytes
    return -(-total // _MB)


def _sum(parts: Iterable[Parts]) -> Parts:
    """Add up estimates."""
    total = Parts()
    for one in parts:
        total = Parts(total.read + one.read, total.answer + one.answer, total.judge + one.judge)
    return total


def _parts(parts: Parts) -> dict[str, float]:
    """An estimate for the page."""
    return {
        "read": parts.read,
        "answer": parts.answer,
        "judge": parts.judge,
        "total": parts.total,
    }


def _one_line(error: ValidationError) -> str:
    """What is wrong, without the values that were given."""
    # Pydantic puts this before the text of our own checks.
    return "; ".join(describe(error).replace("Value error, ", "").splitlines())
