"""Run configuration: turns ``run.yaml`` into a validated, frozen :class:`RunConfig`."""

from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from memh.memory.control import ControlClient
from memh.memory.mcp_client import parse_target
from memh.sizes import Cut, split_size


class ConfigError(ValueError):
    """The run configuration cannot be read or is invalid."""


class _Frozen(BaseModel):
    """Frozen base that rejects unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelEndpoint(_Frozen):
    """An OpenAI-compatible endpoint; only the name of the API key variable is kept."""

    base_url: str
    model: str
    api_key_env: str = "NONE"
    temperature: float = 0.0


class Models(_Frozen):
    """The endpoints used by a run."""

    agent: ModelEndpoint
    judge: ModelEndpoint
    gen: ModelEndpoint | None = None


class FolderArm(_Frozen):
    """The folder baseline."""

    type: Literal["folder"]
    variant: Literal["raw", "curated", "curated+raw"]
    semantic_search: bool = False
    benchmarks: list[str] | None = None


class ExternalArm(_Frozen):
    """A memory system reached over MCP and a control endpoint."""

    type: Literal["external"]
    # Safe as a directory name. Pydantic's `$` matches only at the very end, not before a newline.
    name: str = Field(max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    mcp: str
    control: str
    benchmarks: list[str] | None = None

    @field_validator("mcp")
    @classmethod
    def _check_mcp(cls, mcp: str) -> str:
        parse_target(mcp)
        return mcp

    @field_validator("control")
    @classmethod
    def _check_control(cls, control: str) -> str:
        ControlClient(control).close()  # connects to nothing
        return control


class NoneArm(_Frozen):
    """An agent without memory."""

    type: Literal["none"]
    benchmarks: list[str] | None = None


class LedgerArm(_Frozen):
    """The todo ledger of the PM-Bench paper."""

    type: Literal["todo-ledger"]
    benchmarks: list[str] | None = None


Arm = Annotated[FolderArm | ExternalArm | NoneArm | LedgerArm, Field(discriminator="type")]


class TTAConfig(_Frozen):
    """Time-to-availability probe settings."""

    n_per_benchmark: int = 50
    offsets_s: list[int] = [0, 10, 60, 600]

    @field_validator("offsets_s")
    @classmethod
    def _check_offsets(cls, offsets: list[int]) -> list[int]:
        if not offsets or offsets[0] < 0 or any(a >= b for a, b in pairwise(offsets)):
            raise ValueError("must be non-empty, non-negative and strictly increasing")
        return offsets


class TrustRule(_Frozen):
    """The verdict rule over the trust metrics."""

    metrics: list[str]
    rule: Literal["none_worse_and_one_better"]


class SecondaryRule(_Frozen):
    """The verdict rule over the secondary metrics."""

    any_of: list[str]
    rule: Literal["significantly_better"]


class Goalpost(_Frozen):
    """How the verdict of a run is decided."""

    baseline: Literal["best_folder_per_metric"]
    trust: TrustRule
    secondary: SecondaryRule
    alpha: float = Field(default=0.05, gt=0, lt=1)


def _default_goalpost() -> Goalpost:
    return Goalpost(
        baseline="best_folder_per_metric",
        trust=TrustRule(
            metrics=["accuracy", "false_statement_rate", "contradiction_surfacing"],
            rule="none_worse_and_one_better",
        ),
        secondary=SecondaryRule(
            any_of=["agent_tokens_total_median", "turns_median"],
            rule="significantly_better",
        ),
    )


class Limits(_Frozen):
    """Step, token and time limits."""

    max_steps_internalize: int = 8
    max_steps_answer: int = 12
    max_tokens_answer: int | None = None
    max_tokens_reply: int | None = 4000  # of one reply, also while reading
    quiesce_timeout_s: float = 600


class JudgeValidation(_Frozen):
    """How many probes the judge is validated on, and how often it may be wrong."""

    n: int = Field(default=200, ge=1)
    max_false_accept: float = Field(default=0.10, ge=0, le=1)
    max_false_reject: float = Field(default=0.05, ge=0, le=1)


class Trim(_Frozen):
    """Cuts a run down to a few instances, probes and sources."""

    instances: int = Field(default=2, ge=1)  # per benchmark and protocol
    probes: int | None = Field(default=None, ge=1)  # per instance; None keeps all
    sources: int | None = Field(default=None, ge=1)  # per instance; None keeps all


def arm_name(arm: Arm) -> str:
    """Return the name that identifies an arm within a run."""
    match arm:
        case FolderArm():
            suffix = "+semantic" if arm.semantic_search else ""
            return f"folder-{arm.variant}{suffix}"
        case ExternalArm():
            return arm.name
        case NoneArm():
            return "none"
        case LedgerArm():
            return "todo-ledger"


def _snapshot_dir(name: str) -> str:
    """The snapshot directory `memh.qa` gives an arm, as a file system that ignores case sees it."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name).casefold()


def native_only(options: dict[str, Any]) -> bool:
    """True if a benchmark's options declare protocols and all of them are ``native``."""
    declared: list[Any] = []
    if "protocol" in options:
        declared.append(options["protocol"])
    if "protocols" in options:
        protocols = options["protocols"]
        declared.extend(protocols if isinstance(protocols, list) else [protocols])
    # Nothing declared means the default, which is trust.
    return bool(declared) and all(protocol == "native" for protocol in declared)


class RunConfig(_Frozen):
    """Everything ``run.yaml`` says about a run."""

    run_name: str
    models: Models
    prices: Path | None = None
    arms: list[Arm] = Field(min_length=1)
    # As given; `options` and `cut` say what a `size` among them stands for.
    benchmarks: dict[str, dict[str, Any]] = Field(min_length=1)
    tta: TTAConfig | None = None
    repeats: int = Field(default=3, ge=1)
    concurrency: int = Field(default=4, ge=1)
    seed: int = 0
    goalpost: Goalpost = Field(default_factory=_default_goalpost)
    limits: Limits = Limits()
    judge_validation: JudgeValidation = JudgeValidation()
    keep_snapshots: bool = False
    # When the agent starts a new conversation while material arrives: after every source
    # ("session"), never ("none") or after every k sources ("n_sources:<k>").
    context_reset: str = Field(default="session", pattern=r"^(session|none|n_sources:[1-9][0-9]*)$")
    # When the answers are judged: each job's as soon as it is done, or all after the last job.
    judging: Literal["during", "after"] = "after"
    trim: Trim | None = None
    stream: bool = False  # ask the agent's server for its reply piece by piece, to watch it

    @model_validator(mode="after")
    def _check_across_fields(self) -> RunConfig:
        problems: list[str] = []
        names: set[str] = set()
        first_in_dir: dict[str, int] = {}  # snapshot directory -> index of the first arm using it
        for index, arm in enumerate(self.arms):
            name = arm_name(arm)
            first = first_in_dir.setdefault(_snapshot_dir(name), index)
            if name in names:
                problems.append(f"arms.{index}: duplicate arm name {name!r}")
            elif first != index:
                problems.append(
                    f"arms.{index}: arm {name!r} would share a snapshot directory "
                    f"with arms.{first} ({arm_name(self.arms[first])!r})"
                )
            names.add(name)
            for benchmark in arm.benchmarks or []:
                if benchmark not in self.benchmarks:
                    problems.append(
                        f"arms.{index}.benchmarks: {benchmark!r} is not a configured benchmark"
                    )
        if not all(native_only(options) for options in self.benchmarks.values()):
            for role, endpoint in (("judge", self.models.judge), ("gen", self.models.gen)):
                if endpoint is not None and endpoint.model == self.models.agent.model:
                    problems.append(
                        f"models.{role}.model: must differ from models.agent.model "
                        "unless every benchmark is native-only"
                    )
        problems += self._size_problems()
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def _size_problems(self) -> list[str]:
        sized = [name for name, options in self.benchmarks.items() if "size" in options]
        problems: list[str] = []
        for name in sized:
            try:
                self.options(name)
            except ValueError as error:
                problems.append(f"benchmarks.{name}: {error}")
        if sized and self.trim is not None:
            problems.append(f"trim: cannot be used beside a size ({', '.join(sized)})")
        return problems

    def options(self, benchmark: str) -> dict[str, Any]:
        """The options for the adapter of a configured benchmark, with those of its size."""
        return split_size(benchmark, self.benchmarks[benchmark])[0]

    def cut(self, benchmark: str) -> Cut | None:
        """What the size of a configured benchmark keeps, or None if it has no size."""
        return split_size(benchmark, self.benchmarks[benchmark])[1]


def describe(error: ValidationError) -> str:
    """One line per problem, each starting with the dotted path of the bad key."""
    lines: list[str] = []
    for detail in error.errors():
        loc = list(detail["loc"])
        if len(loc) > 2 and loc[0] == "arms":
            del loc[2]  # the union tag pydantic inserts after the arm's index
        path = ".".join(str(part) for part in loc)
        lines.append(f"{path}: {detail['msg']}" if path else detail["msg"])
    return "\n".join(lines)


def _check_duplicate_keys(node: Any, visited: set[int]) -> None:
    """Walk the YAML node tree and raise ConfigError on the first duplicate key found.

    Merge keys (``<<``) are skipped, but their sources are still walked.
    """
    node_id = id(node)
    if node_id in visited:
        return
    visited.add(node_id)

    if isinstance(node, yaml.MappingNode):
        seen: set[tuple[str, Any]] = set()
        for key_node, value_node in node.value:
            _check_duplicate_keys(key_node, visited)
            _check_duplicate_keys(value_node, visited)
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            if isinstance(key_node, yaml.ScalarNode):
                composite = (key_node.tag, key_node.value)
                if composite in seen:
                    line = key_node.start_mark.line + 1
                    raise ConfigError(f"duplicate key {key_node.value!r} on line {line}")
                seen.add(composite)

    elif isinstance(node, yaml.SequenceNode):
        for item_node in node.value:
            _check_duplicate_keys(item_node, visited)


def parse_yaml(text: str) -> Any:
    """Load one safe YAML document, refusing duplicate keys; None if there is no document."""
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        if node is None:
            return None
        # Before constructing: merging rewrites the mapping nodes in place.
        _check_duplicate_keys(node, set())
        return loader.construct_document(node)
    finally:
        loader.dispose()


def load_config(path: Path) -> RunConfig:
    """Read and validate ``run.yaml``; ``prices`` is resolved against its directory.

    Raises:
        ConfigError: the file cannot be read or parsed, or its content is invalid.
    """
    try:
        data = parse_yaml(path.read_text(encoding="utf-8"))
    except ConfigError:
        raise
    except Exception as error:  # PyYAML raises many types on bad input, e.g. KeyError
        raise ConfigError(f"cannot read {path}: {error}") from error

    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    try:
        config = RunConfig.model_validate(data)
    except ValidationError as error:
        raise ConfigError(f"invalid config {path}:\n{describe(error)}") from error
    if config.prices is None:
        return config
    return config.model_copy(update={"prices": (path.parent / config.prices).resolve()})
