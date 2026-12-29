"""Tests for memh.plan: a RunConfig becomes an ordered list of jobs."""

import os
import random
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict

import memh
import memh.benchmarks.base as registry_module
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.config import (
    Arm,
    ExternalArm,
    FolderArm,
    ModelEndpoint,
    Models,
    NoneArm,
    RunConfig,
)
from memh.plan import Job, PlanError, build_plan

# Configured in this order, which is not the sorted one.
ZULU, ALPHA, MIKE = "t118p-zulu", "t118p-alpha", "t118p-mike"
# Instance ids as each adapter returns them, deliberately unsorted.
INSTANCES = {
    ZULU: ["z-3", "z-1", "z-2"],
    ALPHA: ["a-2", "a-1"],
    MIKE: ["m-1"],
}


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    depth: int = 0  # not `size`, which the config reads itself


class PlanAdapter:
    def __init__(
        self,
        name: str,
        ids: Sequence[str],
        kind: Literal["qa", "env"] = "qa",
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.kind = kind
        self.ids = list(ids)
        self.error = error
        self.asked: list[tuple[Path, dict[str, Any], int]] = []
        self.loaded: list[str] = []

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        self.asked.append((data_dir, dict(opts), seed))
        if self.error is not None:
            raise self.error
        Options(**opts)
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.ids]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        self.loaded.append(ref.instance_id)
        raise AssertionError("planning must not load episodes")


Add = Callable[..., PlanAdapter]


@pytest.fixture
def add() -> Iterator[Add]:
    """Register adapters for one test and remove them afterwards."""
    names: list[str] = []

    def make(name: str, ids: Sequence[str], **kwargs: Any) -> PlanAdapter:
        adapter = PlanAdapter(name, ids, **kwargs)
        register(adapter)
        names.append(name)
        return adapter

    yield make
    for name in names:
        registry_module._adapters.pop(name, None)


@pytest.fixture
def three(add: Add) -> dict[str, PlanAdapter]:
    return {name: add(name, ids) for name, ids in INSTANCES.items()}


class GeneratedAdapter(PlanAdapter):
    """A benchmark whose questions some model has written."""

    def __init__(self, name: str, ids: Sequence[str], models: set[str]) -> None:
        super().__init__(name, ids)
        self.models = models
        self.generator_calls: list[tuple[Path, dict[str, Any], int]] = []

    def generators(self, data_dir: Path, opts: dict[str, Any], seed: int) -> set[str]:
        self.generator_calls.append((data_dir, dict(opts), seed))
        return set(self.models)


@pytest.fixture
def add_generated() -> Iterator[Callable[[str, set[str]], GeneratedAdapter]]:
    """Register generated benchmarks for one test and remove them afterwards."""
    names: list[str] = []

    def make(name: str, models: set[str]) -> GeneratedAdapter:
        adapter = GeneratedAdapter(name, [f"{name}-1"], models)
        register(adapter)
        names.append(name)
        return adapter

    yield make
    for name in names:
        registry_module._adapters.pop(name, None)


def raw(benchmarks: list[str] | None = None) -> FolderArm:
    return FolderArm(type="folder", variant="raw", benchmarks=benchmarks)


def make_config(
    benchmarks: dict[str, dict[str, Any]] | Sequence[str] = (ZULU, ALPHA, MIKE),
    arms: Sequence[Arm] | None = None,
    seed: int = 7,
) -> RunConfig:
    if not isinstance(benchmarks, dict):
        benchmarks = {name: {} for name in benchmarks}
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model="agent-model")
    judge = ModelEndpoint(base_url="http://model.invalid/v1", model="judge-model")
    return RunConfig(
        run_name="plan",
        models=Models(agent=endpoint, judge=judge),
        arms=list(arms) if arms is not None else [raw()],
        benchmarks=benchmarks,
        seed=seed,
    )


def ids(jobs: list[Job]) -> list[str]:
    return [job.ref.instance_id for job in jobs]


EVERY_ID = ["z-3", "z-1", "z-2", "a-2", "a-1", "m-1"]


# Types


def test_job_is_a_frozen_dataclass() -> None:
    ref = InstanceRef(benchmark="b", instance_id="i")
    job = Job(ref=ref, arm=raw(), arm_name="folder-raw")

    assert (job.ref, job.arm, job.arm_name) == (ref, raw(), "folder-raw")
    with pytest.raises(FrozenInstanceError):
        job.arm_name = "other"  # type: ignore[misc]


def test_plan_error_is_a_value_error() -> None:
    assert issubclass(PlanError, ValueError)


# Order and content


def test_jobs_follow_config_order_then_adapter_order(
    three: dict[str, PlanAdapter], tmp_path: Path
) -> None:
    jobs = build_plan(make_config(), tmp_path)

    assert ids(jobs) == EVERY_ID
    assert [job.ref.benchmark for job in jobs] == [ZULU] * 3 + [ALPHA] * 2 + [MIKE]
    assert all(job.arm == raw() and job.arm_name == "folder-raw" for job in jobs)
    assert [adapter.loaded for adapter in three.values()] == [[], [], []]


def test_the_config_order_of_benchmarks_is_followed_whatever_it_is(
    three: dict[str, PlanAdapter], tmp_path: Path
) -> None:
    jobs = build_plan(make_config([MIKE, ZULU, ALPHA]), tmp_path)

    assert ids(jobs) == ["m-1", "z-3", "z-1", "z-2", "a-2", "a-1"]


@pytest.mark.parametrize("seed", [0, 1234])
def test_each_adapter_gets_its_directory_options_and_the_run_seed(
    add: Add, tmp_path: Path, seed: int
) -> None:
    first = add(ZULU, ["z-1"])
    second = add(ALPHA, ["a-1"])
    config = make_config({ZULU: {"depth": 5}, ALPHA: {}}, seed=seed)

    build_plan(config, tmp_path / "data")

    assert first.asked == [(tmp_path / "data" / ZULU, {"depth": 5}, seed)]
    assert second.asked == [(tmp_path / "data" / ALPHA, {}, seed)]


def test_an_arm_gets_jobs_only_for_the_benchmarks_it_covers(
    three: dict[str, PlanAdapter], tmp_path: Path
) -> None:
    arm = raw(benchmarks=[MIKE, ZULU])

    jobs = build_plan(make_config(arms=[arm]), tmp_path)

    # Config order of the benchmarks, not the order in which the arm names them.
    assert ids(jobs) == ["z-3", "z-1", "z-2", "m-1"]
    assert all(job.arm == arm for job in jobs)


def test_all_arms_of_an_instance_come_before_the_next_instance(add: Add, tmp_path: Path) -> None:
    # Only one kind of arm is supported today and a valid config cannot name it twice, so the
    # second arm is put in without validation; the two differ in the benchmarks they cover.
    add(ZULU, ["z-2", "z-1"])
    add(ALPHA, ["a-1"])
    everything, only_zulu = raw(), raw(benchmarks=[ZULU])
    config = make_config([ZULU, ALPHA]).model_copy(update={"arms": [everything, only_zulu]})

    jobs = build_plan(config, tmp_path)

    assert [(job.ref.instance_id, job.arm.benchmarks) for job in jobs] == [
        ("z-2", None),
        ("z-2", [ZULU]),
        ("z-1", None),
        ("z-1", [ZULU]),
        ("a-1", None),
    ]


# Filters


@pytest.mark.parametrize(
    ("only", "expected"),
    [
        ((), EVERY_ID),
        ([ALPHA], ["a-2", "a-1"]),
        ([MIKE, ZULU], ["z-3", "z-1", "z-2", "m-1"]),
    ],
)
def test_only_keeps_the_named_benchmarks_in_config_order(
    three: dict[str, PlanAdapter], tmp_path: Path, only: Sequence[str], expected: list[str]
) -> None:
    assert ids(build_plan(make_config(), tmp_path, only=only)) == expected


def test_naming_the_arm_keeps_its_jobs(three: dict[str, PlanAdapter], tmp_path: Path) -> None:
    assert ids(build_plan(make_config(), tmp_path, arms=["folder-raw"])) == EVERY_ID


def test_arms_leaves_out_the_arms_not_named(add: Add, tmp_path: Path) -> None:
    add(ZULU, ["z-1", "z-2"])
    config = make_config([ZULU], arms=[FolderArm(type="folder", variant="curated"), raw()])

    jobs = build_plan(config, tmp_path, arms=["folder-raw"])

    assert [(job.ref.instance_id, job.arm_name) for job in jobs] == [
        ("z-1", "folder-raw"),
        ("z-2", "folder-raw"),
    ]


@pytest.mark.parametrize("only", [["t118p-nope"], [ZULU, "t118p-nope"]])
def test_an_unknown_name_in_only_lists_the_configured_benchmarks(
    three: dict[str, PlanAdapter], tmp_path: Path, only: list[str]
) -> None:
    with pytest.raises(PlanError) as caught:
        build_plan(make_config(), tmp_path, only=only)

    assert all(name in str(caught.value) for name in (ZULU, ALPHA, MIKE))


@pytest.mark.parametrize("arms", [["brain"], ["folder-raw", "brain"], ["folder-curated"]])
def test_an_unknown_name_in_arms_lists_the_configured_arms(
    three: dict[str, PlanAdapter], tmp_path: Path, arms: list[str]
) -> None:
    with pytest.raises(PlanError, match="folder-raw"):
        build_plan(make_config(), tmp_path, arms=arms)


# Errors


def test_unknown_benchmark_is_a_plan_error(add: Add, tmp_path: Path) -> None:
    add(ZULU, ["z-1"])

    with pytest.raises(PlanError):
        build_plan(make_config([ZULU, "t118p-unregistered"]), tmp_path)


class EnvPlanAdapter:
    """An adapter of kind env: it has `load_env` and no `load`."""

    kind: Literal["qa", "env"] = "env"

    def __init__(self, name: str, ids: Sequence[str]) -> None:
        self.name = name
        self.ids = list(ids)

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.ids]

    def load_env(self, data_dir: Path, ref: InstanceRef) -> Any:
        raise AssertionError("planning must not load episodes")


def test_env_benchmarks_are_planned_like_qa_benchmarks(add: Add, tmp_path: Path) -> None:
    from memh.config import LedgerArm

    env = EnvPlanAdapter("t602p-env", ["e-2", "e-1"])
    add(ZULU, ["z-1"])
    add(ALPHA, ["a-1"])
    register(env)
    ledger = LedgerArm(type="todo-ledger", benchmarks=[env.name])
    config = make_config([ZULU, env.name, ALPHA], arms=[raw(), ledger])
    try:
        jobs = build_plan(config, tmp_path)
    finally:
        registry_module._adapters.pop(env.name, None)

    assert [(job.ref.benchmark, job.ref.instance_id, job.arm_name) for job in jobs] == [
        (ZULU, "z-1", "folder-raw"),
        (env.name, "e-2", "folder-raw"),
        (env.name, "e-2", "todo-ledger"),
        (env.name, "e-1", "folder-raw"),
        (env.name, "e-1", "todo-ledger"),
        (ALPHA, "a-1", "folder-raw"),
    ]


@pytest.mark.parametrize("variant", ["raw", "curated", "curated+raw"])
@pytest.mark.parametrize("beside_raw", [False, True])
def test_semantic_folders_are_planned(
    add: Add, tmp_path: Path, variant: Any, beside_raw: bool
) -> None:
    add(ZULU, ["z-1"])
    arm = FolderArm(type="folder", variant=variant, semantic_search=True)
    # The semantic raw folder is named differently from the plain one, so both can be configured.
    arms = [raw(), arm] if beside_raw else [arm]

    jobs = build_plan(make_config([ZULU], arms=arms), tmp_path)

    expected = ["folder-raw"] * beside_raw + [f"folder-{variant}+semantic"]
    assert [job.arm_name for job in jobs] == expected
    assert jobs[-1].arm == arm


@pytest.mark.parametrize("variant", ["curated", "curated+raw"])
def test_curated_folders_are_planned(add: Add, tmp_path: Path, variant: Any) -> None:
    add(ZULU, ["z-1", "z-2"])
    arm = FolderArm(type="folder", variant=variant)

    jobs = build_plan(make_config([ZULU], arms=[raw(), arm]), tmp_path)

    assert [(job.ref.instance_id, job.arm_name) for job in jobs] == [
        ("z-1", "folder-raw"),
        ("z-1", f"folder-{variant}"),
        ("z-2", "folder-raw"),
        ("z-2", f"folder-{variant}"),
    ]


@pytest.mark.parametrize("options", [{"depth": "many"}, {"colour": "red"}])
def test_options_the_adapter_rejects_are_a_plan_error(
    add: Add, tmp_path: Path, options: dict[str, Any]
) -> None:
    add(ZULU, ["z-1"])

    with pytest.raises(PlanError):
        build_plan(make_config({ZULU: options}), tmp_path)


def test_bad_longmemeval_options_are_a_plan_error(tmp_path: Path) -> None:
    with pytest.raises(PlanError):
        build_plan(make_config({"longmemeval": {"setting": "XL"}}), tmp_path)


def test_no_instances_at_all_is_a_plan_error(add: Add, tmp_path: Path) -> None:
    add(ZULU, [])
    add(ALPHA, [])

    with pytest.raises(PlanError):
        build_plan(make_config([ZULU, ALPHA]), tmp_path)


def test_one_empty_benchmark_among_others_is_fine(add: Add, tmp_path: Path) -> None:
    add(ZULU, [])
    add(ALPHA, ["a-1"])

    assert ids(build_plan(make_config([ZULU, ALPHA]), tmp_path)) == ["a-1"]


def test_filters_that_leave_no_jobs_are_a_plan_error(
    three: dict[str, PlanAdapter], tmp_path: Path
) -> None:
    config = make_config(arms=[raw(benchmarks=[ALPHA])])

    with pytest.raises(PlanError):
        build_plan(config, tmp_path, only=[ZULU])


def test_missing_data_keeps_the_adapters_error(add: Add, tmp_path: Path) -> None:
    error = FileNotFoundError("index.json is missing; run `memh fetch-data`")
    add(ZULU, ["z-1"], error=error)

    with pytest.raises(FileNotFoundError) as caught:
        build_plan(make_config([ZULU]), tmp_path)

    assert caught.value is error


def test_only_an_adapter_with_the_method_is_generated() -> None:
    from memh.benchmarks.base import Generated

    assert isinstance(GeneratedAdapter(ZULU, [], set()), Generated)
    assert not isinstance(PlanAdapter(ZULU, []), Generated)


@pytest.mark.parametrize("models", [{"agent-model"}, {"other-model", "agent-model", "third-model"}])
def test_the_agent_never_gets_questions_it_wrote(
    add: Add,
    add_generated: Callable[[str, set[str]], GeneratedAdapter],
    tmp_path: Path,
    models: set[str],
) -> None:
    add(ZULU, ["z-1"])
    add_generated(ALPHA, models)

    with pytest.raises(PlanError) as caught:
        build_plan(make_config([ZULU, ALPHA]), tmp_path)

    assert ALPHA in str(caught.value)
    assert "agent-model" in str(caught.value)


def test_questions_of_other_models_are_planned(
    add: Add,
    add_generated: Callable[[str, set[str]], GeneratedAdapter],
    tmp_path: Path,
) -> None:
    add(ZULU, ["z-1"])
    # The judge may have written them, and so may a model with a similar name.
    generated = add_generated(ALPHA, {"judge-model", "agent", "agent-model-2"})

    jobs = build_plan(make_config({ZULU: {}, ALPHA: {"depth": 4}}, seed=9), tmp_path)

    assert ids(jobs) == ["z-1", f"{ALPHA}-1"]
    assert generated.generator_calls == [(tmp_path / ALPHA, {"depth": 4}, 9)]


def test_planning_imports_the_benchmark_modules_itself(tmp_path: Path) -> None:
    # A fresh process, where nothing else has registered LongMemEval. Its missing data shows
    # that the adapter was found.
    script = """\
import sys
from pathlib import Path

from memh.config import RunConfig
from memh.plan import build_plan

endpoint = {"base_url": "http://model.invalid/v1", "model": "a"}
config = RunConfig.model_validate({
    "run_name": "r",
    "models": {"agent": endpoint, "judge": endpoint | {"model": "b"}},
    "arms": [{"type": "folder", "variant": "raw"}],
    "benchmarks": {"longmemeval": {}},
})
try:
    build_plan(config, Path(sys.argv[1]))
except FileNotFoundError:
    print("found")
"""
    environment = os.environ | {"PYTHONPATH": str(Path(memh.__file__).resolve().parents[1])}

    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.stdout.strip() == "found", done.stderr


def test_the_todo_ledger_arm_is_planned(add: Add, tmp_path: Path) -> None:
    from memh.config import LedgerArm

    add(ZULU, ["z-1", "z-2"])
    add(ALPHA, ["a-1"])
    arm = LedgerArm(type="todo-ledger", benchmarks=[ZULU])
    config = make_config([ZULU, ALPHA], arms=[raw(), arm])

    jobs = build_plan(config, tmp_path)
    assert [(job.ref.instance_id, job.arm_name) for job in jobs] == [
        ("z-1", "folder-raw"),
        ("z-1", "todo-ledger"),
        ("z-2", "folder-raw"),
        ("z-2", "todo-ledger"),
        ("a-1", "folder-raw"),
    ]
    only = build_plan(config, tmp_path, arms=["todo-ledger"])
    assert [(job.ref.instance_id, job.arm) for job in only] == [("z-1", arm), ("z-2", arm)]


def test_the_arm_without_memory_is_planned(add: Add, tmp_path: Path) -> None:
    add(ZULU, ["z-1", "z-2"])
    add(ALPHA, ["a-1"])
    arm = NoneArm(type="none", benchmarks=[ZULU])
    config = make_config([ZULU, ALPHA], arms=[raw(), arm])

    jobs = build_plan(config, tmp_path)
    assert [(job.ref.instance_id, job.arm_name) for job in jobs] == [
        ("z-1", "folder-raw"),
        ("z-1", "none"),
        ("z-2", "folder-raw"),
        ("z-2", "none"),
        ("a-1", "folder-raw"),
    ]
    only = build_plan(config, tmp_path, arms=["none"])
    assert [(job.ref.instance_id, job.arm) for job in only] == [("z-1", arm), ("z-2", arm)]


def test_an_external_arm_is_planned(add: Add, tmp_path: Path) -> None:
    add(ZULU, ["z-1", "z-2"])
    # Nothing listens there and the command does not exist: planning does not connect.
    arm = ExternalArm(
        type="external", name="brain", mcp="stdio:memh-no-such-server", control="http://x.invalid"
    )

    jobs = build_plan(make_config([ZULU], arms=[raw(), arm]), tmp_path)

    assert [(job.ref.instance_id, job.arm_name) for job in jobs] == [
        ("z-1", "folder-raw"),
        ("z-1", "brain"),
        ("z-2", "folder-raw"),
        ("z-2", "brain"),
    ]
    assert jobs[1].arm == arm


# The goalpost


@pytest.mark.parametrize(
    ("trust", "secondary", "mentions"),
    [
        (["accuracy", "acuracy"], ["turns_median"], ["acuracy", "goalpost.trust.metrics"]),
        (["accuracy"], ["turn_median"], ["turn_median", "goalpost.secondary.any_of"]),
        (["turns"], ["turns_median"], ["turns", "goalpost.trust.metrics"]),
        (["accuracy", "accuracy"], ["turns_median"], []),
        ([], ["turns_median"], []),
        (["accuracy"], [], []),
    ],
)
def test_a_goalpost_that_cannot_be_decided_stops_the_plan(
    add: Add, tmp_path: Path, trust: list[str], secondary: list[str], mentions: list[str]
) -> None:
    add(ZULU, ["z-1"])
    config = make_config([ZULU])
    goalpost = config.goalpost.model_copy(
        update={
            "trust": config.goalpost.trust.model_copy(update={"metrics": trust}),
            "secondary": config.goalpost.secondary.model_copy(update={"any_of": secondary}),
        }
    )

    with pytest.raises(PlanError) as raised:
        build_plan(config.model_copy(update={"goalpost": goalpost}), tmp_path)

    for text in mentions:
        assert text in str(raised.value)


# Trimmed runs


def trimmed(config: RunConfig, **limits: Any) -> RunConfig:
    return RunConfig.model_validate(config.model_dump() | {"trim": limits})


def sampled(ids: Sequence[str], n: int, seed: int, protocol: str = "trust") -> list[str]:
    """The stated draw over the sorted ids, in the order the adapter gave them."""
    keep = set(random.Random(f"{seed}:{protocol}").sample(sorted(ids), min(n, len(ids))))
    return [one for one in ids if one in keep]


@pytest.mark.parametrize("seed", [0, 7, 1234])
@pytest.mark.parametrize("instances", [1, 2])
def test_a_trimmed_plan_samples_the_instances_of_each_benchmark(
    three: dict[str, PlanAdapter], tmp_path: Path, seed: int, instances: int
) -> None:
    config = trimmed(make_config(seed=seed), instances=instances)

    jobs = build_plan(config, tmp_path)

    expected = [one for ids_ in INSTANCES.values() for one in sampled(ids_, instances, seed)]
    assert ids(jobs) == expected


@pytest.mark.parametrize("seed", [3, 8])
def test_every_arm_gets_the_same_trimmed_instances(add: Add, tmp_path: Path, seed: int) -> None:
    many = [f"n-{n}" for n in (5, 2, 9, 0, 7, 1, 8, 3, 6, 4)]
    add(ZULU, many)
    arms: list[Arm] = [raw(), NoneArm(type="none")]

    jobs = build_plan(trimmed(make_config([ZULU], arms, seed), instances=3), tmp_path)

    assert [(job.ref.instance_id, job.arm_name) for job in jobs] == [
        (one, arm) for one in sampled(many, 3, seed) for arm in ("folder-raw", "none")
    ]


def test_an_untrimmed_config_plans_every_instance(
    three: dict[str, PlanAdapter], tmp_path: Path
) -> None:
    config = RunConfig.model_validate(make_config().model_dump() | {"trim": None})

    assert ids(build_plan(config, tmp_path)) == EVERY_ID


def test_filters_work_on_a_trimmed_plan(three: dict[str, PlanAdapter], tmp_path: Path) -> None:
    jobs = build_plan(trimmed(make_config(), instances=1), tmp_path, only=[ALPHA])

    assert ids(jobs) == sampled(INSTANCES[ALPHA], 1, 7)


# Sized runs


class SizedAdapter:
    """Stands in for a registered benchmark; records the options it gets."""

    kind: Literal["qa", "env"] = "qa"

    def __init__(self, name: str, refs: list[InstanceRef]) -> None:
        self.name = name
        self.refs = refs
        self.asked: list[dict[str, Any]] = []
        self.generator_calls: list[dict[str, Any]] = []

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        self.asked.append(dict(opts))
        return list(self.refs)

    def generators(self, data_dir: Path, opts: dict[str, Any], seed: int) -> set[str]:
        self.generator_calls.append(dict(opts))
        return {"gen-model"}

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        raise AssertionError("planning must not load episodes")


def stand_in(
    monkeypatch: pytest.MonkeyPatch, name: str, per_protocol: int, protocols: Sequence[str]
) -> SizedAdapter:
    refs = [
        InstanceRef(
            benchmark=name,
            instance_id=f"{name}-{protocol}-{number}",
            protocol=protocol,  # type: ignore[arg-type]
            stratum=protocol,
        )
        for protocol in protocols
        for number in range(per_protocol)
    ]
    adapter = SizedAdapter(name, refs)
    monkeypatch.setitem(registry_module._adapters, name, adapter)
    return adapter


@pytest.mark.parametrize("seed", [0, 7, 99])
def test_a_size_keeps_instances_of_each_protocol_for_every_arm_alike(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seed: int
) -> None:
    from memh.sizes import Cut
    from memh.trim import cut_refs

    adapter = stand_in(monkeypatch, "locomo", 7, ["trust", "native"])
    arms: list[Arm] = [raw(), NoneArm(type="none")]
    config = make_config({"locomo": {"size": "small"}}, arms, seed)

    jobs = build_plan(config, tmp_path)

    kept = cut_refs(adapter.refs, Cut(instances=2, probes=10), seed)
    assert [(job.ref, job.arm_name) for job in jobs] == [
        (ref, arm) for ref in kept for arm in ("folder-raw", "none")
    ]
    assert sorted(ref.protocol for ref in kept) == ["native", "native", "trust", "trust"]
    assert build_plan(config, tmp_path) == jobs


def test_another_seed_can_plan_other_instances(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stand_in(monkeypatch, "locomo", 10, ["trust"])

    found = {
        tuple(ids(build_plan(make_config({"locomo": {"size": "medium"}}, seed=seed), tmp_path)))
        for seed in range(8)
    }

    assert len(found) > 1
    assert {len(one) for one in found} == {4}  # medium keeps 4 of each


def test_the_adapters_get_the_options_of_the_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    memconflict = stand_in(monkeypatch, "memconflict", 5, ["trust"])
    custom = stand_in(monkeypatch, "custom", 3, ["trust"])
    config = make_config(
        {
            "memconflict": {"size": "small"},
            "custom": {"suites": ["provenance"], "size": "large"},
        }
    )

    jobs = build_plan(config, tmp_path)

    assert memconflict.asked == [{"personas": 3, "n_per_type": 1}]
    assert custom.asked == [{"suites": ["provenance"], "episodes": 8}]
    assert custom.generator_calls == [{"suites": ["provenance"], "episodes": 8}]
    assert len(jobs) == 8  # neither size cuts instances
