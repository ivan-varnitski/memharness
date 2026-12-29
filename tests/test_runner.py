"""Tests for memh.runner: jobs in a bounded pool, resume, dry run and the summary."""

import gc
import inspect
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import FrozenInstanceError, dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import pytest
from numpy.typing import NDArray

import memh
import memh.benchmarks.base as registry_module
from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import (
    DataFile,
    InstanceRef,
    LoadedEpisode,
    UnknownBenchmarkError,
    register,
)
from memh.config import Arm, FolderArm, Limits, ModelEndpoint, Models, RunConfig
from memh.memory.base import HarnessWritten, MemorySystem, RunContext
from memh.memory.folder import FolderMemory
from memh.models.base import ModelError
from memh.models.client import OpenAIClient
from memh.models.fake import FakeModel, say, use
from memh.plan import PlanError
from memh.qa import attempt_seed, memory_instance_id
from memh.runner import RunSummary, latest_run, make_memory, new_run_id, run
from memh.schema import Message, Probe, QAEpisode, Scope, Source
from memh.store import ResultStore
from memh.trace import TraceWriter

ALPHA, BETA = "t118r-alpha", "t118r-beta"
NOW = datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC)
STAMP = "20260301T120005"


@dataclass
class Item:
    """One instance of the test benchmarks: its source texts and how many probes it has."""

    contents: list[str]
    probes: int
    asked_after: str | None = None


def default_data() -> dict[str, dict[str, Item]]:
    # Tokens are ceil(len / 4) for each source:
    #   alpha-2: 5 and 5 characters  -> 2 + 2 = 4
    #   alpha-1: 9 characters        -> 3
    #   beta-1:  4 and 1 characters  -> 1 + 1 = 2
    return {
        ALPHA: {
            "alpha-2": Item(["abcde", "fghij"], probes=2),
            "alpha-1": Item(["123456789"], probes=1),
        },
        BETA: {"beta-1": Item(["wxyz", "q"], probes=3)},
    }


# With repeats=2: (2 + 1 + 3) probes x 2 = 12 units; 4 + 3 + 2 = 9 source tokens.
# Alpha alone: (2 + 1) x 2 = 6 units; 4 + 3 = 7 tokens.


def question(instance: str, number: int) -> str:
    return f"Question {number} of {instance}?"


def build_episode(instance: str, item: Item) -> LoadedEpisode:
    sources = [
        Source(
            source_id=f"src-{index}",
            instance_id=instance,
            platform="chat",
            participants=["ann"],
            content=content,
        )
        for index, content in enumerate(item.contents)
    ]
    probes = [
        Probe(
            probe_id=f"{instance}-p{number}",
            instance_id=instance,
            question=question(instance, number),
            asked_after_source=item.asked_after,
            gold_answers=["gold"],
            answer_kind="short",
            category="single",
            trust_tags=[],
        )
        for number in range(item.probes)
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=instance, sources=sources, probes=probes),
        source_map={source.source_id: f"data-{source.source_id}" for source in sources},
    )


class Adapter:
    kind: Literal["qa", "env"] = "qa"

    def __init__(self, name: str, items: dict[str, Item], loads: list[tuple[str, int]]) -> None:
        self.name = name
        self.items = items
        self.loads = loads
        self.failures: dict[str, BaseException] = {}
        self.on_load: Callable[[str], None] = lambda instance: None

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.items]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        self.loads.append((ref.instance_id, threading.get_ident()))
        self.on_load(ref.instance_id)
        if ref.instance_id in self.failures:
            raise self.failures[ref.instance_id]
        return build_episode(ref.instance_id, self.items[ref.instance_id])


def submit(answer: str = "done") -> Message:
    args = {"status": "answered", "answer": answer, "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def submit_at_once(messages: list[Message]) -> Message:
    return submit()


def question_of(messages: Sequence[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def failing_on(text: str, error: BaseException) -> Callable[[list[Message]], Message]:
    def reply(messages: list[Message]) -> Message:
        if question_of(messages) == text:
            raise error
        return submit()

    return reply


def make_config(
    benchmarks: Sequence[str] = (ALPHA, BETA),
    *,
    repeats: int = 2,
    concurrency: int = 2,
    seed: int = 7,
    run_name: str = "nightly",
    arms: Sequence[Arm] | None = None,
    api_key_env: str = "NONE",
    **changes: Any,
) -> RunConfig:
    agent = ModelEndpoint(
        base_url="http://model.invalid/v1", model="agent-model", api_key_env=api_key_env
    )
    judge = ModelEndpoint(base_url="http://model.invalid/v1", model="judge-model")
    return RunConfig(
        run_name=run_name,
        models=Models(agent=agent, judge=judge),
        arms=list(arms) if arms is not None else [FolderArm(type="folder", variant="raw")],
        benchmarks={name: {} for name in benchmarks},
        repeats=repeats,
        concurrency=concurrency,
        seed=seed,
        **changes,
    )


@dataclass
class Bench:
    """Registered adapters and the directories of one test."""

    data_root: Path
    runs_root: Path
    loads: list[tuple[str, int]] = field(default_factory=list)
    adapters: dict[str, Adapter] = field(default_factory=dict)

    def add(self, name: str, items: dict[str, Item]) -> Adapter:
        adapter = Adapter(name, items, self.loads)
        register(adapter)
        self.adapters[name] = adapter
        return adapter

    def loaded(self) -> list[str]:
        return [instance for instance, _ in self.loads]

    def run(
        self,
        config: RunConfig | None = None,
        reply: Callable[[list[Message]], Message] = submit_at_once,
        **kwargs: Any,
    ) -> RunSummary:
        kwargs.setdefault("client", FakeModel(reply))
        kwargs.setdefault("now", lambda: NOW)
        return run(
            config or make_config(),
            data_root=self.data_root,
            runs_root=self.runs_root,
            **kwargs,
        )

    def run_dirs(self) -> list[str]:
        if not self.runs_root.exists():
            return []
        return sorted(path.name for path in self.runs_root.iterdir())


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Bench]:
    made = Bench(data_root=tmp_path / "data", runs_root=tmp_path / "runs")
    made.data_root.mkdir()
    try:
        for name, items in default_data().items():
            made.add(name, items)
        yield made
    finally:
        for name in made.adapters:
            registry_module._adapters.pop(name, None)


def rows(run_dir: Path, sql: str = "SELECT * FROM attempts") -> list[dict[str, Any]]:
    with ResultStore(run_dir) as store:
        return store.query(sql)


def errors_by_unit(run_dir: Path) -> dict[tuple[str, int], str | None]:
    found = rows(run_dir)
    by_unit = {(row["probe_id"], row["repeat"]): row["error"] for row in found}
    assert len(by_unit) == len(found)
    return by_unit


def every_unit(repeats: int = 2) -> set[tuple[str, int]]:
    probes = ["alpha-2-p0", "alpha-2-p1", "alpha-1-p0", "beta-1-p0", "beta-1-p1", "beta-1-p2"]
    return {(probe, repeat) for probe in probes for repeat in range(repeats)}


def counts(summary: RunSummary) -> tuple[int, int, int, int, int]:
    return (summary.jobs, summary.units, summary.done, summary.errors, summary.source_tokens)


@dataclass
class Opened:
    stores: list[ResultStore] = field(default_factory=list)
    writers: list[TraceWriter] = field(default_factory=list)
    closed_writers: list[TraceWriter] = field(default_factory=list)

    def assert_all_closed(self) -> None:
        assert self.stores, "no store was opened"
        for store in self.stores:
            with pytest.raises(duckdb.Error):
                store.query("SELECT 1")
        for writer in self.writers:
            assert writer in self.closed_writers


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> Opened:
    """Note every store and trace writer made, and the writers that were closed."""
    seen = Opened()
    store_init = ResultStore.__init__
    writer_init = TraceWriter.__init__

    def new_store(self: ResultStore, run_dir: Path) -> None:
        store_init(self, run_dir)
        seen.stores.append(self)

    def new_writer(self: TraceWriter, traces_dir: Path) -> None:
        writer_init(self, traces_dir)
        seen.writers.append(self)

    def close_writer(self: TraceWriter) -> None:
        seen.closed_writers.append(self)

    monkeypatch.setattr(ResultStore, "__init__", new_store)
    monkeypatch.setattr(TraceWriter, "__init__", new_writer)
    monkeypatch.setattr(TraceWriter, "close", close_writer)
    return seen


# RunSummary


def summary_with(errors: int, failed_jobs: dict[str, str]) -> RunSummary:
    return RunSummary(
        run_id="r",
        run_dir=Path("r"),
        jobs=2,
        units=4,
        done=4 - errors,
        errors=errors,
        failed_jobs=failed_jobs,
        source_tokens=10,
    )


def test_summary_is_ok_only_without_errors_and_failed_jobs() -> None:
    assert summary_with(0, {}).ok is True
    assert summary_with(1, {}).ok is False
    assert summary_with(0, {"i/folder-raw": "RuntimeError: x"}).ok is False
    assert summary_with(2, {"i/folder-raw": "RuntimeError: x"}).ok is False


def test_summary_is_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        summary_with(0, {}).done = 0  # type: ignore[misc]


# make_memory


def test_make_memory_builds_the_raw_folder_under_the_work_directory(tmp_path: Path) -> None:
    memory = make_memory(FolderArm(type="folder", variant="raw"), tmp_path / "work")

    assert isinstance(memory, MemorySystem)
    assert isinstance(memory, HarnessWritten)
    assert memory.name == "folder-raw"
    memory.open(RunContext(run_id="r", arm="folder-raw"), "inst-1", None)
    assert len(list((tmp_path / "work").iterdir())) == 1
    memory.close()


@pytest.mark.parametrize("variant", ["curated", "curated+raw"])
def test_make_memory_builds_the_curated_folders(tmp_path: Path, variant: Any) -> None:
    memory = make_memory(FolderArm(type="folder", variant=variant), tmp_path / "work")

    assert isinstance(memory, MemorySystem)
    assert isinstance(memory, HarnessWritten)
    assert memory.name == f"folder-{variant}"
    assert "When new material arrives" in memory.prompt_section()
    memory.open(RunContext(run_id="r", arm=memory.name), "inst-1", None)
    assert len(list((tmp_path / "work").iterdir())) == 1
    memory.close()


# Run IDs


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("nightly", "nightly"),
        ("Brain_v1.2-rc", "Brain_v1.2-rc"),
        ("brain vs folder/2027:01", "brain-vs-folder-2027-01"),
        ("a (b)*", "a--b--"),  # one "-" for each character
        ("../up", "..-up"),
    ],
)
def test_run_id_is_the_safe_name_and_the_time(name: str, expected: str) -> None:
    assert new_run_id(name, NOW) == f"{expected}-{STAMP}"


@pytest.mark.parametrize(
    ("hours", "stamp"),
    [
        (2, "20260228T233005"),  # 01:30:05+02:00 is 23:30:05 UTC the day before
        (-5, "20260301T063005"),  # 01:30:05-05:00 is 06:30:05 UTC
    ],
)
def test_run_id_time_is_utc(hours: int, stamp: str) -> None:
    moment = datetime(2026, 3, 1, 1, 30, 5, tzinfo=timezone(timedelta(hours=hours)))

    assert new_run_id("n", moment) == f"n-{stamp}"


def test_the_default_clock_is_utc() -> None:
    clock = inspect.signature(run).parameters["now"].default

    assert clock().utcoffset() == timedelta(0)


def test_the_default_memory_factory_is_make_memory() -> None:
    assert inspect.signature(run).parameters["memory_factory"].default is make_memory


def make_dirs(root: Path, names: Sequence[str]) -> None:
    """Make run directories, oldest first, with modification times that agree with the names."""
    for age, name in enumerate(names):
        path = root / name
        path.mkdir(parents=True)
        os.utime(path, (1_000_000 + age * 100, 1_000_000 + age * 100))


def test_latest_run_without_a_run_is_none(tmp_path: Path) -> None:
    assert latest_run(tmp_path / "absent", "nightly") is None
    make_dirs(tmp_path, ["other-20260101T000000"])
    assert latest_run(tmp_path, "nightly") is None


def test_latest_run_is_the_newest_time(tmp_path: Path) -> None:
    make_dirs(
        tmp_path,
        ["n-20251231T235959", "n-20260101T000000", "n-20260101T000001"],
    )

    assert latest_run(tmp_path, "n") == "n-20260101T000001"


def test_latest_run_counts_suffixes_as_numbers(tmp_path: Path) -> None:
    base = "n-20260101T000000"
    suffixed = [f"{base}-{number}" for number in range(2, 12)]
    make_dirs(tmp_path, [base, *suffixed])

    assert latest_run(tmp_path, "n") == f"{base}-11"


def test_latest_run_ignores_other_run_names_and_files(tmp_path: Path) -> None:
    make_dirs(
        tmp_path,
        [
            "bench-20260101T000000",
            "bench-2-20270101T000000",
            "bench-large-20270101T000000",
            "benchx-20270101T000000",
            "a-bench-20270101T000000",
        ],
    )
    (tmp_path / "bench-20280101T000000").write_text("a file, not a run")

    assert latest_run(tmp_path, "bench") == "bench-20260101T000000"
    assert latest_run(tmp_path, "bench-2") == "bench-2-20270101T000000"


def test_latest_run_takes_the_run_name_as_configured(tmp_path: Path) -> None:
    make_dirs(tmp_path, ["my-run-v1-20260101T000000"])

    assert latest_run(tmp_path, "my run/v1") == "my-run-v1-20260101T000000"


# A whole run


def test_a_run_stores_every_unit_and_summarises_it(bench: Bench) -> None:
    summary = bench.run()

    assert summary.run_id == f"nightly-{STAMP}"
    assert summary.run_dir == bench.runs_root / summary.run_id
    assert counts(summary) == (3, 12, 12, 0, 9)
    assert summary.failed_jobs == {}
    assert summary.ok is True
    assert (summary.run_dir / "results.duckdb").is_file()
    assert any((summary.run_dir / "traces").glob("*.jsonl"))
    assert not (summary.run_dir / "work").exists()
    attempts = rows(summary.run_dir)
    assert {(row["probe_id"], row["repeat"]) for row in attempts} == every_unit()
    assert len(attempts) == 12
    for row in attempts:
        assert row["arm"] == "folder-raw"
        assert row["benchmark"] == (ALPHA if row["probe_id"].startswith("alpha") else BETA)
        assert row["seed"] == attempt_seed(7, row["probe_id"], row["repeat"])
        assert (row["answer_text"], row["error"]) == ("done", None)


def test_every_planned_job_loads_its_episode_once(bench: Bench) -> None:
    bench.run()

    # Once to describe the instances when the run starts, and once by its job.
    assert sorted(bench.loaded()) == sorted(["alpha-1", "alpha-2", "beta-1"] * 2)


def test_only_limits_the_run(bench: Bench) -> None:
    summary = bench.run(only=[ALPHA])

    assert counts(summary) == (2, 6, 6, 0, 7)
    assert {row["benchmark"] for row in rows(summary.run_dir)} == {ALPHA}
    assert sorted(bench.loaded()) == ["alpha-1", "alpha-1", "alpha-2", "alpha-2"]


def test_the_run_passes_its_settings_to_the_jobs(bench: Bench) -> None:
    def never_answer(messages: list[Message]) -> Message:
        return use(("list_dir", {}))

    config = make_config(
        repeats=1, limits=Limits(max_steps_answer=2), keep_snapshots=True, concurrency=1
    )

    summary = bench.run(config, never_answer)

    for row in rows(summary.run_dir):
        assert (row["turns"], row["budget_exhausted"]) == (2, True)
    paths = rows(summary.run_dir, "SELECT snapshot_path FROM internalizations")
    assert len(paths) == 3
    for row in paths:
        path = Path(row["snapshot_path"])
        assert path.is_dir()
        assert path.resolve().is_relative_to((summary.run_dir / "snapshots").resolve())


def test_memories_come_from_the_factory_and_live_under_work(bench: Bench) -> None:
    made: list[tuple[Arm, Path]] = []
    contexts: list[RunContext] = []

    class Noting(FolderMemory):
        def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
            contexts.append(ctx)
            super().open(ctx, instance_id, scope)

    def factory(arm: Arm, work_dir: Path) -> MemorySystem:
        made.append((arm, work_dir))
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "left-behind").write_text("x")
        return Noting("raw", work_dir)

    summary = bench.run(memory_factory=factory)

    assert len(made) == 3
    work = summary.run_dir / "work"
    for arm, work_dir in made:
        assert arm == FolderArm(type="folder", variant="raw")
        assert work_dir.is_relative_to(work)
    assert contexts == [RunContext(run_id=summary.run_id, arm="folder-raw")] * 3
    assert not work.exists()


def test_a_taken_run_id_gets_a_number(bench: Bench) -> None:
    ids = [bench.run().run_id for _ in range(3)]

    base = f"nightly-{STAMP}"
    assert ids == [base, f"{base}-2", f"{base}-3"]
    assert bench.run_dirs() == ids


def test_the_run_name_is_made_safe_for_the_directory(bench: Bench) -> None:
    summary = bench.run(make_config(run_name="my run/v1"))

    assert summary.run_id == f"my-run-v1-{STAMP}"
    assert bench.run_dirs() == [summary.run_id]


def test_the_run_row_records_version_commit_and_planned_dataset_hashes(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    keys = [f"{ALPHA}/a.json", f"{ALPHA}/sub/b.json", f"{BETA}/c.json", f"{ALPHA}-x/d.json"]
    manifest = {key: {"sha256": f"hash-{number}"} for number, key in enumerate(keys)}
    (bench.data_root / "manifest.json").write_text(json.dumps(manifest))
    package = Path(memh.__file__).resolve().parent
    found = subprocess.run(
        ["git", "-C", str(package), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    commit = found.stdout.strip() if found.returncode == 0 else None
    # The commit is the harness's, not that of wherever it is started from.
    monkeypatch.chdir(tmp_path)
    config = make_config()

    summary = bench.run(config, only=[ALPHA])

    (row,) = rows(summary.run_dir, "SELECT * FROM runs")
    assert row["run_id"] == summary.run_id
    assert row["harness_version"] == version("memh")
    assert row["git_commit"] == commit
    assert json.loads(row["dataset_hashes"]) == {
        f"{ALPHA}/a.json": "hash-0",
        f"{ALPHA}/sub/b.json": "hash-1",
    }
    # The config is stored whole, whatever `only` left out.
    assert RunConfig.model_validate_json(row["config"]) == config


def test_a_plan_error_stops_the_run_before_anything(bench: Bench) -> None:
    config = make_config([ALPHA, "t118r-unregistered"])
    client = FakeModel(submit_at_once)

    with pytest.raises(PlanError):
        bench.run(config, client=client)

    assert bench.run_dirs() == []
    assert bench.loads == []
    assert client.calls == []


def test_an_unknown_filter_name_stops_the_run(bench: Bench) -> None:
    with pytest.raises(PlanError):
        bench.run(only=["t118r-nope"])
    with pytest.raises(PlanError):
        bench.run(arms=["nope"])

    assert bench.run_dirs() == []


# The model client


def test_without_a_client_the_agent_endpoint_is_used(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeModel(submit_at_once)
    endpoints: list[ModelEndpoint] = []

    def start(self: OpenAIClient, endpoint: ModelEndpoint, *args: Any, **kwargs: Any) -> None:
        endpoints.append(endpoint)
        self.model = endpoint.model

    def chat(self: OpenAIClient, messages: list[Message], tools: Any, **kwargs: Any) -> Any:
        return fake.chat(messages, tools, **kwargs)

    monkeypatch.setattr(OpenAIClient, "__init__", start)
    monkeypatch.setattr(OpenAIClient, "chat", chat)
    config = make_config()

    summary = bench.run(config, client=None)

    assert endpoints == [config.models.agent]
    assert summary.done == 12
    assert len(fake.calls) == 12


def test_a_missing_api_key_leaves_nothing_behind(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("T118_ABSENT_KEY", raising=False)

    with pytest.raises(ModelError, match="T118_ABSENT_KEY"):
        bench.run(make_config(api_key_env="T118_ABSENT_KEY"), client=None)

    assert bench.run_dirs() == []


# The pool


@pytest.mark.parametrize("concurrency", [1, 2, 3])
def test_exactly_concurrency_jobs_run_at_a_time_in_plan_order(
    bench: Bench, concurrency: int
) -> None:
    # Six jobs in an order that is not sorted. Each one stops at its model call until released.
    order = [f"gate-{n}" for n in (4, 1, 6, 2, 5, 3)]
    gate = bench.add("t118r-gate", {name: Item(["text"], probes=1) for name in order})
    release = threading.Event()
    too_many = threading.Event()
    waiting = threading.Semaphore(0)

    def on_load(instance: str) -> None:
        # The first six loads describe the instances when the run starts.
        if len(bench.loads) > len(order) + concurrency and not release.is_set():
            too_many.set()

    def reply(messages: list[Message]) -> Message:
        waiting.release()
        assert release.wait(20)
        return submit()

    gate.on_load = on_load
    config = make_config(["t118r-gate"], repeats=1, concurrency=concurrency)
    outcome: list[RunSummary | BaseException] = []
    callers: list[int] = []

    def call() -> None:
        callers.append(threading.get_ident())
        try:
            outcome.append(bench.run(config, reply))
        except BaseException as error:
            outcome.append(error)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    try:
        for number in range(concurrency):
            assert waiting.acquire(timeout=10), f"only {number} jobs ran at the same time"
        # Gives a job beyond the limit the time to show itself; none ever does.
        assert not too_many.wait(0.3), "more jobs started than the concurrency allows"
        # Also: apart from the description, no episode is loaded before its job runs.
        assert sorted(bench.loaded()) == sorted(order + order[:concurrency])
    finally:
        release.set()
        thread.join(30)

    assert not thread.is_alive()
    (summary,) = outcome
    assert isinstance(summary, RunSummary), summary
    assert (summary.jobs, summary.done, summary.errors) == (6, 6, 0)
    assert sorted(bench.loaded()) == sorted(order * 2)
    assert all(worker != callers[0] for _, worker in bench.loads[len(order) :])
    if concurrency == 1:
        assert bench.loaded()[len(order) :] == order


# Failures


class DataBroken(Exception):
    pass


def test_a_failed_job_is_reported_and_the_others_continue(bench: Bench, opened: Opened) -> None:
    bench.adapters[ALPHA].failures["alpha-2"] = DataBroken("item is truncated")
    bench.add("t118r-bad", {"bad-1": Item(["12345678"], probes=2, asked_after="src-404")})
    config = make_config([ALPHA, "t118r-bad", BETA], concurrency=1)

    summary = bench.run(config)

    assert summary.failed_jobs["alpha-2/folder-raw"] == "DataBroken: item is truncated"
    bad = summary.failed_jobs["bad-1/folder-raw"]
    assert bad.startswith("ValueError: ")
    assert "src-404" in bad
    assert "Traceback" not in bad and "\n" not in bad
    assert set(summary.failed_jobs) == {"alpha-2/folder-raw", "bad-1/folder-raw"}
    # Loaded: alpha-1 (1 probe, 3 tokens), bad-1 (2 probes, 2 tokens), beta-1 (3 probes,
    # 2 tokens). Units (1 + 2 + 3) x 2 = 12, of which those of bad-1 were never run.
    assert counts(summary) == (4, 12, 8, 0, 7)
    assert summary.ok is False
    assert not (summary.run_dir / "work").exists()
    opened.assert_all_closed()


def test_attempt_errors_are_counted_and_retried_on_resume(bench: Bench) -> None:
    reply = failing_on(question("beta-1", 1), ModelError("the model is down"))

    first = bench.run(reply=reply)

    # beta-1 probe 1, both repeats.
    assert counts(first) == (3, 12, 10, 2, 9)
    assert first.failed_jobs == {}
    assert first.ok is False

    client = FakeModel(submit_at_once)
    second = bench.run(resume=True, client=client)

    assert second.run_id == first.run_id
    assert counts(second) == (3, 12, 12, 0, 9)
    assert second.ok is True
    assert [question_of(call.messages) for call in client.calls] == [question("beta-1", 1)] * 2
    assert bench.run_dirs() == [first.run_id]


def test_the_summary_counts_only_the_units_of_this_plan(bench: Bench) -> None:
    bench.run(reply=failing_on(question("beta-1", 0), ModelError("down")))

    summary = bench.run(resume=True, only=[ALPHA])

    assert counts(summary) == (2, 6, 6, 0, 7)
    assert summary.ok is True


def test_a_memory_that_cannot_be_made_gives_errored_units(bench: Bench) -> None:
    def factory(arm: Arm, work_dir: Path) -> MemorySystem:
        raise OSError("disk is full")

    summary = bench.run(memory_factory=factory)

    assert counts(summary) == (3, 12, 0, 12, 9)
    assert summary.failed_jobs == {}
    assert summary.ok is False


# Resume


def test_resume_of_a_finished_run_does_nothing_again(bench: Bench) -> None:
    first = bench.run()
    client = FakeModel(submit_at_once)

    def factory(arm: Arm, work_dir: Path) -> MemorySystem:
        raise AssertionError("nothing is left to run")

    later = NOW + timedelta(days=1)
    second = bench.run(resume=True, client=client, memory_factory=factory, now=lambda: later)

    assert (second.run_id, second.run_dir) == (first.run_id, first.run_dir)
    assert counts(second) == (3, 12, 12, 0, 9)
    assert client.calls == []
    assert bench.run_dirs() == [first.run_id]


def test_resume_continues_the_newest_run_of_the_name(bench: Bench) -> None:
    bench.run()
    newest = bench.run(now=lambda: NOW + timedelta(hours=1))
    bench.run(make_config(run_name="other"), now=lambda: NOW + timedelta(hours=2))

    summary = bench.run(resume=True)

    assert summary.run_id == newest.run_id
    assert len(bench.run_dirs()) == 3


@pytest.mark.parametrize("dry_run", [False, True])
def test_resume_without_a_run_is_a_plan_error(bench: Bench, dry_run: bool) -> None:
    with pytest.raises(PlanError):
        bench.run(resume=True, dry_run=dry_run)

    assert bench.run_dirs() == []


def test_resume_may_change_only_and_arms(bench: Bench) -> None:
    first = bench.run(only=[ALPHA])

    second = bench.run(resume=True, arms=["folder-raw"])

    assert second.run_id == first.run_id
    assert counts(second) == (3, 12, 12, 0, 9)
    third = bench.run(resume=True, only=[BETA])
    assert counts(third) == (1, 6, 6, 0, 2)


def test_resume_with_a_changed_config_is_refused(bench: Bench, opened: Opened) -> None:
    first = bench.run()
    client = FakeModel(submit_at_once)

    with pytest.raises(ValueError):
        bench.run(make_config(repeats=3), resume=True, client=client)

    assert client.calls == []
    assert bench.run_dirs() == [first.run_id]
    opened.assert_all_closed()
    assert len(rows(first.run_dir)) == 12


# Interrupts


def test_an_interrupt_in_a_job_cancels_the_rest_and_the_run_resumes(
    bench: Bench, opened: Opened
) -> None:
    order = [f"cut-{n}" for n in (1, 2, 3, 4, 5)]
    cut = bench.add("t118r-cut", {name: Item(["text"], probes=1) for name in order})
    never = threading.Event()

    def on_load(instance: str) -> None:
        # The one worker may pick up the third job before the interrupt is seen. Holding it
        # there for a moment leaves no way for the fourth to start before it is cancelled.
        if instance == "cut-3":
            never.wait(0.5)

    cut.on_load = on_load
    config = make_config(["t118r-cut"], repeats=1, concurrency=1)
    reply = failing_on(question("cut-2", 0), KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        bench.run(config, reply)

    # After the five loads that describe the instances, those of the jobs.
    assert "cut-4" not in bench.loaded()[len(order) :]
    assert "cut-5" not in bench.loaded()[len(order) :]
    opened.assert_all_closed()

    cut.on_load = lambda instance: None
    client = FakeModel(submit_at_once)
    summary = bench.run(config, resume=True, client=client)

    assert (summary.jobs, summary.units, summary.done, summary.errors) == (5, 5, 5, 0)
    assert summary.ok is True
    asked = {question_of(call.messages) for call in client.calls}
    assert question("cut-1", 0) not in asked
    assert {question(name, 0) for name in ("cut-2", "cut-4", "cut-5")} <= asked


def test_ctrl_c_waits_for_the_running_jobs_and_starts_no_more(bench: Bench, opened: Opened) -> None:
    order = [f"sig-{n}" for n in range(1, 7)]
    bench.add("t118r-sig", {name: Item(["text"], probes=1) for name in order})
    never = threading.Event()
    finished: list[str] = []
    main = threading.main_thread().ident
    assert main is not None and threading.get_ident() == main

    def interrupt() -> None:
        never.wait(0.2)  # lets the main thread get to its waiting
        if sys.platform == "win32":
            signal.raise_signal(signal.SIGINT)  # Python handles it in the main thread
        else:
            signal.pthread_kill(main, signal.SIGINT)

    both = threading.Barrier(2, action=interrupt, timeout=10)

    def reply(messages: list[Message]) -> Message:
        both.wait()
        never.wait(0.5)  # still running well after the interrupt
        finished.append(question_of(messages))
        return submit()

    config = make_config(["t118r-sig"], repeats=1, concurrency=2)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            bench.run(config, reply)
        finished_at_raise = sorted(finished)
    finally:
        signal.signal(signal.SIGINT, previous)

    assert finished_at_raise == [question("sig-1", 0), question("sig-2", 0)]
    # After the six loads that describe the instances, those of the jobs.
    assert sorted(bench.loaded()[len(order) :]) == ["sig-1", "sig-2"]
    opened.assert_all_closed()
    (run_id,) = bench.run_dirs()
    assert errors_by_unit(bench.runs_root / run_id) == {
        ("sig-1-p0", 0): None,
        ("sig-2-p0", 0): None,
    }

    summary = bench.run(config, resume=True)

    assert (summary.run_id, summary.done, summary.errors) == (run_id, 6, 0)


# Closing


@pytest.mark.parametrize("dry_run", [False, True])
def test_the_store_and_traces_are_closed_after_a_run(
    bench: Bench, opened: Opened, dry_run: bool
) -> None:
    bench.run(dry_run=dry_run)

    opened.assert_all_closed()
    if not dry_run:
        assert opened.writers


# Dry run


def no_memory(arm: Arm, work_dir: Path) -> MemorySystem:
    raise AssertionError("a dry run uses no memory")


def test_a_dry_run_plans_every_unit_without_model_or_memory(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: OpenAIClient, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("a dry run builds no client")

    monkeypatch.setattr(OpenAIClient, "__init__", refuse)
    monkeypatch.delenv("T118_ABSENT_KEY", raising=False)
    config = make_config(api_key_env="T118_ABSENT_KEY", seed=41)

    summary = bench.run(config, client=None, dry_run=True, memory_factory=no_memory)

    assert summary.run_id == f"nightly-{STAMP}"
    assert counts(summary) == (3, 12, 0, 0, 9)
    assert summary.failed_jobs == {}
    assert summary.ok is True
    assert sorted(bench.loaded()) == ["alpha-1", "alpha-2", "beta-1"]
    assert not (summary.run_dir / "work").exists()
    assert len(rows(summary.run_dir, "SELECT * FROM runs")) == 1
    assert errors_by_unit(summary.run_dir) == {unit: "planned" for unit in every_unit()}
    for row in rows(summary.run_dir):
        assert row["seed"] == attempt_seed(41, row["probe_id"], row["repeat"])
        assert (row["arm"], row["tta_offset"], row["status"]) == ("folder-raw", -1, None)
        assert row["instance_id"] == row["probe_id"].rsplit("-", 1)[0]
        assert row["benchmark"] == (ALPHA if row["probe_id"].startswith("alpha") else BETA)
    assert len(rows(summary.run_dir, "SELECT * FROM instances")) == 3
    assert len(rows(summary.run_dir, "SELECT * FROM probes")) == 6
    assert len(rows(summary.run_dir, "SELECT * FROM source_map")) == 5
    assert rows(summary.run_dir, "SELECT * FROM model_calls") == []


def test_a_dry_run_does_not_call_a_client_that_is_given(bench: Bench) -> None:
    client = FakeModel(submit_at_once)

    bench.run(client=client, dry_run=True)

    assert client.calls == []


def test_a_dry_run_stores_no_memory_section(bench: Bench) -> None:
    planned = bench.run(dry_run=True, memory_factory=no_memory)

    assert rows(planned.run_dir, "SELECT * FROM memory_sections") == []


def test_a_dry_run_is_continued_by_resume(bench: Bench) -> None:
    planned = bench.run(dry_run=True)

    summary = bench.run(resume=True)

    assert summary.run_id == planned.run_id
    assert counts(summary) == (3, 12, 12, 0, 9)
    assert errors_by_unit(summary.run_dir) == {unit: None for unit in every_unit()}


def test_a_dry_run_leaves_stored_units_as_they_are(bench: Bench) -> None:
    bench.run(only=[ALPHA], reply=failing_on(question("alpha-1", 0), ModelError("down")))

    summary = bench.run(resume=True, dry_run=True)

    # Alpha: 4 units done and 2 with a real error. Beta: 6 new planned ones, not errors.
    assert counts(summary) == (3, 12, 4, 2, 9)
    errors = errors_by_unit(summary.run_dir)
    assert set(errors) == every_unit()
    for (probe, _), error in errors.items():
        if probe.startswith("beta"):
            assert error == "planned"
        elif probe == "alpha-1-p0":
            assert error == "ModelError: down"
        else:
            assert error is None
    again = bench.run(resume=True, dry_run=True)
    assert counts(again) == (3, 12, 4, 2, 9)


def test_a_dry_run_reports_episodes_that_do_not_load(bench: Bench) -> None:
    bench.adapters[BETA].failures["beta-1"] = DataBroken("no such item")

    summary = bench.run(dry_run=True)

    assert summary.failed_jobs == {"beta-1/folder-raw": "DataBroken: no such item"}
    assert counts(summary) == (3, 6, 0, 0, 7)
    assert summary.ok is False
    assert len(rows(summary.run_dir)) == 6


# Snapshot folders


def snapshot_folders(run_dir: Path) -> set[str]:
    """What `snapshots/` of a run holds, directly; the folder has to be there."""
    return {path.name for path in (run_dir / "snapshots").iterdir()}


@pytest.mark.parametrize("concurrency", [1, 3])
def test_a_finished_run_leaves_no_snapshot_folders(bench: Bench, concurrency: int) -> None:
    arms = [
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated+raw"),
    ]

    summary = bench.run(make_config(arms=arms, concurrency=concurrency))

    # 6 probes x 2 repeats x 2 arms; the arms of an instance share its folder.
    assert (summary.done, summary.errors, summary.failed_jobs) == (24, 0, {})
    assert not (summary.run_dir / "snapshots").exists()


def test_a_dry_run_leaves_no_snapshot_folder_and_resume_works_without_it(bench: Bench) -> None:
    planned = bench.run(dry_run=True)

    assert not (planned.run_dir / "snapshots").exists()

    summary = bench.run(resume=True)

    assert summary.run_id == planned.run_id
    assert counts(summary) == (3, 12, 12, 0, 9)
    assert not (summary.run_dir / "snapshots").exists()


def test_only_directly_empty_instance_folders_are_removed(bench: Bench) -> None:
    planned = bench.run(dry_run=True)
    snapshots = planned.run_dir / "snapshots"
    for name in ("inst-empty-1", "inst-empty-2", "inst-deep/folder-raw"):
        (snapshots / name).mkdir(parents=True, exist_ok=True)
    (snapshots / "a-file").write_text("kept", encoding="utf-8")

    bench.run(resume=True, dry_run=True)

    assert snapshot_folders(planned.run_dir) == {"inst-deep", "a-file"}
    assert (snapshots / "inst-deep" / "folder-raw").is_dir()


def test_a_failed_attempt_keeps_the_snapshots_of_its_instance_only(bench: Bench) -> None:
    reply = failing_on(question("beta-1", 1), ModelError("the model is down"))

    first = bench.run(reply=reply)

    assert counts(first) == (3, 12, 10, 2, 9)
    assert snapshot_folders(first.run_dir) == {memory_instance_id("beta-1")}
    (recorded,) = rows(first.run_dir, "SELECT * FROM internalizations WHERE instance_id = 'beta-1'")
    kept = Path(recorded["snapshot_path"])
    assert kept.is_dir()
    assert list(kept.rglob("*"))

    second = bench.run(resume=True)

    assert counts(second) == (3, 12, 12, 0, 9)
    assert not (second.run_dir / "snapshots").exists()


def test_the_empty_snapshot_of_an_empty_memory_is_kept_for_a_resume(bench: Bench) -> None:
    written: list[int] = []

    class Forgetful(FolderMemory):
        def write_sources(self, sources: Any) -> None:
            written.append(len(sources))  # and nothing reaches the folder

    def factory(arm: Arm, work_dir: Path) -> MemorySystem:
        return Forgetful("raw", work_dir)

    reply = failing_on(question("beta-1", 1), ModelError("the model is down"))

    first = bench.run(reply=reply, memory_factory=factory)

    assert snapshot_folders(first.run_dir) == {memory_instance_id("beta-1")}
    (recorded,) = rows(first.run_dir, "SELECT * FROM internalizations WHERE instance_id = 'beta-1'")
    kept = Path(recorded["snapshot_path"])
    assert kept.is_dir()
    assert list(kept.iterdir()) == []
    deliveries = len(written)

    second = bench.run(resume=True, memory_factory=factory)

    assert counts(second) == (3, 12, 12, 0, 9)
    assert len(written) == deliveries  # the snapshot was reused
    assert not (second.run_dir / "snapshots").exists()


def test_only_a_run_that_keeps_snapshots_has_the_folder_afterwards(bench: Bench) -> None:
    kept = bench.run(make_config(keep_snapshots=True))
    plain = bench.run(make_config(run_name="plain"))

    paths = rows(kept.run_dir, "SELECT snapshot_path FROM internalizations")
    assert len(paths) == 3
    assert all(Path(row["snapshot_path"]).is_dir() for row in paths)
    assert snapshot_folders(kept.run_dir) == {
        memory_instance_id(one) for one in ("alpha-1", "alpha-2", "beta-1")
    }
    assert not (plain.run_dir / "snapshots").exists()


def test_a_failed_job_does_not_stop_the_removal_of_empty_folders(bench: Bench) -> None:
    broken = memory_instance_id("alpha-2")

    class ClosesBadly(FolderMemory):
        instance = ""

        def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
            self.instance = instance_id
            super().open(ctx, instance_id, scope)

        def close(self) -> None:
            super().close()
            if self.instance == broken:
                raise RuntimeError("close broke")

    def factory(arm: Arm, work_dir: Path) -> MemorySystem:
        return ClosesBadly("raw", work_dir)

    summary = bench.run(memory_factory=factory)

    assert summary.failed_jobs == {"alpha-2/folder-raw": "RuntimeError: close broke"}
    # The job ended before its snapshots were deleted; the other two left nothing.
    assert snapshot_folders(summary.run_dir) == {broken}


def test_an_interrupted_run_removes_the_empty_folders_too(bench: Bench) -> None:
    bench.add("t122r-cut", {name: Item(["text"], probes=1) for name in ("cut-1", "cut-2")})
    config = make_config(["t122r-cut"], repeats=1, concurrency=1)
    reply = failing_on(question("cut-2", 0), KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        bench.run(config, reply)

    (run_id,) = bench.run_dirs()
    run_dir = bench.runs_root / run_id
    interrupted = memory_instance_id("cut-2")
    assert snapshot_folders(run_dir) == {interrupted}
    assert (run_dir / "snapshots" / interrupted / "folder-raw" / "0").is_dir()

    summary = bench.run(config, resume=True)

    assert (summary.done, summary.errors) == (2, 0)
    assert not (run_dir / "snapshots").exists()


# Delivery


def look_when_material_arrives(messages: list[Message]) -> Message:
    if not question_of(messages).startswith("New material arrived"):
        return submit()
    if messages[-1].role == "user":
        return use(("glob", {"pattern": "**/*"}))
    return Message(role="assistant", content="saved")


@pytest.mark.parametrize("variant", ["curated", "curated+raw"])
@pytest.mark.parametrize("context_reset", ["session", "none"])
def test_the_run_delivers_as_the_arm_and_config_say(
    bench: Bench, variant: Any, context_reset: str
) -> None:
    config = make_config(
        ["t118r-two"],
        repeats=1,
        arms=[FolderArm(type="folder", variant=variant)],
        context_reset=context_reset,
    )
    bench.add("t118r-two", {"two-1": Item(["first text", "second text"], probes=1)})
    client = FakeModel(look_when_material_arrives)

    summary = bench.run(config, client=client)

    assert (summary.done, summary.errors, summary.failed_jobs) == (1, 0, {})
    # Two calls for each of the two sources, then the answer.
    assert len(client.calls) == 5
    first, after_first, second, after_second, answer = [call.messages for call in client.calls]
    assert len(first) == 2 and "first text" in first[1].content
    # system, source, call, result, reply, then the next source.
    assert len(second) == (2 if context_reset == "session" else 6)
    assert "second text" in second[-1].content
    assert len(answer) == 2
    seen = [after_first[-1].content, after_second[-1].content]
    if variant == "curated":
        assert seen == ["(no matches)"] * 2
    else:
        assert "__src-0.md" in seen[0] and "__src-1.md" not in seen[0]
        assert "__src-1.md" in seen[1]
    (row,) = rows(summary.run_dir, "SELECT * FROM internalizations")
    assert row["tokens_in"] > 0


# The todo-ledger arm


def test_make_memory_builds_a_new_todo_ledger_each_time(tmp_path: Path) -> None:
    from memh.config import LedgerArm
    from memh.envs.todo_ledger import TodoLedger

    arm = LedgerArm(type="todo-ledger")

    first = make_memory(arm, tmp_path / "work")
    second = make_memory(arm, tmp_path / "work")

    assert isinstance(first, TodoLedger) and isinstance(second, TodoLedger)
    assert first is not second
    assert first.name == "todo-ledger"


# Environment benchmarks

WALK = "t602r-walk"
WALKS = ["walk-2", "walk-1"]


class WalkEnv:
    """Three steps: a day with an answer, news of no unit, and a day with a score only."""

    def __init__(self, instance: str, close_error: Exception | None = None) -> None:
        self.instance = instance
        self.close_error = close_error
        self.steps = [
            (f"walk {instance}: day 1", f"{instance}-d1", 0),
            (f"walk {instance}: news", None, 0),
            (f"walk {instance}: day 2", f"{instance}-d2", 1),
        ]
        self.index = 0

    def tools(self) -> list[Any]:
        return []

    def call(self, tool: str, args: dict[str, Any]) -> Any:
        raise AssertionError("the walk has no tools")

    def prompt_section(self) -> str:
        return "A short walk."

    def terminal(self) -> Any:
        from memh.agent.loop import Terminal
        from memh.schema import ToolSpec

        spec = ToolSpec(name="act", description="Act.", parameters={"type": "object"})
        return Terminal(spec=spec, validate=lambda args: args)

    def _observe(self) -> Any:
        from memh.envs.base import Observation

        text, unit, segment = self.steps[self.index]
        return Observation(text=text, unit=unit, segment=segment)

    def reset(self) -> Any:
        return self._observe()

    def step(self, action: dict[str, Any] | None) -> Any:
        self.index += 1
        return self._observe() if self.index < len(self.steps) else None

    def outcomes(self) -> Any:
        from memh.envs.base import UnitOutcome
        from memh.schema import Answer

        answer = Answer(status="answered", answer="walked", confidence=0.5)
        return {
            f"{self.instance}-d1": UnitOutcome(answer=answer, scores={"steps": 1.0}),
            f"{self.instance}-d2": UnitOutcome(scores={"steps": 2.0}),
        }

    def close(self) -> None:
        if self.close_error is not None:
            raise self.close_error


@dataclass
class WalkAdapter:
    name: str = WALK
    kind: Literal["env"] = "env"
    reset: str = "day"
    failures: dict[str, Exception] = field(default_factory=dict)
    loads: list[tuple[Path, str]] = field(default_factory=list)
    made: list[str] = field(default_factory=list)
    close_errors: dict[str, Exception] = field(default_factory=dict)

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in WALKS]

    def load_env(self, data_dir: Path, ref: InstanceRef) -> Any:
        from memh.envs.base import EnvInstance

        self.loads.append((data_dir, ref.instance_id))
        if ref.instance_id in self.failures:
            raise self.failures[ref.instance_id]
        units = [
            Probe(
                probe_id=f"{ref.instance_id}-d{day}",
                instance_id=ref.instance_id,
                question=f"Day {day}?",
                gold_answers=["gold"],
                answer_kind="free",
                category="day",
                trust_tags=[],
            )
            for day in (1, 2)
        ]

        def make_env() -> WalkEnv:
            self.made.append(ref.instance_id)
            return WalkEnv(ref.instance_id, self.close_errors.get(ref.instance_id))

        return EnvInstance(units=units, make_env=make_env, context_reset=self.reset)


@pytest.fixture
def walk() -> Iterator[WalkAdapter]:
    adapter = WalkAdapter()
    register(adapter)  # type: ignore[arg-type, unused-ignore]
    try:
        yield adapter
    finally:
        registry_module._adapters.pop(adapter.name, None)


def walk_or_answer(messages: list[Message]) -> Message:
    if any(message.content.startswith("walk ") for message in messages):
        return use(("act", {}))
    return submit()


def walk_units(repeats: int = 2) -> set[tuple[str, int]]:
    return {
        (f"{one}-d{day}", repeat) for one in WALKS for day in (1, 2) for repeat in range(repeats)
    }


def test_an_env_benchmark_runs_and_is_stored(bench: Bench, walk: WalkAdapter) -> None:
    made: list[Path] = []
    contexts: list[RunContext] = []

    class Noting(FolderMemory):
        def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
            contexts.append(ctx)
            super().open(ctx, instance_id, scope)

    def factory(arm: Arm, work_dir: Path) -> MemorySystem:
        made.append(work_dir)
        return Noting("raw", work_dir)

    client = FakeModel(walk_or_answer)

    summary = bench.run(make_config([WALK]), client=client, memory_factory=factory)

    # 2 instances x 2 days x 2 repeats; there is no source material.
    assert counts(summary) == (2, 8, 8, 0, 0)
    assert summary.failed_jobs == {}
    assert summary.ok is True
    assert sorted(walk.loads) == [(bench.data_root / WALK, one) for one in sorted(WALKS * 2)]
    assert sorted(walk.made) == sorted(WALKS * 2)
    assert len(made) == 4
    assert all(path.is_relative_to(summary.run_dir / "work") for path in made)
    assert contexts == [RunContext(run_id=summary.run_id, arm="folder-raw")] * 4
    assert not (summary.run_dir / "work").exists()
    assert errors_by_unit(summary.run_dir) == {unit: None for unit in walk_units()}
    for row in rows(summary.run_dir):
        assert (row["benchmark"], row["arm"], row["tta_offset"]) == (WALK, "folder-raw", -1)
        assert row["instance_id"] == row["probe_id"].rsplit("-", 1)[0]
    assert {call.seed for call in client.calls} == {
        attempt_seed(7, f"{one}/{step}", repeat)
        for one in WALKS
        for step in range(3)
        for repeat in range(2)
    }
    assert len(rows(summary.run_dir, "SELECT * FROM internalizations")) == 4
    scores = rows(summary.run_dir, "SELECT * FROM env_native_scores")
    assert sorted(row["value"] for row in scores) == [1.0] * 4 + [2.0] * 4


def test_the_limits_of_the_run_reach_an_env_job(bench: Bench, walk: WalkAdapter) -> None:
    def never_act(messages: list[Message]) -> Message:
        return use(("list_dir", {}))

    config = make_config([WALK], repeats=3, limits=Limits(max_steps_answer=2))

    summary = bench.run(config, never_act)

    assert counts(summary) == (2, 12, 12, 0, 0)
    for row in rows(summary.run_dir):
        assert (row["turns"], row["budget_exhausted"]) == (2, True)


def test_qa_and_env_benchmarks_run_together(bench: Bench, walk: WalkAdapter) -> None:
    summary = bench.run(make_config([ALPHA, WALK]), walk_or_answer)

    # Alpha: 3 probes x 2 repeats and 4 + 3 source tokens. The walks: 8 units.
    assert counts(summary) == (4, 14, 14, 0, 7)
    assert summary.failed_jobs == {}


def test_the_todo_ledger_arm_runs_an_env_benchmark(bench: Bench, walk: WalkAdapter) -> None:
    from memh.config import LedgerArm

    config = make_config([WALK], repeats=1, arms=[LedgerArm(type="todo-ledger")])
    client = FakeModel(walk_or_answer)

    summary = bench.run(config, client=client)

    assert counts(summary) == (2, 4, 4, 0, 0)
    assert all(
        any(message.content.startswith("Your todo ledger:") for message in call.messages)
        for call in client.calls
    )


def test_env_jobs_that_cannot_start_are_reported(bench: Bench, walk: WalkAdapter) -> None:
    walk.failures["walk-2"] = DataBroken("no such world")

    summary = bench.run(make_config([WALK]))

    assert summary.failed_jobs == {"walk-2/folder-raw": "DataBroken: no such world"}
    assert (summary.units, summary.done, summary.errors) == (4, 4, 0)

    walk.failures.clear()
    walk.reset = "weekly"
    second = bench.run(make_config([WALK]), walk_or_answer)

    assert set(second.failed_jobs) == {"walk-1/folder-raw", "walk-2/folder-raw"}
    assert all(error.startswith("ValueError: ") for error in second.failed_jobs.values())
    assert second.ok is False


def test_errored_env_episodes_are_counted_and_run_again(bench: Bench, walk: WalkAdapter) -> None:
    def down(messages: list[Message]) -> Message:
        if messages[-1].content == "walk walk-1: day 2":
            raise ModelError("the model is down")
        return walk_or_answer(messages)

    first = bench.run(make_config([WALK]), down)

    # Both repeats of walk-1 lose both days, the finished day 1 included.
    assert counts(first) == (2, 8, 4, 4, 0)
    assert first.failed_jobs == {}
    walk.made.clear()

    second = bench.run(make_config([WALK]), walk_or_answer, resume=True)

    assert second.run_id == first.run_id
    assert counts(second) == (2, 8, 8, 0, 0)
    assert walk.made == ["walk-1"] * 2

    client = FakeModel(walk_or_answer)
    third = bench.run(make_config([WALK]), resume=True, client=client, memory_factory=no_memory)
    assert counts(third) == (2, 8, 8, 0, 0)
    assert client.calls == []


def test_a_dry_run_plans_env_units_and_resume_runs_them(bench: Bench, walk: WalkAdapter) -> None:
    client = FakeModel(walk_or_answer)

    planned = bench.run(make_config([WALK]), client=client, dry_run=True, memory_factory=no_memory)

    assert counts(planned) == (2, 8, 0, 0, 0)
    assert planned.ok is True
    assert client.calls == []
    assert walk.made == []
    assert errors_by_unit(planned.run_dir) == {unit: "planned" for unit in walk_units()}
    assert len(rows(planned.run_dir, "SELECT * FROM instances")) == 2
    assert len(rows(planned.run_dir, "SELECT * FROM probes")) == 4

    summary = bench.run(make_config([WALK]), walk_or_answer, resume=True)

    assert summary.run_id == planned.run_id
    assert counts(summary) == (2, 8, 8, 0, 0)
    assert errors_by_unit(summary.run_dir) == {unit: None for unit in walk_units()}


def test_an_env_run_leaves_no_snapshot_folder(bench: Bench, walk: WalkAdapter) -> None:
    summary = bench.run(make_config([WALK]), walk_or_answer)

    assert counts(summary) == (2, 8, 8, 0, 0)
    assert not (summary.run_dir / "snapshots").exists()


def test_a_failing_close_fails_the_env_job_and_keeps_what_was_stored(
    bench: Bench, walk: WalkAdapter
) -> None:
    walk.close_errors["walk-1"] = RuntimeError("close broke")

    first = bench.run(make_config([WALK]), walk_or_answer)

    # The job of walk-1 ends after its first repeat, whose two days are stored; walk-2 has four.
    assert first.failed_jobs == {"walk-1/folder-raw": "RuntimeError: close broke"}
    assert counts(first) == (2, 8, 6, 0, 0)
    assert first.ok is False
    walk.close_errors.clear()
    walk.made.clear()

    second = bench.run(make_config([WALK]), walk_or_answer, resume=True)

    assert walk.made == ["walk-1"]
    assert counts(second) == (2, 8, 8, 0, 0)
    assert second.ok is True


def test_judging_grades_the_env_units_that_have_an_answer(
    bench: Bench, walk: WalkAdapter, tmp_path: Path
) -> None:
    from memh.judge.grading import grade_run
    from memh.schema import Judgment
    from memh.scoring.table import graded

    class Approve:
        def grade(self, benchmark: str, probe: Probe, answer: Any, recorder: Any) -> Judgment:
            assert answer.answer == "walked"
            return Judgment(label="correct", rationale="r", method="rule")

    summary = bench.run(make_config([WALK]), walk_or_answer)

    with ResultStore(summary.run_dir) as store:
        traces = TraceWriter(tmp_path / "judge-traces")
        judged = grade_run(store, traces, Approve(), "judge-model")  # type: ignore[arg-type]
        found = graded(store, "folder-raw")

    # Day 1 of both walks in both repeats; day 2 has no answer and is left alone.
    assert (judged.judged, judged.failed) == (4, 0)
    assert sorted(found) == [(WALK, "walk-1-d1"), (WALK, "walk-2-d1")]
    assert [len(items) for items in found.values()] == [2, 2]


def test_a_run_of_the_todo_ledger_arm_is_curated_by_the_agent(bench: Bench) -> None:
    from memh.config import LedgerArm

    heading = "Your todo ledger:\n"

    def reply(messages: list[Message]) -> Message:
        last = messages[-1]
        arrived = re.match(r"New material arrived \(source_id: (src-\d+),", question_of(messages))
        if arrived is None:  # answering: repeat what was shown after the question
            return submit(last.content)
        if last.role == "tool":
            return say("ok")
        items = json.loads(last.content.removeprefix(heading))["items"]
        return use(("update_ledger", {"items": [*items, {"task_id": arrived[1]}]}))

    config = make_config(repeats=1, arms=[LedgerArm(type="todo-ledger")])

    summary = bench.run(config, reply)

    # (2 + 1 + 3) probes, once each.
    assert counts(summary) == (3, 6, 6, 0, 9)
    assert summary.failed_jobs == {}
    sources = {"alpha-2": ["src-0", "src-1"], "alpha-1": ["src-0"], "beta-1": ["src-0", "src-1"]}
    attempts = rows(summary.run_dir)
    assert len(attempts) == 6
    for row in attempts:
        assert (row["arm"], row["error"]) == ("todo-ledger", None)
        assert row["answer_text"].startswith(heading)
        items = json.loads(row["answer_text"].removeprefix(heading))["items"]
        instance = row["probe_id"].rsplit("-", 1)[0]
        assert [item["task_id"] for item in items] == sources[instance]


# The arm without memory


def test_make_memory_builds_a_new_empty_memory_each_time(tmp_path: Path) -> None:
    from memh.config import NoneArm
    from memh.memory.none import NoMemory

    arm = NoneArm(type="none")

    first = make_memory(arm, tmp_path / "work")
    second = make_memory(arm, tmp_path / "work")

    assert isinstance(first, NoMemory) and isinstance(second, NoMemory)
    assert first is not second
    assert first.name == "none"


@pytest.mark.parametrize("asked_after", [None, "src-0"])
def test_a_run_without_memory_answers_every_probe_and_delivers_nothing(
    bench: Bench, asked_after: str | None
) -> None:
    from memh.agent.prompts import build_system_prompt
    from memh.config import NoneArm

    contents = ["the heron waits by the weir", "a badger dug under the fence"]
    bench.add("t202r-none", {"none-1": Item(contents, probes=3, asked_after=asked_after)})
    config = make_config(["t202r-none"], repeats=2, arms=[NoneArm(type="none")])
    client = FakeModel(submit_at_once)

    summary = bench.run(config, client=client)

    # 3 probes x 2 repeats; ceil(27 / 4) + ceil(28 / 4) = 7 + 7 source tokens.
    assert counts(summary) == (1, 6, 6, 0, 14)
    assert summary.failed_jobs == {}
    assert len(client.calls) == 6
    built = build_system_prompt("")
    assert isinstance(built, str)
    system = Message(role="system", content=built)
    for call in client.calls:
        asked = question_of(call.messages)
        assert list(call.messages) == [system, Message(role="user", content=asked)]
        assert [spec.name for spec in call.tools] == [SUBMIT_ANSWER.name]
    assert sorted(question_of(call.messages) for call in client.calls) == sorted(
        question("none-1", number) for number in range(3) for _ in range(2)
    )
    attempts = rows(summary.run_dir)
    assert {(row["arm"], row["status"], row["error"]) for row in attempts} == {
        ("none", "answered", None)
    }
    assert {row["memory_injected_tokens"] for row in attempts} == {0}
    phases = rows(summary.run_dir, "SELECT phase FROM model_calls")
    assert {row["phase"] for row in phases} == {"answer"}
    (internal,) = rows(summary.run_dir, "SELECT * FROM internalizations")
    assert (internal["tokens_in"], internal["tokens_out"], internal["pending"]) == (0, 0, 0)
    assert rows(summary.run_dir, "SELECT * FROM usage_background") == []


# Time-to-answerable


class EvidenceAdapter(Adapter):
    """Probes 0 to 3 have one evidence source; probe 4 has two; probe 5 is unanswerable."""

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        loaded = super().load(data_dir, ref)
        probes = []
        for number, probe in enumerate(loaded.episode.probes):
            changes: dict[str, Any] = {"evidence_source_ids": ["src-0"]}
            if number == 4:
                changes = {"evidence_source_ids": ["src-0", "src-1"]}
            if number == 5:
                changes["answer_kind"] = "unanswerable"
            probes.append(probe.model_copy(update=changes))
        episode = loaded.episode.model_copy(update={"probes": probes})
        return loaded.model_copy(update={"episode": episode})


TTA_X, TTA_Y = "t206-x", "t206-y"


def add_evidence_benchmarks(bench: Bench) -> None:
    for name in (TTA_X, TTA_Y):
        items = {f"{name}-{n}": Item(["first", "second"], probes=6) for n in (2, 1)}
        adapter = EvidenceAdapter(name, items, bench.loads)
        register(adapter)
        bench.adapters[name] = adapter


def tta_config(n: int = 3, **changes: Any) -> RunConfig:
    from memh.config import TTAConfig

    changes.setdefault("repeats", 1)
    # A folder never has anything pending, so nothing waits. The offsets are short so that a
    # runner that waits all the same, with the real `sleep`, fails soon.
    tta = TTAConfig(n_per_benchmark=n, offsets_s=[0, 1, 2])
    return make_config([TTA_X, TTA_Y], tta=tta, **changes)


def chosen(seed: int, benchmark: str, n: int) -> set[str]:
    """The stated draw from the eligible probes: 2 instances x probes 0 to 3."""
    ids = sorted(f"{benchmark}-{i}-p{number}" for i in (1, 2) for number in range(4))
    return set(random.Random(f"{seed}:{benchmark}:tta").sample(ids, min(n, len(ids))))


def tta_rows(run_dir: Path) -> list[dict[str, Any]]:
    return rows(run_dir, "SELECT * FROM attempts WHERE tta_offset != -1")


def answer_or_save(messages: list[Message]) -> Message:
    if question_of(messages).startswith("New material arrived"):
        return say("saved")
    return submit()


@pytest.mark.parametrize(("seed", "n"), [(7, 3), (41, 2), (7, 50)])
def test_tta_probes_are_chosen_per_benchmark_and_the_same_for_every_arm(
    bench: Bench, seed: int, n: int
) -> None:
    from memh.config import NoneArm

    add_evidence_benchmarks(bench)
    arms: list[Arm] = [
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated+raw"),
        NoneArm(type="none"),
    ]

    summary = bench.run(tta_config(n, seed=seed, arms=arms), answer_or_save)

    expected = {
        (probe, arm, offset, offset > 0)
        for benchmark in (TTA_X, TTA_Y)
        for probe in chosen(seed, benchmark, n)
        for arm in ("folder-raw", "folder-curated+raw")
        for offset in (0, 1, 2)
    }
    found = tta_rows(summary.run_dir)
    assert {
        (row["probe_id"], row["arm"], row["tta_offset"], row["carried"]) for row in found
    } == expected
    assert len(found) == len(expected)
    assert {row["error"] for row in found} == {None}
    # The units stay the exam units: 4 instances x 6 probes x 3 arms.
    assert (summary.units, summary.done, summary.errors) == (72, 72, 0)
    assert summary.ok is True
    assert not list((summary.run_dir / "snapshots").rglob("tta-*"))


@pytest.mark.parametrize(
    "filters", [{"only": [TTA_Y]}, {"arms": ["folder-raw"]}], ids=["only", "arm"]
)
def test_filters_do_not_change_the_chosen_tta_probes(
    bench: Bench, filters: dict[str, list[str]]
) -> None:
    add_evidence_benchmarks(bench)
    arms: list[Arm] = [
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated+raw"),
    ]

    summary = bench.run(tta_config(arms=arms), answer_or_save, **filters)

    planned = [TTA_Y] if "only" in filters else [TTA_X, TTA_Y]
    expected = {probe for benchmark in planned for probe in chosen(7, benchmark, 3)}
    assert {row["probe_id"] for row in tta_rows(summary.run_dir)} == expected


def test_the_episodes_are_loaded_once_more_before_the_first_job(bench: Bench) -> None:
    add_evidence_benchmarks(bench)
    arms: list[Arm] = [
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated+raw"),
    ]
    loaded_at_first_call: list[list[str]] = []

    def reply(messages: list[Message]) -> Message:
        if not loaded_at_first_call:
            loaded_at_first_call.append(bench.loaded())
        return answer_or_save(messages)

    bench.run(tta_config(arms=arms, concurrency=1), reply)

    instances = [f"{name}-{n}" for name in (TTA_X, TTA_Y) for n in (1, 2)]
    # Once each to choose the probes, then the first job loads its own.
    assert len(loaded_at_first_call[0]) == 5
    assert sorted(loaded_at_first_call[0][:4]) == instances
    # And once for each of the two arms' jobs.
    assert sorted(bench.loaded()) == sorted(instances * 3)


def test_choosing_the_tta_probes_keeps_no_sources_in_memory(bench: Bench) -> None:
    add_evidence_benchmarks(bench)
    sources: list[tuple[str, weakref.ref[Source]]] = []
    for adapter in bench.adapters.values():

        def load(data_dir: Path, ref: InstanceRef, inner: Any = adapter.load) -> LoadedEpisode:
            loaded: LoadedEpisode = inner(data_dir, ref)
            sources.append((ref.instance_id, weakref.ref(loaded.episode.sources[0])))
            return loaded

        adapter.load = load  # type: ignore[method-assign]
    alive: list[int] = []

    def reply(messages: list[Message]) -> Message:
        if not alive:
            gc.collect()
            # The first five loads are the four that choose the probes and the first job's own.
            alive.append(sum(ref() is not None for _, ref in sources[:4]))
        return answer_or_save(messages)

    bench.run(tta_config(concurrency=1), reply)

    # At most one, which a loop variable may still hold.
    assert len(sources) == 8
    assert alive[0] <= 1


def test_an_episode_that_does_not_load_still_fails_only_its_jobs_with_tta(bench: Bench) -> None:
    add_evidence_benchmarks(bench)
    bench.adapters[TTA_X].failures[f"{TTA_X}-1"] = RuntimeError("broken file")

    summary = bench.run(tta_config(n=50), answer_or_save)

    assert set(summary.failed_jobs) == {f"{TTA_X}-1/folder-raw"}
    assert "broken file" in summary.failed_jobs[f"{TTA_X}-1/folder-raw"]
    assert summary.done == 18
    # The other three instances: probes 0 to 3 are eligible, at 3 offsets.
    found = tta_rows(summary.run_dir)
    assert len(found) == 36
    assert {row["error"] for row in found} == {None}


def test_a_tta_error_makes_the_run_not_ok_and_resume_runs_it_again(bench: Bench) -> None:
    add_evidence_benchmarks(bench)
    config = tta_config(n=50, concurrency=1)
    target = question(f"{TTA_X}-1", 0)
    asked: list[str] = []

    def reply(messages: list[Message]) -> Message:
        if question_of(messages) == target:
            asked.append(target)
            if len(asked) == 2:  # the exam attempt comes first, then offset 0
                raise ModelError("down")
        return submit()

    first = bench.run(config, reply)

    assert (first.units, first.done, first.failed_jobs) == (24, 24, {})
    assert first.ok is False
    failed = [row for row in tta_rows(first.run_dir) if row["error"] is not None]
    assert [(row["probe_id"], row["tta_offset"]) for row in failed] == [(f"{TTA_X}-1-p0", 0)]

    client = FakeModel(submit_at_once)
    second = bench.run(config, resume=True, client=client)

    assert second.ok is True
    assert [question_of(call.messages) for call in client.calls] == [target]
    found = tta_rows(second.run_dir)
    # 2 benchmarks x 8 eligible probes x 3 offsets.
    assert len(found) == 48
    assert {row["error"] for row in found} == {None}

    def no_more(arm: Arm, work_dir: Path) -> MemorySystem:
        raise AssertionError("nothing is left to run")

    third = bench.run(config, resume=True, memory_factory=no_more)
    assert (third.done, third.errors, third.failed_jobs) == (24, 0, {})


def test_env_benchmarks_have_no_tta_and_run_as_before(bench: Bench, walk: WalkAdapter) -> None:
    add_evidence_benchmarks(bench)
    config = tta_config(n=50)
    config = config.model_copy(update={"benchmarks": {WALK: {}} | config.benchmarks})

    summary = bench.run(config, walk_or_answer)

    assert summary.failed_jobs == {}
    assert summary.ok is True
    # 4 instances x 6 probes, and 2 walks x 2 days.
    assert (summary.units, summary.done) == (28, 28)
    # Loaded to describe the instances and by its two jobs, not again to choose probes.
    assert sorted(one for _, one in walk.loads) == sorted(WALKS * 2)
    found = tta_rows(summary.run_dir)
    assert {row["benchmark"] for row in found} == {TTA_X, TTA_Y}
    assert {row["probe_id"] for row in found} == chosen(7, TTA_X, 50) | chosen(7, TTA_Y, 50)
    # 2 benchmarks x 8 eligible probes x 3 offsets.
    assert len(found) == 48
    walked = rows(summary.run_dir, f"SELECT * FROM attempts WHERE benchmark = '{WALK}'")
    assert sorted((row["probe_id"], row["tta_offset"], row["error"]) for row in walked) == sorted(
        (probe, -1, None) for probe, _ in walk_units(repeats=1)
    )


def test_a_dry_run_plans_exam_units_only_and_resume_adds_the_tta_attempts(bench: Bench) -> None:
    add_evidence_benchmarks(bench)
    config = tta_config()

    planned = bench.run(config, dry_run=True, client=None, memory_factory=no_memory)

    assert (planned.units, planned.errors) == (24, 0)
    assert tta_rows(planned.run_dir) == []

    summary = bench.run(config, resume=True)

    assert (summary.units, summary.done, summary.errors) == (24, 24, 0)
    expected = chosen(7, TTA_X, 3) | chosen(7, TTA_Y, 3)
    assert {row["probe_id"] for row in tta_rows(summary.run_dir)} == expected


def test_the_arm_without_memory_runs_beside_the_raw_folder(bench: Bench) -> None:
    from memh.config import NoneArm

    arms: list[Arm] = [FolderArm(type="folder", variant="raw"), NoneArm(type="none")]

    summary = bench.run(make_config(repeats=1, arms=arms))

    # 3 instances x 2 arms; 6 probes x 2 arms; the source tokens of the 9 count once per job.
    assert counts(summary) == (6, 12, 12, 0, 18)
    assert summary.failed_jobs == {}
    found = rows(summary.run_dir)
    assert sorted(row["arm"] for row in found) == ["folder-raw"] * 6 + ["none"] * 6


# An external arm (T205)


def test_make_memory_builds_an_external_memory_that_is_not_connected_yet(tmp_path: Path) -> None:
    from memh.config import ExternalArm
    from memh.memory.external import ExternalMemory

    arm = ExternalArm(
        type="external",
        name="brain",
        mcp="stdio:memh-no-such-server",
        control="http://memory.invalid",
    )

    first = make_memory(arm, tmp_path / "work")
    second = make_memory(arm, tmp_path / "work")

    assert isinstance(first, ExternalMemory) and isinstance(second, ExternalMemory)
    assert isinstance(first, MemorySystem) and not isinstance(first, HarnessWritten)
    assert first is not second
    assert (first.name, first.version) == ("brain", "unknown")


def test_a_custom_benchmark_runs_on_an_external_arm_backed_by_the_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import memh.benchmarks.custom  # noqa: F401  (registers the adapter)
    import memh.gen.base as gen_base
    from memh.config import ExternalArm
    from memh.gen.freeze import freeze, frozen_path
    from memh.memory.stub import StubEngine, StubServer
    from memh.memory.stub.mcp import StubMcpServer

    class Suite:
        name = "t205_suite"
        version = 1

        def generate(self, ctx: Any) -> Any:
            raise AssertionError("the run must not generate anything")

    for name, value in list(vars(gen_base).items()):
        if not name.startswith("__") and isinstance(value, dict | list | set):
            monkeypatch.setattr(gen_base, name, value.copy())
    gen_base.register_suite(Suite())

    facts = {"one": "the heron waits by the weir", "two": "a badger dug under the fence"}
    episodes = []
    for key, fact in facts.items():
        instance = f"custom-t205_suite-s7-{key}"
        source = Source(
            source_id="src-0001",
            instance_id=instance,
            platform="chat",
            participants=["ann"],
            content=fact,
        )
        probe = Probe(
            probe_id=f"{instance}-p0",
            instance_id=instance,
            question=f"What happened in {key}: heron or badger?",
            gold_answers=[fact],
            answer_kind="short",
            category="single",
            trust_tags=[],
            evidence_source_ids=["src-0001"],
        )
        episodes.append(
            LoadedEpisode(
                episode=QAEpisode(instance=instance, sources=[source], probes=[probe]),
                source_map={"src-0001": f"data-{key}"},
            )
        )
    path = frozen_path(tmp_path / "data", "t205_suite", 7)
    path.parent.mkdir(parents=True)
    freeze(
        path,
        episodes,
        suite="t205_suite",
        version=1,
        seed=7,
        model="gen-model",
        fallbacks=lambda: 0,
    )

    def agent(messages: list[Message]) -> Message:
        # The stub pushes what it recalls as system messages, which may come last.
        last = [message for message in messages if message.role != "system"][-1]
        asked = [message.content for message in messages if message.role == "user"][-1]
        if asked.startswith("New material arrived"):
            if last.role == "tool":
                return say("kept")
            args = {"text": asked.split("\n\n", 1)[1], "source_ids": ["src-0001"]}
            return use(("remember", args))
        if last.role == "tool":
            return submit(last.content)
        return use(("recall", {"query": "heron badger"}))

    engine = StubEngine(delay_s=0.05)  # the harness has to wait before it takes the snapshot
    control = StubServer(engine)
    server = StubMcpServer(engine)
    control.start()
    server.start()
    try:
        arm = ExternalArm(type="external", name="brain", mcp=server.url, control=control.url)
        config = RunConfig(
            run_name="external",
            models=make_config().models,
            arms=[arm],
            benchmarks={"custom": {"suites": ["t205_suite"]}},
            repeats=2,
            concurrency=2,
            seed=7,
            keep_snapshots=True,
        )

        summary = run(
            config,
            data_root=tmp_path / "data",
            runs_root=tmp_path / "runs",
            client=FakeModel(agent),
            now=lambda: NOW,
        )
    finally:
        server.close()
        control.close()
        engine.shutdown()

    assert summary.failed_jobs == {}
    assert (summary.jobs, summary.units, summary.done, summary.errors) == (2, 4, 4, 0)
    attempts = rows(summary.run_dir)
    assert len(attempts) == 4
    for row in attempts:
        key = row["probe_id"].removesuffix("-p0").rsplit("-", 1)[1]
        assert (row["arm"], row["error"]) == ("brain", None)
        # Only this instance's fact: the two sessions were apart.
        assert row["answer_text"] == f"- {facts[key]}"
        assert json.loads(row["retrieved_source_ids"]) == ["src-0001"]
    pending = rows(summary.run_dir, "SELECT pending FROM internalizations")
    assert [row["pending"] for row in pending] == [0, 0]
    assert rows(summary.run_dir, "SELECT * FROM usage_background") != []


# Protocols

NATIVE = "t403r-native"
SECTION = "Always answer in at most five words."


class TwoProtocols(Adapter):
    """A benchmark whose instances are native if their name says so."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [
            InstanceRef(
                benchmark=self.name,
                instance_id=one,
                protocol="native" if one.startswith("native") else "trust",
            )
            for one in self.items
        ]


def never_scores(*args: Any) -> Any:
    raise AssertionError("a run scores nothing")


def add_two_protocols(bench: Bench) -> None:
    # Imported here, so that the other tests of this file do not depend on the module.
    from memh.benchmarks.native import NativeProtocol, get_native, register_native

    try:
        get_native(NATIVE)
    except UnknownBenchmarkError:  # a protocol can be registered once only
        register_native(NativeProtocol(NATIVE, SECTION, never_scores))
    items = {
        "trust-1": Item(["trust material"], probes=1),
        "native-1": Item(["native material"], probes=1),
    }
    adapter = TwoProtocols(NATIVE, items, bench.loads)
    register(adapter)
    bench.adapters[NATIVE] = adapter


@pytest.mark.parametrize("dry_run", [False, True])
def test_each_instance_is_stored_with_its_protocol(bench: Bench, dry_run: bool) -> None:
    add_two_protocols(bench)

    summary = bench.run(make_config([NATIVE], repeats=1), dry_run=dry_run)

    assert summary.failed_jobs == {}
    found = rows(summary.run_dir, "SELECT * FROM instances")
    assert {row["instance_id"]: row["protocol"] for row in found} == {
        "trust-1": "trust",
        "native-1": "native",
    }


def test_only_the_native_answer_phase_gets_the_task_section(bench: Bench) -> None:
    add_two_protocols(bench)
    config = make_config(
        [NATIVE], repeats=1, arms=[FolderArm(type="folder", variant="curated+raw")]
    )

    def reply(messages: list[Message]) -> Message:
        if question_of(messages).startswith("New material arrived"):
            return Message(role="assistant", content="saved")
        return submit()

    client = FakeModel(reply)

    summary = bench.run(config, client=client)

    assert (summary.done, summary.errors, summary.failed_jobs) == (2, 0, {})
    systems: dict[str, str] = {}
    for call in client.calls:
        system, user = call.messages[0].content, question_of(call.messages)
        if user.startswith("New material arrived"):
            instance = "trust-1" if "trust material" in user else "native-1"
            systems[f"internalize {instance}"] = system
            assert SECTION not in user
        else:
            instance = "trust-1" if "trust-1" in user else "native-1"
            systems[f"answer {instance}"] = system
    assert len(client.calls) == 4
    assert systems["internalize native-1"] == systems["internalize trust-1"]
    assert SECTION not in systems["internalize native-1"]
    assert SECTION not in systems["answer trust-1"]
    assert SECTION in systems["answer native-1"]


class TwoProtocolsWithEvidence(TwoProtocols, EvidenceAdapter):
    """Both protocols, with the probes of `EvidenceAdapter`: 0 to 3 are eligible for TTA."""


@pytest.mark.parametrize("native_first", [False, True], ids=["trust-first", "native-first"])
@pytest.mark.parametrize(("seed", "n"), [(7, 2), (41, 3), (7, 50)])
def test_native_instances_get_no_tta_and_are_not_chosen_for_it(
    bench: Bench, seed: int, n: int, native_first: bool
) -> None:
    add_two_protocols(bench)  # registers the protocol; its adapter is replaced below
    registry_module._adapters.pop(NATIVE)
    names = ["trust-1", "trust-2", "native-1", "native-2"]
    if native_first:
        names.reverse()
    items = {name: Item(["first", "second"], probes=6) for name in names}
    adapter = TwoProtocolsWithEvidence(NATIVE, items, bench.loads)
    register(adapter)
    bench.adapters[NATIVE] = adapter
    arms: list[Arm] = [
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated+raw"),
    ]
    config = tta_config(n, seed=seed, arms=arms)
    config = config.model_copy(update={"benchmarks": {NATIVE: {}}})

    summary = bench.run(config, answer_or_save)

    assert summary.failed_jobs == {}
    assert summary.ok is True
    # 4 instances x 6 probes x 2 arms: the exam is that of every instance.
    assert (summary.units, summary.done, summary.errors) == (48, 48, 0)
    # The draw is from the trust probes alone, so it is as large as without native instances.
    eligible = sorted(f"trust-{i}-p{number}" for i in (1, 2) for number in range(4))
    picked = random.Random(f"{seed}:{NATIVE}:tta").sample(eligible, min(n, 8))
    expected = {
        (probe, arm, offset)
        for probe in picked
        for arm in ("folder-raw", "folder-curated+raw")
        for offset in (0, 1, 2)
    }
    found = tta_rows(summary.run_dir)
    assert {(row["probe_id"], row["arm"], row["tta_offset"]) for row in found} == expected
    assert len(found) == len(expected)
    assert {row["error"] for row in found} == {None}
    # No copies of a native memory are made for later questions either.
    copied = rows(summary.run_dir, "SELECT instance_id FROM tta_snapshots")
    assert {row["instance_id"] for row in copied} <= {"trust-1", "trust-2"}
    assert copied


# Semantic search


class LengthEmbedder:
    """Gives every text a vector made from its length, and records the texts."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.texts.extend(texts)
        return np.array([[len(text), 1] for text in texts], dtype=np.float32)

    def query(self, text: str) -> NDArray[np.float32]:
        return np.array([len(text), 1], dtype=np.float32)


@dataclass
class Loader:
    """Stands in for `load_embedder` and notes each call."""

    bench: Bench
    embedder: LengthEmbedder = field(default_factory=LengthEmbedder)
    calls: list[tuple[Path, list[str]]] = field(default_factory=list)

    def __call__(self, data_root: Path) -> LengthEmbedder:
        self.calls.append((data_root, self.bench.run_dirs()))
        return self.embedder


def never_load(data_root: Path) -> Any:
    raise AssertionError("no embedder is needed")


PLAIN = FolderArm(type="folder", variant="raw")
SEMANTIC = FolderArm(type="folder", variant="raw", semantic_search=True)
SEMANTIC_BOTH = FolderArm(type="folder", variant="curated+raw", semantic_search=True)


def has_search(tools: Sequence[Any]) -> bool:
    return "semantic_search" in [tool.name for tool in tools]


@pytest.mark.parametrize("variant", ["raw", "curated", "curated+raw"])
def test_make_memory_gives_a_semantic_arm_the_tool(tmp_path: Path, variant: Any) -> None:
    arm = FolderArm(type="folder", variant=variant, semantic_search=True)

    memory = make_memory(arm, tmp_path / "work", embedder=LengthEmbedder())

    assert memory.name == f"folder-{variant}+semantic"
    assert has_search(memory.tools())


def test_make_memory_gives_a_plain_arm_no_tool_even_with_an_embedder(tmp_path: Path) -> None:
    memory = make_memory(PLAIN, tmp_path / "work", embedder=LengthEmbedder())

    assert memory.name == "folder-raw"
    assert not has_search(memory.tools())


def test_the_embedder_is_keyword_only_and_the_default_loader_is_the_real_one() -> None:
    from memh.embedding import load_embedder

    parameter = inspect.signature(make_memory).parameters.get("embedder")
    assert parameter is not None
    assert (parameter.kind, parameter.default) == (inspect.Parameter.KEYWORD_ONLY, None)
    loader = inspect.signature(run).parameters.get("load_embedder")
    assert loader is not None
    assert loader.default is load_embedder


def test_the_embedder_is_loaded_once_and_shared_by_the_arms(bench: Bench) -> None:
    loader = Loader(bench)
    client = FakeModel(submit_at_once)
    config = make_config(arms=[PLAIN, SEMANTIC, SEMANTIC_BOTH])

    summary = bench.run(config, client=client, load_embedder=loader)

    # 3 instances on 3 arms; 6 probes x 2 repeats x 3 arms.
    assert counts(summary)[:4] == (9, 36, 36, 0)
    assert summary.failed_jobs == {}
    # Once, and before there was a run directory.
    assert loader.calls == [(bench.data_root, [])]
    assert any("abcde" in text for text in loader.embedder.texts)
    assert any("wxyz" in text for text in loader.embedder.texts)
    offered = [has_search(call.tools) for call in client.calls]
    # The plain arm makes 12 calls, its answers; the others also curate or answer with the tool.
    assert offered.count(False) == 12
    assert offered.count(True) >= 24
    for call in client.calls:
        assert has_search(call.tools) == ("semantic_search" in call.messages[0].content)


def test_the_agent_can_search_the_sources(bench: Bench) -> None:
    def search_then_submit(messages: list[Message]) -> Message:
        if messages[-1].role == "tool":
            return submit()
        return use(("semantic_search", {"query": "abcde", "k": 50}))

    client = FakeModel(search_then_submit)
    config = make_config([ALPHA], repeats=1, arms=[SEMANTIC])

    summary = bench.run(config, client=client, load_embedder=Loader(bench))

    assert (summary.done, summary.errors, summary.failed_jobs) == (3, 0, {})
    results = [c.messages[-1].content for c in client.calls if c.messages[-1].role == "tool"]
    assert len(results) == 3
    for result in results:
        assert "sources/undated__chat__src-0.md:1-" in result
        assert "(score " in result


@pytest.mark.parametrize(
    ("changes", "kwargs"),
    [
        ({"arms": [PLAIN]}, {}),
        ({"arms": [PLAIN, SEMANTIC]}, {"arms": ["folder-raw"]}),
        (
            {
                "arms": [
                    PLAIN,
                    FolderArm(
                        type="folder", variant="raw", semantic_search=True, benchmarks=[BETA]
                    ),
                ]
            },
            {"only": [ALPHA]},
        ),
        ({"arms": [PLAIN, SEMANTIC]}, {"dry_run": True}),
    ],
    ids=["no such arm", "arm filtered out", "benchmark filtered out", "dry run"],
)
def test_the_embedder_is_not_loaded_without_need(
    bench: Bench, changes: dict[str, Any], kwargs: dict[str, Any]
) -> None:
    summary = bench.run(make_config(**changes), load_embedder=never_load, **kwargs)

    assert summary.ok is True


def test_an_embedding_error_stops_the_run_before_it_starts(bench: Bench) -> None:
    from memh.embedding import EmbeddingError

    text = "the model is not there; run memh fetch-data --config <your config>"

    def fail(data_root: Path) -> Any:
        raise EmbeddingError(text)

    client = FakeModel(submit_at_once)

    with pytest.raises(PlanError) as raised:
        bench.run(make_config(arms=[PLAIN, SEMANTIC]), client=client, load_embedder=fail)

    assert str(raised.value) == text
    assert bench.run_dirs() == []
    assert client.calls == []


def test_without_the_model_files_the_default_loader_refuses_the_run(bench: Bench) -> None:
    with pytest.raises(PlanError, match="memh fetch-data --config"):
        bench.run(make_config(arms=[SEMANTIC]))

    assert bench.run_dirs() == []


def test_an_own_memory_factory_is_called_as_before_and_nothing_is_loaded(bench: Bench) -> None:
    made: list[Arm] = []

    def factory(arm: Arm, work_dir: Path) -> MemorySystem:
        made.append(arm)
        return FolderMemory("raw", work_dir)

    summary = bench.run(
        make_config(arms=[SEMANTIC]), memory_factory=factory, load_embedder=never_load
    )

    assert summary.ok is True
    assert made == [SEMANTIC] * 3


@pytest.mark.parametrize(
    ("kwargs", "recorded"),
    [
        ({}, True),
        ({"dry_run": True}, True),
        ({"arms": ["folder-raw"]}, False),
        ({"arms": ["folder-raw+semantic"]}, True),
    ],
)
def test_the_model_hashes_are_recorded_only_when_the_model_is_used(
    bench: Bench, kwargs: dict[str, Any], recorded: bool
) -> None:
    keys = [f"{ALPHA}/a.json", "embedding/config.json", "embedding/model_optimized.onnx", "x/y"]
    manifest = {key: {"sha256": f"hash-{number}"} for number, key in enumerate(keys)}
    (bench.data_root / "manifest.json").write_text(json.dumps(manifest))

    summary = bench.run(
        make_config([ALPHA], arms=[PLAIN, SEMANTIC]), load_embedder=Loader(bench), **kwargs
    )

    expected = {f"{ALPHA}/a.json": "hash-0"}
    if recorded:
        expected |= {
            "embedding/config.json": "hash-1",
            "embedding/model_optimized.onnx": "hash-2",
        }
    (row,) = rows(summary.run_dir, "SELECT * FROM runs")
    assert json.loads(row["dataset_hashes"]) == expected


# Notes of the adapters


def noting(bench: Bench, name: str, notes: Callable[[dict[str, Any]], list[str]]) -> None:
    bench.adapters[name].notes = notes  # type: ignore[attr-defined]


def tagged_config(**changes: Any) -> RunConfig:
    options = {ALPHA: {"tag": "a-tag"}, BETA: {"tag": "b-tag"}}
    return make_config(**changes).model_copy(update={"benchmarks": options})


def stored_notes(run_dir: Path) -> dict[str, list[str]]:
    (row,) = rows(run_dir, "SELECT * FROM runs")
    assert "notes" in row, "the table runs has no column notes"
    return json.loads(row["notes"])


@pytest.mark.parametrize("dry_run", [False, True])
def test_the_run_stores_what_the_adapters_note_about_their_options(
    bench: Bench, dry_run: bool
) -> None:
    noting(bench, ALPHA, lambda opts: [f"key of {opts['tag']}", "second"])
    noting(bench, BETA, lambda opts: [f"skipped {opts['tag']}"])

    summary = bench.run(tagged_config(), dry_run=dry_run)

    assert stored_notes(summary.run_dir) == {
        ALPHA: ["key of a-tag", "second"],
        BETA: ["skipped b-tag"],
    }


@pytest.mark.parametrize("beta_notes", [None, []])
def test_an_adapter_without_notes_has_no_entry(bench: Bench, beta_notes: list[str] | None) -> None:
    noting(bench, ALPHA, lambda opts: ["a note"])
    if beta_notes is not None:
        noting(bench, BETA, lambda opts: [])

    summary = bench.run()

    assert stored_notes(summary.run_dir) == {ALPHA: ["a note"]}


def test_a_benchmark_without_a_planned_job_has_no_notes(bench: Bench) -> None:
    noting(bench, ALPHA, lambda opts: ["alpha note"])
    noting(bench, BETA, lambda opts: ["beta note"])
    arms = [FolderArm(type="folder", variant="raw", benchmarks=[BETA])]

    by_arm = bench.run(make_config(arms=arms, run_name="by-arm"))
    by_only = bench.run(only=[ALPHA])

    assert stored_notes(by_arm.run_dir) == {BETA: ["beta note"]}
    assert stored_notes(by_only.run_dir) == {ALPHA: ["alpha note"]}


def test_a_resume_with_another_benchmark_adds_its_notes_and_hashes(bench: Bench) -> None:
    manifest = bench.data_root / "manifest.json"
    keys = {f"{ALPHA}/a.json": {"sha256": "h1"}, f"{BETA}/b.json": {"sha256": "h2"}}
    manifest.write_text(json.dumps(keys))
    noting(bench, ALPHA, lambda opts: ["first"])
    noting(bench, BETA, lambda opts: ["beta note"])
    first = bench.run(only=[ALPHA])
    noting(bench, ALPHA, lambda opts: ["changed"])
    keys[f"{ALPHA}/a.json"] = {"sha256": "h9"}
    manifest.write_text(json.dumps(keys))

    second = bench.run(resume=True, only=[BETA])
    third = bench.run(resume=True)

    assert first.run_id == second.run_id == third.run_id
    assert stored_notes(first.run_dir) == {ALPHA: ["first"], BETA: ["beta note"]}
    (row,) = rows(first.run_dir, "SELECT * FROM runs")
    assert json.loads(row["dataset_hashes"]) == {f"{ALPHA}/a.json": "h1", f"{BETA}/b.json": "h2"}


# Trimmed runs

TRIM_INSTANCES = ["t901-c", "t901-a", "t901-b"]
TRIMMED = "t901-trim"


class NumberedEvidence(Adapter):
    """Probe k has evidence source k."""

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        loaded = super().load(data_dir, ref)
        probes = [
            probe.model_copy(update={"evidence_source_ids": [f"src-{number}"]})
            for number, probe in enumerate(loaded.episode.probes)
        ]
        episode = loaded.episode.model_copy(update={"probes": probes})
        return loaded.model_copy(update={"episode": episode})


def add_trim_benchmark(bench: Bench) -> None:
    # Six sources of 8 characters (2 tokens) and five probes in each of three instances.
    items = {
        instance: Item([f"{instance[-1]}{k}:text." for k in range(6)], probes=5)
        for instance in TRIM_INSTANCES
    }
    adapter = NumberedEvidence(TRIMMED, items, bench.loads)
    register(adapter)
    bench.adapters[TRIMMED] = adapter


def trim_config(**changes: Any) -> RunConfig:
    changes.setdefault("trim", {"instances": 2, "probes": 2, "sources": 3})
    return make_config([TRIMMED], **changes)


def kept_by_trim(seed: int) -> dict[str, tuple[list[int], list[int]]]:
    """Instance -> (probe numbers, source positions), by the stated draws."""
    keep = set(random.Random(f"{seed}:trust").sample(sorted(TRIM_INSTANCES), 2))
    found = {}
    for instance in TRIM_INSTANCES:
        if instance in keep:
            probes = sorted(random.Random(f"{seed}:{instance}").sample(range(5), 2))
            # The two evidence sources, and one more: the latest, which is no evidence.
            found[instance] = (probes, [*probes, 5])
    return found


def stored_units(run_dir: Path) -> set[tuple[str, int]]:
    return {(row["probe_id"], row["repeat"]) for row in rows(run_dir)}


@pytest.mark.parametrize("seed", [7, 19])
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_trimmed_run_plans_counts_and_stores_the_trimmed_episodes(
    bench: Bench, seed: int, dry_run: bool
) -> None:
    add_trim_benchmark(bench)
    expected = kept_by_trim(seed)

    summary = bench.run(trim_config(seed=seed), dry_run=dry_run)

    # 2 instances x 2 probes x 2 repeats = 8 units; 2 x 3 sources x 2 tokens = 12 tokens.
    done = 0 if dry_run else 8
    assert counts(summary) == (2, 8, done, 0, 12)
    assert stored_units(summary.run_dir) == {
        (f"{instance}-p{number}", repeat)
        for instance, (probes, _) in expected.items()
        for number in probes
        for repeat in range(2)
    }
    mapped = rows(summary.run_dir, "SELECT instance_id, source_id, dataset_id FROM source_map")
    assert sorted((row["instance_id"], row["source_id"]) for row in mapped) == sorted(
        (instance, f"src-{k}") for instance, (_, sources) in expected.items() for k in sources
    )
    assert all(row["dataset_id"] == f"data-{row['source_id']}" for row in mapped)


def test_a_trimmed_run_delivers_only_the_kept_sources(bench: Bench) -> None:
    add_trim_benchmark(bench)
    arrived: list[str] = []

    def reply(messages: list[Message]) -> Message:
        if question_of(messages).startswith("New material arrived"):
            arrived.append(question_of(messages))
            return say("saved")
        return submit()

    arms: list[Arm] = [FolderArm(type="folder", variant="curated")]
    summary = bench.run(trim_config(arms=arms), reply)

    assert summary.ok
    assert (summary.curated_sources, summary.curated_tokens) == (6, 12)
    assert len(arrived) == 6
    delivered = "\n".join(arrived)
    expected = kept_by_trim(7)
    for instance in TRIM_INSTANCES:
        kept = expected.get(instance, ([], []))[1]
        for k in range(6):
            assert (f"{instance[-1]}{k}:text." in delivered) == (k in kept), (instance, k)


def test_a_trimmed_dry_run_is_continued_by_resume_with_the_same_units(bench: Bench) -> None:
    add_trim_benchmark(bench)
    planned = bench.run(trim_config(), dry_run=True)

    summary = bench.run(trim_config(), resume=True)

    assert summary.run_id == planned.run_id
    assert counts(summary) == (2, 8, 8, 0, 12)
    assert len(rows(summary.run_dir)) == 8


def test_environments_are_trimmed_by_instance_only(bench: Bench, walk: WalkAdapter) -> None:
    config = make_config([WALK], trim={"instances": 1, "probes": 1, "sources": 1})

    summary = bench.run(config, walk_or_answer)

    # One of the two walks, with both of its days, each repeated twice.
    (instance,) = random.Random("7:trust").sample(sorted(WALKS), 1)
    assert (summary.jobs, summary.units, summary.done, summary.errors) == (1, 4, 4, 0)
    assert stored_units(summary.run_dir) == {
        (f"{instance}-d{day}", repeat) for day in (1, 2) for repeat in range(2)
    }


@pytest.mark.parametrize("seed", [1, 7, 41])
def test_tta_probes_are_chosen_from_the_trimmed_episodes(bench: Bench, seed: int) -> None:
    add_evidence_benchmarks(bench)
    config = tta_config(2, seed=seed, trim={"instances": 2, "probes": 3})
    expected: set[str] = set()
    for benchmark in (TTA_X, TTA_Y):
        eligible: list[str] = []
        for instance in (f"{benchmark}-1", f"{benchmark}-2"):
            kept = random.Random(f"{seed}:{instance}").sample(range(6), 3)
            eligible += [f"{instance}-p{number}" for number in kept if number < 4]
        rng = random.Random(f"{seed}:{benchmark}:tta")
        expected |= set(rng.sample(sorted(eligible), min(2, len(eligible))))

    summary = bench.run(config, answer_or_save)

    assert summary.ok, summary.failed_jobs
    assert {row["probe_id"] for row in tta_rows(summary.run_dir)} == expected
    # Three offsets for each chosen probe.
    assert len(tta_rows(summary.run_dir)) == 3 * len(expected)


def test_the_notes_are_asked_with_the_options_of_the_size(monkeypatch: pytest.MonkeyPatch) -> None:
    from memh.runner import _notes

    class Remarking(Adapter):
        def notes(self, opts: dict[str, Any]) -> list[str]:
            return [json.dumps(opts, sort_keys=True)]

    monkeypatch.setitem(registry_module._adapters, "memconflict", Remarking("memconflict", {}, []))
    config = make_config(["memconflict"]).model_copy(
        update={"benchmarks": {"memconflict": {"size": "medium"}}}
    )

    assert _notes(config, {"memconflict"}) == {"memconflict": ['{"n_per_type": 2, "personas": 4}']}
