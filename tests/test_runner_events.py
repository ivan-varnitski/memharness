"""Tests for the events, the lock and the stop points of memh.runner."""

import json
from collections.abc import Callable, Iterator
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from unittest.mock import ANY

import duckdb
import pytest

import memh.benchmarks.base as registry_module
from memh.agent.answer import SUBMIT_ANSWER
from memh.agent.loop import Terminal
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.envs.base import EnvInstance, Observation, UnitOutcome
from memh.events import EventError, EventLog
from memh.judge.base import Judge
from memh.judge.grading import grade_run
from memh.models.fake import FakeModel, say, use
from memh.plan import build_plan
from memh.runlock import RunBusyError, RunLock, RunStopped, ask_to_stop, is_running
from memh.runner import RunSummary, run
from memh.schema import Answer, Message, Probe, QAEpisode, Source, ToolResult, ToolSpec
from memh.scoring.envs import trust_table
from memh.scoring.table import value
from memh.store import ResultStore
from memh.trace import TraceWriter

QA, ENV = "t1107r-qa", "t1107r-env"
RAW, CURATED = "folder-raw", "folder-curated"
NOW = datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC)
RUN_ID = "nightly-20260301T120005"
# instance -> (sources, probes)
ITEMS = {"qa-2": (3, 2), "qa-1": (1, 1)}
STARTED = [
    "n",
    "at",
    "kind",
    "run_id",
    "run_name",
    "resumed",
    "judging",
    "repeats",
    "concurrency",
    "agent",
    "judge",
    "arms",
    "sizes",
    "instances",
    "jobs",
]


def probe(name: str, instance: str, category: str) -> Probe:
    return Probe(
        probe_id=name,
        instance_id=instance,
        question=f"Question {name}?",
        gold_answers=["gold"],
        answer_kind="short",
        category=category,
        trust_tags=[],
    )


class QAAdapter:
    name = QA
    kind: Literal["qa", "env"] = "qa"

    def __init__(self) -> None:
        self.broken: set[str] = set()

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in ITEMS]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        if ref.instance_id in self.broken:
            raise RuntimeError("disk on fire")
        sources, probes = ITEMS[ref.instance_id]
        made = [
            Source(
                source_id=f"src-{index}",
                instance_id=ref.instance_id,
                platform="chat",
                participants=["ann"],
                content=f"Text {index}.",
            )
            for index in range(sources)
        ]
        return LoadedEpisode(
            episode=QAEpisode(
                instance=ref.instance_id,
                sources=made,
                probes=[
                    probe(f"{ref.instance_id}-p{n}", ref.instance_id, f"cat{n}")
                    for n in range(probes)
                ],
            ),
            source_map={source.source_id: source.source_id for source in made},
        )


class Walk:
    """Two units with a step of no unit between them."""

    SCRIPT = (("Obs one.", "u-own"), ("A note.", None), ("Obs two.", "u-said"))

    def __init__(self) -> None:
        self.index = 0

    def tools(self) -> list[ToolSpec]:
        return []

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        raise AssertionError("there is no tool")

    def prompt_section(self) -> str:
        return "You walk."

    def terminal(self) -> Terminal:
        spec = ToolSpec(name="act", description="Act.", parameters={"type": "object"})
        return Terminal(spec=spec, validate=lambda args: None)

    def _observe(self) -> Observation:
        text, unit = self.SCRIPT[self.index]
        return Observation(text=text, unit=unit, segment=0)

    def reset(self) -> Observation:
        return self._observe()

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        self.index += 1
        return self._observe() if self.index < len(self.SCRIPT) else None

    def outcomes(self) -> dict[str, UnitOutcome]:
        said = Answer(status="answered", answer="went home", confidence=0.5)
        return {
            "u-own": UnitOutcome(scores={"tp": 1.0, "fp": 1.0, "fn": 0.0}),
            "u-said": UnitOutcome(answer=said),
        }

    def close(self) -> None:
        pass


class EnvAdapter:
    name = ENV
    kind: Literal["qa", "env"] = "env"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id="env-1")]

    def load_env(self, data_dir: Path, ref: InstanceRef) -> EnvInstance:
        units = [probe(name, ref.instance_id, "day") for name in ("u-own", "u-said")]
        return EnvInstance(units=units, make_env=Walk, context_reset="none")


def agent(messages: list[Message]) -> Message:
    question = next(message.content for message in messages if message.role == "user")
    if question.startswith("New material arrived"):
        return say("saved")
    if not question.startswith("Question "):
        return use(("act", {}))
    args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def make_config(
    benchmarks: tuple[str, ...] = (QA,), arms: tuple[str, ...] = (RAW, CURATED), **changes: Any
) -> RunConfig:
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model="judge-model")
    variants: dict[str, Any] = {RAW: "raw", CURATED: "curated"}
    values: dict[str, Any] = {
        "run_name": "nightly",
        "models": Models(
            agent=endpoint.model_copy(update={"model": "agent-model"}), judge=endpoint
        ),
        "arms": [FolderArm(type="folder", variant=variants[arm]) for arm in arms],
        "benchmarks": {name: {} for name in benchmarks},
        "repeats": 2,
        "concurrency": 1,
        "seed": 7,
    }
    return RunConfig(**(values | changes))


class Bench:
    def __init__(self, root: Path) -> None:
        self.data_root = root / "data"
        self.runs_root = root / "runs"
        self.data_root.mkdir()
        self.qa = QAAdapter()
        register(self.qa)
        register(EnvAdapter())

    @property
    def run_dir(self) -> Path:
        return self.runs_root / RUN_ID

    def run(
        self,
        config: RunConfig | None = None,
        reply: Callable[[list[Message]], Message] = agent,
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

    def events(self, *kinds: str) -> list[dict[str, Any]]:
        lines = (self.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        found = [json.loads(line) for line in lines]
        return [event for event in found if not kinds or event["kind"] in kinds]

    def attempts(self) -> list[dict[str, Any]]:
        with ResultStore(self.run_dir) as store:
            return store.query("SELECT * FROM attempts")


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Bench]:
    try:
        yield Bench(tmp_path)
    finally:
        for name in (QA, ENV):
            registry_module._adapters.pop(name, None)


def bare(event: dict[str, Any]) -> dict[str, Any]:
    """An event without its number and time."""
    return {key: found for key, found in event.items() if key not in ("n", "at")}


# run_started


def test_the_run_starts_with_what_it_will_do(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    from memh.sizes import SIZED

    # The invented benchmark borrows the sizes of a real one; "full" sets nothing and cuts nothing.
    monkeypatch.setitem(SIZED, QA, SIZED["locomo"])
    config = make_config((QA, ENV), concurrency=2)
    config = config.model_copy(update={"benchmarks": {QA: {"size": "full"}, ENV: {}}})

    bench.run(config)

    started, phase = bench.events()[:2]
    assert list(started) == STARTED
    assert (started["n"], started["kind"]) == (1, "run_started")
    assert bare(phase) == {"kind": "phase", "name": "answer"}
    assert (started["run_id"], started["run_name"], started["resumed"]) == (
        RUN_ID,
        "nightly",
        False,
    )
    assert (started["judging"], started["repeats"], started["concurrency"]) == ("after", 2, 2)
    assert (started["agent"], started["judge"]) == ("agent-model", "judge-model")
    assert started["arms"] == [RAW, CURATED]
    assert started["sizes"] == {QA: "full", ENV: None}
    jobs = build_plan(config, bench.data_root)
    refs = list(dict.fromkeys(job.ref for job in jobs))
    described = {
        "qa-2": (QA, 3, [["qa-2-p0", "cat0"], ["qa-2-p1", "cat1"]]),
        "qa-1": (QA, 1, [["qa-1-p0", "cat0"]]),
        "env-1": (ENV, 0, [["u-own", "day"], ["u-said", "day"]]),
    }
    assert started["instances"] == [
        {
            "benchmark": described[ref.instance_id][0],
            "instance": ref.instance_id,
            "protocol": "trust",
            "sources": described[ref.instance_id][1],
            "probes": described[ref.instance_id][2],
        }
        for ref in refs
    ]
    # An agent reads for the curated arm, but never the material of an environment.
    assert started["jobs"] == [
        [refs.index(job.ref), job.arm_name, job.arm_name == CURATED and job.ref.benchmark == QA]
        for job in jobs
    ]
    assert len(started["jobs"]) == 6


def test_only_what_has_jobs_is_listed(bench: Bench) -> None:
    config = make_config((QA, ENV))

    bench.run(config, only=[QA], arms=[CURATED], judged=False)

    (started,) = bench.events("run_started")
    assert (started["judging"], started["judge"]) == ("off", None)
    assert started["arms"] == [CURATED]
    assert started["sizes"] == {QA: None}
    assert [one["benchmark"] for one in started["instances"]] == [QA, QA]
    assert [arm for _, arm, _ in started["jobs"]] == [CURATED, CURATED]


def test_an_instance_that_cannot_be_loaded_is_left_out(bench: Bench) -> None:
    bench.qa.broken = {"qa-2"}

    summary = bench.run()

    (started,) = bench.events("run_started")
    assert [one["instance"] for one in started["instances"]] == ["qa-1"]
    assert sorted(started["jobs"]) == [[0, CURATED, True], [0, RAW, False]]
    assert len(summary.failed_jobs) == 2
    finished = {(one["instance"], one["arm"]): one["error"] for one in bench.events("job_finished")}
    assert finished == {
        (instance, arm): instance == "qa-2" for instance in ITEMS for arm in (RAW, CURATED)
    }
    (end,) = bench.events("run_finished")
    assert (end["outcome"], end["errors"], end["message"]) == ("finished", 2, None)
    assert "fire" not in (bench.run_dir / "events.jsonl").read_text(encoding="utf-8")


# The jobs


@pytest.mark.parametrize("concurrency", [1, 3])
def test_each_job_is_framed_by_its_start_and_end(bench: Bench, concurrency: int) -> None:
    bench.run(make_config((QA, ENV), concurrency=concurrency))

    events = bench.events()
    assert [event["n"] for event in events] == list(range(1, len(events) + 1))
    assert events[-1]["kind"] == "run_finished"
    body = events[2:-1]
    jobs = {(event["benchmark"], event["instance"], event["arm"]) for event in body}
    assert len(jobs) == 6
    for job in jobs:
        own = [e for e in body if (e["benchmark"], e["instance"], e["arm"]) == job]
        assert bare(own[0]) == {
            "kind": "job_started",
            "benchmark": job[0],
            "instance": job[1],
            "arm": job[2],
        }
        assert bare(own[-1]) == bare(own[0]) | {"kind": "job_finished", "error": False}
        kinds = [event["kind"] for event in own]
        assert kinds.count("job_started") == 1 and kinds.count("job_finished") == 1
        assert "answered" in kinds
        assert ("reading" in kinds) is (job[0] == ENV or job[2] == CURATED)


def test_the_events_of_grading_add_up_to_the_report(bench: Bench) -> None:
    def judge_reply(messages: list[Message]) -> Message:
        return say(json.dumps({"label": "correct", "rationale": "ok"}))

    def then(summary: RunSummary, events: Any) -> int:
        judge = Judge(FakeModel(judge_reply, model="judge-model"))
        traces = TraceWriter(summary.run_dir / "traces")
        with ResultStore(summary.run_dir) as store:
            return grade_run(store, traces, judge, "judge-model", events=events).failed

    bench.run(make_config((QA, ENV)), then=then)

    judged = bench.events("judged")
    # Per arm and repeat: 3 QA answers, one unit judged and one scored by the environment.
    assert len(judged) == 2 * 2 * 5
    with ResultStore(bench.run_dir) as store:
        for arm in (RAW, CURATED):
            table = trust_table(store, arm)
            for metric in ("accuracy", "false_statement_rate"):
                cells = [event["cells"][metric] for event in judged if event["arm"] == arm]
                total = sum(num for num, _ in cells) / sum(den for _, den in cells)
                assert total == pytest.approx(value(table, metric))


# `then`, the store and the lock


def test_then_runs_after_the_jobs_with_the_store_closed_and_the_lock_held(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores: list[ResultStore] = []
    locked_at_open: list[bool] = []
    original = ResultStore.__init__

    def opening(self: ResultStore, run_dir: Path) -> None:
        locked_at_open.append(is_running(run_dir))
        original(self, run_dir)
        stores.append(self)

    monkeypatch.setattr(ResultStore, "__init__", opening)
    seen: list[RunSummary] = []

    def then(summary: RunSummary, events: Any) -> int:
        assert is_running(summary.run_dir) is True
        for store in stores:
            with pytest.raises(duckdb.Error):
                store.query("SELECT 1")
        assert len(bench.events("job_finished")) == 4
        assert bench.events("run_finished") == []
        events.write("phase", name="report")
        seen.append(summary)
        return 3

    summary = bench.run(then=then)

    assert seen == [summary]
    assert locked_at_open == [True]
    assert is_running(bench.run_dir) is False
    last_two = [bare(event) for event in bench.events()[-2:]]
    assert last_two == [
        {"kind": "phase", "name": "report"},
        {"kind": "run_finished", "outcome": "finished", "errors": 3, "message": None},
    ]


def test_the_errors_are_those_of_attempts_jobs_and_judging(bench: Bench) -> None:
    bench.qa.broken = {"qa-1"}  # two failed jobs

    def reply(messages: list[Message]) -> Message:
        if any(message.content == "Question qa-2-p1?" for message in messages):
            raise RuntimeError("model down")
        return agent(messages)

    summary = bench.run(reply=reply, then=lambda summary, events: 5)

    # One probe fails on two arms in two repeats: 4 errors, 2 failed jobs and 5 from `then`.
    assert (summary.errors, len(summary.failed_jobs)) == (4, 2)
    (end,) = bench.events("run_finished")
    assert (end["outcome"], end["errors"]) == ("finished", 11)


def test_a_dry_run_holds_the_lock_and_writes_no_events(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    locked: list[bool] = []
    original = ResultStore.__init__

    def opening(self: ResultStore, run_dir: Path) -> None:
        locked.append(is_running(run_dir))
        original(self, run_dir)

    monkeypatch.setattr(ResultStore, "__init__", opening)
    called: list[None] = []

    def then(summary: RunSummary, events: Any) -> int:
        called.append(None)
        return 0

    bench.run(dry_run=True, client=None, then=then)

    assert locked == [True]
    assert called == []
    assert not (bench.run_dir / "events.jsonl").exists()
    assert is_running(bench.run_dir) is False


def test_a_run_that_another_holder_works_on_is_refused(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench.run()
    before = (bench.run_dir / "events.jsonl").read_bytes()

    def no_store(self: ResultStore, run_dir: Path) -> None:
        raise AssertionError("the store must not be opened")

    monkeypatch.setattr(ResultStore, "__init__", no_store)
    with RunLock(bench.run_dir), pytest.raises(RunBusyError, match=RUN_ID):
        bench.run(resume=True)

    assert (bench.run_dir / "events.jsonl").read_bytes() == before


def test_a_resumed_run_goes_on_in_the_same_file(bench: Bench) -> None:
    bench.run()
    first = bench.events()

    bench.run(resume=True)

    events = bench.events()
    assert events[: len(first)] == first
    assert [event["n"] for event in events] == list(range(1, len(events) + 1))
    started = bench.events("run_started")
    assert [one["resumed"] for one in started] == [False, True]
    assert started[0]["jobs"] == started[1]["jobs"]
    assert len(bench.events("run_finished")) == 2


# Outcomes


def test_what_then_raises_ends_the_run_as_failed(bench: Bench) -> None:
    def then(summary: RunSummary, events: Any) -> int:
        raise RuntimeError("boom\nsecond line")

    with pytest.raises(RuntimeError, match="boom"):
        bench.run(then=then)

    (end,) = bench.events("run_finished")
    assert bench.events()[-1] == end
    assert (end["outcome"], end["errors"]) == ("failed", 0)
    assert end["message"].startswith("RuntimeError: boom")
    assert "second line" in end["message"] and "\n" not in end["message"]
    assert is_running(bench.run_dir) is False


def test_an_interrupted_run_is_stopped(bench: Bench) -> None:
    def reply(messages: list[Message]) -> Message:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        bench.run(reply=reply)

    (end,) = bench.events("run_finished")
    assert (end["outcome"], end["errors"]) == ("stopped", 0)
    assert is_running(bench.run_dir) is False


def test_a_stop_lets_the_running_job_finish_and_starts_no_other(bench: Bench) -> None:
    def reply(messages: list[Message]) -> Message:
        ask_to_stop(bench.run_dir)
        return agent(messages)

    called: list[None] = []

    def then(summary: RunSummary, events: Any) -> int:
        called.append(None)
        return 0

    with pytest.raises(RunStopped) as raised:
        bench.run(reply=reply, then=then)

    assert str(raised.value) == RUN_ID
    assert called == []
    assert len(bench.events("job_started")) == 1
    (finished,) = bench.events("job_finished")
    assert finished["error"] is False
    rows = bench.attempts()
    assert rows and all(row["error"] is None for row in rows)
    assert len(rows) == 2 * ITEMS[finished["instance"]][1]
    (end,) = bench.events("run_finished")
    assert bench.events()[-1] == end
    assert (end["outcome"], end["errors"]) == ("stopped", 0)
    assert is_running(bench.run_dir) is False

    summary = bench.run(resume=True)

    assert summary.ok and summary.done == 12  # 3 probes, 2 arms, 2 repeats
    assert not (bench.run_dir / "stop").exists()
    assert [one["outcome"] for one in bench.events("run_finished")] == ["stopped", "finished"]


@pytest.mark.parametrize("when", ["answering", "judging"])
def test_on_stop_is_called_while_the_stopped_run_is_still_locked(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    stores: list[ResultStore] = []
    original = ResultStore.__init__

    def opening(self: ResultStore, run_dir: Path) -> None:
        original(self, run_dir)
        stores.append(self)

    monkeypatch.setattr(ResultStore, "__init__", opening)
    called: list[Path] = []

    def on_stop(run_dir: Path, events: Any) -> None:
        assert is_running(run_dir) is True
        for store in stores:
            with pytest.raises(duckdb.Error):
                store.query("SELECT 1")
        assert bench.events("run_finished") == []
        events.write("phase", name="report")
        called.append(run_dir)

    def reply(messages: list[Message]) -> Message:
        if when == "answering":
            ask_to_stop(bench.run_dir)
        return agent(messages)

    def then(summary: RunSummary, events: Any) -> int:
        raise RunStopped(summary.run_id)  # as the judge does when it is asked to stop

    with pytest.raises(RunStopped):
        bench.run(reply=reply, then=then, on_stop=on_stop)

    assert called == [bench.run_dir]
    last_two = [bare(event) for event in bench.events()[-2:]]
    assert last_two == [
        {"kind": "phase", "name": "report"},
        {"kind": "run_finished", "outcome": "stopped", "errors": ANY, "message": None},
    ]
    assert is_running(bench.run_dir) is False


def test_on_stop_is_called_for_an_interrupted_run_too(bench: Bench) -> None:
    called: list[Path] = []

    def reply(messages: list[Message]) -> Message:
        raise KeyboardInterrupt

    def on_stop(run_dir: Path, events: Any) -> None:
        assert is_running(run_dir) is True
        called.append(run_dir)

    with pytest.raises(KeyboardInterrupt):
        bench.run(reply=reply, on_stop=on_stop)

    assert called == [bench.run_dir]
    assert bench.events()[-1]["outcome"] == "stopped"


@pytest.mark.parametrize("stop", [RunStopped("r-1"), KeyboardInterrupt()], ids=["stop", "Ctrl-C"])
def test_a_second_interrupt_ends_on_stop(bench: Bench, stop: BaseException) -> None:
    def then(summary: RunSummary, events: Any) -> int:
        raise stop

    def on_stop(run_dir: Path, events: Any) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        bench.run(then=then, on_stop=on_stop)

    assert bench.events()[-1]["outcome"] == "stopped"


def test_a_watcher_gets_every_event_after_it_is_written(bench: Bench) -> None:
    seen: list[dict[str, Any]] = []

    class Watcher:
        def write(self, kind: str, **fields: Any) -> None:
            seen.append({"kind": kind, **fields})
            assert bare(bench.events()[-1]) == json.loads(json.dumps(seen[-1]))

    bench.run(watch=Watcher())

    assert json.loads(json.dumps(seen)) == [bare(event) for event in bench.events()]


def test_an_on_stop_that_raises_leaves_the_run_stopped(bench: Bench) -> None:
    def reply(messages: list[Message]) -> Message:
        ask_to_stop(bench.run_dir)
        return agent(messages)

    def on_stop(run_dir: Path, events: Any) -> None:
        raise RuntimeError("no report")

    # Which of the two reaches the caller is left open.
    with pytest.raises((RunStopped, RuntimeError)):
        bench.run(reply=reply, on_stop=on_stop)

    (end,) = bench.events("run_finished")
    assert bench.events()[-1] == end
    assert end["outcome"] == "stopped"
    assert is_running(bench.run_dir) is False


@pytest.mark.parametrize("end", ["finished", "failed"])
def test_on_stop_is_not_called_for_a_run_that_was_not_stopped(bench: Bench, end: str) -> None:
    called: list[Path] = []

    def then(summary: RunSummary, events: Any) -> int:
        if end == "failed":
            raise RuntimeError("boom")
        return 0

    with suppress(RuntimeError):
        bench.run(then=then, on_stop=lambda run_dir, events: called.append(run_dir))

    assert called == []
    assert bench.events("run_finished")[-1]["outcome"] == end


# A write that fails


@pytest.mark.parametrize(
    ("benchmark", "kind"),
    [
        (QA, "job_started"),
        (QA, "reading"),
        (QA, "answer_started"),
        (QA, "answered"),
        (QA, "job_finished"),
        (ENV, "reading"),
        (ENV, "answer_started"),
        (ENV, "answered"),
        (ENV, "judged"),
    ],
)
def test_a_write_that_fails_ends_the_run(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, benchmark: str, kind: str
) -> None:
    written: list[str] = []
    original = EventLog.write

    def failing(self: EventLog, event: str, /, **fields: Any) -> None:
        written.append(event)
        if event == kind:
            raise EventError("cannot write events.jsonl: disk full")
        original(self, event, **fields)

    monkeypatch.setattr(EventLog, "write", failing)
    called: list[None] = []

    def then(summary: RunSummary, events: Any) -> int:
        called.append(None)
        return 0

    with pytest.raises(EventError, match="disk full"):
        bench.run(make_config((benchmark,), (CURATED,)), then=then)

    assert written[-1] == kind  # nothing more is written, also no run_finished
    assert written.count(kind) == 1
    assert called == []
    assert [row["error"] for row in bench.attempts() if row["error"] is not None] == []
    assert is_running(bench.run_dir) is False
