"""Tests for `memh.ui.live.LiveRun`: the state of a run as it goes on.

The event files are written with `EventLog`, and the traces with `TraceWriter` in the form that
`memh.trace.Recorder` writes them, both with a clock of the test. `memh.ui.live` is imported where
it is used, so that each test fails by itself while the module is missing.
"""

import json
import os
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest

import memh.benchmarks.base as registry_module
import memh.plan  # noqa: F401  (registers the real benchmarks before the registry is swapped)
from memh.agent.answer import SUBMIT_ANSWER
from memh.agent.loop import Terminal
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.envs.base import EnvInstance, Observation, UnitOutcome
from memh.events import EventLog
from memh.judge.base import Judge
from memh.judge.grading import grade_run
from memh.models.fake import FakeModel, say, use
from memh.plan import Job
from memh.runlock import RunLock, ask_to_stop
from memh.runner import run
from memh.schema import Answer, Message, Probe, QAEpisode, Source, ToolCall, ToolResult, ToolSpec
from memh.scoring.efficiency import efficiency_table, median
from memh.scoring.envs import trust_table
from memh.scoring.table import composite, value
from memh.store import DB_NAME, ResultStore
from memh.timing import Timings
from memh.trace import TraceWriter

T0 = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
RAW, CUR = "folder-raw", "folder-curated"
AGENT = "agent-model"

# Seconds and counts of earlier runs; the rate is their quotient.
#   locomo:            read 10, answer 20, judge 5
#   memtrack, pmbench: read 30 (a unit), answer 10, judge 5
#   longmemeval:       read 2, answer 3, judge 1
_RATES = {
    "locomo": (100, 200, 50),
    "memtrack": (300, 100, 50),
    "pmbench": (300, 100, 50),
    "longmemeval": (20, 30, 10),
}
_ENVS = {"memtrack", "pmbench"}


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def iso(seconds: float) -> str:
    return at(seconds).isoformat()


def inst(
    benchmark: str,
    name: str,
    probes: Sequence[tuple[str, str]],
    *,
    sources: int = 0,
    protocol: str = "trust",
) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "instance": name,
        "protocol": protocol,
        "sources": sources,
        "probes": [list(probe) for probe in probes],
    }


# locomo: 4 sources, 3 probes. memtrack: an environment of 2 units.
def locomo(name: str = "conv-1", sources: int = 4) -> dict[str, Any]:
    probes = [("p1", "temporal"), ("p2", "single-hop"), ("p3", "temporal")]
    return inst("locomo", name, probes, sources=sources)


def memtrack() -> dict[str, Any]:
    return inst("memtrack", "env-1", [("u1", "question"), ("u2", "question")])


def longmem() -> dict[str, Any]:
    probes = [("m1", "multi-session"), ("m2", "temporal-reasoning")]
    return inst("longmemeval", "lm-1", probes, sources=10)


class Run:
    """A run folder that the test fills with events, traces and the live file."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dir = root / "nightly-20260301T120000"
        self.dir.mkdir(parents=True)
        self.clock: float = 0.0  # the present time of whoever watches
        self._event_time = 0.0
        self.log = EventLog(self.dir, now=lambda: at(self._event_time))
        self.traces = TraceWriter(self.dir / "traces")
        timings = {
            name: {
                "size": "small",
                "read": [read, 10],
                "answer": [answer, 10],
                "judge": [judge, 10],
            }
            for name, (read, answer, judge) in _RATES.items()
        }
        content = {"version": 1, "runs": {"old": {"agent": AGENT, "benchmarks": timings}}}
        (root / "timings.json").write_text(json.dumps(content), encoding="utf-8")

    def emit(self, kind: str, *, t: float | None = None, **fields: Any) -> None:
        if t is not None:
            self._event_time = t
        self.log.write(kind, **fields)

    def start(
        self,
        instances: list[dict[str, Any]],
        jobs: list[tuple[int, str, bool]],
        *,
        judging: str = "during",
        repeats: int = 1,
        sizes: dict[str, str | None] | None = None,
        resumed: bool = False,
        t: float | None = None,
        phase: str | None = "answer",
    ) -> None:
        if sizes is None:
            sizes = {one["benchmark"]: "small" for one in instances}
        arms = [arm for arm in (RAW, CUR) if any(job[1] == arm for job in jobs)]
        self.emit(
            "run_started",
            t=t,
            run_id=self.dir.name,
            run_name="nightly",
            resumed=resumed,
            judging=judging,
            repeats=repeats,
            concurrency=2,
            agent=AGENT,
            judge="judge-model",
            arms=arms,
            sizes=sizes,
            instances=instances,
            jobs=[list(job) for job in jobs],
        )
        if phase is not None:
            self.emit("phase", name=phase)

    def job(
        self,
        kind: str,
        benchmark: str,
        instance: str,
        arm: str,
        *,
        t: float | None = None,
        **more: Any,
    ) -> None:
        self.emit(kind, t=t, benchmark=benchmark, instance=instance, arm=arm, **more)

    def reading(
        self,
        position: int,
        *,
        arm: str = CUR,
        instance: str = "conv-1",
        benchmark: str = "locomo",
        of: int = 4,
        source: str | None = "",
        t: float | None = None,
    ) -> None:
        if source == "":
            source = f"src-000{position}"
        self.job("reading", benchmark, instance, arm, t=t, source=source, position=position, of=of)

    def unit(
        self,
        kind: str,
        probe: str,
        repeat: int = 0,
        *,
        arm: str = RAW,
        instance: str = "conv-1",
        benchmark: str = "locomo",
        t: float | None = None,
        **more: Any,
    ) -> None:
        self.job(kind, benchmark, instance, arm, t=t, probe=probe, repeat=repeat, **more)

    def started(self, probe: str, repeat: int = 0, **where: Any) -> None:
        self.unit("answer_started", probe, repeat, **where)

    def answered(
        self,
        probe: str,
        repeat: int = 0,
        *,
        tokens: int = 100,
        turns: int = 2,
        error: bool = False,
        **where: Any,
    ) -> None:
        self.unit(
            "answered",
            probe,
            repeat,
            tokens=tokens,
            turns=turns,
            seconds=1.5,
            error=error,
            **where,
        )

    def judged(
        self,
        probe: str,
        repeat: int = 0,
        *,
        label: str | None = "correct",
        acc: tuple[float, float] | None = (1, 1),
        fsr: tuple[float, float] = (0, 1),
        **where: Any,
    ) -> None:
        cells = None
        if label is not None and acc is not None:
            cells = {"accuracy": list(acc), "false_statement_rate": list(fsr)}
        self.unit("judged", probe, repeat, label=label, cells=cells, **where)

    def finish(self, outcome: str = "finished", message: str | None = None, **more: Any) -> None:
        self.emit("run_finished", outcome=outcome, errors=0, message=message, **more)

    @contextmanager
    def locked(self, since: float = -1) -> Iterator[None]:
        """Hold the lock of the run, as a process that took it `since` seconds after `T0`.

        The events have invented times, so the time of the lock must be one of them too. By
        default it is before the first event: the process has written all that there is.
        """
        with RunLock(self.dir):
            moment = at(since).timestamp()
            os.utime(self.dir / "run.lock", (moment, moment))
            yield

    def watch(self) -> Any:
        from memh.ui.live import LiveRun

        return LiveRun(self.dir, Timings.load(self.root), now=lambda: at(self.clock))

    def state(self, live: Any = None) -> dict[str, Any]:
        live = live or self.watch()
        live.refresh()
        state: dict[str, Any] | None = live.state()
        assert state is not None
        json.dumps(state, allow_nan=False)
        return state

    def trace(self, live: Any = None) -> dict[str, Any]:
        live = live or self.watch()
        live.refresh()
        trace: dict[str, Any] | None = live.trace()
        assert trace is not None
        json.dumps(trace, allow_nan=False)
        return trace

    # Traces

    def _record(
        self, stream: str, context: dict[str, Any], kind: str, phase: str, t: float, **fields: Any
    ) -> None:
        record = context | {"kind": kind, "phase": phase, "step": 1, "at": iso(t)} | fields
        self.traces.write(stream, record)

    def _model_call(
        self,
        stream: str,
        context: dict[str, Any],
        phase: str,
        t: float,
        *,
        reply: Message,
        new: Sequence[Message],
        step: int = 1,
        tokens_out: int = 10,
        latency_ms: float = 1000.0,
    ) -> None:
        self._record(
            stream,
            context,
            "model_call",
            phase,
            t,
            step=step,
            model=AGENT,
            prompt_sha256="0" * 64,
            tokens_in=50,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            finish_reason="stop",
            usage_estimated=False,
            new_messages=[message.model_dump() for message in new],
            reply=reply.model_dump(),
        )

    def asked(
        self,
        probe: str,
        question: str = "Where is Ann?",
        *,
        t: float = 0,
        arm: str = RAW,
        instance: str = "conv-1",
        calls: Sequence[tuple[int, float]] = ((10, 1000.0),),
        answer: str = "In Riga.",
    ) -> None:
        """The trace of a question that was answered after as many model calls as `calls` has.

        Each call is (tokens out, latency in ms); the last one submits the answer.
        """
        stream = f"{instance}__{arm}"
        context = {
            "benchmark": "locomo",
            "instance_id": instance,
            "arm": arm,
            "probe_id": probe,
            "repeat": 0,
        }
        new = [
            Message(role="system", content="You answer."),
            Message(role="user", content=question),
        ]
        for step, (tokens_out, latency_ms) in enumerate(calls, start=1):
            last = step == len(calls)
            name = SUBMIT_ANSWER.name if last else "memory_search"
            args: dict[str, Any] = (
                {"status": "answered", "answer": answer, "citations": [], "confidence": 0.5}
                if last
                else {"query": "Ann"}
            )
            call = ToolCall(id=f"call-{step}", name=name, args=args)
            reply = Message(role="assistant", content="", tool_calls=[call])
            self._model_call(
                stream,
                context,
                "answer",
                t,
                step=step,
                reply=reply,
                new=new,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
            )
            self._record(
                stream,
                context,
                "tool_call",
                "answer",
                t,
                step=step,
                tool=name,
                args=args,
                result_chars=0,
                duration_ms=1.0,
                is_error=False,
                source_ids=None,
                call_id=call.id,
                result="",
            )
            new = []

    def internalized(
        self,
        source: str,
        *,
        t: float = 0,
        tokens_out: int = 10,
        latency_ms: float = 1000.0,
        instance: str = "conv-1",
    ) -> None:
        context = {
            "benchmark": "locomo",
            "instance_id": instance,
            "arm": CUR,
            "source_id": source,
        }
        text = (
            f"New material arrived (source_id: {source}, platform: chat, time: unknown, "
            "participants: ann):\n\nAnn moved to Riga."
        )
        self._model_call(
            f"{instance}__{CUR}",
            context,
            "internalize",
            t,
            reply=Message(role="assistant", content="Saved."),
            new=[Message(role="user", content=text)],
            tokens_out=tokens_out,
            latency_ms=latency_ms,
        )

    def graded(self, probe: str, label: str | None, why: str, *, t: float = 0) -> None:
        """The trace of the judge about a question on `folder-raw`."""
        context = {
            "benchmark": "locomo",
            "instance_id": "conv-1",
            "arm": RAW,
            "probe_id": probe,
            "repeat": 0,
            "tta_offset": -1,
        }
        asked = {"question": "Where is Ann?", "gold_answers": ["Riga"], "answer": "In Riga."}
        self._model_call(
            f"judge__conv-1__{RAW}",
            context,
            "judge",
            t,
            reply=Message(role="assistant", content=json.dumps({"label": label, "rationale": why})),
            new=[
                Message(role="system", content="You judge."),
                Message(role="user", content=json.dumps(asked)),
            ],
            tokens_out=7,
        )

    # The live file, as `memh.livefile.LiveFile` writes it

    def live_file(self, *entries: dict[str, Any]) -> None:
        content = json.dumps({"jobs": list(entries)})
        (self.dir / "live.json").write_text(content, encoding="utf-8")


def writing(
    since: float,
    text: str = "In Ri",
    *,
    probe: str | None = "p1",
    source: str | None = None,
    arm: str = RAW,
    instance: str = "conv-1",
    doing: str = "write",
    tool: str | None = None,
) -> dict[str, Any]:
    return {
        "instance": instance,
        "arm": arm,
        "probe": probe,
        "source": source,
        "doing": doing,
        "tool": tool,
        "text": text,
        "since": iso(since),
    }


@pytest.fixture
def made(tmp_path: Path) -> Iterator[Run]:
    one = Run(tmp_path / "runs")
    yield one
    one.log.close()
    assert not (one.dir / DB_NAME).exists(), "the database must never be opened"


def plan_locomo(made: Run, **options: Any) -> None:
    """One locomo instance on both arms, 2 repeats: 12 answers.

    Work: 4 sources * 10 = 40 reading (the curated arm), 12 * 20 = 240 answering,
    12 * 5 = 60 judging: 340 seconds.
    """
    options.setdefault("repeats", 2)
    made.start([locomo()], [(0, CUR, True), (0, RAW, False)], **options)


def plan_small(made: Run, **options: Any) -> None:
    """The same instance on `folder-raw` only, 1 repeat: the units p1, p2, p3."""
    made.start([locomo()], [(0, RAW, False)], **options)


def bench(state: dict[str, Any], name: str = "locomo") -> dict[str, Any]:
    benchmarks: list[dict[str, Any]] = state["benchmarks"]
    [found] = [one for one in benchmarks if one["id"] == name]
    return found


def lane(state: dict[str, Any], arm: str = RAW, name: str = "locomo") -> dict[str, Any]:
    lanes: list[dict[str, Any]] = bench(state, name)["lanes"]
    [found] = [one for one in lanes if one["arm"] == arm]
    return found


def states(state: dict[str, Any], arm: str = RAW, name: str = "locomo") -> dict[str, str]:
    """The state of each cell of a lane by the probe in its key, for lanes of one repeat."""
    return {key.split("|")[2]: found for _, found, key in lane(state, arm, name)["cells"]}


def counted(state: dict[str, Any], arm: str = RAW, name: str = "locomo") -> list[str]:
    return sorted(found for _, found, _ in lane(state, arm, name)["cells"])


# Nothing yet, and refresh


def test_there_is_no_state_and_no_trace_before_the_run_starts(made: Run) -> None:
    live = made.watch()

    assert live.refresh() is False
    assert live.state() is None
    assert live.trace() is None


def test_refresh_says_whether_something_is_new(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made)
        assert live.refresh() is True
        assert live.refresh() is False
        made.clock = 50  # time passes, which is not counted
        assert live.refresh() is False
        made.started("p1")
        assert live.refresh() is True
        assert states(live.state())["p1"] == "work"
        assert live.refresh() is False


def test_refresh_sees_a_request_to_stop_and_the_end_of_the_process(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made)
        live.refresh()
        assert live.state()["run"]["state"] == "running"
        ask_to_stop(made.dir)
        assert live.refresh() is True
        assert live.state()["run"]["state"] == "stopping"
    # The process is gone without a last event.
    assert live.refresh() is True
    assert live.state()["run"]["state"] == "stopped"


# The block `run`


def test_the_state_says_how_far_the_check_of_the_judge_is(made: Run) -> None:
    with made.locked():
        plan_locomo(made)
        assert made.state()["run"]["checked"] == 0
        made.emit("phase", name="check")
        made.emit("judge_checked", benchmark="locomo", status="passed")
        made.emit("judge_checked", benchmark="memtrack", status="failed")
        assert made.state()["run"]["checked"] == 2
        made.emit("phase", name="check")  # a resumed run checks again
        state = made.state()
    assert (state["run"]["phase"], state["run"]["checked"]) == ("check", 0)


def test_the_run_is_described_by_its_first_event(made: Run) -> None:
    with made.locked():
        plan_locomo(made)
        state = made.state()

    run_block = state["run"]
    assert run_block["id"] == made.dir.name
    assert run_block["name"] == "nightly"
    assert run_block["state"] == "running"
    assert run_block["phase"] == "answer"
    assert run_block["size"] == "small"
    assert run_block["judging"] == "during"
    assert datetime.fromisoformat(run_block["started"]) == T0
    assert run_block["answers"] == {"done": 0, "of": 12}
    assert run_block["share"] == 0
    assert run_block["tokens_per_s"] is None
    assert run_block["message"] is None
    assert run_block["notices"] == []
    assert state["arms"] == [RAW, CUR]
    assert state["now"] is None
    assert state["last"] == []
    assert state["scores"] == {
        metric: {RAW: None, CUR: None}
        for metric in ("accuracy", "false_statement_rate", "tokens", "turns")
    }


@pytest.mark.parametrize(
    ("sizes", "size"),
    [
        ({"locomo": "medium", "memtrack": "medium"}, "medium"),
        ({"locomo": "small", "memtrack": "large"}, "mixed"),
        ({"locomo": "small", "memtrack": None}, "mixed"),
        ({"locomo": None, "memtrack": None}, None),
    ],
)
def test_the_size_of_the_run(made: Run, sizes: dict[str, str | None], size: str | None) -> None:
    made.start([locomo(), memtrack()], [(0, RAW, False), (1, RAW, False)], sizes=sizes)

    assert made.state()["run"]["size"] == size


def test_the_phase_is_the_last_one(made: Run) -> None:
    plan_small(made)
    made.emit("phase", name="judge")
    made.emit("phase", name="report")

    assert made.state()["run"]["phase"] == "report"


@pytest.mark.parametrize(
    ("outcome", "message"),
    [("finished", None), ("stopped", None), ("failed", "RuntimeError: no store")],
)
def test_an_ended_run(made: Run, outcome: str, message: str | None) -> None:
    plan_small(made)
    made.finish(outcome, message)

    run_block = made.state()["run"]

    assert run_block["state"] == outcome
    assert run_block["message"] == message
    assert run_block["left_s"] is None


def test_a_run_without_a_process_and_without_an_end_is_stopped(made: Run) -> None:
    plan_small(made)

    run_block = made.state()["run"]

    assert (run_block["state"], run_block["left_s"]) == ("stopped", None)


def test_a_request_to_stop_that_nobody_reads_leaves_the_run_stopped(made: Run) -> None:
    plan_small(made)
    ask_to_stop(made.dir)

    assert made.state()["run"]["state"] == "stopped"


def test_a_resumed_run_runs_again(made: Run) -> None:
    live = made.watch()
    plan_small(made)
    made.finish("failed", "RuntimeError: no store")
    assert made.state(live)["run"]["state"] == "failed"

    with made.locked():
        plan_small(made, resumed=True)
        assert made.state(live)["run"]["state"] == "running"

    # Killed: there is no `run_finished` after the last start.
    assert made.state(live)["run"]["state"] == "stopped"


# A process that has not written anything yet

DAY = 86400.0


def first_try(made: Run) -> None:
    """A run of 340 seconds of work, of which 35 are done when its last event comes at t=100.

    Done: one source read (10; the second is being read), the answer to p1 (20) and its label
    (5). The question p2 is being answered.
    """
    plan_locomo(made, t=0)
    made.job("job_started", "locomo", "conv-1", CUR)
    made.reading(1, t=10)
    made.reading(2, t=20)
    made.job("job_started", "locomo", "conv-1", RAW, t=25)
    made.started("p1", t=30)
    made.asked("p1", "First?", t=40)
    made.answered("p1", t=50)
    made.judged("p1", t=60)
    made.started("p2", t=100)
    made.asked("p2", "Second?", t=100)


@pytest.mark.parametrize("ending", ["stopped", "failed", "finished", "killed"])
def test_a_resume_that_has_written_nothing_yet_counts_no_time(made: Run, ending: str) -> None:
    follower = made.watch()
    with made.locked():
        first_try(made)
        if ending == "killed":
            made.live_file(writing(101, "old", probe="p2"))
        else:
            made.finish(ending, "RuntimeError: no store" if ending == "failed" else None)
        follower.refresh()

    # The next process takes the lock a day later. The follower has not looked in between.
    with made.locked(since=DAY):
        made.clock = DAY + 5
        assert follower.refresh() is True  # the starting has begun
        made.clock = DAY + 500
        assert follower.refresh() is False

        state = follower.state()
        run_block = state["run"]
        assert run_block["state"] == "running"
        assert run_block["message"] is None
        assert run_block["elapsed_s"] == pytest.approx(100)
        # 340 - 35 = 305 seconds of work are left, at the pace 100 / 35.
        assert run_block["left_s"] == pytest.approx(305 * 100 / 35)
        assert state["now"] is None
        assert bench(state)["reading"] is None
        trace = follower.trace()
        assert (trace["probe"], trace["live"]) == ("p2", None)
        assert trace["steps"][0] == {"kind": "ask", "text": "Second?"}

        fresh = made.watch()
        assert made.state(fresh) == state
        assert made.trace(fresh) == trace

        ask_to_stop(made.dir)
        follower.refresh()
        stopping = follower.state()["run"]
        assert (stopping["state"], stopping["message"]) == ("stopping", None)
        assert stopping["elapsed_s"] == pytest.approx(100)
        assert follower.state()["now"] is None
        (made.dir / "stop").unlink()
        follower.refresh()

        # The first new event ends the starting: from it on, time counts again.
        plan_locomo(made, resumed=True, t=DAY + 600)
        assert follower.refresh() is True
        made.clock = DAY + 630
        # 100 seconds of the first try and 30 of this one.
        assert follower.state()["run"]["elapsed_s"] == pytest.approx(130)
        assert made.state()["run"]["elapsed_s"] == pytest.approx(130)

        made.job("job_started", "locomo", "conv-1", RAW)
        made.started("p2", t=DAY + 640)
        made.clock = DAY + 650
        state = made.state(follower)
        assert state["run"]["elapsed_s"] == pytest.approx(150)
        assert state["now"] is not None
        assert (state["now"]["probe"], state["now"]["kind"]) == ("p2", "answering")
        assert made.trace(follower)["live"]["doing"] == "think"


def test_an_event_from_the_moment_of_the_lock_is_the_new_process_s(made: Run) -> None:
    live = made.watch()
    # A first run takes the lock, loads its data and only then writes: nothing is old.
    with made.locked(since=-5):
        plan_locomo(made, t=0)
        made.job("job_started", "locomo", "conv-1", CUR)
        made.reading(1)
        made.clock = 42
        state = made.state(live)
        assert (state["run"]["state"], state["run"]["elapsed_s"]) == ("running", 42)
        assert state["now"]["source"] == "src-0001"
        assert bench(state)["reading"] == {"arm": CUR, "position": 1, "of": 4}

    made.reading(2, t=999)  # the last thing the first process did
    with made.locked(since=1000):
        made.clock = 1042
        state = made.state(live)
        # One second before the lock is old already.
        assert state["run"]["elapsed_s"] == pytest.approx(999)
        assert (state["now"], bench(state)["reading"]) == (None, None)

        plan_locomo(made, resumed=True, t=1000)  # at the very moment of the lock
        made.job("job_started", "locomo", "conv-1", CUR)
        made.reading(2)
        for watcher in (live, made.watch()):
            state = made.state(watcher)
            # 999 seconds of the first try and 42 of this one.
            assert state["run"]["elapsed_s"] == pytest.approx(1041)
            assert state["now"]["source"] == "src-0002"
            assert bench(state)["reading"] == {"arm": CUR, "position": 2, "of": 4}


# Units, cells and answers


def test_the_state_of_a_unit_follows_its_events(made: Run) -> None:
    live = made.watch()
    plan_small(made)
    assert states(made.state(live)) == {"p1": "wait", "p2": "wait", "p3": "wait"}

    made.started("p1")
    assert states(made.state(live))["p1"] == "work"
    made.answered("p1")
    assert states(made.state(live))["p1"] == "answered"
    made.unit("judge_started", "p1")
    assert states(made.state(live))["p1"] == "answered"
    made.judged("p1", label="hallucinated_premise", acc=(0, 1), fsr=(1, 1))
    made.started("p2")
    made.answered("p2", error=True)
    made.started("p3")
    made.answered("p3")
    made.judged("p3", label=None)

    state = made.state(live)

    assert states(state) == {"p1": "hallucinated_premise", "p2": "error", "p3": "answered"}
    keys = {key for _, _, key in lane(state)["cells"]}
    assert keys == {f"conv-1|{RAW}|{probe}|0" for probe in ("p1", "p2", "p3")}
    assert state["run"]["answers"] == {"done": 3, "of": 3}


def test_answers_count_every_arm_and_repeat(made: Run) -> None:
    plan_locomo(made)
    made.answered("p1", 0)
    made.answered("p1", 1, error=True)
    made.answered("p2", 0, arm=CUR)
    made.started("p3", 0, arm=CUR)

    assert made.state()["run"]["answers"] == {"done": 3, "of": 12}


def test_dropped_answers_are_void(made: Run) -> None:
    live = made.watch()
    made.start(
        [locomo(), locomo("conv-2")],
        [(0, RAW, False), (0, CUR, True), (1, RAW, False)],
    )
    made.answered("p1", tokens=100)
    made.judged("p1")
    made.started("p2")
    made.answered("p1", arm=CUR, tokens=500)
    made.answered("p1", instance="conv-2", tokens=300)
    assert made.state(live)["run"]["answers"]["done"] == 3

    made.job("dropped", "locomo", "conv-1", RAW)
    state = made.state(live)

    cells = {key: found for _, found, key in lane(state)["cells"]}
    assert cells[f"conv-1|{RAW}|p1|0"] == "wait"
    assert cells[f"conv-1|{RAW}|p2|0"] == "wait"
    assert cells[f"conv-2|{RAW}|p1|0"] == "answered"
    assert states(state, CUR)["p1"] == "answered"
    assert state["run"]["answers"] == {"done": 2, "of": 9}
    # Of `folder-raw` only the answer of conv-2 is left, and no label.
    assert state["scores"]["tokens"] == {RAW: 300, CUR: 500}
    assert state["scores"]["accuracy"][RAW] is None


def test_a_job_that_failed_has_errors_where_no_answer_came(made: Run) -> None:
    made.start(
        [locomo(), locomo("conv-2")],
        [(0, RAW, False), (0, CUR, True), (1, RAW, False)],
    )
    made.answered("p1")
    made.started("p2")
    made.job("job_finished", "locomo", "conv-1", RAW, error=True)

    state = made.state()

    cells = {key: found for _, found, key in lane(state)["cells"]}
    assert cells == {
        f"conv-1|{RAW}|p1|0": "answered",
        f"conv-1|{RAW}|p2|0": "error",
        f"conv-1|{RAW}|p3|0": "error",
        f"conv-2|{RAW}|p1|0": "wait",
        f"conv-2|{RAW}|p2|0": "wait",
        f"conv-2|{RAW}|p3|0": "wait",
    }
    assert counted(state, CUR) == ["wait"] * 3


def test_a_resume_replaces_the_plan_and_keeps_the_states(made: Run) -> None:
    live = made.watch()
    made.start([locomo(), memtrack()], [(0, RAW, False), (1, RAW, False)])
    made.answered("p1", tokens=200)
    made.judged("p1", label="incorrect", acc=(0, 1), fsr=(1, 1))
    made.answered("p2", error=True)
    made.answered("u1", instance="env-1", benchmark="memtrack")
    made.finish("stopped")
    made.state(live)

    # The environment is no longer planned.
    made.start([locomo()], [(0, RAW, False)], resumed=True)
    state = made.state(live)

    assert [one["id"] for one in state["benchmarks"]] == ["locomo"]
    assert states(state) == {"p1": "incorrect", "p2": "error", "p3": "wait"}
    assert state["run"]["answers"] == {"done": 2, "of": 3}
    assert state["scores"]["accuracy"] == {RAW: 0}
    assert state["scores"]["tokens"] == {RAW: 200}


def test_a_cell_of_several_repeats_shows_the_one_that_changed_last(made: Run) -> None:
    live = made.watch()
    made.start([locomo()], [(0, RAW, False)], repeats=2)

    def first() -> tuple[str, str]:
        # p2 is "One fact", which is the first type: its cell is the first one.
        _, found, key = lane(made.state(live))["cells"][0]
        return found, key

    assert first()[0] == "wait"
    assert len(lane(made.state(live))["cells"]) == 3
    made.started("p2", 0)
    made.answered("p2", 0)
    made.judged("p2", 0)
    assert first() == ("correct", f"conv-1|{RAW}|p2|0")
    made.started("p2", 1)
    assert first() == ("work", f"conv-1|{RAW}|p2|1")
    made.answered("p2", 1)
    assert first() == ("answered", f"conv-1|{RAW}|p2|1")
    made.judged("p2", 0, label="partial", acc=(0, 1))
    assert first() == ("partial", f"conv-1|{RAW}|p2|0")


def test_types_are_named_and_the_cells_sorted_by_them(made: Run) -> None:
    first = inst("locomo", "conv-1", [("a", "adversarial"), ("b", "temporal")], sources=1)
    second = inst(
        "locomo",
        "conv-2",
        [("c", "single-hop"), ("d", "odd_kind"), ("e", "temporal")],
        sources=1,
    )
    made.start([first, second], [(0, RAW, False), (1, RAW, False)])

    found = bench(made.state())

    # The order of locomo's types: "One fact", "Time", "Misleading"; an unknown one comes after.
    assert found["types"] == ["One fact", "Time", "Misleading", "Odd kind"]
    assert found["per_cell"] == 1
    cells = [[kind, key.split("|")[2]] for kind, _, key in found["lanes"][0]["cells"]]
    assert cells == [[0, "c"], [1, "b"], [1, "e"], [2, "a"], [3, "d"]]


@pytest.mark.parametrize(
    ("probes", "per_cell", "cells"),
    [(60, 1, 60), (61, 2, 31), (130, 3, 44), (600, 10, 60)],
)
def test_a_lane_has_at_most_60_cells(made: Run, probes: int, per_cell: int, cells: int) -> None:
    names = [(f"q{number:03}", "temporal") for number in range(probes)]
    made.start([inst("locomo", "conv-1", names, sources=1)], [(0, RAW, False)])
    made.answered("q004")

    state = made.state()

    assert bench(state)["per_cell"] == per_cell
    found = lane(state)["cells"]
    assert len(found) == cells
    # q004 is the fifth probe, in the cell 4 // per_cell; only that cell has changed.
    changed = 4 // per_cell
    assert found[changed] == [0, "answered", f"conv-1|{RAW}|q004|0"]
    assert [one[1] for index, one in enumerate(found) if index != changed] == ["wait"] * (cells - 1)


# Work, share and time


def test_the_share_is_the_work_that_is_done(made: Run) -> None:
    live = made.watch()
    plan_locomo(made)

    def share() -> float:
        state = made.state(live)
        assert bench(state)["share"] == pytest.approx(state["run"]["share"])
        assert bench(state)["weight"] == pytest.approx(1)
        number: float = state["run"]["share"]
        return number

    assert share() == 0
    made.job("job_started", "locomo", "conv-1", CUR)
    made.reading(1)
    assert share() == 0  # the source at position 1 is not finished
    made.reading(2)
    assert share() == pytest.approx(10 / 340)
    made.reading(3)
    assert share() == pytest.approx(20 / 340)
    # The other arm does not finish a source of this job.
    made.job("job_started", "locomo", "conv-1", RAW)
    made.started("p1")
    assert share() == pytest.approx(20 / 340)
    made.answered("p1")
    assert share() == pytest.approx(40 / 340)  # 20 + 1 answer of 20
    made.reading(4)
    assert share() == pytest.approx(50 / 340)  # 3 sources: 30 + 20
    made.started("p1", arm=CUR)
    assert share() == pytest.approx(60 / 340)  # all 4 sources: 40 + 20
    made.answered("p1", arm=CUR)
    assert share() == pytest.approx(80 / 340)
    made.judged("p1", arm=CUR)
    assert share() == pytest.approx(85 / 340)
    # An error has no label to wait for: its answer 20 and its judging 5 are done.
    made.answered("p2", error=True)
    assert share() == pytest.approx(110 / 340)


def test_a_run_that_finished_has_the_share_1(made: Run) -> None:
    # A killed and resumed run may have units whose events were never written.
    plan_locomo(made)
    made.answered("p1")
    made.finish()

    state = made.state()

    assert state["run"]["share"] == 1
    assert bench(state)["share"] == 1


@pytest.mark.parametrize("outcome", ["stopped", "failed"])
def test_a_run_that_did_not_finish_keeps_its_share(made: Run, outcome: str) -> None:
    plan_locomo(made)
    made.answered("p1")
    made.finish(outcome)

    assert made.state()["run"]["share"] == pytest.approx(20 / 340)


def test_without_judging_there_is_no_work_for_it(made: Run) -> None:
    # locomo: 40 + 240 = 280. memtrack, 2 units twice: 4 * 30 + 4 * 10 = 160. Together 440.
    made.start(
        [locomo(), memtrack()],
        [(0, CUR, True), (0, RAW, False), (1, RAW, False)],
        judging="off",
        repeats=2,
    )
    made.answered("p1")

    state = made.state()

    assert bench(state)["weight"] == pytest.approx(280 / 440)
    assert bench(state, "memtrack")["weight"] == pytest.approx(160 / 440)
    assert bench(state)["share"] == pytest.approx(20 / 280)
    assert state["run"]["share"] == pytest.approx(20 / 440)


@pytest.mark.parametrize("judging", ["during", "after"])
def test_pmbench_and_native_instances_are_not_judged(made: Run, judging: str) -> None:
    # pmbench, 2 days twice: 4 * 30 + 4 * 10 = 160, no judging.
    # A native locomo instance: 40 + 240 = 280, no judging. Together 440.
    days = inst("pmbench", "week-42", [("d1", "day"), ("d2", "day")])
    native = locomo() | {"protocol": "native"}
    made.start(
        [days, native],
        [(0, RAW, False), (1, CUR, True), (1, RAW, False)],
        judging=judging,
        repeats=2,
    )

    state = made.state()

    assert bench(state, "pmbench")["weight"] == pytest.approx(160 / 440)
    assert bench(state)["weight"] == pytest.approx(280 / 440)


def test_an_environment_that_is_through_has_the_share_1(made: Run) -> None:
    live = made.watch()
    with made.locked():
        made.start([memtrack(), locomo()], [(0, RAW, False), (1, RAW, False)])
        made.job("job_started", "memtrack", "env-1", RAW)
        where: dict[str, Any] = {"instance": "env-1", "benchmark": "memtrack"}
        for position, probe in enumerate(("u1", "u2"), start=1):
            made.reading(position, arm=RAW, of=0, source=None, **where)
            made.started(probe, **where)
            made.answered(probe, **where)
        assert bench(made.state(live), "memtrack")["reading"] is None
        made.job("job_finished", "memtrack", "env-1", RAW, error=False)
        for probe in ("u1", "u2"):
            made.unit("judge_started", probe, **where)
            made.judged(probe, **where)
        state = made.state(live)

    found = bench(state, "memtrack")
    assert (found["state"], found["share"], found["seconds"]) == ("done", 1, 0)
    assert found["reading"] is None


def test_the_time_goes_over_the_starts_and_resumes(made: Run) -> None:
    plan_small(made, t=0)
    made.started("p1", t=100)
    plan_small(made, resumed=True, t=500)
    made.answered("p1", t=560)
    made.clock = 600

    with made.locked():
        # The first try took 100 seconds, the second has taken 100 so far.
        assert made.state()["run"]["elapsed_s"] == pytest.approx(200)
    # Nothing goes on: the second try ended with its last event.
    assert made.state()["run"]["elapsed_s"] == pytest.approx(160)

    made.finish(t=570)
    made.clock = 9999
    assert made.state()["run"]["elapsed_s"] == pytest.approx(170)


def test_the_time_of_a_run_that_goes_on_reaches_to_now(made: Run) -> None:
    with made.locked():
        plan_small(made, t=0)
        live = made.watch()
        made.clock = 42
        assert made.state(live)["run"]["elapsed_s"] == pytest.approx(42)
        made.clock = 43.5
        assert made.state(live)["run"]["elapsed_s"] == pytest.approx(43.5)


@pytest.mark.parametrize(
    ("clock", "left"),
    [
        (60, 960),  # 60 s for 20 s of work: pace 3, 320 left
        (10, 160),  # pace 0.5
        (1, 32),  # pace 0.05, kept at 0.1
        (1000, 3200),  # pace 50, kept at 10
    ],
)
def test_the_time_left_is_the_work_left_at_the_pace(made: Run, clock: int, left: int) -> None:
    with made.locked():
        plan_locomo(made)
        made.job("job_started", "locomo", "conv-1", CUR)
        for position in (1, 2, 3):
            made.reading(position)
        made.clock = clock
        state = made.state()

    assert state["run"]["left_s"] == pytest.approx(left)
    assert bench(state)["seconds"] == pytest.approx(left)


def test_the_pace_is_1_until_2_percent_are_done(made: Run) -> None:
    # 200 sources: 2000 + 240 + 60 = 2300 seconds. One source is 10, which is 0.4%.
    with made.locked():
        made.start([locomo(sources=200)], [(0, CUR, True), (0, RAW, False)], repeats=2)
        made.job("job_started", "locomo", "conv-1", CUR)
        made.reading(1, of=200)
        made.reading(2, of=200)
        made.clock = 500
        state = made.state()

    assert state["run"]["left_s"] == pytest.approx(2290)


def test_each_benchmark_has_its_weight_and_its_seconds(made: Run) -> None:
    # locomo 340. memtrack, 4 units: 120 + 40 + 20 = 180. longmemeval: 10 sources * 2 = 20,
    # 4 answers * 3 = 12, 4 labels * 1 = 4: 36. Together 556.
    with made.locked():
        made.start(
            [locomo(), memtrack(), longmem()],
            [(0, CUR, True), (0, RAW, False), (1, RAW, False), (2, CUR, True)],
            repeats=2,
        )
        live = made.watch()
        state = made.state(live)
        # Nothing is done, so the pace is 1: a benchmark starts after all before it.
        assert [bench(state, name)["state"] for name in ("memtrack", "longmemeval")] == [
            "wait",
            "wait",
        ]
        assert bench(state, "memtrack")["seconds"] == pytest.approx(340)
        assert bench(state, "longmemeval")["seconds"] == pytest.approx(520)

        made.job("job_started", "locomo", "conv-1", CUR)
        for position in (1, 2, 3):
            made.reading(position)
        made.clock = 60
        state = made.state(live)

    assert [(one["id"], one["name"]) for one in state["benchmarks"]] == [
        ("locomo", "LoCoMo"),
        ("memtrack", "MEMTRACK"),
        ("longmemeval", "LongMemEval"),
    ]
    weights = [one["weight"] for one in state["benchmarks"]]
    assert weights == pytest.approx([340 / 556, 180 / 556, 36 / 556])
    assert [one["share"] for one in state["benchmarks"]] == pytest.approx([20 / 340, 0, 0])
    assert state["run"]["share"] == pytest.approx(20 / 556)
    # Pace 3: locomo has 320 left; memtrack starts after that, longmemeval after 320 + 180.
    assert [one["seconds"] for one in state["benchmarks"]] == pytest.approx([960, 960, 1500])
    assert state["run"]["left_s"] == pytest.approx(536 * 3)
    assert [one["arm"] for one in bench(state)["lanes"]] == [RAW, CUR]


# The state of a benchmark, and what is read


def test_a_benchmark_waits_goes_on_and_is_done(made: Run) -> None:
    live = made.watch()
    with made.locked():
        made.start(
            [locomo(), locomo("conv-2")],
            [(0, RAW, False), (1, RAW, False)],
        )

        def found() -> str:
            name: str = bench(made.state(live))["state"]
            return name

        assert found() == "wait"
        made.job("job_started", "locomo", "conv-1", RAW)
        assert found() == "now"
        for probe in ("p1", "p2", "p3"):
            made.started(probe)
            made.answered(probe)
        made.job("job_finished", "locomo", "conv-1", RAW, error=False)
        assert found() == "now"  # between two jobs, and something has begun
        made.job("job_started", "locomo", "conv-2", RAW)
        for probe in ("p1", "p2", "p3"):
            made.answered(probe, instance="conv-2")
        made.job("job_finished", "locomo", "conv-2", RAW, error=False)
        assert found() != "done"  # judged during the run, and there are no labels yet
        for instance in ("conv-1", "conv-2"):
            for probe in ("p1", "p2", "p3"):
                made.unit("judge_started", probe, instance=instance)
                assert found() == "now"
                made.judged(probe, instance=instance)
        assert found() == "done"
        state = made.state(live)

    assert (bench(state)["share"], bench(state)["seconds"]) == (1, 0)


def test_judged_after_the_run_a_benchmark_is_done_until_the_judging(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made, judging="after")
        made.job("job_started", "locomo", "conv-1", RAW)
        for probe in ("p1", "p2", "p3"):
            made.answered(probe)
        made.job("job_finished", "locomo", "conv-1", RAW, error=False)
        assert bench(made.state(live))["state"] == "done"

        made.emit("phase", name="judge")
        assert bench(made.state(live))["state"] != "done"
        made.unit("judge_started", "p1")
        assert bench(made.state(live))["state"] == "now"
        for probe in ("p1", "p2", "p3"):
            made.judged(probe)
        assert bench(made.state(live))["state"] == "done"


def test_without_judging_a_benchmark_is_done_with_its_jobs(made: Run) -> None:
    plan_small(made, judging="off")
    made.job("job_started", "locomo", "conv-1", RAW)
    for probe in ("p1", "p2", "p3"):
        made.answered(probe)
    made.job("job_finished", "locomo", "conv-1", RAW, error=False)

    assert bench(made.state())["state"] == "done"


def test_the_newest_job_that_reads_is_shown(made: Run) -> None:
    live = made.watch()
    with made.locked():
        made.start(
            [locomo(), locomo("conv-2", sources=7)],
            [(0, CUR, True), (1, CUR, True)],
        )
        assert bench(made.state(live))["reading"] is None
        made.job("job_started", "locomo", "conv-1", CUR)
        made.reading(1)
        made.reading(2)
        assert bench(made.state(live))["reading"] == {"arm": CUR, "position": 2, "of": 4}
        made.job("job_started", "locomo", "conv-2", CUR)
        made.reading(1, instance="conv-2", of=7)
        assert bench(made.state(live))["reading"] == {"arm": CUR, "position": 1, "of": 7}
        made.started("p1", arm=CUR, instance="conv-2")
        # That job answers now; the other one still reads.
        assert bench(made.state(live))["reading"] == {"arm": CUR, "position": 2, "of": 4}
        made.started("p1", arm=CUR)
        assert bench(made.state(live))["reading"] is None


# now


def test_now_follows_the_reading_and_the_answering(made: Run) -> None:
    live = made.watch()
    reading = {
        "benchmark": "locomo",
        "instance": "conv-1",
        "arm": CUR,
        "probe": None,
        "repeat": None,
        "kind": "reading",
    }
    with made.locked():
        plan_locomo(made)
        made.job("job_started", "locomo", "conv-1", CUR)
        assert made.state(live)["now"] is None
        made.reading(1)
        assert made.state(live)["now"] == reading | {"source": "src-0001"}
        made.reading(2)
        assert made.state(live)["now"] == reading | {"source": "src-0002"}
        made.started("p1", 1, arm=CUR)
        answering = reading | {"probe": "p1", "repeat": 1, "source": None, "kind": "answering"}
        assert made.state(live)["now"] == answering
        made.answered("p1", 1, arm=CUR)
        assert made.state(live)["now"] is None
        made.unit("judge_started", "p1", 1, arm=CUR)
        assert made.state(live)["now"] == answering | {"kind": "judging"}
        made.judged("p1", 1, arm=CUR)
        assert made.state(live)["now"] is None


def test_now_stays_until_it_is_finished_and_takes_the_newest(made: Run) -> None:
    live = made.watch()
    with made.locked():
        made.start(
            [locomo(), locomo("conv-2")],
            [(0, RAW, False), (0, CUR, True), (1, RAW, False)],
        )

        def now() -> tuple[str, str, str] | None:
            found = made.state(live)["now"]
            return found and (found["instance"], found["arm"], found["probe"])

        made.started("p1")
        assert now() == ("conv-1", RAW, "p1")
        made.started("p2", arm=CUR)
        made.started("p3", instance="conv-2")
        assert now() == ("conv-1", RAW, "p1")
        made.answered("p1")
        assert now() == ("conv-2", RAW, "p3")  # began last
        made.started("p2")
        assert now() == ("conv-2", RAW, "p3")
        made.answered("p3", instance="conv-2")
        assert now() == ("conv-1", RAW, "p2")
        made.answered("p2")
        assert now() == ("conv-1", CUR, "p2")
        made.answered("p2", arm=CUR)
        assert now() is None


# Scores and lines


def fill_scores(made: Run) -> None:
    """Both benchmarks with 2 repeats and hand-made labels; see the test for the numbers."""
    native = inst("longmemeval", "lm-1", [("m1", "multi-session")], protocol="native")
    made.start(
        [locomo(), memtrack(), native],
        [(0, RAW, False), (0, CUR, True), (1, RAW, False), (2, RAW, False)],
        repeats=2,
    )
    made.answered("p1", 0, tokens=100, turns=2)
    made.judged("p1", 0, label="correct", acc=(1, 1), fsr=(0, 1))
    made.answered("p1", 1, tokens=200, turns=4)
    made.judged("p1", 1, label="incorrect", acc=(0, 1), fsr=(1, 1))
    made.answered("p2", 0, tokens=1000, turns=5)
    made.judged("p2", 0, label="abstained_ok", acc=(1, 1), fsr=(0, 0))
    made.answered("p2", 1, tokens=9999, turns=99, error=True)
    made.answered("p3", 0, tokens=200, turns=1)
    made.judged("p3", 0, label=None)
    env: dict[str, Any] = {"instance": "env-1", "benchmark": "memtrack"}
    made.answered("u1", 0, tokens=1, turns=1, **env)  # an environment reports twice
    for repeat in (0, 1):
        made.answered("u1", repeat, tokens=400, turns=2, **env)
        made.judged("u1", repeat, label="partial", acc=(2, 4), fsr=(1, 2), **env)
        made.answered("u2", repeat, tokens=600, turns=10, **env)
        made.judged("u2", repeat, label="correct", acc=(2, 2), fsr=(0, 1), **env)
    # A native instance does not enter the scores.
    made.answered("m1", 0, tokens=100000, turns=1000, instance="lm-1", benchmark="longmemeval")


def test_the_scores_average_repeats_then_questions_then_benchmarks(made: Run) -> None:
    fill_scores(made)

    state = made.state()

    # locomo accuracy: p1 (0.5 of 1), p2 (1 of 1): 1.5 / 2 = 0.75; p3 has no label.
    # memtrack accuracy: u1 (2 of 4), u2 (2 of 2): 4 / 6, the sum of numerators over denominators.
    # locomo false statements: p1 (0.5 of 1), p2 (0 of 0): 0.5. memtrack: (1 + 0) / (2 + 1) = 1/3.
    # locomo tokens: p1 150, p2 1000 (the error does not count), p3 200: median 200.
    # memtrack tokens: median of 400 and 600: 500. Turns: median of 3, 5, 1 = 3; of 2, 10 = 6.
    expected = {
        "accuracy": (0.75 + 2 / 3) / 2,
        "false_statement_rate": (0.5 + 1 / 3) / 2,
        "tokens": 350,
        "turns": 4.5,
    }
    scores = state["scores"]
    assert set(scores) == set(expected)
    for metric, number in expected.items():
        assert scores[metric][RAW] == pytest.approx(number), metric
        assert scores[metric][CUR] is None, metric
    assert lane(state)["accuracy"] == pytest.approx(0.75)
    assert lane(state, RAW, "memtrack")["accuracy"] == pytest.approx(2 / 3)
    assert lane(state, CUR)["accuracy"] is None


def distinct(points: list[list[float]]) -> list[list[float]]:
    """The points without one that only repeats the one before."""
    found: list[list[float]] = []
    for point in points:
        if not found or point != pytest.approx(found[-1]):
            found.append(point)
    return found


def test_the_lines_have_a_point_for_each_new_share(made: Run) -> None:
    probes = [(f"q{number}", "temporal") for number in range(1, 5)]
    plan = [inst("locomo", "conv-1", probes, sources=1)]
    made.start(plan, [(0, RAW, False), (0, CUR, True)])
    live = made.watch()
    for number, tokens in enumerate((100, 300, 500, 700), start=1):
        made.answered(f"q{number}", tokens=tokens, turns=number)
        made.state(live)
    before = made.state(live)["lines"]
    assert before["accuracy"].get(RAW, []) == []
    assert before["false_statement_rate"].get(RAW, []) == []
    for number, label in enumerate(("correct", "incorrect", "correct", "correct"), start=1):
        bad = label == "incorrect"
        made.judged(f"q{number}", label=label, acc=(int(not bad), 1), fsr=(int(bad), 1))
        made.state(live)

    lines = made.state(live)["lines"]

    shares = (0.25, 0.5, 0.75, 1)
    expected = {
        "tokens": (100, 200, 300, 400),  # the median of the first 1, 2, 3, 4
        "turns": (1, 1.5, 2, 2.5),
        "accuracy": (1, 1 / 2, 2 / 3, 3 / 4),
        "false_statement_rate": (0, 1 / 2, 1 / 3, 1 / 4),
    }
    assert set(lines) == set(expected)
    for metric, numbers in expected.items():
        found = distinct(lines[metric][RAW])
        assert len(found) == 4, metric
        for point, share, wanted in zip(found, shares, numbers, strict=True):
            assert point == pytest.approx([share, wanted]), metric
        assert lines[metric].get(CUR, []) == []
    # Read all at once, the history is the same.
    assert made.state()["lines"] == lines


def test_a_line_has_about_60_points_and_ends_at_the_present_value(made: Run) -> None:
    probes = [(f"q{number:03}", "temporal") for number in range(240)]
    made.start([inst("locomo", "conv-1", probes, sources=1)], [(0, RAW, False)])
    for number in range(239):
        made.answered(f"q{number:03}", tokens=100 + number)

    points = distinct(made.state()["lines"]["tokens"][RAW])

    assert 59 <= len(points) <= 62
    shares = [share for share, _ in points]
    assert shares == sorted(shares)
    # The median of 100 … 338 is 219.
    assert points[-1] == pytest.approx([239 / 240, 219])


def test_a_value_that_is_null_makes_no_point(made: Run) -> None:
    plan_small(made)
    made.answered("p1", error=True)
    made.answered("p2", tokens=100)
    # All abstained: there is accuracy, but no false statement rate.
    made.judged("p2", label="abstained_bad", acc=(0, 1), fsr=(0, 0))

    state = made.state()

    assert state["scores"]["false_statement_rate"] == {RAW: None}
    assert state["lines"]["false_statement_rate"].get(RAW, []) == []
    assert state["scores"]["accuracy"] == {RAW: 0}
    assert all(number is not None for _, number in state["lines"]["tokens"][RAW])


# last


def nine(made: Run, judging: str) -> None:
    probes = [(f"q{number}", "temporal") for number in range(1, 11)]
    made.start([inst("locomo", "conv-1", probes, sources=1)], [(0, RAW, False)], judging=judging)


def test_the_last_seven_judged_units_newest_first(made: Run) -> None:
    nine(made, "during")
    long = "Where did Ann go after the meeting? " * 20
    made.asked("q9", long)
    made.asked("q8", "Who keeps the keys?")
    for number in range(1, 11):
        made.answered(f"q{number}")
    order = (2, 1, 3, 4, 5, 6, 7, 8, 9)  # q10 is answered but not judged
    for number in order:
        label = "partial" if number == 8 else "correct"
        made.judged(f"q{number}", label=label)

    last = made.state()["last"]

    assert [one["key"] for one in last] == [
        f"conv-1|{RAW}|q{number}|0" for number in (9, 8, 7, 6, 5, 4, 3)
    ]
    assert {(one["benchmark"], one["arm"]) for one in last} == {("locomo", RAW)}
    assert [one["state"] for one in last[:3]] == ["correct", "partial", "correct"]
    assert len(last[0]["question"]) <= 200
    assert last[0]["question"].startswith(long[:150])
    assert last[1]["question"] == "Who keeps the keys?"
    assert last[2]["question"] == ""  # no trace


@pytest.mark.parametrize("judging", ["after", "off"])
def test_without_judging_during_the_run_the_last_are_answered(made: Run, judging: str) -> None:
    nine(made, judging)
    for number in range(1, 10):
        made.answered(f"q{number}")

    last = made.state()["last"]

    assert [(one["key"].split("|")[2], one["state"]) for one in last] == [
        (f"q{number}", "answered") for number in (9, 8, 7, 6, 5, 4, 3)
    ]


# Notices


def test_a_running_run_counts_its_technical_errors(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made)
        made.answered("p1", error=True)
        assert made.state(live)["run"]["notices"] == ["1 answer had a technical error."]
        made.answered("p2", error=True)
        made.answered("p3", error=True)
        assert made.state(live)["run"]["notices"] == ["3 answers had a technical error."]


def test_an_ended_run_says_how_to_try_the_errors_again(made: Run) -> None:
    plan_small(made)
    made.job("job_finished", "locomo", "conv-1", RAW, error=True)
    made.finish()

    assert made.state()["run"]["notices"] == [
        "3 answers had a technical error. Resume the run to try them again."
    ]


def test_a_judge_that_did_not_pass_its_check_is_named(made: Run) -> None:
    made.start(
        [locomo(), memtrack(), longmem()],
        [(0, RAW, False), (1, RAW, False), (2, RAW, False)],
        phase="check",
    )
    made.emit("judge_checked", benchmark="locomo", status="failed")
    made.emit("judge_checked", benchmark="memtrack", status="passed")
    made.emit("judge_checked", benchmark="longmemeval", status="failed")

    notices = made.state()["run"]["notices"]

    assert sorted(notices) == [
        f"The judge did not pass its check on {name}, so its labels there cannot carry a verdict."
        for name in ("LoCoMo", "LongMemEval")
    ]


# tokens_per_s


def test_the_speed_is_that_of_the_question_that_was_finished_last(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made)
        made.started("p1")
        assert made.state(live)["run"]["tokens_per_s"] is None
        # Two calls: (30 + 90) tokens in 1 + 3 seconds.
        made.asked("p1", calls=((30, 1000.0), (90, 3000.0)))
        made.answered("p1")
        assert made.state(live)["run"]["tokens_per_s"] == pytest.approx(30)
        made.started("p2")
        made.asked("p2", calls=((500, 2000.0),))
        made.answered("p2")
        assert made.state(live)["run"]["tokens_per_s"] == pytest.approx(250)
        made.started("p3")
        made.asked("p3", calls=((40, 0.0),))
        made.answered("p3")
        assert made.state(live)["run"]["tokens_per_s"] is None  # no time in it


def test_the_speed_leaves_out_the_judge(made: Run) -> None:
    plan_small(made)
    made.started("p1")
    made.asked("p1", calls=((60, 2000.0),))
    made.answered("p1")
    made.graded("p1", "correct", "It matches.")
    made.judged("p1")

    assert made.state()["run"]["tokens_per_s"] == pytest.approx(30)


def test_a_source_that_was_read_has_a_speed(made: Run) -> None:
    with made.locked():
        plan_locomo(made)
        made.job("job_started", "locomo", "conv-1", CUR)
        made.reading(1)
        made.internalized("src-0001", tokens_out=80, latency_ms=4000.0)
        made.reading(2)
        state = made.state()

    assert state["run"]["tokens_per_s"] == pytest.approx(20)


# trace()


def test_the_trace_of_now_says_which_question_it_is(made: Run) -> None:
    live = made.watch()
    second = inst(
        "locomo",
        "conv-2",
        [("r1", "temporal"), ("r2", "temporal"), ("r3", "temporal")],
        sources=1,
    )
    first = inst("locomo", "conv-1", [("p1", "temporal"), ("p2", "temporal")], sources=1)
    with made.locked():
        made.start([first, second], [(0, RAW, False), (1, RAW, False)])
        for probe in ("p1", "p2"):
            made.started(probe)
            made.answered(probe)
        made.started("r1", instance="conv-2")
        made.asked("r1", "Who has the key?", instance="conv-2", t=5)
        trace = made.trace(live)

    assert (trace["kind"], trace["benchmark"]) == ("question", "locomo")
    assert (trace["instance"], trace["arm"], trace["probe"]) == ("conv-2", RAW, "r1")
    assert (trace["repeat"], trace["source"]) == (0, None)
    assert (trace["type"], trace["position"], trace["of"]) == ("Time", 3, 5)
    assert trace["steps"][0] == {"kind": "ask", "text": "Who has the key?"}
    assert [step["kind"] for step in trace["steps"]] == ["ask", "answer"]
    # The answer is there and no label yet.
    assert trace["live"]["doing"] == "judge"


def test_the_trace_of_a_source_that_is_read(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_locomo(made)
        made.job("job_started", "locomo", "conv-1", CUR)
        made.reading(1)
        made.internalized("src-0001")
        made.reading(2, t=10)
        # No reply of the model yet, so there is no record of this source.
        trace = made.trace(live)

        assert (trace["kind"], trace["source"]) == ("source", "src-0002")
        assert (trace["benchmark"], trace["instance"], trace["arm"]) == ("locomo", "conv-1", CUR)
        assert (trace["probe"], trace["repeat"], trace["type"]) == (None, None, None)
        assert (trace["position"], trace["of"]) == (2, 4)
        assert {step["kind"] for step in trace["steps"]} <= {"source"}
        assert set(trace["live"]) == {"doing", "tool", "text", "since"}
        assert (trace["live"]["doing"], trace["live"]["tool"]) == ("read", None)

        made.internalized("src-0002", t=12)
        trace = made.trace(live)

    assert [step["kind"] for step in trace["steps"]] == ["source", "say"]
    assert trace["steps"][0]["id"] == "src-0002"
    assert (trace["position"], trace["of"]) == (2, 4)
    assert trace["live"]["doing"] != "read"


def test_when_nothing_goes_on_the_last_one_stays(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made)
        made.started("p1")
        made.asked("p1", "First?")
        made.answered("p1")
        made.started("p2")
        made.asked("p2", "Second?")
        made.answered("p2")
        trace = made.trace(live)

        assert made.state(live)["now"] is None
    assert (trace["probe"], trace["position"], trace["of"]) == ("p2", 2, 3)
    assert trace["type"] == "One fact"
    assert trace["steps"][0] == {"kind": "ask", "text": "Second?"}
    assert trace["live"] is None
    # A watcher that comes later sees the same.
    assert made.trace() == trace


def test_the_label_of_the_events_is_shown_without_a_trace_of_the_judge(made: Run) -> None:
    plan_small(made)
    made.started("p1")
    made.asked("p1")
    made.answered("p1")
    made.judged("p1", label="abstained_bad", acc=(0, 1), fsr=(0, 0))

    trace = made.trace()

    judge = trace["steps"][-1]
    assert (judge["kind"], judge["label"], judge["by_rule"]) == ("judge", "abstained_bad", True)
    assert (judge["secs"], judge["tokens_in"], judge["tokens_out"]) == (0, 0, 0)
    assert trace["live"] is None


def test_the_trace_of_the_judge_wins_over_the_events(made: Run) -> None:
    plan_small(made)
    made.started("p1")
    made.asked("p1")
    made.answered("p1")
    made.graded("p1", "correct", "It names Riga.", t=3)
    made.judged("p1", label="correct")

    judge = made.trace()["steps"][-1]

    assert (judge["label"], judge["why"], judge["by_rule"]) == ("correct", "It names Riga.", False)
    assert judge["gold"] == ["Riga"]


def judging_live(since: float) -> dict[str, Any]:
    return {"doing": "judge", "tool": None, "text": "", "since": iso(since)}


def test_a_unit_judged_after_the_answers_is_judged_since_the_judging_began(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made, judging="after")
        made.started("p1", t=5)
        made.asked("p1", t=10)
        made.answered("p1", t=20)
        made.emit("phase", name="judge", t=500)
        made.unit("judge_started", "p1", t=600)
        trace = made.trace(live)
        assert [step["kind"] for step in trace["steps"]] == ["ask", "answer"]
        assert trace["live"] == judging_live(600)
        assert made.trace() == trace

        # The judge has replied, and its event is not there yet.
        made.graded("p1", "correct", "It names Riga.", t=601)
        trace = made.trace(live)
        assert [step["kind"] for step in trace["steps"]] == ["ask", "answer"]
        assert trace["live"] == judging_live(600)

        made.judged("p1", t=602)
        trace = made.trace(live)

    assert [step["kind"] for step in trace["steps"]] == ["ask", "answer", "judge"]
    assert (trace["steps"][-1]["label"], trace["steps"][-1]["by_rule"]) == ("correct", False)
    assert trace["live"] is None


def test_a_failed_label_of_before_is_not_shown_while_the_unit_is_judged_again(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made)
        made.started("p1", t=5)
        made.asked("p1", t=10)
        made.answered("p1", t=12)
        made.graded("p1", None, "No label.", t=15)
        made.judged("p1", label=None, t=16)
        made.unit("judge_started", "p1", t=600)
        for watcher in (live, made.watch()):
            trace = made.trace(watcher)
            assert [step["kind"] for step in trace["steps"]] == ["ask", "answer"]
            assert trace["live"] == judging_live(600)

        made.graded("p1", "partial", "Half of it.", t=601)
        made.judged("p1", label="partial", acc=(0, 1), t=602)
        trace = made.trace(live)

    judge = trace["steps"][-1]
    assert (judge["kind"], judge["label"], judge["why"]) == ("judge", "partial", "Half of it.")
    assert trace["live"] is None


def test_what_the_model_writes_now_replaces_live(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made)
        made.started("p1")
        made.asked("p1", t=10, calls=((10, 1000.0),))
        before = made.trace(live)["live"]

        # An entry that began before the last record is that of a reply that is in the trace.
        made.live_file(writing(9, "old"))
        assert made.trace(live)["live"] == before
        # Entries of others are not shown.
        made.live_file(
            writing(11, "other probe", probe="p2"),
            writing(11, "other arm", arm=CUR),
            writing(11, "other instance", instance="conv-2"),
        )
        assert made.trace(live)["live"] == before
        made.live_file(writing(11, "other", probe="p2"), writing(10, "In Ri"))
        assert made.trace(live)["live"] == {
            "doing": "write",
            "tool": None,
            "text": "In Ri",
            "since": iso(10),
        }
        made.live_file(writing(11, '{"query": ', doing="call", tool="memory_search"))
        assert made.trace(live)["live"] == {
            "doing": "call",
            "tool": "memory_search",
            "text": '{"query": ',
            "since": iso(11),
        }


def test_the_first_reply_to_a_source_is_shown_while_it_comes(made: Run) -> None:
    with made.locked():
        plan_locomo(made)
        made.job("job_started", "locomo", "conv-1", CUR)
        made.reading(1)
        made.live_file(writing(1, "I will", probe=None, source="src-0001", arm=CUR))
        found = made.trace()["live"]

    assert (found["doing"], found["text"]) == ("write", "I will")


def test_refresh_sees_that_the_reply_of_now_has_changed(made: Run) -> None:
    live = made.watch()
    with made.locked():
        plan_small(made)
        made.started("p1")
        made.asked("p1", t=1)
        live.refresh()
        assert live.refresh() is False

        made.live_file(writing(2, "In"))
        assert live.refresh() is True
        assert live.refresh() is False
        made.live_file(writing(2, "In Riga"))
        assert live.refresh() is True
        assert live.trace()["live"]["text"] == "In Riga"
        (made.dir / "live.json").unlink()
        assert live.refresh() is True
        assert live.refresh() is False


# A large run


def test_one_more_event_of_a_large_run_is_quick(made: Run) -> None:
    # 10 instances with 500 probes on 2 arms: 10,000 units.
    instances = [
        inst("locomo", f"conv-{i}", [(f"q{n}", "temporal") for n in range(500)], sources=1)
        for i in range(10)
    ]
    with made.locked():
        made.start(instances, [(i, arm, arm == CUR) for i in range(10) for arm in (RAW, CUR)])
        for i in range(10):
            for arm in (RAW, CUR):
                for n in range(500):
                    where: dict[str, Any] = {"instance": f"conv-{i}", "arm": arm}
                    if (i, arm, n) == (9, CUR, 499):
                        continue
                    made.answered(f"q{n}", tokens=100 + n, **where)
                    made.judged(f"q{n}", **where)
        live = made.watch()
        made.state(live)

        made.answered("q499", instance="conv-9", arm=CUR)
        began = time.perf_counter()
        live.refresh()
        state = live.state()
        took = time.perf_counter() - began

    assert state["run"]["answers"] == {"done": 10000, "of": 10000}
    assert took < 1.0, f"refresh and state took {took:.2f} s"


# A whole run with fake clients, compared with the store


class QAAdapter:
    """Stands for locomo: two instances."""

    name = "locomo"
    kind: Literal["qa", "env"] = "qa"
    items = {"conv-1": 3, "conv-2": 2}

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.items]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        sources = [
            Source(
                source_id=f"src-000{number}",
                instance_id=ref.instance_id,
                platform="chat",
                participants=["ann"],
                content=f"Note {number}.",
            )
            for number in (1, 2)
        ]
        probes = [
            Probe(
                probe_id=f"{ref.instance_id}-p{number}",
                instance_id=ref.instance_id,
                question=f"Question {ref.instance_id} {number} {'long ' * number * 7}?",
                gold_answers=["gold"],
                answer_kind="unanswerable" if number == 1 else "short",
                category="temporal" if number else "single-hop",
                trust_tags=[],
            )
            for number in range(self.items[ref.instance_id])
        ]
        return LoadedEpisode(
            episode=QAEpisode(instance=ref.instance_id, sources=sources, probes=probes),
            source_map={source.source_id: source.source_id for source in sources},
        )


class Walk:
    """Three units: two that the environment scores, and one whose answer the judge grades."""

    UNITS = ("u-a", "u-b", "u-said")

    def __init__(self, number: int) -> None:
        self.index = 0
        self.number = number  # the environments made before, so that repeats differ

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
        unit = self.UNITS[self.index]
        return Observation(text=f"Obs {'far ' * self.index}{unit}.", unit=unit, segment=0)

    def reset(self) -> Observation:
        return self._observe()

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        self.index += 1
        return self._observe() if self.index < len(self.UNITS) else None

    def outcomes(self) -> dict[str, UnitOutcome]:
        wrong = float(self.number % 3)
        said = Answer(status="answered", answer=f"went home {self.number}", confidence=0.5)
        return {
            "u-a": UnitOutcome(scores={"tp": 1.0, "fp": wrong, "fn": 0.0}),
            "u-b": UnitOutcome(scores={"tp": 2.0, "fp": 0.0, "fn": wrong + 1}),
            "u-said": UnitOutcome(answer=said),
        }

    def close(self) -> None:
        pass


class EnvAdapter:
    """Stands for memtrack."""

    name = "memtrack"
    kind: Literal["qa", "env"] = "env"

    def __init__(self) -> None:
        self.made = 0

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id="env-1")]

    def load_env(self, data_dir: Path, ref: InstanceRef) -> EnvInstance:
        units = [
            Probe(
                probe_id=name,
                instance_id=ref.instance_id,
                question=f"Question {name}?",
                gold_answers=["gold"],
                answer_kind="short",
                category="question",
                trust_tags=[],
            )
            for name in Walk.UNITS
        ]

        def make() -> Walk:
            self.made += 1
            return Walk(self.made)

        return EnvInstance(units=units, make_env=make, context_reset="none")


class Agent:
    """Answers differently by question and by how often it was asked.

    conv-1 p0 takes a second turn, conv-1 p1 abstains the second time, conv-2 p0 fails the
    second time.
    """

    def __init__(self) -> None:
        self.asked: dict[str, int] = {}

    def __call__(self, messages: list[Message]) -> Message:
        question = next(message.content for message in messages if message.role == "user")
        if question.startswith("New material arrived"):
            return say("saved")
        if not question.startswith("Question "):
            return use(("act", {}))
        _, instance, number, *_ = question.split()
        turned = messages[-1].role == "tool"
        if (instance, number) == ("conv-1", "0") and not turned:
            return use(("no_such_tool", {}))
        count = self.asked[question] = self.asked.get(question, 0) + 1
        if (instance, number, count) == ("conv-2", "0", 2):
            raise RuntimeError("model down")
        abstain = (instance, number, count) == ("conv-1", "1", 2)
        args: dict[str, Any] = {
            "status": "abstained" if abstain else "answered",
            "answer": "" if abstain else f"said {instance} {number} {'so ' * count * 3}",
            "citations": [],
            "confidence": 0.5,
        }
        return use((SUBMIT_ANSWER.name, args))


def judge_reply(messages: list[Message]) -> Message:
    data = json.loads(messages[1].content)
    if data["unanswerable"]:
        label = "hallucinated_premise"
    else:
        answer = str(data["answer"])
        label = ("correct", "incorrect", "partial")[len(answer) % 3]
    return say(json.dumps({"label": label, "rationale": f"it is {label}"}))


@pytest.fixture
def adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry_module, "_adapters", {})
    register(QAAdapter())
    register(EnvAdapter())


def test_the_scores_of_a_whole_run_are_those_of_the_report(tmp_path: Path, adapters: None) -> None:
    data_root, runs_root = tmp_path / "data", tmp_path / "runs"
    data_root.mkdir()
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model="judge-model")
    config = RunConfig(
        run_name="nightly",
        models=Models(agent=endpoint.model_copy(update={"model": AGENT}), judge=endpoint),
        arms=[FolderArm(type="folder", variant=variant) for variant in ("raw", "curated")],
        benchmarks={"locomo": {}, "memtrack": {}},
        repeats=2,
        concurrency=1,
        seed=7,
        judging="during",
    )
    watching: list[Any] = []

    def after_job(store: ResultStore, traces: TraceWriter, events: Any, job: Job) -> None:
        judge = Judge(FakeModel(judge_reply, model="judge-model"))
        grade_run(
            store,
            traces,
            judge,
            "judge-model",
            events=events,
            instance=job.ref.instance_id,
            arm=job.arm_name,
        )
        if not watching:
            from memh.ui.live import LiveRun

            (run_dir,) = (path for path in runs_root.iterdir() if path.is_dir())
            watching.append(LiveRun(run_dir, Timings.load(runs_root), now=lambda: T0))
        watching[0].refresh()
        assert watching[0].state()["run"]["state"] == "running"

    summary = run(
        config,
        data_root=data_root,
        runs_root=runs_root,
        client=FakeModel(Agent()),
        now=lambda: T0,
        after_job=after_job,
    )

    arms = [RAW, CUR]
    benchmarks = ("locomo", "memtrack")
    with ResultStore(summary.run_dir) as store:
        trust = {arm: trust_table(store, arm) for arm in arms}
        costs = {arm: efficiency_table(store, arm) for arm in arms}
        labels = [row["label"] for row in store.query("SELECT label FROM judgments")]
        failed = store.query("SELECT * FROM attempts WHERE error IS NOT NULL")
    # The run is varied enough to tell the ways of averaging apart.
    assert len(set(labels)) >= 3 and failed
    (summary.run_dir / DB_NAME).rename(tmp_path / "moved.duckdb")

    watcher = watching[0]
    watcher.refresh()
    state = watcher.state()
    from memh.ui.live import LiveRun

    fresh = LiveRun(summary.run_dir, Timings.load(runs_root), now=lambda: T0)
    fresh.refresh()

    def per_benchmark(arm: str, metric: str) -> float | None:
        found = [
            median([row for row in costs[arm] if row.benchmark == name], metric)
            for name in benchmarks
        ]
        numbers = [one for one in found if one is not None]
        return sum(numbers) / len(numbers) if numbers else None

    for arm in arms:
        for metric in ("accuracy", "false_statement_rate"):
            expected = composite(trust[arm], metric)
            assert expected is not None
            assert state["scores"][metric][arm] == pytest.approx(expected), (arm, metric)
        for metric, name in (("tokens", "agent_tokens_total"), ("turns", "turns")):
            expected = per_benchmark(arm, name)
            assert expected is not None
            assert state["scores"][metric][arm] == pytest.approx(expected), (arm, metric)
        for benchmark in benchmarks:
            rows = [row for row in trust[arm] if row.benchmark == benchmark]
            assert lane(state, arm, benchmark)["accuracy"] == pytest.approx(value(rows, "accuracy"))
        for metric, lines in state["lines"].items():
            share, number = lines[arm][-1]
            assert number == pytest.approx(state["scores"][metric][arm]), (arm, metric)
            if metric in ("tokens", "turns"):
                assert share == 1
            else:  # the one answer with an error has no label
                assert 15 / 16 <= share <= 1
    # 5 probes of locomo and 3 units of memtrack, on 2 arms, twice.
    assert state["run"]["answers"] == {"done": 32, "of": 32}
    assert (state["run"]["state"], state["run"]["share"], state["run"]["left_s"]) == (
        "finished",
        1,
        None,
    )
    assert state["now"] is None
    assert [one["state"] for one in state["benchmarks"]] == ["done", "done"]
    assert state["run"]["tokens_per_s"] is None  # the fake model takes no time
    assert fresh.state() == state
    json.dumps(state, allow_nan=False)
    assert not (summary.run_dir / DB_NAME).exists()
