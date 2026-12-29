"""Tests for `memh.ui.live.LiveRun.question`: the trace of any question of the plan.

The event files are written with `EventLog`, and the traces with `TraceWriter` in the form that
`memh.trace.Recorder` writes them.
"""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest

from memh.agent.answer import SUBMIT_ANSWER
from memh.events import EventLog
from memh.runlock import RunLock
from memh.schema import Message, ToolCall
from memh.store import DB_NAME
from memh.timing import Timings
from memh.trace import TraceWriter

T0 = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
RAW, CUR = "folder-raw", "folder-curated"


def iso(seconds: float) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat()


class Run:
    """A run with `conv-1` (p1 temporal, p2 single-hop, p3 temporal), `conv-2` (q1, q2) and an
    environment `env-1` (u1, u2), on both folder arms."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dir = root / "nightly-20260301T120000"
        self.dir.mkdir(parents=True)
        self.time = 0.0
        self.log = EventLog(self.dir, now=lambda: T0 + timedelta(seconds=self.time))
        self.traces = TraceWriter(self.dir / "traces")

    def emit(self, kind: str, *, t: float | None = None, **fields: Any) -> None:
        if t is not None:
            self.time = t
        self.log.write(kind, **fields)

    def start(self, repeats: int = 1) -> None:
        def one(benchmark: str, name: str, probes: list[tuple[str, str]]) -> dict[str, Any]:
            return {
                "benchmark": benchmark,
                "instance": name,
                "protocol": "trust",
                "sources": 2,
                "probes": [list(probe) for probe in probes],
            }

        instances = [
            one("locomo", "conv-1", [("p1", "temporal"), ("p2", "single-hop"), ("p3", "temporal")]),
            one("locomo", "conv-2", [("q1", "temporal"), ("q2", "temporal")]),
            one("memtrack", "env-1", [("u1", "question"), ("u2", "question")]),
        ]
        self.emit(
            "run_started",
            run_id=self.dir.name,
            run_name="nightly",
            resumed=False,
            judging="during",
            repeats=repeats,
            concurrency=2,
            agent="agent-model",
            judge="judge-model",
            arms=[RAW, CUR],
            sizes={"locomo": "small", "memtrack": "small"},
            instances=instances,
            jobs=[[index, arm, False] for index in range(3) for arm in (RAW, CUR)],
        )
        self.emit("phase", name="answer")

    def unit(
        self,
        kind: str,
        probe: str,
        repeat: int = 0,
        *,
        arm: str = RAW,
        instance: str = "conv-1",
        t: float | None = None,
        **more: Any,
    ) -> None:
        benchmark = "memtrack" if instance == "env-1" else "locomo"
        self.emit(
            kind,
            t=t,
            benchmark=benchmark,
            instance=instance,
            arm=arm,
            probe=probe,
            repeat=repeat,
            **more,
        )

    def answered(self, probe: str, repeat: int = 0, **where: Any) -> None:
        self.unit("answered", probe, repeat, tokens=100, turns=1, seconds=1.0, error=False, **where)

    def judged(self, probe: str, label: str, repeat: int = 0, **where: Any) -> None:
        cells = {"accuracy": [1, 1], "false_statement_rate": [0, 1]}
        self.unit("judged", probe, repeat, label=label, cells=cells, **where)

    def record(
        self,
        stream: str,
        context: dict[str, Any],
        phase: str,
        t: float,
        kind: str,
        **fields: Any,
    ) -> None:
        record = context | {"kind": kind, "phase": phase, "step": 1, "at": iso(t)} | fields
        self.traces.write(stream, record)

    def model_call(
        self,
        stream: str,
        context: dict[str, Any],
        phase: str,
        t: float,
        reply: Message,
        new: list[Message],
    ) -> None:
        self.record(
            stream,
            context,
            phase,
            t,
            "model_call",
            model="agent-model",
            prompt_sha256="0" * 64,
            tokens_in=50,
            tokens_out=10,
            latency_ms=1000.0,
            finish_reason="stop",
            usage_estimated=False,
            new_messages=[message.model_dump() for message in new],
            reply=reply.model_dump(),
        )

    def asked(
        self,
        probe: str,
        question: str,
        repeat: int = 0,
        *,
        arm: str = RAW,
        instance: str = "conv-1",
        t: float = 0,
    ) -> None:
        """The trace of a question that one call of the model answered."""
        stream = f"{instance}__{arm}"
        context = {
            "benchmark": "locomo",
            "instance_id": instance,
            "arm": arm,
            "probe_id": probe,
            "repeat": repeat,
        }
        args = {"status": "answered", "answer": "Riga", "citations": [], "confidence": 0.5}
        call = ToolCall(id="call-1", name=SUBMIT_ANSWER.name, args=args)
        self.model_call(
            stream,
            context,
            "answer",
            t,
            Message(role="assistant", content="", tool_calls=[call]),
            [Message(role="user", content=question)],
        )
        self.record(
            stream,
            context,
            "answer",
            t,
            "tool_call",
            tool=call.name,
            args=args,
            result_chars=0,
            duration_ms=1.0,
            is_error=False,
            source_ids=None,
            call_id=call.id,
            result="",
        )

    def graded(self, probe: str, why: str, t: float) -> None:
        context = {
            "benchmark": "locomo",
            "instance_id": "conv-1",
            "arm": RAW,
            "probe_id": probe,
            "repeat": 0,
            "tta_offset": -1,
        }
        message = {"question": "Where?", "gold_answers": ["Riga"], "answer": "Riga"}
        self.model_call(
            f"judge__conv-1__{RAW}",
            context,
            "judge",
            t,
            Message(role="assistant", content=json.dumps({"label": "partial", "rationale": why})),
            [Message(role="user", content=json.dumps(message))],
        )

    def live_file(self, probe: str, text: str, since: float) -> None:
        entry = {
            "instance": "conv-1",
            "arm": RAW,
            "probe": probe,
            "source": None,
            "doing": "write",
            "tool": None,
            "text": text,
            "since": iso(since),
        }
        content = json.dumps({"jobs": [entry]})
        (self.dir / "live.json").write_text(content, encoding="utf-8")

    @contextmanager
    def locked(self) -> Iterator[None]:
        with RunLock(self.dir):
            # Before the first event: the process has written all that there is.
            moment = T0.timestamp() - 1
            os.utime(self.dir / "run.lock", (moment, moment))
            yield

    def watch(self) -> Any:
        from memh.ui.live import LiveRun

        return LiveRun(self.dir, Timings.load(self.root), now=lambda: T0 + timedelta(seconds=90))


@pytest.fixture
def made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Run]:
    def refuse(*args: Any, **options: Any) -> Any:
        raise AssertionError("the database must never be opened")

    monkeypatch.setattr(duckdb, "connect", refuse)
    one = Run(tmp_path / "runs")
    yield one
    one.log.close()
    assert not (one.dir / DB_NAME).exists()


def question(live: Any, *unit: Any) -> dict[str, Any]:
    found = live.question(*unit)
    assert found is not None
    json.dumps(found, allow_nan=False)
    return dict(found)


def test_before_the_run_starts_there_is_no_question(made: Run) -> None:
    live = made.watch()
    live.refresh()

    assert live.question("conv-1", RAW, "p1", 0) is None


@pytest.mark.parametrize(
    ("instance", "arm", "probe", "repeat"),
    [
        ("conv-9", RAW, "p1", 0),
        ("conv-1", "folder-other", "p1", 0),
        ("conv-1", RAW, "p9", 0),
        ("conv-1", RAW, "q1", 0),
        ("conv-2", RAW, "p1", 0),
        ("conv-1", RAW, "p1", 2),
        ("conv-1", RAW, "p1", -1),
    ],
)
def test_a_question_that_is_not_planned_is_none(
    made: Run, instance: str, arm: str, probe: str, repeat: int
) -> None:
    made.start(repeats=2)
    # A trace of it does not make it one of the plan.
    made.asked(probe, "Who?", repeat, arm=arm, instance=instance)
    live = made.watch()
    live.refresh()

    assert live.question(instance, arm, probe, repeat) is None


def test_an_earlier_question_is_as_it_was_when_it_was_the_last(made: Run) -> None:
    made.start()
    live = made.watch()
    with made.locked():
        made.unit("answer_started", "p1")
        made.asked("p1", "Where is Ann?")
        made.answered("p1")
        made.judged("p1", "incorrect")
        live.refresh()
        when_last = live.trace()

        made.unit("answer_started", "p2")
        made.asked("p2", "Who has the key?")
        live.refresh()
        first = question(live, "conv-1", RAW, "p1", 0)

    assert first == when_last
    assert (first["kind"], first["benchmark"]) == ("question", "locomo")
    assert (first["instance"], first["arm"], first["probe"]) == ("conv-1", RAW, "p1")
    assert (first["repeat"], first["source"], first["live"]) == (0, None, None)
    assert (first["type"], first["position"], first["of"]) == ("Time", 1, 5)
    assert first["steps"][0] == {"kind": "ask", "text": "Where is Ann?"}
    assert [step["kind"] for step in first["steps"]] == ["ask", "answer", "judge"]
    judge = first["steps"][-1]
    assert (judge["label"], judge["by_rule"]) == ("incorrect", True)


def test_the_judgment_of_the_trace_wins_over_the_events(made: Run) -> None:
    made.start()
    made.asked("p2", "Who?")
    made.answered("p2")
    made.graded("p2", "Almost.", t=3)
    made.judged("p2", "correct")
    made.asked("p3", "When?")
    made.answered("p3")
    live = made.watch()
    live.refresh()

    second = question(live, "conv-1", RAW, "p2", 0)

    judge = second["steps"][-1]
    assert (judge["label"], judge["why"], judge["by_rule"]) == ("partial", "Almost.", False)
    assert judge["gold"] == ["Riga"]
    assert (second["type"], second["position"], second["of"]) == ("One fact", 2, 5)
    # Without a label yet there is no step of the judge.
    third = question(live, "conv-1", RAW, "p3", 0)
    assert [step["kind"] for step in third["steps"]] == ["ask", "answer"]
    assert third["live"] is None


def test_each_arm_instance_and_repeat_has_its_own_question(made: Run) -> None:
    made.start(repeats=2)
    made.asked("p1", "Raw, first time")
    made.asked("p1", "Raw, second time", 1)
    made.asked("p1", "Curated", arm=CUR)
    made.asked("q2", "Of the second talk", arm=CUR, instance="conv-2")
    live = made.watch()
    live.refresh()

    for unit, text, position in (
        (("conv-1", RAW, "p1", 0), "Raw, first time", 1),
        (("conv-1", RAW, "p1", 1), "Raw, second time", 1),
        (("conv-1", CUR, "p1", 0), "Curated", 1),
        (("conv-2", CUR, "q2", 0), "Of the second talk", 5),
    ):
        found = question(live, *unit)
        assert (found["instance"], found["arm"], found["probe"], found["repeat"]) == unit
        assert found["steps"][0]["text"] == text
        assert (found["position"], found["of"]) == (position, 5)


def test_a_question_that_nobody_has_begun_has_no_steps(made: Run) -> None:
    made.start()
    live = made.watch()
    live.refresh()

    found = question(live, "env-1", CUR, "u2", 0)

    assert (found["kind"], found["benchmark"], found["probe"]) == ("question", "memtrack", "u2")
    assert (found["steps"], found["live"]) == ([], None)
    assert (found["position"], found["of"]) == (2, 2)


def test_the_question_that_goes_on_now_is_that_of_trace(made: Run) -> None:
    made.start()
    live = made.watch()
    with made.locked():
        made.asked("p1", "Before")
        made.answered("p1")
        made.unit("answer_started", "p2", t=5)
        made.asked("p2", "Now", t=6)
        made.live_file("p2", "In Ri", 7)
        live.refresh()

        now = question(live, "conv-1", RAW, "p2", 0)
        assert now == live.trace()
        assert now["live"] == {"doing": "write", "tool": None, "text": "In Ri", "since": iso(7)}
        assert (now["position"], now["of"]) == (2, 5)
        state = live.state()

        other = question(live, "conv-1", RAW, "p1", 0)
        assert (other["probe"], other["live"]) == ("p1", None)
        assert other["steps"][0]["text"] == "Before"
        # Asking about another question changes nothing of what is shown.
        assert live.trace() == now
        assert live.state() == state


def test_a_run_that_has_ended_has_no_live_question(made: Run) -> None:
    made.start()
    made.unit("answer_started", "p1")
    made.asked("p1", "Where?")
    made.live_file("p1", "In", 2)
    live = made.watch()
    live.refresh()  # nobody holds the lock

    found = question(live, "conv-1", RAW, "p1", 0)

    assert found["live"] is None
    assert found["steps"][0] == {"kind": "ask", "text": "Where?"}
