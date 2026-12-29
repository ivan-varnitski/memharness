"""Tests for `memh.ui.local.LocalBackend`: the backend for the runs of this computer.

Runs that go on are folders whose lock the test holds itself; where a process is started, the small
program `FAKE` stands for `memh run`. No model is asked and nothing is downloaded.
`memh.ui.local` is imported where it is used, so that each test fails by itself while it is missing.
"""

import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest

from memh.agent.answer import SUBMIT_ANSWER
from memh.config import RunConfig, load_config
from memh.events import EventLog
from memh.runlock import RunLock, is_running
from memh.schema import Answer, Judgment, Message, Probe, ToolCall, Validation
from memh.scoring.verdict import decide
from memh.sizes import SIZED
from memh.store import (
    DB_NAME,
    Attempt,
    Internalization,
    ResultStore,
    RunMeta,
    UnitKey,
    UnitRecord,
)
from memh.timing import Timings
from memh.trace import TraceWriter
from memh.ui.backend import Refused

T0 = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
RAW, CUR = "folder-raw", "folder-curated"
FIRST = "nightly-20260301T120000"
SECOND = "nightly-20260302T120000"

# What stands for `memh run`: it takes the lock, writes that it started and waits to be stopped.
FAKE = r"""
import json, os, sys, time
from datetime import UTC, datetime
from pathlib import Path

from memh.config import arm_name, load_config
from memh.events import EventLog
from memh.runlock import RunLock, stop_requested
from memh.runner import new_run_id

control = Path(sys.argv[1])
args = sys.argv[2:]
half = control / f"call-{os.getpid()}.half"
half.write_text(json.dumps({"args": args, "pid": os.getpid()}), encoding="utf-8")
half.replace(half.with_suffix(".json"))
config = load_config(Path(args[1]))
runs = Path(args[args.index("--runs-dir") + 1])
runs.mkdir(parents=True, exist_ok=True)
resumed = "--resume-run" in args
if resumed:
    run_id = args[args.index("--resume-run") + 1]
else:
    run_id = new_run_id(config.run_name, datetime.now(UTC))
    (runs / run_id).mkdir()
run_dir = runs / run_id
ends = time.monotonic() + 30
with RunLock(run_dir), EventLog(run_dir) as log:
    time.sleep(0.2)
    arms = [arm_name(arm) for arm in config.arms]
    log.write(
        "run_started",
        run_id=run_id,
        run_name=config.run_name,
        resumed=resumed,
        judging=config.judging,
        repeats=config.repeats,
        concurrency=1,
        agent="agent-model",
        judge="judge-model",
        arms=arms,
        sizes={name: "small" for name in config.benchmarks},
        instances=[
            {
                "benchmark": "locomo",
                "instance": "conv-1",
                "protocol": "trust",
                "sources": 2,
                "probes": [["p1", "temporal"]],
            }
        ],
        jobs=[[0, arm, False] for arm in arms],
    )
    while not stop_requested(run_dir) and not (control / "quit").exists():
        if time.monotonic() > ends:
            break
        time.sleep(0.02)
    outcome = "stopped" if stop_requested(run_dir) else "finished"
    log.write("run_finished", outcome=outcome, errors=0, message=None)
"""


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def alive(pid: int) -> bool:
    if sys.platform == "win32":  # there, signal 0 is Ctrl-C
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True)
        return str(pid).encode() in listed.stdout.split()
    with suppress(ChildProcessError):
        return os.waitpid(pid, os.WNOHANG)[0] == 0
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_until(condition: Callable[[], object], timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "it did not happen in time"
        time.sleep(0.02)


class Fake:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir()
        (folder / "fake_run.py").write_text(FAKE, encoding="utf-8")

    @property
    def command(self) -> list[str]:
        return [sys.executable, str(self.folder / "fake_run.py"), str(self.folder)]

    def calls(self) -> list[dict[str, Any]]:
        found = self.folder.glob("call-*.json")
        return [json.loads(path.read_text(encoding="utf-8")) for path in found]

    def end(self) -> None:
        (self.folder / "quit").touch()
        for call in self.calls():
            deadline = time.monotonic() + 3
            while alive(call["pid"]) and time.monotonic() < deadline:
                time.sleep(0.02)
            if alive(call["pid"]):
                os.kill(call["pid"], getattr(signal, "SIGKILL", signal.SIGTERM))


@pytest.fixture
def fake(tmp_path: Path) -> Iterator[Fake]:
    made = Fake(tmp_path / "fake")
    yield made
    made.end()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The databases that were opened while the test ran."""
    found: list[str] = []
    connect = duckdb.connect

    def spy(database: Any = ":memory:", *args: Any, **options: Any) -> Any:
        found.append(str(database))
        return connect(database, *args, **options)

    monkeypatch.setattr(duckdb, "connect", spy)
    return found


def make_config() -> RunConfig:
    endpoint = {"base_url": "http://model.invalid/v1"}
    return RunConfig.model_validate(
        {
            "run_name": "nightly",
            "models": {
                "agent": endpoint | {"model": "agent-model"},
                "judge": endpoint | {"model": "judge-model"},
            },
            "arms": [
                {"type": "folder", "variant": "raw"},
                {"type": "folder", "variant": "curated"},
            ],
            "benchmarks": {"locomo": {}},
            "repeats": 3,
        }
    )


def backend_of(root: Path, config: RunConfig | None = None, **options: Any) -> Any:
    from memh.ui.local import LocalBackend

    options.setdefault("reachable", lambda endpoint: True)
    return LocalBackend(config, data_root=root.parent / "data", runs_root=root, **options)


def draft(**changes: Any) -> dict[str, Any]:
    made = {
        "name": "from the page",
        "sizes": {"locomo": "small"},
        "arms": [CUR, RAW],
        "repeats": 2,
        "judging": "after",
    }
    return made | changes


# A run folder that the test writes


class Run:
    """`conv-1` with p1 (temporal) and p2 (single-hop) on both folder arms, twice."""

    def __init__(self, root: Path, run_id: str = FIRST) -> None:
        self.root = root
        self.dir = root / run_id
        self.dir.mkdir(parents=True, exist_ok=True)

    def emit(self, kind: str, t: float = 0, **fields: Any) -> None:
        with EventLog(self.dir, now=lambda: at(t)) as log:
            log.write(kind, **fields)

    def start(self, name: str = "nightly") -> None:
        self.emit(
            "run_started",
            run_id=self.dir.name,
            run_name=name,
            resumed=False,
            judging="during",
            repeats=2,
            concurrency=1,
            agent="agent-model",
            judge="judge-model",
            arms=[RAW, CUR],
            sizes={"locomo": "small"},
            instances=[
                {
                    "benchmark": "locomo",
                    "instance": "conv-1",
                    "protocol": "trust",
                    "sources": 2,
                    "probes": [["p1", "temporal"], ["p2", "single-hop"]],
                }
            ],
            jobs=[[0, RAW, False], [0, CUR, False]],
        )

    def unit(
        self,
        kind: str,
        probe: str,
        repeat: int = 0,
        arm: str = RAW,
        t: float = 0,
        **more: Any,
    ) -> None:
        self.emit(
            kind,
            t,
            benchmark="locomo",
            instance="conv-1",
            arm=arm,
            probe=probe,
            repeat=repeat,
            **more,
        )

    def answered(self, probe: str, repeat: int = 0, arm: str = RAW, t: float = 0) -> None:
        self.unit("answered", probe, repeat, arm, t, tokens=100, turns=1, seconds=1.0, error=False)

    def finish(self, outcome: str = "finished", t: float = 50) -> None:
        self.emit("run_finished", t, outcome=outcome, errors=0, message=None)

    def asked(
        self,
        probe: str,
        question: str,
        repeat: int = 0,
        arm: str = RAW,
        *,
        phase: str = "answer",
        instance: str = "conv-1",
        t: float = 0,
    ) -> None:
        """The trace of a question, or of a unit of an environment, answered by one call."""
        context: dict[str, Any] = {
            "benchmark": "locomo",
            "instance_id": instance,
            "arm": arm,
            "repeat": repeat,
        }
        context |= {"probe_id": probe} if phase == "answer" else {"unit": probe, "env_step": 1}
        args = {"status": "answered", "answer": "Riga", "citations": [], "confidence": 0.5}
        call = ToolCall(id="call-1", name=SUBMIT_ANSWER.name, args=args)
        common = context | {"phase": phase, "step": 1, "at": at(t).isoformat()}
        traces = TraceWriter(self.dir / "traces")
        traces.write(
            f"{instance}__{arm}",
            common
            | {
                "kind": "model_call",
                "model": "agent-model",
                "prompt_sha256": "0" * 64,
                "tokens_in": 50,
                "tokens_out": 10,
                "latency_ms": 1000.0,
                "finish_reason": "stop",
                "usage_estimated": False,
                "new_messages": [Message(role="user", content=question).model_dump()],
                "reply": Message(role="assistant", content="", tool_calls=[call]).model_dump(),
            },
        )
        traces.write(
            f"{instance}__{arm}",
            common
            | {
                "kind": "tool_call",
                "tool": call.name,
                "args": args,
                "result_chars": 0,
                "duration_ms": 1.0,
                "is_error": False,
                "source_ids": None,
                "call_id": call.id,
                "result": "",
            },
        )
        traces.close()

    def store(self, *labels: tuple[str, str, int, str, str, str]) -> None:
        """The results: each label is (probe, arm, repeat, label, reason, method)."""
        with ResultStore(self.dir) as store:
            meta = RunMeta(run_id=self.dir.name, created_at=T0, harness_version="0")
            store.begin_run(make_config(), meta)
            probes = [
                Probe(
                    probe_id=probe,
                    instance_id="conv-1",
                    question="?",
                    gold_answers=[f"gold of {probe}", "another"],
                    answer_kind="short",
                    category=category,
                    trust_tags=[],
                )
                for probe, category in (("p1", "temporal"), ("p2", "single-hop"))
            ]
            store.add_instance("locomo", "conv-1", probes, {})
            keys = {(probe, arm, repeat) for probe, arm, repeat, *_ in labels}
            keys |= {("p2", CUR, 1)}  # an answer that nobody judged
            for probe, arm, repeat in sorted(keys):
                for offset in (-1, 0):
                    answer = Answer(status="answered", answer="Riga", confidence=0.5)
                    store.add_attempt(
                        Attempt(
                            probe_id=probe,
                            instance_id="conv-1",
                            benchmark="locomo",
                            arm=arm,
                            repeat=repeat,
                            tta_offset=offset,
                            seed=1,
                            answer=answer,
                        )
                    )
            for probe, arm, repeat, label, reason, method in labels:
                for offset, given, why in (
                    (-1, label, reason),
                    (0, "partial", "of a later probe in time"),
                ):
                    judgment = Judgment.model_validate(
                        {"label": given, "rationale": why, "method": method}
                    )
                    store.add_judgment(UnitKey(probe, arm, repeat, offset), "judge-model", judgment)

    @contextmanager
    def locked(self) -> Iterator[None]:
        with RunLock(self.dir):
            moment = at(-1).timestamp()
            os.utime(self.dir / "run.lock", (moment, moment))
            yield

    def watched(self, now: float = 100) -> Any:
        from memh.ui.live import LiveRun

        live = LiveRun(self.dir, Timings.load(self.root), now=lambda: at(now))
        live.refresh()
        return live


def a_moment() -> None:
    """Longer than the time within which the backend does not look at the files again."""
    time.sleep(0.15)


# Without anything


def test_without_runs_and_without_a_configuration(root: Path) -> None:
    backend = backend_of(root)

    assert backend.models() is None
    assert backend.active() is None
    assert backend.newest() is None
    assert backend.live() is None
    assert backend.now() is None
    assert backend.runs() == []
    assert backend.data() == {}
    state = backend.new()
    assert (state["active"], state["models"]) == (None, None)
    assert state["plan"]["start"]["ok"] is False


def test_the_models_are_those_of_the_configuration(root: Path) -> None:
    asked: list[str] = []

    def reachable(endpoint: Any) -> bool:
        asked.append(endpoint.model)
        return bool(endpoint.model == "agent-model")

    models = backend_of(root, make_config(), reachable=reachable).models()

    assert models == {
        "agent": {"name": "agent-model", "at": "model.invalid", "ok": True},
        "judge": {"name": "judge-model", "at": "model.invalid", "ok": False},
    }
    assert sorted(asked) == ["agent-model", "judge-model"]


def test_the_list_newest_and_active_are_those_of_the_runs(root: Path) -> None:
    first, second = Run(root, FIRST), Run(root, SECOND)
    for one in (first, second):
        one.start()
        one.finish()
        one.store(("p1", RAW, 0, "correct", "yes", "llm"))
    backend = backend_of(root)

    assert [one["id"] for one in backend.runs()] == [SECOND, FIRST]
    assert backend.newest() == SECOND
    with second.locked():
        assert backend.active() == SECOND
        assert backend.newest() == FIRST
        assert backend.new()["active"] == SECOND


def test_the_plan_of_a_draft_knows_of_the_active_run(root: Path) -> None:
    run = Run(root)
    run.start()
    backend = backend_of(root, make_config())

    with run.locked():
        start = backend.plan(draft())["start"]

    assert start == {
        "ok": False,
        "reason": "A run is in progress. Stop it or wait for it to finish.",
    }


# Start, stop and resume


def test_a_run_of_the_page(fake: Fake, root: Path) -> None:
    backend = backend_of(root, make_config(), command=fake.command)

    run_id = backend.start(draft())

    assert backend.active() == run_id
    [call] = fake.calls()
    config = load_config(Path(call["args"][1]))
    assert (config.run_name, config.repeats, config.judging) == ("from the page", 2, "after")
    assert config.stream is True
    assert config.benchmarks == {"locomo": {"size": "small"}}
    assert config.models == make_config().models
    a_moment()
    live = backend.live()
    assert (live["run"]["id"], live["run"]["state"]) == (run_id, "running")
    assert [one["id"] for one in backend.runs()] == [run_id]
    with pytest.raises(Refused):
        backend.start(draft(name="a second one"))
    with pytest.raises(Refused):
        backend.resume(run_id)
    assert len(fake.calls()) == 1

    backend.stop(run_id)

    wait_until(lambda: not is_running(root / run_id))
    a_moment()
    live = backend.live()
    assert (live["run"]["id"], live["run"]["state"]) == (run_id, "stopped")
    assert backend.active() is None
    with pytest.raises(Refused):
        backend.stop(run_id)
    # A server that begins now has seen no active run.
    assert backend_of(root).live() is None


def test_a_run_is_resumed(fake: Fake, root: Path) -> None:
    run = Run(root)
    run.store()
    run.start()
    run.finish("stopped")
    backend = backend_of(root, command=fake.command)

    backend.resume(run.dir.name)

    assert backend.active() == run.dir.name
    [call] = fake.calls()
    assert "--resume-run" in call["args"] and run.dir.name in call["args"]


@pytest.mark.parametrize(
    "changes",
    [
        {"sizes": {"no-such-benchmark": "small"}},
        {"sizes": {"locomo": "huge"}},
        {"arms": ["no-such-arm"]},
        {"repeats": 4},
        {"repeats": "2"},
    ],
)
def test_a_wrong_draft_starts_nothing(fake: Fake, root: Path, changes: dict[str, Any]) -> None:
    backend = backend_of(root, make_config(), command=fake.command)

    with pytest.raises(ValueError):
        backend.start(draft(**changes))

    assert fake.calls() == []


def test_without_a_configuration_nothing_is_started(fake: Fake, root: Path) -> None:
    backend = backend_of(root, command=fake.command)

    with pytest.raises(ValueError) as caught:
        backend.start(draft())

    assert str(caught.value) == "Start memh ui with a run.yaml, which names the models."

    assert fake.calls() == []


def test_two_pages_that_start_at_once_start_one_run(fake: Fake, root: Path) -> None:
    backend = backend_of(root, make_config(), command=fake.command)
    together = threading.Barrier(2)
    started: list[str] = []
    failed: list[BaseException] = []

    def start(name: str) -> None:
        together.wait()
        try:
            started.append(backend.start(draft(name=name)))
        except BaseException as error:
            failed.append(error)

    threads = [threading.Thread(target=start, args=(name,)) for name in ("one", "two")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert len(started) == 1, failed
    assert [type(error) for error in failed] == [Refused]
    assert len(fake.calls()) == 1


# Live


def test_live_and_now_are_those_of_the_active_run(root: Path, opened: list[str]) -> None:
    run = Run(root)
    run.start()
    run.unit("answer_started", "p1", t=10)
    run.asked("p1", "Where is Ann?", t=11)
    backend = backend_of(root, now=lambda: at(100))

    with run.locked():
        expected = run.watched()
        live, now = backend.live(), backend.now()

    assert live == expected.state()
    assert live["run"]["elapsed_s"] == 100
    assert now == expected.trace()
    assert now["steps"][0] == {"kind": "ask", "text": "Where is Ann?"}
    assert opened == []


def test_the_message_of_a_failed_run_holds_no_address(root: Path) -> None:
    run = Run(root)
    run.start()
    said = (
        "ModelError: http://bob:sekret-pass@host.invalid:8000/v1?key=abc123 gave no answer, "
        "and https://carol:other-pass@second.invalid/v1 neither, after 3 tries"
    )
    backend = backend_of(root)

    with run.locked():
        assert backend.live()["run"]["message"] is None
        run.emit("run_finished", 50, outcome="failed", errors=0, message=said)
    a_moment()
    live = backend.live()

    assert live["run"]["state"] == "failed"
    assert live["run"]["message"] == (
        "ModelError: (address) gave no answer, and (address) neither, after 3 tries"
    )
    page = json.dumps(live)
    for part in ("bob", "sekret", "carol", "other-pass", "abc123", "host.invalid", "second."):
        assert part not in page


def test_live_follows_the_run_and_stays_with_it_when_it_ends(root: Path) -> None:
    older = Run(root, FIRST)
    older.start("the older one")
    older.finish()
    run = Run(root, SECOND)
    run.start()
    backend = backend_of(root)
    assert backend.live() is None  # nothing was active while this server ran

    with run.locked():
        a_moment()
        assert backend.live()["run"]["answers"]["done"] == 0
        run.asked("p1", "First?")
        run.answered("p1")
        a_moment()
        assert backend.live()["run"]["answers"]["done"] == 1
        assert backend.now()["steps"][0]["text"] == "First?"
        run.asked("p2", "Second?")
        run.answered("p2")
        run.finish()
    a_moment()

    live = backend.live()
    assert (live["run"]["id"], live["run"]["state"]) == (SECOND, "finished")
    assert live["run"]["answers"]["done"] == 2
    assert backend.now()["steps"][0]["text"] == "Second?"


def test_live_goes_to_the_run_that_is_active(root: Path) -> None:
    first, second = Run(root, FIRST), Run(root, SECOND)
    first.start()
    second.start()
    backend = backend_of(root)

    with second.locked():
        assert backend.live()["run"]["id"] == SECOND
    with first.locked():
        a_moment()
        assert backend.live()["run"]["id"] == FIRST
    a_moment()

    # The one that was active last, not the newest one.
    assert backend.live()["run"]["id"] == FIRST


def test_a_run_that_has_written_nothing_has_no_state(root: Path) -> None:
    run = Run(root)
    (run.dir / "events.jsonl").touch()
    backend = backend_of(root)

    with run.locked():
        assert backend.live() is None
        assert backend.now() is None
        a_moment()
        run.start()
        assert backend.live()["run"]["id"] == FIRST


def test_many_pages_do_not_read_the_files_more_often(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memh.ui.live import LiveRun

    counted = {"refresh": 0, "state": 0, "trace": 0}

    def counting(name: str) -> None:
        original = getattr(LiveRun, name)

        def wrapper(self: Any) -> Any:
            counted[name] += 1
            return original(self)

        monkeypatch.setattr(LiveRun, name, wrapper)

    for name in counted:
        counting(name)
    run = Run(root)
    run.start()
    backend = backend_of(root)

    with run.locked():
        began = time.monotonic()
        for _ in range(100):
            assert backend.live() is not None
            backend.now()
        windows = int((time.monotonic() - began) / 0.1) + 2

    assert 1 <= counted["state"] <= windows
    assert counted["trace"] <= windows
    assert counted["refresh"] <= 2 * windows


def test_the_methods_are_safe_to_call_from_several_threads(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memh.ui.live import LiveRun

    inside: dict[int, list[int]] = {}  # the threads that are in each `LiveRun`
    overlaps: list[str] = []

    def watched(name: str) -> None:
        original = getattr(LiveRun, name, None)
        if original is None:
            return

        def wrapper(self: Any, *args: Any) -> Any:
            holders = inside.setdefault(id(self), [])
            if holders and holders[-1] != threading.get_ident():
                overlaps.append(name)
            holders.append(threading.get_ident())
            try:
                time.sleep(0.003)
                return original(self, *args)
            finally:
                holders.remove(threading.get_ident())

        monkeypatch.setattr(LiveRun, name, wrapper)

    for name in ("refresh", "state", "trace", "question"):
        watched(name)
    ended = Run(root, "older-20260101T000000")
    ended.start()
    ended.asked("p1", "Old?")
    ended.finish()
    run = Run(root, FIRST)
    run.start()
    run.asked("p1", "New?")
    backend = backend_of(root)
    failures: list[BaseException] = []
    over = threading.Event()

    def page() -> None:
        try:
            while not over.is_set():
                assert backend.live()["run"]["id"] == FIRST
                backend.now()
                assert backend.active() == FIRST
                assert len(backend.runs()) == 2
                assert backend.trace(FIRST, "conv-1", RAW, "p1", 0) is not None
                old = backend.trace(ended.dir.name, "conv-1", RAW, "p1", 0)
                assert old["steps"][0]["text"] == "Old?"
        except BaseException as error:
            failures.append(error)

    with run.locked():
        assert backend.live() is not None
        threads = [threading.Thread(target=page) for _ in range(8)]
        for thread in threads:
            thread.start()
        with EventLog(run.dir, now=lambda: at(1)) as log:
            for number in range(30):
                log.write("phase", name="answer" if number % 2 else "judge")
                time.sleep(0.015)
        over.set()
        for thread in threads:
            thread.join(30)

    assert failures == []
    assert overlaps == []


# The trace of a question


def test_the_trace_of_an_unknown_run_is_a_key_error(root: Path) -> None:
    with pytest.raises(KeyError):
        backend_of(root).trace("no-such-run", "conv-1", RAW, "p1", 0)


def test_the_trace_of_the_active_run_and_of_the_last_one(root: Path, opened: list[str]) -> None:
    run = Run(root)
    run.start()
    run.asked("p1", "First?")
    run.answered("p1")
    run.unit("judged", "p1", label="incorrect", cells=None)
    run.asked("p2", "Second?")
    run.answered("p2")
    backend = backend_of(root)

    with run.locked():
        backend.live()
        a_moment()
        for _ in range(2):
            found = backend.trace(FIRST, "conv-1", RAW, "p1", 0)
            assert found == run.watched().question("conv-1", RAW, "p1", 0)
        assert (found["type"], found["position"], found["of"]) == ("Time", 1, 2)
        assert found["steps"][-1]["label"] == "incorrect"
        assert backend.trace(FIRST, "conv-1", RAW, "p9", 0) is None
        run.finish()
    a_moment()
    backend.live()

    found = backend.trace(FIRST, "conv-1", RAW, "p2", 0)
    assert (found["type"], found["position"], found["of"]) == ("One fact", 2, 2)
    assert found["live"] is None
    assert opened == []


@pytest.mark.parametrize(
    ("probe", "arm", "repeat", "label", "reason", "method", "type_name"),
    [
        ("p1", RAW, 0, "correct", "It names Riga.", "llm", "Time"),
        ("p2", RAW, 0, "abstained_bad", "No answer.", "rule", "One fact"),
        ("p1", CUR, 1, "incorrect", "It is Oslo.", "llm", "Time"),
    ],
)
def test_the_trace_of_another_run_is_judged_from_the_store(
    root: Path,
    probe: str,
    arm: str,
    repeat: int,
    label: str,
    reason: str,
    method: str,
    type_name: str,
) -> None:
    from memh.ui.trace import Judged, TraceFiles

    run = Run(root)
    run.start()
    run.asked(probe, "Where?", repeat, arm)
    run.answered(probe, repeat, arm)
    run.finish()
    others = [("p1", RAW, 1, "partial", "another repeat", "llm")]
    run.store((probe, arm, repeat, label, reason, method), *others)

    found = backend_of(root).trace(FIRST, "conv-1", arm, probe, repeat)

    judged = Judged(label, reason, (f"gold of {probe}", "another"), by_rule=method == "rule")
    expected = TraceFiles(run.dir).question("conv-1", arm, probe, repeat, judged=judged)
    assert expected is not None
    assert found == expected | {"type": type_name, "position": None, "of": None, "live": None}
    assert found["steps"][-1]["kind"] == "judge"
    assert found["steps"][-1]["gold"] == [f"gold of {probe}", "another"]


def test_an_answer_without_a_judgment_has_no_judge_step(root: Path) -> None:
    run = Run(root)
    run.start()
    run.asked("p2", "Where?", 1, CUR)
    run.finish("stopped")
    run.store(("p1", RAW, 0, "correct", "yes", "llm"))
    backend = backend_of(root)

    found = backend.trace(FIRST, "conv-1", CUR, "p2", 1)

    assert [step["kind"] for step in found["steps"]] == ["ask", "answer"]
    assert (found["type"], found["live"]) == ("One fact", None)
    # A question without a trace is none.
    assert backend.trace(FIRST, "conv-1", RAW, "p1", 0) is None


def test_a_unit_that_the_store_has_no_probe_of_has_no_type(root: Path) -> None:
    run = Run(root)
    run.start()
    run.asked("day-3", "Do the chores.", phase="env", instance="env-1")
    run.finish()
    run.store()

    found = backend_of(root).trace(FIRST, "env-1", RAW, "day-3", 0)

    assert (found["probe"], found["type"], found["position"], found["of"]) == (
        "day-3",
        None,
        None,
        None,
    )
    assert [step["kind"] for step in found["steps"]] == ["ask", "answer"]


def test_the_trace_of_a_run_without_results_makes_no_database(root: Path) -> None:
    run = Run(root)
    run.start()
    run.asked("p1", "Where?")
    run.finish("stopped")

    found = backend_of(root).trace(FIRST, "conv-1", RAW, "p1", 0)

    assert found["steps"][0] == {"kind": "ask", "text": "Where?"}
    assert found["live"] is None
    assert not (run.dir / DB_NAME).exists()


# Files


def finished(root: Path, run_id: str = FIRST) -> Run:
    run = Run(root, run_id)
    run.start()
    run.finish()
    run.store(("p1", RAW, 0, "correct", "yes", "llm"), ("p1", CUR, 0, "incorrect", "no", "llm"))
    return run


def names_and_contents(content: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return {Path(name).name: archive.read(name) for name in archive.namelist()}


def age(file: Path, than: Path, seconds: float) -> None:
    """Give `file` a time that is `seconds` after that of `than`."""
    moment = than.stat().st_mtime + seconds
    os.utime(file, (moment, moment))


@pytest.mark.parametrize("name", ["report_file", "tables"])
def test_a_report_that_is_older_than_the_results_is_built_anew(root: Path, name: str) -> None:
    run = finished(root)
    report = run.dir / "report.html"
    report.write_text("<p>of before</p>", encoding="utf-8")
    age(report, run.dir / DB_NAME, -100)
    (run.dir / "exports").mkdir()
    (run.dir / "exports" / "stale.csv").write_bytes(b"old\r\n")
    backend = backend_of(root)

    made = getattr(backend, name)(FIRST)

    assert "of before" not in report.read_text(encoding="utf-8")
    assert "<html" in report.read_text(encoding="utf-8")
    assert not (run.dir / "exports" / "stale.csv").exists()
    if name == "tables":
        assert "stale.csv" not in names_and_contents(made)
    built = report.stat().st_mtime_ns
    getattr(backend, name)(FIRST)
    assert report.stat().st_mtime_ns == built  # not every time


@pytest.mark.skipif(sys.platform == "win32", reason="needs a limit on the size of files")
def test_a_report_is_never_half_written(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import resource

    import memh.report.build as build

    run = finished(root)
    report = run.dir / "report.html"
    build.build_report(run.dir)
    report.write_text("<p>the old one, whole</p>", encoding="utf-8")
    before = sorted(path.name for path in run.dir.iterdir())
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    render = build.render_template

    def large_page_on_a_full_disk(template: str, **values: Any) -> str:
        page = render(template, **values) + "x" * 1_000_000
        # From here on no file can grow beyond this, so that the writing fails in the middle.
        resource.setrlimit(resource.RLIMIT_FSIZE, (100_000, limits[1]))
        return str(page)

    monkeypatch.setattr(build, "render_template", large_page_on_a_full_disk)
    # Without this the process would be killed instead of the write failing.
    ignored = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        with pytest.raises(OSError):
            build.build_report(run.dir)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
        signal.signal(signal.SIGXFSZ, ignored)

    assert report.read_text(encoding="utf-8") == "<p>the old one, whole</p>"
    assert sorted(path.name for path in run.dir.iterdir()) == before


def test_the_stored_report_and_its_tables(root: Path) -> None:
    run = finished(root)
    (run.dir / "report.html").write_text("<p>as it was</p>", encoding="utf-8")
    age(run.dir / "report.html", run.dir / DB_NAME, 100)
    exports = run.dir / "exports"
    exports.mkdir()
    (exports / "alpha.csv").write_bytes(b"a,b\r\n1,2\r\n")
    (exports / "beta.csv").write_bytes(b"c\r\n\xc3\xa9\r\n")
    (exports / "notes.txt").write_bytes(b"not a table")
    backend = backend_of(root)

    path = backend.report_file(FIRST)

    assert path.resolve() == (run.dir / "report.html").resolve()
    assert path.read_text(encoding="utf-8") == "<p>as it was</p>"
    assert names_and_contents(backend.tables(FIRST)) == {
        "alpha.csv": b"a,b\r\n1,2\r\n",
        "beta.csv": b"c\r\n\xc3\xa9\r\n",
    }


@pytest.mark.parametrize("first", ["report_file", "tables"])
def test_a_missing_report_is_built_first(root: Path, first: str) -> None:
    run = finished(root)
    backend = backend_of(root)

    made = getattr(backend, first)(FIRST)

    report = run.dir / "report.html"
    assert report.is_file() and "<html" in report.read_text(encoding="utf-8")
    tables = {path.name: path.read_bytes() for path in (run.dir / "exports").glob("*.csv")}
    assert tables
    if first == "tables":
        assert names_and_contents(made) == tables
    else:
        assert made.resolve() == report.resolve()
        assert names_and_contents(backend.tables(FIRST)) == tables


@pytest.mark.parametrize("name", ["report_file", "tables"])
def test_there_are_no_files_of_the_active_run(root: Path, name: str, opened: list[str]) -> None:
    run = finished(root)
    (run.dir / "report.html").write_text("<p>", encoding="utf-8")
    backend = backend_of(root)
    opened.clear()

    with run.locked(), pytest.raises(Refused):
        getattr(backend, name)(FIRST)

    assert opened == []


@pytest.mark.parametrize("name", ["report_file", "tables"])
def test_there_are_no_files_of_an_unknown_run(root: Path, name: str) -> None:
    finished(root)

    with pytest.raises(KeyError):
        getattr(backend_of(root), name)("no-such-run")

    assert not (root / "no-such-run").exists()


# The report in the page


def rich(root: Path, run_id: str = FIRST, *, wrong: str = "p3") -> Run:
    """A finished run that has something for every part of the report; `wrong` is the question
    that the external memory answers wrongly."""
    run = Run(root, run_id)
    run.start()
    run.finish()
    config = make_config().model_dump(mode="json", exclude_unset=True)
    config["arms"].insert(
        0,
        {
            "type": "external",
            "name": "zeta",
            "mcp": "stdio:zeta-mem serve",
            "control": "http://localhost:7801",
        },
    )
    config["benchmarks"] = {"locomo": {"size": "small"}, "pmbench": {"size": "small"}}
    config["repeats"] = 1
    with ResultStore(run.dir) as store:
        meta = RunMeta(
            run_id=run_id, created_at=T0, harness_version="0", notes={"locomo": ["a note"]}
        )
        store.begin_run(RunConfig.model_validate(config), meta)
        for probe in ("p1", "p2", "p3"):
            asked = Probe(
                probe_id=probe,
                instance_id=f"conv-{probe}",
                question=f"Where is {probe}?",
                gold_answers=["Riga"],
                answer_kind="short",
                category="temporal",
                trust_tags=[],
            )
            store.add_instance("locomo", asked.instance_id, [asked], {})
            for arm in ("zeta", RAW, CUR):
                attempt = Attempt(
                    probe_id=probe,
                    instance_id=asked.instance_id,
                    benchmark="locomo",
                    arm=arm,
                    repeat=0,
                    seed=1,
                    answer=Answer(status="answered", answer="Riga", confidence=0.5),
                    tokens_in=90,
                    tokens_out=10,
                    turns=2,
                )
                store.add_attempt(attempt)
                bad = (arm == "zeta") == (probe == wrong)
                label = "incorrect" if bad else "correct"
                judgment = Judgment.model_validate(
                    {"label": label, "rationale": f"why {arm}", "method": "llm"}
                )
                store.add_judgment(attempt.key(), "judge-model", judgment)
        day = Probe(
            probe_id="day",
            instance_id="week",
            question="?",
            gold_answers=["g"],
            answer_kind="short",
            category="day",
            trust_tags=[],
        )
        store.add_instance("pmbench", "week", [day], {})
        unit = Attempt(
            probe_id="day",
            instance_id="week",
            benchmark="pmbench",
            arm=RAW,
            repeat=0,
            seed=1,
            tokens_in=50,
            tokens_out=5,
        )
        counts = {"tp": 2.0, "fp": 1.0, "fn": 0.0}
        scores = counts | {f"memory_{name}": value for name, value in counts.items()}
        store.add_units([UnitRecord(unit, scores, (), (), ())])
        reading = Internalization(
            benchmark="locomo",
            instance_id="conv-p1",
            arm=CUR,
            position=1,
            tokens_in=700,
            tokens_out=70,
            wall_ms=2000,
            quiesce_ms=0,
            pending=0,
            snapshot_path="",
        )
        store.add_internalization(reading)
        store.set_judge_validations(
            [Validation(benchmark="locomo", judge_model="judge-model", status="passed")]
        )
        decide(store, RunConfig.model_validate(config))
    return run


def real_summary(run: Run, compare: Run | None = None) -> dict[str, Any]:
    """The summary from the stores themselves; opening them can change them."""
    from memh.report.results import open_results
    from memh.report.summary import summary

    with open_results(run.dir, None if compare is None else compare.dir) as (store, ctx):
        return summary(store, ctx)


def placeless(found: dict[str, Any]) -> dict[str, Any]:
    """A summary without the folder of its run."""
    return found | {"run": {name: value for name, value in found["run"].items() if name != "at"}}


def contents(run: Run, *, built: bool = True) -> dict[str, bytes]:
    """Every file of a run, without the report and its tables if `built` is false."""
    found = {}
    for path in sorted(run.dir.rglob("*")):
        name = path.relative_to(run.dir).as_posix()
        if path.is_file() and (built or not (name == "report.html" or name.startswith("exports/"))):
            found[name] = path.read_bytes()
    return found


def old_schema(run: Run) -> None:
    """Take out of the database what a later version added."""
    with duckdb.connect(str(run.dir / DB_NAME)) as database:
        database.execute("ALTER TABLE model_calls DROP COLUMN purpose")
        database.execute("DROP TABLE human_labels")
    # A report that is newer than the database, so that none has to be built.
    age(run.dir / "report.html", run.dir / DB_NAME, 100)


@pytest.fixture
def worked(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry for every summary that is worked out for the page; each takes a moment.

    That of the stored report, which `build_report` makes, does not count.
    """
    import memh.ui.reports as module

    found: list[int] = []
    original = module.summary

    def counting(*args: Any, **options: Any) -> Any:
        found.append(1)
        time.sleep(0.2)
        return original(*args, **options)

    monkeypatch.setattr(module, "summary", counting)
    return found


@pytest.mark.parametrize("compared", [False, True])
def test_the_report_of_the_page_is_the_summary_of_the_store(root: Path, compared: bool) -> None:
    run = rich(root)
    other = rich(root, SECOND, wrong="p1") if compared else None

    found = backend_of(root).report(FIRST, SECOND if compared else None)

    json.dumps(found, allow_nan=False)
    assert placeless(found) == placeless(real_summary(run, other))
    assert found["run"]["id"] == FIRST
    assert found["verdicts"] and found["judge"] and found["disagreements"]["count"]
    assert (found["compare"] is not None) == compared


def test_a_report_of_the_page_builds_the_missing_report_first(root: Path) -> None:
    from memh.report.export import page_tables

    run, other = rich(root), rich(root, SECOND, wrong="p1")
    before, others = contents(run, built=False), contents(other)

    found = backend_of(root).report(FIRST, SECOND)

    page = (run.dir / "report.html").read_text(encoding="utf-8")
    assert [one["rows"] for one in found["tables"]] == [one.rows for one in page_tables(page)]
    assert found["tables"]
    # The stored report compares with no other run.
    assert "compare" not in {one["section"] for one in found["tables"]}
    assert list((run.dir / "exports").glob("*.csv"))
    assert contents(run, built=False) == before
    assert contents(other) == others  # no report of its own


OLD_PAGE = '<section id="mine"><table><caption>Kept</caption><tr><td>7</td></tr></table></section>'
KEPT_TABLES = [{"section": "mine", "caption": "Kept", "rows": [["7"]]}]


@pytest.mark.parametrize(("seconds", "kept"), [(100, True), (-100, False)])
def test_a_report_of_the_page_builds_only_an_old_report(
    root: Path, seconds: float, kept: bool
) -> None:
    run = rich(root)
    report = run.dir / "report.html"
    report.write_text(OLD_PAGE, encoding="utf-8")
    age(report, run.dir / DB_NAME, seconds)

    found = backend_of(root).report(FIRST, None)

    assert (found["tables"] == KEPT_TABLES) == kept
    assert (report.read_text(encoding="utf-8") == OLD_PAGE) == kept


def test_a_report_of_the_page_changes_no_file_of_an_older_database(root: Path) -> None:
    run, other = rich(root), rich(root, SECOND, wrong="p1")
    for one in (run, other):
        (one.dir / "report.html").write_text(OLD_PAGE, encoding="utf-8")
        old_schema(one)
    before, others = contents(run), contents(other)

    found = backend_of(root).report(FIRST, SECOND)

    assert found["tables"] == KEPT_TABLES
    assert found["compare"]["run"] == SECOND
    assert contents(run) == before
    assert contents(other) == others


@pytest.mark.parametrize(
    ("run_id", "compare"),
    [("no-such-run", None), (FIRST, "no-such-run"), ("..", None), (FIRST, f"../runs/{SECOND}")],
)
def test_there_is_no_report_of_an_unknown_run(root: Path, run_id: str, compare: str | None) -> None:
    rich(root)
    rich(root, SECOND)

    with pytest.raises(KeyError):
        backend_of(root).report(run_id, compare)

    assert not (root / "no-such-run").exists()


def test_a_run_is_not_compared_with_itself_in_the_page(root: Path) -> None:
    rich(root)

    with pytest.raises(ValueError):
        backend_of(root).report(FIRST, FIRST)


@pytest.mark.parametrize("busy", [FIRST, SECOND])
def test_there_is_no_report_while_one_of_the_runs_goes_on(
    root: Path, busy: str, opened: list[str]
) -> None:
    from memh.ui.results import IN_USE

    runs = {FIRST: rich(root), SECOND: rich(root, SECOND, wrong="p1")}
    backend = backend_of(root)
    backend.report(FIRST, SECOND)  # which is kept, and must not be given now
    opened.clear()

    with runs[busy].locked(), pytest.raises(Refused) as caught:
        backend.report(FIRST, SECOND)

    assert str(caught.value) == IN_USE
    assert str(runs[busy].dir / DB_NAME) not in opened


@pytest.mark.parametrize("empty", [FIRST, SECOND])
def test_there_is_no_report_of_a_run_without_results(root: Path, empty: str) -> None:
    other = SECOND if empty == FIRST else FIRST
    rich(root, other)
    run = Run(root, empty)
    run.start()
    run.finish("stopped")

    with pytest.raises(Refused) as caught:
        backend_of(root).report(FIRST, SECOND)

    assert str(caught.value) == "This run has no results yet."
    assert not (run.dir / DB_NAME).exists()


SECRET = "http://bob:sekret-pass@host.invalid/v1"


def quoting_nothing(error: Refused, root: Path) -> None:
    said = str(error)
    assert said and "\n" not in said
    assert said != "Reports come later."
    for part in (str(root.parent), "sekret", "bob", "://", "agent-model", "Riga"):
        assert part not in said, said


def damage(run: Run, how: str) -> None:
    if how == "bytes":
        (run.dir / DB_NAME).write_bytes(b"this is no database")
        return
    with duckdb.connect(str(run.dir / DB_NAME)) as database:
        if how == "configuration":
            broken = json.dumps({"run_name": SECRET, "arms": "agent-model"})
            database.execute("UPDATE runs SET config = ?", [broken])
        elif how == "answer":
            database.execute("UPDATE attempts SET answer_json = ?", [f"Riga {SECRET}"])
        else:
            database.execute("DELETE FROM runs")


@pytest.mark.parametrize("victim", [FIRST, SECOND])
@pytest.mark.parametrize("how", ["bytes", "configuration", "answer", "no run"])
def test_a_report_that_fails_is_refused_without_quoting_anything(
    root: Path, victim: str, how: str
) -> None:
    runs = {FIRST: rich(root), SECOND: rich(root, SECOND, wrong="p1")}
    damage(runs[victim], how)
    # A report that is up to date, so that reading the results is what fails.
    for run in runs.values():
        (run.dir / "report.html").write_text(OLD_PAGE, encoding="utf-8")
        age(run.dir / "report.html", run.dir / DB_NAME, 100)

    with pytest.raises(Refused) as caught:
        backend_of(root).report(FIRST, SECOND)

    quoting_nothing(caught.value, root)


def test_a_report_that_cannot_be_built_is_refused_in_one_line(root: Path) -> None:
    run = rich(root)
    (run.dir / "exports").write_text("a file where the folder belongs", encoding="utf-8")

    with pytest.raises(Refused) as caught:
        backend_of(root).report(FIRST, None)

    quoting_nothing(caught.value, root)


@pytest.mark.parametrize("asked_by", ["tables", "report_file", "report"])
def test_a_report_without_its_tables_is_built_again(root: Path, asked_by: str) -> None:
    run = rich(root)
    report = run.dir / "report.html"
    report.write_text(OLD_PAGE, encoding="utf-8")
    age(report, run.dir / DB_NAME, -100)
    exports = run.dir / "exports"
    exports.write_text("a file where the folder belongs", encoding="utf-8")
    backend = backend_of(root)
    arguments = (FIRST, None) if asked_by == "report" else (FIRST,)

    with pytest.raises(Refused):
        getattr(backend, asked_by)(*arguments)
    assert report.read_text(encoding="utf-8") == OLD_PAGE
    exports.unlink()
    getattr(backend, asked_by)(*arguments)

    assert report.read_text(encoding="utf-8") != OLD_PAGE
    assert list(exports.glob("*.csv"))


def judge_anew(run: Run) -> None:
    """Make every label of the external memory wrong."""
    with ResultStore(run.dir) as store:
        judgment = Judgment.model_validate(
            {"label": "incorrect", "rationale": "no", "method": "llm"}
        )
        for probe in ("p1", "p2", "p3"):
            store.add_judgment(UnitKey(probe, "zeta", 0, -1), "judge-model", judgment)


def test_a_report_of_the_page_is_kept_until_something_changes(
    root: Path, worked: list[int]
) -> None:
    run, other = rich(root), rich(root, SECOND, wrong="p1")
    backend = backend_of(root)

    first = backend.report(FIRST, None)
    assert backend.report(FIRST, None) == first
    assert len(worked) == 1

    judge_anew(run)
    second = backend.report(FIRST, None)
    assert len(worked) == 2
    assert second["numbers"]["accuracy"]["zeta"]["value"] == 0

    report = run.dir / "report.html"
    report.write_text(OLD_PAGE, encoding="utf-8")
    age(report, run.dir / DB_NAME, 200)
    assert backend.report(FIRST, None)["tables"] == KEPT_TABLES
    assert len(worked) == 3

    both = backend.report(FIRST, SECOND)
    assert backend.report(FIRST, SECOND) == both
    assert len(worked) == 4
    # Two of three were right for the compared run, and now none is.
    assert both["compare"]["numbers"]["accuracy"]["zeta"]["value"] == pytest.approx(2 / 3)
    judge_anew(other)
    changed = backend.report(FIRST, SECOND)
    assert len(worked) == 5
    assert changed["compare"]["numbers"]["accuracy"]["zeta"]["value"] == 0


def in_threads(*calls: Callable[[], Any]) -> list[Any]:
    """What each call returns, all made at once; fails if one of them never ends."""
    together = threading.Barrier(len(calls))
    found: list[Any] = [None] * len(calls)
    failed: list[BaseException] = []

    def make(index: int) -> None:
        together.wait()
        try:
            found[index] = calls[index]()
        except BaseException as error:
            failed.append(error)

    threads = [
        threading.Thread(target=make, args=(index,), daemon=True) for index in range(len(calls))
    ]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 30
    for thread in threads:
        thread.join(max(0, deadline - time.monotonic()))
    assert not any(thread.is_alive() for thread in threads), "a report blocks for good"
    assert failed == []
    return found


def test_pages_that_ask_at_once_get_one_report_worked_out_once(
    root: Path, worked: list[int]
) -> None:
    rich(root)
    backend = backend_of(root)

    found = in_threads(*[lambda: backend.report(FIRST, None)] * 8)

    assert len(worked) == 1
    assert all(one == found[0] for one in found)


def test_two_runs_compared_both_ways_at_once_do_not_block(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memh.ui.runs import Runs

    rich(root)
    rich(root, SECOND, wrong="p1")
    at_rest = Runs.at_rest

    @contextmanager
    def slow(self: Any, run: str) -> Iterator[Path]:
        with at_rest(self, run) as run_dir:
            time.sleep(0.2)  # so that each holds one run when it asks for the other
            yield run_dir

    monkeypatch.setattr(Runs, "at_rest", slow)
    backend = backend_of(root)

    one, two = in_threads(
        lambda: backend.report(FIRST, SECOND), lambda: backend.report(SECOND, FIRST)
    )

    assert (one["run"]["id"], one["compare"]["run"]) == (FIRST, SECOND)
    assert (two["run"]["id"], two["compare"]["run"]) == (SECOND, FIRST)


def test_live_and_now_answer_while_a_report_is_worked_out(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import memh.report.summary as module

    rich(root)
    going = Run(root, "nightly-20260303T120000")
    going.start()
    going.unit("answer_started", "p1", t=1)
    going.asked("p1", "Still there?", t=2)
    working, go_on = threading.Event(), threading.Event()
    original = module.disagreements

    def held(*args: Any, **options: Any) -> Any:
        working.set()
        assert go_on.wait(20), "live() or now() waited for the report"
        return original(*args, **options)

    monkeypatch.setattr(module, "disagreements", held)
    backend = backend_of(root)
    failed: list[BaseException] = []

    def report() -> None:
        try:
            backend.report(FIRST, None)
        except BaseException as error:
            failed.append(error)

    with going.locked():
        worker = threading.Thread(target=report, daemon=True)
        worker.start()
        try:
            wait_until(lambda: working.is_set() or failed)
            assert failed == []
            live, now = in_threads(backend.live, backend.now)
            assert not go_on.is_set() and worker.is_alive()
        finally:
            go_on.set()
        worker.join(30)

    assert live["run"]["state"] == "running"
    assert now["steps"][0]["text"] == "Still there?"
    assert failed == []


def test_the_file_for_memh_run_keeps_the_command_that_the_page_cuts(fake: Fake, root: Path) -> None:
    command = "stdio:zeta-mem serve --api-key sekret-key-123"
    values = make_config().model_dump(mode="json", exclude_unset=True)
    values["arms"].append(
        {
            "type": "external",
            "name": "zeta",
            "mcp": command,
            "control": "http://localhost:7801",
        }
    )
    backend = backend_of(root, RunConfig.model_validate(values), command=fake.command)
    chosen = draft(arms=["zeta", RAW])

    shown = backend.plan(chosen)["yaml"]
    run_id = backend.start(chosen)

    assert "sekret" not in shown and "--api-key" not in shown
    [call] = fake.calls()
    written = load_config(Path(call["args"][1]))
    assert [one.mcp for one in written.arms if one.type == "external"] == [command]
    backend.stop(run_id)
    wait_until(lambda: not is_running(root / run_id))


# Downloads


def test_downloads_are_those_of_the_data_part(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from memh.ui.data import Downloads

    calls: list[tuple[str, str]] = []
    states = {"locomo": {"state": "running", "error": None}}
    refusals = {
        "nothing": KeyError("nothing"),
        "custom": Refused("The own suites are not downloaded. Run memh gen once."),
        "locomo": ValueError("unknown size"),
    }

    def start(self: Any, benchmark: str, size: str) -> None:
        if size == "bad":
            raise refusals[benchmark]
        calls.append((benchmark, size))

    monkeypatch.setattr(Downloads, "start", start)
    monkeypatch.setattr(Downloads, "state", lambda self: states)
    backend = backend_of(root)

    backend.fetch("locomo", "small")
    backend.fetch("beam", "large")

    assert calls == [("locomo", "small"), ("beam", "large")]
    assert backend.data() == states
    for benchmark, refusal in refusals.items():
        with pytest.raises(type(refusal)) as caught:
            backend.fetch(benchmark, "bad")
        assert caught.value is refusal


def test_a_download_gets_the_options_of_the_configuration(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memh.ui.data import Downloads

    asked: list[dict[str, Any]] = []
    came = threading.Event()

    def fetch(adapter: Any, data_root: Path, opts: dict[str, Any], client: Any = None) -> list[Any]:
        asked.append(opts)
        came.set()
        return []

    original = Downloads.__init__

    def init(self: Any, *args: Any, **options: Any) -> None:
        original(self, *args, **(options | {"fetch": fetch}))

    monkeypatch.setattr(Downloads, "__init__", init)
    values = make_config().model_dump(mode="json", exclude_unset=True)
    values["benchmarks"] = {"locomo": {"protocols": ["trust"]}}
    backend = backend_of(root, RunConfig.model_validate(values))

    backend.fetch("locomo", "small")

    assert came.wait(10)
    assert asked == [SIZED["locomo"].plans["small"].options | {"protocols": ["trust"]}]
