"""ExternalMemory: an MCP client and the control plane joined into one memory system."""

import contextlib
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from memh.memory.base import MemoryClosedError, MemorySystem, RunContext
from memh.memory.control import ControlError
from memh.memory.external import ExternalMemory
from memh.memory.mcp_client import McpConnection, McpError
from memh.memory.stub import StubEngine, StubMemory, StubServer
from memh.memory.stub.mcp import StubMcpServer
from memh.schema import Message, QuiesceStatus, Scope, StepContext

FAKE = Path(__file__).with_name("fake_mcp_server.py")
CTX = RunContext(run_id="run-9", arm="brain")
STEP = StepContext(phase="answer", step=1, messages=[Message(role="user", content="plum?")])
SAFE = re.compile(r"[A-Za-z0-9._-]+")


def bounded(action: Callable[[], Any], timeout_s: float = 15.0) -> Any:
    """Run ``action`` in a thread and fail, rather than hang, if it does not return."""
    outcome: list[tuple[bool, Any]] = []

    def run() -> None:
        try:
            outcome.append((True, action()))
        except BaseException as error:  # handed to the test thread
            outcome.append((False, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    assert not thread.is_alive(), "the call did not return in time"
    succeeded, value = outcome[0]
    if not succeeded:
        raise value
    return value


def fake(record: Path, *modes: str) -> str:
    return "stdio:" + shlex.join([sys.executable, "-S", str(FAKE), str(record), *modes])


def stub_stdio(control_url: str) -> str:
    command = [sys.executable, "-m", "memh.memory.stub.mcp", "--control", control_url]
    return "stdio:" + shlex.join(command)


def running(pid: int) -> bool:
    if sys.platform == "win32":  # there, signal 0 is Ctrl-C
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True)
        return str(pid).encode() in listed.stdout.split()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def pids(record: Path) -> list[int]:
    if not (record / "pids").exists():
        return []
    return [int(line) for line in (record / "pids").read_text().split()]


def dead_url() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


class Spy(StubEngine):
    """Records what the control plane is asked and can be made to fail closing."""

    def __init__(self) -> None:
        super().__init__()
        self.opened: list[tuple[RunContext, str, Scope | None]] = []
        self.sessions: list[str] = []
        self.closed: list[str] = []
        self.asked: list[tuple[Any, ...]] = []
        self.on_close: Callable[[], None] = lambda: None
        self.close_fails = False

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> str:
        session_id = super().open(ctx, instance_id, scope)
        self.opened.append((ctx, instance_id, scope))
        self.sessions.append(session_id)
        return session_id

    def prompt_section(self) -> str:
        return "Zorvex: remember, then recall."

    def quiesce(self, session_id: str, timeout_s: float) -> QuiesceStatus:
        self.asked.append(("quiesce", session_id, timeout_s))
        return super().quiesce(session_id, timeout_s)

    def restore(self, session_id: str, path: Path, pause_background: bool = False) -> None:
        self.asked.append(("restore", session_id, path, pause_background))
        super().restore(session_id, path, pause_background)

    def close(self, session_id: str) -> None:
        self.on_close()
        self.closed.append(session_id)
        super().close(session_id)
        if self.close_fails:
            raise ValueError("closing went wrong")


@pytest.fixture
def engine() -> Iterator[Spy]:
    made = Spy()
    yield made
    made.release()
    made.on_close = lambda: None
    made.close_fails = False
    made.shutdown()


@pytest.fixture
def control(engine: Spy) -> Iterator[str]:
    with StubServer(engine) as server:
        yield server.url


@pytest.fixture
def mcp_url(engine: Spy) -> Iterator[str]:
    server = StubMcpServer(engine)
    server.start()
    yield server.url
    bounded(server.close)


Make = Callable[..., ExternalMemory]


@pytest.fixture
def make(control: str) -> Iterator[Make]:
    """Make memories that are closed after the test."""
    made: list[ExternalMemory] = []

    def build(mcp: str, name: str = "brain", **options: Any) -> ExternalMemory:
        memory = ExternalMemory(name, mcp, options.pop("control", control), **options)
        made.append(memory)
        return memory

    yield build
    for memory in made:
        with contextlib.suppress(Exception):
            bounded(memory.close)


def open_(memory: ExternalMemory, instance: str = "i-1", scope: Scope | None = None) -> None:
    bounded(lambda: memory.open(CTX, instance, scope))


def uses(tmp_path: Path) -> list[Callable[[ExternalMemory], object]]:
    """Everything that needs a session."""
    return [
        lambda m: m.tools(),
        lambda m: m.call("recall", {"query": "x"}),
        lambda m: m.context_injection(STEP),
        lambda m: m.quiesce(1.0),
        lambda m: m.pending(),
        lambda m: m.usage(),
        lambda m: m.snapshot(tmp_path / "new"),
        lambda m: m.restore(tmp_path / "new"),
    ]


def assert_not_open(memory: ExternalMemory, tmp_path: Path) -> None:
    for use in uses(tmp_path):
        with pytest.raises(MemoryClosedError):
            bounded(lambda use=use: use(memory))


def test_making_one_connects_to_nothing(tmp_path: Path) -> None:
    memory = ExternalMemory(
        "mem.zero", fake(tmp_path / "record"), dead_url(), work_dir=tmp_path / "work"
    )

    assert isinstance(memory, MemorySystem)
    assert (memory.name, memory.version) == ("mem.zero", "unknown")
    assert pids(tmp_path / "record") == []
    assert_not_open(memory, tmp_path)
    memory.close()
    memory.close()


def test_version_and_prompt_section_are_what_open_answered(
    mcp_url: str, make: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(StubMemory, "version", "7.3-rc")
    memory = make(mcp_url)

    open_(memory)

    assert memory.version == "7.3-rc"
    assert memory.prompt_section() == "Zorvex: remember, then recall."
    bounded(memory.close)
    assert memory.version == "7.3-rc"


@pytest.mark.parametrize("transport", ["http", "stdio"])
def test_every_call_reaches_the_session(
    transport: str, engine: Spy, control: str, mcp_url: str, make: Make, tmp_path: Path
) -> None:
    memory = make(mcp_url if transport == "http" else stub_stdio(control), work_dir=tmp_path / "w")
    open_(memory, "locomo/conv-26", Scope(audience="team"))
    [sid] = engine.sessions

    assert engine.opened == [(CTX, "locomo/conv-26", Scope(audience="team"))]
    assert memory.tools() == engine.tools()
    engine.hold()
    saved = bounded(lambda: memory.call("remember", {"text": "plum jam", "source_ids": ["s2"]}))
    assert (saved.is_error, saved.source_ids) == (False, None)
    assert memory.pending() == 1 == engine.pending(sid)
    engine.release()
    assert memory.quiesce(4.5).done
    assert engine.asked[-1] == ("quiesce", sid, 4.5)

    found = bounded(lambda: memory.call("recall", {"query": "plum"}))
    assert (found.content, found.source_ids) == ("- plum jam", ["s2"])
    assert found.duration_ms > 0
    bad = bounded(lambda: memory.call("recall", {"limit": 0}))
    assert bad.is_error and "limit" in bad.content
    assert memory.context_injection(STEP) == engine.context_injection(sid, STEP)
    assert memory.usage() == engine.usage(sid)
    assert memory.usage()

    memory.snapshot(tmp_path / "snap")
    bounded(lambda: memory.call("remember", {"text": "a pear"}))
    memory.restore(tmp_path / "snap", pause_background=True)
    assert engine.asked[-1] == ("restore", sid, (tmp_path / "snap").resolve(), True)
    assert bounded(lambda: memory.call("recall", {"query": "pear"})).content == "nothing found"

    bounded(memory.close)
    assert engine.closed == [sid]


@pytest.mark.parametrize("transport", ["http", "stdio"])
def test_several_sessions_at_once_do_not_see_each_other(
    transport: str, engine: Spy, control: str, mcp_url: str, make: Make
) -> None:
    mcp = mcp_url if transport == "http" else stub_stdio(control)
    memories = [make(mcp) for _ in range(4)]
    found: dict[int, tuple[str, list[str] | None]] = {}

    def work(n: int) -> None:
        memories[n].open(CTX, f"i-{n}", None)
        memories[n].call("remember", {"text": f"plum number{n}", "source_ids": [f"s{n}"]})
        assert memories[n].quiesce(5).done
        result = memories[n].call("recall", {"query": "plum", "limit": 10})
        found[n] = (result.content, result.source_ids)

    threads = [threading.Thread(target=work, args=(n,), daemon=True) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)

    assert found == {n: (f"- plum number{n}", [f"s{n}"]) for n in range(4)}
    assert len(set(engine.sessions)) == 4


def test_a_second_open_is_refused_and_a_reopen_is_a_new_session(
    engine: Spy, mcp_url: str, make: Make, tmp_path: Path
) -> None:
    memory = make(mcp_url)
    open_(memory)

    with pytest.raises(RuntimeError):
        open_(memory)
    assert len(engine.sessions) == 1
    bounded(lambda: memory.call("remember", {"text": "plum"}))
    assert memory.quiesce(5).done

    bounded(memory.close)
    assert engine.closed == engine.sessions
    assert_not_open(memory, tmp_path)
    bounded(memory.close)
    assert len(engine.closed) == 1

    open_(memory)
    assert len(set(engine.sessions)) == 2
    assert bounded(lambda: memory.call("recall", {"query": "plum"})).content == "nothing found"


def test_the_tools_are_listed_once_per_session(make: Make, tmp_path: Path) -> None:
    record = tmp_path / "record"
    memory = make(fake(record))

    for session in (1, 2):
        open_(memory)
        memory.snapshot(tmp_path / f"snap{session}")
        for _ in range(3):
            assert [spec.name for spec in memory.tools()][:2] == ["reply", "odd"]
            bounded(lambda: memory.call("reply", {}))
        memory.restore(tmp_path / f"snap{session}")
        memory.tools()
        bounded(lambda: memory.call("reply", {}))
        bounded(memory.close)

        log = (record / "log.jsonl").read_text()
        assert log.count('"tools/list"') == session


def test_close_closes_the_connection_before_the_session(
    engine: Spy, make: Make, tmp_path: Path
) -> None:
    record = tmp_path / "record"
    memory = make(fake(record))
    open_(memory)
    [pid] = pids(record)
    alive: list[bool] = []
    engine.on_close = lambda: alive.append(running(pid))

    bounded(memory.close)

    assert alive == [False]
    assert engine.closed == engine.sessions


def test_the_session_is_closed_although_closing_the_connection_fails(
    engine: Spy, mcp_url: str, make: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory = make(mcp_url)
    open_(memory)
    original = McpConnection.close

    def broken(connection: McpConnection) -> None:
        original(connection)
        raise RuntimeError("the connection would not close")

    monkeypatch.setattr(McpConnection, "close", broken)

    with contextlib.suppress(RuntimeError):  # whether it is raised is left open
        bounded(memory.close)

    assert engine.closed == engine.sessions


@pytest.mark.parametrize("close_fails", [False, True], ids=["", "and-closing-fails"])
@pytest.mark.parametrize("broken", ["no-such-command", "refused", "bad-tool-list"])
def test_a_failed_open_leaves_nothing_open(
    broken: str, close_fails: bool, engine: Spy, make: Make, tmp_path: Path
) -> None:
    mcp = {
        "no-such-command": f"stdio:{shlex.quote(str(tmp_path / 'no-such-server'))}",
        "refused": f"{dead_url()}/mcp",
        "bad-tool-list": fake(tmp_path / "record", "list-error"),
    }[broken]
    engine.close_fails = close_fails
    memory = make(mcp, timeout_s=5.0)

    for attempt in (1, 2):  # the second time too: it was not left open
        with pytest.raises(McpError):
            open_(memory)

        assert len(engine.sessions) == attempt
        assert engine.closed == engine.sessions
        assert_not_open(memory, tmp_path)
    assert not any(running(pid) for pid in pids(tmp_path / "record"))
    assert not (tmp_path / "new").exists()


def test_open_works_after_a_failed_one(engine: Spy, make: Make, tmp_path: Path) -> None:
    memory = make(fake(tmp_path / "record", "fail-once"), timeout_s=5.0)
    with pytest.raises(McpError, match="the shelf of tools fell over"):
        open_(memory)

    open_(memory)

    assert bounded(lambda: memory.call("reply", {})).content == "ok"
    assert engine.closed == engine.sessions[:1]


def test_nothing_is_started_if_the_control_plane_cannot_open(make: Make, tmp_path: Path) -> None:
    memory = make(fake(tmp_path / "record"), control=dead_url())

    with pytest.raises(ControlError):
        open_(memory)

    assert pids(tmp_path / "record") == []
    assert_not_open(memory, tmp_path)


def test_the_time_out_holds_for_tool_calls(make: Make, tmp_path: Path) -> None:
    memory = make(fake(tmp_path), timeout_s=1.5)
    open_(memory)

    with pytest.raises(McpError, match="hang"):
        bounded(lambda: memory.call("hang", {}), 8)


def say_on_stderr(memory: ExternalMemory, marker: str) -> None:
    open_(memory)
    bounded(lambda: memory.call("reply", {"stderr": marker}))
    bounded(memory.close)


def test_stderr_goes_to_a_log_named_after_the_session(
    engine: Spy, make: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("secrets.token_urlsafe", lambda *_: "Ab.9_z-1")
    work = tmp_path / "not" / "yet"

    say_on_stderr(make(fake(tmp_path / "record"), work_dir=work), "from the server")

    assert (work / "Ab.9_z-1.stderr.log").read_text() == "from the server\n"


@pytest.mark.parametrize(
    "session_id",
    ["../../escaped", "/etc/escaped", "..", "a b/c:é\\d", "nested/dir/name"],
)
def test_a_session_id_never_names_a_path_elsewhere(
    session_id: str, make: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("secrets.token_urlsafe", lambda *_: session_id)
    work = tmp_path / "a" / "b" / "work"

    say_on_stderr(make(fake(tmp_path / "record"), work_dir=work), "from the server")

    [log] = work.iterdir()
    assert log.is_file()
    assert log.name.endswith(".stderr.log")
    assert SAFE.fullmatch(log.name)
    assert log.read_text() == "from the server\n"
    outside = [p for p in tmp_path.rglob("*.stderr.log") if p.parent != work]
    assert outside == []


def test_without_a_work_directory_stderr_is_dropped(
    make: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    say_on_stderr(make(fake(tmp_path / "record")), "from the server")

    assert list(tmp_path.rglob("*.log")) == []
