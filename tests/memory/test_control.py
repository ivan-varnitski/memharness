"""The control-plane client, against the stub's server and against faked transports."""

import base64
import json
import socket
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from memh.memory.base import RunContext
from memh.memory.control import ControlClient, ControlError, Opened
from memh.memory.stub import StubEngine, StubMemory, StubServer
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    StepContext,
    ToolCall,
    UsageRecord,
)

WAIT_S = 10.0
BASE = "http://memory.invalid:7801"
CTX = RunContext(run_id="run-7", arm="brain")


def step_of(question: str, step: int = 1) -> StepContext:
    return StepContext(phase="answer", step=step, messages=[Message(role="user", content=question)])


class SpyEngine(StubEngine):
    """Records what is opened and restored, and announces quiesce calls."""

    def __init__(self) -> None:
        super().__init__()
        self.opened: list[tuple[RunContext, str, Scope | None]] = []
        self.restored: list[tuple[str, Path, bool]] = []
        self.quiescing = threading.Semaphore(0)
        self.quiesce_timeouts: list[float] = []

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> str:
        self.opened.append((ctx, instance_id, scope))
        return super().open(ctx, instance_id, scope)

    def quiesce(self, session_id: str, timeout_s: float) -> QuiesceStatus:
        self.quiescing.release()
        self.quiesce_timeouts.append(timeout_s)
        return super().quiesce(session_id, timeout_s)

    def restore(self, session_id: str, path: Path, pause_background: bool = False) -> None:
        self.restored.append((session_id, path, pause_background))
        super().restore(session_id, path, pause_background)


@pytest.fixture
def engine() -> Iterator[SpyEngine]:
    spy = SpyEngine()
    yield spy
    spy.release()
    spy.shutdown()


@pytest.fixture
def server(engine: SpyEngine) -> Iterator[StubServer]:
    with StubServer(engine) as running:
        yield running


@pytest.fixture
def control(server: StubServer) -> Iterator[ControlClient]:
    with ControlClient(server.url, timeout_s=WAIT_S, copy_timeout_s=WAIT_S) as made:
        yield made


def remember(engine: StubEngine, session_id: str, text: str) -> None:
    assert not engine.call(session_id, "remember", {"text": text}).is_error


def recalled(engine: StubEngine, session_id: str, query: str) -> str:
    return engine.call(session_id, "recall", {"query": query}).content


Handler = Callable[[httpx.Request], httpx.Response]


class Fake:
    """A transport that records every request and answers with ``handler``."""

    def __init__(self, handler: Handler, **options: Any) -> None:
        self.requests: list[httpx.Request] = []
        self._handler = handler
        self.http = httpx.Client(transport=httpx.MockTransport(self._handle), **options)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)


def answering(body: Any, status: int = 200) -> Fake:
    return Fake(lambda request: httpx.Response(status, json=body))


def raw_answer(content: bytes, status: int = 200) -> Fake:
    return Fake(lambda request: httpx.Response(status, content=content))


QUIET = {"done": True, "pending": 0, "waited_s": 0.5}
GOOD: dict[str, dict[str, Any]] = {
    "/open": {"session_id": "s-1", "version": "3.1", "prompt_section": "Use it."},
    "/quiesce": QUIET,
    "/snapshot": {},
    "/restore": {},
    "/context_injection": {"messages": []},
    "/pending": {"pending": 0},
    "/usage": {"records": []},
    "/close": {},
}


def good(request: httpx.Request) -> httpx.Response:
    address = "/" + request.url.path.rsplit("/", 1)[-1]
    return httpx.Response(200, json=GOOD[address])


# every call of the client, with the name its errors must carry
CALLS: dict[str, tuple[str, Callable[[ControlClient], object]]] = {
    "open": ("POST /open", lambda c: c.open(CTX, "i1", None)),
    "quiesce": ("POST /quiesce", lambda c: c.quiesce("s-1", 2.0)),
    "snapshot": ("POST /snapshot", lambda c: c.snapshot("s-1", Path("/snap/a"))),
    "restore": ("POST /restore", lambda c: c.restore("s-1", Path("/snap/a"))),
    "context_injection": (
        "POST /context_injection",
        lambda c: c.context_injection("s-1", step_of("plum?")),
    ),
    "pending": ("GET /pending", lambda c: c.pending("s-1")),
    "usage": ("GET /usage", lambda c: c.usage("s-1")),
    "close_session": ("POST /close", lambda c: c.close_session("s-1")),
}


def error_of(fake: Fake, call: str) -> str:
    """The text of the ControlError the call raises, after exactly one request."""
    name, action = CALLS[call]
    client = ControlClient(BASE, fake.http)
    with pytest.raises(ControlError) as info:
        action(client)
    assert len(fake.requests) == 1
    message = str(info.value)
    assert name in message
    return message


# types


def test_control_error_and_opened() -> None:
    assert issubclass(ControlError, RuntimeError)
    opened = Opened(session_id="s", version="2", prompt_section="p")
    assert (opened.session_id, opened.version, opened.prompt_section) == ("s", "2", "p")
    with pytest.raises(ValueError):
        opened.session_id = "other"  # type: ignore[misc]


# against the stub's server


@pytest.mark.parametrize(
    ("run_id", "arm", "instance_id", "scope"),
    [
        ("run-1", "brain", "i1", None),
        ("run 2", "mem.zero", "locomo/conv-26 é", Scope(audience="team & friends")),
    ],
)
def test_open(
    engine: SpyEngine,
    control: ControlClient,
    run_id: str,
    arm: str,
    instance_id: str,
    scope: Scope | None,
) -> None:
    ctx = RunContext(run_id=run_id, arm=arm)

    opened = control.open(ctx, instance_id, scope)

    assert engine.opened == [(ctx, instance_id, scope)]
    assert isinstance(opened, Opened)
    assert opened.version == StubMemory.version
    assert opened.prompt_section == engine.prompt_section()
    assert engine.pending(opened.session_id) == 0


def test_background_work_is_visible(engine: SpyEngine, control: ControlClient) -> None:
    engine.hold()
    first = control.open(CTX, "i1", None).session_id
    second = control.open(CTX, "i2", None).session_id
    assert first != second
    for text in ("plum jam", "pear tart", "fig roll"):
        remember(engine, first, text)

    assert control.pending(first) == 3
    assert control.pending(second) == 0
    waiting = control.quiesce(first, 0)
    assert isinstance(waiting, QuiesceStatus)
    assert (waiting.done, waiting.pending) == (False, 3)
    assert control.usage(first) == []

    engine.release()
    finished = control.quiesce(first, WAIT_S)
    assert (finished.done, finished.pending) == (True, 0)
    assert finished.waited_s >= 0
    assert control.pending(first) == 0

    records = control.usage(first)
    assert all(isinstance(record, UsageRecord) for record in records)
    assert records == engine.usage(first)
    assert [(r.model, r.calls) for r in records] == [("stub-embedder", 3), ("stub-summarizer", 3)]
    assert control.usage(second) == []


def test_context_injection(engine: SpyEngine, control: ControlClient) -> None:
    sid = control.open(CTX, "i1", None).session_id
    remember(engine, sid, "the plum tree is in the north garden")
    assert control.quiesce(sid, WAIT_S).done

    found = control.context_injection(sid, step_of("where is the plum tree?"))
    assert found == [
        Message(role="system", content="Recalled: the plum tree is in the north garden")
    ]
    assert control.context_injection(sid, step_of("zebra")) == []
    with_tools = StepContext(
        phase="internalize",
        step=4,
        messages=[
            Message(role="user", content="plum"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="recall", args={"query": "x", "limit": 2})],
            ),
            Message(role="tool", content="nothing found", tool_call_id="c1"),
        ],
    )
    assert control.context_injection(sid, with_tools) == found


def test_snapshot_and_restore_with_relative_paths(
    engine: SpyEngine, control: ControlClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sid = control.open(CTX, "i1", None).session_id
    remember(engine, sid, "plum jam")
    assert control.quiesce(sid, WAIT_S).done

    control.snapshot(sid, Path("snaps/one"))
    assert (tmp_path / "snaps" / "one").is_dir()
    remember(engine, sid, "pear tart")
    assert control.quiesce(sid, WAIT_S).done

    control.restore(sid, Path("snaps/one"))
    assert "plum jam" in recalled(engine, sid, "plum")
    assert "pear tart" not in recalled(engine, sid, "pear")
    control.restore(sid, tmp_path / "snaps" / "one", pause_background=True)

    assert [(s, p.is_absolute(), paused) for s, p, paused in engine.restored] == [
        (sid, True, False),
        (sid, True, True),
    ]
    remember(engine, sid, "fig roll")
    status = control.quiesce(sid, 0)
    assert (status.done, status.pending) == (False, 1)


def test_server_errors_carry_status_and_text(
    engine: SpyEngine, control: ControlClient, tmp_path: Path
) -> None:
    sid = control.open(CTX, "i1", None).session_id
    (tmp_path / "taken").mkdir()
    with pytest.raises(ControlError) as taken:
        control.snapshot(sid, tmp_path / "taken")
    for part in ("POST /snapshot", "500", "FileExistsError"):
        assert part in str(taken.value)

    control.close_session(sid)
    with pytest.raises(ControlError) as gone:
        control.pending(sid)
    for part in ("GET /pending", "404", f"unknown session: {sid!r}"):
        assert part in str(gone.value)


def test_no_connection(engine: SpyEngine) -> None:
    server = StubServer(engine)
    server.start()
    url = server.url
    server.close()

    with ControlClient(url, timeout_s=WAIT_S) as control, pytest.raises(ControlError) as info:
        control.open(CTX, "i1", None)
    assert "POST /open" in str(info.value)
    assert engine.opened == []


def test_proxy_settings_of_the_environment_are_ignored(
    server: StubServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)

    with ControlClient(server.url, timeout_s=WAIT_S) as control:
        sid = control.open(CTX, "i1", None).session_id
        assert control.pending(sid) == 0


def test_several_threads_share_one_client(engine: SpyEngine, control: ControlClient) -> None:
    count = 4  # the stub server queues at most five connections that it has not accepted yet
    barrier = threading.Barrier(count, timeout=WAIT_S)
    results: dict[int, list[int]] = {}

    def work(number: int) -> None:
        sid = control.open(CTX, f"i{number}", None).session_id
        barrier.wait()
        for _ in range(number):
            remember(engine, sid, f"text {number}")
        assert control.quiesce(sid, WAIT_S).done
        seen = [record.calls for record in control.usage(sid)]
        results[number] = [control.pending(sid), *seen]
        control.close_session(sid)

    threads = [threading.Thread(target=work, args=(n,), daemon=True) for n in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT_S)

    assert results == {0: [0]} | {n: [0, n, n] for n in range(1, count)}


def test_a_waiting_call_does_not_block_other_threads(
    engine: SpyEngine, control: ControlClient
) -> None:
    engine.hold()
    sid = control.open(CTX, "i1", None).session_id
    remember(engine, sid, "plum")
    statuses: list[QuiesceStatus] = []
    waiter = threading.Thread(
        target=lambda: statuses.append(control.quiesce(sid, 3.0)), daemon=True
    )
    waiter.start()
    assert engine.quiescing.acquire(timeout=WAIT_S)

    assert control.pending(sid) == 1  # answered while the other thread still waits
    engine.release()
    waiter.join(WAIT_S)

    assert [(s.done, s.pending) for s in statuses] == [(True, 0)]


# closing


def test_close_closes_its_own_client(server: StubServer, engine: SpyEngine) -> None:
    control = ControlClient(server.url, timeout_s=WAIT_S)
    control.open(CTX, "i1", None)
    control.close()
    with pytest.raises(RuntimeError):
        control.open(CTX, "i2", None)

    with ControlClient(server.url, timeout_s=WAIT_S) as entered:
        assert isinstance(entered, ControlClient)
        entered.open(CTX, "i3", None)
    with pytest.raises(RuntimeError):
        entered.open(CTX, "i4", None)

    assert [instance for _, instance, _ in engine.opened] == ["i1", "i3"]


def test_a_given_client_is_not_closed() -> None:
    fake = Fake(good)
    control = ControlClient(BASE, fake.http)
    control.close()
    assert not fake.http.is_closed
    with ControlClient(BASE, fake.http) as entered:
        assert entered.pending("s-1") == 0
    assert not fake.http.is_closed
    assert len(fake.requests) == 1  # closing the client sends nothing


# what is sent


@pytest.mark.parametrize(
    ("url", "root"),
    [
        ("http://h:1", "http://h:1"),
        ("http://h:1/", "http://h:1"),
        ("http://h:1/mem", "http://h:1/mem"),
        ("http://h:1/mem/", "http://h:1/mem"),
        ("https://memory.invalid/a/b/", "https://memory.invalid/a/b"),
    ],
)
def test_addresses_and_methods(url: str, root: str) -> None:
    fake = Fake(good)
    control = ControlClient(url, fake.http)
    for _, action in CALLS.values():
        action(control)

    sent = [(r.method, str(r.url).partition("?")[0]) for r in fake.requests]
    expected = [name.split(" ") for name, _ in CALLS.values()]
    assert sent == [(method, root + address) for method, address in expected]


@pytest.mark.parametrize(
    "url",
    [
        "",
        "h:1",
        "localhost:7801",
        "//h:1/mem",
        "/mem",
        "ftp://h/mem",
        "ws://h:1",
        "file:///tmp/x",
        "stdio:brain-mem serve",
    ],
)
def test_url_must_be_http(url: str) -> None:
    with pytest.raises(ValueError):
        ControlClient(url)


def test_request_bodies() -> None:
    fake = Fake(good)
    control = ControlClient(BASE, fake.http)
    step = step_of("plum?", step=3)

    control.open(CTX, "i1", None)
    control.open(RunContext(run_id="r2", arm="a2"), "i2", Scope(audience="team"))
    control.quiesce("s-9", 12.5)
    control.snapshot("s-9", Path("/snap/a"))
    control.restore("s-9", Path("/snap/b"))
    control.restore("s-8", Path("/snap/c"), pause_background=True)
    control.context_injection("s-9", step)
    control.close_session("s-7")

    bodies = [json.loads(request.content) for request in fake.requests]
    injection = bodies.pop(6)
    assert bodies == [
        {"run_id": "run-7", "arm": "brain", "instance_id": "i1", "scope": None},
        {"run_id": "r2", "arm": "a2", "instance_id": "i2", "scope": {"audience": "team"}},
        {"session_id": "s-9", "timeout_s": 12.5},
        {"session_id": "s-9", "path": str(Path("/snap/a").absolute())},
        {"session_id": "s-9", "path": str(Path("/snap/b").absolute()), "pause_background": False},
        {"session_id": "s-8", "path": str(Path("/snap/c").absolute()), "pause_background": True},
        {"session_id": "s-7"},
    ]
    assert set(injection) == {"session_id", "step"}
    assert injection["session_id"] == "s-9"
    assert StepContext.model_validate(injection["step"]) == step
    for request in fake.requests:
        assert request.headers["content-type"].startswith("application/json")


def test_relative_paths_are_sent_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    fake = Fake(good)
    control = ControlClient(BASE, fake.http)

    control.snapshot("s", Path("a/one"))
    control.restore("s", Path("two"))

    paths = [Path(json.loads(request.content)["path"]) for request in fake.requests]
    assert all(path.is_absolute() for path in paths)
    assert [path.resolve() for path in paths] == [
        (tmp_path / "a" / "one").resolve(),
        (tmp_path / "two").resolve(),
    ]


@pytest.mark.parametrize("sid", ["s-1", "a b&c=d#e?f/g+h%20"])
def test_session_id_in_the_query(sid: str) -> None:
    fake = Fake(good)
    control = ControlClient(BASE + "/mem", fake.http)

    control.pending(sid)
    control.usage(sid)

    assert [dict(r.url.params) for r in fake.requests] == [{"session_id": sid}] * 2
    assert [r.url.path for r in fake.requests] == ["/mem/pending", "/mem/usage"]


# what comes back


@pytest.mark.parametrize("pending", [0, 1, 4096])
def test_pending_value(pending: int) -> None:
    fake = answering({"pending": pending})
    assert ControlClient(BASE, fake.http).pending("s") == pending


def test_parsed_answers() -> None:
    opened = {"session_id": "abc", "version": "0.4-rc", "prompt_section": "line\nline é"}
    assert ControlClient(BASE, answering(opened).http).open(CTX, "i", None) == Opened(**opened)

    # a whole number is a number
    status = ControlClient(BASE, answering({"done": False, "pending": 7, "waited_s": 2}).http)
    assert status.quiesce("s", 2) == QuiesceStatus(done=False, pending=7, waited_s=2.0)

    messages = [
        {"role": "system", "content": "one", "tool_calls": [], "tool_call_id": None},
        {
            "role": "assistant",
            "content": "two",
            "tool_calls": [{"id": "c", "name": "n", "args": {"k": [1, True]}}],
            "tool_call_id": None,
        },
    ]
    injected = ControlClient(BASE, answering({"messages": messages}).http)
    assert injected.context_injection("s", step_of("q")) == [
        Message.model_validate(message) for message in messages
    ]

    records = [
        {"model": "m1", "tokens_in": 10, "tokens_out": 2, "calls": 1, "wall_s": 0.25},
        {"model": "m2", "tokens_in": 0, "tokens_out": 0, "calls": 3, "wall_s": 4, "gpu_s": 1.5},
    ]
    records[0]["gpu_s"] = None
    used = ControlClient(BASE, answering({"records": records}).http)
    assert used.usage("s") == [UsageRecord.model_validate(record) for record in records]


# failures


@pytest.mark.parametrize(
    ("error", "word"),
    [
        (httpx.ConnectError, "connect"),
        (httpx.ConnectTimeout, "tim"),
        (httpx.ReadTimeout, "tim"),
        (httpx.WriteTimeout, "tim"),
        (httpx.PoolTimeout, "tim"),
        (httpx.ReadError, "read"),
        (httpx.RemoteProtocolError, "protocol"),
    ],
)
@pytest.mark.parametrize("call", CALLS)
def test_transport_failures(call: str, error: type[httpx.RequestError], word: str) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error("boom-4471", request=request)

    message = error_of(Fake(fail), call)

    # the reason: what httpx said, or the client's own words for it
    reason = message.replace(CALLS[call][0], "").lower()
    assert "boom-4471" in reason or word in reason


@pytest.mark.parametrize("status", [201, 204, 400, 404, 409, 500, 503])
@pytest.mark.parametrize("call", CALLS)
def test_error_status(call: str, status: int) -> None:
    fake = answering({"error": "the disk is on fire"}, status)

    message = error_of(fake, call)

    assert str(status) in message
    if status != 204:  # a 204 has no body to quote
        assert "the disk is on fire" in message


@pytest.mark.parametrize(
    "prefix", ["", '{"detail": "'], ids=["plain text", "json without an error"]
)
@pytest.mark.parametrize("call", ["open", "pending", "snapshot"])
def test_error_body_without_error_text_is_cut(call: str, prefix: str) -> None:
    # 800 characters in which every group of four is different
    body = prefix + "".join(f"{number:04d}" for number in range(200)) + '"}'

    message = error_of(raw_answer(body.encode(), 502), call)

    assert "502" in message
    assert body[:200] in message
    assert body[:204] not in message


@pytest.mark.parametrize("status", [301, 302, 307, 308])
@pytest.mark.parametrize("call", CALLS)
def test_redirects_are_not_followed(call: str, status: int) -> None:
    def redirect(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/elsewhere"):
            return good(request)
        headers = {"Location": f"{BASE}/elsewhere{request.url.path}"}
        return httpx.Response(status, headers=headers)

    # even if the client that was given follows redirects by itself
    fake = Fake(redirect, follow_redirects=True)

    assert str(status) in error_of(fake, call)


@pytest.mark.parametrize(
    "content",
    [b"", b"not json", b'{"pending": 1', b"<html>oops</html>", b"\xff\xfe\x00"],
    ids=["empty", "words", "cut off", "html", "bytes"],
)
@pytest.mark.parametrize("call", CALLS)
def test_body_that_is_not_json(call: str, content: bytes) -> None:
    error_of(raw_answer(content), call)


OPENED = GOOD["/open"]
RECORD = {
    "model": "m",
    "tokens_in": 1,
    "tokens_out": 2,
    "calls": 3,
    "wall_s": 0.5,
    "gpu_s": None,
}
MESSAGE = {"role": "user", "content": "x"}


def without(body: dict[str, Any], key: str) -> dict[str, Any]:
    return {name: value for name, value in body.items() if name != key}


MISFITS: dict[str, list[Any]] = {
    "open": [
        {},
        [],
        None,
        without(OPENED, "session_id"),
        without(OPENED, "version"),
        without(OPENED, "prompt_section"),
        OPENED | {"extra": 1},
        OPENED | {"session_id": 5},
        OPENED | {"version": None},
        OPENED | {"version": 2},
        OPENED | {"prompt_section": ["a"]},
    ],
    "quiesce": [
        {},
        without(QUIET, "done"),
        without(QUIET, "pending"),
        without(QUIET, "waited_s"),
        QUIET | {"extra": 1},
        QUIET | {"done": 1},
        QUIET | {"done": "true"},
        QUIET | {"pending": True},
        QUIET | {"pending": "0"},
        QUIET | {"pending": 1.5},
        QUIET | {"pending": -1},
        QUIET | {"waited_s": True},
        QUIET | {"waited_s": "1"},
        QUIET | {"waited_s": None},
    ],
    "snapshot": [[], None, "", "{}", 0, {"ok": True}],
    "restore": [[], None, "", True, {"error": "no"}],
    "close_session": [[], None, "", 1, {"closed": True}],
    "context_injection": [
        {},
        [],
        {"messages": None},
        {"messages": {}},
        {"messages": "hello"},
        {"messages": [], "extra": 1},
        {"messages": ["hello"]},
        {"messages": [{"role": "robot", "content": "x"}]},
        {"messages": [without(MESSAGE, "role")]},
        {"messages": [without(MESSAGE, "content")]},
        {"messages": [MESSAGE | {"content": 5}]},
        {"messages": [MESSAGE, MESSAGE | {"extra": 1}]},
    ],
    "pending": [
        {},
        [],
        0,
        {"pending": -1},
        {"pending": -40},
        {"pending": True},
        {"pending": False},
        {"pending": "3"},
        {"pending": 1.5},
        {"pending": None},
        {"pending": 1, "extra": 1},
    ],
    "usage": [
        {},
        [],
        {"records": None},
        {"records": {}},
        {"records": [], "extra": 1},
        {"records": [without(RECORD, "model")]},
        {"records": [without(RECORD, "calls")]},
        {"records": [without(RECORD, "wall_s")]},
        {"records": [RECORD | {"extra": 1}]},
        {"records": [RECORD | {"model": 3}]},
        {"records": [RECORD | {"tokens_in": True}]},
        {"records": [RECORD | {"tokens_out": "5"}]},
        {"records": [RECORD | {"calls": 1.5}]},
        {"records": [RECORD | {"wall_s": True}]},
        {"records": [RECORD, RECORD | {"gpu_s": "1"}]},
    ],
}


@pytest.mark.parametrize(
    ("call", "body"),
    [
        pytest.param(call, body, id=f"{call}-{number}")
        for call, bodies in MISFITS.items()
        for number, body in enumerate(bodies)
    ],
)
def test_body_that_does_not_fit(call: str, body: Any) -> None:
    error_of(raw_answer(json.dumps(body).encode()), call)


# time limits


def limits_of(control_options: dict[str, float]) -> list[dict[str, float]]:
    """The time limits sent with every call, the given client's own being different."""
    fake = Fake(good, timeout=1.25)
    control = ControlClient(BASE, fake.http, **control_options)
    control.open(CTX, "i", None)
    control.quiesce("s", 30.0)
    control.quiesce("s", 0.0)
    control.snapshot("s", Path("/snap"))
    control.restore("s", Path("/snap"))
    control.context_injection("s", step_of("q"))
    control.pending("s")
    control.usage("s")
    control.close_session("s")
    return [request.extensions["timeout"] for request in fake.requests]


def every_phase(seconds: float) -> dict[str, float]:
    return dict.fromkeys(("connect", "read", "write", "pool"), seconds)


@pytest.mark.parametrize(
    ("options", "call_s", "copy_s"),
    [
        ({}, 60.0, 600.0),
        ({"timeout_s": 7.0, "copy_timeout_s": 90.0}, 7.0, 90.0),
        ({"timeout_s": 2.5, "copy_timeout_s": 1.0}, 2.5, 1.0),
    ],
    ids=["defaults", "given", "copy shorter"],
)
def test_time_limits(options: dict[str, float], call_s: float, copy_s: float) -> None:
    # open, quiesce 30, quiesce 0, snapshot, restore, injection, pending, usage, close
    expected = [
        call_s,
        30.0 + call_s,
        call_s,
        copy_s,
        copy_s,
        call_s,
        call_s,
        call_s,
        call_s,
    ]
    assert limits_of(options) == [every_phase(seconds) for seconds in expected]


# URLs


@pytest.mark.parametrize(
    "url",
    [
        "http://h:abc",
        "http://[::1",
        "http://h:1/\x00",
        "http://h:1/a\nb",
        "http://h\x01:1",
        "http://h:1?key=1",
        "http://h:1/mem/?token=x",
        "http://h:1#top",
        "https://h/mem#part",
    ],
    ids="port bracket nul newline control query path-query hash path-hash".split(),
)
def test_unusable_url_is_refused_at_once(url: str) -> None:
    for http in (None, Fake(good).http):
        try:
            ControlClient(url, http)
        except ValueError:
            continue
        except Exception as error:
            pytest.fail(f"{type(error).__name__} instead of ValueError: {error}")
        pytest.fail(f"accepted {url!r}")


@pytest.mark.parametrize(("url", "scheme"), [("HTTP://h:1", "http"), ("Https://h:1/mem/", "https")])
def test_scheme_case_does_not_matter(url: str, scheme: str) -> None:
    fake = Fake(good)
    try:
        client = ControlClient(url, fake.http)
    except ValueError as error:
        pytest.fail(f"refused {url!r}: {error}")

    assert client.pending("s") == 0

    sent = fake.requests[0].url
    assert (sent.scheme, sent.host, sent.port) == (scheme, "h", 1)
    assert sent.path == ("/mem/pending" if "mem" in url else "/pending")


# whatever goes wrong while a request is built or sent


def control_error(call: str, action: Callable[[], object]) -> str:
    """The text of the ControlError that ``action`` raises; it names ``call``."""
    try:
        action()
    except ControlError as error:
        assert call in str(error)
        return str(error)
    except Exception as error:
        pytest.fail(f"{type(error).__name__} instead of ControlError: {error}")
    pytest.fail("no error")


@pytest.mark.parametrize(
    "url", ["http://a..b/", f"http://{'x' * 70}/"], ids=["empty label", "long label"]
)
@pytest.mark.parametrize("call", CALLS)
def test_host_that_cannot_be_encoded(call: str, url: str) -> None:
    name, action = CALLS[call]
    try:
        client = ControlClient(url, timeout_s=WAIT_S, copy_timeout_s=WAIT_S)
    except ValueError:
        return  # refusing it at once is as good
    with client:
        control_error(name, lambda: action(client))


LONE = "bad\ud800id"
UNSENDABLE: dict[str, tuple[str, Callable[[ControlClient], object]]] = {
    "instance": ("POST /open", lambda c: c.open(CTX, LONE, None)),
    "audience": ("POST /open", lambda c: c.open(CTX, "i", Scope(audience=LONE))),
    "step": ("POST /context_injection", lambda c: c.context_injection("s", step_of(LONE))),
    "session-in-body": ("POST /close", lambda c: c.close_session(LONE)),
    "session-in-query": ("GET /pending", lambda c: c.pending(LONE)),
    "path": ("POST /snapshot", lambda c: c.snapshot("s", Path("/snap/\udcff"))),
}


@pytest.mark.parametrize("case", UNSENDABLE)
def test_lone_surrogate(case: str) -> None:
    fake = Fake(good)
    client = ControlClient(BASE, fake.http)
    name, action = UNSENDABLE[case]

    control_error(name, lambda: action(client))

    assert fake.requests == []


@pytest.mark.parametrize("call", CALLS)
def test_call_after_close(call: str, server: StubServer, engine: SpyEngine) -> None:
    name, action = CALLS[call]
    client = ControlClient(server.url, timeout_s=WAIT_S, copy_timeout_s=WAIT_S)
    client.close()

    control_error(name, lambda: action(client))

    assert engine.opened == []


@pytest.mark.parametrize("call", CALLS)
def test_given_client_that_is_closed(call: str) -> None:
    name, action = CALLS[call]
    fake = Fake(good)
    client = ControlClient(BASE, fake.http)
    fake.http.close()

    control_error(name, lambda: action(client))

    assert fake.requests == []


# the longest wait of quiesce: a day


@pytest.mark.parametrize("too_long", [86_401.0, 1e10, float("inf")])
def test_quiesce_sends_at_most_a_day(too_long: float) -> None:
    fake = Fake(good)
    client = ControlClient(BASE, fake.http, timeout_s=7.0)

    try:
        for timeout_s in (86_399.5, too_long):
            client.quiesce("s", timeout_s)
    except Exception as error:
        pytest.fail(f"{type(error).__name__}: {error}")

    sent = [json.loads(request.content)["timeout_s"] for request in fake.requests]
    assert sent == [86_399.5, 86_400]
    # the server may wait that long, and the answer then has the usual time
    limits = [request.extensions["timeout"] for request in fake.requests]
    assert limits == [every_phase(86_406.5), every_phase(86_407.0)]


@pytest.mark.parametrize("too_long", [1e10, float("inf")])
def test_endless_quiesce_against_the_server(
    engine: SpyEngine, control: ControlClient, too_long: float
) -> None:
    sid = control.open(CTX, "i1", None).session_id  # nothing is pending: no waiting

    try:
        status = control.quiesce(sid, too_long)
    except Exception as error:
        pytest.fail(f"{type(error).__name__}: {error}")

    assert (status.done, status.pending) == (True, 0)
    assert engine.quiesce_timeouts == [86_400]


# what is said about an answer that does not fit


def misfit(call: str, body: Any) -> str:
    """The error text for this body, without the call's own name."""
    message = error_of(raw_answer(json.dumps(body).encode()), call)
    return message.replace(CALLS[call][0], "")


CALL_MESSAGE = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"id": "c", "name": 5, "args": {}}],
}


@pytest.mark.parametrize(
    ("call", "body", "field"),
    [
        ("open", without(OPENED, "version"), "version"),
        ("open", OPENED | {"surplus": 1}, "surplus"),
        ("open", OPENED | {"session_id": 5}, "session_id"),
        ("quiesce", without(QUIET, "waited_s"), "waited_s"),
        ("quiesce", QUIET | {"surplus": 1}, "surplus"),
        ("quiesce", QUIET | {"done": "true"}, "done"),
        ("pending", {}, "pending"),
        ("pending", {"pending": 1, "surplus": 1}, "surplus"),
        ("pending", {"pending": "3"}, "pending"),
        ("usage", {"records": [without(RECORD, "wall_s")]}, "records.0.wall_s"),
        ("usage", {"records": [RECORD, RECORD | {"surplus": 1}]}, "records.1.surplus"),
        ("usage", {"records": [RECORD | {"tokens_in": True}]}, "records.0.tokens_in"),
        (
            "context_injection",
            {"messages": [MESSAGE, without(MESSAGE, "role")]},
            "messages.1.role",
        ),
        (
            "context_injection",
            {"messages": [MESSAGE, MESSAGE | {"surplus": 1}]},
            "messages.1.surplus",
        ),
        (
            "context_injection",
            {"messages": [MESSAGE, MESSAGE | {"content": 5}]},
            "messages.1.content",
        ),
        ("context_injection", {"messages": [CALL_MESSAGE]}, "messages.0.tool_calls.0.name"),
    ],
)
def test_misfit_names_the_field(call: str, body: Any, field: str) -> None:
    assert field in misfit(call, body)


def test_misfit_says_what_is_wrong() -> None:
    missing = misfit("usage", {"records": [without(RECORD, "calls")]})
    wrong = misfit("usage", {"records": [RECORD | {"calls": "three"}]})

    assert "records.0.calls" in missing
    assert "records.0.calls" in wrong
    assert missing != wrong


@pytest.mark.parametrize(
    ("call", "body", "long"),
    [
        ("open", OPENED | {"prompt_section": "p" * 3000, "version": 2}, "p" * 3000),
        (
            "usage",
            {"records": [RECORD | {"model": "m" * 3000}, RECORD | {"calls": "1"}]},
            "m" * 3000,
        ),
        (
            "context_injection",
            {"messages": [MESSAGE | {"content": "c" * 3000}, {"role": "user"}]},
            "c" * 3000,
        ),
    ],
    ids=["open", "usage", "context_injection"],
)
def test_misfit_does_not_repeat_the_body(call: str, body: Any, long: str) -> None:
    field = {"open": "version", "usage": "records.1.calls"}.get(call, "messages.1.content")

    message = misfit(call, body)

    assert field in message
    assert long not in message
    assert len(message) < 1000


# 800 characters in which every group of four is different
DIGITS = "".join(f"{number:04d}" for number in range(200))


@pytest.mark.parametrize(
    "body", [DIGITS, {"note": DIGITS}, [DIGITS]], ids=["string", "object", "list"]
)
@pytest.mark.parametrize("call", ["snapshot", "restore", "close_session"])
def test_unexpected_body_is_shown_and_cut(call: str, body: Any) -> None:
    message = misfit(call, body)

    assert DIGITS[:160] in message
    assert DIGITS[:204] not in message


@pytest.mark.parametrize(
    ("body", "shown"), [({"ok": "kiwi-77"}, "kiwi-77"), ([7301, 7302], "7301")]
)
@pytest.mark.parametrize("call", ["snapshot", "restore", "close_session"])
def test_short_unexpected_body_is_shown(call: str, body: Any, shown: str) -> None:
    assert shown in misfit(call, body)


@pytest.mark.parametrize(
    ("call", "body"),
    [
        ("quiesce", '{"done": true, "pending": 0, "waited_s": NaN}'),
        ("quiesce", '{"done": true, "pending": 0, "waited_s": Infinity}'),
        ("quiesce", '{"done": true, "pending": 0, "waited_s": -Infinity}'),
        (
            "usage",
            '{"records": [{"model": "m", "tokens_in": 1, "tokens_out": 2, "calls": 3,'
            ' "wall_s": Infinity}]}',
        ),
        (
            "usage",
            '{"records": [{"model": "m", "tokens_in": 1, "tokens_out": 2, "calls": 3,'
            ' "wall_s": 1, "gpu_s": NaN}]}',
        ),
        (
            "context_injection",
            '{"messages": [{"role": "assistant", "content": "",'
            ' "tool_calls": [{"id": "c", "name": "n", "args": {"k": -Infinity}}]}]}',
        ),
    ],
    ids=["nan", "inf", "-inf", "usage-inf", "usage-nan", "nested-args"],
)
def test_not_a_number_is_not_json(call: str, body: str) -> None:
    error_of(raw_answer(body.encode()), call)


# an answer is strictly UTF-8


# one answer per call that carries text, with TEXT where bad bytes go
TEXT_ANSWERS = {
    "open": b'{"session_id": "s", "version": "TEXT", "prompt_section": "p"}',
    "usage": b'{"records": [{"model": "TEXT", "tokens_in": 1, "tokens_out": 2, "calls": 3,'
    b' "wall_s": 1}]}',
    "context_injection": b'{"messages": [{"role": "user", "content": "TEXT"}]}',
}


@pytest.mark.parametrize(
    "bad",
    [b"\xff", b"\xed\xa0\x80", b"a\xc0\xafb", b"caf\xe9"],
    ids=["stray", "encoded surrogate", "overlong", "latin-1"],
)
@pytest.mark.parametrize("call", TEXT_ANSWERS)
def test_answer_that_is_not_utf8(call: str, bad: bytes) -> None:
    error_of(raw_answer(TEXT_ANSWERS[call].replace(b"TEXT", bad)), call)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-32"])
@pytest.mark.parametrize("call", CALLS)
def test_answer_in_another_encoding(call: str, encoding: str) -> None:
    body = json.dumps(GOOD["/" + CALLS[call][0].partition("/")[2]])

    error_of(raw_answer(body.encode(encoding)), call)


# numbers that are not finite, however they are written


HUGE = "1" + "0" * 400 + ".0"  # 1e400: beyond the largest float, about 1.8e308


@pytest.mark.parametrize("number", ["1e999", "-1e999", "1E+400", HUGE])
@pytest.mark.parametrize(
    ("call", "body"),
    [
        ("quiesce", '{"done": true, "pending": 0, "waited_s": NUMBER}'),
        (
            "usage",
            '{"records": [{"model": "m", "tokens_in": 1, "tokens_out": 2, "calls": 3,'
            ' "wall_s": 1, "gpu_s": NUMBER}]}',
        ),
        (
            "context_injection",
            '{"messages": [{"role": "assistant", "content": "",'
            ' "tool_calls": [{"id": "c", "name": "n", "args": {"k": [1, NUMBER]}}]}]}',
        ),
    ],
    ids=["waited", "gpu", "nested-args"],
)
def test_number_too_large_to_be_finite(call: str, body: str, number: str) -> None:
    error_of(raw_answer(body.replace("NUMBER", number).encode()), call)


# surrogates


def encodable(message: str) -> str:
    """``message``, which must be writable as UTF-8."""
    try:
        message.encode("utf-8")
    except UnicodeEncodeError as error:
        pytest.fail(f"the error text cannot be encoded: {error}")
    return message


@pytest.mark.parametrize(
    ("call", "body"),
    [
        ("open", rb'{"session_id": "\ud800", "version": "1", "prompt_section": "p"}'),
        ("open", rb'{"session_id": "s", "version": "1\udc00", "prompt_section": "p"}'),
        ("open", rb'{"session_id": "s", "version": "1", "prompt_section": "a\udfffb"}'),
        (
            "usage",
            rb'{"records": [{"model": "m\ud800", "tokens_in": 1, "tokens_out": 2,'
            rb' "calls": 3, "wall_s": 1}]}',
        ),
        ("context_injection", rb'{"messages": [{"role": "user", "content": "\ud800"}]}'),
        (
            "context_injection",
            rb'{"messages": [{"role": "assistant", "content": "",'
            rb' "tool_calls": [{"id": "c", "name": "n", "args": {"k": ["\ud800"]}}]}]}',
        ),
        (
            "context_injection",
            rb'{"messages": [{"role": "assistant", "content": "",'
            rb' "tool_calls": [{"id": "c", "name": "n", "args": {"\udc00": 1}}]}]}',
        ),
    ],
    ids=["session", "version", "prompt", "model", "content", "args-value", "args-key"],
)
def test_lone_surrogate_in_an_answer(call: str, body: bytes) -> None:
    encodable(error_of(raw_answer(body), call))


def test_surrogate_pair_in_an_answer_is_a_character() -> None:
    fake = raw_answer(rb'{"messages": [{"role": "user", "content": "ok \ud83d\ude00"}]}')

    found = ControlClient(BASE, fake.http).context_injection("s", step_of("q"))

    assert found == [Message(role="user", content="ok \U0001f600")]


@pytest.mark.parametrize(
    ("status", "body", "kept"),
    [
        (500, rb'{"error": "disk \ud800 on fire"}', ["500", "disk ", " on fire"]),
        (302, rb'{"error": "moved\udc00away"}', ["302", "moved", "away"]),
        (200, rb'{"pending": 0, "odd\udfffname": 1}', ["odd", "name"]),
    ],
    ids=["error-text", "redirect-text", "field-name"],
)
def test_error_text_has_no_surrogates(status: int, body: bytes, kept: list[str]) -> None:
    message = encodable(error_of(raw_answer(body, status), "pending"))

    for part in kept:
        assert part in message


def test_surrogate_in_a_transport_error() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom \ud800 4471", request=request)

    assert "4471" in encodable(error_of(Fake(fail), "open"))


# error bodies without an error text, and the error text of a redirect


@pytest.mark.parametrize(
    "body",
    [
        '[1,  2, "kiwi"]',
        '"kiwi  text"',
        "7301",
        "null",
        "true",
        '{"error":  7301}',
        '{"error": null}',
        '{"error": ["kiwi"]}',
        '{"error": {"message": "kiwi"}}',
    ],
)
@pytest.mark.parametrize("call", ["open", "pending", "snapshot"])
def test_error_body_is_shown_as_it_came(call: str, body: str) -> None:
    message = error_of(raw_answer(body.encode(), 503), call)

    assert "503" in message
    assert body in message


@pytest.mark.parametrize(
    "body",
    [f'["{DIGITS}"]', f'"{DIGITS}"', f'{{"error": ["{DIGITS}"]}}'],
    ids=["list", "string", "error-list"],
)
def test_long_json_error_body_is_cut(body: str) -> None:
    message = error_of(raw_answer(body.encode(), 500), "usage")

    assert body[:200] in message
    assert body[:204] not in message


@pytest.mark.parametrize("headers", [{}, {"Location": f"{BASE}/elsewhere"}], ids=["bare", "to"])
@pytest.mark.parametrize("status", [300, 301, 302, 303, 307, 308])
def test_redirect_shows_the_error_text(status: int, headers: dict[str, str]) -> None:
    body = {"error": "moved to the attic"}
    fake = Fake(lambda request: httpx.Response(status, json=body, headers=headers))

    message = error_of(fake, "open")

    assert str(status) in message
    assert "moved to the attic" in message


# quiesce: not a number, and below zero


def test_quiesce_of_nan_sends_nothing() -> None:
    fake = Fake(good)
    client = ControlClient(BASE, fake.http)

    control_error("POST /quiesce", lambda: client.quiesce("s", float("nan")))

    assert fake.requests == []


@pytest.mark.parametrize("negative", [-0.5, -3.0, -1e10, float("-inf")])
def test_negative_quiesce_is_sent_as_zero(negative: float) -> None:
    fake = Fake(good)
    client = ControlClient(BASE, fake.http, timeout_s=7.0)

    try:
        client.quiesce("s", negative)
    except Exception as error:
        pytest.fail(f"{type(error).__name__}: {error}")

    (request,) = fake.requests
    assert json.loads(request.content)["timeout_s"] == 0
    assert request.extensions["timeout"] == every_phase(7.0)


# failures while a request is built


def step_with_args(args: dict[str, Any]) -> StepContext:
    call = ToolCall(id="c1", name="recall", args=args)
    message = Message(role="assistant", content="", tool_calls=[call])
    return StepContext(phase="answer", step=1, messages=[message])


def circular() -> list[Any]:
    loop: list[Any] = []
    loop.append(loop)
    return loop


@pytest.mark.parametrize(
    "args",
    [{"x": object()}, {"x": [1, {"y": object()}]}, {"x": circular()}],
    ids=["object", "nested object", "circular"],
)
def test_step_that_cannot_be_serialised(args: dict[str, Any]) -> None:
    fake = Fake(good)
    client = ControlClient(BASE, fake.http)
    step = step_with_args(args)

    control_error("POST /context_injection", lambda: client.context_injection("s", step))

    assert fake.requests == []


@pytest.mark.parametrize("call", ["snapshot", "restore"])
def test_nul_in_a_path(call: str) -> None:
    fake = Fake(good)
    client = ControlClient(BASE, fake.http)
    method = client.snapshot if call == "snapshot" else client.restore

    # Whether such a path can be made absolute depends on how it is done. If it cannot, that is a
    # ControlError; no other exception may come out.
    try:
        method("s", Path("/snap/a\0b"))
    except ControlError as error:
        assert f"POST /{call}" in str(error)
        assert fake.requests == []
    except Exception as error:
        pytest.fail(f"{type(error).__name__} instead of ControlError: {error}")


# the URL as given: percent-escapes, credentials, empty query and fragment


@pytest.mark.parametrize(
    ("path", "root"),
    [
        ("/a%2Fb/", "/a%2Fb"),
        ("/m%20n%3Fx%23y", "/m%20n%3Fx%23y"),
        ("/100%25/%C3%A9/", "/100%25/%C3%A9"),
    ],
)
def test_percent_escapes_are_kept(path: str, root: str) -> None:
    fake = Fake(good)
    client = ControlClient(BASE + path, fake.http)

    client.close_session("s")
    client.pending("s")

    sent = [request.url.raw_path.decode() for request in fake.requests]
    assert sent == [f"{root}/close", f"{root}/pending?session_id=s"]


@pytest.mark.parametrize(
    ("userinfo", "decoded"),
    [
        ("ann:plain-pw", "ann:plain-pw"),
        ("ann:p%40ss%3Aw%20d", "ann:p@ss:w d"),
        ("b%40b:x%2Fy%3Fz%23", "b@b:x/y?z#"),
    ],
)
def test_credentials_are_sent_as_basic_auth(userinfo: str, decoded: str) -> None:
    fake = Fake(good)
    client = ControlClient(f"http://{userinfo}@memory.invalid:7801/mem", fake.http)

    for _, action in CALLS.values():
        action(client)

    expected = "Basic " + base64.b64encode(decoded.encode()).decode()
    assert [r.headers.get("authorization") for r in fake.requests] == [expected] * len(CALLS)


@pytest.mark.parametrize(
    "url", ["http://h?", "http://h#", "http://h:1/mem?", "http://h:1/mem/#", "http://h/?#"]
)
def test_empty_query_or_fragment_is_refused(url: str) -> None:
    for http in (None, Fake(good).http):
        with pytest.raises(ValueError):
            ControlClient(url, http)


# the password is in no error text

# as written in a URL and as decoded it is "Zk9%40qq%3Amango" and "Zk9@qq:mango"
SECRET = "Zk9%40qq%3Amango"


def assert_no_secret(message: str) -> None:
    assert "mango" not in message, message
    assert "Zk9" not in message, message


@pytest.mark.parametrize(
    "url",
    [
        f"http://ann:{SECRET}@h:1/mem?key=1",
        f"http://ann:{SECRET}@h:1/mem#top",
        f"http://ann:{SECRET}@h?",
        f"http://ann:{SECRET}@h#",
        f"ftp://ann:{SECRET}@h/mem",
        f"ws://ann:{SECRET}@h",
        f"//ann:{SECRET}@h/mem",
        f"http://ann:{SECRET}@h:abc",
        f"http://ann:{SECRET}@",
        f"http://ann:{SECRET}@h:1/a\nb",
    ],
    ids="query fragment bare-query bare-hash ftp ws no-scheme port no-host control".split(),
)
def test_constructor_error_hides_the_password(url: str) -> None:
    for http in (None, Fake(good).http):
        with pytest.raises(ValueError) as info:
            ControlClient(url, http)
        assert_no_secret(str(info.value))


def closed_port() -> int:
    """A port of 127.0.0.1 on which nothing listens."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


@pytest.mark.parametrize("call", CALLS)
def test_refused_connection_hides_the_password(call: str) -> None:
    name, action = CALLS[call]
    url = f"http://ann:{SECRET}@127.0.0.1:{closed_port()}/mem"

    with ControlClient(url, timeout_s=WAIT_S, copy_timeout_s=WAIT_S) as client:
        assert_no_secret(control_error(name, lambda: action(client)))


def echo_url(request: httpx.Request) -> httpx.Response:
    """A transport whose error repeats the URL it was given, password and all."""
    raise httpx.ConnectError(f"cannot reach {request.url}", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        echo_url,
        lambda request: httpx.Response(500, json={"error": "broken"}),
        lambda request: httpx.Response(200, content=b"not json"),
        lambda request: httpx.Response(200, json=[1]),
    ],
    ids=["transport error with the url", "status", "not json", "misfit"],
)
@pytest.mark.parametrize("call", ["open", "pending", "snapshot"])
def test_control_error_hides_the_password(call: str, handler: Handler) -> None:
    name, action = CALLS[call]
    client = ControlClient(f"http://ann:{SECRET}@memory.invalid/mem", Fake(handler).http)

    assert_no_secret(control_error(name, lambda: action(client)))
