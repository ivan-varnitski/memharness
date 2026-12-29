"""The HTTP control plane of the stub, on a real server on 127.0.0.1."""

import re
import socket
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from memh.memory.base import RunContext
from memh.memory.stub import StubEngine, StubServer
from memh.memory.stub.engine import UnknownSessionError
from memh.schema import Message, QuiesceStatus, Scope, StepContext, UsageRecord

WAIT_S = 10.0
OPEN = {"run_id": "run-1", "arm": "stub", "instance_id": "i1", "scope": None}
STEP = {"phase": "answer", "step": 1, "messages": [{"role": "user", "content": "plum?"}]}


class SpyEngine(StubEngine):
    """Records what the server opens, announces quiesce calls and can be made to fail."""

    def __init__(self) -> None:
        super().__init__()
        self.opened: list[tuple[RunContext, str, Scope | None]] = []
        self.quiescing = threading.Semaphore(0)
        self.failure: Exception | None = None

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> str:
        self.opened.append((ctx, instance_id, scope))
        return super().open(ctx, instance_id, scope)

    def quiesce(self, session_id: str, timeout_s: float) -> QuiesceStatus:
        self.quiescing.release()
        return super().quiesce(session_id, timeout_s)

    def usage(self, session_id: str) -> list[UsageRecord]:
        if self.failure is not None:
            raise self.failure
        return super().usage(session_id)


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


def client_for(url: str) -> httpx.Client:
    return httpx.Client(base_url=url, timeout=WAIT_S, trust_env=False)


@pytest.fixture
def client(server: StubServer) -> Iterator[httpx.Client]:
    with client_for(server.url) as made:
        yield made


def post(client: httpx.Client, address: str, body: dict[str, Any]) -> dict[str, Any]:
    response = client.post(address, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def get(client: httpx.Client, address: str, sid: str) -> dict[str, Any]:
    response = client.get(address, params={"session_id": sid})
    assert response.status_code == 200, response.text
    return response.json()


def open_session(client: httpx.Client) -> str:
    return post(client, "/open", OPEN)["session_id"]


@pytest.fixture
def sid(client: httpx.Client) -> str:
    return open_session(client)


def remember(engine: StubEngine, sid: str, text: str) -> None:
    assert not engine.call(sid, "remember", {"text": text}).is_error


def recalled(engine: StubEngine, sid: str, query: str) -> str:
    return engine.call(sid, "recall", {"query": query}).content


def assert_error(response: httpx.Response, status: int) -> str:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert isinstance(body["error"], str) and body["error"]
    return body["error"]


# serving


def test_url_and_engine_outlives_the_server(engine: SpyEngine) -> None:
    server = StubServer(engine)
    server.start()
    try:
        url = server.url
        match = re.fullmatch(r"http://127\.0\.0\.1:(\d+)", url)
        assert match and int(match[1]) > 0
        with client_for(url) as client:
            sid = open_session(client)
    finally:
        server.close()

    with client_for(url) as client, pytest.raises(httpx.ConnectError):
        client.get("/pending", params={"session_id": sid})
    remember(engine, sid, "plum")
    assert engine.quiesce(sid, WAIT_S).done


def test_leaving_the_context_stops_serving(engine: SpyEngine) -> None:
    with StubServer(engine) as server:
        url = server.url
        with client_for(url) as client:
            sid = open_session(client)

    with client_for(url) as client, pytest.raises(httpx.ConnectError):
        client.post("/close", json={"session_id": sid})
    assert engine.pending(sid) == 0


def test_a_given_port_is_used(engine: SpyEngine) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    with StubServer(engine, port=port) as server, client_for(server.url) as client:
        assert server.url == f"http://127.0.0.1:{port}"
        assert open_session(client)


def test_two_servers_on_free_ports(engine: SpyEngine) -> None:
    with StubServer(engine) as first, StubServer(engine) as second:
        assert first.url != second.url
        with client_for(first.url) as one, client_for(second.url) as two:
            sid = open_session(one)
            assert get(two, "/pending", sid) == {"pending": 0}


def test_several_requests_are_served_at_once(
    engine: SpyEngine, server: StubServer, client: httpx.Client, tmp_path: Path
) -> None:
    engine.hold()
    sessions = [open_session(client), open_session(client)]
    for sid in sessions:
        remember(engine, sid, "plum")
    answers: dict[str, httpx.Response] = {}

    def wait(sid: str) -> None:
        with client_for(server.url) as own:
            answers[sid] = own.post(
                "/quiesce", json={"session_id": sid, "timeout_s": 60}, timeout=30
            )

    threads = [threading.Thread(target=wait, args=(sid,), daemon=True) for sid in sessions]
    for thread in threads:
        thread.start()
    try:
        # both are inside the engine at the same time, and more requests still get through
        for _ in sessions:
            assert engine.quiescing.acquire(timeout=5)
        for sid in sessions:
            assert get(client, "/pending", sid) == {"pending": 1}
            post(client, "/snapshot", {"session_id": sid, "path": str(tmp_path / sid)})
        assert open_session(client)
        assert answers == {}
    finally:
        engine.release()
        for thread in threads:
            thread.join(WAIT_S)

    assert not any(thread.is_alive() for thread in threads)
    assert [answers[sid].json()["done"] for sid in sessions] == [True, True]


def test_nothing_is_printed(
    engine: SpyEngine,
    client: httpx.Client,
    sid: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    get(client, "/pending", sid)
    client.get("/nowhere")
    client.get("/open")
    client.put("/open", json=OPEN)
    client.post("/open", content=b"{")
    client.get("/pending", params={"session_id": "nope"})
    engine.failure = ValueError("boom")
    client.get("/usage", params={"session_id": sid})

    assert capsys.readouterr() == ("", "")


# calls


def test_open(engine: SpyEngine, client: httpx.Client) -> None:
    first = post(client, "/open", OPEN)
    second = post(
        client,
        "/open",
        {"run_id": "r2", "arm": "brain", "instance_id": "q-7", "scope": {"audience": "team"}},
    )
    third = post(client, "/open", {"run_id": "r3", "arm": "a", "instance_id": "z"})

    for answer in (first, second, third):
        assert set(answer) == {"session_id", "version", "prompt_section"}
        assert answer["version"] == "1"
        assert answer["prompt_section"] == engine.prompt_section()
        assert engine.pending(answer["session_id"]) == 0
    assert len({first["session_id"], second["session_id"], third["session_id"]}) == 3
    assert engine.opened == [
        (RunContext(run_id="run-1", arm="stub"), "i1", None),
        (RunContext(run_id="r2", arm="brain"), "q-7", Scope(audience="team")),
        (RunContext(run_id="r3", arm="a"), "z", None),
    ]


def test_quiesce_pending_and_usage(engine: SpyEngine, client: httpx.Client, sid: str) -> None:
    assert get(client, "/usage", sid) == {"records": []}
    engine.hold()
    remember(engine, sid, "plum")
    remember(engine, sid, "pear")
    assert get(client, "/pending", sid) == {"pending": 2}

    status = post(client, "/quiesce", {"session_id": sid, "timeout_s": 0})
    assert set(status) == {"done", "pending", "waited_s"}
    assert (status["done"], status["pending"]) == (False, 2)

    engine.release()
    status = post(client, "/quiesce", {"session_id": sid, "timeout_s": 7.5})
    assert (status["done"], status["pending"]) == (True, 0)
    assert get(client, "/pending", sid) == {"pending": 0}
    answer = get(client, "/usage", sid)
    assert set(answer) == {"records"}
    records = [UsageRecord.model_validate(record) for record in answer["records"]]
    assert records == engine.usage(sid)
    assert [(r.model, r.calls) for r in records] == [("stub-embedder", 2), ("stub-summarizer", 2)]


def test_snapshot_and_restore(
    engine: SpyEngine, client: httpx.Client, sid: str, tmp_path: Path
) -> None:
    path = str(tmp_path / "snäp shot")
    engine.hold()
    remember(engine, sid, "plum")
    assert post(client, "/snapshot", {"session_id": sid, "path": path}) == {}
    other = open_session(client)

    body = {"session_id": other, "path": path, "pause_background": True}
    assert post(client, "/restore", body) == {}
    engine.release()
    status = post(client, "/quiesce", {"session_id": other, "timeout_s": 0.1})
    assert (status["done"], status["pending"]) == (False, 1)

    # left out: not paused
    assert post(client, "/restore", {"session_id": other, "path": path}) == {}
    assert post(client, "/quiesce", {"session_id": other, "timeout_s": WAIT_S})["done"]
    assert recalled(engine, other, "plum") == "- plum"

    engine.hold()
    body = {"session_id": other, "path": path, "pause_background": False}
    assert post(client, "/restore", body) == {}
    engine.release()
    assert post(client, "/quiesce", {"session_id": other, "timeout_s": WAIT_S})["done"]


def test_context_injection(engine: SpyEngine, client: httpx.Client, sid: str) -> None:
    body = {"session_id": sid, "step": STEP}
    assert post(client, "/context_injection", body) == {"messages": []}
    remember(engine, sid, "plum jam")
    assert engine.quiesce(sid, WAIT_S).done

    answer = post(client, "/context_injection", body)

    assert set(answer) == {"messages"}
    [message] = [Message.model_validate(item) for item in answer["messages"]]
    assert [message] == engine.context_injection(sid, StepContext.model_validate(STEP))
    assert message.content.startswith("Recalled:") and "plum jam" in message.content


def test_close(engine: SpyEngine, client: httpx.Client, sid: str) -> None:
    other = open_session(client)

    assert post(client, "/close", {"session_id": sid}) == {}

    with pytest.raises(UnknownSessionError):
        engine.pending(sid)
    assert post(client, "/close", {"session_id": sid}) == {}
    assert post(client, "/close", {"session_id": "never-there"}) == {}
    assert get(client, "/pending", other) == {"pending": 0}


# errors

POSTS = ["/open", "/quiesce", "/snapshot", "/restore", "/context_injection", "/close"]


def good_body(address: str, sid: str, tmp_path: Path) -> dict[str, Any]:
    bodies: dict[str, dict[str, Any]] = {
        "/open": OPEN,
        "/quiesce": {"session_id": sid, "timeout_s": 0},
        "/snapshot": {"session_id": sid, "path": str(tmp_path / "s")},
        "/restore": {"session_id": sid, "path": str(tmp_path / "s")},
        "/context_injection": {"session_id": sid, "step": STEP},
        "/close": {"session_id": sid},
    }
    return bodies[address]


@pytest.mark.parametrize("address", POSTS)
@pytest.mark.parametrize(
    "content",
    [b"", b"{", b"not json", b"\xff\xfe\x00", b"[]", b"3", b"null", b'"text"'],
)
def test_a_body_that_is_no_json_object_is_400(
    address: str, content: bytes, client: httpx.Client
) -> None:
    assert_error(client.post(address, content=content), 400)


@pytest.mark.parametrize(
    ("address", "field"),
    [
        ("/open", "run_id"),
        ("/open", "arm"),
        ("/open", "instance_id"),
        ("/quiesce", "session_id"),
        ("/quiesce", "timeout_s"),
        ("/snapshot", "session_id"),
        ("/snapshot", "path"),
        ("/restore", "session_id"),
        ("/restore", "path"),
        ("/context_injection", "session_id"),
        ("/context_injection", "step"),
        ("/close", "session_id"),
    ],
)
def test_a_missing_field_is_400(
    address: str, field: str, client: httpx.Client, sid: str, tmp_path: Path
) -> None:
    body = dict(good_body(address, sid, tmp_path))
    del body[field]

    assert_error(client.post(address, json=body), 400)


@pytest.mark.parametrize("address", POSTS)
def test_an_unknown_field_is_400(
    address: str, engine: SpyEngine, client: httpx.Client, sid: str, tmp_path: Path
) -> None:
    body = good_body(address, sid, tmp_path) | {"extra": 1}

    assert_error(client.post(address, json=body), 400)

    assert len(engine.opened) == 1
    assert engine.pending(sid) == 0  # not closed
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize(
    ("address", "field", "value"),
    [
        ("/open", "run_id", 1),
        ("/open", "arm", None),
        ("/open", "instance_id", ["i"]),
        ("/open", "scope", "team"),
        ("/open", "scope", {}),
        ("/open", "scope", {"audience": 5}),
        ("/open", "scope", {"audience": "a", "more": "b"}),
        ("/quiesce", "session_id", 5),
        ("/quiesce", "timeout_s", "1"),
        ("/quiesce", "timeout_s", None),
        ("/quiesce", "timeout_s", True),
        ("/snapshot", "path", 5),
        ("/snapshot", "session_id", None),
        ("/restore", "path", None),
        ("/restore", "pause_background", "yes"),
        ("/restore", "pause_background", 1),
        ("/context_injection", "step", "now"),
        ("/context_injection", "step", {"phase": "answer", "step": 1}),
        ("/context_injection", "step", STEP | {"phase": "dreaming"}),
        ("/context_injection", "step", STEP | {"extra": 1}),
        ("/close", "session_id", ["x"]),
    ],
)
def test_a_wrongly_typed_field_is_400(
    address: str, field: str, value: Any, client: httpx.Client, sid: str, tmp_path: Path
) -> None:
    body = good_body(address, sid, tmp_path) | {field: value}

    assert_error(client.post(address, json=body), 400)


@pytest.mark.parametrize("address", ["/pending", "/usage"])
@pytest.mark.parametrize("query", ["", "?", "?session=abc"])
def test_a_missing_session_id_in_a_query_is_400(
    address: str, query: str, client: httpx.Client
) -> None:
    assert_error(client.get(address + query), 400)


@pytest.mark.parametrize("state", ["closed", "never opened"])
@pytest.mark.parametrize(
    "address", ["/quiesce", "/snapshot", "/restore", "/context_injection", "/pending", "/usage"]
)
def test_an_unknown_session_is_404(
    address: str,
    state: str,
    engine: SpyEngine,
    client: httpx.Client,
    sid: str,
    tmp_path: Path,
) -> None:
    engine.snapshot(sid, tmp_path / "s")
    gone = "no-such-session"
    if state == "closed":
        gone = open_session(client)
        post(client, "/close", {"session_id": gone})

    if address in ("/pending", "/usage"):
        response = client.get(address, params={"session_id": gone})
    else:
        body = good_body(address, gone, tmp_path)
        if address == "/snapshot":
            body = body | {"path": str(tmp_path / "new")}
        response = client.post(address, json=body)

    assert_error(response, 404)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize(
    ("method", "address"),
    [
        ("GET", "/"),
        ("GET", "/nowhere"),
        ("POST", "/nowhere"),
        ("POST", "/openx"),
        ("POST", "/open/extra"),
        ("GET", "/pending/abc"),
    ],
)
def test_an_unknown_address_is_404(method: str, address: str, client: httpx.Client) -> None:
    assert_error(client.request(method, address, json={}), 404)


@pytest.mark.parametrize(
    ("method", "address"),
    [("GET", address) for address in POSTS]
    + [("POST", "/pending"), ("POST", "/usage")]
    + [("PUT", "/open"), ("DELETE", "/close"), ("PATCH", "/pending")],
)
def test_the_wrong_method_is_405(method: str, address: str, client: httpx.Client) -> None:
    assert_error(client.request(method, address), 405)


def test_snapshot_to_an_existing_path_is_500(
    client: httpx.Client, sid: str, tmp_path: Path
) -> None:
    response = client.post("/snapshot", json={"session_id": sid, "path": str(tmp_path)})

    assert assert_error(response, 500).startswith("FileExistsError: ")


def test_restore_of_no_snapshot_is_500(client: httpx.Client, sid: str, tmp_path: Path) -> None:
    body = {"session_id": sid, "path": str(tmp_path / "missing")}

    assert assert_error(client.post("/restore", json=body), 500).startswith("FileNotFoundError: ")


@pytest.mark.parametrize(
    "failure",
    [ValueError("boom"), TypeError("boom"), KeyError("boom"), RuntimeError("boom")],
    ids=["ValueError", "TypeError", "KeyError", "RuntimeError"],
)
def test_any_other_failure_is_500_with_type_and_message(
    failure: Exception, engine: SpyEngine, client: httpx.Client, sid: str
) -> None:
    engine.failure = failure

    response = client.get("/usage", params={"session_id": sid})

    assert assert_error(response, 500) == f"{type(failure).__name__}: {failure}"
    engine.failure = None
    assert get(client, "/usage", sid) == {"records": []}


def test_errors_leave_the_server_working(client: httpx.Client, sid: str) -> None:
    requests: list[Callable[[], httpx.Response]] = [
        lambda: client.post("/open", content=b"{"),
        lambda: client.get("/open"),
        lambda: client.put("/open", json=OPEN),
        lambda: client.post("/nowhere", json={"a": "b" * 1000}),
        lambda: client.post("/pending", json={"session_id": sid}),
    ]
    for request in requests * 3:
        assert request().status_code >= 400

    assert get(client, "/pending", sid) == {"pending": 0}
    assert open_session(client)
