"""The stub's HTTP control plane: JSON requests in, calls on the engine, JSON answers out."""

import json
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import parse_qsl

from pydantic import BaseModel, ConfigDict, ValidationError

from memh.memory.base import RunContext
from memh.memory.stub.engine import StubEngine, UnknownSessionError
from memh.memory.stub.memory import StubMemory
from memh.schema import Scope, StepContext


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Open(_Request):
    run_id: str
    arm: str
    instance_id: str
    scope: Scope | None = None


class _Session(_Request):
    session_id: str


class _Quiesce(_Session):
    timeout_s: float


class _Snapshot(_Session):
    path: str


class _Restore(_Snapshot):
    pause_background: bool = False


class _Injection(_Session):
    step: StepContext


class _Call(_Session):
    tool: str
    args: dict[str, Any]


def _open(engine: StubEngine, request: _Open) -> dict[str, Any]:
    ctx = RunContext(run_id=request.run_id, arm=request.arm)
    return {
        "session_id": engine.open(ctx, request.instance_id, request.scope),
        "version": StubMemory.version,
        "prompt_section": engine.prompt_section(),
    }


def _quiesce(engine: StubEngine, request: _Quiesce) -> dict[str, Any]:
    return engine.quiesce(request.session_id, request.timeout_s).model_dump(mode="json")


def _snapshot(engine: StubEngine, request: _Snapshot) -> dict[str, Any]:
    engine.snapshot(request.session_id, Path(request.path))
    return {}


def _restore(engine: StubEngine, request: _Restore) -> dict[str, Any]:
    engine.restore(request.session_id, Path(request.path), request.pause_background)
    return {}


def _context_injection(engine: StubEngine, request: _Injection) -> dict[str, Any]:
    messages = engine.context_injection(request.session_id, request.step)
    return {"messages": [message.model_dump(mode="json") for message in messages]}


def _pending(engine: StubEngine, request: _Session) -> dict[str, Any]:
    return {"pending": engine.pending(request.session_id)}


def _usage(engine: StubEngine, request: _Session) -> dict[str, Any]:
    return {"records": [r.model_dump(mode="json") for r in engine.usage(request.session_id)]}


def _close(engine: StubEngine, request: _Session) -> dict[str, Any]:
    engine.close(request.session_id)
    return {}


def _stub_tools(engine: StubEngine, request: _Session) -> dict[str, Any]:
    engine.pending(request.session_id)  # raises if there is no such session
    return {"tools": [tool.model_dump(mode="json") for tool in engine.tools()]}


def _stub_call(engine: StubEngine, request: _Call) -> dict[str, Any]:
    result = engine.call(request.session_id, request.tool, request.args)
    return result.model_dump(mode="json")


# address: (method, what the request must look like, what to do with it)
_ENDPOINTS: dict[str, tuple[str, type[_Request], Callable[[StubEngine, Any], dict[str, Any]]]] = {
    # Not part of the contract: how the stub's own stdio MCP server reaches the engine. A real
    # memory system serves its tools over MCP only and has no such addresses.
    "/stub/tools": ("GET", _Session, _stub_tools),
    "/stub/call": ("POST", _Call, _stub_call),
    # The contract.
    "/open": ("POST", _Open, _open),
    "/quiesce": ("POST", _Quiesce, _quiesce),
    "/snapshot": ("POST", _Snapshot, _snapshot),
    "/restore": ("POST", _Restore, _restore),
    "/context_injection": ("POST", _Injection, _context_injection),
    "/pending": ("GET", _Session, _pending),
    "/usage": ("GET", _Session, _usage),
    "/close": ("POST", _Session, _close),
}


def _answer(
    engine: StubEngine, method: str, target: str, body: bytes
) -> tuple[int, dict[str, Any]]:
    """The status and JSON answer for one request."""
    address, _, query = target.partition("?")
    if address not in _ENDPOINTS:
        return 404, {"error": f"unknown address: {address}"}
    expected_method, request_type, action = _ENDPOINTS[address]
    if method != expected_method:
        return 405, {"error": f"{address} takes {expected_method}, not {method}"}
    try:
        if method == "GET":
            request = request_type.model_validate(dict(parse_qsl(query, keep_blank_values=True)))
        else:
            # strict: true is not a number and 1 is not a boolean, at any depth
            request = request_type.model_validate_json(body, strict=True)
    except ValidationError as error:
        return 400, {"error": str(error)}
    try:
        return 200, action(engine, request)
    except UnknownSessionError as error:
        return 404, {"error": str(error)}
    except Exception as error:  # not hidden: the client is told what failed
        return 500, {"error": f"{type(error).__name__}: {error}"}


class _HttpServer(ThreadingHTTPServer):
    request_queue_size = 128  # the default of 5 refuses connections when many sessions start

    def __init__(self, engine: StubEngine, port: int) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.engine = engine

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A client that stopped waiting is normal and not worth a traceback.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    server: _HttpServer

    def __getattr__(self, name: str) -> Callable[[], None]:
        # The base class looks up do_GET, do_POST and so on: every method goes the same way.
        if name.startswith("do_"):
            return self._serve
        raise AttributeError(name)

    def log_message(self, format: str, *args: Any) -> None:
        """Print nothing."""

    def _serve(self) -> None:
        # Read the body even if it will not be used: closing on unread data resets the connection.
        length = self.headers.get("Content-Length", "0")
        if length.isdecimal():
            body = self.rfile.read(int(length))
            status, answer = _answer(self.server.engine, self.command, self.path, body)
        else:
            status, answer = 400, {"error": f"bad Content-Length: {length}"}
        content = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)


class StubServer:
    """Serves the control plane of an engine on 127.0.0.1, in a background thread."""

    def __init__(self, engine: StubEngine, port: int = 0) -> None:
        """Serve ``engine`` on ``port`` once started; 0 means any free port."""
        self._engine = engine
        self._port = port
        self._server: _HttpServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """Where the server listens."""
        if self._server is None:
            raise RuntimeError("the server is not started")
        return f"http://127.0.0.1:{self._server.server_port}"

    def start(self) -> None:
        """Start serving."""
        if self._server is not None:
            raise RuntimeError("the server is already started")
        self._server = _HttpServer(self._engine, self._port)
        # The interval is how soon serve_forever notices that it should stop.
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.05,), daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        """Stop serving; the engine stays usable."""
        if self._server is None or self._thread is None:
            return
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        self._server = self._thread = None

    def __enter__(self) -> Self:
        """Start serving."""
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop serving."""
        self.close()
