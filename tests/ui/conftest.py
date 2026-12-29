"""A fake backend, a driver for the ASGI app and a small HTML reader for the web interface.

The test folders are no packages, so what the test files share comes as fixtures.
"""

import asyncio
import copy
import json
import threading
from collections.abc import Callable, Iterable
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}


class FakeBackend:
    """Records every call. `errors[name]` makes that method raise."""

    def __init__(self, folder: Path) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.errors: dict[str, BaseException] = {}
        self.threads: set[int] = set()
        self.values: dict[str, Any] = {
            "models": {
                "agent": {"name": "coder-model", "at": "127.0.0.1:4000", "ok": True},
                "judge": {"name": "judge-model", "at": "10.0.0.7:8080", "ok": False},
            },
            "active": None,
            "new": {"sizes": [{"id": "small", "name": "Small"}], "active": None},
            "plan": {"questions": 37, "download_mb": 12, "start": {"ok": True, "reason": None}},
            "start": "run-started-42",
            "live": {"run": {"id": "r-live", "name": "going", "share": 0.25}},
            "now": {"kind": "question", "position": 3, "of": 12},
            "trace": {"kind": "question", "steps": [{"kind": "ask", "text": "Who?"}]},
            "newest": "r-newest",
            "report": {"run": {"id": "r-1", "name": "first"}, "arms": ["files"]},
            "runs": [{"id": "r-1", "name": "first"}, {"id": "r-2", "name": "second"}],
            "data": {"locomo": {"small": "ready"}},
            "report_file": folder / "stored.html",
            "tables": b"PK\x03\x04 not really a zip \x00\xff",
        }
        (folder / "stored.html").write_text(
            "<!doctype html><title>Stored report 8812</title>", encoding="utf-8"
        )

    def _do(self, name: str, *args: Any) -> Any:
        self.calls.append((name, *args))
        self.threads.add(threading.get_ident())
        if name in self.errors:
            raise self.errors[name]
        return copy.deepcopy(self.values.get(name))

    def work(self) -> list[tuple[Any, ...]]:
        """The calls other than those any page may make for its menu bar."""
        return [call for call in self.calls if call[0] not in ("models", "active")]

    def models(self) -> Any:
        return self._do("models")

    def active(self) -> Any:
        return self._do("active")

    def new(self) -> Any:
        return self._do("new")

    def plan(self, draft: dict[str, Any]) -> Any:
        return self._do("plan", draft)

    def start(self, draft: dict[str, Any]) -> Any:
        return self._do("start", draft)

    def stop(self, run: str) -> None:
        self._do("stop", run)

    def resume(self, run: str) -> None:
        self._do("resume", run)

    def live(self) -> Any:
        return self._do("live")

    def now(self) -> Any:
        return self._do("now")

    def trace(self, run: str, instance: str, arm: str, probe: str, repeat: int) -> Any:
        return self._do("trace", run, instance, arm, probe, repeat)

    def newest(self) -> Any:
        return self._do("newest")

    def report(self, run: str, compare: str | None) -> Any:
        return self._do("report", run, compare)

    def runs(self) -> Any:
        return self._do("runs")

    def data(self) -> Any:
        return self._do("data")

    def fetch(self, benchmark: str, size: str) -> None:
        self._do("fetch", benchmark, size)

    def report_file(self, run: str) -> Any:
        return self._do("report_file", run)

    def tables(self, run: str) -> Any:
        return self._do("tables", run)


class Answer:
    def __init__(self) -> None:
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.body = b""
        self.raised: BaseException | None = None

    @property
    def text(self) -> str:
        return self.body.decode("utf-8")

    def json(self) -> Any:
        return json.loads(self.body)


def call_app(
    app: Any,
    method: str,
    path: str,
    *,
    query: str = "",
    host: str | None = "127.0.0.1:7700",
    headers: Iterable[tuple[str, str]] = (),
    body: bytes = b"",
    endless: bool = False,
) -> Answer:
    """One request straight to the ASGI app, with the path exactly as written.

    With `endless`, the request is cut off after the first piece of the body.
    """
    answer = Answer()
    sent = [(name.lower().encode(), value.encode()) for name, value in headers]
    if host is not None:
        sent.append((b"host", host.encode()))
    if body:
        sent.append((b"content-length", str(len(body)).encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query.encode(),
        "root_path": "",
        "headers": sent,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 7700),
    }

    async def run() -> None:
        first_piece = asyncio.Event()
        finished = asyncio.Event()
        delivered = False

        async def receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await finished.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                answer.status = message["status"]
                answer.headers = {
                    k.decode().lower(): v.decode("latin-1") for k, v in message["headers"]
                }
            elif message["type"] == "http.response.body":
                answer.body += message.get("body", b"")
                if message.get("body"):
                    first_piece.set()
                if not message.get("more_body", False):
                    finished.set()
            elif message["type"] == "http.response.pathsend":
                answer.body += Path(message["path"]).read_bytes()

        task = asyncio.ensure_future(app(scope, receive, send))
        waiting = [task]
        if endless:
            waiting.append(asyncio.ensure_future(first_piece.wait()))
        await asyncio.wait(waiting, timeout=10, return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            task.cancel()
            if not (endless and first_piece.is_set()):
                raise AssertionError(f"{method} {path} did not end")
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as error:
            answer.raised = error
        for other in waiting[1:]:
            other.cancel()

    asyncio.run(run())
    return answer


class Node:
    def __init__(self, tag: str, attrs: dict[str, str], parent: "Node | None") -> None:
        self.tag = tag
        self.attrs = attrs
        self.parent = parent
        self.children: list[Node | str] = []

    def all(self, tag: str | None = None) -> "list[Node]":
        found = []
        for child in self.children:
            if isinstance(child, Node):
                if tag is None or child.tag == tag:
                    found.append(child)
                found += child.all(tag)
        return found

    def text(self) -> str:
        return "".join(c if isinstance(c, str) else c.text() for c in self.children)

    def classes(self) -> list[str]:
        return self.attrs.get("class", "").split()


class _Tree(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root", {}, None)
        self.here = self.root

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = Node(tag, {k: v or "" for k, v in attrs}, self.here)
        self.here.children.append(node)
        if tag not in VOID:
            self.here = node

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.here.children.append(Node(tag, {k: v or "" for k, v in attrs}, self.here))

    def handle_endtag(self, tag: str) -> None:
        node: Node | None = self.here
        while node is not None and node.tag != tag:
            node = node.parent
        if node is not None and node.parent is not None:
            self.here = node.parent

    def handle_data(self, data: str) -> None:
        self.here.children.append(data)


def read_html(text: str) -> Node:
    tree = _Tree()
    tree.feed(text)
    tree.close()
    return tree.root


@pytest.fixture
def backend(tmp_path: Path) -> FakeBackend:
    return FakeBackend(tmp_path)


@pytest.fixture
def app(backend: FakeBackend) -> Any:
    from memh.ui.server import create_app

    return create_app(backend, port=7700)


@pytest.fixture
def request_to() -> Callable[..., Answer]:
    return call_app


@pytest.fixture
def get(app: Any) -> Callable[..., Answer]:
    def _get(path: str, query: str = "") -> Answer:
        return call_app(app, "GET", path, query=query)

    return _get


@pytest.fixture
def post(app: Any) -> Callable[..., Answer]:
    def _post(
        path: str,
        body: bytes = b"{}",
        query: str = "",
        content_type: str | None = "application/json",
    ) -> Answer:
        headers = [] if content_type is None else [("content-type", content_type)]
        return call_app(app, "POST", path, query=query, headers=headers, body=body)

    return _post


@pytest.fixture
def html() -> Callable[[str], Node]:
    return read_html
