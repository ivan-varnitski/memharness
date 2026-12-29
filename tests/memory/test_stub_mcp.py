"""The stub's MCP servers, spoken to with the SDK's client and with bare JSON-RPC."""

import asyncio
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from mcp import Client, MCPError
from mcp.client.streamable_http import streamable_http_client

from memh.memory.base import RunContext
from memh.memory.mcp_client import McpConnection, McpError
from memh.memory.stub import StubEngine, StubServer
from memh.memory.stub.mcp import StubMcpServer
from memh.schema import ToolResult

CTX = RunContext(run_id="r", arm="stub")


def bounded(action: Callable[[], Any], timeout_s: float = 10.0) -> Any:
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


class Gate(StubEngine):
    """A recall of ``wait`` blocks until the gate is opened."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.blocked = threading.Event()

    def call(self, session_id: str, tool: str, args: dict[str, Any]) -> ToolResult:
        if args.get("query") == "wait":
            self.blocked.set()
            assert self.gate.wait(8)
        return super().call(session_id, tool, args)


@pytest.fixture
def engine() -> Iterator[Gate]:
    made = Gate()
    yield made
    made.gate.set()
    made.shutdown()


@pytest.fixture
def server(engine: Gate) -> Iterator[StubMcpServer]:
    made = StubMcpServer(engine)
    made.start()
    yield made
    engine.gate.set()
    bounded(made.close)


def with_client[T](url: str, headers: dict[str, str], use: Callable[[Client], Awaitable[T]]) -> T:
    """Run ``use`` on a client of the SDK itself."""

    async def run() -> T:
        async with httpx2.AsyncClient(headers=headers, trust_env=False, timeout=5) as http:
            async with Client(streamable_http_client(url, http_client=http)) as client:
                return await use(client)

    return bounded(lambda: asyncio.run(asyncio.wait_for(run(), 8)))


def errors_in(error: BaseException) -> list[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        return [leaf for inner in error.exceptions for leaf in errors_in(inner)]
    return [error]


def test_url_port_and_closing(engine: Gate) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    sid = engine.open(CTX, "i", None)

    with StubMcpServer(engine, port=port) as server:
        assert server.url == f"http://127.0.0.1:{port}/mcp"
        with StubMcpServer(engine) as other:
            assert re.fullmatch(r"http://127\.0\.0\.1:\d+/mcp", other.url)
            assert other.url != server.url

    with pytest.raises(McpError):
        bounded(lambda: McpConnection(f"http://127.0.0.1:{port}/mcp", sid, timeout_s=5.0))
    bounded(server.close)  # twice is fine
    StubMcpServer(engine).close()  # and so is closing what never started
    assert engine.pending(sid) == 0  # the engine outlives its servers


def test_the_tools_and_results_are_the_engines(engine: Gate, server: StubMcpServer) -> None:
    sid = engine.open(CTX, "i", None)

    async def use(client: Client) -> None:
        listed = (await client.list_tools()).tools
        assert [(t.name, t.description, t.input_schema) for t in listed] == [
            (spec.name, spec.description, spec.parameters) for spec in engine.tools()
        ]
        saved = await client.call_tool("remember", {"text": "plum", "source_ids": ["s1", "s2"]})
        assert saved.is_error is False
        # None is left out, not sent as null
        assert "source_ids" not in (saved.structured_content or {})
        assert engine.quiesce(sid, 5).done
        found = await client.call_tool("recall", {"query": "plum"})
        assert [block.text for block in found.content] == ["- plum"]
        assert found.structured_content is not None
        assert found.structured_content["source_ids"] == ["s1", "s2"]
        none = await client.call_tool("recall", {"query": "quince"})
        assert none.structured_content is not None
        assert none.structured_content["source_ids"] == []
        bad = await client.call_tool("recall", {"query": 5})
        assert bad.is_error is True

    with_client(server.url, {"X-Memh-Session": sid}, use)


@pytest.mark.parametrize(
    "headers", [{}, {"X-Memh-Session": "never-opened"}], ids=["none", "unknown"]
)
def test_without_a_known_session_it_is_a_protocol_error(
    headers: dict[str, str], engine: Gate, server: StubMcpServer
) -> None:
    engine.open(CTX, "i", None)  # there is a session, which must not be taken instead

    async def use(client: Client) -> None:
        await client.list_tools()
        await client.call_tool("recall", {"query": "x"})

    with pytest.raises(Exception) as caught:
        with_client(server.url, headers, use)

    [error] = errors_in(caught.value)
    assert isinstance(error, MCPError)
    assert error.code != -32602


def test_a_slow_call_does_not_hold_up_other_sessions(engine: Gate, server: StubMcpServer) -> None:
    sessions = [engine.open(CTX, f"i{n}", None) for n in range(2)]
    slow, quick = [bounded(lambda sid=sid: McpConnection(server.url, sid)) for sid in sessions]
    answers: list[str] = []
    thread = threading.Thread(
        target=lambda: answers.append(slow.call("recall", {"query": "wait"}).content), daemon=True
    )
    try:
        thread.start()
        assert engine.blocked.wait(5)

        result = bounded(lambda: quick.call("recall", {"query": "x"}), 3)

        assert result.content == "nothing found"
        assert answers == []
    finally:
        engine.gate.set()
        thread.join(10)
        bounded(slow.close)
        bounded(quick.close)
    assert answers == ["nothing found"]


def test_the_control_plane_queues_many_connections(
    engine: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    backlogs: list[int] = []
    listen = socket.socket.listen

    def spy(self: socket.socket, *given: int) -> None:
        backlogs.extend(given)
        listen(self, *given)

    monkeypatch.setattr(socket.socket, "listen", spy)

    with StubServer(engine):
        pass

    assert backlogs == [128]


# over stdio


@pytest.fixture
def control(engine: Gate) -> Iterator[str]:
    with StubServer(engine) as running:
        yield running.url


class Wire:
    """A stdio server spoken to line by line."""

    def __init__(self, control_url: str, session_id: str) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-m", "memh.memory.stub.mcp", "--control", control_url],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=os.environ | {"MEMH_SESSION_ID": session_id},
            text=True,
        )
        self.lines: list[str] = []

    def send(self, message: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0"} | message) + "\n")
        self.process.stdin.flush()

    def ask(self, number: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.send({"id": number, "method": method, "params": params})
        assert self.process.stdout is not None
        while True:
            line = bounded(self.process.stdout.readline)
            assert line, "the server ended"
            self.lines.append(line)
            answer = json.loads(line)
            if answer.get("id") == number:
                return answer

    def finish(self) -> None:
        """Close stdin and keep what is still printed."""
        try:
            rest, _ = self.process.communicate(timeout=10)
        finally:
            self.process.kill()
        self.lines += rest.splitlines()


def test_the_stdio_server_prints_nothing_but_mcp(engine: Gate, control: str) -> None:
    sid = engine.open(CTX, "i", None)
    wire = Wire(control, sid)
    try:
        hello = {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"},
        }
        assert "result" in wire.ask(1, "initialize", hello)
        wire.send({"method": "notifications/initialized"})
        tools = wire.ask(2, "tools/list", {})["result"]["tools"]
        assert [tool["name"] for tool in tools] == ["remember", "recall"]
        assert [tool["inputSchema"] for tool in tools] == [s.parameters for s in engine.tools()]
        arguments = {"text": "plum", "source_ids": ["s4"]}
        wire.ask(3, "tools/call", {"name": "remember", "arguments": arguments})
        assert engine.quiesce(sid, 5).done
        found = wire.ask(4, "tools/call", {"name": "recall", "arguments": {"query": "plum"}})
        assert found["result"]["structuredContent"]["source_ids"] == ["s4"]
    finally:
        wire.finish()

    assert all(json.loads(line)["jsonrpc"] == "2.0" for line in wire.lines)


def test_the_stdio_server_needs_a_known_session(control: str, tmp_path: Path) -> None:
    command = [sys.executable, "-m", "memh.memory.stub.mcp", "--control", control]
    log = tmp_path / "log"

    def use() -> None:
        connection = McpConnection("stdio:" + shlex.join(command), "never", stderr_path=log)
        try:
            connection.call("recall", {"query": "x"})
        finally:
            connection.close()

    with pytest.raises(McpError):
        bounded(use)
