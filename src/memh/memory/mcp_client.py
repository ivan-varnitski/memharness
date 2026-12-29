"""Client for the tools that an external memory system serves over MCP."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import shlex
import sys
import threading
import time
from collections.abc import AsyncIterator
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, wait
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx2
from mcp import Client, MCPError, StdioServerParameters
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import INVALID_PARAMS, CallToolResult, TextContent

from memh.schema import ToolResult, ToolSpec

_CLOSE_S = 10.0  # the SDK needs at most about 7 s to end a server that hangs
_HTTP_MARGIN_S = 30.0
_MAX_REASON = 500  # characters of a reason that an error shows
# Levels of dicts and lists in the arguments of a call. Servers and the SDK refuse about 200, which
# would look like a failure of the connection and not like the agent's mistake.
# Pydantic writes fewer levels to JSON on Windows, and those of the request count too.
_MAX_DEPTH = 90 if sys.platform == "win32" else 100


class McpError(RuntimeError):
    """The MCP side is broken; the text names the call and the reason. Never the agent's fault."""


def parse_target(mcp: str) -> str | list[str]:
    """The URL of an ``http(s)://`` target, or the command of a ``stdio:`` one as arguments.

    Raises ValueError for anything else. Its text does not quote ``mcp``, which may hold secrets.
    """
    if mcp.startswith("stdio:"):
        words = shlex.shlex(mcp.removeprefix("stdio:"), posix=True, punctuation_chars=False)
        words.whitespace_split = True
        words.commenters = ""
        if sys.platform == "win32":
            words.escape = ""  # a backslash separates folders there
        command = list(words)
        if not command:
            raise ValueError("there is no command after stdio:")
        return command
    if not mcp.startswith(("http://", "https://")):
        raise ValueError("must be http://..., https://... or stdio:<command line>")
    try:
        host = httpx2.URL(mcp).host
    except httpx2.InvalidURL:
        raise ValueError("the URL cannot be parsed") from None  # its text may quote a password
    if not host:
        raise ValueError("the URL has no host")
    return mcp


class McpConnection:
    """One MCP connection, bound to one session. ``call`` works from several threads at once.

    The SDK wants a connection to be entered and left in the same task, so each has a task of its
    own on the event loop that all connections of the process share. Cancelling the scope of that
    task is how the connection ends, whether by ``close`` or because connecting takes too long.
    """

    def __init__(
        self,
        mcp: str,
        session_id: str,
        *,
        timeout_s: float = 60.0,
        stderr_path: Path | None = None,
    ) -> None:
        """Connect and list the tools. The stderr of a stdio server goes to ``stderr_path``."""
        target = parse_target(mcp)
        self.tools: list[ToolSpec] = []
        self._timeout_s = timeout_s
        self._secrets = _passwords(target)
        self._closed = False
        # These three are used on the event loop only.
        self._scope: anyio.CancelScope | None = None
        self._session: ClientSession | None = None
        self._calls: set[asyncio.Task[Any]] = set()

        ready: Future[list[ToolSpec]] = Future()
        self._loop = _event_loop()
        self._running = asyncio.run_coroutine_threadsafe(
            self._run(_client(target, session_id, timeout_s, stderr_path), ready), self._loop
        )
        either: list[Future[Any]] = [ready, self._running]
        try:
            wait(either, return_when=FIRST_COMPLETED)
        except BaseException:  # an interrupt; nobody else could close this connection
            self.close()
            raise
        if not ready.done():
            self._closed = True
            failure = self._running.exception() or self._no_answer()
            what = "connecting"
            if sys.platform == "win32" and isinstance(target, list):
                what += f" to {target[0]}"  # the error of Windows does not name the program
            raise self._error(what, failure) from failure
        self.tools = ready.result()

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Call a tool. The agent's mistakes come back as error results, all else is raised."""
        if self._closed:
            raise McpError(f"tools/call {tool!r}: the connection is closed")
        names = [spec.name for spec in self.tools]
        if tool not in names:
            content = f"unknown tool: {tool!r}; the tools are {', '.join(names)}"
            return ToolResult(content=content, is_error=True)
        if _too_deep(args):  # first of all, for the steps below recurse
            content = f"{tool}: the arguments are nested too deeply (over {_MAX_DEPTH} levels)"
            return ToolResult(content=content, is_error=True)
        try:
            # Sending a lone surrogate, which JSON arguments can contain, would end the connection.
            json.dumps(args, ensure_ascii=False).encode()
        except UnicodeEncodeError as error:
            return ToolResult(content=f"{tool}: invalid text: {error.reason}", is_error=True)

        request = self._request(tool, copy.deepcopy(args))
        future = asyncio.run_coroutine_threadsafe(request, self._loop)
        try:
            answer, duration_ms = future.result()
            return _tool_result(answer, duration_ms)
        except CancelledError as error:
            raise McpError(f"tools/call {tool!r}: the connection was closed") from error
        except Exception as error:
            if isinstance(error, MCPError) and error.code == INVALID_PARAMS:
                return ToolResult(content=error.message, is_error=True)
            raise self._error(f"tools/call {tool!r}", error) from error
        except BaseException:  # an interrupt: nobody waits for the answer any more
            future.cancel()
            raise

    def close(self) -> None:
        """End the connection and its server process; calls in flight fail."""
        self._closed = True
        self._loop.call_soon_threadsafe(self._leave)
        wait([self._running], timeout=_CLOSE_S)  # does not raise what went wrong while closing

    def _leave(self) -> None:
        if self._scope is not None:
            self._scope.cancel()

    async def _run(
        self, connecting: AbstractAsyncContextManager[Client], ready: Future[list[ToolSpec]]
    ) -> None:
        """The connection's task: enter the client, wait until the scope ends, leave the client."""
        deadline = anyio.current_time() + self._timeout_s
        with anyio.CancelScope(deadline=deadline) as self._scope:
            if self._closed:  # before there was a scope to cancel
                return
            async with connecting as client:
                tools = await _list_tools(client)
                self._scope.deadline = math.inf
                self._session = client.session
                ready.set_result(tools)
                try:
                    await anyio.sleep_forever()
                finally:
                    self._session = None
                    for call in self._calls:
                        call.cancel()

    async def _request(self, tool: str, args: dict[str, Any]) -> tuple[CallToolResult, float]:
        """Send one call; the answer and how many milliseconds it took."""
        if self._session is None:
            raise McpError("the connection is closed")
        task = asyncio.current_task()
        assert task is not None
        self._calls.add(task)
        started = time.perf_counter()
        try:
            with anyio.move_on_after(self._timeout_s):
                # Not Client.call_tool, which may send a call twice.
                answer = await self._session.call_tool(tool, args)
                return answer, (time.perf_counter() - started) * 1000
            raise self._no_answer()
        finally:
            self._calls.discard(task)

    def _no_answer(self) -> McpError:
        return McpError(f"no answer within {self._timeout_s:g} s")

    def _error(self, call: str, error: BaseException) -> McpError:
        """The error for a call: its innermost cause, without the password of the URL, cut."""
        while True:
            if isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            elif error.__cause__ is not None:
                error = error.__cause__
            else:
                break
        reason = str(error)
        if not isinstance(error, McpError | MCPError):
            reason = f"{type(error).__name__}: {reason}"
        for secret in self._secrets:
            reason = reason.replace(secret, "***")
        return McpError(f"{call}: {reason[:_MAX_REASON]}")


_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _event_loop() -> asyncio.AbstractEventLoop:
    """The event loop of all connections, running in a daemon thread since the first of them."""
    global _loop
    with _loop_lock:
        if _loop is None:
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="mcp-client", daemon=True).start()
            _loop = loop
        return _loop


def _passwords(target: str | list[str]) -> list[str]:
    """The password in a URL, as written and decoded; the longer first, it may hold the other."""
    if isinstance(target, list):
        return []
    url = httpx2.URL(target)
    escaped = url.userinfo.decode().partition(":")[2]
    return sorted({escaped, url.password} - {""}, key=len, reverse=True)


@asynccontextmanager
async def _client(
    target: str | list[str], session_id: str, timeout_s: float, stderr_path: Path | None
) -> AsyncIterator[Client]:
    """The SDK's client, connected to ``target`` for one session."""
    # Output schemas are not checked: what a tool answers is the memory system's affair.
    if isinstance(target, str):
        async with httpx2.AsyncClient(
            headers={"X-Memh-Session": session_id},
            trust_env=False,
            # Longer than any call may take, so that it is always the call that times out.
            timeout=timeout_s + _HTTP_MARGIN_S,
        ) as http:
            transport = streamable_http_client(
                target, http_client=http, keep_open_on_network_error=True
            )
            async with Client(transport, validate_tool_results=False) as client:
                yield client
    else:
        # The SDK adds only PATH, HOME and the like to this environment.
        server = StdioServerParameters(
            command=target[0], args=target[1:], env={"MEMH_SESSION_ID": session_id}
        )
        with open(stderr_path or os.devnull, "a", encoding="utf-8") as errlog:
            async with Client(
                stdio_client(server, errlog=errlog), validate_tool_results=False
            ) as client:
                yield client


async def _list_tools(client: Client) -> list[ToolSpec]:
    """All pages of the server's tools."""
    tools: dict[str, ToolSpec] = {}
    cursors: set[str] = set()
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor)
        for tool in page.tools:
            if tool.name in tools:
                raise McpError(f"tools/list: two tools are named {tool.name!r}")
            tools[tool.name] = ToolSpec(
                name=tool.name, description=tool.description or "", parameters=tool.input_schema
            )
        cursor = page.next_cursor
        if cursor is None:
            return list(tools.values())
        if cursor in cursors:
            raise McpError(f"tools/list: the cursor {cursor!r} repeats")
        cursors.add(cursor)


def _too_deep(args: dict[str, Any]) -> bool:
    """True if dicts and lists are nested over ``_MAX_DEPTH`` levels; ``args`` is the first."""
    level: list[Any] = [args]  # all containers of one level, so nothing recurses
    for _ in range(_MAX_DEPTH):
        level = [
            value
            for container in level
            for value in (container.values() if isinstance(container, dict) else container)
            if isinstance(value, dict | list)
        ]
    return bool(level)


def _tool_result(answer: CallToolResult, duration_ms: float) -> ToolResult:
    """What the agent and the harness see of an answer."""
    structured = answer.structured_content
    source_ids: list[str] | None = None
    if isinstance(structured, dict) and "source_ids" in structured:
        given = structured["source_ids"]
        if not isinstance(given, list) or not all(isinstance(one, str) for one in given):
            raise McpError("source_ids is not a list of strings")
        source_ids = list(dict.fromkeys(given))
        structured = {key: value for key, value in structured.items() if key != "source_ids"}

    if answer.content:
        content = "\n".join(
            block.text if isinstance(block, TextContent) else f"[{block.type} content left out]"
            for block in answer.content
        )
    else:
        content = "" if structured is None else json.dumps(structured, ensure_ascii=False)
    return ToolResult(
        content=content,
        source_ids=source_ids,
        duration_ms=duration_ms,
        is_error=bool(answer.is_error),
    )
