"""The stub's tools over MCP: streamable HTTP beside the engine, or stdio in a process of its own.

``python -m memh.memory.stub.mcp --control <url>`` serves the session in ``MEMH_SESSION_ID``.
"""

import argparse
import os
import socket
import threading
from collections.abc import Callable
from typing import Any, Self

import anyio
import anyio.to_thread
import httpx
import uvicorn
from mcp import MCPError
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    INTERNAL_ERROR,
    INVALID_REQUEST,
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)

from memh.memory.stub.engine import StubEngine, UnknownSessionError
from memh.schema import ToolResult, ToolSpec


def _make_server(
    session_of: Callable[[Any], str],
    list_tools: Callable[[str], list[ToolSpec]],
    call: Callable[[str, str, dict[str, Any]], ToolResult],
) -> Server[Any]:
    """An MCP server over two blocking functions, which get the session of each request."""

    async def run[T](function: Callable[..., T], ctx: Any, *args: Any) -> T:
        # In a worker thread, so that a slow call does not hold up other sessions.
        try:
            return await anyio.to_thread.run_sync(
                function, session_of(ctx), *args, abandon_on_cancel=True
            )
        except UnknownSessionError as error:
            raise MCPError(INVALID_REQUEST, str(error)) from error
        except httpx.HTTPError as error:
            raise MCPError(INTERNAL_ERROR, f"{type(error).__name__}: {error}") from error

    async def on_list_tools(ctx: Any, params: PaginatedRequestParams | None) -> ListToolsResult:
        return ListToolsResult(
            tools=[
                Tool(name=spec.name, description=spec.description, input_schema=spec.parameters)
                for spec in await run(list_tools, ctx)
            ]
        )

    async def on_call_tool(ctx: Any, params: CallToolRequestParams) -> CallToolResult:
        result = await run(call, ctx, params.name, params.arguments or {})
        ids = result.source_ids
        return CallToolResult(
            content=[TextContent(type="text", text=result.content)],
            structured_content=None if ids is None else {"source_ids": ids},
            is_error=result.is_error,
        )

    return Server("memh-stub", on_list_tools=on_list_tools, on_call_tool=on_call_tool)


class StubMcpServer:
    """Serves an engine's tools over MCP on 127.0.0.1, in a background thread.

    The ``X-Memh-Session`` header of each request names the session.
    """

    def __init__(self, engine: StubEngine, port: int = 0) -> None:
        """Serve ``engine`` on ``port`` once started; 0 means any free port."""
        self._engine = engine
        self._port = port
        self._socket: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """Where the server listens."""
        if self._socket is None:
            raise RuntimeError("the server is not started")
        return f"http://127.0.0.1:{self._socket.getsockname()[1]}/mcp"

    def start(self) -> None:
        """Start serving."""
        if self._socket is not None:
            raise RuntimeError("the server is already started")

        def session_of(ctx: Any) -> str:
            session_id: str | None = ctx.request.headers.get("X-Memh-Session")
            if session_id is None:
                raise UnknownSessionError("there is no X-Memh-Session header")
            return session_id

        def list_tools(session_id: str) -> list[ToolSpec]:
            self._engine.pending(session_id)  # raises if there is no such session
            return self._engine.tools()

        # Stateless: the header says all there is to know about a request.
        app = _make_server(session_of, list_tools, self._engine.call).streamable_http_app(
            stateless_http=True, json_response=True
        )
        config = uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=1)
        self._server = uvicorn.Server(config)
        # It listens from here on; requests wait until the thread is ready for them.
        self._socket = socket.create_server(("127.0.0.1", self._port))
        self._thread = threading.Thread(
            target=self._server.run, args=([self._socket],), daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        """Stop serving; the engine stays usable."""
        if self._socket is None or self._server is None or self._thread is None:
            return
        self._server.should_exit = True
        self._thread.join()
        self._socket.close()
        self._socket = self._server = self._thread = None

    def __enter__(self) -> Self:
        """Start serving."""
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop serving."""
        self.close()


async def _serve_stdio(http: httpx.Client, session_id: str) -> None:
    """Serve one session on stdin and stdout, forwarding everything to the control plane."""

    def list_tools(session_id: str) -> list[ToolSpec]:
        response = http.get("/stub/tools", params={"session_id": session_id})
        response.raise_for_status()
        return [ToolSpec.model_validate(tool) for tool in response.json()["tools"]]

    def call(session_id: str, tool: str, args: dict[str, Any]) -> ToolResult:
        request = {"session_id": session_id, "tool": tool, "args": args}
        response = http.post("/stub/call", json=request)
        response.raise_for_status()
        return ToolResult.model_validate(response.json())

    server = _make_server(lambda ctx: session_id, list_tools, call)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    """Run the stdio server until stdin ends."""
    parser = argparse.ArgumentParser(description="The stub memory's tools over MCP on stdio.")
    parser.add_argument("--control", required=True, help="URL of the stub's control plane")
    control: str = parser.parse_args().control
    session_id = os.environ.get("MEMH_SESSION_ID")
    if not session_id:
        parser.error("MEMH_SESSION_ID is not set")
    # No time-out: how long a call may take is for the client to say.
    with httpx.Client(base_url=control, trust_env=False, timeout=None) as http:
        anyio.run(_serve_stdio, http, session_id)


if __name__ == "__main__":
    main()
