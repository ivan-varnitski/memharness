"""A memory system in another process: tools over MCP, everything else over the control plane."""

from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memh.memory.base import MemoryClosedError, RunContext
from memh.memory.control import ControlClient
from memh.memory.mcp_client import McpConnection
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    StepContext,
    ToolResult,
    ToolSpec,
    UsageRecord,
)

_MAX_LOG_NAME = 200  # characters of a session ID in a file name


@dataclass(frozen=True)
class _Session:
    id: str
    prompt_section: str
    control: ControlClient
    connection: McpConnection


class ExternalMemory:
    """One session of an external memory system at a time."""

    def __init__(
        self,
        name: str,
        mcp: str,
        control_url: str,
        *,
        work_dir: Path | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        """Connect to nothing yet. The stderr of a stdio server is logged in ``work_dir``."""
        self.name = name
        self.version = "unknown"
        self._mcp = mcp
        self._control_url = control_url
        self._work_dir = work_dir
        self._timeout_s = timeout_s
        self._open_session: _Session | None = None

    @property
    def _session(self) -> _Session:
        if self._open_session is None:
            raise MemoryClosedError(f"{self.name} has no open session")
        return self._open_session

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        """Open a session on the control plane and connect to its tools."""
        if self._open_session is not None:
            raise RuntimeError(f"{self.name} is already open")
        control = ControlClient(self._control_url, timeout_s=self._timeout_s)
        try:
            opened = control.open(ctx, instance_id, scope)
            try:
                connection = McpConnection(
                    self._mcp,
                    opened.session_id,
                    timeout_s=self._timeout_s,
                    stderr_path=self._stderr_path(opened.session_id),
                )
            except BaseException:
                with suppress(Exception):  # the first error is the one that explains
                    control.close_session(opened.session_id)
                raise
        except BaseException:
            control.close()
            raise
        self.version = opened.version
        self._open_session = _Session(opened.session_id, opened.prompt_section, control, connection)

    def tools(self) -> list[ToolSpec]:
        """The tools as they were listed when the session was opened."""
        return self._session.connection.tools

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Run a tool."""
        return self._session.connection.call(tool, args)

    def prompt_section(self) -> str:
        """What the memory system answered when the session was opened."""
        return self._session.prompt_section

    def context_injection(self, step: StepContext) -> list[Message]:
        """The messages the memory system adds before this step."""
        return self._session.control.context_injection(self._session.id, step)

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        """Wait for the background work."""
        return self._session.control.quiesce(self._session.id, timeout_s)

    def pending(self) -> int:
        """How many background items are not done yet."""
        return self._session.control.pending(self._session.id)

    def usage(self) -> list[UsageRecord]:
        """What the session's own model calls have used."""
        return self._session.control.usage(self._session.id)

    def snapshot(self, path: Path) -> None:
        """Save the state to ``path``."""
        self._session.control.snapshot(self._session.id, path)

    def restore(self, path: Path, pause_background: bool = False) -> None:
        """Replace the state with the snapshot at ``path``."""
        self._session.control.restore(self._session.id, path, pause_background)

    def close(self) -> None:
        """Close the connection and then the session, if there is one."""
        session, self._open_session = self._open_session, None
        if session is None:
            return
        try:
            session.connection.close()
        finally:
            try:
                session.control.close_session(session.id)
            finally:
                session.control.close()

    def _stderr_path(self, session_id: str) -> Path | None:
        if self._work_dir is None:
            return None
        self._work_dir.mkdir(parents=True, exist_ok=True)
        # Another program chose the ID, so it must not name a path elsewhere.
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", session_id)[:_MAX_LOG_NAME]
        return self._work_dir / f"{safe}.stderr.log"
