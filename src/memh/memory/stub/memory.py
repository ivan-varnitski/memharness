"""The stub as a ``MemorySystem`` in this process."""

from pathlib import Path
from typing import Any

from memh.memory.base import MemoryClosedError, RunContext
from memh.memory.stub.engine import StubEngine
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    StepContext,
    ToolResult,
    ToolSpec,
    UsageRecord,
)


class StubMemory:
    """One session of a ``StubEngine`` at a time."""

    name: str = "stub"
    version: str = "1"

    def __init__(self, engine: StubEngine) -> None:
        """Use sessions of ``engine``."""
        self._engine = engine
        self._session_id: str | None = None

    @property
    def _session(self) -> str:
        if self._session_id is None:
            raise MemoryClosedError(f"{self.name} has no open session")
        return self._session_id

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        """Start a new empty session."""
        if self._session_id is not None:
            raise RuntimeError(f"{self.name} is already open")
        self._session_id = self._engine.open(ctx, instance_id, scope)

    def tools(self) -> list[ToolSpec]:
        """The engine's tools."""
        return self._engine.tools()

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Run a tool."""
        return self._engine.call(self._session, tool, args)

    def prompt_section(self) -> str:
        """The engine's prompt section."""
        return self._engine.prompt_section()

    def context_injection(self, step: StepContext) -> list[Message]:
        """The best match for the last user message."""
        return self._engine.context_injection(self._session, step)

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        """Wait for the background work."""
        return self._engine.quiesce(self._session, timeout_s)

    def pending(self) -> int:
        """Number of texts not yet processed."""
        return self._engine.pending(self._session)

    def usage(self) -> list[UsageRecord]:
        """Usage of the pretend models."""
        return self._engine.usage(self._session)

    def snapshot(self, path: Path) -> None:
        """Save the state to the new directory ``path``."""
        self._engine.snapshot(self._session, path)

    def restore(self, path: Path, pause_background: bool = False) -> None:
        """Replace the state with the snapshot at ``path``."""
        self._engine.restore(self._session, path, pause_background)

    def close(self) -> None:
        """End the session, if there is one."""
        if self._session_id is not None:
            self._engine.close(self._session_id)
            self._session_id = None
