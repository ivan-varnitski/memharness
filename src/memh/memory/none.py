"""The arm without memory: the agent has only what the question says."""

from pathlib import Path
from typing import Any

from memh.memory.base import MemoryClosedError, RunContext
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    StepContext,
    ToolResult,
    ToolSpec,
    UsageRecord,
)


class NoMemory:
    """A memory system that keeps nothing and offers the agent nothing."""

    name: str = "none"
    version: str = "1"

    def __init__(self) -> None:
        """Start without a session."""
        self._is_open = False

    def _require_open(self) -> None:
        if not self._is_open:
            raise MemoryClosedError(f"{self.name} has no open session")

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        """Start a session."""
        if self._is_open:
            raise RuntimeError(f"{self.name} is already open")
        self._is_open = True

    def tools(self) -> list[ToolSpec]:
        """No tools."""
        return []

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Return an error result: no tool exists."""
        self._require_open()
        content = f"unknown tool: {tool!r}; there are no memory tools"
        return ToolResult(content=content, is_error=True, duration_ms=0.0)

    def prompt_section(self) -> str:
        """Nothing to explain."""
        return ""

    def context_injection(self, step: StepContext) -> list[Message]:
        """Push nothing."""
        self._require_open()
        return []

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        """Return at once: there is no background work."""
        self._require_open()
        return QuiesceStatus(done=True, pending=0, waited_s=0.0)

    def pending(self) -> int:
        """Always 0."""
        self._require_open()
        return 0

    def usage(self) -> list[UsageRecord]:
        """No models are used."""
        self._require_open()
        return []

    def snapshot(self, path: Path) -> None:
        """Make an empty directory at ``path``, which must not exist yet."""
        self._require_open()
        path.mkdir(parents=True)

    def restore(self, path: Path, pause_background: bool = False) -> None:
        """Check that ``path`` is a directory; there is no state to replace."""
        self._require_open()
        if not path.is_dir():
            raise FileNotFoundError(f"not a snapshot directory: {path}")

    def close(self) -> None:
        """End the session, if there is one."""
        self._is_open = False
