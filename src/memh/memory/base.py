"""The contract every memory system implements."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    Source,
    StepContext,
    ToolResult,
    ToolSpec,
    UsageRecord,
)


class RunContext(BaseModel):
    """Which run and arm a memory session belongs to."""

    model_config = {"frozen": True, "extra": "forbid"}

    run_id: str
    arm: str


class MemoryClosedError(RuntimeError):
    """A memory system was used without an open session."""


@runtime_checkable
class MemorySystem(Protocol):
    """A memory system under evaluation."""

    name: str
    version: str

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        """Start a fresh, isolated memory for one instance."""
        ...

    def tools(self) -> list[ToolSpec]:
        """Tools exposed to the agent."""
        ...

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Run one tool for the agent."""
        ...

    def prompt_section(self) -> str:
        """Usage instructions for the shared system prompt."""
        ...

    def context_injection(self, step: StepContext) -> list[Message]:
        """Messages pushed into the context at this step."""
        ...

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        """Wait until background work is done or the timeout expires."""
        ...

    def pending(self) -> int:
        """Number of background items not yet processed."""
        ...

    def usage(self) -> list[UsageRecord]:
        """Internal model usage, per model."""
        ...

    def snapshot(self, path: Path) -> None:
        """Save the full state to ``path``."""
        ...

    def restore(self, path: Path, pause_background: bool = False) -> None:
        """Replace this session's state with the snapshot at ``path``."""
        ...

    def close(self) -> None:
        """End the session."""
        ...


@runtime_checkable
class HarnessWritten(Protocol):
    """A memory that the harness writes sources into directly."""

    def write_sources(self, sources: Sequence[Source]) -> None:
        """Store the sources verbatim."""
        ...


def usage_since(before: Sequence[UsageRecord], after: Sequence[UsageRecord]) -> list[UsageRecord]:
    """Return what each model used between two readings of ``usage()``, in the order of *after*.

    A model without any change is left out.

    Raises:
        ValueError: a total went down, a model of *before* is missing from *after*, or a model
            appears twice in one reading.
    """
    for reading in (before, after):
        counts = Counter(record.model for record in reading)
        repeated = [model for model, count in counts.items() if count > 1]
        if repeated:
            raise ValueError(f"usage reports more than once: {', '.join(map(repr, repeated))}")
    earlier = {record.model: record for record in before}
    missing = [model for model in earlier if model not in {record.model for record in after}]
    if missing:
        raise ValueError(f"usage no longer reports: {', '.join(map(repr, missing))}")
    differences: list[UsageRecord] = []
    for total in after:
        start = earlier.get(total.model) or UsageRecord(
            model=total.model, tokens_in=0, tokens_out=0, calls=0, wall_s=0.0
        )
        spent = UsageRecord(
            model=total.model,
            tokens_in=total.tokens_in - start.tokens_in,
            tokens_out=total.tokens_out - start.tokens_out,
            calls=total.calls - start.calls,
            wall_s=total.wall_s - start.wall_s,
            gpu_s=None if total.gpu_s is None else total.gpu_s - (start.gpu_s or 0.0),
        )
        amounts = (spent.tokens_in, spent.tokens_out, spent.calls, spent.wall_s, spent.gpu_s or 0.0)
        if min(amounts) < 0:
            raise ValueError(f"usage of {total.model!r} went down")
        if any(amounts):
            differences.append(spent)
    return differences
