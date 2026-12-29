"""What an invented run uses instead of real things: a clock, a model and a memory with a script."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, Any

from memh.memory.base import RunContext
from memh.memory.folder import CURATED_PROMPT_SECTION, PROMPT_SECTION
from memh.memory.none import NoMemory
from memh.models.base import ModelReply
from memh.schema import Message, ToolResult, ToolSpec
from memh.trace import TraceWriter, trace_path
from memh.ui.demo_script import Agent

_FOLDER_TOOLS = ("list_dir", "grep", "read_file", "write_file")
_EXTERNAL_TOOLS = ("remember", "recall", "open_source")
_EXTERNAL_SECTION = (
    "Your memory is a service with three tools: remember, recall and open_source.\n"
    "When new material arrives, save what you may need later.\n"
    "What recall finds names its source_id, which you give as a citation."
)


class RunClock:
    """The time in a run, which passes only when something in the run takes time."""

    def __init__(
        self, begun: datetime, pause: Callable[[datetime], None] = lambda due: None
    ) -> None:
        """`pause` is called with the next moment before the time moves on to it."""
        self._begun = self._time = begun
        self._pause = pause

    def __call__(self) -> datetime:
        """Return the present time."""
        return self._time

    def seconds(self) -> float:
        """Return how long the run has gone on."""
        return (self._time - self._begun).total_seconds()

    def wait(self, seconds: float) -> None:
        """Let time pass."""
        due = self._time + timedelta(seconds=seconds)
        self._pause(due)
        self._time = due


class OpenTraces(TraceWriter):
    """Keeps the file of the last record open, for the run of one thread.

    To open it for every record takes most of the time of a run in which nothing is waited for.
    """

    def __init__(self, traces_dir: Path, *, watched: bool) -> None:
        """If the run is not `watched`, its records can be in a file later than they are written."""
        super().__init__(traces_dir)
        self._folder = traces_dir
        self._buffering = 0 if watched else -1
        self._stream: str | None = None
        self._file: IO[bytes] | None = None

    def write(self, stream: str, record: dict[str, Any]) -> None:
        """Append a record to the file of its stream."""
        if self._file is None or stream != self._stream:
            self.close()
            path = trace_path(self._folder, stream)
            self._file, self._stream = path.open("ab", buffering=self._buffering), stream
        self._file.write(json.dumps(record).encode() + b"\n")

    def close(self) -> None:
        """Close the file."""
        if self._file is not None:
            self._file.close()
            self._file = None


class ScriptedModel:
    """A model client whose replies are written already."""

    def __init__(self, model: str, clock: RunClock) -> None:
        self.model = model
        self._clock = clock
        self._replies: Iterator[ModelReply] = iter(())

    def prepare(self, replies: Iterable[ModelReply]) -> None:
        """Take over what it says next."""
        self._replies = iter(replies)

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        seed: int,
        max_tokens: int | None = None,
    ) -> ModelReply:
        """Return the next reply after the time that it takes."""
        reply = next(self._replies)
        self._clock.wait(reply.latency_ms / 1000)
        return reply


class ScriptedMemory(NoMemory):
    """A memory that keeps nothing; the results of its tools are written already."""

    def __init__(self, agent: Agent, run_id: str) -> None:
        super().__init__()
        self._section = PROMPT_SECTION
        if agent.external:
            self._section = _EXTERNAL_SECTION
        elif agent.curates:
            self._section = CURATED_PROMPT_SECTION
        names = _EXTERNAL_TOOLS if agent.external else _FOLDER_TOOLS
        self._tools = [ToolSpec(name=name, description="", parameters={}) for name in names]
        self._results: Iterator[ToolResult] = iter(())
        self.open(RunContext(run_id=run_id, arm=agent.arm), "", None)

    def prepare(self, results: Iterable[ToolResult]) -> None:
        """Take over what its tools return next."""
        self._results = iter(results)

    def tools(self) -> list[ToolSpec]:
        """Return the tools that the script calls."""
        return self._tools

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Return the next result."""
        return next(self._results)

    def prompt_section(self) -> str:
        """Return how the agent is told to use it."""
        return self._section
