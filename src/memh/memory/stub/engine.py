"""The stub's engine: sessions, their tools and their slow background queues."""

import secrets
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from memh.memory.base import RunContext
from memh.memory.stub.state import Item, State, read_snapshot, write_snapshot
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    StepContext,
    ToolResult,
    ToolSpec,
    UsageRecord,
)

PROMPT_SECTION = """\
You have a memory. Save facts with remember(text, source_ids) and look them up
with recall(query). New texts take a while to become searchable."""


class _Arguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _RememberArguments(_Arguments):
    text: str
    source_ids: list[str] = []


class _RecallArguments(_Arguments):
    query: str
    limit: int = Field(default=5, ge=1)


_TOOLS: dict[str, tuple[str, type[_Arguments]]] = {
    "remember": ("Save a text to memory.", _RememberArguments),
    "recall": ("Search the memory for texts that share words with a query.", _RecallArguments),
}


class UnknownSessionError(LookupError):
    """There is no open session with this ID."""


class _Session:
    def __init__(self) -> None:
        self.state = State()
        self.paused = False
        self.closed = False
        self.thread: threading.Thread


class StubEngine:
    """A small in-process memory with any number of isolated sessions.

    Each session has one thread that processes its queue, taking ``delay_s`` per text.
    """

    def __init__(self, delay_s: float = 0.0) -> None:
        """Create an engine without sessions."""
        self._delay_s = delay_s
        self._held = False
        self._sessions: dict[str, _Session] = {}
        # Guards all of the above and every session; notified whenever any of it changes.
        self._changed = threading.Condition()

    def hold(self) -> None:
        """Stop all background work, in every session."""
        with self._changed:
            self._held = True
            self._changed.notify_all()

    def release(self) -> None:
        """Let background work continue."""
        with self._changed:
            self._held = False
            self._changed.notify_all()

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> str:
        """Start an empty session and return its ID. The stub ignores who it is for."""
        session = _Session()
        session.thread = threading.Thread(target=self._work, args=(session,), daemon=True)
        session_id = secrets.token_urlsafe(16)
        with self._changed:
            self._sessions[session_id] = session
            session.thread.start()
        return session_id

    def tools(self) -> list[ToolSpec]:
        """``remember`` and ``recall``."""
        return [
            ToolSpec(name=name, description=description, parameters=arguments.model_json_schema())
            for name, (description, arguments) in _TOOLS.items()
        ]

    def call(self, session_id: str, tool: str, args: dict[str, Any]) -> ToolResult:
        """Run a tool; the agent's mistakes come back as error results."""
        started = time.perf_counter()
        with self._changed:
            session = self._session(session_id)
            if tool not in _TOOLS:
                names = ", ".join(_TOOLS)
                content = f"unknown tool: {tool!r}; the tools are {names}"
                result = ToolResult(content=content, is_error=True)
            else:
                try:
                    arguments = _TOOLS[tool][1].model_validate(args)
                except ValidationError as error:
                    result = ToolResult(content=f"{tool}: {error}", is_error=True)
                else:
                    result = self._run(session, arguments)
        duration_ms = (time.perf_counter() - started) * 1000
        return result.model_copy(update={"duration_ms": duration_ms})

    def prompt_section(self) -> str:
        """How an agent should use the tools."""
        return PROMPT_SECTION

    def context_injection(self, session_id: str, step: StepContext) -> list[Message]:
        """The best match for the last user message, if there is one."""
        with self._changed:
            state = self._session(session_id).state
            questions = [message.content for message in step.messages if message.role == "user"]
            best = state.recall(questions[-1], limit=1) if questions else []
            return [Message(role="system", content=f"Recalled: {entry.line()}") for entry in best]

    def quiesce(self, session_id: str, timeout_s: float) -> QuiesceStatus:
        """Wait until nothing is pending or ``timeout_s`` has passed."""
        started = time.monotonic()
        # A wait cannot take an endless or enormous timeout; a negative one counts as 0.
        timeout_s = max(0.0, min(timeout_s, threading.TIMEOUT_MAX / 2))
        with self._changed:
            session = self._session(session_id)
            self._changed.wait_for(lambda: session.closed or not session.state.queue, timeout_s)
            self._session(session_id)  # it may have been closed while we waited
            pending = len(session.state.queue)
        return QuiesceStatus(done=not pending, pending=pending, waited_s=time.monotonic() - started)

    def pending(self, session_id: str) -> int:
        """Number of texts not yet processed."""
        with self._changed:
            return len(self._session(session_id).state.queue)

    def usage(self, session_id: str) -> list[UsageRecord]:
        """Usage of the pretend models."""
        with self._changed:
            return self._session(session_id).state.usage()

    def snapshot(self, session_id: str, path: Path) -> None:
        """Save the session's state, queue included, to the new directory ``path``."""
        with self._changed:
            state_json = self._session(session_id).state.to_json()
        write_snapshot(state_json, path)  # outside the lock: the disk may be slow

    def restore(self, session_id: str, path: Path, pause_background: bool = False) -> None:
        """Replace the session's state with the snapshot at ``path``."""
        with self._changed:
            self._session(session_id)  # an unknown session is reported before a bad path
        state = read_snapshot(path)
        with self._changed:
            session = self._session(session_id)
            session.state = state
            session.paused = pause_background
            self._changed.notify_all()

    def close(self, session_id: str) -> None:
        """End the session and stop its thread; an unknown ID is ignored."""
        with self._changed:
            session = self._sessions.pop(session_id, None)
            if session is None:
                return
            session.closed = True
            self._changed.notify_all()
        session.thread.join()

    def shutdown(self) -> None:
        """Close all sessions."""
        with self._changed:
            session_ids = list(self._sessions)
        for session_id in session_ids:
            self.close(session_id)

    def _session(self, session_id: str) -> _Session:
        if session_id not in self._sessions:
            raise UnknownSessionError(f"unknown session: {session_id!r}")
        return self._sessions[session_id]

    def _run(self, session: _Session, arguments: _Arguments) -> ToolResult:
        if isinstance(arguments, _RememberArguments):
            return self._remember(session, arguments)
        assert isinstance(arguments, _RecallArguments)
        return self._recall(session.state, arguments)

    def _remember(self, session: _Session, arguments: _RememberArguments) -> ToolResult:
        session.state.queue.append(Item(text=arguments.text, source_ids=arguments.source_ids))
        self._changed.notify_all()
        return ToolResult(content="saved; it will be searchable once processed")

    def _recall(self, state: State, arguments: _RecallArguments) -> ToolResult:
        best = state.recall(arguments.query, arguments.limit)
        lines = [f"- {entry.line()}" for entry in best] or ["nothing found"]
        if state.queue:
            lines.append(f"({len(state.queue)} items still pending)")
        source_ids = dict.fromkeys(source_id for entry in best for source_id in entry.source_ids)
        return ToolResult(content="\n".join(lines), source_ids=list(source_ids))

    def _may_work(self, session: _Session) -> bool:
        return not (self._held or session.paused or session.closed)

    def _work(self, session: _Session) -> None:
        """The session's thread: process the queue until the session is closed."""
        with self._changed:
            while not session.closed:
                if session.state.queue and self._may_work(session):
                    self._process_next(session)
                else:
                    self._changed.wait()

    def _process_next(self, session: _Session) -> None:
        """Spend ``delay_s`` on the oldest item, giving up if that work is no longer wanted.

        The lock is free during the wait.
        """
        state = session.state

        def interrupted() -> bool:
            # A restore puts a new State in place, so work for the old one is dropped.
            return session.state is not state or not self._may_work(session)

        started = time.monotonic()
        if not self._changed.wait_for(interrupted, self._delay_s):
            state.process_next(wall_s=time.monotonic() - started)
            self._changed.notify_all()
