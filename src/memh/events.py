"""The events of a run: one JSON line for each thing that happens, for whoever watches it."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, Self

EVENTS_NAME = "events.jsonl"


class EventError(Exception):
    """An event could not be written, which ends the run."""


class EventSink(Protocol):
    """Takes the events of a run: IDs, numbers and categories, never the text of anything."""

    def write(self, kind: str, **fields: Any) -> None:
        """Take one event."""
        ...


class NoEvents:
    """A sink that drops everything."""

    def write(self, kind: str, **fields: Any) -> None:
        """Drop the event."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


class EventLog:
    """Appends events to the file of a run. Safe to share between threads.

    After a failed write every other one fails too, so that nothing follows a gap.

    Raises:
        EventError: the file cannot be opened or written.
    """

    def __init__(self, run_dir: Path, now: Callable[[], datetime] = _utc_now) -> None:
        self._now = now
        self._lock = threading.Lock()
        self._failure: str | None = None
        path = run_dir / EVENTS_NAME
        try:
            before = path.read_bytes() if path.exists() else b""
            # Without a buffer, which would try a failed line again when it is closed.
            self._file = path.open("ab", buffering=0)
        except OSError as error:
            raise EventError(_describe(error)) from error
        self._last = _last_number(before)
        # A killed run left a cut-off line, which the next event must not join.
        self._start = b"\n" if before and not before.endswith(b"\n") else b""

    def __enter__(self) -> Self:
        """Return the log itself."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the file."""
        self.close()

    def write(self, kind: str, **fields: Any) -> None:
        """Append one event with the next number and the present time."""
        with self._lock:
            if self._failure is not None:
                raise EventError(self._failure)
            number = self._last + 1
            at = self._now().astimezone(UTC).isoformat()
            event = {"n": number, "at": at, "kind": kind, **fields}
            rest = memoryview(self._start + json.dumps(event).encode() + b"\n")
            try:
                while rest:  # a full disk may take a part of the line before it is an error
                    rest = rest[self._file.write(rest) :]
            except OSError as error:
                self._failure = _describe(error)
                raise EventError(self._failure) from error
            self._last, self._start = number, b""

    def close(self) -> None:
        """Close the file."""
        self._file.close()


class EventReader:
    """Reads the events of a run while they are written; it never changes the file."""

    def __init__(self, run_dir: Path) -> None:
        self._path = run_dir / EVENTS_NAME
        self._offset = 0  # the end of the last complete line that was read

    def read(self) -> list[dict[str, Any]]:
        """Return the events of the complete lines that are new since the last call."""
        try:
            with self._path.open("rb") as file:
                file.seek(self._offset)
                new = file.read()
        except FileNotFoundError:
            return []
        complete = new[: new.rfind(b"\n") + 1]
        self._offset += len(complete)
        events = map(_parse, complete.split(b"\n"))
        return [event for event in events if event is not None]


def _describe(error: OSError) -> str:
    reason = " ".join((error.strerror or str(error)).split())
    return f"cannot write {EVENTS_NAME}: {reason}"


def _parse(line: bytes) -> dict[str, Any] | None:
    """Return the JSON object in a line, or None if it holds none."""
    try:
        event = json.loads(line.decode("utf-8"))
    except (ValueError, RecursionError):  # ValueError: no UTF-8 or no JSON
        return None
    return event if isinstance(event, dict) else None


def _last_number(content: bytes) -> int:
    """Return the number of the last valid line, or 0 if there is none."""
    for line in reversed(content.split(b"\n")):
        event = _parse(line)
        if event is not None and isinstance(event.get("n"), int):
            return int(event["n"])
    return 0
