"""The live file of a run: what the model is writing at this moment, for whoever watches it."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

LIVE_NAME = "live.json"

# At most ten writes a second, for the whole file.
_PAUSE_S = 0.1
_KEPT_CHARACTERS = 2000

# On Windows a file that somebody has open can be neither replaced nor removed, and one that is
# being replaced cannot be opened. Each takes only a moment.
_PATIENCE_S = 0.1
_RETRY_S = 0.001


def _utc_now() -> datetime:
    return datetime.now(UTC)


class LiveFile:
    """Shows the reply that each thread is receiving. Safe to share between threads.

    The file is only for watching, so one that cannot be written is no error.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._path = run_dir / LIVE_NAME
        self._beside = run_dir / f"{LIVE_NAME}.tmp"
        self._clock = clock
        self._now = now
        self._lock = threading.Lock()
        self._thread = threading.local()  # `where`: what the thread works on, if it is in a job
        self._replies: dict[int, dict[str, Any]] = {}  # by thread
        self._written_at: float | None = None

    def __enter__(self) -> Self:
        """Remove what a killed run left and return the live file itself."""
        self.close()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Remove the file."""
        self.close()

    @contextmanager
    def job(self, **where: Any) -> Iterator[None]:
        """Say what this thread works on: the instance, the arm, and the probe or source."""
        self._thread.where = {"probe": None, "source": None, **where}
        try:
            yield
        finally:
            self.done()
            self._thread.where = None

    def wrote(self, text: str, tool: str | None) -> None:
        """Show the whole reply so far, or the arguments so far of its call of `tool`.

        Outside of a job nothing is shown.
        """
        where = getattr(self._thread, "where", None)
        if where is None:
            return
        thread = threading.get_ident()
        with self._lock:
            before = self._replies.get(thread)
            self._replies[thread] = {
                **where,
                "doing": "write" if tool is None else "call",
                "tool": tool,
                "text": text[-_KEPT_CHARACTERS:],
                "since": self._now().astimezone(UTC).isoformat() if not before else before["since"],
            }
            if self._written_at is None or self._clock() - self._written_at >= _PAUSE_S:
                self._write()

    def done(self) -> None:
        """Remove the reply of this thread, which is complete, at once."""
        with self._lock:
            if self._replies.pop(threading.get_ident(), None) is not None:
                self._write()

    def close(self) -> None:
        """Remove the file."""
        with self._lock:
            self._replies.clear()
            for path in (self._path, self._beside):
                with suppress(OSError):  # it is not there, or cannot be removed
                    _patiently(path.unlink)

    def _write(self) -> None:
        """Replace the file as a whole, so that nobody reads half of it."""
        self._written_at = self._clock()
        content = _dump({"jobs": list(self._replies.values())})
        with suppress(OSError):  # the run does not depend on this file
            self._beside.write_text(content, encoding="utf-8")
            _patiently(lambda: self._beside.replace(self._path))


def _patiently[T](action: Callable[[], T]) -> T:
    """Do it, on Windows again for a moment while somebody else has the file."""
    deadline = time.monotonic() + _PATIENCE_S
    while True:
        try:
            return action()
        except PermissionError:
            if sys.platform != "win32" or time.monotonic() >= deadline:
                raise
        time.sleep(_RETRY_S)


def _dump(value: Any) -> str:
    """Return the JSON of `value` with whole characters: a lone surrogate becomes U+FFFD.

    A reply may be cut within a character, whose two halves then come one after the other.
    """
    text = json.dumps(value, ensure_ascii=False)
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def read_live(run_dir: Path) -> list[dict[str, Any]]:
    """Return the replies that are coming now; none if the file is missing or cannot be read."""
    try:
        text = _patiently(lambda: (run_dir / LIVE_NAME).read_text(encoding="utf-8"))
        content = json.loads(text)
        content = json.loads(_dump(content))  # an escape in the file may be a lone surrogate
    except (OSError, ValueError, RecursionError):  # ValueError: no UTF-8 or no JSON
        return []
    jobs = content.get("jobs") if isinstance(content, dict) else None
    return [job for job in jobs if isinstance(job, dict)] if isinstance(jobs, list) else []
