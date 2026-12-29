"""One process at a time works on a run; others can see that it does, and ask it to stop."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Self

_LOCK_NAME = "run.lock"
_STOP_NAME = "stop"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# `is_running` holds the lock for a moment, which must not look like another run.
_PATIENCE_S = 1.0
_PAUSE_S = 0.02

# Two threads that call `is_running` at once must not take each other for the run.
_asking = threading.Lock()


class RunBusyError(Exception):
    """Another process is working on the run."""


class RunStopped(Exception):
    """The run was asked to stop; the text is its ID."""


if sys.platform == "win32":
    import msvcrt

    def _try_lock(fd: int, *, shared: bool = False) -> bool:
        """Lock the first byte of a file just opened; False if it is locked already.

        There is no `shared` lock here: whoever only looks takes the same one for a moment.
        """
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except PermissionError:
            return False
        return True

    def _unlock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fd: int, *, shared: bool = False) -> bool:
        """Lock an open file; False if it is locked already, also by this process.

        Several can have a `shared` lock at once, but none beside another lock.
        """
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class RunLock:
    """Held by whoever works on a run; the operating system frees it when the process ends.

    Entering forgets an old request to stop, and sets the time of the file if the system lets it.

    Raises:
        RunBusyError: somebody else holds the lock.
    """

    def __init__(self, run_dir: Path) -> None:
        self._run_dir = run_dir
        self._fd: int | None = None

    def __enter__(self) -> Self:
        """Take the lock, waiting a moment if it is not free."""
        fd = os.open(self._run_dir / _LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            deadline = time.monotonic() + _PATIENCE_S
            while not _try_lock(fd):
                if time.monotonic() >= deadline:
                    raise RunBusyError(f"another process is working on run {self._run_dir.name}")
                time.sleep(_PAUSE_S)
            with suppress(OSError):  # the file may be another user's; only the display needs it
                _set_time(self._run_dir / _LOCK_NAME)
            (self._run_dir / _STOP_NAME).unlink(missing_ok=True)
        except BaseException:
            os.close(fd)  # which also frees the lock
            raise
        self._fd = fd
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Free the lock and leave its file."""
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                _unlock(fd)
            finally:
                os.close(fd)


def is_running(run_dir: Path) -> bool:
    """Return True if a process is working on the run."""
    try:
        fd = os.open(run_dir / _LOCK_NAME, os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        with _asking:
            free = _try_lock(fd, shared=True)  # so that others who look see no run
            if free:
                _unlock(fd)
    finally:
        os.close(fd)
    return not free


def working_since(run_dir: Path) -> datetime | None:
    """Return when the process that works on the run took the lock, None if there is none."""
    if not is_running(run_dir):
        return None
    changed_ns = (run_dir / _LOCK_NAME).stat().st_mtime_ns
    # In whole numbers and rounded down, so that no later time of the clock looks earlier.
    return _EPOCH + timedelta(microseconds=changed_ns // 1000)


def _set_time(path: Path) -> None:
    """Give a file the present time of the clock, which is finer than what the system would set."""
    now_ns = time.time_ns()
    # By its path, because Windows takes no descriptor here.
    os.utime(path, ns=(now_ns, now_ns))


def ask_to_stop(run_dir: Path) -> None:
    """Ask the process that works on the run to finish what is running and stop."""
    (run_dir / _STOP_NAME).touch()


def stop_requested(run_dir: Path) -> bool:
    """Return True if the run was asked to stop since it began."""
    return (run_dir / _STOP_NAME).exists()


def stop_point(run_dir: Path) -> Callable[[], None]:
    """Return a function that raises `RunStopped` once the run was asked to stop."""

    def check() -> None:
        if stop_requested(run_dir):
            raise RunStopped(run_dir.name)

    return check
