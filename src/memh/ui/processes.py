"""The processes of `memh run` that the page starts, each of which goes on when the server ends."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import IO, Any

from memh.config import RunConfig
from memh.events import EventReader
from memh.runner import safe_name
from memh.ui.backend import Refused
from memh.ui.draft import to_yaml

COMMAND = (sys.executable, "-c", "from memh.cli import app; app()")

# Holds the configurations and logs of the runs that were started here.
_OWN_FOLDER = ".ui"
_PAUSE_S = 0.05
_ERROR = "error: "
_ADDRESS = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")

if sys.platform == "win32":
    # Ctrl-C in the terminal of the server must not reach the run, and no window opens for it.
    _FLAGS = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
else:
    _FLAGS = 0


class Started:
    """A process that was started, and the run that it works on once that has begun."""

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        log: Path,
        look: Callable[[], str | None],
        resumed: str | None,
    ) -> None:
        """`look` finds the ID of the run once it has begun; `resumed` is known from the start."""
        self.resumed = resumed
        self._process = process
        self._log = log
        self._look = look
        self._looking = threading.Lock()  # what `look` has read it does not find again
        self._run: str | None = None
        # An ended process stays as a zombie until whoever started it has asked for its end.
        threading.Thread(target=process.wait, daemon=True).start()

    def is_pending(self) -> bool:
        """Return True if the process lives and its run has not begun."""
        return self._process.poll() is None and self._begun() is None

    def wait(self, patience_s: float) -> str:
        """Wait until the run has begun and return its ID.

        Raises:
            Refused: the process ended before that, or it takes too long, but then it goes on.
        """
        deadline = time.monotonic() + patience_s
        while True:
            # Asked before looking, because an ended process has written all that it will.
            ended = self._process.poll() is not None
            run = self._begun()
            if run is not None:
                return run
            if ended:
                raise Refused(_last_words(self._log))
            if time.monotonic() >= deadline:
                raise Refused(f"The run did not start in time. See {self._log}.")
            time.sleep(_PAUSE_S)

    def _begun(self) -> str | None:
        with self._looking:
            if self._run is None:
                self._run = self._look()
            return self._run


class Processes:
    """Starts processes and remembers the last one, of which the caller starts one at a time."""

    def __init__(self, runs_root: Path, data_root: Path, command: Sequence[str]) -> None:
        self._root = runs_root
        self._data_root = data_root
        self._command = command
        self._last: Started | None = None

    def start(self, config: RunConfig) -> Started:
        """Start a new run."""
        self._root.mkdir(parents=True, exist_ok=True)
        return self._spawn(config, [], _new_run(self._root, config.run_name))

    def resume(self, run_dir: Path, config: RunConfig) -> Started:
        """Go on with what a run did last."""
        run = run_dir.name
        events = EventReader(run_dir)
        options = ["--resume-run", run, *_options_of_last(_starts(events))]
        return self._spawn(config, options, lambda: run if _starts(events) else None, run)

    def is_pending(self) -> bool:
        """Return True if the last process lives and its run has not begun."""
        return self._last is not None and self._last.is_pending()

    def is_resuming(self, run: str) -> bool:
        """Return True if that process is to go on with this run, whose results it may open."""
        last = self._last
        return last is not None and last.resumed == run and last.is_pending()

    def _spawn(
        self,
        config: RunConfig,
        options: Sequence[str],
        look: Callable[[], str | None],
        resumed: str | None = None,
    ) -> Started:
        folder = self._root.absolute() / _OWN_FOLDER
        folder.mkdir(exist_ok=True)
        name = safe_name(config.run_name)
        file, log = folder / f"{name}.yaml", folder / f"{name}.log"
        with _private(file) as output:
            output.write(to_yaml(config).encode("utf-8"))
        folders = ["--data-dir", str(self._data_root), "--runs-dir", str(self._root)]
        with _private(log) as output:
            process = subprocess.Popen(
                [*self._command, "run", str(file), "--report", *folders, *options],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                # On Windows a file gets the old code page, which does not have every character.
                env=os.environ | {"PYTHONIOENCODING": "utf-8"},
                start_new_session=True,  # Windows has the flags instead
                creationflags=_FLAGS,
            )
        self._last = Started(process, log, look, resumed)
        return self._last


def without_addresses(text: str) -> str:
    """Return a text for the page without its addresses, which can hold a password."""
    return _ADDRESS.sub("(address)", text)


@contextmanager
def _private(path: Path) -> Iterator[IO[bytes]]:
    """Open a file for new content that only its owner can read. Windows keeps its own rights."""
    with open(path, "wb", opener=partial(os.open, mode=0o600)) as file:
        path.chmod(0o600)  # one that was there keeps its rights, but it is empty now
        yield file


def _new_run(root: Path, run_name: str) -> Callable[[], str | None]:
    """Return a function that gives the ID of a run of this name that begins from now on."""
    known = {path.name for path in root.iterdir()}
    readers: dict[str, EventReader] = {}

    def look() -> str | None:
        for path in root.iterdir():
            if path.name in known:
                continue
            events = readers.setdefault(path.name, EventReader(path))
            try:
                starts = _starts(events)
            except OSError:  # a file, or a folder of somebody else
                continue
            if any(start.get("run_name") == run_name for start in starts):
                return path.name
        return None

    return look


def _starts(events: EventReader) -> list[dict[str, Any]]:
    """Return the starts of the run among the events that are new."""
    return [event for event in events.read() if event.get("kind") == "run_started"]


def _options_of_last(starts: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the options that a run was started with last, none without a start."""
    if not starts:
        return []
    last = starts[-1]
    benchmarks = dict.fromkeys(instance["benchmark"] for instance in last["instances"])
    options = [text for name in benchmarks for text in ("--only", name)]
    options += [text for name in last["arms"] for text in ("--arm", name)]
    return [*options, "--no-judge"] if last.get("judging") == "off" else options


def _last_words(log: Path) -> str:
    """Return why a process ended, by the last error in its log or else the last line."""
    text = log.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    errors = [line.removeprefix(_ERROR) for line in lines if line.startswith(_ERROR)]
    said = (errors or lines or [f"The run ended without a word. See {log}."])[-1]
    return without_addresses(said)
