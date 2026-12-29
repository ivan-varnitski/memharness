"""The runs in a folder: the list of them, and starting, stopping and resuming one.

`results` reads what a run has stored, and `processes` holds the processes that were started.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memh.config import RunConfig
from memh.events import EVENTS_NAME
from memh.runlock import ask_to_stop, is_running
from memh.store import DB_NAME, ResultStore
from memh.timing import Timings
from memh.ui.backend import RUN_IN_PROGRESS, Refused
from memh.ui.live import LiveRun, common_size
from memh.ui.processes import COMMAND, Processes
from memh.ui.results import IN_USE, NEVER_BEGAN, Facts, InUse, opened, read_config, read_facts

REPORT_NAME = "report.html"
# The second one holds what a killed run had not brought into the first one yet.
RESULT_NAMES = (DB_NAME, f"{DB_NAME}.wal")

# A folder with one of these is a run.
_MARKS = (DB_NAME, EVENTS_NAME, "run.lock")
_TIME = re.compile(r"-(\d{8}T\d{6})(?:-\d+)?\Z")

_NOT_GOING_ON = "This run is not going on."
_FINISHED = "This run is finished."
_ONLY_DRY = "This was only a dry run."
_NO_RESULTS = "This run has no results yet."
_BAD_EVENTS = "The events of this run cannot be read."

type _Entry = dict[str, Any]
type _Entries = list[_Entry]
type Signature = tuple[tuple[int, int] | None, ...]


@dataclass(frozen=True)
class _Known:
    """What is known of one run."""

    entry: _Entry  # what the list shows
    dry: bool = False
    complete: bool = True  # False if the results were in use


class Runs:
    """The runs in one folder; safe to use from several threads.

    Looking at a run changes none of its files, and the results of one that goes on are not opened.
    """

    def __init__(
        self,
        runs_root: Path,
        data_root: Path,
        *,
        command: Sequence[str] = COMMAND,
        patience_s: float = 60.0,
    ) -> None:
        """`command` is `memh`, and `patience_s` how long a started run may take to begin."""
        self._root = runs_root
        self._patience_s = patience_s
        self._processes = Processes(runs_root, data_root, command)
        self._starting = threading.Lock()  # held while a process is started
        self._locks: dict[str, threading.RLock] = {}  # by run, for its results and the two below
        self._kept: dict[str, tuple[Signature, _Known]] = {}  # the runs at rest
        self._watched: dict[str, LiveRun] = {}  # those that go on

    # Looking

    def list(self) -> _Entries:
        """Return what the list of runs shows, the newest first."""
        timings = Timings.load(self._root)
        return [dict(self._look(run_dir, timings).entry) for run_dir in _folders(self._root)]

    def active(self) -> str | None:
        """Return the ID of the newest run that goes on."""
        found = (run_dir.name for run_dir in _folders(self._root) if _goes_on(run_dir))
        return next(found, None)

    def newest(self) -> str | None:
        """Return the ID of the newest run with results that does not go on; a dry run has none."""
        timings = Timings.load(self._root)
        for run_dir in _folders(self._root):
            if not (run_dir / DB_NAME).is_file() or self.is_busy(run_dir.name):
                continue
            if not self._look(run_dir, timings).dry:
                return run_dir.name
        return None

    def folder(self, run: str) -> Path:
        """Return the folder of a run.

        Raises:
            KeyError: there is no such run.
        """
        # Looked up and not put together, so that no name leads anywhere else.
        for run_dir in _folders(self._root):
            if run_dir.name == run:
                return run_dir
        raise KeyError(f"There is no run {run}.")

    def is_busy(self, run: str) -> bool:
        """Return True if a process works on a run or was just started for it."""
        return self._processes.is_resuming(run) or _goes_on(self._root / run)

    @contextmanager
    def at_rest(self, run: str) -> Iterator[Path]:
        """Give the folder of a run whose results nobody else here opens in the meantime.

        Raises:
            KeyError: there is no such run.
            Refused: it goes on, or it has no results.
        """
        run_dir = self.folder(run)
        with self._lock(run):
            if self.is_busy(run):
                raise InUse(IN_USE)
            if not (run_dir / DB_NAME).is_file():
                raise Refused(_NO_RESULTS)
            yield run_dir

    @contextmanager
    def results(self, run: str, tables: Sequence[str]) -> Iterator[ResultStore]:
        """Give a copy of some tables of a run.

        Raises:
            KeyError: there is no such run.
            Refused: it goes on, it has no results, or they cannot be read, also by the caller.
        """
        with self.at_rest(run) as run_dir, opened(run_dir, tables) as store:
            yield store

    def _lock(self, run: str) -> threading.RLock:
        return self._locks.setdefault(run, threading.RLock())

    def _look(self, run_dir: Path, timings: Timings) -> _Known:
        """Return what is known of one run, read again only if something changed."""
        run = run_dir.name
        with self._lock(run):
            busy = self.is_busy(run)
            files = signature(run_dir, (EVENTS_NAME, *RESULT_NAMES, REPORT_NAME))
            if not busy and run in self._kept and self._kept[run][0] == files:
                return self._kept[run][1]
            known = self._read(run_dir, timings, busy)
            # A run that began in the meantime can end without a change of its files.
            going_on = busy or known.entry["state"] in ("running", "stopping")
            if known.complete and not going_on:
                self._kept[run] = files, known
            return known

    def _read(self, run_dir: Path, timings: Timings, busy: bool) -> _Known:
        run = run_dir.name
        entry = _blank(run)
        has_results = (run_dir / DB_NAME).is_file()
        dry, complete, errors = False, True, None
        try:
            state, errors = self._follow(run_dir, timings, busy)
            if state is not None:
                entry |= _from_events(state)
            elif busy:
                entry["state"] = "running"
            elif not has_results:
                raise Refused(NEVER_BEGAN)
            if has_results and not busy:
                if self.is_busy(run):  # it has begun just now
                    raise InUse(IN_USE)
                facts = read_facts(run_dir)
                entry |= {"best": facts.best, "verdict": facts.verdict}
                if state is None:
                    entry |= _from_results(facts, reported=(run_dir / REPORT_NAME).is_file())
                    dry = not facts.tried
        except InUse as refused:
            complete = False
            if entry["state"] is None:  # an old run without events, of which nothing is known now
                entry["problem"] = str(refused)
        except Refused as refused:
            return _Known(_blank(run) | {"problem": str(refused)})
        # One that finished with errors can try these again.
        unfinished = entry["state"] in ("stopped", "failed")
        unfinished |= entry["state"] == "finished" and bool(errors)
        entry["can_resume"] = unfinished and has_results and not busy and not dry
        return _Known(entry, dry, complete)

    def _follow(
        self, run_dir: Path, timings: Timings, busy: bool
    ) -> tuple[dict[str, Any] | None, int | None]:
        """Return the state of a run by its events, and how many errors its last end counted.

        The events of a busy run are read once.
        """
        live = self._watched.pop(run_dir.name, None) or LiveRun(run_dir, timings)
        try:
            live.refresh()
            state = live.state()
        except Exception as error:  # any field can be missing in a file that is damaged
            raise Refused(_BAD_EVENTS) from error
        if busy:
            self._watched[run_dir.name] = live
        return state, live.errors

    # Starting and stopping

    def start(self, config: RunConfig) -> str:
        """Start a run in a process of its own and return its ID once it has begun.

        Raises:
            Refused: another run goes on, or this one did not begin; the text says why.
        """
        with self._starting:
            self._refuse_beside_another()
            return self._processes.start(config).wait(self._patience_s)

    def stop(self, run: str) -> None:
        """Ask a run to stop.

        Raises:
            KeyError: there is no such run.
            Refused: it does not go on.
        """
        run_dir = self.folder(run)
        if not _goes_on(run_dir):
            raise Refused(_NOT_GOING_ON)
        ask_to_stop(run_dir)

    def resume(self, run: str) -> None:
        """Go on with the benchmarks and arms that a run had last, once it has begun again.

        Raises:
            KeyError: there is no such run.
            Refused: a run goes on, this one has nothing left to do or cannot be read, or it did
                not begin.
        """
        self.folder(run)  # an unknown one is that, also beside another run
        with self._starting:
            self._refuse_beside_another()
            # Until the process is there: from then on the run counts as busy.
            with self.at_rest(run) as run_dir:
                known = self._look(run_dir, Timings.load(self._root))
                if known.entry["problem"] is not None:
                    raise Refused(known.entry["problem"])
                if known.dry:
                    raise Refused(_ONLY_DRY)
                if not known.entry["can_resume"]:
                    raise Refused(_FINISHED)
                started = self._processes.resume(run_dir, read_config(run_dir))
            started.wait(self._patience_s)

    def _refuse_beside_another(self) -> None:
        if self._processes.is_pending() or self.active() is not None:
            raise Refused(RUN_IN_PROGRESS)


# Folders


def _folders(root: Path) -> list[Path]:
    """Return the folders of the runs, the newest first by the time in their names."""
    if not root.is_dir():
        return []
    found = sorted((path for path in root.iterdir() if _is_run(path)), key=lambda one: one.name)
    return sorted(found, key=_time_of, reverse=True)  # which keeps the order of equal ones


def _is_run(path: Path) -> bool:
    """Return True for the folder of a run, False also if that cannot be told."""
    if path.name.startswith("."):
        return False
    try:
        return path.is_dir() and any((path / mark).exists() for mark in _MARKS)
    except OSError:  # nobody but its owner can look into it
        return False


def _time_of(run_dir: Path) -> str:
    found = _TIME.search(run_dir.name)
    return "" if found is None else found[1]


def _goes_on(run_dir: Path) -> bool:
    try:
        return is_running(run_dir)
    except OSError:  # a strange lock file of one folder must not hide the other runs
        return False


def signature(run_dir: Path, names: Sequence[str]) -> Signature:
    """Return the sizes and times of some files of a run, which tell whether one has changed."""
    return tuple(_size_and_time(run_dir / name) for name in names)


def _size_and_time(path: Path) -> tuple[int, int] | None:
    try:
        found = path.stat()
    except OSError:  # it is not there
        return None
    return found.st_size, found.st_mtime_ns


# Entries of the list


def _blank(run: str) -> _Entry:
    """Return an entry that says nothing but which run it is."""
    names = ("state", "size", "benchmarks", "started", "took_s", "share")
    unknown = dict.fromkeys((*names, "best", "verdict", "problem"))
    return {"id": run, "name": run, "can_resume": False} | unknown


def _from_events(state: Mapping[str, Any]) -> _Entry:
    run = state["run"]
    return {name: run[name] for name in ("name", "state", "size", "started", "share")} | {
        "benchmarks": len(state["benchmarks"]),
        "took_s": run["elapsed_s"],
    }


def _from_results(facts: Facts, *, reported: bool) -> _Entry:
    """Return what the events of a run would say, if it has none."""
    benchmarks = facts.config.benchmarks
    return {
        "name": facts.config.run_name,
        "state": "finished" if reported else "stopped",
        "size": common_size({name: options.get("size") for name, options in benchmarks.items()}),
        "benchmarks": len(benchmarks),
        "started": facts.created_at.isoformat(),
    }
