"""The backend for the runs of this computer."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from memh.config import ModelEndpoint, RunConfig
from memh.sizes import type_name
from memh.store import DB_NAME
from memh.timing import Timings
from memh.ui.data import Downloads
from memh.ui.draft import NewRun
from memh.ui.endpoints import answers
from memh.ui.live import LiveRun
from memh.ui.processes import COMMAND, without_addresses
from memh.ui.reports import Reports
from memh.ui.runs import Runs
from memh.ui.trace import Judged, TraceFiles

# However many pages are open, the files of the run are not looked at more often.
_LOOK_EVERY_S = 0.1

_JUDGMENT = """
SELECT label, rationale, method FROM judgments
WHERE probe_id = ? AND arm = ? AND "repeat" = ? AND tta_offset = -1 AND label IS NOT NULL
"""
_PROBE = "SELECT category, gold_answers FROM probes WHERE probe_id = ? AND instance_id = ?"


def _utc_now() -> datetime:
    return datetime.now(UTC)


class LocalBackend:
    """Implements `Backend` with the files and processes of this computer."""

    def __init__(
        self,
        config: RunConfig | None,
        *,
        data_root: Path,
        runs_root: Path,
        now: Callable[[], datetime] = _utc_now,
        reachable: Callable[[ModelEndpoint], bool] = answers,
        command: Sequence[str] = COMMAND,
    ) -> None:
        """`reachable` says whether a model server answers, and `command` is `memh`.

        Raises:
            ConfigError: a benchmark in the configuration has options that it does not know.
        """
        self._runs_root = runs_root
        self._now = now
        self._new_run = NewRun(config, data_root, runs_root, reachable=reachable)
        self._downloads = Downloads(data_root, options=self._new_run.options)
        self._runs = Runs(runs_root, data_root, command=command)
        self._reports = Reports(self._runs)
        self._last: str | None = None  # the run that was active last while this server ran
        # A `LiveRun` for what is shown and one for the questions that somebody clicks on, each
        # with its lock: reading the trace of a question must not hold up the live view.
        self._watching = threading.Lock()
        self._shown: tuple[str, LiveRun] | None = None
        self._looked = -math.inf
        self._seen: tuple[dict[str, Any] | None, dict[str, Any] | None] = None, None
        self._asking = threading.Lock()
        self._asked: tuple[str, LiveRun] | None = None

    # New run

    def models(self) -> dict[str, Any] | None:
        """Return the models for the menu bar."""
        return self._new_run.models()

    def new(self) -> dict[str, Any]:
        """Return the state of the screen New run."""
        return self._new_run.state(self.active())

    def plan(self, draft: dict[str, Any]) -> dict[str, Any]:
        """Return what a run of a draft would take."""
        return self._new_run.plan(draft, self.active())

    def data(self) -> dict[str, Any]:
        """Return the state of all downloads."""
        return self._downloads.state()

    def fetch(self, benchmark: str, size: str) -> None:
        """Start to download the data of a benchmark for a size."""
        self._downloads.start(benchmark, size)

    # The processes

    def active(self) -> str | None:
        """Return the ID of the run that is going on."""
        run = self._runs.active()
        if run is not None:
            self._last = run
        return run

    def start(self, draft: dict[str, Any]) -> str:
        """Start a run of a draft and return its ID."""
        self._last = run = self._runs.start(self._new_run.configure(draft))
        return run

    def stop(self, run: str) -> None:
        """Ask a run to stop."""
        self._runs.stop(run)

    def resume(self, run: str) -> None:
        """Go on with a run."""
        self._runs.resume(run)
        self._last = run

    # The run that goes on

    def live(self) -> dict[str, Any] | None:
        """Return the state of the active run, or of the one that was active last."""
        return self._look()[0]

    def now(self) -> dict[str, Any] | None:
        """Return the trace of what goes on in that run, or of what came last."""
        return self._look()[1]

    def _look(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Return the state and the trace, which are new if the last look was a while ago."""
        with self._watching:
            if time.monotonic() - self._looked >= _LOOK_EVERY_S:
                self._seen = self._look_again()
                self._looked = time.monotonic()
            return self._seen

    def _look_again(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        self.active()
        run = self._last
        if run is None:
            return None, None
        self._shown = shown = self._following(run, self._shown)
        state = shown[1].state()
        if state is not None and state["run"]["message"] is not None:
            # The error of a failed run, in the words of whatever failed.
            state["run"]["message"] = without_addresses(state["run"]["message"])
        return state, shown[1].trace()

    def _following(self, run: str, before: tuple[str, LiveRun] | None) -> tuple[str, LiveRun]:
        """Return the `LiveRun` of a run with all its events, the one from before if it fits."""
        if before is None or before[0] != run:
            timings = Timings.load(self._runs_root)
            before = run, LiveRun(self._runs_root / run, timings, self._now)
        before[1].refresh()
        return before

    # Traces

    def trace(
        self, run: str, instance: str, arm: str, probe: str, repeat: int
    ) -> dict[str, Any] | None:
        """Return the trace of one question, or None if there is none."""
        run_dir = self._runs.folder(run)
        if self._runs.is_busy(run) or run == self._last:
            with self._asking:
                self._asked = asked = self._following(run, self._asked)
                return asked[1].question(instance, arm, probe, repeat)
        files = TraceFiles(run_dir)
        found = files.question(instance, arm, probe, repeat)
        if found is None:
            return None
        category, judged = self._judged(run_dir, instance, arm, probe, repeat)
        if judged is not None:
            found = files.question(instance, arm, probe, repeat, judged=judged) or found
        kind = None if category is None else type_name(found["benchmark"], category)
        return found | {"type": kind, "position": None, "of": None, "live": None}

    def _judged(
        self, run_dir: Path, instance: str, arm: str, probe: str, repeat: int
    ) -> tuple[str | None, Judged | None]:
        """Return the category of a question and its judgment, each None if it is not stored."""
        if not (run_dir / DB_NAME).is_file():
            return None, None
        with self._runs.results(run_dir.name, ["judgments", "probes"]) as store:
            asked = next(iter(store.query(_PROBE, [probe, instance])), None)
            given = next(iter(store.query(_JUDGMENT, [probe, arm, repeat])), None)
            category = None if asked is None else asked["category"]
            if given is None:
                return category, None
            gold = () if asked is None else tuple(json.loads(asked["gold_answers"]))
            by_rule = given["method"] == "rule"
            return category, Judged(given["label"], given["rationale"], gold, by_rule)

    # Runs that have ended

    def newest(self) -> str | None:
        """Return the ID of the newest run with results that does not go on."""
        return self._runs.newest()

    def runs(self) -> list[dict[str, Any]]:
        """Return all runs, the newest first."""
        return self._runs.list()

    def report(self, run: str, compare: str | None) -> dict[str, Any]:
        """Return the report of a run beside the numbers of another one."""
        return self._reports.page(run, compare)

    def report_file(self, run: str) -> Path:
        """Return the stored report of a run, which is built if it is missing or out of date."""
        return self._reports.file(run)

    def tables(self, run: str) -> bytes:
        """Return the CSV files of a run as a zip file."""
        return self._reports.tables(run)
