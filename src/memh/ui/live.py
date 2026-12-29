"""The state of a run as it goes on, for the live view: read from its files, never its database.

`live_plan` holds the units and their states, `live_progress` applies the events to them,
`live_work` counts work and time, `live_scores` the scores, and `live_trace` finds the traces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from memh.events import EventReader
from memh.livefile import read_live
from memh.runlock import stop_requested, working_since
from memh.timing import Timings
from memh.ui.live_plan import Bench, Lane, bench_name, total
from memh.ui.live_progress import Activity, Progress
from memh.ui.live_scores import METRICS
from memh.ui.live_trace import LiveTraces, entry_of, names_of
from memh.ui.live_work import Work, pace, work_of

_LAST = 7  # how many units the list of the last ones has
_KILLED = "The run ended unexpectedly. Resume it to go on."


def _utc_now() -> datetime:
    return datetime.now(UTC)


class LiveRun:
    """Follows one run by its files.

    Not safe to share between threads without a lock.
    """

    def __init__(
        self, run_dir: Path, timings: Timings, now: Callable[[], datetime] = _utc_now
    ) -> None:
        self._run_dir = run_dir
        self._timings = timings
        self._now = now
        self._events = EventReader(run_dir)
        self._traces = LiveTraces(run_dir)
        self.errors: int | None = None  # as the last end of the run counts them, None before one
        self._progress: Progress | None = None  # None before the first `run_started`
        self._active: str | None = None  # "running" or "stopping" while a process works on it
        self._starting = False  # True while that process has not written an event yet
        self._writing: dict[str, Any] | None = None  # the entry of `now` in the live file

    def refresh(self) -> bool:
        """Read what is new; True if the state can differ, apart from the passing of time."""
        before = self._active, self._starting, self._writing
        # Before the events: the lock is freed after the last one, so none is missed at the end.
        since = working_since(self._run_dir)
        self._active = None
        if since is not None:
            self._active = "stopping" if stop_requested(self._run_dir) else "running"
        events = self._events.read()
        for event in events:
            if event.get("kind") == "run_finished":
                self.errors = event["errors"]
            if self._progress is not None:
                self._progress.take(event)
            elif event.get("kind") == "run_started":
                self._progress = Progress(event, self._timings)
        if self._progress is None:
            return False
        self._starting = since is not None and self._progress.clock.is_before(since)
        now = self._current(self._progress)
        self._writing = None if now is None else entry_of(now.target, read_live(self._run_dir))
        return bool(events) or before != (self._active, self._starting, self._writing)

    def state(self) -> dict[str, Any] | None:
        """Return all that the live view shows, or None before the run has started."""
        progress = self._progress
        if progress is None:
            return None
        elapsed_s = progress.clock.elapsed_s(self._now() if self._goes_on else None)
        works = {
            bench: work_of(bench, progress.rates[name])
            for name, bench in progress.plan.benches.items()
        }
        whole = sum(works.values(), Work())
        speed = pace(elapsed_s, whole)
        arms = progress.plan.arms
        return {
            "run": self._run_block(progress, elapsed_s, whole, whole.left * speed),
            "now": _now_block(self._current(progress)),
            "arms": arms,
            "benchmarks": self._bench_blocks(progress, works, whole, speed),
            "scores": {
                metric: {arm: progress.scores.value(metric, arm) for arm in arms}
                for metric in METRICS
            },
            "lines": {
                metric: {arm: progress.scores.line(metric, arm) for arm in arms}
                for metric in METRICS
            },
            "last": self._last_block(progress),
        }

    def trace(self) -> dict[str, Any] | None:
        """Return the trace of what goes on, or of what came last; None if there was nothing."""
        progress = self._progress
        if progress is None:
            return None
        now = self._current(progress)
        if now is not None:
            return self._traces.current(now, self._writing)
        return None if progress.recent is None else self._traces.ended(progress.recent)

    def question(self, instance: str, arm: str, probe: str, repeat: int) -> dict[str, Any] | None:
        """Return the trace of any question of the plan, None for one that is not in it.

        It is as `trace` gives it, but only the question that is shown there can be a live one.
        """
        progress = self._progress
        if progress is None:
            return None
        jobs = [progress.plan.job(name, instance, arm) for name in progress.plan.benches]
        units = [job.units.get((probe, repeat)) for job in jobs if job is not None]
        unit = next((unit for unit in units if unit is not None), None)
        if unit is None:
            return None
        now = self._current(progress)
        if now is not None and now.target is unit:
            return self.trace()
        return self._traces.ended(unit)

    @property
    def _goes_on(self) -> bool:
        """True if the events are those of a process that still works on the run.

        One that resumes a run first loads its data; until it writes, all events are of earlier.
        """
        return self._active is not None and not self._starting

    def _current(self, progress: Progress) -> Activity | None:
        """Return what is shown of all that goes on."""
        return progress.now if self._goes_on else None

    def _condition(self, progress: Progress) -> str:
        return self._active or progress.outcome or "stopped"

    def _run_block(
        self, progress: Progress, elapsed_s: float, whole: Work, left_s: float
    ) -> dict[str, Any]:
        condition = self._condition(progress)
        counts = total(
            lane for bench in progress.plan.benches.values() for lane in bench.lanes.values()
        )
        return {
            "id": progress.id,
            "name": progress.name,
            "state": condition,
            "phase": progress.phase,
            "checked": progress.checked,
            "size": common_size(progress.sizes),
            "judging": progress.judging,
            "started": progress.started,
            "elapsed_s": elapsed_s,
            "left_s": left_s if self._active else None,
            "share": 1.0 if condition == "finished" else whole.share,
            "answers": {"done": counts.answered, "of": counts.units},
            "tokens_per_s": self._traces.speed(progress.answered),
            "message": self._message(progress),
            "notices": self._notices(progress, counts.errors),
        }

    def _message(self, progress: Progress) -> str | None:
        if self._active:
            return None
        return _KILLED if progress.outcome is None else progress.message

    def _notices(self, progress: Progress, errors: int) -> list[str]:
        found = []
        if errors:
            answers = "1 answer" if errors == 1 else f"{errors} answers"
            advice = "" if self._active else " Resume the run to try them again."
            found.append(f"{answers} had a technical error.{advice}")
        found += [
            f"The judge did not pass its check on {bench_name(benchmark)}, "
            "so its labels there cannot carry a verdict."
            for benchmark, status in progress.checks.items()
            if status != "passed"
        ]
        return found

    def _bench_blocks(
        self, progress: Progress, works: dict[Bench, Work], whole: Work, speed: float
    ) -> list[dict[str, Any]]:
        finished = self._condition(progress) == "finished"
        blocks = []
        before = 0.0  # the work that is left of the benchmarks before
        for bench, work in works.items():
            state = "done" if finished else _bench_state(progress, bench)
            left = {"done": 0.0, "now": work.left, "wait": before}[state]
            before += work.left
            reading = progress.reading(bench) if self._goes_on else None
            blocks.append(
                {
                    "id": bench.id,
                    "name": bench.name,
                    "types": bench.types,
                    "state": state,
                    "share": 1.0 if finished else work.share,
                    "weight": work.total / whole.total if whole.total else 0.0,
                    "seconds": left * speed,
                    "reading": reading
                    and {"arm": reading.job.arm, "position": reading.position, "of": reading.of},
                    "per_cell": bench.per_cell,
                    "lanes": [_lane_block(progress, lane) for lane in bench.lanes.values()],
                }
            )
        return blocks

    def _last_block(self, progress: Progress) -> list[dict[str, Any]]:
        units = progress.last(_LAST)
        return [
            {
                "key": unit.key,
                "benchmark": unit.job.bench.id,
                "arm": unit.job.arm,
                "state": unit.state,
                "question": question,
            }
            for unit, question in zip(units, self._traces.questions(units), strict=True)
        ]


def common_size(sizes: Mapping[str, str | None]) -> str | None:
    """Return the size of a run from those of its benchmarks, "mixed" if they differ."""
    found = set(sizes.values()) or {None}
    return found.pop() if len(found) == 1 else "mixed"


def _now_block(now: Activity | None) -> dict[str, Any] | None:
    return None if now is None else {**names_of(now.target), "kind": now.kind}


def _bench_state(progress: Progress, bench: Bench) -> str:
    """Return "done", "now" or "wait" for a benchmark of a run that has not finished."""
    # Judged after the answers, it is done with these until the judging begins.
    with_labels = progress.judging == "during" or progress.phase in ("judge", "report")
    counts = total(bench.lanes.values())
    if all(job.finished for job in bench.jobs) and (
        not with_labels or counts.settled == counts.units
    ):
        return "done"
    # Between two jobs it goes on too.
    return "now" if any(job.begun for job in bench.jobs) else "wait"


def _lane_block(progress: Progress, lane: Lane) -> dict[str, Any]:
    shown = [(cell.kind, cell.shown()) for cell in lane.cells]
    return {
        "arm": lane.arm,
        "accuracy": progress.scores.lane_value("accuracy", lane),
        "cells": [[kind, unit.state, unit.key] for kind, unit in shown],
    }
