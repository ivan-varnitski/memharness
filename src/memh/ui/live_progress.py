"""What the events of a run say: how far each unit is, what goes on, and what came last."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import islice
from typing import Any, Literal

from memh.scoring.table import Cell
from memh.timing import Rates, Timings
from memh.ui.live_plan import Bench, Job, Plan, Unit
from memh.ui.live_scores import Scores
from memh.ui.live_work import Clock


@dataclass(frozen=True, eq=False)
class Reading:
    """A source that an agent reads, or without one a step of an environment for no unit."""

    job: Job
    source: str | None
    position: int  # from 1
    of: int  # 0 if not known


# What an agent or the judge can work on.
type Target = Unit | Reading


@dataclass(frozen=True, eq=False)
class Activity:
    """Something that goes on."""

    target: Target
    kind: Literal["reading", "answering", "judging"]
    since: str


class Progress:
    """The state of a run after the events so far, from its first `run_started` on.

    It depends on nothing but the events and their order.
    """

    def __init__(self, event: Mapping[str, Any], timings: Timings) -> None:
        self.started: str = event["at"]
        self.phase: str | None = None
        self.outcome: str | None = None  # how the run ended; None until it has
        self.message: str | None = None
        self.checks: dict[str, str] = {}  # the status of the judge by benchmark
        self.checked = 0  # how many of them the present or last check has done
        self.now: Activity | None = None
        self.answered: Target | None = None  # the unit or source that an agent finished last
        self.recent: Target | None = None  # the unit or source that the last event was about
        self.clock = Clock(self.started)
        self.plan = Plan(event)
        self.scores = Scores(self.plan)
        self._timings = timings
        self._changes = 0
        self._last: dict[Unit, None] = {}  # those with their last state, the newest at the end
        self._going: dict[Target, Activity] = {}  # the one that began last at the end
        self._readers: dict[Job, Reading] = {}  # the job that began to read last at the end
        self._open(event)

    def take(self, event: Mapping[str, Any]) -> None:
        """Take in one event; one of a kind or a unit that is not known changes nothing."""
        match event.get("kind"):
            case "run_started":
                self._resume(event)
            case "run_finished":
                self.outcome, self.message = event["outcome"], event["message"]
                self._stop_all()
            case "phase":
                self.phase = event["name"]
                if self.phase == "check":
                    self.checked = 0
            case "judge_checked":
                self.checks[event["benchmark"]] = event["status"]
                self.checked += 1
            case "job_started" | "job_finished" | "dropped" | "reading":
                self._take_job(event)
            case "answer_started" | "answered" | "judge_started" | "judged":
                self._take_unit(event)
        self.clock.saw(event["at"])
        if self.now is None or self._going.get(self.now.target) is not self.now:
            self.now = next(reversed(self._going.values()), None)

    def last(self, count: int) -> list[Unit]:
        """Return the units that got their last state most recently, the newest first."""
        return list(islice(reversed(self._last), count))

    def reading(self, bench: Bench) -> Reading | None:
        """Return what the newest job of a benchmark reads that has not begun to answer."""
        if bench.environment:
            return None
        found = (one for job, one in reversed(self._readers.items()) if job.bench is bench)
        return next(found, None)

    # The run

    def _open(self, event: Mapping[str, Any]) -> None:
        """Take over what a start or resume says of the run itself."""
        self.id: str = event["run_id"]
        self.name: str = event["run_name"]
        self.judging: str = event["judging"]
        self.sizes: dict[str, str | None] = event["sizes"]
        self.outcome = self.message = None
        self.rates: dict[str, Rates] = {
            name: self._timings.rates(name, event["sizes"].get(name), event["agent"])
            for name in self.plan.benches
        }

    def _resume(self, event: Mapping[str, Any]) -> None:
        self._stop_all()
        self.plan = Plan(event, before=self.plan)
        self.scores = Scores(self.plan, before=self.scores)
        kept = map(self.plan.same_unit, self._last)
        self._last = dict.fromkeys(unit for unit in kept if unit is not None)
        self.answered, self.recent = self._moved(self.answered), self._moved(self.recent)
        self._open(event)
        self.clock.start(event["at"])

    def _moved(self, target: Target | None) -> Target | None:
        """Return what stands for a target in the present plan."""
        if target is None:
            return None
        if isinstance(target, Unit):
            return self.plan.same_unit(target)
        job = self.plan.job(*target.job.key)
        return None if job is None else replace(target, job=job)

    def _stop_all(self) -> None:
        self._going.clear()
        self._readers.clear()

    # Jobs

    def _take_job(self, event: Mapping[str, Any]) -> None:
        job = self.plan.job(event["benchmark"], event["instance"], event["arm"])
        if job is None:
            return
        job.begun = True
        match event["kind"]:
            case "job_started":
                job.finished = False
            case "job_finished":
                self._finish(job, error=event["error"])
            case "dropped":
                self._drop(job)
            case "reading":
                self._read(job, event)

    def _finish(self, job: Job, *, error: bool) -> None:
        self._end_reading(job)
        self._leave(job)
        job.finished, job.read = True, job.sources
        if error:
            for unit in job.units.values():
                if not unit.answered:
                    self._change(unit, "error")
            self.scores.follow(job.arm)

    def _drop(self, job: Job) -> None:
        """Forget all answers of a job, and what its agent read."""
        self._readers.pop(job, None)
        self._leave(job)
        job.read = 0
        if self.answered is not None and self.answered.job is job:
            self.answered = None
        for unit in job.units.values():
            unit.become("wait", 0)
            self._last.pop(unit, None)
            self.scores.update(unit.question)
        self.scores.follow(job.arm)

    def _leave(self, job: Job) -> None:
        """Let nothing of a job go on."""
        for target in [one for one in self._going if one.job is job]:
            del self._going[target]

    def _read(self, job: Job, event: Mapping[str, Any]) -> None:
        reading = Reading(job, event["source"], event["position"], event["of"])
        before = self._readers.get(job)
        if before is not None:
            self._finish_reading(before)
        self._readers[job] = reading  # which keeps the place of a job that was reading already
        job.read = min(reading.position - 1, job.sources)
        self._going[reading] = Activity(reading, "reading", event["at"])
        if reading.source is not None:
            self.recent = reading

    def _end_reading(self, job: Job) -> None:
        reading = self._readers.pop(job, None)
        if reading is not None:
            self._finish_reading(reading)

    def _finish_reading(self, reading: Reading) -> None:
        self._going.pop(reading, None)
        if reading.source is not None:
            self.answered = reading

    # Units

    def _take_unit(self, event: Mapping[str, Any]) -> None:
        job = self.plan.job(event["benchmark"], event["instance"], event["arm"])
        unit = None if job is None else job.units.get((event["probe"], event["repeat"]))
        if job is None or unit is None:
            return
        self._end_reading(job)
        job.begun, job.read = True, job.sources
        self.recent = unit
        self._going.pop(unit, None)
        match event["kind"]:
            case "answer_started":
                self._going[unit] = Activity(unit, "answering", event["at"])
                if self.answered is unit:
                    self.answered = None  # its trace now becomes that of the new try
                self._change(unit, "work")
            case "answered":
                self.answered = unit
                if event["error"]:
                    self._change(unit, "error")
                else:
                    spent = {name: Cell(event[name], 1.0) for name in ("tokens", "turns")}
                    self._change(unit, "answered", spent=spent)
            case "judge_started":
                self._going[unit] = Activity(unit, "judging", event["at"])
            case "judged":
                cells = event["cells"]
                scored = cells and {name: Cell(*pair) for name, pair in cells.items()}
                label = event["label"] or "answered"
                self._change(unit, label, judged=True, spent=unit.spent, scored=scored)
        self.scores.follow(job.arm)

    def _change(self, unit: Unit, state: str, **results: Any) -> None:
        """Give a unit a new state and count it anew."""
        self._changes += 1
        unit.become(state, self._changes, **results)
        self.scores.update(unit.question)
        self._last.pop(unit, None)
        if unit.settled or (unit.answered and self.judging != "during"):
            self._last[unit] = None
