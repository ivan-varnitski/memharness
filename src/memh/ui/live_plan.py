"""The plan of a run and how far it is: benchmarks, lanes, questions, and the state of each unit.

A unit is a question on an arm in a repeat. Counters follow every change of a unit, because a run
can have ten thousand of them and is looked at several times a second.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from memh.scoring.table import Cell
from memh.sizes import SIZED, type_name
from memh.timing import NEVER_JUDGED, is_environment

# A lane shows no more cells than this.
_MOST_CELLS = 60

# What a unit scored or used, by metric.
type Cells = dict[str, Cell]


@dataclass(slots=True)
class Counts:
    """How many units there are, and how many of them are how far."""

    units: int = 0
    answered: int = 0  # with an error or not
    judged: int = 0  # a judging that failed is one too
    errors: int = 0
    to_judge: int = 0  # those whose answer the judge gets
    past_judge: int = 0  # those of them that wait for no label any more
    settled: int = 0  # those that have reached their last stage

    def add(self, unit: Unit, times: int = 1) -> None:
        """Count a unit in its present state, or with -1 take it out again."""
        self.units += times
        self.answered += times * unit.answered
        self.judged += times * unit.judged
        self.errors += times * unit.failed
        self.to_judge += times * unit.job.to_judge
        self.past_judge += times * (unit.job.to_judge and unit.settled)
        self.settled += times * unit.settled


def total(lanes: Iterable[Lane]) -> Counts:
    """Add up the counts of some lanes."""
    found = [lane.counts for lane in lanes]
    return Counts(*(sum(getattr(one, part.name) for one in found) for part in fields(Counts)))


@dataclass(eq=False, slots=True)
class Unit:
    """One question on one arm in one repeat."""

    question: Question
    repeat: int
    state: str = "wait"  # or "work", "answered", "error", or the label of the judge
    changed: int = 0  # the number of the change that led to the state, 0 before the first one
    judged: bool = False
    spent: Cells | None = None  # the tokens and turns of an answer without an error
    scored: Cells | None = None  # what its label is worth

    @property
    def job(self) -> Job:
        """The job that it belongs to."""
        return self.question.job

    @property
    def key(self) -> str:
        """What the page knows it by."""
        return f"{self.job.instance}|{self.job.arm}|{self.question.probe}|{self.repeat}"

    @property
    def answered(self) -> bool:
        """True if its answer is over, also with an error."""
        return self.state not in ("wait", "work")

    @property
    def failed(self) -> bool:
        """True if there was a technical error instead of an answer."""
        return self.state == "error"

    @property
    def settled(self) -> bool:
        """True if nothing follows: an answer with an error gets no label."""
        return self.answered and (self.judged or self.failed or not self.job.to_judge)

    @property
    def label(self) -> str | None:
        """The label of the judge, None without one."""
        return self.state if self.judged and self.state != "answered" else None

    def become(
        self,
        state: str,
        changed: int,
        *,
        judged: bool = False,
        spent: Cells | None = None,
        scored: Cells | None = None,
    ) -> None:
        """Take on a state and all that belongs to it; what is not given is void."""
        counts = self.question.lane.counts
        counts.add(self, -1)
        self.state, self.changed, self.judged = state, changed, judged
        self.spent, self.scored = spent, scored
        counts.add(self)
        self.question.lane.forget_newest(self.question)


@dataclass(eq=False, slots=True)
class Question:
    """One question, or unit of an environment, on one arm."""

    lane: Lane
    job: Job
    probe: str
    category: str
    position: int  # among those of its lane, from 1
    units: list[Unit] = field(default_factory=list)  # one for each repeat

    @property
    def type(self) -> str:
        """The name of its type for people."""
        return type_name(self.lane.bench.id, self.category)


@dataclass(eq=False, slots=True)
class LaneCell:
    """One cell of a lane, which stands for one question or for some neighbours."""

    kind: int  # the index of the type of its first question
    units: list[Unit]
    newest: Unit | None = None  # None if it has to be looked for again

    def shown(self) -> Unit:
        """Return the unit that changed last, or the first one if none did."""
        if self.newest is None:
            self.newest = max(self.units, key=lambda unit: unit.changed)
        return self.newest


@dataclass(eq=False, slots=True)
class Lane:
    """The questions of a benchmark on one arm."""

    bench: Bench
    arm: str
    questions: list[Question] = field(default_factory=list)  # in the order of the plan
    counts: Counts = field(default_factory=Counts)
    cells: list[LaneCell] = field(default_factory=list)
    _cell_of: dict[Question, LaneCell] = field(default_factory=dict)

    def arrange(self) -> None:
        """Make the cells: sorted by type, and as many neighbours in each as the benchmark says."""
        kinds = {name: index for index, name in enumerate(self.bench.types)}
        kind_of = {question: kinds[question.type] for question in self.questions}
        ordered = sorted(self.questions, key=kind_of.__getitem__)
        for start in range(0, len(ordered), self.bench.per_cell):
            group = ordered[start : start + self.bench.per_cell]
            units = [unit for question in group for unit in question.units]
            cell = LaneCell(kind_of[group[0]], units)
            self.cells.append(cell)
            self._cell_of |= dict.fromkeys(group, cell)

    def forget_newest(self, question: Question) -> None:
        """Let the cell of a question look again for the unit that it shows."""
        self._cell_of[question].newest = None


@dataclass(eq=False, slots=True)
class Job:
    """An instance of a benchmark on one arm."""

    bench: Bench
    instance: str
    arm: str
    sources: int  # that its agent reads
    trust: bool  # False for the benchmark's own protocol, which has no part in the scores
    to_judge: bool
    units: dict[tuple[str, int], Unit] = field(default_factory=dict)  # by probe and repeat
    begun: bool = False
    finished: bool = False
    read: int = 0  # the sources that its agent has finished

    @property
    def key(self) -> tuple[str, str, str]:
        """What it is found by."""
        return self.bench.id, self.instance, self.arm


@dataclass(eq=False, slots=True)
class Bench:
    """One benchmark of the run."""

    id: str
    environment: bool
    jobs: list[Job] = field(default_factory=list)
    lanes: dict[str, Lane] = field(default_factory=dict)  # by arm
    types: list[str] = field(default_factory=list)
    per_cell: int = 1

    @property
    def name(self) -> str:
        """Its name as people write it."""
        return bench_name(self.id)

    def arrange(self) -> None:
        """Name the types that occur and make the cells of every lane, once all jobs are there."""
        questions = [question for lane in self.lanes.values() for question in lane.questions]
        found = dict.fromkeys(question.type for question in questions)
        known = SIZED[self.id].types.values() if self.id in SIZED else ()
        self.types = list(dict.fromkeys([*(name for name in known if name in found), *found]))
        longest = max(len(lane.questions) for lane in self.lanes.values())
        self.per_cell = max(1, math.ceil(longest / _MOST_CELLS))
        for lane in self.lanes.values():
            lane.arrange()


class Plan:
    """The jobs and units of a run, as its event `run_started` lists them.

    With the plan `before` a resume, the units that are in both keep their states.
    """

    def __init__(self, event: Mapping[str, Any], before: Plan | None = None) -> None:
        self.arms: list[str] = event["arms"]
        self.benches: dict[str, Bench] = {}
        self._jobs: dict[tuple[str, str, str], Job] = {}
        for index, arm, reads in event["jobs"]:
            self._add_job(event, event["instances"][index], arm, reads)
        for bench in self.benches.values():
            bench.lanes = {arm: bench.lanes[arm] for arm in self.arms if arm in bench.lanes}
            bench.arrange()
        if before is not None:
            for job in self._jobs.values():
                _take_over(job, before.job(*job.key))

    def _add_job(
        self, event: Mapping[str, Any], instance: Mapping[str, Any], arm: str, reads: bool
    ) -> None:
        name = instance["benchmark"]
        bench = self.benches.setdefault(name, Bench(name, is_environment(name)))
        lane = bench.lanes.setdefault(arm, Lane(bench, arm))
        trust = instance["protocol"] == "trust"
        job = Job(
            bench=bench,
            instance=instance["instance"],
            arm=arm,
            sources=instance["sources"] if reads else 0,
            trust=trust,
            to_judge=trust and event["judging"] != "off" and name not in NEVER_JUDGED,
        )
        bench.jobs.append(job)
        self._jobs[job.key] = job
        for probe, category in instance["probes"]:
            question = Question(lane, job, probe, category, position=len(lane.questions) + 1)
            question.units = [Unit(question, repeat) for repeat in range(event["repeats"])]
            lane.questions.append(question)
            for unit in question.units:
                job.units[probe, unit.repeat] = unit
                lane.counts.add(unit)

    def job(self, benchmark: str, instance: str, arm: str) -> Job | None:
        """Return a job, or None if it is not planned."""
        return self._jobs.get((benchmark, instance, arm))

    def same_unit(self, unit: Unit) -> Unit | None:
        """Return the unit that stands for one of another plan, or None if there is none."""
        job = self.job(*unit.job.key)
        return None if job is None else job.units.get((unit.question.probe, unit.repeat))

    def lanes(self, arm: str) -> list[Lane]:
        """Return the lanes of all benchmarks on an arm."""
        return [bench.lanes[arm] for bench in self.benches.values() if arm in bench.lanes]

    def units(self, arm: str) -> Iterator[Unit]:
        """Yield all units on an arm."""
        for lane in self.lanes(arm):
            for question in lane.questions:
                yield from question.units


def bench_name(benchmark: str) -> str:
    """Return the name of a benchmark as people write it."""
    return SIZED[benchmark].name if benchmark in SIZED else benchmark


def _take_over(job: Job, before: Job | None) -> None:
    """Go on from where a job was before the resume."""
    if before is None:
        return
    job.begun, job.finished = before.begun, before.finished
    job.read = min(before.read, job.sources)
    for key, unit in job.units.items():
        old = before.units.get(key)
        if old is not None:
            unit.become(
                old.state, old.changed, judged=old.judged, spent=old.spent, scored=old.scored
            )
