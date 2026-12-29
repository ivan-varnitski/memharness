"""The scores of a run so far, and how they moved.

The numbers are those of the report: `memh.scoring` makes them from rows of the same form.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from functools import partial

from memh.scoring.efficiency import median
from memh.scoring.table import Cell, ProbeRow, value
from memh.ui.live_plan import Cells, Lane, Plan, Question

_SCORED = ("accuracy", "false_statement_rate")
_SPENT = ("tokens", "turns")
METRICS = (*_SCORED, *_SPENT)

# A line has about as many points as this.
_STEPS = 60


class Scores:
    """The values of each metric, and their lines, for every arm of a plan.

    With the scores `before` a resume, the line of an arm goes on if its units are the same.
    """

    def __init__(self, plan: Plan, before: Scores | None = None) -> None:
        self._plan = plan
        self._sheets = {lane: _Sheet() for arm in plan.arms for lane in plan.lanes(arm)}
        for lane, sheet in self._sheets.items():
            for question in lane.questions:
                sheet.update(question)
        self._lines: dict[str, dict[str, _Line]] = {}
        for arm in plan.arms:
            if before is not None and _unit_keys(before._plan, arm) == _unit_keys(plan, arm):
                self._lines[arm] = before._lines[arm]
            else:
                self._lines[arm] = {
                    metric: _Line(*self._progress(metric, arm)) for metric in METRICS
                }

    def update(self, question: Question) -> None:
        """Take in what has changed in the units of a question."""
        self._sheets[question.lane].update(question)

    def follow(self, arm: str) -> None:
        """Let the lines of an arm go on to where its units are now."""
        for metric, line in self._lines[arm].items():
            line.follow(*self._progress(metric, arm), partial(self.value, metric, arm))

    def lane_value(self, metric: str, lane: Lane) -> float | None:
        """Return the value of one benchmark on one arm."""
        return self._sheets[lane].value(metric)

    def value(self, metric: str, arm: str) -> float | None:
        """Return the mean of the benchmarks that have a value."""
        values = [self._sheets[lane].value(metric) for lane in self._plan.lanes(arm)]
        found = [one for one in values if one is not None]
        return statistics.fmean(found) if found else None

    def line(self, metric: str, arm: str) -> list[list[float]]:
        """Return the points of a line, of which the last one is the present value."""
        done, of = self._progress(metric, arm)
        return self._lines[arm][metric].up_to(done, of, self.value(metric, arm))

    def _progress(self, metric: str, arm: str) -> tuple[int, int]:
        """Return how many units of an arm can count for a metric by now, and how many it has."""
        counts = [lane.counts for lane in self._plan.lanes(arm)]
        done = sum(one.judged if metric in _SCORED else one.answered for one in counts)
        return done, sum(one.units for one in counts)


class _Sheet:
    """The rows of one benchmark on one arm, one for each question, and the values of them."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, ...], dict[Question, ProbeRow]] = {_SCORED: {}, _SPENT: {}}
        self._values: dict[str, float | None] = {}  # those that are still right

    def update(self, question: Question) -> None:
        """Make the rows of a question again from its units."""
        if not question.job.trust:
            return
        units = question.units
        self._put(_SCORED, question, [one.scored for one in units if one.scored is not None])
        self._put(_SPENT, question, [one.spent for one in units if one.spent is not None])

    def value(self, metric: str) -> float | None:
        """Return the value of a metric over all rows, None if there is none."""
        if metric not in self._values:
            if metric in _SCORED:
                self._values[metric] = value(self._rows[_SCORED].values(), metric)
            else:
                self._values[metric] = median(self._rows[_SPENT].values(), metric)
        return self._values[metric]

    def _put(self, metrics: tuple[str, ...], question: Question, repeats: list[Cells]) -> None:
        """Replace the row of a question by the mean of its repeats, or remove it without any."""
        rows = self._rows[metrics]
        if not repeats and question not in rows:
            return
        if repeats:
            rows[question] = _row(question, metrics, repeats)
        else:
            del rows[question]
        for metric in metrics:
            self._values.pop(metric, None)


class _Line:
    """How a value moved with the share of the units that count for it."""

    def __init__(self, done: int, of: int) -> None:
        self._points: list[tuple[float, float]] = []
        self._step = _step(done, of)

    def follow(self, done: int, of: int, present: Callable[[], float | None]) -> None:
        """Add a point if the share has passed another step; one that fell takes points away."""
        while self._points and self._points[-1][0] > done / of:
            self._points.pop()
        step = _step(done, of)
        if step > self._step:
            number = present()
            if number is not None:
                self._points.append((done / of, number))
        self._step = step

    def up_to(self, done: int, of: int, present: float | None) -> list[list[float]]:
        """Return the points and after them the present value, if there is one."""
        if present is None:
            return [list(point) for point in self._points]
        share = done / of
        return [*(list(point) for point in self._points if point[0] < share), [share, present]]


def _step(done: int, of: int) -> int:
    return _STEPS * done // of if of else 0


def _row(question: Question, metrics: Sequence[str], repeats: list[Cells]) -> ProbeRow:
    """Return the row of a question: for each metric the mean over its repeats."""
    return ProbeRow(
        benchmark=question.lane.bench.id,
        probe_id=question.probe,
        instance_id=question.job.instance,
        category=question.category,
        trust_tags=(),
        cells={
            metric: Cell(
                statistics.fmean(cells[metric].num for cells in repeats),
                statistics.fmean(cells[metric].den for cells in repeats),
            )
            for metric in metrics
        },
    )


def _unit_keys(plan: Plan, arm: str) -> set[tuple[str, str]]:
    return {(unit.job.bench.id, unit.key) for unit in plan.units(arm)}
