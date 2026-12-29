"""How much work a run has, how much of it is done, and how long it has taken."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from memh.timing import Rates
from memh.ui.live_plan import Bench, total

# Before this share of the work is done, the time it took says nothing about the rest.
_FIRST_SHARE = 0.02
_SLOWEST, _FASTEST = 10.0, 0.1


@dataclass(frozen=True)
class Work:
    """Work in the seconds that it was estimated at."""

    total: float = 0.0
    done: float = 0.0

    @property
    def left(self) -> float:
        """What is still to do."""
        return self.total - self.done

    @property
    def share(self) -> float:
        """The part that is done, 0 if there is no work."""
        return self.done / self.total if self.total else 0.0

    def __add__(self, other: Work) -> Work:
        """Return both together."""
        return Work(self.total + other.total, self.done + other.done)


def work_of(bench: Bench, rates: Rates) -> Work:
    """Return the work of a benchmark."""
    counts = total(bench.lanes.values())
    if bench.environment:
        # It is read while the agent works, a part for each unit.
        to_read, read = counts.units, counts.answered
    else:
        to_read = sum(job.sources for job in bench.jobs)
        read = sum(job.read for job in bench.jobs)

    def seconds(sources: int, answers: int, labels: int) -> float:
        return sources * rates.read + answers * rates.answer + labels * rates.judge

    return Work(
        total=seconds(to_read, counts.units, counts.to_judge),
        done=seconds(read, counts.answered, counts.past_judge),
    )


def pace(elapsed_s: float, work: Work) -> float:
    """Return how many seconds pass for one second of work, 1 as long as little is done."""
    if not work.done or work.share < _FIRST_SHARE:
        return 1.0
    return min(max(elapsed_s / work.done, _FASTEST), _SLOWEST)


class Clock:
    """The time that a run took, without the time between its end and a resume."""

    def __init__(self, at: str) -> None:
        self._earlier_s = 0.0  # what the starts before the last one took
        self._start = self._last = datetime.fromisoformat(at)

    def start(self, at: str) -> None:
        """Begin again after a resume."""
        self._earlier_s = self.elapsed_s()
        self._start = self._last = datetime.fromisoformat(at)

    def saw(self, at: str) -> None:
        """Take the time of an event."""
        self._last = datetime.fromisoformat(at)

    def is_before(self, moment: datetime) -> bool:
        """True if the last event is from before a moment."""
        return self._last < moment

    def elapsed_s(self, now: datetime | None = None) -> float:
        """Return the seconds up to `now`, or up to the last event without it."""
        return self._earlier_s + max(0.0, ((now or self._last) - self._start).total_seconds())
