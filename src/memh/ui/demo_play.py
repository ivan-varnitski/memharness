"""Lets time pass in an invented run: at once up to a share of its work, and then as it is due."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from memh.config import RunConfig
from memh.runlock import stop_requested
from memh.timing import Timings
from memh.ui.demo_cast import RunClock
from memh.ui.demo_run import Performance
from memh.ui.live import LiveRun

# No wait is longer, because the clock of a demo can jump and a run can be asked to stop.
_LOOK_EVERY_S = 0.2
_FEWEST_CALLS = 2
# Among so many pauses at the end of a run the last question is looked for, and then among more.
_LATE_MOMENTS = 200

type _Look = Callable[[datetime], bool]  # is a run, at this time in it, where it was to go?


class _Closed(Exception):
    """The demo ends, and with it whatever is performed."""


class _Reached(Exception):
    """A rehearsal got as far as it was to go."""


class Approach:
    """Tells when a run has got to a share of its work, as the live view counts it."""

    def __init__(self, run_dir: Path, share: float, *, in_question: bool = False) -> None:
        """With `in_question` it is also to be in the middle of a question."""
        self._live = LiveRun(run_dir, Timings.load(run_dir.parent))
        self._share = share
        self._in_question = in_question
        self._begun: datetime | None = None
        self._wait_s = 0.0

    def is_there(self, moment: datetime) -> bool:
        """Return True once the run is there; `moment` is the present time in it."""
        self._begun = self._begun or moment
        seconds = (moment - self._begun).total_seconds()
        if seconds < self._wait_s:
            return False
        self._live.refresh()
        state = self._live.state()
        share = 0.0 if state is None else state["run"]["share"]
        if share < self._share:
            # Working out the state takes a while, so it is asked for again only after a part of
            # what is left at the pace so far, which can change.
            if share:
                self._wait_s = seconds * min(1 + (self._share / share - 1) / 4, 1.5)
            return False
        return not self._in_question or _in_the_middle(self._live.trace())


def _in_the_middle(trace: dict[str, Any] | None) -> bool:
    """Return True if a trace is that of a question with some calls and no answer yet."""
    if trace is None or trace["kind"] != "question" or trace["live"] is None:
        return False
    kinds = [step["kind"] for step in trace["steps"]]
    return kinds.count("tool") >= _FEWEST_CALLS and not {"answer", "judge"} & set(kinds)


def rehearse(config: RunConfig, folder: Path, share: float, *, in_question: bool) -> float:
    """Return how many seconds a run goes on until it gets to a share.

    With `in_question` that is in the middle of a question: the first one from the share on, or if
    none comes any more, the last one before it. A share of 1 is the end of the run.
    """
    moments: list[datetime] = []  # of all pauses

    def look_for_share(run_dir: Path) -> _Look:
        approach = Approach(run_dir, share, in_question=in_question)

        def look(moment: datetime) -> bool:
            moments.append(moment)
            return share < 1 and approach.is_there(moment)

        return look

    seconds, reached = _rehearse(config, folder, look_for_share)
    if reached or not in_question or share == 1:
        return seconds
    return _last_in_question(config, folder, moments) or seconds


def _last_in_question(config: RunConfig, folder: Path, moments: list[datetime]) -> float | None:
    """Return the seconds until the last of the moments that is in the middle of a question."""
    count = _LATE_MOMENTS
    while True:
        found = _in_questions(config, folder, moments[-count:][0])
        if found:
            return (found[-1] - moments[0]).total_seconds()
        if count >= len(moments):
            return None
        count *= 4


def _in_questions(config: RunConfig, folder: Path, first: datetime) -> list[datetime]:
    """Return the moments from the first one on that are in the middle of a question."""
    found: list[datetime] = []

    def look_for_question(run_dir: Path) -> _Look:
        live = LiveRun(run_dir, Timings.load(run_dir.parent))

        def look(moment: datetime) -> bool:
            if moment >= first:
                live.refresh()
                if _in_the_middle(live.trace()):
                    found.append(moment)
            return False

        return look

    _rehearse(config, folder, look_for_question)
    return found


def _rehearse(
    config: RunConfig, folder: Path, looks: Callable[[Path], _Look]
) -> tuple[float, bool]:
    """Perform a run until it is where it was to go, and return its seconds and if it got there."""
    with TemporaryDirectory(dir=folder, prefix="rehearsal-") as name:
        run_dir = Path(name)
        look = looks(run_dir)

        def pause(due: datetime) -> None:
            if look(clock()):
                raise _Reached

        clock = RunClock(datetime(2000, 1, 1, tzinfo=UTC), pause)
        try:
            Performance(config, run_dir, clock)()
        except _Reached:
            return clock.seconds(), True
        return clock.seconds(), False


class Play:
    """A run that is performed in a thread of its own, everything at the time when it is due."""

    def __init__(
        self,
        config: RunConfig,
        run_dir: Path,
        now: Callable[[], datetime],
        *,
        begun: datetime | None = None,
        up_to: datetime | None = None,
        stand: bool = False,
    ) -> None:
        """`begun` is when it begins, by default at once.

        Until the time in the run is `up_to`, nothing is waited for. With `stand` it then stands
        still until it is asked to stop.
        """
        self.stands_at: datetime | None = None  # the time in the run while it stands still
        self._run_dir = run_dir
        self._now = now
        self._up_to = up_to
        self._stand = stand
        self._closing = threading.Event()
        self._there = threading.Event()  # it has begun, and got as far as it was to go at once
        self._failure: BaseException | None = None  # one from before that
        self._clock = RunClock(begun or now(), self._pause)
        self._performance = Performance(config, run_dir, self._clock, on_begin=self._begin)
        self._thread = threading.Thread(target=self._perform, name="demo", daemon=True)

    def start(self) -> None:
        """Start it, and return when it has begun and got as far as it was to go at once."""
        self._thread.start()
        self._there.wait()
        if self._failure is not None:
            raise self._failure

    def close(self) -> None:
        """End it as if its process was killed."""
        self._closing.set()
        self._thread.join()

    def _perform(self) -> None:
        try:
            self._performance()
        except _Closed:
            pass
        except BaseException as error:
            if self._there.is_set():
                raise
            self._failure = error  # which `start` raises
        finally:
            self._there.set()

    def _begin(self) -> None:
        if self._up_to is None:
            self._there.set()

    def _pause(self, due: datetime) -> None:
        if self._closing.is_set():
            raise _Closed
        if self._up_to is not None:
            if self._clock() < self._up_to:
                return
            self._up_to = None
            if self._stand:
                self._stand_still()
            self._there.set()
        while (left_s := (due - self._now()).total_seconds()) > 0:
            self._wait(left_s)

    def _stand_still(self) -> None:
        self.stands_at = self._clock()
        self._there.set()
        while not stop_requested(self._run_dir):
            self._wait(_LOOK_EVERY_S)
        self.stands_at = None

    def _wait(self, seconds: float) -> None:
        if self._closing.wait(min(seconds, _LOOK_EVERY_S)):
            raise _Closed
