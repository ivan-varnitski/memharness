"""The runs of the demo: those from before, and what is started, resumed and stopped in it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from memh.config import RunConfig
from memh.runlock import ask_to_stop
from memh.runner import new_run_id
from memh.timing import Timings
from memh.ui.backend import Refused
from memh.ui.demo_cast import RunClock
from memh.ui.demo_play import Approach, Play, rehearse
from memh.ui.demo_run import Performance
from memh.ui.live import LiveRun
from memh.ui.results import read_config
from memh.ui.runs import Runs

_FINISHED = "This run is finished."
_ENDED = "The demo has ended."


class DemoRuns(Runs):
    """Runs that are performed in threads of this process instead of processes of their own."""

    def __init__(self, runs_root: Path, data_root: Path, now: Callable[[], datetime]) -> None:
        """`now` is the time by which everything goes on."""
        super().__init__(runs_root, data_root)
        runs_root.mkdir(parents=True, exist_ok=True)
        self._now = now
        self._play: Play | None = None  # the last one, of which one at a time goes on
        self._closed = False

    def now(self) -> datetime:
        """Return the time for whoever looks: it stands still with the run that does."""
        stands_at = None if self._play is None else self._play.stands_at
        return self._now() if stands_at is None else stands_at

    # The first runs

    def add_ended(
        self,
        config: RunConfig,
        begun: datetime,
        *,
        skills: Mapping[str, float],
        share: float | None,
    ) -> None:
        """Write a run from before, which was stopped at a share if there is one."""
        run_dir = self._new_folder(config, begun)
        approach = None if share is None else Approach(run_dir, share)

        def pause(due: datetime) -> None:
            if approach is not None and approach.is_there(clock()):
                ask_to_stop(run_dir)

        clock = RunClock(begun, pause)
        Performance(config, run_dir, clock, skills=skills, watched=False)()

    def add_going(self, config: RunConfig, moment: datetime, share: float, *, stand: bool) -> str:
        """Begin a run that has got to a share at a moment, and return its ID.

        With `stand` it stands still there, in the middle of a question unless it has just begun.
        """
        in_question = stand and share > 0
        seconds = rehearse(config, self._root.parent, share, in_question=in_question)
        begun = moment - timedelta(seconds=seconds)
        run_dir = self._new_folder(config, begun)
        self._start(Play(config, run_dir, self._now, begun=begun, up_to=moment, stand=stand))
        return run_dir.name

    # What the page does

    def start(self, config: RunConfig) -> str:
        """Begin a new run and return its ID.

        Raises:
            Refused: another run goes on.
        """
        with self._starting:
            self._refuse_beside_another()
            run_dir = self._new_folder(config, self._now())
            self._start(Play(config, run_dir, self._now))
            return run_dir.name

    def resume(self, run: str) -> None:
        """Go on with a run that was stopped.

        Raises:
            KeyError: there is no such run.
            Refused: a run goes on, or this one has nothing left to do.
        """
        self.folder(run)
        with self._starting:
            self._refuse_beside_another()
            with self.at_rest(run) as run_dir:
                if not self._look(run_dir, Timings.load(self._root)).entry["can_resume"]:
                    raise Refused(_FINISHED)
                self._start(Play(read_config(run_dir), run_dir, self._now))

    def close(self) -> None:
        """End the run that goes on, and let no other one begin."""
        with self._starting:
            self._closed = True
            if self._play is not None:
                self._play.close()

    def _refuse_beside_another(self) -> None:
        if self._closed:
            raise Refused(_ENDED)
        super()._refuse_beside_another()

    def _start(self, play: Play) -> None:
        self._play = play
        play.start()

    def _new_folder(self, config: RunConfig, begun: datetime) -> Path:
        """Make the folder of a run; if there is one of the same second, that of the next."""
        while (run_dir := self._root / new_run_id(config.run_name, begun)).exists():
            begun += timedelta(seconds=1)
        run_dir.mkdir()
        return run_dir

    def _follow(
        self, run_dir: Path, timings: Timings, busy: bool
    ) -> tuple[dict[str, Any] | None, int | None]:
        """Return the state of a run by its events, at the time of the demo."""
        if run_dir.name not in self._watched:
            self._watched[run_dir.name] = LiveRun(run_dir, timings, self.now)
        return super()._follow(run_dir, timings, busy)
