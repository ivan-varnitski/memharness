"""`memh ui --demo`: the whole interface with invented runs, without a model, data or settings.

`demo_texts` holds the questions, `demo_script` what happens in a run, `demo_run` writes it as a
real run with the things of `demo_cast`, `demo_play` lets its time pass, `demo_runs` holds all
runs, and `demo_data` the data of the benchmarks.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from memh.config import ModelEndpoint, RunConfig
from memh.sizes import SIZED, Size
from memh.ui.backend import Refused
from memh.ui.demo_data import DemoDownloads, DemoNewRun
from memh.ui.demo_run import SKILLS
from memh.ui.demo_runs import DemoRuns
from memh.ui.local import LocalBackend
from memh.ui.reports import Reports

_FOLDERS = ["folder-raw", "folder-curated"]
_ALL_ARMS = [*_FOLDERS, "my-memory"]
_BENCHMARKS = [name for name in SIZED if name != "custom"]
_SERVER = {"base_url": "http://127.0.0.1:4000/v1", "api_key_env": "MEMH_DEMO_KEY"}
_PLAYS_FROM = 0.35  # the share at which the run that goes on is shown first
_WRITERS = 3  # threads for the first runs; with more they wait for each other, and it takes longer


@dataclass(frozen=True)
class _Past:
    """A run from before."""

    name: str
    size: Size
    arms: list[str]
    days: int  # how long ago it was begun
    hour: int
    minute: int
    skills: dict[str, float] = field(default_factory=lambda: SKILLS)
    share: float | None = None  # where it was stopped


_WORSE_FOLDERS = dict.fromkeys(_FOLDERS, 0.5)
_PAST = [
    _Past("my-memory v2", "medium", _ALL_ARMS, 1, 20, 12, _WORSE_FOLDERS | {"my-memory": 0.72}),
    _Past("my-memory v1", "medium", _ALL_ARMS, 3, 19, 40, _WORSE_FOLDERS | {"my-memory": 0.54}),
    _Past("folders overnight", "large", _FOLDERS, 4, 21, 5, share=0.62),
    _Past("folders first look", "small", _FOLDERS, 6, 14, 30),
]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class DemoBackend(LocalBackend):
    """A `LocalBackend` whose runs, questions and numbers are invented."""

    def __init__(
        self,
        folder: Path,
        *,
        at: float | None = None,
        seed: int = 1,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        """Write the runs into an empty folder and go on with the newest of them.

        With `at` that one stands still at this share of its work. Everything is dated by `now`.

        Raises:
            ValueError: `at` is not from 0 to 1; nothing is written then.
        """
        if at is not None and not 0 <= at <= 1:  # NaN is not either
            raise ValueError(f"the share must be from 0 to 1, not {at}")
        config = _config(seed)
        data_root, runs_root = folder / "data", folder / "runs"
        self._demo_runs = runs = DemoRuns(runs_root, data_root, now)
        super().__init__(
            config, data_root=data_root, runs_root=runs_root, now=runs.now, reachable=_is_reachable
        )
        self._runs = runs
        self._reports = Reports(runs)
        self._downloads = self._demo_downloads = DemoDownloads(data_root, now)
        self._new_run = DemoNewRun(
            config,
            data_root,
            runs_root,
            reachable=_is_reachable,
            missing_mb=self._demo_downloads.missing_mb,
        )
        try:
            self._add_runs(now(), at)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """End what goes on, and free its files."""
        self._demo_runs.close()
        self._demo_downloads.close()

    def models(self) -> dict[str, Any] | None:
        """Return the models for the menu bar, and that this is a demo."""
        return (super().models() or {}) | {"demo": True}

    def start(self, draft: dict[str, Any]) -> str:
        """Begin a run of a draft and return its ID."""
        self._new_run.configure(draft)  # before all else, because a wrong draft is that at any time
        reason = self.plan(draft)["start"]["reason"]
        if reason is not None:  # for a real run its process would find missing data
            raise Refused(reason)
        return super().start(draft)

    def _add_runs(self, moment: datetime, at: float | None) -> None:
        """Write the runs that are there at first, some at the same time."""
        with ThreadPoolExecutor(max_workers=_WRITERS) as pool:
            share = _PLAYS_FROM if at is None else at
            newest = self._configured("my-memory v3", "small", _ALL_ARMS)
            going = pool.submit(
                self._demo_runs.add_going, newest, moment, share, stand=at is not None
            )
            ended = [
                pool.submit(
                    self._demo_runs.add_ended,
                    self._configured(past.name, past.size, past.arms),
                    _begun(moment, past),
                    skills=past.skills,
                    share=past.share,
                )
                for past in _PAST
            ]
            for one in ended:
                one.result()
            self._last = going.result()

    def _configured(self, name: str, size: Size, arms: list[str]) -> RunConfig:
        """Return the configuration of a run of all benchmarks, as the page would make it."""
        return self._new_run.configure(
            {
                "name": name,
                "sizes": dict.fromkeys(_BENCHMARKS, size),
                "arms": arms,
                "repeats": 1,
                "judging": "during",
            }
        )


def _config(seed: int) -> RunConfig:
    """Return the settings of the demo; nobody is ever asked at the addresses in them."""
    return RunConfig.model_validate(
        {
            "run_name": "my-memory",
            "models": {
                "agent": _SERVER | {"model": "coder"},
                "judge": _SERVER | {"model": "judge"},
            },
            "arms": [
                {"type": "folder", "variant": "raw"},
                {"type": "folder", "variant": "curated"},
                {
                    "type": "external",
                    "name": "my-memory",
                    "mcp": "http://127.0.0.1:8100/mcp",
                    "control": "http://127.0.0.1:8100/control",
                },
            ],
            "benchmarks": {name: {} for name in _BENCHMARKS},
            "repeats": 1,
            "concurrency": 1,
            "seed": seed,
        }
    )


def _is_reachable(endpoint: ModelEndpoint) -> bool:
    return True


def _begun(moment: datetime, past: _Past) -> datetime:
    """Return when a run was begun, by the time zone of this computer."""
    day = moment.astimezone() - timedelta(days=past.days)
    return day.replace(hour=past.hour, minute=past.minute, second=0, microsecond=0)
