"""The data of the benchmarks in the demo: some counts as missing, and nothing is downloaded."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from contextlib import suppress
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from memh.benchmarks.base import AnyAdapter, get_adapter
from memh.config import ModelEndpoint, RunConfig
from memh.ui.data import Downloads
from memh.ui.draft import NewRun, _Data

_MB = 1_000_000
# How many megabytes a size needs that are not there at first. Sizes with the same number need the
# same files, and a larger number means some more.
_MISSING_MB: dict[str, dict[str, int]] = {
    "beam": {"full": 66},
    "evermembench": {"medium": 8, "large": 32, "full": 32},
    "hipporag": {"small": 15, "medium": 15, "large": 15, "full": 15},
}
_TAKES = timedelta(seconds=2)
_LOOK_EVERY_S = 0.05


class _Closed(BaseException):
    """The demo ends. This is no error of a download, which `Downloads` would show."""


class DemoDownloads(Downloads):
    """Downloads that only take their time."""

    def __init__(self, data_root: Path, now: Callable[[], datetime]) -> None:
        super().__init__(data_root, fetch=self._pretend, options=_only_size)
        self._now = now
        self._closing = threading.Event()
        self._there: dict[str, int] = {}  # the megabytes of each benchmark that were fetched

    def missing_mb(self, benchmark: str, size: str) -> int:
        """Return how much of the data for a size is not there."""
        needed = _MISSING_MB.get(benchmark, {}).get(size, 0)
        return needed if needed > self._there.get(benchmark, 0) else 0

    def close(self) -> None:
        """End the thread, also if it has nothing to do."""
        self._closing.set()
        with self._lock:
            thread = self._thread
        if thread is not None:
            self._waiting.put((get_adapter("beam"), {}))  # anything, so that it looks
            thread.join()

    def _work(self) -> None:
        with suppress(_Closed):
            super()._work()

    def _pretend(self, adapter: AnyAdapter, data_root: Path, options: Mapping[str, Any]) -> None:
        due = self._now() + _TAKES
        while self._closing.is_set() or self._now() < due:
            if self._closing.wait(_LOOK_EVERY_S):
                raise _Closed
        fetched = _MISSING_MB.get(adapter.name, {}).get(options["size"], 0)
        self._there[adapter.name] = max(fetched, self._there.get(adapter.name, 0))


def _only_size(benchmark: str, size: str) -> dict[str, Any]:
    return {"size": size}


class DemoNewRun(NewRun):
    """The screen New run with the data that the demo has."""

    def __init__(
        self,
        config: RunConfig,
        data_root: Path,
        runs_root: Path,
        *,
        reachable: Callable[[ModelEndpoint], bool],
        missing_mb: Callable[[str, str], int],
    ) -> None:
        """`missing_mb` returns how much of the data of a benchmark is missing for a size."""
        super().__init__(config, data_root, runs_root, reachable=reachable)
        self._missing_mb = missing_mb

    def _data(self, benchmark: str, size: str, hashes: Mapping[str, str]) -> _Data:
        if benchmark == "custom":  # nobody has generated the own suites here
            return super()._data(benchmark, size, hashes)
        missing = self._missing_mb(benchmark, size)
        return _Data("missing", missing * _MB) if missing else _Data("ready")
