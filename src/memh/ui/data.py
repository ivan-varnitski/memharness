"""The downloads that the page starts: one after the other, beside everything else."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from queue import SimpleQueue
from threading import Lock, Thread
from typing import Any

import memh.plan  # noqa: F401  (registers the benchmarks)
from memh.benchmarks.base import AnyAdapter, get_adapter
from memh.benchmarks.fetch import fetch
from memh.sizes import SIZE_NAMES, SIZED, split_size
from memh.ui.backend import Refused
from memh.ui.processes import without_addresses


def _options_of_size(benchmark: str, size: str) -> dict[str, Any]:
    """The options for the adapter that the size alone sets."""
    return split_size(benchmark, {"size": size})[0]


class Downloads:
    """Downloads the data of benchmarks in one thread; safe to use from several threads."""

    def __init__(
        self,
        data_root: Path,
        *,
        fetch: Callable[..., object] = fetch,
        options: Callable[[str, str], dict[str, Any]] = _options_of_size,
    ) -> None:
        """`options` gives the options for the adapter of a benchmark and size."""
        self._data_root = data_root
        self._fetch = fetch
        self._options = options
        self._lock = Lock()  # for the two below
        self._states: dict[str, dict[str, Any]] = {}
        self._thread: Thread | None = None
        self._waiting: SimpleQueue[tuple[AnyAdapter, dict[str, Any]]] = SimpleQueue()

    def start(self, benchmark: str, size: str) -> None:
        """Download the data of a benchmark for a size, after those that were started before.

        Raises:
            KeyError: the benchmark is unknown.
            ValueError: the size is unknown.
            Refused: the benchmark is being downloaded already, or its data is made here.
        """
        adapter = get_adapter(benchmark)
        if size not in SIZE_NAMES:
            raise ValueError(f"unknown size {size!r}; known: {', '.join(SIZE_NAMES)}")
        if benchmark == "custom":
            raise Refused("The own suites are not downloaded. Run memh gen once.")
        options = self._options(benchmark, size)
        with self._lock:
            if self._states.get(benchmark, {}).get("state") in ("waiting", "running"):
                raise Refused(f"The data of {SIZED[benchmark].name} is being downloaded already.")
            self._states[benchmark] = {"state": "waiting", "error": None}
            self._waiting.put((adapter, options))
            if self._thread is None:
                self._thread = Thread(target=self._work, name="downloads", daemon=True)
                self._thread.start()

    def state(self) -> dict[str, dict[str, Any]]:
        """`{benchmark: {state, error}}` of all downloads since the program was started.

        `state` is "waiting", "running", "done" or "failed", and `error` one line without
        addresses, or None.
        """
        with self._lock:
            return {name: dict(state) for name, state in self._states.items()}

    def _work(self) -> None:
        """Make one download after the other, until the program ends."""
        while True:
            adapter, options = self._waiting.get()
            self._set(adapter.name, "running")
            try:
                self._fetch(adapter, self._data_root, options)
            except Exception as error:  # any error is shown, and must not end this thread
                line = without_addresses(" ".join(str(error).split()))
                self._set(adapter.name, "failed", line or type(error).__name__)
            else:
                self._set(adapter.name, "done")

    def _set(self, benchmark: str, state: str, error: str | None = None) -> None:
        with self._lock:
            self._states[benchmark] = {"state": state, "error": error}
