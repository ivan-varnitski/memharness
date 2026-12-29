"""What the web server needs to know and do, as a protocol.

A method raises `ValueError` for a wrong value, `KeyError` for something unknown, such as a run,
and `Refused` for what cannot be done now. The text of each is shown to the user.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

# Why no run can be started or resumed beside another one.
RUN_IN_PROGRESS = "A run is in progress. Stop it or wait for it to finish."


class Refused(Exception):
    """It cannot be done now; the text says why."""


class Backend(Protocol):
    """Where the states of the screens come from, and who starts and stops runs.

    The server calls the methods from several threads at the same time, also the same method, so
    an implementation must protect what they share.
    """

    def models(self) -> dict[str, Any] | None:
        """The models for the menu bar: `{"agent": {name, at, ok}, "judge": {…}}`.

        None without a configuration.
        """
        ...

    def active(self) -> str | None:
        """The ID of the run that is going on."""
        ...

    def new(self) -> dict[str, Any]:
        """The state of the screen New run."""
        ...

    def plan(self, draft: dict[str, Any]) -> dict[str, Any]:
        """What a run of *draft* would take."""
        ...

    def start(self, draft: dict[str, Any]) -> str:
        """Start a run of *draft* and return its ID."""
        ...

    def stop(self, run: str) -> None:
        """Ask *run* to stop."""
        ...

    def resume(self, run: str) -> None:
        """Go on with *run*."""
        ...

    def live(self) -> dict[str, Any] | None:
        """The state of the run that is going on."""
        ...

    def now(self) -> dict[str, Any] | None:
        """The trace that is being made."""
        ...

    def trace(
        self, run: str, instance: str, arm: str, probe: str, repeat: int
    ) -> dict[str, Any] | None:
        """The trace of one question, or None if there is none."""
        ...

    def newest(self) -> str | None:
        """The ID of the newest run with results."""
        ...

    def report(self, run: str, compare: str | None) -> dict[str, Any]:
        """The report of *run*, beside the numbers of the run *compare*."""
        ...

    def runs(self) -> list[dict[str, Any]]:
        """All runs, the newest first."""
        ...

    def data(self) -> dict[str, Any]:
        """The state of all downloads."""
        ...

    def fetch(self, benchmark: str, size: str) -> None:
        """Start to download the data of *benchmark* for *size*."""
        ...

    def report_file(self, run: str) -> Path:
        """The stored `report.html` of *run*."""
        ...

    def tables(self, run: str) -> bytes:
        """The CSV files of *run* as a zip file."""
        ...
