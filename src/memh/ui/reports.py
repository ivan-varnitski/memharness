"""The reports of runs at rest: for the page, as a file, and as tables."""

from __future__ import annotations

import io
import threading
import zipfile
from contextlib import ExitStack
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from memh.events import EVENTS_NAME
from memh.report.build import build_report
from memh.report.context import OtherRun
from memh.report.results import context_of
from memh.report.summary import TABLES, summary
from memh.store import ResultStore
from memh.ui.backend import Refused
from memh.ui.results import opened
from memh.ui.runs import REPORT_NAME, RESULT_NAMES, Runs, Signature, signature

_MOST_KEPT = 8  # a report for the page can have some megabytes


class Reports:
    """Makes the reports of runs; safe to use from several threads.

    The lock of a run is held only while its files are checked, copied or built, and never
    together with that of another run.
    """

    def __init__(self, runs: Runs) -> None:
        self._runs = runs
        # By run and compared run, so that a report which several pages ask for is made once.
        self._making: dict[tuple[str, str | None], threading.Lock] = {}
        self._kept = lru_cache(maxsize=_MOST_KEPT)(self._summary)

    def page(self, run: str, compare: str | None) -> dict[str, Any]:
        """Return what the page shows of a run, beside the numbers of another one.

        It is kept until the files change that it was made from.

        Raises:
            KeyError: one of the runs does not exist.
            ValueError: a run would be compared with itself.
            Refused: one of them goes on or has no results, or its results cannot be read.
        """
        self._runs.folder(run)
        if compare is not None:
            self._runs.folder(compare)
        if compare == run:
            raise ValueError("A run cannot be compared with itself.")
        with self._making.setdefault((run, compare), threading.Lock()):
            with self._runs.at_rest(run) as run_dir:
                _built(run_dir)
                files = signature(run_dir, (EVENTS_NAME, REPORT_NAME, *RESULT_NAMES))
            if compare is not None:
                with self._runs.at_rest(compare) as other_dir:
                    files += signature(other_dir, RESULT_NAMES)
            return self._kept(run, compare, files)

    def _summary(self, run: str, compare: str | None, _files: Signature) -> dict[str, Any]:
        """Work out the report from copies of the results; `_files` only tells versions apart."""
        with ExitStack() as copies:
            store, run_dir = self._copy(copies, run)
            ctx = context_of(store, run_dir)
            if compare is not None:
                other, other_dir = self._copy(copies, compare)
                ctx = replace(ctx, compare=OtherRun(other, context_of(other, other_dir)))
            return summary(store, ctx)

    def _copy(self, copies: ExitStack[bool | None], run: str) -> tuple[ResultStore, Path]:
        """Return a copy of the results of a run, open as long as `copies`, and its folder."""
        with self._runs.at_rest(run) as run_dir:
            return copies.enter_context(opened(run_dir, TABLES)), run_dir

    def file(self, run: str) -> Path:
        """Return the stored report of a run, which is built if it is missing or out of date."""
        with self._runs.at_rest(run) as run_dir:
            return _built(run_dir)

    def tables(self, run: str) -> bytes:
        """Return the CSV files of a run as a zip file."""
        with self._runs.at_rest(run) as run_dir:
            _built(run_dir)
            content = io.BytesIO()
            with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as archive:
                for path in sorted((run_dir / "exports").glob("*.csv")):
                    archive.write(path, path.name)
        return content.getvalue()


def _built(run_dir: Path) -> Path:
    """Return the report of a run, after building it if there is none that is up to date."""
    path = run_dir / REPORT_NAME
    changed_ns = max(_time_ns(run_dir / name) for name in RESULT_NAMES)
    if not path.is_file() or _time_ns(path) < changed_ns:
        try:
            build_report(run_dir)
        except Exception as error:  # its text can quote the stored configuration
            raise Refused(
                f"The report cannot be built. In the terminal, memh report {run_dir.name} says why."
            ) from error
    return path


def _time_ns(path: Path) -> int:
    """Return when a file was changed last, 0 if it is not there."""
    return path.stat().st_mtime_ns if path.exists() else 0
