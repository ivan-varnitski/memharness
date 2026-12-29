"""Opens the results that a report is made from."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from memh.config import RunConfig
from memh.report.context import OtherRun, ReportContext
from memh.store import DB_NAME, ResultStore


@contextmanager
def open_results(
    run_dir: Path, compare: Path | None = None
) -> Iterator[tuple[ResultStore, ReportContext]]:
    """Open the results of a run, and those of the run it is compared with; close them at the end.

    Raises:
        FileNotFoundError: one of the directories holds no results.
        ValueError: the results hold no run, or the run would be compared with itself.
    """
    _check_results(run_dir)
    if compare is not None:
        _check_results(compare)
        if compare.samefile(run_dir):
            raise ValueError(f"cannot compare the run in {run_dir} with itself")
    with ResultStore(run_dir) as store, _other_run(compare) as other:
        yield store, replace(context_of(store, run_dir), compare=other)


def _check_results(run_dir: Path) -> None:
    # Opening the store would create the directory.
    if not (run_dir / DB_NAME).is_file():
        raise FileNotFoundError(f"unknown run: no {DB_NAME} in {run_dir}")


@contextmanager
def _other_run(run_dir: Path | None) -> Iterator[OtherRun | None]:
    """Open the results of the other run, if there is one, and close them at the end."""
    if run_dir is None:
        yield None
        return
    with ResultStore(run_dir) as store:
        yield OtherRun(store, context_of(store, run_dir))


def context_of(store: ResultStore, run_dir: Path) -> ReportContext:
    """Return the context of the run whose results are open and whose files are in `run_dir`.

    Raises:
        ValueError: the results hold no run.
    """
    runs = store.query("SELECT * FROM runs")
    if not runs:
        raise ValueError(f"no run is recorded in {run_dir}")
    run = runs[0]
    return ReportContext(
        run_id=run["run_id"],
        created_at=run["created_at"],
        harness_version=run["harness_version"],
        git_commit=run["git_commit"],
        dataset_hashes=json.loads(run["dataset_hashes"]),
        notes=json.loads(run["notes"]),
        config=RunConfig.model_validate_json(run["config"]),
        run_dir=run_dir,
    )
