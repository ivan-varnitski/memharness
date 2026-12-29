"""The stored results of a run, read without changing its files.

No error quotes what is stored, because a configuration can hold an address with a password.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import ValidationError

from memh.config import ExternalArm, RunConfig, arm_name
from memh.scoring.envs import trust_table
from memh.scoring.table import composite
from memh.store import DB_NAME, ResultStore
from memh.ui.backend import Refused

NEVER_BEGAN = "This run ended before it began."
IN_USE = "The results of this run are in use. Try again when it has ended."
_BAD_RESULTS = "The results of this run cannot be read."
_BAD_CONFIG = "The stored configuration of this run cannot be read."

# What DuckDB says if another process has the file open, on Unix and on Windows.
_LOCKED = ("Could not set lock on file", "File is already open in")

# The tables that `read_facts` needs.
_SCORED = (
    "runs",
    "instances",
    "probes",
    "attempts",
    "judgments",
    "env_native_scores",
    "verdicts",
)


class InUse(Refused):
    """Somebody works on the run, so its results cannot be read now."""


@dataclass(frozen=True)
class Facts:
    """What the results say of a run as a whole."""

    config: RunConfig
    created_at: datetime
    best: dict[str, Any] | None  # the arm with the highest accuracy, None without labels
    verdict: str | None  # the outcome of the first external arm
    tried: bool  # whether an agent tried to answer anything, which a dry run does not


@contextmanager
def opened(run_dir: Path, tables: Sequence[str]) -> Iterator[ResultStore]:
    """Give a copy of some tables of a run.

    Raises:
        InUse: another process has them open.
        Refused: they cannot be read, also by the caller.
    """
    try:
        with _copied(run_dir / DB_NAME, tables) as store:
            yield store
    except Refused:
        raise
    except Exception as error:  # a damaged file can fail anywhere
        if any(text in str(error) for text in _LOCKED):
            raise InUse(IN_USE) from error
        raise Refused(_BAD_RESULTS) from error


def read_config(run_dir: Path) -> RunConfig:
    """Return the configuration of a run."""
    with opened(run_dir, ["runs"]) as store:
        return _settings(store)[0]


def read_facts(run_dir: Path) -> Facts:
    """Return what the list of runs shows of the results of a run."""
    with opened(run_dir, _SCORED) as store:
        config, created_at = _settings(store)
        tried = store.query("SELECT 1 FROM attempts WHERE error IS DISTINCT FROM 'planned' LIMIT 1")
        return Facts(
            config=config,
            created_at=created_at,
            best=_best(store, config),
            verdict=_verdict(store, config),
            tried=bool(tried),
        )


@contextmanager
def _copied(database: Path, tables: Sequence[str]) -> Iterator[ResultStore]:
    """Copy tables of a database into a store of their own.

    A `ResultStore` adds to an older database what it lacks, and keeps others from using it. This
    way nothing is written, and the database is open for a moment only.
    """
    with TemporaryDirectory(prefix="memh-") as folder, ResultStore(Path(folder)) as store:
        path = str(database).replace("'", "''")  # no parameter can stand here
        store.query(f"ATTACH '{path}' AS original (READ_ONLY)")
        rows = store.query("SELECT table_name FROM duckdb_tables() WHERE database_name='original'")
        there = {row["table_name"] for row in rows}
        for table in tables:
            if table in there:  # an old store may not have it
                store.query(f"INSERT INTO {table} BY NAME SELECT * FROM original.{table}")
        store.query("DETACH original")
        yield store


def _settings(store: ResultStore) -> tuple[RunConfig, datetime]:
    """Return the configuration of a run and when it was created."""
    rows = store.query("SELECT config, created_at FROM runs")
    if not rows:
        raise Refused(NEVER_BEGAN)
    try:
        config = RunConfig.model_validate_json(rows[0]["config"])
    except ValidationError:  # its text quotes the configuration
        raise Refused(_BAD_CONFIG) from None
    return config, rows[0]["created_at"].replace(tzinfo=UTC)


def _best(store: ResultStore, config: RunConfig) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for arm in map(arm_name, config.arms):
        accuracy = composite(trust_table(store, arm), "accuracy")
        if accuracy is not None and (best is None or accuracy > best["accuracy"]):
            best = {"arm": arm, "accuracy": accuracy}
    return best


def _verdict(store: ResultStore, config: RunConfig) -> str | None:
    outcomes = {arm: outcome for arm, outcome, _ in store.verdicts()}
    external = (arm.name for arm in config.arms if isinstance(arm, ExternalArm))
    return outcomes.get(next(external, ""))
