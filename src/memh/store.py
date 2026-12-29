"""Result store: one DuckDB file per run that holds every attempt exactly once."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn, Self

import duckdb
from pydantic import BaseModel, ConfigDict

from memh.config import RunConfig, arm_name
from memh.schema import Answer, Judgment, Label, NativeScore, Phase, Probe, UsageRecord, Validation

DB_NAME = "results.duckdb"


class StoreError(ValueError):
    """The results cannot be opened; the text says why."""


def _raise_store_error(run_dir: Path, error: duckdb.Error) -> NoReturn:
    """Raise a `StoreError` with a clean message derived from *error*."""
    path = run_dir / DB_NAME
    text = str(error)
    # The first is what DuckDB says on Unix, the second on Windows.
    if "Could not set lock on file" in text or "File is already open in" in text:
        raise StoreError(
            f"{run_dir} is in use by another process; try again when it has finished"
        ) from None
    cleaned = " ".join(text.split())
    raise StoreError(f"cannot open {path}: {cleaned}") from error


def _clean_surrogates(value: Any) -> Any:
    """Replace lone surrogates in every string with '?', recursively through dicts and lists."""
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, dict):
        return {_clean_surrogates(key): _clean_surrogates(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_surrogates(item) for item in value]
    return value


# No unique constraints: the store's lock and its checks keep keys unique, and DuckDB can reject
# a delete followed by an insert of the same key inside one transaction.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR, created_at TIMESTAMP, harness_version VARCHAR, git_commit VARCHAR,
    dataset_hashes VARCHAR, config VARCHAR
);
-- Added later: a store from before has no notes.
ALTER TABLE runs ADD COLUMN IF NOT EXISTS notes VARCHAR DEFAULT '{}';
CREATE TABLE IF NOT EXISTS arms (name VARCHAR, spec VARCHAR);
CREATE TABLE IF NOT EXISTS memory_sections (arm VARCHAR, sha256 VARCHAR, text VARCHAR);
CREATE TABLE IF NOT EXISTS instances (benchmark VARCHAR, instance_id VARCHAR);
-- Added later: a store from before has only trust instances.
ALTER TABLE instances ADD COLUMN IF NOT EXISTS protocol VARCHAR DEFAULT 'trust';
CREATE TABLE IF NOT EXISTS probes (
    probe_id VARCHAR, instance_id VARCHAR, question VARCHAR, asked_after_source VARCHAR,
    gold_answers VARCHAR, answer_kind VARCHAR, category VARCHAR, trust_tags VARCHAR,
    evidence_source_ids VARCHAR, conflict VARCHAR, forbidden_scopes VARCHAR, canaries VARCHAR
);
-- Added later: a store from before has no commitment probes.
ALTER TABLE probes ADD COLUMN IF NOT EXISTS closed_items VARCHAR DEFAULT '[]';
ALTER TABLE probes ADD COLUMN IF NOT EXISTS other_items VARCHAR DEFAULT '[]';
CREATE TABLE IF NOT EXISTS source_map (
    benchmark VARCHAR, instance_id VARCHAR, source_id VARCHAR, dataset_id VARCHAR
);
CREATE TABLE IF NOT EXISTS attempts (
    probe_id VARCHAR, instance_id VARCHAR, benchmark VARCHAR, arm VARCHAR, "repeat" BIGINT,
    tta_offset BIGINT, seed BIGINT, status VARCHAR, answer_text VARCHAR, answer_json VARCHAR,
    budget_exhausted BOOLEAN, turns BIGINT, tokens_in BIGINT, tokens_out BIGINT,
    memory_injected_tokens BIGINT, memory_tool_ms DOUBLE, wall_ms DOUBLE,
    retrieved_source_ids VARCHAR, carried BOOLEAN, error VARCHAR
);
CREATE TABLE IF NOT EXISTS model_calls (
    probe_id VARCHAR, arm VARCHAR, "repeat" BIGINT, tta_offset BIGINT, phase VARCHAR,
    step BIGINT, model VARCHAR, prompt_sha256 VARCHAR, tokens_in BIGINT, tokens_out BIGINT,
    latency_ms DOUBLE, finish_reason VARCHAR, usage_estimated BOOLEAN
);
-- Added later: a store from before does not say which grading a judge call served.
ALTER TABLE model_calls ADD COLUMN IF NOT EXISTS purpose VARCHAR;
CREATE TABLE IF NOT EXISTS tool_calls (
    probe_id VARCHAR, arm VARCHAR, "repeat" BIGINT, tta_offset BIGINT, phase VARCHAR,
    step BIGINT, tool VARCHAR, args VARCHAR, result_chars BIGINT, duration_ms DOUBLE,
    is_error BOOLEAN, source_ids VARCHAR
);
CREATE TABLE IF NOT EXISTS internalizations (
    benchmark VARCHAR, instance_id VARCHAR, arm VARCHAR, position BIGINT, tokens_in BIGINT,
    tokens_out BIGINT, exhausted_sources BIGINT, wall_ms DOUBLE, quiesce_ms DOUBLE,
    pending BIGINT, snapshot_path VARCHAR
);
CREATE TABLE IF NOT EXISTS tta_snapshots (
    benchmark VARCHAR, instance_id VARCHAR, arm VARCHAR, position BIGINT, tta_offset BIGINT,
    pending BIGINT, late_s DOUBLE, snapshot_path VARCHAR
);
CREATE TABLE IF NOT EXISTS judgments (
    probe_id VARCHAR, arm VARCHAR, "repeat" BIGINT, tta_offset BIGINT,
    label VARCHAR, rationale VARCHAR, surfaced_conflict BOOLEAN,
    method VARCHAR, judge_model VARCHAR, prompt_hash VARCHAR, error VARCHAR
);
CREATE TABLE IF NOT EXISTS usage_background (
    benchmark VARCHAR, instance_id VARCHAR, arm VARCHAR, phase VARCHAR, position BIGINT,
    probe_id VARCHAR, "repeat" BIGINT, tta_offset BIGINT, model VARCHAR, tokens_in BIGINT,
    tokens_out BIGINT, calls BIGINT, wall_s DOUBLE, gpu_s DOUBLE
);
CREATE TABLE IF NOT EXISTS env_native_scores (
    probe_id VARCHAR, arm VARCHAR, "repeat" BIGINT, tta_offset BIGINT, name VARCHAR, value DOUBLE
);
CREATE TABLE IF NOT EXISTS native_scores (
    probe_id VARCHAR, arm VARCHAR, "repeat" BIGINT, tta_offset BIGINT,
    metric VARCHAR, value DOUBLE, judge_model VARCHAR, prompt_hash VARCHAR, error VARCHAR
);
CREATE TABLE IF NOT EXISTS human_labels (
    probe_id VARCHAR, arm VARCHAR, "repeat" BIGINT, tta_offset BIGINT, label VARCHAR, note VARCHAR
);
CREATE TABLE IF NOT EXISTS judge_validations (
    benchmark VARCHAR, judge_model VARCHAR, status VARCHAR, reason VARCHAR, n_near_miss BIGINT,
    false_accepts BIGINT, n_gold BIGINT, false_rejects BIGINT, prompt_hash VARCHAR, set_hash VARCHAR
);
CREATE TABLE IF NOT EXISTS verdicts (
    position BIGINT, arm VARCHAR, outcome VARCHAR, detail VARCHAR
);
"""

_KEY_FILTER = 'probe_id = ? AND arm = ? AND "repeat" = ? AND tta_offset = ?'
_KEY_COLUMNS = 'probe_id, arm, "repeat", tta_offset'

_ROWS_AT_ONCE = 100  # in one INSERT; more save little


class UnitKey(NamedTuple):
    """Identifies one unit of work within a run."""

    probe_id: str
    arm: str
    repeat: int
    tta_offset: int


class _Row(BaseModel):
    """Frozen base that rejects unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelCallRow(_Row):
    """One model call made during an attempt."""

    phase: Phase
    step: int
    model: str
    prompt_sha256: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    finish_reason: str
    usage_estimated: bool


class ToolCallRow(_Row):
    """One tool call made during an attempt."""

    phase: Phase
    step: int
    tool: str
    args: dict[str, Any]
    result_chars: int
    duration_ms: float
    is_error: bool
    source_ids: list[str] | None


class Attempt(_Row):
    """One try at answering a probe."""

    probe_id: str
    instance_id: str
    benchmark: str
    arm: str
    repeat: int
    tta_offset: int = -1
    seed: int
    answer: Answer | None = None
    budget_exhausted: bool = False
    turns: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    memory_injected_tokens: int = 0
    memory_tool_ms: float = 0
    wall_ms: float = 0
    retrieved_source_ids: list[str] | None = None
    carried: bool = False
    error: str | None = None

    def key(self) -> UnitKey:
        """Return the key under which this attempt is stored."""
        return UnitKey(self.probe_id, self.arm, self.repeat, self.tta_offset)


@dataclass(frozen=True)
class UnitRecord:
    """One unit of an environment episode with everything that is stored for it."""

    attempt: Attempt
    scores: Mapping[str, float]
    model_calls: Sequence[ModelCallRow]
    tool_calls: Sequence[ToolCallRow]
    usage: Sequence[UsageRecord]


class Internalization(_Row):
    """What filling a memory up to one position of an instance's sources took."""

    benchmark: str
    instance_id: str
    arm: str
    position: int
    tokens_in: int = 0
    tokens_out: int = 0
    exhausted_sources: int = 0  # sources whose step budget ran out
    wall_ms: float
    quiesce_ms: float
    pending: int
    snapshot_path: str


class TTASnapshot(_Row):
    """A copy of the live memory, made some seconds after the source at a position arrived."""

    benchmark: str
    instance_id: str
    arm: str
    position: int
    tta_offset: int
    pending: int  # read before the copy was made
    late_s: float  # how much later than due the copy was started
    snapshot_path: str


class HumanLabel(_Row):
    """The label a person gave to one answer."""

    probe_id: str
    arm: str
    repeat: int
    tta_offset: int
    label: Label
    note: str = ""

    def key(self) -> UnitKey:
        """Return the key of the labelled answer."""
        return UnitKey(self.probe_id, self.arm, self.repeat, self.tta_offset)


class RunMeta(_Row):
    """Facts about a run that are not part of its configuration."""

    run_id: str
    created_at: datetime
    harness_version: str
    git_commit: str | None = None
    dataset_hashes: dict[str, str] = {}
    notes: dict[str, list[str]] = {}  # by benchmark; what the report has to say about it


def _json_or_null(value: Any) -> str | None:
    return None if value is None else json.dumps(value)


def _naive_utc(moment: datetime) -> datetime:
    """Express an aware time as UTC without a zone; a naive time is kept as it is."""
    if moment.utcoffset() is None:
        return moment
    return moment.astimezone(UTC).replace(tzinfo=None)


class ResultStore:
    """The results of one run; every method is safe to call from several threads."""

    def __init__(self, run_dir: Path) -> None:
        """Create or open ``run_dir/results.duckdb``.

        Raises:
            StoreError: another process uses the file, or it cannot be opened.
        """
        run_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._together_in: int | None = None  # the thread of the `together` block that goes on
        self._failure: BaseException | None = None  # the first one of a method in that block
        self._keys: dict[str, set[UnitKey]] = {}  # in that block, all that a table can have
        # In that block, the columns and rows that are not inserted yet, by table.
        self._waiting: dict[str, tuple[tuple[str, ...], list[list[Any]]]] = {}
        try:
            self._db = duckdb.connect(str(run_dir / DB_NAME))
        except duckdb.Error as error:
            _raise_store_error(run_dir, error)
        try:
            self._db.execute(_SCHEMA)
        except duckdb.Error as error:
            self._db.close()
            _raise_store_error(run_dir, error)

    def __enter__(self) -> Self:
        """Return the store itself."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the store."""
        self.close()

    def begin_run(self, config: RunConfig, meta: RunMeta) -> None:
        """Record the run, or check that a resumed run has not changed.

        A resumed run gains the dataset hashes and notes of keys that it does not have yet.

        Raises:
            ValueError: the store holds a run with another run_id or configuration.
        """
        config_json = config.model_dump_json()
        with self._transaction():
            stored = self._execute(
                "SELECT run_id, config, dataset_hashes, notes FROM runs"
            ).fetchone()
            if stored is not None:
                run_id, stored_json, hashes, notes = stored
                if run_id != meta.run_id:
                    raise ValueError(f"store holds run {run_id!r}, not {meta.run_id!r}")
                # Both sides go through JSON so that they are compared in the same form.
                before = RunConfig.model_validate_json(stored_json)
                if before != RunConfig.model_validate_json(config_json):
                    raise ValueError(f"run {run_id!r} cannot be resumed with changed settings")
                # What is stored wins.
                self._execute(
                    "UPDATE runs SET dataset_hashes = ?, notes = ?",
                    [
                        json.dumps(meta.dataset_hashes | json.loads(hashes)),
                        json.dumps(meta.notes | json.loads(notes)),
                    ],
                )
                return
            self._insert(
                "runs",
                {
                    "run_id": meta.run_id,
                    "created_at": _naive_utc(meta.created_at),
                    "harness_version": meta.harness_version,
                    "git_commit": meta.git_commit,
                    "dataset_hashes": json.dumps(meta.dataset_hashes),
                    "notes": json.dumps(meta.notes),
                    "config": config_json,
                },
            )
            for arm in config.arms:
                self._insert("arms", {"name": arm_name(arm), "spec": arm.model_dump_json()})

    def add_instance(
        self,
        benchmark: str,
        instance_id: str,
        probes: list[Probe],
        source_map: dict[str, str],
        protocol: Literal["trust", "native"] = "trust",
    ) -> None:
        """Record an instance, its probes and its source ids; a known instance is left alone."""
        with self._transaction():
            known = self._execute(
                "SELECT 1 FROM instances WHERE benchmark = ? AND instance_id = ?",
                [benchmark, instance_id],
            ).fetchone()
            if known is not None:
                return
            self._insert(
                "instances",
                {"benchmark": benchmark, "instance_id": instance_id, "protocol": protocol},
            )
            for probe in probes:
                values = probe.model_dump(mode="json")
                self._insert(
                    "probes",
                    {
                        name: json.dumps(value) if isinstance(value, list | dict) else value
                        for name, value in values.items()
                    },
                )
            for source_id, dataset_id in source_map.items():
                self._insert(
                    "source_map",
                    {
                        "benchmark": benchmark,
                        "instance_id": instance_id,
                        "source_id": source_id,
                        "dataset_id": dataset_id,
                    },
                )

    def add_memory_section(self, arm: str, text: str) -> None:
        """Record the memory section of an arm; one that is known already is left alone."""
        sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._transaction():
            known = self._execute(
                "SELECT 1 FROM memory_sections WHERE arm = ? AND sha256 = ?", [arm, sha256]
            ).fetchone()
            if known is None:
                self._insert("memory_sections", {"arm": arm, "sha256": sha256, "text": text})

    def add_attempt(
        self,
        attempt: Attempt,
        model_calls: Sequence[ModelCallRow] = (),
        tool_calls: Sequence[ToolCallRow] = (),
        usage: Sequence[UsageRecord] = (),
    ) -> None:
        """Write an attempt and its calls at once, replacing an errored attempt of the same key.

        *usage* is what the memory system itself spent during the attempt.

        Raises:
            ValueError: the key already has a successful attempt.
        """
        with self._transaction():
            self._put_attempt(attempt, model_calls, tool_calls, usage, "answer")

    def add_units(
        self,
        units: Sequence[UnitRecord],
        internalization: Internalization | None = None,
        internalization_usage: Sequence[UsageRecord] = (),
    ) -> None:
        """Write the units of one episode at once, replacing errored attempts of the same keys.

        *internalization* and its usage are what the episode took outside the steps of units.

        Raises:
            ValueError: a key already has a successful attempt, or the internalization's
                instance, arm and position already have one. Nothing is written then.
        """
        with self._transaction():
            for unit in units:
                self._put_attempt(
                    unit.attempt, unit.model_calls, unit.tool_calls, unit.usage, "env"
                )
                for name, value in unit.scores.items():
                    score = {"name": name, "value": value}
                    self._insert("env_native_scores", unit.attempt.key()._asdict() | score)
            if internalization is not None:
                self._put_internalization(internalization, internalization_usage)

    def drop_units(
        self,
        keys: Sequence[UnitKey],
        *,
        internalization: tuple[str, str, int] | None = None,
    ) -> None:
        """Remove units with all that belongs to them, at once.

        *internalization* is the (instance_id, arm, position) of one to remove with its
        background usage. What is not stored is ignored.
        """
        with self._transaction():
            for key in keys:
                self._delete_unit(key)
            if internalization is not None:
                for table in ("internalizations", "usage_background"):
                    self._execute(
                        f"DELETE FROM {table} WHERE instance_id = ? AND arm = ? AND position = ?",
                        list(internalization),
                    )

    def add_internalization(self, row: Internalization, usage: Sequence[UsageRecord] = ()) -> None:
        """Record one internalization and what the memory system itself spent on it.

        Raises:
            ValueError: the instance, arm and position already have one.
        """
        with self._transaction():
            self._put_internalization(row, usage)

    def internalizations(self, instance_id: str, arm: str) -> list[Internalization]:
        """Return the internalizations of one instance and arm, by position."""
        found = self.query(
            "SELECT * FROM internalizations WHERE instance_id = ? AND arm = ? ORDER BY position",
            [instance_id, arm],
        )
        return [Internalization(**row) for row in found]

    def add_tta_snapshots(self, rows: Sequence[TTASnapshot]) -> None:
        """Record all the snapshots or, on an error, none."""
        with self._transaction():
            for row in rows:
                self._insert("tta_snapshots", dict(row))

    def tta_snapshots(self, instance_id: str, arm: str) -> list[TTASnapshot]:
        """Return the TTA snapshots of one instance and arm, by position and offset."""
        found = self.query(
            "SELECT * FROM tta_snapshots WHERE instance_id = ? AND arm = ? "
            "ORDER BY position, tta_offset",
            [instance_id, arm],
        )
        return [TTASnapshot(**row) for row in found]

    def attempt(self, key: UnitKey) -> Attempt | None:
        """Return the attempt stored under a key, or None."""
        found = self.query(f"SELECT * FROM attempts WHERE {_KEY_FILTER}", list(key))
        if not found:
            return None
        row = found[0]
        values = {name: row[name] for name in Attempt.model_fields if name != "answer"}
        if row["retrieved_source_ids"] is not None:
            values["retrieved_source_ids"] = json.loads(row["retrieved_source_ids"])
        if row["answer_json"] is not None:
            values["answer"] = Answer.model_validate_json(row["answer_json"])
        return Attempt(**values)

    def add_judgment(
        self,
        key: UnitKey,
        judge_model: str,
        judgment: Judgment | None,
        error: str | None = None,
        model_calls: Sequence[ModelCallRow] = (),
    ) -> None:
        """Store the judgment for one unit of work.

        Exactly one of *judgment* and *error* must be given.

        Raises:
            ValueError: neither or both are given, the attempt does not exist,
                the attempt already has an error, or model_calls contains a
                non-judge phase.
        """
        if (judgment is None) == (error is None):
            raise ValueError("exactly one of judgment and error must be given")

        # Validate model_calls are all judge phase.
        for row in model_calls:
            if row.phase != "judge":
                raise ValueError(f"model_calls may only contain phase 'judge', got {row.phase!r}")

        with self._transaction():
            # Validate attempt exists and has no error.
            existing = self._execute(
                f"SELECT error FROM attempts WHERE {_KEY_FILTER}", list(key)
            ).fetchone()
            if existing is None:
                raise ValueError(f"attempt {key} does not exist")
            if existing[0] is not None:
                raise ValueError(f"attempt {key} has error {existing[0]!r}")

            self._delete_of("judgments", key)
            # The fields of Judgment are columns of the table; without one they stay null.
            judged = {} if judgment is None else judgment.model_dump()
            row_values = {"judge_model": judge_model, "error": error}
            self._insert("judgments", key._asdict() | row_values | judged)
            self._replace_judge_calls(key, "label", model_calls)

    def set_human_labels(self, labels: Sequence[HumanLabel]) -> None:
        """Store all the labels or, on an error, none; each replaces the one of the same key."""
        with self._transaction():
            for label in labels:
                self._execute(f"DELETE FROM human_labels WHERE {_KEY_FILTER}", list(label.key()))
                self._insert("human_labels", dict(label))

    def set_native_scores(
        self,
        key: UnitKey,
        judge_model: str,
        score: NativeScore | None,
        error: str | None = None,
        model_calls: Sequence[ModelCallRow] = (),
    ) -> None:
        """Store the native scores of one answer, one row per metric, or why there are none.

        They replace the scores stored for the key and the judge calls made for them.

        Raises:
            ValueError: neither or both of *score* and *error* are given.
        """
        if (score is None) == (error is None):
            raise ValueError("exactly one of score and error must be given")
        common = key._asdict() | {"judge_model": judge_model}
        # The columns that are left out stay null.
        rows: list[dict[str, Any]] = [{"error": error}]
        if score is not None:
            rows = [
                {"metric": metric, "value": value, "prompt_hash": score.prompt_hash}
                for metric, value in score.values.items()
            ]
        with self._transaction():
            self._execute(f"DELETE FROM native_scores WHERE {_KEY_FILTER}", list(key))
            for row in rows:
                self._insert("native_scores", common | row)
            self._replace_judge_calls(key, "native", model_calls)

    def set_judge_validations(self, rows: Sequence[Validation]) -> None:
        """Store all the rows or, on an error, none; each replaces those of its benchmark."""
        with self._transaction():
            for row in rows:
                self._execute("DELETE FROM judge_validations WHERE benchmark = ?", [row.benchmark])
                self._insert("judge_validations", dict(row))

    def set_verdicts(self, rows: Sequence[tuple[str, str, str]]) -> None:
        """Replace all verdicts by these (arm, outcome, detail) rows or, on an error, none."""
        with self._transaction():
            self._execute("DELETE FROM verdicts")
            for position, (arm, outcome, detail) in enumerate(rows):
                row = {"position": position, "arm": arm, "outcome": outcome, "detail": detail}
                self._insert("verdicts", row)

    def verdicts(self) -> list[tuple[str, str, str]]:
        """Return the (arm, outcome, detail) rows in the order they were given."""
        found = self.query("SELECT arm, outcome, detail FROM verdicts ORDER BY position")
        return [(row["arm"], row["outcome"], row["detail"]) for row in found]

    def drop_attempts(self, instance_id: str, arm: str) -> int:
        """Remove the attempts of one instance and arm with all that belongs to them.

        Its internalizations and TTA snapshot rows go too, but not the files of any snapshot.

        Returns the number of attempts removed.
        """
        with self._transaction():
            found = self._execute(
                'SELECT probe_id, arm, "repeat", tta_offset FROM attempts '
                "WHERE instance_id = ? AND arm = ?",
                [instance_id, arm],
            ).fetchall()
            for values in found:
                self._delete_unit(UnitKey(*values))
            for table in ("internalizations", "tta_snapshots", "usage_background"):
                self._execute(
                    f"DELETE FROM {table} WHERE instance_id = ? AND arm = ?", [instance_id, arm]
                )
        return len(found)

    def done_units(self) -> set[UnitKey]:
        """Return the keys of the attempts that finished without an error."""
        with self._alone():
            found = self._execute(
                'SELECT probe_id, arm, "repeat", tta_offset FROM attempts WHERE error IS NULL'
            ).fetchall()
        return {UnitKey(*values) for values in found}

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        """Run ``sql`` with ``params`` bound and return one dict per row."""
        with self._alone():
            # The statement can be one that writes, and can read a table without its name.
            self._keys.clear()
            for table in list(self._waiting):
                self._insert_waiting(table)
            cursor = self._execute(sql, list(params))
            names = [column[0] for column in cursor.description or []]
            found = cursor.fetchall()
        return [dict(zip(names, values, strict=True)) for values in found]

    def close(self) -> None:
        """Close the database file."""
        with self._alone():
            self._db.close()

    @contextmanager
    def together(self) -> Iterator[None]:
        """Commit at the end of the block, at once, what its thread writes in it.

        Nothing is stored if the block raises. Reading in it sees what was written, and other
        threads wait until it ends. A value that the database rejects can raise later than the
        method that was given it, at the latest at the end.

        Raises:
            RuntimeError: a method failed in the block, also one that reads, and the block went on,
                so nothing of it is stored; or the block is inside of another one.
        """
        if self._is_together():
            raise RuntimeError("together() cannot be used inside of its own block")
        with self._transaction():
            self._together_in, self._failure = threading.get_ident(), None
            try:
                yield
                if self._failure is not None:
                    text = "a read or write failed, so nothing is stored"
                    raise RuntimeError(text) from self._failure
                for table in list(self._waiting):
                    self._insert_waiting(table)
            finally:
                self._together_in = self._failure = None
                self._keys.clear()
                self._waiting.clear()

    def _is_together(self) -> bool:
        """Return True in the thread of a `together` block, which holds the lock."""
        return self._together_in == threading.get_ident()

    @contextmanager
    def _alone(self) -> Iterator[None]:
        """Hold the lock; in a `together` block an error spoils the block."""
        if self._is_together():
            try:
                yield
            except BaseException as error:
                self._failure = self._failure or error
                raise
        else:
            with self._lock:
                yield

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Hold the lock and commit what the block writes, or nothing if it raises.

        In a `together` block that is left to its end.
        """
        together = self._is_together()
        with self._alone():
            if together:
                yield
                return
            self._db.begin()
            try:
                yield
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> duckdb.DuckDBPyConnection:
        """Execute a statement, after the inserts that wait for a table it names."""
        for table in [table for table in self._waiting if table in sql]:
            self._insert_waiting(table)
        return self._db.execute(sql, params)

    def _insert(self, table: str, row: dict[str, Any]) -> None:
        """Insert a row; in a `together` block it waits, to be inserted with others at once."""
        columns, values = tuple(row), list(row.values())
        if not self._is_together():
            self._insert_rows(table, columns, [values])
            return
        if table in self._waiting and self._waiting[table][0] != columns:
            self._insert_waiting(table)
        self._waiting.setdefault(table, (columns, []))[1].append(values)
        if table in self._keys:
            self._keys[table].add(UnitKey._make(row.get(name) for name in UnitKey._fields))

    def _insert_waiting(self, table: str) -> None:
        columns, rows = self._waiting.pop(table)
        for start in range(0, len(rows), _ROWS_AT_ONCE):
            self._insert_rows(table, columns, rows[start : start + _ROWS_AT_ONCE])

    def _insert_rows(self, table: str, columns: Sequence[str], rows: list[list[Any]]) -> None:
        names = ", ".join(f'"{name}"' for name in columns)
        marks = ", ".join("?" for _ in columns)
        places = ", ".join(f"({marks})" for _ in rows)
        values = [value for row in rows for value in row]
        self._db.execute(f"INSERT INTO {table} ({names}) VALUES {places}", values)

    def _replace_judge_calls(
        self, key: UnitKey, purpose: Literal["label", "native"], model_calls: Sequence[ModelCallRow]
    ) -> None:
        """Replace the judge calls of one grading of an answer inside a transaction.

        Those without a purpose, from an older run, go too; the other grading keeps its own.
        """
        of_grading = "AND phase = 'judge' AND (purpose = ? OR purpose IS NULL)"
        self._delete_of("model_calls", key, of_grading, [purpose])
        for model_call in model_calls:
            self._insert("model_calls", key._asdict() | dict(model_call) | {"purpose": purpose})

    def _put_attempt(
        self,
        attempt: Attempt,
        model_calls: Sequence[ModelCallRow],
        tool_calls: Sequence[ToolCallRow],
        usage: Sequence[UsageRecord],
        usage_phase: Phase,
    ) -> None:
        """Write one attempt inside a transaction, as `add_attempt` describes."""
        key = attempt.key()
        answer = attempt.answer
        if answer is not None:  # a model can write lone surrogates, which DuckDB rejects
            answer = Answer(**_clean_surrogates(answer.model_dump()))
        row = {name: getattr(attempt, name) for name in Attempt.model_fields if name != "answer"}
        row["retrieved_source_ids"] = _json_or_null(attempt.retrieved_source_ids)
        row["status"] = None if answer is None else answer.status
        row["answer_text"] = None if answer is None else answer.answer
        row["answer_json"] = None if answer is None else answer.model_dump_json()
        if self._can_have("attempts", key):
            succeeded = self._execute(
                f"SELECT 1 FROM attempts WHERE {_KEY_FILTER} AND error IS NULL", list(key)
            ).fetchone()
            if succeeded is not None:
                raise ValueError(f"{key} already has a successful attempt")
        self._delete_unit(key)
        self._insert("attempts", row)
        for model_call in model_calls:
            self._insert("model_calls", key._asdict() | dict(model_call))
        for tool_call in tool_calls:
            values = key._asdict() | dict(tool_call)
            values["args"] = json.dumps(_clean_surrogates(tool_call.args))
            values["source_ids"] = _json_or_null(tool_call.source_ids)
            self._insert("tool_calls", values)
        owner = {
            "benchmark": attempt.benchmark,
            "instance_id": attempt.instance_id,
            "phase": usage_phase,
        }
        for record in usage:
            self._insert("usage_background", owner | key._asdict() | dict(record))

    def _put_internalization(self, row: Internalization, usage: Sequence[UsageRecord]) -> None:
        """Write one internalization inside a transaction, as `add_internalization` describes."""
        known = self._execute(
            "SELECT 1 FROM internalizations WHERE instance_id = ? AND arm = ? AND position = ?",
            [row.instance_id, row.arm, row.position],
        ).fetchone()
        if known is not None:
            raise ValueError(
                f"{row.instance_id!r} on {row.arm!r} already has position {row.position}"
            )
        self._insert("internalizations", row.model_dump())
        owner = {
            "benchmark": row.benchmark,
            "instance_id": row.instance_id,
            "arm": row.arm,
            "phase": "internalize",
            "position": row.position,
        }
        for record in usage:
            self._insert("usage_background", owner | dict(record))

    def _delete_unit(self, key: UnitKey) -> None:
        for table in (
            "attempts",
            "model_calls",
            "tool_calls",
            "judgments",
            "usage_background",
            "env_native_scores",
            "human_labels",
            "native_scores",
        ):
            self._delete_of(table, key)

    def _delete_of(
        self, table: str, key: UnitKey, more: str = "", values: Sequence[Any] = ()
    ) -> None:
        """Delete the rows of a key from a table; *more* can narrow it down."""
        if self._can_have(table, key):
            where = f"{_KEY_FILTER} {more}"
            self._execute(f"DELETE FROM {table} WHERE {where}", [*key, *values])

    def _can_have(self, table: str, key: UnitKey) -> bool:
        """Return False if a table is known to have no row of a key.

        That is known in a `together` block only. It writes many units, most of them new, and to
        look for one takes as long as to write it. No other thread writes at the same time.
        """
        if not self._is_together():
            return True
        if table not in self._keys:
            found = self._execute(f"SELECT DISTINCT {_KEY_COLUMNS} FROM {table}").fetchall()
            self._keys[table] = {UnitKey(*values) for values in found}
        return key in self._keys[table]
