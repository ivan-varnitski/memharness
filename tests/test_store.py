"""Tests for memh.store: one DuckDB file per run that holds every attempt exactly once."""

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier
from typing import Any

import duckdb
import pytest
from pydantic import ValidationError

import memh.store
from memh.config import RunConfig, arm_name
from memh.judge.grading import load_probes
from memh.schema import Answer, ConflictSpec, Judgment, Probe
from memh.scoring.table import graded
from memh.store import (
    Attempt,
    ModelCallRow,
    ResultStore,
    RunMeta,
    ToolCallRow,
    UnitKey,
)

TABLES = [
    "runs",
    "arms",
    "instances",
    "probes",
    "source_map",
    "attempts",
    "model_calls",
    "tool_calls",
]
KEY_COLUMNS = {"probe_id", "arm", "repeat", "tta_offset"}


# Builders


def config_data() -> dict[str, Any]:
    return {
        "run_name": "store-test",
        "models": {
            "agent": {
                "base_url": "http://localhost:4000/v1",
                "model": "agent-model",
                "api_key_env": "AGENT_KEY_VAR",
            },
            "judge": {
                "base_url": "https://judge.invalid/v1",
                "model": "judge-model",
                "api_key_env": "OPENAI_API_KEY",
            },
        },
        "arms": [
            {"type": "folder", "variant": "raw"},
            {"type": "folder", "variant": "curated", "semantic_search": True},
            {
                "type": "external",
                "name": "brain",
                "mcp": "stdio:brain-mem serve",
                "control": "http://localhost:7801",
            },
            {"type": "none", "benchmarks": ["locomo"]},
        ],
        "benchmarks": {"locomo": {"protocols": ["trust"]}, "beam": {"tiers": ["100k"]}},
        "seed": 1234,
    }


def make_config(**changes: Any) -> RunConfig:
    return RunConfig.model_validate(config_data() | changes)


def make_meta(run_id: str = "run-1", **changes: Any) -> RunMeta:
    values: dict[str, Any] = {
        "run_id": run_id,
        "created_at": datetime(2026, 3, 4, 12, 0, tzinfo=UTC),
        "harness_version": "0.1.0",
        "git_commit": "abc1234",
        "dataset_hashes": {"locomo": "sha-locomo", "beam": "sha-beam"},
    }
    return RunMeta(**(values | changes))


def make_probe(probe_id: str, instance_id: str = "inst-1", **changes: Any) -> Probe:
    values: dict[str, Any] = {
        "probe_id": probe_id,
        "instance_id": instance_id,
        "question": f"What is {probe_id}?",
        "gold_answers": ["blue", "navy"],
        "answer_kind": "short",
        "category": "single-hop",
        "trust_tags": ["update"],
    }
    return Probe(**(values | changes))


def make_answer(text: str = "blue", **changes: Any) -> Answer:
    values: dict[str, Any] = {
        "status": "answered",
        "answer": text,
        "alternatives": ["navy"],
        "citations": ["src-0001", "src-0003"],
        "confidence": 0.75,
    }
    return Answer(**(values | changes))


def make_attempt(
    probe_id: str = "p1", arm: str = "folder-raw", repeat: int = 0, **changes: Any
) -> Attempt:
    values: dict[str, Any] = {
        "probe_id": probe_id,
        "instance_id": "inst-1",
        "benchmark": "locomo",
        "arm": arm,
        "repeat": repeat,
        "seed": 1234,
        "answer": make_answer(),
    }
    return Attempt(**(values | changes))


def model_call(step: int = 0, **changes: Any) -> ModelCallRow:
    values: dict[str, Any] = {
        "phase": "answer",
        "step": step,
        "model": "agent-model",
        "prompt_sha256": f"hash-{step}",
        "tokens_in": 100 + step,
        "tokens_out": 20 + step,
        "latency_ms": 12.5,
        "finish_reason": "tool_calls",
        "usage_estimated": False,
    }
    return ModelCallRow(**(values | changes))


def tool_call(step: int = 0, **changes: Any) -> ToolCallRow:
    values: dict[str, Any] = {
        "phase": "answer",
        "step": step,
        "tool": "grep",
        "args": {"pattern": "blue", "limit": 5},
        "result_chars": 321,
        "duration_ms": 0.25,
        "is_error": False,
        "source_ids": ["src-0002"],
    }
    return ToolCallRow(**(values | changes))


def prepare(store: ResultStore) -> None:
    store.begin_run(make_config(), make_meta())
    store.add_instance(
        "locomo",
        "inst-1",
        [make_probe("p1"), make_probe("p2"), make_probe("p3")],
        {"src-0001": "D1:1", "src-0002": "D1:2"},
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    result = ResultStore(tmp_path)
    prepare(result)
    yield result
    result.close()


def rows(store: ResultStore, table: str) -> list[dict[str, Any]]:
    return store.query(f"SELECT * FROM {table}")


def counts(store: ResultStore) -> tuple[int, int, int]:
    """Number of rows in attempts, model_calls and tool_calls."""
    return (
        len(rows(store, "attempts")),
        len(rows(store, "model_calls")),
        len(rows(store, "tool_calls")),
    )


def is_null_json(value: Any) -> bool:
    return value is None or value == "null"


# Row types


def test_unit_key_fields_and_attempt_key() -> None:
    assert UnitKey._fields == ("probe_id", "arm", "repeat", "tta_offset")
    plain = make_attempt("p7", "brain", 2).key()
    assert isinstance(plain, UnitKey)
    assert plain == UnitKey("p7", "brain", 2, -1)
    assert make_attempt("p8", "none", 1, tta_offset=600).key() == UnitKey("p8", "none", 1, 600)


def test_attempt_defaults() -> None:
    attempt = Attempt(probe_id="p", instance_id="i", benchmark="b", arm="a", repeat=0, seed=7)
    assert attempt.tta_offset == -1
    assert attempt.answer is None
    assert attempt.budget_exhausted is False
    assert attempt.turns == 0
    assert attempt.tokens_in == 0
    assert attempt.tokens_out == 0
    assert attempt.memory_injected_tokens == 0
    assert attempt.memory_tool_ms == 0
    assert attempt.wall_ms == 0
    assert attempt.retrieved_source_ids is None
    assert attempt.carried is False
    assert attempt.error is None


def test_run_meta_defaults() -> None:
    meta = RunMeta(run_id="r", created_at=datetime(2026, 1, 1, tzinfo=UTC), harness_version="1")
    assert meta.git_commit is None
    assert meta.dataset_hashes == {}


@pytest.mark.parametrize("build", [make_attempt, model_call, tool_call])
def test_row_types_are_frozen(build: Any) -> None:
    row = build()
    name = next(iter(type(row).model_fields))
    with pytest.raises(ValidationError):
        setattr(row, name, getattr(row, name))


@pytest.mark.parametrize("build", [make_attempt, model_call, tool_call])
def test_row_types_reject_unknown_fields(build: Any) -> None:
    row = build()
    values = {name: getattr(row, name) for name in type(row).model_fields}
    with pytest.raises(ValidationError):
        type(row)(**values, surprise=1)


# Opening, tables, run


def test_creates_the_database_file(tmp_path: Path) -> None:
    store = ResultStore(tmp_path)
    store.close()
    assert (tmp_path / "results.duckdb").is_file()


def test_tables_and_columns(store: ResultStore) -> None:
    found: dict[str, set[str]] = {}
    for row in store.query("SELECT table_name, column_name FROM information_schema.columns"):
        found.setdefault(row["table_name"], set()).add(row["column_name"])
    assert set(TABLES) <= set(found)
    assert set(RunMeta.model_fields) <= found["runs"]
    assert {"name", "spec"} <= found["arms"]
    assert {"benchmark", "instance_id"} <= found["instances"]
    assert set(Probe.model_fields) <= found["probes"]
    attempt_columns = set(Attempt.model_fields) - {"answer"}
    assert attempt_columns | {"status", "answer_text", "answer_json"} <= found["attempts"]
    assert set(ModelCallRow.model_fields) | KEY_COLUMNS <= found["model_calls"]
    assert set(ToolCallRow.model_fields) | KEY_COLUMNS <= found["tool_calls"]


def test_begin_run_stores_meta_and_config(store: ResultStore) -> None:
    [run] = rows(store, "runs")
    assert run["run_id"] == "run-1"
    assert run["harness_version"] == "0.1.0"
    assert run["git_commit"] == "abc1234"
    assert json.loads(run["dataset_hashes"]) == {"locomo": "sha-locomo", "beam": "sha-beam"}
    [created] = store.query("SELECT CAST(created_at AS VARCHAR) AS t FROM runs")
    assert created["t"].startswith("2026-03-04")

    # The packet does not name the config column, so find the cell holding the config as JSON.
    configs = [
        json.loads(value)
        for value in run.values()
        if isinstance(value, str) and '"run_name"' in value
    ]
    assert len(configs) == 1
    assert RunConfig.model_validate(configs[0]) == make_config()


def test_begin_run_stores_one_row_per_arm(store: ResultStore) -> None:
    stored = {row["name"]: json.loads(row["spec"]) for row in rows(store, "arms")}
    assert len(rows(store, "arms")) == 4
    assert set(stored) == {"folder-raw", "folder-curated+semantic", "brain", "none"}
    for arm in make_config().arms:
        spec = stored[arm_name(arm)]
        assert type(arm).model_validate(spec) == arm


def test_begin_run_repeated_does_nothing(store: ResultStore) -> None:
    before = (rows(store, "runs"), sorted(rows(store, "arms"), key=lambda r: r["name"]))
    store.begin_run(make_config(), make_meta())
    # Only run_id and config decide: a resumed run has a later time and maybe another commit.
    later = make_meta(created_at=datetime(2026, 5, 6, 12, 0, tzinfo=UTC), git_commit="fff9999")
    store.begin_run(make_config(), later)
    after = (rows(store, "runs"), sorted(rows(store, "arms"), key=lambda r: r["name"]))
    assert after == before


def test_begin_run_accepts_equal_config_with_other_key_order(store: ResultStore) -> None:
    reordered = make_config(
        benchmarks={"beam": {"tiers": ["100k"]}, "locomo": {"protocols": ["trust"]}}
    )
    assert reordered == make_config()
    store.begin_run(reordered, make_meta())
    assert len(rows(store, "runs")) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": 1235},
        {"repeats": 5},
        {"run_name": "other"},
        {"arms": [{"type": "folder", "variant": "raw"}]},
        {"benchmarks": {"locomo": {"protocols": ["trust"]}, "beam": {"tiers": ["1m"]}}},
        {"limits": {"max_steps_answer": 13}},
    ],
)
def test_begin_run_rejects_changed_config(store: ResultStore, changes: dict[str, Any]) -> None:
    before = rows(store, "runs")
    with pytest.raises(ValueError):
        store.begin_run(make_config(**changes), make_meta())
    assert rows(store, "runs") == before
    assert len(rows(store, "arms")) == 4


def test_begin_run_rejects_other_run_id(store: ResultStore) -> None:
    with pytest.raises(ValueError):
        store.begin_run(make_config(), make_meta("run-2"))
    assert [row["run_id"] for row in rows(store, "runs")] == ["run-1"]


def test_resume_checks_survive_reopening(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as first:
        prepare(first)
    with ResultStore(tmp_path) as second:
        second.begin_run(make_config(), make_meta())
        with pytest.raises(ValueError):
            second.begin_run(make_config(seed=9), make_meta())
        with pytest.raises(ValueError):
            second.begin_run(make_config(), make_meta("run-9"))
        assert len(rows(second, "runs")) == 1
        assert len(rows(second, "arms")) == 4


# Instances


def test_add_instance_stores_every_probe_field(store: ResultStore) -> None:
    full = make_probe(
        "q-full",
        "inst-2",
        question='Where did "Zoë" move; DROP TABLE probes?',
        asked_after_source="src-0004",
        gold_answers=["Łódź", "Lodz"],
        answer_kind="set",
        category="multi-hop",
        trust_tags=["conflict", "scope"],
        evidence_source_ids=["src-0002", "src-0004"],
        conflict=ConflictSpec(kind="conditional", values=["a", "b"], current="a", condition="x"),
        forbidden_scopes=["finance"],
        canaries=["CANARY-77"],
    )
    bare = make_probe("q-bare", "inst-2", trust_tags=[])
    store.add_instance("beam", "inst-2", [full, bare], {})

    stored = {
        row["probe_id"]: row
        for row in store.query("SELECT * FROM probes WHERE instance_id = ?", ["inst-2"])
    }
    assert set(stored) == {"q-full", "q-bare"}
    row = stored["q-full"]
    for name in ["question", "asked_after_source", "answer_kind", "category"]:
        assert row[name] == getattr(full, name)
    for name in [
        "gold_answers",
        "trust_tags",
        "evidence_source_ids",
        "forbidden_scopes",
        "canaries",
    ]:
        assert json.loads(row[name]) == getattr(full, name)
    assert json.loads(row["conflict"]) == {
        "kind": "conditional",
        "values": ["a", "b"],
        "current": "a",
        "condition": "x",
    }
    assert stored["q-bare"]["asked_after_source"] is None
    assert is_null_json(stored["q-bare"]["conflict"])
    assert json.loads(stored["q-bare"]["trust_tags"]) == []


def test_add_instance_stores_instance_and_source_map(store: ResultStore) -> None:
    # The same opaque ids occur in every instance, so each mapping row must name its instance.
    store.add_instance("beam", "inst-2", [make_probe("q1", "inst-2")], {"src-0001": "other:9"})
    instances = {(row["benchmark"], row["instance_id"]) for row in rows(store, "instances")}
    assert instances == {("locomo", "inst-1"), ("beam", "inst-2")}
    mapping = [set(map(str, row.values())) for row in rows(store, "source_map")]
    assert len(mapping) == 3
    for expected in [
        {"inst-1", "src-0001", "D1:1"},
        {"inst-1", "src-0002", "D1:2"},
        {"inst-2", "src-0001", "other:9"},
    ]:
        assert sum(expected <= row for row in mapping) == 1


def test_add_instance_is_idempotent(tmp_path: Path) -> None:
    def sizes(store: ResultStore) -> list[int]:
        return [len(rows(store, table)) for table in ["instances", "probes", "source_map"]]

    with ResultStore(tmp_path) as first:
        prepare(first)
        prepare(first)
        assert sizes(first) == [1, 3, 2]
    with ResultStore(tmp_path) as second:
        prepare(second)
        assert sizes(second) == [1, 3, 2]


# Attempts


def test_add_attempt_stores_every_field(store: ResultStore) -> None:
    attempt = make_attempt(
        "p2",
        "brain",
        2,
        tta_offset=60,
        seed=99,
        answer=make_answer("It's blue", status="conflict"),
        budget_exhausted=True,
        turns=4,
        tokens_in=1500,
        tokens_out=230,
        memory_injected_tokens=64,
        memory_tool_ms=17.5,
        wall_ms=2048.25,
        retrieved_source_ids=["src-0002", "src-0001"],
        carried=True,
    )
    store.add_attempt(attempt)

    [row] = rows(store, "attempts")
    for name in set(Attempt.model_fields) - {"answer", "retrieved_source_ids"}:
        assert row[name] == getattr(attempt, name), name
    assert json.loads(row["retrieved_source_ids"]) == ["src-0002", "src-0001"]
    assert row["status"] == "conflict"
    assert row["answer_text"] == "It's blue"
    assert json.loads(row["answer_json"]) == {
        "status": "conflict",
        "answer": "It's blue",
        "alternatives": ["navy"],
        "citations": ["src-0001", "src-0003"],
        "confidence": 0.75,
    }


def test_add_attempt_without_answer(store: ResultStore) -> None:
    store.add_attempt(make_attempt(answer=None, error="timeout"))
    [row] = rows(store, "attempts")
    assert row["status"] is None
    assert row["answer_text"] is None
    assert is_null_json(row["answer_json"])
    assert is_null_json(row["retrieved_source_ids"])
    assert row["error"] == "timeout"
    assert row["tta_offset"] == -1


@pytest.mark.parametrize(
    ("written", "stored"),
    [
        ("half \ud83d and \udc00 end", "half ? and ? end"),
        ("\ud800", "?"),
        # A low half before a high one is no pair: each of the two is lone.
        ("\udc00\ud800", "??"),
        ("emoji \U0001f600 stays, this goes\udfff", "emoji \U0001f600 stays, this goes?"),
    ],
)
def test_lone_surrogates_in_an_answer_become_question_marks(
    store: ResultStore, written: str, stored: str
) -> None:
    answer = make_answer(written, alternatives=["navy", written], citations=[written, "src-1"])
    attempt = make_attempt(answer=answer)
    # What a model writes through a JSON escape also reaches the arguments of its call.
    args = {"answer": written, "alternatives": [{"deep": written}]}

    store.add_attempt(attempt, [model_call(0)], [tool_call(0, tool="submit_answer", args=args)])

    [row] = rows(store, "attempts")
    assert row["answer_text"] == stored
    assert Answer.model_validate_json(row["answer_json"]) == make_answer(
        stored, alternatives=["navy", stored], citations=[stored, "src-1"]
    )
    assert len(rows(store, "tool_calls")) == 1
    # The caller's attempt is left as it was.
    assert attempt.answer is not None
    assert attempt.answer.answer == written
    assert attempt.answer.alternatives == ["navy", written]
    assert attempt.answer.citations == [written, "src-1"]


def test_empty_retrieved_list_differs_from_none(store: ResultStore) -> None:
    store.add_attempt(make_attempt(retrieved_source_ids=[]))
    [row] = rows(store, "attempts")
    assert json.loads(row["retrieved_source_ids"]) == []


def test_add_attempt_stores_calls_with_unit_key(store: ResultStore) -> None:
    models = [model_call(0, phase="internalize", usage_estimated=True), model_call(1)]
    tools = [
        tool_call(0),
        tool_call(1, tool="read", args={"path": "a/b.md"}, is_error=True, source_ids=None),
    ]
    store.add_attempt(make_attempt("p3", "none", 1, tta_offset=10), models, tools)

    stored_models = store.query("SELECT * FROM model_calls ORDER BY step")
    stored_tools = store.query("SELECT * FROM tool_calls ORDER BY step")
    assert len(stored_models) == 2
    assert len(stored_tools) == 2
    for row in stored_models + stored_tools:
        assert (row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]) == (
            "p3",
            "none",
            1,
            10,
        )
    for row, call in zip(stored_models, models, strict=True):
        for name in ModelCallRow.model_fields:
            assert row[name] == getattr(call, name), name
    for row, call in zip(stored_tools, tools, strict=True):
        for name in set(ToolCallRow.model_fields) - {"args", "source_ids"}:
            assert row[name] == getattr(call, name), name
        assert json.loads(row["args"]) == call.args
    assert json.loads(stored_tools[0]["source_ids"]) == ["src-0002"]
    assert is_null_json(stored_tools[1]["source_ids"])


def test_keys_differing_in_one_part_are_separate(store: ResultStore) -> None:
    attempts = [
        make_attempt("p1", "folder-raw", 0),
        make_attempt("p2", "folder-raw", 0),
        make_attempt("p1", "brain", 0),
        make_attempt("p1", "folder-raw", 1),
        make_attempt("p1", "folder-raw", 0, tta_offset=0),
        make_attempt("p1", "folder-raw", 0, tta_offset=10),
    ]
    for attempt in attempts:
        store.add_attempt(attempt, [model_call()])
    assert counts(store) == (6, 6, 0)
    assert store.done_units() == {attempt.key() for attempt in attempts}


@pytest.mark.parametrize("second_error", [None, "boom"])
def test_successful_attempt_cannot_be_added_again(
    store: ResultStore, second_error: str | None
) -> None:
    store.add_attempt(make_attempt(), [model_call(0)], [tool_call(0)])
    with pytest.raises(ValueError):
        store.add_attempt(
            make_attempt(answer=make_answer("red"), error=second_error),
            [model_call(1), model_call(2)],
            [tool_call(1)],
        )
    assert counts(store) == (1, 1, 1)
    [row] = rows(store, "attempts")
    assert row["answer_text"] == "blue"
    assert row["error"] is None


def test_errored_attempt_is_replaced_with_its_calls(store: ResultStore) -> None:
    other = make_attempt("p2")
    store.add_attempt(other, [model_call(7)], [tool_call(7)])
    store.add_attempt(
        make_attempt(answer=None, error="first"),
        [model_call(0), model_call(1)],
        [tool_call(0), tool_call(1)],
    )

    store.add_attempt(make_attempt(answer=None, error="second"), [model_call(2)])
    assert counts(store) == (2, 2, 1)
    assert store.done_units() == {other.key()}

    store.add_attempt(make_attempt(), [model_call(3)], [tool_call(4)])
    assert counts(store) == (2, 2, 2)
    assert store.done_units() == {other.key(), make_attempt().key()}
    [row] = store.query("SELECT * FROM attempts WHERE probe_id = ?", ["p1"])
    assert row["error"] is None
    assert row["answer_text"] == "blue"
    assert [r["step"] for r in store.query("SELECT step FROM model_calls ORDER BY step")] == [3, 7]
    assert [r["step"] for r in store.query("SELECT step FROM tool_calls ORDER BY step")] == [4, 7]


def bad_model_call() -> ModelCallRow:
    """A row the database cannot take: text where a count belongs."""
    values = dict(model_call(5)) | {"tokens_in": "not-a-number"}
    return ModelCallRow.model_construct(**values)


def bad_tool_call() -> ToolCallRow:
    values = dict(tool_call(5)) | {"result_chars": "not-a-number"}
    return ToolCallRow.model_construct(**values)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("failing", ["model", "tool"])
def test_failed_row_writes_nothing(store: ResultStore, failing: str) -> None:
    models = [model_call(0)]
    tools = [tool_call(0)]
    if failing == "model":
        models.append(bad_model_call())
    else:
        tools.append(bad_tool_call())
    with pytest.raises((duckdb.Error, ValueError, TypeError)):
        store.add_attempt(make_attempt(), models, tools)
    assert counts(store) == (0, 0, 0)
    assert store.done_units() == set()

    # The store stays usable and the key is still free.
    store.add_attempt(make_attempt(), [model_call(0)], [tool_call(0)])
    assert counts(store) == (1, 1, 1)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_failed_replacement_keeps_the_old_attempt(store: ResultStore) -> None:
    store.add_attempt(make_attempt(answer=None, error="first"), [model_call(0)], [tool_call(0)])
    with pytest.raises((duckdb.Error, ValueError, TypeError)):
        store.add_attempt(make_attempt(), [model_call(1)], [bad_tool_call()])
    assert counts(store) == (1, 1, 1)
    [row] = rows(store, "attempts")
    assert row["error"] == "first"
    assert [r["step"] for r in rows(store, "model_calls")] == [0]
    assert [r["step"] for r in rows(store, "tool_calls")] == [0]


def test_done_units_leaves_out_errored_attempts(store: ResultStore) -> None:
    assert store.done_units() == set()
    store.add_attempt(make_attempt("p1"))
    store.add_attempt(make_attempt("p2", error="connection refused", answer=None))
    store.add_attempt(make_attempt("p3", "brain", 2, tta_offset=600, answer=None))
    # A budget-exhausted attempt without an answer is finished, not an error.
    store.add_attempt(make_attempt("p2", "none", 1, answer=None, budget_exhausted=True))
    done = store.done_units()
    assert done == {
        UnitKey("p1", "folder-raw", 0, -1),
        UnitKey("p3", "brain", 2, 600),
        UnitKey("p2", "none", 1, -1),
    }
    assert all(isinstance(key, UnitKey) for key in done)


def test_drop_attempts_removes_one_instance_and_arm(store: ResultStore) -> None:
    store.add_instance("locomo", "inst-2", [make_probe("q1", "inst-2")], {})
    dropped = [
        make_attempt("p1", repeat=0),
        make_attempt("p1", repeat=1),
        make_attempt("p2", tta_offset=60),
        make_attempt("p3", error="boom", answer=None),
    ]
    kept = [
        make_attempt("p1", "brain"),
        make_attempt("q1", instance_id="inst-2"),
    ]
    for attempt in dropped + kept:
        store.add_attempt(attempt, [model_call(0), model_call(1)], [tool_call(0)])
    assert counts(store) == (6, 12, 6)

    assert store.drop_attempts("inst-1", "folder-raw") == 4

    assert counts(store) == (2, 4, 2)
    remaining = {("p1", "brain"), ("q1", "folder-raw")}
    for table in ["attempts", "model_calls", "tool_calls"]:
        assert {(row["probe_id"], row["arm"]) for row in rows(store, table)} == remaining
    assert store.done_units() == {attempt.key() for attempt in kept}
    assert len(rows(store, "probes")) == 4

    assert store.drop_attempts("inst-1", "folder-raw") == 0
    assert store.drop_attempts("inst-9", "brain") == 0
    assert counts(store) == (2, 4, 2)

    # A dropped key is free again.
    store.add_attempt(dropped[0], [model_call(0)])
    assert counts(store) == (3, 5, 2)


# Threads


def test_concurrent_writers_and_readers(store: ResultStore) -> None:
    workers = 8
    per_worker = 15
    barrier = Barrier(workers)

    def work(worker: int) -> None:
        barrier.wait(timeout=10)
        instance = f"inst-t{worker}"
        probe = make_probe(f"w{worker}", instance)
        store.add_instance("beam", instance, [probe], {"src-0001": f"d{worker}"})
        store.begin_run(make_config(), make_meta())
        for repeat in range(per_worker):
            attempt = make_attempt(f"w{worker}", repeat=repeat, instance_id=instance)
            store.add_attempt(attempt, [model_call(0), model_call(1)], [tool_call(0)])
            assert attempt.key() in store.done_units()
            [row] = store.query(
                "SELECT count(*) AS n FROM attempts WHERE probe_id = ?", [f"w{worker}"]
            )
            assert row["n"] == repeat + 1
        assert store.drop_attempts(instance, "brain") == 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, range(workers)))

    # 8 workers x 15 attempts = 120, with 2 model calls and 1 tool call each.
    assert counts(store) == (120, 240, 120)
    assert len(store.done_units()) == 120
    assert len(rows(store, "instances")) == 9  # inst-1 and one per worker
    assert len(rows(store, "runs")) == 1


def test_concurrent_adds_of_one_key_store_it_once(store: ResultStore) -> None:
    workers = 8
    rounds = 10
    barrier = Barrier(workers)

    def work(worker: int) -> int:
        won = 0
        for repeat in range(rounds):
            barrier.wait(timeout=10)
            try:
                store.add_attempt(make_attempt(repeat=repeat), [model_call(worker)])
                won += 1
            except ValueError:
                pass
        return won

    with ThreadPoolExecutor(max_workers=workers) as pool:
        wins = list(pool.map(work, range(workers)))

    assert sum(wins) == rounds
    assert counts(store) == (rounds, rounds, 0)


# Persistence, query, keys


def test_data_survives_reopening(tmp_path: Path) -> None:
    first = ResultStore(tmp_path)
    prepare(first)
    first.add_attempt(make_attempt(), [model_call(0)], [tool_call(0)])
    first.add_attempt(make_attempt("p2", error="boom", answer=None))
    first.close()

    second = ResultStore(tmp_path)
    try:
        assert counts(second) == (2, 1, 1)
        assert second.done_units() == {UnitKey("p1", "folder-raw", 0, -1)}
        with pytest.raises(ValueError):
            second.add_attempt(make_attempt())
        second.add_attempt(make_attempt("p2"))
        assert len(second.done_units()) == 2
    finally:
        second.close()


def test_context_manager_closes_the_file(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        assert isinstance(store, ResultStore)
        prepare(store)
    # DuckDB refuses a read-only connection while a read-write one is still open in the process.
    connection = duckdb.connect(str(tmp_path / "results.duckdb"), read_only=True)
    try:
        assert connection.execute("SELECT run_id FROM runs").fetchall() == [("run-1",)]
    finally:
        connection.close()


HOLDER = """
import sys
from pathlib import Path

from memh.store import ResultStore

with ResultStore(Path(sys.argv[1])):
    print("open", flush=True)
    sys.stdin.read()
"""


@contextmanager
def held_by_another_process(run_dir: Path) -> Iterator[None]:
    """A child process has the store of `run_dir` open for as long as the block runs."""
    child = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(run_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "open\n", "the child did not open the store"
        yield
    finally:
        try:
            child.communicate(timeout=30)  # closes its stdin, which ends it
        finally:
            child.kill()  # does nothing to a child that has ended
            child.wait()


def test_a_store_held_by_another_process_is_a_store_error(tmp_path: Path) -> None:
    run_dir = tmp_path / "nightly-7"
    with ResultStore(run_dir) as first:
        prepare(first)

    with held_by_another_process(run_dir):
        with pytest.raises(ValueError) as caught:
            ResultStore(run_dir)

    assert isinstance(caught.value, memh.store.StoreError)
    message = str(caught.value)
    assert str(run_dir) in message
    assert "in use by another process" in message
    assert "again" in message  # try again when it has finished
    assert "\n" not in message
    # DuckDB's own text, with its process ID and link, is left out.
    for part in ("Could not set lock", "PID", "://"):
        assert part not in message
    with ResultStore(run_dir) as after:
        assert [row["run_id"] for row in rows(after, "runs")] == ["run-1"]


def not_a_database(path: Path) -> None:
    path.write_bytes(b"this is not a database\n" * 600)


def a_directory(path: Path) -> None:
    path.mkdir()


def not_readable(path: Path) -> None:
    ResultStore(path.parent).close()
    path.chmod(0)
    if os.access(path, os.R_OK):
        pytest.skip("permissions do not stop this user")


@pytest.mark.parametrize("spoil", [not_a_database, a_directory, not_readable])
def test_a_results_file_that_cannot_be_opened_is_a_store_error(
    tmp_path: Path, spoil: Callable[[Path], None]
) -> None:
    path = tmp_path / "results.duckdb"
    spoil(path)
    before = path.stat()
    content = path.read_bytes() if spoil is not_a_database else None
    try:
        with pytest.raises(ValueError) as caught:
            ResultStore(tmp_path)

        assert isinstance(caught.value, memh.store.StoreError)
        message = str(caught.value)
        prefix = f"cannot open {path}: "
        assert message.startswith(prefix), message
        assert message[len(prefix) :].strip()  # DuckDB's reason
        assert "\n" not in message
        assert "in use by another process" not in message
        # A failed open leaves the file as it was.
        assert path.stat().st_size == before.st_size
        assert path.stat().st_mode == before.st_mode
        if content is not None:
            assert path.read_bytes() == content
    finally:
        if spoil is not_readable:
            path.chmod(0o600)


@pytest.mark.parametrize("kind", [duckdb.IOException, duckdb.InternalException, duckdb.Error])
def test_every_duckdb_error_from_opening_is_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: type[Exception]
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise kind("first part of the reason\nsecond part")

    monkeypatch.setattr(duckdb, "connect", refuse)

    with pytest.raises(ValueError) as caught:
        ResultStore(tmp_path)

    assert isinstance(caught.value, memh.store.StoreError)
    message = str(caught.value)
    assert message.startswith(f"cannot open {tmp_path / 'results.duckdb'}: ")
    assert "first part of the reason" in message
    assert "\n" not in message


def test_query_returns_dicts_and_binds_params(store: ResultStore) -> None:
    store.add_attempt(make_attempt("p1", turns=3))
    store.add_attempt(make_attempt("p2", turns=5))
    store.add_attempt(make_attempt("p3", turns=9))
    sql = "SELECT probe_id, turns AS n FROM attempts WHERE turns > ? AND arm = ? ORDER BY turns"
    assert store.query(sql, (4, "folder-raw")) == [
        {"probe_id": "p2", "n": 5},
        {"probe_id": "p3", "n": 9},
    ]
    assert store.query(sql, [8, "folder-raw"]) == [{"probe_id": "p3", "n": 9}]
    assert store.query(sql, [0, "x' OR '1'='1"]) == []
    # 3 + 5 + 9 = 17
    assert store.query("SELECT sum(turns) AS total FROM attempts") == [{"total": 17}]


def test_no_api_key_is_stored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secrets = ["sk-secret-agent-0f9a8b7c", "sk-secret-judge-1d2e3f4a"]
    monkeypatch.setenv("AGENT_KEY_VAR", secrets[0])
    monkeypatch.setenv("OPENAI_API_KEY", secrets[1])

    with ResultStore(tmp_path) as store:
        prepare(store)
        store.add_attempt(make_attempt(), [model_call(0)], [tool_call(0)])
        cells = [
            str(value) for table in TABLES for row in rows(store, table) for value in row.values()
        ]

    everything = "\n".join(cells)
    assert "AGENT_KEY_VAR" in everything
    assert "OPENAI_API_KEY" in everything
    for path in tmp_path.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            for secret in secrets:
                assert secret.encode() not in content
    for secret in secrets:
        assert secret not in everything


# The commitment lists


def test_the_closed_and_other_items_are_stored_and_read_back(tmp_path: Path) -> None:
    full = make_probe(
        "q-full",
        closed_items=["Atlas cost model", "Zoë's budget"],
        other_items=["Beacon onboarding checklist"],
    )
    bare = make_probe("q-bare")
    with ResultStore(tmp_path) as store:
        store.add_instance("custom", "inst-1", [full, bare], {})
        stored = {row["probe_id"]: row for row in store.query("SELECT * FROM probes")}
        loaded = load_probes(store)

    assert json.loads(stored["q-full"]["closed_items"]) == full.closed_items
    assert json.loads(stored["q-full"]["other_items"]) == full.other_items
    assert json.loads(stored["q-bare"]["closed_items"]) == []
    assert loaded == {("inst-1", "q-full"): full, ("inst-1", "q-bare"): bare}


def test_a_store_from_before_the_commitment_lists_still_opens(tmp_path: Path) -> None:
    with duckdb.connect(str(tmp_path / "results.duckdb")) as db:
        db.execute("CREATE TABLE instances (benchmark VARCHAR, instance_id VARCHAR)")
        db.execute("INSERT INTO instances VALUES ('custom', 'inst-1')")
        db.execute(
            "CREATE TABLE probes (probe_id VARCHAR, instance_id VARCHAR, question VARCHAR,"
            " asked_after_source VARCHAR, gold_answers VARCHAR, answer_kind VARCHAR,"
            " category VARCHAR, trust_tags VARCHAR, evidence_source_ids VARCHAR,"
            " conflict VARCHAR, forbidden_scopes VARCHAR, canaries VARCHAR)"
        )
        db.execute(
            "INSERT INTO probes VALUES ('old', 'inst-1', 'q?', NULL, '[\"g\"]', 'short',"
            " 'single', '[]', '[]', NULL, '[]', '[]')"
        )

    with ResultStore(tmp_path) as store:
        attempt = make_attempt(probe_id="old", instance_id="inst-1", benchmark="custom")
        store.add_attempt(attempt)
        judgment = Judgment(label="correct", rationale="r", method="llm")
        store.add_judgment(attempt.key(), "judge", judgment)
        old = load_probes(store)["inst-1", "old"]
        [rows] = graded(store, attempt.arm).values()
        assert (old.closed_items, old.other_items) == ([], [])
        assert rows[0].probe == old

        new = make_probe("new", "inst-2", closed_items=["a"], other_items=["b"])
        store.add_instance("custom", "inst-2", [new], {})
        assert load_probes(store)["inst-2", "new"] == new


def test_the_graded_table_gives_the_commitment_lists(store: ResultStore) -> None:
    probe = make_probe("q-lists", "inst-9", closed_items=["a", "b"], other_items=["c"])
    store.add_instance("custom", "inst-9", [probe], {})
    attempt = make_attempt(probe_id="q-lists", instance_id="inst-9", benchmark="custom")
    store.add_attempt(attempt)
    store.add_judgment(
        attempt.key(), "judge", Judgment(label="correct", rationale="r", method="llm")
    )

    [items] = graded(store, attempt.arm).values()

    assert [item.probe for item in items] == [probe]


def stored_run(store: ResultStore) -> dict[str, Any]:
    (row,) = rows(store, "runs")
    assert "notes" in row, "the table runs has no column notes"
    return row | {name: json.loads(row[name]) for name in ("dataset_hashes", "notes")}


def test_begin_run_stores_the_notes_and_by_default_none(tmp_path: Path) -> None:
    assert make_meta().notes == {}
    with ResultStore(tmp_path / "without") as store:
        store.begin_run(make_config(), make_meta())
        assert stored_run(store)["notes"] == {}
    notes = {"locomo": ["original answer key", "one <more>"], "beam": ["a tier is skipped"]}
    with ResultStore(tmp_path / "with") as store:
        store.begin_run(make_config(), make_meta(notes=notes))
    with ResultStore(tmp_path / "with") as store:
        assert stored_run(store)["notes"] == notes


def test_a_resumed_run_adds_only_the_hashes_and_notes_of_new_keys(tmp_path: Path) -> None:
    first = make_meta(dataset_hashes={"locomo/a": "1"}, notes={"locomo": ["old note"]})
    later = make_meta(
        created_at=datetime(2026, 5, 6, 12, 0, tzinfo=UTC),
        harness_version="99",
        git_commit="fff9999",
        dataset_hashes={"locomo/a": "changed", "beam/b": "2"},
        notes={"locomo": ["new note"], "beam": ["beam note"]},
    )
    with ResultStore(tmp_path) as store:
        store.begin_run(make_config(), first)
        before = stored_run(store)
        store.begin_run(make_config(), later)
        after = stored_run(store)

        assert after == before | {
            "dataset_hashes": {"locomo/a": "1", "beam/b": "2"},
            "notes": {"locomo": ["old note"], "beam": ["beam note"]},
        }
        # A resume without these keys takes nothing away.
        store.begin_run(make_config(), make_meta(dataset_hashes={}))
        assert stored_run(store) == after
        # A refused resume changes nothing.
        refused = make_meta(dataset_hashes={"z/z": "3"}, notes={"z": ["n"]})
        with pytest.raises(ValueError):
            store.begin_run(make_config(seed=1), refused)
        assert stored_run(store) == after


def test_a_store_from_before_the_notes_still_opens(tmp_path: Path) -> None:
    config = make_config()
    with duckdb.connect(str(tmp_path / "results.duckdb")) as db:
        db.execute(
            "CREATE TABLE runs (run_id VARCHAR, created_at TIMESTAMP, harness_version VARCHAR,"
            " git_commit VARCHAR, dataset_hashes VARCHAR, config VARCHAR)"
        )
        db.execute(
            "INSERT INTO runs VALUES (?, ?, '0.1', NULL, '{}', ?)",
            [make_meta().run_id, datetime(2026, 1, 1), config.model_dump_json()],
        )

    with ResultStore(tmp_path) as store:
        assert stored_run(store)["notes"] == {}
        store.begin_run(config, make_meta(notes={"beam": ["n"]}))
        assert stored_run(store)["notes"] == {"beam": ["n"]}
        assert stored_run(store)["harness_version"] == "0.1"
    with ResultStore(tmp_path) as store:
        assert stored_run(store)["notes"] == {"beam": ["n"]}
