"""Tests for `ResultStore.together()`: many writes in one transaction, all of them or none."""

import threading
from collections.abc import Iterator
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memh.config import RunConfig
from memh.schema import Answer, Judgment, Probe, Validation
from memh.store import (
    Attempt,
    Internalization,
    ModelCallRow,
    ResultStore,
    RunMeta,
    ToolCallRow,
    UnitKey,
)

ARM = "folder-raw"


class Boom(Exception):
    pass


def begin(store: ResultStore) -> None:
    endpoint = {"base_url": "http://localhost:4000/v1", "api_key_env": "NONE"}
    config = RunConfig.model_validate(
        {
            "run_name": "together",
            "models": {"agent": endpoint | {"model": "a"}, "judge": endpoint | {"model": "j"}},
            "arms": [{"type": "folder", "variant": "raw"}],
            "benchmarks": {"locomo": {}},
        }
    )
    created = datetime(2026, 3, 4, 12, 0, tzinfo=UTC)
    store.begin_run(config, RunMeta(run_id="r-1", created_at=created, harness_version="1"))


def add_instance(store: ResultStore) -> None:
    probes = [
        Probe(
            probe_id=f"p{number}",
            instance_id="i-1",
            question=f"Question {number}?",
            gold_answers=["blue"],
            answer_kind="short",
            category="single-hop",
            trust_tags=["update"],
        )
        for number in range(1, 5)
    ]
    store.add_instance("locomo", "i-1", probes, {"src-0001": "D1:1"})


def attempt(probe: str) -> Attempt:
    answer = Answer(status="answered", answer=f"blue {probe}", citations=[], confidence=0.5)
    return Attempt(
        probe_id=probe,
        instance_id="i-1",
        benchmark="locomo",
        arm=ARM,
        repeat=0,
        seed=1,
        answer=answer,
        turns=2,
        tokens_in=100,
    )


def call(phase: str = "answer") -> ModelCallRow:
    return ModelCallRow(
        phase=phase,
        step=1,
        model="a",
        prompt_sha256="h",
        tokens_in=10,
        tokens_out=2,
        latency_ms=5.0,
        finish_reason="stop",
        usage_estimated=False,
    )


def judge(store: ResultStore, probe: str) -> None:
    judgment = Judgment(label="correct", rationale="it is", method="llm")
    key = UnitKey(probe, ARM, 0, -1)
    store.add_judgment(key, "j", judgment, model_calls=[call("judge")])


def write_everything(store: ResultStore) -> None:
    """One of each kind of write that a finished run needs."""
    begin(store)
    add_instance(store)
    store.add_memory_section(ARM, "Use the folder.")
    store.add_internalization(
        Internalization(
            benchmark="locomo",
            instance_id="i-1",
            arm=ARM,
            position=1,
            tokens_in=50,
            wall_ms=4.0,
            quiesce_ms=0.0,
            pending=0,
            snapshot_path="snap",
        )
    )
    tool = ToolCallRow(
        phase="answer",
        step=1,
        tool="grep",
        args={"pattern": "blue"},
        result_chars=3,
        duration_ms=1.0,
        is_error=False,
        source_ids=["src-0001"],
    )
    for probe in ("p1", "p2"):
        store.add_attempt(attempt(probe), [call()], [tool])
        judge(store, probe)
    store.set_judge_validations([Validation(benchmark="locomo", judge_model="j", status="passed")])
    store.set_verdicts([("mine", "WIN", "{}")])


def everything(store: ResultStore) -> dict[str, list[str]]:
    """All rows of all tables, in an order of their own."""
    names = sorted(row["table_name"] for row in store.query("SELECT * FROM duckdb_tables()"))
    return {
        name: sorted(repr(row) for row in store.query(f"SELECT * FROM {name}")) for name in names
    }


def answered(store: ResultStore) -> set[str]:
    return {key.probe_id for key in store.done_units()}


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    found = ResultStore(tmp_path / "run")
    begin(found)
    add_instance(found)
    yield found
    found.close()


def assert_usable(store: ResultStore) -> None:
    """A write by itself and a block both still work."""
    before = answered(store)
    store.add_attempt(attempt("p3"))
    with store.together():
        store.add_attempt(attempt("p4"))
    assert answered(store) == before | {"p3", "p4"}


def test_what_is_written_inside_is_there_afterwards(tmp_path: Path) -> None:
    store = ResultStore(tmp_path)
    with store.together():
        write_everything(store)
    store.close()

    with ResultStore(tmp_path) as again:
        assert answered(again) == {"p1", "p2"}
        assert len(again.query("SELECT * FROM judgments")) == 2
        assert again.verdicts() == [("mine", "WIN", "{}")]


def test_the_rows_are_those_that_are_written_without_it(tmp_path: Path) -> None:
    with ResultStore(tmp_path / "one") as alone:
        write_everything(alone)
        expected = everything(alone)

    with ResultStore(tmp_path / "two") as grouped:
        with grouped.together():
            write_everything(grouped)
        assert everything(grouped) == expected


def test_reading_inside_sees_what_was_written(store: ResultStore) -> None:
    with store.together():
        store.add_attempt(attempt("p1"))
        assert answered(store) == {"p1"}
        judge(store, "p1")
        [row] = store.query("SELECT label FROM judgments")
        assert row["label"] == "correct"
        found = store.attempt(UnitKey("p1", ARM, 0, -1))
        assert found is not None and found.tokens_in == 100


def test_nothing_is_stored_if_the_block_raises(store: ResultStore) -> None:
    store.add_attempt(attempt("p1"))
    before = everything(store)

    with pytest.raises(Boom), store.together():
        store.add_attempt(attempt("p2"))
        judge(store, "p1")
        store.set_verdicts([("mine", "LOSS", "{}")])
        raise Boom

    assert everything(store) == before
    assert_usable(store)


@pytest.mark.parametrize("failing", ["an answer a second time", "a label without an answer"])
def test_an_error_that_is_swallowed_spoils_the_whole_block(
    store: ResultStore, failing: str
) -> None:
    store.add_attempt(attempt("p1"))
    before = everything(store)
    block = store.together()
    went_on = []

    with pytest.raises(Exception), block:  # noqa: B017 - which error it is, is left open
        store.add_attempt(attempt("p2"))
        with pytest.raises(ValueError):
            if failing == "an answer a second time":
                store.add_attempt(attempt("p1"))
            else:
                judge(store, "p4")
        with suppress(Exception):  # it may refuse to write more
            store.add_attempt(attempt("p3"))
        went_on.append(True)

    assert went_on == [True]  # it is the end of the block that raised
    assert everything(store) == before
    assert_usable(store)


FAILING_READS = {
    "a query of an unknown table": lambda store: store.query("SELECT * FROM no_such_table"),
    "a query with a value that cannot be cast": lambda store: store.query(
        "SELECT CAST(? AS INTEGER)", ["blue"]
    ),
}

# The table that each of these reads is taken away inside the block, so that it fails.
FAILING_METHODS = {
    "verdicts": ("verdicts", ResultStore.verdicts),
    "done_units": ("attempts", ResultStore.done_units),
}


@pytest.mark.parametrize("failing", list(FAILING_READS))
def test_a_read_that_fails_and_is_swallowed_spoils_the_whole_block(
    store: ResultStore, failing: str
) -> None:
    store.add_attempt(attempt("p1"))
    before = everything(store)
    block = store.together()
    went_on = []

    with pytest.raises(Exception), block:  # noqa: B017 - which error it is, is left open
        store.add_attempt(attempt("p2"))
        judge(store, "p1")
        with pytest.raises(Exception):  # noqa: B017
            FAILING_READS[failing](store)
        went_on.append(True)  # and nothing more is read or written

    assert went_on == [True]  # it is the end of the block that raised
    assert everything(store) == before
    assert_usable(store)


@pytest.mark.parametrize("method", list(FAILING_METHODS))
def test_any_method_that_fails_and_is_swallowed_spoils_the_whole_block(
    store: ResultStore, method: str
) -> None:
    table, read = FAILING_METHODS[method]
    store.add_attempt(attempt("p1"))
    before = everything(store)
    block = store.together()
    went_on = []

    with pytest.raises(Exception), block:  # noqa: B017 - which error it is, is left open
        store.add_attempt(attempt("p2"))
        store.query(f"DROP TABLE {table}")
        with pytest.raises(Exception):  # noqa: B017
            read(store)
        went_on.append(True)

    assert went_on == [True]
    assert everything(store) == before
    assert_usable(store)


@pytest.mark.parametrize("failing", list(FAILING_READS))
def test_a_read_that_fails_outside_of_a_block_disturbs_nothing(
    store: ResultStore, failing: str
) -> None:
    store.add_attempt(attempt("p1"))

    with pytest.raises(Exception):  # noqa: B017
        FAILING_READS[failing](store)

    assert answered(store) == {"p1"}
    assert_usable(store)


def test_blocks_cannot_be_nested(store: ResultStore) -> None:
    before = everything(store)

    with pytest.raises(RuntimeError), store.together():
        store.add_attempt(attempt("p1"))
        with store.together():
            pass

    assert everything(store) == before
    assert_usable(store)


@pytest.mark.parametrize("fails", [False, True], ids=["the block ends", "the block raises"])
@pytest.mark.parametrize("grouped", [False, True], ids=["one write", "a block of its own"])
def test_another_thread_waits_until_the_block_ends(
    store: ResultStore, grouped: bool, fails: bool
) -> None:
    errors: list[BaseException] = []
    started = threading.Event()

    def write() -> None:
        started.set()
        try:
            if grouped:
                with store.together():
                    store.add_attempt(attempt("p2"))
            else:
                store.add_attempt(attempt("p2"))
        except BaseException as error:
            errors.append(error)

    other = threading.Thread(target=write, daemon=True)

    with suppress(Boom), store.together():
        store.add_attempt(attempt("p1"))
        other.start()
        assert started.wait(5)
        other.join(0.3)
        assert other.is_alive(), "the other thread did not wait"
        assert answered(store) == {"p1"}
        if fails:
            raise Boom

    other.join(10)
    assert not other.is_alive(), "the other thread never went on"
    assert errors == []
    # What the other thread wrote is no part of the block.
    assert answered(store) == ({"p2"} if fails else {"p1", "p2"})
    assert_usable(store)
