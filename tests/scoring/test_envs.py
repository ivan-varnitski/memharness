"""Tests for memh.scoring.envs: how a simulated day enters accuracy and FSR."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from memh.schema import Answer, Judgment, Probe
from memh.scoring.envs import day_rows, trust_table
from memh.scoring.table import Cell, ProbeRow, composite, probe_table, value
from memh.scoring.trust import TRUST_METRICS
from memh.store import Attempt, ResultStore, UnitKey, UnitRecord

ARM = "folder-raw"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path) as opened:
        yield opened


def probe(probe_id: str, instance: str, category: str = "day") -> Probe:
    return Probe(
        probe_id=probe_id,
        instance_id=instance,
        question="Monday: carry out the day's tasks on time.",
        gold_answers=[],
        answer_kind="free",
        category=category,
        trust_tags=["commitment"],
    )


def add_env(
    store: ResultStore,
    probe_id: str,
    scores: list[dict[str, float] | None],
    *,
    arm: str = ARM,
    benchmark: str = "pmbench",
    answer: Answer | None = None,
) -> None:
    """One env unit with a repeat per entry of `scores`; None is a failed repeat."""
    instance = f"instance-of-{probe_id}"
    store.add_instance(benchmark, instance, [probe(probe_id, instance)], {})
    for repeat, one in enumerate(scores):
        attempt = Attempt(
            probe_id=probe_id,
            instance_id=instance,
            benchmark=benchmark,
            arm=arm,
            repeat=repeat,
            seed=repeat,
            answer=answer,
            error="boom" if one is None else None,
        )
        store.add_units([UnitRecord(attempt, one or {}, [], [], [])])


def judged(store: ResultStore, probe_id: str, label: str, benchmark: str = "other") -> None:
    instance = f"instance-of-{probe_id}"
    store.add_instance(benchmark, instance, [probe(probe_id, instance, "qa")], {})
    attempt = Attempt(
        probe_id=probe_id,
        instance_id=instance,
        benchmark=benchmark,
        arm=ARM,
        repeat=0,
        seed=0,
        answer=Answer(status="answered", answer="x", confidence=0.5),
    )
    store.add_attempt(attempt)
    judge(store, probe_id, label)


def judge(store: ResultStore, probe_id: str, label: str) -> None:
    judgment = Judgment(label=label, rationale="r", method="rule")
    store.add_judgment(UnitKey(probe_id, ARM, 0, -1), "judge", judgment)


def day(tp: float, fp: float, fn: float) -> dict[str, float]:
    return {"tp": tp, "fp": fp, "fn": fn, "hits": tp, "misses": fn, "state_queries": 9.0}


def cells(accuracy: tuple[float, float], fsr: tuple[float, float]) -> dict[str, Cell]:
    zero = {name: Cell(0.0, 0.0) for name in TRUST_METRICS}
    return zero | {
        "accuracy": Cell(*accuracy),
        "lenient_accuracy": Cell(*accuracy),
        "false_statement_rate": Cell(*fsr),
    }


def by_id(rows: list[ProbeRow]) -> dict[str, ProbeRow]:
    found = {row.probe_id: row for row in rows}
    assert len(found) == len(rows), "a unit is counted twice"
    return found


@pytest.mark.parametrize(
    ("counts", "accuracy", "fsr"),
    [
        ((3, 1, 2), (6, 9), (1, 4)),  # 2*3 of 2*3+1+2; 1 of 3+1
        ((5, 0, 0), (10, 10), (0, 5)),
        ((0, 4, 1), (0, 5), (4, 4)),
        ((0, 0, 3), (0, 3), (0, 0)),
        ((0, 2, 0), (0, 2), (2, 2)),
        ((0, 0, 0), (0, 0), (0, 0)),
    ],
)
def test_a_day_becomes_set_f1_and_the_share_of_wrong_choices(
    store: ResultStore,
    counts: tuple[int, int, int],
    accuracy: tuple[float, float],
    fsr: tuple[float, float],
) -> None:
    add_env(store, "pmbench-42-d3", [day(*map(float, counts))])

    (row,) = day_rows(store, ARM)

    assert (row.benchmark, row.probe_id) == ("pmbench", "pmbench-42-d3")
    assert row.instance_id == "instance-of-pmbench-42-d3"
    assert (row.category, row.trust_tags) == ("day", ("commitment",))
    assert row.cells == cells(accuracy, fsr)


def test_the_cells_are_means_over_the_repeats_that_did_not_fail(store: ResultStore) -> None:
    # Accuracy pairs (4, 5) and (0, 3): means (2, 4). FSR pairs (1, 3) and (0, 0): (0.5, 1.5).
    add_env(store, "d1", [day(2.0, 1.0, 0.0), None, day(0.0, 0.0, 3.0)])
    add_env(store, "d2", [None, None])
    add_env(store, "d3", [None, day(1.0, 1.0, 1.0)])  # (2, 4) and (1, 2)

    rows = by_id(day_rows(store, ARM))

    assert set(rows) == {"d1", "d3"}
    assert rows["d1"].cells == cells((2, 4), (0.5, 1.5))
    assert rows["d3"].cells == cells((2, 4), (1, 2))


def test_each_arm_has_its_own_rows(store: ResultStore) -> None:
    add_env(store, "d1", [day(1.0, 0.0, 0.0)])
    add_env(store, "d1", [day(0.0, 1.0, 1.0)], arm="none")
    add_env(store, "d2", [day(1.0, 1.0, 0.0)], arm="none")

    assert by_id(day_rows(store, ARM))["d1"].cells == cells((2, 2), (0, 1))
    assert set(by_id(day_rows(store, ARM))) == {"d1"}
    assert by_id(day_rows(store, "none"))["d1"].cells == cells((0, 2), (1, 1))
    assert set(by_id(day_rows(store, "none"))) == {"d1", "d2"}
    assert day_rows(store, "absent") == []


def test_only_units_with_tp_fp_and_fn_give_day_rows(store: ResultStore) -> None:
    add_env(store, "d1", [day(1.0, 0.0, 1.0)])
    add_env(store, "scored-otherwise", [{"precision": 0.5, "tp": 1.0}], benchmark="memtrack")
    add_env(store, "no-scores", [{}], benchmark="memtrack")
    judged(store, "q1", "correct")

    assert [row.probe_id for row in day_rows(store, ARM)] == ["d1"]


def test_the_trust_table_is_the_judged_rows_and_the_day_rows(store: ResultStore) -> None:
    judged(store, "q1", "correct")
    judged(store, "q2", "incorrect")
    answer = Answer(status="answered", answer="done", confidence=1.0)
    add_env(store, "m1", [{"precision": 0.5}], benchmark="memtrack", answer=answer)
    judge(store, "m1", "correct")
    add_env(store, "d1", [day(1.0, 1.0, 2.0)])
    add_env(store, "d2", [day(3.0, 0.0, 0.0)])

    rows = by_id(trust_table(store, ARM))

    judged_rows = by_id(probe_table(store, ARM, TRUST_METRICS))
    assert set(judged_rows) == {"q1", "q2", "m1"}
    assert rows == judged_rows | by_id(day_rows(store, ARM))
    assert set(rows) == {"q1", "q2", "m1", "d1", "d2"}
    # pmbench pools its days: (2 + 6) of (5 + 6); other: 1 of 2; memtrack: 1 of 1.
    table = trust_table(store, ARM)
    pooled = value([row for row in table if row.benchmark == "pmbench"], "accuracy")
    assert pooled == pytest.approx(8 / 11)
    assert composite(table, "accuracy") == pytest.approx((8 / 11 + 1 / 2 + 1) / 3)
    # FSR: pmbench 1 of 5, other 1 of 2, memtrack 0 of 1.
    assert composite(table, "false_statement_rate") == pytest.approx((1 / 5 + 1 / 2 + 0) / 3)


def test_a_judged_env_unit_is_not_counted_twice(store: ResultStore) -> None:
    answer = Answer(status="answered", answer="done", confidence=1.0)
    add_env(store, "m1", [day(1.0, 1.0, 1.0)], benchmark="memtrack", answer=answer)
    judge(store, "m1", "correct")

    (row,) = trust_table(store, ARM)

    assert row.cells == probe_table(store, ARM, TRUST_METRICS)[0].cells
    assert row.cells["accuracy"] == Cell(1.0, 1.0)


def test_an_empty_store_has_no_rows(store: ResultStore) -> None:
    assert day_rows(store, ARM) == []
    assert trust_table(store, ARM) == []
