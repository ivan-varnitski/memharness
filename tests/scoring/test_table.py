"""Tests for memh.scoring.table: one row per probe, from the attempts that count."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.schema import Answer, ConflictSpec, Judgment, Probe
from memh.scoring.table import Cell, Graded, ProbeRow, composite, graded, probe_table, value
from memh.store import Attempt, ResultStore, RunMeta

ALPHA, BETA = "table-alpha", "table-beta"
ARM, OTHER = "folder-raw", "other-mem"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    config = RunConfig(
        run_name="table",
        models=Models(agent=endpoint("agent"), judge=endpoint("judge")),
        arms=[
            FolderArm(type="folder", variant="raw"),
            ExternalArm(type="external", name=OTHER, mcp="stdio:x", control="http://x.invalid"),
        ],
        benchmarks={ALPHA: {}, BETA: {}},
    )
    created = datetime(2026, 3, 1, 12, tzinfo=UTC)
    with ResultStore(tmp_path / "run") as made:
        made.begin_run(config, RunMeta(run_id="r", created_at=created, harness_version="1"))
        yield made


def make_probe(name: str, benchmark: str = ALPHA, **changes: Any) -> Probe:
    values: dict[str, Any] = {
        "probe_id": name,
        "instance_id": f"{benchmark}-i1",
        "question": "q?",
        "gold_answers": ["g"],
        "answer_kind": "short",
        "category": "single",
        "trust_tags": [],
    }
    return Probe(**(values | changes))


def add_probes(store: ResultStore, *probes: Probe, benchmark: str = ALPHA) -> None:
    store.add_instance(benchmark, f"{benchmark}-i1", list(probes), {})


def add(
    store: ResultStore,
    probe: str,
    label: str | None = "correct",
    *,
    benchmark: str = ALPHA,
    arm: str = ARM,
    repeat: int = 0,
    tta_offset: int = -1,
    error: str | None = None,
    judge_error: str | None = None,
    answer: Answer | None = None,
) -> None:
    """Store one attempt; a label of None leaves it unjudged."""
    if answer is None and error is None:
        answer = Answer(status="answered", answer=f"answer {repeat}", confidence=0.5)
    attempt = Attempt(
        probe_id=probe,
        instance_id=f"{benchmark}-i1",
        benchmark=benchmark,
        arm=arm,
        repeat=repeat,
        tta_offset=tta_offset,
        seed=1,
        answer=answer,
        error=error,
    )
    store.add_attempt(attempt)
    if judge_error is not None:
        store.add_judgment(attempt.key(), "judge", None, error=judge_error)
    elif label is not None and error is None:
        judgment = Judgment(label=label, rationale="r", method="llm")  # type: ignore[arg-type]
        store.add_judgment(attempt.key(), "judge", judgment)


def right(item: Graded) -> Cell:
    return Cell(float(item.judgment.label == "correct"), 1.0)


def wrong_of_two(item: Graded) -> Cell:
    """A denominator that differs between repeats."""
    return Cell(float(item.judgment.label == "incorrect"), 2.0 if item.answer.answer else 0.0)


def rows_of(store: ResultStore, arm: str = ARM) -> dict[str, ProbeRow]:
    return {row.probe_id: row for row in probe_table(store, arm, {"right": right})}


def row(benchmark: str, probe: str, num: float, den: float) -> ProbeRow:
    return ProbeRow(
        benchmark=benchmark,
        probe_id=probe,
        instance_id="i",
        category="c",
        trust_tags=(),
        cells={"m": Cell(num, den)},
    )


def test_graded_rebuilds_probe_answer_and_judgment(store: ResultStore) -> None:
    probe = make_probe(
        "p1",
        trust_tags=["update", "conflict"],
        evidence_source_ids=["src-1", "src-2"],
        conflict=ConflictSpec(kind="dynamic", values=["a", "b"], current="b"),
        asked_after_source="src-9",
        forbidden_scopes=["internal"],
        canaries=["heron"],
    )
    add_probes(store, probe)
    answer = Answer(status="conflict", answer="b", citations=["src-2"], confidence=0.25)
    add(store, "p1", None, answer=answer)
    judgment = Judgment(
        label="partial", rationale="why", surfaced_conflict=True, method="llm", prompt_hash="h"
    )
    key = Attempt(
        probe_id="p1", instance_id="x", benchmark=ALPHA, arm=ARM, repeat=0, seed=1, error="e"
    ).key()
    store.add_judgment(key, "judge", judgment)

    assert graded(store, ARM) == {(ALPHA, "p1"): [Graded(probe, answer, judgment)]}


def test_graded_keeps_the_repeats_in_order(store: ResultStore) -> None:
    add_probes(store, make_probe("p1"))
    texts = {0: "zebra", 1: "ant", 2: "mole", 10: "bee"}
    for repeat in (2, 10, 0, 1):
        answer = Answer(status="answered", answer=texts[repeat], confidence=0.5)
        add(store, "p1", repeat=repeat, answer=answer)

    [items] = graded(store, ARM).values()

    assert [item.answer.answer for item in items] == ["zebra", "ant", "mole", "bee"]


def test_only_judged_attempts_of_the_arm_count(store: ResultStore) -> None:
    names = ["ok", "errored", "planned", "unjudged", "judge-failed", "offset", "other-arm", "never"]
    add_probes(store, *[make_probe(name) for name in names])
    add(store, "ok")
    add(store, "errored", error="ModelError: down")
    add(store, "planned", error="planned")
    add(store, "unjudged", None)
    add(store, "judge-failed", judge_error="JudgeError: bad")
    add(store, "offset", tta_offset=0)
    add(store, "other-arm", arm=OTHER)
    # The same exclusions next to a repeat that counts.
    add(store, "ok", repeat=1, error="ModelError: down")
    add(store, "ok", None, repeat=2)
    add(store, "ok", repeat=3, judge_error="JudgeError: bad")
    add(store, "ok", "incorrect", tta_offset=60)
    add(store, "ok", "incorrect", arm=OTHER)

    assert {name: row.cells["right"] for name, row in rows_of(store).items()} == {"ok": (1.0, 1.0)}
    assert sorted(rows_of(store, OTHER)) == ["ok", "other-arm"]
    assert rows_of(store, "no-such-arm") == {}


def test_answers_of_native_instances_are_left_out(store: ResultStore) -> None:
    add_probes(store, make_probe("t1"))
    native = make_probe("n1", BETA)
    store.add_instance(BETA, f"{BETA}-i1", [native], {}, protocol="native")
    add(store, "t1")
    add(store, "n1", benchmark=BETA)  # judged, and still not a trust answer

    assert list(graded(store, ARM)) == [(ALPHA, "t1")]
    assert sorted(rows_of(store)) == ["t1"]


def test_a_row_describes_its_probe(store: ResultStore) -> None:
    add_probes(store, make_probe("p1", category="temporal", trust_tags=["temporal", "update"]))
    add(store, "p1")

    [found] = probe_table(store, ARM, {"right": right})

    assert found == ProbeRow(
        benchmark=ALPHA,
        probe_id="p1",
        instance_id=f"{ALPHA}-i1",
        category="temporal",
        trust_tags=("temporal", "update"),
        cells={"right": Cell(1.0, 1.0)},
    )
    with pytest.raises(FrozenInstanceError):
        found.category = "x"  # type: ignore[misc]


def test_cells_are_means_over_the_used_repeats(store: ResultStore) -> None:
    add_probes(store, make_probe("p1"), make_probe("p2"))
    empty = Answer(status="abstained", answer="", confidence=0.0)
    add(store, "p1", "correct")
    add(store, "p1", "incorrect", repeat=1)
    add(store, "p1", "incorrect", repeat=2)
    add(store, "p1", "abstained_bad", repeat=3, answer=empty)
    add(store, "p1", repeat=4, error="ModelError: down")
    add(store, "p2", "correct")

    rows = probe_table(store, ARM, {"right": right, "wrong": wrong_of_two})

    assert [row.probe_id for row in rows] == ["p1", "p2"]
    assert rows[0].cells["right"] == pytest.approx((0.25, 1.0))
    assert rows[0].cells["wrong"] == pytest.approx((0.5, 1.5))  # (0+1+1+0)/4, (2+2+2+0)/4
    assert rows[1].cells["wrong"] == (0.0, 2.0)
    assert isinstance(rows[0].cells["right"], Cell)
    # p1 has four repeats and p2 one, yet both weigh the same: (0.25 + 1) / 2
    assert value(rows, "right") == pytest.approx(0.625)
    assert value(rows, "wrong") == pytest.approx(0.5 / 3.5)


def test_rows_are_ordered_by_benchmark_then_probe(store: ResultStore) -> None:
    add_probes(store, make_probe("a2", BETA), make_probe("a1", BETA), benchmark=BETA)
    add_probes(store, make_probe("z2"), make_probe("z1"))
    for name in ("a2", "a1"):
        add(store, name, benchmark=BETA)
    for name in ("z2", "z1"):
        add(store, name)

    rows = probe_table(store, ARM, {"right": right})

    assert [(row.benchmark, row.probe_id) for row in rows] == [
        (ALPHA, "z1"),
        (ALPHA, "z2"),
        (BETA, "a1"),
        (BETA, "a2"),
    ]


def test_value_pools_and_composite_weighs_benchmarks_equally() -> None:
    rows = [row(ALPHA, "p1", 1, 1), row(ALPHA, "p2", 0, 1), row(ALPHA, "p3", 0, 2)]
    rows += [row(BETA, "q1", 1, 1)]

    assert value(rows, "m") == pytest.approx(2 / 5)
    assert value(iter(rows[:3]), "m") == pytest.approx(1 / 4)
    assert composite(rows, "m") == pytest.approx((1 / 4 + 1) / 2)
    assert composite(iter(rows), "m") == pytest.approx(0.625)


def test_no_denominator_gives_none_and_not_zero() -> None:
    undefined = [row(BETA, "q1", 0, 0), row(BETA, "q2", 0, 0)]

    assert value([], "m") is None
    assert composite([], "m") is None
    assert value(undefined, "m") is None
    assert composite(undefined, "m") is None
    # Left out of the composite, not counted as zero.
    assert composite([row(ALPHA, "p1", 1, 2), *undefined], "m") == pytest.approx(0.5)
    assert value([row(ALPHA, "p1", 0, 2)], "m") == 0.0


def test_an_unknown_metric_is_a_key_error() -> None:
    with pytest.raises(KeyError):
        value([row(ALPHA, "p1", 1, 1)], "nope")
    with pytest.raises(KeyError):
        composite([row(ALPHA, "p1", 1, 1)], "nope")
