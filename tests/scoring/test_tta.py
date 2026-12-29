"""Tests for memh.scoring.tta: how soon after its source an arm can answer a probe."""

import random
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest

from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.schema import Answer, Judgment, Label, Probe
from memh.scoring.tta import OffsetPoint, TTARow, TTASummary, summarise, tta_rows
from memh.store import Attempt, ResultStore, RunMeta

ALPHA, BETA = "tta-alpha", "tta-beta"
ARM, OTHER = "folder-raw", "other-mem"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    config = RunConfig(
        run_name="tta",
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


def add_probes(store: ResultStore, *names: str, benchmark: str = ALPHA) -> None:
    instance = f"{benchmark}-i1"
    probes = [
        Probe(
            probe_id=name,
            instance_id=instance,
            question="q?",
            gold_answers=["g"],
            answer_kind="short",
            category="single",
            trust_tags=[],
        )
        for name in names
    ]
    store.add_instance(benchmark, instance, probes, {})


def add(
    store: ResultStore,
    probe: str,
    offset: int,
    label: Label | None = "correct",
    *,
    benchmark: str = ALPHA,
    arm: str = ARM,
    repeat: int = 0,
    error: str | None = None,
    judge_error: str | None = None,
    carried: bool = False,
) -> None:
    """Store one attempt; a label of None leaves it unjudged, and a carried one always is."""
    answer = None if error else Answer(status="answered", answer="a", confidence=0.5)
    attempt = Attempt(
        probe_id=probe,
        instance_id=f"{benchmark}-i1",
        benchmark=benchmark,
        arm=arm,
        repeat=repeat,
        tta_offset=offset,
        seed=1,
        answer=answer,
        carried=carried,
        error=error,
    )
    store.add_attempt(attempt)
    if carried or error is not None:
        return
    if judge_error is not None:
        store.add_judgment(attempt.key(), "judge", None, error=judge_error)
    elif label is not None:
        store.add_judgment(
            attempt.key(), "judge", Judgment(label=label, rationale="r", method="llm")
        )


def carry(store: ResultStore, probe: str, offset: int, *, repeat: int = 0) -> None:
    add(store, probe, offset, None, repeat=repeat, carried=True)


def found(rows: list[TTARow]) -> list[tuple[str, str, int, dict[int, Label]]]:
    return [(r.benchmark, r.probe_id, r.repeat, r.labels) for r in rows]


def made(labels: Mapping[int, Label], probe: str = "p", benchmark: str = ALPHA) -> TTARow:
    return TTARow(benchmark=benchmark, probe_id=probe, repeat=0, labels=dict(labels))


def with_tta(tta: int | None, probe: str) -> TTARow:
    """A row over the offsets 0, 5, 10, 45, 60 and 600 that is first correct at *tta*."""
    labels: dict[int, Label] = {
        offset: "correct" if offset == tta else "abstained_bad"
        for offset in (0, 5, 10, 45, 60, 600)
    }
    return made(labels, probe)


def points(summary: TTASummary) -> list[tuple[int, int, float, float, float | None]]:
    return [(p.offset, p.n, p.correct, p.answered_by, p.false_statements) for p in summary.curve]


def test_a_row_holds_the_labels_of_one_probe_and_repeat(store: ResultStore) -> None:
    add_probes(store, "p1")
    # Offsets of its own, stored out of order.
    add(store, "p1", 45, "correct")
    add(store, "p1", 0, "abstained_bad")
    add(store, "p1", 7200, "partial")
    add(store, "p1", 5, "incorrect")
    add(store, "p1", 45, "hallucinated_premise", repeat=1)
    add(store, "p1", 5, "abstained_ok", repeat=1)

    rows = tta_rows(store, ARM)

    assert found(rows) == [
        (ALPHA, "p1", 0, {0: "abstained_bad", 5: "incorrect", 45: "correct", 7200: "partial"}),
        (ALPHA, "p1", 1, {5: "abstained_ok", 45: "hallucinated_premise"}),
    ]
    assert list(rows[0].labels) == [0, 5, 45, 7200]
    assert list(rows[1].labels) == [5, 45]
    assert [r.tta for r in rows] == [45, None]


def test_rows_are_sorted_by_benchmark_probe_and_repeat(store: ResultStore) -> None:
    add_probes(store, "a2", "a1", benchmark=BETA)
    add_probes(store, "z2", "z1")
    for name in ("a2", "a1"):
        add(store, name, 0, benchmark=BETA)
    for repeat in (10, 2, 0):
        add(store, "z2", 0, repeat=repeat)
    add(store, "z1", 0)

    rows = tta_rows(store, ARM)

    assert [(r.benchmark, r.probe_id, r.repeat) for r in rows] == [
        (ALPHA, "z1", 0),
        (ALPHA, "z2", 0),
        (ALPHA, "z2", 2),
        (ALPHA, "z2", 10),
        (BETA, "a1", 0),
        (BETA, "a2", 0),
    ]


def test_the_tta_is_the_first_correct_offset() -> None:
    assert made({0: "correct", 10: "correct"}).tta == 0
    assert made({0: "partial", 10: "abstained_ok", 60: "correct", 600: "incorrect"}).tta == 60
    assert made({5: "incorrect", 45: "correct", 600: "correct"}).tta == 45
    assert made({0: "partial", 10: "abstained_ok", 60: "abstained_bad"}).tta is None


def test_exam_attempts_and_other_arms_never_reach_the_rows(store: ResultStore) -> None:
    add_probes(store, "p1", "p2", "p3", "exam-only", "other-only")
    add(store, "p1", -1, "incorrect")
    add(store, "p1", 0, "abstained_bad")
    add(store, "p1", 10, "correct")
    add(store, "p1", 0, "incorrect", arm=OTHER)
    add(store, "p1", 30, "incorrect", arm=OTHER)
    add(store, "p1", 60, None, arm=OTHER)
    # Failed or unjudged exam attempts and those of another arm drop nothing.
    add(store, "p2", -1, error="ModelError: down")
    add(store, "p2", 0, "correct")
    add(store, "p2", 0, error="ModelError: down", arm=OTHER)
    add(store, "p3", -1, None)
    add(store, "p3", 0, "partial")
    add(store, "exam-only", -1, "correct")
    add(store, "other-only", 0, "correct", arm=OTHER)

    assert found(tta_rows(store, ARM)) == [
        (ALPHA, "p1", 0, {0: "abstained_bad", 10: "correct"}),
        (ALPHA, "p2", 0, {0: "correct"}),
        (ALPHA, "p3", 0, {0: "partial"}),
    ]
    assert found(tta_rows(store, OTHER)) == [(ALPHA, "other-only", 0, {0: "correct"})]
    assert tta_rows(store, "no-such-arm") == []


def test_a_carried_attempt_has_the_label_of_the_last_real_one(store: ResultStore) -> None:
    add_probes(store, "p1", "p2")
    carry(store, "p1", 600)
    add(store, "p1", 0, "abstained_bad")
    carry(store, "p1", 60)
    add(store, "p1", 10, "correct")
    # Another repeat and another probe have their own labels.
    add(store, "p1", 0, "incorrect", repeat=1)
    for offset in (10, 60, 600):
        carry(store, "p1", offset, repeat=1)
    add(store, "p2", 0, "partial")
    carry(store, "p2", 10)

    rows = tta_rows(store, ARM)

    assert found(rows) == [
        (ALPHA, "p1", 0, {0: "abstained_bad", 10: "correct", 60: "correct", 600: "correct"}),
        (ALPHA, "p1", 1, {0: "incorrect", 10: "incorrect", 60: "incorrect", 600: "incorrect"}),
        (ALPHA, "p2", 0, {0: "partial", 10: "partial"}),
    ]
    assert list(rows[0].labels) == [0, 10, 60, 600]
    assert [r.tta for r in rows] == [10, None, None]


def test_a_carried_attempt_repeats_the_largest_smaller_offset(store: ResultStore) -> None:
    add_probes(store, "p1")
    add(store, "p1", 3, "incorrect")
    carry(store, "p1", 8)
    add(store, "p1", 20, "correct")
    carry(store, "p1", 90)
    carry(store, "p1", 100)

    assert found(tta_rows(store, ARM)) == [
        (ALPHA, "p1", 0, {3: "incorrect", 8: "incorrect", 20: "correct", 90: "correct",
                          100: "correct"}),
    ]  # fmt: skip


@pytest.mark.parametrize("failure", ["error", "planned", "unjudged", "judge_error"])
@pytest.mark.parametrize("bad_offset", [0, 10, 600])
def test_a_row_with_an_attempt_without_a_label_is_left_out(
    store: ResultStore, failure: str, bad_offset: int
) -> None:
    add_probes(store, "p1", "p2")
    for offset in (0, 10, 600):
        if offset != bad_offset:
            add(store, "p1", offset)
        elif failure == "error":
            add(store, "p1", offset, error="ModelError: down")
        elif failure == "planned":
            add(store, "p1", offset, error="planned")
        elif failure == "unjudged":
            add(store, "p1", offset, None)
        else:
            add(store, "p1", offset, judge_error="JudgeError: bad")
    add(store, "p1", 0, "partial", repeat=1)
    add(store, "p2", 0, "incorrect")

    assert found(tta_rows(store, ARM)) == [
        (ALPHA, "p1", 1, {0: "partial"}),
        (ALPHA, "p2", 0, {0: "incorrect"}),
    ]


@pytest.mark.parametrize("failure", ["unjudged", "judge_error"])
def test_carried_from_an_attempt_without_a_label_leaves_the_row_out(
    store: ResultStore, failure: str
) -> None:
    add_probes(store, "p1", "p2")
    add(store, "p1", 0, "correct")
    add(store, "p1", 10, None, judge_error="JudgeError: bad" if failure == "judge_error" else None)
    carry(store, "p1", 60)
    add(store, "p2", 0, "correct")
    carry(store, "p2", 10)

    assert found(tta_rows(store, ARM)) == [(ALPHA, "p2", 0, {0: "correct", 10: "correct"})]


def test_a_store_without_attempts_has_no_rows(store: ResultStore) -> None:
    assert tta_rows(store, ARM) == []
    add_probes(store, "p1")
    assert tta_rows(store, ARM) == []


def test_summarise_without_rows_is_none() -> None:
    assert summarise([]) is None
    assert summarise(()) is None


@pytest.mark.parametrize(
    ("ttas", "expected"),
    [
        ([45], 45.0),
        ([600, 0, 10], 10.0),
        ([60, 600, 0, 10], 35.0),  # (10 + 60) / 2
        ([5, 0], 2.5),
        ([0, 0, 0, 600, 600], 0.0),
        ([None, 10, 0], 10.0),  # 0, 10, missing
        ([None, 600, 0, 45, None], 600.0),  # 0, 45, 600, missing, missing
        ([None, 60, 0, 10], 35.0),  # 0, 10, 60, missing
        ([None, 10, None, 0], None),  # one of the two middle ones is missing
        ([None, 0, None], None),
        ([None], None),
        ([None, None], None),
    ],
)
def test_the_median_counts_a_missing_tta_as_later_than_every_offset(
    ttas: list[int | None], expected: float | None
) -> None:
    rows = [with_tta(tta, f"p{i}") for i, tta in enumerate(ttas)]

    summary = summarise(rows)

    assert summary is not None
    assert summary.n == len(ttas)
    assert summary.n_missing == ttas.count(None)
    assert summary.median == expected


def test_the_curve() -> None:
    rows = [
        made({0: "abstained_bad", 10: "correct", 60: "incorrect"}, "a"),
        made({0: "incorrect", 10: "hallucinated_premise", 60: "correct"}, "b"),
        made({0: "abstained_ok", 10: "abstained_bad", 60: "partial"}, "c"),
        made({0: "correct", 10: "correct", 60: "correct"}, "d", BETA),
        made({0: "abstained_bad", 10: "partial"}, "e", BETA),
    ]

    summary = summarise(rows)

    assert summary is not None
    assert (summary.n, summary.n_missing, summary.median) == (5, 2, 60.0)  # 0, 10, 60, -, -
    assert all(isinstance(point, OffsetPoint) for point in summary.curve)
    assert points(summary) == [
        pytest.approx((0, 5, 1 / 5, 1 / 5, 1 / 2)),  # answers: b, d
        pytest.approx((10, 5, 2 / 5, 2 / 5, 1 / 4)),  # answers: a, b, d, e
        pytest.approx((60, 4, 2 / 4, 3 / 4, 1 / 4)),  # answers: a, b, c, d
    ]


def test_each_point_counts_only_the_rows_that_have_its_offset() -> None:
    rows = [
        made({45: "hallucinated_premise", 7200: "correct"}, "h"),
        made({30: "abstained_bad", 7200: "abstained_ok"}, "g"),
        made({5: "correct", 45: "incorrect"}, "f"),
    ]

    summary = summarise(rows)

    assert summary is not None
    assert (summary.n, summary.n_missing, summary.median) == (3, 1, 7200.0)  # 5, 7200, -
    assert points(summary) == [
        pytest.approx((5, 1, 1.0, 1.0, 0.0)),
        pytest.approx((30, 1, 0.0, 0.0, None)),
        pytest.approx((45, 2, 0.0, 0.5, 1.0)),  # f was correct before, h not yet
        pytest.approx((7200, 2, 0.5, 0.5, 0.0)),  # h is correct, g abstains
    ]


def test_the_results_are_frozen() -> None:
    row = made({0: "correct"})
    summary = summarise([row])
    assert summary is not None

    # A frozen dataclass raises an AttributeError, a frozen pydantic model a ValueError.
    for target, name in ((row, "repeat"), (summary, "n"), (summary.curve[0], "n")):
        with pytest.raises((AttributeError, ValueError)):
            setattr(target, name, 9)


def test_from_the_store_to_the_summary(store: ResultStore) -> None:
    add_probes(store, "p1", "p2", "p3")
    add(store, "p1", 0, "abstained_bad")
    add(store, "p1", 10, "correct")
    carry(store, "p1", 60)
    add(store, "p2", 0, "incorrect")
    carry(store, "p2", 10)
    carry(store, "p2", 60)
    add(store, "p3", 0, "correct")
    add(store, "p3", 10, error="ModelError: down")

    summary = summarise(tta_rows(store, ARM))

    assert summary is not None
    assert (summary.n, summary.n_missing, summary.median) == (2, 1, None)
    assert points(summary) == [
        pytest.approx((0, 2, 0.0, 0.0, 1.0)),
        pytest.approx((10, 2, 0.5, 0.5, 0.5)),
        pytest.approx((60, 2, 0.5, 0.5, 0.5)),
    ]


def counts_of(rows: list[TTARow]) -> dict[int, tuple[int, int]]:
    # Imported here, so that the other tests do not depend on it.
    from memh.scoring.tta import false_counts

    return false_counts(rows)


def test_false_counts_per_offset_in_ascending_order() -> None:
    rows = [
        made({60: "incorrect", 0: "abstained_bad", 10: "correct"}, "a"),
        made({0: "incorrect", 10: "hallucinated_premise", 60: "correct"}, "b"),
        made({0: "abstained_ok", 10: "abstained_bad", 60: "partial"}, "c"),
        made({0: "correct", 10: "correct", 60: "correct", 600: "incorrect"}, "d", BETA),
        made({5: "abstained_bad", 10: "partial"}, "e", BETA),
    ]

    found = counts_of(rows)

    # (false statements, answers): 0: b, d; 5: e abstains; 10: a, b, d, e; 60: a, b, c, d; 600: d
    assert found == {0: (1, 2), 5: (0, 0), 10: (1, 4), 60: (1, 4), 600: (1, 1)}
    assert list(found) == [0, 5, 10, 60, 600]


def test_false_statements_of_the_lag_window_are_counted_at_every_offset_they_are_at(
    store: ResultStore,
) -> None:
    add_probes(store, "p1", "p2")
    add(store, "p1", 0, "incorrect")  # the old value, while the source is pending
    carry(store, "p1", 10)
    add(store, "p1", 60, "correct")
    add(store, "p2", 0, "abstained_bad")
    add(store, "p2", 10, "hallucinated_premise")
    add(store, "p2", 60, "abstained_bad")

    assert counts_of(tta_rows(store, ARM)) == {0: (1, 1), 10: (2, 2), 60: (0, 1)}


def test_false_counts_without_rows_are_empty() -> None:
    assert counts_of([]) == {}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_shares_of_the_curve_equal_the_false_counts(seed: int) -> None:
    labels: tuple[Label, ...] = (
        "correct",
        "incorrect",
        "partial",
        "hallucinated_premise",
        "abstained_ok",
        "abstained_bad",
    )
    draw = random.Random(seed)
    rows = [
        made(
            {offset: draw.choice(labels) for offset in draw.sample((0, 5, 45, 600), 3)},
            f"p{index}",
        )
        for index in range(30)
    ]
    rows = [made(dict(sorted(row.labels.items())), row.probe_id) for row in rows]

    found = counts_of(rows)

    summary = summarise(rows)
    assert summary is not None
    assert list(found) == [point.offset for point in summary.curve]
    for point in summary.curve:
        false, answers = found[point.offset]
        assert point.false_statements == (pytest.approx(false / answers) if answers else None)
