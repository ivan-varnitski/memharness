"""Tests for memh.scoring.retrieval: recall@k, NDCG@k and the native retrieval table."""

from collections.abc import Iterator
from math import log2
from pathlib import Path

import pytest

from memh.schema import Answer, Probe
from memh.scoring import retrieval
from memh.scoring.retrieval import recall_at
from memh.scoring.table import Cell, ProbeRow
from memh.store import Attempt, ResultStore

FIVE = ["a", "b", "c", "d", "e"]

CASES: list[tuple[list[str], list[str], int, float]] = [
    (FIVE, ["b", "e"], 1, 0.0),
    (FIVE, ["b", "e"], 2, 0.5),
    (FIVE, ["b", "e"], 4, 0.5),
    (FIVE, ["b", "e"], 5, 1.0),
    (FIVE, ["a"], 1, 1.0),
    (FIVE, ["x", "c", "y"], 5, 1 / 3),
    (FIVE, ["d", "a", "b"], 2, 2 / 3),
    (FIVE, ["x"], 5, 0.0),
    (["a", "b"], ["b", "z"], 10, 0.5),
    ([], ["a"], 5, 0.0),
    # k counts distinct items: the first two of these are a and b.
    (["a", "a", "a", "b", "c"], ["b", "c"], 2, 0.5),
    (["a", "a", "a", "b", "c"], ["b", "c"], 3, 1.0),
    # in order of first appearance: c, a, b
    (["c", "a", "c", "b"], ["b"], 2, 0.0),
    (["c", "a", "c", "b"], ["b"], 3, 1.0),
    (["c", "a", "c", "b"], ["c"], 1, 1.0),
    # a repeated hit counts once
    (["a", "a"], ["a", "b"], 2, 0.5),
    # repeated evidence counts once: {a, b}
    (["a"], ["a", "a", "b"], 5, 0.5),
    (["b"], ["a", "a", "b"], 5, 0.5),
]


@pytest.mark.parametrize(("retrieved", "evidence", "k", "expected"), CASES)
def test_recall_at(retrieved: list[str], evidence: list[str], k: int, expected: float) -> None:
    assert recall_at(retrieved, evidence, k) == pytest.approx(expected)


def test_arguments_may_be_any_sequence() -> None:
    assert recall_at(("a", "b"), ("b",), 2) == 1.0


@pytest.mark.parametrize("retrieved", [["a"], []])
def test_empty_evidence_is_an_error(retrieved: list[str]) -> None:
    with pytest.raises(ValueError):
        recall_at(retrieved, [], 2)


@pytest.mark.parametrize("k", [0, -1, -5])
def test_k_below_one_is_an_error(k: int) -> None:
    with pytest.raises(ValueError):
        recall_at(["a", "b"], ["a"], k)


# recall_any@k, recall_all@k and NDCG@k, as the authors of LongMemEval compute them

# retrieved, evidence, k, any, all
ANY_ALL_CASES: list[tuple[list[str], list[str], int, float, float]] = [
    (FIVE, ["b", "e"], 1, 0.0, 0.0),
    # One of two: not a share.
    (FIVE, ["b", "e"], 2, 1.0, 0.0),
    (FIVE, ["b", "e"], 4, 1.0, 0.0),
    (FIVE, ["b", "e"], 5, 1.0, 1.0),
    (FIVE, ["c", "x", "y"], 5, 1.0, 0.0),
    (FIVE, ["x"], 5, 0.0, 0.0),
    (["a"], ["a"], 10, 1.0, 1.0),
    ([], ["a"], 5, 0.0, 0.0),
    # More evidence than k: never all of it.
    (FIVE, ["a", "b", "c"], 2, 1.0, 0.0),
    # k counts distinct items: the first two of these are a and b.
    (["a", "a", "a", "b", "c"], ["b"], 2, 1.0, 1.0),
    (["a", "a", "a", "b", "c"], ["c"], 2, 0.0, 0.0),
    (["a", "a", "a", "b", "c"], ["b", "c"], 3, 1.0, 1.0),
    # in order of first appearance: c, a, b
    (["c", "a", "c", "b"], ["b"], 2, 0.0, 0.0),
    (["c", "a", "c", "b"], ["c"], 1, 1.0, 1.0),
    # Repeated evidence counts once; a repeated hit does not stand for another item.
    (["a"], ["a", "a"], 5, 1.0, 1.0),
    (["a", "a"], ["a", "b"], 5, 1.0, 0.0),
]


@pytest.mark.parametrize(("retrieved", "evidence", "k", "any_", "all_"), ANY_ALL_CASES)
def test_recall_any_and_all(
    retrieved: list[str], evidence: list[str], k: int, any_: float, all_: float
) -> None:
    assert retrieval.recall_any_at(retrieved, evidence, k) == any_
    assert retrieval.recall_all_at(retrieved, evidence, k) == all_


# DCG = rel_1 + sum over i >= 2 of rel_i / log2(i), so ranks 1, 2, 3, 4, 5 weigh
# 1, 1, 1/log2(3), 1/2, 1/log2(5). The ideal has all distinct evidence first, cut at k.
R3 = 1 / log2(3)
NDCG_CASES: list[tuple[list[str], list[str], int, float]] = [
    (["e", "x"], ["e"], 5, 1.0),
    # Rank 2 is not discounted: 1 / 1. The usual formula gives 0.63.
    (["x", "e"], ["e"], 5, 1.0),
    (["x", "y", "e"], ["e"], 5, R3),
    (["a", "b", "c", "e"], ["e"], 5, 0.5),
    (["a", "b", "c", "d", "e"], ["e"], 5, 1 / log2(5)),
    (["a", "b", "c", "d", "e"], ["e"], 4, 0.0),
    (["x", "y"], ["e"], 5, 0.0),
    ([], ["e"], 5, 0.0),
    (["x", "e"], ["e"], 1, 0.0),
    # ideal 1 + 1 = 2
    (["e", "f"], ["e", "f"], 5, 1.0),
    (["f", "e"], ["e", "f"], 5, 1.0),
    (["e", "x", "f"], ["e", "f"], 5, (1 + R3) / 2),
    (["x", "e", "f"], ["e", "f"], 5, (1 + R3) / 2),
    (["x", "y", "e", "f"], ["e", "f"], 5, (R3 + 0.5) / 2),
    (["x", "e"], ["e", "f"], 5, 0.5),
    # ideal of four: 1 + 1 + R3 + 1/2; found at ranks 2 and 4: 1 + 1/2
    (["x", "a", "y", "b"], ["a", "b", "c", "d"], 5, 1.5 / (2.5 + R3)),
    # ideal of three: 2 + R3; found at rank 3 only
    (["x", "y", "a"], ["a", "b", "c"], 3, R3 / (2 + R3)),
    # More evidence than k: the ideal is cut at k, here 1 + 1.
    (["a", "b"], ["a", "b", "c"], 2, 1.0),
    (["a", "x", "b"], ["a", "b", "c"], 2, 0.5),
    (["c"], ["a", "b", "c"], 1, 1.0),
    # Distinct items: e is second of [x, e].
    (["x", "x", "x", "e"], ["e"], 2, 1.0),
    (["x", "y", "y", "e"], ["e"], 5, R3),
    # A repeated hit counts once, and so does repeated evidence.
    (["e", "e", "y"], ["e", "f"], 5, 0.5),
    (["e"], ["e", "e"], 5, 1.0),
]


@pytest.mark.parametrize(("retrieved", "evidence", "k", "expected"), NDCG_CASES)
def test_ndcg_at(retrieved: list[str], evidence: list[str], k: int, expected: float) -> None:
    assert retrieval.ndcg_at(retrieved, evidence, k) == pytest.approx(expected)


NEW_FUNCTIONS = ["recall_any_at", "recall_all_at", "ndcg_at"]


@pytest.mark.parametrize("name", NEW_FUNCTIONS)
def test_new_functions_take_any_sequence(name: str) -> None:
    assert getattr(retrieval, name)(("a", "b"), ("b",), 2) == 1.0


@pytest.mark.parametrize("name", NEW_FUNCTIONS)
@pytest.mark.parametrize("retrieved", [["a"], []])
def test_new_functions_reject_empty_evidence(name: str, retrieved: list[str]) -> None:
    function = getattr(retrieval, name)
    with pytest.raises(ValueError):
        function(retrieved, [], 2)


@pytest.mark.parametrize("name", NEW_FUNCTIONS)
@pytest.mark.parametrize("k", [0, -1, -5])
def test_new_functions_reject_k_below_one(name: str, k: int) -> None:
    function = getattr(retrieval, name)
    with pytest.raises(ValueError):
        function(["a", "b"], ["a"], k)


# native_retrieval

BENCH, OTHER_BENCH = "longmemeval", "locomo"
ARM, OTHER_ARM = "some-mem", "other-mem"


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "run") as made:
        yield made


def add_probe(
    store: ResultStore,
    probe_id: str,
    evidence: list[str],
    *,
    benchmark: str = BENCH,
    protocol: str = "native",
    category: str = "multi-session",
    tags: tuple[str, ...] = (),
) -> None:
    """Store an instance with one probe, both under the ID `probe_id`."""
    probe = Probe.model_validate(
        {
            "probe_id": probe_id,
            "instance_id": probe_id,
            "question": "q?",
            "gold_answers": ["g"],
            "answer_kind": "free",
            "category": category,
            "trust_tags": list(tags),
            "evidence_source_ids": evidence,
        }
    )
    store.add_instance(benchmark, probe_id, [probe], {}, protocol=protocol)


def add_attempt(
    store: ResultStore,
    probe_id: str,
    retrieved: list[str] | None,
    *,
    benchmark: str = BENCH,
    arm: str = ARM,
    repeat: int = 0,
    tta_offset: int = -1,
    error: str | None = None,
) -> None:
    answer = None
    if error is None:
        answer = Answer(status="answered", answer="a", confidence=0.5)
    store.add_attempt(
        Attempt(
            probe_id=probe_id,
            instance_id=probe_id,
            benchmark=benchmark,
            arm=arm,
            repeat=repeat,
            tta_offset=tta_offset,
            seed=1,
            answer=answer,
            retrieved_source_ids=retrieved,
            error=error,
        )
    )


def numbers(row: ProbeRow) -> dict[str, float]:
    """The values of the cells, each of which has the denominator 1."""
    assert {cell.den for cell in row.cells.values()} == {1.0}
    return {name: cell.num for name, cell in row.cells.items()}


def expected_cells(by_k: dict[int, tuple[float, float, float]]) -> dict[str, object]:
    """The cells from (recall_any, recall_all, ndcg) for each k."""
    cells: dict[str, object] = {}
    for k, values in by_k.items():
        for name, number in zip(("recall_any", "recall_all", "ndcg"), values, strict=True):
            cells[f"{name}@{k}"] = pytest.approx(number)
    return cells


def test_a_row_has_the_metrics_of_each_k_and_describes_its_probe(store: ResultStore) -> None:
    add_probe(store, "p1", ["s1", "s2"], category="temporal-reasoning")
    # s1 is at rank 2 and s2 at rank 6.
    add_attempt(store, "p1", ["x", "s1", "a", "b", "c", "s2"])

    rows = retrieval.native_retrieval(store, ARM, BENCH)

    assert len(rows) == 1
    (row,) = rows
    assert (row.benchmark, row.probe_id, row.instance_id) == (BENCH, "p1", "p1")
    assert (row.category, row.trust_tags) == ("temporal-reasoning", ())
    assert all(isinstance(cell, Cell) for cell in row.cells.values())
    # @5: DCG 1, ideal 2. @10: DCG 1 + 1/log2(6), ideal 2.
    at_10 = (1 + 1 / log2(6)) / 2
    assert numbers(row) == expected_cells({5: (1.0, 0.0, 0.5), 10: (1.0, 1.0, at_10)})


@pytest.mark.parametrize("ks", [(1, 3), [3, 1]])
def test_the_ks_may_be_chosen(store: ResultStore, ks: list[int]) -> None:
    add_probe(store, "p1", ["s1", "s2"])
    add_attempt(store, "p1", ["x", "y", "s1", "s2"])

    rows = retrieval.native_retrieval(store, ARM, BENCH, ks=ks)

    assert len(rows) == 1
    # @1: nothing. @3: s1 at rank 3, DCG R3, ideal 2.
    assert numbers(rows[0]) == expected_cells({1: (0.0, 0.0, 0.0), 3: (1.0, 0.0, R3 / 2)})


def test_cells_are_means_over_the_repeats(store: ResultStore) -> None:
    add_probe(store, "p1", ["s1", "s2"])
    add_attempt(store, "p1", ["x", "s1", "a", "b", "c", "s2"], repeat=0)
    add_attempt(store, "p1", [], repeat=1)
    add_attempt(store, "p1", ["s2", "s1"], repeat=2)

    rows = retrieval.native_retrieval(store, ARM, BENCH)

    assert len(rows) == 1
    # @5 of the three: any 1, 0, 1; all 0, 0, 1; ndcg 1/2, 0, 1.
    # @10: any 1, 0, 1; all 1, 0, 1; ndcg (1 + 1/log2(6)) / 2, 0, 1.
    ndcg_10 = ((1 + 1 / log2(6)) / 2 + 1) / 3
    assert numbers(rows[0]) == expected_cells({5: (2 / 3, 1 / 3, 0.5), 10: (2 / 3, 2 / 3, ndcg_10)})


def test_an_empty_list_scores_zero(store: ResultStore) -> None:
    add_probe(store, "p1", ["s1"])
    add_attempt(store, "p1", [])

    rows = retrieval.native_retrieval(store, ARM, BENCH)

    assert [row.probe_id for row in rows] == ["p1"]
    assert numbers(rows[0]) == expected_cells({5: (0.0, 0.0, 0.0), 10: (0.0, 0.0, 0.0)})


# A null also stands for an agent that did not search. Whether an arm reports sources is
# decided over the whole store; if it does, a null of a counted attempt is an empty list.


def test_a_null_of_an_arm_that_reports_sources_scores_zero(store: ResultStore) -> None:
    add_probe(store, "never", ["s1"])
    add_attempt(store, "never", None, repeat=0)
    add_attempt(store, "never", None, repeat=1)
    add_probe(store, "sometimes", ["s1"])
    add_attempt(store, "sometimes", None, repeat=0)
    add_attempt(store, "sometimes", ["s1"], repeat=1)
    add_attempt(store, "sometimes", None, repeat=2)

    rows = retrieval.native_retrieval(store, ARM, BENCH)

    assert [row.probe_id for row in rows] == ["never", "sometimes"]
    assert numbers(rows[0]) == expected_cells({5: (0.0, 0.0, 0.0), 10: (0.0, 0.0, 0.0)})
    # One of three attempts found the evidence, at rank 1: (0 + 1 + 0) / 3 for every metric.
    third = (1 / 3, 1 / 3, 1 / 3)
    assert numbers(rows[1]) == expected_cells({5: third, 10: third})


def test_an_empty_list_is_enough_to_report_sources(store: ResultStore) -> None:
    add_probe(store, "p1", ["s1"])
    add_attempt(store, "p1", [])
    add_probe(store, "p2", ["s1"])
    add_attempt(store, "p2", None)

    rows = retrieval.native_retrieval(store, ARM, BENCH)

    assert [row.probe_id for row in rows] == ["p1", "p2"]
    for row in rows:
        assert numbers(row) == expected_cells({5: (0.0, 0.0, 0.0), 10: (0.0, 0.0, 0.0)})


@pytest.mark.parametrize("reported", [[], ["s1"]])
@pytest.mark.parametrize("where", ["other benchmark", "trust instance", "tta", "error"])
def test_a_report_in_an_attempt_that_is_not_counted_is_enough(
    store: ResultStore, where: str, reported: list[str]
) -> None:
    add_probe(store, "p1", ["s1"])
    add_attempt(store, "p1", None)
    if where == "other benchmark":
        add_probe(store, "elsewhere", ["s1"], benchmark=OTHER_BENCH)
        add_attempt(store, "elsewhere", reported, benchmark=OTHER_BENCH)
    elif where == "trust instance":
        add_probe(store, "elsewhere", ["s1"], protocol="trust")
        add_attempt(store, "elsewhere", reported)
    elif where == "tta":
        add_attempt(store, "p1", reported, tta_offset=30)
    else:
        add_attempt(store, "p1", reported, repeat=1, error="ModelError: down")

    rows = retrieval.native_retrieval(store, ARM, BENCH)

    # The report only says that the arm reports; the counted attempt alone is scored.
    assert [row.probe_id for row in rows] == ["p1"]
    assert numbers(rows[0]) == expected_cells({5: (0.0, 0.0, 0.0), 10: (0.0, 0.0, 0.0)})


def test_an_arm_that_never_reports_sources_has_no_rows(store: ResultStore) -> None:
    add_probe(store, "p1", ["s1"])
    add_attempt(store, "p1", None, repeat=0)
    add_attempt(store, "p1", None, repeat=1, error="ModelError: down")
    add_attempt(store, "p1", None, tta_offset=30)
    add_attempt(store, "p1", ["s1"], arm=OTHER_ARM)
    add_probe(store, "elsewhere", ["s1"], benchmark=OTHER_BENCH)
    add_attempt(store, "elsewhere", None, benchmark=OTHER_BENCH)
    add_attempt(store, "elsewhere", [], benchmark=OTHER_BENCH, arm=OTHER_ARM)

    rows = retrieval.native_retrieval(store, ARM, BENCH)
    others = retrieval.native_retrieval(store, OTHER_ARM, BENCH)

    assert rows == []
    assert [row.probe_id for row in others] == ["p1"]


def test_a_null_of_an_attempt_that_is_not_counted_stays_out_of_the_mean(
    store: ResultStore,
) -> None:
    add_probe(store, "p1", ["s1"])
    add_attempt(store, "p1", ["s1"], repeat=0)
    add_attempt(store, "p1", None, repeat=1, error="ModelError: down")
    add_attempt(store, "p1", None, tta_offset=0)
    add_attempt(store, "p1", None, tta_offset=30)

    rows = retrieval.native_retrieval(store, ARM, BENCH)

    assert [row.probe_id for row in rows] == ["p1"]
    assert numbers(rows[0]) == expected_cells({5: (1.0, 1.0, 1.0), 10: (1.0, 1.0, 1.0)})


def test_errors_tta_attempts_and_other_arms_do_not_count(store: ResultStore) -> None:
    add_probe(store, "p1", ["s1"])
    add_attempt(store, "p1", [], repeat=0)
    add_attempt(store, "p1", ["s1"], repeat=1, error="ModelError: down")
    add_attempt(store, "p1", ["s1"], tta_offset=0)
    add_attempt(store, "p1", ["s1"], tta_offset=30)
    add_attempt(store, "p1", ["s1"], arm=OTHER_ARM)
    add_probe(store, "only-excluded", ["s1"])
    add_attempt(store, "only-excluded", ["s1"], error="ModelError: down")
    add_attempt(store, "only-excluded", ["s1"], tta_offset=30)
    add_attempt(store, "only-excluded", ["s1"], arm=OTHER_ARM)

    rows = retrieval.native_retrieval(store, ARM, BENCH)
    others = retrieval.native_retrieval(store, OTHER_ARM, BENCH)

    assert [row.probe_id for row in rows] == ["p1"]
    assert numbers(rows[0]) == expected_cells({5: (0.0, 0.0, 0.0), 10: (0.0, 0.0, 0.0)})
    assert [row.probe_id for row in others] == ["only-excluded", "p1"]


def test_only_native_probes_of_the_benchmark_with_evidence_have_rows(store: ResultStore) -> None:
    add_probe(store, "c-native", ["s1"])
    add_probe(store, "a-native", ["s1"], category="knowledge-update")
    add_probe(store, "b-trust", ["s1"], protocol="trust", tags=("update",))
    add_probe(store, "d-no-evidence", [])
    add_probe(store, "e-locomo", ["s1"], benchmark=OTHER_BENCH)
    add_attempt(store, "c-native", ["s1"])
    add_attempt(store, "a-native", ["x"])
    add_attempt(store, "b-trust", ["s1"])
    add_attempt(store, "d-no-evidence", ["s1"])
    add_attempt(store, "e-locomo", ["s1"], benchmark=OTHER_BENCH)

    rows = retrieval.native_retrieval(store, ARM, BENCH)
    others = retrieval.native_retrieval(store, ARM, OTHER_BENCH)

    assert [(row.probe_id, row.category) for row in rows] == [
        ("a-native", "knowledge-update"),
        ("c-native", "multi-session"),
    ]
    assert [row.cells["recall_any@5"] for row in rows] == [Cell(0.0, 1.0), Cell(1.0, 1.0)]
    assert [row.probe_id for row in others] == ["e-locomo"]
    # The scores are computed from the attempts and are not stored.
    assert store.query("SELECT * FROM native_scores") == []


def test_an_empty_store_has_no_retrieval_rows(store: ResultStore) -> None:
    assert retrieval.native_retrieval(store, ARM, BENCH) == []


# native_retrieval as HippoRAG uses it: the trust instances, recall@2 and @5


def recall_on_trust(store: ResultStore, arm: str = ARM) -> list[ProbeRow]:
    return retrieval.native_retrieval(
        store, arm, "hipporag", ks=(2, 5), protocol="trust", metrics={"recall": recall_at}
    )


def add_multi_hop(
    store: ResultStore, probe_id: str, evidence: list[str], protocol: str = "trust"
) -> None:
    add_probe(store, probe_id, evidence, benchmark="hipporag", protocol=protocol)


@pytest.mark.parametrize(
    ("retrieved", "evidence", "at_2", "at_5"),
    [
        (["x", "y", "s1"], ["s1"], 0.0, 1.0),
        (["s1", "x", "y", "s2"], ["s1", "s2"], 0.5, 1.0),
        # Repeated IDs take one rank: the distinct items are x and s1.
        (["x", "x", "x", "s1"], ["s1"], 1.0, 1.0),
        (["s1", "s1", "s1", "s2"], ["s1", "s2"], 1.0, 1.0),
        # s1 is the sixth distinct item.
        (["a", "a", "b", "b", "c", "d", "e", "s1"], ["s1"], 0.0, 0.0),
        # Two of four pieces.
        (["s2", "s1", "x"], ["s1", "s2", "s3", "s4"], 0.5, 0.5),
    ],
)
def test_recall_at_2_and_5_of_a_trust_instance(
    store: ResultStore, retrieved: list[str], evidence: list[str], at_2: float, at_5: float
) -> None:
    add_multi_hop(store, "h1", evidence)
    add_attempt(store, "h1", retrieved, benchmark="hipporag")

    (row,) = recall_on_trust(store)

    assert (row.benchmark, row.probe_id) == ("hipporag", "h1")
    assert numbers(row) == {"recall@2": pytest.approx(at_2), "recall@5": pytest.approx(at_5)}


def test_trust_recall_is_a_mean_over_the_counted_repeats(store: ResultStore) -> None:
    add_multi_hop(store, "h1", ["s1", "s2"])
    add_attempt(store, "h1", ["s1", "s2"], benchmark="hipporag")
    add_attempt(store, "h1", ["x", "y", "s1"], benchmark="hipporag", repeat=1)
    add_attempt(store, "h1", None, benchmark="hipporag", repeat=2)
    add_attempt(store, "h1", ["s1", "s2"], benchmark="hipporag", repeat=3, error="ModelError: x")
    add_attempt(store, "h1", ["s1", "s2"], benchmark="hipporag", tta_offset=30)
    add_attempt(store, "h1", ["s1", "s2"], benchmark="hipporag", arm=OTHER_ARM)
    # A native instance of the same benchmark, a probe without evidence, another benchmark.
    add_multi_hop(store, "native", ["s1"], protocol="native")
    add_attempt(store, "native", ["s1"], benchmark="hipporag")
    add_multi_hop(store, "no-evidence", [])
    add_attempt(store, "no-evidence", ["s1"], benchmark="hipporag")
    add_probe(store, "elsewhere", ["s1"], protocol="trust")
    add_attempt(store, "elsewhere", ["s1"])

    (row,) = recall_on_trust(store)

    # @2: 1, 0, 0. @5: 1, 1/2, 0.
    assert row.probe_id == "h1"
    assert numbers(row) == {"recall@2": pytest.approx(1 / 3), "recall@5": pytest.approx(0.5)}


def test_trust_recall_only_for_an_arm_that_reports_sources(store: ResultStore) -> None:
    add_multi_hop(store, "h1", ["s1"])
    add_attempt(store, "h1", None, benchmark="hipporag")
    add_attempt(store, "h1", ["s1"], benchmark="hipporag", arm=OTHER_ARM)

    assert recall_on_trust(store) == []

    # A report anywhere in the store makes the null count as nothing found.
    add_probe(store, "elsewhere", ["s1"])
    add_attempt(store, "elsewhere", [])

    (row,) = recall_on_trust(store)
    assert numbers(row) == {"recall@2": 0.0, "recall@5": 0.0}


def test_the_metrics_may_be_chosen_without_the_protocol(store: ResultStore) -> None:
    add_probe(store, "p1", ["s1", "s2"])
    add_attempt(store, "p1", ["s1", "x", "s2"])
    add_probe(store, "trust", ["s1"], protocol="trust")
    add_attempt(store, "trust", ["s1"])

    rows = retrieval.native_retrieval(
        store,
        ARM,
        BENCH,
        ks=(1, 3),
        metrics={"share": recall_at, "every": retrieval.recall_all_at},
    )

    assert [row.probe_id for row in rows] == ["p1"]  # the default protocol is native
    assert numbers(rows[0]) == {"share@1": 0.5, "every@1": 0.0, "share@3": 1.0, "every@3": 1.0}
