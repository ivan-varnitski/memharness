"""Tests for memh.scoring.native: the published metrics of the benchmarks, probe by probe."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import pytest

from memh.schema import Answer, Judgment, NativeScore, Probe
from memh.scoring.commitments import COMMITMENT_METRICS
from memh.scoring.native import NATIVE_TABLES, NativeTable, native_scores
from memh.scoring.retrieval import native_retrieval
from memh.scoring.table import Cell, probe_table
from memh.scoring.triggerbench import TRIGGERBENCH_METRICS
from memh.store import Attempt, ResultStore, ToolCallRow, UnitKey, UnitRecord

ZULU, RAW = "zulu-mem", "folder-raw"
LME, LOCOMO, PM = "longmemeval", "locomo", "pmbench"
HIPPO = "hipporag"

LABELS = {
    (LME, "scores"): (
        "Native protocol: published judge prompts. Comparable with published numbers only if the "
        "judge is the published one, GPT-4o."
    ),
    (LME, "retrieval"): (
        "Native protocol, computed from what the agent retrieved in all its searches, where the "
        "published numbers rank the results of one search."
    ),
    (LOCOMO, "scores"): (
        "Native protocol as evaluated by Mem0: published judge prompt, without the adversarial "
        "category. Comparable with published numbers only if the agent and the judge are the "
        "published ones, GPT-4o mini."
    ),
    (HIPPO, "scores"): (
        "Trust protocol: computed by rule from the text of the judged answers. The agent is not "
        "told to answer in as few words as the gold answers, which lowers both numbers. Not "
        "comparable with published numbers."
    ),
    (HIPPO, "retrieval"): (
        "Trust protocol, computed from what the agent retrieved in all its searches, where the "
        "published numbers rank the results of one search. Only for systems that report their "
        "sources."
    ),
    (PM, "set_f1"): (
        "Reimplementation of the released environment and scorer. Our agent keeps its context for "
        "a simulated day only, unless the run is configured otherwise."
    ),
    ("memtrack", "scores"): (
        "Reimplementation (memtrack-reimpl): the servers of the benchmark were not released. "
        "Published judge prompts, but our agent also gets notifications. Not comparable with "
        "published numbers."
    ),
    ("triggerbench", "scores"): (
        "Trust protocol: the judge of this harness decides, not the published one. Not comparable "
        "with published numbers."
    ),
    ("custom", "commitments"): "A metric of this harness. There are no published numbers.",
}

RETRIEVAL = {
    "recall_any@5": "Recall any @5",
    "recall_all@5": "Recall all @5",
    "ndcg@5": "NDCG @5",
    "recall_any@10": "Recall any @10",
    "recall_all@10": "Recall all @10",
    "ndcg@10": "NDCG @10",
}

# (benchmark, name) -> (title, metrics)
TABLES = {
    (LME, "scores"): ("Native scores", {"accuracy": "Accuracy"}),
    (LME, "retrieval"): ("Evidence found", RETRIEVAL),
    (LOCOMO, "scores"): ("Native scores", {"j": "J score", "f1": "Token F1"}),
    (HIPPO, "scores"): ("Answer overlap", {"em": "Exact match", "f1": "Token F1"}),
    (HIPPO, "retrieval"): ("Evidence found", {"recall@2": "Recall @2", "recall@5": "Recall @5"}),
    (PM, "set_f1"): (
        "Accumulated over the week",
        {"f1": "Set F1", "memory_f1": "Set F1 of tasks that need memory"},
    ),
    ("memtrack", "scores"): (
        "Native scores (memtrack-reimpl)",
        {"correctness": "Correctness", "efficiency": "Efficiency", "redundancy": "Redundancy"},
    ),
    ("triggerbench", "scores"): (
        "Published metrics",
        {
            "proactive_recall": "Proactive recall",
            "proactive_recall_overloaded": "Proactive recall, overloaded",
            "false_alarm_rate": "False alarms",
        },
    ),
    ("custom", "commitments"): (
        "Commitments",
        {
            "commitment_precision": "Commitment precision",
            "commitment_recall": "Commitment recall",
            "stale_commitment_rate": "Stale commitments",
        },
    ),
}


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path) as made:
        yield made


def attempt(
    store: ResultStore,
    benchmark: str,
    name: str,
    arm: str = ZULU,
    *,
    repeat: int = 0,
    offset: int = -1,
    error: str | None = None,
    protocol: str = "native",
    category: str = "single",
    tags: Sequence[str] = (),
    evidence: Sequence[str] = (),
    retrieved: list[str] | None = None,
    answer: str = "an answer",
    label: str | None = None,
    gold: Sequence[str] = ("g",),
    closed: Sequence[str] = (),
    other: Sequence[str] = (),
    status: str = "answered",
    alternatives: Sequence[str] = (),
) -> UnitKey:
    """Record one attempt on the probe `<benchmark>-<name>`, in an instance of its own."""
    probe_id, instance = f"{benchmark}-{name}", f"{benchmark}-{name}-i"
    probe = Probe(
        probe_id=probe_id,
        instance_id=instance,
        question="q?",
        gold_answers=list(gold),
        answer_kind="short",
        category=category,
        trust_tags=list(tags),
        evidence_source_ids=list(evidence),
        closed_items=list(closed),
        other_items=list(other),
    )
    store.add_instance(benchmark, instance, [probe], {}, protocol)  # type: ignore[arg-type]
    made = Attempt(
        probe_id=probe_id,
        instance_id=instance,
        benchmark=benchmark,
        arm=arm,
        repeat=repeat,
        tta_offset=offset,
        seed=1,
        answer=None
        if error
        else Answer(
            status=status,  # type: ignore[arg-type]
            answer=answer,
            alternatives=list(alternatives),
            confidence=0.5,
        ),
        retrieved_source_ids=retrieved,
        error=error,
    )
    store.add_attempt(made)
    if label is not None:
        judgment = Judgment(label=label, rationale="why", method="llm")  # type: ignore[arg-type]
        store.add_judgment(made.key(), "judge-model", judgment)
    return made.key()


def score(store: ResultStore, key: UnitKey, values: Mapping[str, float]) -> None:
    store.set_native_scores(key, "judge-model", NativeScore(values=dict(values), prompt_hash="h"))


def cells(rows: list, metric: str) -> dict[str, Cell]:
    return {row.probe_id: row.cells[metric] for row in rows}


def test_one_row_per_probe_with_the_mean_over_the_scored_repeats(store: ResultStore) -> None:
    # c first: the rows are sorted by probe ID, not by time.
    score(store, attempt(store, LME, "c", category="multi", tags=["update"]), {"accuracy": 1})
    for repeat, value in enumerate([1.0, 0.0, 1.0]):
        score(store, attempt(store, LME, "a", repeat=repeat), {"accuracy": value})
    # Neither a failed judge nor a missing score counts: a stays at 2/3.
    failed_judge = attempt(store, LME, "a", repeat=3)
    store.set_native_scores(failed_judge, "judge-model", None, error="JudgeError: no reply")
    attempt(store, LME, "a", repeat=4)
    score(store, attempt(store, LME, "b"), {"accuracy": 0.0})
    # A failed attempt and a TTA attempt do not count, whatever is stored for them.
    score(store, attempt(store, LME, "b", repeat=1, error="ModelError: x"), {"accuracy": 1.0})
    score(store, attempt(store, LME, "b", offset=10), {"accuracy": 1.0})
    # No score at all: no row.
    attempt(store, LME, "d")
    only_error = attempt(store, LME, "e")
    store.set_native_scores(only_error, "judge-model", None, error="JudgeError: no reply")
    # Another protocol, arm or benchmark.
    score(store, attempt(store, LME, "t", protocol="trust"), {"accuracy": 1.0})
    score(store, attempt(store, LME, "r", RAW), {"accuracy": 1.0})
    score(store, attempt(store, LOCOMO, "l"), {"accuracy": 1.0})

    rows = native_scores(store, ZULU, LME)

    assert [row.probe_id for row in rows] == [f"{LME}-a", f"{LME}-b", f"{LME}-c"]
    assert [row.cells for row in rows] == [
        {"accuracy": Cell(pytest.approx(2 / 3), 1.0)},
        {"accuracy": Cell(0.0, 1.0)},
        {"accuracy": Cell(1.0, 1.0)},
    ]
    last = rows[2]
    assert (last.benchmark, last.instance_id) == (LME, f"{LME}-c-i")
    assert (last.category, last.trust_tags) == ("multi", ("update",))
    assert [row.probe_id for row in native_scores(store, RAW, LME)] == [f"{LME}-r"]
    assert native_scores(store, ZULU, "beam") == []


def test_a_metric_that_a_probe_lacks_has_an_empty_cell(store: ResultStore) -> None:
    score(store, attempt(store, LOCOMO, "x"), {"j": 1.0, "f1": 0.25})
    score(store, attempt(store, LOCOMO, "x", repeat=1), {"j": 0.0, "f1": 0.75})
    score(store, attempt(store, LOCOMO, "y"), {"f1": 0.2})

    rows = native_scores(store, ZULU, LOCOMO)

    assert cells(rows, "j") == {f"{LOCOMO}-x": Cell(0.5, 1.0), f"{LOCOMO}-y": Cell(0.0, 0.0)}
    assert cells(rows, "f1") == {
        f"{LOCOMO}-x": Cell(0.5, 1.0),
        f"{LOCOMO}-y": Cell(pytest.approx(0.2), 1.0),
    }
    assert [set(row.cells) for row in rows] == [{"j", "f1"}] * 2


def test_the_tables_their_order_titles_headers_and_labels() -> None:
    found = [(table.benchmark, table.name) for table in NATIVE_TABLES]

    assert isinstance(NATIVE_TABLES, tuple)
    assert found == list(TABLES)
    for table in NATIVE_TABLES:
        key = (table.benchmark, table.name)
        assert (table.title, list(table.metrics.items())) == (
            TABLES[key][0],
            list(TABLES[key][1].items()),
        )
        assert table.label == LABELS[key]
    assert [field.name for field in dataclasses.fields(NativeTable)] == [
        "benchmark",
        "name",
        "title",
        "label",
        "metrics",
        "rows",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        NATIVE_TABLES[0].title = "other"  # type: ignore[misc]


def rows_of(store: ResultStore, benchmark: str, name: str, arm: str = ZULU) -> list:
    found = [t for t in NATIVE_TABLES if (t.benchmark, t.name) == (benchmark, name)]
    assert len(found) == 1, f"{len(found)} tables {benchmark}/{name}"
    return found[0].rows(store, arm)


def test_the_score_and_retrieval_tables_take_their_rows(store: ResultStore) -> None:
    score(store, attempt(store, LME, "a", evidence=["s1"], retrieved=["s1"]), {"accuracy": 1})
    score(store, attempt(store, LME, "b", evidence=["s1"], retrieved=[]), {"accuracy": 0})
    score(store, attempt(store, LOCOMO, "c"), {"j": 1.0, "f1": 0.5})

    assert rows_of(store, LME, "scores") == native_scores(store, ZULU, LME)
    assert len(rows_of(store, LME, "scores")) == 2
    assert rows_of(store, LOCOMO, "scores") == native_scores(store, ZULU, LOCOMO)
    assert len(rows_of(store, LOCOMO, "scores")) == 1
    retrieval = rows_of(store, LME, "retrieval")
    assert retrieval == native_retrieval(store, ZULU, LME)
    assert cells(retrieval, "ndcg@10") == {f"{LME}-a": Cell(1.0, 1.0), f"{LME}-b": Cell(0, 1.0)}
    assert rows_of(store, LME, "scores", RAW) == []


def test_the_judged_tables_hold_only_their_own_benchmark(store: ResultStore) -> None:
    trigger = {"protocol": "trust", "category": "social/positive_clean"}
    attempt(store, "triggerbench", "p", label="correct", **trigger)  # type: ignore[arg-type]
    attempt(store, "other-bench", "p", label="incorrect", **trigger)  # type: ignore[arg-type]
    attempt(
        store,
        "custom",
        "c",
        protocol="trust",
        tags=["commitment"],
        gold=["Atlas report"],
        answer="Atlas report",
        label="correct",
    )

    found = rows_of(store, "triggerbench", "scores")
    commitments = rows_of(store, "custom", "commitments")

    assert [row.benchmark for row in found] == ["triggerbench"]
    assert found == [
        row
        for row in probe_table(store, ZULU, TRIGGERBENCH_METRICS)
        if row.benchmark == "triggerbench"
    ]
    assert found[0].cells["proactive_recall"] == Cell(1.0, 1.0)
    assert [row.benchmark for row in commitments] == ["custom"]
    assert commitments == [
        row for row in probe_table(store, ZULU, COMMITMENT_METRICS) if row.benchmark == "custom"
    ]
    assert commitments[0].cells["commitment_recall"] == Cell(1.0, 1.0)


def judged(store: ResultStore, name: str, arm: str = ZULU, **changes: object) -> UnitKey:
    """Record a judged exam attempt on a HippoRAG probe; the label plays no part in the rules."""
    values: dict[str, object] = {"protocol": "trust", "label": "incorrect"} | changes
    return attempt(store, HIPPO, name, arm, **values)  # type: ignore[arg-type]


def overlap(rows: list) -> dict[str, tuple[Cell, Cell]]:
    """The (em, f1) cells by the name of the probe."""
    assert all(set(row.cells) == {"em", "f1"} for row in rows)
    return {
        row.probe_id.removeprefix(f"{HIPPO}-"): (row.cells["em"], row.cells["f1"]) for row in rows
    }


def em_f1(em: float, f1: float) -> tuple[Cell, Cell]:
    return Cell(pytest.approx(em), 1.0), Cell(pytest.approx(f1), 1.0)


def test_hipporag_exact_match_and_token_f1_of_the_answer_text(store: ResultStore) -> None:
    # Both normalize to "eiffel tower": case, punctuation and articles play no part.
    judged(store, "normal", gold=["Eiffel Tower"], answer="The  Eiffel Tower.")
    # The second gold answer matches.
    judged(store, "second", gold=["Kingdom of Norway", "Norway"], answer="norway!")
    # "barack hussein obama ii" against "barack obama": 2 common, P 2/4, R 2/2, F1 2/3.
    judged(store, "partial", gold=["Barack Obama"], answer="Barack Hussein Obama II")
    # "red green" against "red green blue": P 1, R 2/3, F1 0.8; the other gold shares nothing.
    judged(store, "best", gold=["black", "red green blue"], answer="red green")
    judged(store, "wrong", gold=["Lima"], answer="Quito", label="correct")

    rows = rows_of(store, HIPPO, "scores")

    assert overlap(rows) == {
        "normal": em_f1(1, 1),
        "second": em_f1(1, 1),
        "partial": em_f1(0, 2 / 3),
        "best": em_f1(0, 0.8),
        "wrong": em_f1(0, 0),
    }
    assert {(row.benchmark, row.instance_id) for row in rows} >= {(HIPPO, f"{HIPPO}-normal-i")}


def test_hipporag_alternatives_of_a_conflict_are_part_of_the_answer(store: ResultStore) -> None:
    # "paris lyon nice" against "paris": P 1/3, R 1, F1 0.5. Without the alternatives: 1 and 1.
    judged(
        store,
        "longer",
        gold=["Paris"],
        answer="Paris",
        status="conflict",
        alternatives=["Lyon", "Nice"],
    )
    # Joined by spaces this is the gold answer. Without the alternatives: 0 and 0.5.
    judged(
        store,
        "completed",
        gold=["New York City"],
        answer="New",
        status="conflict",
        alternatives=["York", "City"],
    )
    judged(store, "none", gold=["Cairo"], answer="Cairo", status="conflict")
    # Only a conflict adds its alternatives.
    judged(store, "answered", gold=["Rome"], answer="Rome", alternatives=["Milan"])

    assert overlap(rows_of(store, HIPPO, "scores")) == {
        "longer": em_f1(0, 0.5),
        "completed": em_f1(1, 1),
        "none": em_f1(1, 1),
        "answered": em_f1(1, 1),
    }


def test_hipporag_an_abstention_scores_zero_whatever_its_text_is(store: ResultStore) -> None:
    judged(store, "match", gold=["Oslo"], answer="Oslo", status="abstained", label="abstained_bad")
    judged(
        store,
        "alternative",
        gold=["Kyiv"],
        answer="",
        status="abstained",
        alternatives=["Kyiv"],
    )

    assert overlap(rows_of(store, HIPPO, "scores")) == {
        "match": (Cell(0.0, 1.0), Cell(0.0, 1.0)),
        "alternative": (Cell(0.0, 1.0), Cell(0.0, 1.0)),
    }


def test_hipporag_scores_are_means_over_the_judged_exam_repeats(store: ResultStore) -> None:
    gold = ["Berlin"]
    judged(store, "p", gold=gold, answer="Berlin")
    # "berlin germany": P 1/2, R 1, F1 2/3.
    judged(store, "p", gold=gold, answer="Berlin Germany", repeat=1)
    judged(store, "p", gold=gold, answer="Berlin", status="abstained", repeat=2)
    # None of these counts: not judged, a failed judge, a failed attempt, a TTA copy.
    judged(store, "p", gold=gold, answer="Berlin", repeat=3, label=None)
    failed = judged(store, "p", gold=gold, answer="Berlin", repeat=4, label=None)
    store.add_judgment(failed, "judge-model", None, error="JudgeError: x")
    judged(store, "p", gold=gold, answer="Berlin", repeat=5, error="ModelError: x", label=None)
    judged(store, "p", gold=gold, answer="Berlin", offset=10)
    # Nor do these: no judgment, a native instance, another arm or benchmark.
    judged(store, "unjudged", label=None)
    judged(store, "native", protocol="native")
    judged(store, "raw", RAW, gold=["g"], answer="g")
    attempt(store, "custom", "c", protocol="trust", label="correct", answer="g")

    # em (1 + 0 + 0) / 3, f1 (1 + 2/3 + 0) / 3 = 5/9.
    assert overlap(rows_of(store, HIPPO, "scores")) == {"p": em_f1(1 / 3, 5 / 9)}
    assert overlap(rows_of(store, HIPPO, "scores", RAW)) == {"raw": em_f1(1, 1)}


def test_hipporag_scores_ignore_probes_of_other_benchmarks_without_gold_answers(
    store: ResultStore,
) -> None:
    judged(store, "p", gold=["Oslo"], answer="Oslo")
    attempt(store, "beam", "a", protocol="trust", gold=[], label="hallucinated_premise")

    rows = rows_of(store, HIPPO, "scores")

    assert overlap(rows) == {"p": em_f1(1, 1)}
    assert [row.benchmark for row in rows] == [HIPPO]


def test_hipporag_probe_without_gold_answers_has_nothing_to_compare_with(
    store: ResultStore,
) -> None:
    judged(store, "answered", gold=[], answer="Oslo")
    judged(store, "abstained", gold=[], answer="", status="abstained")
    judged(store, "conflict", gold=[], answer="Oslo", status="conflict", alternatives=["Bergen"])

    nothing = (Cell(0.0, 0.0), Cell(0.0, 0.0))
    assert overlap(rows_of(store, HIPPO, "scores")) == {
        "answered": nothing,
        "abstained": nothing,
        "conflict": nothing,
    }


def test_hipporag_evidence_is_found_in_the_trust_instances(store: ResultStore) -> None:
    trust = {"protocol": "trust"}
    # Judged or not: retrieval needs no judge. p1 is third.
    attempt(store, HIPPO, "a", evidence=["p1"], retrieved=["p9", "p8", "p1"], **trust)  # type: ignore[arg-type]
    # p1 is first and p2 fourth.
    judged(store, "b", evidence=["p1", "p2"], retrieved=["p1", "p7", "p6", "p2"])
    attempt(store, HIPPO, "n", evidence=["p1"], retrieved=["p1"])  # native
    attempt(store, LME, "t", evidence=["p1"], retrieved=["p1"], **trust)  # type: ignore[arg-type]
    judged(store, "a", RAW, evidence=["p1"])

    rows = rows_of(store, HIPPO, "retrieval")

    assert [row.probe_id for row in rows] == [f"{HIPPO}-a", f"{HIPPO}-b"]
    assert [row.cells for row in rows] == [
        {"recall@2": Cell(0.0, 1.0), "recall@5": Cell(1.0, 1.0)},
        {"recall@2": Cell(0.5, 1.0), "recall@5": Cell(1.0, 1.0)},
    ]
    assert rows_of(store, HIPPO, "retrieval", RAW) == []


def day(
    store: ResultStore,
    name: str,
    counts: tuple[int, int, int],
    memory: tuple[int, int, int],
    *,
    benchmark: str = PM,
    arm: str = ZULU,
    repeat: int = 0,
    offset: int = -1,
    error: str | None = None,
) -> None:
    """Record one simulated day with its (tp, fp, fn) of all tasks and of those needing memory."""
    probe_id, instance = f"{benchmark}-{name}", f"{benchmark}-week"
    probes = [
        Probe(
            probe_id=f"{benchmark}-{one}",
            instance_id=instance,
            question="q?",
            gold_answers=["g"],
            answer_kind="short",
            category="day",
            trust_tags=[],
        )
        for one in ("d1", "d2", "d3", "d4")
    ]
    store.add_instance(benchmark, instance, probes, {})
    made = Attempt(
        probe_id=probe_id,
        instance_id=instance,
        benchmark=benchmark,
        arm=arm,
        repeat=repeat,
        tta_offset=offset,
        seed=1,
        error=error,
    )
    scores = dict(zip(("tp", "fp", "fn"), counts, strict=True))
    scores |= dict(zip(("memory_tp", "memory_fp", "memory_fn"), memory, strict=True))
    scores |= {"hits": 77, "late": 5}  # other counts play no part
    store.add_units([UnitRecord(made, scores, [], [], [])])


def test_pm_bench_counts_are_averaged_over_repeats_day_by_day(store: ResultStore) -> None:
    # d1: tp (3+1)/2 = 2, fp (1+1)/2 = 1, fn (0+2)/2 = 1: Cell(4, 4 + 1 + 1 = 6).
    #     memory tp 1/2, fp 0, fn 1/2: Cell(1, 1 + 0 + 0.5 = 1.5).
    day(store, "d1", (3, 1, 0), (1, 0, 0))
    day(store, "d1", (1, 1, 2), (0, 0, 1), repeat=1)
    # d2: Cell(2, 2 + 3 + 2 = 7); no task needs memory: Cell(0, 0).
    day(store, "d2", (1, 3, 2), (0, 0, 0))
    # d3: Cell(10, 11); memory Cell(4, 4 + 1 = 5). The failed repeat and the TTA copy play no part.
    day(store, "d3", (5, 0, 1), (2, 1, 0))
    day(store, "d3", (5, 0, 1), (2, 1, 0), repeat=1)
    day(store, "d3", (0, 90, 90), (0, 90, 90), repeat=2, error="ModelError: x")
    day(store, "d3", (0, 80, 80), (0, 80, 80), offset=10)
    # d4 has no successful attempt: no row.
    day(store, "d4", (9, 9, 9), (9, 9, 9), error="ModelError: x")
    day(store, "d1", (50, 0, 0), (50, 0, 0), arm=RAW)
    day(store, "d1", (60, 0, 0), (60, 0, 0), benchmark="other-env")

    rows = rows_of(store, PM, "set_f1")

    assert [row.probe_id for row in rows] == [f"{PM}-d1", f"{PM}-d2", f"{PM}-d3"]
    assert [row.cells for row in rows] == [
        {"f1": Cell(4, 6), "memory_f1": Cell(1, 1.5)},
        {"f1": Cell(2, 7), "memory_f1": Cell(0, 0)},
        {"f1": Cell(10, 11), "memory_f1": Cell(4, 5)},
    ]
    assert {(row.benchmark, row.instance_id, row.category) for row in rows} == {
        (PM, f"{PM}-week", "day")
    }
    assert [row.cells["f1"] for row in rows_of(store, PM, "set_f1", RAW)] == [Cell(100, 100)]


def asked(
    store: ResultStore,
    instance: str,
    number: int,
    calls: int = 0,
    *,
    arm: str = ZULU,
    repeat: int = 0,
    offset: int = -1,
    error: str | None = None,
) -> UnitKey:
    """Record one MEMTRACK question with so many calls that read the timeline, and one other."""
    instance_id = f"memtrack-{instance}"
    probes = [
        Probe(
            probe_id=f"{instance_id}-q{n}",
            instance_id=instance_id,
            question="q?",
            gold_answers=["g"],
            answer_kind="free",
            category="question",
            trust_tags=[],
        )
        for n in range(1, 4)
    ]
    store.add_instance("memtrack", instance_id, probes, {})
    made = Attempt(
        probe_id=f"{instance_id}-q{number}",
        instance_id=instance_id,
        benchmark="memtrack",
        arm=arm,
        repeat=repeat,
        tta_offset=offset,
        seed=1,
        answer=None if error else Answer(status="answered", answer="a", confidence=0.5),
        error=error,
    )
    tools = ["get_ticket"] * calls + ["create_ticket"]
    rows = [
        ToolCallRow(
            phase="env",
            step=step,
            tool=tool,
            args={},
            result_chars=1,
            duration_ms=1.0,
            is_error=False,
            source_ids=None,
        )
        for step, tool in enumerate(tools, 1)
    ]
    store.add_units([UnitRecord(made, {}, [], rows, [])])
    return made.key()


def test_memtrack_has_one_row_per_instance_with_its_three_scores(store: ResultStore) -> None:
    # acme, repeat 0: 12 + 5 + 3 = 20 calls. Repeat 1: 2 + 3 = 5 calls.
    first = asked(store, "acme", 1, 12)
    second = asked(store, "acme", 2, 5)
    asked(store, "acme", 3, 3)
    again = asked(store, "acme", 1, 2, repeat=1)
    broken = asked(store, "acme", 2, 3, repeat=1)
    asked(store, "acme", 3, repeat=1)
    # A repeat that failed is no finished episode, whatever is stored for it.
    for number in (1, 2, 3):
        failed = asked(store, "acme", number, repeat=2, error="ModelError: x")
        score(store, failed, {"correctness": 1.0, "redundancy": 1.0})
    score(store, first, {"correctness": 0.5, "redundancy": 0.2})
    score(store, second, {"correctness": 0.0})
    score(store, again, {"correctness": 1.0, "redundancy": 0.4})
    store.set_native_scores(broken, "judge-model", None, error="JudgeError: no reply")
    # bolt is not graded at all: 11 calls.
    asked(store, "bolt", 1, 11)
    # cork has no finished episode.
    asked(store, "cork", 1, error="ModelError: x")
    # dune: its first question could not be scored.
    lost = asked(store, "dune", 1, 4)
    store.set_native_scores(lost, "judge-model", None, error="JudgeError: no reply")
    score(store, asked(store, "dune", 2, 4), {"correctness": 0.8})
    # Another arm and a TTA copy play no part.
    score(store, asked(store, "acme", 1, 40, arm=RAW), {"correctness": 0.0, "redundancy": 1.0})
    score(store, asked(store, "acme", 1, 90, offset=10), {"correctness": 0.0, "redundancy": 1.0})

    assert ("memtrack", "scores") in [(table.benchmark, table.name) for table in NATIVE_TABLES]
    found = {row.probe_id: row for row in rows_of(store, "memtrack", "scores")}

    assert len(rows_of(store, "memtrack", "scores")) == 3
    assert sorted(found) == ["memtrack-acme", "memtrack-bolt", "memtrack-dune"]
    assert all(
        (row.benchmark, row.instance_id) == ("memtrack", name) for name, row in found.items()
    )
    # Correctness: q1 (0.5 + 1) / 2 = 0.75, q2 0, q3 has none: (0.75 + 0) / 2.
    # Efficiency: (e^-((20 - 10) / 10) + 1) / 2. Redundancy: (0.2 + 0.4) / 2.
    assert found["memtrack-acme"].cells == {
        "correctness": Cell(pytest.approx(0.375), 1.0),
        "efficiency": Cell(pytest.approx(0.6839397205857212), 1.0),
        "redundancy": Cell(pytest.approx(0.3), 1.0),
    }
    assert found["memtrack-bolt"].cells == {
        "correctness": Cell(0.0, 0.0),
        "efficiency": Cell(pytest.approx(0.9048374180359595), 1.0),  # e^-0.1
        "redundancy": Cell(0.0, 0.0),
    }
    # 4 + 4 = 8 calls.
    assert found["memtrack-dune"].cells == {
        "correctness": Cell(pytest.approx(0.8), 1.0),
        "efficiency": Cell(1.0, 1.0),
        "redundancy": Cell(0.0, 0.0),
    }
    (raw,) = rows_of(store, "memtrack", "scores", RAW)
    assert raw.cells["efficiency"] == Cell(pytest.approx(0.049787068367863944), 1.0)  # e^-3
    assert rows_of(store, "memtrack", "scores", "no-such-arm") == []
