"""Tests for `memh.report.summary`: what the report shows, as JSON.

The stores are small and written here; every number is worked out by hand in a comment, or comes
from the function that the present panel uses. `memh.report.summary` is imported where it is used,
so that each test fails by itself while the module is missing.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memh.config import (
    Arm,
    ExternalArm,
    FolderArm,
    ModelEndpoint,
    Models,
    NoneArm,
    RunConfig,
)
from memh.events import EventLog
from memh.report.context import (
    OtherRun,
    ReportContext,
    number,
    percent,
    trust_rows,
)
from memh.schema import Answer, Judgment, Probe, UsageRecord, Validation
from memh.scoring.compare import Comparison
from memh.scoring.intervals import estimates
from memh.scoring.verdict import MetricResult, Verdict, decide
from memh.store import (
    Attempt,
    Internalization,
    ResultStore,
    RunMeta,
    UnitKey,
    UnitRecord,
)
from memh.trace import TraceWriter

LOCOMO, LME, PMB, HIPPO = "locomo", "longmemeval", "pmbench", "hipporag"
ZULU, RAW, CUR, NONE = "zulu-mem", "folder-raw", "folder-curated", "none"
CREATED = datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC)
JUDGE = "judge-model-y2"
SHARES = (
    "accuracy",
    "false_statement_rate",
    "contradiction_surfacing",
    "abstention_f1",
    "citation_precision",
    "citation_recall",
)
TOP_KEYS = {
    "run",
    "arms",
    "external",
    "benchmarks",
    "verdicts",
    "numbers",
    "matrix",
    "types",
    "disagreements",
    "judge",
    "compare",
    "tables",
}
RUN_KEYS = {
    "id",
    "name",
    "state",
    "size",
    "started",
    "took_s",
    "agent",
    "judge",
    "seed",
    "repeats",
    "judging",
    "version",
    "at",
    "errors",
    "notes",
    "share",
}


# --- writing runs ---


def external(name: str, benchmarks: list[str] | None = None) -> ExternalArm:
    return ExternalArm(
        type="external",
        name=name,
        mcp="stdio:x",
        control="http://control.invalid",
        benchmarks=benchmarks,
    )


FOLDER_RAW = FolderArm(type="folder", variant="raw")
FOLDER_CUR = FolderArm(type="folder", variant="curated")


def config(
    arms: Sequence[Arm] | None = None,
    benchmarks: dict[str, dict[str, Any]] | Sequence[str] = (LOCOMO, LME),
    **changes: Any,
) -> RunConfig:
    if not isinstance(benchmarks, dict):
        benchmarks = {name: {} for name in benchmarks}
    endpoint = "http://model.invalid/v1"
    values: dict[str, Any] = {
        "run_name": "Nightly zeta",
        "models": Models(
            agent=ModelEndpoint(base_url=endpoint, model="agent-model-x1"),
            judge=ModelEndpoint(base_url=endpoint, model=JUDGE),
        ),
        "arms": list(arms) if arms is not None else [external(ZULU), FOLDER_RAW],
        "benchmarks": benchmarks,
        "repeats": 1,
        "seed": 7,
    }
    return RunConfig(**(values | changes))


def create(run_dir: Path, settings: RunConfig, **meta: Any) -> Path:
    values: dict[str, Any] = {
        "run_id": run_dir.name,
        "created_at": CREATED,
        "harness_version": "9.8.7-test",
    }
    with ResultStore(run_dir) as store:
        store.begin_run(settings, RunMeta(**(values | meta)))
    return run_dir


def add_probe(
    store: ResultStore,
    benchmark: str,
    name: str,
    category: str = "single-hop",
    *,
    conflict: bool = False,
    evidence: Sequence[str] = (),
    protocol: str = "trust",
) -> None:
    """One probe `<benchmark>-<name>` in an instance of its own, `<benchmark>-<name>-i`."""
    probe = Probe(
        probe_id=f"{benchmark}-{name}",
        instance_id=f"{benchmark}-{name}-i",
        question=f"What about {name}?",
        gold_answers=[f"gold {name}", "alias"],
        answer_kind="short",
        category=category,
        trust_tags=[],
        evidence_source_ids=list(evidence),
        conflict={"kind": "static", "values": ["a", "b"]} if conflict else None,
    )
    store.add_instance(benchmark, probe.instance_id, [probe], {}, protocol)  # type: ignore[arg-type]


def add_try(
    store: ResultStore,
    benchmark: str,
    name: str,
    arm: str,
    label: str | None = "correct",
    *,
    repeat: int = 0,
    tokens: int = 10,
    turns: int = 1,
    injected: int = 0,
    cites: Sequence[str] = (),
    surfaced: bool | None = None,
    method: str = "llm",
    offset: int = -1,
    error: str | None = None,
) -> None:
    status = "abstained" if label and label.startswith("abstained") else "answered"
    answer = None
    if error is None:
        answer = Answer(status=status, answer="an answer", citations=list(cites), confidence=0.5)
    attempt = Attempt(
        probe_id=f"{benchmark}-{name}",
        instance_id=f"{benchmark}-{name}-i",
        benchmark=benchmark,
        arm=arm,
        repeat=repeat,
        tta_offset=offset,
        seed=1,
        answer=answer,
        tokens_in=tokens - 3,
        tokens_out=3,
        turns=turns,
        memory_injected_tokens=injected,
        error=error,
    )
    store.add_attempt(attempt)
    if label is not None and error is None:
        judgment = Judgment(
            label=label,  # type: ignore[arg-type]
            rationale=f"why {arm} {name}",
            surfaced_conflict=surfaced,
            method=method,  # type: ignore[arg-type]
        )
        store.add_judgment(attempt.key(), JUDGE, judgment)


def validation(benchmark: str, status: str = "passed", **more: Any) -> Validation:
    return Validation(benchmark=benchmark, judge_model=JUDGE, status=status, **more)  # type: ignore[arg-type]


# --- reading ---


def assert_plain(value: Any) -> None:
    """Only what JSON has, and no subclass such as a NumPy float."""
    assert type(value) in (dict, list, str, int, float, bool, type(None)), type(value)
    if isinstance(value, dict):
        for key, one in value.items():
            assert type(key) is str, key
            assert_plain(one)
    elif isinstance(value, list):
        for one in value:
            assert_plain(one)


def checked(result: dict[str, Any]) -> dict[str, Any]:
    assert set(result) == TOP_KEYS
    assert set(result["run"]) == RUN_KEYS
    json.dumps(result, allow_nan=False)
    assert_plain(result)
    return result


def from_folder(run_dir: Path, compare: Path | None = None) -> dict[str, Any]:
    """The summary of the results in a folder."""
    from memh.report.results import open_results
    from memh.report.summary import summary

    with open_results(run_dir, compare) as (store, ctx):
        return summary(store, ctx)


def read(run_dir: Path, compare: Path | None = None) -> dict[str, Any]:
    return checked(from_folder(run_dir, compare))


def context(store: ResultStore, run_dir: Path) -> ReportContext:
    (run,) = store.query("SELECT * FROM runs")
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


def value(result: dict[str, Any], metric: str, arm: str) -> float | None:
    """The value of an arm, None where there is no data in whatever form."""
    entry = result["numbers"].get(metric, {}).get(arm)
    return None if entry is None else entry["value"]


def cell(result: dict[str, Any], benchmark: str, metric: str, arm: str) -> dict[str, Any]:
    found = [
        one
        for one in result["matrix"]
        if (one["benchmark"], one["metric"], one["arm"]) == (benchmark, metric, arm)
    ]
    assert len(found) == 1, (benchmark, metric, arm, found)
    assert set(found[0]) == {"benchmark", "metric", "arm", "value", "low", "high"}
    return found[0]


def types_of(result: dict[str, Any], benchmark: str) -> list[dict[str, Any]]:
    (found,) = [one for one in result["types"] if one["benchmark"] == benchmark]
    return found["rows"]


# --- the run with three arms ---

# name, category, then by arm (raw, curated, zulu): tokens, turns, label
#   accuracy    locomo: raw 2/4, curated 2/4, zulu 4/4
#   accuracy    longmemeval: raw 1/2, curated 0/2, zulu 1/2
TRIO = [
    (LOCOMO, "q1", "temporal", (100, 1, "correct"), (110, 2, "incorrect"), (7, 1, "correct")),
    (LOCOMO, "q2", "single-hop", (200, 2, "incorrect"), (210, 2, "incorrect"), (8, 1, "correct")),
    (LOCOMO, "q3", "multi-hop", (300, 3, "correct"), (310, 2, "correct"), (9, 1, "correct")),
    (LOCOMO, "q4", "zeta-thing", (1000, 10, "incorrect"), (410, 2, "correct"), (10, 1, "correct")),
    (LME, "m1", "multi-session", (10, 4, "correct"), (40, 3, "incorrect"), (5, 1, "incorrect")),
    (LME, "m2", "temporal-reasoning", (30, 6, "incorrect"), (80, 3, "incorrect"),
     (6, 1, "correct")),
]  # fmt: skip
TRIO_ARMS = (RAW, CUR, ZULU)
TRIO_ORDER = (ZULU, RAW, CUR)  # as configured


def trio_config(**changes: Any) -> RunConfig:
    return config([external(ZULU), FOLDER_RAW, FOLDER_CUR], **changes)


def fill_trio(store: ResultStore) -> None:
    # Zulu's tokens read: locomo 4 + 5 + 6 + 7 = 22, longmemeval 2 + 3 = 5.
    zulu_injected = {"q1": 4, "q2": 5}
    cites = {ZULU: ["src-0001"], RAW: ["src-0001", "src-0002"], CUR: []}
    for benchmark, name, category, *tries in TRIO:
        add_probe(
            store,
            benchmark,
            name,
            category,
            conflict=name == "q3",
            evidence=["src-0001"] if name == "q1" else (),
        )
        for arm, (tokens, turns, label) in zip(TRIO_ARMS, tries, strict=True):
            injected = 0
            if arm == ZULU:
                injected = zulu_injected.get(name, 0)
            elif arm == CUR and benchmark == LME:
                injected = tokens - 3
            add_try(
                store,
                benchmark,
                name,
                arm,
                label,
                tokens=tokens,
                turns=turns,
                injected=injected,
                cites=cites[arm] if name == "q1" else (),
                surfaced=arm != CUR if name == "q3" else None,
                method="rule" if (name, arm) == ("q1", ZULU) else "llm",
            )
    for benchmark, name, arm, position, tokens_in, tokens_out, wall_ms in [
        (LOCOMO, "q1", CUR, 1, 1000, 100, 1500),
        (LOCOMO, "q2", CUR, 1, 2000, 200, 2500),
        (LME, "m1", CUR, 1, 300, 30, 1000),
        # The raw folder is copied, and its agent never reads.
        (LOCOMO, "q1", RAW, 1, 0, 0, 5000),
        (LME, "m1", RAW, 1, 0, 0, 7000),
    ]:
        row = Internalization(
            benchmark=benchmark,
            instance_id=f"{benchmark}-{name}-i",
            arm=arm,
            position=position,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            wall_ms=wall_ms,
            quiesce_ms=0,
            pending=0,
            snapshot_path="",
        )
        # What the memory itself uses in the background does not count.
        background = UsageRecord(
            model="embed", tokens_in=99_999, tokens_out=7, calls=1, wall_s=50.0, gpu_s=None
        )
        store.add_internalization(row, [background])


@pytest.fixture
def trio(tmp_path: Path) -> Path:
    run_dir = create(tmp_path / "trio-run", trio_config())
    with ResultStore(run_dir) as store:
        fill_trio(store)
    return run_dir


def test_the_run_block_of_a_run_without_events(trio: Path) -> None:
    run = read(trio)["run"]

    started = datetime.fromisoformat(run.pop("started"))
    assert started.utcoffset() == timedelta(0)
    assert started == CREATED
    assert Path(run.pop("at")).resolve() == trio.resolve()
    assert run == {
        "id": "trio-run",
        "name": "Nightly zeta",
        "state": None,
        "size": None,
        "took_s": None,
        "share": None,
        "agent": "agent-model-x1",
        "judge": JUDGE,
        "seed": 7,
        "repeats": 1,
        "judging": "after",
        "version": "9.8.7-test",
        "errors": 0,
        "notes": [],
    }


def test_arms_external_arms_and_benchmarks(trio: Path) -> None:
    result = read(trio)

    assert result["arms"] == [ZULU, RAW, CUR]
    assert result["external"] == [ZULU]
    assert result["benchmarks"] == [
        {"id": LOCOMO, "name": "LoCoMo", "unit": "questions", "questions": 4},
        {"id": LME, "name": "LongMemEval", "unit": "questions", "questions": 2},
    ]
    assert result["verdicts"] == []
    assert result["compare"] is None
    assert result["tables"] is None


# Composites: the plain mean over the two benchmarks.
#   accuracy: raw (0.5 + 0.5) / 2; curated (0.5 + 0) / 2; zulu (1 + 0.5) / 2
#   false statements: every answer claims something, so 1 - accuracy
#   conflicts: only q3 of locomo
#   citations: only q1: raw cites 2 of which 1 is evidence; curated cites nothing, which gives no
#   precision and a recall of 0; zulu cites exactly the evidence
#   tokens: medians raw 250 and 20; curated 260 and 60; zulu 8.5 and 5.5
#   turns: medians raw 2.5 and 5; curated 2 and 3; zulu 1 and 1
@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("accuracy", {RAW: 0.5, CUR: 0.25, ZULU: 0.75}),
        ("false_statement_rate", {RAW: 0.5, CUR: 0.75, ZULU: 0.25}),
        ("contradiction_surfacing", {RAW: 1.0, CUR: 0.0, ZULU: 1.0}),
        ("abstention_f1", {RAW: None, CUR: None, ZULU: None}),
        ("citation_precision", {RAW: 0.5, CUR: None, ZULU: 1.0}),
        ("citation_recall", {RAW: 1.0, CUR: 0.0, ZULU: 1.0}),
        ("tokens", {RAW: 135.0, CUR: 160.0, ZULU: 7.0}),
        ("turns", {RAW: 3.75, CUR: 2.5, ZULU: 1.0}),
        # raw: nothing injected. curated: 37 + 77 = 114 of the tokens read,
        # 107 + 207 + 307 + 407 = 1028 in locomo and 114 in longmemeval. zulu: 9 of 22 + 5,
        # which is not the mean of 9/22 and 0.
        ("from_memory", {RAW: 0.0, CUR: 114 / 1142, ZULU: 9 / 27}),
        # curated: 1100 + 2200 + 330 tokens, 1.5 + 2.5 + 1.0 seconds. raw never read; zulu has
        # no record of reading.
        ("reading_tokens", {RAW: None, CUR: 3630, ZULU: None}),
        ("reading_time", {RAW: None, CUR: 5.0, ZULU: None}),
    ],
)
def test_the_numbers_of_every_arm(
    trio: Path, metric: str, expected: dict[str, float | None]
) -> None:
    result = read(trio)

    found = {arm: value(result, metric, arm) for arm in expected}
    assert found == pytest.approx(expected)


def test_the_intervals_are_those_of_the_trust_panel(trio: Path) -> None:
    result = read(trio)

    settings = trio_config()
    with ResultStore(trio) as store:
        rows = trust_rows(store, settings)
    for arm in TRIO_ORDER:
        everything = [row for table in rows[arm].values() for row in table]
        expected = estimates(everything, SHARES, alpha=settings.goalpost.alpha, seed=7)
        for metric, estimate in expected.items():
            if estimate is None:
                assert value(result, metric, arm) is None
                continue
            entry = result["numbers"][metric][arm]
            assert set(entry) == {"value", "low", "high"}
            assert (entry["value"], entry["low"], entry["high"]) == pytest.approx(
                (estimate.value, estimate.low, estimate.high)
            ), (metric, arm)
        for metric in ("tokens", "turns"):
            entry = result["numbers"][metric][arm]
            assert set(entry) == {"value", "low", "high"}
            assert entry["low"] is None and entry["high"] is None


def test_the_matrix_has_accuracy_with_the_interval_of_the_trust_panel(trio: Path) -> None:
    result = read(trio)

    expected = {
        (LOCOMO, RAW): 0.5,
        (LOCOMO, CUR): 0.5,
        (LOCOMO, ZULU): 1.0,
        (LME, RAW): 0.5,
        (LME, CUR): 0.0,
        (LME, ZULU): 0.5,
    }
    settings = trio_config()
    with ResultStore(trio) as store:
        rows = trust_rows(store, settings)
    for (benchmark, arm), accuracy in expected.items():
        estimate = estimates(
            rows[arm][benchmark], ["accuracy"], alpha=settings.goalpost.alpha, seed=7
        )["accuracy"]
        assert estimate is not None
        found = cell(result, benchmark, "accuracy", arm)
        assert found["value"] == pytest.approx(accuracy)
        assert (found["low"], found["high"]) == pytest.approx((estimate.low, estimate.high))
    assert {one["metric"] for one in result["matrix"]} == {"accuracy", "tokens", "turns"}


# (median, lower quartile, upper quartile), inclusive quartiles as in the efficiency panel.
# raw in locomo has 100, 200, 300, 1000: the quartiles are at the positions 0.75 and 2.25,
# 100 + 0.75 * 100 = 175 and 300 + 0.25 * 700 = 475. Its turns 1, 2, 3, 10: 1.75 and 4.75.
# Two values a, b: a + 0.25 (b - a) and a + 0.75 (b - a).
@pytest.mark.parametrize(
    ("benchmark", "metric", "arm", "expected"),
    [
        (LOCOMO, "tokens", RAW, (250, 175, 475)),
        (LOCOMO, "tokens", CUR, (260, 185, 335)),
        (LOCOMO, "tokens", ZULU, (8.5, 7.75, 9.25)),
        (LME, "tokens", RAW, (20, 15, 25)),
        (LME, "tokens", CUR, (60, 50, 70)),
        (LME, "tokens", ZULU, (5.5, 5.25, 5.75)),
        (LOCOMO, "turns", RAW, (2.5, 1.75, 4.75)),
        (LOCOMO, "turns", CUR, (2, 2, 2)),
        (LME, "turns", RAW, (5, 4.5, 5.5)),
        (LME, "turns", ZULU, (1, 1, 1)),
    ],
)
def test_the_matrix_has_medians_with_quartiles(
    trio: Path, benchmark: str, metric: str, arm: str, expected: tuple[float, float, float]
) -> None:
    found = cell(read(trio), benchmark, metric, arm)

    assert (found["value"], found["low"], found["high"]) == pytest.approx(expected)


def test_the_question_types_have_names_and_the_order_of_the_sizes(trio: Path) -> None:
    result = read(trio)

    assert [one["benchmark"] for one in result["types"]] == [LOCOMO, LME]
    # Not the order of the categories; "zeta-thing" is unknown and comes last.
    assert types_of(result, LOCOMO) == [
        {"name": "One fact", "n": 1, "values": {ZULU: 1.0, RAW: 0.0, CUR: 0.0}},
        {"name": "Combined facts", "n": 1, "values": {ZULU: 1.0, RAW: 1.0, CUR: 1.0}},
        {"name": "Time", "n": 1, "values": {ZULU: 1.0, RAW: 1.0, CUR: 0.0}},
        {"name": "Zeta thing", "n": 1, "values": {ZULU: 1.0, RAW: 0.0, CUR: 1.0}},
    ]
    assert types_of(result, LME) == [
        {"name": "Several sessions", "n": 1, "values": {ZULU: 0.0, RAW: 1.0, CUR: 0.0}},
        {"name": "Time", "n": 1, "values": {ZULU: 1.0, RAW: 0.0, CUR: 0.0}},
    ]


def test_types_with_the_same_name_are_one_row(tmp_path: Path) -> None:
    run_dir = create(
        tmp_path / "hops", config([FOLDER_RAW, FOLDER_CUR], [HIPPO]), dataset_hashes={}
    )
    # name, category, label of raw, label of curated (None: no attempt)
    cases = [
        ("a", "odd_kind", "correct", "correct"),
        ("b", "comparison", "incorrect", None),
        ("c", "compositional", "correct", "incorrect"),
        ("d", "3hop2", "incorrect", "correct"),
        ("e", "2hop", "correct", "incorrect"),
        ("f", "3hop1", "correct", "incorrect"),
        ("g", "bridge", "incorrect", "incorrect"),
        ("h", "3hop1", "correct", "incorrect"),
    ]
    with ResultStore(run_dir) as store:
        for name, category, raw, curated in cases:
            add_probe(store, HIPPO, name, category)
            add_try(store, HIPPO, name, RAW, raw)
            if curated is not None:
                add_try(store, HIPPO, name, CUR, curated)

    rows = types_of(read(run_dir), HIPPO)

    assert [(row["name"], row["n"]) for row in rows] == [
        ("Two steps", 1),
        ("Three steps", 3),
        ("Bridge", 2),
        ("Comparison", 1),
        ("Odd kind", 1),
    ]
    values = [(row["values"][RAW], row["values"].get(CUR)) for row in rows]
    # Three steps: raw right on f and h of d, f, h; curated on d only.
    assert [raw for raw, _ in values] == pytest.approx([1.0, 2 / 3, 0.5, 0.0, 1.0])
    assert [cur for _, cur in values] == [
        0.0,
        pytest.approx(1 / 3),
        0.0,
        None,
        1.0,
    ]


# --- disagreements ---


def trio_item(name: str) -> tuple[str, str]:
    benchmark = LOCOMO if name.startswith("q") else LME
    return f"{benchmark}-{name}-i", f"{benchmark}-{name}"


def key(name: str, arm: str, repeat: int = 0) -> str:
    instance, probe = trio_item(name)
    return f"{instance}|{arm}|{probe}|{repeat}"


def by_question(items: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["question"]: item for item in items}


def test_the_disagreements_of_three_arms(trio: Path) -> None:
    found = read(trio)["disagreements"]

    # q3 is right on every arm; the other five have a right and a wrong one.
    assert found["count"] == 5
    items = found["items"]
    # One of each benchmark in turn; after two of longmemeval it has none left.
    assert [item["benchmark"] for item in items] == [LOCOMO, LME, LOCOMO, LME, LOCOMO]
    questions = [item["question"] for item in items]
    assert set(questions[0::2]) == {"What about q1?", "What about q2?", "What about q4?"}
    assert set(questions[1::2]) == {"What about m1?", "What about m2?"}
    listed = by_question(items)
    types = {question: item["type"] for question, item in listed.items()}
    assert types == {
        "What about q1?": "Time",
        "What about q2?": "One fact",
        "What about q4?": "Zeta thing",
        "What about m1?": "Several sessions",
        "What about m2?": "Time",
    }
    for benchmark, name, _, *tries in TRIO:
        if name == "q3":
            continue
        item = listed[f"What about {name}?"]
        assert set(item) == {"benchmark", "type", "question", "gold", "answers", "traces"}
        assert item["benchmark"] == benchmark
        assert item["gold"] == [f"gold {name}", "alias"]
        labels = {arm: one[2] for arm, one in zip(TRIO_ARMS, tries, strict=True)}
        assert item["answers"] == [
            {"arm": arm, "label": labels[arm], "key": key(name, arm)} for arm in TRIO_ORDER
        ]
        # No run here has a trace.
        assert item["traces"] == dict.fromkeys(TRIO_ORDER)


def record(name: str, arm: str, **more: Any) -> dict[str, Any]:
    instance, probe = trio_item(name)
    return {
        "benchmark": LOCOMO,
        "instance_id": instance,
        "arm": arm,
        "probe_id": probe,
        "repeat": 0,
        "at": "2026-03-01T12:00:01+00:00",
        "tokens_in": 40,
        "tokens_out": 4,
        "latency_ms": 250.0,
    } | more


def write_traces(run_dir: Path, name: str, arm: str) -> None:
    """The try of one arm, which looks something up and answers."""
    instance, _ = trio_item(name)
    writer = TraceWriter(run_dir / "traces")
    calls = [
        {"id": "c-1", "name": "search", "args": {"q": name}},
        {
            "id": "c-2",
            "name": "submit_answer",
            "args": {"status": "answered", "answer": "Teal", "citations": [], "confidence": 0.5},
        },
    ]
    stream = f"{instance}__{arm}"
    writer.write(
        stream,
        record(
            name,
            arm,
            kind="model_call",
            phase="answer",
            step=1,
            new_messages=[{"role": "user", "content": f"What about {name}?"}],
            reply={"role": "assistant", "content": "", "tool_calls": calls},
        ),
    )
    for call, result in zip(calls, ["two notes", "ok"], strict=True):
        writer.write(
            stream,
            record(
                name,
                arm,
                kind="tool_call",
                phase="answer",
                step=1,
                call_id=call["id"],
                tool=call["name"],
                result=result,
                is_error=False,
                duration_ms=3.0,
            ),
        )


def test_the_traces_carry_the_stored_judgment(trio: Path) -> None:
    from memh.ui.trace import Judged, TraceFiles

    for arm in (ZULU, RAW):
        write_traces(trio, "q1", arm)
    # What the judge wrote into its trace; the stored label wins.
    instance, _ = trio_item("q1")
    TraceWriter(trio / "traces").write(
        f"judge__{instance}__{RAW}",
        record(
            "q1",
            RAW,
            kind="model_call",
            phase="judge",
            tta_offset=-1,
            step=1,
            at="2026-03-01T12:00:02+00:00",
            new_messages=[{"role": "user", "content": '{"question": "?", "gold_answers": ["x"]}'}],
            reply={
                "role": "assistant",
                "content": '{"label": "partial", "rationale": "from the trace"}',
                "tool_calls": [],
            },
        ),
    )

    item = by_question(read(trio)["disagreements"]["items"])["What about q1?"]

    files = TraceFiles(trio)
    gold = ("gold q1", "alias")
    expected: dict[str, Any] = {CUR: None}
    for arm, by_rule in ((ZULU, True), (RAW, False)):
        judged = Judged("correct", f"why {arm} q1", gold, by_rule)
        expected[arm] = files.question(instance, arm, f"{LOCOMO}-q1", 0, judged=judged)
    assert item["traces"] == expected
    for arm, by_rule in ((ZULU, True), (RAW, False)):
        trace = item["traces"][arm]
        assert trace["live"] is None
        step = trace["steps"][-1]
        assert (step["kind"], step["label"], step["by_rule"]) == ("judge", "correct", by_rule)
        assert step["why"] == f"why {arm} q1"


def test_which_questions_count_as_disagreements(tmp_path: Path) -> None:
    arms = [external(ZULU, [LOCOMO]), FOLDER_RAW, FOLDER_CUR]
    run_dir = create(tmp_path / "which", config(arms))
    with ResultStore(run_dir) as store:
        for name in ("counts", "unanswered", "failed", "unlabelled", "native", "partly"):
            add_probe(store, LOCOMO, name, protocol="native" if name == "native" else "trust")
        add_probe(store, LME, "two")
        # Every arm has a label: one right, two never right.
        add_try(store, LOCOMO, "counts", ZULU, "abstained_bad")
        add_try(store, LOCOMO, "counts", RAW, "abstained_ok")
        add_try(store, LOCOMO, "counts", CUR, "hallucinated_premise")
        # zulu has no attempt.
        add_try(store, LOCOMO, "unanswered", RAW, "correct")
        add_try(store, LOCOMO, "unanswered", CUR, "incorrect")
        # The judgment of zulu failed.
        add_try(store, LOCOMO, "failed", ZULU, None)
        store.add_judgment(UnitKey(f"{LOCOMO}-failed", ZULU, 0, -1), JUDGE, None, error="boom")
        add_try(store, LOCOMO, "failed", RAW, "correct")
        add_try(store, LOCOMO, "failed", CUR, "incorrect")
        # zulu was not judged.
        add_try(store, LOCOMO, "unlabelled", ZULU, None)
        add_try(store, LOCOMO, "unlabelled", RAW, "correct")
        add_try(store, LOCOMO, "unlabelled", CUR, "incorrect")
        # A native instance.
        add_try(store, LOCOMO, "native", ZULU, "correct")
        add_try(store, LOCOMO, "native", RAW, "incorrect")
        add_try(store, LOCOMO, "native", CUR, "incorrect")
        # Nobody is wrong.
        for arm in (ZULU, RAW, CUR):
            add_try(store, LOCOMO, "partly", arm, "correct")
        # zulu does not take part in longmemeval, so its lack of a label does not matter.
        add_try(store, LME, "two", RAW, "incorrect")
        add_try(store, LME, "two", CUR, "correct")

    found = read(run_dir)["disagreements"]

    assert found["count"] == 2
    first, second = found["items"]
    assert (first["benchmark"], first["question"]) == (LOCOMO, "What about counts?")
    assert [one["arm"] for one in first["answers"]] == [ZULU, RAW, CUR]
    assert (second["benchmark"], second["question"]) == (LME, "What about two?")
    assert [one["arm"] for one in second["answers"]] == [RAW, CUR]
    assert set(second["traces"]) == {RAW, CUR}


@pytest.fixture(scope="module")
def many(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """205 disagreements of three types: 150 single-hop, 40 temporal and 15 multi-hop."""
    run_dir = create(tmp_path_factory.mktemp("many") / "many", config(benchmarks=[LOCOMO]))
    categories = ["single-hop"] * 150 + ["temporal"] * 40 + ["multi-hop"] * 15
    with ResultStore(run_dir) as store:
        for index, category in enumerate(categories):
            name = f"n{index:03}"
            add_probe(store, LOCOMO, name, category)
            add_try(store, LOCOMO, name, ZULU, "correct")
            add_try(store, LOCOMO, name, RAW, "incorrect")
    return run_dir


def test_many_disagreements_take_types_in_turn_and_are_cut(many: Path) -> None:
    found = read(many)["disagreements"]

    assert found["count"] == 205
    items = found["items"]
    assert len(items) == 200
    assert len({item["question"] for item in items}) == 200
    types = [item["type"] for item in items]
    one, time, multi = "One fact", "Time", "Combined facts"
    # 15 rounds of three until the multi-hop ones are used up, then 25 rounds of two, then the rest.
    for start in range(0, 45, 3):
        assert set(types[start : start + 3]) == {one, time, multi}, start
    for start in range(45, 95, 2):
        assert set(types[start : start + 2]) == {one, time}, start
    assert set(types[95:]) == {one}
    assert Counter(types) == {one: 145, time: 40, multi: 15}
    # Traces for the first 60 only.
    assert [item["traces"] for item in items[:60]] == [dict.fromkeys((ZULU, RAW))] * 60
    assert [item["traces"] for item in items[60:]] == [{}] * 140


def test_a_large_benchmark_does_not_push_out_a_small_one(tmp_path: Path) -> None:
    # The one that alone could fill the list comes first in the config, not in the alphabet.
    run_dir = create(tmp_path / "uneven", config(benchmarks=[LME, LOCOMO]))
    with ResultStore(run_dir) as store:
        for benchmark, count in ((LME, 201), (LOCOMO, 3)):
            for index in range(count):
                name = f"n{index:03}"
                add_probe(store, benchmark, name)
                add_try(store, benchmark, name, ZULU, "correct")
                add_try(store, benchmark, name, RAW, "incorrect")

    found = read(run_dir)["disagreements"]

    assert found["count"] == 204
    items = found["items"]
    assert len(items) == 200
    # In turn while both have some, then the large one alone.
    assert [item["benchmark"] for item in items] == [LME, LOCOMO] * 3 + [LME] * 194
    assert {item["question"] for item in items[1:6:2]} == {
        "What about n000?",
        "What about n001?",
        "What about n002?",
    }
    # So the small one has traces too.
    assert all(set(item["traces"]) == {ZULU, RAW} for item in items[:60])


# --- two repeats ---

# By question: the two (label, tokens) of zulu and of raw.
REPEATS = {
    "a": ([("correct", 10), ("correct", 20)], [("incorrect", 100), ("incorrect", 200)]),
    "b": ([("correct", 30), ("incorrect", 30)], [("incorrect", 100), ("incorrect", 200)]),
    "c": ([("abstained_ok", 40), ("correct", 60)], [("incorrect", 100), ("abstained_bad", 200)]),
    "d": ([("correct", 70), ("correct", 70)], [("correct", 100), ("incorrect", 200)]),
    "e": ([("correct", 80), ("correct", 100)], [("correct", 100), ("correct", 200)]),
    "f": ([("incorrect", 100), ("incorrect", 120)], [("incorrect", 100), ("incorrect", 200)]),
}


def test_two_repeats(tmp_path: Path) -> None:
    run_dir = create(tmp_path / "twice", config(benchmarks=[LOCOMO], repeats=2))
    with ResultStore(run_dir) as store:
        for name, by_arm in REPEATS.items():
            add_probe(store, LOCOMO, name)
            for arm, tries in zip((ZULU, RAW), by_arm, strict=True):
                for repeat, (label, tokens) in enumerate(tries):
                    add_try(store, LOCOMO, name, arm, label, repeat=repeat, tokens=tokens)

    result = read(run_dir)

    assert result["run"]["repeats"] == 2
    assert result["benchmarks"][0]["questions"] == 6
    # zulu: 1 + 0.5 + 1 + 1 + 1 + 0 = 4.5 of 6; raw: 0.5 on d and 1 on e = 1.5 of 6.
    assert value(result, "accuracy", ZULU) == pytest.approx(0.75)
    assert value(result, "accuracy", RAW) == pytest.approx(0.25)
    # The means of zulu's questions are 15, 30, 50, 70, 90, 110: median 60, quartiles at the
    # positions 1.25 and 3.75, 30 + 0.25 * 20 = 35 and 70 + 0.75 * 20 = 85.
    tokens = cell(result, LOCOMO, "tokens", ZULU)
    assert (tokens["value"], tokens["low"], tokens["high"]) == pytest.approx((60, 35, 85))
    assert value(result, "tokens", RAW) == pytest.approx(150)
    # Only a and c have an arm right in both repeats and one wrong in both.
    found = result["disagreements"]
    assert found["count"] == 2
    listed = by_question(found["items"])
    assert set(listed) == {"What about a?", "What about c?"}
    assert listed["What about c?"]["answers"] == [
        {
            "arm": ZULU,
            "label": "abstained_ok",
            "key": f"{LOCOMO}-c-i|{ZULU}|{LOCOMO}-c|0",
        },
        {"arm": RAW, "label": "incorrect", "key": f"{LOCOMO}-c-i|{RAW}|{LOCOMO}-c|0"},
    ]


# --- verdicts ---


def comparison(
    a: float, b: float, delta: float, low: float, high: float, **flags: bool
) -> Comparison:
    values = {"better": False, "worse": False} | flags
    return Comparison(
        metric="m",
        a=a,
        b=b,
        delta=delta,
        ci_low=low,
        ci_high=high,
        n_pairs=6,
        benchmarks=[LOCOMO, LME],
        **values,
    )


def test_the_rows_of_a_stored_verdict(trio: Path) -> None:
    # Numbers that nothing in this run could give: they must be the stored ones.
    stored = [
        ("accuracy", "trust", RAW, comparison(0.4444, 0.4126, 0.0318, -0.0104, 0.0537)),
        ("false_statement_rate", "trust", CUR, comparison(0.2, 0.325, -0.125, -0.2, -0.05,
                                                          better=True)),
        ("contradiction_surfacing", "trust", None, None),
        ("agent_tokens_total_median", "secondary", RAW, comparison(1004, 1000, 4, 1, 8.25,
                                                                   worse=True)),
        ("turns_median", "secondary", CUR, None),
    ]  # fmt: skip
    results = [
        MetricResult(
            metric=metric,
            role=role,
            baseline=baseline,
            comparison=one,
            # The benchmarks alone are no rows here.
            by_benchmark={} if one is None else {LOCOMO: comparison(1, 0, 1, 1, 1)},
        )
        for metric, role, baseline, one in stored
    ]
    reasons = ["turns_median was not measured", "something else"]
    verdict = Verdict(arm=ZULU, outcome="LOSS", results=results, reasons=reasons)
    with ResultStore(trio) as store:
        store.set_verdicts([(ZULU, "LOSS", verdict.model_dump_json())])

    (found,) = read(trio)["verdicts"]

    assert set(found) == {"arm", "outcome", "reasons", "rows", "level"}
    # The rows say what there is to say of one metric.
    assert (found["arm"], found["outcome"], found["reasons"]) == (ZULU, "LOSS", ["something else"])
    rows = found["rows"]
    assert [row["metric"] for row in rows] == [
        "accuracy",
        "false_statement_rate",
        "contradiction_surfacing",
        "tokens",
        "turns",
    ]
    names = {"metric", "value", "base", "base_arm", "difference", "low", "high", "better", "worse"}
    assert all(set(row) == names for row in rows)

    def numbers(row: dict[str, Any]) -> list[Any]:
        return [row[name] for name in ("value", "base", "difference", "low", "high")]

    accuracy, false, conflicts, tokens, turns = rows
    assert numbers(accuracy) == pytest.approx([0.4444, 0.4126, 0.0318, -0.0104, 0.0537])
    assert (accuracy["base_arm"], accuracy["better"], accuracy["worse"]) == (RAW, False, False)
    assert numbers(false) == pytest.approx([0.2, 0.325, -0.125, -0.2, -0.05])
    assert (false["base_arm"], false["better"], false["worse"]) == (CUR, True, False)
    assert numbers(tokens) == pytest.approx([1004, 1000, 4, 1, 8.25])
    assert (tokens["base_arm"], tokens["better"], tokens["worse"]) == (RAW, False, True)
    for row, baseline in ((conflicts, None), (turns, CUR)):
        assert numbers(row) == [None] * 5
        assert row["base_arm"] == baseline
        assert not row["better"] and not row["worse"]


def test_the_rows_agree_with_the_verdict_panel(
    trio: Path, parse_html: Callable[[str], Any]
) -> None:
    from memh.report.panels import verdict as panel

    with ResultStore(trio) as store:
        store.set_judge_validations([validation(LOCOMO), validation(LME)])
        (decided,) = decide(store, trio_config())
        page = parse_html(panel.render(store, context(store, trio)))

    (found,) = read(trio)["verdicts"]

    assert (found["arm"], found["outcome"]) == (ZULU, decided.outcome)
    about_a_metric = tuple(f"{result.metric} " for result in decided.results)
    assert found["reasons"] == [
        reason for reason in decided.reasons if not reason.startswith(about_a_metric)
    ]
    shown = [
        row
        for row in page.one("table").records()
        # A metric that was not measured has one row without a benchmark.
        if row["Benchmark"] == "all, equal weight" or row["Result"] == "not measured"
    ]
    assert len(found["rows"]) == len(shown) == len(decided.results) == 5
    for row, cells in zip(found["rows"], shown, strict=True):
        share = cells["Role"] == "trust"
        show = percent if share else number
        assert show(row["value"]) == cells[ZULU]
        assert show(row["base"]) == cells["Baseline value"]
        assert row["base_arm"] == cells["Baseline"]
        assert bool(row["better"]) == (cells["Result"] == "better")
        assert bool(row["worse"]) == (cells["Result"] == "worse")
    for row, result in zip(found["rows"], decided.results, strict=True):
        assert result.comparison is not None
        assert (row["difference"], row["low"], row["high"]) == pytest.approx(
            (result.comparison.delta, result.comparison.ci_low, result.comparison.ci_high)
        )


def fill_for_verdict(
    store: ResultStore, *, zulu_wrong: bool = False, raw_wrong: bool = False, raw_more: int = 0
) -> None:
    """20 locomo probes of both arms; `wrong` makes every second answer of an arm false.

    A `wrong` arm also reads 100 tokens and takes 4 turns, the other 10 tokens and 1 turn.
    The raw folder alone answers `raw_more` further probes.
    """
    for index in range(20 + raw_more):
        name = f"p{index:02}"
        add_probe(store, LOCOMO, name)
        for arm, wrong in ((ZULU, zulu_wrong), (RAW, raw_wrong)):
            if arm == ZULU and index >= 20:
                continue
            label = "incorrect" if wrong and index % 2 else "correct"
            tokens, turns = (100, 4) if wrong else (10, 1)
            add_try(store, LOCOMO, name, arm, label, tokens=tokens, turns=turns)


MISSING = f"2 probes of {RAW} have no answer from {ZULU}"


@pytest.mark.parametrize(
    ("made", "status", "alpha", "level", "outcome", "kept"),
    [
        ({"raw_wrong": True}, "passed", 0.05, 0.95, "WIN", []),
        ({"zulu_wrong": True, "raw_more": 2}, "passed", 0.07, 0.93, "LOSS", [MISSING]),
        (
            {"raw_more": 2},
            "passed",
            0.1,
            0.9,
            "INCONCLUSIVE",
            [
                "no trust metric is significantly better",
                "no secondary metric is significantly better",
                MISSING,
            ],
        ),
        (
            {"raw_wrong": True},
            "failed",
            0.01,
            0.99,
            "WITHHELD",
            ["judge not validated for locomo: too lenient"],
        ),
    ],
    ids=["win", "loss", "inconclusive", "withheld"],
)
def test_a_verdict_leaves_out_the_reasons_that_its_rows_give(
    tmp_path: Path,
    made: dict[str, Any],
    status: str,
    alpha: float,
    level: float,
    outcome: str,
    kept: list[str],
) -> None:
    goalpost = config().goalpost.model_copy(update={"alpha": alpha})
    settings = config(benchmarks=[LOCOMO], goalpost=goalpost)
    run_dir = create(tmp_path / "decided", settings)
    with ResultStore(run_dir) as store:
        fill_for_verdict(store, **made)
        reason = "too lenient" if status == "failed" else ""
        store.set_judge_validations([validation(LOCOMO, status, reason=reason)])
        (decided,) = decide(store, settings)
    # No probe has a conflict, so one metric is never measured.
    assert decided.outcome == outcome
    assert "contradiction_surfacing was not measured" in decided.reasons

    (found,) = read(run_dir)["verdicts"]

    assert (found["outcome"], found["reasons"], found["level"]) == (outcome, kept, level)
    assert [row["value"] is None for row in found["rows"]] == [False, False, True, False, False]
    # What the store holds stays whole.
    with ResultStore(run_dir) as store:
        ((_, _, detail),) = store.verdicts()
    assert Verdict.model_validate_json(detail).reasons == decided.reasons


# --- the judge ---


def test_the_validations_of_the_judge(trio: Path) -> None:
    with ResultStore(trio) as store:
        store.set_judge_validations(
            [
                validation(LME, "passed", n_gold=20),
                validation(
                    LOCOMO,
                    "failed",
                    reason="too lenient",
                    n_near_miss=20,
                    false_accepts=3,
                    n_gold=40,
                    false_rejects=1,
                ),
            ]
        )

    first, second = read(trio)["judge"]

    # 3 of 20 near misses accepted, 1 of 40 gold answers rejected.
    assert first == {
        "benchmark": LOCOMO,
        "status": "failed",
        "false_accept": pytest.approx(0.15),
        "false_reject": pytest.approx(0.025),
        "reason": "too lenient",
    }
    assert set(second) == set(first)
    assert (second["benchmark"], second["status"]) == (LME, "passed")
    # Without any near miss there is no rate.
    assert (second["false_accept"], second["false_reject"]) == (None, 0.0)
    assert second["reason"] in (None, "")


# --- arms, benchmarks, errors and notes ---


def test_only_arms_and_benchmarks_with_data_in_config_order(tmp_path: Path) -> None:
    arms = [FOLDER_CUR, NoneArm(type="none"), external("yankee-mem"), FOLDER_RAW]
    benchmarks = [LME, "memtrack", LOCOMO, "triggerbench"]
    run_dir = create(
        tmp_path / "some",
        config(arms, benchmarks),
        notes={LOCOMO: ["second note", "third note"], LME: ["first note"]},
    )
    with ResultStore(run_dir) as store:
        for name in ("a", "b", "c"):
            add_probe(store, LOCOMO, name)
        add_probe(store, LME, "d")
        add_probe(store, "memtrack", "n", protocol="native")
        for name, arm in [("a", RAW), ("b", RAW), ("b", CUR), ("c", CUR)]:
            add_try(store, LOCOMO, name, arm)
        add_try(store, LME, "d", "yankee-mem")
        add_try(store, "memtrack", "n", RAW)
        # Two failed exam attempts, and one of the time to availability that does not count.
        add_try(store, LME, "d", RAW, error="timeout")
        add_try(store, LME, "d", CUR, error="broken")
        add_try(store, LOCOMO, "a", CUR, offset=0, error="late")

    result = read(run_dir)

    assert result["arms"] == [CUR, "yankee-mem", RAW]
    assert result["external"] == ["yankee-mem"]
    assert result["benchmarks"] == [
        {"id": LME, "name": "LongMemEval", "unit": "questions", "questions": 1},
        {"id": LOCOMO, "name": "LoCoMo", "unit": "questions", "questions": 3},
    ]
    assert result["run"]["errors"] == 2
    assert sorted(result["run"]["notes"]) == ["first note", "second note", "third note"]


# --- size, state and time ---


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        (("small", "small"), "small"),
        (("full", "full"), "full"),
        (("small", "medium"), "mixed"),
        (("large", None), "mixed"),
        ((None, None), None),
    ],
)
def test_the_size_of_a_run_without_events(
    tmp_path: Path, sizes: tuple[str | None, str | None], expected: str | None
) -> None:
    benchmarks = {
        name: {} if size is None else {"size": size}
        for name, size in zip((LOCOMO, LME), sizes, strict=True)
    }
    run_dir = create(tmp_path / "sized", config(benchmarks=benchmarks))

    run = read(run_dir)["run"]

    assert (run["size"], run["state"], run["took_s"]) == (expected, None, None)


def write_events(run_dir: Path, *events: tuple[float, str, dict[str, Any]]) -> None:
    """Events at seconds after the run was created."""
    now = [CREATED]
    with EventLog(run_dir, now=lambda: now[0]) as log:
        for seconds, kind, fields in events:
            now[0] = CREATED + timedelta(seconds=seconds)
            log.write(kind, **fields)


def started(run_dir: Path, *, resumed: bool = False, size: str = "small") -> dict[str, Any]:
    """The event of a start whose plan has locomo only."""
    return {
        "run_id": run_dir.name,
        "run_name": "Nightly zeta",
        "resumed": resumed,
        "judging": "after",
        "repeats": 1,
        "concurrency": 1,
        "agent": "agent-model-x1",
        "judge": JUDGE,
        "arms": [RAW],
        "sizes": {LOCOMO: size},
        "instances": [
            {
                "benchmark": LOCOMO,
                "instance": "conv-1",
                "protocol": "trust",
                "sources": 0,
                "probes": [["p1", "temporal"]],
            }
        ],
        "jobs": [[0, RAW, False]],
    }


def ended(outcome: str) -> dict[str, Any]:
    return {"outcome": outcome, "errors": 0, "message": None}


def test_the_state_and_the_time_of_a_finished_run(tmp_path: Path) -> None:
    run_dir = create(tmp_path / "done", config(benchmarks={LOCOMO: {"size": "small"}}))
    write_events(
        run_dir,
        (0, "run_started", started(run_dir)),
        (1, "phase", {"name": "answer"}),
        (3725.5, "run_finished", ended("finished")),
    )

    run = read(run_dir)["run"]

    assert (run["state"], run["size"], run["took_s"]) == ("finished", "small", 3725.5)
    moment = datetime.fromisoformat(run["started"])
    assert moment.utcoffset() == timedelta(0)
    assert moment == CREATED


def test_a_run_that_was_killed_has_stopped(tmp_path: Path) -> None:
    run_dir = create(tmp_path / "killed", config(benchmarks=[LOCOMO]))
    write_events(
        run_dir,
        (0, "run_started", started(run_dir)),
        (42, "phase", {"name": "answer"}),
    )

    run = read(run_dir)["run"]

    assert (run["state"], run["took_s"]) == ("stopped", 42)


def test_after_a_resume_the_size_comes_from_the_configuration(tmp_path: Path) -> None:
    benchmarks = {LOCOMO: {"size": "small"}, LME: {"size": "medium"}}
    run_dir = create(tmp_path / "resumed", config(benchmarks=benchmarks))
    write_events(
        run_dir,
        (0, "run_started", started(run_dir)),
        (100, "run_finished", ended("stopped")),
        (1000, "run_started", started(run_dir, resumed=True)),
        (1050, "run_finished", ended("finished")),
    )

    run = read(run_dir)["run"]

    # The pause does not count: 100 + 50 seconds.
    assert (run["state"], run["took_s"], run["size"]) == ("finished", 150, "mixed")


@pytest.mark.parametrize(
    ("answered", "outcome"),
    [(1, "stopped"), (3, "stopped"), (4, "finished")],
    ids=["stopped early", "stopped late", "finished"],
)
def test_the_share_of_a_run_is_that_of_the_live_view(
    tmp_path: Path, answered: int, outcome: str
) -> None:
    from memh.timing import Timings
    from memh.ui.live import LiveRun

    run_dir = create(tmp_path / "shared", config(benchmarks={LOCOMO: {"size": "small"}}))
    start = started(run_dir)
    start["instances"][0]["probes"] = [[f"p{index}", "temporal"] for index in range(4)]
    events: list[tuple[float, str, dict[str, Any]]] = [(0, "run_started", start)]
    for index in range(answered):
        unit = {"benchmark": LOCOMO, "instance": "conv-1", "arm": RAW, "probe": f"p{index}"}
        unit["repeat"] = 0
        result = {"tokens": 10, "turns": 1, "seconds": 2.0, "error": False}
        events.append((10 * index + 1, "answer_started", unit))
        events.append((10 * index + 3, "answered", unit | result))
    events.append((60, "run_finished", ended(outcome)))
    write_events(run_dir, *events)
    live = LiveRun(run_dir, Timings.load(run_dir.parent))
    live.refresh()
    state = live.state()
    assert state is not None
    expected = state["run"]["share"]

    run = read(run_dir)["run"]

    assert run["state"] == outcome
    assert run["share"] == pytest.approx(expected)
    if outcome == "finished":
        assert run["share"] == 1
    else:
        assert 0 < run["share"] < 1


@pytest.mark.parametrize(
    ("mine", "its", "expected"),
    [
        pytest.param(
            {LOCOMO: "medium", LME: "medium", "memtrack": "medium"},
            {LOCOMO: "large", LME: "large", "memtrack": "large", PMB: "small"},
            ["Size: medium, compared with large"],
            id="all alike",
        ),
        pytest.param(
            {LOCOMO: "small", LME: "medium"},
            {LOCOMO: "large", LME: "large"},
            ["Size of locomo: small, compared with large",
             "Size of longmemeval: medium, compared with large"],
            id="other pairs",
        ),
        pytest.param(
            {LOCOMO: "medium", LME: "medium", "memtrack": "large"},
            {LOCOMO: "large", LME: "large", "memtrack": "large"},
            ["Size of locomo: medium, compared with large",
             "Size of longmemeval: medium, compared with large"],
            id="one equal",
        ),
        pytest.param(
            {LOCOMO: "medium", LME: "medium"},
            {LOCOMO: "large", PMB: "large"},
            ["Size of locomo: medium, compared with large"],
            id="one in common",
        ),
    ],
)  # fmt: skip
def test_one_entry_for_the_size_if_all_differ_alike(
    tmp_path: Path, mine: dict[str, str], its: dict[str, str], expected: list[str]
) -> None:
    runs = [
        create(
            tmp_path / name,
            config(benchmarks={one: {"size": size} for one, size in sizes.items()}),
        )
        for name, sizes in (("this-run", mine), ("other-run", its))
    ]

    found = read(*runs)["compare"]["differences"]

    assert [text for text in found if text.startswith("Size")] == expected


# --- no judge, one arm, no data ---


def assert_no_labels(result: dict[str, Any], arms: Sequence[str]) -> None:
    assert result["run"]["judging"] is None
    assert result["disagreements"] == {"count": 0, "items": []}
    assert result["verdicts"] == []
    for arm in arms:
        for metric in SHARES:
            assert value(result, metric, arm) is None, (metric, arm)
    for one in result["matrix"]:
        if one["metric"] == "accuracy":
            assert (one["value"], one["low"], one["high"]) == (None, None, None)
    for benchmark in result["types"]:
        for row in benchmark["rows"]:
            assert all(found is None for found in row["values"].values())
    for one in result["judge"]:
        assert (one["status"], one["false_accept"], one["false_reject"]) == (None, None, None)


@pytest.mark.parametrize("arms", [[FOLDER_RAW], [external(ZULU), FOLDER_RAW]], ids=["one", "two"])
def test_a_run_without_a_judge(tmp_path: Path, arms: list[Arm]) -> None:
    run_dir = create(tmp_path / "unjudged", config(arms, [LOCOMO], judging="during"))
    names = [ZULU, RAW][-len(arms) :]
    with ResultStore(run_dir) as store:
        add_probe(store, LOCOMO, "a")
        add_probe(store, LOCOMO, "b")
        for arm in names:
            add_try(store, LOCOMO, "a", arm, None, tokens=20, turns=2)
            add_try(store, LOCOMO, "b", arm, None, tokens=40, turns=4)

    result = read(run_dir)

    assert_no_labels(result, names)
    assert result["arms"] == names
    assert result["benchmarks"][0]["questions"] == 2
    for arm in names:
        assert value(result, "tokens", arm) == 30
        assert value(result, "turns", arm) == 3
        assert cell(result, LOCOMO, "tokens", arm)["value"] == 30


def test_a_judged_run_with_a_single_arm(tmp_path: Path) -> None:
    run_dir = create(tmp_path / "alone", config([FOLDER_RAW], [LOCOMO], judging="during"))
    with ResultStore(run_dir) as store:
        for name, label in [("a", "correct"), ("b", "incorrect"), ("c", "incorrect")]:
            add_probe(store, LOCOMO, name)
            add_try(store, LOCOMO, name, RAW, label)

    result = read(run_dir)

    assert result["run"]["judging"] == "during"
    assert result["arms"] == [RAW]
    assert result["external"] == []
    assert result["verdicts"] == []
    assert result["disagreements"] == {"count": 0, "items": []}
    assert value(result, "accuracy", RAW) == pytest.approx(1 / 3)


def test_a_run_without_any_answer(tmp_path: Path) -> None:
    run_dir = create(tmp_path / "empty", config())

    result = read(run_dir)

    assert result["arms"] == []
    assert result["benchmarks"] == []
    assert result["verdicts"] == []
    assert result["matrix"] == []
    assert result["disagreements"] == {"count": 0, "items": []}
    assert result["run"]["judging"] is None
    assert result["run"]["errors"] == 0


# --- a benchmark scored by its environment ---


def add_day(
    store: ResultStore, name: str, arm: str, tp: int, fp: int, fn: int, tokens: int
) -> None:
    attempt = Attempt(
        probe_id=f"{PMB}-{name}",
        instance_id=f"{PMB}-{name}-i",
        benchmark=PMB,
        arm=arm,
        repeat=0,
        seed=1,
        tokens_in=tokens - 3,
        tokens_out=3,
        turns=5,
    )
    scores = {"tp": float(tp), "fp": float(fp), "fn": float(fn)}
    store.add_units([UnitRecord(attempt, scores, (), (), ())])


def fill_days(store: ResultStore) -> None:
    for name, tp, fp, fn, tokens in [("day1", 3, 1, 0, 100), ("day2", 1, 1, 2, 300)]:
        add_probe(store, PMB, name, "day")
        add_day(store, name, RAW, tp, fp, fn, tokens)


def test_an_environment_benchmark_alone(tmp_path: Path) -> None:
    run_dir = create(tmp_path / "days", config([FOLDER_RAW], [PMB]))
    with ResultStore(run_dir) as store:
        fill_days(store)

    result = read(run_dir)

    assert result["benchmarks"] == [{"id": PMB, "name": "PM-Bench", "unit": "days", "questions": 2}]
    # Set F1: 6 of 7 on the first day, 2 of 5 on the second: (6 + 2) / (7 + 5).
    assert value(result, "accuracy", RAW) == pytest.approx(2 / 3)
    # Wrong choices: 1 of 4 and 1 of 2.
    assert value(result, "false_statement_rate", RAW) == pytest.approx(1 / 3)
    assert value(result, "tokens", RAW) == 200
    (row,) = types_of(result, PMB)
    assert (row["name"], row["n"]) == ("Days", 2)
    assert row["values"] == {RAW: pytest.approx(2 / 3)}
    (judge,) = result["judge"]
    assert (judge["benchmark"], judge["status"]) == (PMB, "by_rule")
    assert (judge["false_accept"], judge["false_reject"]) == (None, None)
    assert result["run"]["judging"] is None
    assert result["disagreements"] == {"count": 0, "items": []}


def test_a_stored_check_that_was_not_run_is_still_by_rule(tmp_path: Path) -> None:
    run_dir = create(tmp_path / "unchecked", config([FOLDER_RAW], [PMB]))
    with ResultStore(run_dir) as store:
        fill_days(store)
        store.set_judge_validations([validation(PMB, "not_run", reason="nothing to judge")])

    (judge,) = read(run_dir)["judge"]

    assert (judge["benchmark"], judge["status"]) == (PMB, "by_rule")
    assert (judge["false_accept"], judge["false_reject"]) == (None, None)


def test_an_environment_benchmark_beside_a_judged_one(tmp_path: Path) -> None:
    run_dir = create(tmp_path / "both", config([FOLDER_RAW], [PMB, LOCOMO]))
    with ResultStore(run_dir) as store:
        fill_days(store)
        add_probe(store, LOCOMO, "a")
        add_try(store, LOCOMO, "a", RAW, "correct", tokens=40)
        store.set_judge_validations([validation(LOCOMO)])

    result = read(run_dir)

    assert [one["id"] for one in result["benchmarks"]] == [PMB, LOCOMO]
    # The benchmarks weigh the same: (2/3 + 1) / 2 and (200 + 40) / 2.
    assert value(result, "accuracy", RAW) == pytest.approx(5 / 6)
    assert value(result, "tokens", RAW) == pytest.approx(120)
    assert [(one["benchmark"], one["status"]) for one in result["judge"]] == [
        (PMB, "by_rule"),
        (LOCOMO, "passed"),
    ]


# --- comparing two runs ---


def two_runs(tmp_path: Path) -> tuple[Path, Path]:
    this = create(tmp_path / "this-run", config(benchmarks=[LOCOMO]))
    other = create(
        tmp_path / "other-run",
        config([external("yankee-mem"), FOLDER_RAW], [LOCOMO], run_name="Older yankee"),
    )
    for run_dir, system, raw_labels in [
        (this, ZULU, ["correct", "incorrect", "incorrect", "incorrect"]),
        (other, "yankee-mem", ["correct", "correct", "correct", "incorrect"]),
    ]:
        with ResultStore(run_dir) as store:
            for index, label in enumerate(raw_labels):
                name = f"p{index}"
                add_probe(store, LOCOMO, name)
                add_try(store, LOCOMO, name, system, "correct")
                add_try(store, LOCOMO, name, RAW, label, tokens=10 * raw_labels.count("correct"))
    return this, other


def test_a_compared_run_with_other_arms(tmp_path: Path) -> None:
    this, other = two_runs(tmp_path)
    alone = read(other)

    result = read(this, other)

    compared = result["compare"]
    assert set(compared) == {"run", "name", "numbers", "differences"}
    assert (compared["run"], compared["name"]) == ("other-run", "Older yankee")
    assert result["arms"] == [ZULU, RAW]
    assert value(result, "accuracy", RAW) == pytest.approx(0.25)
    for by_arm in compared["numbers"].values():
        assert set(by_arm) <= {RAW}
    assert value(compared, "accuracy", RAW) == pytest.approx(0.75)
    assert value(compared, "tokens", RAW) == 30
    for metric in ("accuracy", "false_statement_rate", "tokens", "turns"):
        assert compared["numbers"][metric][RAW] == alone["numbers"][metric][RAW], metric


def test_summary_takes_an_open_store_and_its_context(tmp_path: Path) -> None:
    from memh.report.summary import summary

    this, other = two_runs(tmp_path)

    with ResultStore(this) as store, ResultStore(other) as other_store:
        ctx = context(store, this)
        alone = checked(summary(store, ctx))
        both = checked(
            summary(store, replace(ctx, compare=OtherRun(other_store, context(other_store, other))))
        )

    assert alone == read(this)
    assert both == read(this, other)
    assert alone["compare"] is None and both["compare"] is not None


def test_the_differences_in_the_settings(tmp_path: Path) -> None:
    this = create(
        tmp_path / "this-run",
        config(benchmarks={LOCOMO: {"size": "small"}, LME: {"size": "medium"}}),
    )
    other = create(
        tmp_path / "other-run",
        config(
            benchmarks={"memtrack": {}, LOCOMO: {"size": "full"}},
            seed=8642,
            repeats=3,
            context_reset="none",
        ),
        harness_version="1.2.3-older",
    )

    found = read(this, other)["compare"]["differences"]

    # In the order of the compare panel.
    assert found == [
        "Harness version: 9.8.7-test, compared with 1.2.3-older",
        "Repeats: 1, compared with 3",
        "Seed: 7, compared with 8642",
        "Context reset: session, compared with none",
        "Benchmarks: locomo, longmemeval, compared with memtrack, locomo",
        "Size of locomo: small, compared with full",
    ]


def test_other_datasets_are_among_the_differences(tmp_path: Path) -> None:
    this = create(tmp_path / "this-run", config(), dataset_hashes={"locomo/data.json": "1" * 64})
    other = create(tmp_path / "other-run", config(), dataset_hashes={"locomo/data.json": "2" * 64})

    (entry,) = read(this, other)["compare"]["differences"]

    # The panel lists the datasets by name; their wording here is left open.
    assert "locomo/data.json" in entry


def test_only_files_that_both_runs_used_are_datasets_with_other_content(tmp_path: Path) -> None:
    mine = {"locomo/data.json": "1" * 64, "locomo/same.json": "3" * 64, "lme/mine.json": "4" * 64}
    its = {"locomo/data.json": "2" * 64, "locomo/same.json": "3" * 64, "mt/theirs.json": "5" * 64}
    this = create(tmp_path / "this-run", config(), dataset_hashes=mine)
    other = create(tmp_path / "other-run", config(), dataset_hashes=its)

    (entry,) = read(this, other)["compare"]["differences"]

    assert "locomo/data.json" in entry
    for name in ("locomo/same.json", "lme/mine.json", "mt/theirs.json"):
        assert name not in entry


@pytest.mark.parametrize(
    ("mine", "its"),
    [
        ({"locomo/a.json": "1" * 64}, {"locomo/b.json": "1" * 64}),
        ({"locomo/a.json": "1" * 64, "mt/b.json": "2" * 64}, {"locomo/a.json": "1" * 64}),
        ({}, {"locomo/a.json": "1" * 64}),
    ],
    ids=["nothing shared", "one more here", "none here"],
)
def test_files_of_one_run_only_are_no_difference(
    mine: dict[str, str], its: dict[str, str], tmp_path: Path
) -> None:
    this = create(tmp_path / "this-run", config(), dataset_hashes=mine)
    other = create(tmp_path / "other-run", config(), dataset_hashes=its)

    assert read(this, other)["compare"]["differences"] == []


def test_runs_with_the_same_settings_have_no_differences(tmp_path: Path) -> None:
    this, other = two_runs(tmp_path)  # other arms and another name, which are no settings

    assert read(this, other)["compare"]["differences"] == []


# --- the tables of the report ---

PAGE = """<!doctype html>
<html><body>
<section id="zeta"><h2>Zeta</h2>
<table><caption>First &amp; foremost</caption>
<tr><th>Arm</th><th>Accuracy</th></tr>
<tr><td>zulu-mem</td><td class="small">44.4% (40.1 to 48.2), n 37</td></tr>
</table>
<p>not a cell</p>
<table><caption>Second</caption><tr><td>–</td><td>&lt;b&gt;</td></tr></table>
</section>
<script>const x = "<table><tr><td>no</td></tr></table>";</script>
<section id="alpha"><table><caption>Third</caption><tr><th>n</th></tr><tr><td>7</td></tr></table>
</section>
</body></html>
"""


def test_the_tables_are_those_of_the_report_file(trio: Path) -> None:
    (trio / "report.html").write_text(PAGE, encoding="utf-8")

    result = read(trio)

    assert result["tables"] == [
        {
            "section": "zeta",
            "caption": "First & foremost",
            "rows": [["Arm", "Accuracy"], ["zulu-mem", "44.4% (40.1 to 48.2), n 37"]],
        },
        {"section": "zeta", "caption": "Second", "rows": [["–", "<b>"]]},
        {"section": "alpha", "caption": "Third", "rows": [["n"], ["7"]]},
    ]
    assert (trio / "report.html").read_text(encoding="utf-8") == PAGE


def test_nothing_is_built(trio: Path) -> None:
    assert read(trio)["tables"] is None

    assert not (trio / "report.html").exists()
    assert not (trio / "exports").exists()


# --- missing results ---


def test_a_directory_without_results(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        from_folder(tmp_path / "nowhere")

    assert not (tmp_path / "nowhere").exists()


def test_a_store_without_a_run(tmp_path: Path) -> None:
    with ResultStore(tmp_path / "blank"):
        pass

    with pytest.raises(ValueError, match="no run"):
        from_folder(tmp_path / "blank")


def test_a_compared_directory_without_results(trio: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        from_folder(trio, tmp_path / "nowhere")

    assert not (tmp_path / "nowhere").exists()
