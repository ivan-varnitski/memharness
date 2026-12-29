"""Tests for the panel of native scores."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.config import FolderArm, RunConfig
from memh.report.context import SMALL_N, ReportContext, interval_level
from memh.schema import Answer, Judgment, NativeScore, Probe
from memh.scoring.intervals import estimates
from memh.scoring.table import Cell, ProbeRow
from memh.store import Attempt, ResultStore, ToolCallRow, UnitKey, UnitRecord

ZULU, RAW = "zulu-mem", "folder-raw"
LME, LOCOMO, PM = "longmemeval", "locomo", "pmbench"
DASH = "–"  # an en dash
NO = (DASH, False)

LABEL = {
    LME: (
        "Native protocol: published judge prompts. Comparable with published numbers only if the "
        "judge is the published one, GPT-4o."
    ),
    "retrieval": (
        "Native protocol, computed from what the agent retrieved in all its searches, where the "
        "published numbers rank the results of one search."
    ),
    LOCOMO: (
        "Native protocol as evaluated by Mem0: published judge prompt, without the adversarial "
        "category. Comparable with published numbers only if the agent and the judge are the "
        "published ones, GPT-4o mini."
    ),
    PM: (
        "Reimplementation of the released environment and scorer. Our agent keeps its context for "
        "a simulated day only, unless the run is configured otherwise."
    ),
    "triggerbench": (
        "Trust protocol: the judge of this harness decides, not the published one. Not comparable "
        "with published numbers."
    ),
    "custom": "A metric of this harness. There are no published numbers.",
}


@pytest.fixture
def make_config(config_of: Callable[..., RunConfig]) -> Callable[..., RunConfig]:
    """A config with alpha 0.2, so that an interval at the default level would show."""

    def make(*benchmarks: str, **changes: Any) -> RunConfig:
        config = config_of(benchmarks, **changes)
        goalpost = config.goalpost.model_copy(update={"alpha": 0.2})
        return config.model_copy(update={"goalpost": goalpost})

    return make


def context(config: RunConfig) -> ReportContext:
    return ReportContext(
        run_id="zeta-20260301T120005",
        created_at=datetime(2026, 3, 1, 12, 0, 5),
        harness_version="9.8.7-test",
        git_commit=None,
        dataset_hashes={},
        config=config,
        notes={},
        run_dir=Path("unused-run"),
    )


def render(run_dir: Path, config: RunConfig) -> Markup:
    from memh.report.panels import native

    with ResultStore(run_dir) as store:
        rendered = native.render(store, context(config))
    assert isinstance(rendered, Markup)
    return rendered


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
) -> UnitKey:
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
        answer=None if error else Answer(status="answered", answer=answer, confidence=0.5),
        retrieved_source_ids=retrieved,
        error=error,
    )
    store.add_attempt(made)
    if label is not None:
        judgment = Judgment(label=label, rationale="why", method="llm")  # type: ignore[arg-type]
        store.add_judgment(made.key(), "judge-model-y2", judgment)
    return made.key()


def score(
    store: ResultStore,
    key: UnitKey,
    values: Mapping[str, float],
    judge: str = "judge-model-y2",
    prompt: str | None = "h",
) -> None:
    store.set_native_scores(key, judge, NativeScore(values=dict(values), prompt_hash=prompt))


def expected(
    benchmark: str,
    probes: Mapping[str, Mapping[str, tuple[float, float]]],
    metric: str,
    *,
    alpha: float = 0.2,
) -> tuple[str, bool]:
    """The cell for these (num, den) pairs by probe name, as `estimates` gives it."""
    rows = [
        ProbeRow(
            benchmark,
            f"{benchmark}-{name}",
            f"{benchmark}-{name}-i",
            "single",
            (),
            {key: Cell(*pair) for key, pair in found.items()},
        )
        for name, found in probes.items()
    ]
    estimate = estimates(rows, [metric], alpha=alpha, seed=424242)[metric]
    assert estimate is not None
    low, high = f"{estimate.low * 100:.1f}", f"{estimate.high * 100:.1f}"
    text = f"{estimate.value * 100:.1f}% ({low} to {high}), n {estimate.n}"
    return (text, estimate.n < 30)


def texts(table: list[list[tuple[str, bool]]]) -> list[list[str]]:
    return [[text for text, _ in row] for row in table]


def paragraphs_around(section: Any) -> list[tuple[str, str, list[str]]]:
    """For each table: its caption, the paragraph above it and the paragraphs up to the next."""
    order = list(section.walk())
    places = [index for index, node in enumerate(order) if node.tag == "table"]
    found = []
    for number, place in enumerate(places):
        before = place - 1
        while order[before].tag == "div":
            before -= 1
        above = [node for node in order[:place] if node.tag == "p"][-1]
        # Nothing but wrappers stands between the label and its table.
        assert all(
            node.tag == "div" or node in list(above.walk())
            for node in order[order.index(above) : place]
        )
        end = places[number + 1] if number + 1 < len(places) else len(order)
        below = [node.text for node in order[place:end] if node.tag == "p"]
        found.append((order[place].one("caption").text, above.text, below))
    return found


def judge_lines(paragraphs: list[str]) -> list[str]:
    return [text for text in paragraphs if text.startswith("Judge:")]


def test_the_score_tables_with_cells_labels_judges_and_unscored_attempts(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    read_report: Callable[[Path], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config(LOCOMO, LME)  # not the order of NATIVE_TABLES
    run_dir = new_run(config)
    j_values = [1, 1, 0, 1, 0, 1, 1]
    with ResultStore(run_dir) as store:
        for index, value in enumerate(j_values):
            key = attempt(store, LOCOMO, f"q{index}")
            score(store, key, {"j": value, "f1": index / 8}, "judge-z <b>")
        # The other arm has token F1 only, which needed no model.
        score(store, attempt(store, LOCOMO, "q0", RAW), {"f1": 0.5}, "rule-only", None)
        score(store, attempt(store, LOCOMO, "q1", RAW), {"f1": 0.0}, "rule-only", None)
        # Zulu is not scored three times: no score, a failed judge, a second repeat without.
        attempt(store, LOCOMO, "u1")
        broken = attempt(store, LOCOMO, "u2")
        store.set_native_scores(broken, "broken-judge", None, error="JudgeError: x")
        attempt(store, LOCOMO, "q0", repeat=1)
        # These are no finished exam attempts of native instances.
        attempt(store, LOCOMO, "u3", error="ModelError: x")
        attempt(store, LOCOMO, "u4", error="planned")
        score(store, attempt(store, LOCOMO, "q0", offset=5), {"j": 0.0}, "tta-judge")
        attempt(store, LOCOMO, "q1", offset=5)
        score(store, attempt(store, LOCOMO, "t1", protocol="trust"), {"j": 0.0}, "trust-judge")
        attempt(store, LOCOMO, "t2", protocol="trust")
        # LongMemEval, with two judges.
        score(store, attempt(store, LME, "a"), {"accuracy": 1.0}, "judge-b")
        score(store, attempt(store, LME, "b"), {"accuracy": 0.0}, "judge-b")
        score(store, attempt(store, LME, "a", RAW), {"accuracy": 1.0}, "judge-a")

    page = read_report(run_dir)

    section = page.by_id("native")
    assert section.tag == "section"
    found = tables_of(section)
    assert list(found) == [f"{LOCOMO}: Native scores", f"{LME}: Native scores"]

    locomo = found[f"{LOCOMO}: Native scores"]
    assert texts(locomo)[0] == ["Arm", "J score", "Token F1", "Not scored"]
    zulu = {f"q{i}": {"j": (v, 1), "f1": (i / 8, 1)} for i, v in enumerate(j_values)}
    raw = {"q0": {"f1": (0.5, 1)}, "q1": {"f1": (0.0, 1)}}
    assert locomo[1] == [
        (ZULU, False),
        expected(LOCOMO, zulu, "j"),
        expected(LOCOMO, zulu, "f1"),
        ("3", False),
    ]
    assert locomo[2] == [(RAW, False), NO, expected(LOCOMO, raw, "f1"), ("0", False)]
    # The run's alpha is used, not the default: otherwise this test would say nothing.
    assert expected(LOCOMO, zulu, "f1") != expected(LOCOMO, zulu, "f1", alpha=0.05)
    assert locomo[1][1][0].startswith("71.4% (")  # 5 of 7
    assert locomo[1][2][0].startswith("37.5% (")  # the mean of 0/8 to 6/8 is 3/8

    lme = found[f"{LME}: Native scores"]
    assert texts(lme)[0] == ["Arm", "Accuracy", "Not scored"]
    half = {"a": {"accuracy": (1, 1)}, "b": {"accuracy": (0, 1)}}
    assert lme[1][1] == expected(LME, half, "accuracy")
    assert texts(lme)[2] == [RAW, "100.0% (100.0 to 100.0), n 1", "0"]

    around = paragraphs_around(section)
    assert [(caption, label) for caption, label, _ in around] == [
        (f"{LOCOMO}: Native scores", LABEL[LOCOMO]),
        (f"{LME}: Native scores", LABEL[LME]),
    ]
    assert judge_lines(around[0][2]) == ["Judge: judge-z <b>"]
    assert judge_lines(around[1][2]) == ["Judge: judge-a, judge-b"]
    for name in ("rule-only", "broken-judge", "tta-judge", "trust-judge"):
        assert name not in section.text, name
    assert section.all("b") == []


def test_a_table_with_only_unscored_attempts_is_shown_without_a_judge(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config(LME)
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        attempt(store, LME, "a")
        attempt(store, LME, "a", repeat=1)
        attempt(store, LME, "b", RAW, error="ModelError: x")

    section = parse_html(render(run_dir, config)).by_id("native")

    found = tables_of(section)
    assert list(found) == [f"{LME}: Native scores"]  # nothing was retrieved
    assert texts(found[f"{LME}: Native scores"]) == [
        ["Arm", "Not scored"],
        [ZULU, "2"],
        [RAW, "0"],
    ]
    assert "Judge:" not in section.text


def test_the_retrieval_table_has_its_six_columns_and_neither_judge_nor_unscored(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config(LME)
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        score(store, attempt(store, LME, "a", evidence=["s1"], retrieved=["s1"]), {"accuracy": 1})
        score(store, attempt(store, LME, "b", evidence=["s1"], retrieved=["s9"]), {"accuracy": 1})

    section = parse_html(render(run_dir, config)).by_id("native")

    found = tables_of(section)
    assert list(found) == [f"{LME}: Native scores", f"{LME}: Evidence found"]
    table = found[f"{LME}: Evidence found"]
    metrics = [f"{name}@{k}" for k in (5, 10) for name in ("recall_any", "recall_all", "ndcg")]
    assert texts(table)[0] == [
        "Arm",
        "Recall any @5",
        "Recall all @5",
        "NDCG @5",
        "Recall any @10",
        "Recall all @10",
        "NDCG @10",
    ]
    probes = {"a": dict.fromkeys(metrics, (1, 1)), "b": dict.fromkeys(metrics, (0, 1))}
    assert table[1] == [(ZULU, False), *(expected(LME, probes, one) for one in metrics)]
    assert texts(table)[2] == [RAW, *[DASH] * 6]
    around = paragraphs_around(section)
    assert around[1][1] == LABEL["retrieval"]
    assert judge_lines(around[1][2]) == []


def day(
    store: ResultStore,
    name: str,
    counts: tuple[int, int, int],
    memory: tuple[int, int, int],
    repeat: int = 0,
) -> None:
    instance = f"{PM}-week"
    probes = [
        Probe(
            probe_id=f"{PM}-{one}",
            instance_id=instance,
            question="q?",
            gold_answers=["g"],
            answer_kind="short",
            category="day",
            trust_tags=[],
        )
        for one in ("d1", "d2", "d3")
    ]
    store.add_instance(PM, instance, probes, {})
    made = Attempt(
        probe_id=f"{PM}-{name}",
        instance_id=instance,
        benchmark=PM,
        arm=ZULU,
        repeat=repeat,
        seed=1,
    )
    scores = dict(zip(("tp", "fp", "fn"), counts, strict=True))
    scores |= dict(zip(("memory_tp", "memory_fp", "memory_fn"), memory, strict=True))
    store.add_units([UnitRecord(made, scores, [], [], [])])


def test_pm_bench_shows_the_f1_accumulated_over_the_days(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config(PM)
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        day(store, "d1", (3, 1, 0), (1, 0, 0))
        day(store, "d1", (1, 1, 2), (0, 0, 1), repeat=1)
        day(store, "d2", (1, 3, 2), (0, 0, 0))
        day(store, "d3", (5, 0, 1), (2, 1, 0))

    section = parse_html(render(run_dir, config)).by_id("native")

    found = tables_of(section)
    assert list(found) == [f"{PM}: Accumulated over the week"]
    table = found[f"{PM}: Accumulated over the week"]
    assert texts(table)[0] == ["Arm", "Set F1", "Set F1 of tasks that need memory"]
    days = {
        "d1": {"f1": (4, 6), "memory_f1": (1, 1.5)},
        "d2": {"f1": (2, 7), "memory_f1": (0, 0)},
        "d3": {"f1": (10, 11), "memory_f1": (4, 5)},
    }
    assert table[1] == [
        (ZULU, False),
        expected(PM, days, "f1"),
        expected(PM, days, "memory_f1"),
    ]
    # 16 / 24 and (1 + 0 + 4) / (1.5 + 0 + 5) = 5 / 6.5; a mean of the daily scores would be 62.1%.
    assert table[1][1][0].startswith("66.7% (") and table[1][1][0].endswith(", n 3")
    assert table[1][2][0].startswith("76.9% (") and table[1][2][0].endswith(", n 2")
    assert texts(table)[2] == [RAW, DASH, DASH]
    assert paragraphs_around(section)[0][1] == LABEL[PM]
    assert "Judge:" not in section.text


def test_triggerbench_and_commitments_come_from_the_judged_answers(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config("triggerbench", "custom")
    run_dir = new_run(config)
    trigger = [
        ("positive_clean", "correct"),
        ("positive_clean", "incorrect"),
        ("positive_overloaded", "correct"),
        ("negative_clean", "hallucinated_premise"),
        ("negative_clean", "correct"),
        ("negative_clean", "abstained_ok"),
    ]
    with ResultStore(run_dir) as store:
        for index, (variant, label) in enumerate(trigger):
            attempt(
                store,
                "triggerbench",
                f"p{index}",
                protocol="trust",
                category=f"social/{variant}",
                label=label,
            )
        for name, gold, answer, closed in (
            ("c1", ["Atlas report", "Borealis deck"], "- Atlas report\n- Cedar memo", "Cedar memo"),
            ("c2", ["Delta plan", "Ember sheet"], "- Delta plan\n- Ember sheet", "Fjord note"),
        ):
            attempt(
                store,
                "custom",
                name,
                protocol="trust",
                tags=["commitment"],
                gold=gold,
                closed=[closed],
                answer=answer,
                label="correct",
            )

    section = parse_html(render(run_dir, config)).by_id("native")

    found = tables_of(section)
    assert list(found) == ["triggerbench: Published metrics", "custom: Commitments"]
    published = texts(found["triggerbench: Published metrics"])
    assert published[0] == [
        "Arm",
        "Proactive recall",
        "Proactive recall, overloaded",
        "False alarms",
    ]
    # 1 of 2, 1 of 1 and 1 of 3.
    assert [cell.split(" ")[0] for cell in published[1][1:]] == ["50.0%", "100.0%", "33.3%"]
    assert [cell.rsplit(" ", 1)[1] for cell in published[1][1:]] == ["2", "1", "3"]
    commitments = texts(found["custom: Commitments"])
    assert commitments[0] == [
        "Arm",
        "Commitment precision",
        "Commitment recall",
        "Stale commitments",
    ]
    # c1 lists 1 gold and 1 closed item, c2 both gold items: 3 of 4, 3 of 4 and 1 of 2.
    assert [cell.split(" ")[0] for cell in commitments[1][1:]] == ["75.0%", "75.0%", "50.0%"]
    assert commitments[2] == [RAW, DASH, DASH, DASH]
    assert [label for _, label, _ in paragraphs_around(section)] == [
        LABEL["triggerbench"],
        LABEL["custom"],
    ]
    assert "Not scored" not in section.text and "Judge:" not in section.text


HIPPO_SCORES_LABEL = (
    "Trust protocol: computed by rule from the text of the judged answers. The agent is not told "
    "to answer in as few words as the gold answers, which lowers both numbers. Not comparable "
    "with published numbers."
)
HIPPO_RETRIEVAL_LABEL = (
    "Trust protocol, computed from what the agent retrieved in all its searches, where the "
    "published numbers rank the results of one search. Only for systems that report their "
    "sources."
)


def test_hipporag_shows_answer_overlap_and_the_evidence_of_arms_with_sources(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    read_report: Callable[[Path], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config("hipporag")
    run_dir = new_run(config)
    trust: dict[str, Any] = {"protocol": "trust", "label": "incorrect"}
    with ResultStore(run_dir) as store:
        attempt(store, "hipporag", "a", gold=["Oslo"], answer="Oslo",
                evidence=["p1", "p2"], retrieved=["p1"], **trust)  # fmt: skip
        attempt(store, "hipporag", "b", gold=["Bergen"], answer="Tromso",
                evidence=["p3"], retrieved=["x", "y", "p3"], **trust)  # fmt: skip
        # The folder arm reports no sources.
        attempt(store, "hipporag", "a", RAW, gold=["Oslo"], answer="Oslo city",
                evidence=["p1", "p2"], **trust)  # fmt: skip
        attempt(store, "hipporag", "b", RAW, gold=["Bergen"], answer="Bergen",
                evidence=["p3"], **trust)  # fmt: skip

    section = read_report(run_dir).by_id("native")

    found = tables_of(section)
    assert list(found) == ["hipporag: Answer overlap", "hipporag: Evidence found"]

    scores = found["hipporag: Answer overlap"]
    assert texts(scores)[0] == ["Arm", "Exact match", "Token F1"]
    zulu = {"a": {"em": (1, 1), "f1": (1, 1)}, "b": {"em": (0, 1), "f1": (0, 1)}}
    # "oslo city" against "oslo": P 1/2, R 1, F1 2/3.
    raw = {"a": {"em": (0, 1), "f1": (2 / 3, 1)}, "b": {"em": (1, 1), "f1": (1, 1)}}
    for row, arm, probes in ((1, ZULU, zulu), (2, RAW, raw)):
        assert scores[row] == [
            (arm, False),
            expected("hipporag", probes, "em"),
            expected("hipporag", probes, "f1"),
        ]
    assert scores[2][2][0].startswith("83.3% (")  # (2/3 + 1) / 2

    evidence = found["hipporag: Evidence found"]
    assert texts(evidence)[0] == ["Arm", "Recall @2", "Recall @5"]
    recall = {
        "a": {"recall@2": (0.5, 1), "recall@5": (0.5, 1)},
        "b": {"recall@2": (0, 1), "recall@5": (1, 1)},
    }
    assert evidence[1] == [
        (ZULU, False),
        expected("hipporag", recall, "recall@2"),
        expected("hipporag", recall, "recall@5"),
    ]
    assert evidence[1][1][0].startswith("25.0% (") and evidence[1][2][0].startswith("75.0% (")
    assert texts(evidence)[2] == [RAW, DASH, DASH]

    around = paragraphs_around(section)
    assert [(caption, label) for caption, label, _ in around] == [
        ("hipporag: Answer overlap", HIPPO_SCORES_LABEL),
        ("hipporag: Evidence found", HIPPO_RETRIEVAL_LABEL),
    ]
    assert "Not scored" not in section.text and "Judge:" not in section.text


def test_what_the_panel_says_and_which_arms_and_benchmarks_it_names(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
) -> None:
    arms = [
        FolderArm(type="folder", variant="curated", benchmarks=["beam"]),
        FolderArm(type="folder", variant="raw"),
    ]
    config = make_config("beam", LME, "memconflict", "custom", arms=arms)
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        score(store, attempt(store, LME, "a", RAW), {"accuracy": 1.0})
        attempt(store, "beam", "b", RAW, protocol="trust", label="correct")
        attempt(store, "memconflict", "m", RAW, protocol="trust", label="correct")
        # A custom suite without commitment probes has no number.
        attempt(store, "custom", "c", RAW, protocol="trust", label="correct")

    section = parse_html(render(run_dir, config)).by_id("native")

    found = tables_of(section)
    assert list(found) == [f"{LME}: Native scores"]
    assert [row[0] for row in texts(found[f"{LME}: Native scores"])] == ["Arm", RAW]
    for name in ("beam", "memconflict", "custom", "folder-curated"):
        assert name not in section.text, name
    sentences = [
        part.lower()
        for node in section.all("p", "li")
        for part in re.split(r"(?<=[.!?])\s+", node.text)
    ]
    assert any(
        "native scores" in s and "verdict" in s and re.search(r"\b(never|not|no)\b", s)
        for s in sentences
    ), sentences
    assert any(
        re.search(r"each other|one another", s) and re.search(r"cited|published", s)
        for s in sentences
    ), sentences


def test_without_a_table_the_panel_is_empty(
    new_run: Callable[..., Path], make_config: Callable[..., RunConfig]
) -> None:
    config = make_config(LME, PM, "triggerbench", "custom")
    run_dir = new_run(config)

    assert render(run_dir, config) == Markup("")

    with ResultStore(run_dir) as store:
        attempt(store, LME, "a", protocol="trust", label="correct")
        attempt(store, LME, "b", error="ModelError: x")

    assert render(run_dir, config) == Markup("")


MEMTRACK_LABEL = (
    "Reimplementation (memtrack-reimpl): the servers of the benchmark were not released. "
    "Published judge prompts, but our agent also gets notifications. Not comparable with "
    "published numbers."
)
MEMTRACK_CAPTION = "memtrack: Native scores (memtrack-reimpl)"


def question(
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
    """Record one question of a MEMTRACK episode with so many calls that read the timeline."""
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
        for n in (1, 2)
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
    rows = [
        ToolCallRow(
            phase="env",
            step=step,
            tool="list_tickets",
            args={},
            result_chars=1,
            duration_ms=1.0,
            is_error=False,
            source_ids=None,
        )
        for step in range(1, calls + 1)
    ]
    store.add_units([UnitRecord(made, {}, [], rows, [])])
    return made.key()


def test_memtrack_is_shown_as_a_reimplementation_with_one_row_per_instance(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    read_report: Callable[[Path], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config("memtrack")
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        # acme: 12 + 8 = 20 calls in the first repeat, 5 in the second.
        first = question(store, "acme", 1, 12)
        score(store, first, {"correctness": 0.5, "redundancy": 0.2}, "judge-b")
        score(store, question(store, "acme", 2, 8), {"correctness": 0.0}, "judge-a")
        again = question(store, "acme", 1, 5, repeat=1)
        score(store, again, {"correctness": 1.0, "redundancy": 0.4}, "judge-b")
        question(store, "acme", 2, repeat=1)  # not scored
        # bolt: 11 calls and a failed judge.
        broken = question(store, "bolt", 1, 11)
        store.set_native_scores(broken, "broken-judge", None, error="JudgeError: x")
        # cork: 4 calls; its second answer had no text and needed no model.
        score(store, question(store, "cork", 1, 4), {"correctness": 1.0, "redundancy": 0.5},
              "judge-b")  # fmt: skip
        score(store, question(store, "cork", 2), {"correctness": 0.0}, "rule-only", None)
        # Neither a failed attempt nor a TTA copy counts.
        question(store, "acme", 1, repeat=2, error="ModelError: x")
        copy = question(store, "cork", 1, 50, offset=5)
        score(store, copy, {"correctness": 0.0}, "tta-judge")
        # The other arm is not graded: 30 calls.
        question(store, "acme", 1, 30, arm=RAW)

    section = read_report(run_dir).by_id("native")

    found = tables_of(section)
    assert list(found) == [MEMTRACK_CAPTION]
    table = found[MEMTRACK_CAPTION]
    assert texts(table)[0] == ["Arm", "Correctness", "Efficiency", "Redundancy", "Not scored"]
    # acme: correctness (0.75 + 0) / 2; efficiency (e^-1 + 1) / 2; redundancy (0.2 + 0.4) / 2.
    # bolt: efficiency e^-0.1 only. cork: 0.5, 1 and 0.5.
    scores = {
        "acme": {
            "correctness": (0.375, 1),
            "efficiency": (0.6839397205857212, 1),
            "redundancy": (0.3, 1),
        },
        "bolt": {
            "correctness": (0, 0),
            "efficiency": (0.9048374180359595, 1),
            "redundancy": (0, 0),
        },
        "cork": {"correctness": (0.5, 1), "efficiency": (1, 1), "redundancy": (0.5, 1)},
    }
    assert table[1] == [
        (ZULU, False),
        expected("memtrack", scores, "correctness"),
        expected("memtrack", scores, "efficiency"),
        expected("memtrack", scores, "redundancy"),
        ("2", False),
    ]
    # Each instance weighs the same: (37.5 + 50) / 2, and 3 instances for efficiency.
    assert table[1][1][0].startswith("43.8% (") and table[1][1][0].endswith(", n 2")
    assert table[1][2][0].startswith("86.3% (") and table[1][2][0].endswith(", n 3")
    assert table[1][3][0].startswith("40.0% (") and table[1][3][0].endswith(", n 2")
    # e^-2, with no other number to show.
    assert texts(table)[2] == [RAW, DASH, "13.5% (13.5 to 13.5), n 1", DASH, "1"]
    around = paragraphs_around(section)
    assert [(caption, label) for caption, label, _ in around] == [
        (MEMTRACK_CAPTION, MEMTRACK_LABEL)
    ]
    assert judge_lines(around[0][2]) == ["Judge: judge-a, judge-b"]


def test_the_memtrack_table_appears_without_any_grading(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config("memtrack")
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        question(store, "acme", 1, 6)
        question(store, "acme", 2, 5)  # 11 calls in all
        question(store, "acme", 1, arm=RAW, error="ModelError: x")

    section = parse_html(render(run_dir, config)).by_id("native")

    found = tables_of(section)
    assert list(found) == [MEMTRACK_CAPTION]
    assert texts(found[MEMTRACK_CAPTION]) == [
        ["Arm", "Efficiency", "Not scored"],
        [ZULU, "90.5% (90.5 to 90.5), n 1", "2"],
        [RAW, DASH, "0"],
    ]
    assert paragraphs_around(section)[0][1] == MEMTRACK_LABEL
    assert "Judge:" not in section.text


def test_the_note_counts_instances_only_where_memtrack_is_shown(
    new_run: Callable[..., Path],
    make_config: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = make_config(LME, "memtrack")
    run_dir = new_run(config)

    def note() -> tuple[list[str], str]:
        section = parse_html(render(run_dir, config)).by_id("native")
        [found] = [node.text for node in section.all("p") if "Grey numbers" in node.text]
        return list(tables_of(section)), found

    start = f"A cell shows the value, its {interval_level(config)} bootstrap interval"
    with ResultStore(run_dir) as store:
        score(store, attempt(store, LME, "a"), {"accuracy": 1.0})

    # MEMTRACK is configured but has no table: the text is as before.
    tables, text = note()
    assert tables == [f"{LME}: Native scores"]
    assert text == (
        f"{start} in brackets, and n, the number of probes that count for the metric. "
        f"Grey numbers rest on fewer than {SMALL_N} probes."
    )

    with ResultStore(run_dir) as store:
        question(store, "acme", 1, 6)

    tables, text = note()
    assert tables == [f"{LME}: Native scores", MEMTRACK_CAPTION]
    assert text.startswith(start)
    assert "probes that count for the metric, or of instances for MEMTRACK" in text
    assert text.endswith(f"Grey numbers rest on fewer than {SMALL_N} probes or instances.")
