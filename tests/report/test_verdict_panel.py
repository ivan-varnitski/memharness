"""Tests for the verdict card of the report."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from memh.config import FolderArm, Goalpost, NoneArm, SecondaryRule, TrustRule
from memh.schema import Validation
from memh.scoring.compare import Comparison
from memh.scoring.verdict import MetricResult, Verdict, decide, judge_problems
from memh.store import ResultStore

ALPHA, BETA = "alpha-bench", "beta-bench"
ZULU, RAW, CURATED = "zulu-mem", "folder-raw", "folder-curated"
DASH = "–"  # an en dash
ALL = "all, equal weight"
NOT_MEASURED = "not measured"
NO_VERDICT = "No verdict has been decided for this run."
NO_SYSTEM = "This run has no system under test, so there is no verdict."


def header(arm: str, level: str = "95") -> list[str]:
    return [
        "Metric",
        "Role",
        "Benchmark",
        arm,
        "Baseline",
        "Baseline value",
        "Difference",
        f"{level}% interval",
        "Pairs",
        "Result",
    ]


def comparison(
    a: float,
    b: float,
    delta: float,
    low: float,
    high: float,
    pairs: int,
    *,
    better: bool = False,
    worse: bool = False,
    metric: str = "m",
) -> Comparison:
    return Comparison(
        metric=metric,
        a=a,
        b=b,
        delta=delta,
        ci_low=low,
        ci_high=high,
        better=better,
        worse=worse,
        n_pairs=pairs,
        benchmarks=[ALPHA, BETA],
    )


def results() -> list[MetricResult]:
    return [
        MetricResult(
            metric="accuracy",
            role="trust",
            baseline=RAW,
            comparison=comparison(0.4444, 0.4126, 0.0318, -0.0104, 0.0537, 37),
            # Stored beta first: the rows are sorted by name.
            by_benchmark={
                BETA: comparison(0.5, 0.5004, -0.0004, -0.00001, 0.054, 12),
                ALPHA: comparison(1.0, 0.0, 1.0, 0.25, 1.0, 25, better=True),
            },
        ),
        MetricResult(
            metric="false_statement_rate",
            role="trust",
            baseline=CURATED,
            # Lower is better: a negative difference is "better".
            comparison=comparison(0.2, 0.325, -0.125, -0.2, -0.0502, 30, better=True),
            by_benchmark={ALPHA: comparison(0.3006, 0.3, 0.0006, 0.0002, 0.0009, 9, worse=True)},
        ),
        MetricResult(
            metric="contradiction_surfacing",
            role="trust",
            baseline=None,
            comparison=None,
            by_benchmark={},
        ),
        MetricResult(
            metric="agent_tokens_total_median",
            role="secondary",
            baseline=RAW,
            comparison=comparison(170.0, 182.5, -12.5, -20.0, -5.5, 41, better=True),
            by_benchmark={
                BETA: comparison(1004.0, 1000.0, 4.0, 0.0, 8.25, 20),
                ALPHA: comparison(100.0, 100.04, -0.04, -0.04, 0.04, 21),
            },
        ),
        MetricResult(
            metric="turns_median",
            role="secondary",
            baseline=CURATED,
            comparison=None,
            by_benchmark={},
        ),
    ]


# One list per row, in the order of `header`; None where the packet leaves the cell open.
#   accuracy: 0.0318 -> +3.18 -> "+3.2"; -0.0104 -> "-1.0"; 0.0537 -> "+5.4"
#   beta: -0.04 pp and -0.001 pp round to zero from below, so no sign
#   false_statement_rate: -0.0502 -> -5.02 -> "-5.0"; alpha 0.02 -> "0.0", 0.09 -> "+0.1"
#   tokens: 8.25 -> "8.2"; -0.04 and 0.04 -> "0"; 100.04 -> "100"
EXPECTED: list[list[str | None]] = [
    ["accuracy", "trust", ALL, "44.4%", RAW, "41.3%", "+3.2 pp", "-1.0 to +5.4 pp", "37",
     "not significant"],
    ["accuracy", "trust", ALPHA, "100.0%", RAW, "0.0%", "+100.0 pp", "+25.0 to +100.0 pp", "25",
     "better"],
    ["accuracy", "trust", BETA, "50.0%", RAW, "50.0%", "0.0 pp", "0.0 to +5.4 pp", "12",
     "not significant"],
    ["false_statement_rate", "trust", ALL, "20.0%", CURATED, "32.5%", "-12.5 pp",
     "-20.0 to -5.0 pp", "30", "better"],
    ["false_statement_rate", "trust", ALPHA, "30.1%", CURATED, "30.0%", "+0.1 pp",
     "0.0 to +0.1 pp", "9", "worse"],
    ["contradiction_surfacing", "trust", None, DASH, DASH, DASH, DASH, DASH, DASH, NOT_MEASURED],
    ["agent_tokens_total_median", "secondary", ALL, "170", RAW, "182.5", "-12.5", "-20 to -5.5",
     "41", "better"],
    ["agent_tokens_total_median", "secondary", ALPHA, "100", RAW, "100", "0", "0 to 0", "21",
     "not significant"],
    ["agent_tokens_total_median", "secondary", BETA, "1004", RAW, "1000", "+4", "0 to +8.2", "20",
     "not significant"],
    ["turns_median", "secondary", None, DASH, CURATED, DASH, DASH, DASH, DASH, NOT_MEASURED],
]  # fmt: skip


def assert_rows(rows: list[list[str]], expected: list[list[str | None]]) -> None:
    assert len(rows) == len(expected), rows
    for row, wanted in zip(rows, expected, strict=True):
        assert len(row) == len(wanted), row
        shown = [None if want is None else got for got, want in zip(row, wanted, strict=True)]
        assert shown == wanted, row


def store_verdicts(run_dir: Path, verdicts: Sequence[Verdict]) -> None:
    with ResultStore(run_dir) as store:
        store.set_verdicts([(v.arm, v.outcome, v.model_dump_json()) for v in verdicts])


def pass_judge(store: ResultStore, *benchmarks: str) -> None:
    store.set_judge_validations(
        [Validation(benchmark=b, judge_model="judge-model-y2", status="passed") for b in benchmarks]
    )


def headings(node: Any) -> str:
    return " ".join(one.text for one in node.all("h1", "h2", "h3", "h4", "h5", "h6"))


@pytest.mark.parametrize("outcome", ["WIN", "LOSS", "INCONCLUSIVE", "WITHHELD"])
def test_a_card_shows_reasons_numbers_intervals_and_baselines(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any], outcome: Any
) -> None:
    reasons = [
        "turns_median was not measured",
        "accuracy is not significantly better than folder-raw",
        "3 probes of folder-raw have no answer from zulu-mem",
    ]
    run_dir = new_run()
    store_verdicts(
        run_dir, [Verdict(arm=ZULU, outcome=outcome, results=results(), reasons=reasons)]
    )

    page = read_report(run_dir)

    section = page.by_id("verdict")
    assert section.tag == "section"
    (article,) = section.cards(1)
    assert article.attrs.get("data-arm") == ZULU
    assert article.attrs.get("data-outcome") == outcome
    assert ZULU in headings(article)
    assert outcome.lower() in headings(article).lower()
    assert [item.text for item in article.all("li")] == reasons
    table = article.one("table")
    caption = table.one("caption")
    assert ZULU in caption.text
    assert ALPHA not in caption.text and BETA not in caption.text
    assert "composite" not in caption.text.lower()
    found = table.rows()
    assert len(found) == 1 + len(EXPECTED), found
    top, *rows = found
    assert top == header(ZULU)
    assert_rows(rows, EXPECTED)
    assert NO_VERDICT not in page.text and NO_SYSTEM not in page.text


def test_each_verdict_has_its_own_card_in_the_stored_order(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    def one(arm: str, outcome: Any, share: float, reason: str) -> Verdict:
        result = MetricResult(
            metric="accuracy",
            role="trust",
            baseline=RAW,
            comparison=comparison(share, 0.5, share - 0.5, -0.5, 0.5, 8),
            by_benchmark={},
        )
        return Verdict(arm=arm, outcome=outcome, results=[result], reasons=[reason])

    run_dir = new_run()
    # Neither alphabetical nor in the order of the outcomes.
    store_verdicts(
        run_dir,
        [one("zulu-mem", "LOSS", 0.25, "first"), one("alpha-mem", "WIN", 0.875, "second")],
    )

    first, second = read_report(run_dir).cards(2)

    for article, arm, outcome, value, difference, reason in (
        (first, "zulu-mem", "LOSS", "25.0%", "-25.0 pp", "first"),
        (second, "alpha-mem", "WIN", "87.5%", "+37.5 pp", "second"),
    ):
        assert (article.attrs.get("data-arm"), article.attrs.get("data-outcome")) == (arm, outcome)
        assert [item.text for item in article.all("li")] == [reason]
        table = article.one("table")
        records = table.records()
        assert len(records) == 1, records
        (row,) = records
        assert (row.get(arm), row.get("Difference")) == (value, difference)


@pytest.mark.parametrize(
    ("alpha", "level"),
    [(0.05, "95"), (0.1, "90"), (0.025, "97.5"), (0.001, "99.9"), (0.45, "55")],
)
def test_the_interval_column_has_the_level_of_the_goalpost(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
    alpha: float,
    level: str,
) -> None:
    goalpost = Goalpost(
        baseline="best_folder_per_metric",
        trust=TrustRule(metrics=["accuracy"], rule="none_worse_and_one_better"),
        secondary=SecondaryRule(any_of=["turns_median"], rule="significantly_better"),
        alpha=alpha,
    )
    run_dir = new_run(config_of(goalpost=goalpost))
    store_verdicts(run_dir, [Verdict(arm=ZULU, outcome="WIN", results=results()[:1], reasons=[])])

    (article,) = read_report(run_dir).cards(1)

    table = article.one("table")
    assert table.rows()[:1] == [header(ZULU, level)]


def test_a_verdict_decided_from_stored_attempts_is_shown(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
    add_probes: Callable[..., None],
    add_qa: Callable[..., None],
) -> None:
    # zulu-mem is always right with 10 tokens and 1 turn, folder-raw always wrong with 100 and 3.
    # Every pair has the same difference, so each interval is that difference alone.
    config = config_of()
    run_dir = new_run(config)
    names = ["p1", "p2", "p3", "p4"]
    with ResultStore(run_dir) as store:
        for benchmark in (ALPHA, BETA):
            add_probes(store, benchmark, *names)
            for name in names:
                add_qa(store, benchmark, ZULU, name, "correct", tokens=10, turns=1)
                add_qa(store, benchmark, RAW, name, "incorrect", tokens=100, turns=3)
        pass_judge(store, ALPHA, BETA)
        (decided,) = decide(store, config)

    page = read_report(run_dir)

    (article,) = page.cards(1)
    assert article.attrs.get("data-outcome") == decided.outcome == "WIN"
    assert [item.text for item in article.all("li")] == decided.reasons
    table = article.one("table")
    expected: list[list[str | None]] = []
    for metric, role, arm_value, base_value, difference, interval in (
        ("accuracy", "trust", "100.0%", "0.0%", "+100.0 pp", "+100.0 to +100.0 pp"),
        ("false_statement_rate", "trust", "0.0%", "100.0%", "-100.0 pp", "-100.0 to -100.0 pp"),
        ("contradiction_surfacing", "trust", None, None, None, None),
        ("agent_tokens_total_median", "secondary", "10", "100", "-90", "-90 to -90"),
        ("turns_median", "secondary", "1", "3", "-2", "-2 to -2"),
    ):
        if arm_value is None:  # no conflict probes
            expected.append([metric, role, None, DASH, DASH, DASH, DASH, DASH, DASH, NOT_MEASURED])
            continue
        for benchmark, pairs in ((ALL, "8"), (ALPHA, "4"), (BETA, "4")):
            expected.append(
                [metric, role, benchmark, arm_value, RAW, base_value, difference, interval, pairs,
                 "better"]
            )  # fmt: skip
    assert_rows(table.rows()[1:], expected)
    assert "judge_unvalidated" not in page.source


def test_without_a_verdict_a_system_under_test_is_said_to_be_undecided(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    page = read_report(new_run())

    section = page.by_id("verdict")
    assert NO_VERDICT in section.text
    assert NO_SYSTEM not in page.text
    assert page.articles() == []
    assert section.all("table") == []
    assert "judge_unvalidated" not in page.source


def test_without_an_external_arm_there_is_no_verdict_to_decide(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
) -> None:
    arms = [FolderArm(type="folder", variant="raw"), NoneArm(type="none")]

    page = read_report(new_run(config_of(arms=arms)))

    assert NO_SYSTEM in page.by_id("verdict").text
    assert NO_VERDICT not in page.text
    assert page.articles() == []


@pytest.mark.parametrize("decided", [True, False], ids=["with a verdict", "without a verdict"])
def test_an_unvalidated_judge_shows_a_banner_and_keeps_the_numbers(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    add_probes: Callable[..., None],
    add_qa: Callable[..., None],
    decided: bool,
) -> None:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        for benchmark in (ALPHA, BETA):
            add_probes(store, benchmark, "p1")
            add_qa(store, benchmark, ZULU, "p1", "correct")
        # alpha failed the validation, beta has none.
        reason = "too many <x-reason> false accepts"
        store.set_judge_validations(
            [
                Validation(
                    benchmark=ALPHA,
                    judge_model="judge-model-y2",
                    status="failed",
                    reason=reason,
                )
            ]
        )
        problems = judge_problems(store)
    assert len(problems) == 2
    if decided:
        # A stored outcome is shown as stored: the report computes none.
        store_verdicts(run_dir, [Verdict(arm=ZULU, outcome="WIN", results=results(), reasons=[])])

    page = read_report(run_dir)

    banner = page.by_id("judge-unvalidated")
    assert "notice" in banner.attrs.get("class", "").split()
    assert "judge_unvalidated" in banner.text
    for sentence in problems:
        assert sentence in banner.text
    assert not [node for node in page.all("x-reason")]
    assert len(page.articles()) == int(decided)
    if decided:
        order = list(page.walk())
        assert order.index(banner) < order.index(page.articles()[0])
        assert page.articles()[0].attrs.get("data-outcome") == "WIN"
        table = page.articles()[0].one("table")
        assert_rows(table.rows()[1:], EXPECTED)
    else:
        assert NO_VERDICT in page.by_id("verdict").text


def test_a_validated_judge_has_no_banner(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    add_probes: Callable[..., None],
    add_qa: Callable[..., None],
) -> None:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        add_probes(store, ALPHA, "p1")
        add_qa(store, ALPHA, ZULU, "p1", "correct")
        pass_judge(store, ALPHA)
    store_verdicts(run_dir, [Verdict(arm=ZULU, outcome="WIN", results=results(), reasons=[])])

    page = read_report(run_dir)

    assert len(page.articles()) == 1
    assert "judge_unvalidated" not in page.source


def test_all_text_of_a_stored_verdict_is_escaped(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    arm = '<x-arm a="1"> " onmouseover="alert(1)" &amp;'
    metric = "<x-metric></td></table>"
    baseline = "<img src=http://evil.invalid/p.png>"
    benchmark = "<script>alert('bench')</script>"
    reason = "</li></ul><x-reason>&lt;kept&gt;"
    result = MetricResult(
        metric=metric,
        role="trust",
        baseline=baseline,
        comparison=comparison(0.5, 0.25, 0.25, 0.1, 0.4, 4, metric=metric),
        by_benchmark={benchmark: comparison(0.5, 0.25, 0.25, 0.1, 0.4, 4, metric=metric)},
    )
    run_dir = new_run()
    store_verdicts(run_dir, [Verdict(arm=arm, outcome="LOSS", results=[result], reasons=[reason])])

    page = read_report(run_dir)

    tags = {node.tag for node in page.walk()}
    assert not {tag for tag in tags if tag.startswith("x-")}
    assert "img" not in tags
    # The JSON of the page holds the texts as data; it is no script that runs.
    scripts = [s for s in page.all("script") if s.attrs.get("type") != "application/json"]
    assert not any("alert(" in "".join(map(str, node.children)) for node in scripts)
    assert not [name for node in page.walk() for name in node.attrs if name.startswith("on")]
    (article,) = page.cards(1)
    assert article.attrs.get("data-arm") == arm
    assert [item.text for item in article.all("li")] == [reason]
    table = article.one("table")
    assert arm in table.one("caption").text
    found = table.rows()
    assert [len(row) for row in found] == [10, 10, 10], found
    top, composite, by_benchmark = found
    assert top == header(arm)
    assert composite[0] == by_benchmark[0] == metric
    assert composite[4] == by_benchmark[4] == baseline
    assert by_benchmark[2] == benchmark
