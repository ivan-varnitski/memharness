"""Tests for the judge validation panel."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.config import JudgeValidation, RunConfig
from memh.report.context import ReportContext
from memh.schema import Judgment, Validation
from memh.scoring.verdict import decide, judge_problems
from memh.store import Attempt, HumanLabel, ResultStore, UnitKey

ALPHA, BETA, GAMMA = "alpha-bench", "beta-bench", "gamma-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
DASH = "–"  # an en dash
HEADER = ["Benchmark", "Judge", "Result", "False accepts", "False rejects", "Reason"]
AGREEMENT = ["Benchmark", "Labelled", "Agreed", "Agreement"]


def render(run_dir: Path, config: RunConfig) -> Markup:
    from memh.report.panels import judge

    ctx = ReportContext(
        run_id="zeta-20260301T120005",
        created_at=datetime(2026, 3, 1, 12, 0, 5),
        harness_version="9.8.7-test",
        git_commit=None,
        dataset_hashes={},
        config=config,
        notes={},
        run_dir=Path("unused-run"),
    )
    with ResultStore(run_dir) as store:
        rendered = judge.render(store, ctx)
    assert isinstance(rendered, Markup)
    return rendered


def validation(benchmark: str, status: str = "passed", **changes: Any) -> Validation:
    values: dict[str, Any] = {
        "benchmark": benchmark,
        "judge_model": "judge-model-y2",
        "status": status,
        "n_near_miss": 200,
        "false_accepts": 9,
        "n_gold": 150,
        "false_rejects": 3,
    }
    return Validation(**(values | changes))


def texts(table: list[list[tuple[str, bool]]]) -> list[list[str]]:
    return [[text for text, _ in row] for row in table]


def notices(section: Any) -> str:
    return " ".join(
        node.text for node in section.walk() if "notice" in node.attrs.get("class", "").split()
    )


def test_the_table_of_validations_in_config_order(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    read_report: Callable[[Path], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = config_of((BETA, ALPHA, GAMMA))
    run_dir = new_run(config)
    reason = "<script>alert('x')</script> & 50% too high"
    with ResultStore(run_dir) as store:
        store.set_judge_validations(
            [
                validation(
                    GAMMA,
                    "not_run",
                    n_near_miss=0,
                    false_accepts=0,
                    n_gold=0,
                    false_rejects=0,
                    reason="no near misses",
                ),  # fmt: skip
                validation(ALPHA),
                validation(
                    BETA,
                    "failed",
                    judge_model="judge<i>2",
                    n_near_miss=80,
                    false_accepts=22,
                    n_gold=50,
                    false_rejects=0,
                    reason=reason,
                ),  # fmt: skip
            ]
        )

    page = read_report(run_dir)

    section = page.by_id("judge")
    assert section.tag == "section"
    found = texts(tables_of(section)["Judge validation"])
    assert found[0] == HEADER
    # 22 / 80 = 27.5%, 9 / 200 = 4.5%, 3 / 150 = 2.0%.
    assert found[1] == [BETA, "judge<i>2", "failed", "27.5% of 80", "0.0% of 50", reason]
    assert found[2][:5] == [ALPHA, "judge-model-y2", "passed", "4.5% of 200", "2.0% of 150"]
    assert found[3] == [GAMMA, "judge-model-y2", "not run", DASH, DASH, "no near misses"]
    assert len(found) == 4
    assert section.all("script", "i") == []
    order = page.section_ids()
    assert order.index("judge") + 1 == order.index("metadata")


def test_the_limits_of_the_run_and_the_meaning_of_the_rates(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
) -> None:
    config = config_of(
        (ALPHA,), judge_validation=JudgeValidation(max_false_accept=0.17, max_false_reject=0.08)
    )
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        store.set_judge_validations([validation(ALPHA)])

    said = parse_html(render(run_dir, config)).by_id("judge").outside_tables.lower()

    assert re.search(r"(?<![\d.])17(\.0)?\s?%", said), said
    assert re.search(r"(?<![\d.])8(\.0)?\s?%", said), said
    assert re.search(r"wrong answers.*correct", said), said
    assert "gold answers" in said


def test_a_validated_judge_has_no_notice_of_a_withheld_verdict(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
) -> None:
    config = config_of((ALPHA, BETA))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        store.set_judge_validations([validation(ALPHA), validation(BETA)])

    section = parse_html(render(run_dir, config)).by_id("judge")

    assert "withheld" not in notices(section)

    with ResultStore(run_dir) as store:
        store.set_judge_validations([validation(BETA, "failed")])

    section = parse_html(render(run_dir, config)).by_id("judge")

    assert "withheld" in notices(section)


def test_the_notice_names_the_trust_benchmarks_with_results_but_no_validation(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    add_case: Callable[..., None],
) -> None:
    names = (
        "has-row",
        "judged-bench",
        "errored-bench",
        "planned-bench",
        "empty-bench",
        "nat-bench",
    )
    config = config_of(names)
    options = {name: {} for name in names} | {"nat-bench": {"protocols": ["native"]}}
    config = config.model_copy(update={"benchmarks": options})
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, "has-row", "a", {ZULU: ["correct"]})
        add_case(store, "judged-bench", "b", {ZULU: ["correct"]})
        add_case(store, "nat-bench", "n", {ZULU: ["correct"]}, protocol="native", judged=False)
        for benchmark, error in (("errored-bench", "ModelError: x"), ("planned-bench", "planned")):
            add_case(store, benchmark, "e", {})
            store.add_attempt(
                Attempt(
                    probe_id=f"{benchmark}-e",
                    instance_id=f"{benchmark}-e-i",
                    benchmark=benchmark,
                    arm=RAW,
                    repeat=0,
                    seed=1,
                    error=error,
                )
            )
        # A failed row, so that the judge is not validated.
        store.set_judge_validations([validation("has-row", "failed")])

    said = notices(parse_html(render(run_dir, config)).by_id("judge"))

    assert "withheld" in said
    assert "judged-bench" in said and "errored-bench" in said
    for name in ("planned-bench", "empty-bench", "nat-bench"):
        assert name not in said, name


def test_a_judged_benchmark_without_a_row_has_a_notice_though_every_row_passed(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((ALPHA, BETA))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a", {ZULU: ["correct"]})
        add_case(store, BETA, "b", {ZULU: ["correct"]})
        store.set_judge_validations([validation(ALPHA)])
        statuses = store.query("SELECT status FROM judge_validations")
        assert statuses == [{"status": "passed"}]

    said = notices(parse_html(render(run_dir, config)).by_id("judge"))

    assert "withheld" in said and BETA in said
    assert ALPHA not in said


def test_attempts_without_an_answer_or_an_error_need_no_validation(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((ALPHA, "pmbench"))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a", {ZULU: ["correct"]})
        add_case(store, "pmbench", "day", {})
        store.add_attempt(
            Attempt(
                probe_id="pmbench-day",
                instance_id="pmbench-day-i",
                benchmark="pmbench",
                arm=ZULU,
                repeat=0,
                seed=1,
            )
        )
        store.set_judge_validations([validation(ALPHA)])

    said = notices(parse_html(render(run_dir, config)).by_id("judge"))

    assert "withheld" not in said and "pmbench" not in said

    with ResultStore(run_dir) as store:
        store.set_judge_validations([validation(ALPHA, "failed")])

    said = notices(parse_html(render(run_dir, config)).by_id("judge"))

    assert "withheld" in said and "pmbench" not in said


def add_day(
    add_case: Callable[..., None], store: ResultStore, name: str, error: str | None = None
) -> None:
    """Record a day of PM-Bench: its attempt has no answer, finished or failed."""
    add_case(store, "pmbench", name, {})
    store.add_attempt(
        Attempt(
            probe_id=f"pmbench-{name}",
            instance_id=f"pmbench-{name}-i",
            benchmark="pmbench",
            arm=ZULU,
            repeat=0,
            seed=1,
            error=error,
        )
    )


def not_run(benchmark: str, reason: str) -> Validation:
    return validation(
        benchmark,
        "not_run",
        n_near_miss=0,
        false_accepts=0,
        n_gold=0,
        false_rejects=0,
        reason=reason,
    )


def test_a_not_run_row_of_a_benchmark_that_no_model_judges_withholds_nothing(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((ALPHA, "pmbench"))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a", {ZULU: ["correct"]})
        add_day(add_case, store, "day1")
        store.set_judge_validations([validation(ALPHA), not_run("pmbench", "no gold answers")])

    section = parse_html(render(run_dir, config)).by_id("judge")

    assert "withheld" not in notices(section)
    rows = texts(tables_of(section)["Judge validation"])
    assert rows[2] == ["pmbench", "judge-model-y2", "not run", DASH, DASH, "no gold answers"]
    with ResultStore(run_dir) as store:
        (verdict,) = decide(store, config)
    assert verdict.outcome != "WITHHELD"


def test_a_not_run_row_of_a_judged_benchmark_withholds_the_verdict(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((ALPHA, BETA))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a", {ZULU: ["correct"]})
        add_case(store, BETA, "b", {ZULU: ["correct"]})
        store.set_judge_validations([validation(ALPHA), not_run(BETA, "no near misses")])

    said = notices(parse_html(render(run_dir, config)).by_id("judge"))

    assert "withheld" in said


@pytest.mark.parametrize("graded", ["no-answers", "failed-gradings", "rule-graded"])
def test_the_panel_and_the_verdict_agree_on_a_failed_validation(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    graded: str,
) -> None:
    config = config_of((ALPHA, BETA))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        if graded != "no-answers":
            add_case(store, BETA, "b", {ZULU: ["correct"], RAW: ["correct"]}, judged=False)
            for arm in (ZULU, RAW):
                key = UnitKey(f"{BETA}-b", arm, 0, -1)
                if graded == "failed-gradings":
                    store.add_judgment(key, "judge-model-y2", None, error="not json")
                else:
                    judgment = Judgment(label="correct", rationale="why", method="rule")
                    store.add_judgment(key, "judge-model-y2", judgment)
        store.set_judge_validations(
            [validation(ALPHA), validation(BETA, "failed", reason="too lax")]
        )

    said = notices(parse_html(render(run_dir, config)).by_id("judge"))
    with ResultStore(run_dir) as store:
        problems = judge_problems(store)
        (verdict,) = decide(store, config)
    banner = read_report(run_dir).by_id("judge-unvalidated")

    sentence = f"judge not validated for {BETA}: too lax"
    assert "withheld" in said
    assert problems == [sentence]
    assert verdict.outcome == "WITHHELD"
    assert sentence in verdict.reasons
    assert "judge_unvalidated" in banner.text and sentence in banner.text


def test_a_failed_day_beside_a_finished_one_is_not_named_as_not_validated(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((ALPHA, BETA, "pmbench"))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a", {ZULU: ["correct"]})
        add_day(add_case, store, "day1")
        add_day(add_case, store, "day2", error="ModelError: x")
        store.set_judge_validations([validation(ALPHA)])

    said = notices(parse_html(render(run_dir, config)).by_id("judge"))

    assert "withheld" not in said and "pmbench" not in said

    # Beta is judged and has no row, so now there is a notice.
    with ResultStore(run_dir) as store:
        add_case(store, BETA, "b", {ZULU: ["correct"]})

    said = notices(parse_html(render(run_dir, config)).by_id("judge"))

    assert "withheld" in said and BETA in said
    assert "pmbench" not in said


def test_judged_answers_without_any_validation_are_enough_for_the_panel(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((ALPHA, BETA))
    run_dir = new_run(config)

    assert render(run_dir, config) == Markup("")

    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a", {ZULU: ["correct"]})

    section = parse_html(render(run_dir, config)).by_id("judge")

    said = notices(section)
    assert "withheld" in said and ALPHA in said and BETA not in said
    assert "memh audit-sample" in section.text and "memh audit-import" in section.text
    assert "Human agreement" not in [node.text for node in section.all("caption")]


def label(store: ResultStore, benchmark: str, name: str, arm: str, given: str) -> None:
    store.set_human_labels(
        [
            HumanLabel(
                probe_id=f"{benchmark}-{name}",
                arm=arm,
                repeat=0,
                tta_offset=-1,
                label=given,  # type: ignore[arg-type]
            )
        ]
    )


def test_human_agreement_by_benchmark_and_over_all(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((BETA, GAMMA, ALPHA))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        for name in ("a1", "a2", "a3"):
            add_case(store, ALPHA, name, {ZULU: ["correct"]})
        add_case(store, BETA, "b1", {ZULU: ["incorrect"], RAW: ["correct"]})
        add_case(store, GAMMA, "g1", {ZULU: ["correct"]})
        store.set_judge_validations([validation(ALPHA), validation(BETA), validation(GAMMA)])
        label(store, ALPHA, "a1", ZULU, "correct")
        label(store, ALPHA, "a2", ZULU, "correct")
        label(store, ALPHA, "a3", ZULU, "incorrect")
        label(store, BETA, "b1", ZULU, "incorrect")
        label(store, BETA, "b1", RAW, "partial")

    section = parse_html(render(run_dir, config)).by_id("judge")

    # Beta 1 of 2, alpha 2 of 3, together 3 of 5; gamma has no label.
    assert texts(tables_of(section)["Human agreement"]) == [
        AGREEMENT,
        [BETA, "2", "1", "50.0%"],
        [ALPHA, "3", "2", "66.7%"],
        ["All", "5", "3", "60.0%"],
    ]
    assert "memh audit-sample" not in section.text


def test_human_labels_of_one_benchmark_have_no_total(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of((ALPHA, BETA))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "a1", {ZULU: ["correct"], RAW: ["correct"]})
        label(store, ALPHA, "a1", ZULU, "correct")
        label(store, ALPHA, "a1", RAW, "correct")

    section = parse_html(render(run_dir, config)).by_id("judge")

    assert texts(tables_of(section)["Human agreement"]) == [
        AGREEMENT,
        [ALPHA, "2", "2", "100.0%"],
    ]


def test_without_human_labels_a_validation_says_that_nobody_checked(
    new_run: Callable[..., Path],
    config_of: Callable[..., RunConfig],
    parse_html: Callable[[str], Any],
    tables_of: Callable[..., Any],
) -> None:
    config = config_of((ALPHA,))
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        store.set_judge_validations([validation(ALPHA)])

    section = parse_html(render(run_dir, config)).by_id("judge")

    assert list(tables_of(section)) == ["Judge validation"]
    assert "memh audit-sample" in section.outside_tables
    assert "memh audit-import" in section.outside_tables
