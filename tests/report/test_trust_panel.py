"""Tests for the trust panel of the report, and for the greyed cells of both new panels."""

from __future__ import annotations

import dataclasses
import random
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.config import ExternalArm, FolderArm
from memh.report import build
from memh.report.context import ReportContext
from memh.report.panels import benchmarks, metadata, verdict
from memh.scoring.envs import trust_table
from memh.store import Attempt, ResultStore, UnitRecord

ALPHA, BETA, GAMMA, PM = "alpha-bench", "beta-bench", "gamma-bench", "pm-bench"
ZULU, RAW, CURATED = "zulu-mem", "folder-raw", "folder-curated"
DASH = "–"  # an en dash

COLUMNS = {
    "accuracy": "Accuracy",
    "false_statement_rate": "False statements",
    "contradiction_surfacing": "Conflicts surfaced",
    "abstention_f1": "Abstention F1",
    "citation_precision": "Citation precision",
    "citation_recall": "Citation recall",
    "attribution_accuracy": "Attribution",
}

NO = (DASH, False)


def grey(share: str, n: int) -> tuple[str, bool]:
    """A cell whose interval is one point, on fewer than 30 probes."""
    return (f"{share}% ({share} to {share}), n {n}", True)


def solid(share: str, n: int) -> tuple[str, bool]:
    return (f"{share}% ({share} to {share}), n {n}", False)


def head(*names: str) -> list[tuple[str, bool]]:
    return [(name, False) for name in ("Arm", *names)]


def line(arm: str, *cells: tuple[str, bool]) -> list[tuple[str, bool]]:
    return [(arm, False), *cells]


def shown(estimate: Any) -> tuple[str, bool]:
    """The cell that stands for an `Estimate`."""
    if estimate is None:
        return NO
    low, high = f"{estimate.low * 100:.1f}", f"{estimate.high * 100:.1f}"
    text = f"{estimate.value * 100:.1f}% ({low} to {high}), n {estimate.n}"
    return (text, estimate.n < 30)


def context(config: Any) -> ReportContext:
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


def trust(page: Any) -> Any:
    section = page.by_id("trust")
    assert section.tag == "section"
    return section


def curated(*limited_to: str) -> FolderArm:
    return FolderArm(type="folder", variant="curated", benchmarks=list(limited_to) or None)


def two_arms() -> list[Any]:
    zulu = ExternalArm(type="external", name=ZULU, mcp="stdio:x", control="http://control.invalid")
    return [zulu, FolderArm(type="folder", variant="raw")]


# --- the panel among the others, and the greyed cells ---


def test_the_panels_are_twelve_in_this_order() -> None:
    from memh.report.panels import (
        categories,
        compare,
        efficiency,
        failures,
        internalization,
        judge,
        native,
        tta,
    )
    from memh.report.panels import trust as trust_panel

    assert build.PANELS == (
        verdict.render,
        compare.render,
        benchmarks.render,
        trust_panel.render,
        efficiency.render,
        internalization.render,
        tta.render,
        native.render,
        categories.render,
        failures.render,
        judge.render,
        metadata.render,
    )


def test_a_table_cell_is_a_frozen_dataclass_and_the_limit_is_30() -> None:
    from memh.report import context as module

    cell = module.TableCell("x")

    assert module.SMALL_N == 30
    assert [field.name for field in dataclasses.fields(cell)] == ["text", "small"]
    assert (cell.text, cell.small) == ("x", False)
    assert module.TableCell("y", small=True).small is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        cell.small = True  # type: ignore[misc]


def test_the_table_macro_takes_cells_and_strings(parse_html: Callable[[str], Any]) -> None:
    from memh.report import context as module

    macros = module._TEMPLATES.get_template("macros.html.j2").module
    rows = [
        [module.TableCell("first", small=True), module.TableCell("<b>&", small=True), "7"],
        ["second", module.TableCell("6"), module.TableCell("5", small=False)],
    ]

    table = parse_html(macros.data_table("cap", ["a", "b", "c"], rows))  # type: ignore[attr-defined]

    cells = table.all("td")
    assert [cell.text for cell in cells] == ["first", "<b>&", "7", "second", "6", "5"]
    classes = [sorted(cell.attrs.get("class", "").split()) for cell in cells]
    assert classes == [["small", "text"], ["small"], [], ["text"], [], []]
    assert table.all("b") == []
    assert '<td class="text">second</td>' in table.source
    assert "<td>7</td>" in table.source


def test_small_has_a_muted_colour(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    page = read_report(new_run())

    styles = page.one("head").all("style")
    css = "".join(c for style in styles for c in style.children if isinstance(c, str))
    rules = re.findall(r"\.small\b[^{}]*\{([^}]*)\}", css)
    assert rules, "no rule for .small"
    assert any(re.search(r"(?<![-\w])color:\s*(var\(--muted\)|light-dark\()", r) for r in rules)


# --- tables, rows, columns and values ---


@pytest.fixture
def exact_run(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    add_case: Callable[..., None],
) -> Path:
    """Two benchmarks in which all probes are alike, so every interval is one point."""
    run_dir = new_run(config_of(benchmarks=[BETA, ALPHA, GAMMA]))
    with ResultStore(run_dir) as store:
        for name in ("p1", "p2"):
            right = {"label": "correct", "surfaced": True, "cites": ["src-0001", "src-0002"]}
            wrong = {"label": "incorrect", "surfaced": False}
            add_case(
                store,
                BETA,
                name,
                {ZULU: [right], RAW: [wrong]},
                tags=["provenance", "conflict"],
                conflict=True,
                evidence=["src-0001"],
            )
        for name in ("p1", "p2", "p3"):
            add_case(
                store,
                ALPHA,
                name,
                {ZULU: ["abstained_ok"], RAW: ["hallucinated_premise"]},
                tags=["abstention", "temporal"],
                unanswerable=True,
            )
        # Nobody was asked: the benchmark and its tag have no filled cell.
        add_case(store, GAMMA, "p1", {}, tags=["commitment"])
    return run_dir


def test_one_table_per_benchmark_then_per_tag(
    exact_run: Path,
    read_report: Callable[[Path], Any],
    tables_of: Callable[[Any], Any],
) -> None:
    tables = tables_of(trust(read_report(exact_run)))

    # Benchmarks in config order, tags in the order of TrustTag; gamma and commitment are empty.
    assert list(tables) == [
        BETA,
        ALPHA,
        "Tag: temporal",
        "Tag: abstention",
        "Tag: conflict",
        "Tag: provenance",
    ]


def test_the_cells_of_the_benchmark_and_tag_tables(
    exact_run: Path,
    read_report: Callable[[Path], Any],
    tables_of: Callable[[Any], Any],
) -> None:
    tables = tables_of(trust(read_report(exact_run)))

    # beta: no abstention and nothing unanswerable, so no Abstention F1. The baseline cites
    # nothing: no precision (den 0), recall 0. One of zulu's two citations is evidence: 50 %.
    beta = [
        head(
            "Accuracy",
            "False statements",
            "Conflicts surfaced",
            "Citation precision",
            "Citation recall",
            "Attribution",
        ),
        line(
            ZULU,
            grey("100.0", 2),
            grey("0.0", 2),
            grey("100.0", 2),
            grey("50.0", 2),
            grey("100.0", 2),
            grey("100.0", 2),
        ),
        line(
            RAW,
            grey("0.0", 2),
            grey("100.0", 2),
            grey("0.0", 2),
            NO,
            grey("0.0", 2),
            grey("0.0", 2),
        ),
    ]
    # alpha: unanswerable probes without evidence; zulu abstains, so it states nothing.
    alpha = [
        head("Accuracy", "False statements", "Abstention F1"),
        line(ZULU, grey("100.0", 3), NO, grey("100.0", 3)),
        line(RAW, grey("0.0", 3), grey("100.0", 3), grey("0.0", 3)),
    ]
    assert tables.get(BETA) == beta
    assert tables.get(ALPHA) == alpha
    assert tables.get("Tag: temporal") == alpha
    assert tables.get("Tag: abstention") == alpha
    assert tables.get("Tag: conflict") == beta
    assert tables.get("Tag: provenance") == beta


def test_the_panel_says_how_to_read_the_numbers(
    exact_run: Path, read_report: Callable[[Path], Any]
) -> None:
    text = trust(read_report(exact_run)).outside_tables.lower()

    assert "interval" in text
    assert re.search(r"gr[ae]y", text) and "30" in text
    lower = r"(fewer|lower|less)"
    assert re.search(rf"false statement[^.]*\b{lower}\b|\b{lower}\b[^.]*false statement", text), (
        text
    )
    assert re.search(r"(higher|more)[^.]*better|better[^.]*(higher|more)", text), text
    assert re.search(r"benchmark[^.]*(same|equal)|(same|equal)[^.]*benchmark", text), text


def test_the_panel_warns_where_a_number_can_mislead(
    exact_run: Path, read_report: Callable[[Path], Any]
) -> None:
    section = trust(read_report(exact_run))
    # The text outside the tables, cut at every table: texts[i] follows the i-th table.
    texts = [""]

    def collect(node: Any) -> None:
        for child in node.children:
            if isinstance(child, str):
                texts[-1] += child
            elif child.tag == "table":
                texts.append("")
            else:
                collect(child)

    collect(section)
    texts = [" ".join(text.split()).lower() for text in texts]
    captions = [table.one("caption").text for table in section.all("table")]
    first_tag = next(i for i, caption in enumerate(captions) if caption.startswith("Tag:"))
    assert first_tag > 0, captions
    above = texts[0]
    # From the end of the last benchmark table on: before, between or after the tag tables.
    by_tags = " ".join(texts[first_tag:])

    # Probes that all agree give one point, which is no certainty.
    assert re.search(r"(single|one) point", above), above
    assert "certain" in above, above
    # What Abstention F1 shows without unanswerable questions.
    near = [
        above[max(0, found.start() - 250) : found.end() + 250]
        for found in re.finditer("abstention f1", above)
    ]
    assert any(
        "unanswerable" in part
        and "abstain" in part
        and re.search(r"(?<![\d.])0(\.0)? ?%", part)
        and re.search(r"dash|–", part)
        for part in near
    ), above
    # A row of a tag table rests only on the benchmarks in which the arm has probes that count.
    assert re.search(r"different (sets of )?benchmarks", by_tags), by_tags


def test_a_tag_weighs_each_benchmark_the_same_and_counts_the_arms_that_cover_it(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    config = config_of(benchmarks=[BETA, ALPHA], arms=[*two_arms(), curated(ALPHA)])
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add_case(store, BETA, "p1", {ZULU: ["correct"], RAW: ["correct"]}, tags=["update"])
        add_case(store, BETA, "p2", {ZULU: ["correct"]}, tags=["scope"])
        for name in ("p1", "p2", "p3", "p4"):
            answers = {ZULU: ["incorrect"], CURATED: ["correct"]}
            add_case(store, ALPHA, name, answers, tags=["update"])

    tables = tables_of(trust(read_report(run_dir)))

    assert list(tables) == [BETA, ALPHA, "Tag: update", "Tag: scope"]
    both = head("Accuracy", "False statements")
    # raw covers alpha and has no data there; curated does not cover beta: no row.
    assert tables[ALPHA] == [
        both,
        line(ZULU, grey("0.0", 4), grey("100.0", 4)),
        line(RAW, NO, NO),
        line(CURATED, grey("100.0", 4), grey("0.0", 4)),
    ]
    assert [row[0][0] for row in tables[BETA]] == ["Arm", ZULU, RAW]
    # zulu: (100 + 0) / 2 = 50 over 5 probes, pooled it would be 20. raw has data in beta only,
    # curated covers alpha alone of the two.
    assert tables["Tag: update"] == [
        both,
        line(ZULU, grey("50.0", 5), grey("50.0", 5)),
        line(RAW, grey("100.0", 1), grey("0.0", 1)),
        line(CURATED, grey("100.0", 4), grey("0.0", 4)),
    ]
    # Only beta has probes with this tag, which curated does not cover.
    assert tables["Tag: scope"] == [
        both,
        line(ZULU, grey("100.0", 1), grey("0.0", 1)),
        line(RAW, NO, NO),
    ]


def test_a_cell_is_grey_below_30_of_its_own_probes(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    run_dir = new_run(config_of(benchmarks=[ALPHA]))
    with ResultStore(run_dir) as store:
        # Of 35 probes zulu answers 29 and folder-raw 30, all wrongly; the rest they abstain on.
        for i in range(35):
            answers = {
                ZULU: ["incorrect" if i < 29 else "abstained_bad"],
                RAW: ["incorrect" if i < 30 else "abstained_bad"],
            }
            add_case(store, ALPHA, f"p{i:02d}", answers, tags=["update"])

    tables = tables_of(trust(read_report(run_dir)))

    expected = [
        head("Accuracy", "False statements", "Abstention F1"),
        line(ZULU, solid("0.0", 35), grey("100.0", 29), grey("0.0", 6)),
        line(RAW, solid("0.0", 35), solid("100.0", 30), grey("0.0", 5)),
    ]
    assert tables == {ALPHA: expected, "Tag: update": expected}


def test_native_instances_and_tta_attempts_are_not_in_the_tables(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    run_dir = new_run(config_of(benchmarks=[ALPHA]))
    late = {"label": "incorrect", "tta_offset": 10}
    with ResultStore(run_dir) as store:
        add_case(store, ALPHA, "p1", {ZULU: ["correct", late], RAW: ["correct"]})
        add_case(store, ALPHA, "p2", {ZULU: [late]}, tags=["temporal"])
        add_case(
            store,
            ALPHA,
            "n1",
            {ZULU: ["incorrect"], RAW: ["incorrect"]},
            tags=["scope"],
            protocol="native",
        )

    tables = tables_of(trust(read_report(run_dir)))

    assert tables == {
        ALPHA: [
            head("Accuracy", "False statements"),
            line(ZULU, grey("100.0", 1), grey("0.0", 1)),
            line(RAW, grey("100.0", 1), grey("0.0", 1)),
        ]
    }


# --- the numbers are those of memh.scoring ---


def mixed_run(
    run_dir: Path,
    add_case: Callable[..., None],
    add_probes: Callable[..., None],
) -> None:
    """Varied answers to 45 probes and 33 days, so that every interval has a width."""
    rng = random.Random(23)
    labels = ["correct", "incorrect", "partial", "abstained_ok", "abstained_bad"]
    with ResultStore(run_dir) as store:
        for i in range(45):
            unanswerable = i % 5 == 0
            answers = {
                arm: [
                    {
                        "label": rng.choice(labels),
                        "surfaced": rng.random() < 0.5,
                        "cites": rng.sample(
                            ["src-0001", "src-0002", "src-0003"], rng.randint(0, 2)
                        ),
                    }
                    for _ in range(3)
                ]
                for arm in (ZULU, RAW)
            }
            add_case(
                store,
                ALPHA,
                f"p{i:02d}",
                answers,
                tags=["provenance"] if i % 3 == 0 else ["update"],
                conflict=i % 4 == 0,
                unanswerable=unanswerable,
                evidence=[] if unanswerable else ["src-0001", "src-0002"],
            )
        names = [f"d{i:02d}" for i in range(33)]
        add_probes(store, PM, *names)
        units = []
        for name in names:
            for arm in (ZULU, RAW):
                attempt = Attempt(
                    probe_id=f"{PM}-{name}",
                    instance_id=f"{PM}-i1",
                    benchmark=PM,
                    arm=arm,
                    repeat=0,
                    seed=1,
                )
                scores = {key: float(rng.randint(1, 30)) for key in ("tp", "fp", "fn")}
                units.append(UnitRecord(attempt, scores, [], [], []))
        store.add_units(units)


@pytest.mark.parametrize("seed", [11, -3])
def test_the_cells_are_the_estimates_of_scoring_with_the_runs_alpha_and_seed(
    seed: int,
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    add_case: Callable[..., None],
    add_probes: Callable[..., None],
    tables_of: Callable[[Any], Any],
) -> None:
    from memh.scoring.intervals import estimates

    goalpost = config_of().goalpost.model_copy(update={"alpha": 0.2})
    run_dir = new_run(config_of(benchmarks=[ALPHA, PM], seed=seed, goalpost=goalpost))
    mixed_run(run_dir, add_case, add_probes)

    tables = tables_of(trust(read_report(run_dir)))

    with ResultStore(run_dir) as store:
        rows = {arm: trust_table(store, arm) for arm in (ZULU, RAW)}
    selections = {
        ALPHA: lambda r: r.benchmark == ALPHA,
        PM: lambda r: r.benchmark == PM,
        "Tag: update": lambda r: "update" in r.trust_tags,
        "Tag: provenance": lambda r: "provenance" in r.trust_tags,
    }
    # The days have no tags.
    assert list(tables) == list(selections)
    other_seed_differs, other_alpha_differs = False, False
    for caption, wanted in selections.items():
        found = {arm: [r for r in table if wanted(r)] for arm, table in rows.items()}
        values = {
            arm: estimates(one, list(COLUMNS), alpha=0.2, seed=seed) for arm, one in found.items()
        }
        metrics = [m for m in COLUMNS if any(values[arm][m] is not None for arm in values)]
        expected = [head(*(COLUMNS[m] for m in metrics))]
        expected += [line(arm, *(shown(values[arm][m]) for m in metrics)) for arm in values]
        assert tables[caption] == expected, caption
        for arm, one in found.items():
            reseeded = estimates(one, metrics, alpha=0.2, seed=seed + 1)
            widened = estimates(one, metrics, alpha=0.05, seed=seed)
            other_seed_differs |= any(shown(reseeded[m]) != shown(values[arm][m]) for m in metrics)
            other_alpha_differs |= any(shown(widened[m]) != shown(values[arm][m]) for m in metrics)
    assert other_seed_differs and other_alpha_differs
    # All seven columns, in the stated order.
    assert tables[ALPHA][0] == head(*COLUMNS.values())


# --- arms without data, empty panels and escaping ---


def render_panel(run_dir: Path, config: Any) -> Markup:
    from memh.report.panels import trust as panel

    with ResultStore(run_dir) as store:
        rendered = panel.render(store, context(config))
    assert isinstance(rendered, Markup)
    return rendered


def test_the_panel_renders_one_section(
    exact_run: Path,
    config_of: Callable[..., Any],
    parse_html: Callable[[str], Any],
) -> None:
    rendered = render_panel(exact_run, config_of(benchmarks=[BETA, ALPHA, GAMMA]))

    top = [child for child in parse_html(rendered).children if not isinstance(child, str)]
    assert [(node.tag, node.attrs.get("id")) for node in top] == [("section", "trust")]


def test_a_run_that_was_not_judged_has_no_panel(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    add_case: Callable[..., None],
) -> None:
    config = config_of()
    run_dir = new_run(config)
    assert render_panel(run_dir, config) == ""

    with ResultStore(run_dir) as store:
        add_case(
            store, ALPHA, "p1", {ZULU: ["correct"], RAW: ["correct"]}, tags=["update"], judged=False
        )

    assert render_panel(run_dir, config) == ""


def test_names_are_escaped(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    add_case: Callable[..., None],
    parse_html: Callable[[str], Any],
    tables_of: Callable[[Any], Any],
) -> None:
    benchmark, arm = 'a<b>&"c', "<em>x&y"
    # Arm names are validated, so this one is made without validation.
    odd = ExternalArm.model_construct(
        type="external", name=arm, mcp="stdio:x", control="http://control.invalid", benchmarks=None
    )
    config = config_of(benchmarks=[benchmark]).model_copy(update={"arms": [odd]})
    run_dir = new_run(config_of(benchmarks=[benchmark]))
    with ResultStore(run_dir) as store:
        add_case(store, benchmark, "p1", {arm: ["correct"]})

    root = parse_html(render_panel(run_dir, config))

    assert root.all("em", "b") == []
    tables = tables_of(root)
    assert list(tables) == [benchmark]
    assert [row[0][0] for row in tables[benchmark]] == ["Arm", arm]
