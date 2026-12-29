"""Tests for the compare panel and for building a report that compares two runs."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.config import ExternalArm, FolderArm, Limits, RunConfig, Trim
from memh.report import build
from memh.report.context import ReportContext
from memh.schema import Answer, Judgment, Probe, Validation
from memh.store import Attempt, ResultStore, RunMeta

ALPHA, BETA = "alpha-bench", "beta-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
# Without digits, so that a count in the text cannot be taken for a part of an ID.
THIS, OTHER = "this-run", "other-run"
MINUS = "\u2212"
HEADER = [
    "Metric",
    "Benchmark",
    "This run",
    "Other run",
    "Difference",
    "Interval",
    "Probes",
    "Result",
]
BETTER, WORSE, SAME = "better", "worse", "no clear difference"
HASHES = {
    "alpha-bench/data.json": "1f2e3d4c5b6a" + "0" * 52,
    "beta-bench/data.json": "9a8b7c6d5e4f" + "1" * 52,
}


@dataclass
class Try:
    label: str | None = "correct"
    tokens: int = 10
    turns: int = 1
    surfaced: bool | None = None


Fill = Callable[[ResultStore], None]


def add(
    store: ResultStore,
    benchmark: str,
    name: str,
    answers: dict[str, list[Try]],
    *,
    question: str = "q?",
    conflict: bool = False,
    judge: str = "judge-model-y2",
) -> None:
    probe_id, instance = f"{benchmark}-{name}", f"{benchmark}-{name}-i"
    probe = Probe(
        probe_id=probe_id,
        instance_id=instance,
        question=question,
        gold_answers=["g"],
        answer_kind="short",
        category="single",
        trust_tags=[],
        conflict={"kind": "static", "values": ["a", "b"]} if conflict else None,
    )
    store.add_instance(benchmark, instance, [probe], {})
    for arm, tries in answers.items():
        for repeat, one in enumerate(tries):
            attempt = Attempt(
                probe_id=probe_id,
                instance_id=instance,
                benchmark=benchmark,
                arm=arm,
                repeat=repeat,
                seed=1,
                answer=Answer(status="answered", answer="x", confidence=0.5),
                tokens_in=one.tokens - 3,
                tokens_out=3,
                turns=one.turns,
            )
            store.add_attempt(attempt)
            if one.label is not None:
                judgment = Judgment(
                    label=one.label,  # type: ignore[arg-type]
                    rationale="why",
                    surfaced_conflict=one.surfaced,
                    method="llm",
                )
                store.add_judgment(attempt.key(), judge, judgment)


def external(name: str) -> ExternalArm:
    return ExternalArm(type="external", name=name, mcp="stdio:x", control="http://c.invalid")


RAW_ARM = FolderArm(type="folder", variant="raw")


@dataclass
class Run:
    path: Path
    config: RunConfig
    meta: RunMeta


@pytest.fixture
def make(tmp_path: Path, config_of: Callable[..., RunConfig]) -> Callable[..., Run]:
    """Record a run whose judge passed the validation, unless `validated` is false."""

    def one(
        run_id: str,
        fill: Fill | None = None,
        config: RunConfig | None = None,
        *,
        validated: bool = True,
        version: str = "9.8.7-test",
        hashes: dict[str, str] | None = None,
    ) -> Run:
        config = config or config_of()
        meta = RunMeta(
            run_id=run_id,
            created_at=datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC),
            harness_version=version,
            dataset_hashes=HASHES if hashes is None else hashes,
        )
        path = tmp_path / run_id
        with ResultStore(path) as store:
            store.begin_run(config, meta)
            if fill is not None:
                fill(store)
            if validated:
                store.set_judge_validations(
                    [
                        Validation(
                            benchmark=name, judge_model=config.models.judge.model, status="passed"
                        )
                        for name in config.benchmarks
                    ]
                )
        return Run(path, config, meta)

    return one


def context(run: Run, **values: Any) -> ReportContext:
    return ReportContext(
        run_id=run.meta.run_id,
        created_at=run.meta.created_at,
        harness_version=run.meta.harness_version,
        git_commit=None,
        dataset_hashes=run.meta.dataset_hashes,
        notes={},
        config=run.config,
        run_dir=run.path,
        **values,
    )


@pytest.fixture
def render(parse_html: Callable[[str], Any]) -> Callable[..., Any]:
    """Render the panel of one run compared with another and return its section."""

    def one(this: Run, other: Run) -> Any:
        from memh.report.context import OtherRun
        from memh.report.panels import compare

        with ResultStore(this.path) as store, ResultStore(other.path) as second:
            ctx = context(this, compare=OtherRun(store=second, ctx=context(other)))
            rendered = compare.render(store, ctx)
        assert isinstance(rendered, Markup)
        root = parse_html(rendered)
        top = [child for child in root.children if not isinstance(child, str)]
        assert [(node.tag, node.attrs.get("id")) for node in top] == [("section", "compare")]
        return top[0]

    return one


def tables(section: Any) -> dict[str, list[list[str]]]:
    return {table.one("caption").text: table.rows() for table in section.all("table")}


def around_tables(section: Any) -> list[str]:
    """The text before the first table, between the tables and after the last one."""
    parts = [""]

    def walk(node: Any) -> None:
        for child in node.children:
            if isinstance(child, str):
                parts[-1] += child
            elif child.tag == "table":
                parts.append("")
            else:
                walk(child)

    walk(section)
    return [" ".join(part.split()) for part in parts]


def blocks(section: Any) -> list[str]:
    """The texts of the paragraphs, list items and notices."""
    return [
        node.text
        for node in section.walk()
        if node.tag in ("p", "li", "dd") or "notice" in node.attrs.get("class", "").split()
    ]


def differences(section: Any) -> list[str]:
    """The entries of the list under "The runs also differ in"; none without that heading."""
    nodes = list(section.walk())
    headed = [
        position
        for position, node in enumerate(nodes)
        if "The runs also differ in"
        in " ".join("".join(c for c in node.children if isinstance(c, str)).split())
    ]
    if not headed:
        return []
    found = next(node for node in nodes[headed[0] :] if node.tag in ("ul", "ol", "dl"))
    if found.tag != "dl":
        return [item.text for item in found.all("li")]
    entries: list[str] = []
    for child in found.walk():
        if child.tag == "dt":
            entries.append(child.text)
        elif child.tag == "dd":
            entries[-1] += " " + child.text
    return entries


def plain(cell: str) -> str:
    """A number of medians may or may not end in ".0"."""
    return re.sub(r"\.0(?!\d)", "", cell)


# --- the context and the order of the panels ---


def test_the_panel_stands_directly_after_the_verdict() -> None:
    from memh.report.panels import compare, verdict

    assert build.PANELS.index(compare.render) == build.PANELS.index(verdict.render) + 1


def test_without_another_run_the_panel_is_empty(make: Callable[..., Run]) -> None:
    from memh.report.panels import compare

    run = make(THIS, numbers_this)
    with ResultStore(run.path) as store:
        rendered = compare.render(store, context(run))

    assert isinstance(rendered, Markup)
    assert rendered == ""


# --- numbers ---


def numbers_this(store: ResultStore) -> None:
    for index, name in enumerate(("a1", "a2", "a3", "a4")):
        tries = [Try("correct", 100 * (index + 1), 2, surfaced=True)]
        add(store, ALPHA, name, {ZULU: tries, RAW: [Try()]}, conflict=index < 2)
    for index, name in enumerate(("b1", "b2")):
        tokens = 1000 * (index + 1)
        tries = [Try("incorrect", tokens, 4), Try("correct", tokens, 4)]
        add(store, BETA, name, {ZULU: tries, RAW: [Try()]})


def numbers_other(store: ResultStore) -> None:
    for index, name in enumerate(("a1", "a2", "a3", "a4")):
        base = 100 * (index + 1) + 120
        tries = [
            Try("correct", base, 5, surfaced=False),
            Try("incorrect", base + 1, 5, surfaced=False),
        ]
        add(store, ALPHA, name, {ZULU: tries, RAW: [Try()]}, conflict=index < 2)
    for index, name in enumerate(("b1", "b2")):
        base = 899 + 1000 * index
        tries = [Try("correct", base, 4), Try("correct", base + 1, 4)]
        add(store, BETA, name, {ZULU: tries, RAW: [Try()]})


ACC, FALSE, CONFLICT = "Accuracy", "False statements", "Conflicts surfaced"
TOKENS, TURNS = "Tokens per probe, median", "Turns per probe, median"

# Every probe of a benchmark has the same difference, so each interval is one point.
#
# accuracy: alpha 100% against 50%, beta 50% against 100%. Composite 75% against 75%
#   (pooled over probes it would be 83.3% against 66.7%).
# false statements: alpha 0% against 50%, beta 50% against 0%. Composite 25% against 25%.
# conflicts: a1 and a2 of alpha only, 100% against 0%, so there is no composite. "Probes" is
#   the number of pairs of the comparison, which is all four probes of alpha.
# tokens: alpha median of 100..400 = 250 against median of 220.5, 320.5, 420.5, 520.5 = 370.5;
#   beta 1500 against 1399.5; composite 875 against 885.
# turns: alpha 2 against 5, beta 4 against 4, composite 3 against 4.5.
# The benchmarks follow the config of this run, which has beta first.
SHARES = [
    [ACC, "All", "75.0%", "75.0%", "0.0 points", "0.0 to 0.0", "6", SAME],
    [ACC, BETA, "50.0%", "100.0%", "−50.0 points", "−50.0 to −50.0", "2", WORSE],
    [ACC, ALPHA, "100.0%", "50.0%", "50.0 points", "50.0 to 50.0", "4", BETTER],
    [FALSE, "All", "25.0%", "25.0%", "0.0 points", "0.0 to 0.0", "6", SAME],
    [FALSE, BETA, "50.0%", "0.0%", "50.0 points", "50.0 to 50.0", "2", WORSE],
    [FALSE, ALPHA, "0.0%", "50.0%", "−50.0 points", "−50.0 to −50.0", "4", BETTER],
    [CONFLICT, ALPHA, "100.0%", "0.0%", "100.0 points", "100.0 to 100.0", "4", BETTER],
]
MEDIANS = [
    [TOKENS, "All", "875", "885", "−10", "−10 to −10", "6", BETTER],
    [TOKENS, BETA, "1500", "1399.5", "100.5", "100.5 to 100.5", "2", WORSE],
    [TOKENS, ALPHA, "250", "370.5", "−120.5", "−120.5 to −120.5", "4", BETTER],
    [TURNS, "All", "3", "4.5", "−1.5", "−1.5 to −1.5", "6", BETTER],
    [TURNS, BETA, "4", "4", "0", "0 to 0", "2", SAME],
    [TURNS, ALPHA, "2", "5", "−3", "−3 to −3", "4", BETTER],
]


@pytest.fixture
def numbers(
    make: Callable[..., Run], config_of: Callable[..., RunConfig], render: Callable[..., Any]
) -> Any:
    this = make(THIS, numbers_this, config_of(benchmarks=[BETA, ALPHA]))
    other = make(OTHER, numbers_other, config_of(benchmarks=[ALPHA, BETA]))
    return render(this, other)


def test_the_heading_names_the_other_run_and_a_sentence_explains(numbers: Any) -> None:
    headings = [node.text for node in numbers.all("h2", "h3")]

    assert f"Compared with {OTHER}" in headings
    before = around_tables(numbers)[0].lower()
    assert "minus" in before and "both" in before


def test_each_pair_has_a_table_in_the_order_of_this_run(numbers: Any) -> None:
    found = tables(numbers)

    assert list(found) == [ZULU, RAW]
    assert found[ZULU][0] == HEADER
    assert found[RAW][0] == HEADER


def test_the_rows_and_numbers_of_shares(numbers: Any) -> None:
    rows = tables(numbers)[ZULU][1:]

    assert rows[: len(SHARES)] == SHARES


def test_the_rows_and_numbers_of_medians(numbers: Any) -> None:
    rows = tables(numbers)[ZULU][1 + len(SHARES) :]

    # "This run" and "Other run" are shown by `number`, exactly.
    assert [row[:4] for row in rows] == [row[:4] for row in MEDIANS]
    assert [[plain(cell) for cell in row] for row in rows] == MEDIANS


def test_negative_numbers_have_a_real_minus_and_positive_ones_no_sign(numbers: Any) -> None:
    for rows in tables(numbers).values():
        for row in rows[1:]:
            for cell in row[2:6]:
                assert "-" not in cell and "+" not in cell, row


def test_an_arm_without_a_difference_is_neither_better_nor_worse(numbers: Any) -> None:
    rows = tables(numbers)[RAW][1:]

    assert rows
    assert {row[7] for row in rows} == {SAME}
    assert {plain(row[4]).removesuffix(" points") for row in rows} == {"0"}
    # No probe of folder-raw is judged for a conflict surfaced, but the conflicts count.
    assert [row[1] for row in rows if row[0] == ACC] == ["All", BETA, ALPHA]


def test_the_probes_compared_are_below_each_table(numbers: Any) -> None:
    parts = around_tables(numbers)

    assert len(parts) == 3
    for part in parts[1:]:
        assert "6 probes compared" in part
        assert not re.search(r"\b0\b", part), part
        assert "chang" not in part.lower(), part
    assert differences(numbers) == []
    assert "differ in" not in numbers.text
    assert not [text for text in blocks(numbers) if "judge" in text.lower()]


def test_with_one_benchmark_there_is_no_composite_row(
    make: Callable[..., Run], config_of: Callable[..., RunConfig], render: Callable[..., Any]
) -> None:
    config = config_of(benchmarks=[ALPHA])

    def fill(store: ResultStore) -> None:
        add(store, ALPHA, "p", {ZULU: [Try()], RAW: [Try()]})

    section = render(make(THIS, fill, config), make(OTHER, fill, config))

    rows = tables(section)[ZULU][1:]
    # No conflict probe, so no row for conflicts.
    assert [(row[0], row[1]) for row in rows] == [
        (ACC, ALPHA),
        (FALSE, ALPHA),
        (TOKENS, ALPHA),
        (TURNS, ALPHA),
    ]


def test_metrics_that_cannot_be_compared_have_no_row(
    make: Callable[..., Run], render: Callable[..., Any]
) -> None:
    def judged(store: ResultStore) -> None:
        add(store, ALPHA, "p", {ZULU: [Try()], RAW: [Try()]})

    def unjudged(store: ResultStore) -> None:
        add(store, ALPHA, "p", {ZULU: [Try(None)], RAW: [Try(None)]})

    section = render(make(THIS, judged), make(OTHER, unjudged))

    assert [row[0] for row in tables(section)[ZULU][1:]] == [TOKENS, TURNS]


def test_a_pair_without_any_row_has_a_sentence_instead_of_a_table(
    make: Callable[..., Run], render: Callable[..., Any]
) -> None:
    def this(store: ResultStore) -> None:
        add(store, ALPHA, "p", {ZULU: [Try()], RAW: [Try()]})

    def other(store: ResultStore) -> None:
        add(store, ALPHA, "p", {RAW: [Try()]})

    section = render(make(THIS, this), make(OTHER, other))

    assert list(tables(section)) == [RAW]
    assert [text for text in blocks(section) if ZULU in text]


def test_the_counts_of_probes_left_out(
    make: Callable[..., Run], render: Callable[..., Any]
) -> None:
    good = [Try()]

    # zulu-mem: 7 matched, 3 changed, 5 only here. folder-raw: 4 matched, 2 only there.
    def this(store: ResultStore) -> None:
        for index in range(7):
            add(store, ALPHA, f"m{index}", {ZULU: good})
        for index in range(3):
            add(store, ALPHA, f"c{index}", {ZULU: good})
        for index in range(5):
            add(store, ALPHA, f"t{index}", {ZULU: good})
        for index in range(4):
            add(store, BETA, f"r{index}", {RAW: good})

    def other(store: ResultStore) -> None:
        for index in range(7):
            add(store, ALPHA, f"m{index}", {ZULU: good})
        for index in range(3):
            add(store, ALPHA, f"c{index}", {ZULU: good}, question="another?")
        for index in range(4):
            add(store, BETA, f"r{index}", {RAW: good})
        for index in range(2):
            add(store, BETA, f"o{index}", {RAW: good})

    _, zulu, raw = around_tables(render(make(THIS, this), make(OTHER, other)))

    assert "7 probes compared" in zulu
    assert re.search(r"\b3\b", zulu) and "chang" in zulu.lower(), zulu
    assert re.search(r"\b5\b", zulu) and "only" in zulu.lower(), zulu
    assert "4 probes compared" in raw
    assert re.search(r"\b2\b", raw) and "only" in raw.lower(), raw
    assert "chang" not in raw.lower() and not re.search(r"\b0\b", raw), raw


def test_a_renamed_arm_is_captioned_with_both_names(
    make: Callable[..., Run], config_of: Callable[..., RunConfig], render: Callable[..., Any]
) -> None:
    def fill(name: str) -> Fill:
        return lambda store: add(store, ALPHA, "p", {name: [Try()], RAW: [Try()]})

    this = make(THIS, fill("brain-v2"), config_of(arms=[external("brain-v2"), RAW_ARM]))
    other = make(OTHER, fill("brain-v1"), config_of(arms=[external("brain-v1"), RAW_ARM]))

    assert list(tables(render(this, other))) == ["brain-v2 against brain-v1", RAW]


def test_arms_without_a_partner_are_named_with_their_run(
    make: Callable[..., Run], config_of: Callable[..., RunConfig], render: Callable[..., Any]
) -> None:
    def fill(store: ResultStore) -> None:
        add(store, ALPHA, "p", {RAW: [Try()]})

    this = make(THIS, fill, config_of(arms=[external("delta-x"), external("echo-x"), RAW_ARM]))
    other = make(OTHER, fill, config_of(arms=[external("kilo-y"), RAW_ARM]))

    section = render(this, other)

    assert list(tables(section)) == [RAW]
    for name, run in (("delta-x", "this"), ("echo-x", "this"), ("kilo-y", "other")):
        found = [text for text in blocks(section) if name in text]
        assert any(re.search(rf"{run}[- ]run", text, re.IGNORECASE) for text in found), name
    assert "no arm in common" not in section.text.lower()


def test_runs_without_any_pair_say_so(
    make: Callable[..., Run], config_of: Callable[..., RunConfig], render: Callable[..., Any]
) -> None:
    this = make(THIS, None, config_of(arms=[FolderArm(type="folder", variant="curated")]))
    other = make(OTHER, None, config_of(arms=[RAW_ARM]))

    section = render(this, other)

    assert section.all("table") == []
    assert "no arm in common" in section.text.lower()
    assert "folder-curated" in section.text and RAW in section.text


def test_names_are_escaped(
    make: Callable[..., Run], config_of: Callable[..., RunConfig], render: Callable[..., Any]
) -> None:
    benchmark = 'a<b>&"c'
    config = config_of(benchmarks=[benchmark])

    def fill(store: ResultStore) -> None:
        add(store, benchmark, "p", {ZULU: [Try()]})

    this = make(THIS, fill, config, hashes={"<i>one</i>": "a" * 64})
    other = make(OTHER, fill, config, hashes={"<i>one</i>": "b" * 64})

    section = render(this, other)

    assert section.all("b", "i") == []
    assert tables(section)[ZULU][1][1] == benchmark
    assert "<i>one</i>" in " ".join(differences(section))


# --- what else differs ---


def with_models(config: RunConfig, role: str, model: str) -> RunConfig:
    endpoint = getattr(config.models, role).model_copy(update={"model": model})
    return config.model_copy(update={"models": config.models.model_copy(update={role: endpoint})})


# name -> (change of the other config, words of which one names it, both values)
CHANGES: dict[str, tuple[Callable[[RunConfig], RunConfig], tuple[str, ...], tuple[str, str]]] = {
    "agent": (
        lambda c: with_models(c, "agent", "agent-model-w7"),
        ("agent",),
        ("agent-model-x1", "agent-model-w7"),
    ),
    "judge": (
        lambda c: with_models(c, "judge", "judge-model-z3"),
        ("judge",),
        ("judge-model-y2", "judge-model-z3"),
    ),
    "repeats": (lambda c: c.model_copy(update={"repeats": 19}), ("repeat",), ("17", "19")),
    "seed": (lambda c: c.model_copy(update={"seed": 777}), ("seed",), ("424242", "777")),
    "context reset": (
        lambda c: c.model_copy(update={"context_reset": "n_sources:5"}),
        ("reset",),
        ("session", "n_sources:5"),
    ),
    "limits": (
        lambda c: c.model_copy(update={"limits": Limits(max_steps_answer=31)}),
        ("limit", "step"),
        ("12", "31"),
    ),
}


def assert_entry(entries: Sequence[str], words: Sequence[str], values: Sequence[str]) -> None:
    found = [
        entry
        for entry in entries
        if any(word in entry.lower() for word in words) and all(v in entry for v in values)
    ]
    assert found, (words, values, entries)


@pytest.mark.parametrize("name", CHANGES)
def test_one_difference_is_listed_alone(
    name: str,
    make: Callable[..., Run],
    config_of: Callable[..., RunConfig],
    render: Callable[..., Any],
) -> None:
    change, words, values = CHANGES[name]

    section = render(make(THIS, None, config_of()), make(OTHER, None, change(config_of())))

    entries = differences(section)
    assert len(entries) == 1, entries
    assert_entry(entries, words, values)


def test_all_differences_are_listed_together(
    make: Callable[..., Run],
    config_of: Callable[..., RunConfig],
    render: Callable[..., Any],
) -> None:
    changed = config_of()
    for change, _, _ in CHANGES.values():
        changed = change(changed)
    this = make(THIS, None, config_of())
    other = make(OTHER, None, changed, version="10.0.1-test")

    entries = differences(render(this, other))

    for _, words, values in CHANGES.values():
        assert_entry(entries, words, values)
    assert_entry(entries, ("version",), ("9.8.7-test", "10.0.1-test"))


def test_the_harness_version_is_listed(
    make: Callable[..., Run], render: Callable[..., Any]
) -> None:
    section = render(make(THIS), make(OTHER, version="10.0.1-test"))

    entries = differences(section)
    assert len(entries) == 1, entries
    assert_entry(entries, ("version",), ("9.8.7-test", "10.0.1-test"))


def test_datasets_are_listed_by_name_without_their_hashes(
    make: Callable[..., Run], render: Callable[..., Any]
) -> None:
    changed = HASHES | {"beta-bench/data.json": "c0ffee" + "2" * 58, "gamma/new.json": "d" * 64}

    section = render(make(THIS), make(OTHER, hashes=changed))

    listed = " ".join(differences(section))
    assert "beta-bench/data.json" in listed
    # Only the other run used gamma, which is no other content of a file.
    assert "gamma/new.json" not in listed
    assert "alpha-bench/data.json" not in listed
    assert "9a8b7c" not in section.text and "c0ffee" not in section.text


def test_runs_that_differ_only_in_other_things_have_no_list(
    make: Callable[..., Run],
    config_of: Callable[..., RunConfig],
    render: Callable[..., Any],
) -> None:
    other = make(OTHER, None, config_of(run_name="Another name", concurrency=9))

    section = render(make(THIS), other)

    assert "differ in" not in section.text


SMALL = Trim(instances=2, probes=3, sources=8)
SMALL_TEXT = "instances 2, probes 3, sources 8"


# (trim of this run, trim of the other, the text of each)
@pytest.mark.parametrize(
    ("mine", "theirs", "values"),
    [
        pytest.param(SMALL, None, (SMALL_TEXT, "none"), id="trim against none"),
        pytest.param(None, SMALL, ("none", SMALL_TEXT), id="none against trim"),
        pytest.param(
            SMALL,
            Trim(instances=5),
            (SMALL_TEXT, "instances 5, probes all, sources all"),
            id="no limits",
        ),
        pytest.param(
            Trim(instances=4, sources=7),
            Trim(instances=4, probes=6),
            ("instances 4, probes all, sources 7", "instances 4, probes 6, sources all"),
            id="one limit each",
        ),
    ],
)
def test_trim_is_listed_if_the_config_has_it_and_it_differs(
    mine: Trim | None,
    theirs: Trim | None,
    values: tuple[str, str],
    make: Callable[..., Run],
    config_of: Callable[..., RunConfig],
    render: Callable[..., Any],
) -> None:
    this = make(THIS, None, config_of(trim=mine))
    other = make(OTHER, None, config_of(trim=theirs))

    entries = differences(render(this, other))

    assert len(entries) == 1, entries
    assert_entry(entries, ("trim",), values)
    assert "=" not in entries[0] and "None" not in entries[0], entries


@pytest.mark.parametrize(
    "trim",
    [
        pytest.param({"instances": 2, "probes": 3, "sources": 8}, id="with limits"),
        pytest.param({"instances": 5}, id="no limits"),
    ],
)
def test_equal_trims_are_not_listed(
    trim: dict[str, int],
    make: Callable[..., Run],
    config_of: Callable[..., RunConfig],
    render: Callable[..., Any],
) -> None:
    this = make(THIS, None, config_of(trim=Trim(**trim)))
    other = make(OTHER, None, config_of(trim=Trim(**trim)))

    section = render(this, other)

    assert differences(section) == []
    assert "differ in" not in section.text


def test_the_size_of_each_benchmark_is_listed_if_it_differs(
    make: Callable[..., Run],
    config_of: Callable[..., RunConfig],
    render: Callable[..., Any],
) -> None:
    def sized(locomo: str, longmemeval: str) -> RunConfig:
        benchmarks = {"locomo": {"size": locomo}, "longmemeval": {"size": longmemeval}}
        return config_of().model_copy(update={"benchmarks": benchmarks})

    this = make(THIS, None, sized("small", "medium"))
    other = make(OTHER, None, sized("full", "medium"))

    entries = differences(render(this, other))

    # longmemeval has the same size in both runs.
    assert len(entries) == 1, entries
    assert "locomo" in entries[0].lower(), entries
    assert "small" in entries[0] and "full" in entries[0], entries


def test_the_panel_has_one_entry_for_sizes_that_differ_alike(
    make: Callable[..., Run],
    config_of: Callable[..., RunConfig],
    render: Callable[..., Any],
) -> None:
    def sized(size: str) -> RunConfig:
        benchmarks = {name: {"size": size} for name in ("locomo", "longmemeval", "memtrack")}
        return config_of().model_copy(update={"benchmarks": benchmarks})

    this = make(THIS, None, sized("medium"))
    other = make(OTHER, None, sized("large"))

    entries = differences(render(this, other))

    assert len(entries) == 1, entries
    entry = entries[0]
    assert "size" in entry.lower() and "medium" in entry and "large" in entry, entry
    assert "locomo" not in entry, entry


def test_other_benchmarks_are_listed_after_the_context_reset(
    make: Callable[..., Run],
    config_of: Callable[..., RunConfig],
    render: Callable[..., Any],
) -> None:
    this = make(THIS, None, config_of(benchmarks=["gamma-bench", ALPHA]))
    changed = config_of(benchmarks=[ALPHA, BETA], context_reset="none", trim=Trim(instances=5))
    other = make(OTHER, None, changed)

    entries = differences(render(this, other))

    # Each in the order of its config, between the context reset and what follows it.
    assert len(entries) == 3, entries
    assert "reset" in entries[0].lower(), entries
    assert entries[1].startswith("Benchmarks"), entries
    assert "gamma-bench, alpha-bench" in entries[1], entries
    assert "alpha-bench, beta-bench" in entries[1], entries
    assert "trim" in entries[2].lower(), entries


# --- the judge ---


@pytest.mark.parametrize(
    ("this_passed", "other_passed"), [(False, True), (True, False), (False, False)]
)
def test_a_judge_that_did_not_pass_is_named_with_its_run(
    this_passed: bool,
    other_passed: bool,
    make: Callable[..., Run],
    render: Callable[..., Any],
) -> None:
    def fill(store: ResultStore) -> None:
        add(store, ALPHA, "p", {ZULU: [Try()], RAW: [Try()]})

    section = render(
        make(THIS, fill, validated=this_passed), make(OTHER, fill, validated=other_passed)
    )

    about = " | ".join(text for text in blocks(section) if "judge" in text.lower())
    assert bool(re.search(r"this[- ]run", about, re.IGNORECASE)) is not this_passed, about
    assert bool(re.search(r"other[- ]run", about, re.IGNORECASE)) is not other_passed, about


# --- building the report ---


@pytest.fixture
def two(make: Callable[..., Run], config_of: Callable[..., RunConfig]) -> tuple[Run, Run]:
    this = make(THIS, numbers_this, config_of(benchmarks=[BETA, ALPHA]))
    return this, make(OTHER, numbers_other)


def files(run: Run) -> dict[str, bytes]:
    """Every file of a run but the results, with its content."""
    return {
        str(path.relative_to(run.path)): path.read_bytes() if path.suffix != ".duckdb" else b""
        for path in run.path.rglob("*")
        if path.is_file()
    }


def test_the_report_compares_the_runs(
    two: tuple[Run, Run], parse_html: Callable[[str], Any]
) -> None:
    this, other = two

    path = build.build_report(this.path, compare=other.path)

    assert path == this.path / "report.html"
    page = parse_html(path.read_text(encoding="utf-8"))
    ids = page.section_ids()
    assert ids.index("compare") == ids.index("verdict") + 1
    section = page.by_id("compare")
    assert f"Compared with {OTHER}" in section.text
    # The same numbers as from the panel: this run first, the other second.
    rows = tables(section)[ZULU][1:]
    assert rows[: len(SHARES)] == SHARES


def test_the_context_of_the_other_run_is_complete(
    two: tuple[Run, Run], monkeypatch: pytest.MonkeyPatch
) -> None:
    this, other = two
    seen: list[tuple[Any, ...]] = []

    def panel(store: ResultStore, ctx: ReportContext) -> Markup:
        assert ctx.compare is not None
        (row,) = ctx.compare.store.query("SELECT run_id FROM runs")
        seen.append((ctx.run_id, row["run_id"], ctx.compare.ctx))
        return Markup("")

    monkeypatch.setattr(build, "PANELS", (panel,))

    build.build_report(this.path, other.path)

    ((mine, stored, ctx),) = seen
    assert (mine, stored) == (THIS, OTHER)
    assert ctx.run_id == OTHER
    assert ctx.run_dir == other.path
    assert ctx.config == other.config
    assert ctx.harness_version == "9.8.7-test"
    assert ctx.dataset_hashes == HASHES
    assert ctx.compare is None


def test_the_other_store_is_closed(two: tuple[Run, Run], monkeypatch: pytest.MonkeyPatch) -> None:
    this, other = two
    opened: list[tuple[int, Path]] = []
    closed: list[int] = []
    real_init, real_close = ResultStore.__init__, ResultStore.close

    def init(self: ResultStore, run_dir: Path) -> None:
        real_init(self, run_dir)
        opened.append((id(self), run_dir.resolve()))

    def close(self: ResultStore) -> None:
        closed.append(id(self))
        real_close(self)

    monkeypatch.setattr(ResultStore, "__init__", init)
    monkeypatch.setattr(ResultStore, "close", close)

    build.build_report(this.path, compare=other.path)

    assert other.path.resolve() in [path for _, path in opened]
    assert {ident for ident, _ in opened} <= set(closed)


def test_nothing_is_written_to_the_other_run(two: tuple[Run, Run]) -> None:
    this, other = two
    (other.path / "report.html").write_text("an older report", encoding="utf-8")
    (other.path / "exports").mkdir()
    (other.path / "exports" / "old.csv").write_text("old", encoding="utf-8")
    before = files(other)

    build.build_report(this.path, compare=other.path)

    assert files(other) == before
    assert sorted(p.name for p in other.path.iterdir()) == [
        "exports",
        "report.html",
        "results.duckdb",
    ]


def test_without_compare_the_page_is_as_before(
    two: tuple[Run, Run],
    parse_html: Callable[[str], Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from memh.report.panels import compare

    this, _ = two
    page = build.build_report(this.path).read_bytes()
    again = build.build_report(this.path, compare=None).read_bytes()
    others = tuple(panel for panel in build.PANELS if panel is not compare.render)
    assert len(others) == len(build.PANELS) - 1
    monkeypatch.setattr(build, "PANELS", others)
    before = build.build_report(this.path).read_bytes()

    assert page == before
    assert again == before
    assert "compare" not in parse_html(page.decode("utf-8")).section_ids()


@pytest.mark.parametrize("spelled", ["as it is", "another way"])
def test_a_run_cannot_be_compared_with_itself(two: tuple[Run, Run], spelled: str) -> None:
    this, _ = two
    again = this.path if spelled == "as it is" else this.path / ".." / this.path.name

    with pytest.raises(ValueError):
        build.build_report(this.path, compare=again)


def test_an_unknown_other_run_is_an_error_and_stays_empty(
    two: tuple[Run, Run], tmp_path: Path
) -> None:
    this, _ = two
    missing, empty, no_run = tmp_path / "missing", tmp_path / "empty", tmp_path / "no-run"
    empty.mkdir()
    with ResultStore(no_run):
        pass

    for directory in (missing, empty):
        with pytest.raises(FileNotFoundError):
            build.build_report(this.path, compare=directory)
    with pytest.raises(ValueError):
        build.build_report(this.path, compare=no_run)

    assert not missing.exists()
    assert list(empty.iterdir()) == []
