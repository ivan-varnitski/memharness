"""Tests for memh.report.build: one self-contained HTML table per benchmark."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
from plotly.offline import get_plotlyjs

from memh.config import Arm, ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.report.build import build_report
from memh.schema import Answer, Judgment, Probe
from memh.store import Attempt, ResultStore, RunMeta, UnitKey

ALPHA, BETA = "alpha-bench", "beta-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
RUN_ID = "zeta-20260301T120005"
DASH = "–"  # an en dash
HEADINGS = {f"h{level}" for level in range(1, 7)}


# Reading the page


@dataclass
class Table:
    label: str  # the caption
    rows: list[list[str]] = field(default_factory=list)
    section: str = ""  # the id of the section around it

    @property
    def header(self) -> list[str]:
        return [cell.lower() for cell in self.rows[0]]

    def first_column(self) -> list[str]:
        return [row[0] for row in self.rows[1:]]

    def row(self, name: str) -> list[str]:
        found = [row for row in self.rows[1:] if row[0] == name]
        assert len(found) == 1, f"row {name!r} in {self.label!r}: {self.first_column()}"
        assert len(found[0]) == len(self.rows[0]), "row and header differ in length"
        return found[0]


COLUMNS = {
    "accuracy": lambda h: "accuracy" in h and "probe" not in h,
    "probes": lambda h: "probe" in h,
    "tokens": lambda h: "token" in h,
    "turns": lambda h: "turn" in h,
    "finished": lambda h: "finished" in h and "judged" not in h,
    "errors": lambda h: "error" in h,
    "unjudged": lambda h: "not judged" in h or "unjudged" in h,
    "planned": lambda h: "planned" in h,
}


def cell(table: Table, arm: str, column: str) -> str:
    matches = [index for index, head in enumerate(table.header) if COLUMNS[column](head)]
    assert len(matches) == 1, f"column {column!r} in {table.header}"
    return table.row(arm)[matches[0]]


def number(text: str) -> float:
    found = re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))
    assert len(found) == 1, f"expected one number in {text!r}"
    return float(found[0])


def assert_percent(text: str, expected: str) -> None:
    """The percentage with exactly one decimal; `%` may be in the cell or in the header."""
    assert re.fullmatch(rf"{re.escape(expected)}\s*%?", text), f"{text!r} is not {expected}%"


def assert_dash(text: str) -> None:
    assert text == DASH, f"expected an en dash, got {text!r}"


def assert_zero(text: str) -> None:
    """Counts are numbers, also a count of nothing."""
    assert text == "0", text


class Page(HTMLParser):
    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=True)
        self.source = source
        self.tables: list[Table] = []
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.headings: list[str] = []
        self.styles = ""
        self.scripts = ""  # our own; Plotly's and the data of the charts are not in it
        self._script = ""
        self._script_type = ""
        self._outside: list[str] = []
        self._all: list[str] = []
        self._in: list[str] = []
        self._buffer: list[str] = []
        self._table: Table | None = None
        self._section = ""
        self._row: list[str] | None = None
        self.feed(source)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, {name: value or "" for name, value in attrs}))
        if tag == "script":
            self._script = ""
            self._script_type = dict(attrs).get("type") or ""
        if tag in ("style", "script"):
            self._in.append(tag)
        elif tag in HEADINGS | {"caption", "td", "th"}:
            self._buffer = []
            self._in.append(tag)
        elif tag == "table":
            self._table = Table(label="", section=self._section)
            self.tables.append(self._table)
        elif tag == "tr":
            self._row = []
        elif tag == "section":
            self._section = dict(attrs).get("id") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._end_script()
        if tag in self._in:
            del self._in[len(self._in) - 1 - self._in[::-1].index(tag)]
        text = " ".join("".join(self._buffer).split())
        if tag in HEADINGS:
            self.headings.append(text)
        elif tag == "caption" and self._table is not None:
            self._table.label = text
        elif tag in ("td", "th") and self._row is not None:
            self._row.append(text)
        elif tag == "tr" and self._table is not None and self._row:
            self._table.rows.append(self._row)
            self._row = None
        elif tag == "table":
            self._table = None

    def handle_data(self, data: str) -> None:
        if "style" in self._in:
            self.styles += data
        elif "script" in self._in:
            self._script += data
        else:
            self._buffer.append(data)
            self._all.append(data)
            if self._table is None:
                self._outside.append(data)

    def _end_script(self) -> None:
        # Plotly's script holds code that can make requests, for features that are not used.
        # The script that the page shares with this file can ask a server too, which it does not
        # do in a stored report. Only exactly these texts are left out; anything added is checked.
        if self._script_type == "application/json":
            return
        shared = (files("memh.ui") / "static" / "core.js").read_text(encoding="utf-8")
        if self._script.strip() not in (get_plotlyjs().strip(), shared.strip()):
            self.scripts += self._script

    @property
    def text(self) -> str:
        return " ".join(" ".join(self._all).split())

    @property
    def outside_tables(self) -> str:
        return " ".join(" ".join(self._outside).split())

    def table(self, benchmark: str) -> Table:
        """The table of the benchmarks panel; other panels have tables of the benchmark too."""
        found = [
            table
            for table in self.tables
            if table.section == "benchmarks"
            and benchmark in table.label
            and "composite" not in table.label.lower()
        ]
        assert len(found) == 1, f"table of {benchmark!r} among {[t.label for t in self.tables]}"
        return found[0]

    def composites(self) -> list[Table]:
        return [table for table in self.tables if "composite" in table.label.lower()]

    def composite(self, arm: str) -> str:
        (table,) = self.composites()
        row = table.row(arm)
        for word in ("composite", "accuracy", "mean"):
            matches = [index for index, head in enumerate(table.header) if word in head]
            matches = [index for index in matches if index]
            if len(matches) == 1:
                return row[matches[0]]
        assert len(row) == 2, f"no composite column in {table.header}"
        return row[1]


# Building a run


@dataclass
class Unit:
    """One attempt; `label` and `judge_error` say how it was judged, if at all."""

    benchmark: str
    arm: str
    probe: str
    repeat: int = 0
    label: str | None = None
    judge_error: str | None = None
    error: str | None = None
    tokens: tuple[int, int] = (10, 5)
    turns: int = 1
    tta_offset: int = -1
    answer: str | None = "an answer"


def endpoint(model: str, api_key_env: str = "NONE") -> ModelEndpoint:
    return ModelEndpoint(base_url="http://model.invalid/v1", model=model, api_key_env=api_key_env)


def external(name: str, benchmarks: list[str] | None = None) -> ExternalArm:
    return ExternalArm(
        type="external",
        name=name,
        mcp="stdio:x",
        control="http://control.invalid",
        benchmarks=benchmarks,
    )


def folder() -> FolderArm:
    return FolderArm(type="folder", variant="raw")


def make_config(
    benchmarks: Sequence[str] = (ALPHA, BETA), arms: Sequence[Arm] | None = None, **changes: Any
) -> RunConfig:
    values: dict[str, Any] = {
        "run_name": "Nightly zeta",
        "models": Models(
            agent=endpoint("agent-model-x1", "MEMH_TEST_AGENT_KEY"),
            judge=endpoint("judge-model-y2", "MEMH_TEST_JUDGE_KEY"),
        ),
        "arms": list(arms) if arms is not None else [external(ZULU), folder()],
        "benchmarks": {name: {} for name in benchmarks},
        "repeats": 17,
        "seed": 424242,
    }
    return RunConfig(**(values | changes))


def add_units(store: ResultStore, units: Sequence[Unit]) -> None:
    probes: dict[str, set[str]] = {}
    for unit in units:
        probes.setdefault(unit.benchmark, set()).add(unit.probe)
    for benchmark, names in probes.items():
        instance = f"{benchmark}-i1"
        made = [
            Probe(
                probe_id=f"{benchmark}-{name}",
                instance_id=instance,
                question="q?",
                gold_answers=["g"],
                answer_kind="short",
                category="single",
                trust_tags=[],
            )
            for name in sorted(names)
        ]
        store.add_instance(benchmark, instance, made, {})
    for unit in units:
        answer = None
        if unit.answer is not None and unit.error is None:
            answer = Answer(status="answered", answer=unit.answer, confidence=0.5)
        attempt = Attempt(
            probe_id=f"{unit.benchmark}-{unit.probe}",
            instance_id=f"{unit.benchmark}-i1",
            benchmark=unit.benchmark,
            arm=unit.arm,
            repeat=unit.repeat,
            tta_offset=unit.tta_offset,
            seed=1,
            answer=answer,
            tokens_in=unit.tokens[0],
            tokens_out=unit.tokens[1],
            turns=unit.turns,
            error=unit.error,
        )
        store.add_attempt(attempt)
        if unit.label is not None:
            judgment = Judgment(
                label=unit.label,  # type: ignore[arg-type]
                rationale="<x-rationale>why</x-rationale>",
                method="llm",
            )
            store.add_judgment(attempt.key(), "judge-model-y2", judgment)
        elif unit.judge_error is not None:
            store.add_judgment(attempt.key(), "judge-model-y2", None, error=unit.judge_error)


def make_run(
    run_dir: Path,
    units: Sequence[Unit],
    config: RunConfig | None = None,
    **meta: Any,
) -> Path:
    values: dict[str, Any] = {
        "run_id": run_dir.name,
        "created_at": datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC),
        "harness_version": "9.8.7-test",
        "git_commit": "abc123def4567890abc123def4567890abc12345",
        "dataset_hashes": {
            "alpha-bench/data.json": "1f2e3d4c5b6a" + "0" * 52,
            "beta-bench/data.json": "9a8b7c6d5e4f" + "1" * 52,
        },
    }
    with ResultStore(run_dir) as store:
        store.begin_run(config or make_config(), RunMeta(**(values | meta)))
        add_units(store, units)
    return run_dir


def page_of(run_dir: Path) -> Page:
    return Page(build_report(run_dir).read_text(encoding="utf-8"))


def same(
    benchmark: str,
    arm: str,
    probe: str,
    labels: Sequence[str | None],
    tokens: Sequence[int],
    turns: Sequence[int],
) -> list[Unit]:
    """One unit per repeat; a label of None leaves the attempt unjudged."""
    return [
        Unit(
            benchmark,
            arm,
            probe,
            repeat,
            label=label,
            tokens=(total - 3, 3),
            turns=turn,
        )
        for repeat, (label, total, turn) in enumerate(zip(labels, tokens, turns, strict=True))
    ]


def numbers_run() -> list[Unit]:
    """The attempts behind the expected values of `numbers`; the working is below.

    alpha-bench, folder-raw
      accuracy per probe over judged repeats:
        p1: correct, correct, unjudged          -> 2/2 = 1
        p2: incorrect, two judge errors         -> 0/1 = 0
        p3: abstained_ok, partial, halluc.      -> 1/3
        p4: errors only, p5: none judged        -> not counted
        mean (1 + 0 + 1/3) / 3 = 4/9 = 44.4 %, 3 probes.
        (Over attempts it would be 3/6 = 50.0; unjudged as wrong: (2/3+0+1/3)/3 = 33.3.)
      tokens per probe, mean of in + out:
        p1: 100, 110, 120 -> 110     p2: 200, 230, 260 -> 230
        p3: 10, 20, 30 -> 20         p5: 400 three times -> 400
        median of 20, 110, 230, 400 = (110 + 230) / 2 = 170. (Mean 190, over attempts 160.)
      turns per probe: p1 (1,1,4) -> 2, p2 (3,4,5) -> 4, p3 6, p5 (8,9,10) -> 9
        median of 2, 4, 6, 9 = 5. (Mean 5.25, over attempts 5.5.)
      finished: p1, p2, p3, p5 = 12; errors: p4 = 3; not judged: 1 + 2 + 0 + 3 = 6.

    alpha-bench, zulu-mem
      p1: correct, two errors -> 1; p2: correct, incorrect, one error -> 1/2
        mean 3/4 = 75.0 %, 2 probes (over attempts 66.7).
      tokens: p1 50; p2 (70 + 90) / 2 = 80; median 65. turns: p1 2, p2 4; median 3.
      finished 3, errors 3, not judged 0.

    beta-bench
      zulu-mem: correct, incorrect, incorrect -> 33.3 %.
      folder-raw: p1 3/3, p2 2/3 -> (1 + 2/3) / 2 = 83.3 %.

    composite: zulu-mem (75 + 33.333) / 2 = 54.2; folder-raw (44.444 + 83.333) / 2 = 63.9.
      (Pooling the five probes of folder-raw would give 60.0.)
    """
    units: list[Unit] = []
    units += same(ALPHA, RAW, "p1", ["correct", "correct", None], [100, 110, 120], [1, 1, 4])
    units += same(ALPHA, RAW, "p2", ["incorrect", None, None], [200, 230, 260], [3, 4, 5])
    units += same(
        ALPHA,
        RAW,
        "p3",
        ["abstained_ok", "partial", "hallucinated_premise"],
        [10, 20, 30],
        [6, 6, 6],
    )
    units += [
        Unit(ALPHA, RAW, "p4", repeat, error="ModelError: down", tokens=(9000, 999), turns=99)
        for repeat in range(3)
    ]
    units += same(ALPHA, RAW, "p5", [None, None, None], [400, 400, 400], [8, 9, 10])
    for unit in units:
        if unit.probe == "p2" and unit.label is None and unit.error is None:
            unit.judge_error = "JudgeError: bad reply"
        if unit.probe == "p5":
            unit.answer = None  # no answer stored: finished, never judged

    failed = {"error": "RuntimeError: x", "tokens": (7000, 700), "turns": 70}
    units += [Unit(ALPHA, ZULU, "p1", 0, label="correct", tokens=(40, 10), turns=2)]
    units += [Unit(ALPHA, ZULU, "p1", repeat, **failed) for repeat in (1, 2)]
    units += [
        Unit(ALPHA, ZULU, "p2", 0, label="correct", tokens=(60, 10), turns=4),
        Unit(ALPHA, ZULU, "p2", 1, label="incorrect", tokens=(80, 10), turns=4),
        Unit(ALPHA, ZULU, "p2", 2, **failed),
    ]
    units += same(BETA, ZULU, "p1", ["correct", "incorrect", "incorrect"], [11] * 3, [1] * 3)
    units += same(BETA, RAW, "p1", ["correct"] * 3, [11] * 3, [1] * 3)
    units += same(BETA, RAW, "p2", ["correct", "correct", "incorrect"], [11] * 3, [1] * 3)
    return units


@pytest.fixture
def numbers(tmp_path: Path) -> Page:
    return page_of(make_run(tmp_path / RUN_ID, numbers_run()))


# Tests


def test_the_report_is_written_into_the_run_directory(tmp_path: Path) -> None:
    run_dir = make_run(tmp_path / RUN_ID, [Unit(ALPHA, RAW, "p1", label="correct")])

    path = build_report(run_dir)

    assert path == run_dir / "report.html"
    assert path.is_file()
    assert "<html" in path.read_text(encoding="utf-8").lower()


def test_one_table_per_benchmark_with_the_arms_in_config_order(numbers: Page) -> None:
    for benchmark in (ALPHA, BETA):
        # zulu-mem comes first in the config, though not in the alphabet.
        assert numbers.table(benchmark).first_column() == [ZULU, RAW]


def test_accuracy_is_the_mean_over_probes_of_the_share_of_judged_repeats(numbers: Page) -> None:
    alpha, beta = numbers.table(ALPHA), numbers.table(BETA)

    assert_percent(cell(alpha, RAW, "accuracy"), "44.4")
    assert number(cell(alpha, RAW, "probes")) == 3
    assert_percent(cell(alpha, ZULU, "accuracy"), "75.0")
    assert number(cell(alpha, ZULU, "probes")) == 2
    assert_percent(cell(beta, ZULU, "accuracy"), "33.3")
    assert number(cell(beta, ZULU, "probes")) == 1
    assert_percent(cell(beta, RAW, "accuracy"), "83.3")
    assert number(cell(beta, RAW, "probes")) == 2


def test_tokens_and_turns_are_medians_over_probes_of_the_means(numbers: Page) -> None:
    alpha = numbers.table(ALPHA)

    assert number(cell(alpha, RAW, "tokens")) == 170
    assert number(cell(alpha, RAW, "turns")) == 5
    assert number(cell(alpha, ZULU, "tokens")) == 65
    assert number(cell(alpha, ZULU, "turns")) == 3
    assert number(cell(numbers.table(BETA), RAW, "tokens")) == 11


def test_attempts_are_counted_as_finished_errored_and_not_judged(numbers: Page) -> None:
    alpha, beta = numbers.table(ALPHA), numbers.table(BETA)

    counted = ("finished", "errors", "unjudged")
    assert [number(cell(alpha, RAW, name)) for name in counted] == [12, 3, 6]
    assert [number(cell(alpha, ZULU, name)) for name in counted] == [3, 3, 0]
    assert [number(cell(beta, RAW, name)) for name in counted] == [6, 0, 0]
    assert not any("planned" in head for table in numbers.tables for head in table.header)


def test_the_composite_is_the_plain_mean_over_the_benchmarks(numbers: Page) -> None:
    assert_percent(numbers.composite(ZULU), "54.2")
    assert_percent(numbers.composite(RAW), "63.9")
    assert numbers.composites()[0].first_column() == [ZULU, RAW]


def test_an_arm_without_an_accuracy_in_one_benchmark_has_no_composite(tmp_path: Path) -> None:
    units = [
        Unit(ALPHA, ZULU, "p1", label="correct"),
        Unit(BETA, ZULU, "p1"),  # finished but not judged: no accuracy in beta
        Unit(ALPHA, RAW, "p1", label="incorrect"),
        Unit(BETA, RAW, "p1", label="correct"),
    ]

    page = page_of(make_run(tmp_path / RUN_ID, units))

    assert_dash(page.composite(ZULU))
    assert_percent(page.composite(RAW), "50.0")  # (0 + 100) / 2
    assert_dash(cell(page.table(BETA), ZULU, "accuracy"))
    assert_zero(cell(page.table(BETA), ZULU, "probes"))
    # Zero is a result, not missing data.
    assert_percent(cell(page.table(ALPHA), RAW, "accuracy"), "0.0")


def test_an_arm_limited_to_one_benchmark_is_averaged_over_its_own(tmp_path: Path) -> None:
    config = make_config(arms=[external(ZULU, benchmarks=[BETA]), folder()])
    units = [
        Unit(BETA, ZULU, "p1", label="correct"),
        Unit(ALPHA, RAW, "p1", label="correct"),
        Unit(BETA, RAW, "p1", label="correct"),
    ]

    page = page_of(make_run(tmp_path / RUN_ID, units, config))

    assert_percent(page.composite(ZULU), "100.0")


def test_there_is_no_composite_for_a_single_benchmark(tmp_path: Path) -> None:
    units = [Unit(ALPHA, ZULU, "p1", label="correct"), Unit(ALPHA, RAW, "p1", label="incorrect")]

    page = page_of(make_run(tmp_path / RUN_ID, units, make_config(benchmarks=[ALPHA])))

    assert page.composites() == []
    assert_percent(cell(page.table(ALPHA), ZULU, "accuracy"), "100.0")


def test_no_data_is_a_dash_and_never_zero(tmp_path: Path) -> None:
    units = [
        Unit(ALPHA, ZULU, "p1", repeat, error="ModelError: down", tokens=(0, 0), turns=0)
        for repeat in range(2)
    ]
    # folder-raw has no attempt at all.

    page = page_of(make_run(tmp_path / RUN_ID, units, make_config(benchmarks=[ALPHA])))

    table = page.table(ALPHA)
    assert table.first_column() == [ZULU, RAW]
    for arm in (ZULU, RAW):
        for column in ("accuracy", "tokens", "turns"):
            assert_dash(cell(table, arm, column))
        for column in ("probes", "finished", "unjudged"):
            assert_zero(cell(table, arm, column))
    assert number(cell(table, ZULU, "errors")) == 2
    assert_zero(cell(table, RAW, "errors"))


def test_planned_attempts_have_their_own_count_and_are_not_errors(tmp_path: Path) -> None:
    units = [Unit(ALPHA, ZULU, "p1", repeat, error="planned") for repeat in range(4)]
    units += [
        Unit(ALPHA, RAW, "p1", 0, label="correct", tokens=(20, 1), turns=2),
        Unit(ALPHA, RAW, "p1", 1, error="ModelError: planned outage"),
        Unit(ALPHA, RAW, "p2", 0, error="planned"),
    ]

    page = page_of(make_run(tmp_path / RUN_ID, units, make_config(benchmarks=[ALPHA])))

    table = page.table(ALPHA)
    assert number(cell(table, ZULU, "planned")) == 4
    assert_zero(cell(table, ZULU, "errors"))
    assert_zero(cell(table, ZULU, "finished"))
    assert_dash(cell(table, ZULU, "accuracy"))
    assert_dash(cell(table, ZULU, "tokens"))
    assert number(cell(table, RAW, "planned")) == 1
    assert number(cell(table, RAW, "errors")) == 1
    assert number(cell(table, RAW, "finished")) == 1
    assert number(cell(table, RAW, "tokens")) == 21
    assert number(cell(table, RAW, "turns")) == 2


def test_only_attempts_with_tta_offset_minus_one_count(tmp_path: Path) -> None:
    units = [Unit(ALPHA, RAW, "p1", label="correct", tokens=(30, 10), turns=3)]
    for offset in (0, 60):
        later: dict[str, Any] = {"tta_offset": offset, "tokens": (5000, 500), "turns": 50}
        units += [
            Unit(ALPHA, RAW, "p1", 0, label="incorrect", **later),
            Unit(ALPHA, RAW, "p2", 0, label="incorrect", **later),
            Unit(ALPHA, RAW, "p1", 1, **later),  # not judged
            Unit(ALPHA, RAW, "p1", 2, error="ModelError: x", **later),
            Unit(ALPHA, RAW, "p1", 3, error="planned", **later),
        ]

    page = page_of(make_run(tmp_path / RUN_ID, units, make_config(benchmarks=[ALPHA])))

    table = page.table(ALPHA)
    assert_percent(cell(table, RAW, "accuracy"), "100.0")
    expected = {"probes": 1, "tokens": 40, "turns": 3, "finished": 1, "errors": 0, "unjudged": 0}
    assert {name: number(cell(table, RAW, name)) for name in expected} == expected
    assert not any("planned" in head for head in table.header)
    assert not re.search(r"not judged|unjudged", page.outside_tables, re.IGNORECASE)


@pytest.mark.parametrize(
    "unjudged",
    [{}, {"judge_error": "JudgeError: x"}, {"answer": None}],
    ids=["no judgment", "failed judgment", "no answer"],
)
def test_a_notice_says_that_finished_attempts_are_not_judged(
    tmp_path: Path, unjudged: dict[str, Any]
) -> None:
    units = [Unit(ALPHA, RAW, "p1", 0, label="correct"), Unit(ALPHA, RAW, "p1", 1, **unjudged)]

    page = page_of(make_run(tmp_path / RUN_ID, units))

    assert "not judged" in page.outside_tables


def test_there_is_no_notice_when_everything_finished_is_judged(tmp_path: Path) -> None:
    units = [
        Unit(ALPHA, RAW, "p1", 0, label="correct"),
        Unit(ALPHA, RAW, "p1", 1, error="ModelError: x"),
        Unit(ALPHA, RAW, "p1", 2, error="planned"),
    ]

    page = page_of(make_run(tmp_path / RUN_ID, units))

    assert not re.search(r"not judged|unjudged", page.outside_tables, re.IGNORECASE)


@pytest.mark.parametrize("label", ["correct", None])
def test_it_always_says_what_repeats_repeat(tmp_path: Path, label: str | None) -> None:
    page = page_of(make_run(tmp_path / RUN_ID, [Unit(ALPHA, RAW, "p1", label=label)]))

    text = page.outside_tables.lower()
    assert re.search(r"repeats[^.]*answering[^.]*memor", text), text


def test_the_heading_and_the_run_facts_are_shown(numbers: Page) -> None:
    headings = " ".join(numbers.headings)
    assert "Nightly zeta" in headings
    assert RUN_ID in headings
    for expected in (
        "2026-03-01 12:00:05 UTC",
        "9.8.7-test",
        "abc123def456",
        "agent-model-x1",
        "judge-model-y2",
        "424242",
        "17",
        "alpha-bench/data.json",
        "beta-bench/data.json",
        "1f2e3d4c5b6a",
        "9a8b7c6d5e4f",
    ):
        assert expected in numbers.text, expected


def test_a_run_without_a_git_commit_or_datasets_builds(tmp_path: Path) -> None:
    run_dir = make_run(
        tmp_path / RUN_ID,
        [Unit(ALPHA, RAW, "p1", label="correct")],
        git_commit=None,
        dataset_hashes={},
    )

    page = page_of(run_dir)

    assert not re.search(r"\bNone\b", page.text)
    assert DASH in page.outside_tables  # the missing commit
    assert_percent(cell(page.table(ALPHA), RAW, "accuracy"), "100.0")


def assert_makes_no_request(page: Page) -> None:
    for tag, attrs in page.tags:
        for name in ("src", "srcset", "poster", "background", "data", "action", "xlink:href"):
            value = attrs.get(name, "")
            assert not value or value.startswith(("data:", "#")), f"<{tag} {name}={value!r}>"
        if tag == "link":
            assert attrs.get("href", "").startswith(("data:", "#")), attrs
        if tag == "meta":
            assert attrs.get("http-equiv", "").lower() != "refresh"
        assert tag not in ("iframe", "frame", "embed", "object"), tag
    css = page.styles + " ".join(attrs.get("style", "") for _, attrs in page.tags)
    assert "@import" not in css
    for target in re.findall(r"url\(\s*['\"]?([^'\")]*)", css):
        assert target.startswith(("data:", "#")), target
    assert not re.search(
        r"fetch\(|XMLHttpRequest|WebSocket|sendBeacon|EventSource|import\(|new Image", page.scripts
    )


def test_the_page_is_self_contained_and_has_light_and_dark(numbers: Page) -> None:
    assert_makes_no_request(numbers)
    assert re.search(r"prefers-color-scheme|light-dark\(|color-scheme", numbers.source)


def test_text_from_configs_and_datasets_is_escaped(tmp_path: Path) -> None:
    benchmark = '<x-bench a="1">&amp;'
    arm = "x-arm.v2_b"  # a config accepts only names that are safe as they are
    agent = "<x-agent></td></table>"
    judge = "<img src=http://evil.invalid/p.png>"
    run_name = "<script>alert('name')</script>"
    version = "<x-version>"
    commit = "<x-c>"
    data_key = "<x-key>/file"
    config = make_config(
        benchmarks=[benchmark],
        arms=[external(arm)],
        run_name=run_name,
        models=Models(agent=endpoint(agent), judge=endpoint(judge)),
    )
    units = [Unit(benchmark, arm, "p1", label="correct", answer="<x-answer>")]
    run_dir = make_run(
        tmp_path / RUN_ID,
        units,
        config,
        harness_version=version,
        git_commit=commit,
        dataset_hashes={data_key: "ab" * 32},
    )

    page = page_of(run_dir)

    tags = {tag for tag, _ in page.tags}
    assert not {tag for tag in tags if tag.startswith("x-")}
    assert "img" not in tags
    assert "alert(" not in page.scripts
    assert_makes_no_request(page)
    for literal in (benchmark, arm, agent, judge, run_name, version, commit, data_key):
        assert literal in page.text, literal
    assert_percent(cell(page.table(benchmark), arm, "accuracy"), "100.0")


def test_api_keys_do_not_appear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMH_TEST_AGENT_KEY", "sk-agent-SECRET-111")
    monkeypatch.setenv("MEMH_TEST_JUDGE_KEY", "sk-judge-SECRET-222")

    page = page_of(make_run(tmp_path / RUN_ID, [Unit(ALPHA, RAW, "p1", label="correct")]))

    assert "SECRET" not in page.source


def test_it_can_be_built_again_after_more_is_judged(tmp_path: Path) -> None:
    units = [Unit(ALPHA, RAW, "p1", 0, label="correct"), Unit(ALPHA, RAW, "p2", 0)]
    run_dir = make_run(tmp_path / RUN_ID, units)
    first = page_of(run_dir)
    assert_percent(cell(first.table(ALPHA), RAW, "accuracy"), "100.0")

    with ResultStore(run_dir) as store:
        wrong = Judgment(label="incorrect", rationale="why", method="llm")
        store.add_judgment(UnitKey(f"{ALPHA}-p2", RAW, 0, -1), "judge-model-y2", wrong)
    second = page_of(run_dir)

    assert_percent(cell(second.table(ALPHA), RAW, "accuracy"), "50.0")
    assert number(cell(second.table(ALPHA), RAW, "probes")) == 2


def test_an_unfinished_run_can_be_built(tmp_path: Path) -> None:
    # Stopped during alpha: one attempt answered, one planned, beta not started.
    units = [
        Unit(ALPHA, ZULU, "p1", 0, tokens=(70, 5), turns=4),
        Unit(ALPHA, ZULU, "p1", 1, error="planned"),
    ]

    page = page_of(make_run(tmp_path / RUN_ID, units))

    alpha = page.table(ALPHA)
    assert_dash(cell(alpha, ZULU, "accuracy"))
    assert number(cell(alpha, ZULU, "tokens")) == 75
    assert number(cell(alpha, ZULU, "turns")) == 4
    assert number(cell(alpha, ZULU, "unjudged")) == 1
    for column in ("accuracy", "tokens", "turns"):
        assert_dash(cell(alpha, RAW, column))


def test_a_benchmark_in_which_nothing_ran_has_a_table_and_no_composite(tmp_path: Path) -> None:
    # As after `run --only alpha-bench`.
    units = [Unit(ALPHA, ZULU, "p1", label="correct"), Unit(ALPHA, RAW, "p1", label="correct")]

    page = page_of(make_run(tmp_path / RUN_ID, units))

    beta = page.table(BETA)
    assert beta.first_column() == [ZULU, RAW]
    for arm in (ZULU, RAW):
        for column in ("accuracy", "tokens", "turns"):
            assert_dash(cell(beta, arm, column))
        for column in ("probes", "finished", "errors", "unjudged"):
            assert_zero(cell(beta, arm, column))
        assert_dash(page.composite(arm))


def test_a_limited_arm_has_no_row_in_other_benchmarks(tmp_path: Path) -> None:
    config = make_config(arms=[external(ZULU, benchmarks=[BETA]), folder()])

    page = page_of(make_run(tmp_path / RUN_ID, [Unit(BETA, ZULU, "p1", label="correct")], config))

    assert page.table(ALPHA).first_column() == [RAW]
    assert page.table(BETA).first_column() == [ZULU, RAW]


def test_a_run_with_no_attempts_yet_can_be_built(tmp_path: Path) -> None:
    page = page_of(make_run(tmp_path / RUN_ID, []))

    assert RUN_ID in " ".join(page.headings)
    assert not re.search(r"\b0\.0\s*%", page.text)
