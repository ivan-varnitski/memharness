"""Tests for the CSV exports of the report."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memh.config import RunConfig
from memh.report.build import build_report
from memh.report.failures import ArmAnswer, Failure
from memh.schema import Answer, Judgment, Probe
from memh.scoring.verdict import decide
from memh.store import Attempt, ResultStore, RunMeta

ALPHA, BETA = "alpha-bench", "beta-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
BOM = b"\xef\xbb\xbf"
FAILURE_COLUMNS = (
    "benchmark, probe_id, category, trust_tags, question, gold_answers, arm, right, repeats, "
    "repeat, label, status, answer, citations, rationale"
).split(", ")


def read_csv(path: Path) -> list[list[str]]:
    assert path.is_file(), path.name
    data = path.read_bytes()
    assert data.startswith(BOM), path.name
    text = data[len(BOM) :].decode("utf-8")
    assert not text.startswith("\ufeff"), "two BOMs"
    return list(csv.reader(io.StringIO(text, newline=""), strict=True))


def tables(page: str, out: Path) -> list[Path]:
    from memh.report.export import export_tables

    out.mkdir(exist_ok=True)
    return export_tables(page, out)


def table(caption: str, *rows: Sequence[str]) -> str:
    """A table whose first row is the header; the cells are HTML."""
    head, *body = rows
    lines = ["<tr>" + "".join(f'<th scope="col">{c}</th>' for c in head) + "</tr>"]
    lines += ["<tr>" + "".join(f'<td class="text">{c}</td>' for c in row) + "</tr>" for row in body]
    return f"<table>\n<caption>{caption}</caption>\n" + "\n".join(lines) + "\n</table>"


def section(name: str, *content: str) -> str:
    return f'<section id="{name}">\n<h2>x</h2>\n' + "\n".join(content) + "\n</section>"


# --- export_tables ---


def test_one_file_per_table_in_page_order_numbered_by_section(tmp_path: Path) -> None:
    page = "<!doctype html><body>" + section(
        "zeta",
        table("Second letter", ["A"], ["1"]),
        "<p>between</p>",
        table("First letter", ["B", "C"], ["2", "3"], ["4", "5"]),
    )
    page += section("alpha", table("Second letter", ["D"], ["6"])) + "</body>"

    found = tables(page, tmp_path / "out")

    assert found == [
        tmp_path / "out" / "zeta-01-second-letter.csv",
        tmp_path / "out" / "zeta-02-first-letter.csv",
        tmp_path / "out" / "alpha-01-second-letter.csv",
    ]
    assert sorted((tmp_path / "out").iterdir()) == sorted(found)
    assert read_csv(found[0]) == [["A"], ["1"]]
    assert read_csv(found[1]) == [["B", "C"], ["2", "3"], ["4", "5"]]
    assert read_csv(found[2]) == [["D"], ["6"]]


def test_the_numbers_have_two_digits(tmp_path: Path) -> None:
    page = section("s", *[table(f"c{index}", ["h"], [str(index)]) for index in range(1, 12)])

    found = tables(page, tmp_path / "out")

    assert [path.name for path in found] == [f"s-{i:02}-c{i}.csv" for i in range(1, 12)]


@pytest.mark.parametrize(
    ("caption", "name"),
    [
        ("Tag: update", "tag-update"),
        ("Tokens per probe, 25 to 75%", "tokens-per-probe-25-to-75"),
        ("  (Weird)!  ", "weird"),
        ("zulu-v2 against ZULU_v1.5", "zulu-v2-against-zulu-v1-5"),
        ("a - b", "a---b"),
        ("x &amp; &lt;y&gt;", "x-y"),
        ("../../up/and\\away", "up-and-away"),
        # Cut to 60: five times "abcdefghij-" and then "abcde".
        ("abcdefghij " * 8, "abcdefghij-" * 5 + "abcde"),
    ],
)
def test_the_name_is_made_from_the_caption(caption: str, name: str, tmp_path: Path) -> None:
    (found,) = tables(section("sec", table(caption, ["h"], ["v"])), tmp_path / "out")

    assert found == tmp_path / "out" / f"sec-01-{name}.csv"
    assert found.is_file()


def test_cells_are_the_text_shown(tmp_path: Path) -> None:
    page = section(
        "s",
        table(
            "c",
            ["Name", "Value &lt;a&gt;"],
            ["  padded \n ", "x &amp; y &#x2212;1 &quot;q&quot;"],
            ["1,5, and 2", 'say "hi"'],
            ["<code>ab</code> cd", ""],
            ["−3", "–"],
        ),
    )

    (found,) = tables(page, tmp_path / "out")

    assert read_csv(found) == [
        ["Name", "Value <a>"],
        ["padded", 'x & y −1 "q"'],
        ["1,5, and 2", 'say "hi"'],
        ["ab cd", ""],
        ["−3", "–"],
    ]


@pytest.mark.parametrize(
    ("cell", "written"),
    [
        ("=1+2", "'=1+2"),
        ("+3", "'+3"),
        ("-12.5", "'-12.5"),
        ("@sum", "'@sum"),
        ("  =padded", "'=padded"),
        ("&#61;entity", "'=entity"),
        ("a=b", "a=b"),
        ("'quoted", "'quoted"),
    ],
)
def test_no_cell_can_run_as_a_formula(cell: str, written: str, tmp_path: Path) -> None:
    (found,) = tables(section("s", table("c", [cell], [cell])), tmp_path / "out")

    assert read_csv(found) == [[written], [written]]


def test_lone_surrogates_are_replaced(tmp_path: Path) -> None:
    (found,) = tables(section("s", table("c", ["h"], ["a\udcffb é"])), tmp_path / "out")

    ((_,), (cell,)) = read_csv(found)
    assert cell in ("a?b é", "a\ufffdb é")


def test_text_that_looks_like_a_table_gives_no_file(tmp_path: Path) -> None:
    fake = "&lt;table&gt;&lt;caption&gt;evil&lt;/caption&gt;&lt;tr&gt;&lt;td&gt;x&lt;/td&gt;"
    page = section("s", f"<p>{fake}&lt;/tr&gt;&lt;/table&gt;</p>", f'<div data-x="{fake}"></div>')
    page += '<script>const made = "<table><caption>evil</caption><tr><td>x</td></tr></table>";'
    page += "</script>"

    assert tables(page, tmp_path / "out") == []
    assert list((tmp_path / "out").iterdir()) == []


# --- export_failures ---


def answer(arm: str, **values: Any) -> ArmAnswer:
    fields: dict[str, Any] = {
        "arm": arm,
        "right": 1.0,
        "repeats": 1,
        "repeat": 0,
        "label": "correct",
        "status": "answered",
        "answer": "Paris",
        "alternatives": [],
        "citations": [],
        "rationale": "matches",
        "tools": [],
        "tools_total": 0,
    }
    return ArmAnswer(**(fields | values))


def failure(probe_id: str, answers: list[ArmAnswer], **values: Any) -> Failure:
    fields: dict[str, Any] = {
        "benchmark": ALPHA,
        "probe_id": probe_id,
        "category": "multi",
        "trust_tags": ["update", "provenance"],
        "question": "Where, then?",
        "gold_answers": ["Paris", 'the "city"'],
        "unanswerable": False,
        "evidence": ["s1"],
        "answers": answers,
    }
    return Failure(**(fields | values))


def export(found: Sequence[Failure], out: Path) -> Path | None:
    from memh.report.export import export_failures

    out.mkdir(exist_ok=True)
    return export_failures(found, out)


def records(path: Path) -> list[dict[str, str]]:
    header, *rows = read_csv(path)
    assert header == FAILURE_COLUMNS
    return [dict(zip(header, row, strict=True)) for row in rows]


def test_a_row_for_each_arm_of_each_entry(tmp_path: Path) -> None:
    first = failure(
        "p1",
        [
            answer(ZULU, citations=["s1", "s2"], repeat=2, right=1.0, repeats=3),
            # Right in 3 of 4 repeats.
            answer(
                RAW,
                right=0.75,
                repeats=4,
                repeat=1,
                label="incorrect",
                answer="Rome,\nor not",
                rationale="no",
            ),
        ],
    )
    second = failure(
        "p2",
        [answer(RAW, status="abstained", label="abstained_bad", right=0.0)],
        benchmark=BETA,
        category="single",
        trust_tags=[],
        gold_answers=["only"],
    )

    path = export([first, second], tmp_path / "out")

    assert path == tmp_path / "out" / "failures.csv"
    one, two, three = records(path)
    common = {
        "benchmark": ALPHA,
        "probe_id": "p1",
        "category": "multi",
        "trust_tags": "update | provenance",
        "question": "Where, then?",
        "gold_answers": 'Paris | the "city"',
    }
    for row in (one, two):
        assert {key: row[key] for key in common} == common
    assert (one["arm"], one["repeats"], one["repeat"], one["label"]) == (ZULU, "3", "2", "correct")
    assert (one["status"], one["answer"], one["rationale"]) == ("answered", "Paris", "matches")
    assert one["citations"] == "s1 | s2"
    assert (two["arm"], two["repeats"], two["repeat"], two["label"]) == (RAW, "4", "1", "incorrect")
    assert two["answer"] == "Rome,\nor not"
    assert two["citations"] == ""
    # The share, or the number of right repeats as the list shows it.
    assert float(one["right"]) in (1.0, 3.0)
    assert float(two["right"]) in (0.75, 3.0)
    assert (three["benchmark"], three["probe_id"], three["arm"]) == (BETA, "p2", RAW)
    assert (three["trust_tags"], three["gold_answers"]) == ("", "only")
    assert (three["status"], three["label"]) == ("abstained", "abstained_bad")
    assert float(three["right"]) == 0.0


def test_the_failures_are_guarded_and_cleaned(tmp_path: Path) -> None:
    bad = failure(
        "\tp",
        [
            answer(
                ZULU,
                answer="@cmd",
                rationale="+1",
                citations=["-s1", "=s2"],
                status="answered",
            ),
            answer(RAW, answer="a\udcffb", rationale="\rx"),
        ],
        question='=HYPERLINK("x")',
        gold_answers=["=1", "2"],
    )

    path = export([bad], tmp_path / "out")

    assert path is not None
    one, two = records(path)
    assert one["probe_id"] == "'\tp"
    assert one["question"] == '\'=HYPERLINK("x")'
    assert one["gold_answers"] == "'=1 | 2"
    assert one["answer"] == "'@cmd"
    assert one["rationale"] == "'+1"
    assert one["citations"] == "'-s1 | =s2"
    assert two["rationale"] == "'\rx"
    assert two["answer"] in ("a?b", "a\ufffdb")


def test_no_entry_gives_no_file(tmp_path: Path) -> None:
    assert export([], tmp_path / "out") is None
    assert list((tmp_path / "out").iterdir()) == []


# --- the exports of a report ---

FAKE = "<table><caption>evil</caption><tr><td>=x</td></tr></table>"


def make_run(
    run_dir: Path, config: RunConfig, other: bool = False, probes: int = 3, agree: bool = False
) -> Path:
    """A run in which zulu-mem is right and folder-raw wrong, unless the arms `agree`."""
    with ResultStore(run_dir) as store:
        meta = RunMeta(
            run_id=run_dir.name,
            created_at=datetime(2026, 3, 1, tzinfo=UTC),
            harness_version="1",
        )
        store.begin_run(config, meta)
        for benchmark in (ALPHA, BETA):
            for index in range(probes):
                probe_id = f"{benchmark}-p{index}"
                probe = Probe(
                    probe_id=probe_id,
                    instance_id=f"{probe_id}-i",
                    question=f"{FAKE} {probe_id}, really?",
                    gold_answers=["g"],
                    answer_kind="short",
                    category="single",
                    trust_tags=["update"],
                )
                store.add_instance(benchmark, probe.instance_id, [probe], {})
                for arm in (ZULU, RAW):
                    label = "correct" if agree or (arm == ZULU) != other else "incorrect"
                    attempt = Attempt(
                        probe_id=probe_id,
                        instance_id=probe.instance_id,
                        benchmark=benchmark,
                        arm=arm,
                        repeat=0,
                        seed=1,
                        answer=Answer(status="answered", answer="x", confidence=0.5),
                        tokens_in=100 + index,
                        tokens_out=3,
                        turns=2,
                    )
                    store.add_attempt(attempt)
                    judgment = Judgment(label=label, rationale="why", method="llm")  # type: ignore[arg-type]
                    store.add_judgment(attempt.key(), "judge-model-y2", judgment)
        decide(store, config)
    return run_dir


def squeeze(rows: list[list[str]]) -> list[list[str]]:
    return [[" ".join(cell.split()) for cell in row] for row in rows]


def guard(cell: str) -> str:
    return "'" + cell if cell.startswith(("=", "+", "-", "@")) else cell


def slug(caption: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", caption.lower()).strip("-")[:60]


def test_a_full_report_writes_one_file_for_each_table(
    tmp_path: Path, config_of: Callable[..., RunConfig], parse_html: Callable[[str], Any]
) -> None:
    run = make_run(tmp_path / "this-run", config_of())
    other = make_run(tmp_path / "other-run", config_of(), other=True)

    page = parse_html(build_report(run, compare=other).read_text(encoding="utf-8"))

    expected: dict[str, list[list[str]]] = {}
    for one in page.all("section"):
        for number, found in enumerate(one.all("table"), start=1):
            name = f"{one.attrs['id']}-{number:02}-{slug(found.one('caption').text)}.csv"
            expected[name] = [[guard(cell) for cell in row] for row in found.rows()]
    exports = run / "exports"
    assert {"compare-01-zulu-mem.csv", "compare-02-folder-raw.csv"} <= set(expected)
    assert "trust-01-alpha-bench.csv" in expected
    assert {name.split("-")[0] for name in expected} >= {"verdict", "benchmarks", "efficiency"}
    assert len(expected) == len(page.all("table"))
    assert exports.is_dir()
    assert sorted(path.name for path in exports.iterdir()) == sorted([*expected, "failures.csv"])
    for name, rows in expected.items():
        assert squeeze(read_csv(exports / name)) == rows, name


def test_the_failures_of_a_report_are_those_of_the_panel(
    tmp_path: Path,
    config_of: Callable[..., RunConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The list has at most this many entries of a benchmark.
    monkeypatch.setattr("memh.report.failures.PER_BENCHMARK", 2)
    run = make_run(tmp_path / "this-run", config_of())

    build_report(run)

    rows = records(run / "exports" / "failures.csv")
    assert [(row["benchmark"], row["probe_id"], row["arm"]) for row in rows] == [
        (benchmark, f"{benchmark}-p{index}", arm)
        for benchmark in (ALPHA, BETA)
        for index in (0, 1)
        for arm in (ZULU, RAW)
    ]
    assert rows[0]["question"] == f"{FAKE} {ALPHA}-p0, really?"
    assert rows[1]["label"] == "incorrect"
    assert not [path for path in (run / "exports").iterdir() if "evil" in path.name]


def test_arms_that_agree_give_no_failures_file(
    tmp_path: Path, config_of: Callable[..., RunConfig]
) -> None:
    run = make_run(tmp_path / "this-run", config_of(), agree=True)

    build_report(run)

    assert (run / "exports").is_dir()
    names = [path.name for path in (run / "exports").iterdir()]
    assert names and "failures.csv" not in names


def test_old_exports_are_removed_and_other_files_stay(
    tmp_path: Path, config_of: Callable[..., RunConfig]
) -> None:
    run = make_run(tmp_path / "this-run", config_of(), agree=True)
    other = make_run(tmp_path / "other-run", config_of(), agree=True)
    exports = run / "exports"
    (exports / "below").mkdir(parents=True)
    for path in (
        exports / "old.csv",
        exports / "failures.csv",
        exports / "keep.txt",
        exports / "old.csv.bak",
        exports / "below" / "inner.csv",
        run / "audit.csv",
    ):
        path.write_text("stale", encoding="utf-8")

    build_report(run, compare=other)
    assert (exports / "compare-01-zulu-mem.csv").is_file()
    build_report(run)

    assert not (exports / "compare-01-zulu-mem.csv").exists()
    assert not (exports / "old.csv").exists()
    assert not (exports / "failures.csv").exists()
    assert (exports / "trust-01-alpha-bench.csv").is_file()
    for path in (
        exports / "keep.txt",
        exports / "old.csv.bak",
        exports / "below" / "inner.csv",
        run / "audit.csv",
    ):
        assert path.read_text(encoding="utf-8") == "stale", path


def test_exports_follow_new_results(tmp_path: Path, config_of: Callable[..., RunConfig]) -> None:
    config = config_of()
    run = make_run(tmp_path / "this-run", config, probes=1)
    build_report(run)
    first = records(run / "exports" / "failures.csv")
    with ResultStore(run) as store:
        for benchmark in (ALPHA, BETA):
            store.drop_attempts(f"{benchmark}-p0-i", ZULU)
            store.drop_attempts(f"{benchmark}-p0-i", RAW)

    build_report(run)

    assert len(first) == 4
    assert not (run / "exports" / "failures.csv").exists()


@pytest.mark.parametrize("writer", ["export_tables", "export_failures"])
@pytest.mark.parametrize("before", [None, "<p>of before</p>"])
def test_the_report_takes_its_place_only_after_its_tables(
    tmp_path: Path,
    config_of: Callable[..., RunConfig],
    monkeypatch: pytest.MonkeyPatch,
    writer: str,
    before: str | None,
) -> None:
    run = make_run(tmp_path / "this-run", config_of())
    report = run / "report.html"
    if before is not None:
        report.write_text(before, encoding="utf-8")

    def full(*args: object) -> None:
        raise OSError("the disk is full")

    monkeypatch.setattr(f"memh.report.build.{writer}", full)

    with pytest.raises(OSError):
        build_report(run)

    assert (report.read_text(encoding="utf-8") if report.exists() else None) == before
    assert not list(run.glob("*.part")) and not list(run.glob(".*.part"))
