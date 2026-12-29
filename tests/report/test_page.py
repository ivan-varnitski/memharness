"""Tests for what Python writes into the stored `report.html`, which the page's scripts draw.

How it looks, prints and behaves is checked with pictures and by hand.
"""

from __future__ import annotations

import base64
import inspect
import json
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
from plotly.offline import get_plotlyjs

from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.events import EventLog
from memh.report import build
from memh.report.export import export_failures, export_tables
from memh.report.panels import failures, metadata
from memh.report.results import open_results
from memh.schema import Answer, Judgment, Probe
from memh.scoring.verdict import decide
from memh.store import Attempt, ResultStore, RunMeta
from memh.trace import TraceWriter

ALPHA, BETA = "alpha-bench", "beta-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
# Each of these would end or open an element if it stood in the file as it is.
HOSTILE = "</script><!--<script></style><img src=x>&amp;"
SCRIPTS = ("metrics.js", "core.js", "trace.js", "report.js")
STATIC = files("memh.ui") / "static"


def static(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8").strip()


# --- runs ---


def settings() -> RunConfig:
    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    zulu = ExternalArm(type="external", name=ZULU, mcp="stdio:x", control="http://control.invalid")
    return RunConfig(
        run_name=f"Nightly {HOSTILE}",
        models=Models(agent=endpoint("agent-model-x1"), judge=endpoint("judge-model-y2")),
        arms=[zulu, FolderArm(type="folder", variant="raw")],
        benchmarks={ALPHA: {}, BETA: {}},
        repeats=1,
        seed=7,
    )


def write_trace(writer: TraceWriter, attempt: Attempt, size: int) -> None:
    """One call of a tool, whose result is long, and the answer."""
    common = {
        "benchmark": attempt.benchmark,
        "instance_id": attempt.instance_id,
        "arm": attempt.arm,
        "probe_id": attempt.probe_id,
        "repeat": 0,
        "at": "2026-03-01T12:00:01+00:00",
        "tokens_in": 40,
        "tokens_out": 4,
        "latency_ms": 250.0,
        "phase": "answer",
        "step": 1,
    }
    stream = f"{attempt.instance_id}__{attempt.arm}"
    writer.write(
        stream,
        common
        | {
            "kind": "model_call",
            "new_messages": [{"role": "user", "content": f"What? {HOSTILE}"}],
            "reply": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c-1", "name": "search", "args": {"q": HOSTILE}}],
            },
        },
    )
    writer.write(
        stream,
        common
        | {
            "kind": "tool_call",
            "call_id": "c-1",
            "tool": "search",
            "args": {"q": HOSTILE},
            "result": HOSTILE + "k" * size,
            "is_error": False,
            "duration_ms": 3.0,
        },
    )


def make_run(run_dir: Path, *, other: bool = False, trace_size: int = 20) -> Path:
    """Three questions in each benchmark, which zulu-mem gets right and folder-raw wrong.

    With `other` it is the other way round, for a run to compare with.
    """
    config = settings()
    writer = TraceWriter(run_dir / "traces")
    with ResultStore(run_dir) as store:
        meta = RunMeta(
            run_id=run_dir.name,
            created_at=datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC),
            harness_version="9.8.7-test",
        )
        store.begin_run(config, meta)
        for benchmark in (ALPHA, BETA):
            for index in range(3):
                probe = Probe(
                    probe_id=f"{benchmark}-p{index}",
                    instance_id=f"{benchmark}-p{index}-i",
                    question=f"Question {benchmark} {index} {HOSTILE}",
                    gold_answers=[f"gold {HOSTILE}"],
                    answer_kind="short",
                    category="single",
                    trust_tags=["update"],
                )
                store.add_instance(benchmark, probe.instance_id, [probe], {})
                for arm in (ZULU, RAW):
                    attempt = Attempt(
                        probe_id=probe.probe_id,
                        instance_id=probe.instance_id,
                        benchmark=benchmark,
                        arm=arm,
                        repeat=0,
                        seed=1,
                        answer=Answer(status="answered", answer=HOSTILE, confidence=0.5),
                        tokens_in=100 + index,
                        tokens_out=3,
                        turns=2,
                    )
                    store.add_attempt(attempt)
                    judgment = Judgment(
                        label="correct" if (arm == ZULU) != other else "incorrect",
                        rationale=f"why {HOSTILE}",
                        method="llm",
                    )
                    store.add_judgment(attempt.key(), "judge-model-y2", judgment)
                    write_trace(writer, attempt, trace_size)
        decide(store, config)
    return run_dir


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A run and another one to compare it with."""
    root = tmp_path_factory.mktemp("page")
    return make_run(root / "this-run"), make_run(root / "other-run", other=True)


@pytest.fixture(scope="module")
def compared(made: tuple[Path, Path], tmp_path_factory: pytest.TempPathFactory) -> str:
    """The source of the report of the run compared with the other one, built once."""
    run = tmp_path_factory.mktemp("compared") / "this-run"
    shutil.copytree(made[0], run)
    return build.build_report(run, compare=made[1]).read_text(encoding="utf-8")


# --- reading ---


def text_of(node: Any) -> str:
    return "".join(child for child in node.children if isinstance(child, str))


def state_text(root: Any) -> str:
    found = [node for node in root.all("script") if node.attrs.get("id") == "state"]
    assert len(found) == 1, f'{len(found)} scripts with the id "state"'
    assert found[0].attrs.get("type") == "application/json"
    return text_of(found[0])


def run_scripts(root: Any) -> list[str]:
    """The text of the scripts that run, in page order."""
    scripts = [n for n in root.all("script") if n.attrs.get("type") != "application/json"]
    return [text_of(node).strip() for node in scripts]


def summary_of(run_dir: Path, compare: Path | None = None) -> dict[str, Any]:
    from memh.report.summary import summary

    with open_results(run_dir, compare) as (store, ctx):
        found: dict[str, Any] = json.loads(json.dumps(summary(store, ctx)))
    found.pop("tables")  # the panels of the file take their place
    return found


def panels_alone(run_dir: Path, compare: Path | None = None) -> str:
    """What the panels give without the frame of the page."""
    with open_results(run_dir, compare) as (store, ctx):
        return "\n".join(str(panel(store, ctx)) for panel in build.PANELS)


# --- one file ---


def test_the_file_is_one_file_and_holds_the_fonts_of_the_package(
    compared: str, parse_html: Callable[[str], Any]
) -> None:
    root = parse_html(compared)

    for node in root.walk():
        for name in ("src", "srcset", "href", "poster", "background", "data", "action"):
            value = node.attrs.get(name, "")
            assert not value or value.startswith(("data:", "#")), (node.tag, name, value)
    css = " ".join(text_of(node) for node in root.all("style"))
    assert "@import" not in css
    for target in re.findall(r"url\(\s*['\"]?([^'\")]*)", css):
        assert target.startswith(("data:", "#")), target[:80]

    fonts: dict[str, bytes] = {}
    for block in re.findall(r"@font-face\s*\{([^}]*)\}", css):
        family = re.search(r"font-family:\s*[\"']?([^;\"']+)", block)
        data = re.search(r"url\(\s*[\"']?data:[^,]*;base64,([A-Za-z0-9+/=]+)", block)
        assert family and data, block[:200]
        fonts[family[1].strip()] = base64.b64decode(data[1], validate=True)
    assert fonts == {
        "Geist": (STATIC / "fonts" / "geist.woff2").read_bytes(),
        "Geist Mono": (STATIC / "fonts" / "geist-mono.woff2").read_bytes(),
    }


def test_the_styles_of_the_interface_are_inline_and_unchanged(
    compared: str, parse_html: Callable[[str], Any]
) -> None:
    css = "\n".join(text_of(node) for node in parse_html(compared).all("style"))

    tokens, app = static("tokens.css"), static("app.css")
    assert tokens in css
    assert app in css
    assert css.index(tokens) < css.index(app)


def test_the_styles_of_the_panels_are_valid_only_inside_them(
    compared: str, parse_html: Callable[[str], Any]
) -> None:
    css = "\n".join(text_of(node) for node in parse_html(compared).all("style"))
    for name in ("tokens.css", "app.css"):
        css = css.replace(static(name), "")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)

    top, depth, selector = [], 0, ""
    for character in css:
        if character == "{":
            if depth == 0:
                top += [one.strip() for one in selector.split(",")]
            depth, selector = depth + 1, ""
        elif character == "}":
            depth, selector = depth - 1, ""
        elif character == ";":
            selector = ""
        else:
            selector += character

    assert any(one.startswith("#panels") for one in top), top
    # Each of these is styled by today's report, and would disturb app.css outside of the panels.
    bare = r"(section|table|caption|th|td|dl|dt|dd|pre|\.verdict|\.notice|\.muted|\.small)\b"
    assert not [one for one in top if re.match(bare, one)]


def test_the_scripts_of_the_page_are_inline_unchanged_and_in_order(
    compared: str, parse_html: Callable[[str], Any]
) -> None:
    found = run_scripts(parse_html(compared))

    wanted = [static(name) for name in SCRIPTS]
    assert [script for script in found if script in wanted] == wanted


def test_the_page_says_that_it_is_stored_and_offers_nothing_of_a_server(
    compared: str, parse_html: Callable[[str], Any]
) -> None:
    root = parse_html(compared)

    assert "data-stored" in root.one("body").attrs
    assert root.all("nav", "form") == []
    ids = {node.attrs.get("id") for node in root.walk()}
    assert not ids & {"against", "resume"}
    classes = {name for node in root.walk() for name in node.attrs.get("class", "").split()}
    assert not classes & {"nav", "nav-link"}


# --- the JSON ---


def test_the_state_is_the_summary_with_the_comparison(
    compared: str, made: tuple[Path, Path], parse_html: Callable[[str], Any], tmp_path: Path
) -> None:
    state = json.loads(state_text(parse_html(compared)))

    state.pop("tables")
    run = tmp_path / "this-run"
    shutil.copytree(made[0], run)
    expected = summary_of(run, made[1])
    expected["run"]["at"] = state["run"]["at"]  # the report was built in another copy
    assert state["run"]["at"].endswith("this-run")
    assert state == expected
    assert state["compare"]["run"] == "other-run"
    assert len(state["disagreements"]["items"]) == 6
    assert all(set(item["traces"]) == {ZULU, RAW} for item in state["disagreements"]["items"])


def test_the_state_of_a_run_alone_is_its_summary(
    made: tuple[Path, Path], parse_html: Callable[[str], Any], tmp_path: Path
) -> None:
    run = tmp_path / "other-run"
    shutil.copytree(made[1], run)

    state = json.loads(state_text(parse_html(build.build_report(run).read_text("utf-8"))))

    state.pop("tables")
    assert state["compare"] is None
    assert state["run"]["id"] == "other-run"
    assert state == summary_of(run)


def test_no_text_of_the_results_can_end_its_element(
    compared: str, parse_html: Callable[[str], Any]
) -> None:
    root = parse_html(compared)
    raw = state_text(root)

    assert not set("<>&") & set(raw)
    state = json.loads(raw)
    assert state["run"]["name"] == f"Nightly {HOSTILE}"
    item = state["disagreements"]["items"][0]
    assert item["gold"] == [f"gold {HOSTILE}"]
    assert HOSTILE in json.dumps(item["traces"])
    assert root.all("img") == []
    assert not [script for script in run_scripts(root) if "Nightly" in script]


def test_tables_of_an_older_report_are_not_in_the_new_one(
    made: tuple[Path, Path], parse_html: Callable[[str], Any], tmp_path: Path
) -> None:
    run = tmp_path / "this-run"
    shutil.copytree(made[0], run)
    old = '<section id="old"><table><caption>Stale 771</caption><tr><th>x</th></tr></table>'
    (run / "report.html").write_text(old, encoding="utf-8")

    source = build.build_report(run).read_text(encoding="utf-8")

    state = json.loads(state_text(parse_html(source)))
    assert "Stale 771" not in source
    if state["tables"] is not None:  # then they are those of this report
        captions = [one["caption"] for one in state["tables"]]
        assert captions == [t.one("caption").text for t in parse_html(source).all("table")]


# --- the panels ---


def test_all_panels_are_in_the_file_and_the_csv_files_are_those_of_the_panels_alone(
    compared: str,
    made: tuple[Path, Path],
    parse_html: Callable[[str], Any],
    charts: Any,
    tmp_path: Path,
) -> None:
    run = tmp_path / "this-run"
    shutil.copytree(made[0], run)
    alone = parse_html(panels_alone(run, made[1]))
    root = parse_html(compared)

    panels = root.by_id("panels")

    assert panels.tag == "div"
    wanted = alone.section_ids()
    assert {"verdict", "compare", "benchmarks", "efficiency", "failures", "metadata"} <= set(wanted)
    assert panels.section_ids() == wanted
    assert [t.rows() for t in panels.all("table")] == [t.rows() for t in alone.all("table")]
    drawn = charts.read(panels)
    assert drawn and drawn == charts.read(alone)

    # The CSV files are, byte for byte, what the panels alone give.
    expected = tmp_path / "alone"
    expected.mkdir()
    export_tables(panels_alone(run, made[1]), expected)
    with open_results(run, made[1]) as (store, ctx):
        found, _ = failures.listed_failures(store, ctx)
    export_failures(found, expected)

    build.build_report(run, compare=made[1])

    written = {path.name: path.read_bytes() for path in (run / "exports").iterdir()}
    assert written == {path.name: path.read_bytes() for path in expected.iterdir()}
    assert "failures.csv" in written and len(written) > 5


def test_the_panels_are_visible_without_javascript(
    compared: str, parse_html: Callable[[str], Any]
) -> None:
    root = parse_html(compared)
    panels = root.by_id("panels")

    around = [node for node in root.walk() if panels in list(node.walk())]
    for node in [*around, *panels.all("section")]:
        assert "hidden" not in node.attrs, (node.tag, node.attrs)
        assert node.tag not in ("noscript", "template", "script", "details")
        assert not re.search(r"display\s*:\s*none", node.attrs.get("style", ""))


def test_plotly_is_in_the_file_only_if_there_is_a_chart(
    compared: str,
    made: tuple[Path, Path],
    parse_html: Callable[[str], Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plotly = get_plotlyjs().strip()
    assert run_scripts(parse_html(compared)).count(plotly) == 1
    run = tmp_path / "this-run"
    shutil.copytree(made[0], run)
    monkeypatch.setattr(build, "PANELS", (metadata.render,))

    source = build.build_report(run).read_text(encoding="utf-8")

    root = parse_html(source)
    assert root.by_id("panels").section_ids() == ["metadata"]
    assert plotly not in source
    assert static("report.js") in run_scripts(root)


# --- the exports and the order of writing ---


def test_a_failed_export_leaves_the_old_report_and_the_next_build_replaces_it(
    made: tuple[Path, Path],
    parse_html: Callable[[str], Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run = tmp_path / "this-run"
    shutil.copytree(made[0], run)
    report = run / "report.html"
    report.write_text("<p>of before</p>", encoding="utf-8")

    def full(*args: object) -> None:
        raise OSError("the disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(build, "export_failures", full)
        with pytest.raises(OSError):
            build.build_report(run)
    assert report.read_text(encoding="utf-8") == "<p>of before</p>"

    build.build_report(run)

    state = json.loads(state_text(parse_html(report.read_text(encoding="utf-8"))))
    assert state["run"]["id"] == "this-run"
    assert (run / "exports" / "failures.csv").is_file()


# --- how the run ended ---


@pytest.mark.parametrize("outcome", ["finished", "stopped", "failed"])
def test_an_outcome_is_the_state_in_the_file_and_without_one_the_events_say_it(
    outcome: str,
    made: tuple[Path, Path],
    parse_html: Callable[[str], Any],
    tmp_path: Path,
) -> None:
    parameters = inspect.signature(build.build_report).parameters
    assert "outcome" in parameters
    assert parameters["outcome"].kind is inspect.Parameter.KEYWORD_ONLY
    run = tmp_path / "this-run"
    shutil.copytree(made[0], run)
    # The events say another word than the one that is given.
    said = "failed" if outcome != "failed" else "finished"
    with EventLog(run, now=lambda: datetime(2026, 3, 1, 13, tzinfo=UTC)) as log:
        log.write(
            "run_started",
            run_id=run.name,
            run_name="nightly",
            resumed=False,
            judging="after",
            repeats=1,
            concurrency=1,
            agent="agent-model-x1",
            judge="judge-model-y2",
            arms=[RAW],
            sizes={ALPHA: "small"},
            instances=[],
            jobs=[],
        )
        log.write("run_finished", outcome=said, errors=0, message=None)

    def state(**options: Any) -> str:
        source = build.build_report(run, **options).read_text(encoding="utf-8")
        found: str = json.loads(state_text(parse_html(source)))["run"]["state"]
        return found

    assert state(outcome=outcome) == outcome
    assert state() == said
    assert state(outcome=None) == said


# --- the limit of the size ---


def test_the_limit_is_20_megabytes() -> None:
    assert build.MOST_BYTES in (20_000_000, 20 * 1024 * 1024)


def size_without_plotly(path: Path) -> int:
    source = path.read_bytes()
    library = get_plotlyjs().strip().encode()
    assert source.count(library) == 1
    return len(source) - len(library)


def test_traces_are_left_out_from_the_end_when_the_page_is_too_large(
    parse_html: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 6 questions with 2 traces each, of 60,000 characters and more.
    run = make_run(tmp_path / "large-run", trace_size=60_000)

    def built(limit: int | None = None) -> tuple[int, dict[str, Any]]:
        if limit is not None:
            monkeypatch.setattr(build, "MOST_BYTES", limit)
        path = build.build_report(run)
        state = json.loads(state_text(parse_html(path.read_text(encoding="utf-8"))))
        state.pop("tables")
        return size_without_plotly(path), state

    monkeypatch.setattr(build, "MOST_BYTES", build.MOST_BYTES)  # the name must exist
    size, full = built()
    items = full["disagreements"]["items"]
    assert [set(item["traces"]) for item in items] == [{ZULU, RAW}] * 6
    assert all(len(json.dumps(trace)) > 60_000 for i in items for trace in i["traces"].values())

    # A page that is not above the limit keeps everything.
    assert built(size) == (size, full)

    # 150,000 too large: more than two traces must go, so the last question loses both and the
    # one before it at least one. Three or four traces are enough, so the first four stay.
    limit = size - 150_000
    smaller, cut = built(limit)

    assert smaller <= limit + 5_000
    kept = [item.pop("traces") for item in cut["disagreements"]["items"]]
    whole = [item.pop("traces") for item in items]
    assert cut == full  # nothing but traces is left out
    assert kept[:4] == whole[:4]
    assert len(kept[4]) < 2
    assert kept[5] == {}  # a trace that is left out has no entry: null says that there is none
    assert all(traces[arm] == whole[n][arm] for n, traces in enumerate(kept) for arm in traces)


def test_without_any_room_the_page_is_built_without_traces(
    made: tuple[Path, Path],
    parse_html: Callable[[str], Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run = tmp_path / "this-run"
    shutil.copytree(made[0], run)
    monkeypatch.setattr(build, "MOST_BYTES", 1_000)

    root = parse_html(build.build_report(run).read_text(encoding="utf-8"))

    state = json.loads(state_text(root))
    items = state["disagreements"]["items"]
    assert [item["traces"] for item in items] == [{}] * 6
    assert [len(item["answers"]) for item in items] == [2] * 6
    assert state["disagreements"]["count"] == 6
    assert "efficiency" in root.by_id("panels").section_ids()
