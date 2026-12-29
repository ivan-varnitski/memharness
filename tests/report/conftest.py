"""Fixtures shared by the tests of the report and its panels."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.schema import Answer, Judgment, Probe
from memh.store import Attempt, ResultStore, RunMeta

_VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "source",
    "wbr",
}


class Node:
    """An element of a parsed page; `children` holds elements and text."""

    def __init__(self, tag: str, attrs: dict[str, str]) -> None:
        self.tag = tag
        self.attrs = attrs
        self.children: list[Node | str] = []
        self.source = ""

    def walk(self) -> Iterator[Node]:
        """This element and all below it, in document order."""
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.walk()

    def all(self, *tags: str) -> list[Node]:
        return [node for node in self.walk() if node.tag in tags]

    def by_id(self, name: str) -> Node:
        found = [node for node in self.walk() if node.attrs.get("id") == name]
        assert len(found) == 1, f"{len(found)} elements with id {name!r}"
        return found[0]

    def section_ids(self) -> list[str]:
        return [node.attrs.get("id", "") for node in self.all("section")]

    def articles(self) -> list[Node]:
        return [
            node for node in self.all("article") if "verdict" in node.attrs.get("class", "").split()
        ]

    def one(self, tag: str) -> Node:
        """The only element of this kind here or below."""
        found = self.all(tag)
        assert len(found) == 1, f"expected one <{tag}>, found {len(found)}"
        return found[0]

    def cards(self, count: int) -> list[Node]:
        """The verdict articles, of which there must be `count`."""
        found = self.articles()
        assert len(found) == count, f"expected {count} verdict articles, found {len(found)}"
        return found

    def _strings(self, without: tuple[str, ...]) -> Iterator[str]:
        for child in self.children:
            if isinstance(child, str):
                yield child
            elif child.tag not in without:
                yield from child._strings(without)

    @property
    def text(self) -> str:
        return " ".join("".join(self._strings(("style", "script"))).split())

    @property
    def outside_tables(self) -> str:
        return " ".join("".join(self._strings(("style", "script", "table"))).split())

    def rows(self) -> list[list[str]]:
        """The cells of a table, row by row."""
        return [
            [c.text for c in row.children if isinstance(c, Node) and c.tag in ("td", "th")]
            for row in self.all("tr")
        ]

    def records(self) -> list[dict[str, str]]:
        """The rows of a table below the header, each as column name -> cell."""
        found = self.rows()
        assert found and all(len(row) == len(found[0]) for row in found), found
        header, *rows = found
        return [dict(zip(header, row, strict=True)) for row in rows]

    def terms(self) -> dict[str, str]:
        """Every `<dt>` with its `<dd>`."""
        names = [node.text for node in self.all("dt")]
        values = [node.text for node in self.all("dd")]
        assert len(names) == len(values), (names, values)
        assert len(set(names)) == len(names), names
        return dict(zip(names, values, strict=True))


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#document", {})
        self._open = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = Node(tag, {name: value or "" for name, value in attrs})
        self._open[-1].children.append(node)
        if tag not in _VOID:
            self._open.append(node)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._open) - 1, 0, -1):
            if self._open[index].tag == tag:
                del self._open[index:]
                return

    def handle_data(self, data: str) -> None:
        self._open[-1].children.append(data)


def _parse(source: str) -> Node:
    parser = _Parser()
    parser.feed(str(source))
    parser.close()
    parser.root.source = str(source)
    return parser.root


@pytest.fixture
def parse_html() -> Callable[[str], Node]:
    return _parse


@pytest.fixture
def read_report() -> Callable[[Path], Node]:
    """Build the report of a run directory and parse it."""

    def read(run_dir: Path) -> Node:
        # Imported here, so that test_build.py does not depend on this file's imports.
        from memh.report.build import build_report

        return _parse(build_report(run_dir).read_text(encoding="utf-8"))

    return read


def _endpoint(model: str) -> ModelEndpoint:
    return ModelEndpoint(base_url="http://model.invalid/v1", model=model)


@pytest.fixture
def config_of() -> Callable[..., RunConfig]:
    """A config with the arms zulu-mem (external) and folder-raw; keywords replace values."""

    def make(benchmarks: Sequence[str] = ("alpha-bench", "beta-bench"), **changes: Any):
        values: dict[str, Any] = {
            "run_name": "Nightly zeta",
            "models": Models(agent=_endpoint("agent-model-x1"), judge=_endpoint("judge-model-y2")),
            "arms": [
                ExternalArm(
                    type="external",
                    name="zulu-mem",
                    mcp="stdio:x",
                    control="http://control.invalid",
                ),
                FolderArm(type="folder", variant="raw"),
            ],
            "benchmarks": {name: {} for name in benchmarks},
            "repeats": 17,
            "seed": 424242,
        }
        return RunConfig(**(values | changes))

    return make


@pytest.fixture
def new_run(tmp_path: Path, config_of: Callable[..., RunConfig]) -> Callable[..., Path]:
    """Record a run with no attempts and return its directory."""

    def make(config: RunConfig | None = None, **meta: Any) -> Path:
        run_dir = tmp_path / "zeta-20260301T120005"
        values: dict[str, Any] = {
            "run_id": run_dir.name,
            "created_at": datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC),
            "harness_version": "9.8.7-test",
            "git_commit": "abc123def4567890abc123def4567890abc12345",
            "dataset_hashes": {"alpha-bench/data.json": "1f2e3d4c5b6a" + "0" * 52},
        }
        with ResultStore(run_dir) as store:
            store.begin_run(config or config_of(), RunMeta(**(values | meta)))
        return run_dir

    return make


@pytest.fixture
def add_probes() -> Callable[..., None]:
    """Record the probes of one instance `<benchmark>-i1`, with ids `<benchmark>-<name>`."""

    def add(store: ResultStore, benchmark: str, *names: str) -> None:
        probes = [
            Probe(
                probe_id=f"{benchmark}-{name}",
                instance_id=f"{benchmark}-i1",
                question="q?",
                gold_answers=["g"],
                answer_kind="short",
                category="single",
                trust_tags=[],
            )
            for name in names
        ]
        store.add_instance(benchmark, f"{benchmark}-i1", probes, {})

    return add


@pytest.fixture
def add_case() -> Callable[..., None]:
    """Record one probe, as an instance of its own, with the attempts of the arms.

    `answers` maps an arm to one entry per repeat: a judge label, or a dict with `label` and
    optionally `status`, `cites`, `surfaced` and `tta_offset`. With `judged=False` there are no
    judgments.
    """

    def add(
        store: ResultStore,
        benchmark: str,
        name: str,
        answers: Mapping[str, Sequence[str | dict[str, Any]]],
        *,
        category: str = "single",
        tags: Sequence[str] = (),
        conflict: bool = False,
        unanswerable: bool = False,
        evidence: Sequence[str] = (),
        protocol: str = "trust",
        judged: bool = True,
    ) -> None:
        probe_id, instance_id = f"{benchmark}-{name}", f"{benchmark}-{name}-i"
        probe = Probe(
            probe_id=probe_id,
            instance_id=instance_id,
            question="q?",
            gold_answers=["g"],
            answer_kind="unanswerable" if unanswerable else "short",
            category=category,
            trust_tags=list(tags),
            evidence_source_ids=list(evidence),
            conflict={"kind": "static", "values": ["a", "b"]} if conflict else None,
        )
        store.add_instance(benchmark, instance_id, [probe], {}, protocol)  # type: ignore[arg-type]
        for arm, entries in answers.items():
            repeats: dict[int, int] = {}
            for entry in entries:
                one = {"label": entry} if isinstance(entry, str) else entry
                label, offset = one["label"], one.get("tta_offset", -1)
                status = "abstained" if label.startswith("abstained") else "answered"
                repeats[offset] = repeats.get(offset, -1) + 1
                attempt = Attempt(
                    probe_id=probe_id,
                    instance_id=instance_id,
                    benchmark=benchmark,
                    arm=arm,
                    repeat=repeats[offset],
                    tta_offset=offset,
                    seed=1,
                    answer=Answer(
                        status=one.get("status", status),
                        answer="an answer",
                        citations=list(one.get("cites", ())),
                        confidence=0.5,
                    ),
                )
                store.add_attempt(attempt)
                if judged:
                    judgment = Judgment(
                        label=label,
                        rationale="why",
                        surfaced_conflict=one.get("surfaced"),
                        method="llm",
                    )
                    store.add_judgment(attempt.key(), "judge-model-y2", judgment)

    return add


@pytest.fixture
def tables_of() -> Callable[[Node], dict[str, list[list[tuple[str, bool]]]]]:
    """The tables of a section by caption, in order: rows of (text, has class `small`).

    The first row is the header.
    """

    def read(section: Node) -> dict[str, list[list[tuple[str, bool]]]]:
        found: dict[str, list[list[tuple[str, bool]]]] = {}
        for table in section.all("table"):
            caption = table.one("caption").text
            assert caption not in found, f"two tables with the caption {caption!r}"
            found[caption] = [
                [
                    (cell.text, "small" in cell.attrs.get("class", "").split())
                    for cell in row.children
                    if isinstance(cell, Node) and cell.tag in ("td", "th")
                ]
                for row in table.all("tr")
            ]
        return found

    return read


_PALETTE = [
    ("#257de0", "#338ced"),
    ("#f47230", "#e76624"),
    ("#00b894", "#00a888"),
    ("#f2a600", "#d28e05"),
    ("#ee7fac", "#e24d8b"),
    ("#008a17", "#0aac23"),
    ("#6a4ce2", "#9887ef"),
    ("#ec4647", "#eb6263"),
]

# The keys of a trace that hold its data or how it is read, not how it looks.
_DATA_KEYS = {
    "x",
    "y",
    "name",
    "type",
    "mode",
    "text",
    "hovertext",
    "customdata",
    "hoverinfo",
    "hovertemplate",
    "hoveron",
    "legendgroup",
    "offsetgroup",
    "alignmentgroup",
    "ids",
    "showlegend",
    "xaxis",
    "yaxis",
    "orientation",
    "boxpoints",
    "boxmean",
    "quartilemethod",
    "jitter",
    "pointpos",
    "width",
    "whiskerwidth",
    "connectgaps",
    "cliponaxis",
}


def _refuse(constant: str) -> float:
    raise AssertionError(f"{constant} in the JSON of a chart")


class Charts:
    """Reads the charts of a parsed page or panel and their Plotly traces."""

    palette = _PALETTE

    def read(self, root: Node) -> dict[str, dict[str, Any]]:
        """Each chart by name, in document order, as its parsed JSON plus the source `raw`."""
        divs = [n for n in root.all("div") if "chart" in n.attrs.get("class", "").split()]
        scripts = [n for n in root.all("script") if "data-chart" in n.attrs]
        assert len(divs) == len(scripts), (len(divs), len(scripts))
        found: dict[str, dict[str, Any]] = {}
        for div in divs:
            ident = div.attrs.get("id", "")
            assert ident.startswith("chart-"), ident
            (script,) = [s for s in scripts if s.attrs["data-chart"] == ident]
            assert script.attrs.get("type") == "application/json"
            raw = "".join(child for child in script.children if isinstance(child, str))
            assert not set("<>&") & set(raw), "unescaped <, > or & in the JSON of a chart"
            value = json.loads(raw, parse_constant=_refuse)
            assert set(value) == {"data", "layout"}, list(value)
            name = ident.removeprefix("chart-")
            assert name not in found, f"two charts {name!r}"
            found[name] = value | {"raw": raw}
        return found

    def labels(self, chart: Mapping[str, Any]) -> list[str]:
        """The trace names as a reader sees them."""
        return [html.unescape(trace["name"]) for trace in chart["data"]]

    def trace(self, chart: Mapping[str, Any], name: str) -> dict[str, Any]:
        (found,) = [t for t in chart["data"] if html.unescape(t["name"]) == name]
        return found

    def points(self, trace: Mapping[str, Any]) -> list[tuple[str, float]]:
        """The (category, value) pairs of a trace, without gaps."""
        x, y = list(trace.get("x", [])), list(trace.get("y", []))
        if trace.get("orientation") == "h":
            x, y = y, x
        assert len(x) == len(y), "x and y differ in length"
        return [(html.unescape(str(a)), b) for a, b in zip(x, y, strict=True) if b is not None]

    def _axis_name(self, chart: Mapping[str, Any], kind: str) -> str:
        horizontal = any(t.get("orientation") == "h" for t in chart["data"])
        category, value = ("y", "x") if horizontal else ("x", "y")
        return category if kind == "category" else value

    def axis(self, chart: Mapping[str, Any], kind: str) -> dict[str, Any]:
        """The layout of the "category" or the "value" axis."""
        return chart["layout"].get(f"{self._axis_name(chart, kind)}axis", {})

    def categories(self, chart: Mapping[str, Any]) -> list[str]:
        """The categories in the order in which Plotly shows them, as a reader sees them."""
        axis = self.axis(chart, "category")
        key = self._axis_name(chart, "category")
        seen: list[str] = []
        for trace in chart["data"]:
            seen += [str(value) for value in trace.get(key, [])]
        if axis.get("categoryarray") is not None:
            listed = [str(value) for value in axis["categoryarray"]]
            seen = [value for value in listed if value in seen]
        return [html.unescape(value) for value in dict.fromkeys(seen)]

    def style(self, trace: Mapping[str, Any]) -> dict[str, Any]:
        """What says how a trace looks."""

        def clean(value: Any) -> Any:
            if not isinstance(value, dict):
                return value
            found = {key: clean(one) for key, one in value.items()}
            return {key: one for key, one in found.items() if one != {}}

        return clean({k: v for k, v in trace.items() if k not in _DATA_KEYS})

    def colours(self, trace: Mapping[str, Any]) -> set[str]:
        """The series colours that the style of a trace names, each as "s1" to "s8"."""
        text = json.dumps(self.style(trace)).lower()
        found = set(re.findall(r"(?<![a-z0-9])s[1-8](?![a-z0-9])", text))
        for index, pair in enumerate(_PALETTE):
            if any(colour in text for colour in pair):
                found.add(f"s{index + 1}")
        return found


@pytest.fixture
def charts() -> Charts:
    return Charts()


@pytest.fixture
def add_qa() -> Callable[..., None]:
    """Record one answered attempt, judged if `label` is given."""

    def add(
        store: ResultStore,
        benchmark: str,
        arm: str,
        name: str,
        label: str | None,
        tokens: int = 10,
        turns: int = 1,
        repeat: int = 0,
        **changes: Any,
    ) -> None:
        values: dict[str, Any] = {
            "probe_id": f"{benchmark}-{name}",
            "instance_id": f"{benchmark}-i1",
            "benchmark": benchmark,
            "arm": arm,
            "repeat": repeat,
            "seed": 1,
            "answer": Answer(status="answered", answer="an answer", confidence=0.5),
            "tokens_in": tokens - 3,
            "tokens_out": 3,
            "turns": turns,
        }
        attempt = Attempt(**(values | changes))
        store.add_attempt(attempt)
        if label is not None:
            judgment = Judgment(label=label, rationale="why", method="llm")  # type: ignore[arg-type]
            store.add_judgment(attempt.key(), "judge-model-y2", judgment)

    return add
