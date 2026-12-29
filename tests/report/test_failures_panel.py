"""Tests for the failure browser panel of the report.

The filters are tried by running the panel's script in Node on a small DOM of our own, which
builds the page in document order and runs each script where it stands, as a browser does.
"""

from __future__ import annotations

import builtins
import io
import json
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

from memh.config import ExternalArm, FolderArm
from memh.models.base import ModelReply
from memh.report import build
from memh.report.context import ReportContext
from memh.schema import Answer, Judgment, Message, Probe, ToolCall, ToolResult
from memh.store import Attempt, ResultStore
from memh.trace import Recorder, TraceWriter

ALPHA, BETA, GAMMA = "alpha-bench", "beta-bench", "gamma-bench"
ZULU, RAW, CURATED, SHORT = "zulu-mem", "folder-raw", "folder-curated", "raw"
RIGHT, WRONG = "correct", "incorrect"
TRACE_MISSING = re.compile(r"trace.{0,60}missing|missing.{0,40}trace", re.IGNORECASE)
CANNOT = re.compile(r"cannot be answered|can ?not be answered|unanswerable", re.IGNORECASE)


# --- builders ---


def external(name: str) -> ExternalArm:
    return ExternalArm(type="external", name=name, mcp="stdio:x", control="http://c.invalid")


def add(
    store: ResultStore,
    benchmark: str,
    name: str,
    answers: dict[str, Sequence[Any]],
    **values: Any,
) -> Probe:
    """One probe in an instance of its own; per arm one label or dict of details per repeat."""
    fields: dict[str, Any] = {
        "probe_id": f"{benchmark}-{name}",
        "instance_id": f"{benchmark}-{name}-i",
        "question": f"question {name}?",
        "gold_answers": [f"gold {name}"],
        "answer_kind": "short",
        "category": "single",
        "trust_tags": [],
    }
    probe = Probe(**(fields | values))
    store.add_instance(benchmark, probe.instance_id, [probe], {})
    for arm, entries in answers.items():
        for repeat, entry in enumerate(entries):
            one = entry if isinstance(entry, dict) else {"label": entry}
            label = one["label"]
            attempt = Attempt(
                probe_id=probe.probe_id,
                instance_id=probe.instance_id,
                benchmark=benchmark,
                arm=arm,
                repeat=repeat,
                seed=1,
                answer=Answer(
                    status=one.get("status", "answered"),
                    answer=one.get("answer", f"{arm} reply"),
                    alternatives=one.get("alternatives", []),
                    citations=one.get("citations", []),
                    confidence=0.5,
                ),
            )
            store.add_attempt(attempt)
            if label is not None:
                judgment = Judgment(
                    label=label, rationale=one.get("rationale", "judged"), method="llm"
                )
                store.add_judgment(attempt.key(), "judge-model-y2", judgment)
    return probe


def trace(
    run_dir: Path,
    probe: Probe,
    arm: str,
    calls: Sequence[tuple[str, dict[str, Any], str]],
) -> None:
    recorder = Recorder(
        TraceWriter(run_dir / "traces"),
        f"{probe.instance_id}__{arm}",
        {"benchmark": ALPHA, "probe_id": probe.probe_id, "repeat": 0},
    )
    reply = ModelReply(
        message=Message(role="assistant", content="ok"),
        tokens_in=1,
        tokens_out=1,
        latency_ms=1.0,
        finish_reason="stop",
    )
    for step, (tool, args, result) in enumerate(calls, start=1):
        recorder.model_call(
            phase="answer", step=step, model="m", messages=[], tools=[], reply=reply
        )
        recorder.tool_call(
            phase="answer",
            step=step,
            call=ToolCall(id=f"c{step}", name=tool, args=args),
            result=ToolResult(content=result),
        )


@pytest.fixture
def config(config_of: Callable[..., Any]) -> Any:
    arms = [
        external(ZULU),
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated"),
    ]
    return config_of(benchmarks=[ALPHA, BETA, GAMMA], arms=arms)


@pytest.fixture
def run(new_run: Callable[..., Path], config: Any) -> Path:
    return new_run(config)


def render_panel(run_dir: Path, config: Any) -> Markup:
    from memh.report.panels import failures

    ctx = ReportContext(
        run_id="zeta-20260301T120005",
        created_at=datetime(2026, 3, 1, 12, 0, 5),
        harness_version="9.8.7-test",
        git_commit=None,
        dataset_hashes={},
        config=config,
        notes={},
        run_dir=run_dir,
    )
    with ResultStore(run_dir) as store:
        rendered = failures.render(store, ctx)
    assert isinstance(rendered, Markup)
    return rendered


def entries_of(root: Any) -> list[Any]:
    return [n for n in root.all("details") if "failure" in n.attrs.get("class", "").split()]


def entry_of(root: Any, probe: Probe) -> Any:
    (found,) = [e for e in entries_of(root) if probe.probe_id in e.text]
    return found


def outside_entries(node: Any) -> str:
    """The text of a section that is not in an entry, a script, a style or a filter's options."""
    parts: list[str] = []

    def walk(one: Any) -> None:
        for child in one.children:
            if isinstance(child, str):
                parts.append(child)
            elif child.tag not in ("script", "style", "select") and not (
                child.tag == "details" and "failure" in child.attrs.get("class", "").split()
            ):
                walk(child)

    walk(node)
    return " ".join("".join(parts).split())


def script_text(node: Any) -> str:
    return "".join(child for child in node.children if isinstance(child, str))


# --- an empty panel, the section and the entries ---


@pytest.mark.parametrize("agreeing", [False, True])
def test_without_an_entry_the_panel_is_empty(run: Path, config: Any, agreeing: bool) -> None:
    if agreeing:
        with ResultStore(run) as store:
            add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [RIGHT]})
            add(store, BETA, "q", {ZULU: [WRONG], RAW: [WRONG]})

    assert render_panel(run, config) == ""


def test_an_entry_has_its_filter_values_and_a_summary(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    question = "Which harbour did Mira sail from in the spring"
    with ResultStore(run) as store:
        probe = add(
            store,
            ALPHA,
            "p",
            {ZULU: [RIGHT, RIGHT, WRONG], RAW: [RIGHT, RIGHT], CURATED: [WRONG]},
            question=question + " of the year when the old lighthouse was painted?",
            category="multi-hop",
            trust_tags=["update", "temporal"],
        )
        other = add(store, BETA, "q", {ZULU: [WRONG], RAW: [RIGHT]})

    root = parse_html(render_panel(run, config))

    top = [child for child in root.children if not isinstance(child, str) and child.tag != "script"]
    top = [child for child in top if child.tag not in ("style", "noscript")]
    assert [(node.tag, node.attrs.get("id")) for node in top] == [("section", "failures")]
    assert [entry_of(root, p) for p in (probe, other)] == entries_of(root)
    entry = entry_of(root, probe)
    assert entry.attrs["data-benchmark"] == ALPHA
    assert entry.attrs["data-category"] == "multi-hop"
    assert entry.attrs["data-tags"].split() == ["update", "temporal"]
    assert entry.attrs["data-right"].split() == [RAW]
    assert sorted(entry.attrs["data-wrong"].split()) == sorted([ZULU, CURATED])
    second = entry_of(root, other)
    assert second.attrs["data-tags"].split() == []
    assert second.attrs["data-right"].split() == [RAW]
    assert second.attrs["data-wrong"].split() == [ZULU]
    summary = next(child for child in entry.children if getattr(child, "tag", "") == "summary")
    for part in (ALPHA, "multi-hop", question[:30]):
        assert part in summary.text, part
    for share in (f"{ZULU} 2 of 3", f"{RAW} 2 of 2", f"{CURATED} 0 of 1"):
        assert share in summary.text, share


def test_an_entry_shows_the_probe_and_every_arm_in_config_order(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    with ResultStore(run) as store:
        probe = add(
            store,
            ALPHA,
            "p",
            {
                RAW: [
                    {
                        "label": "hallucinated_premise",
                        "status": "conflict",
                        "answer": "AnswerRaw",
                        "rationale": "ReasonRaw",
                        "alternatives": ["AltOne", "AltTwo"],
                        "citations": ["src-0041", "src-0042"],
                    }
                ],
                ZULU: [{"label": RIGHT, "answer": "AnswerZulu", "rationale": "ReasonZulu"}],
                CURATED: [{"label": "partial", "answer": "AnswerCurated"}],
            },
            question="What did Mira buy?",
            gold_answers=["GoldOne", "GoldTwo"],
            evidence_source_ids=["src-0007", "src-0009"],
        )
    trace(
        run,
        probe,
        ZULU,
        [("grep_zulu", {"pattern": "boat"}, "ZuluFound"), ("read_zulu", {}, "ZuluRead")],
    )
    trace(run, probe, RAW, [("grep_raw", {"pattern": "kite"}, "RawFound")])
    trace(run, probe, CURATED, [("ls_curated", {}, "CuratedFound")])

    entry = entry_of(parse_html(render_panel(run, config)), probe)

    text = entry.text
    for part in (
        probe.probe_id,
        "What did Mira buy?",
        "GoldOne",
        "GoldTwo",
        "src-0007",
        "src-0009",
        "AnswerRaw",
        "ReasonRaw",
        "AltOne",
        "AltTwo",
        "src-0041",
        "src-0042",
        "conflict",
        "hallucinated_premise",
        "answered",
        "partial",
        "ReasonZulu",
    ):
        assert part in text, part
    assert not CANNOT.search(text)
    assert not TRACE_MISSING.search(text)
    assert text.index("AnswerZulu") < text.index("AnswerRaw") < text.index("AnswerCurated")

    nested = [node for node in entry.all("details") if node is not entry]
    for shown, hidden in (
        (("grep_zulu", '{"pattern":"boat"}', "ZuluFound", "read_zulu", "ZuluRead"), "RawFound"),
        (("grep_raw", '{"pattern":"kite"}', "RawFound"), "ZuluFound"),
        (("ls_curated", "CuratedFound"), "RawFound"),
    ):
        holding = [node for node in nested if shown[0] in node.text]
        assert holding, shown[0]
        assert any(
            all(part in node.text for part in shown) and hidden not in node.text for node in holding
        ), shown


def test_an_unanswerable_probe_says_so(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    with ResultStore(run) as store:
        probe = add(
            store,
            ALPHA,
            "p",
            {ZULU: ["abstained_ok"], RAW: [WRONG]},
            answer_kind="unanswerable",
            gold_answers=[],
        )

    entry = entry_of(parse_html(render_panel(run, config)), probe)

    assert CANNOT.search(entry.text), entry.text


def test_an_entry_says_that_an_arm_has_no_judged_repeat(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [WRONG], CURATED: [None]})

    entry = entry_of(parse_html(render_panel(run, config)), probe)

    assert CURATED in entry.text
    assert re.search(r"\b(no|none|not|without)\b", entry.text, re.IGNORECASE), entry.text
    assert f"{CURATED} reply" not in entry.text


def test_an_entry_says_that_a_trace_is_missing(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [WRONG]})

    entry = entry_of(parse_html(render_panel(run, config)), probe)

    assert TRACE_MISSING.search(entry.text), entry.text


def _keeps_breaks(page: Any, first: str, second: str) -> bool:
    """Say whether the two lines are shown as two: by <br>, <pre> or `white-space: pre...`."""
    css = " ".join(script_text(node) for node in page.all("style"))
    rules = [
        selector.split()[-1]
        for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
        if re.search(r"white-space\s*:\s*(pre|break-spaces)", body)
        for selector in selectors.split(",")
        if selector.strip()
    ]

    def matches(node: Any, compound: str) -> bool:
        compound = compound.split(">")[-1].split(":")[0]
        tag = re.match(r"[\w-]*", compound)[0]
        if tag and tag != node.tag:
            return False
        classes = node.attrs.get("class", "").split()
        if any(name not in classes for name in re.findall(r"\.([\w-]+)", compound)):
            return False
        if any(name != node.attrs.get("id") for name in re.findall(r"#([\w-]+)", compound)):
            return False
        return bool(re.search(r"[\w.#]", compound))

    def paths(node: Any, above: list[Any]) -> list[list[Any]]:
        found = []
        here = [*above, node]
        if any(isinstance(child, str) and first in child for child in node.children):
            found.append(here)
        for child in node.children:
            if not isinstance(child, str) and child.tag not in ("script", "style"):
                found += paths(child, here)
        return found

    where = [path for path in paths(page, []) if path[-1].tag not in ("summary",)]
    where = [path for path in where if "summary" not in [node.tag for node in path]]
    assert where, first
    for path in where:
        own = path[-1]
        if any(getattr(child, "tag", "") == "br" for child in own.children):
            continue
        text = "".join(child for child in own.children if isinstance(child, str))
        preformatted = any(
            node.tag in ("pre", "textarea")
            or re.search(r"white-space\s*:\s*(pre|break-spaces)", node.attrs.get("style", ""))
            or any(matches(node, rule) for rule in rules)
            for node in path
        )
        if not (preformatted and re.search(rf"{first}\r?\n{second}", text)):
            return False
    return True


def test_line_breaks_of_texts_are_kept(run: Path, read_report: Callable[[Path], Any]) -> None:
    with ResultStore(run) as store:
        add(
            store,
            ALPHA,
            "p",
            {
                ZULU: [{"label": RIGHT, "answer": "AnsOne\nAnsTwo", "rationale": "WhyA\nWhyB"}],
                RAW: [WRONG],
            },
            question="AskOne\nAskTwo",
        )

    page = read_report(run)

    for first, second in (("AskOne", "AskTwo"), ("AnsOne", "AnsTwo"), ("WhyA", "WhyB")):
        assert _keeps_breaks(page, first, second), first


def test_a_sentence_warns_against_publishing(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    with ResultStore(run) as store:
        add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [WRONG]})

    text = outside_entries(parse_html(render_panel(run, config)).by_id("failures")).lower()

    assert "publish" in text and "benchmark" in text, text


def test_the_panel_says_that_some_entries_were_left_out(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    with ResultStore(run) as store:
        for i in range(153):
            add(store, ALPHA, f"p{i:03d}", {ZULU: [RIGHT], RAW: [WRONG]})

    root = parse_html(render_panel(run, config))

    assert len(entries_of(root)) == 150
    text = outside_entries(root.by_id("failures"))
    assert re.search(r"\b153\b", text), text


# --- the filters ---


def labelled_controls(root: Any) -> dict[str, Any]:
    """The controls of the filters by what their label says."""
    nodes = list(root.walk())
    found: dict[str, Any] = {}
    for label in root.all("label"):
        inside = label.all("select", "input")
        if not inside:
            inside = [n for n in nodes if n.attrs.get("id") == label.attrs.get("for", "\0")]
        assert len(inside) == 1, "a label without its control"
        words = "".join(label._strings(("select",)))
        found[words.strip().lower()] = inside[0]
    return found


def control(root: Any, word: str) -> Any:
    (found,) = [node for words, node in labelled_controls(root).items() if word in words]
    return found


def options(select: Any) -> set[str]:
    return {option.text for option in select.all("option")}


def test_the_filters_are_labelled_and_built_from_the_values_that_occur(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    with ResultStore(run) as store:
        add(
            store,
            ALPHA,
            "p",
            {ZULU: [RIGHT], RAW: [WRONG]},
            category="first-kind",
            trust_tags=["update", "scope"],
        )
        add(store, BETA, "q", {ZULU: [WRONG], RAW: [RIGHT]}, category="second-kind")
        # Agreement: its values do not occur among the entries.
        add(
            store,
            GAMMA,
            "r",
            {ZULU: [RIGHT], RAW: [RIGHT], CURATED: [RIGHT]},
            category="unseen-kind",
            trust_tags=["commitment"],
        )

    section = parse_html(render_panel(run, config)).by_id("failures")

    for word, occurring, absent in (
        ("benchmark", {ALPHA, BETA}, {GAMMA}),
        ("category", {"first-kind", "second-kind"}, {"unseen-kind"}),
        ("tag", {"update", "scope"}, {"commitment"}),
        ("right", {ZULU, RAW}, {CURATED}),
        ("wrong", {ZULU, RAW}, {CURATED}),
    ):
        select = control(section, word)
        assert select.tag == "select", word
        found = options(select)
        assert occurring <= found, (word, found)
        assert not absent & found, (word, found)
        # Besides the values, one choice that filters nothing.
        assert len(select.all("option")) == len(occurring) + 1, (word, found)
    fields = [n for n in section.all("input") if n.attrs.get("type", "text") in ("text", "search")]
    assert len(fields) == 1
    assert fields[0] in labelled_controls(section).values()
    # Above the list.
    order = list(section.walk())
    first_entry = order.index(entries_of(section)[0])
    assert all(order.index(n) < first_entry for n in labelled_controls(section).values())


def test_the_script_is_inline_and_makes_no_html_stores_and_requests_nothing(
    run: Path, config: Any, parse_html: Callable[[str], Any]
) -> None:
    with ResultStore(run) as store:
        add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [WRONG]})

    root = parse_html(render_panel(run, config))

    scripts = root.all("script")
    assert scripts
    code = " ".join(script_text(node) for node in scripts)
    assert code.strip()
    assert all("src" not in node.attrs for node in scripts)
    for forbidden in (
        r"innerHTML",
        r"outerHTML",
        r"insertAdjacentHTML",
        r"document\s*\.\s*write",
        r"\beval\b",
        r"new\s+Function",
        r"createContextualFragment",
        r"DOMParser",
        r"localStorage",
        r"sessionStorage",
        r"indexedDB",
        r"document\s*\.\s*cookie",
        r"\bfetch\s*\(",
        r"XMLHttpRequest",
        r"WebSocket",
        r"sendBeacon",
        r"EventSource",
        r"\bimport\s*\(",
        r"https?://",
    ):
        assert not re.search(forbidden, code), forbidden


_DOM = r"""
const vm = require("vm");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const listeners = new Map();
const timers = [];
const camel = name => name.replace(/-(\w)/g, (_, c) => c.toUpperCase());
const dashed = name => name.replace(/[A-Z]/g, c => "-" + c.toLowerCase());

function listen(target, type, fn) {
  if (!listeners.has(target)) listeners.set(target, {});
  (listeners.get(target)[type] ||= []).push(fn);
}
function unlisten(target, type, fn) {
  const found = listeners.get(target)?.[type];
  if (found) listeners.get(target)[type] = found.filter(one => one !== fn);
}
function fire(target, type) {
  const event = {
    type, target, currentTarget: null, stopped: false,
    preventDefault() {}, stopPropagation() { this.stopped = true; },
  };
  const path = [];
  for (let node = target; node; node = node.parentNode) path.push(node);
  if (path[path.length - 1] !== window) {
    if (path[path.length - 1] !== document) path.push(document);
    path.push(window);
  }
  for (const node of path) {
    event.currentTarget = node;
    const own = node["on" + type];
    if (typeof own === "function") own.call(node, event);
    for (const fn of [...(listeners.get(node)?.[type] || [])]) {
      if (typeof fn === "function") fn.call(node, event);
      else fn.handleEvent(event);
    }
    if (event.stopped) break;
  }
}

class Text {
  constructor(data) { this.data = data; this.parentNode = null; this.nodeType = 3; }
  get textContent() { return this.data; }
  set textContent(value) { this.data = String(value); }
  get nodeValue() { return this.data; }
  set nodeValue(value) { this.data = String(value); }
}

class Element {
  constructor(tag, attrs = {}) {
    this.tag = tag; this.attrs = { ...attrs }; this.childNodes = []; this.parentNode = null;
    this.nodeType = 1;
    const styles = {};
    for (const part of (attrs.style || "").split(";")) {
      const [name, value] = part.split(":");
      if (value !== undefined) styles[camel(name.trim())] = value.trim();
    }
    this.style = Object.assign(styles, {
      setProperty(name, value) { this[camel(name)] = value; },
      removeProperty(name) { delete this[camel(name)]; },
    });
  }
  get tagName() { return this.tag.toUpperCase(); }
  get nodeName() { return this.tagName; }
  get children() { return this.childNodes.filter(n => n instanceof Element); }
  get parentElement() { return this.parentNode instanceof Element ? this.parentNode : null; }
  get firstElementChild() { return this.children[0] || null; }
  _sibling(step) {
    const all = this.parentNode ? this.parentNode.children : [this];
    return all[all.indexOf(this) + step] || null;
  }
  get nextElementSibling() { return this._sibling(1); }
  get previousElementSibling() { return this._sibling(-1); }
  get isConnected() { return true; }
  appendChild(node) {
    if (node.parentNode) node.parentNode.removeChild(node);
    node.parentNode = this; this.childNodes.push(node); return node;
  }
  append(...nodes) {
    for (const n of nodes) this.appendChild(typeof n === "string" ? new Text(n) : n);
  }
  replaceChildren(...nodes) { this.childNodes = []; this.append(...nodes); }
  removeChild(node) {
    this.childNodes = this.childNodes.filter(n => n !== node); node.parentNode = null; return node;
  }
  remove() { this.parentNode?.removeChild(this); }
  getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; }
  setAttribute(name, value) { this.attrs[name] = String(value); }
  removeAttribute(name) { delete this.attrs[name]; }
  hasAttribute(name) { return name in this.attrs; }
  toggleAttribute(name, force) {
    const on = force === undefined ? !(name in this.attrs) : !!force;
    if (on) this.attrs[name] ??= ""; else delete this.attrs[name];
    return on;
  }
  get id() { return this.attrs.id || ""; }
  get name() { return this.attrs.name || ""; }
  get type() {
    if (this.tag === "select") return "select-one";
    return this.attrs.type || (this.tag === "input" ? "text" : "");
  }
  get className() { return this.attrs.class || ""; }
  set className(value) { this.attrs.class = value; }
  get classList() {
    const node = this;
    const all = () => node.className.split(/\s+/).filter(Boolean);
    const save = list => { node.attrs.class = list.join(" "); };
    return {
      contains: c => all().includes(c),
      add: (...cs) => save([...new Set([...all(), ...cs])]),
      remove: (...cs) => save(all().filter(c => !cs.includes(c))),
      toggle(c, force) {
        const on = force === undefined ? !all().includes(c) : !!force;
        if (on) this.add(c); else this.remove(c);
        return on;
      },
    };
  }
  get dataset() {
    const node = this;
    return new Proxy({}, {
      get: (_, key) => node.attrs["data-" + dashed(String(key))],
      set: (_, key, value) => {
        node.attrs["data-" + dashed(String(key))] = String(value);
        return true;
      },
      has: (_, key) => "data-" + dashed(String(key)) in node.attrs,
    });
  }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(value) { this.toggleAttribute("hidden", !!value); }
  get open() { return "open" in this.attrs; }
  set open(value) { this.toggleAttribute("open", !!value); }
  get disabled() { return "disabled" in this.attrs; }
  set disabled(value) { this.toggleAttribute("disabled", !!value); }
  get textContent() { return this.childNodes.map(n => n.textContent).join(""); }
  set textContent(value) { this.childNodes = []; this.append(String(value)); }
  get innerText() { return this.textContent; }
  set innerText(value) { this.textContent = value; }
  get innerHTML() { throw new Error("innerHTML is not allowed"); }
  set innerHTML(value) { throw new Error("innerHTML is not allowed"); }
  get options() { return this.querySelectorAll("option"); }
  get selectedIndex() {
    const all = this.options;
    if (this._selected !== undefined) return this._selected;
    const marked = all.findIndex(o => "selected" in o.attrs);
    return marked >= 0 ? marked : all.length ? 0 : -1;
  }
  set selectedIndex(value) { this._selected = value; }
  get selectedOptions() { const o = this.options[this.selectedIndex]; return o ? [o] : []; }
  get value() {
    if (this.tag === "select") return this.selectedOptions[0]?.value ?? "";
    if (this.tag === "option") return this.attrs.value ?? this.textContent.trim();
    return this._value ?? this.attrs.value ?? "";
  }
  set value(value) {
    const wanted = String(value);
    if (this.tag === "select") this._selected = this.options.findIndex(o => o.value === wanted);
    else if (this.tag === "option") this.attrs.value = String(value);
    else this._value = String(value);
  }
  get label() { return this.attrs.label ?? this.textContent.trim(); }
  get text() { return this.textContent.trim(); }
  get elements() { return this.querySelectorAll("input, select, button, textarea"); }
  get control() {
    if (this.attrs.for) return document.getElementById(this.attrs.for);
    return this.querySelector("input, select");
  }
  reset() {
    for (const one of this.elements) { delete one._value; delete one._selected; }
    fire(this, "reset");
  }
  addEventListener(type, fn) { listen(this, type, fn); }
  removeEventListener(type, fn) { unlisten(this, type, fn); }
  dispatchEvent(event) { fire(this, event.type); return true; }
  matches(selector) { return split(selector, ",").some(one => matches(this, one.trim())); }
  closest(selector) {
    for (let node = this; node instanceof Element; node = node.parentNode) {
      if (node.matches(selector)) return node;
    }
    return null;
  }
  contains(other) {
    for (let node = other; node; node = node.parentNode) if (node === this) return true;
    return false;
  }
  _all() { return this.children.flatMap(c => [c, ...c._all()]); }
  querySelectorAll(selector) { return this._all().filter(n => n.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  getElementsByTagName(tag) { return this.querySelectorAll(tag); }
  getElementsByClassName(name) { return this._all().filter(n => n.classList.contains(name)); }
}

// Splits at a separator that is not inside brackets or parentheses.
function split(text, separator) {
  const found = [""];
  let depth = 0;
  for (const c of text) {
    if (c === "[" || c === "(") depth++;
    if (c === "]" || c === ")") depth--;
    if (depth === 0 && (separator === " " ? /\s/.test(c) : c === separator)) found.push("");
    else found[found.length - 1] += c;
  }
  return found;
}

function compound(node, text) {
  const part = new RegExp([
    /^(\*|[a-zA-Z][\w-]*)/, /#([\w-]+)/, /\.([\w-]+)/,
    /\[\s*([\w-]+)\s*(?:([~^$*|]?=)\s*(?:"([^"]*)"|'([^']*)'|([^\]\s]*))\s*)?\]/,
    /:not\(([^()]*)\)/, /:(checked)/,
  ].map(one => one.source).join("|"), "y");
  let at = 0;
  while (at < text.length) {
    part.lastIndex = at;
    const m = part.exec(text);
    if (!m) throw new Error("unsupported selector: " + text);
    at = part.lastIndex;
    const [, tag, id, cls, name, op, v1, v2, v3, not, checked] = m;
    if (tag && tag !== "*" && tag.toLowerCase() !== node.tag) return false;
    if (id && node.id !== id) return false;
    if (cls && !node.classList.contains(cls)) return false;
    if (name) {
      const have = node.attrs[name];
      if (have === undefined) return false;
      const want = v1 ?? v2 ?? v3;
      if (op === "=" && have !== want) return false;
      if (op === "~=" && !have.split(/\s+/).includes(want)) return false;
      if (op === "^=" && !have.startsWith(want)) return false;
      if (op === "$=" && !have.endsWith(want)) return false;
      if (op === "*=" && !have.includes(want)) return false;
      if (op === "|=" && have !== want && !have.startsWith(want + "-")) return false;
    }
    if (not !== undefined && node.matches(not)) return false;
    if (checked && !("checked" in node.attrs)) return false;
  }
  return true;
}

function matches(node, selector) {
  const spaced = selector.replace(/\s*>\s*/g, " > ").replace(/^ > /, "");
  const tokens = split(spaced, " ").filter(Boolean);
  const at = (node, index) => {
    if (tokens[index] === ":scope") return true;
    if (!compound(node, tokens[index])) return false;
    if (index === 0) return true;
    if (tokens[index - 1] === ">") {
      return !!node.parentElement && at(node.parentElement, index - 2);
    }
    for (let up = node.parentElement; up; up = up.parentElement) if (at(up, index - 1)) return true;
    return false;
  };
  return at(node, tokens.length - 1);
}

const top = new Element("html");
const head = top.appendChild(new Element("head"));
const body = top.appendChild(new Element("body"));
const document = {
  documentElement: top, head, body, readyState: "loading", currentScript: null, nodeType: 9,
  getElementById: id => top._all().find(n => n.id === id) || null,
  querySelector: s => top.querySelector(s),
  querySelectorAll: s => top.querySelectorAll(s),
  getElementsByTagName: s => top.querySelectorAll(s),
  getElementsByClassName: s => top.getElementsByClassName(s),
  createElement: tag => new Element(tag),
  createTextNode: data => new Text(String(data)),
  addEventListener: (type, fn) => listen(document, type, fn),
  removeEventListener: (type, fn) => unlisten(document, type, fn),
};
const context = {
  document,
  Element, HTMLElement: Element, Node: { ELEMENT_NODE: 1, TEXT_NODE: 3 },
  Event: class { constructor(type) { this.type = type; } },
  setTimeout: fn => timers.push(fn), clearTimeout: id => { timers[id - 1] = null; },
  requestAnimationFrame: fn => timers.push(fn), queueMicrotask: fn => timers.push(fn),
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  addEventListener: (type, fn) => listen(context, type, fn),
  removeEventListener: (type, fn) => unlisten(context, type, fn),
  console: { log() {}, warn() {}, error() {} },
};
context.window = context.self = context;
const window = context;
vm.createContext(context);

function drain() {
  for (let done = 0; done < timers.length; done++) {
    if (done > 10000) throw new Error("timers never end");
    const fn = timers[done];
    timers[done] = null;
    if (fn) fn();
  }
}

const scripts = [];
function build(parent, data) {
  if (typeof data === "string") { parent.appendChild(new Text(data)); return; }
  const node = parent.appendChild(new Element(data.tag, data.attrs));
  for (const child of data.children) build(node, child);
  if (data.tag === "script" && !/json/.test(data.attrs.type || "")) {
    document.currentScript = node;
    vm.runInContext(node.textContent, context, { timeout: 5000 });
    document.currentScript = null;
  }
}

function visible(node) {
  for (let one = node; one instanceof Element; one = one.parentNode) {
    if (one.tag === "noscript" || one.hidden || one.style.display === "none") return false;
    if (input.hiding.some(selector => {
      try { return one.matches(selector); } catch { return false; }
    })) return false;
  }
  return true;
}

function outside(node) {
  if (node instanceof Text) return node.data;
  if (["script", "style", "select", "noscript"].includes(node.tag)) return "";
  if (node.matches("details.failure") || !visible(node)) return "";
  return node.childNodes.map(outside).join("");
}

for (const child of input.tree.children) build(body, child);
document.readyState = "interactive";
fire(document, "DOMContentLoaded");
document.readyState = "complete";
fire(window, "load");
drain();

const controls = {};
for (const label of top.querySelectorAll("label")) {
  const target = label.control;
  const wordsOf = n =>
    n instanceof Text ? n.data : n.tag === "select" ? "" : n.childNodes.map(wordsOf).join("");
  const words = wordsOf(label).toLowerCase();
  for (const key of ["benchmark", "category", "tag", "wrong", "right"]) {
    if (target.tag === "select" && words.includes(key)) controls[key] = target;
  }
  if (target.tag === "input") controls.search = target;
}

function change(node) {
  for (const type of node.tag === "select" ? ["input", "change"] : ["input", "keyup", "change"]) {
    fire(node, type);
  }
  drain();
}

function state() {
  return {
    entries: top.querySelectorAll("details.failure").map(visible),
    text: outside(top.querySelector("#failures")).replace(/\s+/g, " "),
    controls: Object.values(controls).map(visible),
  };
}

const results = [state()];
for (const step of input.steps) {
  for (const [key, node] of Object.entries(controls)) {
    const before = node.value;
    if (node.tag === "select") {
      delete node._selected;
    } else {
      node.value = "";
    }
    if (node.value !== before) change(node);
  }
  for (const [key, want] of Object.entries(step)) {
    const node = controls[key];
    if (!node) throw new Error("no control for " + key);
    if (node.tag === "select") {
      const option = node.options.find(o => o.value === want || o.textContent.trim() === want);
      if (!option) throw new Error(`no option ${want} of ${key}`);
      node.value = option.value;
    } else {
      node.value = want;
    }
    change(node);
  }
  results.push(state());
}
process.stdout.write(JSON.stringify(results));
"""


def _as_data(node: Any) -> Any:
    if isinstance(node, str):
        return node
    return {"tag": node.tag, "attrs": node.attrs, "children": [_as_data(c) for c in node.children]}


def _hiding_selectors(page: Any) -> list[str]:
    """The selectors of the page's style that hide, without those for <noscript>."""
    noscript = [style for node in page.all("noscript") for style in node.all("style")]
    css = " ".join(script_text(node) for node in page.all("style") if node not in noscript)
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    return [
        selector.strip()
        for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
        if re.search(r"display\s*:\s*none", body)
        for selector in selectors.split(",")
    ]


def test_the_filters_hide_and_show_entries(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
    parse_html: Callable[[str], Any],
    tmp_path: Path,
) -> None:
    # "raw" is part of "folder-raw": the filters on arms must compare whole names.
    arms = [external(ZULU), FolderArm(type="folder", variant="raw"), external(SHORT)]
    config = config_of(benchmarks=[ALPHA, BETA], arms=arms)
    run_dir = new_run(config)
    with ResultStore(run_dir) as store:
        add(
            store,
            ALPHA,
            "e1",
            {
                ZULU: [{"label": RIGHT, "answer": "in the Shed"}],
                RAW: [WRONG],
                SHORT: [RIGHT],
            },
            question="Where does Mira keep the Kayak?",
            category="single-hop",
            trust_tags=["update", "temporal"],
        )
        add(
            store,
            ALPHA,
            "e2",
            {ZULU: [WRONG], RAW: [{"label": RIGHT, "rationale": "quokka"}], SHORT: [WRONG]},
            question="When was the ÉCLAIR baked?",
            category="multi-hop",
            trust_tags=["temporal"],
        )
        add(
            store,
            BETA,
            "e3",
            {ZULU: [RIGHT], RAW: [WRONG]},
            question="Who owns the canoe?",
            category="single-hop",
        )
        add(
            store,
            BETA,
            "e4",
            {ZULU: [RIGHT, WRONG], RAW: [WRONG]},
            question="What colour is the oar?",
            category="open",
            trust_tags=["conflict"],
        )
    page = read_report(run_dir)
    panel = parse_html(render_panel(run_dir, config))
    ids = [f"{ALPHA}-e1", f"{ALPHA}-e2", f"{BETA}-e3", f"{BETA}-e4"]
    order = [next(i for i in ids if i in entry.text) for entry in entries_of(panel)]
    assert sorted(order) == ids
    e1, e2, e3, e4 = ids
    cases: list[tuple[dict[str, str], set[str]]] = [
        ({"benchmark": ALPHA}, {e1, e2}),
        ({"category": "single-hop"}, {e1, e3}),
        ({"tag": "temporal"}, {e1, e2}),
        ({"tag": "conflict"}, {e4}),
        ({"right": ZULU}, {e1, e3}),
        ({"right": SHORT}, {e1}),
        ({"wrong": SHORT}, {e2}),
        ({"wrong": RAW}, {e1, e3, e4}),
        ({"search": "kAYAK"}, {e1}),
        ({"search": "éclair"}, {e2}),
        ({"search": "shed"}, {e1}),
        ({"search": e3.upper()}, {e3}),
        ({"search": "quokka"}, set()),  # only in a judge's reason
        ({"benchmark": BETA, "category": "single-hop"}, {e3}),
        ({"benchmark": ALPHA, "wrong": ZULU}, {e2}),
        ({"tag": "temporal", "search": "mira"}, {e1}),
        ({}, set(ids)),
    ]

    # Without scripts the whole list is readable.
    assert all("hidden" not in entry.attrs for entry in entries_of(panel))
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "dom.js"
    script.write_text(_DOM, encoding="utf-8")
    data = {
        "tree": _as_data(panel),
        "hiding": _hiding_selectors(page),
        "steps": [step for step, _ in cases],
    }
    done = subprocess.run(
        [node, str(script)],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    first, *results = json.loads(done.stdout)

    for step, result, wanted in zip(
        [{}] + [s for s, _ in cases],
        [first, *results],
        [set(ids)] + [w for _, w in cases],
        strict=True,
    ):
        shown = {probe for probe, on in zip(order, result["entries"], strict=True) if on}
        assert shown == wanted, step
        count = rf"(?<!\d){len(wanted)}(?!\d)[^.]{{0,30}}?\bof\s+4(?!\d)"
        assert re.search(count, result["text"]), (step, result["text"])
        # With the script running the filters are shown.
        assert len(result["controls"]) == 6 and all(result["controls"]), step


def test_without_scripts_the_filters_are_hidden(
    run: Path, read_report: Callable[[Path], Any]
) -> None:
    with ResultStore(run) as store:
        add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [WRONG]})

    page = read_report(run)

    section = page.by_id("failures")
    hiding = _hiding_selectors(page)
    in_noscript = " ".join(
        script_text(style) for node in page.all("noscript") for style in node.all("style")
    )

    def paths(node: Any, above: list[Any]) -> list[list[Any]]:
        here = [*above, node]
        found = [here]
        for child in node.children:
            if not isinstance(child, str):
                found += paths(child, here)
        return found

    def hidden(node: Any) -> bool:
        attrs = node.attrs
        if "hidden" in attrs or re.search(r"display\s*:\s*none", attrs.get("style", "")):
            return True
        names = [f".{name}" for name in attrs.get("class", "").split()]
        names += [f"#{attrs['id']}"] if "id" in attrs else []
        return any(
            re.search(rf"{re.escape(name)}(?![\w-])", selector)
            for name in names
            for selector in [*hiding, *re.findall(r"[^{}]+(?=\{[^}]*none)", in_noscript)]
        )

    controls = [p for p in paths(section, []) if p[-1].tag in ("select", "input")]
    assert len(controls) == 6
    for path in controls:
        assert any(hidden(node) for node in path), path[-1].attrs
    for entry in entries_of(section):
        assert not hidden(entry)


# --- hostile text ---

HOSTILE = [
    "</script><script>alert(1)</script>",
    '"><img src=x onerror=alert(2)>',
    "</details></section><h1>owned</h1>",
    "' onmouseover='alert(3)",
    "<!-- {{ 7*7 }} {% raw %} &amp;",
]


def _hostile_run(run_dir: Path, texts: Sequence[str]) -> None:
    """One entry in which every text from the data or a model is one of `texts`."""
    one, two, three, four, five = texts
    with ResultStore(run_dir) as store:
        probe = add(
            store,
            ALPHA,
            "p",
            {
                ZULU: [
                    {
                        "label": RIGHT,
                        "status": "conflict",
                        "answer": one,
                        "rationale": two,
                        "alternatives": [three, four],
                        "citations": [five, one],
                    }
                ],
                RAW: [{"label": WRONG, "answer": two, "rationale": three}],
            },
            question=four,
            gold_answers=[five, two],
            category=two,
            evidence_source_ids=[three, one],
        )
    for arm in (ZULU, RAW):
        trace(run_dir, probe, arm, [(one, {two: three}, four), (five, {"q": one}, two)])


@pytest.mark.parametrize("turn", range(len(HOSTILE)))
def test_text_of_datasets_and_models_cannot_inject_html(
    turn: int,
    new_run: Callable[..., Path],
    config: Any,
    read_report: Callable[[Path], Any],
    parse_html: Callable[[str], Any],
    tmp_path: Path,
) -> None:
    benign = [f"plain{i}" for i in range(5)]
    run_dir = new_run(config)
    other = tmp_path / "benign"
    shutil.copytree(run_dir, other)
    # Each turn puts every hostile text into another place.
    texts = HOSTILE[turn:] + HOSTILE[:turn]
    _hostile_run(run_dir, texts)
    _hostile_run(other, benign)

    hostile, plain = (parse_html(render_panel(d, config)) for d in (run_dir, other))

    def shape(root: Any) -> list[tuple[str, list[str]]]:
        return [(node.tag, sorted(node.attrs)) for node in root.walk()]

    assert shape(hostile) == shape(plain)
    assert [script_text(n) for n in hostile.all("script")] == [
        script_text(n) for n in plain.all("script")
    ]
    (entry,) = entries_of(hostile)
    assert entry.attrs["data-category"] == texts[1]
    for text in HOSTILE:
        assert " ".join(text.split()) in entry.text, text
    page = read_report(run_dir)
    assert page.all("img") == []
    assert len(page.all("h1")) == 1
    assert not [n for n in page.walk() if any(name.startswith("on") for name in n.attrs)]
    assert page.by_id("metadata")


def test_a_lone_surrogate_in_a_trace_does_not_stop_the_report(
    run: Path, read_report: Callable[[Path], Any]
) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [WRONG]})
    trace(run, probe, ZULU, [("read", {"path": "a\udcff"}, "before\ud800after")])

    entries = entries_of(read_report(run))

    assert len(entries) == 1
    entry = entries[0]
    assert "before" in entry.text and "after" in entry.text


# --- in the report ---


def test_the_panel_comes_after_the_categories() -> None:
    from memh.report.panels import categories, failures, metadata

    at = build.PANELS.index(failures.render)

    assert build.PANELS[at - 1] is categories.render
    assert at < build.PANELS.index(metadata.render)


def test_the_report_reads_the_traces_of_the_run_once(
    run: Path, read_report: Callable[[Path], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [WRONG]})
    trace(run, probe, ZULU, [("seen_tool", {}, "SeenResult")])
    trace(run, probe, RAW, [("other_tool", {}, "OtherResult")])
    opened: list[str] = []
    real_open = io.open

    def counting(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file).endswith(".jsonl") and Path(str(file)).parent.name == "traces":
            opened.append(Path(str(file)).name)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", counting)
    monkeypatch.setattr(builtins, "open", counting)
    # The JSON of the page reads the traces on its own; here only the panel counts.
    monkeypatch.setattr("memh.report.summary_disagreements._WITH_TRACES", 0)

    page = read_report(run)

    assert "SeenResult" in page.by_id("failures").text
    assert sorted(opened) == sorted(f"{probe.instance_id}__{arm}.jsonl" for arm in (ZULU, RAW))


def test_the_context_of_a_report_holds_the_run_directory(
    run: Path, read_report: Callable[[Path], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []

    def panel(store: ResultStore, ctx: ReportContext) -> Markup:
        seen.append(ctx.run_dir)
        return Markup("")

    monkeypatch.setattr(build, "PANELS", (panel,))
    read_report(run)

    assert seen == [run]
