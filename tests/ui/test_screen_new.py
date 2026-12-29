"""The screen New run: what Python gives the page. What the script draws is checked by pictures."""

import json
import re
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

SCRIPT = "/static/new.js"
SHARED = ["/static/metrics.js", "/static/core.js", "/static/trace.js"]

CONFIGURED = {
    "sizes": [{"id": "small", "name": "Small", "time": "1 h", "text": "a & b"}],
    "benchmarks": [
        {
            "id": "locomo",
            "name": "LoCoMo </script>",
            "types": ["<single>"],
            "data": "missing",
            "sizes": {"small": {"questions": 37, "data": "missing", "download_mb": None}},
        }
    ],
    "arms": [{"id": "files", "text": "Folder", "external": False, "reads": 1}],
    "models": {"agent": {"name": "m", "at": "127.0.0.1:4000", "ok": True}, "judge": None},
    "active": "r-9",
    "draft": {"name": "x", "sizes": {"locomo": "small"}, "arms": ["files"], "repeats": 3},
    "plan": {"questions": 37, "start": {"ok": False, "reason": "A run is in progress."}},
}
UNCONFIGURED = {
    "sizes": [],
    "benchmarks": [],
    "arms": [],
    "models": None,
    "active": None,
    "draft": {"name": "", "sizes": {}, "arms": [], "repeats": 1, "judging": "after"},
    "plan": {"questions": 0, "yaml": "", "notices": [], "start": {"ok": False, "reason": "No."}},
}


def loaded_scripts(html: Callable[[str], Any], page: str) -> list[str]:
    return [s.attrs["src"] for s in html(page).all("script") if "src" in s.attrs]


def embedded(html: Callable[[str], Any], page: str) -> Any:
    (script,) = [s for s in html(page).all("script") if s.attrs.get("id") == "state"]
    return json.loads(script.text())


def test_the_page_loads_the_script_after_the_shared_ones(
    get: Callable[..., Any], html: Callable[[str], Any]
) -> None:
    loaded = loaded_scripts(html, get("/new").text)
    assert loaded == ["/static/theme.js", *SHARED, SCRIPT]


def test_the_script_is_served(get: Callable[..., Any]) -> None:
    answer = get(SCRIPT)
    assert answer.status == 200
    assert answer.body == files("memh.ui").joinpath("static", "new.js").read_bytes()
    assert "javascript" in answer.headers["content-type"]


def test_the_script_registers_its_screen(get: Callable[..., Any]) -> None:
    answer = get(SCRIPT)
    assert answer.status == 200
    assert re.search(r"^\s*SCREENS(\.new|\[['\"]new['\"]\])\s*=(?!=)", answer.text, re.M)


@pytest.mark.parametrize(
    "state", [CONFIGURED, UNCONFIGURED], ids=["configured", "no configuration"]
)
def test_the_script_gets_the_state_of_the_backend(
    get: Callable[..., Any], backend: Any, html: Callable[[str], Any], state: Any
) -> None:
    backend.values["new"] = state
    page = get("/new").text
    assert SCRIPT in loaded_scripts(html, page)
    assert embedded(html, page) == state


def test_the_script_gets_the_state_of_the_demo(
    tmp_path: Path, request_to: Callable[..., Any], html: Callable[[str], Any]
) -> None:
    from memh.ui.demo import DemoBackend
    from memh.ui.server import create_app

    started = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)
    demo = DemoBackend(tmp_path, at=0.4, now=lambda: started)
    try:
        page = request_to(create_app(demo, port=7700), "GET", "/new").text
        state = demo.new()
    finally:
        demo.close()
    assert state["benchmarks"]
    assert SCRIPT in loaded_scripts(html, page)
    assert embedded(html, page) == json.loads(json.dumps(state))


# A reader of the scripts, just enough to find what they declare at their top level.
TOKEN = re.compile(
    r"(?P<skip>\s+|//[^\n]*|/\*.*?\*/)"
    r"|(?P<word>[A-Za-z_$][\w$]*|\d[\w.]*|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\")"
    r"|(?P<punct>.)",
    re.S,
)
REGEX = re.compile(r"/(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\[\n])+/[a-z]*")
TEMPLATE = re.compile(r"(?:\\.|\$(?!\{)|[^`\\$])*(`|\$\{)", re.S)


def top_level_names(source: str) -> list[str]:
    names: list[str] = []
    holes: list[int] = []  # the depth at each `${` that is open
    depth, at, before, wanted, listing = 0, 0, "", False, False
    while at < len(source):
        char = source[at]
        if char == "`" or (char == "}" and holes and holes[-1] == depth - 1):
            if char == "}":
                depth = holes.pop()
            part = TEMPLATE.match(source, at + 1)
            assert part, "a template literal does not end"
            at, before = part.end(), "a"
            if part[1] == "${":
                holes.append(depth)
                depth, before = depth + 1, "("
            continue
        starts_value = before in {"", "return", "typeof", *"(,=:[!&|?{};+-*%<>~^"}
        if char == "/" and source[at + 1 : at + 2] not in ("/", "*") and starts_value:
            regex = REGEX.match(source, at)
            if regex:
                at, before = regex.end(), "a"
                continue
        token = TOKEN.match(source, at)
        assert token
        at = token.end()
        if token.lastgroup == "skip":
            continue
        text = token[0]
        if token.lastgroup == "punct":
            if text in "([{":
                depth += 1
            elif text in ")]}":
                depth -= 1
            elif depth == 0 and text == ",":
                wanted = listing
            elif depth == 0 and text == ";":
                wanted = listing = False
            elif text != "*":
                wanted = False
        elif depth == 0:
            if text in ("const", "let", "var") and before != ".":
                wanted = listing = True
            elif text in ("function", "class") and before not in {".", "=", "(", ",", ":", "?"}:
                wanted, listing = True, False
            elif wanted:
                names.append(text)
                wanted = False
        before = text
    assert depth == 0, "the brackets of a script do not match"
    return names


def test_no_top_level_name_is_declared_twice(
    get: Callable[..., Any], html: Callable[[str], Any]
) -> None:
    loaded = loaded_scripts(html, get("/new").text)
    assert SCRIPT in loaded
    names = Counter(name for src in loaded for name in top_level_names(get(src).text))
    # The reader finds what the shared scripts declare, also the later names of a list.
    assert {"$", "$$", "esc", "hide", "SCREENS", "TraceView", "drawRails"} <= set(names)
    assert [name for name, count in names.items() if count > 1] == []
