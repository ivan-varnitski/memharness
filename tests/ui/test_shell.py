"""The page that holds every screen, and the files it loads."""

import json
import re
from collections.abc import Callable
from importlib.resources import files
from typing import Any
from urllib.parse import urljoin

import pytest

SCREENS = [
    ("/new", "new", "New run"),
    ("/live", "live", "Live"),
    ("/report/r-1", "report", "Report"),
    ("/runs", "runs", "Runs"),
    ("/style", "style", "Style guide"),
]
NAV = ["/new", "/live", "/report", "/runs", "/style"]
STATIC = [
    "tokens.css",
    "fonts.css",
    "app.css",
    "metrics.js",
    "theme.js",
    "core.js",
    "trace.js",
    "style.js",
    "fonts/geist.woff2",
    "fonts/geist-mono.woff2",
    "fonts/OFL.txt",
]


def packaged(name: str) -> bytes:
    return files("memh.ui").joinpath("static", *name.split("/")).read_bytes()


def is_packaged(name: str) -> bool:
    return files("memh.ui").joinpath("static", *name.split("/")).is_file()


@pytest.mark.parametrize(("path", "screen", "title"), SCREENS)
def test_screen_links_and_title(
    get: Callable[..., Any], html: Callable[[str], Any], path: str, screen: str, title: str
) -> None:
    root = html(get(path).text)
    (body,) = root.all("body")
    assert body.attrs["data-screen"] == screen
    assert root.all("title")[0].text().strip() == f"{title} · Memory Harness"
    (nav,) = root.all("nav")
    links = [a for a in nav.all("a") if a.attrs.get("href") in NAV]
    assert [a.attrs["href"] for a in links] == NAV
    assert [" ".join(a.text().split()) for a in links] == [t for _, _, t in SCREENS]
    present = [a.attrs["href"] for a in root.all("a") if a.attrs.get("aria-current") == "page"]
    assert present == [NAV[[s for _, s, _ in SCREENS].index(screen)]]
    assert "Memory Harness" in nav.text()


@pytest.mark.parametrize("path", ["/favicon.ico", "/static/icon.svg"])
def test_there_is_an_icon(get: Callable[..., Any], path: str) -> None:
    answer = get(path)
    assert answer.status == 200
    assert answer.headers["content-type"].startswith("image/svg+xml")
    assert answer.body == packaged("icon.svg")


def test_a_page_names_its_icon(get: Callable[..., Any], html: Callable[[str], Any]) -> None:
    links = html(get("/live").text).all("link")
    assert [a.attrs["href"] for a in links if a.attrs["rel"] == "icon"] == ["/static/icon.svg"]


def test_the_badge_at_live_is_hidden(get: Callable[..., Any], html: Callable[[str], Any]) -> None:
    root = html(get("/new").text)
    (badge,) = [n for n in root.all() if n.attrs.get("id") == "nav-live"]
    assert "hidden" in badge.attrs
    assert "badge" in badge.classes()
    assert badge.parent.attrs.get("href") == "/live"


def test_the_main_part_is_left_to_the_script(
    get: Callable[..., Any], html: Callable[[str], Any]
) -> None:
    root = html(get("/runs").text)
    (main,) = root.all("main")
    assert main.attrs["id"] == "main"
    assert main.attrs["tabindex"] == "-1"
    assert "page" in main.classes()
    assert any("JavaScript" in n.text() for n in root.all("noscript"))


def model_items(root: Any) -> list[tuple[str, str, str]]:
    """Per entry of the menu bar that has a dot: its words, the dot's tone and its tooltip."""
    (nav,) = root.all("nav")
    found = []
    for item in nav.all():
        if "data-tip" not in item.attrs:
            continue
        dots = [n for n in item.all() if "dot" in n.classes()]
        if len(dots) == 1:
            words = " ".join(item.text().split())
            found.append((words, dots[0].attrs["data-tone"], item.attrs["data-tip"]))
    return found


@pytest.mark.parametrize(
    ("agent", "judge"),
    [
        (("coder-model", "127.0.0.1:4000", True), ("judge-model", "10.0.0.7:8080", False)),
        (("other-agent", "models.internal:81", False), ("other-judge", "127.0.0.1:5", True)),
    ],
)
def test_the_models_are_in_the_menu_bar(
    get: Callable[..., Any],
    backend: Any,
    html: Callable[[str], Any],
    agent: tuple[str, str, bool],
    judge: tuple[str, str, bool],
) -> None:
    backend.values["models"] = {
        role: dict(zip(("name", "at", "ok"), values, strict=True))
        for role, values in (("agent", agent), ("judge", judge))
    }
    items = model_items(html(get("/runs").text))
    assert [words for words, _, _ in items] == [f"Agent {agent[0]}", f"Judge {judge[0]}"]
    assert [tone for _, tone, _ in items] == ["good" if m[2] else "bad" for m in (agent, judge)]
    assert agent[1] in items[0][2]
    assert judge[1] in items[1][2]


def test_without_models_the_list_is_left_out(
    get: Callable[..., Any], backend: Any, html: Callable[[str], Any]
) -> None:
    backend.values["models"] = None
    answer = get("/runs")
    assert answer.status == 200
    (nav,) = html(answer.text).all("nav")
    assert not [n for n in nav.all() if "dot" in n.classes()]
    assert "Agent" not in nav.text()
    assert "Judge" not in nav.text()


def test_the_models_are_escaped(
    get: Callable[..., Any], backend: Any, html: Callable[[str], Any]
) -> None:
    name = "<img src=x onerror=alert(1)>"
    at = '"><script>alert(2)</script>'
    backend.values["models"] = {
        "agent": {"name": name, "at": at, "ok": True},
        "judge": {"name": "a & b", "at": "' onmouseover='alert(3)", "ok": True},
    }
    answer = get("/runs")
    root = html(answer.text)
    assert root.all("img") == []
    assert "<script>alert(2)" not in answer.text
    assert not [k for n in root.all() for k in n.attrs if k.startswith("on")]
    items = model_items(root)
    assert [words for words, _, _ in items] == [f"Agent {name}", "Judge a & b"]
    assert at in items[0][2]


HOSTILE = "</script><script>alert(1)"
NASTY = f"{HOSTILE} <!-- & \u2028 \u2029 > ü"


@pytest.mark.parametrize(
    ("path", "method"),
    [("/new", "new"), ("/live", "live"), ("/runs", "runs"), ("/report/r-1", "report")],
)
@pytest.mark.parametrize("name", [HOSTILE, NASTY])
def test_the_state_cannot_end_its_element(
    get: Callable[..., Any],
    backend: Any,
    html: Callable[[str], Any],
    path: str,
    method: str,
    name: str,
) -> None:
    state = [{"id": "r-1", "name": name, name: 1.5, "none": None, "yes": True}]
    if method != "runs":
        state = {"run": state[0]}
    backend.values[method] = state
    answer = get(path)
    root = html(answer.text)
    (script,) = [s for s in root.all("script") if s.attrs.get("id") == "state"]
    assert script.attrs["type"] == "application/json"
    written = script.text()
    for character in ("<", ">", "&", "\u2028", "\u2029"):
        assert character not in written
    assert r"\u003c/script\u003e" in written.lower()
    assert json.loads(written) == state
    assert "<script>alert(1)" not in answer.text


@pytest.mark.parametrize(("path", "screen", "title"), SCREENS)
def test_the_scripts_and_styles_in_order(
    get: Callable[..., Any], html: Callable[[str], Any], path: str, screen: str, title: str
) -> None:
    assert is_packaged("style.js")
    root = html(get(path).text)
    (head,) = root.all("head")
    (body,) = root.all("body")

    def address(value: str) -> str:
        return urljoin(path, value)

    sheets = [
        address(n.attrs["href"]) for n in head.all("link") if n.attrs.get("rel") == "stylesheet"
    ]
    assert sheets == ["/static/tokens.css", "/static/fonts.css", "/static/app.css"]

    (theme,) = head.all("script")
    assert address(theme.attrs["src"]) == "/static/theme.js"
    assert not {"defer", "async"} & set(theme.attrs)

    loaded = [address(s.attrs["src"]) for s in body.all("script") if "src" in s.attrs]
    wanted = ["/static/metrics.js", "/static/core.js", "/static/trace.js"]
    # A screen of a later task is served without its script until the file exists.
    if is_packaged(f"{screen}.js"):
        wanted.append(f"/static/{screen}.js")
    assert loaded == wanted
    assert all(s.attrs.get("type") != "module" for s in root.all("script"))

    everything = body.all()
    (main,) = body.all("main")
    first_script = next(n for n in everything if n.tag == "script" and "src" in n.attrs)
    assert everything.index(main) < everything.index(first_script)

    for asset in sheets + loaded + [address(theme.attrs["src"])]:
        answer = get(asset)
        assert answer.status == 200, asset
        assert answer.body == packaged(asset.removeprefix("/static/"))


@pytest.mark.parametrize(("path", "screen", "title"), SCREENS)
def test_nothing_inline_and_nothing_from_the_network(
    get: Callable[..., Any], html: Callable[[str], Any], path: str, screen: str, title: str
) -> None:
    answer = get(path)
    assert answer.status == 200
    root = html(answer.text)
    inline = [s for s in root.all("script") if "src" not in s.attrs]
    assert [(s.attrs.get("id"), s.attrs.get("type")) for s in inline] == [
        ("state", "application/json")
    ]
    assert root.all("style") == []
    for node in root.all():
        assert not [name for name in node.attrs if name.startswith("on")]
        for part in node.attrs.get("style", "").split(";"):
            assert not part.strip() or part.strip().startswith("--")
    assert "http://" not in answer.text
    assert "https://" not in answer.text


@pytest.mark.parametrize("name", STATIC)
def test_a_static_file_is_in_the_package_and_served(get: Callable[..., Any], name: str) -> None:
    content = packaged(name)
    assert content
    answer = get(f"/static/{name}")
    assert answer.status == 200
    assert answer.body == content


@pytest.mark.parametrize(
    "name", ["nothing.js", "../server.py", "../backend.py", "fonts/../../server.py"]
)
def test_only_the_static_files_are_served(get: Callable[..., Any], name: str) -> None:
    assert get("/static/app.css").status == 200
    assert get(f"/static/{name}").status == 404


@pytest.mark.parametrize("name", [n for n in STATIC if n.endswith((".js", ".css"))])
def test_styles_and_scripts_load_nothing_from_the_network(name: str) -> None:
    text = packaged(name).decode("utf-8")
    assert "http://" not in text
    assert "https://" not in text


@pytest.mark.parametrize("name", ["fonts/geist.woff2", "fonts/geist-mono.woff2"])
def test_the_fonts_are_fonts(name: str) -> None:
    content = packaged(name)
    assert content[:4] == b"wOF2"
    assert len(content) > 10_000


def test_the_licence_of_the_fonts() -> None:
    assert "open font license" in packaged("fonts/OFL.txt").decode("utf-8").lower()


def test_the_fonts_are_declared_and_named_by_the_tokens() -> None:
    faces = re.findall(r"@font-face\s*\{(.*?)\}", packaged("fonts.css").decode(), re.S)
    assert len(faces) == 2
    found = {}
    for face in faces:
        rules = dict(
            (part.split(":", 1)[0].strip(), part.split(":", 1)[1].strip())
            for part in face.split(";")
            if ":" in part
        )
        assert rules["font-weight"] == "100 900"
        assert rules["font-display"] == "swap"
        found[rules["font-family"].strip("\"'")] = rules["src"]
    assert found == {
        "Geist": 'url("fonts/geist.woff2") format("woff2")',
        "Geist Mono": 'url("fonts/geist-mono.woff2") format("woff2")',
    }
    tokens = packaged("tokens.css").decode()
    assert re.search(r"--font-sans:\s*Geist,", tokens)
    assert re.search(r'--font-mono:\s*"Geist Mono",', tokens)


def test_the_metrics_of_the_scripts() -> None:
    text = packaged("metrics.js").decode("utf-8")
    assert "/* metrics:start */" in text and "/* metrics:end */" in text
    assert "const METRICS = " in text
    for metric in ("accuracy", "false_statement_rate", "tokens", "turns"):
        assert f'"{metric}"' in text


DEMO_TIP = "All runs, questions and numbers are invented."


def demo_badges(root: Any) -> list[Any]:
    return [n for n in root.all() if "badge" in n.classes() and n.text().strip() == "Demo"]


@pytest.mark.parametrize(("path", "screen", "title"), SCREENS)
def test_the_demo_says_so_beside_the_brand(
    get: Callable[..., Any],
    backend: Any,
    html: Callable[[str], Any],
    path: str,
    screen: str,
    title: str,
) -> None:
    models = dict(backend.values["models"])
    backend.values["models"] = models | {"demo": True}
    root = html(get(path).text)

    (nav,) = root.all("nav")
    badges = demo_badges(nav)
    assert len(badges) == 1
    badge = badges[0]
    assert demo_badges(root) == [badge]
    assert badge.attrs["data-tip"] == DEMO_TIP
    assert "hidden" not in badge.attrs
    (brand,) = [n for n in nav.all() if "brand" in n.classes()]
    if badge.parent is not brand:
        # Or right next to it.
        siblings = [n for n in brand.parent.children if not isinstance(n, str)]
        assert badge in siblings
        assert abs(siblings.index(badge) - siblings.index(brand)) == 1
    assert "Memory Harness" in brand.text()
    words = [text for text, _, _ in model_items(root)]
    assert words == ["Agent coder-model", "Judge judge-model"]

    # Without the key nothing of it is there.
    backend.values["models"] = models
    plain = html(get(path).text)
    assert demo_badges(plain) == []
    assert DEMO_TIP not in get(path).text
