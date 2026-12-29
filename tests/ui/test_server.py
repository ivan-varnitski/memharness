"""The routes of the web server and how the errors of a backend are answered."""

import json
import logging
from collections.abc import Callable
from email.message import Message
from typing import Any
from urllib.parse import urlsplit

import pytest

SERVER_ERROR = "Something went wrong in the server. The terminal says more."


def page_state(html: Callable[[str], Any], text: str) -> Any:
    (script,) = [s for s in html(text).all("script") if s.attrs.get("id") == "state"]
    return json.loads(script.text())


@pytest.mark.parametrize(("active", "target"), [(None, "/new"), ("r-77", "/live")])
def test_the_start_page_redirects(
    get: Callable[..., Any], backend: Any, active: str | None, target: str
) -> None:
    backend.values["active"] = active
    answer = get("/")
    assert answer.status == 307
    assert urlsplit(answer.headers["location"]).path == target
    assert ("active",) in backend.calls


@pytest.mark.parametrize(
    ("path", "method", "screen"),
    [
        ("/new", "new", "new"),
        ("/live", "live", "live"),
        ("/runs", "runs", "runs"),
    ],
)
def test_a_page_holds_the_state_of_its_screen(
    get: Callable[..., Any],
    backend: Any,
    html: Callable[[str], Any],
    path: str,
    method: str,
    screen: str,
) -> None:
    answer = get(path)
    assert answer.status == 200
    assert answer.headers["content-type"].startswith("text/html")
    assert backend.work() == [(method,)]
    assert page_state(html, answer.text) == backend.values[method]
    assert html(answer.text).all("body")[0].attrs["data-screen"] == screen


def test_the_style_page_has_no_state(
    get: Callable[..., Any], backend: Any, html: Callable[[str], Any]
) -> None:
    answer = get("/style")
    assert answer.status == 200
    assert page_state(html, answer.text) is None
    assert backend.work() == []


@pytest.mark.parametrize(
    ("run", "query", "compare"),
    [("r-1", "", None), ("2026-12-27_b.2", "compare=r-0", "r-0")],
)
def test_the_report_page(
    get: Callable[..., Any],
    backend: Any,
    html: Callable[[str], Any],
    run: str,
    query: str,
    compare: str | None,
) -> None:
    answer = get(f"/report/{run}", query)
    assert answer.status == 200
    assert backend.work() == [("report", run, compare)]
    assert page_state(html, answer.text) == backend.values["report"]
    assert html(answer.text).all("body")[0].attrs["data-screen"] == "report"


@pytest.mark.parametrize("newest", ["r-9", "other-run"])
def test_report_goes_to_the_newest_run(get: Callable[..., Any], backend: Any, newest: str) -> None:
    backend.values["newest"] = newest
    answer = get("/report")
    assert answer.status == 307
    assert urlsplit(answer.headers["location"]).path == f"/report/{newest}"


def test_report_without_any_run_is_an_empty_page(
    get: Callable[..., Any], backend: Any, html: Callable[[str], Any]
) -> None:
    backend.values["newest"] = None
    answer = get("/report")
    assert answer.status == 200
    assert page_state(html, answer.text) is None
    assert html(answer.text).all("body")[0].attrs["data-screen"] == "report"
    assert backend.work() == [("newest",)]


@pytest.mark.parametrize(
    "draft",
    [
        {
            "name": "a",
            "sizes": {"locomo": "small"},
            "arms": ["files"],
            "repeats": 1,
            "judging": "during",
        },
        {"name": "Übung", "sizes": {}, "arms": [], "repeats": 3, "judging": "after"},
    ],
)
def test_plan_and_start_pass_the_draft_on(
    post: Callable[..., Any], backend: Any, draft: dict[str, Any]
) -> None:
    body = json.dumps(draft).encode()
    planned = post("/api/plan", body)
    assert (planned.status, planned.json()) == (200, backend.values["plan"])
    started = post("/api/runs", body)
    assert (started.status, started.json()) == (200, {"run": "run-started-42"})
    assert backend.calls == [("plan", draft), ("start", draft)]


@pytest.mark.parametrize("action", ["stop", "resume"])
@pytest.mark.parametrize(("run", "body"), [("r-5", b"{}"), ("another.run", b"")])
def test_stop_and_resume(
    post: Callable[..., Any], backend: Any, action: str, run: str, body: bytes
) -> None:
    answer = post(f"/api/runs/{run}/{action}", body)
    assert (answer.status, answer.json()) == (200, {})
    assert backend.work() == [(action, run)]


@pytest.mark.parametrize(
    ("path", "method"), [("/api/live", "live"), ("/api/runs", "runs"), ("/api/data", "data")]
)
def test_the_states_as_json(get: Callable[..., Any], backend: Any, path: str, method: str) -> None:
    answer = get(path)
    assert answer.status == 200
    assert answer.headers["content-type"].startswith("application/json")
    assert answer.json() == backend.values[method]
    assert backend.work() == [(method,)]


def test_no_live_run_is_null(get: Callable[..., Any], backend: Any) -> None:
    backend.values["live"] = None
    answer = get("/api/live")
    assert (answer.status, answer.json()) == (200, None)


@pytest.mark.parametrize(
    ("query", "args"),
    [
        ("run=r-1&instance=i1&arm=files&probe=p1&repeat=0", ("r-1", "i1", "files", "p1", 0)),
        (
            "run=r2&instance=conv-26&arm=my%20memory&probe=q%7C7&repeat=2",
            ("r2", "conv-26", "my memory", "q|7", 2),
        ),
    ],
)
def test_a_trace(get: Callable[..., Any], backend: Any, query: str, args: tuple[Any, ...]) -> None:
    answer = get("/api/trace", query)
    assert (answer.status, answer.json()) == (200, backend.values["trace"])
    assert backend.work() == [("trace", *args)]
    assert type(backend.work()[0][5]) is int


def test_an_unknown_trace_is_404(get: Callable[..., Any], backend: Any) -> None:
    backend.values["trace"] = None
    answer = get("/api/trace", "run=r&instance=i&arm=a&probe=p&repeat=1")
    assert answer.status == 404


@pytest.mark.parametrize("missing", ["run", "instance", "arm", "probe", "repeat"])
def test_a_trace_needs_every_parameter(get: Callable[..., Any], backend: Any, missing: str) -> None:
    values = {"run": "r", "instance": "i", "arm": "a", "probe": "p", "repeat": "1"}
    del values[missing]
    answer = get("/api/trace", "&".join(f"{k}={v}" for k, v in values.items()))
    assert answer.status == 400
    assert backend.work() == []


@pytest.mark.parametrize("repeat", ["one", "1.5", ""])
def test_a_trace_repeat_is_a_number(get: Callable[..., Any], backend: Any, repeat: str) -> None:
    answer = get("/api/trace", f"run=r&instance=i&arm=a&probe=p&repeat={repeat}")
    assert answer.status == 400
    assert backend.work() == []


@pytest.mark.parametrize(
    ("run", "query", "compare"), [("r-1", "", None), ("r-2", "compare=r-1", "r-1")]
)
def test_the_report_as_json(
    get: Callable[..., Any], backend: Any, run: str, query: str, compare: str | None
) -> None:
    answer = get(f"/api/report/{run}", query)
    assert (answer.status, answer.json()) == (200, backend.values["report"])
    assert backend.work() == [("report", run, compare)]


@pytest.mark.parametrize("size", ["small", "medium", "large", "full"])
@pytest.mark.parametrize("body", [b"{}", b""])
def test_a_download_is_started(
    post: Callable[..., Any], backend: Any, size: str, body: bytes
) -> None:
    answer = post("/api/data/locomo", body, query=f"size={size}")
    assert (answer.status, answer.json()) == (200, {})
    assert backend.work() == [("fetch", "locomo", size)]


@pytest.mark.parametrize("query", ["", "size=", "size=huge", "size=Small", "size=mixed"])
def test_a_download_needs_a_known_size(post: Callable[..., Any], backend: Any, query: str) -> None:
    answer = post("/api/data/pmbench", query=query)
    assert answer.status == 400
    assert backend.work() == []


def test_the_stored_report(get: Callable[..., Any], backend: Any) -> None:
    answer = get("/files/r-3/report.html")
    assert answer.status == 200
    assert answer.headers["content-type"].startswith("text/html")
    assert answer.body == backend.values["report_file"].read_bytes()
    assert backend.work() == [("report_file", "r-3")]


@pytest.mark.parametrize("run", ["r-3", "2026-12-27_x"])
def test_the_tables_are_an_attachment(get: Callable[..., Any], backend: Any, run: str) -> None:
    answer = get(f"/files/{run}/tables.zip")
    assert answer.status == 200
    assert answer.body == backend.values["tables"]
    message = Message()
    message["content-disposition"] = answer.headers["content-disposition"]
    assert message.get_content_disposition() == "attachment"
    assert message.get_filename() == f"{run}-tables.zip"
    assert backend.work() == [("tables", run)]


def test_an_unknown_address_is_404(get: Callable[..., Any]) -> None:
    assert get("/nothing-here").status == 404
    assert get("/api/nothing-here").status == 404


API_REQUESTS = [
    ("new-plan", "plan", "POST", "/api/plan", ""),
    ("start", "start", "POST", "/api/runs", ""),
    ("stop", "stop", "POST", "/api/runs/r-1/stop", ""),
    ("resume", "resume", "POST", "/api/runs/r-1/resume", ""),
    ("live", "live", "GET", "/api/live", ""),
    ("runs", "runs", "GET", "/api/runs", ""),
    ("data", "data", "GET", "/api/data", ""),
    ("trace", "trace", "GET", "/api/trace", "run=r&instance=i&arm=a&probe=p&repeat=1"),
    ("report", "report", "GET", "/api/report/r-1", ""),
    ("fetch", "fetch", "POST", "/api/data/locomo", "size=small"),
]


def mapped_errors() -> list[tuple[BaseException, int, str]]:
    from memh.ui.backend import Refused

    return [
        (ValueError("repeats must be 1 to 3"), 400, "repeats must be 1 to 3"),
        (KeyError("no run r-404"), 404, "no run r-404"),
        (Refused("a run is already going on"), 409, "a run is already going on"),
    ]


@pytest.mark.parametrize(
    ("method_name", "method", "path", "query"),
    [r[1:] for r in API_REQUESTS],
    ids=[r[0] for r in API_REQUESTS],
)
def test_errors_of_the_backend_in_the_api(
    get: Callable[..., Any],
    post: Callable[..., Any],
    backend: Any,
    method_name: str,
    method: str,
    path: str,
    query: str,
) -> None:
    for error, status, text in mapped_errors():
        backend.errors[method_name] = error
        answer = get(path, query) if method == "GET" else post(path, query=query)
        assert (answer.status, answer.json()) == (status, {"error": text})
        assert answer.raised is None


@pytest.mark.parametrize(
    ("method_name", "method", "path", "query"),
    [r[1:] for r in API_REQUESTS],
    ids=[r[0] for r in API_REQUESTS],
)
def test_any_other_error_is_500_and_goes_to_the_terminal(
    get: Callable[..., Any],
    post: Callable[..., Any],
    backend: Any,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    method_name: str,
    method: str,
    path: str,
    query: str,
) -> None:
    caplog.set_level(logging.DEBUG)
    backend.errors[method_name] = RuntimeError("secret-detail-5150")
    answer = get(path, query) if method == "GET" else post(path, query=query)
    assert (answer.status, answer.json()) == (500, {"error": SERVER_ERROR})
    assert answer.headers["x-content-type-options"] == "nosniff"
    assert answer.headers["referrer-policy"] == "no-referrer"
    assert answer.headers["cache-control"] == "no-store"
    # Either the app printed or logged it, or it lets it through to uvicorn, which logs it.
    seen = capsys.readouterr()
    printed = seen.out + seen.err + caplog.text
    assert isinstance(answer.raised, RuntimeError) or (
        "Traceback" in printed and "secret-detail-5150" in printed
    )


PAGES = [("new", "/new"), ("live", "/live"), ("runs", "/runs"), ("report", "/report/r-1")]


@pytest.mark.parametrize(("method_name", "path"), PAGES)
def test_errors_of_the_backend_on_a_page(
    get: Callable[..., Any],
    backend: Any,
    html: Callable[[str], Any],
    method_name: str,
    path: str,
) -> None:
    from memh.ui.backend import Refused

    cases: list[tuple[BaseException, int, str]] = [
        (ValueError("bad <b>value</b>"), 400, "bad <b>value</b>"),
        (KeyError("no run <i>x</i>"), 404, "no run <i>x</i>"),
        (Refused("not now & not here"), 409, "not now & not here"),
        (RuntimeError("secret-detail-5150"), 500, SERVER_ERROR),
    ]
    for error, status, text in cases:
        backend.errors[method_name] = error
        answer = get(path)
        assert answer.status == status
        assert answer.headers["content-type"].startswith("text/html")
        root = html(answer.text)
        empties = [n for n in root.all() if "empty" in n.classes()]
        assert any(text in n.text() for n in empties)
        links = [a.attrs.get("href") for a in root.all("a")]
        assert "/new" in links and "/runs" in links
        assert "<b>value" not in answer.text and "<i>x" not in answer.text
        assert "secret-detail-5150" not in answer.text
        assert "default-src 'self'" in answer.headers["content-security-policy"]
        assert answer.headers["cache-control"] == "no-store"
        assert answer.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(
    ("method_name", "path"),
    [("report_file", "/files/r-1/report.html"), ("tables", "/files/r-1/tables.zip")],
)
def test_errors_of_the_backend_for_files(
    get: Callable[..., Any], backend: Any, method_name: str, path: str
) -> None:
    from memh.ui.backend import Refused

    for error, status in [(KeyError("no run r-1"), 404), (Refused("still running"), 409)]:
        backend.errors[method_name] = error
        answer = get(path)
        assert answer.status == status
        assert error.args[0] in answer.text
