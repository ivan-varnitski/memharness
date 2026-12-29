"""Host, Origin, content type, bodies, run names and headers."""

from collections.abc import Callable
from typing import Any

import pytest

PAGE_POLICY = (
    "default-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; img-src 'self' data:; "
    "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
JSON = ("content-type", "application/json")
ANY_PATH = [
    ("GET", "/"),
    ("GET", "/new"),
    ("GET", "/api/live"),
    ("GET", "/api/stream"),
    ("GET", "/static/app.css"),
    ("GET", "/files/r-1/tables.zip"),
    ("GET", "/nothing-here"),
    ("POST", "/api/runs"),
    ("POST", "/api/runs/r-1/stop"),
]


def assert_common(answer: Any) -> None:
    assert answer.headers["x-content-type-options"] == "nosniff"
    assert answer.headers["referrer-policy"] == "no-referrer"
    assert not [name for name in answer.headers if name.startswith("access-control-")]


@pytest.mark.parametrize(("method", "path"), ANY_PATH)
@pytest.mark.parametrize(
    "host",
    [
        None,
        "evil.example",
        "evil.example:7700",
        "localhost.evil.example:7700",
        "127.0.0.1",
        "127.0.0.1:7701",
        "0.0.0.0:7700",
    ],
)
def test_a_foreign_host_is_refused(
    app: Any,
    backend: Any,
    request_to: Callable[..., Any],
    method: str,
    path: str,
    host: str | None,
) -> None:
    answer = request_to(app, method, path, host=host, headers=[JSON], body=b"{}")
    assert answer.status == 403
    assert backend.calls == []
    assert_common(answer)


@pytest.mark.parametrize("port", [7700, 8123])
def test_the_host_is_compared_with_the_port_of_the_app(
    backend: Any, request_to: Callable[..., Any], port: int
) -> None:
    from memh.ui.server import create_app

    app = create_app(backend, port=port)
    for name in ("127.0.0.1", "localhost"):
        assert request_to(app, "GET", "/api/runs", host=f"{name}:{port}").status == 200
    other = 8123 if port == 7700 else 7700
    assert request_to(app, "GET", "/api/runs", host=f"127.0.0.1:{other}").status == 403


@pytest.mark.parametrize(("method", "path"), ANY_PATH)
def test_a_foreign_origin_is_refused(
    app: Any, backend: Any, request_to: Callable[..., Any], method: str, path: str
) -> None:
    headers = [JSON, ("origin", "http://evil.example")]
    answer = request_to(app, method, path, headers=headers, body=b"{}")
    assert answer.status == 403
    assert backend.calls == []
    assert_common(answer)


@pytest.mark.parametrize(
    "origin",
    [
        "null",
        "https://127.0.0.1:7700",
        "http://127.0.0.1",
        "http://127.0.0.1:7701",
        "http://localhost:7700.evil.example",
        "http://evil.example:7700",
    ],
)
def test_near_misses_of_the_origin_are_refused(
    app: Any, backend: Any, request_to: Callable[..., Any], origin: str
) -> None:
    answer = request_to(app, "POST", "/api/runs", headers=[JSON, ("origin", origin)], body=b"{}")
    assert answer.status == 403
    assert backend.calls == []


@pytest.mark.parametrize("origin", ["http://127.0.0.1:7700", "http://localhost:7700"])
def test_the_own_origin_is_accepted_without_cors_headers(
    app: Any, request_to: Callable[..., Any], origin: str
) -> None:
    for host in ("127.0.0.1:7700", "localhost:7700"):
        answer = request_to(
            app, "POST", "/api/runs", host=host, headers=[JSON, ("origin", origin)], body=b"{}"
        )
        assert answer.status == 200
        assert_common(answer)


POSTS = [
    ("/api/plan", ""),
    ("/api/runs", ""),
    ("/api/runs/r-1/stop", ""),
    ("/api/runs/r-1/resume", ""),
    ("/api/data/locomo", "size=small"),
]


@pytest.mark.parametrize(("path", "query"), POSTS)
@pytest.mark.parametrize(
    "content_type",
    [
        None,
        "text/plain",
        "application/x-www-form-urlencoded",
        "multipart/form-data; boundary=x",
        "application/jsonp",
        "text/plain; x=application/json",
    ],
)
def test_a_post_needs_the_json_content_type(
    post: Callable[..., Any], backend: Any, path: str, query: str, content_type: str | None
) -> None:
    answer = post(path, query=query, content_type=content_type)
    assert answer.status == 415
    assert backend.work() == []
    assert_common(answer)


@pytest.mark.parametrize(("path", "query"), POSTS)
def test_the_content_type_may_have_parameters(
    post: Callable[..., Any], path: str, query: str
) -> None:
    answer = post(path, query=query, content_type="application/json; charset=utf-8")
    assert answer.status == 200


NOT_AN_OBJECT = [b"[1]", b"1", b'"text"', b"null", b"true", b"{", b"name=a", b"\xff\xfe"]


@pytest.mark.parametrize(("path", "query"), POSTS)
@pytest.mark.parametrize("body", NOT_AN_OBJECT)
def test_a_body_that_is_not_an_object_is_400(
    post: Callable[..., Any], backend: Any, path: str, query: str, body: bytes
) -> None:
    answer = post(path, body, query=query)
    assert answer.status == 400
    assert backend.work() == []
    assert_common(answer)


@pytest.mark.parametrize("path", ["/api/plan", "/api/runs"])
def test_plan_and_start_need_a_body(post: Callable[..., Any], backend: Any, path: str) -> None:
    assert post(path, b"").status == 400
    assert backend.work() == []


@pytest.mark.parametrize("run", ["..", ".", "a\\b", "..\\x", "\\"])
@pytest.mark.parametrize(
    ("method", "pattern"),
    [
        ("GET", "/report/{}"),
        ("GET", "/api/report/{}"),
        ("GET", "/files/{}/report.html"),
        ("GET", "/files/{}/tables.zip"),
        ("POST", "/api/runs/{}/stop"),
        ("POST", "/api/runs/{}/resume"),
    ],
)
def test_a_run_is_a_plain_folder_name(
    app: Any,
    backend: Any,
    request_to: Callable[..., Any],
    method: str,
    pattern: str,
    run: str,
) -> None:
    # A good name is served by the same route, so the 404 is about the name.
    good = request_to(app, method, pattern.format("r-1"), headers=[JSON], body=b"{}")
    assert good.status == 200
    backend.calls.clear()
    answer = request_to(app, method, pattern.format(run), headers=[JSON], body=b"{}")
    assert answer.status == 404
    assert backend.work() == []
    assert_common(answer)


@pytest.mark.parametrize("path", ["/new", "/live", "/runs", "/style", "/report/r-1"])
def test_the_headers_of_a_page(get: Callable[..., Any], path: str) -> None:
    answer = get(path)
    assert answer.status == 200
    assert answer.headers["content-security-policy"] == PAGE_POLICY
    assert answer.headers["cache-control"] == "no-store"
    assert_common(answer)


def test_the_headers_of_the_empty_report_page(get: Callable[..., Any], backend: Any) -> None:
    backend.values["newest"] = None
    answer = get("/report")
    assert answer.headers["content-security-policy"] == PAGE_POLICY
    assert answer.headers["cache-control"] == "no-store"


def test_the_stored_report_is_sandboxed(get: Callable[..., Any]) -> None:
    answer = get("/files/r-1/report.html")
    assert answer.status == 200
    assert answer.headers["content-security-policy"] == "sandbox allow-scripts"
    assert_common(answer)


@pytest.mark.parametrize(
    ("path", "query"),
    [
        ("/api/live", ""),
        ("/api/runs", ""),
        ("/api/data", ""),
        ("/api/report/r-1", ""),
        ("/api/trace", "run=r&instance=i&arm=a&probe=p&repeat=1"),
        ("/api/trace", "run=r"),
    ],
)
def test_the_headers_of_the_api(get: Callable[..., Any], path: str, query: str) -> None:
    answer = get(path, query)
    assert answer.headers["cache-control"] == "no-store"
    assert_common(answer)


@pytest.mark.parametrize(("path", "query"), POSTS)
def test_the_headers_of_a_post(post: Callable[..., Any], path: str, query: str) -> None:
    answer = post(path, query=query)
    assert answer.headers["cache-control"] == "no-store"
    assert_common(answer)


@pytest.mark.parametrize(
    "path", ["/", "/report", "/static/app.css", "/files/r-1/tables.zip", "/nothing-here"]
)
def test_the_common_headers_are_on_every_answer(get: Callable[..., Any], path: str) -> None:
    assert_common(get(path))


def test_the_stream_is_server_sent_events(
    app: Any, backend: Any, request_to: Callable[..., Any]
) -> None:
    answer = request_to(app, "GET", "/api/stream", endless=True)
    assert answer.status == 200
    assert answer.headers["content-type"].startswith("text/event-stream")
    assert answer.headers["cache-control"] == "no-store"
    assert answer.body.startswith((b"event: live\ndata: ", b"event: trace\ndata: "))
    assert_common(answer)
