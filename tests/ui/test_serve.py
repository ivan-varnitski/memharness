"""`serve`, with a fake browser and a uvicorn that does not run."""

import socket
import webbrowser
from collections.abc import Callable
from typing import Any

import pytest
import uvicorn


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    urls: list[str] = []

    def fake_open(url: str, *args: Any, **options: Any) -> bool:
        urls.append(url)
        return True

    monkeypatch.setattr(webbrowser, "open", fake_open)
    return urls


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch, request_to: Callable[..., Any]) -> list[dict[str, Any]]:
    """What each run of uvicorn would have served, looked at while it "runs"."""
    seen: list[dict[str, Any]] = []

    def fake_run(server: uvicorn.Server, sockets: list[socket.socket] | None = None) -> None:
        config = server.config
        if sockets:
            address = sockets[0].getsockname()
        else:
            address = (config.host, config.port)
        port = address[1]
        statuses = [
            request_to(config.app, "GET", "/api/runs", host=host).status
            for host in (f"127.0.0.1:{port}", f"localhost:{port}", "127.0.0.1:0")
        ]
        seen.append(
            {
                "address": tuple(address[:2]),
                "log_level": config.log_level,
                "graceful": config.timeout_graceful_shutdown,
                "statuses": statuses,
            }
        )
        server.started = True

    async def no_serve(*args: Any, **options: Any) -> None:
        raise AssertionError("a real server must not start in a test")

    monkeypatch.setattr(uvicorn.Server, "run", fake_run)
    monkeypatch.setattr(uvicorn.Server, "serve", no_serve)
    return seen


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("open_browser", [True, False])
def test_serve_says_the_address_and_opens_it_if_asked(
    backend: Any, opened: list[str], runs: list[dict[str, Any]], open_browser: bool
) -> None:
    from memh.ui.server import serve

    port = free_port()
    said: list[str] = []
    serve(backend, port=port, open_browser=open_browser, say=said.append)
    assert said == [f"Memory Harness: http://127.0.0.1:{port}"]
    assert opened == ([f"http://127.0.0.1:{port}"] if open_browser else [])
    assert runs == [
        {
            "address": ("127.0.0.1", port),
            "log_level": "warning",
            "graceful": 1,
            "statuses": [200, 200, 403],
        }
    ]


def test_port_0_takes_a_free_one_and_the_app_gets_it(
    backend: Any,
    opened: list[str],
    runs: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    from memh.ui.server import serve

    serve(backend, port=0, open_browser=True)
    (run,) = runs
    address, port = run["address"]
    assert address == "127.0.0.1"
    assert port > 0
    assert run["statuses"] == [200, 200, 403]
    assert opened == [f"http://127.0.0.1:{port}"]
    assert f"Memory Harness: http://127.0.0.1:{port}\n" in capsys.readouterr().out


def test_a_taken_port(backend: Any, opened: list[str], runs: list[dict[str, Any]]) -> None:
    from memh.ui.server import serve

    said: list[str] = []
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        with pytest.raises(OSError) as raised:
            serve(backend, port=port, open_browser=True, say=said.append)
    assert str(raised.value) == f"port {port} is taken; choose another with --port"
    assert said == []
    assert opened == []
    assert runs == []
