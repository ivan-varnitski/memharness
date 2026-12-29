"""The web server of the interface: routes, safety and server-sent events.

It decides nothing about runs; everything it shows comes from a `Backend`. It listens on 127.0.0.1
only, and refuses requests that another site makes the browser send.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import socket
import sys
import time
import webbrowser
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

import uvicorn
from jinja2 import Environment, PackageLoader, StrictUndefined
from markupsafe import Markup
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from memh.ui.backend import Backend, Refused

_LOG = logging.getLogger(__name__)

SERVER_ERROR = "Something went wrong in the server. The terminal says more."

LOOK_EVERY = 0.2  # seconds between two looks at the state of the run
COMMENT_AFTER = 15.0  # seconds of silence after which the stream says that it is alive

SIZES = ("small", "medium", "large", "full")

# In the order of the menu bar.
SCREENS = {
    "new": "New run",
    "live": "Live",
    "report": "Report",
    "runs": "Runs",
    "style": "Style guide",
}
# The first part of a page's path -> the screen that shows its errors.
_SCREEN_OF = {name: name for name in SCREENS} | {"": "new", "files": "report"}
_HEADINGS = {404: "Not found", 409: "Not possible now", 500: "Error in the server"}

_PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
        "img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "Cache-Control": "no-store",
}

_STATIC = Path(__file__).parent / "static"
_TEMPLATES = Environment(
    loader=PackageLoader("memh.ui"),
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


# ---------- answers ----------


def _dumps(content: Any) -> str:
    # In ASCII, because a text of a model may hold a lone surrogate, which UTF-8 cannot.
    return json.dumps(content, allow_nan=False)


def _json(content: Any, status: int = 200, headers: Mapping[str, str] | None = None) -> Response:
    return Response(_dumps(content), status, headers, media_type="application/json")


def _embedded(state: Any) -> Markup:
    """*state* as JSON that no text in it can end the `<script>` element of."""
    text = _dumps(state)
    for character in "<>&":
        text = text.replace(character, f"\\u{ord(character):04x}")
    return Markup(text)


def _backend(request: Request) -> Backend:
    backend: Backend = request.app.state.backend
    return backend


async def _page(
    request: Request, screen: str, state: Any = None, *, problem: str = "", status: int = 200
) -> Response:
    """The shell with the state of *screen*, or with a *problem* in place of the screen."""
    try:
        models = await run_in_threadpool(_backend(request).models)
    except Exception:
        # The menu bar is only an addition: a screen, or its error, is shown without the models.
        _LOG.exception("The models for the menu bar are not known")
        models = None
    html = _TEMPLATES.get_template("app.html.j2").render(
        screens=SCREENS,
        screen=screen,
        models=models,
        state=_embedded(state),
        has_script=(_STATIC / f"{screen}.js").is_file(),
        heading=_HEADINGS.get(status, "This does not work"),
        problem=problem,
    )
    return HTMLResponse(html, status, _PAGE_HEADERS)


def _bare_problem(path: str, status: int, text: str) -> Response:
    if path.startswith("/api/"):
        return _json({"error": text}, status)
    return PlainTextResponse(text, status)


async def _problem(request: Request, status: int, text: str) -> Response:
    """An error in the form that fits the address: JSON, a page or plain text."""
    path: str = request.scope["path"]
    screen = _SCREEN_OF.get(path.split("/")[1])
    if screen is None:
        return _bare_problem(path, status, text)
    return await _page(request, screen, problem=text, status=status)


async def _http_problem(request: Request, error: Exception) -> Response:
    assert isinstance(error, HTTPException)
    answer = await _problem(request, error.status_code, error.detail)
    answer.headers.update(error.headers or {})
    return answer


# ---------- safety ----------


class _Guard:
    """Refuses foreign requests, adds the headers of every answer, and answers unknown errors."""

    def __init__(self, app: ASGIApp, port: int) -> None:
        self._app = app
        self._hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self._origins = {f"http://{host}" for host in self._hosts}

    def _refusal(self, request: Request) -> tuple[int, str] | None:
        headers = request.headers
        if headers.get("host") not in self._hosts:
            return 403, "This server answers only at its own address."
        if "origin" in headers and headers["origin"] not in self._origins:
            return 403, "This server answers only its own pages."
        if request.method == "POST":
            kind = headers.get("content-type", "").partition(";")[0].strip().lower()
            if kind != "application/json":
                return 415, "The content type must be application/json."
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        path: str = scope["path"]
        started = False

        async def send_with_headers(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                if path.startswith("/api/"):
                    headers["Cache-Control"] = "no-store"
                elif path.startswith("/static/"):
                    # The browser asks each time, so an upgrade never meets old styles or scripts.
                    headers["Cache-Control"] = "no-cache"
            await send(message)

        request = Request(scope, receive)
        if refusal := self._refusal(request):
            await _bare_problem(path, *refusal)(scope, receive, send_with_headers)
            return
        try:
            await self._app(scope, receive, send_with_headers)
        except Exception:
            if started:
                raise
            _LOG.exception("%s %s failed", request.method, path)
            answer = await _problem(request, 500, SERVER_ERROR)
            await answer(scope, receive, send_with_headers)


def _run_name(name: str) -> str:
    """Return *name* if it is a plain folder name; anything else names no run."""
    if name in ("", ".", "..") or "\\" in name or name != Path(name).name:
        raise HTTPException(404, "There is no run with this name.")
    return name


async def _body(request: Request, *, optional: bool = False) -> dict[str, Any]:
    raw = await request.body()
    if optional and not raw:
        return {}
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise HTTPException(400, "The body must be a JSON object.")
    return body


# ---------- routes ----------


async def _ask[**P, T](work: Callable[P, T], *args: P.args, **options: P.kwargs) -> T:
    """Call the backend in a thread. What it refuses becomes an answer with its text."""
    try:
        return await run_in_threadpool(work, *args, **options)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except KeyError as error:
        # str() of a KeyError would put its argument in quotes.
        raise HTTPException(404, str(error.args[0]) if error.args else "Not found") from error
    except Refused as error:
        raise HTTPException(409, str(error)) from error


async def _start_page(request: Request) -> Response:
    active = await _ask(_backend(request).active)
    return RedirectResponse("/live" if active else "/new")


async def _new_page(request: Request) -> Response:
    return await _page(request, "new", await _ask(_backend(request).new))


async def _live_page(request: Request) -> Response:
    return await _page(request, "live", await _ask(_backend(request).live))


async def _runs_page(request: Request) -> Response:
    return await _page(request, "runs", await _ask(_backend(request).runs))


async def _style_page(request: Request) -> Response:
    return await _page(request, "style")


async def _newest_report(request: Request) -> Response:
    newest = await _ask(_backend(request).newest)
    if newest is None:
        return await _page(request, "report")
    return RedirectResponse(f"/report/{quote(newest, safe='')}")


async def _report(request: Request) -> dict[str, Any]:
    run = _run_name(request.path_params["run"])
    compare = request.query_params.get("compare")
    # It names a folder too, so the same rule holds for it.
    other = _run_name(compare) if compare else None
    return await _ask(_backend(request).report, run, other)


async def _report_page(request: Request) -> Response:
    return await _page(request, "report", await _report(request))


async def _report_json(request: Request) -> Response:
    return _json(await _report(request))


async def _plan(request: Request) -> Response:
    return _json(await _ask(_backend(request).plan, await _body(request)))


async def _start(request: Request) -> Response:
    return _json({"run": await _ask(_backend(request).start, await _body(request))})


async def _stop(request: Request) -> Response:
    run = _run_name(request.path_params["run"])
    await _body(request, optional=True)
    await _ask(_backend(request).stop, run)
    return _json({})


async def _resume(request: Request) -> Response:
    run = _run_name(request.path_params["run"])
    await _body(request, optional=True)
    await _ask(_backend(request).resume, run)
    return _json({})


async def _live_json(request: Request) -> Response:
    return _json(await _ask(_backend(request).live))


async def _runs_json(request: Request) -> Response:
    return _json(await _ask(_backend(request).runs))


async def _data_json(request: Request) -> Response:
    return _json(await _ask(_backend(request).data))


async def _trace_json(request: Request) -> Response:
    query = request.query_params
    if missing := [n for n in ("run", "instance", "arm", "probe", "repeat") if n not in query]:
        raise HTTPException(400, f"Missing in the address: {', '.join(missing)}.")
    try:
        repeat = int(query["repeat"])
    except ValueError as error:
        raise HTTPException(400, "repeat must be a number.") from error
    run = _run_name(query["run"])
    trace = await _ask(
        _backend(request).trace, run, query["instance"], query["arm"], query["probe"], repeat
    )
    if trace is None:
        raise HTTPException(404, "There is no trace of this question.")
    return _json(trace)


async def _fetch(request: Request) -> Response:
    size = request.query_params.get("size")
    if size not in SIZES:
        raise HTTPException(400, f"size must be one of {', '.join(SIZES)}.")
    await _body(request, optional=True)
    await _ask(_backend(request).fetch, request.path_params["benchmark"], size)
    return _json({})


class _Ending(Exception):
    """The server ends, so an open stream must end too."""


async def _events(request: Request) -> AsyncIterator[str]:
    """`live_events` until the server ends. Being cut off would print a traceback at each Ctrl-C."""

    async def pause(seconds: float) -> None:
        await asyncio.sleep(seconds)
        if request.app.state.is_ending():
            raise _Ending

    try:
        async for event in live_events(_backend(request), pause=pause):
            yield event
    except _Ending:
        return


async def _stream(request: Request) -> Response:
    return StreamingResponse(_events(request), media_type="text/event-stream")


async def _report_file(request: Request) -> Response:
    backend, run = _backend(request), _run_name(request.path_params["run"])
    content = await _ask(lambda: backend.report_file(run).read_bytes())
    # It holds scripts of its own, which get no access to this server.
    return HTMLResponse(content, headers={"Content-Security-Policy": "sandbox allow-scripts"})


async def _tables_file(request: Request) -> Response:
    run = _run_name(request.path_params["run"])
    content = await _ask(_backend(request).tables, run)
    name = f"{run}-tables.zip"
    quoted = quote(name)
    named = f'filename="{name}"' if quoted == name else f"filename*=utf-8''{quoted}"
    headers = {"Content-Disposition": f"attachment; {named}"}
    return Response(content, headers=headers, media_type="application/zip")


async def _icon(request: Request) -> Response:
    # Browsers ask for this one where a page names no icon, such as for the stored report.
    return FileResponse(_STATIC / "icon.svg", media_type="image/svg+xml")


def create_app(backend: Backend, *, port: int) -> Starlette:
    """The app that shows *backend* at 127.0.0.1:*port*."""
    app = Starlette(
        routes=[
            Route("/", _start_page),
            Route("/new", _new_page),
            Route("/live", _live_page),
            Route("/runs", _runs_page),
            Route("/style", _style_page),
            Route("/report", _newest_report),
            Route("/report/{run}", _report_page),
            Route("/api/plan", _plan, methods=["POST"]),
            Route("/api/runs", _start, methods=["POST"]),
            Route("/api/runs", _runs_json),
            Route("/api/runs/{run}/stop", _stop, methods=["POST"]),
            Route("/api/runs/{run}/resume", _resume, methods=["POST"]),
            Route("/api/live", _live_json),
            Route("/api/stream", _stream),
            Route("/api/trace", _trace_json),
            Route("/api/report/{run}", _report_json),
            Route("/api/data", _data_json),
            Route("/api/data/{benchmark}", _fetch, methods=["POST"]),
            Route("/files/{run}/report.html", _report_file),
            Route("/files/{run}/tables.zip", _tables_file),
            Route("/favicon.ico", _icon),
            Mount("/static", StaticFiles(directory=_STATIC)),
        ],
        middleware=[Middleware(_Guard, port=port)],
        exception_handlers={HTTPException: _http_problem},
    )
    app.state.backend = backend
    app.state.is_ending = lambda: False  # `serve` knows better
    return app


# ---------- the run as it goes on ----------


async def live_events(
    backend: Backend,
    *,
    pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> AsyncIterator[str]:
    """Server-sent events, without end: `live` and `trace`, each when it differs from the last."""
    looks: dict[str, Callable[[], Any]] = {"live": backend.live, "trace": backend.now}
    sent: dict[str, str] = {}
    failing: set[str] = set()
    last_sent = clock()
    while True:
        for event, look in looks.items():
            try:
                data = _dumps(await run_in_threadpool(look))
            except Exception:
                # Left out this time, because the next look may work again. Logged once and not
                # five times a second.
                if event not in failing:
                    _LOG.exception("The event `%s` is left out", event)
                    failing.add(event)
                continue
            failing.discard(event)
            if sent.get(event) != data:
                sent[event] = data
                last_sent = clock()
                yield f"event: {event}\ndata: {data}\n\n"
        if clock() - last_sent >= COMMENT_AFTER:
            last_sent = clock()
            yield ": \n\n"
        await pause(LOOK_EVERY)


# ---------- the process ----------


def _listen(port: int) -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform != "win32":
            # Free again right after the end. On Windows it would let two servers share the port.
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen()
    except OSError as error:
        listener.close()
        if error.errno == errno.EADDRINUSE:
            raise OSError(f"port {port} is taken; choose another with --port") from error
        raise
    return listener


def serve(
    backend: Backend, *, port: int, open_browser: bool, say: Callable[[str], None] = print
) -> None:
    """Serve *backend* on 127.0.0.1 until Ctrl-C. Port 0 takes a free one."""
    with _listen(port) as listener:
        port = listener.getsockname()[1]
        app = create_app(backend, port=port)
        server = uvicorn.Server(
            uvicorn.Config(app, port=port, log_level="warning", timeout_graceful_shutdown=1)
        )
        app.state.is_ending = lambda: server.should_exit
        address = f"http://127.0.0.1:{port}"
        say(f"Memory Harness: {address}")
        if open_browser:
            webbrowser.open(address)
        try:
            server.run(sockets=[listener])
        except KeyboardInterrupt:
            pass  # Ctrl-C, the way to end it; uvicorn has shut down by now
