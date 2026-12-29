"""The MCP client, against a scripted server over stdio and the stub's server over HTTP."""

import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from mcp.client.session import ClientSession

from memh.memory.base import RunContext
from memh.memory.mcp_client import McpConnection, McpError, parse_target
from memh.memory.stub import StubEngine
from memh.memory.stub.mcp import StubMcpServer
from memh.schema import ToolResult, ToolSpec

FAKE = Path(__file__).with_name("fake_mcp_server.py")
CTX = RunContext(run_id="r", arm="a")
QUICK_S = 1.5  # a time-out short enough for a test and long enough to start a process
NAMES = ["reply", "odd", "bare", "whoami", "hang", "die"]


def bounded(action: Callable[[], Any], timeout_s: float = 10.0) -> Any:
    """Run ``action`` in a thread and fail, rather than hang, if it does not return."""
    outcome: list[tuple[bool, Any]] = []

    def run() -> None:
        try:
            outcome.append((True, action()))
        except BaseException as error:  # handed to the test thread
            outcome.append((False, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    assert not thread.is_alive(), "the call did not return in time"
    succeeded, value = outcome[0]
    if not succeeded:
        raise value
    return value


def fake(record: Path, *modes: str) -> str:
    """The ``mcp`` string of a scripted server that records into ``record``."""
    return "stdio:" + shlex.join([sys.executable, "-S", str(FAKE), str(record), *modes])


def pids(record: Path) -> list[int]:
    return [int(line) for line in (record / "pids").read_text().split()]


def received(record: Path, method: str) -> list[dict[str, Any]]:
    log = record / "log.jsonl"
    if not log.exists():
        return []
    lines = log.read_text(encoding="utf-8").splitlines()
    messages = [json.loads(line) for line in lines if line.endswith("}")]
    return [m.get("params") or {} for m in messages if m.get("method") == method]


def wait_until(true: Callable[[], bool], what: str, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not true():
        assert time.monotonic() < deadline, what
        time.sleep(0.01)


def running(pid: int) -> bool:
    if sys.platform == "win32":  # there, signal 0 is Ctrl-C
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True)
        return str(pid).encode() in listed.stdout.split()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def assert_gone(record: Path) -> None:
    for pid in pids(record):
        wait_until(lambda pid=pid: not running(pid), f"server process {pid} is left")


Connect = Callable[..., McpConnection]


@pytest.fixture
def connect() -> Iterator[Connect]:
    """Make connections that are closed after the test."""
    made: list[McpConnection] = []

    def make(mcp: str, session_id: str = "s-1", **options: Any) -> McpConnection:
        connection = bounded(lambda: McpConnection(mcp, session_id, **options))
        made.append(connection)
        return connection

    yield make
    for connection in made:
        bounded(connection.close)


def call(connection: McpConnection, tool: str, args: dict[str, Any]) -> ToolResult:
    return bounded(lambda: connection.call(tool, args))


def whoami(connection: McpConnection) -> dict[str, Any]:
    result = call(connection, "whoami", {})
    assert not result.is_error, result.content
    return json.loads(result.content)


def error_of(action: Callable[[], object], timeout_s: float = 10.0) -> str:
    """The text of the McpError that ``action`` raises; no exception group may show."""
    with pytest.raises(McpError) as caught:
        bounded(action, timeout_s)
    message = str(caught.value)
    assert not isinstance(caught.value, BaseExceptionGroup)
    for leak in ("ExceptionGroup", "TaskGroup", "sub-exception"):
        assert leak not in message
    return message


# parse_target


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:7/mcp", "https://memory.invalid/mcp", "http://localhost:80/a%20b"],
)
def test_a_url_is_its_own_target(url: str) -> None:
    assert parse_target(url) == url


@pytest.mark.parametrize(
    ("mcp", "argv"),
    [
        ("stdio:brain-mem serve", ["brain-mem", "serve"]),
        ("stdio:x", ["x"]),
        ("stdio:/opt/m -c \"two words\" --k='a b'", ["/opt/m", "-c", "two words", "--k=a b"]),
        ("stdio:env KEY=1 cmd $HOME *;|", ["env", "KEY=1", "cmd", "$HOME", "*;|"]),
    ],
)
def test_a_stdio_target_is_split_like_a_command_line(mcp: str, argv: list[str]) -> None:
    assert parse_target(mcp) == argv


@pytest.mark.parametrize(
    "mcp",
    [
        "",
        "x",
        "brain-mem serve",
        "ftp://host/mcp",
        "sse://host",
        "stdio",
        "stdio:",
        "stdio:   ",
        "stdio:cmd 'unclosed",
    ],
)
def test_any_other_target_is_a_value_error(mcp: str) -> None:
    with pytest.raises(ValueError):
        parse_target(mcp)


# tools


def test_mcp_error_is_a_runtime_error() -> None:
    assert issubclass(McpError, RuntimeError)


@pytest.mark.parametrize("mode", [[], ["paged"]], ids=["one-page", "three-pages"])
def test_all_tools_are_listed_with_their_schemas_unchanged(
    mode: list[str], connect: Connect, tmp_path: Path
) -> None:
    connection = connect(fake(tmp_path, *mode))

    tools = connection.tools

    assert all(isinstance(spec, ToolSpec) for spec in tools)
    assert [spec.name for spec in tools] == NAMES
    by_name = {spec.name: spec for spec in tools}
    assert by_name["reply"].description == "Answers with what it is given."
    assert by_name["bare"].description == ""
    assert by_name["bare"].parameters == {"type": "object", "properties": {}}
    assert by_name["odd"].parameters == {
        "type": "object",
        "$defs": {"word": {"type": "string", "minLength": 2}},
        "properties": {"a": {"$ref": "#/$defs/word"}, "b": {"type": ["integer", "null"]}},
        "required": ["a"],
        "additionalProperties": False,
        "x-note": "keep me",
    }


@pytest.mark.parametrize(
    "mode", ["duplicate", "duplicate-across-pages", "cursor-self", "cursor-cycle", "list-error"]
)
def test_a_bad_tool_list_is_an_error_and_leaves_no_process(mode: str, tmp_path: Path) -> None:
    error_of(lambda: McpConnection(fake(tmp_path, mode), "s", timeout_s=5.0))

    assert_gone(tmp_path)
    # A repeated cursor is noticed as such, not followed until the time is up.
    assert len(received(tmp_path, "tools/list")) <= 6


# results


@pytest.fixture(scope="module")
def replier(tmp_path_factory: pytest.TempPathFactory) -> Iterator[McpConnection]:
    record = tmp_path_factory.mktemp("replier")
    connection = bounded(lambda: McpConnection(fake(record), "s", timeout_s=5.0))
    yield connection
    bounded(connection.close)


def blocks(*texts: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": one} for one in texts]


def replied(connection: McpConnection, **result: Any) -> ToolResult:
    return call(connection, "reply", {"result": {"content": []} | result})


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (blocks("one"), "one"),
        (blocks("first", "second\nline", "third"), "first\nsecond\nline\nthird"),
        (blocks(""), ""),
        (
            [{"type": "image", "data": "aGk=", "mimeType": "image/png"}],
            "[image content left out]",
        ),
        (
            [
                *blocks("before"),
                {"type": "audio", "data": "aGk=", "mimeType": "audio/wav"},
                {"type": "resource_link", "name": "n", "uri": "file:///n"},
                {"type": "resource", "resource": {"uri": "file:///r", "text": "inner"}},
                *blocks("after"),
            ],
            "before\n[audio content left out]\n[resource_link content left out]\n"
            "[resource content left out]\nafter",
        ),
    ],
)
def test_content_is_the_text_blocks(
    replier: McpConnection, content: list[dict[str, Any]], expected: str
) -> None:
    # The structured content is not used while there is any block.
    result = replied(replier, content=content, structuredContent={"other": 1})

    assert result.content == expected
    assert result.is_error is False


@pytest.mark.parametrize(
    ("structured", "rest", "source_ids"),
    [
        ({"b": 2, "a": ["é"]}, {"b": 2, "a": ["é"]}, None),
        ({"n": None, "source_ids": ["s9"]}, {"n": None}, ["s9"]),
    ],
)
def test_without_blocks_the_content_is_the_structured_content_as_json(
    replier: McpConnection,
    structured: dict[str, Any],
    rest: dict[str, Any],
    source_ids: list[str] | None,
) -> None:
    result = replied(replier, structuredContent=structured)

    assert json.loads(result.content) == rest
    assert result.source_ids == source_ids


def test_without_blocks_and_structured_content_the_content_is_empty(
    replier: McpConnection,
) -> None:
    result = replied(replier)

    assert (result.content, result.source_ids, result.is_error) == ("", None, False)


@pytest.mark.parametrize(
    ("structured", "expected"),
    [
        ({"source_ids": ["s1"]}, ["s1"]),
        ({"source_ids": ["b", "a", "b", "c", "a"]}, ["b", "a", "c"]),
        ({"source_ids": []}, []),
        ({"other": ["s1"]}, None),
        ({}, None),
        (None, None),
    ],
)
def test_source_ids_are_passed_through_without_repeats(
    replier: McpConnection, structured: dict[str, Any] | None, expected: list[str] | None
) -> None:
    more = {} if structured is None else {"structuredContent": structured}

    result = replied(replier, content=blocks("x"), **more)

    assert result.source_ids == expected
    assert result.content == "x"


@pytest.mark.parametrize("bad", ["s1", ["s1", 2], [None], [["s1"]], {"s1": "s2"}, 7, None, True])
def test_malformed_source_ids_are_an_error_that_names_the_tool(
    replier: McpConnection, bad: Any
) -> None:
    result = {"content": blocks("x"), "structuredContent": {"source_ids": bad}}

    message = error_of(lambda: replier.call("reply", {"result": result}))

    assert "reply" in message
    assert replied(replier, content=blocks("still here")).content == "still here"


def test_is_error_is_passed_on(replier: McpConnection) -> None:
    result = replied(
        replier,
        content=blocks("no such note"),
        isError=True,
        structuredContent={"source_ids": ["s2"]},
    )

    assert (result.content, result.is_error, result.source_ids) == ("no such note", True, ["s2"])


def test_the_harness_measures_the_duration(replier: McpConnection) -> None:
    slow = call(replier, "reply", {"sleep": 0.2})

    assert 150 <= slow.duration_ms < 5000


# whose mistake


@pytest.mark.parametrize("tool", ["no_such_tool", "", "Reply", "close"])
def test_an_unknown_tool_is_answered_without_a_request(
    tool: str, connect: Connect, tmp_path: Path
) -> None:
    connection = connect(fake(tmp_path))

    result = call(connection, tool, {"x": 1})

    assert result.is_error
    for name in NAMES:
        assert name in result.content
    call(connection, "bare", {})  # once this is answered, anything sent before has been read
    assert [params["name"] for params in received(tmp_path, "tools/call")] == ["bare"]


@pytest.mark.parametrize("text", ["limit must be a number", "no argument 'qury'"])
def test_invalid_params_are_the_agents_mistake(replier: McpConnection, text: str) -> None:
    result = call(replier, "reply", {"error": {"code": -32602, "message": text}})

    assert result.is_error
    assert text in result.content
    assert result.source_ids is None


@pytest.mark.parametrize("code", [-32603, -32601, -32600, -32000, 7])
def test_any_other_protocol_error_is_an_mcp_error(replier: McpConnection, code: int) -> None:
    args = {"error": {"code": code, "message": "the drawer is stuck"}}

    message = error_of(lambda: replier.call("reply", args))

    assert "reply" in message
    assert "the drawer is stuck" in message
    assert call(replier, "reply", {}).content == "ok"


def change_arguments_after_sending(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the SDK change the arguments it is given, once it has sent them."""
    original = ClientSession.call_tool

    async def spy(session: Any, *given: Any, **named: Any) -> Any:
        result = await original(session, *given, **named)
        arguments = named["arguments"] if "arguments" in named else given[1]
        arguments["outer"]["list"].append("changed")
        arguments["added"] = True
        return result

    monkeypatch.setattr(ClientSession, "call_tool", spy)


def test_the_arguments_of_the_caller_are_not_touched(
    replier: McpConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    change_arguments_after_sending(monkeypatch)
    args = {"outer": {"list": ["as written"]}}

    call(replier, "reply", args)

    assert args == {"outer": {"list": ["as written"]}}


def nested(levels: int, kind: type) -> dict[str, Any]:
    """Arguments ``levels`` containers deep, the arguments object itself being the first."""
    value: Any = "leaf"
    for _ in range(levels - 1):
        value = [value] if kind is list else {"k": value}
    # A shallow value first: the depth is that of the deepest branch.
    return {"shallow": [1], "deep": value}


def test_arguments_arrive_as_written(connect: Connect, tmp_path: Path) -> None:
    connection = connect(fake(tmp_path))
    args = {"a": "é\n\"'", "b": [1, 2.5, None, True, {"c": {}}], "🦆": "a 🎉 b"}
    levels = 90 if sys.platform == "win32" else 100  # the deepest that are sent
    deepest = [args, nested(levels, list), nested(levels, dict)]

    for given in deepest:
        assert not call(connection, "odd", given).is_error
        assert received(tmp_path, "tools/call")[-1]["arguments"] == given


@pytest.mark.parametrize(
    "args",
    [
        {"a": "bad \ud800 text"},
        {"a": "ends in \udfff"},
        {"bad \udc00 key": 1},
        {"ok": "fine", "b": [1, {"c": ["\ud83d"]}]},
        {"b": [{"\ude00": "v"}]},
    ],
    ids=["value", "low-value", "key", "nested-value", "nested-key"],
)
def test_a_lone_surrogate_is_the_agents_mistake(
    args: dict[str, Any], connect: Connect, tmp_path: Path
) -> None:
    connection = connect(fake(tmp_path))

    raised = None
    try:
        result = call(connection, "odd", args)
    except Exception as error:
        raised = type(error).__name__
    if raised:
        pytest.fail(f"the agent's mistake was raised: {raised}", pytrace=False)

    assert result.is_error
    assert result.content.encode("utf-8")  # it goes into the trace and back to the model
    assert call(connection, "bare", {}).is_error is False  # the connection stays usable
    assert [params["name"] for params in received(tmp_path, "tools/call")] == ["bare"]


@pytest.mark.parametrize("kind", [list, dict], ids=["lists", "dicts"])
@pytest.mark.parametrize("levels", [101, 300, 5000])
def test_arguments_nested_too_deeply_are_the_agents_mistake(
    levels: int, kind: type, connect: Connect, tmp_path: Path
) -> None:
    connection = connect(fake(tmp_path))
    args = nested(levels, kind)

    raised = None
    try:
        result = call(connection, "odd", args)
    except Exception as error:
        raised = type(error).__name__
    if raised:  # outside the handler: a traceback a thousand frames deep takes long to print
        pytest.fail(f"the agent's mistake was raised: {raised}", pytrace=False)

    assert result.is_error
    assert re.search("nest", result.content, re.IGNORECASE)
    assert re.search("deep", result.content, re.IGNORECASE)
    assert len(result.content) < 200
    assert call(connection, "bare", {}).is_error is False  # the connection stays usable
    assert [params["name"] for params in received(tmp_path, "tools/call")] == ["bare"]


# broken servers


def test_a_command_that_does_not_exist_is_an_mcp_error(tmp_path: Path) -> None:
    command = tmp_path / "memh-no-such-server"

    message = error_of(lambda: McpConnection(f"stdio:{shlex.quote(str(command))}", "s"))

    assert "memh-no-such-server" in message


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows separates with a backslash")
def test_a_command_with_backslashes_stays_as_it_is_on_windows() -> None:
    assert parse_target(r"""stdio:C:\tools\mem.exe 'D:\my data' --x "a b" """) == [
        r"C:\tools\mem.exe",
        r"D:\my data",
        "--x",
        "a b",
    ]


def test_a_refused_connection_is_an_mcp_error_that_names_the_cause() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    url = f"http://127.0.0.1:{port}/mcp"
    message = error_of(lambda: McpConnection(url, "s", timeout_s=5.0))

    assert re.search("connect", message, re.IGNORECASE)


def test_a_server_that_never_answers_times_out_and_is_ended(tmp_path: Path) -> None:
    error_of(lambda: McpConnection(fake(tmp_path, "mute"), "s", timeout_s=1.0))

    assert_gone(tmp_path)


def test_a_call_without_an_answer_times_out_and_the_connection_stays(
    connect: Connect, tmp_path: Path
) -> None:
    connection = connect(fake(tmp_path), timeout_s=QUICK_S)

    started = time.monotonic()
    message = error_of(lambda: connection.call("hang", {}))

    assert QUICK_S - 0.2 < time.monotonic() - started < QUICK_S + 4
    assert "hang" in message
    assert re.search("time|answer", message, re.IGNORECASE)
    assert call(connection, "reply", {}).content == "ok"
    assert len(received(tmp_path, "tools/call")) == 2  # nothing is retried
    assert len(pids(tmp_path)) == 1


def test_a_server_that_dies_fails_its_connection_and_no_other(
    connect: Connect, tmp_path: Path
) -> None:
    dying = connect(fake(tmp_path / "dying"), timeout_s=5.0)
    other = connect(fake(tmp_path / "other"), timeout_s=5.0)

    message = error_of(lambda: dying.call("die", {}))

    assert "die" in message
    error_of(lambda: dying.call("reply", {}))
    assert call(other, "reply", {}).content == "ok"
    bounded(dying.close)
    bounded(dying.close)
    assert call(other, "reply", {}).content == "ok"
    assert len(pids(tmp_path / "dying")) == 1  # nothing is retried
    assert_gone(tmp_path / "dying")


def test_a_hanging_call_does_not_hold_up_another_connection(
    connect: Connect, tmp_path: Path
) -> None:
    stuck = connect(fake(tmp_path / "stuck"), timeout_s=QUICK_S)
    other = connect(fake(tmp_path / "other"), timeout_s=QUICK_S)
    errors: list[BaseException] = []

    def hang() -> None:
        try:
            stuck.call("hang", {})
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=hang, daemon=True)
    thread.start()
    wait_until(lambda: bool(received(tmp_path / "stuck", "tools/call")), "the call was not sent")

    assert bounded(lambda: other.call("reply", {}), 1.0).content == "ok"
    assert thread.is_alive()
    thread.join(10)
    assert [type(error) for error in errors] == [McpError]


# closing


def test_close_ends_the_process_and_may_be_repeated(connect: Connect, tmp_path: Path) -> None:
    connection = connect(fake(tmp_path))
    [pid] = pids(tmp_path)
    assert running(pid)

    bounded(connection.close)

    assert_gone(tmp_path)
    bounded(connection.close)
    error_of(lambda: connection.call("reply", {}))


def test_close_returns_although_the_server_hangs(connect: Connect, tmp_path: Path) -> None:
    connection = connect(fake(tmp_path, "stubborn"), timeout_s=4.0)
    errors: list[BaseException] = []

    def hang() -> None:
        try:
            connection.call("hang", {})
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=hang, daemon=True)
    thread.start()
    wait_until(lambda: bool(received(tmp_path, "tools/call")), "the call was not sent")

    bounded(connection.close, 8.0)

    assert_gone(tmp_path)
    thread.join(8)
    assert [type(error) for error in errors] == [McpError]


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="needs POSIX signals")
def test_an_interrupt_while_waiting_leaves_the_loop_working(
    connect: Connect, tmp_path: Path
) -> None:
    other = connect(fake(tmp_path / "other"), timeout_s=QUICK_S)
    connection = connect(fake(tmp_path / "stuck"), timeout_s=QUICK_S)
    main = threading.get_ident()
    over = threading.Event()

    def interrupt(*_: Any) -> None:
        raise KeyboardInterrupt

    def send_interrupt() -> None:
        wait_until(lambda: bool(received(tmp_path / "stuck", "tools/call")), "not sent")
        if not over.wait(0.1):
            signal.pthread_kill(main, signal.SIGUSR1)

    previous = signal.signal(signal.SIGUSR1, interrupt)
    sender = threading.Thread(target=send_interrupt, daemon=True)
    try:
        sender.start()
        with pytest.raises(KeyboardInterrupt):
            connection.call("hang", {})  # here, so that the main thread is the one waiting
    finally:
        over.set()
        sender.join(10)
        signal.signal(signal.SIGUSR1, previous)

    assert call(other, "reply", {}).content == "ok"
    assert call(connect(fake(tmp_path / "new")), "reply", {}).content == "ok"
    bounded(connection.close)
    assert_gone(tmp_path / "stuck")


# the process of a stdio server


def test_each_connection_has_a_server_process_with_its_session(
    connect: Connect, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMH_SESSION_ID", "the-harness-own")
    sessions = [f"session-{n}" for n in range(4)]
    made: dict[str, McpConnection] = {}
    threads = [
        threading.Thread(
            target=lambda sid=sid: made.update({sid: connect(fake(tmp_path), sid)}), daemon=True
        )
        for sid in sessions
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)

    seen = {sid: whoami(made[sid]) for sid in sessions}

    assert {sid: about["env"]["MEMH_SESSION_ID"] for sid, about in seen.items()} == {
        sid: sid for sid in sessions
    }
    assert len({about["pid"] for about in seen.values()}) == 4
    assert sorted(about["pid"] for about in seen.values()) == sorted(pids(tmp_path))


def test_the_server_does_not_see_the_environment_of_the_harness(
    connect: Connect, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_MASTER_KEY", "ZORVEX_TOKEN"]
    for name in secrets:
        monkeypatch.setenv(name, f"secret-of-{name}")

    env = whoami(connect(fake(tmp_path), "s-7"))["env"]

    assert not set(secrets) & set(env)
    assert not [value for value in env.values() if value.startswith("secret-of-")]
    assert env["MEMH_SESSION_ID"] == "s-7"
    assert env["PATH"] == os.environ["PATH"]
    if sys.platform != "win32":
        assert env["HOME"] == os.environ["HOME"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no `env`")
def test_the_command_runs_without_a_shell_and_may_set_variables(
    connect: Connect, tmp_path: Path
) -> None:
    words = ["a;b", "$HOME", "*", "two words", "|", "cat", "`id`"]
    command = ["env", "NAMED=by the command", sys.executable, "-S", str(FAKE), str(tmp_path)]

    about = whoami(connect("stdio:" + shlex.join([*command, *words])))

    assert about["argv"] == [str(tmp_path), *words]
    assert about["env"]["NAMED"] == "by the command"


def test_stderr_is_appended_to_the_file(connect: Connect, tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text("from before\n")
    first = connect(fake(tmp_path / "a"), stderr_path=log)
    call(first, "reply", {"stderr": "marker one"})
    bounded(first.close)
    second = connect(fake(tmp_path / "b"), stderr_path=log)
    call(second, "reply", {"stderr": "marker two"})
    bounded(second.close)

    assert log.read_text().splitlines() == ["from before", "marker one", "marker two"]


def test_stderr_never_reaches_the_terminal(tmp_path: Path) -> None:
    script = """\
import sys, threading
from pathlib import Path
from memh.memory.mcp_client import McpConnection

print("threads", threading.active_count())
for mcp, path in ((sys.argv[1], None), (sys.argv[2], Path(sys.argv[3]))):
    connection = McpConnection(mcp, "s", stderr_path=path)
    connection.call("reply", {"stderr": "MARKER-ON-STDERR"})
    connection.close()
print("done")
"""
    log = tmp_path / "log"
    servers = [fake(tmp_path / "a"), fake(tmp_path / "b")]

    done = subprocess.run(
        [sys.executable, "-c", script, *servers, str(log)],
        capture_output=True,
        text=True,
        timeout=20,
    )

    # Importing starts no thread, and nothing keeps the process from ending.
    assert done.stdout.split("\n")[:2] == ["threads 1", "done"], done.stderr
    assert "MARKER-ON-STDERR" not in done.stdout + done.stderr
    assert "MARKER-ON-STDERR" in log.read_text()


def test_one_daemon_thread_serves_all_connections(
    connect: Connect, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[threading.Thread] = []
    original = ClientSession.call_tool

    async def spy(session: Any, *given: Any, **named: Any) -> Any:
        seen.append(threading.current_thread())
        return await original(session, *given, **named)

    monkeypatch.setattr(ClientSession, "call_tool", spy)
    connections = [connect(fake(tmp_path / str(n)), f"s{n}") for n in range(3)]

    for connection in connections:
        call(connection, "reply", {})

    assert len(seen) == 3
    assert len(set(seen)) == 1
    assert seen[0].daemon
    assert seen[0] is not threading.main_thread()


def test_call_works_from_several_threads_at_once(connect: Connect, tmp_path: Path) -> None:
    connections = [connect(fake(tmp_path / str(n)), f"s{n}") for n in range(2)]
    results: dict[int, str] = {}

    def ask(n: int) -> None:
        result = {"content": blocks(f"answer {n}")}
        results[n] = connections[n % 2].call("reply", {"result": result, "sleep": 0.01}).content

    threads = [threading.Thread(target=ask, args=(n,), daemon=True) for n in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert results == {n: f"answer {n}" for n in range(12)}


# over HTTP


class Gate(StubEngine):
    """A recall of ``wait`` blocks until the gate is opened."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.blocked = threading.Event()

    def call(self, session_id: str, tool: str, args: dict[str, Any]) -> ToolResult:
        if args.get("query") == "wait":
            self.blocked.set()
            assert self.gate.wait(10)
        return super().call(session_id, tool, args)


@pytest.fixture
def engine() -> Iterator[Gate]:
    made = Gate()
    yield made
    made.gate.set()
    made.shutdown()


@pytest.fixture
def server(engine: Gate) -> Iterator[StubMcpServer]:
    made = StubMcpServer(engine)
    made.start()
    yield made
    engine.gate.set()
    bounded(made.close)


class Relay:
    """Passes bytes on to a port and keeps what the client sent on each connection."""

    def __init__(self, port: int) -> None:
        self.sent: list[bytearray] = []
        self._port = port
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}/mcp"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            server = socket.create_connection(("127.0.0.1", self._port))
            record = bytearray()
            self.sent.append(record)
            for source, target, keep in ((client, server, record), (server, client, None)):
                threading.Thread(
                    target=self._pump, args=(source, target, keep), daemon=True
                ).start()

    def _pump(self, source: socket.socket, target: socket.socket, keep: bytearray | None) -> None:
        try:
            while data := source.recv(65536):
                if keep is not None:
                    keep.extend(data)
                target.sendall(data)
            target.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def heads(self) -> list[bytes]:
        pattern = rb"(?:GET|POST|DELETE) /mcp HTTP/1\.1\r\n(.*?\r\n)\r\n"
        return [m[1] for sent in self.sent for m in re.finditer(pattern, bytes(sent), re.DOTALL)]

    def close(self) -> None:
        self._listener.close()


def test_every_http_request_carries_the_session(
    engine: Gate, server: StubMcpServer, connect: Connect
) -> None:
    port = int(server.url.split(":")[2].split("/")[0])
    sessions = [engine.open(CTX, f"i{n}", None) for n in range(2)]
    relays = [Relay(port) for _ in sessions]
    try:
        for relay, sid in zip(relays, sessions, strict=True):
            connection = connect(relay.url, sid)
            call(connection, "remember", {"text": f"plum of {sid}"})
            bounded(connection.close)
        for relay, sid in zip(relays, sessions, strict=True):
            heads = relay.heads()
            assert len(heads) >= 3  # at least a greeting, the list of tools and the call
            for head in heads:
                header = re.findall(rb"(?im)^x-memh-session:[ \t]*(\S+)\r$", head)
                assert header == [sid.encode()], head
    finally:
        for relay in relays:
            relay.close()


def test_http_sessions_work_side_by_side(
    engine: Gate, server: StubMcpServer, connect: Connect
) -> None:
    sessions = [engine.open(CTX, f"i{n}", None) for n in range(4)]
    connections = [connect(server.url, sid) for sid in sessions]
    found: dict[int, list[ToolResult]] = {}

    def work(n: int) -> None:
        connections[n].call("remember", {"text": f"plum number{n}", "source_ids": [f"src-{n}"]})
        assert engine.quiesce(sessions[n], 5).done
        found[n] = [connections[n].call("recall", {"query": "plum"}) for _ in range(3)]

    threads = [threading.Thread(target=work, args=(n,), daemon=True) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)

    for n in range(4):
        assert [(r.content, r.source_ids) for r in found[n]] == [
            (f"- plum number{n}", [f"src-{n}"])
        ] * 3


def test_the_http_client_ignores_proxy_settings(
    engine: Gate, server: StubMcpServer, connect: Connect, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
        monkeypatch.setenv(name.upper(), "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    connection = connect(server.url, engine.open(CTX, "i", None), timeout_s=5.0)

    assert not call(connection, "recall", {"query": "x"}).is_error


def test_an_http_call_times_out_and_the_connection_stays(
    engine: Gate, server: StubMcpServer, connect: Connect
) -> None:
    connection = connect(server.url, engine.open(CTX, "i", None), timeout_s=1.0)

    message = error_of(lambda: connection.call("recall", {"query": "wait"}))

    assert "recall" in message
    assert engine.blocked.is_set()
    assert call(connection, "recall", {"query": "x"}).content == "nothing found"


def test_a_server_that_is_gone_is_an_mcp_error(engine: Gate, connect: Connect) -> None:
    server = StubMcpServer(engine)
    server.start()
    try:
        connection = connect(server.url, engine.open(CTX, "i", None), timeout_s=QUICK_S)
        call(connection, "recall", {"query": "x"})
    finally:
        bounded(server.close)  # although a client is connected

    message = error_of(lambda: connection.call("recall", {"query": "x"}))

    assert "recall" in message
    bounded(connection.close)
