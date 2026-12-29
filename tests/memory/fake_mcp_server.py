"""A scriptable MCP server over stdio, stdlib only, that can also misbehave.

Run as ``python fake_mcp_server.py <record dir> [mode ...]``. It appends its pid to
``<record dir>/pids`` and every message it reads to ``<record dir>/log.jsonl``.

Modes: ``mute`` answers nothing; ``stubborn`` ignores SIGTERM and stays after stdin closes;
``duplicate``, ``duplicate-across-pages``, ``cursor-self``, ``cursor-cycle``, ``list-error``
and ``paged`` change ``tools/list``; ``fail-once`` fails ``tools/list`` in the first process only.
"""

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

RECORD = Path(sys.argv[1])
MODES = set(sys.argv[2:])
# A schema with things a converter would be tempted to drop.
ODD_SCHEMA = {
    "type": "object",
    "$defs": {"word": {"type": "string", "minLength": 2}},
    "properties": {"a": {"$ref": "#/$defs/word"}, "b": {"type": ["integer", "null"]}},
    "required": ["a"],
    "additionalProperties": False,
    "x-note": "keep me",
}


def tool(name: str, **more: Any) -> dict[str, Any]:
    return {"name": name, "inputSchema": {"type": "object", "properties": {}}} | more


TOOLS = [
    tool("reply", description="Answers with what it is given."),
    tool("odd", description="Has an odd schema.", inputSchema=ODD_SCHEMA),
    tool("bare"),
    tool("whoami", description="Tells about the process."),
    tool("hang", description="Never answers."),
    tool("die", description="Ends the server."),
]
PAGES: dict[str, tuple[list[dict[str, Any]], str | None]] = {"": (TOOLS, None)}
if "paged" in MODES:
    PAGES = {"": (TOOLS[:2], "p2"), "p2": (TOOLS[2:3], "p3"), "p3": (TOOLS[3:], None)}
elif "duplicate" in MODES:
    PAGES = {"": ([*TOOLS, tool("odd")], None)}
elif "duplicate-across-pages" in MODES:
    PAGES = {"": (TOOLS, "p2"), "p2": ([tool("reply")], None)}
elif "cursor-self" in MODES:
    PAGES = {"": (TOOLS, "p2"), "p2": ([], "p2")}
elif "cursor-cycle" in MODES:
    PAGES = {"": (TOOLS, "p2"), "p2": ([], "p3"), "p3": ([], "p2")}


def send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0"} | message) + "\n")
    sys.stdout.flush()


def fail(request_id: Any, code: int, message: str) -> None:
    send({"id": request_id, "error": {"code": code, "message": message}})


def answer(request_id: Any, result: dict[str, Any]) -> None:
    send({"id": request_id, "result": result})


def text(value: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": value}]}


def call(request_id: Any, name: str, args: dict[str, Any]) -> None:
    if name == "hang":
        return
    if name == "die":
        os._exit(3)
    if name == "whoami":
        about = {"pid": os.getpid(), "env": dict(os.environ), "argv": sys.argv[1:]}
        answer(request_id, text(json.dumps(about)))
        return
    if name != "reply":
        answer(request_id, text(f"{name} got {json.dumps(args)}"))
        return
    if "stderr" in args:
        print(args["stderr"], file=sys.stderr, flush=True)
    time.sleep(args.get("sleep", 0))
    if "error" in args:
        fail(request_id, args["error"]["code"], args["error"]["message"])
    else:
        answer(request_id, args.get("result", text("ok")))


def main() -> None:
    if "stubborn" in MODES:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    RECORD.mkdir(parents=True, exist_ok=True)
    first = not (RECORD / "pids").exists()
    for stream in (sys.stdin, sys.stdout):  # MCP is UTF-8 on every system
        stream.reconfigure(encoding="utf-8")
    with (RECORD / "pids").open("a") as pids:
        pids.write(f"{os.getpid()}\n")
    for line in sys.stdin:
        message = json.loads(line)
        with (RECORD / "log.jsonl").open("a", encoding="utf-8") as log:
            log.write(line.strip() + "\n")
        request_id, method = message.get("id"), message.get("method")
        params = message.get("params") or {}
        if request_id is None or method is None or "mute" in MODES:
            continue
        if method == "initialize":
            answer(
                request_id,
                {
                    "protocolVersion": params["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake", "version": "0"},
                },
            )
        elif method == "tools/list":
            if "list-error" in MODES or ("fail-once" in MODES and first):
                fail(request_id, -32603, "the shelf of tools fell over")
                continue
            tools, cursor = PAGES[params.get("cursor") or ""]
            answer(request_id, {"tools": tools} | ({"nextCursor": cursor} if cursor else {}))
        elif method == "tools/call":
            call(request_id, params["name"], params.get("arguments") or {})
        elif method == "ping":
            answer(request_id, {})
        else:
            fail(request_id, -32601, f"no such method: {method}")
    if "stubborn" in MODES:
        time.sleep(30)  # not for ever, so that a failing test leaves nothing behind for long


if __name__ == "__main__":
    main()
