"""Tests for memh.trace: the JSONL trace of one attempt and the rows the store saves."""

import hashlib
import inspect
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from memh.models.base import ModelReply
from memh.schema import Message, ToolCall, ToolResult, ToolSpec
from memh.store import ModelCallRow, ToolCallRow
from memh.trace import TRACE_RESULT_LIMIT, Recorder, TraceWriter, prompt_sha256

CONTEXT = {"probe_id": "lme:q7", "arm": "folder-raw", "repeat": 2}


# Builders


def system(content: str) -> Message:
    return Message(role="system", content=content)


def user(content: str) -> Message:
    return Message(role="user", content=content)


def assistant(content: str, *calls: ToolCall) -> Message:
    return Message(role="assistant", content=content, tool_calls=list(calls))


def tool_message(content: str, call_id: str) -> Message:
    return Message(role="tool", content=content, tool_call_id=call_id)


def tool_spec(name: str = "search", **parameters: Any) -> ToolSpec:
    return ToolSpec(name=name, description=f"{name} things", parameters=parameters)


def model_reply(content: str = "ok", *calls: ToolCall, **fields: Any) -> ModelReply:
    values: dict[str, Any] = {
        "tokens_in": 11,
        "tokens_out": 3,
        "latency_ms": 12.5,
        "finish_reason": "stop",
    }
    return ModelReply(message=assistant(content, *calls), **(values | fields))


def record_model(recorder: Recorder, messages: list[Message], step: int = 0) -> None:
    recorder.model_call(
        phase="answer",
        step=step,
        model="agent-model",
        messages=messages,
        tools=[tool_spec()],
        reply=model_reply(),
    )


def record_tool(recorder: Recorder, content: str, step: int = 0) -> None:
    recorder.tool_call(
        phase="answer",
        step=step,
        call=ToolCall(id=f"c{step}", name="read", args={"path": "a.md"}),
        result=ToolResult(content=content),
    )


def records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    return [json.loads(line) for line in text[:-1].split("\n")]


def new_contents(record: dict[str, Any]) -> list[str]:
    return [message["content"] for message in record["new_messages"]]


def reply_message(record: dict[str, Any]) -> dict[str, Any]:
    """The reply may be logged as the whole ModelReply or as its message."""
    reply = record["reply"]
    return reply.get("message", reply)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def long_text(seed: str, length: int) -> str:
    """Text of exactly *length* characters whose positions can be told apart."""
    text = "".join(f"{seed}{index}\n" for index in range(length))
    return text[:length]


def full_files(traces_dir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in traces_dir.glob("full/*")}


def make(traces_dir: Path, stream: str = "s") -> tuple[TraceWriter, Recorder]:
    writer = TraceWriter(traces_dir)
    return writer, Recorder(writer, stream, dict(CONTEXT))


# TraceWriter


def test_limit_is_4000() -> None:
    assert TRACE_RESULT_LIMIT == 4000


def test_write_appends_one_flushed_line_per_record(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path)
    first = {"n": 1, "text": "two\nlines \u2028 é 漢"}
    second = {"n": 2, "nested": {"list": [1, None, True]}}
    path = tmp_path / "inst-1__folder.raw.jsonl"

    writer.write("inst-1__folder.raw", first)
    assert records(path) == [first]  # readable before close
    writer.write("inst-1__folder.raw", second)
    assert records(path) == [first, second]
    writer.close()
    assert records(path) == [first, second]


def test_a_new_writer_appends_to_an_existing_trace(tmp_path: Path) -> None:
    for number in (1, 2, 3):
        writer = TraceWriter(tmp_path)
        writer.write("run", {"n": number})
        writer.close()

    assert records(tmp_path / "run.jsonl") == [{"n": 1}, {"n": 2}, {"n": 3}]


@pytest.mark.parametrize("stream", ["abc", "Inst_9.v2-arm__x", "0"])
def test_safe_stream_names_are_used_as_they_are(tmp_path: Path, stream: str) -> None:
    writer = TraceWriter(tmp_path)
    writer.write(stream, {"n": 1})
    writer.close()

    assert [path.name for path in tmp_path.iterdir()] == [f"{stream}.jsonl"]


@pytest.mark.parametrize(
    ("stream", "cleaned"),
    [
        ("lme/q1__folder", "lme_q1__folder"),
        ("a b:c*d?e", "a_b_c_d_e"),
        ("../escape", ".._escape"),
        ("x\\y\nz", "x_y_z"),
        ("m@@n", "m__n"),
    ],
)
def test_unsafe_stream_names_are_cleaned_and_hashed(
    tmp_path: Path, stream: str, cleaned: str
) -> None:
    traces = tmp_path / "traces"
    traces.mkdir()
    writer = TraceWriter(traces)
    writer.write(stream, {"n": 1})
    writer.close()

    name = f"{cleaned}-{sha(stream)[:8]}.jsonl"
    assert [path.name for path in traces.iterdir()] == [name]
    assert [path.name for path in tmp_path.iterdir()] == ["traces"]
    assert records(traces / name) == [{"n": 1}]


def test_streams_that_clean_to_the_same_name_keep_separate_files(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path)
    streams = ["a/b", "a:b", "a b", "a_b"]
    for stream in streams:
        writer.write(stream, {"stream": stream})
    writer.close()

    assert records(tmp_path / "a_b.jsonl") == [{"stream": "a_b"}]
    for stream in streams[:3]:
        assert records(tmp_path / f"a_b-{sha(stream)[:8]}.jsonl") == [{"stream": stream}]
    assert len(list(tmp_path.iterdir())) == 4


@pytest.mark.parametrize("streams", [["one"], ["one", "two/x", "three"]])
def test_threads_do_not_mix_lines(tmp_path: Path, streams: list[str]) -> None:
    writer = TraceWriter(tmp_path)
    workers, count = 8, 40
    start = Barrier(workers)

    def work(worker: int) -> None:
        start.wait()
        for number in range(count):
            stream = streams[(worker + number) % len(streams)]
            payload = str(worker) * 20_000
            writer.write(stream, {"worker": worker, "number": number, "payload": payload})

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, range(workers)))
    writer.close()

    seen: list[tuple[int, int]] = []
    paths = list(tmp_path.glob("*.jsonl"))
    assert len(paths) == len(streams)
    for path in paths:
        for record in records(path):
            assert record["payload"] == str(record["worker"]) * 20_000
            seen.append((record["worker"], record["number"]))
    assert sorted(seen) == [(w, n) for w in range(workers) for n in range(count)]


def open_descriptors() -> int:
    """How many file descriptors this process has open (macOS and Linux)."""
    return len(os.listdir("/dev/fd"))


@pytest.mark.skipif(sys.platform == "win32", reason="there is no /dev/fd to count in")
def test_many_streams_do_not_accumulate_open_files(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path)
    streams = [f"inst-{index}__folder" for index in range(400)]
    # Every stream once, then some early ones again, newest first, then two in turn.
    order = streams + streams[:300:7][::-1] + [streams[0], streams[1]] * 3
    expected: dict[str, list[dict[str, Any]]] = {stream: [] for stream in streams}
    before = open_descriptors()

    for number, stream in enumerate(order):
        record = {"stream": stream, "number": number}
        writer.write(stream, record)
        expected[stream].append(record)
        # Checked after every write, so a leak fails here long before any ulimit is reached.
        assert open_descriptors() - before <= 8, f"files left open after {number + 1} writes"

    writer.close()
    writer.close()  # closing again is allowed

    assert open_descriptors() <= before
    assert {path.name for path in tmp_path.iterdir()} == {f"{s}.jsonl" for s in streams}
    for stream in streams:
        assert records(tmp_path / f"{stream}.jsonl") == expected[stream]


# Record fields


def test_model_record(tmp_path: Path) -> None:
    writer, recorder = make(tmp_path, "s1")
    call = ToolCall(id="call-1", name="search", args={"query": "cats", "k": 3})
    messages = [system("be brief"), user("what did I say?")]
    tools = [tool_spec(type="object")]
    reply = model_reply(
        "looking",
        call,
        tokens_in=120,
        tokens_out=45,
        latency_ms=830.25,
        finish_reason="tool_calls",
        usage_estimated=True,
    )

    before = datetime.now(UTC) - timedelta(minutes=5)
    recorder.model_call(
        phase="internalize",
        step=4,
        model="qwen-x",
        messages=messages,
        tools=tools,
        reply=reply,
    )
    after = datetime.now(UTC) + timedelta(minutes=5)

    [record] = records(tmp_path / "s1.jsonl")  # flushed without close
    writer.close()
    expected = CONTEXT | {
        "kind": "model_call",
        "phase": "internalize",
        "step": 4,
        "model": "qwen-x",
        "prompt_sha256": prompt_sha256(messages, tools),
        "tokens_in": 120,
        "tokens_out": 45,
        "latency_ms": 830.25,
        "finish_reason": "tool_calls",
        "usage_estimated": True,
    }
    assert {key: record[key] for key in expected} == expected
    assert [(m["role"], m["content"]) for m in record["new_messages"]] == [
        ("system", "be brief"),
        ("user", "what did I say?"),
    ]
    logged = reply_message(record)
    assert logged["content"] == "looking"
    assert logged["tool_calls"] == [
        {"id": "call-1", "name": "search", "args": {"query": "cats", "k": 3}}
    ]
    assert record.get("full_text", []) == []
    at = datetime.fromisoformat(record["at"])
    if at.utcoffset() is None:
        at = at.replace(tzinfo=UTC)
    assert at.utcoffset() == timedelta(0)
    assert before <= at <= after


def test_new_messages_keep_tool_calls_and_call_ids(tmp_path: Path) -> None:
    writer, recorder = make(tmp_path)
    call = ToolCall(id="z9", name="read", args={"path": "notes/a.md"})
    record_model(recorder, [assistant("", call), tool_message("file body", "z9")])
    writer.close()

    [record] = records(tmp_path / "s.jsonl")
    first, second = record["new_messages"]
    assert first["role"] == "assistant"
    assert first["tool_calls"] == [{"id": "z9", "name": "read", "args": {"path": "notes/a.md"}}]
    assert (second["role"], second["content"], second["tool_call_id"]) == (
        "tool",
        "file body",
        "z9",
    )


@pytest.mark.parametrize(
    ("result", "source_ids", "duration_ms", "is_error"),
    [
        (
            ToolResult(content="found it", source_ids=["s1", "s2"], duration_ms=7.5),
            ["s1", "s2"],
            7.5,
            False,
        ),
        (ToolResult(content="no such file", is_error=True, duration_ms=0.25), None, 0.25, True),
        (ToolResult(content="", source_ids=[]), [], 0.0, False),
    ],
)
def test_tool_record_and_row(
    tmp_path: Path,
    result: ToolResult,
    source_ids: list[str] | None,
    duration_ms: float,
    is_error: bool,
) -> None:
    writer, recorder = make(tmp_path)
    call = ToolCall(id="id-5", name="grep", args={"pattern": "tea", "flags": ["i"]})
    recorder.tool_call(phase="env", step=9, call=call, result=result)
    [record] = records(tmp_path / "s.jsonl")
    writer.close()

    expected = CONTEXT | {
        "kind": "tool_call",
        "phase": "env",
        "step": 9,
        "call_id": "id-5",
        "tool": "grep",
        "args": {"pattern": "tea", "flags": ["i"]},
        "result": result.content,
        "result_chars": len(result.content),
        "source_ids": source_ids,
        "duration_ms": duration_ms,
        "is_error": is_error,
    }
    assert {key: record[key] for key in expected} == expected
    assert datetime.fromisoformat(record["at"])
    assert record.get("full_text", []) == []
    assert recorder.drain() == (
        [],
        [
            ToolCallRow(
                phase="env",
                step=9,
                tool="grep",
                args={"pattern": "tea", "flags": ["i"]},
                result_chars=len(result.content),
                duration_ms=duration_ms,
                is_error=is_error,
                source_ids=source_ids,
            )
        ],
    )


# new_messages


def test_only_messages_not_yet_logged_are_new(tmp_path: Path) -> None:
    writer, recorder = make(tmp_path)
    messages = [system("sys"), user("q")]
    record_model(recorder, messages, 0)
    # The same list object grows, as it does in an agent loop.
    messages.append(assistant("a1"))
    messages.append(tool_message("t1", "c1"))
    record_model(recorder, messages, 1)
    record_model(recorder, list(messages), 2)  # nothing new
    messages.append(user("q"))  # equal to an earlier message, but at a new position
    record_model(recorder, messages, 3)
    writer.close()

    assert [new_contents(r) for r in records(tmp_path / "s.jsonl")] == [
        ["sys", "q"],
        ["a1", "t1"],
        [],
        ["q"],
    ]


@pytest.mark.parametrize(
    "reset",
    [
        # shorter than what was logged, although it is a prefix of it
        [system("sys"), user("q")],
        # shorter and different
        [user("summary")],
        # same length, first message changed
        [system("new sys"), user("q"), assistant("a")],
        # longer, a middle message changed
        [system("sys"), user("other q"), assistant("a"), user("more")],
        # same content, role changed
        [system("sys"), system("q"), assistant("a"), user("more")],
        # same content, a tool call added to a logged message
        [system("sys"), user("q"), assistant("a", ToolCall(id="1", name="n", args={}))],
    ],
)
def test_a_reset_context_is_logged_in_full(tmp_path: Path, reset: list[Message]) -> None:
    writer, recorder = make(tmp_path)
    record_model(recorder, [system("sys"), user("q"), assistant("a")], 0)
    record_model(recorder, reset, 1)
    record_model(recorder, [*reset, user("after")], 2)
    writer.close()

    _, second, third = records(tmp_path / "s.jsonl")
    assert new_contents(second) == [message.content for message in reset]
    assert [m["role"] for m in second["new_messages"]] == [message.role for message in reset]
    assert new_contents(third) == ["after"]


def test_replacing_a_message_in_the_same_list_is_a_reset(tmp_path: Path) -> None:
    writer, recorder = make(tmp_path)
    messages = [system("sys"), user("q")]
    record_model(recorder, messages, 0)
    messages[1] = user("compacted")
    record_model(recorder, messages, 1)
    writer.close()

    assert new_contents(records(tmp_path / "s.jsonl")[1]) == ["sys", "compacted"]


def test_a_change_past_the_cut_is_still_a_reset(tmp_path: Path) -> None:
    writer, recorder = make(tmp_path)
    head = "x" * 4000
    record_model(recorder, [user(head + "first")], 0)
    record_model(recorder, [user(head + "other")], 1)
    writer.close()

    second = records(tmp_path / "s.jsonl")[1]
    assert new_contents(second) == [head]
    assert set(second["full_text"]) == {sha(head + "other")}


def test_each_recorder_counts_its_own_messages(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path)
    first = Recorder(writer, "s", {"attempt": 1})
    second = Recorder(writer, "s", {"attempt": 2})
    messages = [system("sys"), user("q")]
    record_model(first, messages)
    record_model(second, messages)
    writer.close()

    one, two = records(tmp_path / "s.jsonl")
    assert (one["attempt"], new_contents(one)) == (1, ["sys", "q"])
    assert (two["attempt"], new_contents(two)) == (2, ["sys", "q"])


# Cutting long text


@pytest.mark.parametrize("length", [0, 3999, 4000])
def test_text_up_to_the_limit_is_not_cut(tmp_path: Path, length: int) -> None:
    writer, recorder = make(tmp_path)
    text = long_text("m", length)
    record_model(recorder, [user(text)])
    record_tool(recorder, text)
    writer.close()

    model, tool = records(tmp_path / "s.jsonl")
    assert new_contents(model) == [text]
    assert tool["result"] == text
    assert model.get("full_text", []) == []
    assert tool.get("full_text", []) == []
    assert full_files(tmp_path) == {}


@pytest.mark.parametrize(
    "text",
    [long_text("r", 4001), long_text("big", 25_000), "é漢🙂" * 1500],
    ids=["4001", "25000", "non-ascii-4500"],
)
def test_long_tool_result_is_cut_and_kept_in_full(tmp_path: Path, text: str) -> None:
    writer, recorder = make(tmp_path)
    record_tool(recorder, text)
    [record] = records(tmp_path / "s.jsonl")
    writer.close()

    assert record["result"] == text[:4000]  # characters, not bytes
    assert record["result_chars"] == len(text)
    assert record["full_text"] == [sha(text)]
    assert full_files(tmp_path) == {f"{sha(text)}.txt": text.encode("utf-8")}
    [row] = recorder.drain()[1]
    assert row.result_chars == len(text)


def test_long_message_and_reply_contents_are_cut(tmp_path: Path) -> None:
    writer, recorder = make(tmp_path)
    first = long_text("sys", 5000)
    second = long_text("usr", 6000)
    answer = long_text("ans", 4500)
    recorder.model_call(
        phase="answer",
        step=0,
        model="m",
        messages=[system(first), user("short"), user(second)],
        tools=[],
        reply=model_reply(answer),
    )
    [record] = records(tmp_path / "s.jsonl")
    writer.close()

    assert new_contents(record) == [first[:4000], "short", second[:4000]]
    assert reply_message(record)["content"] == answer[:4000]
    assert set(record["full_text"]) == {sha(first), sha(second), sha(answer)}
    assert full_files(tmp_path) == {
        f"{sha(text)}.txt": text.encode("utf-8") for text in (first, second, answer)
    }


def test_identical_long_text_is_stored_once(tmp_path: Path) -> None:
    text = long_text("same", 9000)
    for stream in ("one", "two"):
        writer, recorder = make(tmp_path, stream)
        record_tool(recorder, text, 0)
        record_tool(recorder, text, 1)
        record_model(recorder, [tool_message(text, "c0"), tool_message(text, "c1")], 2)
        writer.close()

    assert full_files(tmp_path) == {f"{sha(text)}.txt": text.encode("utf-8")}
    for stream in ("one", "two"):
        for record in records(tmp_path / f"{stream}.jsonl"):
            assert set(record["full_text"]) == {sha(text)}


def test_concurrent_recorders_share_the_full_text_files(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path)
    texts = [long_text(f"t{index}-", 30_000) for index in range(4)]
    workers = 8
    start = Barrier(workers)

    def work(worker: int) -> None:
        recorder = Recorder(writer, "shared", {"worker": worker})
        start.wait()
        for step, text in enumerate(texts):
            record_tool(recorder, text, step)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, range(workers)))
    writer.close()

    logged = records(tmp_path / "shared.jsonl")
    assert len(logged) == workers * len(texts)
    for record in logged:
        assert record["result"] == texts[record["step"]][:4000]
        assert record["full_text"] == [sha(texts[record["step"]])]
    assert full_files(tmp_path) == {f"{sha(text)}.txt": text.encode("utf-8") for text in texts}


# drain


def test_drain_of_a_new_recorder_is_empty(tmp_path: Path) -> None:
    writer, recorder = make(tmp_path)

    assert recorder.drain() == ([], [])
    writer.close()


def test_drain_returns_the_rows_in_order_and_clears_them(tmp_path: Path) -> None:
    writer, recorder = make(tmp_path)
    tools = [tool_spec()]
    first = [system("sys"), user("q")]
    second = [*first, assistant("a")]
    for step, (messages, model, reply) in enumerate(
        [
            (first, "model-a", model_reply()),
            (
                second,
                "model-b",
                model_reply(
                    tokens_in=900,
                    tokens_out=77,
                    latency_ms=1500.5,
                    finish_reason="length",
                    usage_estimated=True,
                ),
            ),
        ]
    ):
        recorder.model_call(
            phase="tta",
            step=step,
            model=model,
            messages=messages,
            tools=tools,
            reply=reply,
        )
    long_arg = "w" * 10_000
    recorder.tool_call(
        phase="tta",
        step=2,
        call=ToolCall(id="c", name="write", args={"text": long_arg}),
        result=ToolResult(content="y" * 8000, duration_ms=3.0),
    )

    model_rows, tool_rows = recorder.drain()

    assert model_rows == [
        ModelCallRow(
            phase="tta",
            step=0,
            model="model-a",
            prompt_sha256=prompt_sha256(first, tools),
            tokens_in=11,
            tokens_out=3,
            latency_ms=12.5,
            finish_reason="stop",
            usage_estimated=False,
        ),
        ModelCallRow(
            phase="tta",
            step=1,
            model="model-b",
            prompt_sha256=prompt_sha256(second, tools),
            tokens_in=900,
            tokens_out=77,
            latency_ms=1500.5,
            finish_reason="length",
            usage_estimated=True,
        ),
    ]
    assert tool_rows == [
        ToolCallRow(
            phase="tta",
            step=2,
            tool="write",
            args={"text": long_arg},
            result_chars=8000,
            duration_ms=3.0,
            is_error=False,
            source_ids=None,
        )
    ]
    assert recorder.drain() == ([], [])

    record_model(recorder, [*second, user("next")], 3)
    later_models, later_tools = recorder.drain()
    assert [row.step for row in later_models] == [3]
    assert later_tools == []
    writer.close()
    # Draining does not make the recorder forget what it has logged.
    assert new_contents(records(tmp_path / "s.jsonl")[-1]) == ["next"]


def test_recorders_drain_only_their_own_rows(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path)
    first = Recorder(writer, "s", {})
    second = Recorder(writer, "s", {})
    record_tool(first, "a", 1)
    record_tool(second, "b", 2)

    assert [row.step for row in first.drain()[1]] == [1]
    assert [row.step for row in second.drain()[1]] == [2]
    writer.close()


# prompt_sha256


def sample_prompt() -> tuple[list[Message], list[ToolSpec]]:
    call = ToolCall(id="c1", name="search", args={"query": "café", "k": 2})
    messages = [system("sys é 漢"), assistant("", call), tool_message("hit", "c1")]
    return messages, [tool_spec(type="object", required=["query"]), tool_spec("read")]


def test_prompt_hash_is_a_sha256_of_the_value() -> None:
    digest = prompt_sha256(*sample_prompt())

    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")
    assert prompt_sha256(*sample_prompt()) == digest


def test_prompt_hash_ignores_key_order() -> None:
    def build(args: dict[str, Any], parameters: dict[str, Any]) -> str:
        call = ToolCall(id="1", name="n", args=args)
        spec = ToolSpec(name="n", description="d", parameters=parameters)
        return prompt_sha256([assistant("", call)], [spec])

    one = build({"a": 1, "b": {"c": 2, "d": 3}}, {"x": 1, "y": 2})
    two = build({"b": {"d": 3, "c": 2}, "a": 1}, {"y": 2, "x": 1})

    assert one == two


def test_prompt_hash_changes_with_any_input() -> None:
    call = ToolCall(id="c1", name="search", args={"k": 1})
    base = [system("sys"), assistant("", call), tool_message("hit", "c1")]
    tools = [tool_spec(type="object")]
    variants: list[tuple[list[Message], list[ToolSpec]]] = [
        (base, tools),
        ([system("sys."), *base[1:]], tools),
        ([user("sys"), *base[1:]], tools),
        (base[::-1], tools),
        (base[:2], tools),
        ([base[0], assistant("", ToolCall(id="c1", name="search", args={"k": 2})), base[2]], tools),
        ([*base[:2], tool_message("hit", "c2")], tools),
        (base, []),
        (base, [tool_spec("read", type="object")]),
        (base, [tool_spec(type="string")]),
        ([], []),
    ]

    digests = [prompt_sha256(messages, specs) for messages, specs in variants]

    assert len(set(digests)) == len(variants)


@pytest.mark.parametrize("hash_seed", ["1", "2"])
def test_prompt_hash_is_equal_in_another_process(hash_seed: str) -> None:
    messages, tools = sample_prompt()
    script = (
        "import json, sys\n"
        "from memh.schema import Message, ToolSpec\n"
        "from memh.trace import prompt_sha256\n"
        "data = json.load(sys.stdin)\n"
        "messages = [Message.model_validate(m) for m in data['messages']]\n"
        "tools = [ToolSpec.model_validate(t) for t in data['tools']]\n"
        "print(prompt_sha256(messages, tools))\n"
    )
    data = {
        "messages": [message.model_dump() for message in messages],
        "tools": [tool.model_dump() for tool in tools],
    }
    env = os.environ | {
        "PYTHONHASHSEED": hash_seed,
        "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
    }

    done = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )

    assert done.stdout.strip() == prompt_sha256(messages, tools)


# trace_path and exam_tool_calls


def calls_of(traces_dir: Path, stream: str, probe_id: str, repeat: int) -> list[dict[str, Any]]:
    """Return the records of the tool calls of one exam attempt."""
    from memh.trace import exam_tool_calls

    return exam_tool_calls(traces_dir, stream).get((probe_id, repeat), [])


@pytest.mark.parametrize(
    "stream", ["inst-1__folder-raw", "lme/q1__folder", "a b:c__zulu-mem", "../x__y"]
)
def test_trace_path_is_the_file_of_the_writer(tmp_path: Path, stream: str) -> None:
    from memh.trace import trace_path

    traces = tmp_path / "traces"
    TraceWriter(traces).write(stream, {"n": 1})

    [written] = traces.iterdir()
    assert trace_path(traces, stream) == written


def test_tool_calls_are_those_of_the_last_try_of_one_exam_attempt(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path)
    stream = "lme/i1__folder-raw"

    def recorder(**context: Any) -> Recorder:
        return Recorder(writer, stream, context)

    def model(one: Recorder, step: int, phase: str = "answer") -> None:
        one.model_call(
            phase=phase,  # type: ignore[arg-type]
            step=step,
            model="m",
            messages=[user("q")],
            tools=[],
            reply=model_reply(),
        )

    def tool(one: Recorder, step: int, name: str, phase: str = "answer") -> None:
        one.tool_call(
            phase=phase,  # type: ignore[arg-type]
            step=step,
            call=ToolCall(id=f"c{step}", name=name, args={"of": name}),
            result=ToolResult(content=f"{name} said", is_error=name.endswith("bad")),
        )

    def attempt(names: list[str], phase: str = "answer", **context: Any) -> None:
        one = recorder(**context)
        for step, name in enumerate(names, start=1):
            model(one, step, phase)
            tool(one, step, name, phase)

    attempt(["internalize"], "internalize", source_id="src-0001")
    attempt(["stale", "stale2", "stale3"], probe_id="p", repeat=0)
    attempt(["repeat-one"], probe_id="p", repeat=1)
    names = [f"t{i}" for i in range(11)] + ["last-bad"]
    attempt(names, probe_id="p", repeat=0)
    attempt(["tta"], "tta", probe_id="p", repeat=0, tta_offset=0)
    attempt(["env"], "env", probe_id="p", repeat=0)
    attempt(["other-probe"], probe_id="q", repeat=0)
    attempt(["internalize-later"], "internalize", source_id="src-0002")

    found = calls_of(tmp_path, stream, "p", 0)

    # All of them: the report, not this function, keeps the last few.
    assert [record["tool"] for record in found] == names
    assert found[0]["args"] == {"of": "t0"}
    assert (found[0]["result"], found[0]["is_error"]) == ("t0 said", False)
    assert found[-1]["is_error"] is True
    assert [r["tool"] for r in calls_of(tmp_path, stream, "p", 1)] == ["repeat-one"]
    assert [r["tool"] for r in calls_of(tmp_path, stream, "q", 0)] == ["other-probe"]
    assert calls_of(tmp_path, stream, "p", 7) == []
    assert calls_of(tmp_path, stream, "absent", 0) == []


def test_tool_calls_of_a_missing_file_are_none(tmp_path: Path) -> None:
    assert calls_of(tmp_path / "no-such-dir", "s", "p", 0) == []
    assert calls_of(tmp_path, "s", "p", 0) == []


@pytest.mark.parametrize(
    "broken", ["not JSON", "", '{"kind": "tool_call", "tool": "cu', "}{", "\x00\x00"]
)
def test_tool_calls_skip_a_broken_line(tmp_path: Path, broken: str) -> None:
    from memh.trace import trace_path

    writer, recorder = make(tmp_path)
    record_model(recorder, [user("q")], 1)
    record_tool(recorder, "first", 1)
    with trace_path(tmp_path, "s").open("a", encoding="utf-8") as file:
        file.write(broken + "\n")
    record_tool(recorder, "second", 1)
    with trace_path(tmp_path, "s").open("a", encoding="utf-8") as file:
        file.write(broken)
    writer.close()

    found = calls_of(tmp_path, "s", CONTEXT["probe_id"], CONTEXT["repeat"])

    assert [record["result"] for record in found] == ["first", "second"]


# A trace left behind by a run that was killed


@pytest.mark.parametrize(
    "cut",
    [
        '{"kind": "tool_call", "phase": "answer", "result": "cu',
        "{",
        # Longer than any buffer that reads only the start of a file.
        '{"kind": "model_call", "reply": "' + "x" * 100_000,
        # Killed between the record and its newline.
        '{"kind": "tool_call", "phase": "answer", "tool": "read"}',
    ],
    ids=["mid-string", "one-character", "long", "whole-record"],
)
def test_a_later_try_does_not_join_a_cut_off_line(tmp_path: Path, cut: str) -> None:
    from memh.trace import trace_path

    # "cut" and "cut-too" end in the cut-off line; the others must get no newline of their own.
    cut_streams = ["cut", "cut-too"]
    streams = [*cut_streams, "proper", "new", "empty"]
    for stream in (*cut_streams, "proper"):
        _, recorder = make(tmp_path, stream)
        record_model(recorder, [user("q")], 1)
        record_tool(recorder, "first try", 1)
    for stream in cut_streams:
        with trace_path(tmp_path, stream).open("a", encoding="utf-8") as file:
            file.write(cut)
    trace_path(tmp_path, "empty").touch()
    before = {
        stream: trace_path(tmp_path, stream).read_bytes()
        for stream in streams
        if trace_path(tmp_path, stream).exists()
    }

    writer = TraceWriter(tmp_path)  # one writer for all streams, as in a resumed run
    for stream in streams:
        later = Recorder(writer, stream, dict(CONTEXT))
        record_model(later, [user("q")], 1)
        record_tool(later, "second try", 1)
    writer.close()

    for stream in streams:
        found = calls_of(tmp_path, stream, CONTEXT["probe_id"], CONTEXT["repeat"])
        assert [record["result"] for record in found] == ["second try"], stream

        old = before.get(stream, b"")
        if stream in cut_streams:
            old += b"\n"  # ends the cut-off line, which stays as it was
        data = trace_path(tmp_path, stream).read_bytes()
        assert data.startswith(old), stream
        appended = data[len(old) :].decode("utf-8")
        assert appended.endswith("\n"), stream
        # A blank line, before or between the new records, would not parse.
        written = [json.loads(line) for line in appended[:-1].split("\n")]
        assert [record["kind"] for record in written] == ["model_call", "tool_call"], stream


def test_the_time_of_a_record_can_be_given(tmp_path: Path) -> None:
    assert "now" in inspect.signature(Recorder).parameters
    clock = [datetime(2031, 5, 6, 7, 8, 9, 123456, tzinfo=UTC)]
    writer = TraceWriter(tmp_path)
    recorder = Recorder(writer, "s", dict(CONTEXT), now=lambda: clock[0])

    record_model(recorder, [user("hello")])
    first = clock[0]
    clock[0] -= timedelta(days=4000, seconds=1)
    record_tool(recorder, "found")

    times = [datetime.fromisoformat(record["at"]) for record in records(tmp_path / "s.jsonl")]
    assert times == [first, clock[0]]

    # Without it, a record has the present time.
    plain = Recorder(writer, "plain", dict(CONTEXT))
    before = datetime.now(UTC)
    record_model(plain, [user("hello")])
    record_tool(plain, "found")
    after = datetime.now(UTC)
    for record in records(tmp_path / "plain.jsonl"):
        at = datetime.fromisoformat(record["at"])
        assert at.utcoffset() == timedelta(0)
        assert before <= at <= after
