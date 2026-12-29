"""JSONL trace of one attempt, and the rows the store saves with it."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from memh.models.base import ModelReply
from memh.schema import Message, Phase, ToolCall, ToolResult, ToolSpec
from memh.store import ModelCallRow, ToolCallRow

TRACE_RESULT_LIMIT = 4000

# Records of tool calls by the probe ID and the repeat of their attempt.
type ToolCallsByAttempt = dict[tuple[str, int], list[dict[str, Any]]]

_UNSAFE_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]")


def _encode(text: str) -> bytes:
    # A model or a tool may return a lone surrogate, which strict UTF-8 rejects.
    return text.encode("utf-8", errors="surrogatepass")


def _sha256(text: str) -> str:
    return hashlib.sha256(_encode(text)).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _file_name(stream: str) -> str:
    name = _UNSAFE_CHARACTERS.sub("_", stream)
    if name != stream:
        name = f"{name}-{_sha256(stream)[:8]}"
    return f"{name}.jsonl"


def trace_path(traces_dir: Path, stream: str) -> Path:
    """Return the path of the trace file of *stream*."""
    return traces_dir / _file_name(stream)


def exam_tool_calls(traces_dir: Path, stream: str) -> ToolCallsByAttempt:
    """Return the records of the tool calls of the last try of every exam attempt in a trace.

    A missing file has none, and a line that is no JSON object is skipped.
    """
    found: ToolCallsByAttempt = {}
    try:
        # A damaged byte must not hide the other lines.
        file = trace_path(traces_dir, stream).open(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return found
    with file:
        for line in file:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict) or record.get("phase") != "answer":
                continue
            attempt: tuple[Any, Any] = record.get("probe_id"), record.get("repeat")
            kind = record.get("kind")
            if kind == "model_call" and record.get("step") == 1:
                found[attempt] = []  # a new try, which replaces the one before
            elif kind == "tool_call" and attempt in found:
                found[attempt].append(record)
    return found


def prompt_sha256(messages: list[Message], tools: list[ToolSpec]) -> str:
    """Return the SHA-256 of the canonical JSON of *messages* and *tools*."""
    prompt = {
        "messages": [message.model_dump() for message in messages],
        "tools": [tool.model_dump() for tool in tools],
    }
    return _sha256(_canonical_json(prompt))


class TraceWriter:
    """Appends trace records to one JSONL file per stream. Safe to share between threads."""

    def __init__(self, traces_dir: Path) -> None:
        traces_dir.mkdir(parents=True, exist_ok=True)
        self._traces_dir = traces_dir
        self._lock = threading.Lock()

    def write(self, stream: str, record: dict[str, Any]) -> None:
        """Append *record* as one line to the file of *stream*."""
        line = _encode(json.dumps(record) + "\n")
        path = trace_path(self._traces_dir, stream)
        with self._lock, path.open("a+b") as file:
            if file.seek(0, os.SEEK_END) > 0:
                file.seek(-1, os.SEEK_END)
                if file.read(1) != b"\n":
                    # A killed run left a cut-off line, which this record must not join.
                    line = b"\n" + line
            file.write(line)

    def close(self) -> None:
        """Do nothing: no file stays open between writes."""

    def _store_full(self, text: str) -> str:
        """Save *text* under `full/`, once, and return its SHA-256."""
        digest = _sha256(text)
        full_dir = self._traces_dir / "full"
        path = full_dir / f"{digest}.txt"
        with self._lock:
            if not path.exists():
                full_dir.mkdir(exist_ok=True)
                # Renamed into place so that an interrupted write leaves no partial file.
                partial = path.with_suffix(".tmp")
                partial.write_bytes(_encode(text))
                partial.replace(path)
        return digest


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Recorder:
    """Traces the model and tool calls of one attempt and collects their rows."""

    def __init__(
        self,
        writer: TraceWriter,
        stream: str,
        context: dict[str, Any],
        *,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._now = now
        self._writer = writer
        self._stream = stream
        self._context = dict(context)
        # Canonical JSON of each logged message: a snapshot that later mutation cannot change.
        self._logged: list[str] = []
        self._model_rows: list[ModelCallRow] = []
        self._tool_rows: list[ToolCallRow] = []

    def model_call(
        self,
        *,
        phase: Phase,
        step: int,
        model: str,
        messages: list[Message],
        tools: list[ToolSpec],
        reply: ModelReply,
    ) -> None:
        """Trace one model call, logging only the messages not logged before."""
        row = ModelCallRow(
            phase=phase,
            step=step,
            model=model,
            prompt_sha256=prompt_sha256(messages, tools),
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            latency_ms=reply.latency_ms,
            finish_reason=reply.finish_reason,
            usage_estimated=reply.usage_estimated,
        )
        current = [_canonical_json(message.model_dump()) for message in messages]
        logged = len(self._logged)
        # A shorter list gives a shorter slice, so it also counts as a reset.
        start = logged if current[:logged] == self._logged else 0

        full_text: list[str] = []
        fields = row.model_dump(exclude={"phase", "step"})
        fields["new_messages"] = [
            self._cut_message(message, full_text) for message in messages[start:]
        ]
        fields["reply"] = self._cut_message(reply.message, full_text)
        self._write("model_call", phase, step, fields, full_text)

        self._logged = current
        self._model_rows.append(row)

    def tool_call(self, *, phase: Phase, step: int, call: ToolCall, result: ToolResult) -> None:
        """Trace one tool call and its result."""
        row = ToolCallRow(
            phase=phase,
            step=step,
            tool=call.name,
            args=call.args,
            result_chars=len(result.content),
            duration_ms=result.duration_ms,
            is_error=result.is_error,
            source_ids=result.source_ids,
        )
        full_text: list[str] = []
        fields = row.model_dump(exclude={"phase", "step"})
        fields["call_id"] = call.id
        fields["result"] = self._cut(result.content, full_text)
        self._write("tool_call", phase, step, fields, full_text)

        self._tool_rows.append(row)

    def set_context(self, **fields: Any) -> None:
        """Update the context dict that is merged into every trace record written after this."""
        self._context.update(fields)

    def drain(self) -> tuple[list[ModelCallRow], list[ToolCallRow]]:
        """Return the rows collected since the last drain and clear them."""
        rows = self._model_rows, self._tool_rows
        self._model_rows, self._tool_rows = [], []
        return rows

    def _cut(self, text: str, full_text: list[str]) -> str:
        """Cut *text* to the trace limit, saving the whole of it and noting its hash."""
        if len(text) <= TRACE_RESULT_LIMIT:
            return text
        digest = self._writer._store_full(text)
        if digest not in full_text:
            full_text.append(digest)
        return text[:TRACE_RESULT_LIMIT]

    def _cut_message(self, message: Message, full_text: list[str]) -> dict[str, Any]:
        return message.model_dump() | {"content": self._cut(message.content, full_text)}

    def _write(
        self,
        kind: str,
        phase: Phase,
        step: int,
        fields: dict[str, Any],
        full_text: list[str],
    ) -> None:
        record = self._context | {
            "kind": kind,
            "phase": phase,
            "step": step,
            "at": self._now().astimezone(UTC).isoformat(),
        }
        record |= fields
        if full_text:
            record["full_text"] = full_text
        self._writer.write(self._stream, record)
