"""Scripted fake model for testing."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from memh.models.base import ModelReply
from memh.schema import Message, ToolCall, ToolSpec, estimate_tokens


@dataclass(frozen=True)
class FakeCall:
    """Record of a single call to `FakeModel.chat`."""

    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    seed: int
    max_tokens: int | None


def say(text: str) -> Message:
    """Return an assistant message with `text` as content and no tool calls."""
    return Message(role="assistant", content=text)


def use(*calls: tuple[str, dict[str, Any]]) -> Message:
    """Return an assistant message making the given `(name, args)` tool calls."""
    tool_calls = [
        ToolCall(id=f"call-{i}", name=name, args=args)
        for i, (name, args) in enumerate(calls, start=1)
    ]
    return Message(role="assistant", content="", tool_calls=tool_calls)


def _replay(script: Sequence[Message | Exception]) -> Callable[[list[Message]], Message]:
    """Turn a script into a thread-safe callable that uses each entry once."""
    items = list(script)
    remaining = iter(items)
    lock = threading.Lock()

    def answer(messages: list[Message]) -> Message:
        with lock:
            item = next(remaining, None)
        if item is None:
            raise AssertionError(f"script exhausted: it had {len(items)} replies")
        if isinstance(item, Exception):
            raise item
        return item

    return answer


class FakeModel:
    """A `ModelClient` that replies from a script or a callable."""

    def __init__(
        self,
        script: Sequence[Message | Exception] | Callable[[list[Message]], Message],
        model: str = "fake",
    ) -> None:
        self.model = model
        self.calls: list[FakeCall] = []
        self._answer = _replay(script) if isinstance(script, Sequence) else script

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        seed: int,
        max_tokens: int | None = None,
    ) -> ModelReply:
        """Record the call, then return the next scripted reply or raise its exception."""
        self.calls.append(FakeCall(tuple(messages), tuple(tools), seed, max_tokens))
        message = self._answer(messages)
        return ModelReply(
            message=message,
            tokens_in=sum(estimate_tokens(m.content) for m in messages),
            tokens_out=estimate_tokens(message.content),
            latency_ms=0.0,
            finish_reason="tool_calls" if message.tool_calls else "stop",
        )
