"""Model client interface."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict

from memh.schema import Message, ToolSpec


class ModelError(Exception):
    """Raised when a model operation fails."""


class ModelReply(BaseModel):
    """Immutable reply from a model call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message: Message
    tokens_in: int
    tokens_out: int
    latency_ms: float
    finish_reason: str
    usage_estimated: bool = False


class ModelClient(Protocol):
    """Protocol that every model client must implement."""

    model: str

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        seed: int,
        max_tokens: int | None = None,
    ) -> ModelReply:
        """Send the conversation and tool specs to the model and return its reply."""
        ...
