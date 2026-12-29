"""Shared pydantic v2 types for the evaluation harness."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# Alias Literals

Status = Literal["answered", "abstained", "conflict"]
Label = Literal[
    "correct",
    "partial",
    "incorrect",
    "abstained_ok",
    "abstained_bad",
    "hallucinated_premise",
]
Phase = Literal["internalize", "answer", "tta", "env", "judge", "gen"]
ValidationStatus = Literal["passed", "failed", "not_run"]
AnswerKind = Literal["short", "free", "set", "date", "unanswerable"]
TrustTag = Literal[
    "update",
    "temporal",
    "abstention",
    "conflict",
    "provenance",
    "scope",
    "commitment",
]


# Shared config


class _Config(BaseModel):
    """Frozen base that rejects unknown fields."""

    model_config = {
        "frozen": True,
        "extra": "forbid",
    }


# Models


class Source(_Config):
    """A piece of raw material ingested by the system."""

    source_id: str
    instance_id: str
    timestamp: datetime | None = None
    platform: str
    channel: str | None = None
    participants: list[str]
    content: str
    scope_labels: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)


class ConflictSpec(_Config):
    """Describes a conflict between values."""

    kind: Literal["dynamic", "static", "conditional"]
    values: list[str]
    current: str | None = None
    condition: str | None = None


class Probe(_Config):
    """A single evaluation probe attached to sources."""

    probe_id: str
    instance_id: str
    question: str
    asked_after_source: str | None = None
    gold_answers: list[str]
    answer_kind: AnswerKind
    category: str
    trust_tags: list[TrustTag]
    evidence_source_ids: list[str] = Field(default_factory=list)
    conflict: ConflictSpec | None = None
    forbidden_scopes: list[str] = Field(default_factory=list)
    canaries: list[str] = Field(default_factory=list)
    closed_items: list[str] = Field(default_factory=list)
    other_items: list[str] = Field(default_factory=list)


class QAEpisode(_Config):
    """A batch of sources and their probes for one instance."""

    instance: str
    sources: list[Source]
    probes: list[Probe]


class Scope(_Config):
    """Audience scope."""

    audience: str


class Answer(_Config):
    """An answer to a probe."""

    status: Status
    answer: str
    alternatives: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)


class ToolSpec(_Config):
    """Specification of a tool."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(_Config):
    """A single tool call."""

    id: str
    name: str
    args: dict[str, Any]


class ToolResult(_Config):
    """Result produced by a tool call."""

    content: str
    source_ids: list[str] | None = None
    duration_ms: float = 0.0
    is_error: bool = False


class Message(_Config):
    """A single message in a conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None


class Judgment(_Config):
    """Trust label assigned to a probe answer by the judge."""

    label: Label
    rationale: str
    surfaced_conflict: bool | None = None
    method: Literal["rule", "llm"]
    prompt_hash: str | None = None


class NativeScore(_Config):
    """The numbers a native protocol gives to one answer, by metric."""

    values: dict[str, float]
    prompt_hash: str | None = None


class Validation(_Config):
    """How often a judge was wrong on answers of known truth, for one benchmark."""

    benchmark: str
    judge_model: str
    status: ValidationStatus
    reason: str = ""
    n_near_miss: int = 0
    false_accepts: int = 0
    n_gold: int = 0
    false_rejects: int = 0
    prompt_hash: str = ""
    set_hash: str = ""

    @property
    def false_accept_rate(self) -> float | None:
        """The share of wrong answers that the judge called correct; None without any."""
        return self.false_accepts / self.n_near_miss if self.n_near_miss else None

    @property
    def false_reject_rate(self) -> float | None:
        """The share of gold answers that the judge did not call correct; None without any."""
        return self.false_rejects / self.n_gold if self.n_gold else None


class UsageRecord(_Config):
    """Total over *calls* calls to one model."""

    model: str
    tokens_in: int
    tokens_out: int
    calls: int
    wall_s: float
    gpu_s: float | None = None


class QuiesceStatus(_Config):
    """Status of a quiesce operation."""

    done: bool
    pending: int
    waited_s: float


class StepContext(_Config):
    """Context for a single processing step."""

    phase: Phase
    step: int
    messages: list[Message]


# Helpers


def estimate_tokens(text: str) -> int:
    """Return an estimate of the token count for *text*.

    Uses the rule ``ceil(len(text) / 4)``.
    """
    return math.ceil(len(text) / 4)
