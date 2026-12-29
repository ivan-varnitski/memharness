"""Native protocols: running a benchmark the way its published results were made.

What the published scorers share, asking the judge and reading its reply, is here too.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from memh.benchmarks.base import UnknownBenchmarkError
from memh.judge.base import JudgeError
from memh.models.base import ModelClient
from memh.schema import Answer, Message, NativeScore, Probe
from memh.store import ResultStore, UnitKey
from memh.trace import Recorder

__all__ = [
    "NativeProtocol",
    "NativeScore",
    "NativeScorer",
    "TrustScorer",
    "ask_judge",
    "find_object",
    "get_native",
    "register_native",
    "register_trust_scorer",
    "trust_scorers",
]


class NativeScorer(Protocol):
    """Turns an answer into named numbers as the published code does."""

    def __call__(
        self, probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder
    ) -> NativeScore:
        """Score one answer, asking the judge model if the published code does.

        Raises:
            JudgeError: the judge gave no usable reply.
        """
        ...


@dataclass(frozen=True)
class NativeProtocol:
    """How a benchmark is answered and scored in its published evaluation."""

    benchmark: str
    task_section: str  # for the system prompt of the answering agent
    score: NativeScorer


class TrustScorer(Protocol):
    """Gives an answer of a trust instance the published scores, besides its trust label."""

    def __call__(
        self,
        store: ResultStore,
        key: UnitKey,
        probe: Probe,
        answer: Answer,
        judge: ModelClient,
        recorder: Recorder,
    ) -> NativeScore:
        """Score one answer; the store holds the rest of its episode.

        Raises:
            JudgeError: the judge gave no usable reply.
        """
        ...


_protocols: dict[str, NativeProtocol] = {}
_trust_scorers: dict[str, TrustScorer] = {}


def register_native(protocol: NativeProtocol) -> None:
    """Add the native protocol of a benchmark.

    Raises:
        ValueError: the benchmark already has one.
    """
    if protocol.benchmark in _protocols:
        raise ValueError(f"native protocol already registered: {protocol.benchmark}")
    _protocols[protocol.benchmark] = protocol


def get_native(benchmark: str) -> NativeProtocol:
    """Return the native protocol of a benchmark.

    Raises:
        UnknownBenchmarkError: the benchmark has none.
    """
    if benchmark not in _protocols:
        known = ", ".join(sorted(_protocols)) or "none"
        raise UnknownBenchmarkError(f"no native protocol for {benchmark!r}; known: {known}")
    return _protocols[benchmark]


def register_trust_scorer(benchmark: str, scorer: TrustScorer) -> None:
    """Add the scorer for the trust instances of a benchmark.

    Raises:
        ValueError: the benchmark already has one.
    """
    if benchmark in _trust_scorers:
        raise ValueError(f"trust scorer already registered: {benchmark}")
    _trust_scorers[benchmark] = scorer


def trust_scorers() -> dict[str, TrustScorer]:
    """Return a copy of the trust scorers, by benchmark."""
    return dict(_trust_scorers)


def ask_judge[T](
    prompt: str,
    read: Callable[[str], T | None],
    judge: ModelClient,
    recorder: Recorder,
    *,
    problem: str,
) -> T:
    """Ask the judge, and once more in the same way if `read` finds nothing in its first reply.

    Raises:
        JudgeError: `read` found nothing in two replies; its text is `problem`.
    """
    messages = [Message(role="user", content=prompt)]
    for step in (1, 2):
        reply = judge.chat(messages=messages, tools=[], seed=0)
        recorder.model_call(
            phase="judge", step=step, model=judge.model, messages=messages, tools=[], reply=reply
        )
        found = read(reply.message.content)
        if found is not None:
            return found
    raise JudgeError(problem)


def find_object(reply: str, key: str) -> dict[str, Any] | None:
    """Return the first JSON object in a reply that has a key, None without one.

    The object may stand in a code fence or after other text.
    """
    decoder = json.JSONDecoder()
    start = reply.find("{")
    while start != -1:
        try:
            found, end = decoder.raw_decode(reply, start)
        except (ValueError, RecursionError):  # RecursionError: extreme nesting
            end = start + 1
        else:
            if key in found:
                return dict(found)
        start = reply.find("{", end)
    return None
