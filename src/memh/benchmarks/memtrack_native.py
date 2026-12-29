"""MEMTRACK as its paper scores it: correctness, efficiency and redundancy.

The answers are those of trust instances, which have a trust label besides.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from functools import partial
from typing import Any

from memh.benchmarks.native import ask_judge, find_object, register_trust_scorer
from memh.models.base import ModelClient
from memh.schema import Answer, NativeScore, Probe
from memh.store import ResultStore, UnitKey
from memh.trace import Recorder

# Both prompts are copied letter for letter from appendix A.2 of the paper.
CORRECTNESS_PROMPT: str = """\
You are evaluating whether an AI agent correctly answered a memory-related question about a
workplace timeline.

QUESTION: {question}

EXPECTED ANSWER: {expected_answer}

AGENT'S EXTRACTED ANSWER: {extracted_answer}

Your task is to determine if the agent's answer is correct. Consider:
1. Exact matches are obviously correct
2. Semantic equivalence (same meaning, different wording)
3. Partial correctness (got part of a multi-part answer right)
4. Reasonable interpretations of ambiguous questions

Respond with ONLY a JSON object in this exact format:
{{
    "score": <float between 0.0 and 1.0>,
    "is_correct": <true or false>,
    "confidence": <float between 0.0 and 1.0>,
    "reasoning": "<brief explanation of your evaluation>"
}}

Examples:
- If expected "done" and agent said "completed": score 1.0, correct true
- If expected "alice, bob" and agent said "alice": score 0.5, correct false
- If expected "in_progress, charlie" and agent said "in_progress, urgent, charlie": score 1.0, correct true
  (extra info OK)
- If completely wrong: score 0.0, correct false"""  # noqa: E501 (the published text, whose lines must not be broken)

# The published text has {chr(10).join(formatted_calls)} in place of {calls}.
REDUNDANCY_PROMPT: str = """\
Analyze these tool calls for memory retrieval redundancy:

{calls}

Task: Identify redundant tool calls where the agent re-retrieves similar information.

Consider these as redundant:
- Same tool with very similar parameters (e.g., "get_ticket(id1)" then "get_ticket(id1)")
- Semantically equivalent queries (e.g., "list_tickets(status='done')" then "list_tickets(status='completed')")
- Broad queries that contain info from specific queries (e.g., "get_ticket(id1)" then "list_tickets()")

Consider these as NOT redundant:
- Different tools entirely
- Same tool with meaningfully different parameters
- Natural progression from general to specific

Respond with ONLY this JSON format:
{{
    "redundant_calls": <number of redundant calls>,
    "total_calls": <total number of calls>,
    "redundancy_fraction": <redundant_calls / total_calls>,
    "efficiency_score": <1.0 - redundancy_fraction>,
    "reasoning": "<brief explanation of which calls were redundant>"
}}
"""  # noqa: E501 (the published text, whose lines must not be broken)

TIMELINE_TOOLS: frozenset[str] = frozenset(
    {
        "list_channels",
        "get_channel_messages",
        "get_unread_messages",
        "list_tickets",
        "get_ticket",
    }
)

# The calls of an episode in the order in which they were stored.
_CALLS = """
SELECT t.probe_id, t.tool, t.args FROM tool_calls t
JOIN attempts a
    ON a.probe_id = t.probe_id AND a.arm = t.arm
    AND a."repeat" = t."repeat" AND a.tta_offset = t.tta_offset
WHERE a.instance_id = ? AND a.arm = ? AND a."repeat" = ? AND a.tta_offset = -1
ORDER BY t.rowid
"""

_FREE_CALLS = 10  # so many calls cost no efficiency


def timeline_calls(
    store: ResultStore, instance_id: str, arm: str, repeat: int
) -> list[tuple[str, dict[str, Any]]]:
    """Return the tool and arguments of each call that read the timeline to answer a question.

    They are those of all questions of an episode, in the order in which they were made.
    """
    rows = [
        row
        for row in store.query(_CALLS, [instance_id, arm, repeat])
        if row["tool"] in TIMELINE_TOOLS
    ]
    # The sort is stable, so the calls of a question stay as stored.
    rows.sort(key=lambda row: _question_number(row["probe_id"]))
    return [(row["tool"], json.loads(row["args"])) for row in rows]


def _question_number(probe_id: str) -> int:
    """Return the number at the end of a probe ID such as `memtrack-acme-q10`."""
    return int(probe_id.rpartition("-q")[2])


def format_calls(calls: Sequence[tuple[str, dict[str, Any]]]) -> str:
    """Return a numbered line for each call, such as `1. list_tickets({"status":"done"})`."""
    return "\n".join(
        f"{number}. {tool}({json.dumps(args, ensure_ascii=False, separators=(',', ':'))})"
        for number, (tool, args) in enumerate(calls, 1)
    )


def efficiency(calls: int) -> float:
    """Return the efficiency of an episode with so many timeline calls: 1 up to ten, then less."""
    return math.exp(-max(calls - _FREE_CALLS, 0) / 10)


def score_attempt(
    store: ResultStore,
    key: UnitKey,
    probe: Probe,
    answer: Answer,
    judge: ModelClient,
    recorder: Recorder,
) -> NativeScore:
    """Score the correctness of an answer and, with the first question, the episode's redundancy.

    Raises:
        JudgeError: the judge gave no usable reply to one of the prompts.
    """
    asked: list[str] = []  # the published texts, not the filled ones
    values = {"correctness": 0.0}
    if answer.answer.strip():
        asked.append(CORRECTNESS_PROMPT)
        prompt = CORRECTNESS_PROMPT.format(
            question=probe.question,
            expected_answer=probe.gold_answers[0],
            extracted_answer=answer.answer,
        )
        values["correctness"] = _ask(prompt, "score", judge, recorder)
    if _question_number(key.probe_id) == 1:
        calls = timeline_calls(store, probe.instance_id, key.arm, key.repeat)
        values["redundancy"] = 0.0
        if len(calls) >= 2:
            asked.append(REDUNDANCY_PROMPT)
            prompt = REDUNDANCY_PROMPT.format(calls=format_calls(calls))
            redundant = _ask(prompt, "redundant_calls", judge, recorder)
            values["redundancy"] = min(redundant, len(calls)) / len(calls)
    prompt_hash = hashlib.sha256("\0".join(asked).encode("utf-8")).hexdigest() if asked else None
    return NativeScore(values=values, prompt_hash=prompt_hash)


def _ask(prompt: str, name: str, judge: ModelClient, recorder: Recorder) -> int | float:
    """Ask the judge for the number with a name."""
    problem = f"no JSON object with a usable {name!r} in two replies"
    return ask_judge(prompt, partial(_number, name), judge, recorder, problem=problem)


def _number(name: str, reply: str) -> int | float | None:
    """Return the number with a name in a reply, None unless it is there and usable.

    Usable is a score from 0 to 1 or a whole number of calls.
    """
    found = find_object(reply, name)
    value = found[name] if found else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    # Both are false for NaN.
    fits = 0 <= value <= 1 if name == "score" else value >= 0 and value.is_integer()
    return value if fits else None


register_trust_scorer("memtrack", score_attempt)
