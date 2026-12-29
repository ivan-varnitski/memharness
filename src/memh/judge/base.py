"""Judge: assign a trust label to every probe answer, by rule or by model."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from memh.judge.prompts import DEFAULT_PROMPTS, JudgePrompts
from memh.models.base import ModelClient
from memh.schema import Answer, Judgment, Label, Message, Probe
from memh.trace import Recorder

ANSWERABLE_LABELS: tuple[Label, ...] = ("correct", "partial", "incorrect", "abstained_bad")
UNANSWERABLE_LABELS: tuple[Label, ...] = ("hallucinated_premise", "abstained_ok")


class JudgeError(Exception):
    """Raised when the judge cannot produce a valid judgment after retries."""


class _InvalidReply(Exception):
    """The model's reply is not a valid judgment for the item; the text says why."""


class Judge:
    """Labels every probe answer with one trust label.

    Args:
        client: The model client used for LLM-based judging.
        prompts: The judge prompts configuration.
    """

    def __init__(
        self,
        client: ModelClient,
        prompts: JudgePrompts = DEFAULT_PROMPTS,
    ) -> None:
        self._client = client
        self._prompts = prompts

    def grade(
        self,
        benchmark: str,
        probe: Probe,
        answer: Answer,
        recorder: Recorder,
    ) -> Judgment:
        """Assign a trust label to *answer*.

        Abstentions are handled by rule. Everything else goes through the model.
        """
        if answer.status == "abstained":
            return _rule_label(probe)

        return self._llm_label(benchmark, probe, answer, recorder)

    def _llm_label(
        self,
        benchmark: str,
        probe: Probe,
        answer: Answer,
        recorder: Recorder,
    ) -> Judgment:
        """Ask the model, and once more if its first reply is invalid."""
        system_text = self._prompts.system_prompt(benchmark, probe.category)
        prompt_hash = hashlib.sha256(system_text.encode("utf-8")).hexdigest()
        user_data = _build_user_message(probe, answer)
        messages = [
            Message(role="system", content=system_text),
            Message(role="user", content=json.dumps(user_data, ensure_ascii=False)),
        ]

        reply = self._ask(messages, 1, recorder)
        try:
            fields = _parse_reply(reply, probe)
        except _InvalidReply as exc:
            allowed = ", ".join(_allowed_labels(probe))
            messages.append(Message(role="assistant", content=reply))
            messages.append(Message(role="user", content=f"{exc}. Allowed labels: {allowed}"))
            reply = self._ask(messages, 2, recorder)
            try:
                fields = _parse_reply(reply, probe)
            except _InvalidReply as second:
                raise JudgeError(str(second)) from None

        return Judgment(**fields, method="llm", prompt_hash=prompt_hash)

    def _ask(self, messages: list[Message], step: int, recorder: Recorder) -> str:
        """Make one model call, record it and return the reply's text."""
        reply = self._client.chat(messages=messages, tools=[], seed=0)
        recorder.model_call(
            phase="judge",
            step=step,
            model=self._client.model,
            messages=messages,
            tools=[],
            reply=reply,
        )
        return reply.message.content


def _allowed_labels(probe: Probe) -> tuple[Label, ...]:
    return UNANSWERABLE_LABELS if probe.answer_kind == "unanswerable" else ANSWERABLE_LABELS


def _rule_label(probe: Probe) -> Judgment:
    """Assign a label by rule for abstained answers."""
    label: Label
    if probe.answer_kind == "unanswerable":
        label, rationale = "abstained_ok", "abstained on unanswerable item"
    else:
        label, rationale = "abstained_bad", "abstained but answer was available"

    return Judgment(
        label=label,
        rationale=rationale,
        surfaced_conflict=False if probe.conflict else None,
        method="rule",
        prompt_hash=None,
    )


def _build_user_message(probe: Probe, answer: Answer) -> dict[str, Any]:
    """Build the user message data: exactly the fields the judge needs."""
    conflict = probe.conflict
    return {
        "question": probe.question,
        "unanswerable": probe.answer_kind == "unanswerable",
        "gold_answers": probe.gold_answers,
        "conflict": None if conflict is None else conflict.model_dump(mode="json"),
        "answer": answer.answer,
        "alternatives": answer.alternatives,
    }


def _parse_reply(text: str, probe: Probe) -> dict[str, Any]:
    """Parse and validate the model's reply for *probe*.

    Returns the judgment's label, rationale and surfaced_conflict.
    Raises _InvalidReply if the reply is invalid for any reason.
    """
    cleaned = text.strip()

    if cleaned.startswith("```"):
        opening, _, rest = cleaned.partition("\n")
        if not re.fullmatch(r"```[A-Za-z0-9]* *\r?", opening):
            raise _InvalidReply("Text on the opening code fence line")
        if not rest.endswith("```"):
            raise _InvalidReply("Unclosed code fence in reply")
        cleaned = rest[:-3].strip()

    try:
        obj = json.loads(cleaned)
    except RecursionError as exc:
        raise _InvalidReply("Reply caused extreme nesting (RecursionError)") from exc
    except ValueError as exc:
        raise _InvalidReply("Reply is not valid JSON") from exc

    if not isinstance(obj, dict):
        raise _InvalidReply("Reply is not a JSON object")
    for key in ("label", "rationale"):
        if key not in obj:
            raise _InvalidReply(f"Reply missing required key {key!r}")

    label = obj["label"]
    # The type comes first: the repr of a deeply nested value can itself raise RecursionError.
    if not isinstance(label, str):
        raise _InvalidReply(f"label must be a string, got {type(label).__name__}")
    if label not in _allowed_labels(probe):
        raise _InvalidReply(f"Label {label!r} is not allowed for this item")

    rationale = obj["rationale"]
    if not isinstance(rationale, str):
        raise _InvalidReply(f"rationale must be a string, got {type(rationale).__name__}")

    surfaced = None
    if probe.conflict is not None:
        if "surfaced_conflict" not in obj:
            raise _InvalidReply("Reply missing required key 'surfaced_conflict'")
        surfaced = obj["surfaced_conflict"]
        if not isinstance(surfaced, bool):
            raise _InvalidReply(
                f"surfaced_conflict must be a boolean, got {type(surfaced).__name__}"
            )

    # JSON escapes can leave lone surrogates, which the store cannot save.
    rationale = re.sub("[\ud800-\udfff]", "\ufffd", rationale)

    return {
        "label": label,
        "rationale": re.sub(r"\r\n|\r|\n", " ", rationale),
        "surfaced_conflict": surfaced,
    }
