"""Structured answer submission via the submit_answer tool."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from memh.schema import Answer, ToolSpec

SUBMIT_ANSWER: ToolSpec = ToolSpec(
    name="submit_answer",
    description="Submit the final structured answer.",
    parameters={
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["answered", "abstained", "conflict"],
            },
            "answer": {
                "type": "string",
            },
            "alternatives": {
                "type": "array",
                "items": {"type": "string"},
            },
            "citations": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "IDs of the sources the answer relies on, such as src-0001. "
                    "Give the ID only, not a file name or path."
                ),
            },
            "confidence": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
            },
        },
        "required": ["status", "answer", "citations", "confidence"],
        "additionalProperties": False,
    },
)


def parse_answer(args: dict[str, Any]) -> Answer:
    """Parse and validate a submit_answer tool-call payload.

    Raises ValueError naming the offending field on any validation failure.
    """
    # citations is required here, although Answer defaults it.
    errors = [] if "citations" in args else ["citations: field required"]

    try:
        answer = Answer.model_validate(args, strict=True)
    except ValidationError as exc:
        for err in exc.errors():
            location = ".".join(str(part) for part in err["loc"]) or "field"
            errors.append(f"{location}: {err['msg']}")
        raise ValueError("; ".join(errors)) from exc

    # Status-specific rules.
    if answer.status == "conflict" and len(answer.alternatives) < 2:
        errors.append("alternatives: list at least two competing values when status is 'conflict'")
    if answer.status == "answered" and not answer.answer.strip():
        errors.append("answer: must not be empty when status is 'answered'")

    if errors:
        raise ValueError("; ".join(errors))
    return answer


def to_answer(terminal_args: dict[str, Any] | None) -> tuple[Answer, bool]:
    """Convert terminal submission arguments to an Answer tuple.

    If *terminal_args* is None, returns an abstained answer with
    ``budget_exhausted=True``. Otherwise delegates to :func:`parse_answer`
    and returns ``(answer, False)``.
    """
    if terminal_args is None:
        return (
            Answer(
                status="abstained",
                answer="",
                alternatives=[],
                citations=[],
                confidence=0.0,
            ),
            True,
        )
    return (parse_answer(terminal_args), False)
