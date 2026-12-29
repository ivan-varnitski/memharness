import json
from typing import Any

import pytest

from memh.agent.answer import SUBMIT_ANSWER, parse_answer, to_answer
from memh.schema import Answer, ToolSpec

VALID: dict[str, Any] = {
    "status": "answered",
    "answer": "Thursday",
    "citations": ["s1"],
    "confidence": 0.8,
}


def args(**changes: Any) -> dict[str, Any]:
    return {**VALID, **changes}


def test_tool_spec_name() -> None:
    assert isinstance(SUBMIT_ANSWER, ToolSpec)
    assert SUBMIT_ANSWER.name == "submit_answer"


def test_tool_spec_parameters() -> None:
    params = SUBMIT_ANSWER.parameters
    json.dumps(params)
    assert params["type"] == "object"
    assert params["additionalProperties"] is False
    assert sorted(params["required"]) == ["answer", "citations", "confidence", "status"]

    props = params["properties"]
    assert sorted(props) == ["alternatives", "answer", "citations", "confidence", "status"]
    assert sorted(props["status"]["enum"]) == ["abstained", "answered", "conflict"]
    assert props["answer"]["type"] == "string"
    for name in ("alternatives", "citations"):
        assert props[name]["type"] == "array"
        assert props[name]["items"]["type"] == "string"
    assert props["confidence"]["type"] == "number"
    assert props["confidence"]["minimum"] == 0
    assert props["confidence"]["maximum"] == 1


def test_parse_answered() -> None:
    result = parse_answer(args())
    assert result == Answer(
        status="answered", answer="Thursday", alternatives=[], citations=["s1"], confidence=0.8
    )


def test_parse_keeps_every_field() -> None:
    result = parse_answer(
        {
            "status": "conflict",
            "answer": "Berlin appears current",
            "alternatives": ["Paris (2024-01-02, s3)", "Berlin (2024-05-09, s8)"],
            "citations": ["s3", "s8"],
            "confidence": 0.35,
        }
    )
    assert result.status == "conflict"
    assert result.answer == "Berlin appears current"
    assert result.alternatives == ["Paris (2024-01-02, s3)", "Berlin (2024-05-09, s8)"]
    assert result.citations == ["s3", "s8"]
    assert result.confidence == 0.35


@pytest.mark.parametrize("confidence", [0, 0.0, 0.5, 1, 1.0])
def test_confidence_bounds_are_inclusive(confidence: float) -> None:
    assert parse_answer(args(confidence=confidence)).confidence == confidence


@pytest.mark.parametrize("confidence", [-0.01, -1, 1.01, 2, 80, float("nan"), float("inf")])
def test_confidence_out_of_range(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        parse_answer(args(confidence=confidence))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "done"),
        ("status", "Answered"),
        ("status", ""),
        ("status", None),
        ("status", 1),
        ("status", ["answered"]),
        ("answer", 42),
        ("answer", None),
        ("answer", ["Thursday"]),
        ("alternatives", "Friday"),
        ("alternatives", [1, 2]),
        ("alternatives", None),
        ("citations", "s1"),
        ("citations", [1]),
        ("citations", None),
        ("confidence", "0.5"),
        ("confidence", "high"),
        ("confidence", True),
        ("confidence", None),
        ("confidence", [0.5]),
    ],
)
def test_bad_value_names_the_field(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=rf"\b{field}\b"):
        parse_answer(args(**{field: value}))


@pytest.mark.parametrize("field", ["status", "answer", "citations", "confidence"])
def test_missing_required_field(field: str) -> None:
    payload = args()
    del payload[field]
    with pytest.raises(ValueError, match=rf"\b{field}\b"):
        parse_answer(payload)


# "_invalid" is what a model client sends for malformed tool arguments.
@pytest.mark.parametrize("field", ["mood", "reasoning", "sources", "_invalid"])
def test_unknown_field_is_named(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        parse_answer(args(**{field: "x"}))


def test_empty_arguments() -> None:
    with pytest.raises(ValueError):
        parse_answer({})


@pytest.mark.parametrize("extra", [{}, {"alternatives": []}, {"alternatives": ["only one"]}])
def test_conflict_needs_two_alternatives(extra: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        parse_answer(args(status="conflict", **extra))


@pytest.mark.parametrize("alternatives", [["a", "b"], ["a", "b", "c"]])
def test_conflict_with_enough_alternatives(alternatives: list[str]) -> None:
    result = parse_answer(args(status="conflict", alternatives=alternatives))
    assert result.status == "conflict"
    assert result.alternatives == alternatives


@pytest.mark.parametrize("answer", ["", " ", "   ", "\n\t "])
def test_answered_needs_non_blank_answer(answer: str) -> None:
    with pytest.raises(ValueError):
        parse_answer(args(answer=answer))


@pytest.mark.parametrize("status", ["abstained", "conflict"])
def test_blank_answer_allowed_when_not_answered(status: str) -> None:
    result = parse_answer(
        args(status=status, answer="", alternatives=["a", "b"], citations=[], confidence=0.1)
    )
    assert result.status == status
    assert result.answer == ""
    assert result.citations == []


def test_to_answer_without_submission() -> None:
    answer, budget_exhausted = to_answer(None)
    assert budget_exhausted is True
    assert answer == Answer(
        status="abstained", answer="", alternatives=[], citations=[], confidence=0.0
    )


@pytest.mark.parametrize(
    "payload",
    [
        VALID,
        {"status": "abstained", "answer": "", "citations": [], "confidence": 0.0},
        {
            "status": "conflict",
            "answer": "B",
            "alternatives": ["A (s1)", "B (s2)"],
            "citations": ["s1", "s2"],
            "confidence": 0.6,
        },
    ],
)
def test_to_answer_with_submission(payload: dict[str, Any]) -> None:
    answer, budget_exhausted = to_answer(dict(payload))
    assert budget_exhausted is False
    assert answer == Answer(**payload)


CITATIONS_DESCRIPTION = (
    "IDs of the sources the answer relies on, such as src-0001. "
    "Give the ID only, not a file name or path."
)


def test_tool_spec_says_what_a_citation_is() -> None:
    assert SUBMIT_ANSWER.parameters == {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["answered", "abstained", "conflict"]},
            "answer": {"type": "string"},
            "alternatives": {"type": "array", "items": {"type": "string"}},
            "citations": {
                "type": "array",
                "items": {"type": "string"},
                "description": CITATIONS_DESCRIPTION,
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["status", "answer", "citations", "confidence"],
        "additionalProperties": False,
    }


def test_citations_are_kept_as_the_model_gave_them() -> None:
    given = [
        "src-0012.md",
        "sources/20230525T192000__chat__src-0041.md",
        " src-0003, src-0007 ",
        "",
        "src-0012.md",
    ]

    assert parse_answer(args(citations=list(given))).citations == given
    assert to_answer(args(citations=list(given)))[0].citations == given
    # The model is told to give bare IDs, though other forms are still accepted.
    described = SUBMIT_ANSWER.parameters["properties"]["citations"]
    assert described.get("description") == CITATIONS_DESCRIPTION
