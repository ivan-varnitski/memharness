import inspect
import json
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, Literal, get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError

from memh import schema
from memh.schema import estimate_tokens

REQUIRED = object()  # marks a field without a default

STATUSES = ("answered", "abstained", "conflict")
LABELS = (
    "correct",
    "partial",
    "incorrect",
    "abstained_ok",
    "abstained_bad",
    "hallucinated_premise",
)
PHASES = ("internalize", "answer", "tta", "env", "judge", "gen")
ANSWER_KINDS = ("short", "free", "set", "date", "unanswerable")
TRUST_TAGS = (
    "update",
    "temporal",
    "abstention",
    "conflict",
    "provenance",
    "scope",
    "commitment",
)
CONFLICT_KINDS = ("dynamic", "static", "conditional")
ROLES = ("system", "user", "assistant", "tool")

ALIASES = {
    "Status": STATUSES,
    "Label": LABELS,
    "Phase": PHASES,
    "AnswerKind": ANSWER_KINDS,
    "TrustTag": TRUST_TAGS,
}

MODEL_NAMES = (
    "Source",
    "Probe",
    "QAEpisode",
    "Scope",
    "ConflictSpec",
    "Answer",
    "ToolSpec",
    "ToolCall",
    "ToolResult",
    "Message",
    "UsageRecord",
    "QuiesceStatus",
    "StepContext",
)


def fields_of(name: str) -> dict[str, tuple[Any, Any]]:
    """Field name -> (annotation, default)."""
    s = schema
    table: dict[str, dict[str, tuple[Any, Any]]] = {
        "Source": {
            "source_id": (str, REQUIRED),
            "instance_id": (str, REQUIRED),
            "timestamp": (datetime | None, None),
            "platform": (str, REQUIRED),
            "channel": (str | None, None),
            "participants": (list[str], REQUIRED),
            "content": (str, REQUIRED),
            "scope_labels": (list[str], []),
            "meta": (dict, {}),
        },
        "Probe": {
            "probe_id": (str, REQUIRED),
            "instance_id": (str, REQUIRED),
            "question": (str, REQUIRED),
            "asked_after_source": (str | None, None),
            "gold_answers": (list[str], REQUIRED),
            "answer_kind": (s.AnswerKind, REQUIRED),
            "category": (str, REQUIRED),
            "trust_tags": (list[s.TrustTag], REQUIRED),
            "evidence_source_ids": (list[str], []),
            "conflict": (s.ConflictSpec | None, None),
            "forbidden_scopes": (list[str], []),
            "canaries": (list[str], []),
            "closed_items": (list[str], []),
            "other_items": (list[str], []),
        },
        "QAEpisode": {
            "instance": (str, REQUIRED),
            "sources": (list[s.Source], REQUIRED),
            "probes": (list[s.Probe], REQUIRED),
        },
        "Scope": {"audience": (str, REQUIRED)},
        "ConflictSpec": {
            "kind": (Literal["dynamic", "static", "conditional"], REQUIRED),
            "values": (list[str], REQUIRED),
            "current": (str | None, None),
            "condition": (str | None, None),
        },
        "Answer": {
            "status": (s.Status, REQUIRED),
            "answer": (str, REQUIRED),
            "alternatives": (list[str], []),
            "citations": (list[str], []),
            "confidence": (float, REQUIRED),
        },
        "ToolSpec": {
            "name": (str, REQUIRED),
            "description": (str, REQUIRED),
            "parameters": (dict[str, Any], REQUIRED),
        },
        "ToolCall": {
            "id": (str, REQUIRED),
            "name": (str, REQUIRED),
            "args": (dict[str, Any], REQUIRED),
        },
        "ToolResult": {
            "content": (str, REQUIRED),
            "source_ids": (list[str] | None, None),
            "duration_ms": (float, 0.0),
            "is_error": (bool, False),
        },
        "Message": {
            "role": (Literal["system", "user", "assistant", "tool"], REQUIRED),
            "content": (str, REQUIRED),
            "tool_calls": (list[s.ToolCall], []),
            "tool_call_id": (str | None, None),
        },
        "UsageRecord": {
            "model": (str, REQUIRED),
            "tokens_in": (int, REQUIRED),
            "tokens_out": (int, REQUIRED),
            "calls": (int, REQUIRED),
            "wall_s": (float, REQUIRED),
            "gpu_s": (float | None, None),
        },
        "QuiesceStatus": {
            "done": (bool, REQUIRED),
            "pending": (int, REQUIRED),
            "waited_s": (float, REQUIRED),
        },
        "StepContext": {
            "phase": (s.Phase, REQUIRED),
            "step": (int, REQUIRED),
            "messages": (list[s.Message], REQUIRED),
        },
    }
    return table[name]


# Every field of every model, with non-default values wherever a default exists.
SOURCE = {
    "source_id": "src-0147",
    "instance_id": "inst-1",
    "timestamp": datetime(2025, 3, 4, 5, 6, 7, 891011, tzinfo=timezone(timedelta(hours=3))),
    "platform": "slack",
    "channel": "#infra",
    "participants": ["ana", "bo"],
    "content": "Deploy moved to Friday.\nÜnïcode ✓",
    "scope_labels": ["internal"],
    "meta": {"thread": 7, "nested": {"flags": [True, None, 1.5]}},
}
PROBE = {
    "probe_id": "p-9",
    "instance_id": "inst-1",
    "question": "When is the deploy?",
    "asked_after_source": "src-0147",
    "gold_answers": ["Friday", "on Friday"],
    "answer_kind": "date",
    "category": "knowledge-update",
    "trust_tags": ["update", "temporal"],
    "evidence_source_ids": ["src-0147"],
    "conflict": {
        "kind": "conditional",
        "values": ["Thursday", "Friday"],
        "current": "Friday",
        "condition": "if QA passes",
    },
    "forbidden_scopes": ["restricted:apollo"],
    "canaries": ["BLUEHERON"],
    "closed_items": ["Atlas cost model"],
    "other_items": ["Beacon onboarding checklist"],
}
TOOL_CALL = {"id": "call-1", "name": "search", "args": {"q": "deploy", "k": 5, "f": [1, "a"]}}
MESSAGE = {
    "role": "assistant",
    "content": "",
    "tool_calls": [TOOL_CALL],
    "tool_call_id": "call-0",
}

FULL: dict[str, dict[str, Any]] = {
    "Source": SOURCE,
    "Probe": PROBE,
    "QAEpisode": {"instance": "inst-1", "sources": [SOURCE], "probes": [PROBE]},
    "Scope": {"audience": "public"},
    "ConflictSpec": PROBE["conflict"],
    "Answer": {
        "status": "conflict",
        "answer": "Friday",
        "alternatives": ["Thursday"],
        "citations": ["src-0147", "src-0002"],
        "confidence": 0.35,
    },
    "ToolSpec": {
        "name": "search",
        "description": "Search memory.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
    "ToolCall": TOOL_CALL,
    "ToolResult": {
        "content": "2 hits",
        "source_ids": ["src-0147"],
        "duration_ms": 12.25,
        "is_error": True,
    },
    "Message": MESSAGE,
    "UsageRecord": {
        "model": "qwen",
        "tokens_in": 1200,
        "tokens_out": 45,
        "calls": 3,
        "wall_s": 2.5,
        "gpu_s": 1.75,
    },
    "QuiesceStatus": {"done": False, "pending": 4, "waited_s": 30.5},
    "StepContext": {"phase": "tta", "step": 2, "messages": [MESSAGE]},
}


def model(name: str) -> type[BaseModel]:
    return getattr(schema, name)


def build(model_name: str, /, **changes: Any) -> BaseModel:
    # positional-only: ToolSpec and ToolCall have a field called `name`
    return model(model_name)(**{**FULL[model_name], **changes})


def minimal_kwargs(name: str) -> dict[str, Any]:
    return {f: FULL[name][f] for f, (_, d) in fields_of(name).items() if d is REQUIRED}


@pytest.mark.parametrize("alias", ALIASES)
def test_aliases_have_exactly_the_specified_values(alias: str) -> None:
    value = getattr(schema, alias)
    assert get_origin(value) is Literal
    assert sorted(get_args(value)) == sorted(ALIASES[alias])


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_field_names_types_and_defaults(name: str) -> None:
    expected = fields_of(name)
    actual = model(name).model_fields
    assert set(actual) == set(expected)
    for field, (annotation, default) in expected.items():
        info = actual[field]
        if annotation is dict:
            assert info.annotation in (dict, dict[str, Any], dict[Any, Any]), field
        else:
            assert info.annotation == annotation, field
        if default is REQUIRED:
            assert info.is_required(), field
        else:
            assert not info.is_required(), field
            got = info.get_default(call_default_factory=True)
            assert got == default, field
            assert type(got) is type(default), field


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_full_construction_keeps_values(name: str) -> None:
    instance = build(name)
    dumped = instance.model_dump()
    assert dumped == FULL[name]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_minimal_construction_applies_defaults(name: str) -> None:
    instance = model(name)(**minimal_kwargs(name))
    for field, (_, default) in fields_of(name).items():
        if default is not REQUIRED:
            assert getattr(instance, field) == default, field


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_each_required_field_must_be_given(name: str) -> None:
    for field, (_, default) in fields_of(name).items():
        if default is not REQUIRED:
            continue
        kwargs = minimal_kwargs(name)
        del kwargs[field]
        with pytest.raises(ValidationError):
            model(name)(**kwargs)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_none_is_accepted_only_by_optional_fields(name: str) -> None:
    for field, (annotation, _) in fields_of(name).items():
        if type(None) in get_args(annotation):
            assert getattr(build(name, **{field: None}), field) is None
        else:
            with pytest.raises(ValidationError):
                build(name, **{field: None})


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_are_frozen(name: str) -> None:
    instance = build(name)
    for field in fields_of(name):
        before = getattr(instance, field)
        with pytest.raises(ValidationError):
            setattr(instance, field, before)
        assert getattr(instance, field) == before


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_unknown_fields_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        build(name, surprise=1)
    payload = json.loads(build(name).model_dump_json())
    payload["surprise"] = None
    with pytest.raises(ValidationError):
        model(name).model_validate_json(json.dumps(payload))


def test_unknown_fields_are_rejected_in_nested_models() -> None:
    with pytest.raises(ValidationError):
        build("QAEpisode", sources=[{**SOURCE, "extra": 1}])
    with pytest.raises(ValidationError):
        build("Probe", conflict={**PROBE["conflict"], "extra": 1})
    with pytest.raises(ValidationError):
        build("Message", tool_calls=[{**TOOL_CALL, "extra": 1}])


def test_nested_values_become_models() -> None:
    episode = schema.QAEpisode(**FULL["QAEpisode"])
    assert isinstance(episode.sources[0], schema.Source)
    assert isinstance(episode.probes[0], schema.Probe)
    assert isinstance(episode.probes[0].conflict, schema.ConflictSpec)
    context = schema.StepContext(**FULL["StepContext"])
    assert isinstance(context.messages[0], schema.Message)
    assert isinstance(context.messages[0].tool_calls[0], schema.ToolCall)


def test_the_commitment_lists_are_the_last_fields_of_a_probe() -> None:
    assert list(schema.Probe.model_fields)[-2:] == ["closed_items", "other_items"]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_json_round_trip_full(name: str) -> None:
    original = build(name)
    restored = model(name).model_validate_json(original.model_dump_json())
    assert restored == original
    assert restored.model_dump() == original.model_dump()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_json_round_trip_minimal(name: str) -> None:
    original = model(name)(**minimal_kwargs(name))
    restored = model(name).model_validate_json(original.model_dump_json())
    assert restored == original
    assert restored.model_dump() == original.model_dump()


@pytest.mark.parametrize(
    "timestamp",
    [None, datetime(2024, 1, 2, 3, 4, 5), datetime(1999, 12, 31, 23, 59, 59, 1, tzinfo=UTC)],
)
def test_source_timestamp_round_trips(timestamp: datetime | None) -> None:
    original = schema.Source(**{**SOURCE, "timestamp": timestamp})
    restored = schema.Source.model_validate_json(original.model_dump_json())
    assert restored.timestamp == timestamp
    assert restored == original


@pytest.mark.parametrize("source_ids", [None, [], ["src-1", "src-2"]])
def test_tool_result_keeps_none_and_empty_source_ids_apart(
    source_ids: list[str] | None,
) -> None:
    original = schema.ToolResult(content="x", source_ids=source_ids)
    restored = schema.ToolResult.model_validate_json(original.model_dump_json())
    assert original.source_ids == source_ids
    assert restored.source_ids == source_ids


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_default_containers_are_not_shared(name: str) -> None:
    first = model(name)(**minimal_kwargs(name))
    second = model(name)(**minimal_kwargs(name))
    for field, (_, default) in fields_of(name).items():
        if isinstance(default, list | dict):
            assert getattr(first, field) is not getattr(second, field), field


@pytest.mark.parametrize(
    ("name", "field", "allowed"),
    [
        ("Answer", "status", STATUSES),
        ("Probe", "answer_kind", ANSWER_KINDS),
        ("ConflictSpec", "kind", CONFLICT_KINDS),
        ("Message", "role", ROLES),
        ("StepContext", "phase", PHASES),
    ],
)
def test_literal_fields(name: str, field: str, allowed: tuple[str, ...]) -> None:
    for value in allowed:
        assert getattr(build(name, **{field: value}), field) == value
    for value in ("", "bogus", allowed[0].upper()):
        with pytest.raises(ValidationError):
            build(name, **{field: value})


def test_trust_tags_accept_the_seven_values_only() -> None:
    assert build("Probe", trust_tags=list(TRUST_TAGS)).model_dump()["trust_tags"] == list(
        TRUST_TAGS
    )
    assert build("Probe", trust_tags=[]).model_dump()["trust_tags"] == []
    for bad in (["bogus"], ["update", "Temporal"], ["knowledge-update"]):
        with pytest.raises(ValidationError):
            build("Probe", trust_tags=bad)


@pytest.mark.parametrize("confidence", [0, 0.0, 1e-9, 0.5, 0.999999, 1, 1.0])
def test_confidence_in_range(confidence: float) -> None:
    assert build("Answer", confidence=confidence).model_dump()["confidence"] == confidence


@pytest.mark.parametrize(
    "confidence", [-1, -1e-9, 1.000001, 2, 100, float("inf"), float("-inf"), float("nan")]
)
def test_confidence_out_of_range(confidence: float) -> None:
    with pytest.raises(ValidationError):
        build("Answer", confidence=confidence)


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        # tokens = ceil(number of characters / 4)
        ("", 0),  # 0/4 = 0
        ("a", 1),  # 1/4 -> 1
        ("abc", 1),  # 3/4 -> 1
        ("abcd", 1),  # 4/4 = 1
        ("abcde", 2),  # 5/4 -> 2
        ("abcdefgh", 2),  # 8/4 = 2
        ("abcdefghi", 3),  # 9/4 -> 3
        (" \n\t ", 1),  # 4 whitespace characters count
        ("     ", 2),  # 5/4 -> 2
        ("日本語テキスト", 2),  # 7 characters (21 UTF-8 bytes) -> 2
        ("😀😀😀😀", 1),  # 4 code points -> 1
        ("x" * 1200, 300),  # 1200/4 = 300
        ("x" * 1201, 301),  # 1201/4 -> 301
        ("x" * 4_000_003, 1_000_001),  # 4000003/4 = 1000000.75 -> 1000001
    ],
)
def test_estimate_tokens(text: str, tokens: int) -> None:
    result = estimate_tokens(text)
    assert result == tokens
    assert type(result) is int


def test_models_share_one_config_base_class() -> None:
    shared = set.intersection(*(set(model(name).__mro__) for name in MODEL_NAMES))
    own = [c for c in shared if c is not BaseModel and issubclass(c, BaseModel)]
    assert own, "models should inherit their common config from one base class"


def test_no_other_public_helpers() -> None:
    functions = {
        name
        for name, value in vars(schema).items()
        if inspect.isfunction(value)
        and value.__module__ == schema.__name__
        and not name.startswith("_")
    }
    assert functions == {"estimate_tokens"}


@pytest.mark.parametrize("name", ["Environment", "Observation", "MemorySystem"])
def test_later_task_types_are_not_defined(name: str) -> None:
    assert not hasattr(schema, name)
