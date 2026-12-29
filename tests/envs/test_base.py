"""Tests for memh.envs.base and the env kind of memh.benchmarks.base."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError

import memh.benchmarks.base as registry_module
from memh.benchmarks.base import (
    BenchmarkAdapter,
    DataFile,
    EnvAdapter,
    InstanceRef,
    LoadedEpisode,
    adapter_names,
    get_adapter,
    register,
)
from memh.envs.base import EnvInstance, Environment, Observation, UnitOutcome
from memh.schema import Answer, Probe

# Observation and UnitOutcome


@pytest.mark.parametrize(
    ("text", "unit", "segment"), [("Day 1", "day-1", 0), ("A letter arrives.", None, 4)]
)
def test_observation_holds_text_unit_and_segment(text: str, unit: str | None, segment: int) -> None:
    observation = Observation(text=text, unit=unit, segment=segment)

    assert (observation.text, observation.unit, observation.segment) == (text, unit, segment)


def test_observation_segment_defaults_to_zero() -> None:
    assert Observation(text="x", unit=None).segment == 0


@pytest.mark.parametrize(
    "values",
    [
        {"unit": "u"},
        {"text": "x"},  # unit has no default
        {"text": "x", "unit": "u", "colour": "red"},
    ],
)
def test_observation_refuses_missing_and_unknown_fields(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Observation(**values)


def test_observation_is_frozen() -> None:
    observation = Observation(text="x", unit="u")

    with pytest.raises(ValidationError):
        observation.text = "y"


def test_unit_outcome_defaults_to_no_answer_and_no_scores() -> None:
    outcome = UnitOutcome()

    assert outcome.answer is None
    assert outcome.scores == {}


def test_unit_outcome_holds_answer_and_scores() -> None:
    answer = Answer(status="answered", answer="blue", confidence=0.25)

    outcome = UnitOutcome(answer=answer, scores={"recall": 0.5, "precision": 1.0})

    assert outcome.answer == answer
    assert outcome.scores == {"recall": 0.5, "precision": 1.0}


@pytest.mark.parametrize("values", [{"note": "x"}, {"scores": {"a": "high"}}, {"answer": "blue"}])
def test_unit_outcome_refuses_unknown_and_wrong_values(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        UnitOutcome(**values)


def test_unit_outcome_is_frozen() -> None:
    outcome = UnitOutcome()

    with pytest.raises(ValidationError):
        outcome.answer = None


# Environment and EnvInstance


def test_environment_is_a_protocol_with_the_methods_of_the_design() -> None:
    assert getattr(Environment, "_is_protocol", False)
    names = {"tools", "call", "prompt_section", "terminal", "reset", "step", "outcomes", "close"}
    assert names <= set(dir(Environment))


def probe(probe_id: str) -> Probe:
    return Probe(
        probe_id=probe_id,
        instance_id="i-1",
        question="What happened?",
        gold_answers=["gold"],
        answer_kind="free",
        category="day",
        trust_tags=[],
    )


def test_env_instance_is_a_frozen_dataclass_of_three_fields() -> None:
    def make_env() -> Environment:
        raise AssertionError("not made here")

    instance = EnvInstance(units=[probe("u-1")], make_env=make_env, context_reset="day")

    assert [one.name for one in fields(instance)] == ["units", "make_env", "context_reset"]
    assert instance.units == [probe("u-1")]
    assert instance.make_env is make_env
    assert instance.context_reset == "day"
    with pytest.raises(FrozenInstanceError):
        instance.context_reset = "none"  # type: ignore[misc]


# Adapters of kind env


class Base:
    def __init__(self, name: str) -> None:
        self.name = name

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return []


class EnvKind(Base):
    kind: Literal["qa", "env"] = "env"

    def load_env(self, data_dir: Path, ref: InstanceRef) -> EnvInstance:
        raise NotImplementedError


class QAKind(Base):
    kind: Literal["qa", "env"] = "qa"

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        raise NotImplementedError


class NoLoader(Base):
    kind: Literal["qa", "env"] = "env"


def test_the_two_adapter_protocols_tell_their_kinds_apart() -> None:
    assert isinstance(EnvKind("a"), EnvAdapter)
    assert not isinstance(EnvKind("a"), BenchmarkAdapter)
    assert isinstance(QAKind("b"), BenchmarkAdapter)
    assert not isinstance(QAKind("b"), EnvAdapter)
    assert not isinstance(NoLoader("c"), EnvAdapter)


@pytest.fixture
def cleanup() -> Iterator[list[str]]:
    names: list[str] = []
    yield names
    for name in names:
        registry_module._adapters.pop(name, None)


def test_an_env_adapter_is_registered_and_found(cleanup: list[str]) -> None:
    env, qa = EnvKind("t602b-env"), QAKind("t602b-qa")
    cleanup.extend([env.name, qa.name])

    register(env)
    register(qa)

    found: list[object] = [get_adapter("t602b-env"), get_adapter("t602b-qa")]
    assert found[0] is env
    assert found[1] is qa
    assert {"t602b-env", "t602b-qa"} <= set(adapter_names())
    with pytest.raises(ValueError):
        register(EnvKind("t602b-env"))
    with pytest.raises(ValueError):
        register(QAKind("t602b-env"))
