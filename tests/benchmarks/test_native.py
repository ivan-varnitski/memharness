"""Tests for memh.benchmarks.native and the protocol of an InstanceRef."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError, is_dataclass

import pytest

import memh.benchmarks.native as native
import memh.plan  # noqa: F401  (registers the real protocols before the registry is saved)
from memh.benchmarks.base import InstanceRef, UnknownBenchmarkError
from memh.benchmarks.native import (
    NativeProtocol,
    NativeScore,
    get_native,
    register_native,
)
from memh.models.base import ModelClient
from memh.schema import Answer, Probe
from memh.trace import Recorder


@pytest.fixture(autouse=True)
def restored_protocols() -> Iterator[None]:
    """Remove the protocols that a test registers."""
    saved = {
        name: dict(value)
        for name, value in vars(native).items()
        if isinstance(value, dict) and not name.startswith("__")
    }
    yield
    for name, content in saved.items():
        registry = getattr(native, name)
        registry.clear()
        registry.update(content)


def score(probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder) -> NativeScore:
    return NativeScore(values={"length": float(len(answer.answer))})


def protocol(benchmark: str, section: str = "Answer briefly.") -> NativeProtocol:
    return NativeProtocol(benchmark=benchmark, task_section=section, score=score)


# InstanceRef


def test_an_instance_ref_is_a_trust_one_unless_told() -> None:
    assert InstanceRef(benchmark="b", instance_id="i").protocol == "trust"


@pytest.mark.parametrize("name", ["trust", "native"])
def test_an_instance_ref_keeps_its_protocol(name: str) -> None:
    ref = InstanceRef.model_validate({"benchmark": "b", "instance_id": "i", "protocol": name})

    assert ref.protocol == name


def test_an_instance_ref_rejects_another_protocol() -> None:
    with pytest.raises(ValueError):
        InstanceRef.model_validate({"benchmark": "b", "instance_id": "i", "protocol": "mem0"})


# NativeScore


def test_a_score_has_named_numbers_and_an_optional_prompt_hash() -> None:
    plain = NativeScore(values={"j": 1.0, "f1": 0.25})
    hashed = NativeScore(values={}, prompt_hash="abc")

    assert plain.values == {"j": 1.0, "f1": 0.25}
    assert plain.prompt_hash is None
    assert hashed.prompt_hash == "abc"


def test_a_score_is_frozen() -> None:
    made = NativeScore(values={"j": 1.0})

    with pytest.raises(ValueError):
        made.prompt_hash = "other"  # type: ignore[misc]


def test_a_score_holds_only_numbers() -> None:
    with pytest.raises(ValueError):
        NativeScore(values={"j": "high"})  # type: ignore[dict-item]


# The registry


def test_a_protocol_is_a_frozen_dataclass() -> None:
    made = protocol("t403n-frozen")

    assert is_dataclass(made)
    assert (made.benchmark, made.task_section, made.score) == (
        "t403n-frozen",
        "Answer briefly.",
        score,
    )
    with pytest.raises(FrozenInstanceError):
        made.task_section = "other"  # type: ignore[misc]


def test_a_registered_protocol_is_found_by_its_benchmark() -> None:
    first, second = protocol("t403n-one", "one"), protocol("t403n-two", "two")

    register_native(first)
    register_native(second)

    assert get_native("t403n-one") == first
    assert get_native("t403n-two") == second


def test_a_benchmark_has_only_one_protocol() -> None:
    first = protocol("t403n-once", "first")
    register_native(first)

    with pytest.raises(ValueError):
        register_native(protocol("t403n-once", "second"))

    assert get_native("t403n-once") == first


@pytest.mark.parametrize("name", ["t403n-never", "", "LoCoMo"])
def test_a_benchmark_without_a_protocol_is_unknown(name: str) -> None:
    with pytest.raises(UnknownBenchmarkError):
        get_native(name)
