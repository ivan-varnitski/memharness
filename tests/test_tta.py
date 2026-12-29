"""Tests for memh.tta: which probes are asked right after their evidence arrives."""

import random
from typing import Any

import pytest

from memh.schema import Probe
from memh.tta import eligible, select


def make_probe(probe_id: str, evidence: list[str], **changes: Any) -> Probe:
    values: dict[str, Any] = {
        "probe_id": probe_id,
        "instance_id": "i1",
        "question": "q?",
        "gold_answers": ["g"],
        "answer_kind": "short",
        "category": "single",
        "trust_tags": [],
        "evidence_source_ids": evidence,
    }
    return Probe(**(values | changes))


@pytest.mark.parametrize("answer_kind", ["short", "free", "set", "date"])
@pytest.mark.parametrize("evidence", [["src-1"], ["src-9", "src-9"], ["a", "a", "a"]])
def test_an_answerable_probe_with_one_distinct_source_is_eligible(
    answer_kind: str, evidence: list[str]
) -> None:
    assert eligible(make_probe("p", evidence, answer_kind=answer_kind)) is True


@pytest.mark.parametrize(
    ("answer_kind", "evidence"),
    [
        ("unanswerable", ["src-1"]),
        ("unanswerable", []),
        ("short", []),
        ("short", ["src-1", "src-2"]),
        ("free", ["src-1", "src-1", "src-2"]),
    ],
)
def test_other_probes_are_not_eligible(answer_kind: str, evidence: list[str]) -> None:
    assert eligible(make_probe("p", evidence, answer_kind=answer_kind)) is False


def pool(prefix: str, count: int) -> list[Probe]:
    """`count` eligible probes, in an order that is not sorted, among ineligible ones."""
    good = [make_probe(f"{prefix}-{number:02d}", ["src-1"]) for number in range(count)]
    bad = [
        make_probe(f"{prefix}-none", []),
        make_probe(f"{prefix}-two", ["src-1", "src-2"]),
        make_probe(f"{prefix}-un", ["src-1"], answer_kind="unanswerable"),
    ]
    mixed = good + bad
    random.Random(99).shuffle(mixed)
    return mixed


def drawn(seed: int, benchmark: str, prefix: str, count: int, n: int) -> frozenset[str]:
    """What the stated generator takes from the sorted eligible IDs."""
    ids = [f"{prefix}-{number:02d}" for number in range(count)]
    return frozenset(random.Random(f"{seed}:{benchmark}:tta").sample(ids, n))


@pytest.mark.parametrize("seed", [0, 7, 12345])
@pytest.mark.parametrize("n", [1, 4, 11])
def test_each_benchmark_gets_its_own_seeded_sample(seed: int, n: int) -> None:
    probes = {"lme": pool("a", 30), "locomo": pool("b", 17)}

    chosen = select(probes, n, seed)

    assert chosen == {
        "lme": drawn(seed, "lme", "a", 30, n),
        "locomo": drawn(seed, "locomo", "b", 17, n),
    }
    assert all(isinstance(ids, frozenset) for ids in chosen.values())


def test_the_order_of_the_probes_does_not_matter() -> None:
    probes = pool("a", 20)

    forward = select({"lme": probes}, 5, 3)
    backward = select({"lme": list(reversed(probes))}, 5, 3)

    assert forward == backward == {"lme": drawn(3, "lme", "a", 20, 5)}


@pytest.mark.parametrize("n", [6, 7, 50])
def test_all_eligible_probes_are_taken_if_there_are_not_more(n: int) -> None:
    chosen = select({"lme": pool("a", 6)}, n, 1)

    assert chosen == {"lme": frozenset(f"a-{number:02d}" for number in range(6))}


def test_a_benchmark_without_eligible_probes_gets_none() -> None:
    probes = {"empty": [make_probe("x", [])], "lme": pool("a", 3)}

    chosen = select(probes, 2, 5)

    assert chosen.get("empty", frozenset()) == frozenset()
    assert chosen["lme"] == drawn(5, "lme", "a", 3, 2)
