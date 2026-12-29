"""The four sizes of every benchmark: what each one asks, and what it keeps of the material.

A size covers every question type. What it keeps depends only on the benchmark, the size and the
seed, so that runs of the same size can be compared question by question.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

Size = Literal["small", "medium", "large", "full"]
SIZE_NAMES: tuple[Size, ...] = ("small", "medium", "large", "full")


@dataclass(frozen=True)
class Cut:
    """What a size keeps of the instances that an adapter lists; None keeps all."""

    instances: int | None = None  # of each protocol and stratum
    probes: int | None = None  # of each instance, as many of each category, give or take one
    sources: int | None = None  # of each instance


@dataclass(frozen=True)
class SizePlan:
    """One size of one benchmark."""

    options: dict[str, Any]  # the options of the adapter that this size sets
    cut: Cut
    questions: int  # on one arm, one repeat; 0 if only known once the data exists
    sources: int  # that an agent reads on one arm, about; 0 for environments and for `custom`
    how: str  # one line for people


@dataclass(frozen=True)
class SizedBenchmark:
    """A benchmark as it is shown to people, with its sizes."""

    name: str  # as people write it
    tests: str  # one line: what it tests
    unit: str  # "questions" or "days"
    types: dict[str, str]  # category, or its part before "/" -> name for people, in order
    sampling: frozenset[str]  # options that choose a sample, and so exclude `size`
    plans: dict[Size, SizePlan]


_TOPICS = ["01", "02", "03", "04", "05"]
_SETS = ["musique", "2wiki", "hotpotqa"]

SIZED: dict[str, SizedBenchmark] = {
    "longmemeval": SizedBenchmark(
        name="LongMemEval",
        tests="Facts from long chats, updates, abstention",
        unit="questions",
        types={
            "single-session-user": "User facts",
            "single-session-assistant": "Assistant facts",
            "single-session-preference": "Preferences",
            "multi-session": "Several sessions",
            "knowledge-update": "Updates",
            "temporal-reasoning": "Time",
        },
        sampling=frozenset({"setting", "n_per_type", "also"}),
        plans={
            "small": SizePlan(
                options={"setting": "S", "n_per_type": 1},
                cut=Cut(sources=7),
                questions=7,
                sources=49,
                how="1 question per type, histories cut to 7 sessions",
            ),
            "medium": SizePlan(
                options={"setting": "S", "n_per_type": 2},
                cut=Cut(sources=7),
                questions=14,
                sources=98,
                how="2 per type, histories cut to 7 sessions",
            ),
            "large": SizePlan(
                options={"setting": "S", "n_per_type": 3},
                cut=Cut(sources=16),
                questions=21,
                sources=336,
                how="3 per type, histories cut to 16 sessions",
            ),
            "full": SizePlan(
                options={"setting": "S", "n_per_type": None},
                cut=Cut(),
                questions=500,
                sources=23867,
                how="All 500, whole histories of about 50 sessions",
            ),
        },
    ),
    "locomo": SizedBenchmark(
        name="LoCoMo",
        tests="Long conversations between two people",
        unit="questions",
        types={
            "single-hop": "One fact",
            "multi-hop": "Combined facts",
            "temporal": "Time",
            "open-domain": "Open question",
            "adversarial": "Misleading",
        },
        sampling=frozenset(),
        plans={
            "small": SizePlan(
                options={},
                cut=Cut(instances=2, probes=10),
                questions=20,
                sources=55,
                how="2 whole conversations, 2 questions per type in each",
            ),
            "medium": SizePlan(
                options={},
                cut=Cut(instances=4, probes=10),
                questions=40,
                sources=109,
                how="4 whole conversations, 2 per type in each",
            ),
            "large": SizePlan(
                options={},
                cut=Cut(probes=15),
                questions=150,
                sources=272,
                how="All 10 conversations, 3 per type in each",
            ),
            "full": SizePlan(
                options={},
                cut=Cut(),
                questions=1974,
                sources=272,
                how="All 10 conversations, all 1,974 questions",
            ),
        },
    ),
    "memconflict": SizedBenchmark(
        name="MemConflict",
        tests="Contradictions in the material",
        unit="questions",
        types={
            "dynamic": "Changed over time",
            "dynamic-yes-no": "Changed, yes or no",
            "conditional": "Depends on a condition",
            "static": "Never settled",
        },
        sampling=frozenset({"personas", "n_per_type"}),
        plans={
            "small": SizePlan(
                options={"personas": 3, "n_per_type": 1},
                cut=Cut(sources=16),
                questions=12,
                sources=48,
                how="3 people, 1 question per type, 16 sessions each",
            ),
            "medium": SizePlan(
                options={"personas": 4, "n_per_type": 2},
                cut=Cut(sources=22),
                questions=32,
                sources=88,
                how="4 people, 2 per type, 22 sessions each",
            ),
            "large": SizePlan(
                options={"personas": 6, "n_per_type": 3},
                cut=Cut(),
                questions=72,
                sources=318,
                how="6 people with whole histories, 3 per type",
            ),
            "full": SizePlan(
                options={"personas": None, "n_per_type": None},
                cut=Cut(),
                questions=3750,
                sources=1579,
                how="All 30 people, all 3,750 questions",
            ),
        },
    ),
    "memtrack": SizedBenchmark(
        name="MEMTRACK",
        tests="Work across Slack, Linear and Git",
        unit="questions",
        types={"question": "Questions"},
        sampling=frozenset({"n", "max_events", "shortest"}),
        plans={
            "small": SizePlan(
                options={"shortest": 5},
                cut=Cut(),
                questions=12,
                sources=0,
                how="5 short cases, every mix of tools",
            ),
            "medium": SizePlan(
                options={"shortest": 8},
                cut=Cut(),
                questions=21,
                sources=0,
                how="8 short cases, every mix of tools",
            ),
            "large": SizePlan(
                options={"shortest": 14},
                cut=Cut(),
                questions=40,
                sources=0,
                how="14 cases, short to medium length",
            ),
            "full": SizePlan(
                options={},
                cut=Cut(),
                questions=125,
                sources=0,
                how="All 41 cases, up to 97 events",
            ),
        },
    ),
    "pmbench": SizedBenchmark(
        name="PM-Bench",
        tests="Remembering to do things later",
        unit="days",
        types={"day": "Days"},
        sampling=frozenset({"weeks"}),
        # Week 42 is the published one; the others are generated.
        plans={
            "small": SizePlan(
                options={"weeks": [42, 1]},
                cut=Cut(),
                questions=14,
                sources=0,
                how="2 whole weeks; a week holds every kind of task",
            ),
            "medium": SizePlan(
                options={"weeks": [42, 1, 2, 3]},
                cut=Cut(),
                questions=28,
                sources=0,
                how="4 whole weeks",
            ),
            "large": SizePlan(
                options={"weeks": [42, *range(1, 12)]},
                cut=Cut(),
                questions=84,
                sources=0,
                how="12 whole weeks",
            ),
            "full": SizePlan(
                options={"weeks": [42, *range(1, 21)]},
                cut=Cut(),
                questions=147,
                sources=0,
                how="The published week and 20 generated ones",
            ),
        },
    ),
    "triggerbench": SizedBenchmark(
        name="TriggerBench",
        tests="Speaking up in time, without false alarms",
        unit="questions",
        types={
            "state_tracking": "Keeping track",
            "temporal_grounding": "Time",
            "logical_adherence": "Logic",
            "attention_recovery": "Attention",
            "safe_coding": "Safe coding",
        },
        sampling=frozenset({"bins", "n_per_dimension"}),
        plans={
            "small": SizePlan(
                options={"bins": ["base"], "n_per_dimension": 3},
                cut=Cut(),
                questions=39,
                sources=21,
                how="3 tasks per area, with and without a reason to speak up",
            ),
            "medium": SizePlan(
                options={"bins": ["base"], "n_per_dimension": 6},
                cut=Cut(),
                questions=78,
                sources=42,
                how="6 tasks per area",
            ),
            "large": SizePlan(
                options={"bins": ["base"], "n_per_dimension": 18},
                cut=Cut(),
                questions=234,
                sources=132,
                how="18 tasks per area",
            ),
            "full": SizePlan(
                options={"bins": ["base"], "n_per_dimension": None},
                cut=Cut(),
                questions=1265,
                sources=692,
                how="All 692 histories",
            ),
        },
    ),
    "beam": SizedBenchmark(
        name="BEAM",
        tests="Very long histories",
        unit="questions",
        types={
            "abstention": "Declining",
            "contradiction_resolution": "Contradiction",
            "event_ordering": "Order",
            "information_extraction": "Extraction",
            "instruction_following": "Instructions",
            "knowledge_update": "Updates",
            "multi_session_reasoning": "Several sessions",
            "preference_following": "Preferences",
            "summarization": "Summary",
            "temporal_reasoning": "Time",
        },
        sampling=frozenset({"tiers"}),
        plans={
            "small": SizePlan(
                options={"tiers": ["100k"]},
                cut=Cut(instances=2, probes=10, sources=12),
                questions=20,
                sources=24,
                how="2 conversations cut to 12 sessions, all 10 abilities",
            ),
            "medium": SizePlan(
                options={"tiers": ["100k"]},
                cut=Cut(instances=3, probes=10),
                questions=30,
                sources=51,
                how="3 whole conversations, all 10 abilities",
            ),
            "large": SizePlan(
                options={"tiers": ["100k"]},
                cut=Cut(instances=10, probes=10),
                questions=100,
                sources=176,
                how="10 whole conversations, all 10 abilities",
            ),
            "full": SizePlan(
                options={"tiers": ["100k", "1m"]},
                cut=Cut(),
                questions=1100,
                sources=4870,
                how="All of the 100K and 1M tiers",
            ),
        },
    ),
    "evermembench": SizedBenchmark(
        name="EverMemBench",
        tests="Who said what in groups",
        unit="questions",
        types={
            "recall-single-hop": "One fact",
            "recall-multi-hop": "Combined facts",
            "recall-temporal": "Time",
            "awareness-constraint": "Constraints",
            "awareness-proactivity": "Foresight",
            "awareness-update": "Updates",
            "profile-role": "Roles",
            "profile-skill": "Skills",
            "profile-style": "Style",
        },
        sampling=frozenset({"topics", "n"}),
        plans={
            "small": SizePlan(
                options={"topics": ["01"], "n": None},
                cut=Cut(probes=9, sources=54),
                questions=9,
                sources=54,
                how="1 question per type over 54 sessions of one group",
            ),
            "medium": SizePlan(
                options={"topics": ["01", "02"], "n": None},
                cut=Cut(probes=9, sources=55),
                questions=18,
                sources=110,
                how="2 groups, 1 per type in each",
            ),
            "large": SizePlan(
                options={"topics": _TOPICS, "n": None},
                cut=Cut(probes=9, sources=66),
                questions=45,
                sources=330,
                how="All 5 groups, 1 per type in each",
            ),
            "full": SizePlan(
                options={"topics": _TOPICS, "n": None},
                cut=Cut(),
                questions=2400,
                sources=3600,
                how="All 5 groups, all questions",
            ),
        },
    ),
    "hipporag": SizedBenchmark(
        name="HippoRAG sets",
        tests="Facts that must be combined",
        unit="questions",
        types={
            "2hop": "Two steps",
            "3hop1": "Three steps",
            "3hop2": "Three steps",
            "4hop1": "Four steps",
            "4hop2": "Four steps",
            "4hop3": "Four steps",
            "bridge": "Bridge",
            "compositional": "Bridge",
            "comparison": "Comparison",
            "bridge_comparison": "Bridge and comparison",
            "inference": "Inference",
        },
        sampling=frozenset({"datasets", "n"}),
        plans={
            "small": SizePlan(
                options={"datasets": _SETS, "n": None},
                cut=Cut(probes=8, sources=65),
                questions=24,
                sources=195,
                how="All 3 sets, 8 questions each, 65 passages per set",
            ),
            "medium": SizePlan(
                options={"datasets": _SETS, "n": None},
                cut=Cut(probes=16, sources=135),
                questions=48,
                sources=405,
                how="All 3 sets, 16 each, 135 passages per set",
            ),
            "large": SizePlan(
                options={"datasets": _SETS, "n": None},
                cut=Cut(probes=45, sources=430),
                questions=135,
                sources=1290,
                how="All 3 sets, 45 each, 430 passages per set",
            ),
            "full": SizePlan(
                options={"datasets": _SETS, "n": None},
                cut=Cut(),
                questions=3000,
                sources=27586,
                how="All 3,000 questions over all 27,586 passages",
            ),
        },
    ),
    "custom": SizedBenchmark(
        name="Own suites",
        tests="Provenance, commitments, updates",
        unit="questions",
        types={},
        sampling=frozenset({"episodes"}),
        plans={
            "small": SizePlan(
                options={"episodes": 2},
                cut=Cut(),
                questions=0,
                sources=0,
                how="2 episodes of each suite",
            ),
            "medium": SizePlan(
                options={"episodes": 4},
                cut=Cut(),
                questions=0,
                sources=0,
                how="4 episodes of each suite",
            ),
            "large": SizePlan(
                options={"episodes": 8},
                cut=Cut(),
                questions=0,
                sources=0,
                how="8 episodes of each suite",
            ),
            "full": SizePlan(
                options={},
                cut=Cut(),
                questions=0,
                sources=0,
                how="All episodes of each suite",
            ),
        },
    ),
}


def split_size(benchmark: str, options: Mapping[str, Any]) -> tuple[dict[str, Any], Cut | None]:
    """Return the options for the adapter, with those of the size, and the cut of the size.

    Without `size` in the options: a copy of them, and None.

    Raises:
        ValueError: the size or its benchmark is unknown, or an option that chooses a sample
            is given beside the size.
    """
    given = dict(options)
    if "size" not in given:
        return given, None
    size = given.pop("size")
    if size not in SIZE_NAMES:
        raise ValueError(f"unknown size {size!r}; known: {', '.join(SIZE_NAMES)}")
    if benchmark not in SIZED:
        raise ValueError(f"benchmark {benchmark!r} has no size; known: {', '.join(SIZED)}")
    sized = SIZED[benchmark]
    excluded = [name for name in given if name in sized.sampling]
    if excluded:
        named = ", ".join(excluded)
        raise ValueError(f"size already chooses the sample; remove size, or remove {named}")
    plan = sized.plans[size]
    # A copy, because the lists in it belong to the table.
    return given | deepcopy(plan.options), plan.cut


def type_name(benchmark: str, category: str) -> str:
    """Return the name of a question type for people, or its category made readable."""
    types = SIZED[benchmark].types if benchmark in SIZED else {}
    for key in (category, category.split("/")[0]):
        if key in types:
            return types[key]
    words = category.replace("-", " ").replace("_", " ")
    return words[:1].upper() + words[1:]


def ordered_types(benchmark: str, names: Iterable[str]) -> list[str]:
    """Return different names of `type_name` in the order of the benchmark, unknown ones last."""
    found = set(names)
    known = dict.fromkeys(SIZED[benchmark].types.values() if benchmark in SIZED else ())
    return [name for name in known if name in found] + sorted(found - known.keys())
