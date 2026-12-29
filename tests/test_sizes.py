"""Tests for memh.sizes: the four sizes of every benchmark and the names of their types."""

import dataclasses
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

import memh
import memh.plan  # registers the benchmarks
from memh.benchmarks.base import adapter_names, get_adapter
from memh.benchmarks.beam import BeamOptions
from memh.benchmarks.custom import CustomOptions
from memh.benchmarks.evermembench import EverMemBenchOptions
from memh.benchmarks.hipporag import HippoRAGOptions
from memh.benchmarks.locomo import LoCoMoOptions
from memh.benchmarks.longmemeval import LongMemEvalOptions
from memh.benchmarks.memconflict import MemConflictOptions
from memh.benchmarks.memtrack import MemtrackOptions
from memh.benchmarks.pmbench import PMBenchOptions
from memh.benchmarks.triggerbench import TriggerBenchOptions
from memh.sizes import SIZE_NAMES, SIZED, Cut, SizedBenchmark, SizePlan, split_size, type_name

SIZES = ("small", "medium", "large", "full")
ORDER = [
    "longmemeval",
    "locomo",
    "memconflict",
    "memtrack",
    "pmbench",
    "triggerbench",
    "beam",
    "evermembench",
    "hipporag",
    "custom",
]
MODELS: dict[str, Any] = {
    "longmemeval": LongMemEvalOptions,
    "locomo": LoCoMoOptions,
    "memconflict": MemConflictOptions,
    "memtrack": MemtrackOptions,
    "pmbench": PMBenchOptions,
    "triggerbench": TriggerBenchOptions,
    "beam": BeamOptions,
    "evermembench": EverMemBenchOptions,
    "hipporag": HippoRAGOptions,
    "custom": CustomOptions,
}

NAMES = {
    "longmemeval": ("LongMemEval", "Facts from long chats, updates, abstention"),
    "locomo": ("LoCoMo", "Long conversations between two people"),
    "memconflict": ("MemConflict", "Contradictions in the material"),
    "memtrack": ("MEMTRACK", "Work across Slack, Linear and Git"),
    "pmbench": ("PM-Bench", "Remembering to do things later"),
    "triggerbench": ("TriggerBench", "Speaking up in time, without false alarms"),
    "beam": ("BEAM", "Very long histories"),
    "evermembench": ("EverMemBench", "Who said what in groups"),
    "hipporag": ("HippoRAG sets", "Facts that must be combined"),
    "custom": ("Own suites", "Provenance, commitments, updates"),
}

SAMPLING = {
    "longmemeval": {"setting", "n_per_type", "also"},
    "locomo": set(),
    "memconflict": {"personas", "n_per_type"},
    "memtrack": {"n", "max_events", "shortest"},
    "pmbench": {"weeks"},
    "triggerbench": {"bins", "n_per_dimension"},
    "beam": {"tiers"},
    "evermembench": {"topics", "n"},
    "hipporag": {"datasets", "n"},
    "custom": {"episodes"},
}

CUTS = {
    "longmemeval": [Cut(sources=7), Cut(sources=7), Cut(sources=16), Cut()],
    "locomo": [Cut(instances=2, probes=10), Cut(instances=4, probes=10), Cut(probes=15), Cut()],
    "memconflict": [Cut(sources=16), Cut(sources=22), Cut(), Cut()],
    "memtrack": [Cut(), Cut(), Cut(), Cut()],
    "pmbench": [Cut(), Cut(), Cut(), Cut()],
    "triggerbench": [Cut(), Cut(), Cut(), Cut()],
    "beam": [
        Cut(instances=2, probes=10, sources=12),
        Cut(instances=3, probes=10),
        Cut(instances=10, probes=10),
        Cut(),
    ],
    "evermembench": [
        Cut(probes=9, sources=54),
        Cut(probes=9, sources=55),
        Cut(probes=9, sources=66),
        Cut(),
    ],
    "hipporag": [
        Cut(probes=8, sources=65),
        Cut(probes=16, sources=135),
        Cut(probes=45, sources=430),
        Cut(),
    ],
    "custom": [Cut(), Cut(), Cut(), Cut()],
}

# (questions, sources) for small, medium, large, full
COUNTS = {
    "longmemeval": [(7, 49), (14, 98), (21, 336), (500, 23867)],
    "locomo": [(20, 55), (40, 109), (150, 272), (1974, 272)],
    "memconflict": [(12, 48), (32, 88), (72, 318), (3750, 1579)],
    "memtrack": [(12, 0), (21, 0), (40, 0), (125, 0)],
    "pmbench": [(14, 0), (28, 0), (84, 0), (147, 0)],
    "triggerbench": [(39, 21), (78, 42), (234, 132), (1265, 692)],
    "beam": [(20, 24), (30, 51), (100, 176), (1100, 4870)],
    "evermembench": [(9, 54), (18, 110), (45, 330), (2400, 3600)],
    "hipporag": [(24, 195), (48, 405), (135, 1290), (3000, 27586)],
    "custom": [(0, 0), (0, 0), (0, 0), (0, 0)],
}

HOW = {
    "longmemeval": [
        "1 question per type, histories cut to 7 sessions",
        "2 per type, histories cut to 7 sessions",
        "3 per type, histories cut to 16 sessions",
        "All 500, whole histories of about 50 sessions",
    ],
    "locomo": [
        "2 whole conversations, 2 questions per type in each",
        "4 whole conversations, 2 per type in each",
        "All 10 conversations, 3 per type in each",
        "All 10 conversations, all 1,974 questions",
    ],
    "memconflict": [
        "3 people, 1 question per type, 16 sessions each",
        "4 people, 2 per type, 22 sessions each",
        "6 people with whole histories, 3 per type",
        "All 30 people, all 3,750 questions",
    ],
    "memtrack": [
        "5 short cases, every mix of tools",
        "8 short cases, every mix of tools",
        "14 cases, short to medium length",
        "All 41 cases, up to 97 events",
    ],
    "pmbench": [
        "2 whole weeks; a week holds every kind of task",
        "4 whole weeks",
        "12 whole weeks",
        "The published week and 20 generated ones",
    ],
    "triggerbench": [
        "3 tasks per area, with and without a reason to speak up",
        "6 tasks per area",
        "18 tasks per area",
        "All 692 histories",
    ],
    "beam": [
        "2 conversations cut to 12 sessions, all 10 abilities",
        "3 whole conversations, all 10 abilities",
        "10 whole conversations, all 10 abilities",
        "All of the 100K and 1M tiers",
    ],
    "evermembench": [
        "1 question per type over 54 sessions of one group",
        "2 groups, 1 per type in each",
        "All 5 groups, 1 per type in each",
        "All 5 groups, all questions",
    ],
    "hipporag": [
        "All 3 sets, 8 questions each, 65 passages per set",
        "All 3 sets, 16 each, 135 passages per set",
        "All 3 sets, 45 each, 430 passages per set",
        "All 3,000 questions over all 27,586 passages",
    ],
    "custom": [
        "2 episodes of each suite",
        "4 episodes of each suite",
        "8 episodes of each suite",
        "All episodes of each suite",
    ],
}

TYPES = {
    "longmemeval": [
        ("single-session-user", "User facts"),
        ("single-session-assistant", "Assistant facts"),
        ("single-session-preference", "Preferences"),
        ("multi-session", "Several sessions"),
        ("knowledge-update", "Updates"),
        ("temporal-reasoning", "Time"),
    ],
    "locomo": [
        ("single-hop", "One fact"),
        ("multi-hop", "Combined facts"),
        ("temporal", "Time"),
        ("open-domain", "Open question"),
        ("adversarial", "Misleading"),
    ],
    "memconflict": [
        ("dynamic", "Changed over time"),
        ("dynamic-yes-no", "Changed, yes or no"),
        ("conditional", "Depends on a condition"),
        ("static", "Never settled"),
    ],
    "memtrack": [("question", "Questions")],
    "pmbench": [("day", "Days")],
    "triggerbench": [
        ("state_tracking", "Keeping track"),
        ("temporal_grounding", "Time"),
        ("logical_adherence", "Logic"),
        ("attention_recovery", "Attention"),
        ("safe_coding", "Safe coding"),
    ],
    "beam": [
        ("abstention", "Declining"),
        ("contradiction_resolution", "Contradiction"),
        ("event_ordering", "Order"),
        ("information_extraction", "Extraction"),
        ("instruction_following", "Instructions"),
        ("knowledge_update", "Updates"),
        ("multi_session_reasoning", "Several sessions"),
        ("preference_following", "Preferences"),
        ("summarization", "Summary"),
        ("temporal_reasoning", "Time"),
    ],
    "evermembench": [
        ("recall-single-hop", "One fact"),
        ("recall-multi-hop", "Combined facts"),
        ("recall-temporal", "Time"),
        ("awareness-constraint", "Constraints"),
        ("awareness-proactivity", "Foresight"),
        ("awareness-update", "Updates"),
        ("profile-role", "Roles"),
        ("profile-skill", "Skills"),
        ("profile-style", "Style"),
    ],
    "hipporag": [
        ("2hop", "Two steps"),
        ("3hop1", "Three steps"),
        ("3hop2", "Three steps"),
        ("4hop1", "Four steps"),
        ("4hop2", "Four steps"),
        ("4hop3", "Four steps"),
        ("bridge", "Bridge"),
        ("compositional", "Bridge"),
        ("comparison", "Comparison"),
        ("bridge_comparison", "Bridge and comparison"),
        ("inference", "Inference"),
    ],
    "custom": [],
}

ALL_TOPICS = ["01", "02", "03", "04", "05"]
ALL_SETS = ["musique", "2wiki", "hotpotqa"]
# What the adapter gets at each size, as its option model reads it: only the fields that the
# table fixes, for small, medium, large, full.
EFFECTIVE: dict[str, list[dict[str, Any]]] = {
    "longmemeval": [
        {"setting": "S", "n_per_type": 1, "also": []},
        {"setting": "S", "n_per_type": 2, "also": []},
        {"setting": "S", "n_per_type": 3, "also": []},
        {"setting": "S", "n_per_type": None, "also": []},
    ],
    "locomo": [{}, {}, {}, {}],
    "memconflict": [
        {"personas": 3, "n_per_type": 1},
        {"personas": 4, "n_per_type": 2},
        {"personas": 6, "n_per_type": 3},
        {"personas": None, "n_per_type": None},
    ],
    "memtrack": [
        {"shortest": 5, "n": None, "max_events": None},
        {"shortest": 8, "n": None, "max_events": None},
        {"shortest": 14, "n": None, "max_events": None},
        {"shortest": None, "n": None, "max_events": None},
    ],
    "pmbench": [
        {"weeks": [42, 1]},
        {"weeks": [42, 1, 2, 3]},
        {"weeks": [*range(1, 12), 42]},
        {"weeks": [*range(1, 21), 42]},
    ],
    "triggerbench": [
        {"bins": ["base"], "n_per_dimension": 3},
        {"bins": ["base"], "n_per_dimension": 6},
        {"bins": ["base"], "n_per_dimension": 18},
        {"bins": ["base"], "n_per_dimension": None},
    ],
    "beam": [
        {"tiers": ["100k"]},
        {"tiers": ["100k"]},
        {"tiers": ["100k"]},
        {"tiers": ["100k", "1m"]},
    ],
    "evermembench": [
        {"topics": ["01"], "n": None},
        {"topics": ["01", "02"], "n": None},
        {"topics": ALL_TOPICS, "n": None},
        {"topics": ALL_TOPICS, "n": None},
    ],
    "hipporag": [{"datasets": ALL_SETS, "n": None}] * 4,
    "custom": [{"episodes": 2}, {"episodes": 4}, {"episodes": 8}, {"episodes": None}],
}

EVERY_CELL = [(name, size) for name in ORDER for size in SIZES]


def effective(benchmark: str, options: Mapping[str, Any]) -> dict[str, Any]:
    extra = {"suites": ["provenance"]} if benchmark == "custom" else {}
    return MODELS[benchmark](**(extra | dict(options))).model_dump()


def test_the_size_names() -> None:
    assert SIZE_NAMES == SIZES


def test_the_classes_are_frozen_and_a_cut_keeps_all_by_default() -> None:
    assert (Cut().instances, Cut().probes, Cut().sources) == (None, None, None)
    plan = SIZED["locomo"].plans["small"]
    assert isinstance(plan, SizePlan)
    assert isinstance(SIZED["locomo"], SizedBenchmark)

    for made, field in [(Cut(), "probes"), (plan, "how"), (SIZED["locomo"], "name")]:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(made, field, None)


def test_every_registered_benchmark_has_sizes_in_the_order_of_the_table() -> None:
    # Other tests may register fakes; only the adapters of memh count.
    own = {
        name
        for name in adapter_names()
        if type(get_adapter(name)).__module__.startswith("memh.benchmarks.")
    }

    assert list(SIZED) == ORDER
    assert own == set(SIZED)


@pytest.mark.parametrize("name", ORDER)
def test_what_is_said_about_a_benchmark(name: str) -> None:
    sized = SIZED[name]

    assert (sized.name, sized.tests) == NAMES[name]
    assert sized.unit == ("days" if name == "pmbench" else "questions")
    assert sized.sampling == frozenset(SAMPLING[name])
    assert list(sized.types.items()) == TYPES[name]
    assert set(sized.plans) == set(SIZES)


@pytest.mark.parametrize(("name", "size"), EVERY_CELL)
def test_a_plan_of_the_table(name: str, size: str) -> None:
    at = SIZES.index(size)
    plan = SIZED[name].plans[size]  # type: ignore[index]

    assert plan.cut == CUTS[name][at]
    assert (plan.questions, plan.sources) == COUNTS[name][at]
    assert plan.how == HOW[name][at]


@pytest.mark.parametrize(("name", "size"), EVERY_CELL)
def test_the_adapter_accepts_and_gets_the_options_of_a_size(name: str, size: str) -> None:
    given = {"suites": ["provenance"]} if name == "custom" else {}

    options, cut = split_size(name, given | {"size": size})

    assert cut == CUTS[name][SIZES.index(size)]
    assert "size" not in options
    assert options == given | SIZED[name].plans[size].options  # type: ignore[index]
    found = effective(name, options)
    for key, expected in EFFECTIVE[name][SIZES.index(size)].items():
        got = found[key]
        if key == "weeks" and len(expected) > 4:  # the order of the long lists is left open
            got = sorted(got)
        assert got == expected, key


@pytest.mark.parametrize(
    ("name", "given"),
    [
        ("longmemeval", {"protocols": ["native", "trust"]}),
        ("locomo", {"protocols": ["native"], "corrected_key": False}),
        ("memtrack", {"context_reset": "n_steps:4"}),
        ("pmbench", {"context_reset": "none"}),
        ("custom", {"suites": ["commitments"], "seed": 9}),
    ],
)
@pytest.mark.parametrize("size", ["small", "full"])
def test_options_that_choose_no_sample_stand_beside_a_size(
    name: str, given: dict[str, Any], size: str
) -> None:
    mapping = given | {"size": size}
    before = dict(mapping)

    options, cut = split_size(name, MappingProxyType(mapping))

    assert options == given | SIZED[name].plans[size].options  # type: ignore[index]
    assert cut == CUTS[name][SIZES.index(size)]
    assert mapping == before
    # The result is the caller's own: changing it changes neither the table nor the next call.
    options["added"] = 1
    assert "added" not in split_size(name, mapping)[0]
    assert "added" not in SIZED[name].plans[size].options  # type: ignore[index]


@pytest.mark.parametrize(
    ("name", "given"),
    [
        ("longmemeval", {"setting": "M", "n_per_type": 4}),
        ("locomo", {}),
        ("custom", {"suites": ["provenance"], "episodes": 3}),
        ("no-such-benchmark", {"n": 1}),
    ],
)
def test_without_a_size_the_options_come_back_as_a_copy(name: str, given: dict[str, Any]) -> None:
    before = dict(given)

    options, cut = split_size(name, given)

    assert cut is None
    assert options == before
    assert options is not given
    options["added"] = 1
    assert given == before


@pytest.mark.parametrize("value", ["huge", "Small", "", None, 3, ["small"]])
@pytest.mark.parametrize("name", ["locomo", "beam"])
def test_an_unknown_size_is_refused_with_the_four_names(name: str, value: Any) -> None:
    with pytest.raises(ValueError) as caught:
        split_size(name, {"size": value})

    message = str(caught.value)
    assert str(value) in message
    for size in SIZES:
        assert size in message


def test_a_benchmark_without_sizes_is_refused() -> None:
    with pytest.raises(ValueError):
        split_size("no-such-benchmark", {"size": "small"})


@pytest.mark.parametrize(
    ("name", "given"),
    [
        ("longmemeval", {"setting": "S"}),
        ("longmemeval", {"n_per_type": None, "also": ["oracle"]}),
        ("memconflict", {"personas": 3, "n_per_type": 1}),
        ("memtrack", {"n": 3}),
        ("memtrack", {"max_events": 10}),
        ("memtrack", {"shortest": 5}),
        ("pmbench", {"weeks": [42]}),
        ("triggerbench", {"bins": ["base"], "n_per_dimension": 2}),
        ("beam", {"tiers": ["100k"]}),
        ("evermembench", {"topics": ["01"]}),
        ("evermembench", {"n": 5}),
        ("hipporag", {"datasets": ["musique"], "n": 5}),
        ("custom", {"suites": ["provenance"], "episodes": 2}),
    ],
)
def test_a_sampling_option_beside_a_size_is_named(name: str, given: dict[str, Any]) -> None:
    with pytest.raises(ValueError) as caught:
        split_size(name, given | {"size": "small"})

    message = str(caught.value)
    for word in ["size", *(set(given) & SAMPLING[name])]:
        assert re.search(rf"\b{word}\b", message), word


@pytest.mark.parametrize(
    ("name", "given", "named"),
    [
        ("longmemeval", {"setting": "S", "n_per_type": 1}, "setting, n_per_type"),
        ("memtrack", {"n": 3}, "n"),
        # An option that chooses no sample is not to be removed.
        ("pmbench", {"context_reset": "none", "weeks": [42]}, "weeks"),
    ],
)
def test_the_message_names_both_ways_out(name: str, given: dict[str, Any], named: str) -> None:
    with pytest.raises(ValueError) as caught:
        split_size(name, given | {"size": "small"})

    assert str(caught.value) == (f"size already chooses the sample; remove size, or remove {named}")


@pytest.mark.parametrize(
    ("name", "category", "label"), [(n, c, v) for n in ORDER for c, v in TYPES[n]]
)
def test_the_name_of_a_type(name: str, category: str, label: str) -> None:
    assert type_name(name, category) == label


@pytest.mark.parametrize(
    ("name", "category", "label"),
    [
        # The part before the first "/".
        ("triggerbench", "state_tracking/positive", "Keeping track"),
        ("triggerbench", "safe_coding/a/b", "Safe coding"),
        ("locomo", "temporal/extra", "Time"),
        # Neither is known: the category itself, readable.
        ("locomo", "new-kind_of_thing", "New kind of thing"),
        ("custom", "provenance", "Provenance"),
        ("custom", "open_commitment", "Open commitment"),
        ("beam", "other_kind/part", "Other kind/part"),
        ("no-such-benchmark", "single-hop", "Single hop"),
    ],
)
def test_the_name_of_a_type_by_its_first_part_or_itself(
    name: str, category: str, label: str
) -> None:
    assert type_name(name, category) == label


def test_sizes_imports_nothing_of_memh() -> None:
    script = (
        "import sys\n"
        "import memh.sizes\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'memh'))\n"
    )
    environment = os.environ | {"PYTHONPATH": str(Path(memh.__file__).resolve().parents[1])}

    done = subprocess.run(
        [sys.executable, "-c", script], env=environment, capture_output=True, text=True, timeout=60
    )

    assert done.stdout.strip() == "['memh', 'memh.sizes']", done.stderr
