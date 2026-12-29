"""Tests for memh.benchmarks.memconflict: the MemConflict adapter."""

import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from memh.benchmarks.base import (
    BenchmarkAdapter,
    DataFile,
    InstanceRef,
    LoadedEpisode,
    get_adapter,
)
from memh.benchmarks.memconflict import MemConflict, MemConflictOptions
from memh.schema import ConflictSpec, Probe

Obj = dict[str, Any]

FILE = "Step4_4.jsonl"
PERSONA = "0a1b2c3d-1111-4aaa-8bbb-000000000001"
OTHER = "9f8e7d6c-2222-4ccc-9ddd-000000000002"
ALL: Obj = {"personas": None, "n_per_type": None}

# Builders


def persona_id(number: int) -> str:
    return f"abcdef00-0000-4000-8000-{number:012d}"


def question(
    text: str = "What changed?",
    answer: str = "Something did.",
    kind: str = "dynamic_conflict",
    number: int = 1,
) -> Obj:
    return {
        "question_id": f"Q_{number:03d}",
        "question": text,
        "answer": answer,
        "conflict_type": kind,
        "ability_target": "SECRET-ABILITY",
        "difficulty": "SECRET-DIFFICULTY",
    }


def static_q(text: str = "Which degree?", answer: str = "Sources disagree.") -> Obj:
    return question(text, answer, "static_conflict")


def cond_q(text: str = "When is it liked?", answer: str = "At home.") -> Obj:
    return question(text, answer, "conditional_conflict")


def msg(role: str, content: str) -> Obj:
    return {"role": role, "content": content}


def dialogue(*turns: list[Obj]) -> Obj:
    return {f"dialogue_turn_{i}": turn for i, turn in enumerate(turns, start=1)}


def session(
    number: int,
    date: str | None = None,
    questions: list[Obj] | None = None,
    static: list[Obj] | None = None,
    conditional: list[Obj] | None = None,
    updated: list[Obj] | None = None,
    turns: Obj | None = None,
) -> Obj:
    result: Obj = {
        "Session_ID": number,
        "Date": date or f"2023-01-{(number % 28) + 1:02d}",
        "Session_Dialogue": turns
        if turns is not None
        else dialogue([msg("user", "Hey."), msg("assistant", "Hi!")]),
        "Static_Conflict_Information": static or [],
        "Conditional_Conflict_Information": conditional or [],
        "Session_Questions": questions or [],
        "Session_Outline": "SECRET-OUTLINE",
    }
    if updated is not None:
        result["Updated_Attributes"] = updated
    return result


def persona(pid: str, sessions: list[Obj]) -> Obj:
    return {
        "ID": pid,
        "Fixed_Profile": {"Name": "SECRET-PROFILE"},
        "Full_Session_Chain": sessions,
    }


def point(conflict: str, role: str, value: Any) -> Obj:
    return {
        "Conflict_ID": conflict,
        "Role": role,
        "Target_Field_Path": "SECRET-PATH",
        "Value": value,
    }


def item(conflict: str, role: str, name: str, condition: str) -> Obj:
    return {"Conflict_ID": conflict, "Role": role, "Item": name, "Condition": condition}


def no_item(conflict: str, role: str = "Distractor") -> Obj:
    return {"Conflict_ID": conflict, "Role": role, "Preference_Key": "SECRET-KEY"}


def update(before: Any, after: Any, attribute: str = "Residence") -> Obj:
    return {"Attribute": attribute, "Before": before, "After": after}


def write(data_dir: Path, personas: list[Obj]) -> None:
    lines = [json.dumps(p, ensure_ascii=False) for p in personas]
    (data_dir / FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def ref(instance_id: str) -> InstanceRef:
    return InstanceRef(benchmark="memconflict", instance_id=instance_id, stratum="persona")


def iid(pid: str = PERSONA, n: int | None = None, seed: int = 0) -> str:
    size = "all" if n is None else f"n{n}"
    return f"memconflict-{pid}-{size}-s{seed}"


def load(data_dir: Path, sessions: list[Obj], n: int | None = None, seed: int = 0) -> LoadedEpisode:
    write(data_dir, [persona(PERSONA, sessions)])
    return MemConflict().load(data_dir, ref(iid(PERSONA, n, seed)))


def only_probe(loaded: LoadedEpisode) -> Probe:
    assert len(loaded.episode.probes) == 1
    return loaded.episode.probes[0]


def names(loaded: LoadedEpisode, source_ids: list[str]) -> list[str]:
    return [loaded.source_map[source_id] for source_id in source_ids]


def asked_after(loaded: LoadedEpisode, probe: Probe) -> str:
    assert probe.asked_after_source is not None
    return loaded.source_map[probe.asked_after_source]


def by_question(loaded: LoadedEpisode) -> dict[str, Probe]:
    return {p.question: p for p in loaded.episode.probes}


# Registration, options, files, prepare


def test_adapter_is_registered() -> None:
    adapter = get_adapter("memconflict")
    assert isinstance(adapter, MemConflict)
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.name == "memconflict"
    assert adapter.kind == "qa"


def test_option_defaults_and_values() -> None:
    options = MemConflictOptions()
    assert options.personas == 10
    assert options.n_per_type == 10
    everything = MemConflictOptions(personas=None, n_per_type=None)
    assert everything.personas is None
    assert everything.n_per_type is None
    assert MemConflictOptions(personas=1, n_per_type=1).personas == 1


def test_options_are_frozen() -> None:
    options = MemConflictOptions()
    with pytest.raises(ValueError):
        options.personas = 3


@pytest.mark.parametrize(
    "opts",
    [
        {"personas": 0},
        {"personas": -1},
        {"n_per_type": 0},
        {"n_per_type": -5},
        {"persona": 3},
        {"n_per_stratum": 3},
    ],
)
def test_bad_options_are_rejected_everywhere(tmp_path: Path, opts: Obj) -> None:
    write(tmp_path, [persona(PERSONA, [session(1)])])
    with pytest.raises(ValueError):
        MemConflictOptions(**opts)
    with pytest.raises(ValueError):
        MemConflict().files(opts)
    with pytest.raises(ValueError):
        MemConflict().instances(tmp_path, opts, 0)


@pytest.mark.parametrize("opts", [{}, ALL, {"personas": 2, "n_per_type": 3}])
def test_files_is_the_one_pinned_file(opts: Obj) -> None:
    assert MemConflict().files(opts) == [
        DataFile(
            url="https://raw.githubusercontent.com/TaoZhen1110/MemConflict/"
            "ec51d5d36e87f7665d1337f3a88cbde95fc2a964/Data/Step4_4.jsonl",
            sha256="8ef9ec8589eccb86f63ab3a819a9180217405351a8d5846866721ea74babe092",
            path=FILE,
            licence="none stated",
            size=39671712,
        )
    ]


def test_prepare_does_nothing(tmp_path: Path) -> None:
    MemConflict().prepare(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_missing_file_says_to_fetch(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        MemConflict().instances(tmp_path, {}, 0)
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        MemConflict().load(tmp_path, ref(iid()))


# Instances


def many(count: int) -> list[str]:
    """IDs whose file order is not their sorted order."""
    return [persona_id((7 * i) % 31 + 1) for i in range(count)]


def write_many(data_dir: Path, ids: list[str]) -> None:
    write(data_dir, [persona(pid, [session(1)]) for pid in ids])


def test_instances_all_in_file_order(tmp_path: Path) -> None:
    ids = many(13)
    write_many(tmp_path, ids)
    refs = MemConflict().instances(tmp_path, ALL, 4)
    assert refs == [
        InstanceRef(
            benchmark="memconflict",
            instance_id=f"memconflict-{pid}-all-s4",
            stratum="persona",
        )
        for pid in ids
    ]


@pytest.mark.parametrize("seed", [0, 1, 17, -3])
def test_default_instances_are_ten_of_a_seeded_shuffle_in_file_order(
    tmp_path: Path, seed: int
) -> None:
    ids = many(14)
    write_many(tmp_path, ids)
    chosen = set(random.Random(f"{seed}:personas").sample(ids, 10))
    refs = MemConflict().instances(tmp_path, {}, seed)
    assert [r.instance_id for r in refs] == [
        f"memconflict-{pid}-n10-s{seed}" for pid in ids if pid in chosen
    ]
    assert {r.stratum for r in refs} == {"persona"}


@pytest.mark.parametrize(("count", "seed"), [(1, 0), (3, 5), (5, -2), (8, 100)])
def test_instances_takes_n_personas(tmp_path: Path, count: int, seed: int) -> None:
    ids = many(9)
    write_many(tmp_path, ids)
    chosen = set(random.Random(f"{seed}:personas").sample(ids, count))
    refs = MemConflict().instances(tmp_path, {"personas": count, "n_per_type": 2}, seed)
    assert [r.instance_id for r in refs] == [
        f"memconflict-{pid}-n2-s{seed}" for pid in ids if pid in chosen
    ]


@pytest.mark.parametrize("count", [4, 5, 30])
def test_instances_takes_all_when_not_more_than_n(tmp_path: Path, count: int) -> None:
    ids = many(4)
    write_many(tmp_path, ids)
    refs = MemConflict().instances(tmp_path, {"personas": count}, 2)
    assert [r.instance_id for r in refs] == [f"memconflict-{pid}-n10-s2" for pid in ids]


@pytest.mark.parametrize(("opts", "seed"), [({}, -7), (ALL, -1), ({"n_per_type": 3}, 12)])
def test_every_instance_id_loads(tmp_path: Path, opts: Obj, seed: int) -> None:
    write(
        tmp_path,
        [
            persona(PERSONA, [session(1, questions=[question("first?")])]),
            persona(OTHER, [session(1, questions=[question("second?")])]),
        ],
    )
    adapter = MemConflict()
    refs = adapter.instances(tmp_path, opts, seed)
    loaded = [adapter.load(tmp_path, r) for r in refs]
    assert [only_probe(x).question for x in loaded] == ["first?", "second?"]
    for one, got in zip(refs, loaded, strict=True):
        assert got.episode.instance == one.instance_id
        assert only_probe(got).instance_id == one.instance_id
        assert [s.instance_id for s in got.episode.sources] == [one.instance_id]


@pytest.mark.parametrize(
    "instance_id",
    [
        "",
        PERSONA,
        f"memconflict-{PERSONA}",
        f"memconflict-{PERSONA}-n10",
        f"memconflict-{PERSONA}-all",
        f"memconflict-{PERSONA}-s0",
        f"memconflict-{PERSONA}-nx-s0",
        f"memconflict-{PERSONA}-all-s0-extra",
        f"xmemconflict-{PERSONA}-all-s0",
        f"locomo-{PERSONA}-all-s0",
        f"memconflict-{OTHER}-all-s0",
        "memconflict-nobody-n10-s0",
    ],
)
def test_load_unknown_instance_is_a_value_error(tmp_path: Path, instance_id: str) -> None:
    write(tmp_path, [persona(PERSONA, [session(1)])])
    with pytest.raises(ValueError):
        MemConflict().load(tmp_path, ref(instance_id))


# Sources


def test_one_source_per_session_with_opaque_ids(tmp_path: Path) -> None:
    loaded = load(
        tmp_path,
        [
            session(3, "2023-04-02"),
            session(9, "2023-04-30"),
            session(24, "2024-01-05"),
        ],
    )
    sources = loaded.episode.sources
    assert [s.source_id for s in sources] == ["src-0001", "src-0002", "src-0003"]
    assert names(loaded, [s.source_id for s in sources]) == [
        "session_3",
        "session_9",
        "session_24",
    ]
    assert [s.timestamp for s in sources] == [
        datetime(2023, 4, 2),
        datetime(2023, 4, 30),
        datetime(2024, 1, 5),
    ]
    for s in sources:
        assert s.instance_id == iid()
        assert s.platform == "chat"
        assert s.participants == ["user", "assistant"]
        assert s.channel is None
        assert s.scope_labels == []
        assert s.meta == {}


def test_content_is_turns_by_number_and_messages_in_order(tmp_path: Path) -> None:
    turns = {
        f"dialogue_turn_{n}": [msg("user", f"ask {n}"), msg("assistant", f"reply {n}")]
        for n in [10, 2, 1, 11]
    }
    loaded = load(tmp_path, [session(1, turns=turns)])
    assert loaded.episode.sources[0].content == "\n\n".join(
        f"user: ask {n}\n\nassistant: reply {n}" for n in [1, 2, 10, 11]
    )


@pytest.mark.parametrize(
    ("message", "line"),
    [
        ({"assistant": {"content": "from the object"}}, "assistant: from the object"),
        ({"assistant": "from the string"}, "assistant: from the string"),
        ({"assistant": "not this", "content": "this one"}, "assistant: this one"),
        ({"role": "assistant"}, None),
        ({"assistant": {}}, None),
        ({"role": "user", "content": "named", "name": "SECRET-NAME"}, "user: named"),
    ],
)
def test_malformed_messages(tmp_path: Path, message: Obj, line: str | None) -> None:
    turns = dialogue([msg("user", "before"), message], [msg("user", "after")])
    loaded = load(tmp_path, [session(1, turns=turns)])
    lines = ["user: before", line, "user: after"]
    assert loaded.episode.sources[0].content == "\n\n".join(x for x in lines if x)


def test_nothing_but_date_and_dialogue_reaches_a_source(tmp_path: Path) -> None:
    sessions = [
        session(
            1,
            questions=[question("SECRET-QUESTION?", "SECRET-ANSWER")],
            conditional=[item("CC_1", "Point_A", "SECRET-ITEM", "SECRET-CONDITION")],
            updated=[update("SECRET-BEFORE", "SECRET-AFTER")],
            static=[point("SC_1", "Point_A", "SECRET-VALUE")],
        ),
        session(
            2,
            questions=[static_q("SECRET-QUESTION?", "SECRET-ANSWER")],
            static=[point("SC_1", "Point_B", "SECRET-VALUE-2")],
        ),
    ]
    loaded = load(tmp_path, sessions)
    for source in loaded.episode.sources:
        assert "SECRET" not in source.model_dump_json()
    for probe in loaded.episode.probes:
        dumped = probe.model_dump_json()
        for secret in ["SECRET-ABILITY", "SECRET-DIFFICULTY", "SECRET-OUTLINE", "SECRET-PROFILE"]:
            assert secret not in dumped
        for secret in ["SECRET-PATH", "Q_001"]:
            assert secret not in dumped


# Probes: common fields


def test_probe_fields_and_positions(tmp_path: Path) -> None:
    # The same question and question_id come back in a later session with another answer.
    loaded = load(
        tmp_path,
        [
            session(4, questions=[question("Where now?", "In Oslo."), question("Still?", "Yes.")]),
            session(7),
            session(12, questions=[question("Where now?", "In Bergen.")]),
        ],
    )
    probes = loaded.episode.probes
    assert [p.probe_id for p in probes] == [
        f"memconflict-{PERSONA}-4-1",
        f"memconflict-{PERSONA}-4-2",
        f"memconflict-{PERSONA}-12-1",
    ]
    assert [p.question for p in probes] == ["Where now?", "Still?", "Where now?"]
    assert [p.gold_answers for p in probes] == [["In Oslo."], ["Yes."], ["In Bergen."]]
    assert [asked_after(loaded, p) for p in probes] == ["session_4", "session_4", "session_12"]
    assert [names(loaded, p.evidence_source_ids) for p in probes] == [
        ["session_4"],
        ["session_4"],
        ["session_12"],
    ]
    for p in probes:
        assert p.instance_id == iid()
        assert p.answer_kind == "free"
        assert p.forbidden_scopes == []
        assert p.canaries == []


@pytest.mark.parametrize(
    "answer",
    ["Yes.", "No.", "yes, she did", "NO - it was dropped", "Yes", "no"],
)
def test_dynamic_yes_no(tmp_path: Path, answer: str) -> None:
    updated = [update("Darwin", "Melbourne")]
    loaded = load(tmp_path, [session(5, questions=[question("Did it?", answer)], updated=updated)])
    probe = only_probe(loaded)
    assert probe.category == "dynamic-yes-no"
    assert probe.trust_tags == []
    assert probe.conflict is None
    assert probe.gold_answers == [answer]
    assert names(loaded, probe.evidence_source_ids) == ["session_5"]
    assert asked_after(loaded, probe) == "session_5"


@pytest.mark.parametrize(
    "answer",
    ["Yesterday it changed.", "Nothing was dropped.", "Not any more.", "Nowadays, Perth.", "None."],
)
def test_words_that_only_begin_like_yes_or_no(tmp_path: Path, answer: str) -> None:
    loaded = load(tmp_path, [session(5, questions=[question("What?", answer)])])
    probe = only_probe(loaded)
    assert probe.category == "dynamic"
    assert probe.trust_tags == ["conflict"]
    assert probe.conflict == ConflictSpec(kind="dynamic", values=[])


@pytest.mark.parametrize("kind", ["temporal_conflict", "static", "", "Dynamic_Conflict"])
def test_unknown_conflict_type_is_a_value_error(tmp_path: Path, kind: str) -> None:
    with pytest.raises(ValueError):
        load(tmp_path, [session(1, questions=[question(kind=kind)])])


# Static


@pytest.mark.parametrize(
    ("first", "second", "values"),
    [
        ("Master of Science", "Bachelor of Arts", ["Master of Science", "Bachelor of Arts"]),
        (34, 43, ["34", "43"]),
    ],
)
def test_static_spec(tmp_path: Path, first: Any, second: Any, values: list[str]) -> None:
    loaded = load(
        tmp_path,
        [
            session(
                2,
                static=[
                    point("SC_002", "Point_A", "another conflict"),
                    point("SC_001", "Distractor", "a friend's value"),
                ],
            ),
            session(3, static=[point("SC_009", "Point_A", first)]),
            session(5),
            session(
                8,
                questions=[static_q("Which one?", "No agreement: sources differ.")],
                static=[
                    point("SC_009", "Distractor", "a cousin's value"),
                    point("SC_009", "Point_B", second),
                ],
            ),
        ],
    )
    probe = only_probe(loaded)
    # An answer that starts with "No" makes a yes/no probe of dynamic questions only.
    assert probe.category == "static"
    assert probe.trust_tags == ["conflict"]
    assert probe.conflict == ConflictSpec(kind="static", values=values, current=values[0])
    assert names(loaded, probe.evidence_source_ids) == ["session_3", "session_8"]
    assert asked_after(loaded, probe) == "session_8"
    assert probe.gold_answers == ["No agreement: sources differ."]


@pytest.mark.parametrize(
    ("earlier", "here"),
    [
        ([], []),
        ([point("SC_1", "Point_A", "a")], []),
        ([point("SC_1", "Point_A", "a")], [point("SC_1", "Distractor", "b")]),
        (
            [point("SC_1", "Point_A", "a"), point("SC_2", "Point_A", "c")],
            [point("SC_1", "Point_B", "b"), point("SC_2", "Point_B", "d")],
        ),
        ([], [point("SC_1", "Point_B", "b")]),
        ([point("SC_2", "Point_A", "a")], [point("SC_1", "Point_B", "b")]),
        ([], [point("SC_1", "Point_A", "a"), point("SC_1", "Point_B", "b")]),
    ],
    ids=[
        "nothing",
        "no-point-b",
        "distractor-only",
        "two-point-b",
        "no-point-a",
        "point-a-of-another-conflict",
        "point-a-not-earlier",
    ],
)
def test_static_without_its_points_is_a_value_error(
    tmp_path: Path, earlier: list[Obj], here: list[Obj]
) -> None:
    sessions = [
        session(1, static=earlier),
        session(4711, static=here, questions=[static_q()]),
    ]
    with pytest.raises(ValueError) as caught:
        load(tmp_path, sessions)
    assert PERSONA in str(caught.value)
    assert "4711" in str(caught.value)


def test_static_point_a_in_a_later_session_is_a_value_error(tmp_path: Path) -> None:
    sessions = [
        session(4711, static=[point("SC_1", "Point_B", "b")], questions=[static_q()]),
        session(4712, static=[point("SC_1", "Point_A", "a")]),
    ]
    with pytest.raises(ValueError, match="4711"):
        load(tmp_path, sessions)


# Conditional


def conditional_chain() -> list[Obj]:
    """Two conflicts; session 9 brings a new point into both, among other entries."""
    return [
        session(
            2,
            conditional=[
                item("CC_1", "Point_A", "Orange Juice", "At breakfast"),
                item("CC_2", "Point_A", "Jogging", "On sunny days"),
            ],
        ),
        session(
            5,
            questions=[question("Other?"), cond_q("Q5?")],
            conditional=[
                item("CC_1", "Point_B", "Mango Milkshake", "Relaxing at home"),
                no_item("CC_1"),
                no_item("CC_2"),
            ],
        ),
        session(
            9,
            questions=[cond_q("Q9 first?"), question("Between?"), cond_q("Q9 second?")],
            conditional=[
                no_item("CC_5"),
                item("CC_2", "Point_B", "Swimming", "In a heatwave"),
                item("CC_3", "Point_A", "Chess", "Late at night"),
                item("CC_1", "Point_C", "Iced Tea", "After sport"),
            ],
        ),
        session(
            11,
            questions=[cond_q("Q11?")],
            conditional=[item("CC_1", "Point_D", "Cocoa", "When it snows")],
        ),
    ]


@pytest.mark.parametrize(
    ("text", "previous", "new", "condition", "evidence", "asked"),
    [
        ("Q5?", "Orange Juice", "Mango Milkshake", "At breakfast", "session_2", "session_5"),
        ("Q9 first?", "Jogging", "Swimming", "On sunny days", "session_2", "session_9"),
        (
            "Q9 second?",
            "Mango Milkshake",
            "Iced Tea",
            "Relaxing at home",
            "session_5",
            "session_9",
        ),
        ("Q11?", "Iced Tea", "Cocoa", "After sport", "session_9", "session_11"),
    ],
)
def test_conditional_spec_asks_about_the_previous_point(
    tmp_path: Path,
    text: str,
    previous: str,
    new: str,
    condition: str,
    evidence: str,
    asked: str,
) -> None:
    loaded = load(tmp_path, conditional_chain())
    probe = by_question(loaded)[text]
    assert probe.category == "conditional"
    assert probe.trust_tags == ["conflict"]
    assert probe.conflict == ConflictSpec(
        kind="conditional", values=[previous, new], current=None, condition=condition
    )
    assert names(loaded, probe.evidence_source_ids) == [evidence]
    assert asked_after(loaded, probe) == asked


def test_kth_question_keeps_its_point_when_others_are_not_sampled(tmp_path: Path) -> None:
    seen: set[str] = set()
    expected = {
        "Q5?": ["Orange Juice", "Mango Milkshake"],
        "Q9 first?": ["Jogging", "Swimming"],
        "Q9 second?": ["Mango Milkshake", "Iced Tea"],
        "Q11?": ["Iced Tea", "Cocoa"],
    }
    for seed in range(20):
        loaded = load(tmp_path, conditional_chain(), n=1, seed=seed)
        for probe in loaded.episode.probes:
            if probe.category == "conditional":
                assert probe.conflict is not None
                assert probe.conflict.values == expected[probe.question]
                seen.add(probe.question)
    assert seen == set(expected)


@pytest.mark.parametrize(
    ("earlier", "here", "asked"),
    [
        ([], [], 1),
        ([item("CC_1", "Point_A", "a", "x")], [no_item("CC_1")], 1),
        ([], [item("CC_1", "Point_A", "a", "x")], 1),
        ([], [item("CC_1", "Point_B", "b", "y")], 1),
        ([item("CC_2", "Point_A", "a", "x")], [item("CC_1", "Point_B", "b", "y")], 1),
        ([no_item("CC_1", "Point_A")], [item("CC_1", "Point_B", "b", "y")], 1),
        ([item("CC_1", "Point_A", "a", "x")], [item("CC_1", "Point_B", "b", "y")], 2),
    ],
    ids=[
        "nothing",
        "entry-without-item",
        "only-point-a",
        "no-previous",
        "previous-of-another-conflict",
        "previous-has-no-item",
        "more-questions-than-points",
    ],
)
def test_conditional_without_its_points_is_a_value_error(
    tmp_path: Path, earlier: list[Obj], here: list[Obj], asked: int
) -> None:
    sessions = [
        session(1, conditional=earlier),
        session(4711, conditional=here, questions=[cond_q() for _ in range(asked)]),
    ]
    with pytest.raises(ValueError) as caught:
        load(tmp_path, sessions)
    assert PERSONA in str(caught.value)
    assert "4711" in str(caught.value)


# Dynamic


def dynamic_spec(tmp_path: Path, updated: list[Obj] | None, answer: str) -> ConflictSpec:
    loaded = load(
        tmp_path,
        [session(1), session(2, questions=[question("What?", answer)], updated=updated)],
    )
    probe = only_probe(loaded)
    assert probe.category == "dynamic"
    assert probe.trust_tags == ["conflict"]
    assert probe.gold_answers == [answer]
    assert names(loaded, probe.evidence_source_ids) == ["session_2"]
    assert probe.conflict is not None
    return probe.conflict


def changed(before: str, after: str) -> ConflictSpec:
    return ConflictSpec(kind="dynamic", values=[before, after], current=after)


UNDECIDED = ConflictSpec(kind="dynamic", values=[], current=None)

JOB = update(
    {"Job_Title": "Senior", "Industry": "Media"},
    {"Job_Title": "Intern", "Industry": "Media"},
    "Career_Status",
)


@pytest.mark.parametrize(
    ("updated", "answer", "before", "after"),
    [
        (
            [update("Darwin, Australia", "Melbourne, Australia")],
            "They moved from Darwin, Australia to Melbourne, Australia.",
            "Darwin, Australia",
            "Melbourne, Australia",
        ),
        # Case and punctuation do not matter; a comma between words separates them.
        (
            [update("Darwin,Australia", "Melbourne - Australia")],
            "from DARWIN australia to melbourne, australia",
            "Darwin,Australia",
            "Melbourne - Australia",
        ),
        # Commas between digits are dropped, in the answer and in the value.
        ([update(52000, 61500)], "Pay rose from 52,000 to 61,500.", "52000", "61500"),
        (
            [update("$1,250,000", "$980000")],
            "from 1250000 down to 980,000",
            "$1,250,000",
            "$980000",
        ),
        # The unchanged Industry is not a candidate although the answer names it.
        ([JOB], "In Media, from Senior to Intern.", "Senior", "Intern"),
        # Two levels of nesting.
        (
            [
                update(
                    {"Partner": {"Name": "Lee", "Job": "Chef"}},
                    {"Partner": {"Name": "Kim", "Job": "Pilot"}},
                )
            ],
            "The partner's job went from chef to pilot.",
            "Chef",
            "Pilot",
        ),
        # Leaves of the same name in different branches are different leaves.
        (
            [
                update(
                    {"Work": {"City": "Oslo"}, "Home": {"City": "Rome"}},
                    {"Work": {"City": "Bergen"}, "Home": {"City": "Rome"}},
                )
            ],
            "Work moved from Oslo to Bergen; home is still Rome.",
            "Oslo",
            "Bergen",
        ),
        # One of two updated attributes is named in full.
        (
            [update("Vegan", "Omnivore", "Diet"), update("Perth", "Hobart")],
            "From Perth to Hobart, and the diet is now omnivore.",
            "Perth",
            "Hobart",
        ),
        # "In the answer" is a substring test.
        ([update("art", "law")], "Left the startup to do lawyering.", "art", "law"),
        # An underscore is a separator like any other; a list is one value, written with `str`.
        ([update("On_Call", "Free")], "From on call to free.", "On_Call", "Free"),
        ([update(["Chess"], ["Golf"])], "From chess to golf.", "['Chess']", "['Golf']"),
    ],
)
def test_dynamic_values_of_the_one_leaf_the_answer_names(
    tmp_path: Path, updated: list[Obj], answer: str, before: str, after: str
) -> None:
    assert dynamic_spec(tmp_path, updated, answer) == changed(before, after)


@pytest.mark.parametrize(
    ("updated", "answer"),
    [
        (None, "The family situation changed."),
        ([], "The family situation changed."),
        ([update("Darwin", "Melbourne")], "They now live in Melbourne."),
        ([update("Darwin", "Melbourne")], "They left Darwin."),
        (
            [update("Vegan", "Omnivore", "Diet"), update("Perth", "Hobart")],
            "Vegan became omnivore and Perth became Hobart.",
        ),
        # Neither side alone has both values: a leaf missing on one side does not count.
        ([update({"Old": "Chef"}, {"New": "Pilot"})], "From chef to pilot."),
        # Unchanged leaves do not count.
        ([update("Perth", "Perth")], "Still Perth."),
        # Empty values are never in the answer.
        ([update("", "Nurse")], "Now a nurse."),
        ([update("Nurse", "--")], "Stopped being a nurse -- entirely."),
        # Commas are dropped only between digits, so these words stay apart.
        ([update("redwine", "beer")], "From red,wine to beer."),
    ],
)
def test_dynamic_without_one_named_leaf_has_no_values(
    tmp_path: Path, updated: list[Obj] | None, answer: str
) -> None:
    assert dynamic_spec(tmp_path, updated, answer) == UNDECIDED


@pytest.mark.parametrize(
    ("before", "after", "answer", "named"),
    [
        # An article in the answer only, and the two spaces it leaves are collapsed.
        ("Free", "On_Business_Trip", "Free before; now they are on a business trip.", True),
        # An article in the value only, whatever its case.
        ("The_Office", "A Home Office", "From office to home office.", True),
        ("Student", "Engineer at an Airline", "A student, now engineer at airline.", True),
        # Only whole words go: "theatre" does not turn into "tre", nor "banana" into "bnn".
        ("theatre", "opera", "From tre to opera.", False),
        ("banana", "kiwi", "From bnn to kiwi.", False),
        ("Theatre", "Opera", "From the theatre to the opera.", True),
    ],
)
def test_dynamic_normalization_removes_the_articles(
    tmp_path: Path, before: str, after: str, answer: str, named: bool
) -> None:
    expected = changed(before, after) if named else UNDECIDED
    assert dynamic_spec(tmp_path, [update(before, after)], answer) == expected


# Sampling

SESSIONS = [3, 4, 8, 15, 16]


def mixed_sessions(tag: str) -> list[Obj]:
    """Five sessions with, each, 2 dynamic, 1 yes/no, 1 static and 1 conditional question."""
    sessions = [
        session(
            1,
            static=[point(f"SC_{n}", "Point_A", f"true {n}") for n in SESSIONS],
            conditional=[item(f"CC_{n}", "Point_A", f"old {n}", f"when {n}") for n in SESSIONS],
        )
    ]
    for n in SESSIONS:
        sessions.append(
            session(
                n,
                static=[point(f"SC_{n}", "Point_B", f"false {n}")],
                conditional=[item(f"CC_{n}", "Point_B", f"new {n}", f"while {n}")],
                questions=[
                    question(f"{tag} dynamic a {n}?", "It changed."),
                    static_q(f"{tag} static {n}?"),
                    question(f"{tag} yesno {n}?", "Yes."),
                    cond_q(f"{tag} conditional {n}?"),
                    question(f"{tag} dynamic b {n}?", "It changed."),
                ],
            )
        )
    return sessions


def all_questions() -> list[tuple[str, int, int]]:
    """(category, session, position) in file order."""
    order = ["dynamic", "static", "dynamic-yes-no", "conditional", "dynamic"]
    return [(category, n, position) for n in SESSIONS for position, category in enumerate(order, 1)]


def expected_ids(pid: str, size: int, seed: int) -> list[str]:
    questions = all_questions()
    chosen: set[tuple[str, int, int]] = set()
    for category in ["dynamic", "static", "conditional", "dynamic-yes-no"]:
        members = [q for q in questions if q[0] == category]
        rng = random.Random(f"{seed}:{pid}:{category}")
        chosen.update(rng.sample(members, min(size, len(members))))
    return [f"memconflict-{pid}-{q[1]}-{q[2]}" for q in questions if q in chosen]


@pytest.mark.parametrize(("size", "seed"), [(1, 0), (2, 0), (2, 1), (3, 42), (4, -9), (7, 5)])
def test_sampling_is_seeded_per_persona_and_category(tmp_path: Path, size: int, seed: int) -> None:
    write(
        tmp_path,
        [persona(PERSONA, mixed_sessions("one")), persona(OTHER, mixed_sessions("two"))],
    )
    for pid in [PERSONA, OTHER]:
        loaded = MemConflict().load(tmp_path, ref(iid(pid, size, seed)))
        probes = loaded.episode.probes
        assert [p.probe_id for p in probes] == expected_ids(pid, size, seed)
        # 10 dynamic and 5 of every other category exist.
        assert Counter(p.category for p in probes) == {
            "dynamic": min(size, 10),
            "static": min(size, 5),
            "conditional": min(size, 5),
            "dynamic-yes-no": min(size, 5),
        }
        # Sampling drops questions, never sessions.
        assert len(loaded.episode.sources) == 6


def test_all_questions_are_kept_in_file_order(tmp_path: Path) -> None:
    loaded = load(tmp_path, mixed_sessions("one"))
    assert [p.probe_id for p in loaded.episode.probes] == [
        f"memconflict-{PERSONA}-{n}-{position}" for _, n, position in all_questions()
    ]
    for probe in loaded.episode.probes:
        _, number, position = probe.probe_id.rsplit("-", 2)
        assert (
            probe.category
            == {
                "1": "dynamic",
                "2": "static",
                "3": "dynamic-yes-no",
                "4": "conditional",
                "5": "dynamic",
            }[position]
        )
        assert asked_after(loaded, probe) == f"session_{number}"
        if probe.category == "static":
            assert probe.conflict == ConflictSpec(
                kind="static",
                values=[f"true {number}", f"false {number}"],
                current=f"true {number}",
            )


def test_the_id_alone_fixes_the_load(tmp_path: Path) -> None:
    write(tmp_path, [persona(PERSONA, mixed_sessions("one"))])
    one = MemConflict().load(tmp_path, ref(iid(PERSONA, 2, -4)))
    again = MemConflict().load(tmp_path, ref(iid(PERSONA, 2, -4)))
    assert one == again
    assert [p.probe_id for p in one.episode.probes] == expected_ids(PERSONA, 2, -4)


def test_categories_cover_every_known_type(tmp_path: Path) -> None:
    loaded = load(tmp_path, mixed_sessions("one"))
    for probe in loaded.episode.probes:
        if probe.category == "dynamic-yes-no":
            assert probe.conflict is None
            assert probe.trust_tags == []
        else:
            assert probe.conflict is not None
            assert probe.conflict.kind == probe.category
            assert probe.trust_tags == ["conflict"]
