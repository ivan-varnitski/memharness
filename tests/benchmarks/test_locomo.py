"""Tests for memh.benchmarks.locomo: the LoCoMo adapter, `trust` protocol."""

import json
import locale
import re
from collections.abc import Iterator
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
from memh.benchmarks.locomo import LoCoMo, LoCoMoOptions
from memh.schema import Probe, QAEpisode

Turn = dict[str, Any]
Sample = dict[str, Any]
Qa = dict[str, Any]
Row = dict[str, Any]

DATE = "1:56 pm on 8 May, 2023"
ID = "locomo-trust-conv-1"
ORIGINAL_ID = "locomo-trust-original-conv-1"

# Builders


def turn(dia_id: str, text: str = "hello", speaker: str = "Ann", **extra: Any) -> Turn:
    return {"speaker": speaker, "dia_id": dia_id, "text": text, **extra}


def qa(
    question: str = "What did Ann buy?",
    answer: str | int = "a kite",
    category: int = 4,
    evidence: list[str] | None = None,
) -> Qa:
    return {
        "question": question,
        "answer": answer,
        "evidence": [] if evidence is None else evidence,
        "category": category,
    }


def trap(question: str, adversarial_answer: str = "TRAP-ANSWER") -> Qa:
    """An adversarial item without an `answer`."""
    return {
        "question": question,
        "adversarial_answer": adversarial_answer,
        "evidence": [],
        "category": 5,
    }


def sample(
    sample_id: str = "conv-1",
    sessions: dict[int, list[Turn]] | None = None,
    items: list[Qa] | None = None,
    dates: dict[int, str] | None = None,
) -> Sample:
    """One conversation; sessions keep the given key order and share one date unless told."""
    if sessions is None:
        sessions = {1: [turn("D1:1")]}
    conversation: dict[str, Any] = {"speaker_a": "Ann", "speaker_b": "Bob"}
    for number, turns in sessions.items():
        conversation[f"session_{number}_date_time"] = (dates or {}).get(number, DATE)
        conversation[f"session_{number}"] = turns
    return {"sample_id": sample_id, "conversation": conversation, "qa": items or []}


def row(
    sample_index: int,
    item_index: int,
    question: str,
    error_type: str = "HALLUCINATION",
    evidence: list[str] | None = None,
    answer: str = "the corrected answer",
) -> Row:
    return {
        "question_id": f"locomo_{sample_index}_qa{item_index}",
        "question": question,
        "error_type": error_type,
        "correct_evidence": [] if evidence is None else evidence,
        "correct_answer": answer,
        "golden_answer": "not needed",
        "reasoning": "not needed",
    }


def write_data(data_dir: Path, samples: list[Sample], errors: list[Row] | None = None) -> None:
    (data_dir / "locomo10.json").write_text(
        json.dumps(samples, ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / "errors.json").write_text(
        json.dumps(errors or [], ensure_ascii=False), encoding="utf-8"
    )


def ref(instance_id: str) -> InstanceRef:
    return InstanceRef(benchmark="locomo", instance_id=instance_id, stratum="trust")


def load(
    data_dir: Path,
    one: Sample,
    errors: list[Row] | None = None,
    instance_id: str = ID,
) -> LoadedEpisode:
    write_data(data_dir, [one], errors)
    return LoCoMo().load(data_dir, ref(instance_id))


def load_items(data_dir: Path, items: list[Qa], errors: list[Row] | None = None) -> LoadedEpisode:
    return load(data_dir, sample(items=items), errors)


def probe_ids(loaded: LoadedEpisode) -> list[str]:
    return [p.probe_id for p in loaded.episode.probes]


def only_probe(loaded: LoadedEpisode) -> Probe:
    assert len(loaded.episode.probes) == 1
    return loaded.episode.probes[0]


def session_names(loaded: LoadedEpisode) -> list[str]:
    """Dataset IDs of the sources, in source order."""
    return [loaded.source_map[s.source_id] for s in loaded.episode.sources]


def evidence_sessions(loaded: LoadedEpisode, probe: Probe) -> list[str]:
    return [loaded.source_map[source_id] for source_id in probe.evidence_source_ids]


# The new LoadedEpisode field


def test_loaded_episode_probe_meta_defaults_to_empty() -> None:
    loaded = LoadedEpisode(
        episode=QAEpisode(instance="i", sources=[], probes=[]),
        source_map={},
    )
    assert loaded.probe_meta == {}


def test_loaded_episode_keeps_probe_meta() -> None:
    meta = {"p1": {"dialog_ids": ["D1:1"]}}
    loaded = LoadedEpisode(
        episode=QAEpisode(instance="i", sources=[], probes=[]),
        source_map={},
        probe_meta=meta,
    )
    assert loaded.probe_meta == meta


# Registration, options, files, prepare, notes


def test_adapter_is_registered() -> None:
    adapter = get_adapter("locomo")
    assert isinstance(adapter, LoCoMo)
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.name == "locomo"
    assert adapter.kind == "qa"


def test_option_defaults() -> None:
    options = LoCoMoOptions()
    assert options.protocols == ["trust"]
    assert options.corrected_key is True
    assert LoCoMoOptions(protocols=["trust"], corrected_key=False).corrected_key is False


def test_options_are_frozen() -> None:
    options = LoCoMoOptions()
    with pytest.raises(ValueError):
        options.corrected_key = False  # type: ignore[misc]


BAD_OPTIONS: list[dict[str, Any]] = [
    {"protocols": []},
    {"protocols": ["no-such-protocol"]},
    {"protocols": "trust"},
    {"setting": "M"},
    {"corrected": False},
]


@pytest.mark.parametrize("opts", BAD_OPTIONS)
def test_bad_options_are_rejected_everywhere(tmp_path: Path, opts: dict[str, Any]) -> None:
    write_data(tmp_path, [sample()])
    with pytest.raises(ValueError):
        LoCoMoOptions(**opts)
    with pytest.raises(ValueError):
        LoCoMo().files(opts)
    with pytest.raises(ValueError):
        LoCoMo().instances(tmp_path, opts, 0)


LOCOMO_FILE = DataFile(
    url="https://raw.githubusercontent.com/snap-research/locomo/"
    "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json",
    sha256="79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
    path="locomo10.json",
    licence="CC BY-NC 4.0",
    size=2805274,
)
ERRORS_FILE = DataFile(
    url="https://raw.githubusercontent.com/dial481/locomo-audit/"
    "35ec91f846612e4b312857f7b46ef283a50571ec/errors.json",
    sha256="f298ef46263fada20688a1d672be37d4f488c6da3b19343eea55ae5c1b5fe55e",
    path="errors.json",
    licence="CC BY-NC 4.0",
    size=150552,
)


@pytest.mark.parametrize("opts", [{}, {"corrected_key": True}])
def test_files_with_corrected_key(opts: dict[str, Any]) -> None:
    files = sorted(LoCoMo().files(opts), key=lambda f: f.path)
    assert files == [ERRORS_FILE, LOCOMO_FILE]


def test_files_with_original_key() -> None:
    assert LoCoMo().files({"corrected_key": False}) == [LOCOMO_FILE]


def test_prepare_does_nothing(tmp_path: Path) -> None:
    LoCoMo().prepare(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_notes_are_empty_with_corrected_key() -> None:
    assert LoCoMo().notes({}) == []
    assert LoCoMo().notes({"corrected_key": True}) == []


def test_notes_flag_the_original_key() -> None:
    notes = LoCoMo().notes({"corrected_key": False})
    assert len(notes) == 1
    assert "original" in notes[0].lower()
    assert "error" in notes[0].lower()


# instances


def test_instances_one_per_sample_in_file_order(tmp_path: Path) -> None:
    write_data(tmp_path, [sample("conv-30"), sample("conv-26"), sample("conv-5")])
    refs = LoCoMo().instances(tmp_path, {}, 0)
    assert refs == [
        InstanceRef(benchmark="locomo", instance_id=f"locomo-trust-{name}", stratum="trust")
        for name in ["conv-30", "conv-26", "conv-5"]
    ]
    assert LoCoMo().instances(tmp_path, {}, 12345) == refs


def test_instances_with_original_key_have_their_own_ids(tmp_path: Path) -> None:
    write_data(tmp_path, [sample("conv-30"), sample("conv-26")])
    refs = LoCoMo().instances(tmp_path, {"corrected_key": False}, 0)
    assert [r.instance_id for r in refs] == [
        "locomo-trust-original-conv-30",
        "locomo-trust-original-conv-26",
    ]
    assert [r.stratum for r in refs] == ["trust", "trust"]


@pytest.mark.parametrize("opts", [{}, {"corrected_key": False}])
def test_instances_without_data_say_to_fetch(tmp_path: Path, opts: dict[str, Any]) -> None:
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        LoCoMo().instances(tmp_path, opts, 0)


def test_instances_without_audit_file_say_to_fetch(tmp_path: Path) -> None:
    write_data(tmp_path, [sample()])
    (tmp_path / "errors.json").unlink()
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        LoCoMo().instances(tmp_path, {}, 0)


def test_original_key_does_not_need_the_audit_file(tmp_path: Path) -> None:
    write_data(tmp_path, [sample(items=[qa()])])
    (tmp_path / "errors.json").unlink()
    adapter = LoCoMo()
    refs = adapter.instances(tmp_path, {"corrected_key": False}, 0)
    loaded = adapter.load(tmp_path, refs[0])
    assert only_probe(loaded).gold_answers == ["a kite"]


# load: instance IDs


def test_load_picks_the_named_sample(tmp_path: Path) -> None:
    write_data(
        tmp_path,
        [
            sample("conv-1", items=[qa(answer="first")]),
            sample("conv-2", items=[qa(answer="second")]),
        ],
    )
    loaded = LoCoMo().load(tmp_path, ref("locomo-trust-conv-2"))
    assert loaded.episode.instance == "locomo-trust-conv-2"
    assert only_probe(loaded).gold_answers == ["second"]
    assert only_probe(loaded).probe_id == "locomo-trust-conv-2-q0"
    assert only_probe(loaded).instance_id == "locomo-trust-conv-2"
    assert [s.instance_id for s in loaded.episode.sources] == ["locomo-trust-conv-2"]


@pytest.mark.parametrize(
    "instance_id",
    [
        "",
        "conv-1",
        "locomo-conv-1",
        "locomo-trust-",
        "locomo-trust-nope",
        "locomo-trust-original-nope",
        "longmemeval-M-conv-1",
        "xlocomo-trust-conv-1",
        "locomo-trust-conv-1-q0",
    ],
)
def test_load_unknown_instance_is_a_value_error(tmp_path: Path, instance_id: str) -> None:
    write_data(tmp_path, [sample()])
    with pytest.raises(ValueError):
        LoCoMo().load(tmp_path, ref(instance_id))


# Sources


def test_sessions_are_ordered_by_number_not_by_text(tmp_path: Path) -> None:
    # All sessions share one date, so assign() keeps the order the adapter gives.
    sessions = {n: [turn(f"D{n}:1", f"text {n}")] for n in [10, 2, 11, 1, 9]}
    loaded = load(tmp_path, sample(sessions=sessions))
    assert session_names(loaded) == [
        "session_1",
        "session_2",
        "session_9",
        "session_10",
        "session_11",
    ]
    assert [s.content for s in loaded.episode.sources] == [
        "Ann: text 1",
        "Ann: text 2",
        "Ann: text 9",
        "Ann: text 10",
        "Ann: text 11",
    ]


def test_source_ids_are_opaque_and_mapped(tmp_path: Path) -> None:
    sessions = {1: [turn("D1:1")], 3: [turn("D3:1")]}
    loaded = load(tmp_path, sample(sessions=sessions))
    assert loaded.source_map == {"src-0001": "session_1", "src-0002": "session_3"}
    assert [s.source_id for s in loaded.episode.sources] == ["src-0001", "src-0002"]


def test_dates_without_a_session_and_empty_sessions_are_ignored(tmp_path: Path) -> None:
    one = sample(sessions={1: [turn("D1:1")], 2: [], 3: [turn("D3:1")]})
    one["conversation"]["session_4_date_time"] = DATE
    one["conversation"]["session_30_date_time"] = "not a date"
    loaded = load(tmp_path, one)
    assert session_names(loaded) == ["session_1", "session_3"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1:56 pm on 8 May, 2023", datetime(2023, 5, 8, 13, 56)),
        ("9:07 am on 21 January, 2022", datetime(2022, 1, 21, 9, 7)),
        ("12:05 am on 1 February, 2023", datetime(2023, 2, 1, 0, 5)),
        ("12:05 pm on 3 March, 2023", datetime(2023, 3, 3, 12, 5)),
        ("12:00 am on 30 April, 2023", datetime(2023, 4, 30, 0, 0)),
        ("11:59 pm on 31 December, 2023", datetime(2023, 12, 31, 23, 59)),
        ("1:00 am on 15 June, 2023", datetime(2023, 6, 15, 1, 0)),
        ("10:30 am on 4 July, 2023", datetime(2023, 7, 4, 10, 30)),
        ("7:45 pm on 19 August, 2023", datetime(2023, 8, 19, 19, 45)),
        ("8:18 pm on 9 September, 2023", datetime(2023, 9, 9, 20, 18)),
        ("4:33 pm on 13 October, 2023", datetime(2023, 10, 13, 16, 33)),
        ("6:02 am on 25 November, 2023", datetime(2023, 11, 25, 6, 2)),
    ],
)
def test_session_timestamp(tmp_path: Path, text: str, expected: datetime) -> None:
    loaded = load(tmp_path, sample(dates={1: text}))
    timestamp = loaded.episode.sources[0].timestamp
    assert timestamp == expected
    assert timestamp is not None and timestamp.tzinfo is None


@pytest.fixture
def german_time() -> Iterator[None]:
    old = locale.setlocale(locale.LC_TIME)
    try:
        locale.setlocale(locale.LC_TIME, "de_DE.UTF-8")
    except locale.Error:
        pytest.skip("locale de_DE.UTF-8 is not installed")
    try:
        yield
    finally:
        locale.setlocale(locale.LC_TIME, old)


def test_dates_do_not_depend_on_the_locale(tmp_path: Path, german_time: None) -> None:
    # May, October and December are Mai, Oktober and Dezember in German.
    months = ["May", "October", "December"]
    sessions = {n: [turn(f"D{n}:1")] for n in [1, 2, 3]}
    dates = {n: f"2:00 pm on 5 {month}, 2023" for n, month in enumerate(months, start=1)}
    loaded = load(tmp_path, sample(sessions=sessions, dates=dates))
    assert [s.timestamp for s in loaded.episode.sources] == [
        datetime(2023, month, 5, 14, 0) for month in [5, 10, 12]
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "8 May, 2023",
        "2023-05-08 13:56",
        "1:56 on 8 May, 2023",
        "1:56 pm on 8 Mai, 2023",
        "1:56 pm on May 8, 2023",
        "1:56 pm on 8 May, 2023 or so",
    ],
)
def test_unknown_date_form_is_a_value_error(tmp_path: Path, text: str) -> None:
    write_data(tmp_path, [sample(dates={1: text})])
    with pytest.raises(ValueError):
        LoCoMo().load(tmp_path, ref(ID))


def test_source_fixed_fields(tmp_path: Path) -> None:
    # Bob speaks first; the participants still go speaker_a, speaker_b.
    loaded = load(tmp_path, sample(sessions={1: [turn("D1:1", speaker="Bob")]}))
    source = loaded.episode.sources[0]
    assert source.platform == "chat"
    assert source.participants == ["Ann", "Bob"]
    assert source.channel is None
    assert source.scope_labels == []
    assert source.meta == {}


def test_content_is_one_line_per_turn_with_blank_lines(tmp_path: Path) -> None:
    turns = [
        turn("D1:1", "Hey Bob!"),
        turn("D1:2", "Hi: how are you?", speaker="Bob"),
        turn("D1:3", "Fine, at the café."),
    ]
    loaded = load(tmp_path, sample(sessions={1: turns}))
    assert loaded.episode.sources[0].content == (
        "Ann: Hey Bob!\n\nBob: Hi: how are you?\n\nAnn: Fine, at the café."
    )


def test_content_shows_photo_captions(tmp_path: Path) -> None:
    turns = [
        turn("D1:1", "So inspiring!", blip_caption="a photo of a dog", img_url=["u"]),
        turn("D1:2", "Nice.", speaker="Bob", blip_caption=""),
        turn("D1:3", "Look.", img_url=["u"], query="q"),
    ]
    loaded = load(tmp_path, sample(sessions={1: turns}))
    assert loaded.episode.sources[0].content == (
        "Ann: So inspiring! [shares a photo: a photo of a dog]\n\nBob: Nice.\n\nAnn: Look."
    )


def test_episode_leaks_no_ids_queries_urls_or_trap_answers(tmp_path: Path) -> None:
    turns = [
        turn(
            "D1:1",
            "Look at this.",
            blip_caption="a red boat",
            img_url=["https://example.invalid/SECRET-URL.jpg"],
            query="SECRET-QUERY",
            **{"re-download": True},
        ),
        turn("D1:2", "Nice.", speaker="Bob"),
    ]
    items = [
        qa(evidence=["D1:1", "D1:2"]),
        trap("What did Bob sell?", "SECRET-TRAP"),
    ]
    loaded = load(tmp_path, sample(sessions={1: turns}, items=items))
    assert len(loaded.episode.probes) == 2
    dumped = loaded.episode.model_dump_json()
    for secret in ["SECRET-URL", "SECRET-QUERY", "SECRET-TRAP", "re-download"]:
        assert secret not in dumped
    assert re.search(r"D:?\d+:\d+", dumped) is None


# Probes


@pytest.mark.parametrize(
    ("number", "name", "tags"),
    [
        (1, "multi-hop", []),
        (2, "temporal", ["temporal"]),
        (3, "open-domain", []),
        (4, "single-hop", []),
        (5, "adversarial", []),  # with an `answer` it is an ordinary item
    ],
)
def test_answerable_probe_of_each_category(
    tmp_path: Path, number: int, name: str, tags: list[str]
) -> None:
    loaded = load_items(tmp_path, [qa("  Où is Bob?  ", "in Riga", number)])
    probe = only_probe(loaded)
    assert probe.question == "  Où is Bob?  "
    assert probe.gold_answers == ["in Riga"]
    assert probe.answer_kind == "free"
    assert probe.category == name
    assert probe.trust_tags == tags


@pytest.mark.parametrize("number", [0, 6, -1])
def test_unknown_category_is_a_value_error(tmp_path: Path, number: int) -> None:
    write_data(tmp_path, [sample(items=[qa(category=number)])])
    with pytest.raises(ValueError):
        LoCoMo().load(tmp_path, ref(ID))


def test_integer_answer_becomes_text(tmp_path: Path) -> None:
    loaded = load_items(tmp_path, [qa(answer=2022, category=2)])
    assert only_probe(loaded).gold_answers == ["2022"]


def test_adversarial_item_without_answer_is_unanswerable(tmp_path: Path) -> None:
    loaded = load_items(tmp_path, [trap("What did Bob sell?")])
    probe = only_probe(loaded)
    assert probe.answer_kind == "unanswerable"
    assert probe.gold_answers == []
    assert probe.trust_tags == ["abstention"]
    assert probe.category == "adversarial"
    assert "TRAP-ANSWER" not in loaded.model_dump_json()


def test_adversarial_item_with_both_answers_uses_answer(tmp_path: Path) -> None:
    item = {**qa(answer="the real one", category=5), "adversarial_answer": "TRAP-ANSWER"}
    loaded = load_items(tmp_path, [item])
    assert only_probe(loaded).gold_answers == ["the real one"]
    assert only_probe(loaded).answer_kind == "free"
    assert only_probe(loaded).trust_tags == []
    assert "TRAP-ANSWER" not in loaded.model_dump_json()


# Left-out items


def test_repeated_item_is_left_out_without_shifting_ids(tmp_path: Path) -> None:
    items = [
        qa("Q one", "a", 4),
        qa("Q one", "a", 4, evidence=["D1:1"]),  # repeat, other evidence
        qa("Q two", "b", 4),
        qa("Q one", "a", 4),  # repeat again
        qa("Q three", "c", 4),
    ]
    loaded = load_items(tmp_path, items)
    assert probe_ids(loaded) == [f"{ID}-q0", f"{ID}-q2", f"{ID}-q4"]
    assert [p.question for p in loaded.episode.probes] == ["Q one", "Q two", "Q three"]
    assert loaded.episode.probes[0].evidence_source_ids == []  # the first one is kept
    assert set(loaded.probe_meta) == set(probe_ids(loaded))


@pytest.mark.parametrize(
    "second",
    [
        qa("Q", "another", 4),  # other answer
        qa("Q", "a", 1),  # other category
        qa("Other Q", "a", 4),  # other question
    ],
)
def test_item_differing_in_one_part_is_not_a_repeat(tmp_path: Path, second: Qa) -> None:
    loaded = load_items(tmp_path, [qa("Q", "a", 4), second])
    assert probe_ids(loaded) == [f"{ID}-q0", f"{ID}-q1"]


def test_repeated_unanswerable_item_is_left_out(tmp_path: Path) -> None:
    loaded = load_items(tmp_path, [trap("Q", "one trap"), trap("Q", "another trap")])
    assert probe_ids(loaded) == [f"{ID}-q0"]


@pytest.mark.parametrize("category", [4, 5])
def test_unanswerable_item_with_earlier_answerable_twin_is_left_out(
    tmp_path: Path, category: int
) -> None:
    loaded = load_items(tmp_path, [qa("Q", "a", category), trap("Q"), qa("Other", "b")])
    assert probe_ids(loaded) == [f"{ID}-q0", f"{ID}-q2"]


def test_unanswerable_item_with_later_answerable_twin_is_left_out(tmp_path: Path) -> None:
    loaded = load_items(tmp_path, [trap("Q"), trap("Lonely"), qa("Q", "a")])
    assert probe_ids(loaded) == [f"{ID}-q1", f"{ID}-q2"]
    assert [p.answer_kind for p in loaded.episode.probes] == ["unanswerable", "free"]


def test_left_out_rules_stay_within_one_sample(tmp_path: Path) -> None:
    write_data(
        tmp_path,
        [
            sample("conv-1", items=[qa("Q", "a"), qa("R", "r")]),
            sample("conv-2", items=[qa("Q", "a"), trap("R")]),
        ],
    )
    loaded = LoCoMo().load(tmp_path, ref("locomo-trust-conv-2"))
    assert probe_ids(loaded) == ["locomo-trust-conv-2-q0", "locomo-trust-conv-2-q1"]


# Evidence


def evidence_sample(evidence: list[str]) -> Sample:
    """Sessions 1, 8, 9, 11 and 30 become src-0001 to src-0005."""
    sessions = {
        1: [turn("D1:1"), turn("D1:2")],
        8: [turn("D8:6")],
        9: [turn("D9:17")],
        11: [turn("D11:26")],
        30: [turn("D30:5")],
    }
    return sample(sessions=sessions, items=[qa(evidence=evidence)])


@pytest.mark.parametrize(
    ("evidence", "dialog_ids", "sessions"),
    [
        (["D1:2"], ["D1:2"], [1]),
        (["D8:6; D9:17"], ["D8:6", "D9:17"], [8, 9]),
        (["D9:17 D8:6, D1:1"], ["D9:17", "D8:6", "D1:1"], [9, 8, 1]),
        (["D:11:26"], ["D11:26"], [11]),
        (["D30:05"], ["D30:5"], [30]),
        (["D08:06"], ["D8:6"], [8]),
        (["D"], [], []),
        ([""], [], []),
        ([], [], []),
        (["D", "D1:1"], ["D1:1"], [1]),
        # No such turn or no such session.
        (["D1:99", "D77:1", "D1:1"], ["D1:1"], [1]),
        # Repeats go, also when written differently; the first place counts.
        (["D30:5", "D1:1", "D30:05", "D1:1"], ["D30:5", "D1:1"], [30, 1]),
        # Two turns of one session give one source.
        (["D9:17", "D1:2", "D1:1"], ["D9:17", "D1:2", "D1:1"], [9, 1]),
    ],
)
def test_evidence(
    tmp_path: Path, evidence: list[str], dialog_ids: list[str], sessions: list[int]
) -> None:
    loaded = load(tmp_path, evidence_sample(evidence))
    probe = only_probe(loaded)
    assert loaded.probe_meta == {probe.probe_id: {"dialog_ids": dialog_ids}}
    assert evidence_sessions(loaded, probe) == [f"session_{n}" for n in sessions]


def test_evidence_session_is_the_one_that_holds_the_turn(tmp_path: Path) -> None:
    # The turn D1:7 sits in session_2, whatever its number says.
    sessions = {1: [turn("D1:1")], 2: [turn("D1:7")]}
    loaded = load(tmp_path, sample(sessions=sessions, items=[qa(evidence=["D1:7"])]))
    assert evidence_sessions(loaded, only_probe(loaded)) == ["session_2"]


def test_each_probe_has_its_own_probe_meta(tmp_path: Path) -> None:
    sessions = {1: [turn("D1:1")], 2: [turn("D2:1")]}
    items = [qa("Q1", evidence=["D2:1"]), qa("Q2", evidence=["D1:1"]), trap("Q3")]
    loaded = load(tmp_path, sample(sessions=sessions, items=items))
    assert loaded.probe_meta == {
        f"{ID}-q0": {"dialog_ids": ["D2:1"]},
        f"{ID}-q1": {"dialog_ids": ["D1:1"]},
        f"{ID}-q2": {"dialog_ids": []},
    }


# The corrected answer key


def audited_sample(items: list[Qa], sample_id: str = "conv-1") -> Sample:
    sessions = {1: [turn("D1:1")], 2: [turn("D2:1"), turn("D2:2")]}
    return sample(sample_id, sessions=sessions, items=items)


@pytest.mark.parametrize(
    "error_type", ["HALLUCINATION", "TEMPORAL_ERROR", "ATTRIBUTION_ERROR", "INCOMPLETE"]
)
def test_audit_row_replaces_evidence_and_answer(tmp_path: Path, error_type: str) -> None:
    one = audited_sample([qa("Q", "wrong", evidence=["D1:1"])])
    errors = [row(0, 0, "Q", error_type, ["D2:2"], "right")]
    loaded = load(tmp_path, one, errors)
    probe = only_probe(loaded)
    assert probe.gold_answers == ["right"]
    assert evidence_sessions(loaded, probe) == ["session_2"]
    assert loaded.probe_meta[probe.probe_id] == {"dialog_ids": ["D2:2"]}


def test_wrong_citation_replaces_only_the_evidence(tmp_path: Path) -> None:
    one = audited_sample([qa("Q", "kept", evidence=["D1:1"])])
    errors = [row(0, 0, "Q", "WRONG_CITATION", ["D2:1"], "must not be used")]
    loaded = load(tmp_path, one, errors)
    probe = only_probe(loaded)
    assert probe.gold_answers == ["kept"]
    assert evidence_sessions(loaded, probe) == ["session_2"]
    assert loaded.probe_meta[probe.probe_id] == {"dialog_ids": ["D2:1"]}


def test_audit_evidence_follows_the_evidence_rules(tmp_path: Path) -> None:
    one = audited_sample([qa("Q", evidence=["D1:1"])])
    errors = [row(0, 0, "Q", evidence=["D2:02", "D9:9", "D2:1", "D2:2"])]
    loaded = load(tmp_path, one, errors)
    probe = only_probe(loaded)
    assert loaded.probe_meta[probe.probe_id] == {"dialog_ids": ["D2:2", "D2:1"]}
    assert evidence_sessions(loaded, probe) == ["session_2"]


def test_empty_audit_evidence_still_replaces(tmp_path: Path) -> None:
    one = audited_sample([qa("Q", evidence=["D1:1"])])
    loaded = load(tmp_path, one, [row(0, 0, "Q", evidence=[])])
    probe = only_probe(loaded)
    assert probe.evidence_source_ids == []
    assert loaded.probe_meta[probe.probe_id] == {"dialog_ids": []}


def test_audit_row_is_matched_by_sample_and_item_index(tmp_path: Path) -> None:
    items = [qa("Q0", "a0"), qa("Q1", "a1")]
    write_data(
        tmp_path,
        [audited_sample(items, "conv-26"), audited_sample(items, "conv-30")],
        [row(1, 1, "Q1", answer="fixed")],
    )
    first = LoCoMo().load(tmp_path, ref("locomo-trust-conv-26"))
    second = LoCoMo().load(tmp_path, ref("locomo-trust-conv-30"))
    assert [p.gold_answers for p in first.episode.probes] == [["a0"], ["a1"]]
    assert [p.gold_answers for p in second.episode.probes] == [["a0"], ["fixed"]]


def test_original_key_ignores_the_audit(tmp_path: Path) -> None:
    one = audited_sample([qa("Q", "original", evidence=["D1:1"])])
    errors = [row(0, 0, "Q", evidence=["D2:1"], answer="corrected")]
    loaded = load(tmp_path, one, errors, ORIGINAL_ID)
    probe = only_probe(loaded)
    assert loaded.episode.instance == ORIGINAL_ID
    assert probe.probe_id == f"{ORIGINAL_ID}-q0"
    assert probe.gold_answers == ["original"]
    assert evidence_sessions(loaded, probe) == ["session_1"]
    assert loaded.probe_meta == {probe.probe_id: {"dialog_ids": ["D1:1"]}}


@pytest.mark.parametrize(
    "bad",
    [
        row(0, 0, "A different question"),
        row(0, 0, "A different question", "WRONG_CITATION"),
        row(0, 1, "Q"),  # there is only item 0
        row(0, 99, "Q"),
        row(7, 0, "Q"),  # there is only sample 0
    ],
)
def test_audit_row_that_does_not_fit_is_a_value_error(tmp_path: Path, bad: Row) -> None:
    write_data(tmp_path, [audited_sample([qa("Q")])], [bad])
    with pytest.raises(ValueError):
        LoCoMo().load(tmp_path, ref(ID))


def test_repeats_are_judged_by_the_original_answers_equal(tmp_path: Path) -> None:
    # Equal originals stay a repeat although the audit changes the second answer.
    one = audited_sample([qa("Q", "same"), qa("Q", "same")])
    loaded = load(tmp_path, one, [row(0, 1, "Q", answer="changed")])
    assert probe_ids(loaded) == [f"{ID}-q0"]
    assert only_probe(loaded).gold_answers == ["same"]


def test_repeats_are_judged_by_the_original_answers_different(tmp_path: Path) -> None:
    # Different originals are no repeat although the audit makes the answers equal.
    one = audited_sample([qa("Q", "first"), qa("Q", "second")])
    loaded = load(tmp_path, one, [row(0, 1, "Q", answer="first")])
    assert probe_ids(loaded) == [f"{ID}-q0", f"{ID}-q1"]
    assert [p.gold_answers for p in loaded.episode.probes] == [["first"], ["first"]]
