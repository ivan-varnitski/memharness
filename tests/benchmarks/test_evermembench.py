"""Tests for memh.benchmarks.evermembench: the EverMemBench adapter."""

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
from memh.benchmarks.evermembench import EverMemBench, EverMemBenchOptions
from memh.schema import Probe, Source

Json = dict[str, Any]

TOPICS = ["01", "02", "03", "04", "05"]
TYPES = ["F_SH", "F_MH", "F_TP", "MA_C", "MA_P", "MA_U", "P_Style", "P_Skill", "P_Title"]
OPEN_TYPES = ["F_SH", "F_MH", "F_TP"]
DATE = "2025-01-09"
G1 = "Group 1"
G2 = "Group 2"
G3 = "Group 3"

# Builders


def msg(
    index: int, text: str = "Good morning.", speaker: str = "Ann Lee", time: str = "09:00:00"
) -> Json:
    """A message; `time` is the clock time, the day is filled in by `day`."""
    return {"speaker": speaker, "time": time, "dialogue": text, "message_index": index}


def day(date: str = DATE, topic: str = "01", **groups: list[Json] | None) -> Json:
    """One day; keywords g1, g2, g3 are the groups. A group not given is missing."""
    dialogues: Json = {}
    for key, messages in groups.items():
        name = f"Group {key[1:]}"
        if messages is None:
            dialogues[name] = None
        else:
            dialogues[name] = [{**m, "time": f"{date} {m['time']}"} for m in messages]
    return {"topic_id": topic, "date": date, "dialogues": dialogues}


def ref_to(date: str = DATE, group: str = G1, index: str = "1") -> Json:
    return {"date": date, "group": group, "message_index": index}


def qid(kind: str, number: int = 1, topic: str = "01") -> str:
    return f"{kind}_Top{topic}_{number:03d}"


def open_q(
    kind: str = "F_SH",
    number: int = 1,
    topic: str = "01",
    question: str | None = None,
    answer: str = "In Confluence.",
    refs: list[Json] | None = None,
) -> Json:
    return {
        "topic_id": topic,
        "id": qid(kind, number, topic),
        "Q": question or f"Open question {kind} {number}?",
        "A": answer,
        "R": [ref_to()] if refs is None else refs,
        "options": None,
    }


def choice_q(
    kind: str = "MA_C",
    number: int = 1,
    topic: str = "01",
    question: str = "Where is it planned?",
    answer: str = "D",
    options: dict[str, str] | None = None,
    refs: list[Json] | None = None,
) -> Json:
    return {
        "topic_id": topic,
        "id": qid(kind, number, topic),
        "Q": question,
        "A": answer,
        "R": [ref_to()] if refs is None else refs,
        "options": options
        or {"A": "In Feishu.", "B": "B. In Jira.", "C": "Nowhere.", "D": "In Confluence."},
    }


def question_of(kind: str, number: int, topic: str = "01") -> Json:
    """An open or a choice question, as the type has it."""
    if kind in OPEN_TYPES:
        return open_q(kind, number, topic)
    return choice_q(kind, number, topic, question=f"Choice question {kind} {number}?")


def questions_with(counts: dict[str, int], topic: str = "01") -> list[Json]:
    """Questions with the types interleaved in file order, the last type of TYPES first."""
    result = []
    for number in range(1, max(counts.values()) + 1):
        for kind in reversed(TYPES):
            if number <= counts.get(kind, 0):
                result.append(question_of(kind, number, topic))
    return result


def write_topic(
    data_dir: Path,
    topic: str = "01",
    days: list[Json] | None = None,
    questions: list[Json] | None = None,
) -> None:
    folder = data_dir / topic
    folder.mkdir(exist_ok=True)
    if days is None:
        days = [day(topic=topic, g1=[msg(1)])]
    if questions is None:
        questions = [open_q(topic=topic)]
    (folder / "dialogue.json").write_text(json.dumps(days, ensure_ascii=False), encoding="utf-8")
    (folder / f"qa_{topic}.json").write_text(
        json.dumps(questions, ensure_ascii=False), encoding="utf-8"
    )


def instance(instance_id: str, topic: str = "01") -> InstanceRef:
    return InstanceRef(benchmark="evermembench", instance_id=instance_id, stratum=topic)


def load(
    data_dir: Path,
    days: list[Json] | None = None,
    questions: list[Json] | None = None,
    instance_id: str = "evermembench-01-all-s0",
) -> LoadedEpisode:
    write_topic(data_dir, "01", days, questions)
    return EverMemBench().load(data_dir, instance(instance_id))


def only_probe(loaded: LoadedEpisode) -> Probe:
    assert len(loaded.episode.probes) == 1
    return loaded.episode.probes[0]


def probe_ids(loaded: LoadedEpisode) -> list[str]:
    return [p.probe_id for p in loaded.episode.probes]


def source_names(loaded: LoadedEpisode) -> list[str]:
    """Dataset IDs of the sources, in source order."""
    return [loaded.source_map[s.source_id] for s in loaded.episode.sources]


def evidence_names(loaded: LoadedEpisode, probe: Probe) -> list[str]:
    return [loaded.source_map[source_id] for source_id in probe.evidence_source_ids]


# Registration, options, files, prepare


def test_adapter_is_registered() -> None:
    adapter = get_adapter("evermembench")
    assert isinstance(adapter, EverMemBench)
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.name == "evermembench"
    assert adapter.kind == "qa"


def test_option_defaults() -> None:
    options = EverMemBenchOptions()
    assert options.topics == TOPICS
    assert options.n == 200
    assert EverMemBenchOptions(n=None).n is None
    assert EverMemBenchOptions(n=1).n == 1
    assert EverMemBenchOptions(topics=["04", "02"]).topics == ["04", "02"]


def test_options_are_frozen() -> None:
    options = EverMemBenchOptions()
    with pytest.raises(ValueError):
        options.n = 5  # type: ignore[misc]


BAD_OPTIONS: list[Json] = [
    {"topics": []},
    {"topics": ["06"]},
    {"topics": ["1"]},
    {"topics": "01"},
    {"topics": ["01", "01"]},
    {"topics": ["02", "03", "02"]},
    {"n": 0},
    {"n": -5},
    {"seed": 1},
    {"topic": ["01"]},
]


@pytest.mark.parametrize("opts", BAD_OPTIONS)
def test_bad_options_are_rejected_everywhere(tmp_path: Path, opts: Json) -> None:
    for topic in TOPICS:
        write_topic(tmp_path, topic)
    with pytest.raises(ValueError):
        EverMemBenchOptions(**opts)
    with pytest.raises(ValueError):
        EverMemBench().files(opts)
    with pytest.raises(ValueError):
        EverMemBench().instances(tmp_path, opts, 0)


BASE = (
    "https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic/resolve/"
    "a6b210a32248e841967b7b64a64281d2ff3f669d/"
)
FILES = [
    (
        "01/dialogue.json",
        4297448,
        "16e4fc66c47eb742cc75097ab5ea6d95e1fae8963841391e58a8e4ec35ace2dc",
    ),
    ("01/qa_01.json", 1248210, "358e22d138e24c5e655fc2c09e7f63e22e25603a065d65c946ab30ed57884d3c"),
    (
        "02/dialogue.json",
        4269292,
        "37008035d1f7804a12079e4475f612a2b194b3c1c321c7a674e50d8ee57f4e0f",
    ),
    ("02/qa_02.json", 1199366, "46ac2dbe2e88b0752f9777feae4c430b033137dd84f1fe1bd749338dc4b1b446"),
    (
        "03/dialogue.json",
        4370338,
        "eeb18a989e6b4f59ae23d91fcc69d8ddbee8c917793c81ae623ecee9388dc8b5",
    ),
    ("03/qa_03.json", 1180153, "81b35a8349bdbfb0f5232dfb00a48779170f3eaa2b499ad5b09de5704c19d9e7"),
    (
        "04/dialogue.json",
        4216786,
        "3870ce44dfef56cebdc0236c19825eb0c5ea84e028b466e9f9fdb59349cbd56c",
    ),
    ("04/qa_04.json", 1232351, "47579156659cdedab6419d5ffa2f3030ca2a917bd3c3f134eaf16db318769797"),
    (
        "05/dialogue.json",
        4247034,
        "0434cd414d01ed4fb22e37c016ee647c3d0ea5e94fe1edf7d72dcf4ae42158e8",
    ),
    ("05/qa_05.json", 1266310, "2e5038135dcc6f8ae98b3bcbf956f0d03f9086335436c84504552a2124910d2b"),
]


def data_file(path: str) -> DataFile:
    size, sha = next((size, sha) for p, size, sha in FILES if p == path)
    return DataFile(url=BASE + path, sha256=sha, path=path, licence="Apache 2.0", size=size)


def test_files_of_all_topics() -> None:
    assert EverMemBench().files({}) == [data_file(path) for path, _, _ in FILES]


def test_files_follow_the_order_of_topics() -> None:
    assert EverMemBench().files({"topics": ["04", "02"], "n": None}) == [
        data_file("04/dialogue.json"),
        data_file("04/qa_04.json"),
        data_file("02/dialogue.json"),
        data_file("02/qa_02.json"),
    ]


def test_prepare_does_nothing(tmp_path: Path) -> None:
    EverMemBench().prepare(tmp_path)
    assert list(tmp_path.iterdir()) == []


# instances


@pytest.mark.parametrize(
    ("opts", "seed", "expected"),
    [
        # 200 / 5 = 40 each
        ({}, 0, [(t, "n40-s0") for t in TOPICS]),
        # 12 = 5 * 2 + 2: the first two topics get one more
        (
            {"n": 12},
            7,
            [("01", "n3-s7"), ("02", "n3-s7"), ("03", "n2-s7"), ("04", "n2-s7"), ("05", "n2-s7")],
        ),
        # 3 over 5 topics: the last two have no instance
        ({"n": 3}, -4, [("01", "n1-s-4"), ("02", "n1-s-4"), ("03", "n1-s-4")]),
        # 5 = 2 * 2 + 1, in the order of `topics`
        ({"topics": ["03", "01"], "n": 5}, 1, [("03", "n3-s1"), ("01", "n2-s1")]),
        ({"topics": ["05", "02"], "n": 1}, 2, [("05", "n1-s2")]),
        # a share above the number of questions is not cut down
        ({"topics": ["02"], "n": 999}, 3, [("02", "n999-s3")]),
        ({"topics": ["05", "02"], "n": None}, -1, [("05", "all-s-1"), ("02", "all-s-1")]),
    ],
)
def test_instances(tmp_path: Path, opts: Json, seed: int, expected: list[tuple[str, str]]) -> None:
    for topic in TOPICS:
        write_topic(tmp_path, topic)
    assert EverMemBench().instances(tmp_path, opts, seed) == [
        instance(f"evermembench-{topic}-{rest}", topic) for topic, rest in expected
    ]


def test_instances_need_only_the_requested_topics(tmp_path: Path) -> None:
    write_topic(tmp_path, "03")
    refs = EverMemBench().instances(tmp_path, {"topics": ["03"], "n": 4}, 0)
    assert refs == [instance("evermembench-03-n4-s0", "03")]


@pytest.mark.parametrize("missing", ["01/dialogue.json", "02/qa_02.json", "02/dialogue.json"])
def test_instances_with_a_missing_file_say_to_fetch(tmp_path: Path, missing: str) -> None:
    write_topic(tmp_path, "01")
    write_topic(tmp_path, "02")
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        EverMemBench().instances(tmp_path, {"topics": ["01", "02"]}, 0)


@pytest.mark.parametrize("missing", ["01/dialogue.json", "01/qa_01.json"])
def test_load_with_a_missing_file_says_to_fetch(tmp_path: Path, missing: str) -> None:
    write_topic(tmp_path, "01")
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        EverMemBench().load(tmp_path, instance("evermembench-01-n1-s0"))


@pytest.mark.parametrize(
    "instance_id",
    [
        "",
        "evermembench-01",
        "evermembench-01-n5",
        "evermembench-01-s0",
        "evermembench-01-n-s0",
        "evermembench-01-nx-s0",
        "evermembench-01-all-s",
        "evermembench-01-n5-s0-more",
        "evermembench-1-n5-s0",
        "evermembench-06-n5-s0",
        "evermembench-06-all-s0",
        "locomo-01-n5-s0",
    ],
)
def test_load_rejects_other_ids(tmp_path: Path, instance_id: str) -> None:
    write_topic(tmp_path, "01")
    with pytest.raises(ValueError):
        EverMemBench().load(tmp_path, instance(instance_id))


def test_load_takes_everything_from_the_id(tmp_path: Path) -> None:
    write_topic(tmp_path, "04", questions=questions_with({"F_SH": 4}, "04"))
    adapter = EverMemBench()
    refs = adapter.instances(tmp_path, {"topics": ["04"], "n": 3}, -12)
    loaded = adapter.load(tmp_path, refs[0])
    assert refs[0].instance_id == "evermembench-04-n3-s-12"
    assert loaded.episode.instance == "evermembench-04-n3-s-12"
    assert len(loaded.episode.probes) == 3
    assert {p.instance_id for p in loaded.episode.probes} == {refs[0].instance_id}
    assert {s.instance_id for s in loaded.episode.sources} == {refs[0].instance_id}
    assert all(p.probe_id.startswith("evermembench-04-F_SH-") for p in loaded.episode.probes)


# Sources


def test_one_source_per_day_and_group_with_messages(tmp_path: Path) -> None:
    days = [
        day("2025-01-09", g1=[msg(1)], g2=[], g3=None),
        day("2025-01-10", g2=[msg(1)]),
        day("2025-01-11", g1=None, g2=[], g3=[]),
        day("2025-01-12", g1=[msg(1)], g3=[msg(1, time="10:00:00")]),
    ]
    refs = [ref_to("2025-01-10", G2)]
    loaded = load(tmp_path, days, [open_q(refs=refs)])
    assert source_names(loaded) == [
        "2025-01-09/Group 1",
        "2025-01-10/Group 2",
        "2025-01-12/Group 1",
        "2025-01-12/Group 3",
    ]
    assert [s.source_id for s in loaded.episode.sources] == [
        "src-0001",
        "src-0002",
        "src-0003",
        "src-0004",
    ]
    assert sorted(loaded.source_map) == ["src-0001", "src-0002", "src-0003", "src-0004"]


def test_source_fields(tmp_path: Path) -> None:
    messages = [
        msg(1, "Good morning.", "Weihua Zhang", "09:32:15"),
        msg(2, "Hi: the café plan is [draft].", "Zoë Müller", "09:40:59"),
        msg(3, "Noted.", "Weihua Zhang", "14:05:00"),
        msg(4, "Me too.", "Bo Chen", "23:59:59"),
    ]
    loaded = load(tmp_path, [day(g3=messages)], [open_q(refs=[ref_to(DATE, G3)])])
    assert loaded.episode.sources == [
        Source(
            source_id="src-0001",
            instance_id="evermembench-01-all-s0",
            timestamp=datetime(2025, 1, 9, 9, 32, 15),
            platform="chat",
            channel="Group 3",
            participants=["Weihua Zhang", "Zoë Müller", "Bo Chen"],
            content=(
                "[09:32] Weihua Zhang: Good morning.\n\n"
                "[09:40] Zoë Müller: Hi: the café plan is [draft].\n\n"
                "[14:05] Weihua Zhang: Noted.\n\n"
                "[23:59] Bo Chen: Me too."
            ),
        )
    ]
    assert loaded.source_map == {"src-0001": "2025-01-09/Group 3"}


def test_messages_stay_in_file_order(tmp_path: Path) -> None:
    messages = [
        msg(1, "first", "Zed", "11:00:00"),
        msg(2, "second", "Amy", "10:00:00"),
    ]
    source = load(tmp_path, [day(g1=messages)]).episode.sources[0]
    assert source.content == "[11:00] Zed: first\n\n[10:00] Amy: second"
    assert source.timestamp == datetime(2025, 1, 9, 11, 0, 0)
    assert source.participants == ["Zed", "Amy"]


def test_sources_of_one_day_are_ordered_by_time(tmp_path: Path) -> None:
    days = [
        day(
            g1=[msg(1, "late", time="15:00:00")],
            g2=[msg(1, "early", time="08:00:00")],
            g3=[msg(1, "middle", time="11:00:00")],
        )
    ]
    loaded = load(tmp_path, days, [open_q(refs=[ref_to(DATE, G1)])])
    assert source_names(loaded) == [f"{DATE}/{G2}", f"{DATE}/{G3}", f"{DATE}/{G1}"]
    assert [s.channel for s in loaded.episode.sources] == [G2, G3, G1]
    assert evidence_names(loaded, only_probe(loaded)) == [f"{DATE}/{G1}"]


# Probes: types and answers


@pytest.mark.parametrize(
    ("kind", "category", "tags"),
    [
        ("F_SH", "recall-single-hop", []),
        ("F_MH", "recall-multi-hop", []),
        ("F_TP", "recall-temporal", ["temporal"]),
        ("MA_C", "awareness-constraint", []),
        ("MA_P", "awareness-proactivity", []),
        ("MA_U", "awareness-update", ["update"]),
        ("P_Style", "profile-style", []),
        ("P_Skill", "profile-skill", []),
        ("P_Title", "profile-role", []),
    ],
)
def test_category_and_tags(tmp_path: Path, kind: str, category: str, tags: list[str]) -> None:
    loaded = load(tmp_path, questions=[question_of(kind, 7)])
    probe = only_probe(loaded)
    assert probe.category == category
    assert probe.trust_tags == tags
    assert probe.probe_id == f"evermembench-01-{kind}-007"
    assert probe.instance_id == "evermembench-01-all-s0"
    assert probe.asked_after_source is None


@pytest.mark.parametrize("kind", ["F_XX", "MA_X", "P_style", "F"])
def test_unknown_type_is_rejected(tmp_path: Path, kind: str) -> None:
    with pytest.raises(ValueError):
        load(tmp_path, questions=[open_q(), open_q(kind, 2)])


def test_open_question(tmp_path: Path) -> None:
    item = open_q("F_MH", 12, question="Who owns the roll-out?", answer="Zoë, since May.")
    probe = only_probe(load(tmp_path, questions=[item]))
    assert probe.question == "Who owns the roll-out?"
    assert probe.answer_kind == "free"
    assert probe.gold_answers == ["Zoë, since May."]


def shuffled_choice(seed: int, dataset_id: str, texts: list[str], right: str) -> tuple[str, str]:
    """The option lines and the gold answer; `texts` are A to D without their own letters."""
    order = list(texts)
    random.Random(f"{seed}:{dataset_id}").shuffle(order)
    lines = [f"{letter}. {text}" for letter, text in zip("ABCD", order, strict=True)]
    return "\n".join(lines), lines[order.index(right)]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 41, -7])
@pytest.mark.parametrize("answer", ["A", "B", "C", "D"])
def test_choice_question(tmp_path: Path, seed: int, answer: str) -> None:
    item = choice_q("MA_P", 5, answer=answer)
    probe = only_probe(load(tmp_path, questions=[item], instance_id=f"evermembench-01-all-s{seed}"))
    texts = ["In Feishu.", "In Jira.", "Nowhere.", "In Confluence."]
    lines, gold = shuffled_choice(seed, "MA_P_Top01_005", texts, texts["ABCD".index(answer)])
    assert probe.question == f"Where is it planned?\n\n{lines}"
    assert probe.gold_answers == [gold]
    assert probe.answer_kind == "short"


def test_choice_question_literal(tmp_path: Path) -> None:
    # random.Random("0:MA_C_Top01_001").shuffle turns [A, B, C, D] into [C, A, B, D]:
    # the new A is the old C, the new B the old A, the new C the old B
    probe = only_probe(load(tmp_path, questions=[choice_q(answer="B")]))
    assert probe.question == (
        "Where is it planned?\n\nA. Nowhere.\nB. In Feishu.\nC. In Jira.\nD. In Confluence."
    )
    assert probe.gold_answers == ["C. In Jira."]


# The seed and ID of test_choice_question_literal, so again [A, B, C, D] becomes [C, A, B, D].
# The two equal texts land on A and B, on B and C, then on B and D.
@pytest.mark.parametrize(
    ("texts", "answer", "lines", "gold"),
    [
        (
            ["In Jira.", "Nowhere.", "C. In Jira.", "In Confluence."],
            "A",
            "A. In Jira.\nB. In Jira.\nC. Nowhere.\nD. In Confluence.",
            "B. In Jira.",
        ),
        (
            ["A. In Jira.", "B. In Jira.", "Nowhere.", "In Confluence."],
            "B",
            "A. Nowhere.\nB. In Jira.\nC. In Jira.\nD. In Confluence.",
            "C. In Jira.",
        ),
        (
            ["In Jira.", "Nowhere.", "In Confluence.", "D. In Jira."],
            "D",
            "A. In Confluence.\nB. In Jira.\nC. Nowhere.\nD. In Jira.",
            "D. In Jira.",
        ),
    ],
)
def test_equal_option_texts_give_the_last_line_as_the_only_gold_answer(
    tmp_path: Path, texts: list[str], answer: str, lines: str, gold: str
) -> None:
    item = choice_q(answer=answer, options=dict(zip("ABCD", texts, strict=True)))
    probe = only_probe(load(tmp_path, questions=[item]))
    assert probe.question == f"Where is it planned?\n\n{lines}"
    assert probe.gold_answers == [gold]


def test_probe_number_is_all_that_follows_the_last_underscore(tmp_path: Path) -> None:
    # numbers 1 and 1001 end in the same three characters
    questions = [
        open_q("F_SH", 1),
        open_q("F_SH", 1001),
        {**open_q("F_SH", 2), "id": "F_SH_Top01_7"},
        {**choice_q("MA_C"), "id": "MA_C_Top01_1234"},
    ]
    loaded = load(tmp_path, questions=questions)
    expected = [
        "evermembench-01-F_SH-001",
        "evermembench-01-F_SH-1001",
        "evermembench-01-F_SH-7",
        "evermembench-01-MA_C-1234",
    ]
    assert probe_ids(loaded) == expected
    assert sorted(loaded.probe_meta) == expected


def test_options_are_taken_in_letter_order(tmp_path: Path) -> None:
    options = {"C": "gamma", "A": "alpha", "D": "delta", "B": "beta"}
    item = choice_q(answer="B", options=options)
    probe = only_probe(load(tmp_path, questions=[item], instance_id="evermembench-01-all-s5"))
    lines, gold = shuffled_choice(5, qid("MA_C"), ["alpha", "beta", "gamma", "delta"], "beta")
    assert probe.question == f"Where is it planned?\n\n{lines}"
    assert probe.gold_answers == [gold]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_only_the_own_letter_and_full_stop_are_removed(tmp_path: Path, seed: int) -> None:
    options = {
        "A": "B. Smith approves it.",
        "B": "B. In Jira.",
        "C": "C: after the review.",
        "D": "D. D. Jones signs.",
    }
    item = choice_q(answer="A", options=options)
    probe = only_probe(load(tmp_path, questions=[item], instance_id=f"evermembench-01-all-s{seed}"))
    texts = ["B. Smith approves it.", "In Jira.", "C: after the review.", "D. Jones signs."]
    lines, gold = shuffled_choice(seed, qid("MA_C"), texts, "B. Smith approves it.")
    assert probe.question == f"Where is it planned?\n\n{lines}"
    assert probe.gold_answers == [gold]


# Evidence and probe_meta

EVIDENCE_DAYS = [
    day(
        "2025-03-01",
        g1=[msg(i) for i in range(1, 13)],
        g2=[msg(i, time="10:00:00") for i in range(1, 4)],
    ),
    day("2025-04-02", g1=[], g3=[msg(i) for i in range(1, 8)]),
]


def test_evidence_and_messages(tmp_path: Path) -> None:
    refs = [
        ref_to("2025-04-02", G3, "2-3, 6-7"),
        ref_to("2025-03-01", G2, "1"),
        ref_to("2025-04-02", G3, "3-4"),
        ref_to("2025-03-01", G1, "9-11, 10, 12"),
    ]
    loaded = load(tmp_path, EVIDENCE_DAYS, [open_q(refs=refs)])
    probe = only_probe(loaded)
    assert evidence_names(loaded, probe) == [
        "2025-04-02/Group 3",
        "2025-03-01/Group 2",
        "2025-03-01/Group 1",
    ]
    assert loaded.probe_meta == {
        probe.probe_id: {
            "messages": [
                "2025-04-02/Group 3/2",
                "2025-04-02/Group 3/3",
                "2025-04-02/Group 3/6",
                "2025-04-02/Group 3/7",
                "2025-03-01/Group 2/1",
                "2025-04-02/Group 3/4",
                "2025-03-01/Group 1/9",
                "2025-03-01/Group 1/10",
                "2025-03-01/Group 1/11",
                "2025-03-01/Group 1/12",
            ]
        }
    }


def test_each_probe_has_its_own_evidence(tmp_path: Path) -> None:
    questions = [
        open_q("F_SH", 1, refs=[ref_to("2025-03-01", G1, "5")]),
        choice_q("MA_U", 2, refs=[ref_to("2025-04-02", G3, "1-2")]),
    ]
    loaded = load(tmp_path, EVIDENCE_DAYS, questions)
    first, second = loaded.episode.probes
    assert evidence_names(loaded, first) == ["2025-03-01/Group 1"]
    assert evidence_names(loaded, second) == ["2025-04-02/Group 3"]
    assert loaded.probe_meta == {
        "evermembench-01-F_SH-001": {"messages": ["2025-03-01/Group 1/5"]},
        "evermembench-01-MA_U-002": {"messages": ["2025-04-02/Group 3/1", "2025-04-02/Group 3/2"]},
    }


@pytest.mark.parametrize(
    ("date", "group"),
    [
        ("2025-05-05", G1),  # no such day
        ("2025-04-02", G1),  # empty list
        ("2025-04-02", G2),  # missing group
        ("2025-05-06", G1),  # null group
    ],
)
def test_reference_without_messages_names_the_question(
    tmp_path: Path, date: str, group: str
) -> None:
    days = [*EVIDENCE_DAYS, day("2025-05-06", g1=None, g2=[msg(1)])]
    refs = [ref_to("2025-03-01", G1), ref_to(date, group)]
    with pytest.raises(ValueError, match="MA_C_Top01_042"):
        load(tmp_path, days, [choice_q(number=42, refs=refs)])


def test_dataset_ids_and_references_are_not_shown(tmp_path: Path) -> None:
    refs = [ref_to("2025-03-01", G1, "2-3, 6-7")]
    questions = [open_q("F_TP", 1, refs=refs), choice_q("MA_C", 2, refs=refs)]
    loaded = load(tmp_path, EVIDENCE_DAYS, questions)
    shown = [p.question for p in loaded.episode.probes]
    shown += [s.model_dump_json() for s in loaded.episode.sources]
    for text in shown:
        assert "_Top" not in text
        assert "2-3, 6-7" not in text
        assert "message_index" not in text


# Sampling

COUNTS = {
    "F_SH": 5,
    "F_MH": 1,
    "F_TP": 0,
    "MA_C": 3,
    "P_Title": 2,
}


def types_of(loaded: LoadedEpisode) -> Counter[str]:
    return Counter(pid.split("-")[2] for pid in probe_ids(loaded))


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        # round 1: F_SH, F_MH, MA_C, P_Title; round 2: F_SH, MA_C, P_Title;
        # round 3: F_SH, MA_C; then F_SH alone
        (1, {"F_SH": 1}),
        (3, {"F_SH": 1, "F_MH": 1, "MA_C": 1}),
        (5, {"F_SH": 2, "F_MH": 1, "MA_C": 1, "P_Title": 1}),
        (6, {"F_SH": 2, "F_MH": 1, "MA_C": 2, "P_Title": 1}),
        (7, {"F_SH": 2, "F_MH": 1, "MA_C": 2, "P_Title": 2}),
        (9, {"F_SH": 3, "F_MH": 1, "MA_C": 3, "P_Title": 2}),
        (11, {"F_SH": 5, "F_MH": 1, "MA_C": 3, "P_Title": 2}),
        (50, {"F_SH": 5, "F_MH": 1, "MA_C": 3, "P_Title": 2}),
    ],
)
def test_sample_is_equal_by_type(tmp_path: Path, k: int, expected: dict[str, int]) -> None:
    loaded = load(
        tmp_path, questions=questions_with(COUNTS), instance_id=f"evermembench-01-n{k}-s0"
    )
    assert types_of(loaded) == expected
    assert sorted(loaded.probe_meta) == sorted(probe_ids(loaded))


def test_types_are_taken_in_the_listed_order(tmp_path: Path) -> None:
    # 9 types with 3 questions each: k = 11 is one round and the first two types again
    questions = questions_with(dict.fromkeys(TYPES, 3))
    loaded = load(tmp_path, questions=questions, instance_id="evermembench-01-n11-s0")
    assert types_of(loaded) == {kind: 2 if kind in ("F_SH", "F_MH") else 1 for kind in TYPES}


def expected_sample(questions: list[Json], seed: int, topic: str, k: int) -> list[str]:
    """The probe IDs the sampling rule of the packet gives, in file order."""
    queues = {}
    for kind in TYPES:
        queue = [q["id"] for q in questions if q["id"].split("_Top")[0] == kind]
        random.Random(f"{seed}:{topic}:{kind}").shuffle(queue)
        queues[kind] = queue
    taken: list[str] = []
    while len(taken) < k and any(queues.values()):
        for kind in TYPES:
            if queues[kind] and len(taken) < k:
                taken.append(queues[kind].pop(0))
    return [
        f"evermembench-{topic}-{q['id'].split('_Top')[0]}-{q['id'][-3:]}"
        for q in questions
        if q["id"] in taken
    ]


@pytest.mark.parametrize("topic", ["01", "02", "05"])
@pytest.mark.parametrize("seed", [0, 1, 19, -3])
def test_which_questions_are_sampled(tmp_path: Path, topic: str, seed: int) -> None:
    questions = questions_with({"F_SH": 12, "MA_C": 9, "MA_U": 2, "P_Skill": 7}, topic)
    write_topic(tmp_path, topic, questions=questions)
    for k in (1, 6, 13):
        ref = instance(f"evermembench-{topic}-n{k}-s{seed}", topic)
        loaded = EverMemBench().load(tmp_path, ref)
        assert probe_ids(loaded) == expected_sample(questions, seed, topic, k)


def test_all_questions_are_kept_in_file_order(tmp_path: Path) -> None:
    questions = [
        question_of("P_Title", 2),
        question_of("F_SH", 9),
        question_of("MA_C", 1),
        question_of("F_SH", 3),
    ]
    loaded = load(tmp_path, questions=questions)
    assert probe_ids(loaded) == [
        "evermembench-01-P_Title-002",
        "evermembench-01-F_SH-009",
        "evermembench-01-MA_C-001",
        "evermembench-01-F_SH-003",
    ]


def test_smaller_sample_is_part_of_a_larger_one(tmp_path: Path) -> None:
    write_topic(tmp_path, questions=questions_with({"F_SH": 8, "MA_C": 8, "P_Style": 4}))
    adapter = EverMemBench()
    previous: dict[str, Probe] = {}
    for rest in ["n2", "n7", "n15", "all"]:
        loaded = adapter.load(tmp_path, instance(f"evermembench-01-{rest}-s3"))
        probes = {p.probe_id: p for p in loaded.episode.probes}
        assert len(probes) == {"n2": 2, "n7": 7, "n15": 15, "all": 20}[rest]
        for probe_id, probe in previous.items():
            # the same question with the same option order, whatever n is
            assert probes[probe_id].question == probe.question
            assert probes[probe_id].gold_answers == probe.gold_answers
        previous = probes


def test_the_seed_changes_the_sample_and_the_same_seed_repeats_it(tmp_path: Path) -> None:
    write_topic(tmp_path, questions=questions_with({"F_SH": 40}))
    adapter = EverMemBench()
    samples = set()
    for seed in range(5):
        ref = instance(f"evermembench-01-n5-s{seed}")
        first = adapter.load(tmp_path, ref)
        assert adapter.load(tmp_path, ref) == first
        samples.add(tuple(probe_ids(first)))
    assert len(samples) > 1


EVIDENCE_DAYS_FOR_SAMPLE = [day(g1=[msg(1)]), day("2025-02-02", g2=[msg(1)])]


def test_sources_do_not_depend_on_the_sample(tmp_path: Path) -> None:
    write_topic(tmp_path, days=EVIDENCE_DAYS_FOR_SAMPLE, questions=questions_with({"F_SH": 3}))
    loaded = EverMemBench().load(tmp_path, instance("evermembench-01-n1-s0"))
    assert source_names(loaded) == ["2025-01-09/Group 1", "2025-02-02/Group 2"]
