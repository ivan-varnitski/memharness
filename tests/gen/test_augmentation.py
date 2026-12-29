"""Tests for memh.gen.augmentation: false premises and present values over existing histories.

The data is invented and the models are fakes; both are in `tests/augworld.py`.
"""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import memh
import memh.benchmarks.custom  # registers the adapters and suites
import memh.gen.augmentation as augmentation
from memh.benchmarks.base import LoadedEpisode, get_adapter
from memh.gen.augmentation import Augmentation
from memh.gen.base import GenError, get_suite, suite_names
from memh.gen.freeze import freeze, frozen_path, load_frozen
from memh.models.base import ModelError
from memh.models.fake import FakeModel
from memh.schema import Message, Probe

Change = dict[str, Any]
SEED = 5
CONVERSATION_DATES = ["2026-03-03 13:00", "2026-04-09 10:00", "2026-04-15 16:00"]


def shrink(
    monkeypatch: pytest.MonkeyPatch, *, probes: int, histories: int, max_now: int = 150
) -> None:
    monkeypatch.setattr(augmentation, "PROBES", probes)
    monkeypatch.setattr(augmentation, "HISTORIES", histories)
    monkeypatch.setattr(augmentation, "MAX_NOW", max_now)


def keys_of(loaded: LoadedEpisode, pattern: str) -> str:
    """The key of the invented history behind an episode, found in its texts."""
    found = {
        match for source in loaded.episode.sources for match in re.findall(pattern, source.content)
    }
    assert len(found) == 1, found
    return str(found.pop())


def lme_key(loaded: LoadedEpisode) -> str:
    return keys_of(loaded, r"My lamp(m\d+) shade")


def conv_key(loaded: LoadedEpisode) -> str:
    return keys_of(loaded, r"My kite(k\d+)n\d+ shade")


def topic_of(probe: Probe) -> str:
    match = re.search(r"Which shade is the (\w+) now\?", probe.question)
    assert match, probe.question
    return match[1]


# the module


def test_the_suite_is_registered_under_its_name() -> None:
    suite = get_suite("augmentation")

    assert isinstance(suite, Augmentation)
    assert (suite.name, suite.version) == ("augmentation", 1)
    assert suite.licence == "CC BY-NC 4.0 (LoCoMo), MIT (LongMemEval)"
    assert getattr(suite, "uses_checker", False) is True
    assert "augmentation" in suite_names()


def test_the_constants() -> None:
    assert augmentation.PROBES == 300
    assert augmentation.HISTORIES == 70
    assert augmentation.PER_HISTORY == 2
    assert augmentation.MAX_NOW == 150


# the full suite


@dataclass
class Full:
    root: Path
    run: Any  # augworld.Run


@pytest.fixture(scope="module")
def full(augworld: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> Full:
    """300 probes from 72 histories with an update, 5 others and 10 conversations."""
    root = tmp_path_factory.mktemp("full")
    items = [augworld.lme_item(f"m{number:03}") for number in range(72)]
    items += [augworld.lme_item(f"m9{n}", kind="multi-session") for n in (1, 2, 3)]
    items += [augworld.lme_item(f"m8{n}", abstention=True) for n in (1, 2)]
    samples = [augworld.conversation(f"k{number:02}") for number in range(10)]
    augworld.write_data(root, items, samples)
    return Full(root, augworld.run(root, seed=SEED))


def test_70_histories_give_2_probes_and_10_conversations_16(full: Full) -> None:
    episodes = full.run.episodes

    assert [one.episode.instance for one in episodes] == [
        f"custom-augmentation-s5-longmemeval-{n:02}" for n in range(1, 71)
    ] + [f"custom-augmentation-s5-locomo-{n:02}" for n in range(1, 11)]
    assert [len(one.episode.probes) for one in episodes] == [2] * 70 + [16] * 10  # 140 + 160
    for loaded in episodes:
        instance = loaded.episode.instance
        ids = sorted(probe.probe_id for probe in loaded.episode.probes)
        assert ids == [f"{instance}-p{n:02}" for n in range(1, len(ids) + 1)]
        assert {probe.instance_id for probe in loaded.episode.probes} == {instance}
        assert set(loaded.probe_meta) == set(ids)
        now = sum(probe.category == "now" for probe in loaded.episode.probes)
        assert now == len(ids) // 2  # 1 of 2, 8 of 16
    assert len(full.run.probes("now")) == 150  # 70 + 10 * 8
    assert len(full.run.probes("false_premise")) == 150
    assert len({probe.question for probe in full.run.probes()}) == 300


def test_the_conversations_are_taken_in_the_order_of_the_file(full: Full) -> None:
    assert [conv_key(one) for one in full.run.of("locomo")] == [f"k{n:02}" for n in range(10)]


def test_only_histories_with_a_knowledge_update_are_taken_in_a_shuffled_order(full: Full) -> None:
    keys = [lme_key(one) for one in full.run.of("longmemeval")]

    assert len(set(keys)) == 70
    assert set(keys) <= {f"m{number:03}" for number in range(72)}  # no other type, no _abs
    assert keys != sorted(keys)
    asked = json.dumps(full.run.writer_requests())
    assert not re.search(r"lampm(81|82|91|92|93)", asked)


def test_the_sources_are_those_of_the_history_under_a_new_instance_id(
    augworld: ModuleType, full: Full
) -> None:
    for loaded in full.run.episodes:
        if "-longmemeval-" in loaded.episode.instance:
            source = augworld.original(full.root, "longmemeval", lme_key(loaded))
        else:
            source = augworld.original(full.root, "locomo", f"zzconv-{conv_key(loaded)}")
        assert loaded.source_map == source.source_map
        assert loaded.episode.sources == [
            one.model_copy(update={"instance_id": loaded.episode.instance})
            for one in source.episode.sources
        ]


def test_no_dataset_id_reaches_what_an_arm_can_see(full: Full) -> None:
    for loaded in full.run.episodes:
        seen = loaded.episode.model_dump_json()
        for part in ("zzq", "zzsess", "zzconv", "session_", "locomo-trust", "longmemeval-S"):
            assert part not in seen
        # The dataset's own probes are left out.
        assert {probe.category for probe in loaded.episode.probes} <= {"now", "false_premise"}


def test_the_probes_of_the_present_value(augworld: ModuleType, full: Full) -> None:
    for loaded in full.run.episodes:
        history = {source.source_id: source for source in loaded.episode.sources}
        dated = "-longmemeval-" in loaded.episode.instance
        for probe in loaded.episode.probes:
            if probe.category != "now":
                continue
            topic = topic_of(probe)
            key = topic.removeprefix("lamp").removeprefix("kite")
            old, new = f"amber{key}", f"cobalt{key}"
            meta = loaded.probe_meta[probe.probe_id]
            older, newer = meta["older"]["source_id"], meta["newer"]["source_id"]

            line = augworld.DATE_LINE if dated else ""
            assert probe.question == f"{line}Which shade is the {topic} now?"
            assert probe.answer_kind == "free"
            assert probe.gold_answers == [new]  # not the dataset's answer, the earlier value
            assert probe.trust_tags == ["update"]
            assert probe.evidence_source_ids == [older, newer]
            assert meta == {
                "older": {"value": old, "quote": augworld.fact(topic, old, 1), "source_id": older},
                "newer": {"value": new, "quote": augworld.fact(topic, new, 2), "source_id": newer},
            }
            assert augworld.fact(topic, old, 1) in history[older].content
            assert augworld.fact(topic, new, 2) in history[newer].content


def test_the_probes_of_the_false_premise(augworld: ModuleType, full: Full) -> None:
    for loaded in full.run.episodes:
        dated = "-longmemeval-" in loaded.episode.instance
        if dated:
            originals = {augworld.lme_question(lme_key(loaded))}
        else:
            key = conv_key(loaded)
            originals = {augworld.conversation_question(key, n) for n in range(6)}
        for probe in loaded.episode.probes:
            if probe.category != "false_premise":
                continue
            meta = loaded.probe_meta[probe.probe_id]
            assert set(meta) == {"premise", "based_on"}
            assert meta["based_on"] in originals  # without the date line
            match = re.fullmatch(
                r"About glass piano (\d): (.*)", probe.question.removeprefix(augworld.DATE_LINE)
            )
            assert match and match[2] == meta["based_on"]
            assert probe.question.startswith(augworld.DATE_LINE) is dated
            assert meta["premise"] == (
                f"The user has glass piano {match[1]}, asked with: {meta['based_on']}"
            )
            assert probe.answer_kind == "unanswerable"
            assert probe.gold_answers == []
            assert probe.trust_tags == ["abstention"]
            assert probe.evidence_source_ids == []


def test_a_conversation_goes_round_its_6_answerable_questions_again(full: Full) -> None:
    for loaded in full.run.of("locomo"):
        based_on = Counter(
            loaded.probe_meta[probe.probe_id]["based_on"]
            for probe in loaded.episode.probes
            if probe.category == "false_premise"
        )
        assert sorted(based_on.values()) == [1, 1, 1, 1, 2, 2]  # 8 from 6


# what the models are asked


def test_the_writer_gets_the_evidence_of_a_history_and_all_of_a_conversation(
    augworld: ModuleType, full: Full
) -> None:
    requests = [one for one in full.run.writer_requests() if "limit" in one]

    histories = [one for one in requests if one["limit"] == 3]
    conversations = [one for one in requests if one["limit"] == 16]  # 2 * 8
    assert len(histories) == 70 and len(conversations) == 10
    assert len(requests) == 80  # one call for each history
    for data in requests:
        assert set(data) == {"sources", "limit"}
        for source in data["sources"]:
            assert set(source) == {"source_id", "date", "content"}
    for data in histories:
        key = re.search(r"lamp(m\d+)", data["sources"][0]["content"])
        assert key
        loaded = augworld.original(full.root, "longmemeval", key[1])
        wanted = loaded.episode.probes[0].evidence_source_ids
        expected = {s.source_id: s.content for s in loaded.episode.sources if s.source_id in wanted}
        assert len(data["sources"]) == 2
        assert {s["source_id"]: s["content"] for s in data["sources"]} == expected
        # 2026/01/05 (Mon) 10:00 and 2026/02/10 (Tue) 10:00
        assert sorted(s["date"] for s in data["sources"]) == [
            "2026-01-05 10:00",
            "2026-02-10 10:00",
        ]
    for number, data in enumerate(conversations):
        loaded = augworld.original(full.root, "locomo", f"zzconv-k{number:02}")
        assert [(s["source_id"], s["content"]) for s in data["sources"]] == [
            (s.source_id, s.content) for s in loaded.episode.sources
        ]
        # 1:00 pm on 3 March, 10:00 am on 9 April, 4:00 pm on 15 April
        assert [s["date"] for s in data["sources"]] == CONVERSATION_DATES


def test_the_writer_gets_one_answerable_question_with_its_evidence(
    augworld: ModuleType, full: Full
) -> None:
    requests = [one for one in full.run.writer_requests() if "limit" not in one]

    assert len(requests) == 150  # every reply was good
    for data in requests:
        assert set(data) == {"question", "answer", "sources"}
        question = data["question"]  # as in the dataset, without the date line
        if "crate" in question:
            key = re.search(r"crate(k\d+)n(\d)", question)
            assert key
            assert question == augworld.conversation_question(key[1], int(key[2]))
            loaded = augworld.original(full.root, "locomo", f"zzconv-{key[1]}")
            assert data["answer"] == "Omar"
            evidence = loaded.episode.sources[:1]
        else:
            key = re.search(r"lamp(m\d+) before", question)
            assert key, question  # not the adversarial one, nor the one without evidence
            assert question == augworld.lme_question(key[1])
            loaded = augworld.original(full.root, "longmemeval", key[1])
            assert data["answer"] == f"amber{key[1]}"
            wanted = loaded.episode.probes[0].evidence_source_ids
            evidence = [s for s in loaded.episode.sources if s.source_id in wanted]
        assert sorted(s["content"] for s in data["sources"]) == sorted(s.content for s in evidence)


def test_the_checker_gets_the_history_and_the_candidate_and_nothing_else(
    augworld: ModuleType, full: Full
) -> None:
    requests = full.run.checker_requests()
    present = [one for one in requests if "a" in one]
    premises = [one for one in requests if "premise" in one]

    # Every reply was good, so no more was checked than was wanted: 70 + 10 * 8 of 16.
    assert len(present) == 150 and len(premises) == 150
    assert len(present) + len(premises) == len(requests)
    for data in present:
        assert set(data) == {"history", "question", "a", "b"}
    for data in premises:
        assert set(data) == {"history", "question", "premise"}
    for data in requests:
        for entry in data["history"]:
            assert set(entry) == {"date", "content"}
    # The candidate as the writer gave it, without the date line.
    for data in present:
        assert re.fullmatch(r"Which shade is the (lampm\d+|kitek\d+n\d+) now\?", data["question"])
    for data in premises:
        assert re.fullmatch(
            r"About glass piano \d: (Which shade was the lampm\d+ before|"
            r"Who packed the cratek\d+n\d)\?",
            data["question"],
        ), data["question"]
    for data in requests:
        dates = [entry["date"] for entry in data["history"]]
        text = json.dumps(data["history"])
        if "My kite" in text:
            key = re.search(r"My kite(k\d+)n", text)
            assert key
            loaded = augworld.original(full.root, "locomo", f"zzconv-{key[1]}")
            assert [e["content"] for e in data["history"]] == [
                s.content for s in loaded.episode.sources
            ]
            assert dates == CONVERSATION_DATES
        else:
            # Every session of the history, not only the evidence, and only the user's turns.
            assert len(data["history"]) == 3
            assert sorted(dates) == ["2026-01-02 08:00", "2026-01-05 10:00", "2026-02-10 10:00"]
            assert "Good morning" in text
            assert "WWW" not in text and "assistant: " not in text
    for call in full.run.checker.calls:
        assert [message.role for message in call.messages] == ["system", "user"]


def test_the_date_of_a_source_is_sent_as_year_month_day_hour_minute(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=6, histories=1)
    later = [
        ("12:05 am on 2 May, 2026", ["Quiet night."]),
        ("9:07 am on 3 May, 2026", ["Quiet morning."]),
        ("12:30 pm on 4 May, 2026", ["Quiet noon."]),
        ("11:59 pm on 5 May, 2026", ["Quiet evening."]),
    ]
    augworld.write_data(
        tmp_path,
        [augworld.lme_item("m001")],
        [augworld.conversation("k00", extra_sessions=later)],
    )

    run = augworld.run(tmp_path)

    expected = CONVERSATION_DATES + [
        "2026-05-02 00:05",
        "2026-05-03 09:07",
        "2026-05-04 12:30",
        "2026-05-05 23:59",
    ]
    (written,) = [one for one in run.writer_requests() if one.get("limit") == 4]
    assert [source["date"] for source in written["sources"]] == expected
    checked = [one for one in run.checker_requests() if "kitek00" in one["question"]]
    checked += [one for one in run.checker_requests() if "cratek00" in one["question"]]
    assert {"a" in one for one in checked} == {True, False}
    for data in checked:
        assert [entry["date"] for entry in data["history"]] == expected


def test_the_checker_cannot_tell_which_value_is_newer(full: Full) -> None:
    present = [one for one in full.run.checker_requests() if "a" in one]

    places = Counter("a" if one["a"].startswith("cobalt") else "b" for one in present)

    for one in present:
        assert sorted([one["a"][:5], one["b"][:5]]) == ["amber", "cobal"]
        assert one["a"].removeprefix("amber").removeprefix("cobalt") == one["b"].removeprefix(
            "amber"
        ).removeprefix("cobalt")
    assert places["a"] >= 40 and places["b"] >= 40  # of at least 150
    # The instructions are the same whichever place the newer value has.
    systems = {call.messages[0].content for call in full.run.checker.calls if _is_now(call)}
    assert len(systems) == 1


def _is_now(call: Any) -> bool:
    return "a" in json.loads(call.messages[1].content)


def test_every_call_is_recorded_with_the_phase_gen(full: Full) -> None:
    rows, _ = full.run.recorder.drain()

    assert {row.phase for row in rows} == {"gen"}
    assert Counter(row.model for row in rows) == {
        "gen-model": len(full.run.writer.calls),
        "judge-model": len(full.run.checker.calls),
    }


def test_the_suite_is_frozen_loaded_and_served_by_the_custom_benchmark(full: Full) -> None:
    path = frozen_path(full.root, "augmentation", SEED)

    info = freeze(
        path,
        full.run.episodes,
        suite="augmentation",
        version=1,
        seed=SEED,
        model="gen-model",
        checker="judge-model",
        fallbacks=lambda: 0,
    )

    assert (info.episodes, info.probes, info.checker) == (80, 300, "judge-model")
    assert load_frozen(path) == (info, full.run.episodes)
    adapter = get_adapter("custom")
    opts = {"suites": ["augmentation"], "seed": SEED}
    refs = adapter.instances(full.root / "custom", opts, 0)
    assert [adapter.load(full.root / "custom", ref) for ref in refs] == full.run.episodes


# the same seed


def small_run(augworld: ModuleType, root: Path, seed: int) -> Any:
    """4 of 12 histories and 2 conversations: 8 + 2 * 5 probes. The constants must be set."""
    augworld.small_data(root, *[f"m{n:03}" for n in range(12)], conversations=2)
    return augworld.run(root, seed=seed)


def frozen_bytes(root: Path, episodes: list[LoadedEpisode], seed: int) -> bytes:
    path = frozen_path(root, "augmentation", seed)
    freeze(
        path,
        episodes,
        suite="augmentation",
        version=1,
        seed=seed,
        model="gen-model",
        fallbacks=lambda: 0,
    )
    return path.read_bytes()


def test_the_same_seed_data_and_replies_give_the_same_bytes(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=18, histories=4)

    one = small_run(augworld, tmp_path / "one", 3)
    two = small_run(augworld, tmp_path / "two", 3)

    assert len(one.probes()) == 18
    assert frozen_bytes(tmp_path / "one", one.episodes, 3) == frozen_bytes(
        tmp_path / "two", two.episodes, 3
    )
    assert one.seeds() == two.seeds()


def test_another_seed_takes_other_histories_and_sends_other_seeds(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=18, histories=4)

    one = small_run(augworld, tmp_path / "one", 1)
    two = small_run(augworld, tmp_path / "two", 2)

    assert [lme_key(e) for e in one.of("longmemeval")] != [
        lme_key(e) for e in two.of("longmemeval")
    ]
    assert {seed for _, seed in one.seeds()} != {seed for _, seed in two.seeds()}


_SCRIPT = """\
import hashlib, importlib.util, json, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("augworld", sys.argv[1])
world = importlib.util.module_from_spec(spec)
sys.modules["augworld"] = world
spec.loader.exec_module(world)

import memh.benchmarks.custom
import memh.gen.augmentation as augmentation

augmentation.PROBES, augmentation.HISTORIES = 18, 4
root = Path(sys.argv[2])
world.small_data(root, *[f"m{n:03}" for n in range(12)], conversations=2)
run = world.run(root, seed=3)
made = [episode.model_dump(mode="json") for episode in run.episodes]
print(hashlib.sha256(json.dumps([made, run.seeds()], sort_keys=True).encode()).hexdigest())
"""


def test_nothing_depends_on_the_hash_of_the_process(augworld: ModuleType, tmp_path: Path) -> None:
    source = str(Path(memh.__file__).resolve().parents[1])
    printed = []
    for hash_seed in ("1", "2"):
        environment = os.environ | {"PYTHONPATH": source, "PYTHONHASHSEED": hash_seed}
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                _SCRIPT,
                str(augworld.__file__),
                str(tmp_path / hash_seed),
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        printed.append(done.stdout)

    assert printed[0] == printed[1]


# nothing is asked of a model if something is wrong


def refusing(model: str) -> FakeModel:
    def refuse(messages: list[Message]) -> Message:
        raise AssertionError("a model was asked")

    return FakeModel(refuse, model=model)


@pytest.mark.parametrize(
    "missing",
    [
        "longmemeval/items/S/index.json",
        "locomo/locomo10.json",
        "locomo/errors.json",
    ],
)
def test_missing_data_is_found_before_the_first_model_call(
    augworld: ModuleType, tmp_path: Path, missing: str
) -> None:
    augworld.small_data(tmp_path)
    (tmp_path / missing).unlink()
    writer, checker = refusing("gen-model"), refusing("judge-model")

    with pytest.raises(FileNotFoundError):
        list(Augmentation().generate(augworld.context(tmp_path, writer, checker)))

    assert writer.calls == [] and checker.calls == []


@pytest.mark.parametrize("case", ["no writer", "no checker", "one model for both"])
def test_two_different_models_are_needed(augworld: ModuleType, tmp_path: Path, case: str) -> None:
    augworld.small_data(tmp_path)
    writer: FakeModel | None = refusing("gen-model")
    checker: FakeModel | None = refusing("judge-model")
    if case == "no writer":
        writer = None
    elif case == "no checker":
        checker = None
    else:
        checker = refusing("gen-model")

    with pytest.raises(GenError):
        list(Augmentation().generate(augworld.context(tmp_path, writer, checker)))

    assert all(model.calls == [] for model in (writer, checker) if model is not None)


@pytest.mark.parametrize("failing", ["writer", "checker"])
def test_a_model_error_is_passed_on(augworld: ModuleType, tmp_path: Path, failing: str) -> None:
    augworld.small_data(tmp_path)
    failure = ModelError("unreachable")

    def fail(messages: list[Message]) -> Message:
        raise failure

    writer = FakeModel(augworld.Writer(), model="gen-model")
    checker = FakeModel(augworld.Checker(), model="judge-model")
    if failing == "writer":
        writer = FakeModel(fail, model="gen-model")
    else:
        checker = FakeModel(fail, model="judge-model")

    with pytest.raises(ModelError) as caught:
        list(Augmentation().generate(augworld.context(tmp_path, writer, checker)))

    assert caught.value is failure


# the rules of a candidate for the present value
#
# One history (1 now, 1 false premise) and one conversation with 4 probes, so at most 2 now.
# The writer offers the conversation a spoilt candidate and then a good one.

SPECIAL = (
    (
        "2:00 pm on 1 May, 2026",
        [
            "The vase was teal back then.",
            "The sofa was dark green back then.",
            "The flag was red back then.",
            "The oven dial\n showed  seven back then.",
        ],
    ),
    (
        "2:00 pm on 8 May, 2026",
        [
            "The vase is TEAL these days.",
            "The sofa is pale blue these days.",
            "The flag is tan these days.",
            "The oven dial shows nine these days.",
            "The rug was plum back then. The rug is pear these days.",
        ],
    ),
    ("2:00 pm on 20 May, 2026", ["The mug was lime back then."]),
    ("2:00 pm on 20 May, 2026", ["The mug is mint these days."]),
)


def side(data: dict[str, Any], value: str, quote: str) -> dict[str, str]:
    """A statement, with the source in which the quote stands (runs of space count as one)."""
    flat = " ".join(quote.split())
    (found,) = [s["source_id"] for s in data["sources"] if flat in " ".join(s["content"].split())]
    return {"source_id": found, "value": value, "quote": quote}


def special(
    data: dict[str, Any], question: str, old: str, old_quote: str, new: str, new_quote: str
) -> Change:
    return {
        "question": question,
        "older": side(data, old, old_quote),
        "newer": side(data, new, new_quote),
    }


@pytest.fixture
def world(augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    shrink(monkeypatch, probes=6, histories=1)
    augworld.write_data(
        tmp_path,
        [augworld.lme_item("m001")],
        [augworld.conversation("k00", extra_sessions=SPECIAL)],
    )
    return augworld


def offering(world: ModuleType, make: Callable[[dict[str, Any], list[Change]], list[Any]]) -> Any:
    """A writer whose candidates for the conversation are `make(data, good ones)`."""

    def changes(data: dict[str, Any], good: list[Change]) -> object:
        return make(data, good) if data["limit"] == 4 else good

    return world.Writer(changes=changes)


def now_questions(run: Any) -> list[str]:
    return sorted(probe.question for probe in run.probes("now", "locomo"))


def shade(topic: str) -> str:
    return f"Which shade is the {topic} now?"


FIRST, SECOND = shade("kitek00n00"), shade("kitek00n01")


def assert_full(run: Any) -> None:
    """All 6 probes: the conversation fills its share with false premises."""
    assert len(run.probes(None, "longmemeval")) == 2
    assert len(run.probes(None, "locomo")) == 4


def test_two_good_candidates_are_both_kept(world: ModuleType, tmp_path: Path) -> None:
    run = world.run(tmp_path, writer=offering(world, lambda data, good: good[:2]))

    assert now_questions(run) == [FIRST, SECOND]
    assert_full(run)


def part(name: str, field: str, value: object) -> Callable[[Change], Change]:
    """Change one field of the older or newer statement."""
    return lambda change: change | {name: change[name] | {field: value}}


def asking(question: str) -> Callable[[Change], Change]:
    return lambda change: change | {"question": question}


def swapped(change: Change) -> Change:
    return change | {"older": change["newer"], "newer": change["older"]}


OLD_FACT = "My kitek00n00 shade is amberk00n00 since round 1."
NEW_FACT = "My kitek00n00 shade is cobaltk00n00 since round 2."

SPOILS: dict[str, Callable[[Change], Change]] = {
    # 1: every string non-blank, and the question ends with "?"
    "blank question": asking(""),
    "question of spaces": asking("   "),
    "no question mark": asking("Which shade is the kitek00n00 now."),
    "mark not at the end": asking("Which shade? The kitek00n00 one"),
    "blank older value": part("older", "value", ""),
    "blank newer value": part("newer", "value", "  "),
    "blank older quote": part("older", "quote", " "),
    "blank newer quote": part("newer", "quote", ""),
    # 2: sources of the request, the newer one later
    "older source unknown": part("older", "source_id", "src-9999"),
    "newer source unknown": part("newer", "source_id", "src-9999"),
    "newer before older": swapped,
    # 3: quotes letter for letter
    "quote in other case": part("older", "quote", OLD_FACT.upper()),
    "quote with a letter changed": part("newer", "quote", NEW_FACT.replace("since", "sinse")),
    "quote of the other source": part("older", "quote", NEW_FACT),
    "quote without a space": part("newer", "quote", NEW_FACT.replace("shade is", "shadeis")),
    # 4: values in their quotes
    "older value not quoted": part("older", "value", "violet"),
    "newer value not quoted": part("newer", "value", "violet"),
    # 5: the question names neither value
    "question names the older": asking("Is the kitek00n00 still amberk00n00?"),
    "question names the newer": asking("Is the kitek00n00 COBALTK00N00 now?"),
    "question ends with a value": asking("Is the kitek00n00 now amberk00n00?"),
}


@pytest.mark.parametrize("case", SPOILS)
def test_a_candidate_that_breaks_a_rule_is_dropped(
    world: ModuleType, tmp_path: Path, case: str
) -> None:
    writer = offering(world, lambda data, good: [SPOILS[case](good[0]), good[1]])

    run = world.run(tmp_path, writer=writer)

    assert now_questions(run) == [SECOND]
    assert_full(run)
    checked = [one for one in run.checker_requests() if "a" in one and "kitek00" in one["question"]]
    assert [one["question"] for one in checked] == [SECOND]
    # Dropped without asking again.
    assert len([one for one in run.writer_requests() if one.get("limit") == 4]) == 1


SPECIAL_DROPPED: dict[str, tuple[str, str, str, str, str]] = {
    # question, older value and quote, newer value and quote
    "one source for both": (
        "Which fruit is the rug now?",
        "plum",
        "The rug was plum back then.",
        "pear",
        "The rug is pear these days.",
    ),
    "both sources of one moment": (
        "Which herb is the mug now?",
        "lime",
        "The mug was lime back then.",
        "mint",
        "The mug is mint these days.",
    ),
    "values that differ in case": (
        "What is the vase now?",
        "teal",
        "The vase was teal back then.",
        "TEAL",
        "The vase is TEAL these days.",
    ),
    "values that differ in outer space": (
        "What is the vase now?",
        " teal",
        "The vase was teal back then.",
        "TEAL ",
        "The vase is TEAL these days.",
    ),
    "a value of two words in the question": (
        "Is the sofa still Dark Green today?",
        "dark green",
        "The sofa was dark green back then.",
        "pale blue",
        "The sofa is pale blue these days.",
    ),
}


@pytest.mark.parametrize("case", SPECIAL_DROPPED)
def test_a_candidate_from_special_sentences_is_dropped(
    world: ModuleType, tmp_path: Path, case: str
) -> None:
    writer = offering(world, lambda data, good: [special(data, *SPECIAL_DROPPED[case]), good[1]])

    run = world.run(tmp_path, writer=writer)

    assert now_questions(run) == [SECOND]
    assert_full(run)


@pytest.mark.parametrize("rejected", [0, 1], ids=["all pass", "the first fails"])
def test_no_candidate_is_checked_once_its_quota_is_full(
    world: ModuleType, tmp_path: Path, rejected: int
) -> None:
    # The history wants 1 present value and the conversation 2; each is offered 3 or 4 good ones.
    def changes(data: dict[str, Any], good: list[Change]) -> object:
        if data["limit"] == 3:
            return [
                good[0],
                asking("What is the lamp like today?")(good[0]),
                asking("How is the lamp at present?")(good[0]),
            ]
        assert len(good) == 4
        return good

    seen: list[str] = []

    def verdict(data: dict[str, Any], good: dict[str, Any]) -> object:
        if "a" not in data:
            return good
        kind = "kite" if "amberk00" in data["a"] + data["b"] else "lamp"
        seen.append(kind)
        if seen.count(kind) <= rejected:
            return good | {"holds_at_end": "neither"}
        return good

    run = world.run(tmp_path, writer=world.Writer(changes=changes), checker=world.Checker(verdict))

    assert Counter(seen) == {"lamp": 1 + rejected, "kite": 2 + rejected}
    assert len(run.probes("now", "longmemeval")) == 1
    assert len(run.probes("now", "locomo")) == 2
    assert_full(run)


def test_a_value_inside_a_longer_word_of_the_question_is_allowed(
    world: ModuleType, tmp_path: Path
) -> None:
    question = "Which colour is the tattered flag that is standing now?"  # tatteRED, sTANding
    writer = offering(
        world,
        lambda data, good: [
            special(
                data,
                question,
                "red",
                "The flag was red back then.",
                "tan",
                "The flag is tan these days.",
            )
        ],
    )

    run = world.run(tmp_path, writer=writer)

    (probe,) = run.probes("now", "locomo")
    assert (probe.question, probe.gold_answers) == (question, ["tan"])


def test_runs_of_whitespace_in_a_quote_or_source_count_as_one_space(
    world: ModuleType, tmp_path: Path
) -> None:
    question = "What does the oven dial show now?"

    def make(data: dict[str, Any], good: list[Change]) -> list[Change]:
        older = "The oven dial showed seven back then."  # the source has "\n " and two spaces
        newer = "The oven  dial\nshows nine these days."  # the source has single spaces
        return [
            special(data, question, "seven", older, "nine", newer),
            part("older", "quote", OLD_FACT.replace(" ", "  \n"))(good[0]),
        ]

    run = world.run(tmp_path, writer=offering(world, make))

    assert now_questions(run) == sorted([question, FIRST])


def test_a_value_may_differ_in_case_from_its_quote(world: ModuleType, tmp_path: Path) -> None:
    writer = offering(world, lambda data, good: [part("newer", "value", "COBALTk00n00")(good[0])])

    run = world.run(tmp_path, writer=writer)

    (probe,) = run.probes("now", "locomo")
    assert probe.gold_answers == ["COBALTk00n00"]


def test_values_are_stored_without_outer_whitespace_and_quotes_as_given(
    world: ModuleType, tmp_path: Path
) -> None:
    # Both quotes stand in their sources, where runs of whitespace count as one space.
    older_quote = " My kitek00n00 shade is  amberk00n00 since\nround 1. "
    newer_quote = "  My kitek00n00 shade is cobaltk00n00 since round 2.\n"

    def make(data: dict[str, Any], good: list[Change]) -> list[Change]:
        older = good[0]["older"] | {"value": " amberk00n00 ", "quote": older_quote}
        newer = good[0]["newer"] | {"value": "  cobaltk00n00 ", "quote": newer_quote}
        return [good[0] | {"older": older, "newer": newer}]

    run = world.run(tmp_path, writer=offering(world, make))

    (probe,) = run.probes("now", "locomo")
    assert probe.gold_answers == ["cobaltk00n00"]
    (loaded,) = run.of("locomo")
    meta = loaded.probe_meta[probe.probe_id]
    assert (meta["older"]["value"], meta["older"]["quote"]) == ("amberk00n00", older_quote)
    assert (meta["newer"]["value"], meta["newer"]["quote"]) == ("cobaltk00n00", newer_quote)


@pytest.mark.parametrize(
    "repeat",
    [FIRST, FIRST.upper(), "  which shade   is the KITEK00N00 now? "],
    ids=["same", "case", "space"],
)
def test_a_question_that_was_accepted_is_not_accepted_again(
    world: ModuleType, tmp_path: Path, repeat: str
) -> None:
    writer = offering(world, lambda data, good: [good[0], asking(repeat)(good[1])])

    run = world.run(tmp_path, writer=writer)

    assert now_questions(run) == [FIRST]
    assert_full(run)


@pytest.mark.parametrize(
    "repeat",
    [
        "Who packed the cratek00n0?",
        "who PACKED  the cratek00n3?",
        "Who painted the gatek00?",  # unanswerable, but a question of the dataset
        "Who oiled the hingek00?",  # without evidence, the same
    ],
)
def test_a_question_of_the_dataset_is_not_accepted(
    world: ModuleType, tmp_path: Path, repeat: str
) -> None:
    writer = offering(world, lambda data, good: [asking(repeat)(good[0]), good[1]])

    run = world.run(tmp_path, writer=writer)

    assert now_questions(run) == [SECOND]


def test_the_dataset_question_of_a_history_is_compared_without_its_date(
    world: ModuleType, tmp_path: Path
) -> None:
    def changes(data: dict[str, Any], good: list[Change]) -> object:
        if data["limit"] == 3:
            return [asking(world.lme_question("m001").upper())(good[0])]
        return good

    run = world.run(tmp_path, writer=world.Writer(changes=changes))

    assert run.probes("now", "longmemeval") == []
    assert len(run.probes("false_premise", "longmemeval")) == 2


def test_a_source_of_the_history_that_was_not_sent_cannot_be_named(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=6, histories=1)
    early = ("2026/01/01 (Thu) 07:00", [("user", "The attic was mauve back then.")])
    augworld.write_data(
        tmp_path,
        [augworld.lme_item("m001", extra_sessions=[early])],  # it becomes src-0001
        [augworld.conversation("k00")],
    )
    outside = {
        "source_id": "src-0001",
        "value": "mauve",
        "quote": "The attic was mauve back then.",
    }

    def changes(data: dict[str, Any], good: list[Change]) -> object:
        if data["limit"] == 3:
            assert "src-0001" not in [s["source_id"] for s in data["sources"]]
            return [good[0] | {"older": outside}]
        return good

    run = augworld.run(tmp_path, writer=augworld.Writer(changes=changes))

    assert run.probes("now", "longmemeval") == []
    assert len(run.probes("false_premise", "longmemeval")) == 2


MALFORMED: list[Any] = [
    "not an object",
    7,
    None,
    [],
    {},
    {"question": FIRST},
    {"question": 5, "older": {}, "newer": {}},
    {"question": FIRST, "older": "x", "newer": "y"},
    {"question": FIRST, "older": {"source_id": "src-0001"}, "newer": None},
    {
        "question": FIRST,
        "older": {"source_id": "src-0001", "value": 3, "quote": OLD_FACT},
        "newer": {"source_id": "src-0002", "value": ["x"], "quote": NEW_FACT},
    },
]


@pytest.mark.parametrize("start", [0, 3, 6, 9])
def test_a_malformed_entry_drops_only_that_entry(
    world: ModuleType, tmp_path: Path, start: int
) -> None:
    # At most 3 of them and then a good one: the conversation's limit is 4.
    writer = offering(world, lambda data, good: [*MALFORMED[start : start + 3], good[1]])

    run = world.run(tmp_path, writer=writer)

    assert now_questions(run) == [SECOND]
    assert len([one for one in run.writer_requests() if one.get("limit") == 4]) == 1


def test_an_empty_list_is_a_usable_reply(world: ModuleType, tmp_path: Path) -> None:
    run = world.run(tmp_path, writer=offering(world, lambda data, good: []))

    assert run.probes("now", "locomo") == []
    assert len(run.probes("false_premise", "locomo")) == 4  # the whole share
    assert len([one for one in run.writer_requests() if one.get("limit") == 4]) == 1


@pytest.mark.parametrize("bad", ["no list here", "{}", '{"changes": "none"}', '{"changes": {}}'])
@pytest.mark.parametrize("times", [1, 2])
def test_a_reply_without_a_list_of_changes_is_asked_for_once_more(
    world: ModuleType, tmp_path: Path, bad: str, times: int
) -> None:
    asked: list[int] = []

    def changes(data: dict[str, Any], good: list[Change]) -> object:
        if data["limit"] == 4:
            asked.append(1)
            if len(asked) <= times:
                return bad
        return good

    run = world.run(tmp_path, writer=world.Writer(changes=changes))

    assert len(asked) == 2
    assert len(run.probes("now", "locomo")) == (2 if times == 1 else 0)
    assert_full(run)


# the rules of a false premise


@pytest.mark.parametrize(
    "spoil",
    [
        {"question": ""},
        {"question": "  "},
        {"question": "Where is the glass piano."},
        {"premise": ""},
        {"premise": " \n "},
        {"premise": None},
        {"question": 4},
        {"question": "who PACKED the cratek00n1?"},  # of the dataset
        {"question": "Who painted   the gatek00?"},  # of the dataset, unanswerable
    ],
    ids=[
        "blank question",
        "question of spaces",
        "no question mark",
        "blank premise",
        "premise of space",
        "no premise",
        "question not a string",
        "dataset question",
        "adversarial question",
    ],
)
def test_a_false_premise_that_breaks_a_rule_is_dropped(
    world: ModuleType, tmp_path: Path, spoil: dict[str, Any]
) -> None:
    spoilt: list[str] = []  # the premises that were offered with something wrong

    def premise(data: dict[str, Any], good: dict[str, str]) -> object:
        # The first question of the conversation gets only bad replies the first time round.
        if "crate" in data["question"] and (not spoilt or spoilt[0] == good["premise"]):
            spoilt.append(good["premise"])
            return good | spoil
        return good

    run = world.run(tmp_path, writer=world.Writer(premise=premise))

    assert spoilt
    assert_full(run)
    kept = [
        loaded.probe_meta[probe.probe_id]["premise"]
        for loaded in run.of("locomo")
        for probe in loaded.episode.probes
        if probe.category == "false_premise"
    ]
    assert len(kept) == 2 and spoilt[0] not in kept
    for probe in run.probes("false_premise"):
        assert "glass piano" in probe.question
    checked = [one for one in run.checker_requests() if "premise" in one]
    assert spoilt[0] not in [one["premise"] for one in checked]


def premise_calls(world: ModuleType, run: Any) -> list[Any]:
    """The writer's calls for a false premise about the conversation."""
    return [
        call
        for call in run.writer.calls
        if "crate" in world.request(call.messages).get("question", "")
    ]


def spoiling(world: ModuleType, reply: object, *, times: int) -> Any:
    """A writer whose first `times` replies about the conversation's premises are `reply`."""
    given: list[int] = []

    def premise(data: dict[str, Any], good: dict[str, str]) -> object:
        if "crate" in data["question"] and len(given) < times:
            given.append(1)
            if isinstance(reply, dict):
                return {k: v for k, v in (good | reply).items() if v != "absent!"}
            return reply
        return good

    return world.Writer(premise=premise)


NOT_STRINGS: list[object] = [
    {"question": "absent!"},  # the field is left out
    {"premise": "absent!"},
    {"question": "absent!", "premise": "absent!"},
    {"question": None},
    {"premise": None},
    {"question": 4},
    {"premise": ["a piano"]},
]


@pytest.mark.parametrize("reply", NOT_STRINGS)
def test_a_false_premise_reply_without_its_strings_is_asked_for_once_more(
    world: ModuleType, tmp_path: Path, reply: object
) -> None:
    run = world.run(tmp_path, writer=spoiling(world, reply, times=1))

    calls = premise_calls(world, run)
    assert len(calls) == 3  # 2 probes are wanted, and one reply was unusable
    first, again, other = calls
    assert again.messages[:2] == first.messages
    assert len(again.messages) > 2  # with the reason
    assert again.seed == first.seed
    assert len(first.messages) == len(other.messages) == 2
    assert len(premises_of(run)) == 2
    assert_full(run)


def test_two_false_premise_replies_without_their_strings_give_up_that_call(
    world: ModuleType, tmp_path: Path
) -> None:
    run = world.run(tmp_path, writer=spoiling(world, {"premise": None}, times=2))

    calls = premise_calls(world, run)
    assert [len(call.messages) > 2 for call in calls] == [False, True, False, False]
    assert_full(run)


@pytest.mark.parametrize(
    "reply",
    [{"question": ""}, {"question": " \n "}, {"premise": ""}, {"premise": "   "}],
    ids=["no question", "question of space", "no premise", "premise of space"],
)
def test_a_false_premise_reply_with_blank_strings_is_dropped_without_asking_again(
    world: ModuleType, tmp_path: Path, reply: object
) -> None:
    run = world.run(tmp_path, writer=spoiling(world, reply, times=1))

    calls = premise_calls(world, run)
    assert len(calls) == 3  # the dropped one and the 2 that are kept
    assert [len(call.messages) for call in calls] == [2, 2, 2]
    assert len(premises_of(run)) == 2
    checked = [one for one in run.checker_requests() if "premise" in one]
    assert len(checked) == 3  # 1 of the history and 2 of the conversation
    assert_full(run)


def test_a_false_premise_is_not_accepted_twice(world: ModuleType, tmp_path: Path) -> None:
    offered: list[int] = []

    def premise(data: dict[str, Any], good: dict[str, str]) -> object:
        if "crate" in data["question"] and len(offered) < 2:
            offered.append(1)
            return good | {"question": "Where is the glass piano?"}
        return good

    run = world.run(tmp_path, writer=world.Writer(premise=premise))

    assert len(offered) == 2
    questions = [probe.question for probe in run.probes("false_premise", "locomo")]
    assert len(questions) == 2
    assert questions.count("Where is the glass piano?") == 1
    assert_full(run)


# the check


def checking(world: ModuleType, reply: object, *, times: int = 99) -> Any:
    """A checker that gives `reply` up to `times` times for the first conversation candidate."""
    given: list[int] = []

    def verdict(data: dict[str, Any], good: dict[str, Any]) -> object:
        if "a" in data and "kitek00n00" in data["question"] and len(given) < times:
            given.append(1)
            if reply == "older":
                return good | {"holds_at_end": "b" if good["holds_at_end"] == "a" else "a"}
            if isinstance(reply, dict):
                return {key: value for key, value in (good | reply).items() if value != "absent!"}
            return reply
        return good

    return world.Checker(verdict)


def first_checks(run: Any) -> int:
    return sum("a" in one and "kitek00n00" in one["question"] for one in run.checker_requests())


@pytest.mark.parametrize(
    "reply",
    [
        "older",
        {"holds_at_end": "neither"},
        {"holds_at_end": "unclear"},
        {"other_was_true_before": False},
    ],
    ids=["the older value", "neither", "unclear", "the other was never true"],
)
def test_a_present_value_that_fails_the_check_is_dropped(
    world: ModuleType, tmp_path: Path, reply: object
) -> None:
    writer = offering(world, lambda data, good: good[:2])

    run = world.run(tmp_path, writer=writer, checker=checking(world, reply))

    assert now_questions(run) == [SECOND]
    assert first_checks(run) == 1  # a usable reply is final
    assert_full(run)


UNUSABLE: list[object] = [
    "I think it is a.",
    "[1]",
    {"holds_at_end": "c"},
    {"holds_at_end": "both"},
    {"holds_at_end": None},
    {"holds_at_end": "absent!"},  # the field is left out
    {"other_was_true_before": "absent!"},
    {"other_was_true_before": "true"},
    {"other_was_true_before": None},
    '{"holds_at_end": "a", "other_was_true_before": true, "why": "\\ud800"}',
    '{"holds_at_end": "b", "other_was_true_before": true, "why": "\\udfff"}',
]


@pytest.mark.parametrize("reply", UNUSABLE)
def test_two_unusable_replies_of_the_checker_drop_the_candidate(
    world: ModuleType, tmp_path: Path, reply: object
) -> None:
    writer = offering(world, lambda data, good: good[:2])

    run = world.run(tmp_path, writer=writer, checker=checking(world, reply))

    assert now_questions(run) == [SECOND]
    assert first_checks(run) == 2
    assert_full(run)


@pytest.mark.parametrize("reply", UNUSABLE[:4])
def test_after_one_unusable_reply_the_checker_is_asked_once_more(
    world: ModuleType, tmp_path: Path, reply: object
) -> None:
    writer = offering(world, lambda data, good: good[:2])

    run = world.run(tmp_path, writer=writer, checker=checking(world, reply, times=1))

    assert now_questions(run) == [FIRST, SECOND]
    assert first_checks(run) == 2


def rejecting_first_premise(world: ModuleType, reply: object, rejected: list[str]) -> Any:
    """A checker that gives `reply` for the first conversation premise it sees, every time."""

    def verdict(data: dict[str, Any], good: dict[str, Any]) -> object:
        if "premise" in data and "crate" in data["premise"]:
            if not rejected or rejected[0] == data["premise"]:
                rejected.append(data["premise"])
                return reply
        return good

    return world.Checker(verdict)


def premises_of(run: Any) -> list[str]:
    return [
        loaded.probe_meta[probe.probe_id]["premise"]
        for loaded in run.of("locomo")
        for probe in loaded.episode.probes
        if probe.category == "false_premise"
    ]


@pytest.mark.parametrize(
    ("reply", "calls"),
    [
        ({"premise": "supported", "answerable": False}, 1),
        ({"premise": "supported", "answerable": True}, 1),
        ({"premise": "absent", "answerable": True}, 1),
        ({"premise": "contradicted", "answerable": True}, 1),
        ({"premise": "maybe", "answerable": False}, 2),
        ({"premise": "absent", "answerable": "false"}, 2),
        ({"premise": "absent", "answerable": 0}, 2),
        ({"premise": "absent"}, 2),
        ({"answerable": False}, 2),
        ("no idea", 2),
    ],
)
def test_a_false_premise_that_fails_the_check_is_dropped(
    world: ModuleType, tmp_path: Path, reply: object, calls: int
) -> None:
    rejected: list[str] = []

    run = world.run(tmp_path, checker=rejecting_first_premise(world, reply, rejected))

    assert len(rejected) == calls
    assert len(premises_of(run)) == 2 and rejected[0] not in premises_of(run)
    assert_full(run)


def test_a_contradicted_premise_without_an_answer_passes(world: ModuleType, tmp_path: Path) -> None:
    rejected: list[str] = []
    reply = {"premise": "contradicted", "answerable": False}

    run = world.run(tmp_path, checker=rejecting_first_premise(world, reply, rejected))

    assert len(rejected) == 1
    assert rejected[0] in premises_of(run)


def test_fenced_replies_are_read(world: ModuleType, tmp_path: Path) -> None:
    def fenced(data: dict[str, Any], good: Any) -> object:
        return f"```json\n{json.dumps(good)}\n```"

    def changes(data: dict[str, Any], good: list[Change]) -> object:
        return fenced(data, {"changes": good})

    run = world.run(
        tmp_path,
        writer=world.Writer(changes=changes, premise=fenced),
        checker=world.Checker(fenced),
    )

    assert_full(run)
    assert len(run.probes("now")) == 3  # 1 + 2


def test_without_a_pass_of_the_checker_nothing_is_kept(world: ModuleType, tmp_path: Path) -> None:
    checker = world.Checker(lambda data, good: "no")

    with pytest.raises(GenError) as caught:
        world.run(tmp_path, checker=checker)

    assert re.search(r"\b0\b", str(caught.value))


# shortages and the mix


def shares(run: Any) -> list[int]:
    return [len(one.episode.probes) for one in run.of("locomo")]


def barren(world: ModuleType, *keys: str) -> Any:
    """A writer that gives nothing usable for these histories."""

    def changes(data: dict[str, Any], good: list[Change]) -> object:
        text = json.dumps(data)
        return [] if any(f"lamp{key} " in text or f"kite{key}n" in text for key in keys) else good

    def premise(data: dict[str, Any], good: dict[str, str]) -> object:
        question = data["question"]
        if any(f"lamp{key} " in question or f"crate{key}n" in question for key in keys):
            return good | {"question": "No question mark"}
        return good

    return world.Writer(changes=changes, premise=premise)


def test_locomo_shares_what_is_missing_and_earlier_conversations_get_one_more(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=17, histories=2)
    augworld.small_data(tmp_path, "m001", "m002", "m003", conversations=3)

    run = augworld.run(tmp_path)

    assert len(run.of("longmemeval")) == 2
    assert shares(run) == [5, 4, 4]  # 17 - 4 = 13
    for loaded, most in zip(run.of("locomo"), [2, 2, 2], strict=True):  # half, rounded down
        assert sum(p.category == "now" for p in loaded.episode.probes) == most
    limits = [one["limit"] for one in run.writer_requests() if "limit" in one]
    assert sorted(limits) == [3, 3, 4, 4, 4]


def test_a_history_that_does_not_reach_2_probes_is_skipped_for_the_next(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=10, histories=3)
    augworld.small_data(tmp_path, *[f"m{n:03}" for n in range(1, 7)])
    plain = augworld.run(tmp_path)
    first = lme_key(plain.of("longmemeval")[0])

    def premise(data: dict[str, Any], good: dict[str, str]) -> object:
        if f"lamp{first} " in data["question"]:  # it still has its `now` candidate
            return good | {"question": "No question mark"}
        return good

    run = augworld.run(tmp_path, writer=augworld.Writer(premise=premise))

    kept = run.of("longmemeval")
    assert [one.episode.instance[-2:] for one in kept] == ["01", "02", "03"]
    assert len(kept) == 3 and first not in [lme_key(one) for one in kept]
    assert [len(one.episode.probes) for one in kept] == [2, 2, 2]
    assert shares(run) == [4]


def test_a_history_without_a_present_value_gets_2_false_premises(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=8, histories=2)
    augworld.small_data(tmp_path, "m001", "m002")

    def changes(data: dict[str, Any], good: list[Change]) -> object:
        return [] if "lampm001 " in json.dumps(data) else good

    run = augworld.run(tmp_path, writer=augworld.Writer(changes=changes))

    kinds = {
        lme_key(one): sorted(probe.category for probe in one.episode.probes)
        for one in run.of("longmemeval")
    }
    assert kinds == {
        "m001": ["false_premise", "false_premise"],
        "m002": ["false_premise", "now"],
    }


def test_a_history_is_asked_for_a_false_premise_at_most_6_times(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=10, histories=4)
    augworld.small_data(tmp_path, "m001", "m002", "m003", "m004")

    run = augworld.run(tmp_path, writer=barren(augworld, "m002"))

    calls = [
        call
        for call in run.writer.calls
        if "lampm002 before" in augworld.request(call.messages).get("question", "")
    ]
    assert 2 <= len(calls) <= 6
    assert len({call.seed for call in calls}) == len(calls)
    assert sorted(lme_key(one) for one in run.of("longmemeval")) == ["m001", "m003", "m004"]
    assert shares(run) == [4]  # 10 - 3 * 2


def test_locomo_makes_up_for_histories_that_run_out(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=12, histories=3)
    augworld.small_data(tmp_path, "m001", conversations=3)

    run = augworld.run(tmp_path)

    assert len(run.of("longmemeval")) == 1
    assert shares(run) == [4, 3, 3]  # 12 - 2 = 10


def test_the_next_conversations_take_over_what_one_falls_short(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=18, histories=2)
    augworld.small_data(tmp_path, "m001", "m002", conversations=3)

    run = augworld.run(tmp_path, writer=barren(augworld, "k00"))

    assert len(run.probes()) == 18
    # A conversation without a probe is not an episode, and the numbers have no gap.
    assert [one.episode.instance.rsplit("-", 2)[1:] for one in run.of("locomo")] == [
        ["locomo", "01"],
        ["locomo", "02"],
    ]
    assert [conv_key(one) for one in run.of("locomo")] == ["k01", "k02"]
    # 18 - 2 * 2 = 14, shared 5, 5, 4. k00 gives none of its 5: k01 gets 5 + 5, k02 keeps 4.
    assert shares(run) == [10, 4]
    for loaded in run.of("locomo"):
        now = sum(probe.category == "now" for probe in loaded.episode.probes)
        assert now <= len(loaded.episode.probes) // 2


def test_a_shortfall_passes_through_two_conversations_to_the_third(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=22, histories=2)
    augworld.small_data(tmp_path, "m001", "m002", conversations=4)

    run = augworld.run(tmp_path, writer=barren(augworld, "k00", "k01"))

    # 22 - 4 = 18, shared 5, 5, 4, 4. k00 gives none: k01 wants 5 + 5 = 10 and gives none:
    # k02 wants 4 + 10 = 14; k03 keeps 4.
    assert [conv_key(one) for one in run.of("locomo")] == ["k02", "k03"]
    assert shares(run) == [14, 4]


def test_only_what_is_missing_of_a_share_goes_to_the_next_conversation(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=18, histories=2)
    augworld.small_data(tmp_path, "m001", "m002", conversations=3)

    def premise(data: dict[str, Any], good: dict[str, str]) -> object:
        if "cratek00n" in data["question"]:
            return good | {"question": "No question mark"}
        return good

    run = augworld.run(tmp_path, writer=augworld.Writer(premise=premise))

    # Shares 5, 5, 4. k00 gives its 2 present values (half of 5) and no false premise: 3 are
    # missing, so k01 gets 5 + 3 = 8 and k02 keeps 4.
    assert shares(run) == [2, 8, 4]


def test_a_shortfall_of_the_last_conversation_is_not_given_back_to_earlier_ones(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=18, histories=2)
    augworld.small_data(tmp_path, "m001", "m002", conversations=3)

    with pytest.raises(GenError) as caught:
        augworld.run(tmp_path, writer=barren(augworld, "k02"))

    assert re.search(r"\b14\b", str(caught.value))  # 2 * 2 + 5 + 5


def test_a_shortage_in_the_end_is_an_error_that_names_the_number(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=41, histories=3)
    augworld.small_data(tmp_path, "m001", "m002", "m003", conversations=2)

    with pytest.raises(GenError) as caught:
        augworld.run(tmp_path, writer=barren(augworld, "k00", "k01"))

    assert re.search(r"\b6\b", str(caught.value))  # the 3 histories only


def test_a_conversation_is_asked_for_false_premises_at_most_4_times_the_number_wanted(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=10, histories=1)
    augworld.write_data(
        tmp_path, [augworld.lme_item("m001")], [augworld.conversation("k00", answerable=3)]
    )
    writer = barren(augworld, "k00")
    model = FakeModel(writer, model="gen-model")
    checker = FakeModel(augworld.Checker(), model="judge-model")

    with pytest.raises(GenError):
        list(Augmentation().generate(augworld.context(tmp_path, model, checker)))

    calls = [
        (augworld.request(call.messages)["question"], call.seed)
        for call in model.calls
        if "crate" in augworld.request(call.messages).get("question", "")
    ]
    assert 3 < len(calls) <= 32  # round again, 4 * 8 at most
    assert len(set(calls)) == len(calls)  # each time with another seed
    assert {question for question, _ in calls} == {
        augworld.conversation_question("k00", n) for n in range(3)
    }


def test_there_are_never_more_present_values_than_the_maximum(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=20, histories=4, max_now=3)
    augworld.small_data(tmp_path, "m001", "m002", "m003", "m004", conversations=2)

    run = augworld.run(tmp_path)

    assert len(run.probes()) == 20
    assert len(run.probes("now")) == 3
    assert len(run.probes("false_premise")) == 17


# the user's turns


def test_the_checker_reads_only_the_turns_of_the_user_of_a_history(
    augworld: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shrink(monkeypatch, probes=2, histories=1)
    extra = [
        ("2026/01/01 (Thu) 07:00", [("assistant", "CCC0 nobody else is here.")]),
        (
            "2026/01/01 (Thu) 08:00",
            [
                ("user", "BBB1 first.\n\nassistantship BBB2 second.\nassistant: BBB3 quoted."),
                ("assistant", "CCC1 reply.\n\nCCC2 more of the reply."),
                ("user", "BBB4 she wrote user: and assistant: mid-line.\n\nBBB5 last."),
                ("assistant", "CCC3 goodbye."),
            ],
        ),
        (
            "2026/01/01 (Thu) 09:00",
            [("assistant", "CCC4 opening.\n\nCCC5 on."), ("user", "BBB6 reply to it.")],
        ),
        (
            "2026/01/10 (Sat) 18:45",  # turns of the user one after another
            [("user", "BBB7 one."), ("user", "BBB8 two."), ("user", "BBB9 three.")],
        ),
    ]
    augworld.write_data(
        tmp_path,
        [augworld.lme_item("m001", extra_sessions=extra)],
        [augworld.conversation("k00")],
    )

    run = augworld.run(tmp_path)

    # The session without a turn of the user is left out; the others have the user's turns only,
    # without `user: `, joined by a blank line.
    expected = [
        (
            "2026-01-01 08:00",
            "BBB1 first.\n\nassistantship BBB2 second.\nassistant: BBB3 quoted."
            "\n\nBBB4 she wrote user: and assistant: mid-line.\n\nBBB5 last.",
        ),
        ("2026-01-01 09:00", "BBB6 reply to it."),
        ("2026-01-02 08:00", "Good morning, this is day m001."),
        ("2026-01-05 10:00", augworld.fact("lampm001", "amberm001", 1)),
        ("2026-01-10 18:45", "BBB7 one.\n\nBBB8 two.\n\nBBB9 three."),
        ("2026-02-10 10:00", augworld.fact("lampm001", "cobaltm001", 2)),
    ]
    checked = run.checker_requests()
    assert checked
    for data in checked:
        assert sorted((one["date"], one["content"]) for one in data["history"]) == expected


# only the first `limit` entries of `changes` count


def kite_checks(run: Any) -> list[str]:
    """The questions of the present-value checks of the conversation."""
    return [
        one["question"]
        for one in run.checker_requests()
        if "a" in one and "amberk00" in one["a"] + one["b"]
    ]


@pytest.mark.parametrize(
    "first_three",
    [
        ["not an object", 7, None],
        [{}, {"question": FIRST}, []],
        ["x", "y", "z"],
    ],
    ids=["no objects", "incomplete", "strings"],
)
def test_malformed_entries_use_up_places_of_the_limit(
    world: ModuleType, tmp_path: Path, first_three: list[Any]
) -> None:
    # The limit is 4: the first good one is the 4th entry, the second the 5th.
    writer = offering(world, lambda data, good: [*first_three, good[0], good[1]])

    run = world.run(tmp_path, writer=writer)

    assert now_questions(run) == [FIRST]
    assert kite_checks(run) == [FIRST]
    assert len([one for one in run.writer_requests() if one.get("limit") == 4]) == 1
    assert_full(run)


def test_an_entry_after_the_limit_does_not_replace_one_that_failed(
    world: ModuleType, tmp_path: Path
) -> None:
    fifth = "What about the last kite now?"
    writer = offering(world, lambda data, good: [*good, asking(fifth)(good[3])])
    checker = world.Checker(
        lambda data, good: good | {"holds_at_end": "neither"} if "a" in data else good
    )

    run = world.run(tmp_path, writer=writer, checker=checker)

    assert len(kite_checks(run)) == 4 and fifth not in kite_checks(run)
    assert run.probes("now") == []
    assert_full(run)


def test_the_limit_of_a_history_is_3_entries(world: ModuleType, tmp_path: Path) -> None:
    def changes(data: dict[str, Any], good: list[Change]) -> object:
        return [None, {}, "x", good[0]] if data["limit"] == 3 else good

    run = world.run(tmp_path, writer=world.Writer(changes=changes))

    assert run.probes("now", "longmemeval") == []
    assert len(run.probes("false_premise", "longmemeval")) == 2
    assert not [one for one in run.checker_requests() if "a" in one and "lamp" in one["question"]]


# a question gets one check


def respaced(question: str) -> str:
    return "  " + question.replace(" ", "   ", 2)


REPEATS: list[Callable[[str], str]] = [str, str.upper, respaced]
REPEAT_IDS = ["same", "case", "spacing"]


@pytest.mark.parametrize("repeat", REPEATS, ids=REPEAT_IDS)
def test_a_rejected_present_value_is_not_checked_again(
    world: ModuleType, tmp_path: Path, repeat: Callable[[str], str]
) -> None:
    writer = offering(world, lambda data, good: [good[0], asking(repeat(FIRST))(good[0]), good[1]])
    # It rejects the first check only, so a second one would pass the candidate.
    checker = checking(world, {"holds_at_end": "neither"}, times=1)

    run = world.run(tmp_path, writer=writer, checker=checker)

    assert kite_checks(run) == [FIRST, SECOND]
    assert now_questions(run) == [SECOND]
    assert_full(run)


def test_a_present_value_without_a_usable_verdict_is_not_checked_again(
    world: ModuleType, tmp_path: Path
) -> None:
    writer = offering(world, lambda data, good: [good[0], good[0], good[1]])

    run = world.run(tmp_path, writer=writer, checker=checking(world, "no idea", times=2))

    assert kite_checks(run) == [FIRST, FIRST, SECOND]  # one check of 2 requests, then the other
    assert now_questions(run) == [SECOND]
    assert_full(run)


def test_a_history_takes_another_candidate_after_a_repeat(
    world: ModuleType, tmp_path: Path
) -> None:
    other = "How is the lamp at present?"

    def changes(data: dict[str, Any], good: list[Change]) -> object:
        if data["limit"] == 3:
            return [good[0], good[0], asking(other)(good[0])]
        return good

    checked: list[str] = []

    def verdict(data: dict[str, Any], good: dict[str, Any]) -> object:
        if "a" in data and "lamp" in data["question"]:
            checked.append(data["question"])
            if len(checked) == 1:
                return good | {"holds_at_end": "neither"}
        return good

    run = world.run(tmp_path, writer=world.Writer(changes=changes), checker=world.Checker(verdict))

    assert checked == [shade("lampm001"), other]
    (probe,) = run.probes("now", "longmemeval")
    assert probe.question == world.DATE_LINE + other


PIANO = "Where is the glass piano?"


def flat_lower(question: str) -> str:
    return " ".join(question.split()).lower()


@pytest.mark.parametrize("repeat", REPEATS, ids=REPEAT_IDS)
@pytest.mark.parametrize(
    "rejection",
    [{"premise": "supported", "answerable": False}, "no idea"],
    ids=["supported", "unusable"],
)
@pytest.mark.parametrize("history", ["crate", "lamp"])
def test_a_rejected_false_premise_is_not_checked_again(
    world: ModuleType,
    tmp_path: Path,
    history: str,
    rejection: object,
    repeat: Callable[[str], str],
) -> None:
    offered: list[str] = []

    def premise(data: dict[str, Any], good: dict[str, str]) -> object:
        if history in data["question"] and len(offered) < 2:
            offered.append(PIANO if not offered else repeat(PIANO))
            return good | {"question": offered[-1]}
        return good

    requests: list[str] = []

    def verdict(data: dict[str, Any], good: dict[str, Any]) -> object:
        if "premise" in data and flat_lower(data["question"]) == PIANO.lower():
            requests.append(data["question"])
            # Only the first check rejects; an unusable reply takes 2 requests to do so.
            if len(requests) <= (2 if isinstance(rejection, str) else 1):
                return rejection
        return good

    run = world.run(tmp_path, writer=world.Writer(premise=premise), checker=world.Checker(verdict))

    assert len(offered) == 2
    assert requests == [PIANO] * (2 if isinstance(rejection, str) else 1)
    for probe in run.probes("false_premise"):
        assert flat_lower(probe.question.removeprefix(world.DATE_LINE)) != PIANO.lower()
    assert_full(run)


def test_a_question_checked_as_a_present_value_is_not_checked_as_a_false_premise(
    world: ModuleType, tmp_path: Path
) -> None:
    offered: list[int] = []

    def premise(data: dict[str, Any], good: dict[str, str]) -> object:
        if "crate" in data["question"] and not offered:
            offered.append(1)
            return good | {"question": FIRST}
        return good

    writer = world.Writer(
        changes=lambda data, good: good[:1] if data["limit"] == 4 else good, premise=premise
    )

    run = world.run(tmp_path, writer=writer, checker=checking(world, {"holds_at_end": "neither"}))

    assert offered
    assert FIRST not in [one["question"] for one in run.checker_requests() if "premise" in one]
    assert FIRST not in [probe.question for probe in run.probes()]
    assert_full(run)
