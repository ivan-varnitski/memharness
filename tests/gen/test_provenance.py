"""Tests for memh.gen.provenance: the generated suite of who, where and when probes.

Everything is read from the generated episodes and from what the generator asked the model to
reword: a statement's `keep` holds the subject and the value, a decoy's only the subject.
"""

import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from os.path import commonprefix
from pathlib import Path

import pytest

import memh
import memh.benchmarks.custom  # registers the adapter
from memh.benchmarks.base import LoadedEpisode, get_adapter
from memh.gen.base import GenContext, Paraphraser, get_suite, suite_names
from memh.gen.freeze import freeze, frozen_path, load_frozen
from memh.gen.provenance import Provenance
from memh.ids import assign
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say
from memh.schema import Message, Probe, Source
from memh.trace import Recorder, TraceWriter

SEED, OTHER_SEED, THIRD_SEED = 1, 2, 3
SEEDED = ("run", "other", "third")  # the fixtures with a suite of each seed
PLATFORMS = {"meeting", "email", "chat"}
KINDS = ("who", "where", "when")
MONTHS = (
    "January February March April May June July August September October November December"
).split()
MARK = "zq"
INVALID = "I would rather not."

Reword = Callable[[str, list[str], int], str]


# the fake model and the runs


@dataclass(frozen=True)
class Call:
    """One text the generator had reworded, and the text it could use instead."""

    text: str
    keep: tuple[str, ...]
    used: str


@dataclass(frozen=True)
class Run:
    episodes: list[LoadedEpisode]
    calls: list[Call]
    model_calls: int
    fallbacks: int


def tag(number: int) -> str:
    """A word of consonants, different for every call; it holds no name and no value."""
    return MARK + "".join("bcdfghjk"[(number >> shift) & 7] for shift in (9, 6, 3, 0))


def echo(text: str, keep: list[str], number: int) -> str:
    return f"{text} {tag(number)}"


def generate(
    directory: Path,
    reword: Reword | None,
    *,
    seed: int = SEED,
    rng_seed: int | None = None,
) -> Run:
    """Generate the suite; without *reword* no reply is usable, so the templates' texts stay."""
    calls: list[Call] = []

    def answer(messages: list[Message]) -> Message:
        asked = json.loads(next(m.content for m in messages if m.role == "user"))
        retry = any(m.role == "assistant" for m in messages)
        if reword is None:
            if not retry:
                calls.append(Call(asked["text"], tuple(asked["keep"]), asked["text"]))
            return say(INVALID)
        reply = reword(asked["text"], asked["keep"], len(calls))
        calls.append(Call(asked["text"], tuple(asked["keep"]), reply))
        return say(json.dumps({"text": reply}, ensure_ascii=False))

    model = FakeModel(answer, model="gen-model")
    paraphraser = Paraphraser(model, Recorder(TraceWriter(directory), "gen", {}))
    context = GenContext(
        seed=seed,
        rng=random.Random(f"{seed if rng_seed is None else rng_seed}:provenance:1"),
        paraphraser=paraphraser,
        data_root=directory,
    )
    episodes = list(Provenance().generate(context))
    return Run(episodes, calls, len(model.calls), paraphraser.fallbacks)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The suite with every statement and decoy reworded."""
    return generate(tmp_path_factory.mktemp("echo"), echo)


@pytest.fixture(scope="module")
def other(tmp_path_factory: pytest.TempPathFactory) -> Run:
    return generate(tmp_path_factory.mktemp("other"), echo, seed=OTHER_SEED)


@pytest.fixture(scope="module")
def third(tmp_path_factory: pytest.TempPathFactory) -> Run:
    return generate(tmp_path_factory.mktemp("third"), echo, seed=THIRD_SEED)


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The suite with the templates' texts, since the model never replies usably."""
    return generate(tmp_path_factory.mktemp("plain"), None)


# what an episode says


@dataclass(frozen=True)
class Fact:
    """One probe with its statement and decoy."""

    probe: Probe
    meta: dict[str, str]
    subject: str
    value: str
    source: Source
    decoy: Source
    statement: Call
    decoy_call: Call


def facts(run: Run, loaded: LoadedEpisode) -> list[Fact]:
    """The 15 facts, found from the probes, their sources and the reworded texts."""
    sources = {source.source_id: source for source in loaded.episode.sources}
    statements = {call.used: call for call in run.calls if len(call.keep) == 2}
    decoys = {call.used: call for call in run.calls if len(call.keep) == 1}
    found = []
    for probe in loaded.episode.probes:
        meta = loaded.probe_meta[probe.probe_id]
        assert len(probe.evidence_source_ids) == 1
        source = sources[probe.evidence_source_ids[0]]
        assert meta["decoy_source_id"] in sources
        decoy = sources[meta["decoy_source_id"]]
        stated = [
            call
            for used, call in statements.items()
            if used in source.content and all(part in probe.question for part in call.keep)
        ]
        assert len(stated) == 1, f"the statement of {probe.question!r} in {source.content!r}"
        echoed = [
            call
            for used, call in decoys.items()
            if used in decoy.content and call.keep[0] in stated[0].keep
        ]
        assert len(echoed) == 1, f"the decoy of {probe.question!r} in {decoy.content!r}"
        subject = echoed[0].keep[0]
        rest = [part for part in stated[0].keep if part != subject]
        assert len(rest) == 1
        found.append(Fact(probe, meta, subject, rest[0], source, decoy, stated[0], echoed[0]))
    assert len(found) == 15
    return found


def every_fact(run: Run) -> Iterator[tuple[LoadedEpisode, Fact]]:
    assert len(run.episodes) == 10
    for loaded in run.episodes:
        for fact in facts(run, loaded):
            yield loaded, fact


def when(source: Source) -> datetime:
    assert source.timestamp is not None
    return source.timestamp


def full_date(source: Source) -> str:
    moment = when(source)
    return f"{moment.day} {MONTHS[moment.month - 1]} {moment.year}"


def speaker_of(source: Source, text: str) -> str:
    """Who says *text*: the start of its line, or the sender of an email."""
    if source.platform == "email":
        senders = [line for line in source.content.splitlines() if line.startswith("From:")]
        assert len(senders) == 1, source.content
        names = [name for name in source.participants if name in senders[0]]
    else:
        lines = [line for line in source.content.splitlines() if text in line]
        assert len(lines) == 1, source.content
        names = [name for name in source.participants if lines[0].startswith(f"{name}: ")]
    assert len(names) == 1, source.content
    return names[0]


def skeleton(text: str, subject: str, value: str) -> str:
    """A text without its subject and value; the longer goes first, as one may hold the other."""
    parts = sorted([(subject, "<subject>"), (value, "<value>")], key=lambda one: -len(one[0]))
    for part, placeholder in parts:
        text = text.replace(part, placeholder)
    return text


def everyone(loaded: LoadedEpisode) -> set[str]:
    return {name for source in loaded.episode.sources for name in source.participants}


def first_name(name: str) -> str:
    return name.split()[0]


# the corpus


def test_the_suite_is_registered_under_its_name() -> None:
    suite = get_suite("provenance")

    assert isinstance(suite, Provenance)
    assert (suite.name, suite.version) == ("provenance", 1)
    assert "provenance" in suite_names()


@pytest.mark.parametrize("which", ["run", "other"])
def test_there_are_10_episodes_of_15_probes(which: str, request: pytest.FixtureRequest) -> None:
    seed = SEED if which == "run" else OTHER_SEED
    made: Run = request.getfixturevalue(which)

    instances = [loaded.episode.instance for loaded in made.episodes]

    assert sorted(instances) == [f"custom-provenance-s{seed}-{n:02d}" for n in range(1, 11)]
    for loaded in made.episodes:
        instance = loaded.episode.instance
        ids = [probe.probe_id for probe in loaded.episode.probes]
        assert sorted(ids) == [f"{instance}-q{n:02d}" for n in range(1, 16)]
        assert {probe.instance_id for probe in loaded.episode.probes} == {instance}
        assert {source.instance_id for source in loaded.episode.sources} == {instance}


@pytest.mark.parametrize("which", ["run", "other"])
def test_every_episode_has_enough_sources_of_each_platform(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    assert len(made.episodes) == 10
    for loaded in made.episodes:
        sources = loaded.episode.sources
        platforms = Counter(source.platform for source in sources)
        assert set(platforms) == PLATFORMS
        assert min(platforms.values()) >= 10
        assert 40 <= len(sources) <= 60
        for source in sources:
            assert source.channel
            assert source.participants
            assert len(set(source.participants)) == len(source.participants)


@pytest.mark.parametrize("which", ["run", "other"])
def test_an_episode_is_five_weeks_of_working_hours(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    assert len(made.episodes) == 10
    for loaded in made.episodes:
        moments = [when(source) for source in loaded.episode.sources]
        assert len(set(moments)) == len(moments)
        for moment in moments:
            assert moment.utcoffset() == timedelta(0)
            assert moment.weekday() < 5
            assert time(8) <= moment.time() <= time(18)
        mondays = sorted({m.date() - timedelta(days=m.weekday()) for m in moments})
        assert mondays == [mondays[0] + timedelta(weeks=n) for n in range(5)]


def test_the_source_ids_are_those_of_memh_ids_assign(run: Run) -> None:
    assert len(run.episodes) == 10
    for loaded in run.episodes:
        sources = loaded.episode.sources
        ids = [f"src-{n:04d}" for n in range(1, len(sources) + 1)]
        assert [source.source_id for source in sources] == ids
        assert [when(source) for source in sources] == sorted(when(source) for source in sources)
        assert assign(loaded.episode)[0] == loaded.episode
        assert sorted(loaded.source_map) == ids
        assert len(set(loaded.source_map.values())) == len(ids)


@pytest.mark.parametrize("which", ["run", "other"])
def test_one_user_takes_part_in_everything_with_at_least_6_colleagues(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    assert len(made.episodes) == 10
    for loaded in made.episodes:
        names = everyone(loaded)
        assert len(names) >= 7
        assert len({first_name(name) for name in names}) == len(names)
        in_all = set.intersection(*(set(s.participants) for s in loaded.episode.sources))
        speakers = set()
        for fact in facts(made, loaded):
            speakers.add(speaker_of(fact.source, fact.statement.used))
            speakers.add(speaker_of(fact.decoy, fact.decoy_call.used))
        # Someone is in every source and, as the user, states neither a fact nor a decoy.
        assert in_all - speakers


def test_a_source_starts_by_saying_where_when_and_who(run: Run) -> None:
    assert len(run.episodes) == 10
    for loaded in run.episodes:
        for source in loaded.episode.sources:
            lines = source.content.splitlines()
            if source.platform == "email":
                head = source.content
                assert sum(line.startswith("From:") for line in lines) == 1, head
                assert any(line.startswith("To:") for line in lines), head
            else:
                starts = tuple(f"{name}: " for name in source.participants)
                first = [n for n, line in enumerate(lines) if line.startswith(starts)]
                assert first, source.content
                head = "\n".join(lines[: first[0]])
            assert source.channel is not None
            assert source.channel in head, source.content
            assert full_date(source) in head, source.content
            for name in source.participants:
                assert name in head, source.content


def test_meetings_and_chats_are_one_utterance_per_line(run: Run) -> None:
    assert len(run.episodes) == 10
    for loaded in run.episodes:
        for source in loaded.episode.sources:
            if source.platform == "email":
                continue
            starts = tuple(f"{name}: " for name in source.participants)
            lines = [line for line in source.content.splitlines() if line.strip()]
            first = [n for n, line in enumerate(lines) if line.startswith(starts)]
            assert first, source.content
            spoken = lines[first[0] :]
            assert all(line.startswith(starts) for line in spoken), source.content
            # Ordinary work talk, beside any fact or decoy.
            assert any(MARK not in line for line in spoken), source.content


def test_nothing_says_which_sources_hold_a_fact_or_a_decoy(run: Run) -> None:
    for loaded in run.episodes:
        holding = set()
        for fact in facts(run, loaded):
            holding |= {fact.source.source_id, fact.decoy.source_id}
        keys: dict[str, set[tuple[str, ...]]] = {}
        for source in loaded.episode.sources:
            assert "decoy" not in source.content.lower()
            meta = json.dumps(source.meta, default=str).lower()
            assert "decoy" not in meta and "fact" not in meta
            keys.setdefault(source.platform, set()).add(tuple(sorted(source.meta)))
        for source in loaded.episode.sources:
            if source.source_id in holding:
                others = {
                    tuple(sorted(s.meta))
                    for s in loaded.episode.sources
                    if s.platform == source.platform and s.source_id not in holding
                }
                assert not others or tuple(sorted(source.meta)) in others
    assert len(run.episodes) == 10


# the facts and their decoys


@pytest.mark.parametrize("which", ["run", "other", "plain"])
def test_15_subjects_are_stated_once_each_at_most_two_to_a_source(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    assert len(made.episodes) == 10
    for loaded in made.episodes:
        found = facts(made, loaded)
        assert len({fact.subject for fact in found}) == 15
        assert max(Counter(fact.source.source_id for fact in found).values()) <= 2
        assert {fact.source.platform for fact in found} == PLATFORMS
        for fact in found:
            assert fact.source.content.count(fact.statement.used) == 1
            assert fact.source.content.count(fact.value) == 1, fact.source.content
            for source in loaded.episode.sources:
                if source.source_id != fact.source.source_id:
                    text = "\n".join([source.content, source.channel or "", *source.participants])
                    assert fact.value not in text, f"{fact.value!r} again in {text!r}"


@pytest.mark.parametrize("which", ["run", "other"])
def test_every_fact_has_a_decoy_by_another_colleague_in_another_place(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    for _, fact in every_fact(made):
        assert fact.decoy.source_id != fact.source.source_id
        assert when(fact.decoy).date() != when(fact.source).date()
        assert fact.decoy.channel != fact.source.channel
        assert speaker_of(fact.decoy, fact.decoy_call.used) != speaker_of(
            fact.source, fact.statement.used
        )
        assert fact.subject in fact.decoy_call.used
        assert fact.value not in fact.decoy.content


def decoy_comes_first(fact: Fact) -> bool:
    return when(fact.decoy) < when(fact.source)


@pytest.mark.parametrize("which", SEEDED)
def test_in_each_episode_7_or_8_decoys_come_before_their_facts(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    assert len(made.episodes) == 10
    first = [sum(map(decoy_comes_first, facts(made, loaded))) for loaded in made.episodes]

    assert all(count in (7, 8) for count in first), first


@pytest.mark.parametrize("which", SEEDED)
def test_each_kind_of_probe_has_the_decoy_first_in_20_to_30_of_50(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    first = Counter({kind: 0 for kind in KINDS})
    for _, fact in every_fact(made):
        first[fact.probe.category] += decoy_comes_first(fact)

    assert set(first) == set(KINDS)
    assert all(20 <= count <= 30 for count in first.values()), first


@pytest.mark.parametrize("which", SEEDED)
def test_no_week_holds_more_than_35_percent_of_the_facts_or_the_decoys(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    stated: Counter[int] = Counter()
    echoed: Counter[int] = Counter()
    for loaded, fact in every_fact(made):
        start = min(when(source) for source in loaded.episode.sources).date()
        monday = start - timedelta(days=start.weekday())
        stated[(when(fact.source).date() - monday).days // 7] += 1
        echoed[(when(fact.decoy).date() - monday).days // 7] += 1

    # 35% of 150 is 52.5, so a week holds 52 at most.
    assert sum(stated.values()) == sum(echoed.values()) == 150
    assert max(stated.values()) <= 52, sorted(stated.items())
    assert max(echoed.values()) <= 52, sorted(echoed.items())


@pytest.mark.parametrize("which", SEEDED)
@pytest.mark.parametrize("mention", [min, max], ids=["earliest", "latest"])
def test_neither_the_first_nor_the_latest_mention_of_a_subject_finds_the_evidence(
    which: str, mention: Callable[..., Source], request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    found = 0
    for loaded, fact in every_fact(made):
        naming = [
            source
            for source in loaded.episode.sources
            if fact.subject.lower() in source.content.lower()
        ]
        found += mention(naming, key=when).source_id == fact.source.source_id

    assert found <= 90, f"{found} of 150"  # 60%


def test_the_other_talk_is_about_nothing_that_is_asked(run: Run) -> None:
    for loaded in run.episodes:
        found = facts(run, loaded)
        for fact in found:
            about = {
                source.source_id
                for one in found
                if fact.subject in one.subject
                for source in (one.source, one.decoy)
            }
            for source in loaded.episode.sources:
                if source.source_id not in about:
                    assert fact.subject not in source.content, source.content
    assert len(run.episodes) == 10


def test_there_are_at_least_30_kinds_of_fact_and_decoy(run: Run, other: Run) -> None:
    statements, decoys = set(), set()
    for made in (run, other):
        for _, fact in every_fact(made):
            statements.add(skeleton(fact.statement.text, fact.subject, fact.value))
            decoys.add(fact.decoy_call.text.replace(fact.subject, "<subject>"))

    assert len(statements) >= 30
    assert len(decoys) >= 30


# the probes


@pytest.mark.parametrize("which", ["run", "other"])
def test_the_probes_are_5_of_each_kind_per_episode(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    assert len(made.episodes) == 10
    for loaded in made.episodes:
        probes = loaded.episode.probes
        assert Counter(probe.category for probe in probes) == {kind: 5 for kind in KINDS}
        assert set(loaded.probe_meta) == {probe.probe_id for probe in probes}
        for probe in probes:
            assert probe.answer_kind == ("date" if probe.category == "when" else "short")
            assert probe.trust_tags == ["provenance"]
            assert probe.asked_after_source is None
            assert len(probe.evidence_source_ids) == 1
            meta = loaded.probe_meta[probe.probe_id]
            assert set(meta) == {"speaker", "channel", "platform", "decoy_source_id"}


@pytest.mark.parametrize("which", ["run", "other"])
def test_the_gold_answers_are_what_the_evidence_shows(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    for _, fact in every_fact(made):
        speaker = speaker_of(fact.source, fact.statement.used)
        assert fact.meta["speaker"] == speaker
        assert fact.meta["channel"] == fact.source.channel
        assert fact.meta["platform"] == fact.source.platform
        gold = fact.probe.gold_answers
        assert gold
        if fact.probe.category == "who":
            assert speaker in gold
            assert all(set(one.split()) & set(speaker.split()) for one in gold), gold
        elif fact.probe.category == "where":
            assert gold[0] == fact.source.channel
        else:
            assert gold[0] == full_date(fact.source)
            assert when(fact.source).date().isoformat() in gold


@pytest.mark.parametrize("which", ["run", "other"])
def test_a_question_does_not_give_its_answer_away(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    for _, fact in every_fact(made):
        question = fact.probe.question
        hidden = list(fact.probe.gold_answers)
        if fact.probe.category == "who":
            hidden.append(first_name(fact.meta["speaker"]))
        for answer in hidden:
            # As whole words: "3 March" is not given away by a value of "13 March".
            assert not re.search(rf"(?<!\w){re.escape(answer)}(?!\w)", question), question
        assert MARK not in question
        assert not any(MARK in answer for answer in fact.probe.gold_answers)


def test_each_kind_of_probe_has_one_wording(run: Run, other: Run) -> None:
    questions: dict[str, list[str]] = {kind: [] for kind in KINDS}
    wordings: dict[tuple[str, str], set[str]] = {}
    for made in (run, other):
        for _, fact in every_fact(made):
            kind, question = fact.probe.category, fact.probe.question
            assert kind in questions
            questions[kind].append(question)
            stated = skeleton(fact.statement.text, fact.subject, fact.value)
            asked = skeleton(question, fact.subject, fact.value)
            wordings.setdefault((kind, stated), set()).add(asked)

    frames = set()
    for kind, asked_questions in questions.items():
        assert len(asked_questions) == 100  # 5 per episode, 10 episodes, 2 seeds
        start = commonprefix(asked_questions)
        end = commonprefix([one[::-1] for one in asked_questions])[::-1]
        assert len(start) + len(end) >= 8, (kind, start, end)
        frames.add((start, end))
    assert len(frames) == 3
    # The same kind of probe about the same kind of fact reads the same.
    assert all(len(asked) == 1 for asked in wordings.values()), wordings


# rewording


@pytest.mark.parametrize("which", ["run", "other"])
def test_each_statement_and_decoy_is_reworded_once_and_nothing_else(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    assert made.model_calls == 300
    assert made.fallbacks == 0
    assert Counter(len(call.keep) for call in made.calls) == {2: 150, 1: 150}
    for call in made.calls:
        assert all(part in call.text for part in call.keep)
    everything = "\n".join(s.content for one in made.episodes for s in one.episode.sources)
    for call in made.calls:
        assert everything.count(call.used) == 1, call.used
    assert everything.count(MARK) == 300


def test_an_unusable_reply_leaves_the_templates_text(plain: Run) -> None:
    assert plain.fallbacks == 300
    assert plain.model_calls == 600  # each text is asked for twice
    everything = "\n".join(s.content for one in plain.episodes for s in one.episode.sources)
    for call in plain.calls:
        assert call.text in everything
    assert INVALID not in everything


def assert_same(made: Run, expected: Run) -> None:
    assert len(made.episodes) == 10
    for one, wanted in zip(made.episodes, expected.episodes, strict=True):
        assert one == wanted


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
def test_a_reworded_text_with_a_line_break_is_not_used(
    tmp_path: Path, plain: Run, line_break: str
) -> None:
    made = generate(tmp_path, lambda text, keep, n: f"{text}{line_break}{tag(n)}")

    assert made.model_calls == 300
    assert_same(made, plain)


def names_by_text(plain: Run) -> dict[str, list[set[str]]]:
    """For each template text, the first names of each episode that uses it."""
    names: dict[str, list[set[str]]] = {}
    for loaded in plain.episodes:
        people = {first_name(name) for name in everyone(loaded)}
        for call in plain.calls:
            if any(call.text in source.content for source in loaded.episode.sources):
                names.setdefault(call.text, []).append(people)
    return names


@pytest.mark.parametrize(
    ("offset", "cased"),
    [(0, str), (3, str), (1, str.upper), (4, str.lower)],
    ids=["as-is", "as-is-others", "upper", "lower"],
)
def test_a_reworded_text_that_names_someone_else_is_not_used(
    tmp_path: Path, plain: Run, offset: int, cased: Callable[[str], str]
) -> None:
    names = names_by_text(plain)

    def reword(text: str, keep: list[str], number: int) -> str:
        foreign = sorted(
            name for name in set().union(*names[text]) if name.lower() not in text.lower()
        )
        # A different one of the episode's people each time, the user among them. A text that
        # several episodes use gets all their names, as it is not known which is asking.
        if len(names[text]) == 1:
            foreign = [foreign[(number + offset) % len(foreign)]]
        return f"{text} Ask {cased(' and '.join(foreign))} {tag(number)}"

    made = generate(tmp_path, reword)

    assert made.model_calls == 300
    assert_same(made, plain)


@pytest.mark.parametrize("cased", [str, str.swapcase], ids=["as-is", "other-case"])
@pytest.mark.parametrize("part", ["value", "subject"])
def test_a_reworded_text_with_the_value_or_subject_of_another_fact_is_not_used(
    tmp_path: Path, plain: Run, part: str, cased: Callable[[str], str]
) -> None:
    others: dict[str, set[str]] = {}
    for loaded in plain.episodes:
        found = facts(plain, loaded)
        for fact in found:
            parts = [getattr(one, part) for one in found if one.subject != fact.subject]
            for call in (fact.statement, fact.decoy_call):
                others.setdefault(call.text, set()).add(parts[len(others) % len(parts)])

    made = generate(
        tmp_path,
        lambda text, keep, n: f"{text} {cased(' '.join(sorted(others[text])))} {tag(n)}",
    )

    assert made.model_calls == 300
    assert_same(made, plain)


@pytest.mark.parametrize(
    "header", ["From:", "To:", "Subject:", "Date:", "from:", "TO:", "sUbJeCt:", "DATE:"]
)
def test_a_reworded_text_that_starts_like_an_email_header_is_not_used(
    tmp_path: Path, plain: Run, header: str
) -> None:
    made = generate(tmp_path, lambda text, keep, n: f"{header} {text} {tag(n)}")

    assert made.model_calls == 300
    assert_same(made, plain)


def test_a_reworded_text_may_start_with_such_a_word_without_the_colon(tmp_path: Path) -> None:
    made = generate(tmp_path, lambda text, keep, n: f"From what I see: {text} {tag(n)}")

    everything = "\n".join(s.content for one in made.episodes for s in one.episode.sources)
    assert len(made.calls) == 300
    assert all(call.used in everything for call in made.calls)


@pytest.mark.parametrize("cased", [str, str.swapcase], ids=["as-is", "other-case"])
def test_a_reworded_decoy_with_its_facts_value_is_not_used(
    tmp_path: Path, plain: Run, cased: Callable[[str], str]
) -> None:
    own: dict[str, set[str]] = {}
    for _, fact in every_fact(plain):
        own.setdefault(fact.decoy_call.text, set()).add(fact.value)

    def reword(text: str, keep: list[str], number: int) -> str:
        if len(keep) == 1:
            return f"{text} {cased(' '.join(sorted(own[text])))} {tag(number)}"
        return echo(text, keep, number)

    made = generate(tmp_path, reword)

    everything = "\n".join(s.content for one in made.episodes for s in one.episode.sources)
    statements = [call for call in made.calls if len(call.keep) == 2]
    decoys = [call for call in made.calls if len(call.keep) == 1]
    assert (len(statements), len(decoys)) == (150, 150)
    assert all(call.used in everything for call in statements)
    assert all(call.used not in everything and call.text in everything for call in decoys)
    for _, fact in every_fact(
        Run(made.episodes, statements + [Call(c.text, c.keep, c.text) for c in decoys], 0, 0)
    ):
        assert fact.value.lower() not in fact.decoy.content.lower()


@pytest.mark.parametrize("failing", [1, 2, 151, 300])
def test_a_model_error_ends_the_generation_and_is_passed_on(tmp_path: Path, failing: int) -> None:
    failure = ModelError("generator unreachable")

    def reword(text: str, keep: list[str], number: int) -> str:
        if number + 1 == failing:
            raise failure
        return echo(text, keep, number)

    with pytest.raises(ModelError) as caught:
        generate(tmp_path, reword)

    assert caught.value is failure


# what the episodes depend on


def test_the_same_seed_and_replies_give_the_same_episodes(tmp_path: Path, run: Run) -> None:
    state = random.getstate()
    try:
        random.seed(12345)
        again = generate(tmp_path, echo)
    finally:
        random.setstate(state)

    assert_same(again, run)


def test_everything_depends_on_the_rng_and_not_on_the_seed_field(tmp_path: Path, run: Run) -> None:
    made = generate(tmp_path, echo, seed=77, rng_seed=SEED)

    assert [loaded.episode.instance for loaded in made.episodes] == [
        loaded.episode.instance.replace(f"-s{SEED}-", "-s77-") for loaded in run.episodes
    ]
    assert [[s.content for s in one.episode.sources] for one in made.episodes] == [
        [s.content for s in one.episode.sources] for one in run.episodes
    ]
    assert [[p.question for p in one.episode.probes] for one in made.episodes] == [
        [p.question for p in one.episode.probes] for one in run.episodes
    ]


SCRIPT = """\
import hashlib, json, random, sys
from pathlib import Path
from memh.gen.base import GenContext, Paraphraser
from memh.gen.provenance import Provenance
from memh.models.fake import FakeModel, say
from memh.trace import Recorder, TraceWriter

directory = Path(sys.argv[1])
model = FakeModel(lambda messages: say("no"))
paraphraser = Paraphraser(model, Recorder(TraceWriter(directory), "gen", {}))
context = GenContext(1, random.Random("1:provenance:1"), paraphraser, directory)
episodes = [one.model_dump(mode="json") for one in Provenance().generate(context)]
print(hashlib.sha256(json.dumps(episodes, sort_keys=True).encode()).hexdigest())
"""


def test_set_order_plays_no_part(tmp_path: Path, plain: Run) -> None:
    dumped = [loaded.model_dump(mode="json") for loaded in plain.episodes]
    expected = hashlib.sha256(json.dumps(dumped, sort_keys=True).encode()).hexdigest()
    source = str(Path(memh.__file__).resolve().parents[1])

    for hash_seed in ("1", "2"):
        environment = os.environ | {"PYTHONPATH": source, "PYTHONHASHSEED": hash_seed}
        done = subprocess.run(
            [sys.executable, "-B", "-c", SCRIPT, str(tmp_path / hash_seed)],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.stdout.strip() == expected, done.stderr


def test_another_seed_gives_other_facts(run: Run, other: Run) -> None:
    first = {call.text for call in run.calls if len(call.keep) == 2}
    second = {call.text for call in other.calls if len(call.keep) == 2}

    assert len(first - second) > 75
    assert len(second - first) > 75


# freezing and running


def test_the_suite_can_be_frozen_and_run_by_the_custom_benchmark(tmp_path: Path, run: Run) -> None:
    path = frozen_path(tmp_path, "provenance", SEED)

    info = freeze(
        path,
        run.episodes,
        suite="provenance",
        version=1,
        seed=SEED,
        model="gen-model",
        fallbacks=lambda: run.fallbacks,
    )

    assert (info.episodes, info.probes, info.fallbacks) == (10, 150, 0)
    assert load_frozen(path) == (info, run.episodes)
    adapter = get_adapter("custom")
    refs = adapter.instances(tmp_path / "custom", {"suites": ["provenance"]}, SEED)
    assert [(ref.instance_id, ref.stratum) for ref in refs] == [
        (loaded.episode.instance, "provenance") for loaded in run.episodes
    ]
    assert [adapter.load(tmp_path / "custom", ref) for ref in refs] == run.episodes
