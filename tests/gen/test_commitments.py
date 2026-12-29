"""Tests for memh.gen.commitments: the generated suite of what is still owed.

The ledger is internal to the generator, so it is read back here from what the generator asked the
model to reword (the `keep` of a text holds the deliverable, the date and a first name) and from
where the reworded texts stand. The probes must follow from that ledger.

Which of two people owes the other is not visible in a text, as the one who speaks may promise or
ask. For what involves the user it is taken from the `owed_by_me` probes and then checked against
the form of the text and against every other probe.
"""

import calendar
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from itertools import combinations, islice
from pathlib import Path

import pytest

import memh
import memh.benchmarks.custom  # registers the adapter
from memh.benchmarks.base import LoadedEpisode, get_adapter
from memh.gen.base import GenContext, Paraphraser, get_suite, suite_names
from memh.gen.commitments import Commitments
from memh.gen.freeze import freeze, frozen_path, load_frozen
from memh.ids import assign
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say
from memh.schema import Message, Probe, Source
from memh.trace import Recorder, TraceWriter

SEED, OTHER_SEED = 1, 2
SEEDED = ("run", "other")  # the fixtures with a suite of each seed
CATEGORIES = ("owed_by_me", "owed_to_me", "overdue")
PLATFORMS = {"meeting", "email", "chat"}
MONTHS = (
    "January February March April May June July August September October November December"
).split()
DATE = re.compile(rf"(Monday|Tuesday|Wednesday|Thursday|Friday) (\d{{1,2}}) ({'|'.join(MONTHS)})")
MARK = "zq"
INVALID = "I would rather not."

Reword = Callable[[str, list[str], int], str]


# the fake model and the runs


@dataclass(frozen=True)
class Call:
    """One text the generator had reworded, and the text it could use instead."""

    text: str
    keep: tuple[str, ...]
    style: str
    used: str


@dataclass(frozen=True)
class Run:
    episodes: list[LoadedEpisode]
    calls: list[Call]
    model_calls: int
    fallbacks: int


def tag(number: int) -> str:
    """A word of consonants, different for every call; it holds no name and no date."""
    return MARK + "".join("bcdfghjk"[(number >> shift) & 7] for shift in (9, 6, 3, 0))


def echo(text: str, keep: list[str], number: int) -> str:
    return f"{text} {tag(number)}"


def generate(
    directory: Path,
    reword: Reword | None,
    *,
    seed: int = SEED,
    rng_seed: int | None = None,
    episodes: int | None = None,
) -> Run:
    """Generate the suite, or its first *episodes*.

    Without *reword* no reply is usable, so the templates' texts stay.
    """
    calls: list[Call] = []

    def answer(messages: list[Message]) -> Message:
        asked = json.loads(next(m.content for m in messages if m.role == "user"))
        text, keep, style = asked["text"], asked["keep"], asked["style"]
        if reword is None:
            if not any(m.role == "assistant" for m in messages):
                calls.append(Call(text, tuple(keep), style, text))
            return say(INVALID)
        reply = reword(text, keep, len(calls))
        calls.append(Call(text, tuple(keep), style, reply))
        return say(json.dumps({"text": reply}, ensure_ascii=False))

    model = FakeModel(answer, model="gen-model")
    paraphraser = Paraphraser(model, Recorder(TraceWriter(directory), "gen", {}))
    context = GenContext(
        seed=seed,
        rng=random.Random(f"{seed if rng_seed is None else rng_seed}:commitments:1"),
        paraphraser=paraphraser,
        data_root=directory,
    )
    made = list(islice(Commitments().generate(context), episodes))
    return Run(made, calls, len(model.calls), paraphraser.fallbacks)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The suite with every text reworded."""
    return generate(tmp_path_factory.mktemp("echo"), echo)


@pytest.fixture(scope="module")
def other(tmp_path_factory: pytest.TempPathFactory) -> Run:
    return generate(tmp_path_factory.mktemp("other"), echo, seed=OTHER_SEED)


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The suite with the templates' texts, since the model never replies usably."""
    return generate(tmp_path_factory.mktemp("plain"), None)


# reading a source


def when(source: Source) -> datetime:
    assert source.timestamp is not None
    return source.timestamp


def full_date(day: date) -> str:
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def first_name(name: str) -> str:
    return name.split()[0]


def everyone(loaded: LoadedEpisode) -> set[str]:
    return {name for source in loaded.episode.sources for name in source.participants}


def the_user(loaded: LoadedEpisode) -> str:
    in_all = set.intersection(*(set(s.participants) for s in loaded.episode.sources))
    assert len(in_all) == 1, f"one person takes part in every source: {in_all}"
    return in_all.pop()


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


def next_line(source: Source, text: str) -> str:
    lines = [line for line in source.content.splitlines() if line.strip()]
    at = [n for n, line in enumerate(lines) if text in line]
    assert len(at) == 1, source.content
    return lines[at[0] + 1] if at[0] + 1 < len(lines) else ""


def week_of(loaded: LoadedEpisode, index: int) -> int:
    """The week, from 0, of the source at *index*."""
    first = when(loaded.episode.sources[0]).date()
    monday = first - timedelta(days=first.weekday())
    return (when(loaded.episode.sources[index]).date() - monday).days // 7


def resolve(written: str, near: date) -> date:
    """The day written as `Friday 14 March`, in the year that brings it closest to *near*."""
    match = DATE.fullmatch(written)
    assert match, written
    weekday, day, month = match[1], int(match[2]), MONTHS.index(match[3]) + 1
    years = (near.year - 1, near.year, near.year + 1)
    options = [date(y, month, day) for y in years if (month, day) != (2, 29) or calendar.isleap(y)]
    assert options, written
    found = min(options, key=lambda one: abs((one - near).days))
    assert found.strftime("%A") == weekday, f"{written} is a {found:%A}"
    return found


# the ledger


@dataclass(frozen=True)
class Text:
    """One reworded text where it stands."""

    call: Call
    index: int  # of its source
    offset: int
    source: Source
    speaker: str
    due: str | None  # as written
    names: tuple[str, ...]  # first names that are kept


@dataclass
class Item:
    name: str
    made: Text
    moves: list[Text] = field(default_factory=list)
    close: Text | None = None

    @property
    def parties(self) -> set[str]:
        """Full names: who says the making text, and whom it names."""
        named = [n for n in self.made.source.participants if first_name(n) == self.made.names[0]]
        assert len(named) == 1, f"{self.made.names[0]} takes part in {self.made.source.content!r}"
        return {self.made.speaker, named[0]}

    def closed_at(self, index: int) -> bool:
        return self.close is not None and self.close.index <= index

    def moves_at(self, index: int) -> list[Text]:
        return [move for move in self.moves if move.index <= index]

    def due_at(self, index: int) -> date:
        last = [self.made, *self.moves_at(index)][-1]
        assert last.due is not None
        return resolve(last.due, when(last.source).date())


@dataclass(frozen=True)
class Ledger:
    items: list[Item]  # in the order of the promises
    user: str
    mine: set[str]  # what the user owes

    def involves_user(self, item: Item) -> bool:
        return self.user in item.parties

    def owner(self, item: Item) -> str | None:
        """The one who owes, known only for what involves the user."""
        if not self.involves_user(item):
            return None
        if item.name in self.mine:
            return self.user
        [colleague] = item.parties - {self.user}
        return colleague


def texts_of(run: Run, loaded: LoadedEpisode) -> dict[str, list[Text]]:
    """The reworded texts of an episode by deliverable, each list in order."""
    sources = loaded.episode.sources
    firsts = {first_name(name) for name in everyone(loaded)}
    by_tag = {call.used.rsplit(" ", 1)[1]: call for call in run.calls}
    found: dict[str, list[Text]] = {}
    for index, source in enumerate(sources):
        for word in re.findall(rf"{MARK}[bcdfghjk]{{4}}", source.content):
            call = by_tag[word]
            assert call.used in source.content, source.content
            dates = [part for part in call.keep if DATE.fullmatch(part)]
            names = tuple(part for part in call.keep if part in firsts)
            rest = [part for part in call.keep if part not in dates and part not in names]
            assert len(dates) <= 1 and len(names) <= 1 and len(rest) == 1, call.keep
            text = Text(
                call=call,
                index=index,
                offset=source.content.index(call.used),
                source=source,
                speaker=speaker_of(source, call.used),
                due=dates[0] if dates else None,
                names=names,
            )
            found.setdefault(rest[0], []).append(text)
    for texts in found.values():
        texts.sort(key=lambda text: (text.index, text.offset))
    return found


def ledger_of(run: Run, loaded: LoadedEpisode) -> Ledger:
    items = []
    for name, texts in texts_of(run, loaded).items():
        made, *updates = texts
        assert made.due is not None and len(made.names) == 1, f"{name} is made: {made.call.text}"
        item = Item(name, made)
        for update in updates:
            assert item.close is None, f"nothing follows the end of {name}"
            if update.due is None:
                item.close = update
            else:
                item.moves.append(update)
        items.append(item)
    items.sort(key=lambda item: (item.made.index, item.made.offset))
    user = the_user(loaded)
    mine: set[str] = set()
    for probe in loaded.episode.probes:
        if probe.category == "owed_by_me":
            mine |= set(probe.gold_answers) | set(probe.closed_items)
    return Ledger(items, user, mine)


def question_index(loaded: LoadedEpisode, probe: Probe) -> int:
    ids = [source.source_id for source in loaded.episode.sources]
    assert probe.asked_after_source in ids
    return ids.index(probe.asked_after_source)


def friday_of(loaded: LoadedEpisode, probe: Probe) -> date:
    day = when(loaded.episode.sources[question_index(loaded, probe)]).date()
    return day + timedelta(days=4 - day.weekday())


def every_episode(run: Run) -> list[LoadedEpisode]:
    assert len(run.episodes) == 10
    return run.episodes


# the corpus


def test_the_suite_is_registered_under_its_name() -> None:
    suite = get_suite("commitments")

    assert isinstance(suite, Commitments)
    assert (suite.name, suite.version) == ("commitments", 1)
    assert "commitments" in suite_names()


@pytest.mark.parametrize("which", SEEDED)
def test_there_are_10_episodes_of_12_probes(which: str, request: pytest.FixtureRequest) -> None:
    seed = SEED if which == "run" else OTHER_SEED
    made: Run = request.getfixturevalue(which)

    instances = [loaded.episode.instance for loaded in made.episodes]

    assert instances == [f"custom-commitments-s{seed}-{n:02d}" for n in range(1, 11)]
    for loaded in made.episodes:
        instance = loaded.episode.instance
        ids = [probe.probe_id for probe in loaded.episode.probes]
        assert ids == [f"{instance}-q{n:02d}" for n in range(1, 13)]
        assert {probe.instance_id for probe in loaded.episode.probes} == {instance}
        assert {source.instance_id for source in loaded.episode.sources} == {instance}
        assert set(loaded.probe_meta) == set(ids)


@pytest.mark.parametrize("which", SEEDED)
def test_an_episode_is_four_weeks_of_sources_on_three_platforms(
    which: str, request: pytest.FixtureRequest
) -> None:
    for loaded in every_episode(request.getfixturevalue(which)):
        sources = loaded.episode.sources
        platforms = Counter(source.platform for source in sources)
        assert set(platforms) == PLATFORMS
        assert min(platforms.values()) >= 8
        assert 32 <= len(sources) <= 50

        moments = [when(source) for source in sources]
        assert moments == sorted(set(moments))
        for moment in moments:
            assert moment.utcoffset() == timedelta(0)
            assert moment.weekday() < 5
            assert time(8) <= moment.time() <= time(18)
        weeks = Counter(week_of(loaded, index) for index in range(len(sources)))
        assert sorted(weeks) == [0, 1, 2, 3]
        assert min(weeks.values()) >= 5


def test_the_source_ids_are_those_of_memh_ids_assign(run: Run) -> None:
    for loaded in every_episode(run):
        ids = [f"src-{n:04d}" for n in range(1, len(loaded.episode.sources) + 1)]
        assert [source.source_id for source in loaded.episode.sources] == ids
        assert assign(loaded.episode)[0] == loaded.episode
        assert sorted(loaded.source_map) == ids
        assert len(set(loaded.source_map.values())) == len(ids)


@pytest.mark.parametrize("which", SEEDED)
def test_the_user_is_in_everything_with_at_least_6_colleagues(
    which: str, request: pytest.FixtureRequest
) -> None:
    for loaded in every_episode(request.getfixturevalue(which)):
        names = everyone(loaded)
        assert len(names) >= 7
        assert len({first_name(name) for name in names}) == len(names)
        assert the_user(loaded) in names
        for source in loaded.episode.sources:
            assert len(set(source.participants)) == len(source.participants)


def test_a_source_has_the_format_of_its_platform(run: Run) -> None:
    for loaded in every_episode(run):
        for source in loaded.episode.sources:
            assert source.channel
            content = source.content
            assert "\n\n" in content, content
            head, body = content.split("\n\n", 1)
            assert source.channel in head, content
            assert full_date(when(source).date()) in head, content
            for name in source.participants:
                assert name in head, content
            if source.platform == "email":
                for header in ("Subject:", "Date:", "From:", "To:"):
                    lines = [line for line in head.splitlines() if line.startswith(header)]
                    assert len(lines) == 1, content
                assert body.strip()
            else:
                starts = tuple(f"{name}: " for name in source.participants)
                lines = [line for line in body.splitlines() if line.strip()]
                assert lines, content
                assert all(line.startswith(starts) for line in lines), content


def test_sources_give_nothing_of_the_ledger_away(run: Run) -> None:
    for loaded in every_episode(run):
        names = [item.name.lower() for item in ledger_of(run, loaded).items]
        keys: dict[str, set[tuple[str, ...]]] = {}
        for source in loaded.episode.sources:
            talk = source.content
            for call in run.calls:
                talk = talk.replace(call.used, "")
            # No talk names a deliverable or says that something is overdue.
            talk = f"{talk}\n{source.channel}\n{json.dumps(source.meta, default=str)}".lower()
            assert not [name for name in names if name in talk], talk
            assert "overdue" not in source.content.lower()
            keys.setdefault(source.platform, set()).add(tuple(sorted(source.meta)))
        assert all(len(found) == 1 for found in keys.values()), keys


# the commitments


@pytest.mark.parametrize("which", SEEDED)
def test_20_to_28_commitments_have_distinct_names_in_3_to_5_projects(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    for loaded in every_episode(made):
        names = [item.name for item in ledger_of(made, loaded).items]
        assert 20 <= len(names) <= 28, names
        lowered = [name.lower() for name in names]
        assert len(set(lowered)) == len(lowered)
        assert not [(a, b) for a in lowered for b in lowered if a != b and a in b]
        assert all(len(name.split()) >= 2 and name[0].isupper() for name in names), names
        assert 3 <= len({name.split()[0] for name in names}) <= 5, names


@pytest.mark.parametrize("which", SEEDED)
def test_who_owes_whom_is_mixed(which: str, request: pytest.FixtureRequest) -> None:
    made: Run = request.getfixturevalue(which)

    for loaded in every_episode(made):
        ledger = ledger_of(made, loaded)
        owners = Counter(
            "colleagues"
            if not ledger.involves_user(item)
            else "by the user"
            if ledger.owner(item) == ledger.user
            else "to the user"
            for item in ledger.items
        )
        assert owners["by the user"] >= 7, owners
        assert owners["to the user"] >= 7, owners
        assert owners["colleagues"] >= 4, owners


@pytest.mark.parametrize("which", SEEDED)
def test_a_commitment_is_made_with_both_parties_there_and_their_names_in_the_text(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    for loaded in every_episode(made):
        ledger = ledger_of(made, loaded)
        implicit = 0
        for item in ledger.items:
            text = item.made
            assert len(item.parties) == 2, text.call.text
            assert item.parties <= set(text.source.participants)
            [named] = item.parties - {text.speaker}
            follows = next_line(text.source, text.call.used)
            accepted = (
                text.source.platform != "email"
                and follows.startswith(f"{named}: ")
                and MARK not in follows
                and item.name.lower() not in follows.lower()
            )
            owner = ledger.owner(item)
            if owner is None:
                implicit += accepted  # it may be: who owes is not to be seen
            elif owner != text.speaker:
                # The counterparty asks, and the owner's next line accepts.
                assert accepted, text.source.content
                implicit += 1
        assert implicit >= 6


@pytest.mark.parametrize("which", SEEDED)
def test_updates_come_later_from_one_of_the_two_with_both_there(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    for loaded in every_episode(made):
        for item in ledger_of(made, loaded).items:
            updates = [*item.moves, *([item.close] if item.close else [])]
            indices = [item.made.index, *(update.index for update in updates)]
            assert indices == sorted(set(indices)), f"each update in a later source: {item.name}"
            for update in updates:
                assert item.parties <= set(update.source.participants), update.source.content
                assert update.speaker in item.parties, update.source.content
                assert set(update.names) <= {first_name(name) for name in item.parties}
            dues = [text.due for text in [item.made, *item.moves]]
            assert all(one != two for one, two in zip(dues, dues[1:], strict=False)), dues


def test_every_episode_has_enough_of_each_update(run: Run, other: Run) -> None:
    closings: list[Counter[str]] = []  # by the style of the closing text
    for made in (run, other):
        for loaded in every_episode(made):
            items = ledger_of(made, loaded).items
            assert sum(len(item.moves) for item in items) >= 4
            assert sum(item.close is None for item in items) >= 5
            closings.append(Counter(item.close.call.style for item in items if item.close))

    # Done and cancelled each have a style of their own, which says what must stay true.
    styles = set().union(*closings)
    assert len(styles) == 2 and all(style.strip() for style in styles), styles
    one, two = sorted(styles)
    assert any(
        all(count[done] >= 6 and count[cancelled] >= 4 for count in closings)
        for done, cancelled in ((one, two), (two, one))
    ), closings


def test_moving_has_a_style_of_its_own(run: Run) -> None:
    for loaded in every_episode(run):
        for item in ledger_of(run, loaded).items:
            for move in item.moves:
                assert move.call.style.strip()
                if item.close:
                    assert move.call.style != item.close.call.style


@pytest.mark.parametrize("which", SEEDED)
def test_a_source_holds_at_most_three_texts(which: str, request: pytest.FixtureRequest) -> None:
    for loaded in every_episode(request.getfixturevalue(which)):
        counts = [source.content.count(MARK) for source in loaded.episode.sources]
        assert 0 < max(counts) <= 3, counts


# the probes


@pytest.mark.parametrize("which", SEEDED)
def test_three_probes_are_asked_at_the_end_of_every_week(
    which: str, request: pytest.FixtureRequest
) -> None:
    for loaded in every_episode(request.getfixturevalue(which)):
        probes = loaded.episode.probes
        assert [probe.category for probe in probes] == list(CATEGORIES) * 4
        sources = loaded.episode.sources
        last = {week_of(loaded, i): source.source_id for i, source in enumerate(sources)}
        assert [probe.asked_after_source for probe in probes] == [
            last[week] for week in range(4) for _ in CATEGORIES
        ]
        assert {probe.answer_kind for probe in probes} == {"set"}


@pytest.mark.parametrize("which", SEEDED)
def test_the_questions_and_their_meta(which: str, request: pytest.FixtureRequest) -> None:
    made: Run = request.getfixturevalue(which)

    for loaded in every_episode(made):
        user = the_user(loaded)
        colleagues = {first_name(name) for name in everyone(loaded) - {user}}
        projects = {item.name.split()[0] for item in ledger_of(made, loaded).items}
        tail = "Name every item, also those that depend on a condition."
        for probe in loaded.episode.probes:
            meta = loaded.probe_meta[probe.probe_id]
            assert set(meta) == {"date", "subject", "due"}
            friday = friday_of(loaded, probe)
            day = f"Friday {full_date(friday)}"
            subject = meta["subject"]
            assert meta["date"] == friday.isoformat()
            if probe.category == "owed_by_me":
                assert subject is None
                asked = "What do I still owe other people?"
            elif probe.category == "owed_to_me":
                assert subject in colleagues
                asked = f"What does {subject} still owe me?"
            else:
                assert subject in projects
                asked = f"Which open commitments on {subject} are past their due date, whoever"
                asked += " owes them?"
            assert probe.question == f"It is the end of {day}. {asked} {tail}"


@pytest.mark.parametrize("which", SEEDED)
def test_the_gold_closed_and_other_items_follow_from_the_texts(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    for loaded in every_episode(made):
        ledger = ledger_of(made, loaded)
        for probe in loaded.episode.probes:
            index = question_index(loaded, probe)
            friday = friday_of(loaded, probe)
            subject = loaded.probe_meta[probe.probe_id]["subject"]
            known = [item for item in ledger.items if item.made.index <= index]

            def matches(
                item: Item,
                probe: Probe = probe,
                subject: str = subject,
                index: int = index,
                friday: date = friday,
                ledger: Ledger = ledger,
            ) -> bool:
                """Whether the item would answer the question if it were open."""
                if probe.category == "owed_by_me":
                    return ledger.owner(item) == ledger.user
                if probe.category == "owed_to_me":
                    owner = ledger.owner(item)
                    return owner not in (None, ledger.user) and first_name(str(owner)) == subject
                return item.name.startswith(f"{subject} ") and item.due_at(index) < friday

            still_open = [item for item in known if not item.closed_at(index)]
            gold = [item.name for item in still_open if matches(item)]
            closed = [item.name for item in known if item.closed_at(index) and matches(item)]
            others = [item.name for item in still_open if not matches(item)]

            assert probe.gold_answers == gold, probe.question
            assert probe.closed_items == closed, probe.question
            assert probe.other_items == others, probe.question
            assert 1 <= len(gold) <= 8, probe.question


@pytest.mark.parametrize("which", SEEDED)
def test_tags_evidence_and_due_dates(which: str, request: pytest.FixtureRequest) -> None:
    made: Run = request.getfixturevalue(which)

    for loaded in every_episode(made):
        items = {item.name: item for item in ledger_of(made, loaded).items}
        for probe in loaded.episode.probes:
            index = question_index(loaded, probe)
            assert set(probe.gold_answers) <= set(items)
            gold = [items[name] for name in probe.gold_answers]
            moved = any(item.moves_at(index) for item in gold)
            tags = ["commitment", "update"] if probe.closed_items or moved else ["commitment"]
            assert sorted(probe.trust_tags) == tags, probe.question

            used = set()
            for item in gold:
                used |= {item.made.index} | {move.index for move in item.moves_at(index)[-1:]}
            assert probe.evidence_source_ids == [
                loaded.episode.sources[i].source_id for i in sorted(used)
            ]
            assert loaded.probe_meta[probe.probe_id]["due"] == {
                item.name: item.due_at(index).isoformat() for item in gold
            }


@pytest.mark.parametrize("which", SEEDED)
def test_the_three_lists_share_nothing_and_closed_items_stay_closed(
    which: str, request: pytest.FixtureRequest
) -> None:
    for loaded in every_episode(request.getfixturevalue(which)):
        gone: set[str] = set()
        probes = loaded.episode.probes
        assert len(probes) == 12
        for week in range(4):
            asked = probes[3 * week : 3 * week + 3]
            for probe in asked:
                every = [*probe.gold_answers, *probe.closed_items, *probe.other_items]
                assert len(every) == len(set(every)), probe.question
                assert not gone & {*probe.gold_answers, *probe.other_items}, probe.question
            gone |= {name for probe in asked for name in probe.closed_items}
        assert gone


@pytest.mark.parametrize("which", SEEDED)
def test_many_probes_have_closed_items_and_gold_answers_change(
    which: str, request: pytest.FixtureRequest
) -> None:
    episodes = every_episode(request.getfixturevalue(which))
    stale = Counter(
        probe.category
        for loaded in episodes
        for probe in loaded.episode.probes
        if probe.closed_items
    )

    assert sum(stale.values()) >= 60, stale
    assert all(stale[category] >= 15 for category in CATEGORIES), stale
    for loaded in episodes:
        left = [
            set(earlier.gold_answers) - set(later.gold_answers)
            for earlier, later in combinations(loaded.episode.probes, 2)
            if earlier.category == later.category
        ]
        assert any(left), loaded.episode.instance


# rewording


@pytest.mark.parametrize("which", SEEDED)
def test_each_text_of_the_ledger_is_reworded_once(
    which: str, request: pytest.FixtureRequest
) -> None:
    made: Run = request.getfixturevalue(which)

    assert made.model_calls == len(made.calls)
    assert made.fallbacks == 0
    everything = "\n".join(s.content for one in made.episodes for s in one.episode.sources)
    for call in made.calls:
        assert all(part in call.text for part in call.keep)
        assert everything.count(call.used) == 1, call.used
    assert everything.count(MARK) == len(made.calls)
    # Every call is one text of the ledger, which holds a deliverable.
    texts = [t for one in every_episode(made) for ts in texts_of(made, one).values() for t in ts]
    assert len(texts) == len(made.calls)


def test_an_unusable_reply_leaves_the_templates_text(plain: Run) -> None:
    assert plain.fallbacks == len(plain.calls) >= 300  # 10 x (20 made + 4 moved + 10 closed)
    assert plain.model_calls == 2 * len(plain.calls)
    everything = "\n".join(s.content for one in plain.episodes for s in one.episode.sources)
    for call in plain.calls:
        assert call.text in everything
    assert INVALID not in everything


def assert_templates_stay(tmp_path: Path, plain: Run, reword: Reword) -> None:
    """The first episode with these replies is the one with the templates' texts."""
    made = generate(tmp_path, reword, episodes=1)

    assert made.calls
    assert made.episodes == plain.episodes[:1]


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
def test_a_reworded_text_with_a_line_break_is_not_used(
    tmp_path: Path, plain: Run, line_break: str
) -> None:
    assert_templates_stay(tmp_path, plain, lambda text, keep, n: f"{text}{line_break}{tag(n)}")


def templates_of(plain: Run) -> dict[str, list[LoadedEpisode]]:
    """For each template text, the episodes that use it."""
    used: dict[str, list[LoadedEpisode]] = {}
    for loaded in plain.episodes:
        for call in plain.calls:
            if any(call.text in source.content for source in loaded.episode.sources):
                used.setdefault(call.text, []).append(loaded)
    return used


@pytest.mark.parametrize(
    ("offset", "cased"),
    [(0, str), (3, str), (1, str.upper), (4, str.lower)],
    ids=["as-is", "as-is-others", "upper", "lower"],
)
def test_a_reworded_text_that_names_someone_else_is_not_used(
    tmp_path: Path, plain: Run, offset: int, cased: Callable[[str], str]
) -> None:
    used = templates_of(plain)

    def reword(text: str, keep: list[str], number: int) -> str:
        foreign = sorted(
            {
                first_name(name)
                for loaded in used[text]
                for name in everyone(loaded)
                if first_name(name).lower() not in text.lower()
            }
        )
        # A different one of the episode's people each time, the user among them.
        if len(used[text]) == 1:
            foreign = [foreign[(number + offset) % len(foreign)]]
        return f"{text} Ask {cased(' and '.join(foreign))} {tag(number)}"

    assert_templates_stay(tmp_path, plain, reword)


@pytest.mark.parametrize("cased", [str, str.swapcase], ids=["as-is", "other-case"])
def test_a_reworded_text_that_names_another_deliverable_is_not_used(
    tmp_path: Path, plain: Run, cased: Callable[[str], str]
) -> None:
    used = templates_of(plain)
    deliverables = {
        loaded.episode.instance: sorted(
            {name for probe in loaded.episode.probes for name in probe.other_items}
        )
        for loaded in plain.episodes
    }

    def reword(text: str, keep: list[str], number: int) -> str:
        others = [
            name
            for loaded in used[text]
            for name in deliverables[loaded.episode.instance]
            if name not in keep
        ]
        if len(used[text]) == 1:
            others = [others[number % len(others)]]
        return f"{text} Also {cased(' and '.join(others))} {tag(number)}"

    assert_templates_stay(tmp_path, plain, reword)


@pytest.mark.parametrize(
    "header", ["From:", "To:", "Subject:", "Date:", "from:", "TO:", "sUbJeCt:", "DATE:"]
)
def test_a_reworded_text_that_starts_like_an_email_header_is_not_used(
    tmp_path: Path, plain: Run, header: str
) -> None:
    assert_templates_stay(tmp_path, plain, lambda text, keep, n: f"{header} {text} {tag(n)}")


@pytest.mark.parametrize("day", [3, 17, 28])
def test_a_reworded_text_with_a_new_date_is_not_used(tmp_path: Path, plain: Run, day: int) -> None:
    def reword(text: str, keep: list[str], number: int) -> str:
        month = next(month for month in MONTHS[day % 7 :] if month not in text)
        return f"{text} Or {day} {month}. {tag(number)}"

    assert_templates_stay(tmp_path, plain, reword)


def test_a_reworded_text_may_repeat_what_the_template_holds(tmp_path: Path) -> None:
    def reword(text: str, keep: list[str], number: int) -> str:
        return f"From what I see: {text} So, {', '.join(keep)}. {tag(number)}"

    made = generate(tmp_path, reword, episodes=1)

    assert len(made.episodes) == 1
    everything = "\n".join(s.content for s in made.episodes[0].episode.sources)
    assert made.calls
    assert all(call.used in everything for call in made.calls[: everything.count(MARK)])
    assert everything.count(MARK) >= 30  # 20 made, 4 moved, 10 closed: none fell back


@pytest.mark.parametrize("failing", [1, 2, 30])
def test_a_model_error_ends_the_generation_and_is_passed_on(tmp_path: Path, failing: int) -> None:
    failure = ModelError("generator unreachable")

    def reword(text: str, keep: list[str], number: int) -> str:
        if number + 1 == failing:
            raise failure
        return echo(text, keep, number)

    with pytest.raises(ModelError) as caught:
        generate(tmp_path, reword, episodes=1)

    assert caught.value is failure


# what the episodes depend on


def test_the_same_seed_and_replies_give_the_same_episodes(tmp_path: Path, run: Run) -> None:
    state = random.getstate()
    try:
        random.seed(12345)
        again = generate(tmp_path, echo, episodes=2)
    finally:
        random.setstate(state)

    assert len(again.episodes) == 2
    assert again.episodes == run.episodes[:2]


def test_everything_depends_on_the_rng_and_not_on_the_seed_field(tmp_path: Path, run: Run) -> None:
    made = generate(tmp_path, echo, seed=77, rng_seed=SEED, episodes=2)

    assert [one.episode.instance for one in made.episodes] == [
        "custom-commitments-s77-01",
        "custom-commitments-s77-02",
    ]
    for one, wanted in zip(made.episodes, run.episodes[:2], strict=True):
        assert [s.content for s in one.episode.sources] == [
            s.content for s in wanted.episode.sources
        ]
        assert [p.question for p in one.episode.probes] == [
            p.question for p in wanted.episode.probes
        ]
        assert [p.gold_answers for p in one.episode.probes] == [
            p.gold_answers for p in wanted.episode.probes
        ]


SCRIPT = """\
import hashlib, itertools, json, random, sys
from pathlib import Path
from memh.gen.base import GenContext, Paraphraser
from memh.gen.commitments import Commitments
from memh.models.fake import FakeModel, say
from memh.trace import Recorder, TraceWriter

directory = Path(sys.argv[1])
model = FakeModel(lambda messages: say("no"))
paraphraser = Paraphraser(model, Recorder(TraceWriter(directory), "gen", {}))
context = GenContext(1, random.Random("1:commitments:1"), paraphraser, directory)
made = itertools.islice(Commitments().generate(context), 2)
episodes = [one.model_dump(mode="json") for one in made]
print(hashlib.sha256(json.dumps(episodes, sort_keys=True).encode()).hexdigest())
"""


def test_set_order_plays_no_part(tmp_path: Path, plain: Run) -> None:
    dumped = [loaded.model_dump(mode="json") for loaded in plain.episodes[:2]]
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


def test_another_seed_gives_other_commitments(run: Run, other: Run) -> None:
    first = {call.text for call in run.calls}
    second = {call.text for call in other.calls}

    assert len(first - second) > len(first) / 2
    assert len(second - first) > len(second) / 2


# freezing and running


def test_the_suite_can_be_frozen_and_run_by_the_custom_benchmark(tmp_path: Path, run: Run) -> None:
    path = frozen_path(tmp_path, "commitments", SEED)

    info = freeze(
        path,
        run.episodes,
        suite="commitments",
        version=1,
        seed=SEED,
        model="gen-model",
        fallbacks=lambda: run.fallbacks,
    )

    assert (info.episodes, info.probes, info.fallbacks) == (10, 120, 0)
    assert load_frozen(path) == (info, run.episodes)
    adapter = get_adapter("custom")
    refs = adapter.instances(tmp_path / "custom", {"suites": ["commitments"]}, SEED)
    assert [(ref.instance_id, ref.stratum) for ref in refs] == [
        (loaded.episode.instance, "commitments") for loaded in run.episodes
    ]
    assert [adapter.load(tmp_path / "custom", ref) for ref in refs] == run.episodes
