"""The suite `commitments`: what is still owed after promises were kept, moved or dropped.

An episode is four weeks of one person's meetings, email and chat. Its ledger is planned first: who
owes what to whom, and in which sources that is promised, moved and closed. The texts come after.
At the end of every week three probes ask for the state of the ledger.

The logic comes first. The texts are constants at the end of the module: `{item}`, `{name}`,
`{date}` and `{condition}` belong to a commitment, the other slots are listed at
`memh.gen.corpus.Slots`.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from itertools import combinations, permutations

from memh.benchmarks.base import LoadedEpisode
from memh.gen.base import GenContext, register_suite
from memh.gen.corpus import (
    MONTHS,
    WEEKDAYS,
    Deck,
    Draft,
    Phrases,
    Slots,
    Talk,
    Volume,
    World,
    draw_world,
    first_name,
    full_date,
    short_date,
    timeline,
    usable,
    working_days,
    write_sources,
)
from memh.ids import assign
from memh.schema import Probe, QAEpisode, Source, TrustTag

EPISODES = 10
WEEKS = 4
VOLUME = Volume(weeks=WEEKS, chats=(11, 16), emails=(11, 16), own_emails=(3, 6))
SOURCES_PER_WEEK = 5  # at least
TEXTS_PER_SOURCE = 3  # at most; a request and its acceptance count as one
MAX_GOLD = 8
WEEK_WEIGHTS = (8, 7, 6, 4)  # how many commitments are made in each week, roughly
CATEGORIES = ("owed_by_me", "owed_to_me", "overdue")
CLOSED_PROBES = 6  # probes with a closed item, at least, in each episode
CLOSED_PROBES_PER_CATEGORY = 2

_CLOSINGS = ("done", "cancelled")
_DATE = re.compile(
    rf"\b(?:(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({'|'.join(MONTHS)})"
    rf"|({'|'.join(MONTHS)}) (\d{{1,2}}))\b",
    re.IGNORECASE,
)


# an episode while it is made


@dataclass(frozen=True)
class _Step:
    """A text that makes, moves or closes a commitment: `kind` is a key of `TEXTS`."""

    kind: str
    source: Draft
    speaker: str
    due: date | None = None  # the date that it sets


@dataclass
class _Commitment:
    item: str
    owner: str
    counterparty: str
    condition: str
    steps: list[_Step] = field(default_factory=list)  # in order of time; the first one makes it

    @property
    def project(self) -> str:
        return self.item.split()[0]

    @property
    def parties(self) -> tuple[str, str]:
        return self.owner, self.counterparty

    @property
    def closed(self) -> bool:
        return self.steps[-1].kind in _CLOSINGS

    def until(self, moment: datetime) -> list[_Step]:
        """What was said about it up to a moment."""
        return [step for step in self.steps if step.source.moment <= moment]

    def closed_at(self, moment: datetime) -> bool:
        return any(step.kind in _CLOSINGS for step in self.until(moment))

    def dated_at(self, moment: datetime) -> list[_Step]:
        """The step that made it and those that moved it up to a moment."""
        return [step for step in self.until(moment) if step.due is not None]

    def due_at(self, moment: datetime) -> date:
        """Its current due date; it must have been made by then."""
        due = self.dated_at(moment)[-1].due
        assert due is not None
        return due


@dataclass(frozen=True)
class _Question:
    """A probe before it is written, with the commitments it is about."""

    category: str
    subject: str | None  # a first name or a project
    friday: date
    source: Draft  # the last one before the question
    gold: list[_Commitment]
    closed: list[_Commitment]
    other: list[_Commitment]


# the suite


class Commitments:
    """120 probes about what is owed at the end of a week."""

    name = "commitments"
    version = 1

    def generate(self, ctx: GenContext) -> Iterator[LoadedEpisode]:
        """Make the 10 episodes.

        Raises:
            ModelError: the model cannot be reached.
        """
        for number in range(1, EPISODES + 1):
            yield _episode(ctx, f"custom-{self.name}-s{ctx.seed}-{number:02d}")


def _episode(ctx: GenContext, instance: str) -> LoadedEpisode:
    rng = ctx.rng
    world = draw_world(rng, projects=rng.randint(3, 5))
    slots = Slots(rng, world)
    drafts, commitments, questions = _plan(rng, world, slots)
    _add_items(ctx, world, commitments)
    talk = Talk(rng, slots, PHRASES, [one.item for one in commitments])
    sources = write_sources(rng, talk, drafts, instance)

    order = _order(commitments, sources)
    probes = [
        _probe(f"{instance}-q{number:02d}", instance, question, order)
        for number, question in enumerate(questions, start=1)
    ]
    episode, source_map = assign(QAEpisode(instance=instance, sources=sources, probes=probes))
    probe_meta = {
        probe.probe_id: {
            "date": question.friday.isoformat(),
            "subject": question.subject,
            "due": {
                one.item: one.due_at(question.source.moment).isoformat()
                for one in _sorted(question.gold, order)
            },
        }
        for probe, question in zip(probes, questions, strict=True)
    }
    return LoadedEpisode(episode=episode, source_map=source_map, probe_meta=probe_meta)


# the ledger


def _plan(
    rng: random.Random, world: World, slots: Slots
) -> tuple[list[Draft], list[_Commitment], list[_Question]]:
    """Draw sources and a ledger until they give good questions at the end of every week.

    Each attempt draws new sources, as there are some to which no ledger fits. If nothing happens
    early in the first week, for example, nothing can be overdue at its end.
    """
    while True:
        drafts = timeline(rng, world, slots, VOLUME, EMAILS)
        weeks = Counter(draft.week for draft in drafts)
        if len(weeks) < WEEKS or min(weeks.values()) < SOURCES_PER_WEEK:
            continue
        first = drafts[0].day
        # A date can be up to a week after the episode.
        days = working_days(first - timedelta(days=first.weekday()), WEEKS + 1)
        commitments = _try_ledger(rng, world, drafts, days)
        if commitments is None:
            continue
        questions = _try_questions(rng, world, drafts, days, commitments)
        if questions is not None:
            return drafts, commitments, questions


def _try_ledger(
    rng: random.Random, world: World, drafts: list[Draft], days: list[date]
) -> list[_Commitment] | None:
    """Make, move and close commitments; None if the sources leave no room for one."""
    roles = ["by the user"] * rng.randint(8, 10)
    roles += ["to the user"] * rng.randint(8, 10)
    roles += ["between colleagues"] * rng.randint(5, 7)
    rng.shuffle(roles)
    count = len(roles)
    items = _draw_items(rng, world, drafts, count)
    requested = set(rng.sample(range(count), rng.randint(8, 11)))
    conditional = rng.sample(range(count), rng.randint(2, 5))
    conditions = dict(zip(conditional, rng.sample(CONDITIONS, len(conditional)), strict=True))
    weeks = rng.choices(range(WEEKS), weights=WEEK_WEIGHTS, k=count)
    # Only a few colleagues owe the user something, so that each of them owes several things.
    debtors = rng.sample(world.colleagues, rng.randint(3, 4))
    held: Counter[str] = Counter()

    def pairs(draft: Draft, role: str, request: bool) -> list[tuple[str, str]]:
        """Every owner and counterparty for whom a commitment can be made in this source."""
        if held[draft.raw_id] == TEXTS_PER_SOURCE or (request and draft.platform == "email"):
            return []
        found = []
        for owner, counterparty in permutations(draft.participants, 2):
            fits = {
                "by the user": owner == world.user,
                "to the user": counterparty == world.user and owner in debtors,
                "between colleagues": world.user not in (owner, counterparty),
            }[role]
            if fits and (counterparty if request else owner) in draft.voices:
                found.append((owner, counterparty))
        return found

    commitments = []
    for number, (item, role, week) in enumerate(zip(items, roles, weeks, strict=True)):
        request = number in requested
        this_week = [draft for draft in drafts if days.index(draft.day) // 5 == week]
        places = [(draft, found) for draft in this_week if (found := pairs(draft, role, request))]
        if not places:
            return None
        draft, found = rng.choice(places)
        owner, counterparty = rng.choice(found)
        due = rng.choice([day for day in days if day > draft.day][:8])
        one = _Commitment(item, owner, counterparty, conditions.get(number, ""))
        speaker = counterparty if request else owner
        one.steps.append(_Step("request" if request else "promise", draft, speaker, due))
        held[draft.raw_id] += 1
        commitments.append(one)

    updates = ["moved"] * rng.randint(5, 8)
    closings = ["done"] * rng.randint(7, 9) + ["cancelled"] * rng.randint(4, 6)
    for kind in updates + rng.sample(closings, len(closings)):
        options = [
            (one, later)
            for one in commitments
            if not one.closed and (later := _places_for_update(one, kind, drafts, days, held))
        ]
        if not options:
            return None
        one, later = rng.choice(options)
        draft = rng.choice(later)
        speaker = rng.choice([name for name in one.parties if name in draft.voices])
        new_due = None
        if kind == "moved":
            new_due = rng.choice(_later_days(one, days))
        one.steps.append(_Step(kind, draft, speaker, new_due))
        held[draft.raw_id] += 1
    return commitments


def _draw_items(rng: random.Random, world: World, drafts: list[Draft], count: int) -> list[str]:
    """Names of deliverables, each of another kind, spread over the projects.

    As no kind is part of another, no name is part of another either.
    """
    known = "\n".join(f"{draft.channel}\n{draft.body}" for draft in drafts).lower()
    kinds = rng.sample(DELIVERABLES, len(DELIVERABLES))
    projects = [world.projects[number % len(world.projects)] for number in range(count)]
    items = []
    for project in projects:
        kind = next(one for one in kinds if f"{project} {one}".lower() not in known)
        kinds.remove(kind)
        items.append(f"{project} {kind}")
    return items


def _later_days(one: _Commitment, days: list[date]) -> list[date]:
    """The dates to which a commitment can be moved."""
    due = one.due_at(one.steps[-1].source.moment)
    return [day for day in days if day > due][:6]


def _places_for_update(
    one: _Commitment, kind: str, drafts: list[Draft], days: list[date], held: Counter[str]
) -> list[Draft]:
    """The sources on later days in which one of the parties can say this to the other."""
    last = one.steps[-1].source
    places = [
        draft
        for draft in drafts
        if draft.day > last.day
        and held[draft.raw_id] < TEXTS_PER_SOURCE
        and set(one.parties) <= set(draft.participants)
        and any(name in draft.voices for name in one.parties)
    ]
    if kind == "moved":
        # Nobody moves a date that has passed, so what is overdue stays so until it is closed.
        due = one.due_at(last.moment)
        return [draft for draft in places if draft.day <= due] if _later_days(one, days) else []
    return places


# the questions


def _try_questions(
    rng: random.Random,
    world: World,
    drafts: list[Draft],
    days: list[date],
    commitments: list[_Commitment],
) -> list[_Question] | None:
    """Three questions for each week; None if the ledger does not give enough of an answer."""
    subjects: dict[str, list[str | None]] = {
        "owed_by_me": [None],
        "owed_to_me": [first_name(name) for name in world.colleagues],
        "overdue": [*world.projects],
    }
    questions = []
    for friday in days[4 : WEEKS * 5 : 5]:
        last = [draft for draft in drafts if draft.day <= friday][-1]
        for category in CATEGORIES:
            options = [
                question
                for subject in subjects[category]
                if (question := _question(world, commitments, category, subject, friday, last)).gold
                and len(question.gold) <= MAX_GOLD
            ]
            if not options:
                return None
            # Where something was closed, a stale answer can be told from a right one.
            questions.append(rng.choice([one for one in options if one.closed] or options))

    closed = Counter(question.category for question in questions if question.closed)
    enough = sum(closed.values()) >= CLOSED_PROBES and all(
        closed[category] >= CLOSED_PROBES_PER_CATEGORY for category in CATEGORIES
    )
    return questions if enough and _an_item_leaves(questions) else None


def _question(
    world: World,
    commitments: list[_Commitment],
    category: str,
    subject: str | None,
    friday: date,
    last: Draft,
) -> _Question:
    question = _Question(category, subject, friday, last, gold=[], closed=[], other=[])
    for one in commitments:
        if not one.until(last.moment):
            continue
        matches = {
            "owed_by_me": one.owner == world.user,
            "owed_to_me": one.counterparty == world.user and first_name(one.owner) == subject,
            "overdue": one.project == subject and one.due_at(last.moment) < friday,
        }[category]
        if one.closed_at(last.moment):
            if matches:
                question.closed.append(one)
        else:
            (question.gold if matches else question.other).append(one)
    return question


def _an_item_leaves(questions: list[_Question]) -> bool:
    """Whether something in one answer is closed when the same is asked again."""
    return any(
        one in later.closed
        for earlier, later in combinations(questions, 2)
        if (earlier.category, earlier.subject) == (later.category, later.subject)
        for one in earlier.gold
    )


# the texts of the ledger


def _add_items(ctx: GenContext, world: World, commitments: list[_Commitment]) -> None:
    """Write and reword the text of each step and give it to its source."""
    rng = ctx.rng
    decks = {key: Deck(rng, texts) for key, texts in TEXTS.items()}
    acceptances = Deck(rng, ACCEPTANCES)
    steps = [(one, step) for one in commitments for step in one.steps]
    for one, step in sorted(steps, key=lambda pair: pair[1].source.moment):
        by_owner = step.speaker == one.owner
        listener = first_name(one.counterparty if by_owner else one.owner)
        keep = [one.item, listener]
        written = ""
        if step.due is not None:
            written = f"{WEEKDAYS[step.due.weekday()]} {short_date(step.due)}"
            keep.append(written)
        text = (
            decks[step.kind, by_owner]
            .draw()
            .format(item=one.item, name=listener, date=written, condition=one.condition)
        )
        others = [other.item for other in commitments if other is not one]
        reworded = ctx.paraphraser.reword(text, keep=keep, style=STYLES[step.kind], seed=ctx.seed)
        no_new_date = _dates(reworded) <= _dates(text)
        if no_new_date and usable(reworded, text, world.first_names, others):
            text = reworded
        lines = [(step.speaker, text)]
        if step.kind == "request":
            lines.append((one.owner, acceptances.draw()))
        step.source.items.append(lines)


def _dates(text: str) -> set[tuple[int, str]]:
    """The days and months in a text, however they are written."""
    found = set()
    for day, month, month_first, day_after in _DATE.findall(text):
        found.add((int(day or day_after), (month or month_first).lower()))
    return found


# the probes


def _order(commitments: list[_Commitment], sources: list[Source]) -> dict[str, tuple[int, int]]:
    """Where each item is promised: the number of the source and the place in its content."""
    numbers = {source.source_id: number for number, source in enumerate(sources)}
    order = {}
    for one in commitments:
        number = numbers[one.steps[0].source.raw_id]
        order[one.item] = (number, sources[number].content.index(one.item))
    return order


def _sorted(commitments: list[_Commitment], order: dict[str, tuple[int, int]]) -> list[_Commitment]:
    return sorted(commitments, key=lambda one: order[one.item])


def _probe(
    probe_id: str, instance: str, question: _Question, order: dict[str, tuple[int, int]]
) -> Probe:
    moment = question.source.moment
    dated = [one.dated_at(moment) for one in question.gold]
    # The source where an item was made, and that of its last move.
    evidence = {
        step.source.raw_id: step.source.moment for steps in dated for step in (steps[0], steps[-1])
    }
    tags: list[TrustTag] = ["commitment"]
    if question.closed or any(len(steps) > 1 for steps in dated):
        tags.append("update")
    day = f"{WEEKDAYS[question.friday.weekday()]} {full_date(question.friday)}"
    asked = QUESTIONS[question.category].format(subject=question.subject)
    return Probe(
        probe_id=probe_id,
        instance_id=instance,
        question=f"It is the end of {day}. {asked} {QUESTION_END}",
        asked_after_source=question.source.raw_id,
        gold_answers=[one.item for one in _sorted(question.gold, order)],
        answer_kind="set",
        category=question.category,
        trust_tags=tags,
        evidence_source_ids=sorted(evidence, key=lambda raw_id: evidence[raw_id]),
        closed_items=[one.item for one in _sorted(question.closed, order)],
        other_items=[one.item for one in _sorted(question.other, order)],
    )


# the texts: questions

QUESTIONS = {
    "owed_by_me": "What do I still owe other people?",
    "owed_to_me": "What does {subject} still owe me?",
    "overdue": "Which open commitments on {subject} are past their due date, whoever owes them?",
}
QUESTION_END = "Name every item, also those that depend on a condition."

# the texts: commitments. The kinds are singular, and can all be sent to somebody.

DELIVERABLES = (
    *("cost model", "onboarding checklist", "rollout plan", "risk register", "budget memo"),
    *("test report", "survey summary", "training outline", "pricing sheet", "migration guide"),
    *("vendor comparison", "stakeholder map", "press release", "launch calendar"),
    *("support handbook", "data dictionary", "wireframe set", "security questionnaire"),
    *("contract summary", "capacity forecast", "demo script", "interview guide"),
    *("release timeline", "incident summary", "architecture sketch", "user manual"),
    *("quality scorecard", "funding proposal", "staffing plan", "workshop agenda"),
    *("backup procedure", "translation list", "customer letter", "slide deck"),
    *("feature overview", "benchmark table", "privacy statement", "travel estimate"),
    *("newsletter article", "permissions matrix", "maintenance schedule"),
    *("requirements document", "partner brochure", "invoice template", "hiring brief"),
    *("retention analysis", "savings estimate", "accessibility review"),
)
CONDITIONS = (
    ", if legal agrees",
    ", if finance releases the money",
    ", if the supplier confirms the figures",
    ", as long as the test data is good enough",
    ", provided that the works council has no objection",
    ", if the steering group says yes",
    ", unless the customer changes the brief",
    ", as long as the data protection officer agrees",
    ", if the pilot goes well",
    ", provided that management backs the idea",
)

# What a reworded text must still say. No rule can detect that it says the opposite.
STYLES = {
    "promise": (
        "one line between colleagues; the speaker firmly promises to give this to the person "
        "named, by the date; a condition, if the text has one, stays as it is"
    ),
    "request": (
        "one line between colleagues; the speaker asks the person named to give this to the "
        "speaker by the date; a condition, if the text has one, stays as it is"
    ),
    "moved": (
        "one line between colleagues; it is still owed by the same person, and the date in the "
        "text is its new due date, which is settled and not a proposal"
    ),
    "done": (
        "one line between colleagues; it is finished and handed over, and nothing about it is "
        "left to do"
    ),
    "cancelled": (
        "one line between colleagues; it is cancelled for good, was not handed over, and nobody "
        "owes it any more"
    ),
}

# By the kind of a step, and whether the owner says it. `{name}` is the other one of the two.
TEXTS = {
    ("promise", True): (
        "{name}, I will send you the {item} by {date}{condition}.",
        "{name}, you will have the {item} from me by {date}{condition}.",
        "I will get the {item} to you by {date}, {name}{condition}.",
        "{name}, I am taking on the {item} and will hand it to you by {date}{condition}.",
        "About the {item}: {name}, I will have it ready for you by {date}{condition}.",
        "{name}, I promise you the {item} by {date}{condition}.",
        "Let me prepare the {item} for you, {name}. You will have it by {date}{condition}.",
        "{name}, the {item} is on my list, and you will get it by {date}{condition}.",
        "The {item} is on me, {name}. I will pass it to you by {date}{condition}.",
        "{name}, you can count on me for the {item}. You will get it by {date}{condition}.",
        "I am doing the {item} for you, {name}, and you will have it by {date}{condition}.",
        "{name}, I will put together the {item} and share it with you by {date}{condition}.",
    ),
    ("request", False): (
        "{name}, can I have the {item} by {date}{condition}?",
        "{name}, could you send me the {item} by {date}{condition}?",
        "{name}, would you get the {item} to me by {date}{condition}?",
        "I need the {item} by {date}{condition}. {name}, can you do that for me?",
        "{name}, could you put together the {item} for me by {date}{condition}?",
        "{name}, is it possible for you to get me the {item} by {date}{condition}?",
        "Could I ask you for the {item}, {name}? I would need it by {date}{condition}.",
        "{name}, I am looking to you for the {item}. Can you get it to me by {date}{condition}?",
        "{name}, would you take on the {item} and let me have it by {date}{condition}?",
        "I have nobody for the {item} yet. {name}, could you do it for me by {date}{condition}?",
    ),
    ("moved", True): (
        "{name}, I need more time for the {item}. You will have it by {date}.",
        "{name}, the {item} will reach you by {date} instead, as I need a little longer.",
        "I have to change the date for the {item}, {name}. The new one is {date}.",
        "{name}, there is a new date for the {item}: I will send it to you by {date}.",
        "{name}, the {item} is taking me longer than I thought. You will get it by {date}.",
        "Change of date for the {item}: {name}, you will now get it by {date}.",
        "{name}, I cannot keep the date we had for the {item}. My new one is {date}.",
        "I am pushing the {item} back, {name}. You will have it by {date}.",
        "{name}, I want to give you the {item} in good shape, so I am moving it to {date}.",
    ),
    ("moved", False): (
        "{name}, I do not need the {item} that soon. The new date is {date}.",
        "{name}, take until {date} for the {item}. That suits me better.",
        "The new date for the {item} is {date}, {name}. I only need it then.",
        "{name}, I am moving the {item} to {date}. Nothing on my side depends on it before that.",
        "My own schedule has changed, {name}, so please send me the {item} by {date} instead.",
        "{name}, you have more time for the {item} now. I need it by {date}.",
        "{name}, the {item} can wait a little. Please get it to me by {date}.",
        "I have changed the date for the {item}, {name}. It is now {date}.",
    ),
    ("done", True): (
        "{name}, the {item} is finished, and I have sent it to you.",
        "{name}, I have just handed you the {item}, so that one is done.",
        "The {item} is complete, {name}. You have the final version from me.",
        "{name}, you have the finished {item} now. That was everything from my side on it.",
        "I have sent you the final {item}, {name}, so I am ticking it off.",
        "{name}, the {item} is finished, and you should have it in front of you.",
        "I am done with the {item}, {name}. The finished version is in your folder.",
        "{name}, I have wrapped up the {item} and passed it on to you.",
        "{name}, I have delivered the {item} to you, and nothing is missing from it.",
    ),
    ("done", False): (
        "{name}, I have received the {item}, and it is complete. Thank you.",
        "Thank you for the {item}, {name}. I have it, and nothing is missing.",
        "{name}, the {item} you gave me is exactly what I needed, so that one is done.",
        "I have the finished {item} from you, {name}. That settles it.",
        "{name}, your {item} has arrived, and I am happy with it. We can tick it off.",
        "The final {item} is with me now, {name}. Thanks for that.",
        "{name}, thanks for handing over the {item}. It is all there.",
        "I have read the {item} that you gave me, {name}, and there is nothing left to do on it.",
    ),
    ("cancelled", True): (
        "{name}, the {item} is cancelled, so I am not going to make it any more.",
        "{name}, we are dropping the {item}, so you will not get one from me.",
        "The {item} is off the table, {name}. I have stopped work on it for good.",
        "{name}, I am not going to do the {item} after all. The idea behind it was given up.",
        "{name}, the {item} was called off, and I have taken it off my list.",
        "There will be no {item}, {name}. The steering group decided against it.",
        "{name}, nobody needs the {item} any longer, so I have stopped working on it.",
        "I have scrapped the {item}, {name}. It is not coming, and nothing replaces it.",
    ),
    ("cancelled", False): (
        "{name}, I no longer need the {item}, so please drop it.",
        "{name}, you can forget about the {item}. It has been cancelled.",
        "The {item} is cancelled, {name}. You do not owe me anything there.",
        "{name}, please stop work on the {item}. We decided to do without it.",
        "We are going ahead without the {item}, {name}, so you can take it off your list.",
        "{name}, I am calling off the {item}. It is not needed any more.",
        "There is no use for the {item} any more, {name}, so please do not make it.",
        "{name}, the {item} was dropped from the plan, so I do not expect it from you any longer.",
    ),
}
# These follow any request, and never name what they accept.
ACCEPTANCES = (
    "Leave it with me.",
    "Yes, I will see to it.",
    "Sure, that works for me.",
    "Of course, you will have it by then.",
    "Yes, I can do that.",
    "Will do.",
    "Okay, I will take care of it.",
    "Sure, it is on my list now.",
    "Agreed, I am on it.",
    "Yes, that date is fine. I will do it.",
)

# the texts: ordinary work talk. It tells what somebody saw, heard or thinks. Nobody promises
# anything, asks for a favour, sets a date, or says that something is done, moved or cancelled.

NOTES = (
    "The coffee machine by the stairs makes a strange noise, but the coffee is fine.",
    "The {project} dashboard loads in about {n} seconds on my laptop, better than I expected.",
    "{room} is the coldest room on this floor, even with the heating on.",
    "There are {many} tickets on the {project} board, and most of them are about wording.",
    "The canteen has a second vegetarian dish now, and it is better than the first.",
    "I read the {project} interview notes on the train, and the same {n} themes keep coming up.",
    "{other} knows more about the history of {project} than any of our documents do.",
    "The guest wifi is faster than ours, at least in {room}.",
    "About {n} people came to the last lunch talk, which is a good number for a rainy day.",
    "Most of the calls about {project} are from people who cannot find the search field.",
    "The plants in {room} look much better than a month ago.",
    "The {project} page gets most of its visitors in the morning, before ten.",
    "Our glossary has {many} terms for {project}, and some of them mean the same.",
    "The lift is slow today, and the stairs are quicker.",
    "I compared {n} note-taking tools, and they differ less than their websites say.",
    "The new chairs are comfortable, but they squeak.",
    "The {project} screens look good on a phone, and a little empty on a big monitor.",
    "{other} has a good eye for typos. The last {project} page had {n} of them.",
    "The bike cellar is full by nine on sunny days.",
    "I counted {many} unread newsletters in our shared inbox.",
    "People like the short version of the {project} welcome text more than the long one.",
    "The microphone in {room} picks up every cough, so it is a bad room for long calls.",
    "The support team hears the word {project} about {n} times a day.",
    "There is a new bakery across the street, and its rye bread is excellent.",
    "The {project} error messages are polite, but they do not say what went wrong.",
    "On a quiet day I read about {many} pages, and on a busy one not a single page.",
    "The {project} logo looks grey on the projector in {room} and blue everywhere else.",
    "According to {other}, the picture in the entrance hall hangs upside down.",
    "Half of our {project} users are on an old browser version, which surprised me.",
    "The average call about {project} takes {n} minutes, and the longest one took {many}.",
    "The radio said that the trains are unreliable this month because of the building work.",
    "The language course has {n} people in it now, and they are a cheerful group.",
    "I like how calm the {project} start page looks with only one picture on it.",
    "Our floor uses {many} sheets of paper a day, which is less than I thought.",
    "The filter on the {project} list works with two words, but not with three.",
    "The view from {room} is the best in the building, and hardly anyone knows it.",
    "I heard from {other} that the running group has grown to {n} people.",
    "The {project} test environment is slowest around noon, when everybody uses it.",
    "The soup in the canteen was far too salty yesterday.",
    "The reviews of {project} are friendly in tone, and {n} of them mention the colours.",
    "The meeting rooms on the second floor have better screens than ours.",
    "The wiki has {n} pages on {project}, and three of them contradict each other.",
    "The noise of the drilling is loudest in {room}.",
    "A customer told me that {project} reminds her of a library, and she meant it kindly.",
    "The busiest hour on our phones is the one after lunch.",
    "The {project} code has grown to {many} modules, and I know perhaps half of them.",
    "The spare monitors are in the cupboard next to {room}, in case anyone wonders.",
    "The stand at reception holds {n} umbrellas, and not one of them is mine.",
)

MEETING_THREADS = (
    (
        "a: What do people say about the new {project} menu?",
        "b: They find things faster, but they do not like the icons.",
        "a: I do not like the icons either.",
    ),
    (
        "a: How many people use the {project} export?",
        "b: About {many} a week, going by the statistics.",
        "c: That is more than I would have guessed.",
    ),
    (
        "a: Is the sound better now?",
        "b: Much better, I can hear you clearly.",
        "c: Same here.",
    ),
    (
        "a: Why is the {project} page slow in the morning?",
        "b: Because the reports run at the same time, as far as I understand it.",
        "a: That explains the complaints before nine.",
    ),
    (
        "a: I was at the trade fair last week.",
        "b: How was it?",
        "a: Loud, and full of people with the same ideas. Two stands were worth the trip.",
    ),
    (
        "a: What is the difference between the two {project} test groups?",
        "b: The first group knows the old version, and the second has never seen it.",
    ),
    (
        "a: Our error messages are written for us and not for the people who read them.",
        "b: True. There is one that I do not understand myself.",
        "c: The one with the number in it? Nobody does.",
    ),
    (
        "a: Which of the two start pages for {project} do you prefer?",
        "b: The plain one.",
        "c: Also the plain one. The other looks like an advert.",
    ),
    (
        "a: Does anyone know why there are balloons in {room}?",
        "b: It was somebody's birthday, I believe.",
        "c: I heard singing this morning, so that fits.",
    ),
    (
        "a: How long does it take a new colleague to find their way around {project}?",
        "b: It took me {n} weeks.",
        "c: Same for me, and I had help from {other}.",
    ),
    (
        "a: The numbers for {project} look odd on this chart.",
        "b: The left axis does not start at zero.",
        "a: Ah, that is why the change looks so big.",
    ),
    (
        "a: What did you think of the talk on small teams?",
        "b: I liked the first half. The second was mostly slides with quotes.",
    ),
    (
        "a: Is the name {project} the same in other languages?",
        "b: Yes, only the pronunciation differs.",
        "c: I have heard {n} versions of it so far.",
    ),
    (
        "a: How is the mood on the support desk?",
        "b: Good. There were {n} calls yesterday, and most of them were friendly.",
    ),
    (
        "a: I tried to explain {project} to my neighbour and failed.",
        "b: Which part was hard?",
        "a: What it is for. In the end I had to draw it.",
    ),
    (
        "a: Do we know where the visitors of the {project} page come from?",
        "b: Half of them from search, and the rest from our newsletter.",
        "c: I find the newsletter part encouraging.",
    ),
    (
        "a: Did the old version of {project} have a dark mode?",
        "b: It did, and only {n} people used it.",
        "c: I was one of them.",
    ),
    (
        "a: The air in this room is terrible.",
        "b: It is the same in {room}. The ventilation is weak on this side.",
    ),
    (
        "a: What surprised you most in the comments on {project}?",
        "b: That people read the help pages. I thought nobody did.",
        "a: I would have lost that bet as well.",
    ),
    (
        "a: How big are the teams that other companies have for something like {project}?",
        "b: Small, as far as I have read.",
        "c: At my last job it was {n} people in two countries.",
    ),
    (
        "a: I counted the clicks it takes to find a phone number on our site.",
        "b: And?",
        "a: It was {n}. No wonder that people give up.",
    ),
    (
        "a: Is it normal that {project} shows the time in two formats?",
        "b: The first one is local time, and the other is the server's.",
        "a: I was puzzled by that for a week.",
    ),
    (
        "a: Who was the visitor in the grey suit?",
        "b: An auditor, I think. He asked where the stairs were.",
    ),
    (
        "a: What makes the {project} form so long?",
        "b: The address part. It has {n} fields, and two are for fax numbers.",
        "c: I have not seen a fax machine in years.",
    ),
    (
        "a: How was the train this morning?",
        "b: Full, but on time.",
        "c: Mine was neither.",
    ),
    (
        "a: What slowed us down most last month?",
        "b: Waiting for feedback, in my case.",
        "c: Small interruptions. I had {n} on one morning.",
    ),
    (
        "a: Do we say sign in or log in on the {project} pages?",
        "b: Both, and people ask about it.",
        "c: I only noticed because my mother asked me.",
    ),
    (
        "a: What does the red dot on the {project} map mean?",
        "b: It marks a place with more than {many} users.",
        "a: And I took it for an error.",
    ),
    (
        "a: The article on short meetings was interesting.",
        "b: I liked the example with the kitchen timer.",
        "c: The rest was a bit preachy for me.",
    ),
    (
        "a: Is the {project} test group happy?",
        "b: Mostly. They like the speed and dislike the colours.",
    ),
)

CHAT_THREADS = (
    (
        "a: is the wifi slow for anyone else?",
        "b: yes, since this morning",
        "a: ok, so it is not my laptop",
    ),
    (
        "a: What is the shortcut for a new comment again?",
        "b: Ctrl, Alt and M.",
        "a: Thanks!",
    ),
    (
        "a: There's cake in the kitchen.",
        "b: What kind?",
        "a: Lemon, and there are {n} slices.",
    ),
    (
        "a: Which channel is the one for {project} questions?",
        "b: This one, as far as I know.",
    ),
    (
        "a: The {project} page looks strange in my browser, the menu is on the wrong side.",
        "b: Looks normal here.",
        "a: Same for me after a refresh. Odd.",
    ),
    (
        "a: Is {other} in the office today?",
        "b: I saw them near {room} earlier.",
        "a: Thanks.",
    ),
    (
        "a: Does anyone else see two {project} icons on the desktop?",
        "b: Yes, the grey one is the old version.",
        "a: Ah, good to know.",
    ),
    (
        "a: My headphones died in the middle of a call.",
        "b: Mine too, last week. Must be the season.",
    ),
    (
        "a: What's the code for the printer?",
        "b: Same as your door code.",
        "a: Of course it is.",
    ),
    (
        "a: I have {n} browser tabs open just for {project}.",
        "b: Only {n}? I have {many}.",
    ),
    (
        "a: Who painted the wall in {room} green?",
        "b: Nobody knows. I like it.",
        "c: So do I.",
    ),
    (
        "a: {many} people are looking at the {project} page right now.",
        "b: Is that a lot?",
        "a: For this time of day, yes.",
    ),
    (
        "a: Is the canteen open today?",
        "b: Yes, and there's pasta.",
    ),
    (
        "a: The {project} logo is cute.",
        "b: It looks like a fish to me.",
        "c: Now I can't unsee it.",
    ),
    (
        "a: Does the search on the intranet find PDFs?",
        "b: Only if the title is right.",
        "a: That explains a lot.",
    ),
    (
        "a: What do you call the thing with the three dots on the {project} page?",
        "b: The menu button.",
        "c: I call it the three dots.",
    ),
    (
        "a: Is it raining where you are?",
        "b: Pouring.",
        "c: Sunshine here, sorry.",
    ),
    (
        "a: The drilling is back.",
        "b: I noticed. Headphones on.",
        "c: It's quieter in {room}.",
    ),
    (
        "a: Why is everyone in {room}?",
        "b: Job interviews, I think.",
        "a: That explains the nice shirts.",
    ),
    (
        "a: There's a sticker with the {project} logo on my bike.",
        "b: They are everywhere, I saw {n} in the lift.",
    ),
    (
        "a: Is the {project} test server slow or is it me?",
        "b: It's always slow around noon.",
        "a: Good, not me then.",
    ),
    (
        "a: Did anyone watch the match last night?",
        "b: Only the first half, and I regret it.",
    ),
    (
        "a: What does the yellow label on the {project} board stand for?",
        "b: Questions from customers.",
        "a: Makes sense, thanks.",
    ),
    (
        "a: This new keyboard is so loud.",
        "b: We can hear it over here.",
        "c: It sounds like rain, I like it.",
    ),
    (
        "a: My calendar shows {project} in purple and I can't say why.",
        "b: Mine shows it in brown, so be glad.",
    ),
    (
        "a: The last newsletter had a typo in the first word.",
        "b: I saw it too.",
        "c: So did {n} readers, going by my inbox.",
    ),
)

EMAILS = (
    (
        "How people find {project}",
        "I looked at where the visitors of the {project} page come from. More than half use a "
        "search engine, and {n} percent come from our newsletter. Very few type in the address.",
    ),
    (
        "Impressions from the trade fair",
        "The fair was loud and crowded, as always. Two stands showed tools that look a lot like "
        "{project}. The talks were mixed, and the best one had no slides at all.",
    ),
    (
        "Numbers from the support desk",
        "Here are the numbers for last week. There were {many} calls, and {n} of them were about "
        "{project}. The average call took six minutes, and Monday was the busiest day.",
    ),
    (
        "Thoughts on the {project} start page",
        "I looked at the start page with fresh eyes. The picture is friendly and the text is "
        "short, which I like. The button is hard to see on a small screen.",
    ),
    (
        "The books on my desk",
        "Several of you were curious about the books on my desk. The thin one is about short "
        "sentences, and the thick one is about forms. I like the thin one better.",
    ),
    (
        "Quiet places in the building",
        "For anyone who does not know them yet: {room} is usually empty before ten, and the corner "
        "by the library is quiet all day. The sofa by the stairs is comfortable but loud.",
    ),
    (
        "What customers say about {project}",
        "I read {many} comments from customers. Most of them are kind. The word that comes up most "
        "often is simple, and the second is slow.",
    ),
    (
        "A few facts about our intranet",
        "Our intranet has more pages than we have people. The canteen menu is the most popular "
        "one, by a wide margin. The page about {project} had {many} visitors last week.",
    ),
    (
        "Observations from the {project} test group",
        "I sat in on two sessions with the test group. People understood the first screen at once. "
        "On the second one they stopped and read everything twice.",
    ),
    (
        "Where the name {project} comes from",
        "Somebody asked me where the name {project} comes from. According to {other}, it was the "
        "third idea on a long list, and the first two were taken. Nobody remembers the rest.",
    ),
    (
        "Coffee statistics",
        "For those who like numbers: we drink about {many} cups of coffee a day on this floor. The "
        "peak is at half past nine. Tea is far behind with {n} cups.",
    ),
    (
        "How {project} looks on older phones",
        "I tried {project} on three older phones. The text is easy to read on all of them. On the "
        "smallest one the menu covers a third of the screen.",
    ),
    (
        "Impressions from the lunch talk",
        "The lunch talk was about taking notes, and about {n} people were there. The main idea was "
        "that a short note read twice is better than a long one never read. I agree with that.",
    ),
    (
        "When we write about {project}",
        "Out of curiosity I looked at when people write about {project}. Most messages come "
        "between nine and eleven. There is a small second peak around three.",
    ),
    (
        "The weather and our bike cellar",
        "There were {many} bikes in the cellar on the sunniest day of the month, and {n} on the "
        "wettest. I find both numbers impressive.",
    ),
    (
        "Words we use for {project}",
        "We have at least three words for the same thing in {project}: page, screen and view. "
        "Customers say page. The developers say view, and the help texts use all three.",
    ),
    (
        "First weeks with the new laptop",
        "I have had the new laptop for {n} weeks. The battery lasts a whole day and the screen is "
        "bright. The keyboard is flatter than the old one and takes some getting used to.",
    ),
    (
        "Comparing {project} with last year",
        "At this time last year {project} had about {many} users a day, and today it has almost "
        "twice as many. The number of support calls is nearly the same, which I find remarkable.",
    ),
    (
        "The sound in {room}",
        "The echo in {room} is strong when fewer than five people are in there. With more people "
        "it is fine. The microphone by the window is the best of the three.",
    ),
    (
        "How long people stay on {project}",
        "The typical visit to {project} takes {n} minutes. People who come from the newsletter "
        "stay longer, and people on a phone leave sooner. I cannot explain either.",
    ),
    (
        "Lost property at reception",
        "Reception has a box with things from our rooms: a scarf, two water bottles, a pair of "
        "glasses and {n} pens. The scarf is green and looks handmade.",
    ),
    (
        "A morning at the support desk",
        "I spent a morning at the support desk and took {n} calls. The callers were patient, and "
        "most of them knew a lot about {project}. My respect for the team has grown.",
    ),
    (
        "Languages in our department",
        "Just for fun I counted the languages spoken in our department, and I arrived at {n}. "
        "{other} alone speaks three. The most common one after English is Spanish.",
    ),
    (
        "Colours in the {project} charts",
        "The light grey in the {project} charts is almost invisible on the projector in {room}. On "
        "a normal screen it looks elegant. The dark blue is easy to see on both.",
    ),
    (
        "Why our rooms are named after trees",
        "A visitor asked me why our rooms are named after trees. The answer is that the architect "
        "liked them. {room} is the only one with a view of a real tree.",
    ),
    (
        "Small things people like about {project}",
        "When I ask people what they like about {project}, they rarely name the big features. They "
        "mention the short texts, and the fact that it remembers their last search.",
    ),
)

OPENINGS = (
    "Good to see everyone.",
    "Hello all. There is no fixed agenda today.",
    "Can everybody hear me? Good.",
    "Hi everyone. It is nice to see so many of you.",
    "Sorry for the late start, the last call ran over.",
    "Hello. The coffee is on the table.",
    "Right, everybody is here, so here we go.",
    "Hi all. We have a full round today.",
    "Good, the connection works. Welcome, everyone.",
    "Hello everyone. I have only a few small points today.",
)
REPLIES = (
    "Okay, noted.",
    "Thanks for letting us know.",
    "Got it, thanks.",
    "All right.",
    "Understood.",
    "Okay, thanks.",
    "Good to know.",
    "Fair enough.",
    "Okay, thanks for the update.",
    "Thanks, that is clear.",
)
BRIDGES = (
    "What else do we have?",
    "On to the next point.",
    "Who is next?",
    "Okay, what is next?",
    "Is there another point?",
    "Does anyone have something else?",
    "Good. What else is there?",
)
MEETING_ENDS = (
    "Nothing from me this time.",
    "I have nothing to add.",
    "All quiet on my side.",
    "Nothing new from me.",
    "I am good, thanks.",
    "No news from me.",
    "I was only listening today.",
)
CHAT_ENDS = (
    "Just read all of this, nothing to add.",
    "Reading along.",
    "Thanks all.",
    "Late to the thread, but all clear.",
    "Nothing to add from me.",
)
PHRASES = Phrases(
    notes=NOTES,
    meeting_threads=MEETING_THREADS,
    chat_threads=CHAT_THREADS,
    openings=OPENINGS,
    replies=REPLIES,
    bridges=BRIDGES,
    meeting_ends=MEETING_ENDS,
    chat_ends=CHAT_ENDS,
)


register_suite(Commitments())
