"""What the suites about one person's work share: people, calendar, sources and ordinary talk.

A suite brings its own texts. It draws a `World`, lays out a `timeline` of empty drafts, gives some
of them items, which are the texts its probes ask about, and lets `write_sources` add the talk.
Everything is drawn from the generator that is passed in, and the order of the draws is part of
what a suite's version stands for: another order makes other episodes from the same seed.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta

from memh.schema import Source

MONTHS = (
    *("January", "February", "March", "April", "May", "June", "July"),
    *("August", "September", "October", "November", "December"),
)
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")

_HEADER = re.compile(r"\s*(from|to|subject|date)\s*:", re.IGNORECASE)  # of an email

type Line = tuple[str, str]  # a speaker and what they say
type Mail = tuple[str, str]  # a subject and the main paragraph


@dataclass(frozen=True)
class World:
    """The people and projects of one episode."""

    user: str
    colleagues: list[str]
    projects: list[str]

    @property
    def first_names(self) -> list[str]:
        """The first names of everyone, the user among them."""
        return [first_name(name) for name in (self.user, *self.colleagues)]


@dataclass(frozen=True)
class Volume:
    """How long an episode is, and the least and the most it holds of each kind of source."""

    weeks: int
    chats: tuple[int, int]
    emails: tuple[int, int]
    own_emails: tuple[int, int]  # those of the emails that the user writes


@dataclass(frozen=True)
class Phrases:
    """The ordinary talk of a suite; the slots are listed at `Slots`.

    In a line of a thread the letter in front is the speaker.
    """

    notes: tuple[str, ...]  # one thing that somebody passes on
    meeting_threads: tuple[tuple[str, ...], ...]
    chat_threads: tuple[tuple[str, ...], ...]
    openings: tuple[str, ...]
    replies: tuple[str, ...]  # these fit every item and every note
    bridges: tuple[str, ...]  # from any topic to any other; more than a meeting has blocks
    meeting_ends: tuple[str, ...]
    chat_ends: tuple[str, ...]


@dataclass
class Draft:
    """A source; `body` is the main paragraph of an email, whose sender is the first participant."""

    raw_id: str
    platform: str
    moment: datetime
    channel: str
    participants: list[str]
    body: str = ""
    items: list[list[Line]] = field(default_factory=list)  # the lines of an item stay together

    @property
    def day(self) -> date:
        """The day of the source."""
        return self.moment.date()

    @property
    def week(self) -> int:
        """The number of the week in the calendar."""
        return self.day.isocalendar().week

    @property
    def voices(self) -> list[str]:
        """Those who can say something here: in an email only the sender."""
        return self.participants[:1] if self.platform == "email" else self.participants


class Deck[T]:
    """Deals entries in random order, and starts again only when all have been dealt.

    A new round starts with the half dealt longest ago, so that nothing comes back soon.
    """

    def __init__(self, rng: random.Random, entries: Sequence[T]) -> None:
        self._rng = rng
        self._left = rng.sample(entries, len(entries))
        self._dealt: list[T] = []

    def draw(self) -> T:
        """Deal one entry."""
        if not self._left:
            half = len(self._dealt) // 2
            older, newer = self._dealt[:half], self._dealt[half:]
            # Dealt from the end.
            self._left = [*self._shuffled(newer), *self._shuffled(older)]
            self._dealt = []
        entry = self._left.pop()
        self._dealt.append(entry)
        return entry

    def _shuffled(self, entries: list[T]) -> list[T]:
        return self._rng.sample(entries, len(entries))


class Slots:
    """Fills the slots of ordinary work talk.

    `{a}`, `{b}`, `{c}`: first names of the speakers; `{other}`: of a colleague who is not there;
    `{project}`; `{day}`: another weekday; `{room}`; `{time}`; `{n}` and `{many}`: numbers.
    """

    def __init__(self, rng: random.Random, world: World) -> None:
        self._rng = rng
        self._world = world

    def fill(
        self, texts: Sequence[str], day: date, present: Sequence[str], voices: Sequence[str] = ()
    ) -> list[str]:
        """Fill texts that belong together, so that a slot means the same in all of them."""
        rng = self._rng
        absent = [name for name in self._world.colleagues if name not in present]
        slots = {
            "other": first_name(rng.choice(absent)),
            "project": rng.choice(self._world.projects),
            "day": rng.choice([one for one in WEEKDAYS if one != WEEKDAYS[day.weekday()]]),
            "room": rng.choice(ROOMS),
            "time": f"{rng.randint(9, 16)}:{rng.choice(('00', '15', '30', '45'))}",
            "n": str(rng.randint(3, 19)),
            "many": str(rng.randint(21, 89)),
        }
        slots |= {role: first_name(name) for role, name in zip("abc", voices, strict=False)}
        return [text.format_map(slots) for text in texts]


class Talk:
    """Deals ordinary work talk that holds none of the *banned* strings, ignoring case."""

    def __init__(
        self, rng: random.Random, slots: Slots, phrases: Phrases, banned: Sequence[str]
    ) -> None:
        self.phrases = phrases
        self._slots = slots
        self._banned = [part.lower() for part in banned]
        self._notes: Deck[tuple[str, ...]] = Deck(rng, [(note,) for note in phrases.notes])
        self._threads = {
            "meeting": Deck(rng, phrases.meeting_threads),
            "chat": Deck(rng, phrases.chat_threads),
        }
        self._openings: Deck[str] = Deck(rng, phrases.openings)

    def opening(self) -> str:
        """The first words of a meeting."""
        return self._openings.draw()

    def note(self, draft: Draft) -> str:
        """One thing that somebody passes on."""
        return self._take(self._notes, draft, [])[0]

    def thread(self, draft: Draft, voices: Sequence[str]) -> list[Line]:
        """A short exchange."""
        spoken = []
        for line in self._take(self._threads[draft.platform], draft, voices):
            role, text = line.split(": ", 1)
            spoken.append((voices["abc".index(role)], text))
        return spoken

    def _take(self, deck: Deck[tuple[str, ...]], draft: Draft, voices: Sequence[str]) -> list[str]:
        while True:
            lines = self._slots.fill(deck.draw(), draft.day, draft.participants, voices)
            together = "\n".join(lines).lower()
            if not any(part in together for part in self._banned):
                return lines


# names and dates


def draw_world(rng: random.Random, projects: int) -> World:
    """Draw 8 to 10 people, who all have different first names, and some projects."""
    size = rng.randint(8, 10)
    names = zip(rng.sample(FIRST_NAMES, size), rng.sample(SURNAMES, size), strict=True)
    user, *colleagues = [f"{first} {last}" for first, last in names]
    return World(user=user, colleagues=colleagues, projects=rng.sample(PROJECTS, projects))


def first_name(name: str) -> str:
    """The first name in a full name."""
    return name.split()[0]


def short_date(day: date) -> str:
    """A date as `14 March`."""
    return f"{day.day} {MONTHS[day.month - 1]}"


def full_date(day: date) -> str:
    """A date as `14 March 2025`."""
    return f"{short_date(day)} {day.year}"


def working_days(monday: date, weeks: int) -> list[date]:
    """Monday to Friday of some weeks."""
    return [monday + timedelta(weeks=w, days=d) for w in range(weeks) for d in range(5)]


# the timeline


def timeline(
    rng: random.Random, world: World, slots: Slots, volume: Volume, mails: Sequence[Mail]
) -> list[Draft]:
    """All sources of an episode in order of time, still without their items and talk."""
    days = working_days(_start(rng, volume.weeks), volume.weeks)
    taken: set[datetime] = set()
    drafts = _meetings(rng, world, volume, days, taken)
    drafts += _chats(rng, world, volume, days, taken)
    drafts += _emails(rng, world, volume, days, taken, slots, mails)
    return sorted(drafts, key=lambda draft: draft.moment)


def _start(rng: random.Random, weeks: int) -> date:
    """A Monday from which so many weeks do not touch the days around New Year."""
    while True:
        monday = date(2023, 1, 9) + timedelta(weeks=rng.randrange(150))
        end = monday + timedelta(weeks=weeks)
        if end < date(monday.year, 12, 20) and monday >= date(monday.year, 1, 7):
            return monday


def _meetings(
    rng: random.Random, world: World, volume: Volume, days: list[date], taken: set[datetime]
) -> list[Draft]:
    """Two weekly meetings and some single ones, never two in the same hour."""
    plan: list[tuple[date, int, int, str, list[str]]] = []
    weekdays = rng.sample(range(5), 2)
    for title, weekday in zip(rng.sample(WEEKLY_MEETINGS, 2), weekdays, strict=True):
        hour, minute = rng.randint(9, 15), rng.choice((0, 30))
        team = rng.sample(world.colleagues, rng.randint(5, 6))
        for week in range(volume.weeks):
            there = rng.sample(team, len(team) - rng.randint(0, 1))
            plan.append((days[week * 5 + weekday], hour, minute, title, there))
    hours = {(day, hour) for day, hour, *_ in plan}
    for title in rng.sample(SINGLE_MEETINGS, rng.randint(3, 6)):
        while True:
            day, hour = rng.choice(days), rng.randint(9, 16)
            if (day, hour) not in hours:
                break
        hours.add((day, hour))
        there = rng.sample(world.colleagues, rng.randint(3, 5))
        plan.append((day, hour, rng.choice((0, 30)), title, there))

    drafts = []
    for number, (day, hour, minute, title, there) in enumerate(plan, start=1):
        moment = datetime.combine(day, time(hour, minute), UTC)
        taken.add(moment)
        people = rng.sample([world.user, *there], len(there) + 1)
        drafts.append(Draft(f"meeting-{number:02d}", "meeting", moment, title, people))
    return drafts


def _chats(
    rng: random.Random, world: World, volume: Volume, days: list[date], taken: set[datetime]
) -> list[Draft]:
    """Conversations in a few channels, at most one a day in each."""
    channels = rng.sample(CHAT_CHANNELS, 5)
    places = [(day, channel) for day in days for channel in channels]
    drafts = []
    chosen = rng.sample(places, rng.randint(*volume.chats))
    for number, (day, channel) in enumerate(chosen, start=1):
        there = rng.sample(world.colleagues, rng.randint(2, 4))
        people = rng.sample([world.user, *there], len(there) + 1)
        moment = _free_moment(rng, day, taken)
        drafts.append(Draft(f"chat-{number:02d}", "chat", moment, channel, people))
    return drafts


def _emails(
    rng: random.Random,
    world: World,
    volume: Volume,
    days: list[date],
    taken: set[datetime],
    slots: Slots,
    texts: Sequence[Mail],
) -> list[Draft]:
    """Emails with different subjects, some of them written by the user."""
    drafts = []
    mails = rng.sample(texts, rng.randint(*volume.emails))
    by_user = set(rng.sample(range(len(mails)), rng.randint(*volume.own_emails)))
    for number, mail in enumerate(mails):
        # At least two people get each email, as most texts speak to a group.
        there = rng.sample(world.colleagues, rng.randint(2, 4))
        if number in by_user:
            people = [world.user, *there]
        else:
            people = [there[0], *rng.sample([world.user, *there[1:]], len(there))]
        day = rng.choice(days)
        subject, body = slots.fill(mail, day, people)
        moment = _free_moment(rng, day, taken)
        raw_id = f"email-{number + 1:02d}"
        drafts.append(Draft(raw_id, "email", moment, subject, people, body))
    return drafts


def _free_moment(rng: random.Random, day: date, taken: set[datetime]) -> datetime:
    """A minute between 08:00 and 18:00 at which nothing else happens."""
    while True:
        moment = datetime.combine(day, time(8), UTC) + timedelta(minutes=rng.randint(0, 600))
        if moment not in taken:
            taken.add(moment)
            return moment


# rewording


def usable(reworded: str, text: str, people: Sequence[str], banned: Sequence[str]) -> bool:
    """Whether *reworded* can stand for *text* in a source without spoiling a gold answer.

    It is one line that does not start like an email header, names none of the *people* whom *text*
    does not name, and holds nothing *banned*, ignoring case.
    """
    one_line = reworded.splitlines() == [reworded]
    named = any(_names(reworded, name) and not _names(text, name) for name in people)
    spoiled = any(part.lower() in reworded.lower() for part in banned)
    return one_line and not named and not spoiled and not _HEADER.match(reworded)


def _names(text: str, name: str) -> bool:
    """Whether *text* has *name* as a word of its own."""
    letter = r"[^\W\d_]"
    return re.search(rf"(?<!{letter}){re.escape(name)}(?!{letter})", text, re.I) is not None


# the content of a source


def write_sources(
    rng: random.Random, talk: Talk, drafts: Sequence[Draft], instance: str
) -> list[Source]:
    """Turn the drafts into sources, with ordinary talk around their items."""
    return [
        Source(
            source_id=draft.raw_id,
            instance_id=instance,
            timestamp=draft.moment,
            platform=draft.platform,
            channel=draft.channel,
            participants=draft.participants,
            content=_content(rng, talk, draft),
        )
        for draft in drafts
    ]


def _content(rng: random.Random, talk: Talk, draft: Draft) -> str:
    if draft.platform == "email":
        return _email(rng, talk, draft)
    first, place = {
        "meeting": ("Meeting transcript", draft.channel),
        "chat": ("Chat conversation", f"#{draft.channel}"),
    }[draft.platform]
    head = [
        f"{first}: {place}",
        f"Date: {full_date(draft.day)}",
        f"Participants: {', '.join(draft.participants)}",
    ]
    spoken = [f"{name}: {text}" for name, text in _conversation(rng, talk, draft)]
    return "\n".join([*head, "", *spoken])


def _email(rng: random.Random, talk: Talk, draft: Draft) -> str:
    sender, *to = draft.participants
    paragraphs = [text for item in draft.items for _, text in item]
    # Items take the place of notes, so that the length gives nothing away.
    paragraphs += [talk.note(draft) for _ in range(rng.randint(1, 2) - len(paragraphs))]
    rng.shuffle(paragraphs)
    paragraphs.insert(rng.randint(0, 1), draft.body)
    head = [
        "Email",
        f"Subject: {draft.channel}",
        f"Date: {full_date(draft.day)}",
        f"From: {sender}",
        f"To: {', '.join(to)}",
    ]
    sign_off = f"{rng.choice(SIGN_OFFS)}\n{first_name(sender)}"
    return "\n\n".join(["\n".join(head), rng.choice(GREETINGS), *paragraphs, sign_off])


def _conversation(rng: random.Random, talk: Talk, draft: Draft) -> list[Line]:
    """The utterances of a meeting or a chat, in which everyone who takes part speaks."""
    phrases = talk.phrases
    meeting = draft.platform == "meeting"
    turns: Counter[str] = Counter()
    lines: list[Line] = []

    def voices(without: str = "") -> list[str]:
        """Everyone but one, those who have said least first."""
        people = [name for name in draft.participants if name != without]
        return sorted(rng.sample(people, len(people)), key=lambda name: turns[name])

    def say(*spoken: Line) -> None:
        lines.extend(spoken)
        turns.update(name for name, _ in spoken)

    # An item, an empty list for a note, or None for a thread.
    singles = max(len(draft.items), rng.randint(1, 3 if meeting else 2))
    blocks: list[list[Line] | None] = [*draft.items]
    blocks += [[] for _ in range(singles - len(blocks))]
    blocks += [None] * (rng.randint(2, 3) if meeting else rng.randint(1, 2))
    rng.shuffle(blocks)
    bridges = rng.sample(phrases.bridges, len(phrases.bridges))

    def lead_over(speaker: str) -> None:
        """In a meeting, let someone else lead over to *speaker*, always if they spoke last."""
        last = lines[-1][0] if lines else ""
        if meeting and len(lines) > 1 and (last == speaker or rng.random() < 0.25):
            guide = next(name for name in voices(without=speaker) if name != last)
            say((guide, bridges.pop()))

    if meeting:
        first = blocks[0][0][0] if blocks[0] else ""
        say((voices(without=first)[0], talk.opening()))
    for block in blocks:
        if block is None:
            people = voices()[:3]
            lead_over(people[0])
            say(*talk.thread(draft, people))
            continue
        spoken = block or [(voices()[0], talk.note(draft))]
        lead_over(spoken[0][0])
        say(*spoken)
        if rng.random() < 0.5:
            say((voices(without=spoken[-1][0])[0], rng.choice(phrases.replies)))
    silent = [name for name in voices() if not turns[name]]
    last_words = rng.sample(phrases.meeting_ends if meeting else phrases.chat_ends, len(silent))
    say(*zip(silent, last_words, strict=True))
    return lines


# the texts. No first name is also an everyday word, and every project is a single word.

FIRST_NAMES = (
    *("Amara", "Anders", "Beatriz", "Callum", "Carmen", "Daria", "Elena", "Emil", "Farid"),
    *("Fiona", "Gareth", "Greta", "Helene", "Hugo", "Imran", "Ingrid", "Joanna", "Jonas"),
    *("Katya", "Kofi", "Leila", "Lucia", "Marcus", "Mateo", "Nadia", "Noor", "Oscar"),
    *("Priya", "Quentin", "Rafael", "Sofia", "Tobias", "Ursula", "Viktor", "Wanda", "Yusuf"),
)
SURNAMES = (
    *("Abernathy", "Adeyemi", "Bergstrom", "Castellano", "Dimitrov", "Eriksen", "Fontaine"),
    *("Goldberg", "Haddad", "Hashimoto", "Ivanova", "Jankowski", "Kaplan", "Lindqvist"),
    *("Moretti", "Nakamura", "Novak", "Okafor", "Petrescu", "Quigley", "Ramanathan"),
    *("Santoro", "Schreiber", "Sorensen", "Takahashi", "Ueda", "Vasquez", "Vermeulen"),
    *("Wojcik", "Yilmaz", "Zielinski", "Achterberg"),
)
PROJECTS = (
    *("Atlas", "Beacon", "Cobalt", "Driftwood", "Falcon", "Granite", "Harbour", "Heron"),
    *("Indigo", "Juniper", "Kestrel", "Lantern", "Larkspur", "Magnolia", "Meridian"),
    *("Nimbus", "Orchard", "Osprey", "Pelican", "Pinewood", "Quarry", "Saffron", "Tundra"),
)
ROOMS = ("Birch", "Cedar", "Elm", "Hazel", "Linden", "Maple", "Rowan", "Willow")
WEEKLY_MEETINGS = (
    *("Weekly team sync", "Operations check-in", "Delivery round", "Planning round"),
    *("Cross-team catch-up", "Weekly priorities", "Department update", "Work in progress"),
    *("Team leads round", "Coordination call"),
)
SINGLE_MEETINGS = (
    *("Retrospective", "Roadmap walkthrough", "Tooling discussion", "Quarter review"),
    *("Process clean-up", "Documentation session", "Ideas session", "Open questions round"),
    *("Priorities for next month", "Look back at the quarter", "Ways of working"),
    *("Handover call", "Mid-month review", "Risk review", "Team health check"),
)
CHAT_CHANNELS = (
    *("team-general", "ops-desk", "watercooler", "core-team", "project-floor"),
    *("daily-notes", "quick-asks", "shared-desk", "back-office", "delivery-crew"),
    *("second-floor", "all-hands-chat", "work-in-flight", "side-notes"),
)
GREETINGS = ("Hi all,", "Hello everyone,", "Dear all,", "Hi everyone,")
SIGN_OFFS = ("Best,", "Thanks,", "Cheers,", "Kind regards,", "Many thanks,")
