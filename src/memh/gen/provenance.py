"""The suite `provenance`: who told the user something, where, and when.

An episode is five weeks of one person's meetings, email and chat. Fifteen facts are each stated
once by one colleague. Each has a decoy: on another day, elsewhere, another colleague speaks about
the same subject without the fact's value. Half of the decoys come before their facts.

The logic comes first. The texts are constants at the end of the module: `{subject}` and `{value}`
belong to a fact, the other slots are listed at `memh.gen.corpus.Slots`.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from memh.benchmarks.base import LoadedEpisode
from memh.gen.base import GenContext, register_suite
from memh.gen.corpus import (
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
    write_sources,
)
from memh.ids import assign
from memh.schema import AnswerKind, Probe, QAEpisode

EPISODES = 10
FACTS = 15
ITEMS_PER_SOURCE = 2  # facts and decoys together
PER_WEEK = 5  # facts, and as many decoys: at most a third of an episode's
PLATFORMS = ("meeting", "email", "chat")
# At least ten emails come from colleagues, as the user's own hold no fact.
VOLUME = Volume(weeks=5, chats=(14, 19), emails=(14, 19), own_emails=(2, 4))


# the values of facts


@dataclass(frozen=True)
class _Number:
    """A number from *low* to *high* in steps, written into *form*."""

    low: int
    high: int
    step: int
    form: str

    def draw(self, rng: random.Random, after: date) -> str:
        return self.form.format(rng.randrange(self.low, self.high + 1, self.step))


@dataclass(frozen=True)
class _LaterDay:
    """A working day some weeks after the episode, so that no source has it as its date."""

    def draw(self, rng: random.Random, after: date) -> str:
        day = after + timedelta(days=rng.randint(10, 80))
        day -= timedelta(days=max(0, day.weekday() - 4))
        return short_date(day)


@dataclass(frozen=True)
class _OneOf:
    options: tuple[str, ...]

    def draw(self, rng: random.Random, after: date) -> str:
        return rng.choice(self.options)


@dataclass(frozen=True)
class _Kind:
    """A kind of fact; *claim* follows "that" in the question."""

    subjects: tuple[str, ...]
    value: _Number | _LaterDay | _OneOf
    statement: str
    decoy: str
    claim: str


# an episode while it is made


@dataclass(frozen=True)
class _Fact:
    subject: str
    value: str
    statement: str
    decoy: str
    claim: str


@dataclass(frozen=True)
class _Placed:
    """A fact with the places and speakers of its statement and its decoy."""

    fact: _Fact
    source: Draft
    speaker: str
    decoy_source: Draft
    decoy_speaker: str


@dataclass(frozen=True)
class _Others:
    """The companies that the facts of one episode are about."""

    vendors: list[str]
    customers: list[str]


# the suite


class Provenance:
    """150 probes about who said something to the user, where and when."""

    name = "provenance"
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
    world = draw_world(rng, projects=6)
    others = _Others(vendors=rng.sample(VENDORS, 5), customers=rng.sample(CUSTOMERS, 6))
    slots = Slots(rng, world)
    drafts = timeline(rng, world, slots, VOLUME, EMAILS)
    facts = _choose_facts(rng, world, others, drafts)
    plan = _plan(rng)
    placed = _place(rng, world, drafts, facts, [decoy_first for _, decoy_first in plan])
    _add_items(ctx, world, placed)
    asked = [part for fact in facts for part in (fact.subject, fact.value)]
    talk = Talk(rng, slots, PHRASES, asked)
    sources = write_sources(rng, talk, drafts, instance)

    probes = [
        _probe(instance, number, category, one)
        for number, ((category, _), one) in enumerate(zip(plan, placed, strict=True), start=1)
    ]
    episode, source_map = assign(QAEpisode(instance=instance, sources=sources, probes=probes))
    opaque = {raw: source_id for source_id, raw in source_map.items()}
    probe_meta = {
        probe.probe_id: {
            "speaker": one.speaker,
            "channel": one.source.channel,
            "platform": one.source.platform,
            "decoy_source_id": opaque[one.decoy_source.raw_id],
        }
        for probe, one in zip(probes, placed, strict=True)
    }
    return LoadedEpisode(episode=episode, source_map=source_map, probe_meta=probe_meta)


# the facts


def _choose_facts(
    rng: random.Random, world: World, others: _Others, drafts: list[Draft]
) -> list[_Fact]:
    """Facts of different kinds whose subjects and values occur nowhere else."""
    channels = [draft.channel.lower() for draft in drafts]
    fixed = [*channels, world.user, *world.colleagues]
    fixed += [draft.body for draft in drafts] + [full_date(draft.day) for draft in drafts]
    known = "\n".join(fixed).lower()
    last_day = drafts[-1].day
    facts: list[_Fact] = []
    for kind in rng.sample(KINDS, FACTS):
        while True:
            fact = _draw_fact(rng, world, others, kind, last_day)
            if (
                fact.subject.lower() not in known
                and fact.value.lower() not in known
                and not any(channel in fact.claim.lower() for channel in channels)
                and not any(_overlap(fact, one) or _overlap(one, fact) for one in facts)
            ):
                break
        facts.append(fact)
    return facts


def _draw_fact(
    rng: random.Random, world: World, others: _Others, kind: _Kind, last_day: date
) -> _Fact:
    subject = rng.choice(kind.subjects).format(
        project=rng.choice(world.projects),
        vendor=rng.choice(others.vendors),
        customer=rng.choice(others.customers),
    )
    value = kind.value.draw(rng, last_day)
    return _Fact(
        subject=subject,
        value=value,
        statement=kind.statement.format(subject=subject, value=value),
        decoy=kind.decoy.format(subject=subject),
        claim=kind.claim.format(subject=subject, value=value),
    )


def _overlap(one: _Fact, other: _Fact) -> bool:
    """Whether the texts of *other* hold the subject or the value of *one*."""
    texts = f"{other.statement}\n{other.decoy}".lower()
    return one.subject.lower() in texts or one.value.lower() in texts


def _plan(rng: random.Random) -> list[tuple[str, bool]]:
    """The category of each probe, and whether the decoy comes before the fact.

    Two or three of the five decoys of a category come first, seven or eight in all.
    """
    counts = rng.sample((2, 3, rng.choice((2, 3))), len(QUESTIONS))
    plan = [
        (category, number < count)
        for category, count in zip(QUESTIONS, counts, strict=True)
        for number in range(FACTS // len(QUESTIONS))
    ]
    return rng.sample(plan, len(plan))


def _place(
    rng: random.Random,
    world: World,
    drafts: list[Draft],
    facts: list[_Fact],
    decoys_first: list[bool],
) -> list[_Placed]:
    """Choose where and by whom each fact is stated, five on each platform, and its decoy."""
    while True:
        placed = _try_to_place(rng, world, drafts, facts, decoys_first)
        if placed is not None:
            return placed


def _try_to_place(
    rng: random.Random,
    world: World,
    drafts: list[Draft],
    facts: list[_Fact],
    decoys_first: list[bool],
) -> list[_Placed] | None:
    """Place one fact after the other; None if the earlier ones leave no room for one."""
    held: Counter[str] = Counter()
    fact_weeks: Counter[int] = Counter()  # by the number of the week in the calendar
    decoy_weeks: Counter[int] = Counter()

    def voices(source: Draft, decoy_source: Draft) -> list[tuple[str, str]]:
        """Every two colleagues who can utter a statement and its decoy in these sources."""
        return [
            (speaker, other)
            for speaker in source.voices
            for other in decoy_source.voices
            if world.user not in (speaker, other) and other != speaker
        ]

    platforms = list(PLATFORMS) * (FACTS // len(PLATFORMS))
    rng.shuffle(platforms)
    placed = []
    for fact, platform, decoy_first in zip(facts, platforms, decoys_first, strict=True):
        free = [draft for draft in drafts if held[draft.raw_id] < ITEMS_PER_SOURCE]
        # Every pair of sources is as likely as any other. To draw one source first and then the
        # other from those before or after it would crowd the first or the last week.
        pairs = [
            (source, decoy_source)
            for source in free
            if source.platform == platform and fact_weeks[source.week] < PER_WEEK
            for decoy_source in free
            if decoy_weeks[decoy_source.week] < PER_WEEK
            and decoy_source.day != source.day
            and (decoy_source.day < source.day) == decoy_first
            and decoy_source.channel != source.channel
            and voices(source, decoy_source)
        ]
        if not pairs:
            return None
        source, decoy_source = rng.choice(pairs)
        speaker, decoy_speaker = rng.choice(voices(source, decoy_source))
        held[source.raw_id] += 1
        held[decoy_source.raw_id] += 1
        fact_weeks[source.week] += 1
        decoy_weeks[decoy_source.week] += 1
        placed.append(_Placed(fact, source, speaker, decoy_source, decoy_speaker))
    return placed


# rewording


def _add_items(ctx: GenContext, world: World, placed: list[_Placed]) -> None:
    """Reword each statement and decoy and give it to its source."""
    people = world.first_names
    for one in placed:
        fact = one.fact
        others = [other.fact for other in placed if other is not one]
        banned = [part for other in others for part in (other.subject, other.value)]
        statement = _reword(
            ctx, fact.statement, [fact.subject, fact.value], one.source.platform, people, banned
        )
        one.source.items.append([(one.speaker, statement)])
        banned.append(fact.value)
        decoy = _reword(ctx, fact.decoy, [fact.subject], one.decoy_source.platform, people, banned)
        one.decoy_source.items.append([(one.decoy_speaker, decoy)])


def _reword(
    ctx: GenContext,
    text: str,
    keep: list[str],
    platform: str,
    people: Sequence[str],
    banned: Sequence[str],
) -> str:
    """Return *text* reworded, or as it is if the new text could spoil a gold answer."""
    reworded = ctx.paraphraser.reword(text, keep=keep, style=STYLES[platform], seed=ctx.seed)
    return reworded if usable(reworded, text, people, banned) else text


# the probes


def _probe(instance: str, number: int, category: str, one: _Placed) -> Probe:
    source = one.source
    kind: AnswerKind = "short"
    if category == "who":
        gold = [one.speaker, first_name(one.speaker)]
    elif category == "where":
        gold = [source.channel, PLACES_IN_FULL[source.platform].format(source.channel)]
    else:
        kind = "date"
        gold = [full_date(source.day), source.day.isoformat()]
    return Probe(
        probe_id=f"{instance}-q{number:02d}",
        instance_id=instance,
        question=QUESTIONS[category].format(claim=one.fact.claim),
        gold_answers=gold,
        answer_kind=kind,
        category=category,
        trust_tags=["provenance"],
        evidence_source_ids=[source.raw_id],
    )


# the texts: questions and frames

QUESTIONS = {
    "who": "Who told me that {claim}?",
    "where": "Where did I learn that {claim}?",
    "when": "On what date did I learn that {claim}?",
}
PLACES_IN_FULL = {
    "meeting": 'the meeting "{}"',
    "email": 'the email with the subject "{}"',
    "chat": "the chat channel #{}",
}
STYLES = {
    "meeting": "one person speaking in a work meeting, on one line",
    "email": "a paragraph in an email between colleagues, on one line",
    "chat": "a chat message between colleagues, on one line",
}

# the texts: names. No list shares one with another, or with the names in `memh.gen.corpus`.

OUTSIDERS = (
    *("Dana Whitcombe", "Martin Oyelaran", "Stella Kwan", "Philippa Drexler"),
    *("Ruben Alvarado", "Harriet Boyle", "Simon Thackeray", "Mireille Aubert"),
    *("Edwin Sandoval", "Paula Rinaldi", "Gordon McAllister", "Yvette Lacroix"),
    *("Dennis Hartmann", "Anneke Visser", "Leonard Pryce", "Corinne Maddox"),
    *("Walter Nyberg", "Josephine Tran", "Raymond Ferreira", "Bettina Kruger"),
    *("Alistair Munro", "Teresa Galindo", "Clifford Osei", "Monique Desmarais"),
)
VENDORS = (
    *("Brightwell", "Corvane", "Delmora", "Fennick", "Holloway", "Kestner", "Lumeno"),
    *("Northgate", "Orbello", "Paxwell", "Quillon", "Redmayne", "Silverline", "Veltman"),
)
CUSTOMERS = (
    *("Aldercrest", "Bluefin Foods", "Carrow Mills", "Dunmore Dairy", "Eastvale Clinics"),
    *("Fairholt", "Greenbank", "Inverlea", "Kingsmead Hotels", "Marlow Freight", "Norbeck"),
    *("Penrose Labs", "Rookwood", "Stanmore Rail", "Tidewell", "Wexcombe"),
)
SUPPLIERS = (
    *("Maple & Finch", "Tessaro", "Oakridge Supplies", "Brindle & Co", "Hartwick"),
    *("Bellamy Trading", "Ravensworth", "Stokely Brothers", "Ambergate", "Thornbury"),
)
CITIES = (
    *("Antwerp", "Bologna", "Bristol", "Cork", "Dresden", "Gdansk", "Ghent", "Girona"),
    *("Graz", "Leipzig", "Lyon", "Malmo", "Porto", "Rotterdam", "Salzburg", "Seville"),
    *("Tallinn", "Trieste", "Utrecht", "Zagreb"),
)

# the texts: facts

_PERSON = _OneOf(OUTSIDERS)
_CITY = _OneOf(CITIES)
_DAY = _LaterDay()

# A statement and its decoy have to read well in either order. So a decoy does not presume that the
# value is known or still open, and a statement not that its subject is new or was mentioned before.
KINDS = (
    _Kind(
        ("{project} licence renewal", "{vendor} licence renewal"),
        _Number(12_000, 96_000, 100, "{:,} euros"),
        "Going by the quote I got, the {subject} will cost {value}.",
        "I am comparing the terms of the {subject} with the ones from last year.",
        "the {subject} will cost {value}",
    ),
    _Kind(
        ("{customer} contract", "{customer} framework agreement"),
        _Number(60_000, 480_000, 500, "{:,} euros"),
        "According to the commercial team, the {subject} is worth {value} a year.",
        "Someone filed the {subject} under the wrong letter, and I have put that right.",
        "the {subject} is worth {value} a year",
    ),
    _Kind(
        ("{project} budget", "{project} travel budget"),
        _Number(15_000, 240_000, 500, "{:,} euros"),
        "Finance has signed the papers, so the {subject} is set at {value}.",
        "I need to sort the lines of the {subject} so that they match the new template.",
        "the {subject} is set at {value}",
    ),
    _Kind(
        ("{customer} volume discount", "{customer} renewal discount"),
        _Number(11, 34, 1, "{} percent"),
        "The customer has agreed in writing: the {subject} will be {value}.",
        "Sales wants me to explain how the {subject} is shown on the invoice.",
        "the {subject} will be {value}",
    ),
    _Kind(
        ("outstanding {customer} invoice", "disputed {customer} invoice"),
        _Number(3_150, 58_000, 10, "{:,} euros"),
        "I checked with accounting, and the {subject} is for {value}.",
        "The {subject} went to an old postal address, so I sent a copy to the right one.",
        "the {subject} is for {value}",
    ),
    _Kind(
        ("{project} go-live", "{project} launch"),
        _DAY,
        "The {subject} is on {value}, going by the plan of the steering group.",
        "I am putting together a checklist for the {subject} and will share a draft.",
        "the {subject} is on {value}",
    ),
    _Kind(
        ("{customer} site visit", "{customer} factory tour"),
        _DAY,
        "The invitation from the customer says that the {subject} will take place on {value}.",
        "I am sorting out badges and parking for the {subject} with reception.",
        "the {subject} will take place on {value}",
    ),
    _Kind(
        ("{project} security audit", "{project} accessibility audit"),
        _DAY,
        "I had a message from the auditors that the {subject} starts on {value}.",
        "I am collecting the documents that we have to hand over for the {subject}.",
        "the {subject} starts on {value}",
    ),
    _Kind(
        ("{customer} tender", "{project} grant application"),
        _DAY,
        "Please mark your calendars: the {subject} has to be submitted by {value}.",
        "I have an outline of the {subject} and would welcome comments on the structure.",
        "the {subject} has to be submitted by {value}",
    ),
    _Kind(
        ("{vendor} hosting contract", "{vendor} cleaning contract"),
        _DAY,
        "According to the copy in our archive, the {subject} runs out on {value}.",
        "There is some odd wording on liability in the {subject} that legal should look at.",
        "the {subject} runs out on {value}",
    ),
    _Kind(
        ("old {project} server", "old {project} wiki"),
        _DAY,
        "Infrastructure let me know that the {subject} will be switched off on {value}.",
        "I came across some useful diagrams on the {subject} and showed them to the interns.",
        "the {subject} will be switched off on {value}",
    ),
    _Kind(
        ("{project} code freeze", "{project} content freeze"),
        _DAY,
        "The {subject} begins on {value}, so please plan your work around it.",
        "I started a short list of exceptions for the {subject}, and it is in the wiki.",
        "the {subject} begins on {value}",
    ),
    _Kind(
        ("{customer} pilot devices", "new meeting room screens", "replacement laptops"),
        _DAY,
        "The {subject} will arrive on {value}, according to the courier.",
        "I cleared some space in the storage room for the {subject}.",
        "the {subject} will arrive on {value}",
    ),
    _Kind(
        (
            *("new data engineer", "new office manager", "new finance lead"),
            *("new support team lead", "new product designer", "new legal counsel"),
        ),
        _PERSON,
        "HR showed me the signed contract: the {subject} is {value}.",
        "I am preparing the laptop and the accounts for the {subject}.",
        "the {subject} is {value}",
    ),
    _Kind(
        ("main contact at {customer}", "account manager at {vendor}"),
        _PERSON,
        "Going by the list on their website, the {subject} is {value}.",
        "I have a call with the {subject} to go through our open points.",
        "the {subject} is {value}",
    ),
    _Kind(
        ("{project} training day", "first aid course", "negotiation workshop"),
        _PERSON,
        "I spoke to the organisers, and the {subject} will be led by {value}.",
        "There are a few free places on the {subject} if anyone wants to join.",
        "the {subject} will be led by {value}",
    ),
    _Kind(
        ("keynote at the {customer} summit", "closing talk at the {customer} forum"),
        _PERSON,
        "According to the printed programme, the {subject} will be given by {value}.",
        "I would like us to sit together for the {subject}, so I am blocking some seats.",
        "the {subject} will be given by {value}",
    ),
    _Kind(
        ("external reviewer for {project}", "outside consultant for {project}"),
        _PERSON,
        "I have the signed agreement here: the {subject} will be {value}.",
        "I drafted a short briefing with background reading for the {subject}.",
        "the {subject} will be {value}",
    ),
    _Kind(
        ("team offsite", "department summer party", "{project} kickoff workshop"),
        _CITY,
        "The rooms are booked, and the {subject} will be held in {value}.",
        "I am collecting dietary requirements for the {subject}.",
        "the {subject} will be held in {value}",
    ),
    _Kind(
        ("{project} customer data", "{project} archive"),
        _CITY,
        "Legal has approved the location, and the {subject} will be hosted in {value}.",
        "I want to test how long it takes to restore the {subject} from a backup.",
        "the {subject} will be hosted in {value}",
    ),
    _Kind(
        ("{project} importer", "{project} rewrite", "{project} command line tool"),
        _OneOf(("Kotlin", "Elixir", "Rust", "TypeScript", "Scala", "Haskell", "Clojure", "Swift")),
        "I sat down with the developers, and the {subject} will be written in {value}.",
        "I sketched the module layout for the {subject} and pinned it to the wall.",
        "the {subject} will be written in {value}",
    ),
    _Kind(
        ("{project} reporting service", "{project} search index"),
        _OneOf(
            (
                *("PostgreSQL", "MariaDB", "ClickHouse", "CockroachDB"),
                *("Cassandra", "MongoDB", "Elasticsearch", "DuckDB"),
            )
        ),
        "The operations team has decided that the {subject} will run on {value}.",
        "I drew a small diagram of what talks to the {subject}, and it is in the wiki.",
        "the {subject} will run on {value}",
    ),
    _Kind(
        (
            *("monitor order", "office chair order"),
            *("trade fair banner order", "{customer} gift box order"),
        ),
        _OneOf(SUPPLIERS),
        "Procurement has compared the offers, and the {subject} goes to {value}.",
        "I need a delivery address and a cost centre for the {subject}.",
        "the {subject} goes to {value}",
    ),
    _Kind(
        ("{vendor} subscription", "{vendor} team licence"),
        _Number(65, 480, 1, "{} seats"),
        "I checked the small print, and the {subject} covers {value}.",
        "Two people told me they cannot log in with the {subject} from home.",
        "the {subject} covers {value}",
    ),
    _Kind(
        ("{customer} webinar", "{project} demo day"),
        _Number(118, 960, 1, "{} people"),
        "I counted the names on the form: {value} signed up for the {subject}.",
        "The page about the {subject} loads slowly, so I made its pictures smaller.",
        "{value} signed up for the {subject}",
    ),
    _Kind(
        ("{project} backlog", "{project} support queue"),
        _Number(112, 890, 1, "{} open tickets"),
        "I went and counted, and there are {value} in the {subject}.",
        "I gave the labels in the {subject} new colours, so they are easier to tell apart.",
        "there are {value} in the {subject}",
    ),
    _Kind(
        ("{project} nightly import", "{project} full test run"),
        _Number(94, 340, 1, "{} minutes"),
        "I sat there with a stopwatch, and the {subject} takes {value}.",
        "The log output of the {subject} is hard to read, so I am cleaning it up.",
        "the {subject} takes {value}",
    ),
    _Kind(
        ("{project} outage", "{project} network failure"),
        _Number(23, 88, 1, "{} minutes"),
        "The {subject} lasted {value}, if you go by the incident report.",
        "I am collecting what we learned from the {subject} on one page.",
        "the {subject} lasted {value}",
    ),
    _Kind(
        ("{project} login problems", "{project} sync errors", "{project} payment errors"),
        _OneOf(
            (
                *("an expired certificate", "a full disk", "a wrong firewall rule"),
                *("a broken network switch", "a faulty DNS entry", "a duplicate cron job"),
                *("a missing database index", "a clock that ran ahead"),
            )
        ),
        "The log files show that the {subject} were caused by {value}.",
        "A customer sent me two screenshots of the {subject}, and I put them in the ticket.",
        "the {subject} were caused by {value}",
    ),
    _Kind(
        ("{customer} demo", "{project} handover session", "panel interview"),
        _Number(204, 489, 1, "room B-{}"),
        "The {subject} will be in {value}, going by the room plan from facilities.",
        "I am putting everything we need for the {subject} in the shared folder.",
        "the {subject} will be in {value}",
    ),
    _Kind(
        ("replacement projector", "spare badge printer", "new label printer", "new coffee grinder"),
        _Number(4_103, 9_897, 1, "PO-{}"),
        "Going by the order form, the {subject} was ordered under {value}.",
        "Reception will ring me as soon as someone delivers the {subject}.",
        "the {subject} was ordered under {value}",
    ),
    _Kind(
        ("referral bonus", "home office allowance", "yearly training allowance"),
        _Number(350, 2_450, 50, "{:,} euros"),
        "The policy page from HR says that the {subject} is {value}.",
        "The form for the {subject} is well hidden, so I asked for a link on the front page.",
        "the {subject} is {value}",
    ),
    _Kind(
        ("{vendor} maintenance agreement", "{vendor} leasing agreement"),
        _Number(45, 175, 5, "{} days"),
        "The {subject} has a notice period of {value}; it is in the small print.",
        "The scan of the {subject} in our files is missing its last page.",
        "the {subject} has a notice period of {value}",
    ),
    _Kind(
        ("{project} user survey", "{customer} feedback survey"),
        _Number(31, 87, 1, "{} percent"),
        "I did the sums, and the {subject} had a response rate of {value}.",
        "Some of the free-text answers in the {subject} are worth reading out in full.",
        "the {subject} had a response rate of {value}",
    ),
    _Kind(
        ("{project} starter plan", "{project} team plan"),
        _Number(19, 149, 1, "{} euros a month"),
        "The price list is approved, and the {subject} will cost {value}.",
        "I am rewriting the help page for the {subject} so that it gets to the point.",
        "the {subject} will cost {value}",
    ),
    _Kind(
        ("{project} mobile app", "{project} customer portal"),
        _OneOf(
            (
                *("Waypoint", "Pocketbook", "Tandem", "Clearview", "Stepstone"),
                *("Sundial", "Paperboat", "Copperleaf", "Signpost", "Bluebird"),
            )
        ),
        "Marketing has chosen a name, and the {subject} will be called {value}.",
        "Some icons in the {subject} look blurry on older phones, so I opened a ticket.",
        "the {subject} will be called {value}",
    ),
    _Kind(
        ("{customer} gift packaging", "trade fair stand", "new staff hoodie"),
        _OneOf(
            (
                *("dark teal", "burnt orange", "mustard yellow", "forest green"),
                *("slate blue", "plum purple", "brick red", "charcoal grey"),
            )
        ),
        "Going by the approved design, the {subject} will be {value}.",
        "I asked the supplier for the exact measurements of the {subject}.",
        "the {subject} will be {value}",
    ),
    _Kind(
        ("{project} pilot", "{project} closed beta"),
        _Number(110, 780, 5, "{} users"),
        "The test plan says that the {subject} will run with {value}.",
        "I set up a feedback form for the {subject} and need someone to try it out.",
        "the {subject} will run with {value}",
    ),
    _Kind(
        ("{project} upload limit", "{project} attachment limit"),
        _Number(120, 950, 10, "{} megabytes"),
        "I checked the settings, and the {subject} is {value}.",
        "The message people get at the {subject} is confusing, so I suggested a clearer one.",
        "the {subject} is {value}",
    ),
    _Kind(
        ("{project} access logs", "{project} call recordings"),
        _Number(35, 400, 1, "{} days"),
        "According to the data protection officer, the {subject} are kept for {value}.",
        "I moved the {subject} to another folder, so old links will no longer work.",
        "the {subject} are kept for {value}",
    ),
    _Kind(
        ("{customer} satisfaction score", "{project} usability score"),
        _Number(41, 96, 1, "{} points"),
        "I added up the answers, and the {subject} came in at {value}.",
        "I want to show on one slide how the {subject} is worked out.",
        "the {subject} came in at {value}",
    ),
    _Kind(
        ("{customer} warehouse", "{customer} distribution centre"),
        _Number(1_210, 8_990, 10, "{:,} pallets"),
        "The {subject} holds {value}. I have the figure from their logistics team.",
        "Our map of the {subject} is an old one, so please do not print it.",
        "the {subject} holds {value}",
    ),
    _Kind(
        ("{project} brochure", "{customer} case study"),
        _Number(1_250, 9_750, 50, "{:,} copies"),
        "I signed the order for the printers, and the {subject} has a print run of {value}.",
        "The cover photo of the {subject} was taken on our roof, if anyone wonders.",
        "the {subject} has a print run of {value}",
    ),
)

# the texts: ordinary work talk. A note is one thing that somebody passes on, as a fact is.

NOTES = (
    "The big copier by the stairs is jammed again; the technician comes on {day}.",
    "I moved our notes on {project} into the new folder structure, {many} pages in all.",
    "The fire drill is on {day} at {time}, so do not plan any calls around then.",
    "I closed {n} old pull requests that nobody had touched since last year.",
    "{other} asked me to pass on that the expense forms need a receipt for every line.",
    "The heating in {room} is stuck on high, so bring a T-shirt if you meet in there.",
    "I finished the first pass over the {project} help texts and rewrote {n} of them.",
    "The lift will be out of order on {day} until about {time}.",
    "I spent most of yesterday on the {project} dashboard and it loads faster now.",
    "We have {n} applications for the internship so far, and most of them look decent.",
    "The canteen is trying out a new menu from {day}, with a second vegetarian dish.",
    "I put the photos from the volunteering day in the shared album, {many} of them.",
    "{other} found a way to export the calendar, and there is a short guide in the wiki.",
    "The guest wifi password changes on {day}; it will be on the board at reception.",
    "I tidied up the labels on the {project} board and merged {n} that meant the same.",
    "Somebody left a grey umbrella and a phone charger in {room} after the last session.",
    "I am halfway through the accessibility fixes, with {n} screens left to check.",
    "The bike cellar gets a new lock on {day}, and the old keys will stop working.",
    "I wrote up how we name our branches, since {n} different styles were in use.",
    "The {project} style guide has a new section on error messages.",
    "Reception asks us to register visitors by {time} on the day before they come.",
    "I went through the {project} translations and flagged {many} strings that are too long.",
    "The window cleaners are here on {day}, so please clear the sills before you leave.",
    "{other} is collecting ideas for the next lunch talk and has {n} so far.",
    "I turned off the {project} test alerts for the weekend, they were firing every hour.",
    "The parking spaces by the entrance are closed on {day} because of the tree work.",
    "I updated the org chart on the intranet, it still listed {n} people who have left.",
    "The dishwasher on our floor works again, it only needed a new filter.",
    "The {project} glossary has grown to {many} terms, and I would like to trim it.",
    "I changed the reminder for timesheets to {day} at {time}, which suits more people.",
    "{room} has a new whiteboard, and the old one is up for grabs.",
    "I tried the new headset for a week, and the noise cancelling is worth it.",
    "I sorted the {project} screenshots by release, so they should be easier to find.",
    "The language course has {n} people in it now and meets on {day} at lunchtime.",
    "I cut the {project} onboarding guide down from {many} pages to something readable.",
    "The plants in {room} are being watered by three people, which is two too many.",
    "I had a look at our bookmarks page and {n} of the links were dead.",
    "The post room now closes an hour earlier, so drop off parcels before four.",
    "I archived {many} channels that had been silent for a year.",
    "The {project} demo account was locked again, and I reset it.",
    "{other} is swapping the support rota for next week, so check your shifts.",
    "I counted the spare keyboards in the cupboard, and we have {n} left.",
    "The running group meets on {day} after work by the main door.",
    "I reworded the {project} release notes, because the old draft was full of jargon.",
    "The projector in {room} only works if you plug in the cable before you switch it on.",
    "I added {n} questions to the {project} FAQ that keep coming up on the phone.",
    "The recycling bins have moved to the back of the kitchen.",
    "I am trying to keep {day} free of meetings, so please check with me first.",
    "The intranet search finds PDFs again, after {n} weeks without.",
    "I set up a shared calendar for {project}, and everyone should have the invitation.",
    "{other} has the key to the archive room this week.",
    "The big table in {room} wobbles, and I have reported it to the caretaker.",
    "I read through the {project} interview notes, and the same {n} themes come up.",
    "The newsletter goes out on {day}; send me anything you want in it before {time}.",
    "I replaced the batteries in the presenter, so that should be the end of that.",
    "I gave the {project} folder a readme that says what is where.",
    "The numbers are in, and we saved {many} kilos of paper last month.",
    "Going by the sign on the door, {room} is the quiet room.",
    "I got the figure from reception: {many} visitors came through the door last week.",
    "According to the print shop, the {project} stickers will be round.",
    "The draw is done, and {other} has won the big plant from the entrance hall.",
    "The cleaning plan has changed, and {room} is now done on {day}.",
    "Good news from the post room: parcels are brought up to our floor twice a day now.",
    "The bill for the pizza evening came to {many} euros, and I have handed it in.",
    "I checked with the caretaker, and the noise in the ceiling was only a loose pipe.",
    "The photographer wrote back, and the prints for the hallway will be here on {day}.",
    "The jury has decided, and the prize for the best desk plant goes to {other}.",
    "I looked it up, and we have used the same ticket labels for {n} years.",
    "According to the library, we can borrow books for {many} days at a time.",
    "Going by the survey at reception, {n} of us come by bike and the rest by train.",
)

# The letter in front is the speaker.
MEETING_THREADS = (
    (
        "a: Can we go through the {project} board quickly?",
        "b: Sure. {n} cards moved since last time, and two are waiting for a review.",
        "a: I can take one of those.",
    ),
    (
        "a: I have not managed to look at the wireframes yet, sorry.",
        "b: No rush, {day} is early enough.",
    ),
    (
        "a: How did the usability sessions go?",
        "b: Better than I feared. People got lost on the second screen, but not on the first.",
        "c: That matches what we hear on the phone.",
    ),
    (
        "a: Who is taking notes today?",
        "b: I did it last time, so somebody else, please.",
        "c: Fine, I will do it.",
    ),
    (
        "a: The flaky test in {project} failed again this morning.",
        "b: Is it still the one that depends on the time zone?",
        "a: Yes. I will fix it properly instead of rerunning it every time.",
    ),
    (
        "a: I would like to stop sending the status report as a slide deck.",
        "b: Please. Nobody reads past the second slide.",
        "a: Then I will try half a page of text next week.",
    ),
    (
        "a: {b}, did you get the access you were waiting for?",
        "b: Half of it. I can read the {project} folder, but I cannot write to it.",
        "a: Send me the ticket and I will chase it.",
    ),
    (
        "a: Can everyone see my screen?",
        "b: We see your calendar, not the document.",
        "a: Sorry, wrong window. Now it should be right.",
    ),
    (
        "a: We keep getting the same question about exporting to a spreadsheet.",
        "b: How often?",
        "a: {n} times this week alone.",
        "c: Then it belongs on the first page of the help section.",
    ),
    (
        "a: I would like a second pair of eyes on the {project} diagram.",
        "b: I have time on {day}, around {time}.",
        "a: Perfect, I will send you an invitation.",
    ),
    (
        "a: Are we happy with the new review checklist?",
        "b: It is too long. I skip the last part, to be honest.",
        "c: Same here. Let us cut it to what we really check.",
    ),
    (
        "a: {other} is asking whether we still need the daily export.",
        "b: I do not use it.",
        "c: Neither do I, but let me ask the analysts before we stop it.",
    ),
    (
        "a: The sound in this room is terrible.",
        "b: Try {room} next time, the microphone there is much better.",
    ),
    (
        "a: What is left on {project} for this week?",
        "b: The empty states and the loading spinner. Small things, really.",
        "a: Small things take the longest.",
    ),
    (
        "a: I shadowed the support desk on {day}.",
        "b: And, what did you learn?",
        "a: That our error messages are written for us and not for the people who get them.",
    ),
    (
        "a: Can we agree on where drafts live? I found three versions of the same page.",
        "b: The shared drive, and nowhere else.",
        "c: Agreed. I will delete my copies.",
    ),
    (
        "a: {b}, you wanted to say something about the rota.",
        "b: Only that I would like to swap my early shift on {day}.",
        "c: I can take it.",
    ),
    (
        "a: The new intern starts with us next week. Who has time for lunch on the first day?",
        "b: I do.",
        "c: Me too, if we do not go too early.",
    ),
    (
        "a: I tried to follow our own setup guide on a clean machine.",
        "b: How far did you get?",
        "a: Step {n}. After that it assumes things that nobody has told you.",
    ),
    (
        "a: Is anybody against moving this meeting back by a quarter of an hour?",
        "b: Not me.",
        "c: It would even help me, I come straight from another call.",
    ),
    (
        "a: The {project} mock-ups have two different shades of the same button.",
        "b: That is my fault, I copied an old file.",
        "a: No harm done, just pick one.",
    ),
    (
        "a: We said we would look at old tickets together.",
        "b: Let us do ten minutes at the end of each week instead of one long session.",
        "a: I like that better.",
    ),
    (
        "a: How are we doing with the {project} documentation?",
        "b: The reference part is fine. The introduction still reads like a list.",
        "c: I can have a go at the introduction.",
    ),
    (
        "a: I got feedback that our replies sound rather stiff.",
        "b: I noticed that too. We could collect a few good examples.",
        "a: I will start a page for that.",
    ),
    (
        "a: Did the workaround for the slow page help?",
        "b: A bit. It is bearable now, but I would not call it fast.",
    ),
    (
        "a: Who can stand in for {other} at the {project} call on {day}?",
        "b: I can, if someone gives me the short version before that.",
        "a: I will ring you in the morning.",
    ),
    (
        "a: I would like to try working in pairs on the tricky parts of {project}.",
        "b: Count me in. It worked well last time.",
        "c: As long as it is not the whole day.",
    ),
    (
        "a: The agenda says decision log. What was that about?",
        "b: We keep asking each other why we did something. I want it written down.",
        "c: Two sentences for each decision would be enough for me.",
    ),
    (
        "a: We have {n} open comments on the {project} concept.",
        "b: Most of them are about commas.",
        "a: Then let us settle the three that are not.",
    ),
    (
        "a: Did anyone read the article that {other} sent around?",
        "b: I skimmed it. The part on small batches was good.",
        "c: It is still open in one of my {many} tabs.",
    ),
    (
        "a: I am a bit behind this week, the move of my desk took longer than planned.",
        "b: Do you need a hand with anything?",
        "a: If you could answer the two mails about {project}, that would help a lot.",
    ),
    (
        "a: Our shared inbox is overflowing.",
        "b: Half of it is newsletters. I can unsubscribe us.",
        "c: Please leave the one about browser updates.",
    ),
    (
        "a: Can we look at the chart again? The left axis does not start at zero.",
        "b: Oh, you are right. It makes the change look much bigger.",
        "a: I would rather show it honestly.",
    ),
    (
        "a: Is the {project} test environment free on {day}?",
        "b: From noon on, yes.",
        "a: Good, then I will take it for the afternoon.",
    ),
    (
        "a: What do we do with the feedback cards from the open day?",
        "b: I typed them up. Mostly friendly, and a few good complaints.",
        "c: The complaints are what I would like to see.",
    ),
    (
        "a: I would like to hear what slowed us down last week.",
        "b: Waiting for reviews, for me.",
        "c: Too many small interruptions, I had {n} on one morning.",
    ),
    (
        "a: Shall we keep the camera rule for remote days?",
        "b: I would make it optional.",
        "c: Optional is fine with me.",
    ),
    (
        "a: The {project} search field ignores accents.",
        "b: On purpose?",
        "a: No, nobody thought of it. I will write it up.",
    ),
)

CHAT_THREADS = (
    (
        "a: is the build slow for anyone else today?",
        "b: yes, been waiting for a while now",
        "a: ok, then it is not my laptop",
    ),
    (
        "a: Does anyone have the link to the {project} board?",
        "b: It is pinned at the top of the channel.",
        "a: Found it, thanks!",
    ),
    (
        "a: Lunch together on {day}?",
        "b: I'm in.",
        "c: Me too, if my call ends in time.",
    ),
    (
        "a: {b}, could you have a look at my change to the {project} readme?",
        "b: Sure, after this meeting.",
        "b: Done, left two small comments.",
    ),
    (
        "a: Has someone taken the adapter from {room}?",
        "b: Guilty. Bringing it back now.",
    ),
    (
        "a: VPN keeps dropping for me, anyone else?",
        "b: Only when I'm on the train.",
        "c: Restarting the client helped me yesterday.",
    ),
    (
        "a: Who knows how to cancel a room booking? I have {room} twice on {day}.",
        "b: Open it in the calendar and remove the room, not the meeting.",
        "a: That worked.",
    ),
    (
        "a: The {project} staging page shows a blank screen.",
        "b: Try a hard refresh, I deployed a minute ago.",
        "a: Yep, fine now.",
    ),
    (
        "a: There's cake in the kitchen, first come first served.",
        "b: On my way!",
        "c: Please save me a slice, I'm at the other end of the building.",
    ),
    (
        "a: What was the shortcut for a new comment again?",
        "b: Ctrl, Alt and M.",
    ),
    (
        "a: My train is stuck, I'll be about {n} minutes late.",
        "b: No problem, we'll start with the small points.",
    ),
    (
        "a: Is {other} around today?",
        "b: Saw them near {room} earlier.",
        "a: Thanks, I'll walk over.",
    ),
    (
        "a: I can't open the {project} spreadsheet, it says locked.",
        "b: That was me, sorry, closed it.",
        "a: Works now.",
    ),
    (
        "a: Should the button say Save or Apply?",
        "b: Save.",
        "c: Save. Nobody knows what Apply does.",
    ),
    (
        "a: Could someone test the {project} form in an old browser for me?",
        "b: I still have one on the spare laptop, give me a moment.",
        "b: Looks fine, only the date field is a bit narrow.",
    ),
    (
        "a: Reminder that timesheets are due on {day}.",
        "b: Every week it comes as a surprise.",
    ),
    (
        "a: Which template do we use for meeting notes these days?",
        "b: The short one, in the {project} folder.",
        "c: The long one should really be deleted.",
    ),
    (
        "a: Anyone up for a short walk?",
        "b: Yes please, I've been sitting far too long.",
    ),
    (
        "a: I think I broke the filter on the {project} page.",
        "b: What happens?",
        "a: It shows everything, whatever I pick. Rolling back.",
    ),
    (
        "a: {b}, are you joining the {project} call?",
        "b: Yes, two minutes.",
    ),
    (
        "a: Do we write headings with capital letters or without?",
        "b: Without, only the first word gets one.",
        "a: Good to have that settled.",
    ),
    (
        "a: The printer wants a code from me?",
        "b: Same as your door code.",
        "a: Ah, of course.",
    ),
    (
        "a: Quick poll: {project} catch-up on {day} or skip it this week?",
        "b: Skip.",
        "c: Skip, and we write updates in here instead.",
    ),
    (
        "a: Whoever fixed the search on the intranet: thank you!",
        "b: That was {other}, I'll pass it on.",
    ),
    (
        "a: I have {n} browser tabs open just for {project}.",
        "b: Only {n}? Amateur.",
    ),
    (
        "a: Can I delete the branch called test-two?",
        "b: Not mine.",
        "c: Mine, and yes, go ahead.",
    ),
    (
        "a: Is there a trick to get the blinds in {room} down?",
        "b: Pull hard, then let go quickly.",
        "a: That sounds like how they broke last time.",
    ),
    (
        "a: Somebody is double-booked in {room} right now.",
        "b: We're nearly done, two more minutes.",
    ),
    (
        "a: Do we have a nicer picture for the {project} page? This one is pixelated.",
        "b: I'll look through the ones from last year.",
        "a: Great, no hurry.",
    ),
    (
        "a: Can you all hear the drilling too?",
        "b: Since I came in. Headphones on.",
        "c: They said it would be over by {day}.",
    ),
    (
        "a: Where do I report a broken chair?",
        "b: There's a form on the intranet under Building.",
        "a: Thank you, my back says thanks too.",
    ),
    (
        "a: I'm writing the {project} update, anything I should mention?",
        "b: The new loading screen maybe, people liked it.",
        "a: Good point, added.",
    ),
)

# A subject and the main paragraph.
EMAILS = (
    (
        "Desk move on {day}",
        "The desks by the window will be moved on {day}. Please pack your things into the boxes "
        "in the corridor and put your name on them. The rest will be done by {time}.",
    ),
    (
        "Notes from the {project} walkthrough",
        "Thanks for joining the walkthrough. We went through {n} screens and most of them can stay "
        "as they are. The filter and the empty page need another round, and I will take those two.",
    ),
    (
        "Support rota for next week",
        "Here is the rota for next week. I tried to respect everyone's wishes, but {day} was "
        "tricky. If it does not work for you, please find somebody to swap with and tell me.",
    ),
    (
        "Feedback on the {project} concept",
        "I read the concept on the train and like the direction. The middle part repeats itself, "
        "and I left {n} comments in the margin. None of them needs an answer today.",
    ),
    (
        "Lunch talk on {day}",
        "{other} will show us how the new note-taking tool works, on {day} at noon in {room}. "
        "Bring your lunch. There will be time for questions at the end.",
    ),
    (
        "Tidying up the shared drive",
        "I would like to clear out the shared drive this month. There are {many} folders at the "
        "top level, and I could not say what half of them are for. Please mark what you need.",
    ),
    (
        "{project} screenshots",
        "I collected the current screenshots in one place. Some still show the old menu, and I "
        "will replace those next. If you spot others that are out of date, tell me.",
    ),
    (
        "Kitchen rules, again",
        "I do not enjoy writing this mail, but the kitchen was in a sorry state on {day}. Please "
        "put your cups in the dishwasher and throw away what is no longer yours.",
    ),
    (
        "Questions about the {project} help pages",
        "While I was editing the help pages, a few things were unclear to me. Do we say sign in or "
        "log in? And do we still describe the old menu? I have {n} questions like these.",
    ),
    (
        "Agenda for {day}",
        "I would like to keep it short on {day}. First the open reviews, then the {project} board, "
        "then whatever you bring. If there is nothing else, we finish early.",
    ),
    (
        "Welcome lunch for the interns",
        "Our two interns have settled in and I would like to take them out for lunch on {day}. We "
        "meet at the main door at noon. Tell me if you are coming so that I can book a table.",
    ),
    (
        "Slow laptop",
        "My laptop takes {n} minutes to start in the morning, and the helpdesk wants to have it "
        "for a day. I will be on a loan device on {day}, so please send files as links.",
    ),
    (
        "Proposal for shorter meetings",
        "I looked at my calendar and was shocked. Could we try 25 minutes instead of 30, and leave "
        "out the round where everyone reads their tasks aloud? I would start with {project}.",
    ),
    (
        "Reading list",
        "Several of you asked for the reading list from the last lunch talk. I put it in the wiki, "
        "with a line on each text. The one on writing good questions is my favourite.",
    ),
    (
        "{project} colours on the projector",
        "The light grey in our charts cannot be seen on the projector in {room}. I tried a darker "
        "one and it is much better. I will change the template unless somebody objects.",
    ),
    (
        "Lost property",
        "Reception has a box with things that were left in our rooms: a scarf, two water bottles, "
        "a pair of glasses and {n} pens. Whatever is not picked up by {day} goes to charity.",
    ),
    (
        "How we write tickets",
        "I went through {many} tickets and could not tell what was wanted in most of them. Could "
        "we agree on one sentence for the problem and one for what done looks like?",
    ),
    (
        "Thank you for {day}",
        "I wanted to say thank you for the help on {day}. Without you I would have been in {room} "
        "until late at night. I owe you all a coffee.",
    ),
    (
        "Photos for the team page",
        "The photographer comes on {day} and will be in {room} from {time}. It takes five minutes "
        "for each person. If you like your old photo, you do not have to do anything.",
    ),
    (
        "Draft of the {project} update",
        "Attached is a draft of the monthly update. I kept it to one page and left out everything "
        "that only we find exciting. Please read it for mistakes, not for style.",
    ),
    (
        "Out of office on {day}",
        "I am away on {day} and back the day after. {other} knows where we are with {project} and "
        "can answer most things. For anything else, it can probably wait a day.",
    ),
    (
        "Review of the onboarding checklist",
        "I asked the last three people who joined what was missing from the checklist. All of them "
        "named the door code and the lunch arrangements. I added both and removed {n} old points.",
    ),
    (
        "Typos on the {project} page",
        "A reader sent us a very polite list of typos. There are {n} of them, and one has been "
        "there for years. I fixed them all this morning and thanked her.",
    ),
    (
        "Quiet hours",
        "Could we try quiet hours in the morning, with no calls before eleven? Two other teams do "
        "it and swear by it. I suggest that we test it for a month and then decide.",
    ),
    (
        "Summary of the support calls",
        "I listened to {n} support calls this week. Most people only want to know where to click. "
        "I wrote down the exact words they use, because they are not the words we use.",
    ),
    (
        "Booking {room}",
        "It seems that {room} is always booked and always empty. If you no longer need your weekly "
        "slot, please give it back. I released two of mine today.",
    ),
    (
        "{project} test accounts",
        "I cleaned up the test accounts and kept {n}. The names now say what each of them is for. "
        "If one that you used is missing, tell me and I will set it up again.",
    ),
    (
        "Carpool from the station",
        "The bus line is closed until {day}, so a few of us are sharing cars from the station. The "
        "meeting point is the bakery, a little before eight. There is a list in the kitchen.",
    ),
    (
        "Making the {project} form shorter",
        "Our form asks for {n} things, and we use perhaps half of them. I would like to drop the "
        "fax number, the second address line and the title. Does anybody need them?",
    ),
    (
        "Ergonomics visit",
        "Somebody from occupational health comes by on {day} to look at our chairs and screens. "
        "She starts at {time} and spends a few minutes at each desk. It is voluntary.",
    ),
    (
        "Old equipment to give away",
        "We have some old equipment to give away: two monitors, a docking station and a box of "
        "cables. Everything is in {room}. What is left on {day} will be recycled.",
    ),
    (
        "Working from another office",
        "I will work from the other office on {day}. I can be reached as usual, except on the way "
        "there. If you want me to bring something along, let me know before {time}.",
    ),
    (
        "Better names for our dashboards",
        "We have three dashboards called Overview. I suggest that we name them after the question "
        "they answer. For {project} that would be: how many people came back this week?",
    ),
    (
        "Volunteers for the open day",
        "I am looking for {n} volunteers for the open day. The work is mostly showing people "
        "around and pointing them to the coffee. {other} has done it before and enjoyed it.",
    ),
    (
        "Keyboard shortcuts in {project}",
        "I made a one-page overview of the keyboard shortcuts, since nobody seemed to know them "
        "all. My favourite is the one that jumps to the last edit. Print it if you like.",
    ),
    (
        "Minutes from last time",
        "Sorry that the minutes are late. The short version is that we go on as planned and look "
        "at the {project} wording again on {day}. Corrections are welcome.",
    ),
    (
        "A book swap in the kitchen",
        "{other} suggested that we swap books we have finished. Bring one or two by {day} and put "
        "them on the shelf next to the fridge. A note on why you liked it would be nice.",
    ),
    (
        "Checking links before we publish",
        "We published a page with broken links again. I found a small tool that checks them, and "
        "it takes less than a minute. I ran it on {project} and it found {n}.",
    ),
    (
        "Noise in the corridor",
        "The builders told me that the noise in the corridor will go on until {day}. They stop "
        "over lunch. If you have an important call, {room} is the quietest place.",
    ),
    (
        "What I am working on",
        "A quick overview, as I have been hard to reach. I am in the middle of the {project} texts "
        "and expect to be through by {day}. After that I will catch up on reviews.",
    ),
)

OPENINGS = (
    "Good to see everyone. Shall we start?",
    "I think we are complete, so let us get going.",
    "Hello all. I have a hard stop at the end, so let us be quick.",
    "Can everybody hear me? Good, then let us begin.",
    "Thanks for making the time. There is no fixed agenda today.",
    "Right, let us start. I have a couple of points, and you surely have some too.",
    "Hi everyone. Let us just go around and see what there is.",
    "Sorry for the late start, the last call ran over.",
    "Let us begin, the others can catch up from the notes.",
    "Hello. Coffee is on the table, so let us dive in.",
)
# These have to fit a fact, a decoy and a note alike.
REPLIES = (
    "Okay, noted.",
    "Thanks for letting us know.",
    "Got it, thanks.",
    "All right.",
    "Good, thank you.",
    "Okay, that helps.",
    "Understood.",
    "Thanks, I will keep it in mind.",
    "Fair enough.",
    "Okay, thanks for the update.",
)
# These lead from any topic to any other.
BRIDGES = (
    "What else do we have?",
    "Next point, please.",
    "Good, let us move on.",
    "Who is next?",
    "Okay, what is next?",
    "Shall we go on?",
    "Does anyone have another point?",
)
MEETING_ENDS = (
    "Nothing from me this time.",
    "I have nothing to add.",
    "All quiet on my side.",
    "Nothing new here, I am still on the same tasks.",
    "I am good, thanks.",
    "No news from me, I will write if something comes up.",
    "I will skip, we are over time already.",
)
CHAT_ENDS = (
    "Catching up on this now.",
    "Just read all of this, nothing to add.",
    "Back at my desk, reading along.",
    "Thanks all.",
    "Late to the thread, but all clear.",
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


register_suite(Provenance())
