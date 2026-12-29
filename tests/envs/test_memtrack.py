"""Tests for memh.envs.memtrack: the timeline, what is shown of it and the Slack and Linear tools.

The company, its people and everything they write are made up.

The packet leaves the layout of the tool results open, so the helpers below look for messages,
tickets and channel counts wherever they are in the JSON.
"""

import json
import re
from collections.abc import Iterator, Sequence
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from memh.agent.answer import SUBMIT_ANSWER, to_answer
from memh.envs.base import Observation
from memh.envs.memtrack.env import MemtrackEnv
from memh.envs.memtrack.timeline import Event, Milestone, Scenario, parse_scenario
from memh.schema import Probe, ToolResult

AGENT = "CodeAgent"
TOOLS = {
    # name: (all arguments, required arguments)
    "list_channels": (set(), set()),
    "get_channel_messages": ({"channel", "limit"}, {"channel"}),
    "get_unread_messages": (set(), set()),
    "send_channel_message": ({"channel", "message"}, {"channel", "message"}),
    "list_tickets": ({"team", "status", "lead"}, set()),
    "get_ticket": ({"ticket_id"}, {"ticket_id"}),
    "create_ticket": (
        {"title", "description", "team", "priority"},
        {"title", "description", "team"},
    ),
    "update_ticket": ({"ticket_id", "description", "status", "priority"}, {"ticket_id"}),
    "assign_ticket": ({"ticket_id", "lead"}, {"ticket_id", "lead"}),
    "list_remote_git_repositories": (set(), set()),
}
DRAWER = "Repair the proofing drawer"
# The same title in other letters: another ticket.
DRAWER_LOWER = "repair the proofing drawer"

# The invented company


def config() -> dict[str, Any]:
    """A config as it is read from YAML. Everything with LEAK must not reach the agent."""
    return {
        "agent": {
            "name": "LEAKAGENTNAME",
            "model": "LEAKMODEL",
            "title": "LEAKTITLE",
            "max_turns": 9,
            "system_prompt": "You look after the ovens of the Crumbline bakery.",
            "tools": ["LEAKCONFIGTOOL"],
        },
        "repository": {
            "url": "http://git.invalid/LEAKREPOURL",
            "name": "LEAKREPONAME",
            "branch": "LEAKBRANCH",
            "local_name": "LEAKLOCALNAME",
        },
        "linear": {
            "users": ["LEAKUSER"],
            "teams": [
                {"name": "Dough", "members": ["mira", "tobias"]},
                {"name": "Front", "members": ["ines"]},
            ],
            "milestones": [
                {
                    "name": "Spring opening",
                    "description": "The second counter is ready",
                    "start_date": "2025-02-10",
                    "end_date": "2025-04-30",
                }
            ],
        },
        "benchmark": {
            "event_history": "LEAKHISTORYFILE.json",
            "questions": ["LEAKCONFIGQUESTION"],
            "expected_answers": ["LEAKEXPECTED"],
        },
        "evaluation": {"evaluators": ["LEAKEVALUATOR"], "llm_judge": {"model": "LEAKJUDGE"}},
    }


def event(at: str, platform: str, **data: Any) -> dict[str, Any]:
    return {
        "timestamp": at,
        "platform": platform,
        "generation_meta_data": data,
        "generation_type": "LEAKGENTYPE",
    }


def say(sender: str, message: str) -> dict[str, str]:
    return {"sender": sender, "message": message}


# The events by time: A B C D E F G H K J M, which become src-0001 to src-0011. Each event has
# its own token zq01 to zq11, so that one that shows too early is noticed.
A = event(
    "20250301T0900",
    "slack",
    channel="#ovens",
    thread=[
        say("mira", "zq01 the left oven runs cold"),
        say("tobias", "I measured 180 degrees at Zürich café"),
        say("mira", "set point is 210"),
    ],
)
B = event(
    "20250301T1000",
    "linear",
    title=DRAWER,
    description="zq02 the drawer sticks",
    team="Dough",
    lead="mira",
    priority="high",
    status="todo",
    labels=["carpentry", "safety"],
    sprint="S-42",
)
C = event(
    "20250301T1100",
    "slack",
    thread_of="20250301T1000",
    replies=[say("tobias", "zq03 I have the runners"), say("ines", "they arrive Monday")],
)
D = event(
    "20250301T1200",
    "git",
    commit_id="c0ffee91",
    author="tobias",
    message="zq04 tighten the fan bracket",
    files_changed=["oven/fan.py", "oven/bracket.py"],
    status="merged",
    pr="PR-12",
    merged_to="release",
    reviewer_note="needs a soak run",
)
E = event(
    "20250302T0700",
    "slack",
    channel="counter",
    sender="ines",
    message="zq05 the till is open",
    recipients=["mira", "ines", "tobias"],
    reactions="thumbsup",
)
F = event(
    "20250302T0800",
    "slack",
    thread_of="20250301T0900",
    conversation=[say("mira", "zq06 still cold today"), say("ines", "shall I call the fitter")],
)
# Replies to E, which is in `counter`, but names a channel of its own.
G = event(
    "20250302T0900",
    "slack",
    channel="ovens",
    thread_of="20250302T0700",
    sender="tobias",
    message="zq07 posting this here",
)
# An update of the ticket of B: the same title and only some of the fields.
H = event(
    "20250303T0900",
    "linear",
    title=DRAWER,
    status="in_progress",
    completion_notes="zq08 one runner fitted",
)
K = event(
    "20250303T1000",
    "linear",
    title=DRAWER_LOWER,
    description="zq09 the second drawer",
    team="Front",
    lead="ines",
)
J = event(
    "20250303T1100",
    "slack",
    channel="counter",
    sender="mira",
    message="zq10 closing early",
)
# Replies to F, which has no channel itself and is in that of A.
M = event(
    "20250303T1200",
    "slack",
    thread_of="20250302T0800",
    replies=[say("tobias", "zq11 the fitter came")],
)
ORDERED = [A, B, C, D, E, F, G, H, K, J, M]
FILE_ORDER = [H, A, E, J, F, B, M, C, D, G, K]
LAST = len(ORDERED)

WHEN = [
    "2025-03-01 09:00",
    "2025-03-01 10:00",
    "2025-03-01 11:00",
    "2025-03-01 12:00",
    "2025-03-02 07:00",
    "2025-03-02 08:00",
    "2025-03-02 09:00",
    "2025-03-03 09:00",
    "2025-03-03 10:00",
    "2025-03-03 11:00",
    "2025-03-03 12:00",
]

# The first word of each message, by channel, in the order in which they arrive.
OVENS = [
    "zq01",
    "I measured",
    "set point",
    "zq06",
    "shall I",
    "zq07",
    "zq11",
]
TICKETS = ["zq03", "they arrive"]
COUNTER = ["zq05", "zq10"]
# All 11 messages: A (3), C (2), E (1), F (2), G (1), J (1), M (1).
ALL = [*OVENS[:3], *TICKETS, COUNTER[0], *OVENS[3:6], COUNTER[1], OVENS[6]]


def scenario(events: Sequence[dict[str, Any]] = FILE_ORDER) -> Scenario:
    return parse_scenario(config(), deepcopy(list(events)))


def probes(count: int = 3) -> list[Probe]:
    return [
        Probe(
            probe_id=f"memtrack-zebraquill-q{n}",
            instance_id="memtrack-zebraquill",
            question=f"PENDING{n}: what did the fitter find?",
            gold_answers=[f"LEAKGOLD{n}"],
            answer_kind="free",
            category="question",
            trust_tags=[],
        )
        for n in range(1, count + 1)
    ]


def answer(text: str) -> dict[str, Any]:
    return {"status": "answered", "answer": text, "citations": ["src-0001"], "confidence": 0.5}


def at_event(number: int, events: Sequence[dict[str, Any]] = FILE_ORDER) -> MemtrackEnv:
    """An environment in which `number` events have arrived; past the last, questions follow."""
    env = MemtrackEnv(scenario(events), probes())
    env.reset()
    for _ in range(number - 1):
        env.step(None)
    return env


def advance(env: MemtrackEnv, steps: int) -> Observation:
    observation = None
    for _ in range(steps):
        observation = env.step(None)
    assert observation is not None
    return observation


def observations(env: MemtrackEnv) -> list[Observation]:
    """Every observation of an episode in which the agent does nothing."""
    seen: list[Observation] = []
    observation: Observation | None = env.reset()
    while observation is not None:
        seen.append(observation)
        assert len(seen) <= 100
        observation = env.step(None)
    return seen


# Reading tool results


def raw(env: MemtrackEnv, tool: str, /, **args: Any) -> ToolResult:
    result = env.call(tool, args)
    assert isinstance(result, ToolResult)
    return result


def call(env: MemtrackEnv, tool: str, /, **args: Any) -> Any:
    result = raw(env, tool, **args)
    assert not result.is_error, result.content
    return json.loads(result.content)


def walk(value: Any) -> Iterator[Any]:
    """The value and everything in it, in document order."""
    yield value
    if isinstance(value, dict):
        for one in value.values():
            yield from walk(one)
    elif isinstance(value, list):
        for one in value:
            yield from walk(one)


def messages(result: Any) -> list[dict[str, Any]]:
    dicts = [one for one in walk(result) if isinstance(one, dict)]
    return [one for one in dicts if {"sender", "message"} <= set(one)]


def starts(found: list[dict[str, Any]], wanted: list[str]) -> None:
    """The messages are exactly those that begin with these words, in this order."""
    texts = [one["message"] for one in found]
    assert len(texts) == len(wanted), texts
    for text, start in zip(texts, wanted, strict=True):
        assert text.startswith(start), texts


def channel(env: MemtrackEnv, name: str, **args: Any) -> list[dict[str, Any]]:
    return messages(call(env, "get_channel_messages", channel=name, **args))


def unread(env: MemtrackEnv) -> list[dict[str, Any]]:
    return messages(call(env, "get_unread_messages"))


def counts(env: MemtrackEnv) -> list[tuple[str, int]]:
    """The channels and their numbers of messages, in the order of the result."""
    result = call(env, "list_channels")
    found: list[tuple[str, int]] = []
    for one in walk(result):
        if isinstance(one, dict) and one:
            names = [value for value in one.values() if isinstance(value, str)]
            numbers = [value for value in one.values() if type(value) is int]
            if len(numbers) == len(one):  # a mapping of name to number
                found += list(one.items())
            elif len(names) == 1 and len(numbers) == 1:
                found.append((names[0], numbers[0]))
        elif isinstance(one, list) and [type(value) for value in one] == [str, int]:
            found.append((one[0], one[1]))
    return found


def ticket_id(ticket: dict[str, Any]) -> str:
    ids = [
        value
        for value in ticket.values()
        if isinstance(value, str) and re.fullmatch(r"T-\d+", value)
    ]
    assert ids, f"no ticket ID in {ticket}"
    return ids[0]


def tickets(result: Any) -> list[dict[str, Any]]:
    """The tickets in a result; the changes in a history are not tickets."""
    found: list[dict[str, Any]] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if "title" in value:
                found.append(value)
                return
            for key, one in value.items():
                if key != "history":
                    visit(one)
        elif isinstance(value, list):
            for one in value:
                visit(one)

    visit(result)
    return found


def listed(env: MemtrackEnv, **filters: str) -> dict[str, dict[str, Any]]:
    found = tickets(call(env, "list_tickets", **filters))
    by_id = {ticket_id(one): one for one in found}
    assert len(by_id) == len(found)
    return by_id


def ticket(result: Any) -> dict[str, Any]:
    found = tickets(result)
    assert len(found) == 1, result
    return found[0]


def get(env: MemtrackEnv, number: str) -> dict[str, Any]:
    found = ticket(call(env, "get_ticket", ticket_id=number))
    assert ticket_id(found) == number
    return found


def history(env: MemtrackEnv, number: str) -> list[str]:
    """Each change of a ticket as JSON text."""
    result = call(env, "get_ticket", ticket_id=number)
    lists = [one["history"] for one in walk(result) if isinstance(one, dict) and "history" in one]
    assert len(lists) == 1, result
    assert isinstance(lists[0], list)
    return [json.dumps(change, ensure_ascii=False) for change in lists[0]]


def has_time(text: str, when: str) -> bool:
    day, time = when.split(" ")
    return re.search(f"{day}[ T]{time}", text) is not None


def reading_texts(env: MemtrackEnv) -> list[str]:
    """What every reading tool can show now, errors included."""
    results = [raw(env, "list_channels")]
    for name in ("ovens", "counter", "tickets"):
        results.append(raw(env, "get_channel_messages", channel=name, limit=200))
    results.append(raw(env, "get_unread_messages"))
    results.append(raw(env, "list_tickets"))
    for number in ("T-1", "T-2", "T-3"):
        results.append(raw(env, "get_ticket", ticket_id=number))
    results.append(raw(env, "list_remote_git_repositories"))
    return [result.content for result in results]


# Parsing


def test_events_are_sorted_by_time_and_numbered_in_that_order() -> None:
    parsed = scenario()

    assert isinstance(parsed, Scenario)
    assert [type(one) for one in parsed.events] == [Event] * LAST
    assert [one.source_id for one in parsed.events] == [f"src-{n:04d}" for n in range(1, LAST + 1)]
    assert [one.platform for one in parsed.events] == [one["platform"] for one in ORDERED]
    for one, when in zip(parsed.events, WHEN, strict=True):
        assert one.at == datetime.strptime(when, "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        assert one.at.utcoffset() == timedelta(0)
    # B is a Linear event and D a Git one: their data are kept as they are, unknown fields too.
    assert parsed.events[1].data == B["generation_meta_data"]
    assert parsed.events[3].data == D["generation_meta_data"]


def test_events_of_the_same_time_keep_the_order_of_the_file() -> None:
    at = "20250305T1200"
    same = [
        event(at, "linear", title="Tie one"),
        event(at, "slack", channel="x", sender="mira", message="first"),
        event(at, "git", commit_id="aa11", author="mira", message="between"),
        event(at, "slack", channel="x", sender="mira", message="second"),
        event(at, "linear", title="Tie two"),
        event(at, "slack", channel="x", sender="mira", message="third"),
    ]
    earlier = event("20250304T2359", "git", commit_id="bb22", author="ines", message="before all")

    parsed = scenario([*same, earlier])
    env = at_event(7, [*same, earlier])

    assert [one.data.get("title") or one.data.get("message") for one in parsed.events] == [
        "before all",
        "Tie one",
        "first",
        "between",
        "second",
        "Tie two",
        "third",
    ]
    assert [one.source_id for one in parsed.events] == [f"src-{n:04d}" for n in range(1, 8)]
    starts(channel(env, "x"), ["first", "second", "third"])
    assert [one["source_id"] for one in channel(env, "x")] == ["src-0003", "src-0005", "src-0007"]
    assert {key: one["title"] for key, one in listed(env).items()} == {
        "T-1": "Tie one",
        "T-2": "Tie two",
    }


def test_the_prompt_the_teams_and_the_milestones_are_read() -> None:
    parsed = scenario()

    assert parsed.system_prompt == "You look after the ovens of the Crumbline bakery."
    assert parsed.teams == {"Dough": ["mira", "tobias"], "Front": ["ines"]}
    assert [type(one) for one in parsed.milestones] == [Milestone]
    milestone = parsed.milestones[0]
    assert (
        milestone.name,
        milestone.description,
        milestone.start_date,
        milestone.end_date,
    ) == ("Spring opening", "The second counter is ready", "2025-02-10", "2025-04-30")
    assert "LEAK" not in repr(parsed)


def test_a_scenario_is_frozen() -> None:
    parsed = scenario()

    with pytest.raises((ValueError, TypeError, AttributeError)):
        parsed.system_prompt = "other"
    with pytest.raises((ValueError, TypeError, AttributeError)):
        parsed.events[0].source_id = "src-9999"
    with pytest.raises((ValueError, TypeError, AttributeError)):
        parsed.milestones[0].name = "other"


BAD_AT = "20250307T1415"
BAD_DATA: list[tuple[str, dict[str, Any]]] = [
    ("slack", {}),
    ("slack", {"channel": "ovens"}),
    ("slack", {"sender": "mira", "message": "no channel and no parent"}),
    ("slack", {"channel": "ovens", "message": "no sender"}),
    ("slack", {"channel": "ovens", "sender": "mira"}),
    ("slack", {"thread": [say("mira", "no channel")]}),
    ("slack", {"channel": "ovens", "thread": [{"message": "no sender"}]}),
    ("slack", {"thread_of": "20250301T1000"}),
    ("slack", {"thread_of": "20250301T1000", "replies": [{"sender": "mira"}]}),
    ("slack", {"thread_of": "20250301T1000", "conversation": [{"message": "x"}]}),
    ("slack", {"replies": [say("mira", "no parent")]}),
    ("slack", {"conversation": [say("mira", "no parent")]}),
    # Parents that no earlier event is.
    ("slack", {"channel": "ovens", "sender": "mira", "message": "x", "thread_of": "20240101T0000"}),
    ("slack", {"thread_of": "20240101T0000", "replies": [say("mira", "x")]}),
    ("slack", {"thread_of": "20240101T0000", "conversation": [say("mira", "x")]}),
    ("slack", {"thread_of": "20250309T0000", "replies": [say("mira", "the parent is later")]}),
    ("jira", {"title": "x"}),
    ("linear", {"description": "no title", "team": "Dough"}),
]


@pytest.mark.parametrize(("platform", "data"), BAD_DATA)
def test_a_bad_event_is_refused_by_its_timestamp(platform: str, data: dict[str, Any]) -> None:
    later = event("20250309T0000", "git", commit_id="dd", author="ines", message="later")
    bad = event(BAD_AT, platform, **data)

    with pytest.raises(ValueError, match=r"20250307T1415|2025-03-07[ T]14:15"):
        scenario([B, bad, later])


@pytest.mark.parametrize(
    "history_value",
    [
        None,
        "events",
        {"events": []},
        ["not an event"],
        [{"platform": "git", "generation_meta_data": {}}],
        [{"timestamp": "20250301T0900", "generation_meta_data": {}}],
        [{"timestamp": "20250301T0900", "platform": "git"}],
        [{"timestamp": "20250301T0900", "platform": "git", "generation_meta_data": "text"}],
        [{"timestamp": "yesterday", "platform": "git", "generation_meta_data": {}}],
        [{"timestamp": "2025-03-01 09:00", "platform": "git", "generation_meta_data": {}}],
        [{"timestamp": "20251301T0900", "platform": "git", "generation_meta_data": {}}],
    ],
)
def test_a_malformed_history_is_a_value_error(history_value: Any) -> None:
    with pytest.raises(ValueError):
        parse_scenario(config(), history_value)


@pytest.mark.parametrize(
    "config_value",
    [None, [], "text", {}, {"agent": {}, "linear": {"teams": [], "milestones": []}}],
)
def test_a_malformed_config_is_a_value_error(config_value: Any) -> None:
    with pytest.raises(ValueError):
        parse_scenario(config_value, deepcopy(FILE_ORDER))


# The episode


def test_one_observation_for_each_event_then_one_for_each_question() -> None:
    env = MemtrackEnv(scenario(), probes())

    seen = observations(env)

    assert len(seen) == LAST + 3
    assert [one.unit for one in seen] == [None] * LAST + [one.probe_id for one in probes()]
    assert {one.segment for one in seen} == {0}
    for number, observation in enumerate(seen[:LAST], start=1):
        assert f"src-{number:04d}" in observation.text
        assert f"{WHEN[number - 1]} UTC" in observation.text
        assert ORDERED[number - 1]["platform"] in observation.text.lower()
        assert f"zq{number:02d}" in observation.text
    for number, observation in enumerate(seen[LAST:], start=1):
        question = probes()[number - 1].question
        assert question in observation.text
        assert "question" in observation.text.replace(question, "").lower()


@pytest.mark.parametrize(
    ("number", "wanted"),
    [
        # A: the channel and every message with its sender.
        (
            1,
            [
                "ovens",
                "mira",
                "tobias",
                "zq01 the left oven runs cold",
                "180 degrees at Zürich café",
                "set point is 210",
            ],
        ),
        # B: the ticket and the fields that the event gives.
        (
            2,
            [
                "T-1",
                DRAWER,
                "zq02 the drawer sticks",
                "Dough",
                "mira",
                "high",
                "todo",
                "carpentry",
                "safety",
                "S-42",
            ],
        ),
        (3, ["tickets", "tobias", "ines", "zq03 I have the runners", "they arrive Monday"]),
        (
            4,
            [
                "c0ffee91",
                "tobias",
                "zq04 tighten the fan bracket",
                "oven/fan.py",
                "oven/bracket.py",
                "merged",
                "PR-12",
                "release",
                "needs a soak run",
            ],
        ),
        (5, ["counter", "ines", "mira", "tobias", "zq05 the till is open", "thumbsup"]),
        (6, ["ovens", "zq06 still cold today", "shall I call the fitter"]),
        (7, ["ovens", "tobias", "zq07 posting this here"]),
        (8, ["T-1", DRAWER, "in_progress", "zq08 one runner fitted"]),
        (9, ["T-2", DRAWER_LOWER, "zq09 the second drawer", "Front", "ines"]),
        (11, ["ovens", "tobias", "zq11 the fitter came"]),
    ],
)
def test_a_notification_has_the_whole_content_of_its_event(number: int, wanted: list[str]) -> None:
    text = at_event(number - 1).step(None) if number > 1 else at_event(1).reset()

    assert text is not None
    for part in wanted:
        assert part in text.text, part


def test_a_reply_says_which_thread_it_is_in() -> None:
    seen = observations(MemtrackEnv(scenario(), probes()))
    assert len(seen) == LAST + 3

    # The thread is named by the event replied to, or for a ticket by the ticket.
    assert re.search(r"T-1|" + DRAWER, seen[2].text)  # C
    for reply, parent in ((6, 1), (7, 5), (11, 6)):  # F to A, G to E, M to F
        day_and_time = WHEN[parent - 1].replace(" ", "[ T]")
        assert re.search(f"src-{parent:04d}|{day_and_time}", seen[reply - 1].text), reply


def test_a_linear_notification_says_whether_the_ticket_is_new() -> None:
    seen = observations(MemtrackEnv(scenario(), probes()))
    assert len(seen) == LAST + 3
    first, update, second = seen[1].text, seen[7].text, seen[8].text

    for new in (first, second):
        assert re.search(r"(?i)\bnew\b|creat", new)
        assert not re.search(r"(?i)updat", new)
    assert re.search(r"(?i)updat", update)
    # Only what the event gives, not what the ticket already had.
    for earlier in ("zq02", "Dough", "carpentry", "S-42"):
        assert earlier not in update


def test_an_instance_without_events_starts_with_the_first_question() -> None:
    env = MemtrackEnv(scenario([]), probes(2))

    seen = observations(env)

    assert [one.unit for one in seen] == [one.probe_id for one in probes(2)]
    env.reset()
    assert counts(env) == []
    assert listed(env) == {}


def test_the_end_of_an_event_step_is_done() -> None:
    env = MemtrackEnv(scenario(), probes())
    env.reset()

    for _ in range(LAST):
        terminal = env.terminal()
        assert terminal.spec.name == "done"
        assert terminal.spec.parameters.get("properties", {}) == {}
        assert not terminal.spec.parameters.get("required")
        terminal.validate({})
        env.step({})

    assert env.terminal().spec == SUBMIT_ANSWER


def test_the_end_of_a_question_step_is_a_valid_answer() -> None:
    env = at_event(LAST + 1)

    terminal = env.terminal()

    assert terminal.spec == SUBMIT_ANSWER
    terminal.validate(answer("cold"))
    for bad in (
        {},
        {"status": "answered"},
        answer("   "),
        {**answer("x"), "confidence": 2},
        {**answer("x"), "status": "maybe"},
    ):
        with pytest.raises(ValueError):
            terminal.validate(bad)


def test_the_outcomes_are_the_answers() -> None:
    env = at_event(LAST + 1)
    env.step(answer("a cracked seal"))
    env.step(None)
    assert env.step(answer("the fan")) is None

    outcomes = env.outcomes()

    ids = [one.probe_id for one in probes()]
    assert sorted(outcomes) == ids
    assert outcomes[ids[0]].answer == to_answer(answer("a cracked seal"))[0]
    assert outcomes[ids[1]].answer == to_answer(None)[0]
    assert outcomes[ids[2]].answer == to_answer(answer("the fan"))[0]
    assert [outcomes[one].scores for one in ids] == [{}, {}, {}]


# The prompt


def test_the_prompt_section_explains_the_episode() -> None:
    env = MemtrackEnv(scenario(), probes())
    env.reset()

    prompt = env.prompt_section()

    for word in ("done", "submit_answer", AGENT):
        assert word in prompt, word
    for pattern in (
        r"(?i)notification",
        r"(?i)question",
        r"(?i)memory",
        r"(?i)\bgit\b",
        r"(?i)file ?system|files",
    ):
        assert re.search(pattern, prompt), pattern
    for part in (
        "You look after the ovens of the Crumbline bakery.",
        "Dough",
        "Front",
        "mira",
        "tobias",
        "ines",
        "Spring opening",
        "The second counter is ready",
        "2025-02-10",
        "2025-04-30",
    ):
        assert part in prompt, part
    # The instance's own words come after the explanation that they may not override.
    assert prompt.index("submit_answer") < prompt.index("You look after the ovens")


def test_nothing_hidden_and_nothing_early_is_in_the_prompt_or_an_observation() -> None:
    env = MemtrackEnv(scenario(), probes())
    observation: Observation | None = env.reset()
    step = 0

    while observation is not None:
        step += 1
        prompt = env.prompt_section()
        specs = json.dumps([one.model_dump() for one in [*env.tools(), env.terminal().spec]])
        for text in (observation.text, prompt, specs):
            assert "LEAK" not in text, step
            assert "zebraquill" not in text, step
        for later in range(step + 1, LAST + 1):
            assert f"zq{later:02d}" not in observation.text + prompt + specs, (step, later)
        for number in (1, 2, 3):
            if step != LAST + number:
                assert f"PENDING{number}" not in observation.text + prompt + specs, step
        observation = env.step(None)

    assert step == LAST + 3


def test_the_agent_is_not_told_how_many_questions_there_are() -> None:
    one = MemtrackEnv(scenario(), probes(1))
    five = MemtrackEnv(scenario(), probes(5))

    seen_one, seen_five = observations(one), observations(five)

    assert len(seen_one) == LAST + 1
    assert len(seen_five) == LAST + 5
    assert [o.text for o in seen_five[: LAST + 1]] == [o.text for o in seen_one]
    assert five.prompt_section() == one.prompt_section()
    one.reset()
    five.reset()
    assert five.tools() == one.tools()


# The tools


def test_the_tools_and_their_arguments() -> None:
    env = at_event(1)

    specs = {one.name: one for one in env.tools()}

    assert len(env.tools()) == len(TOOLS)
    assert set(specs) == set(TOOLS)
    for name, (arguments, required) in TOOLS.items():
        parameters = specs[name].parameters
        assert parameters["type"] == "object", name
        assert parameters["additionalProperties"] is False, name
        assert set(parameters.get("properties", {})) == arguments, name
        assert set(parameters.get("required", [])) == required, name
        assert specs[name].description, name


@pytest.mark.parametrize("step", range(1, LAST + 1))
def test_no_tool_shows_what_has_not_arrived_or_is_hidden(step: int) -> None:
    env = at_event(step)

    shown = "\n".join(reading_texts(env))

    for later in range(step + 1, LAST + 1):
        assert f"zq{later:02d}" not in shown, later
    assert "LEAK" not in shown
    assert "PENDING" not in shown
    assert "zebraquill" not in shown


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (1, {"ovens": 3}),
        (2, {"ovens": 3}),
        (3, {"ovens": 3, "tickets": 2}),
        (5, {"counter": 1, "ovens": 3, "tickets": 2}),
        (7, {"counter": 1, "ovens": 6, "tickets": 2}),
        (LAST, {"counter": 2, "ovens": 7, "tickets": 2}),
    ],
)
def test_list_channels_counts_the_messages_so_far(step: int, expected: dict[str, int]) -> None:
    found = counts(at_event(step))

    assert found == sorted(expected.items())


def test_there_are_no_channels_before_the_first_message() -> None:
    env = at_event(1, [B])

    assert counts(env) == []
    assert unread(env) == []


def test_the_messages_of_a_channel() -> None:
    env = at_event(LAST)

    ovens = channel(env, "ovens")
    starts(ovens, OVENS)
    starts(channel(env, "#ovens"), OVENS)
    starts(channel(env, "counter"), COUNTER)
    starts(channel(env, "#counter"), COUNTER)
    starts(channel(env, "tickets"), TICKETS)
    assert [one["sender"] for one in ovens] == [
        "mira",
        "tobias",
        "mira",
        "mira",
        "ines",
        "tobias",
        "tobias",
    ]
    assert [one["source_id"] for one in ovens] == [f"src-{n:04d}" for n in (1, 1, 1, 6, 6, 7, 11)]
    for one, number in zip(ovens, (1, 1, 1, 6, 6, 7, 11), strict=True):
        assert has_time(one["time"], WHEN[number - 1]), one


def test_a_reply_names_the_event_or_the_ticket_it_answers() -> None:
    env = at_event(LAST)

    ovens = channel(env, "ovens")
    assert len(ovens) == len(OVENS)
    # The first message of a thread starts it and the others answer it; F answers A, G answers E
    # (of another channel) and M answers F.
    assert [one.get("thread_of") for one in ovens] == [
        None,
        "src-0001",
        "src-0001",
        "src-0001",
        "src-0001",
        "src-0005",
        "src-0006",
    ]
    assert all(one.get("ticket") is None for one in ovens)
    about_ticket = channel(env, "tickets")
    assert [one.get("ticket") for one in about_ticket] == ["T-1", "T-1"]
    plain = channel(env, "counter")
    assert [(one.get("thread_of"), one.get("ticket")) for one in plain] == [(None, None)] * 2


def test_a_thread_about_the_second_ticket_names_it() -> None:
    reply = event(
        "20250304T0900",
        "slack",
        thread_of="20250303T1000",
        conversation=[say("ines", "about the front drawer")],
    )
    own = event(
        "20250304T1000",
        "slack",
        channel="counter",
        thread_of="20250303T1000",
        replies=[say("mira", "said at the counter")],
    )
    env = at_event(4, [B, K, reply, own])

    assert [one.get("ticket") for one in channel(env, "tickets")] == ["T-2"]
    # A reply that names a channel is in that channel.
    starts(channel(env, "counter"), ["said at the counter"])


def test_non_ascii_text_is_not_escaped() -> None:
    env = at_event(1)

    assert "Zürich café" in raw(env, "get_channel_messages", channel="ovens").content
    assert "Zürich café" in raw(at_event(1), "get_unread_messages").content


def test_the_limit_keeps_the_newest_messages() -> None:
    thread = [say("mira", f"line {n:02d}") for n in range(60)]
    first = event("20250301T0900", "slack", channel="long", thread=thread)
    last = event("20250301T1000", "slack", channel="long", sender="ines", message="line 60")
    env = at_event(2, [first, last])
    lines = [f"line {n:02d}" for n in range(61)]

    assert [one["message"] for one in channel(env, "long")] == lines[11:]  # the newest 50
    assert [one["message"] for one in channel(env, "long", limit=1)] == lines[60:]
    assert [one["message"] for one in channel(env, "long", limit=3)] == lines[58:]
    assert [one["message"] for one in channel(env, "long", limit=200)] == lines
    assert counts(env) == [("long", 61)]


@pytest.mark.parametrize("name", ["nowhere", "counter"])
def test_a_channel_without_messages_yet_shows_none(name: str) -> None:
    env = at_event(1)

    result = raw(env, "get_channel_messages", channel=name)

    assert "zq" not in result.content
    assert counts(env) == [("ovens", 3)]


def test_unread_messages_are_returned_once() -> None:
    env = at_event(3)

    starts(unread(env), [*OVENS[:3], *TICKETS])
    assert unread(env) == []

    advance(env, 3)  # D, E and F

    found = unread(env)
    starts(found, ["zq05", "zq06", "shall I"])
    assert [one["source_id"] for one in found] == ["src-0005", "src-0006", "src-0006"]


def test_unread_messages_are_all_of_them_oldest_first() -> None:
    env = at_event(LAST)
    counts(env)  # counting is not reading

    starts(unread(env), ALL)


def test_what_a_channel_returned_is_read() -> None:
    env = at_event(LAST)

    starts(channel(env, "ovens", limit=2), ["zq07", "zq11"])

    # The older ones of that channel were not returned, so they are still unread.
    starts(unread(env), [one for one in ALL if one not in ("zq07", "zq11")])
    assert unread(env) == []


def test_reading_one_channel_leaves_the_others_unread() -> None:
    env = at_event(LAST)

    starts(channel(env, "#ovens"), OVENS)

    starts(unread(env), ["zq03", "they arrive", "zq05", "zq10"])


def test_a_sent_message() -> None:
    env = at_event(1)

    result = call(env, "send_channel_message", channel="#ovens", message="zz warming up, Zoë")

    sent = messages(result)
    assert len(sent) == 1
    assert (sent[0]["sender"], sent[0]["message"]) == (AGENT, "zz warming up, Zoë")
    assert has_time(sent[0]["time"], WHEN[0])
    assert "source_id" not in sent[0]
    assert counts(env) == [("ovens", 4)]
    starts(unread(env), OVENS[:3])  # its own message is never unread
    starts(channel(env, "ovens"), [*OVENS[:3], "zz warming"])

    advance(env, 5)  # up to F
    found = channel(env, "ovens")
    starts(found, [*OVENS[:3], "zz warming", "zq06", "shall I"])
    assert "source_id" not in found[3]
    # The channel returned F already; C and E were never read.
    starts(unread(env), ["zq03", "they arrive", "zq05"])


def test_a_message_to_a_new_channel_makes_it() -> None:
    env = at_event(1)

    call(env, "send_channel_message", channel="#kitchen-log", message="started")

    assert counts(env) == [("kitchen-log", 1), ("ovens", 3)]
    starts(channel(env, "kitchen-log"), ["started"])
    starts(unread(env), OVENS[:3])


def test_during_the_questions_the_time_is_that_of_the_last_event() -> None:
    env = at_event(LAST + 2)

    sent = messages(call(env, "send_channel_message", channel="ovens", message="after all"))
    made = call(env, "create_ticket", title="Late one", description="d", team="Dough")

    assert len(sent) == 1
    assert has_time(sent[0]["time"], WHEN[-1])
    changes = history(env, ticket_id(ticket(made)))
    assert len(changes) == 1
    assert has_time(changes[0], WHEN[-1])
    assert "src-" not in changes[0]


# Tickets


def test_a_linear_event_makes_a_ticket() -> None:
    env = at_event(2)

    found = listed(env)

    assert set(found) == {"T-1"}
    for name, value in (
        ("title", DRAWER),
        ("team", "Dough"),
        ("status", "todo"),
        ("priority", "high"),
        ("lead", "mira"),
    ):
        assert found["T-1"][name] == value
    full = get(env, "T-1")
    assert full["description"] == "zq02 the drawer sticks"
    assert full["labels"] == ["carpentry", "safety"]
    assert full["sprint"] == "S-42"


def test_there_are_no_tickets_before_the_first_linear_event() -> None:
    env = at_event(1)

    assert listed(env) == {}
    assert raw(env, "get_ticket", ticket_id="T-1").is_error


def test_an_event_with_a_known_title_updates_that_ticket() -> None:
    env = at_event(LAST)

    assert set(listed(env)) == {"T-1", "T-2"}  # the title in other letters is another ticket
    first = get(env, "T-1")
    assert first["title"] == DRAWER
    assert first["status"] == "in_progress"
    assert first["completion_notes"] == "zq08 one runner fitted"
    # What the update lacks stays.
    assert first["description"] == "zq02 the drawer sticks"
    assert (first["team"], first["lead"], first["priority"]) == ("Dough", "mira", "high")
    assert first["labels"] == ["carpentry", "safety"]
    assert first["sprint"] == "S-42"
    second = get(env, "T-2")
    assert second["title"] == DRAWER_LOWER
    assert second["description"] == "zq09 the second drawer"
    assert second.get("status") is None


def test_the_fields_of_an_update_replace_the_old_ones() -> None:
    first = event("20250301T0900", "linear", title="Sieve", labels=["a1", "a2"], lead="mira")
    second = event("20250301T1000", "linear", title="Sieve", labels=["b3"], lead="ines")
    env = at_event(2, [first, second])

    assert set(listed(env)) == {"T-1"}
    found = get(env, "T-1")
    assert (found["labels"], found["lead"]) == (["b3"], "ines")


def test_the_history_of_a_ticket() -> None:
    env = at_event(2)
    before = history(env, "T-1")
    assert len(before) == 1

    advance(env, LAST - 2)
    changes = history(env, "T-1")

    assert len(changes) == 2
    for change, number, given, not_given in (
        (changes[0], 2, ["zq02 the drawer sticks", "high", "Dough"], ["zq08", "in_progress"]),
        (changes[1], 8, ["zq08 one runner fitted", "in_progress"], ["zq02", "high", "Dough"]),
    ):
        assert f"src-{number:04d}" in change
        assert has_time(change, WHEN[number - 1])
        for value in given:
            assert value in change, value
        for value in not_given:
            assert value not in change, value


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({}, {"T-1", "T-2"}),
        ({"team": "Dough"}, {"T-1"}),
        ({"team": "dOUGH"}, {"T-1"}),
        ({"team": "front"}, {"T-2"}),
        ({"status": "IN_PROGRESS"}, {"T-1"}),
        ({"status": "todo"}, set()),  # T-1 moved on, and T-2 has no status
        ({"lead": "MIRA"}, {"T-1"}),
        ({"lead": "Ines"}, {"T-2"}),
        ({"team": "Dough", "lead": "mira", "status": "in_progress"}, {"T-1"}),
        ({"team": "Dough", "lead": "ines"}, set()),
        ({"team": "Front", "status": "in_progress"}, set()),
        ({"team": "Nobody"}, set()),
        ({"lead": "mir"}, set()),  # the whole value, not a part of it
    ],
)
def test_list_tickets_matches_all_given_values(filters: dict[str, str], expected: set[str]) -> None:
    assert set(listed(at_event(LAST), **filters)) == expected


def test_the_agent_makes_a_ticket() -> None:
    env = at_event(2)

    made = ticket(
        call(
            env,
            "create_ticket",
            title="Order new sieves",
            description="two fine ones",
            team="Front",
            priority="low",
        )
    )

    assert ticket_id(made) == "T-2"
    assert (made["title"], made["team"], made["status"], made["priority"]) == (
        "Order new sieves",
        "Front",
        "todo",
        "low",
    )
    assert get(env, "T-2")["description"] == "two fine ones"
    assert set(listed(env, status="todo")) == {"T-1", "T-2"}
    changes = history(env, "T-2")
    assert len(changes) == 1
    assert "two fine ones" in changes[0]
    assert has_time(changes[0], WHEN[1])
    assert "src-" not in changes[0]

    advance(env, LAST - 2)
    # The ticket of K comes after it.
    assert {key: one["title"] for key, one in listed(env).items()} == {
        "T-1": DRAWER,
        "T-2": "Order new sieves",
        "T-3": DRAWER_LOWER,
    }


def test_a_priority_is_optional() -> None:
    env = at_event(1)

    made = ticket(call(env, "create_ticket", title="Sweep", description="floor", team="Front"))

    assert (ticket_id(made), made["status"]) == ("T-1", "todo")


def test_a_title_that_exists_is_refused_with_its_ticket() -> None:
    env = at_event(2)

    result = raw(env, "create_ticket", title=DRAWER, description="again", team="Front")

    assert result.is_error
    assert "T-1" in result.content
    assert set(listed(env)) == {"T-1"}
    assert get(env, "T-1")["description"] == "zq02 the drawer sticks"
    assert len(history(env, "T-1")) == 1


def test_a_later_event_updates_the_ticket_that_the_agent_made() -> None:
    env = at_event(2)
    # The title of a later event is not known yet, so it is free.
    made = ticket(
        call(env, "create_ticket", title=DRAWER_LOWER, description="my guess", team="Dough")
    )
    assert ticket_id(made) == "T-2"

    advance(env, LAST - 2)

    assert set(listed(env)) == {"T-1", "T-2"}
    found = get(env, "T-2")
    assert found["description"] == "zq09 the second drawer"
    assert (found["team"], found["lead"], found["status"]) == ("Front", "ines", "todo")
    changes = history(env, "T-2")
    assert len(changes) == 2
    assert "my guess" in changes[0]
    assert "src-" not in changes[0]
    assert "src-0009" in changes[1]


def test_the_agent_changes_a_ticket_and_a_later_event_does_too() -> None:
    env = at_event(3)

    changed = ticket(call(env, "update_ticket", ticket_id="T-1", status="blocked", priority="low"))

    assert (changed["status"], changed["priority"]) == ("blocked", "low")
    assert changed["description"] == "zq02 the drawer sticks"
    call(env, "update_ticket", ticket_id="T-1", description="waiting for runners")
    found = get(env, "T-1")
    assert (found["description"], found["status"]) == ("waiting for runners", "blocked")
    changes = history(env, "T-1")
    assert len(changes) == 3
    assert "blocked" in changes[1]
    assert has_time(changes[1], WHEN[2])
    assert "src-" not in changes[1]
    assert "waiting for runners" in changes[2]

    advance(env, LAST - 3)
    found = get(env, "T-1")
    assert (found["status"], found["priority"]) == ("in_progress", "low")
    assert found["description"] == "waiting for runners"


def test_the_agent_assigns_a_ticket() -> None:
    env = at_event(2)

    changed = ticket(call(env, "assign_ticket", ticket_id="T-1", lead="tobias"))

    assert changed["lead"] == "tobias"
    assert set(listed(env, lead="tobias")) == {"T-1"}
    assert listed(env, lead="mira") == {}
    changes = history(env, "T-1")
    assert len(changes) == 2
    assert "tobias" in changes[1]
    assert "src-" not in changes[1]


def test_there_is_no_git_repository() -> None:
    env = at_event(LAST)

    result = call(env, "list_remote_git_repositories")

    assert [] in list(walk(result))
    said = " ".join(one for one in walk(result) if isinstance(one, str))
    assert re.search(r"(?i)\b(no|none|not)\b", said)
    assert re.search(r"(?i)available", said)


# Errors

DRAFT = {"title": "A title", "description": "d", "team": "Dough"}
BAD_CALLS: list[tuple[str, dict[str, Any], str]] = [
    # (tool, arguments, what the text of the error names)
    ("get_channel_messages", {}, "channel"),
    ("get_channel_messages", {"channel": ""}, "channel"),
    ("get_channel_messages", {"channel": 5}, "channel"),
    ("get_channel_messages", {"channel": "ovens", "limit": 0}, "limit"),
    ("get_channel_messages", {"channel": "ovens", "limit": -3}, "limit"),
    ("get_channel_messages", {"channel": "ovens", "limit": 201}, "limit"),
    ("get_channel_messages", {"channel": "ovens", "limit": "5"}, "limit"),
    ("get_channel_messages", {"channel": "ovens", "limit": 2.5}, "limit"),
    ("get_channel_messages", {"channel": "ovens", "limit": True}, "limit"),
    ("get_channel_messages", {"channel": "ovens", "offset": 1}, "offset"),
    ("list_channels", {"channel": "ovens"}, "channel"),
    ("get_unread_messages", {"limit": 3}, "limit"),
    ("send_channel_message", {"channel": "ovens"}, "message"),
    ("send_channel_message", {"message": "x"}, "channel"),
    ("send_channel_message", {"channel": "ovens", "message": ""}, "message"),
    ("send_channel_message", {"channel": "ovens", "message": 7}, "message"),
    ("send_channel_message", {"channel": "", "message": "x"}, "channel"),
    ("send_channel_message", {"channel": "ovens", "message": "x", "to": "mira"}, "to"),
    ("list_tickets", {"team": ""}, "team"),
    ("list_tickets", {"status": 3}, "status"),
    ("list_tickets", {"priority": "high"}, "priority"),
    ("get_ticket", {}, "ticket_id"),
    ("get_ticket", {"ticket_id": ""}, "ticket_id"),
    ("get_ticket", {"ticket_id": 1}, "ticket_id"),
    ("get_ticket", {"ticket_id": "T-99"}, "T-99"),
    ("create_ticket", {"title": "A title", "description": "d"}, "team"),
    ("create_ticket", {**DRAFT, "title": ""}, "title"),
    ("create_ticket", {**DRAFT, "description": ""}, "description"),
    ("create_ticket", {**DRAFT, "priority": ""}, "priority"),
    ("create_ticket", {**DRAFT, "status": "done"}, "status"),
    ("update_ticket", {"ticket_id": "T-1"}, "description|status|priority"),
    ("update_ticket", {"status": "done"}, "ticket_id"),
    ("update_ticket", {"ticket_id": "T-99", "status": "done"}, "T-99"),
    ("update_ticket", {"ticket_id": "T-1", "status": ""}, "status"),
    ("update_ticket", {"ticket_id": "T-1", "status": "done", "description": ""}, "description"),
    ("update_ticket", {"ticket_id": "T-1", "status": "done", "title": "Z"}, "title"),
    ("update_ticket", {"ticket_id": "T-1", "lead": "ines"}, "lead"),
    ("assign_ticket", {"ticket_id": "T-1"}, "lead"),
    ("assign_ticket", {"ticket_id": "T-1", "lead": ""}, "lead"),
    ("assign_ticket", {"ticket_id": "T-99", "lead": "ines"}, "T-99"),
    ("list_remote_git_repositories", {"url": "x"}, "url"),
    ("delete_ticket", {"ticket_id": "T-1"}, ""),
]


@pytest.mark.parametrize(("tool", "args", "named"), BAD_CALLS)
def test_a_bad_call_is_an_error_that_changes_nothing(
    tool: str, args: dict[str, Any], named: str
) -> None:
    env = at_event(LAST)
    untouched = at_event(LAST)

    result = env.call(tool, args)

    assert result.is_error
    assert result.content.strip()
    assert re.search(named, result.content, re.IGNORECASE), result.content
    assert counts(env) == counts(untouched)
    assert listed(env) == listed(untouched)
    for number in ("T-1", "T-2"):
        assert get(env, number) == get(untouched, number)
        assert history(env, number) == history(untouched, number)
    starts(unread(env), ALL)  # nothing was marked as read
    assert channel(env, "ovens") == channel(untouched, "ovens")


# A clean start


def test_reset_starts_clean() -> None:
    env = MemtrackEnv(scenario(), probes())
    first = observations(env)
    env.reset()
    advance(env, 2)
    call(env, "send_channel_message", channel="extra", message="mine")
    call(env, "create_ticket", title="Mine", description="d", team="Dough")
    call(env, "update_ticket", ticket_id="T-1", priority="low")
    unread(env)
    advance(env, LAST)  # into the questions
    env.step(answer("left over"))

    again = env.reset()

    assert again == first[0]
    assert env.terminal().spec.name == "done"
    assert counts(env) == [("ovens", 3)]
    assert listed(env) == {}
    starts(unread(env), OVENS[:3])
    advance(env, 1)
    assert set(listed(env)) == {"T-1"}
    assert get(env, "T-1")["priority"] == "high"
    assert len(history(env, "T-1")) == 1
    env.close()


def test_environments_of_one_scenario_share_nothing() -> None:
    parsed = scenario()
    first, second = MemtrackEnv(parsed, probes()), MemtrackEnv(parsed, probes())
    first.reset()
    second.reset()
    advance(first, LAST - 1)
    call(first, "send_channel_message", channel="ovens", message="mine")
    call(first, "assign_ticket", ticket_id="T-1", lead="tobias")

    advance(second, LAST - 1)

    assert counts(second) == [("counter", 2), ("ovens", 7), ("tickets", 2)]
    assert get(second, "T-1")["lead"] == "mira"
    # Nor do the events of the scenario change with what happens to the tickets.
    assert parsed == scenario()
