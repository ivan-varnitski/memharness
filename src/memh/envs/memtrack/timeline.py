"""The timeline of a MEMTRACK instance: reading it, and what is shown when an event arrives."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, BeforeValidator, ConfigDict, TypeAdapter

from memh.envs.memtrack.linear import Linear
from memh.envs.memtrack.slack import Slack, channel_name

AGENT = "CodeAgent"

Platform = Literal["slack", "linear", "git"]

_TICKET_CHANNEL = "tickets"  # where messages about tickets are if they name no channel
_TIMESTAMP = re.compile(r"[0-9]{8}T[0-9]{4}")
# The field that holds the messages of a Slack event tells which form the event has.
_SLACK_FORMS = ("message", "thread", "replies", "conversation")


def _parse_time(value: object) -> datetime:
    if not isinstance(value, str) or not _TIMESTAMP.fullmatch(value):
        raise ValueError(f"{value!r} is not a time like 20250301T0930")
    return datetime.strptime(value, "%Y%m%dT%H%M").replace(tzinfo=UTC)


def _date_text(value: object) -> object:
    """YAML reads a date without quotes as a date."""
    return value.isoformat() if isinstance(value, date) else value


class Event(BaseModel):
    """One thing that happened; `data` is as in the file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str
    at: datetime
    platform: Platform
    data: dict[str, Any]


class Milestone(BaseModel):
    """A goal of the company with its dates."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    description: str
    start_date: Annotated[str, BeforeValidator(_date_text)]
    end_date: Annotated[str, BeforeValidator(_date_text)]


class Scenario(BaseModel):
    """What may be shown of an instance, besides its questions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    system_prompt: str
    teams: dict[str, list[str]]
    milestones: list[Milestone]
    events: list[Event]


# The files. Only what is named here is read; anything else in them is ignored.


class _Agent(BaseModel):
    system_prompt: str


class _Team(BaseModel):
    name: str
    members: list[str]


class _Company(BaseModel):
    teams: list[_Team]
    milestones: list[Milestone]


class _Config(BaseModel):
    agent: _Agent
    linear: _Company


class _RawEvent(BaseModel):
    timestamp: Annotated[datetime, BeforeValidator(_parse_time)]
    platform: str
    generation_meta_data: dict[str, Any]


_HISTORY = TypeAdapter(list[_RawEvent])


@dataclass(frozen=True)
class SlackThread:
    """The messages of a Slack event, whichever of the four forms it has."""

    channel: str
    messages: list[dict[str, Any]]
    starts_thread: bool  # the first message starts a thread, which the others answer
    parent: Event | None  # the event that all the messages answer
    other: dict[str, Any]  # the remaining fields of the event


def parse_scenario(config: Any, history: Any) -> Scenario:
    """Read the config and the event history of an instance.

    Raises:
        ValueError: one of them is malformed; a bad event is named by its timestamp.
    """
    settings = _Config.model_validate(config)
    teams = {team.name: team.members for team in settings.linear.teams}
    if len(teams) != len(settings.linear.teams):
        raise ValueError("two teams have the same name")

    raw_events = sorted(_HISTORY.validate_python(history), key=lambda raw: raw.timestamp)
    events: list[Event] = []
    for number, raw in enumerate(raw_events, start=1):
        if raw.platform not in get_args(Platform):
            raise _bad_event(raw.timestamp, f"unknown platform {raw.platform!r}")
        event = Event.model_validate(
            {
                "source_id": f"src-{number:04d}",
                "at": raw.timestamp,
                "platform": raw.platform,
                "data": raw.generation_meta_data,
            }
        )
        if event.platform == "linear":
            title = event.data.get("title")
            if not isinstance(title, str) or not title.strip():
                raise _bad_event(event.at, "a Linear event needs a title")
        events.append(event)
    slack_threads(events)  # refuses a bad Slack event
    return Scenario(
        system_prompt=settings.agent.system_prompt,
        teams=teams,
        milestones=settings.linear.milestones,
        events=events,
    )


def _bad_event(at: datetime, problem: str) -> ValueError:
    return ValueError(f"event of {at:%Y%m%dT%H%M}: {problem}")


def slack_threads(events: Sequence[Event]) -> dict[str, SlackThread]:
    """The Slack events by source ID, each with its channel and the event it answers.

    Raises:
        ValueError: an event has none of the four forms or answers no earlier event.
    """
    threads: dict[str, SlackThread] = {}
    latest: dict[datetime, Event] = {}  # the last event so far of each time
    for event in events:
        if event.platform == "slack":
            try:
                threads[event.source_id] = _slack_thread(event.data, latest, threads)
            except ValueError as error:
                raise _bad_event(event.at, str(error)) from error
        latest[event.at] = event
    return threads


def _slack_thread(
    data: dict[str, Any], latest: Mapping[datetime, Event], threads: Mapping[str, SlackThread]
) -> SlackThread:
    forms = [name for name in _SLACK_FORMS if data.get(name) is not None]
    if len(forms) != 1:
        raise ValueError(f"a Slack event needs exactly one of {', '.join(_SLACK_FORMS)}")
    form = forms[0]
    used = {"channel", "thread_of", form}
    if form == "message":
        used.add("sender")
        messages: Any = [{"sender": data.get("sender"), "message": data["message"]}]
    else:
        messages = data[form]
    if not isinstance(messages, list) or not messages or not all(map(_is_message, messages)):
        raise ValueError("a Slack message needs a sender and a message, both text")

    parent = None
    if data.get("thread_of") is not None:
        if form == "thread":
            raise ValueError("a thread that starts here cannot be a reply")
        parent = latest.get(_parse_time(data["thread_of"]))
        if parent is None:
            raise ValueError(f"no earlier event has the time of thread_of, {data['thread_of']}")
    elif form in ("replies", "conversation"):
        raise ValueError(f"{form} without thread_of")

    if data.get("channel") is not None:
        channel = data["channel"]
        if not isinstance(channel, str) or not channel_name(channel).strip():
            raise ValueError("the channel must be a name")
        channel = channel_name(channel)
    elif parent is None or form == "message":
        raise ValueError("the Slack event has no channel")
    elif parent.platform == "linear":
        channel = _TICKET_CHANNEL
    elif parent.platform == "slack":
        channel = threads[parent.source_id].channel
    else:
        raise ValueError("a reply to a Git event has to name its channel")

    return SlackThread(
        channel=channel,
        messages=messages,
        starts_thread=form == "thread",
        parent=parent,
        other={name: value for name, value in data.items() if name not in used},
    )


def _is_message(value: object) -> bool:
    return isinstance(value, dict) and all(
        isinstance(value.get(name), str) for name in ("sender", "message")
    )


# The arrival of an event


def deliver(event: Event, thread: SlackThread | None, slack: Slack, linear: Linear) -> str:
    """Enter an event into the state behind the tools and return its notification.

    `thread` is that of a Slack event, None for the other platforms.
    """
    time = _show_time(event.at)
    slack.now = linear.now = time
    lines = [f"Notification {event.source_id}", f"Time: {time}", f"Platform: {event.platform}"]
    if thread is not None:
        return "\n".join(lines + _deliver_thread(event, time, thread, slack, linear))
    if event.platform == "linear":
        ticket_id, is_new = linear.receive(event.data, time, event.source_id)
        lines.append(f"Ticket: {ticket_id} ({'new' if is_new else 'updated'})")
    return "\n".join(lines + _field_texts(event.data))


def _deliver_thread(
    event: Event, time: str, thread: SlackThread, slack: Slack, linear: Linear
) -> list[str]:
    lines = [f"Channel: {thread.channel}"]
    answers: dict[str, str] = {}  # what the messages answer, as the tools show it
    if thread.starts_thread:
        lines.append("Thread: starts here")
    elif thread.parent is not None and thread.parent.platform == "linear":
        title = thread.parent.data["title"]
        answers = {"ticket": linear.id_of(title)}
        lines.append(f"Thread: about ticket {answers['ticket']} ({title})")
    elif thread.parent is not None:
        answers = {"thread_of": thread.parent.source_id}
        lines.append(
            f"Thread: reply to {thread.parent.source_id} of {_show_time(thread.parent.at)}"
        )
    lines += _field_texts(thread.other)

    for number, message in enumerate(thread.messages, start=1):
        sender, text = message["sender"], message["message"]
        shown = {"time": time, "sender": sender, "message": text, "source_id": event.source_id}
        slack.receive(thread.channel, shown | answers)
        if thread.starts_thread:
            answers = {"thread_of": event.source_id}

        position = f" {number} of {len(thread.messages)}" if len(thread.messages) > 1 else ""
        extra = {name: one for name, one in message.items() if name not in ("sender", "message")}
        details = f" ({'; '.join(_field_texts(extra))})" if extra else ""
        lines += ["", f"Message{position} from {sender}{details}:", text]
    return lines


def _show_time(at: datetime) -> str:
    return f"{at:%Y-%m-%d %H:%M} UTC"


def _field_texts(fields: Mapping[str, Any]) -> list[str]:
    """A line for each field; what is not text is shown as JSON."""
    return [
        f"{name}: {value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
        for name, value in fields.items()
    ]
