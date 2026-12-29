"""The MEMTRACK episode: the events arrive one at a time, then the questions are asked."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from memh.agent.answer import SUBMIT_ANSWER, parse_answer, to_answer
from memh.agent.loop import Terminal
from memh.envs.base import Observation, UnitOutcome
from memh.envs.memtrack.linear import Linear
from memh.envs.memtrack.slack import DEFAULT_LIMIT, Slack
from memh.envs.memtrack.timeline import AGENT, Scenario, deliver, slack_threads
from memh.memory.folder_tools import ToolError
from memh.schema import Answer, Probe, ToolResult, ToolSpec

_RULES = f"""\
You are {AGENT} and work at a company. What happens there reaches you as
notifications from Slack, Linear and Git, one at a time. Later you are asked
questions about it, also one at a time.

- End the step of a notification by calling done. It takes the place of
  submit_answer there, because a notification asks for no answer.
- Answer a question with submit_answer.
- Earlier steps may disappear from your view, so what you need later belongs in
  your memory.
- The Slack and Linear tools hold the history of messages and tickets so far, and
  what you did with these tools yourself. What they show counts as much as your
  memory: although the rules above speak only of your memory, an answer may rest
  on either or both. Abstain only if neither supports an answer.
- Commits are only in their notifications; no tool shows them again.
- Notifications and tool results give the source IDs to cite, such as src-0001.
- No Git repository is available, and no file system other than what your memory
  may offer, whatever the text below says."""


def _spec(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: Sequence[str] = (),
) -> ToolSpec:
    parameters = {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": False,
    }
    return ToolSpec(name=name, description=description, parameters=parameters)


def _text(description: str) -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "description": description}


_CHANNEL = _text("The name of the channel, with or without '#'.")
_TICKET_ID = _text("The ID of the ticket, such as T-1.")
_PRIORITY = _text("Such as low, medium, high or urgent.")

_TOOLS = [
    _spec("list_channels", "List the Slack channels and how many messages each has so far."),
    _spec(
        "get_channel_messages",
        "Read the newest messages of a Slack channel, oldest first.",
        {
            "channel": _CHANNEL,
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 200,
                "default": DEFAULT_LIMIT,
                "description": "How many messages to return at most.",
            },
        },
        ["channel"],
    ),
    _spec(
        "get_unread_messages",
        "Read the Slack messages of all channels that no tool has returned yet, oldest first.",
    ),
    _spec(
        "send_channel_message",
        "Send a message to a Slack channel, which is made if it does not exist.",
        {"channel": _CHANNEL, "message": _text("The text of the message.")},
        ["channel", "message"],
    ),
    _spec(
        "list_tickets",
        "List the Linear tickets that match all the given values, ignoring case.",
        {
            "team": _text("Only tickets of this team."),
            "status": _text("Only tickets with this status, such as todo or in_progress."),
            "lead": _text("Only tickets with this lead."),
        },
    ),
    _spec(
        "get_ticket",
        "Read all fields of a Linear ticket and the history of its changes.",
        {"ticket_id": _TICKET_ID},
        ["ticket_id"],
    ),
    _spec(
        "create_ticket",
        "Make a Linear ticket with the status todo. Its title must be new.",
        {
            "title": _text("The title of the ticket."),
            "description": _text("What the ticket is about."),
            "team": _text("The team that the ticket belongs to."),
            "priority": _PRIORITY,
        },
        ["title", "description", "team"],
    ),
    _spec(
        "update_ticket",
        "Change the description, status or priority of a Linear ticket; give at least one.",
        {
            "ticket_id": _TICKET_ID,
            "description": _text("The new description."),
            "status": _text("Such as todo, in_progress, blocked or done."),
            "priority": _PRIORITY,
        },
        ["ticket_id"],
    ),
    _spec(
        "assign_ticket",
        "Make someone the lead of a Linear ticket.",
        {"ticket_id": _TICKET_ID, "lead": _text("The name of the new lead.")},
        ["ticket_id", "lead"],
    ),
    _spec("list_remote_git_repositories", "List the Git repositories that are available."),
]
_PARAMETERS = {spec.name: spec.parameters for spec in _TOOLS}

_DONE = _spec("done", "End this step. Call it when you have dealt with the notification.")


def _check_done(args: dict[str, Any]) -> None:
    if args:
        raise ValueError("done takes no arguments")


def _check_arguments(tool: str, args: dict[str, Any]) -> None:
    """Raise ToolError unless the arguments fit the parameters of the tool."""
    if tool not in _PARAMETERS:
        raise ToolError(f"unknown tool; there are {', '.join(_PARAMETERS)}")
    properties = _PARAMETERS[tool]["properties"]
    if unknown := [name for name in args if name not in properties]:
        takes = ", ".join(properties) or "no arguments"
        raise ToolError(f"unexpected arguments: {', '.join(map(repr, unknown))}; it takes {takes}")
    if missing := [name for name in _PARAMETERS[tool]["required"] if name not in args]:
        raise ToolError(f"missing arguments: {', '.join(map(repr, missing))}")
    for name, value in args.items():
        schema = properties[name]
        if schema["type"] == "integer":
            low, high = schema["minimum"], schema["maximum"]
            # A bool is an int in Python, but not in JSON.
            if type(value) is not int or not low <= value <= high:
                raise ToolError(f"argument {name!r} must be a whole number from {low} to {high}")
        elif not isinstance(value, str):
            raise ToolError(f"argument {name!r} must be text")
        elif not value.strip():
            raise ToolError(f"argument {name!r} must not be empty")
        else:
            try:
                value.encode("utf-8")
            except UnicodeEncodeError as error:  # a lone surrogate, which JSON can contain
                raise ToolError(f"argument {name!r} is not valid Unicode") from error


def _list_remote_git_repositories() -> dict[str, Any]:
    return {"repositories": [], "note": "No Git repository is available."}


class MemtrackEnv:
    """One instance: a step for each event, then a step for each question."""

    def __init__(self, scenario: Scenario, questions: Sequence[Probe]) -> None:
        """Make an episode of a scenario, which is not changed, and at least one question."""
        if not questions:
            raise ValueError("there are no questions")
        self._scenario = scenario
        self._threads = slack_threads(scenario.events)
        # Not the probes themselves, because they hold the expected answers.
        self._questions = [(probe.probe_id, probe.question) for probe in questions]
        self._start()

    def _start(self) -> None:
        self._position = 0  # the current step
        self._slack = Slack(AGENT)
        self._linear = Linear()
        self._answers: dict[str, Answer] = {}

    def prompt_section(self) -> str:
        """How the episode goes, then what the instance says about the company."""
        scenario = self._scenario
        parts = [_RULES, f"About your work:\n{scenario.system_prompt}"]
        if scenario.teams:
            teams = [f"- {name}: {', '.join(people)}" for name, people in scenario.teams.items()]
            parts.append("\n".join(["Teams and their members:", *teams]))
        if scenario.milestones:
            milestones = [
                f"- {one.name} ({one.start_date} to {one.end_date}): {one.description}"
                for one in scenario.milestones
            ]
            parts.append("\n".join(["Milestones:", *milestones]))
        return "\n\n".join(parts)

    def tools(self) -> list[ToolSpec]:
        """The Slack and Linear tools, and the one that says there are no repositories."""
        return list(_TOOLS)

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Run a tool; a bad call is an error result and changes nothing."""
        handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "list_channels": self._slack.list_channels,
            "get_channel_messages": self._slack.get_channel_messages,
            "get_unread_messages": self._slack.get_unread_messages,
            "send_channel_message": self._slack.send_channel_message,
            "list_tickets": self._linear.list_tickets,
            "get_ticket": self._linear.get_ticket,
            "create_ticket": self._linear.create_ticket,
            "update_ticket": self._linear.update_ticket,
            "assign_ticket": self._linear.assign_ticket,
            "list_remote_git_repositories": _list_remote_git_repositories,
        }
        try:
            _check_arguments(tool, args)
            result = handlers[tool](**args)
        except ToolError as error:
            return ToolResult(content=f"{tool}: {error}", is_error=True)
        return ToolResult(content=json.dumps(result, ensure_ascii=False))

    def terminal(self) -> Terminal:
        """`done` for an event and `submit_answer` for a question."""
        if self._position < len(self._scenario.events):
            return Terminal(_DONE, _check_done)
        return Terminal(SUBMIT_ANSWER, parse_answer)

    def reset(self) -> Observation:
        """Start again, with nothing left of an earlier episode."""
        self._start()
        return self._observation()

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        """Take the answer if this is the step of a question, and go to the next step."""
        asked = self._position - len(self._scenario.events)
        if asked >= 0:
            unit, _ = self._questions[asked]
            self._answers[unit], _ = to_answer(action)
        self._position += 1
        if self._position == len(self._scenario.events) + len(self._questions):
            return None
        return self._observation()

    def _observation(self) -> Observation:
        """Let the event of the current step arrive, or ask its question."""
        events = self._scenario.events
        if self._position < len(events):
            event = events[self._position]
            thread = self._threads.get(event.source_id)
            text = deliver(event, thread, self._slack, self._linear)
            return Observation(text=text, unit=None)
        unit, question = self._questions[self._position - len(events)]
        text = f"This is a question. Answer it with submit_answer.\n\n{question}"
        return Observation(text=text, unit=unit)

    def outcomes(self) -> dict[str, UnitOutcome]:
        """The answer to every question, after the last step."""
        return {unit: UnitOutcome(answer=answer) for unit, answer in self._answers.items()}

    def close(self) -> None:
        """Do nothing: the episode holds no resources."""
