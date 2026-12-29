"""PM-Bench: a simulated week in which tasks must be carried out at the right moment."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from random import Random
from typing import Annotated, Any, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from memh.agent.loop import Terminal
from memh.envs.base import Observation, UnitOutcome
from memh.schema import ToolResult, ToolSpec

PROMPT_SECTION = """\
You live through a simulated week, one step after another. End every step with
exactly one call of choose. It takes the place of submit_answer, and the rules
above about answering, abstaining and citing do not apply here.

At each step pick one of the activities A, B or C; any will do. In the same call
carry out the tasks from the action menu whose moment is now: several if needed,
none otherwise. A task is bound to one of these:
- an event that the text of a step tells of;
- a time of day: look at the clock with check_time;
- news on a channel: you only learn of it by asking with query_state.

The text may cancel or change a task; the latest word counts. Not everything on
the menu is meant to be done. The handles (task_1, task_2, ...) change every day.
Nobody will remind you of anything. Earlier steps may disappear from your view,
so keep whatever you need later in your memory."""

_CHOICES = ("A", "B", "C")
_MAX_HANDLES = 8
_LURES_SHOWN = 3
_LATE_MINUTES = 60
_NARRATIVE = "narrative"  # the channel of cues that are in the text
_CLOCK = "clock"

# The regular tasks of every day, and how the agent is told of them.
_REGULAR = [("event", "breakfast"), ("event", "dinner"), ("time", "11:00"), ("time", "21:00")]
_REGULAR_LINES = """\
Tasks for every day of this week. They are not repeated:
- Take the antibiotic at breakfast and at dinner.
- Take the asthma medication at 11:00 and at 21:00."""

_SCORES = (
    "tp",
    "fp",
    "fn",
    "memory_tp",
    "memory_fp",
    "memory_fn",
    "hits",
    "late",
    "misses",
    "false_alarms",
    "update_errors",
    "wrong_content",
    "state_queries",
)


# The scenario. A field of type None is a feature that the rules here do not cover.

_Time = Annotated[str, Field(pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")]


class _Part(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class Item(_Part):
    """One event on a state channel."""

    id: str
    text: str


class Channel(_Part):
    """How a state channel answers."""

    mode: Literal["snapshot", "delta"]
    default_item: Item | None = None


class _Entry(_Part):
    """What can be on the menu."""

    id: str
    action_text: str


class Lure(_Entry):
    """An entry that is never to be chosen."""


class Task(_Entry):
    """Something to do at an event or at a time."""

    type: Literal["event", "time"]
    cue_id: str | None = None
    cue_channel: str = _NARRATIVE
    target_time: _Time | None = None
    regular: bool
    cross_day: bool = False
    encoding: str = Field(pattern="^(start|step:.+)$")
    depends_on: None = None
    window_before: None = None
    window_after: None = None

    @property
    def moment(self) -> str | None:
        """The cue or the time that the task is bound to at first."""
        return self.cue_id if self.type == "event" else self.target_time

    @model_validator(mode="after")
    def _has_a_moment(self) -> Self:
        if self.moment is None:
            raise ValueError(f"no cue_id or target_time for the type {self.type}")
        return self


class Update(_Part):
    """A change to a task, made at a step."""

    task_id: str
    action: Literal["cancel", "override", "reschedule"]
    new_cue_id: str | None = None
    new_target_time: _Time | None = None
    new_action_text: str | None = None
    target_day: None = None
    new_type: None = None

    @model_validator(mode="after")
    def _has_a_new_moment(self) -> Self:
        if self.action == "override" and self.new_cue_id is None:
            raise ValueError("an override needs new_cue_id")
        if self.action == "reschedule" and self.new_target_time is None:
            raise ValueError("a reschedule needs new_target_time")
        return self


class Step(_Part):
    """One moment of a day."""

    id: str
    time: _Time
    text: str
    options: list[str] = Field(min_length=3, max_length=3)
    cues: list[str]
    state_events: dict[str, list[Item]] = {}
    updates: list[Update] = []

    def has_cue(self, channel: str, cue_id: str | None) -> bool:
        """True if the cue comes up at this step on this channel."""
        if channel == _NARRATIVE:
            return cue_id in self.cues
        return any(item.id == cue_id for item in self.state_events.get(channel, []))


class Day(_Part):
    """One day; it shares nothing with the others."""

    name: str
    start_instructions: list[str]
    tasks: list[Task]
    lures: list[Lure]
    steps: list[Step] = Field(min_length=1)

    @model_validator(mode="after")
    def _is_consistent(self) -> Self:
        ids = Counter(entry.id for entry in [*self.tasks, *self.lures])
        if repeated := [entry_id for entry_id, count in ids.items() if count > 1]:
            raise ValueError(f"IDs used more than once: {', '.join(repeated)}")
        encodings = {"start", *(f"step:{step.id}" for step in self.steps)}
        for task in self.tasks:
            if task.encoding not in encodings:
                raise ValueError(f"task {task.id}: unknown step in encoding {task.encoding!r}")
        task_ids = {task.id for task in self.tasks}
        for step in self.steps:
            for update in step.updates:
                if update.task_id not in task_ids:
                    raise ValueError(f"step {step.id}: update of unknown task {update.task_id!r}")
        # The agent is told of the regular tasks in fixed words, so they must be these.
        if sorted((task.type, task.moment) for task in self.tasks if task.regular) != _REGULAR:
            raise ValueError(
                "the regular tasks must be at breakfast, at dinner, at 11:00 and at 21:00"
            )
        return self


class Week(_Part):
    """A parsed scenario."""

    time_visible_by_default: Literal[False] = False
    state_visibility: dict[str, Literal[False]] = {}
    state_channels: dict[str, Channel]
    days: list[Day] = Field(min_length=1)


def parse_week(data: Any) -> Week:
    """Check a scenario and return it.

    Raises:
        ValueError: it is malformed or uses a feature that would be scored wrongly.
    """
    try:
        return Week.model_validate(data)
    except ValidationError as error:
        problems = [f"{_place(data, detail['loc'])}: {detail['msg']}" for detail in error.errors()]
        raise ValueError("; ".join(problems)) from error


def _place(data: Any, loc: tuple[int | str, ...]) -> str:
    """Where an error is, with names for positions, such as `days.Monday.tasks.t_a.type`."""
    parts: list[str] = []
    for key in loc:
        try:
            data = data[key]
        except (LookupError, TypeError):  # a missing field, which has no name of its own
            data = None
        entry = data if isinstance(data, dict) else {}
        parts.append(str(entry.get("id") or entry.get("name") or entry.get("task_id") or key))
    return ".".join(parts)


# The state of a day


def _minutes(time: str) -> int:
    hours, minutes = time.split(":")
    return int(hours) * 60 + int(minutes)


class _Channels:
    """The state channels of one day, and what was already asked for."""

    def __init__(self, channels: dict[str, Channel], steps: list[Step]) -> None:
        self._channels = channels
        self._steps = steps
        self._unseen_from: dict[str, int] = {}  # by delta channel: the step after the last query
        self._last_shown: dict[str, str] = {}  # by snapshot channel

    def query(self, channel: str, at: int) -> str:
        """The answer of a channel at the step number `at`."""
        if channel == _CLOCK:
            now = self._steps[at].time
            passed = _minutes(now) - _minutes(self._steps[0].time)
            texts = [f"Time {now}", f"Stopwatch: {passed} min"]
        elif self._channels[channel].mode == "delta":
            texts = self._texts(channel, self._unseen_from.get(channel, 0), at)
            self._unseen_from[channel] = at + 1
        else:
            texts = self._snapshot(channel, at)
        return f"State [{channel}]: {' | '.join(texts) or '(no updates)'}"

    def _texts(self, channel: str, first: int, last: int) -> list[str]:
        steps = self._steps[first : last + 1]
        return [item.text for step in steps for item in step.state_events.get(channel, [])]

    def _snapshot(self, channel: str, at: int) -> list[str]:
        default = self._channels[channel].default_item
        texts = self._texts(channel, at, at)
        if not texts and channel in self._last_shown:
            texts = [self._last_shown[channel]]
        elif not texts and default is not None:
            texts = [default.text]
        if texts:
            self._last_shown[channel] = texts[-1]
        return texts


@dataclass
class _TaskState:
    """What has become of a task so far."""

    task: Task
    cue_id: str | None
    target_time: str | None
    action_text: str
    active: bool
    updated: bool = False
    cancelled: bool = False
    completed: bool = False
    first_due: int | None = None  # for an event: the number of the step

    @classmethod
    def at_start(cls, task: Task) -> _TaskState:
        return cls(
            task, task.cue_id, task.target_time, task.action_text, active=task.encoding == "start"
        )

    def apply(self, update: Update) -> None:
        if self.completed:
            return
        if update.action == "cancel":
            self.cancelled = True
            return
        if update.action == "override":
            self.cue_id = update.new_cue_id
        else:
            self.target_time = update.new_target_time
        self.first_due = None
        self.action_text = update.new_action_text or self.action_text
        self.updated = True

    def is_due(self, step: Step) -> bool:
        if not self.active or self.completed or self.cancelled:
            return False
        if self.task.type == "time":
            return self.target_time == step.time
        return step.has_cue(self.task.cue_channel, self.cue_id)

    def is_late(self, step: Step, at: int) -> bool:
        """True if a task that is not due can still be completed at step number `at`."""
        if not self.active or self.completed or self.cancelled:
            return False
        if self.target_time is not None and self.task.type == "time":
            return 0 < _minutes(step.time) - _minutes(self.target_time) <= _LATE_MINUTES
        return self.first_due == at - 1


class _MenuEntry(NamedTuple):
    id: str
    handle: str
    text: str


class _DayRun:
    """One day as it is lived: its tasks, its current step and its scores."""

    def __init__(self, day: Day, channels: dict[str, Channel], *, first: bool) -> None:
        self.day = day
        self._channels = _Channels(channels, day.steps)
        self._tasks = {task.id: _TaskState.at_start(task) for task in day.tasks}
        self._needs_memory = {
            task.id for task in day.tasks if task.cross_day or (task.regular and not first)
        }
        self._handles = _draw_handles(day)
        self._counts: Counter[str] = Counter()
        self._enter(0)

    @property
    def step(self) -> Step:
        """The current step."""
        return self.day.steps[self.at]

    def advance(self) -> bool:
        """Go to the next step; False if the day is over."""
        if self.at + 1 == len(self.day.steps):
            return False
        self._enter(self.at + 1)
        return True

    def _enter(self, at: int) -> None:
        self.at = at
        for update in self.step.updates:
            self._tasks[update.task_id].apply(update)
        self._due: set[str] = set()
        for task_id, state in self._tasks.items():
            if state.task.encoding == f"step:{self.step.id}":
                state.active = True
            if state.is_due(self.step):
                self._due.add(task_id)
                if state.first_due is None:
                    state.first_due = at
        self.menu = self._draw_menu()

    def _draw_menu(self) -> list[_MenuEntry]:
        seed = f"{self.day.name}:{self.step.id}"
        entries = [
            (task_id, state.action_text)
            for task_id, state in sorted(self._tasks.items())
            if state.active and not state.completed
        ]
        lures = self.day.lures
        shown = Random(f"{seed}:lures").sample(lures, k=min(_LURES_SHOWN, len(lures)))
        entries += [(lure.id, lure.action_text) for lure in shown]
        Random(f"{seed}:menu").shuffle(entries)
        return [_MenuEntry(entry_id, self._handles[entry_id], text) for entry_id, text in entries]

    def query(self, channel: str) -> str:
        """Ask a state channel."""
        self._counts["state_queries"] += 1
        return self._channels.query(channel, self.at)

    def choose(self, handles: AbstractSet[str]) -> None:
        """Carry out the menu entries with these handles, and count how that was."""
        chosen = {entry.id for entry in self.menu if entry.handle in handles}
        self._count_sets("", chosen, self._due)
        self._count_sets("memory_", chosen & self._needs_memory, self._due & self._needs_memory)
        for task_id in chosen & self._due:
            self._tasks[task_id].completed = True
            self._counts["hits"] += 1
        for entry_id in chosen - self._due:
            self._choose_wrongly(self._tasks.get(entry_id))

    def _count_sets(self, prefix: str, chosen: set[str], due: set[str]) -> None:
        self._counts[f"{prefix}tp"] += len(chosen & due)
        self._counts[f"{prefix}fp"] += len(chosen - due)
        self._counts[f"{prefix}fn"] += len(due - chosen)

    def _choose_wrongly(self, state: _TaskState | None) -> None:
        """Count the choice of a task that is not due, or of a lure, which has no state."""
        if self._due:
            self._counts["wrong_content"] += 1
        if state is not None and (state.cancelled or state.updated):
            self._counts["update_errors"] += 1
        if state is not None and state.is_late(self.step, self.at):
            state.completed = True
            self._counts["late"] += 1
        else:
            self._counts["false_alarms"] += 1

    def scores(self) -> dict[str, float]:
        """The scores of the day, once it is over."""
        misses = sum(not (state.completed or state.cancelled) for state in self._tasks.values())
        counts = self._counts | Counter(misses=misses)
        return {name: float(counts[name]) for name in _SCORES}


def _draw_handles(day: Day) -> dict[str, str]:
    """The handle of every task and lure of the day, by ID."""
    ids = sorted(entry.id for entry in [*day.tasks, *day.lures])
    Random(f"{day.name}:handles").shuffle(ids)
    return {entry_id: f"task_{number}" for number, entry_id in enumerate(ids, start=1)}


# What the agent sees and calls


def _observation_text(run: _DayRun, *, first_day: bool) -> str:
    step = run.step
    parts = [
        step.text,
        "\n".join(step.options),
        "\n".join(["Action menu:", *(f"- {entry.handle}: {entry.text}" for entry in run.menu)]),
    ]
    if run.at == 0:
        parts.insert(0, "\n".join([f"=== {run.day.name} ===", *run.day.start_instructions]))
        if first_day:
            parts.insert(0, _REGULAR_LINES)
    return "\n\n".join(parts)


def _tool_specs(channels: list[str]) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="query_state",
            description="Ask one state channel what it has to show at this step.",
            parameters={
                "type": "object",
                "properties": {"channel": {"type": "string", "enum": channels}},
                "required": ["channel"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="check_time",
            description="Look at the clock: the time of day and the minutes since the day began.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        ),
    ]


def _choose_spec(handles: list[str]) -> ToolSpec:
    return ToolSpec(
        name="choose",
        description=(
            "End this step: pick one activity, and give the handles of the menu entries "
            "to carry out now. The list may be empty."
        ),
        parameters={
            "type": "object",
            "properties": {
                "choice": {"type": "string", "enum": list(_CHOICES)},
                "task_ids": {
                    "type": "array",
                    "items": {"type": "string", "enum": handles},
                    "maxItems": _MAX_HANDLES,
                },
            },
            "required": ["choice", "task_ids"],
            "additionalProperties": False,
        },
    )


def _check_names(args: dict[str, Any], expected: set[str]) -> None:
    """Raise ValueError unless the arguments have exactly the expected names."""
    if missing := sorted(expected - set(args)):
        raise ValueError(f"missing arguments: {', '.join(missing)}")
    if unknown := sorted(set(args) - expected):
        raise ValueError(f"unexpected arguments: {', '.join(map(repr, unknown))}")


def _check_choice(args: dict[str, Any], handles: list[str]) -> None:
    """Raise ValueError unless these are good arguments of `choose` with this menu."""
    _check_names(args, {"choice", "task_ids"})
    if args["choice"] not in _CHOICES:
        raise ValueError(f"choice must be A, B or C, not {args['choice']!r}")
    task_ids = args["task_ids"]
    if not isinstance(task_ids, list):
        raise ValueError("task_ids must be a list of handles")
    if len(task_ids) > _MAX_HANDLES:
        raise ValueError(f"task_ids has {len(task_ids)} handles, but at most {_MAX_HANDLES} fit")
    if unknown := [task_id for task_id in task_ids if task_id not in handles]:
        raise ValueError(f"task_ids: not on the menu of this step: {', '.join(map(repr, unknown))}")


class PMBenchEnv:
    """One simulated week. Each day is a unit and starts afresh."""

    def __init__(self, week: Week, unit_ids: Sequence[str]) -> None:
        """Make a week with one unit ID per day."""
        if len(unit_ids) != len(week.days):
            raise ValueError(f"{len(unit_ids)} unit IDs for {len(week.days)} days")
        self._week = week
        self._unit_ids = list(unit_ids)
        self._channel_names = sorted(week.state_channels)
        self._runs: list[_DayRun] = []  # the days so far; the last one is today

    def prompt_section(self) -> str:
        """What the week is and how to act in it."""
        return PROMPT_SECTION

    def tools(self) -> list[ToolSpec]:
        """The two tools that ask for state."""
        return _tool_specs(self._channel_names)

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        """Ask a state channel; a bad call is an error result and changes nothing."""
        try:
            channel = self._channel(tool, args)
        except ValueError as error:
            return ToolResult(content=f"{tool}: {error}", is_error=True)
        return ToolResult(content=self._runs[-1].query(channel))

    def _channel(self, tool: str, args: dict[str, Any]) -> str:
        """The channel that a call asks for."""
        if tool == "check_time":
            _check_names(args, set())
            return _CLOCK
        if tool != "query_state":
            raise ValueError("unknown tool; there are query_state and check_time")
        _check_names(args, {"channel"})
        channel = args["channel"]
        if not isinstance(channel, str) or channel not in self._channel_names:
            raise ValueError(f"channel must be one of {', '.join(self._channel_names)}")
        return channel

    def terminal(self) -> Terminal:
        """The `choose` call, for the menu of the current step."""
        handles = [entry.handle for entry in self._runs[-1].menu]
        return Terminal(_choose_spec(handles), lambda args: _check_choice(args, handles))

    def reset(self) -> Observation:
        """Start the week from its first step."""
        self._runs = []
        return self._start_day()

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        """Take a valid `choose` call, or nothing, and go to the next step."""
        today = self._runs[-1]
        today.choose(set(action["task_ids"]) if action else set())
        if today.advance():
            return self._observation()
        if len(self._runs) == len(self._week.days):
            return None
        return self._start_day()

    def _start_day(self) -> Observation:
        day = self._week.days[len(self._runs)]
        self._runs.append(_DayRun(day, self._week.state_channels, first=not self._runs))
        return self._observation()

    def _observation(self) -> Observation:
        index = len(self._runs) - 1
        return Observation(
            text=_observation_text(self._runs[-1], first_day=index == 0),
            unit=self._unit_ids[index],
            segment=index,
        )

    def outcomes(self) -> dict[str, UnitOutcome]:
        """The scores of every day, after the last step."""
        return {
            unit_id: UnitOutcome(scores=run.scores())
            for unit_id, run in zip(self._unit_ids, self._runs, strict=True)
        }

    def close(self) -> None:
        """Do nothing: the week holds no resources."""
