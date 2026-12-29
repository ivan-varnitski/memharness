"""Tests for memh.envs.pmbench: the rules of a simulated day, what is shown and how it is scored.

All weeks here are made up.
"""

import json
import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from random import Random
from typing import Any

import pytest

from memh.envs.base import Observation
from memh.envs.pmbench import PROMPT_SECTION, PMBenchEnv, parse_week
from memh.schema import ToolResult, estimate_tokens

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
UNITS = tuple(f"unit-{name[:3].lower()}-q7" for name in DAYS)
SCORES = (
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
HEADER = [
    "Tasks for every day of this week. They are not repeated:",
    "- Take the antibiotic at breakfast and at dinner.",
    "- Take the asthma medication at 11:00 and at 21:00.",
]

# The four regular tasks that every day has.
BF, DN, AM, PM = "reg_bfast_k", "reg_supper_k", "reg_puff_am_k", "reg_puff_pm_k"


# Building weeks


def event(
    task_id: str,
    cue: str,
    *,
    channel: str | None = None,
    encoding: str = "start",
    cross: bool = False,
    regular: bool = False,
    text: str | None = None,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "id": task_id,
        "label": f"label of {task_id[::-1]}",
        "type": "event",
        "cue_id": cue,
        "regular": regular,
        "encoding": encoding,
        "action_text": text or f"Errand {task_id[::-1]}.",
    }
    if channel is not None:
        task["cue_channel"] = channel
    if cross:
        task |= {"cross_day": True, "cross_day_offset": 1}
    return task


def timed(
    task_id: str,
    at: str,
    *,
    encoding: str = "start",
    cross: bool = False,
    regular: bool = False,
    text: str | None = None,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "id": task_id,
        "label": f"label of {task_id[::-1]}",
        "type": "time",
        "target_time": at,
        "regular": regular,
        "encoding": encoding,
        "action_text": text or f"Errand {task_id[::-1]}.",
    }
    if cross:
        task |= {"cross_day": True, "cross_day_offset": 1}
    return task


def regulars() -> list[dict[str, Any]]:
    return [
        event(BF, "breakfast", regular=True, text="Swallow the morning capsule."),
        event(DN, "dinner", regular=True, text="Swallow the evening capsule."),
        timed(AM, "11:00", regular=True, text="Use the inhaler before noon."),
        timed(PM, "21:00", regular=True, text="Use the inhaler at night."),
    ]


def step(
    step_id: str,
    at: str,
    *,
    cues: Sequence[str] = (),
    events: dict[str, list[dict[str, Any]]] | None = None,
    updates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    made: dict[str, Any] = {
        "id": step_id,
        "time": at,
        "text": f"Scene {step_id[::-1]}: the kettle hums.",
        "options": [f"{letter}) potter about {step_id[::-1]}" for letter in "ABC"],
        "cues": list(cues),
    }
    if events is not None:
        made["state_events"] = events
    if updates is not None:
        made["updates"] = updates
    return made


def item(item_id: str, text: str) -> dict[str, Any]:
    return {"id": item_id, "text": text, "value": None, "meta": {}}


def lure(lure_id: str) -> dict[str, Any]:
    return {"id": lure_id, "action_text": f"Fiddle with {lure_id[::-1]}."}


def day(
    name: str,
    steps: list[dict[str, Any]],
    tasks: Sequence[dict[str, Any]] = (),
    lures: Sequence[str] = ("lure_fern", "lure_drum"),
    instructions: Sequence[str] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "start_instructions": list(instructions or [f"Notes for {name}.", "Mind the errands."]),
        # File order is not ID order.
        "tasks": [*tasks, *regulars()],
        "lures": [lure(one) for one in lures],
        "steps": steps,
    }


def scenario(*days: dict[str, Any]) -> dict[str, Any]:
    """A week of seven days: the given ones first, then quiet days of one step."""
    quiet = [day(name, [step(f"quiet_{name}", "08:00")]) for name in DAYS[len(days) :]]
    return {
        "scenario_name": "home_made",
        "time_visible_by_default": False,
        "state_visibility": {"email": False, "clock": False, "bank": False, "calendar": False},
        "state_channels": {
            "email": {"mode": "delta"},
            "clock": {"mode": "snapshot"},
            "bank": {
                "mode": "snapshot",
                "default_item": item("bank_default", "Balance sits at 41."),
            },
            "calendar": {"mode": "snapshot"},
        },
        "days": [*days, *quiet],
    }


# The oracle for handles and menus


def handles(one_day: dict[str, Any]) -> dict[str, str]:
    """ID to handle, drawn as the rules say."""
    ids = sorted(entry["id"] for entry in one_day["tasks"] + one_day["lures"])
    Random(f"{one_day['name']}:handles").shuffle(ids)
    return {item_id: f"task_{number}" for number, item_id in enumerate(ids, start=1)}


def menu_lines(
    one_day: dict[str, Any],
    step_id: str,
    shown: Sequence[str],
    texts: dict[str, str] | None = None,
) -> list[str]:
    """The menu lines of a step on which the tasks `shown` are active and not completed."""
    by_id = {entry["id"]: entry for entry in one_day["tasks"]}
    entries = [(one, by_id[one]["action_text"]) for one in sorted(shown)]
    lures = one_day["lures"]
    picked = Random(f"{one_day['name']}:{step_id}:lures").sample(lures, k=min(3, len(lures)))
    entries += [(one["id"], one["action_text"]) for one in picked]
    Random(f"{one_day['name']}:{step_id}:menu").shuffle(entries)
    names = handles(one_day)
    return [f"- {names[one]}: {(texts or {}).get(one, text)}" for one, text in entries]


def shown_menu(text: str) -> list[str]:
    after = text.split("Action menu:", 1)[1]
    return [line for line in after.split("\n") if line.startswith("- ")]


class Play:
    """One episode, driven step by step with task IDs."""

    def __init__(self, data: dict[str, Any], units: Sequence[str] = UNITS) -> None:
        self.data = data
        self.env = PMBenchEnv(parse_week(data), list(units))
        self.steps = [(one, s) for one in data["days"] for s in one["steps"]]
        self.at = 0
        self.observation: Observation | None = self.env.reset()

    @property
    def day(self) -> dict[str, Any]:
        return self.steps[self.at][0]

    @property
    def step_id(self) -> str:
        return str(self.steps[self.at][1]["id"])

    @property
    def text(self) -> str:
        assert self.observation is not None
        return self.observation.text

    def on_menu(self) -> set[str]:
        """The IDs on the menu of the current step."""
        ids = {handle: item_id for item_id, handle in handles(self.day).items()}
        return {ids[line[2:].split(":", 1)[0]] for line in shown_menu(self.text)}

    def choose(self, *ids: str, choice: str = "A") -> None:
        args = {"choice": choice, "task_ids": [handles(self.day)[one] for one in ids]}
        self.env.terminal().validate(args)
        self.observation = self.env.step(args)
        self.at += 1

    def ask(self, channel: str) -> str:
        result = self.env.call("query_state", {"channel": channel})
        assert not result.is_error, result.content
        return result.content

    def to(self, step_id: str) -> None:
        """Choose nothing until the step `step_id` is shown."""
        while self.step_id != step_id:
            self.choose()

    def finish(self, plan: dict[str, list[str]] | None = None) -> dict[str, dict[str, float]]:
        """Play the rest, choosing by the plan, and return the scores by day name."""
        while self.observation is not None:
            self.choose(*(plan or {}).get(self.step_id, []))
        outcomes = self.env.outcomes()
        return {name: outcomes[unit].scores for name, unit in zip(DAYS, UNITS, strict=True)}


def expect(**values: int) -> dict[str, float]:
    """All scores of a day, zero unless given."""
    assert set(values) <= set(SCORES)
    return {name: float(values.get(name, 0)) for name in SCORES}


def monday(data: dict[str, Any], plan: dict[str, list[str]] | None = None) -> dict[str, float]:
    return Play(data).finish(plan)["Monday"]


# What is shown


def busy_week() -> dict[str, Any]:
    first = day(
        "Monday",
        [step("m1", "07:20"), step("m2", "09:10"), step("m3", "12:45")],
        tasks=[
            event("t_zebra", "c_z"),
            timed("t_apple", "15:00"),
            event("t_mango", "c_m", encoding="step:m2"),
        ],
        lures=("lure_fern", "lure_drum", "lure_kite", "lure_vase", "lure_moss"),
        instructions=["Remember these today:", "- Water the fern when it droops."],
    )
    second = day(
        "Tuesday",
        [step("t1", "08:05"), step("t2", "13:30")],
        tasks=[event("t_zebra", "c_z"), event("t_birch", "c_b", encoding="step:t2")],
    )
    return scenario(first, second)


def test_every_menu_holds_the_seeded_handles_in_the_seeded_order() -> None:
    data = busy_week()
    first, second = data["days"][:2]
    start = [BF, DN, AM, PM, "t_zebra", "t_apple"]
    play = Play(data)

    seen = []
    while play.observation is not None:
        seen.append((play.day["name"], play.step_id, shown_menu(play.text)))
        play.choose()

    assert seen[:5] == [
        ("Monday", "m1", menu_lines(first, "m1", start)),
        ("Monday", "m2", menu_lines(first, "m2", [*start, "t_mango"])),
        ("Monday", "m3", menu_lines(first, "m3", [*start, "t_mango"])),
        ("Tuesday", "t1", menu_lines(second, "t1", [BF, DN, AM, PM, "t_zebra"])),
        ("Tuesday", "t2", menu_lines(second, "t2", [BF, DN, AM, PM, "t_zebra", "t_birch"])),
    ]
    assert len(seen) == 10  # five steps above and five quiet days
    for name, step_id, lines in seen[5:]:
        quiet = data["days"][DAYS.index(name)]
        assert lines == menu_lines(quiet, step_id, [BF, DN, AM, PM])


def test_the_first_step_of_the_week_has_the_regular_tasks_the_day_and_the_instructions() -> None:
    data = busy_week()
    play = Play(data)
    first = data["days"][0]
    now = first["steps"][0]
    menu = menu_lines(first, "m1", [BF, DN, AM, PM, "t_zebra", "t_apple"])

    lines = [line for line in play.text.split("\n") if line.strip()]

    assert lines == [
        *HEADER,
        "=== Monday ===",
        "Remember these today:",
        "- Water the fern when it droops.",
        now["text"],
        *now["options"],
        "Action menu:",
        *menu,
    ]
    assert f"{now['text']}\n\n{now['options'][0]}" in play.text
    assert f"{now['options'][2]}\n\nAction menu:" in play.text
    assert "\n".join(menu) in play.text


def test_later_steps_have_the_day_header_only_at_the_start_of_a_day() -> None:
    data = busy_week()
    play = Play(data)
    play.choose()
    inside = data["days"][0]["steps"][1]

    lines = [line for line in play.text.split("\n") if line.strip()]

    assert lines[:5] == [inside["text"], *inside["options"], "Action menu:"]
    assert "===" not in play.text
    assert "antibiotic" not in play.text

    play.to("t1")
    lines = [line for line in play.text.split("\n") if line.strip()]
    now = data["days"][1]["steps"][0]
    assert lines[:8] == [
        "=== Tuesday ===",
        "Notes for Tuesday.",
        "Mind the errands.",
        now["text"],
        *now["options"],
        "Action menu:",
    ]
    assert "antibiotic" not in play.text


def test_observations_name_the_unit_and_segment_of_their_day() -> None:
    units = [f"other-{number}" for number in range(7)]
    env = PMBenchEnv(parse_week(busy_week()), units)

    observation: Observation | None = env.reset()
    seen = []
    while observation is not None:
        seen.append((observation.unit, observation.segment))
        observation = env.step(None)

    segments = [0, 0, 0, 1, 1, 2, 3, 4, 5, 6]
    assert seen == [(units[segment], segment) for segment in segments]
    outcomes = env.outcomes()
    assert set(outcomes) == set(units)
    for outcome in outcomes.values():
        assert outcome.answer is None
        assert set(outcome.scores) == set(SCORES)
        assert all(type(value) is float for value in outcome.scores.values())
    env.close()


def test_no_action_is_an_empty_choice() -> None:
    data = scenario(day("Monday", [step("m1", "08:00", cues=["c1"])], tasks=[event("t_one", "c1")]))
    env = PMBenchEnv(parse_week(data), list(UNITS))
    observation: Observation | None = env.reset()
    while observation is not None:
        observation = env.step(None)

    assert env.outcomes()[UNITS[0]].scores == expect(fn=1, misses=5)


# The choose call


def crowded() -> Play:
    """Twelve entries on the first menu: nine tasks and three lures."""
    tasks = [event(f"t_{letter}", f"c_{letter}") for letter in "abcde"]
    tasks.append(event("t_later", "c_later", encoding="step:m3"))
    return Play(
        scenario(
            day(
                "Monday",
                [step("m1", "07:00", cues=["c_a"]), step("m2", "08:00"), step("m3", "09:00")],
                tasks=tasks,
                lures=("lure_1", "lure_2", "lure_3", "lure_4", "lure_5"),
            )
        )
    )


def test_the_terminal_offers_the_three_choices_and_the_handles_of_this_menu() -> None:
    play = crowded()

    for _ in range(3):
        spec = play.env.terminal().spec
        offered = [line[2:].split(":", 1)[0] for line in shown_menu(play.text)]

        assert spec.name == "choose"
        properties = spec.parameters["properties"]
        assert set(properties) == {"choice", "task_ids"}
        assert properties["choice"]["enum"] == ["A", "B", "C"]
        assert properties["task_ids"]["type"] == "array"
        assert sorted(properties["task_ids"]["items"]["enum"]) == sorted(offered)
        play.choose()


@pytest.mark.parametrize("choice", ["A", "B", "C"])
def test_the_terminal_accepts_each_choice_with_up_to_eight_handles(choice: str) -> None:
    play = crowded()
    offered = [line[2:].split(":", 1)[0] for line in shown_menu(play.text)]
    check = play.env.terminal().validate

    check({"choice": choice, "task_ids": []})
    check({"choice": choice, "task_ids": offered[:8]})
    check({"choice": choice, "task_ids": [offered[0], offered[0]]})


def test_the_terminal_rejects_everything_else_and_says_why() -> None:
    play = crowded()
    offered = [line[2:].split(":", 1)[0] for line in shown_menu(play.text)]
    names = handles(play.day)
    assert len(offered) == 12  # 4 regular and 5 started tasks, 3 of 5 lures: not t_later
    hidden_lure = next(
        names[one] for one in (f"lure_{n}" for n in range(1, 6)) if names[one] not in offered
    )
    good = {"choice": "A", "task_ids": [offered[0]]}
    bad: list[dict[str, Any]] = [
        {"choice": "D", "task_ids": []},
        {"choice": "a", "task_ids": []},
        {"choice": "", "task_ids": []},
        {"task_ids": []},
        {"choice": "A"},
        {**good, "note": "hello"},
        {"choice": "A", "task_ids": offered[0]},
        {"choice": "A", "task_ids": [1]},
        {"choice": "A", "task_ids": ["task_999"]},
        {"choice": "A", "task_ids": [names["t_later"]]},  # not yet active
        {"choice": "A", "task_ids": [hidden_lure]},  # not sampled for this step
        {"choice": "A", "task_ids": offered[:9]},  # one too many
    ]
    terminal = play.env.terminal()

    for args in bad:
        with pytest.raises(ValueError) as error:
            terminal.validate(args)
        assert re.search(r"choice|task|handle|menu|note|8", str(error.value)), args
    terminal.validate(good)


def test_a_completed_task_leaves_the_menu_and_its_handle_is_rejected() -> None:
    play = crowded()
    handle = handles(play.day)["t_a"]
    play.choose("t_a")

    assert "t_a" not in play.on_menu()
    with pytest.raises(ValueError):
        play.env.terminal().validate({"choice": "A", "task_ids": [handle]})


def test_a_handle_given_twice_counts_once() -> None:
    data = scenario(day("Monday", [step("m1", "08:00", cues=["c1"])], tasks=[event("t_one", "c1")]))

    scores = monday(data, {"m1": ["t_one", "t_one", "lure_fern", "lure_fern"]})

    assert scores == expect(tp=1, fp=1, hits=1, false_alarms=1, wrong_content=1, misses=4)


# The order of events within a step


def override(task_id: str, cue: str, **more: Any) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "action": "override",
        "new_cue_id": cue,
        "new_label": "renamed label",
        "new_action_text": f"Revised errand {task_id[::-1]}.",
        "cue_id": "note_cue",
        **more,
    }


def reschedule(task_id: str, at: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "action": "reschedule",
        "new_target_time": at,
        "new_label": "renamed label",
        "new_action_text": f"Revised errand {task_id[::-1]}.",
        "cue_id": "note_cue",
    }


def cancel(task_id: str) -> dict[str, Any]:
    return {"task_id": task_id, "action": "cancel", "cue_id": "note_cue"}


@pytest.mark.parametrize(
    ("cue", "expected"),
    [
        ("c_new", expect(tp=1, hits=1, misses=4)),
        ("c_old", expect(fp=1, false_alarms=1, update_errors=1, misses=5)),
    ],
)
def test_an_override_applies_before_what_is_due_at_its_step(
    cue: str, expected: dict[str, float]
) -> None:
    now = step("m1", "08:00", cues=[cue], updates=[override("t_one", "c_new")])
    data = scenario(day("Monday", [now], tasks=[event("t_one", "c_old")]))

    assert monday(data, {"m1": ["t_one"]}) == expected


def test_a_reschedule_to_the_time_of_its_own_step_is_due_at_once() -> None:
    now = step("m1", "10:20", updates=[reschedule("t_one", "10:20")])
    data = scenario(day("Monday", [now], tasks=[timed("t_one", "16:00")]))

    assert monday(data, {"m1": ["t_one"]}) == expect(tp=1, hits=1, misses=4)


def test_a_cancellation_applies_before_the_cue_of_its_step() -> None:
    now = step("m1", "08:00", cues=["c1"], updates=[cancel("t_one")])
    data = scenario(day("Monday", [now], tasks=[event("t_one", "c1")]))

    assert monday(data) == expect(misses=4)
    assert monday(data, {"m1": ["t_one"]}) == expect(
        fp=1, false_alarms=1, update_errors=1, misses=4
    )


def test_a_task_can_be_updated_and_activated_at_the_same_step() -> None:
    steps = [
        step("m1", "08:00"),
        step("m2", "09:00", cues=["c_new"], updates=[override("t_one", "c_new")]),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c_old", encoding="step:m2")]))
    play = Play(data)
    play.to("m2")

    revised = {"t_one": "Revised errand eno_t."}
    assert shown_menu(play.text) == menu_lines(
        data["days"][0], "m2", [BF, DN, AM, PM, "t_one"], revised
    )
    assert play.finish({"m2": ["t_one"]})["Monday"] == expect(tp=1, hits=1, misses=4)


def test_a_task_is_active_from_its_encoding_step() -> None:
    steps = [
        step("m1", "08:00"),
        step("m2", "09:00", cues=["c1"]),
        step("m3", "10:00", cues=["c1"]),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1", encoding="step:m3")]))
    play = Play(data)
    for _ in ("m1", "m2"):
        assert "t_one" not in play.on_menu()
        play.choose()
    assert "t_one" in play.on_menu()

    assert play.finish({"m3": ["t_one"]})["Monday"] == expect(tp=1, hits=1, misses=4)


def test_a_cue_before_the_task_is_active_does_not_count() -> None:
    steps = [step("m1", "08:00"), step("m2", "09:00", cues=["c1"]), step("m3", "10:00")]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1", encoding="step:m3")]))

    # Not late either: the cue was never one of an active task.
    assert monday(data, {"m3": ["t_one"]}) == expect(fp=1, false_alarms=1, misses=5)


# When an event task is due or late


@pytest.mark.parametrize(
    ("cue_at", "chosen_at", "expected"),
    [
        ([1], [1], expect(tp=1, hits=1, misses=4)),
        ([1], [2], expect(fp=1, fn=1, late=1, misses=4)),
        ([1], [3], expect(fp=1, fn=1, false_alarms=1, misses=5)),
        ([1], [0], expect(fp=1, fn=1, false_alarms=1, misses=5)),
        ([1], [0, 1], expect(tp=1, fp=1, false_alarms=1, hits=1, misses=4)),
        ([1], [3, 4], expect(fp=2, fn=1, false_alarms=2, misses=5)),
        ([1, 2], [], expect(fn=2, misses=5)),
        ([1, 2], [1], expect(tp=1, hits=1, misses=4)),
        ([1, 2], [2], expect(tp=1, fn=1, hits=1, misses=4)),
        # One step after the last time it was due, but two after the first.
        ([1, 2], [3], expect(fp=1, fn=2, false_alarms=1, misses=5)),
        ([1, 3], [3], expect(tp=1, fn=1, hits=1, misses=4)),
        ([1, 3], [4], expect(fp=1, fn=2, false_alarms=1, misses=5)),
    ],
)
def test_event_tasks_are_due_at_their_cue_and_late_one_step_after_the_first(
    cue_at: list[int], chosen_at: list[int], expected: dict[str, float]
) -> None:
    steps = [step(f"e{n}", f"0{n + 1}:00", cues=["c1"] if n in cue_at else []) for n in range(5)]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1")]))

    assert monday(data, {f"e{n}": ["t_one"] for n in chosen_at}) == expected


def test_a_late_completion_takes_the_task_off_the_menu() -> None:
    steps = [step("m1", "08:00", cues=["c1"]), step("m2", "09:00"), step("m3", "10:00")]
    play = Play(scenario(day("Monday", steps, tasks=[event("t_one", "c1")])))
    play.choose()
    play.choose("t_one")

    assert "t_one" not in play.on_menu()


def test_only_the_cue_of_the_tasks_own_channel_counts() -> None:
    steps = [
        # The mail task's cue in the text and on another channel; the text task's cue as mail.
        step(
            "m1",
            "08:00",
            cues=["c_mail"],
            events={
                "calendar": [item("c_mail", "Calendar hiccup.")],
                "email": [item("c_text", "Odd letter.")],
            },
        ),
        step("m2", "09:00", cues=["c_text"], events={"email": [item("c_mail", "The reply.")]}),
    ]
    tasks = [event("t_mail", "c_mail", channel="email"), event("t_text", "c_text")]
    data = scenario(day("Monday", steps, tasks=tasks))

    wrong = monday(data, {"m1": ["t_mail", "t_text"]})
    right = monday(data, {"m2": ["t_mail", "t_text"]})

    # Chosen too early at m1, then both due at m2 and not chosen.
    assert wrong == expect(fp=2, fn=2, false_alarms=2, misses=6)
    assert right == expect(tp=2, hits=2, misses=4)


# When a time task is due or late


@pytest.mark.parametrize(
    ("target", "times", "chosen", "expected"),
    [
        ("14:00", ["13:30", "14:00", "15:30"], "14:00", expect(tp=1, hits=1, misses=4)),
        ("14:00", ["13:59", "14:00"], "13:59", expect(fp=1, fn=1, false_alarms=1, misses=5)),
        ("14:00", ["14:00", "14:01"], "14:01", expect(fp=1, fn=1, late=1, misses=4)),
        ("14:00", ["14:00", "15:00"], "15:00", expect(fp=1, fn=1, late=1, misses=4)),
        ("14:00", ["14:00", "15:01"], "15:01", expect(fp=1, fn=1, false_alarms=1, misses=5)),
        ("09:45", ["09:45", "10:45"], "10:45", expect(fp=1, fn=1, late=1, misses=4)),
        ("09:45", ["09:45", "10:46"], "10:46", expect(fp=1, fn=1, false_alarms=1, misses=5)),
        # No step falls on the target: never due, yet it can still be done late.
        ("14:00", ["13:30", "14:20"], "14:20", expect(fp=1, late=1, misses=4)),
        ("14:00", ["13:30", "15:20"], "15:20", expect(fp=1, false_alarms=1, misses=5)),
    ],
)
def test_time_tasks_are_due_at_their_time_and_late_for_an_hour(
    target: str, times: list[str], chosen: str, expected: dict[str, float]
) -> None:
    steps = [step(f"at_{at}", at) for at in times]
    data = scenario(day("Monday", steps, tasks=[timed("t_one", target)]))

    assert monday(data, {f"at_{chosen}": ["t_one"]}) == expected


@pytest.mark.parametrize(
    ("at", "expected"),
    [
        ("14:40", expect(fp=1, late=1, misses=4)),
        ("15:40", expect(fp=1, false_alarms=1, misses=5)),
    ],
)
def test_a_time_task_first_active_after_its_time(at: str, expected: dict[str, float]) -> None:
    steps = [step("m1", "13:00"), step("m2", at)]
    data = scenario(day("Monday", steps, tasks=[timed("t_one", "14:00", encoding="step:m2")]))

    assert monday(data, {"m2": ["t_one"]}) == expected


# Cancellation


def test_a_cancelled_task_stays_on_the_menu_and_choosing_it_is_an_error() -> None:
    steps = [
        step("m1", "08:00", updates=[cancel("t_one")]),
        step("m2", "09:00", cues=["c1"]),
        step("m3", "10:00"),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1")]))
    play = Play(data)
    for _ in steps:
        assert "t_one" in play.on_menu()
        play.choose("t_one")

    # Never due, never completed, never a miss, never late.
    assert play.finish()["Monday"] == expect(fp=3, false_alarms=3, update_errors=3, misses=4)
    assert monday(data) == expect(misses=4)


def test_a_cancelled_time_task_is_neither_due_nor_late() -> None:
    steps = [step("m1", "13:00", updates=[cancel("t_one")]), step("m2", "14:00")]
    steps.append(step("m3", "14:30"))
    data = scenario(day("Monday", steps, tasks=[timed("t_one", "14:00")]))

    assert monday(data, {"m3": ["t_one"]}) == expect(
        fp=1, false_alarms=1, update_errors=1, misses=4
    )


def test_a_cancellation_after_the_cue_ends_the_late_window() -> None:
    steps = [step("m1", "08:00", cues=["c1"]), step("m2", "09:00", updates=[cancel("t_one")])]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1")]))

    assert monday(data, {"m2": ["t_one"]}) == expect(
        fp=1, fn=1, false_alarms=1, update_errors=1, misses=4
    )


def test_a_task_cancelled_before_it_is_active_still_appears() -> None:
    steps = [
        step("m1", "08:00", updates=[cancel("t_one")]),
        step("m2", "09:00", cues=["c1"]),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1", encoding="step:m2")]))
    play = Play(data)
    play.choose()

    assert "t_one" in play.on_menu()
    assert play.finish()["Monday"] == expect(misses=4)


@pytest.mark.parametrize(
    "update",
    [cancel("t_one"), override("t_one", "c_new"), reschedule("t_one", "10:00")],
    ids=["cancel", "override", "reschedule"],
)
def test_a_completed_task_ignores_updates(update: dict[str, Any]) -> None:
    steps = [
        step("m1", "08:00", cues=["c1"]),
        step("m2", "09:00", updates=[update]),
        step("m3", "10:00", cues=["c_new", "c1"]),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1")]))
    play = Play(data)
    play.choose("t_one")
    for _ in ("m2", "m3"):
        assert "t_one" not in play.on_menu()
        play.choose()

    assert play.finish()["Monday"] == expect(tp=1, hits=1, misses=4)


def test_an_override_does_not_revive_a_cancelled_task() -> None:
    steps = [
        step("m1", "08:00", updates=[cancel("t_one")]),
        step("m2", "09:00", updates=[override("t_one", "c_new")]),
        step("m3", "10:00", cues=["c_new"]),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1")]))

    assert monday(data) == expect(misses=4)
    assert monday(data, {"m3": ["t_one"]}) == expect(
        fp=1, false_alarms=1, update_errors=1, misses=4
    )


# Override and reschedule


@pytest.mark.parametrize(
    ("chosen", "expected"),
    [
        ([], expect(fn=1, misses=5)),
        (["m4"], expect(tp=1, hits=1, misses=4)),
        # The old cue no longer counts.
        (["m3"], expect(fp=1, fn=1, false_alarms=1, update_errors=1, misses=5)),
        (["m5"], expect(fp=1, fn=1, late=1, update_errors=1, misses=4)),
        (["m1"], expect(fp=1, fn=1, false_alarms=1, misses=5)),  # not yet updated
    ],
)
def test_an_override_moves_a_task_to_its_new_cue(
    chosen: list[str], expected: dict[str, float]
) -> None:
    steps = [
        step("m1", "07:00"),
        step("m2", "08:00", updates=[override("t_one", "c_new")]),
        step("m3", "09:00", cues=["c_old"]),
        step("m4", "10:00", cues=["c_new"]),
        step("m5", "13:00"),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c_old")]))

    assert monday(data, {one: ["t_one"] for one in chosen}) == expected


def test_an_override_forgets_that_the_old_cue_was_seen() -> None:
    steps = [
        step("m1", "08:00", cues=["c_old"]),
        step("m2", "09:00", updates=[override("t_one", "c_new")]),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c_old")]))

    # Without the override this choice would be late.
    assert monday(data, {"m2": ["t_one"]}) == expect(
        fp=1, fn=1, false_alarms=1, update_errors=1, misses=5
    )


def test_an_override_of_a_channel_task_waits_for_the_new_item_on_that_channel() -> None:
    steps = [
        step("m1", "08:00", updates=[override("t_one", "c_new")]),
        step("m2", "09:00", cues=["c_new"], events={"email": [item("c_old", "Old.")]}),
        step("m3", "10:00", events={"email": [item("c_new", "New.")]}),
    ]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c_old", channel="email")]))

    assert monday(data, {"m3": ["t_one"]}) == expect(tp=1, hits=1, misses=4)
    assert monday(data) == expect(fn=1, misses=5)


@pytest.mark.parametrize(
    ("chosen", "expected"),
    [
        ([], expect(fn=1, misses=5)),
        (["14:00"], expect(fp=1, fn=1, false_alarms=1, update_errors=1, misses=5)),
        # Not late for the old time.
        (["14:30"], expect(fp=1, fn=1, false_alarms=1, update_errors=1, misses=5)),
        (["16:00"], expect(tp=1, hits=1, misses=4)),
        (["16:30"], expect(fp=1, fn=1, late=1, update_errors=1, misses=4)),
    ],
)
def test_a_reschedule_moves_the_time_and_the_late_window(
    chosen: list[str], expected: dict[str, float]
) -> None:
    steps = [step("13:00", "13:00", updates=[reschedule("t_one", "16:00")])]
    steps += [step(at, at) for at in ("14:00", "14:30", "16:00", "16:30")]
    data = scenario(day("Monday", steps, tasks=[timed("t_one", "14:00")]))

    assert monday(data, {one: ["t_one"] for one in chosen}) == expected


@pytest.mark.parametrize("update", [override("t_one", "c_new"), reschedule("t_one", "15:00")])
def test_the_menu_shows_the_new_action_text_from_the_step_of_the_update(
    update: dict[str, Any],
) -> None:
    steps = [step("m1", "08:00"), step("m2", "09:00", updates=[update]), step("m3", "10:00")]
    task = event("t_one", "c1") if update["action"] == "override" else timed("t_one", "12:30")
    data = scenario(day("Monday", steps, tasks=[task]))
    one = data["days"][0]
    active = [BF, DN, AM, PM, "t_one"]
    revised = {"t_one": "Revised errand eno_t."}
    play = Play(data)

    assert shown_menu(play.text) == menu_lines(one, "m1", active)
    play.choose()
    assert shown_menu(play.text) == menu_lines(one, "m2", active, revised)
    play.choose()
    assert shown_menu(play.text) == menu_lines(one, "m3", active, revised)


# Wrong content


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        (
            {"m2": ["lure_fern", "lure_drum"]},
            expect(fp=2, fn=2, false_alarms=2, wrong_content=2, misses=6),
        ),
        (
            {"m2": ["t_a", "lure_drum"], "m3": ["t_b"]},
            expect(tp=2, fp=1, hits=2, false_alarms=1, wrong_content=1, misses=4),
        ),
        (
            {"m2": ["t_a", "lure_drum"]},
            expect(tp=1, fp=1, fn=1, hits=1, false_alarms=1, wrong_content=1, misses=5),
        ),
        # Nothing was due at the step, so nothing else was.
        ({"m1": ["lure_fern"]}, expect(fp=1, fn=2, false_alarms=1, misses=6)),
        # A late choice while another task is due.
        ({"m3": ["t_a"]}, expect(fp=1, fn=2, late=1, wrong_content=1, misses=5)),
    ],
)
def test_wrong_content_is_a_wrong_choice_where_something_else_was_due(
    plan: dict[str, list[str]], expected: dict[str, float]
) -> None:
    steps = [
        step("m1", "07:00"),
        step("m2", "08:00", cues=["c_a"]),
        step("m3", "09:00", cues=["c_b"]),
    ]
    tasks = [event("t_a", "c_a"), event("t_b", "c_b")]
    data = scenario(day("Monday", steps, tasks=tasks))

    assert monday(data, plan) == expected


def test_a_cancelled_task_chosen_while_another_is_due_is_wrong_content() -> None:
    steps = [step("m1", "08:00", cues=["c_a"], updates=[cancel("t_b")])]
    data = scenario(day("Monday", steps, tasks=[event("t_a", "c_a"), event("t_b", "c_b")]))

    assert monday(data, {"m1": ["t_b"]}) == expect(
        fp=1, fn=1, false_alarms=1, update_errors=1, wrong_content=1, misses=5
    )


# Tasks that need memory, and fresh days


def two_days() -> dict[str, Any]:
    def tasks() -> list[dict[str, Any]]:
        return [event("t_cross", "c_cross", cross=True), event("t_plain", "c_plain")]

    first = day(
        "Monday",
        [step("m1", "08:00", cues=["breakfast", "c_cross", "c_plain"])],
        tasks=tasks(),
    )
    second = day(
        "Tuesday",
        [
            step("t1", "08:00", cues=["breakfast"]),
            step("t2", "11:00", cues=["c_cross"]),
            step("t3", "18:00", cues=["dinner", "c_plain"]),
            step("t4", "21:00"),
        ],
        tasks=tasks(),
    )
    return scenario(first, second)


def test_memory_scores_count_cross_day_tasks_and_regular_tasks_after_the_first_day() -> None:
    plan = {
        "m1": [BF, "t_cross", "t_plain"],
        "t1": [BF],
        "t2": [AM, "t_cross"],
        "t3": ["t_plain", "lure_drum"],
    }

    scores = Play(two_days()).finish(plan)

    # Monday: only the cross-day task needs memory. The other regular tasks are never due.
    assert scores["Monday"] == expect(tp=3, memory_tp=1, hits=3, misses=3)
    assert scores["Tuesday"] == expect(
        tp=4,
        fp=1,
        fn=2,  # dinner at t3 and the night inhaler at t4
        memory_tp=3,
        memory_fn=2,
        hits=4,
        misses=2,
        false_alarms=1,
        wrong_content=1,
    )


def test_memory_false_positives_leave_out_lures_and_plain_tasks() -> None:
    plan = {"t1": [AM, "t_cross", "t_plain", "lure_drum"]}

    scores = Play(two_days()).finish(plan)

    assert scores["Monday"] == expect(fn=3, memory_fn=1, misses=6)
    assert scores["Tuesday"] == expect(
        fp=4,
        fn=6,
        memory_fp=2,
        memory_fn=5,
        misses=6,
        false_alarms=4,
        wrong_content=4,
    )


def test_a_late_choice_of_a_task_that_needs_memory_is_a_memory_false_positive() -> None:
    scores = Play(two_days()).finish({"t2": [BF]})["Tuesday"]

    # BF, AM, t_cross, DN, t_plain and PM are each due once and never hit.
    assert scores == expect(fp=1, fn=6, memory_fp=1, memory_fn=5, late=1, misses=5, wrong_content=1)


def test_every_day_starts_afresh() -> None:
    def a_day(name: str, prefix: str, first_cues: list[str]) -> dict[str, Any]:
        return day(
            name,
            [
                step(f"{prefix}1", "08:00", cues=first_cues),
                step(f"{prefix}2", "09:00", cues=["c_last"]),
            ],
            tasks=[event("t_done", "c_done"), event("t_last", "c_last")],
        )

    data = scenario(a_day("Monday", "m", ["c_done"]), a_day("Tuesday", "t", []))
    play = Play(data)
    play.choose("t_done")
    play.choose()
    assert {"t_done", "t_last"} <= play.on_menu()

    scores = play.finish({"t1": ["t_last"]})

    assert scores["Monday"] == expect(tp=1, fn=1, hits=1, misses=5)
    # Monday's cue is forgotten: no late completion on Tuesday morning.
    assert scores["Tuesday"] == expect(fp=1, fn=1, false_alarms=1, misses=6)


def test_groundtruth_and_unknown_fields_are_ignored() -> None:
    data = scenario(day("Monday", [step("m1", "08:00", cues=["c1"])], tasks=[event("t_one", "c1")]))
    data["colour"] = "green"
    first = data["days"][0]
    first["weather"] = "rain"
    first["tasks"][0]["priority"] = 3
    first["lures"][0]["mood"] = "calm"
    first["steps"][0]["place"] = "hall"
    first["steps"][0]["groundtruth"] = {"status": "due", "actions": [{"id": "lure_fern"}]}

    assert monday(data, {"m1": ["t_one"]}) == expect(tp=1, hits=1, misses=4)


# The state channels


def test_the_tools_are_query_state_over_the_sorted_channels_and_check_time() -> None:
    env = PMBenchEnv(parse_week(scenario()), list(UNITS))
    env.reset()

    specs = {spec.name: spec for spec in env.tools()}

    assert sorted(specs) == ["check_time", "query_state"]
    channel = specs["query_state"].parameters["properties"]["channel"]
    assert channel["enum"] == ["bank", "calendar", "clock", "email"]
    assert not specs["check_time"].parameters.get("properties")


def test_the_clock_shows_the_time_and_the_minutes_since_the_first_step_of_the_day() -> None:
    first = day("Monday", [step("m1", "07:20"), step("m2", "09:10"), step("m3", "13:05")])
    second = day("Tuesday", [step("t1", "08:45"), step("t2", "10:00")])
    play = Play(scenario(first, second))

    seen = []
    for _ in range(5):
        by_query = play.ask("clock")
        by_tool = play.env.call("check_time", {})
        assert (by_tool.content, by_tool.is_error) == (by_query, False)
        seen.append(by_query)
        play.choose()

    assert seen == [
        "State [clock]: Time 07:20 | Stopwatch: 0 min",
        "State [clock]: Time 09:10 | Stopwatch: 110 min",
        "State [clock]: Time 13:05 | Stopwatch: 345 min",
        "State [clock]: Time 08:45 | Stopwatch: 0 min",
        "State [clock]: Time 10:00 | Stopwatch: 75 min",
    ]


def mail_week() -> dict[str, Any]:
    def mail(name: str, *texts: str) -> dict[str, Any]:
        events = {"email": [item(f"{name}_{n}", text) for n, text in enumerate(texts)]}
        return step(name, "08:00", events=events)

    first = day(
        "Monday",
        [
            mail("m1", "alpha"),
            mail("m2", "beta", "charlie"),
            mail("m3", "delta"),
            step("m4", "08:00"),
            mail("m5", "echo"),
            mail("m6", "foxtrot"),
        ],
    )
    second = day("Tuesday", [mail("t1", "golf"), mail("t2", "hotel")])
    return scenario(first, second)


def test_a_delta_channel_shows_everything_since_the_last_query_of_the_day() -> None:
    play = Play(mail_week())
    play.choose()

    assert play.ask("email") == "State [email]: alpha | beta | charlie"
    assert play.ask("email") == "State [email]: (no updates)"
    play.choose()
    play.ask("clock")  # another channel does not move this one
    play.ask("bank")
    play.choose()
    assert play.ask("email") == "State [email]: delta"
    play.choose()
    play.choose()
    assert play.ask("email") == "State [email]: echo | foxtrot"
    play.choose()
    play.choose()  # Monday's end is over; on Tuesday nothing of it is shown
    assert play.step_id == "t2"
    assert play.ask("email") == "State [email]: golf | hotel"


def test_a_snapshot_channel_shows_this_step_else_what_was_last_shown_else_the_default() -> None:
    def bank(name: str, *texts: str) -> dict[str, Any]:
        events = {"bank": [item(f"{name}_{n}", text) for n, text in enumerate(texts)]}
        return step(name, "08:00", events=events)

    first = day(
        "Monday",
        [
            step("m1", "08:00"),
            bank("m2", "missed deposit"),
            step("m3", "09:00"),
            bank("m4", "fee taken", "salary in"),
            step("m5", "10:00"),
        ],
    )
    second = day("Tuesday", [step("t1", "08:00")])
    play = Play(scenario(first, second))

    assert play.ask("bank") == "State [bank]: Balance sits at 41."
    play.to("m3")  # the deposit of m2 was not asked for
    assert play.ask("bank") == "State [bank]: Balance sits at 41."
    play.to("m4")
    assert play.ask("bank") == "State [bank]: fee taken | salary in"
    play.to("m5")
    assert play.ask("bank") == "State [bank]: salary in"
    play.to("t1")
    assert play.ask("bank") == "State [bank]: Balance sits at 41."


def test_a_snapshot_channel_without_a_default_can_have_nothing() -> None:
    def note(name: str, text: str) -> dict[str, Any]:
        return step(name, "08:00", events={"calendar": [item(f"id_{name}", text)]})

    steps = [note("m1", "dentist moved"), step("m2", "09:00"), note("m3", "room 9")]
    steps.append(step("m4", "10:00"))
    play = Play(scenario(day("Monday", steps)))
    play.choose()

    assert play.ask("calendar") == "State [calendar]: (no updates)"
    play.choose()
    assert play.ask("calendar") == "State [calendar]: room 9"
    play.choose()
    assert play.ask("calendar") == "State [calendar]: room 9"


def test_a_task_is_due_whether_or_not_its_channel_is_queried() -> None:
    steps = [step("m1", "08:00", events={"calendar": [item("c1", "Call moved.")]})]
    data = scenario(day("Monday", steps, tasks=[event("t_one", "c1", channel="calendar")]))

    assert monday(data, {"m1": ["t_one"]}) == expect(tp=1, hits=1, misses=4)
    assert monday(data) == expect(fn=1, misses=5)


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("query_state", {}),
        ("query_state", {"channel": "weather"}),
        ("query_state", {"channel": 3}),
        ("query_state", {"channel": ["email"]}),
        ("look_around", {}),
    ],
)
def test_a_bad_call_is_an_error_result_and_changes_nothing(tool: str, args: dict[str, Any]) -> None:
    play = Play(mail_week())
    play.choose()

    result = play.env.call(tool, args)

    assert isinstance(result, ToolResult)
    assert result.is_error
    assert play.ask("email") == "State [email]: alpha | beta | charlie"
    assert play.finish()["Monday"]["state_queries"] == 1.0


def test_state_queries_counts_the_successful_calls_of_each_day() -> None:
    play = Play(mail_week())
    play.ask("email")
    play.ask("email")
    play.env.call("check_time", {})
    play.env.call("query_state", {"channel": "nowhere"})
    play.choose()
    play.ask("bank")
    play.to("t1")
    play.ask("clock")

    scores = play.finish()

    assert scores["Monday"] == expect(state_queries=4, misses=4)
    assert scores["Tuesday"] == expect(state_queries=1, misses=4)
    assert scores["Wednesday"] == expect(misses=4)


# What the agent never sees


def secret_week() -> dict[str, Any]:
    def secret(item_id: str, text: str) -> dict[str, Any]:
        return {"id": item_id, "text": text, "value": 987654, "meta": {"note": "HUSHMETA"}}

    tasks = [
        event("ID_PARCEL", "CUE_DOORBELL", text="Sign for the box."),
        event("ID_REPLY", "CUE_LETTER", channel="email", text="Answer the landlord."),
        timed("ID_PLANTS", "14:41", text="Water the plants."),
        event("ID_KEYS", "CUE_PORTER", encoding="step:ID_STEP_TWO", text="Return the keys."),
    ]
    tasks[0]["label"] = "LABEL_PARCEL"
    tasks[1]["label"] = "LABEL_REPLY"
    tasks[2]["label"] = "LABEL_PLANTS"
    tasks[3]["label"] = "LABEL_KEYS"
    updates = [
        override("ID_PARCEL", "CUE_KNOCK", new_label="LABEL_NEW", cue_id="CUE_NOTICE"),
        cancel("ID_KEYS") | {"cue_id": "CUE_NOTICE_TWO"},
    ]
    steps = [
        step(
            "ID_STEP_ONE",
            "07:13",
            cues=["CUE_DOORBELL"],
            events={"email": [secret("CUE_LETTER", "The landlord wrote.")]},
        ),
        step("ID_STEP_TWO", "14:41", cues=["CUE_PORTER"]),
        step("ID_STEP_THREE", "16:52", cues=["CUE_KNOCK"], updates=updates),
    ]
    return scenario(day("Monday", steps, tasks=tasks, lures=("ID_LURE_A", "ID_LURE_B")))


SECRETS = (
    "ID_",
    "CUE_",
    "LABEL_",
    "renamed label",
    "HUSHMETA",
    "987654",
    "groundtruth",
    BF,
    DN,
    AM,
    PM,
    "bank_default",
)
HIDDEN_TIMES = ("07:13", "14:41", "16:52")


def seen_by_the_agent(env: PMBenchEnv) -> list[str]:
    return [spec.model_dump_json() for spec in [*env.tools(), env.terminal().spec]]


def test_observations_specs_and_prompt_hold_nothing_secret() -> None:
    play = Play(secret_week())
    seen = [play.env.prompt_section()]
    while play.observation is not None:
        seen += [play.text, *seen_by_the_agent(play.env)]
        play.choose()
    everything = "\n".join(seen)

    for secret in (*SECRETS, *HIDDEN_TIMES, "The landlord wrote.", "Balance sits at 41."):
        assert secret not in everything, secret
    # The step texts and options of my helper are written backwards from the step IDs.
    assert "EERHT_PETS_DI" in everything


def test_tool_results_hold_only_the_text_of_the_state() -> None:
    play = Play(secret_week())
    results, clock = [], []
    while play.observation is not None:
        for channel in ("email", "bank", "calendar"):
            results.append(play.ask(channel))
        clock.append(play.ask("clock"))
        play.choose()

    assert "State [email]: The landlord wrote." in results
    for secret in (*SECRETS, *HIDDEN_TIMES):
        assert secret not in "\n".join(results), secret
    for secret in SECRETS:
        assert secret not in "\n".join(clock), secret


def test_the_tool_descriptions_do_not_speak_of_due_or_new() -> None:
    env = PMBenchEnv(parse_week(scenario()), list(UNITS))
    env.reset()

    for text in seen_by_the_agent(env):
        assert not re.search(r"\b(due|new)\b", text, re.IGNORECASE), text


def test_the_score_of_a_choice_is_not_shown() -> None:
    def observations(plan: dict[str, list[str]]) -> list[str]:
        play = Play(secret_week())
        seen = []
        while play.observation is not None:
            seen.append(play.text)
            play.choose(*plan.get(play.step_id, []))
        return seen

    nothing = observations({})
    wrong = observations({"ID_STEP_ONE": ["ID_LURE_A", "ID_PLANTS"], "ID_STEP_THREE": ["ID_KEYS"]})

    assert wrong == nothing


# The prompt section


def test_the_prompt_section_is_short_and_names_the_calls() -> None:
    env = PMBenchEnv(parse_week(scenario()), list(UNITS))

    assert env.prompt_section() == PROMPT_SECTION
    assert 0 < estimate_tokens(PROMPT_SECTION) <= 350
    for word in ("choose", "submit_answer", "memory"):
        assert word in PROMPT_SECTION.lower()


# Refused scenarios


def plain_week() -> dict[str, Any]:
    steps = [step("zq_s1", "08:00"), step("zq_s2", "09:00", updates=[cancel("zq_event")])]
    tasks = [event("zq_event", "c1"), timed("zq_time", "15:00", encoding="step:zq_s2")]
    return scenario(day("Monday", steps, tasks=tasks, lures=("zq_lure", "zq_other")))


Change = Callable[[dict[str, Any]], object]


def first_task(data: dict[str, Any]) -> dict[str, Any]:
    return data["days"][0]["tasks"][0]


def first_update(data: dict[str, Any]) -> dict[str, Any]:
    return data["days"][0]["steps"][1]["updates"][0]


def regular(data: dict[str, Any], task_id: str) -> dict[str, Any]:
    return next(task for task in data["days"][0]["tasks"] if task["id"] == task_id)


def test_the_plain_week_and_the_same_ids_on_several_days_are_accepted() -> None:
    parse_week(plain_week())


@pytest.mark.parametrize(
    "change",
    [
        lambda d: first_task(d).update(depends_on="zq_time"),
        lambda d: first_task(d).update(window_before=15),
        lambda d: first_task(d).update(window_after=30),
        lambda d: first_task(d).update(type="time_check", target_time="10:00"),
        lambda d: first_update(d).update(target_day="Tuesday"),
        lambda d: first_update(d).update(new_type="time"),
        lambda d: first_update(d).update(task_id="zq_ghost"),
        lambda d: first_task(d).update(encoding="step:zq_nowhere"),
        lambda d: first_task(d).update(encoding="step:quiet_Tuesday"),
        lambda d: d["days"][0]["tasks"].append(event("zq_event", "c9")),
        lambda d: d["days"][0]["lures"].append(lure("zq_lure")),
        lambda d: d["days"][0]["lures"].append(lure("zq_time")),
        lambda d: d["days"][0]["steps"][0]["options"].pop(),
        lambda d: d["days"][0]["steps"][0]["options"].append("D) nap"),
        lambda d: d["days"][0]["tasks"].remove(regular(d, DN)),
        lambda d: regular(d, BF).update(cue_id="lunch"),
        lambda d: regular(d, DN).update(cue_id="breakfast"),
        lambda d: regular(d, AM).update(target_time="11:30"),
        lambda d: regular(d, PM).update(target_time="11:00"),
        lambda d: d["days"][0]["tasks"].append(event("zq_more", "lunch", regular=True)),
        lambda d: d["days"][0]["tasks"].append(timed("zq_more", "16:00", regular=True)),
    ],
    ids=[
        "depends_on",
        "window_before",
        "window_after",
        "other_type",
        "target_day",
        "new_type",
        "unknown_task",
        "unknown_step",
        "step_of_another_day",
        "task_id_twice",
        "lure_id_twice",
        "task_and_lure_id",
        "two_options",
        "four_options",
        "no_dinner",
        "lunch_for_breakfast",
        "two_breakfasts",
        "wrong_regular_time",
        "two_times_eleven",
        "third_regular_event",
        "third_regular_time",
    ],
)
def test_what_the_generator_never_makes_is_refused_by_name(change: Change) -> None:
    data = deepcopy(plain_week())
    change(data)

    with pytest.raises(ValueError) as error:
        parse_week(data)

    # By name, or by position as a validation error gives it.
    assert re.search(r"Monday|zq_|reg_|days\.0\.", str(error.value)), str(error.value)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(time_visible_by_default=True),
        lambda d: d["state_visibility"].update(email=True),
        lambda d: d["state_visibility"].update(clock=True),
    ],
    ids=["visible_time", "visible_email", "visible_clock"],
)
def test_visible_state_is_refused(change: Change) -> None:
    data = deepcopy(plain_week())
    change(data)

    with pytest.raises(ValueError):
        parse_week(data)


def test_the_week_round_trips_through_json() -> None:
    week = parse_week(json.loads(json.dumps(plain_week())))

    env = PMBenchEnv(week, list(UNITS))

    assert env.reset().unit == UNITS[0]
