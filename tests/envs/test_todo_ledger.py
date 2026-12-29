"""Tests for memh.envs.todo_ledger: a list of at most five open tasks, always in view.

The cases every memory system passes are in ``tests/contract``.
"""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import memh.envs
from memh.agent.loop import AgentLoop
from memh.envs.todo_ledger import LedgerItem, TodoLedger
from memh.memory.base import MemoryClosedError, MemorySystem, RunContext
from memh.models.fake import FakeModel, say, use
from memh.schema import Message, Phase, StepContext, ToolResult, estimate_tokens
from memh.trace import Recorder, TraceWriter

TOOL = "update_ledger"
HEADING = "Your todo ledger:\n"
CONTEXT = RunContext(run_id="r", arm="todo-ledger")
FIELDS = ("task_id", "when", "status", "notes")

DONE = [
    "done",
    "completed",
    "finished",
    "cancelled",
    "canceled",
    "Done",
    "  DONE  ",
    "Completed\n",
    "\tFINISHED",
    " Cancelled ",
    "CanceLed",
]
NOT_DONE = ["open", "Pending", "not done", "undone", "done?", "almost finished", "complete", ""]


def full(task_id: str, when: str = "", status: str = "open", notes: str = "") -> dict[str, str]:
    return {"task_id": task_id, "when": when, "status": status, "notes": notes}


def numbered(count: int, start: int = 1) -> list[dict[str, str]]:
    return [{"task_id": f"task_{number}"} for number in range(start, start + count)]


def opened() -> TodoLedger:
    ledger = TodoLedger()
    ledger.open(CONTEXT, "inst-1", None)
    return ledger


@pytest.fixture
def ledger() -> Iterator[TodoLedger]:
    made = opened()
    yield made
    made.close()


def update(ledger: TodoLedger, items: Any) -> ToolResult:
    return ledger.call(TOOL, {"items": items})


def stored(ledger: TodoLedger, items: list[dict[str, str]]) -> list[dict[str, str]]:
    """Update the ledger, which must work, and return the items the result shows."""
    result = update(ledger, items)
    assert not result.is_error, result.content
    assert result.source_ids is None
    data: dict[str, list[dict[str, str]]] = json.loads(result.content)
    assert list(data) == ["items"]
    return data["items"]


def at_step(ledger: TodoLedger, step: int, phase: Phase = "env") -> list[Message]:
    messages = [Message(role="user", content="What now?")]
    return ledger.context_injection(StepContext(phase=phase, step=step, messages=messages))


def shown(ledger: TodoLedger) -> list[dict[str, str]]:
    """The items the agent sees at the first step of a loop run."""
    (message,) = at_step(ledger, 1)
    assert message.role == "user"
    assert message.content.startswith(HEADING)
    data: dict[str, list[dict[str, str]]] = json.loads(message.content.removeprefix(HEADING))
    assert list(data) == ["items"]
    return data["items"]


def refused(ledger: TodoLedger, tool: str, args: dict[str, Any]) -> None:
    """The call is an error result and the ledger stays as it was."""
    before = shown(ledger)

    result = ledger.call(tool, args)

    assert result.is_error
    assert result.content
    assert result.source_ids is None
    assert shown(ledger) == before


# The package and the types


def test_the_package_has_a_docstring() -> None:
    assert memh.envs.__doc__


def test_the_ledger_is_a_memory_system_with_a_name() -> None:
    ledger = TodoLedger()

    assert isinstance(ledger, MemorySystem)
    assert (ledger.name, ledger.version) == ("todo-ledger", "1")
    assert TodoLedger.MAX_ITEMS == 5


def test_an_item_has_defaults() -> None:
    item = LedgerItem(task_id="task_7")

    assert (item.task_id, item.when, item.status, item.notes) == ("task_7", "", "open", "")


def test_an_item_keeps_what_it_is_given() -> None:
    item = LedgerItem(task_id="t", when="Tue 09:00", status="waiting", notes="after task_2")

    assert item.model_dump() == full("t", "Tue 09:00", "waiting", "after task_2")


@pytest.mark.parametrize("fields", [{}, {"when": "noon"}, {"task_id": "t", "priority": "1"}])
def test_an_item_needs_a_task_id_and_takes_no_other_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        LedgerItem(**fields)


@pytest.mark.parametrize("name", FIELDS)
def test_an_item_is_frozen(name: str) -> None:
    item = LedgerItem(task_id="t")

    with pytest.raises(ValidationError):
        setattr(item, name, "other")


# The tool and the prompt


def resolved(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """``schema``, or the definition it refers to."""
    if "$ref" in schema:
        definition: dict[str, Any] = root["$defs"][schema["$ref"].rsplit("/", 1)[1]]
        return definition
    return schema


def test_there_is_one_tool_with_the_schema_of_the_list() -> None:
    (spec,) = TodoLedger().tools()

    assert spec.name == TOOL
    assert spec.parameters["type"] == "object"
    assert list(spec.parameters["properties"]) == ["items"]
    assert spec.parameters["required"] == ["items"]
    items = spec.parameters["properties"]["items"]
    assert items["type"] == "array"
    assert items["maxItems"] == 5
    item = resolved(items["items"], spec.parameters)
    assert item["type"] == "object"
    assert set(item["properties"]) == set(FIELDS)
    assert all(item["properties"][name]["type"] == "string" for name in FIELDS)
    assert item["required"] == ["task_id"]
    assert item["additionalProperties"] is False


def test_the_description_says_how_the_list_is_updated() -> None:
    (spec,) = TodoLedger().tools()
    text = spec.description.lower()

    assert "replace" in text
    assert "five" in text or "5" in text
    assert any(word in text for word in ("finished", "done", "completed"))
    assert "remov" in text or "drop" in text


def test_the_prompt_section_is_short_and_says_what_lasts() -> None:
    section = TodoLedger().prompt_section()
    text = section.lower()

    assert estimate_tokens(section) <= 300
    assert "ledger" in text
    assert "only" in text
    assert "five" in text or "5" in text
    assert "step" in text


# Updating


def test_the_result_has_all_four_fields_in_the_given_order(ledger: TodoLedger) -> None:
    given = [
        {"task_id": "task_9", "when": "day 2, 14:00"},
        {"task_id": "task_1", "notes": "when the door opens"},
        {"task_id": "task_5", "status": "waiting"},
        {"task_id": "Task_5", "when": "w", "status": "blocked", "notes": 'é "q"\nline'},
    ]
    expected = [
        full("task_9", when="day 2, 14:00"),
        full("task_1", notes="when the door opens"),
        full("task_5", status="waiting"),
        full("Task_5", "w", "blocked", 'é "q"\nline'),
    ]

    assert stored(ledger, given) == expected
    assert shown(ledger) == expected


def test_an_update_replaces_the_whole_list(ledger: TodoLedger) -> None:
    stored(ledger, [{"task_id": "a", "notes": "old"}, {"task_id": "b"}])

    assert stored(ledger, [{"task_id": "c"}]) == [full("c")]
    assert shown(ledger) == [full("c")]
    # Nothing of the old item with the same id is carried over.
    stored(ledger, [{"task_id": "a", "notes": "old"}])
    assert stored(ledger, [{"task_id": "a"}]) == [full("a")]
    assert stored(ledger, []) == []
    assert shown(ledger) == []


@pytest.mark.parametrize("count", [1, 4, 5])
def test_up_to_five_items_fit(ledger: TodoLedger, count: int) -> None:
    expected = [full(item["task_id"]) for item in numbered(count)]

    assert stored(ledger, numbered(count)) == expected
    assert shown(ledger) == expected


@pytest.mark.parametrize("status", DONE)
def test_a_finished_item_is_dropped(ledger: TodoLedger, status: str) -> None:
    given = [{"task_id": "a"}, {"task_id": "b", "status": status}, {"task_id": "c"}]

    assert stored(ledger, given) == [full("a"), full("c")]
    assert shown(ledger) == [full("a"), full("c")]


@pytest.mark.parametrize("status", NOT_DONE)
def test_other_statuses_are_kept_as_given(ledger: TodoLedger, status: str) -> None:
    assert stored(ledger, [{"task_id": "a", "status": status}]) == [full("a", status=status)]


def test_dropping_every_item_empties_the_ledger(ledger: TodoLedger) -> None:
    stored(ledger, numbered(2))

    assert stored(ledger, [{"task_id": "task_1", "status": "done"}]) == []
    assert shown(ledger) == []


def test_five_items_are_counted_after_the_finished_ones(ledger: TodoLedger) -> None:
    finished = [
        {"task_id": "old_1", "status": "done"},
        {"task_id": "old_2", "status": "Canceled"},
        {"task_id": "old_3", "status": " completed "},
    ]
    given = [finished[0], *numbered(3), finished[1], *numbered(2, start=4), finished[2]]

    assert stored(ledger, given) == [full(f"task_{number}") for number in range(1, 6)]


# The agent's mistakes


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("add_item", {"items": []}),
        ("", {"items": []}),
        ("close", {}),
        (TOOL, {}),
        (TOOL, {"item": []}),
        (TOOL, {"items": [], "append": True}),
    ],
    ids=["unknown", "empty-name", "method-name", "missing", "misnamed", "extra"],
)
def test_a_wrong_tool_or_wrong_arguments_change_nothing(
    ledger: TodoLedger, tool: str, args: dict[str, Any]
) -> None:
    stored(ledger, [{"task_id": "keep", "notes": "n"}])

    refused(ledger, tool, args)


@pytest.mark.parametrize(
    "items",
    [
        None,
        3,
        "task_1",
        '[{"task_id": "a"}]',
        {"task_id": "a"},
        ["a"],
        [None],
        [7],
        [[{"task_id": "a"}]],
    ],
)
def test_items_of_the_wrong_type_change_nothing(ledger: TodoLedger, items: Any) -> None:
    stored(ledger, [{"task_id": "keep"}])

    refused(ledger, TOOL, {"items": items})


@pytest.mark.parametrize(
    "item",
    [
        {},
        {"notes": "no id"},
        {"task_id": ""},
        {"task_id": 4},
        {"task_id": None},
        {"task_id": True},
        {"task_id": ["b"]},
        {"task_id": "b", "when": 900},
        {"task_id": "b", "when": None},
        {"task_id": "b", "status": False},
        {"task_id": "b", "status": None},
        {"task_id": "b", "notes": ["x"]},
        {"task_id": "b", "priority": "high"},
        {"task_id": "b", "status": "done", "priority": "high"},
    ],
)
def test_one_bad_item_refuses_the_whole_list(ledger: TodoLedger, item: dict[str, Any]) -> None:
    stored(ledger, [{"task_id": "keep"}])

    refused(ledger, TOOL, {"items": [{"task_id": "fine"}, item]})


@pytest.mark.parametrize(
    "items",
    [
        [{"task_id": "a"}, {"task_id": "a"}],
        [{"task_id": "a", "when": "1"}, {"task_id": "b"}, {"task_id": "a", "when": "2"}],
        numbered(6),
        numbered(9),
        [{"task_id": "old", "status": "done"}, *numbered(6)],
    ],
    ids=["twice", "twice-apart", "six", "nine", "six-and-a-finished-one"],
)
def test_repeated_ids_and_too_many_items_change_nothing(
    ledger: TodoLedger, items: list[dict[str, str]]
) -> None:
    stored(ledger, [{"task_id": "keep", "when": "soon"}])

    refused(ledger, TOOL, {"items": items})


# What the agent is shown


def test_an_empty_ledger_is_shown_too(ledger: TodoLedger) -> None:
    (message,) = at_step(ledger, 1)

    assert message.role == "user"
    assert message.content.startswith(HEADING + "{")
    assert json.loads(message.content.removeprefix(HEADING)) == {"items": []}


@pytest.mark.parametrize("phase", ["internalize", "answer", "tta", "env"])
def test_the_ledger_is_shown_at_the_first_step_only(ledger: TodoLedger, phase: Phase) -> None:
    stored(ledger, [{"task_id": "a"}])

    for _ in range(2):  # every loop run has a first step
        (message,) = at_step(ledger, 1, phase)
        data = json.loads(message.content.removeprefix(HEADING))
        assert data == {"items": [full("a")]}
    for step in (2, 3, 12):
        assert at_step(ledger, step, phase) == []


def test_in_the_loop_the_ledger_opens_each_run(ledger: TodoLedger, tmp_path: Path) -> None:
    client = FakeModel(
        [use((TOOL, {"items": [{"task_id": "task_3"}]})), say("noted"), say("still noted")]
    )
    writer = TraceWriter(tmp_path / "traces")
    loop = AgentLoop(client, Recorder(writer, "s", {}))
    start = [Message(role="user", content="Day 1.")]

    first = loop.run(memory=ledger, messages=start, phase="env", max_steps=4, seed=1)
    second = loop.run(memory=ledger, messages=start, phase="env", max_steps=4, seed=1)
    writer.close()

    def injected(messages: list[Message]) -> list[dict[str, Any]]:
        return [
            json.loads(message.content.removeprefix(HEADING))
            for message in messages
            if message.content.startswith(HEADING)
        ]

    assert first.turns == 2
    assert injected(first.messages) == [{"items": []}]
    (result,) = [message for message in first.messages if message.role == "tool"]
    assert json.loads(result.content) == {"items": [full("task_3")]}
    assert injected(second.messages) == [{"items": [full("task_3")]}]


# No background work


def test_there_is_nothing_in_the_background(ledger: TodoLedger) -> None:
    stored(ledger, numbered(3))

    for timeout_s in (0.0, 5.0):
        status = ledger.quiesce(timeout_s)
        assert (status.done, status.pending) == (True, 0)
        assert 0 <= status.waited_s < 1
    assert ledger.pending() == 0
    assert ledger.usage() == []


# Snapshots


@pytest.mark.parametrize("count", [0, 1, 5])
@pytest.mark.parametrize("pause", [False, True])
def test_a_snapshot_brings_the_ledger_back(
    ledger: TodoLedger, tmp_path: Path, count: int, pause: bool
) -> None:
    given = [{**item, "notes": f"note é {item['task_id']}"} for item in numbered(count)]
    expected = stored(ledger, given)
    path = tmp_path / "deep" / "er" / "snap"

    ledger.snapshot(path)
    stored(ledger, [{"task_id": "later"}])

    assert path.is_dir()
    other = opened()
    stored(other, [{"task_id": "mine"}])
    for memory in (ledger, other):
        memory.restore(path, pause_background=pause)
        assert shown(memory) == expected
    # Changing a restored ledger leaves the snapshot alone.
    stored(other, [{"task_id": "changed"}])
    ledger.restore(path)
    assert shown(ledger) == expected
    other.close()


@pytest.mark.parametrize("kind", ["empty", "filled", "file", "snapshot"])
def test_a_snapshot_needs_a_new_path(ledger: TodoLedger, tmp_path: Path, kind: str) -> None:
    path = tmp_path / "taken"
    if kind == "file":
        path.write_text("mine")
    elif kind == "snapshot":
        stored(ledger, [{"task_id": "first"}])
        ledger.snapshot(path)
    else:
        path.mkdir()
        if kind == "filled":
            (path / "other.txt").write_text("mine")
    stored(ledger, [{"task_id": "second"}])

    with pytest.raises(FileExistsError):
        ledger.snapshot(path)

    if kind == "empty":
        assert list(path.iterdir()) == []
    elif kind == "filled":
        assert [(entry.name, entry.read_text()) for entry in path.iterdir()] == [
            ("other.txt", "mine")
        ]
    elif kind == "file":
        assert path.read_text() == "mine"
    else:
        ledger.restore(path)
        assert shown(ledger) == [full("first")]


@pytest.mark.parametrize("kind", ["missing", "empty", "unrelated", "file"])
def test_restoring_from_no_snapshot_changes_nothing(
    ledger: TodoLedger, tmp_path: Path, kind: str
) -> None:
    path = tmp_path / "not-a-snapshot"
    if kind == "file":
        path.write_text('{"items": []}')
    elif kind != "missing":
        path.mkdir()
        if kind == "unrelated":
            (path / "other.txt").write_text("mine")
    stored(ledger, [{"task_id": "keep"}])

    with pytest.raises(FileNotFoundError):
        ledger.restore(path)

    assert shown(ledger) == [full("keep")]


# Sessions


@pytest.mark.parametrize("was_opened", [False, True])
def test_use_without_a_session_is_an_error(tmp_path: Path, was_opened: bool) -> None:
    donor = opened()
    donor.snapshot(tmp_path / "snap")
    donor.close()
    ledger = TodoLedger()
    if was_opened:
        ledger.open(CONTEXT, "inst-1", None)
        ledger.close()

    calls: list[Callable[[], object]] = [
        lambda: update(ledger, []),
        lambda: ledger.call(TOOL, {"items": "bad"}),
        lambda: at_step(ledger, 1),
        lambda: at_step(ledger, 2),
        lambda: ledger.quiesce(1.0),
        ledger.pending,
        ledger.usage,
        lambda: ledger.snapshot(tmp_path / "new"),
        lambda: ledger.restore(tmp_path / "snap"),
    ]
    for call in calls:
        with pytest.raises(MemoryClosedError):
            call()

    assert not (tmp_path / "new").exists()
    assert [spec.name for spec in ledger.tools()] == [TOOL]
    assert ledger.prompt_section()
    ledger.close()
    ledger.close()


def test_opening_twice_is_an_error_and_keeps_the_ledger(ledger: TodoLedger) -> None:
    stored(ledger, [{"task_id": "keep"}])

    with pytest.raises(RuntimeError):
        ledger.open(CONTEXT, "inst-2", None)

    assert shown(ledger) == [full("keep")]


def test_a_new_session_is_empty(ledger: TodoLedger) -> None:
    stored(ledger, numbered(5))

    ledger.close()
    ledger.open(CONTEXT, "inst-2", None)

    assert shown(ledger) == []


def test_two_ledgers_do_not_share_items(ledger: TodoLedger) -> None:
    other = opened()
    stored(ledger, [{"task_id": "a"}])

    assert shown(other) == []
    stored(other, [{"task_id": "b"}])
    assert shown(ledger) == [full("a")]
    other.close()
