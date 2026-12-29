"""Cases every ``MemorySystem`` must pass.

Where a case is about pending work, a system without background work has nothing pending, and
the same assertions then hold trivially.
"""

import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from memh.memory.base import MemoryClosedError, MemorySystem
from memh.schema import Message, StepContext, ToolResult, ToolSpec, UsageRecord

WAIT_S = 10.0

HERON = "the heron waits by the weir"
BADGER = "a badger dug under the fence"
OTTER = "one otter swims past the mill"
MARTEN = "some marten sleeps in the loft"


def bounded(action: Callable[[], Any], timeout_s: float = WAIT_S) -> Any:
    """Run ``action`` in a thread and fail, rather than hang, if it does not return."""
    outcome: list[tuple[bool, Any]] = []

    def run() -> None:
        try:
            outcome.append((True, action()))
        except BaseException as error:  # handed to the test thread
            outcome.append((False, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout_s)
    assert not thread.is_alive(), "the call did not return in time"
    succeeded, value = outcome[0]
    if not succeeded:
        raise value
    return value


def finish(memory: MemorySystem) -> None:
    """Wait for the background work of ``memory``."""
    status = memory.quiesce(WAIT_S)
    assert (status.done, status.pending) == (True, 0)
    assert memory.pending() == 0


def counts(records: list[UsageRecord]) -> list[tuple[str, int, int, int]]:
    return [(r.model, r.tokens_in, r.tokens_out, r.calls) for r in records]


def test_is_a_memory_system(system: Any) -> None:
    memory = system.new()

    assert isinstance(memory, MemorySystem)
    assert isinstance(memory.name, str) and memory.name
    assert isinstance(memory.version, str) and memory.version


def test_tool_specs_are_valid(system: Any) -> None:
    memory = system.opened()
    specs = memory.tools()

    assert specs and all(isinstance(spec, ToolSpec) for spec in specs)
    names = [spec.name for spec in specs]
    assert len(set(names)) == len(names)
    for spec in specs:
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", spec.name)
        assert spec.description
        assert spec.parameters["type"] == "object"
        assert set(spec.parameters.get("required", [])) <= set(spec.parameters["properties"])


def test_prompt_section_is_not_empty(system: Any) -> None:
    memory = system.opened()

    assert memory.prompt_section().strip()


@pytest.mark.parametrize("tool", ["no_such_tool", "", "close", "__init__"])
def test_unknown_tool_is_an_error_result(system: Any, tool: str) -> None:
    memory = system.opened()

    result = memory.call(tool, {"x": 1})

    assert isinstance(result, ToolResult)
    assert result.is_error
    assert result.content


def test_what_was_saved_is_found_after_quiesce(system: Any) -> None:
    memory = system.opened()
    for text in (HERON, BADGER, OTTER):
        system.save(memory, text)

    finish(memory)

    assert system.find(memory, "heron") == [HERON]
    assert system.find(memory, "badger") == [BADGER]
    assert system.find(memory, "otter") == [OTTER]
    assert system.find(memory, "marten") == []


def test_context_injection_is_a_list_of_messages(system: Any) -> None:
    memory = system.opened()
    system.save(memory, HERON)
    finish(memory)
    step = StepContext(phase="answer", step=1, messages=[Message(role="user", content="heron?")])

    messages = memory.context_injection(step)

    assert isinstance(messages, list)
    assert all(isinstance(message, Message) for message in messages)


def test_sessions_are_new_and_do_not_see_each_other(system: Any) -> None:
    first = system.opened()
    system.save(first, HERON)
    finish(first)
    second = system.opened()

    assert system.find(second, "heron") == []
    system.save(second, BADGER)
    finish(second)

    assert system.find(second, "badger") == [BADGER]
    assert system.find(second, "heron") == []
    assert system.find(first, "heron") == [HERON]
    assert system.find(first, "badger") == []

    first.close()
    system.open(first)
    assert first.pending() == 0
    assert system.find(first, "heron") == []
    assert system.find(second, "badger") == [BADGER]


def test_restore_brings_back_the_old_and_drops_the_new(system: Any, tmp_path: Path) -> None:
    live = system.opened()
    system.save(live, HERON)
    system.save(live, BADGER)
    finish(live)
    live.snapshot(tmp_path / "snap")
    second = system.opened()
    system.save(second, MARTEN)

    for memory in (live, live, second, second):
        system.save(memory, OTTER)
        finish(memory)
        assert system.find(memory, "otter") == [OTTER]

        memory.restore(tmp_path / "snap")
        finish(memory)

        assert system.find(memory, "heron") == [HERON]
        assert system.find(memory, "badger") == [BADGER]
        assert system.find(memory, "otter") == []
        assert system.find(memory, "marten") == []


def test_snapshot_with_work_pending_neither_waits_nor_disturbs(system: Any, tmp_path: Path) -> None:
    system.hold()
    live = system.opened()
    control = system.opened()  # the same work, never snapshotted
    for memory in (live, control):
        system.save(memory, HERON)
        system.save(memory, BADGER)
    pending = control.pending()

    bounded(lambda: live.snapshot(tmp_path / "snap"))

    assert (tmp_path / "snap").is_dir()
    assert live.pending() == pending
    copy = system.opened()
    copy.restore(tmp_path / "snap")
    assert copy.pending() == pending

    system.release()
    for memory in (live, control, copy):
        finish(memory)

    for memory in (live, control, copy):
        assert system.find(memory, "heron") == [HERON]
        assert system.find(memory, "badger") == [BADGER]
    assert counts(live.usage()) == counts(control.usage())
    assert counts(copy.usage()) == counts(control.usage())


def test_paused_restore_into_a_second_session_stays_frozen(system: Any, tmp_path: Path) -> None:
    system.hold()
    live = system.opened()
    system.save(live, HERON)
    system.save(live, BADGER)
    pending = live.pending()
    live.snapshot(tmp_path / "snap")
    frozen = system.opened()
    frozen.restore(tmp_path / "snap", pause_background=True)
    assert frozen.pending() == pending

    system.release()
    finish(live)

    status = frozen.quiesce(0.1)
    assert (status.done, status.pending) == (pending == 0, pending)
    assert frozen.pending() == pending
    assert system.find(frozen, "heron") == ([] if pending else [HERON])
    assert system.find(live, "heron") == [HERON]
    assert system.find(live, "badger") == [BADGER]

    system.save(live, OTTER)
    system.save(frozen, MARTEN)
    finish(live)
    frozen.quiesce(0.1)

    assert system.find(frozen, "otter") == []
    assert system.find(live, "marten") == []
    assert system.find(live, "otter") == [OTTER]


def test_quiesce_zero_returns_at_once_and_is_truthful(system: Any) -> None:
    system.hold()
    memory = system.opened()
    system.save(memory, HERON)
    system.save(memory, BADGER)

    status = bounded(lambda: memory.quiesce(0))

    assert status.pending == memory.pending()
    assert status.done is (status.pending == 0)
    assert 0 <= status.waited_s < 1
    assert system.find(memory, "heron") == ([] if status.pending else [HERON])

    system.release()
    finish(memory)
    status = bounded(lambda: memory.quiesce(0))
    assert (status.done, status.pending) == (True, 0)
    assert system.find(memory, "heron") == [HERON]


def test_usage_has_one_record_per_model_and_is_in_the_snapshot(system: Any, tmp_path: Path) -> None:
    live = system.opened()
    system.save(live, HERON)
    system.save(live, BADGER)
    finish(live)
    saved = live.usage()
    models = [record.model for record in saved]
    assert len(set(models)) == len(models)
    live.snapshot(tmp_path / "snap")

    system.save(live, OTTER)
    finish(live)
    second = system.opened()
    for memory in (live, second):
        memory.restore(tmp_path / "snap")
        finish(memory)

        assert memory.usage() == saved


@pytest.mark.parametrize("was_opened", [False, True])
def test_use_without_a_session_is_an_error(system: Any, tmp_path: Path, was_opened: bool) -> None:
    donor = system.opened()
    donor.snapshot(tmp_path / "snap")
    memory = system.new()
    if was_opened:
        system.open(memory)
        memory.close()
    step = StepContext(phase="answer", step=0, messages=[])
    calls: list[Callable[[], object]] = [
        lambda: memory.call("no_such_tool", {}),
        lambda: memory.context_injection(step),
        lambda: memory.quiesce(1.0),
        memory.pending,
        memory.usage,
        lambda: memory.snapshot(tmp_path / "new"),
        lambda: memory.restore(tmp_path / "snap"),
        lambda: memory.restore(tmp_path / "snap", pause_background=True),
    ]

    for call in calls:
        with pytest.raises(MemoryClosedError):
            call()

    assert not (tmp_path / "new").exists()
    memory.close()
    memory.close()
