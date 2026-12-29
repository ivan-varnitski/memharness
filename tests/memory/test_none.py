"""Tests for memh.memory.none: an agent without memory."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from memh.memory.base import MemoryClosedError, MemorySystem, RunContext
from memh.memory.none import NoMemory
from memh.schema import Message, StepContext, ToolResult


def opened(instance: str = "inst-1") -> NoMemory:
    memory = NoMemory()
    memory.open(RunContext(run_id="r", arm="none"), instance, None)
    return memory


def step(phase: Any = "answer", number: int = 1) -> StepContext:
    messages = [Message(role="user", content="Which colour is the door?")]
    return StepContext(phase=phase, step=number, messages=messages)


def test_it_is_a_memory_system_named_none() -> None:
    memory = NoMemory()

    assert isinstance(memory, MemorySystem)
    assert (memory.name, memory.version) == ("none", "1")


def test_it_offers_the_agent_nothing() -> None:
    memory = opened()

    assert memory.tools() == []
    assert memory.prompt_section() == ""
    for phase in ("internalize", "answer"):
        for number in (0, 1, 7):
            assert memory.context_injection(step(phase, number)) == []
    assert memory.usage() == []
    assert memory.pending() == 0
    memory.close()


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("read_file", {"path": "a.md"}),
        ("remember", {"text": "the heron waits"}),
        ("close", {}),
        ("__init__", {"x": 1}),
        ("", {}),
    ],
)
def test_every_tool_call_is_an_error_result(tool: str, args: dict[str, Any]) -> None:
    memory = opened()

    result = memory.call(tool, args)

    assert isinstance(result, ToolResult)
    assert result.is_error
    assert result.content
    # The session is still there.
    assert memory.pending() == 0
    memory.close()


@pytest.mark.parametrize("timeout_s", [0, 0.1, 600.0])
def test_quiesce_is_done_at_once(timeout_s: float) -> None:
    memory = opened()

    status = memory.quiesce(timeout_s)

    assert (status.done, status.pending) == (True, 0)
    assert 0 <= status.waited_s < 1
    memory.close()


@pytest.mark.parametrize("parts", [("snap",), ("a", "b", "snap")])
def test_a_snapshot_is_an_empty_directory_with_its_parents(
    tmp_path: Path, parts: tuple[str, ...]
) -> None:
    memory = opened()
    path = tmp_path.joinpath(*parts)

    memory.snapshot(path)

    assert path.is_dir()
    assert list(path.iterdir()) == []
    memory.close()


@pytest.mark.parametrize("kind", ["empty directory", "full directory", "file"])
def test_a_snapshot_onto_an_existing_path_is_refused(tmp_path: Path, kind: str) -> None:
    memory = opened()
    path = tmp_path / "snap"
    if kind == "file":
        path.write_text("kept")
    else:
        path.mkdir()
        if kind == "full directory":
            (path / "note").write_text("kept")

    with pytest.raises(FileExistsError):
        memory.snapshot(path)

    if kind == "file":
        assert path.read_text() == "kept"
    elif kind == "full directory":
        assert (path / "note").read_text() == "kept"
    memory.close()


@pytest.mark.parametrize("pause_background", [False, True])
def test_a_snapshot_is_restored_in_this_and_another_session(
    tmp_path: Path, pause_background: bool
) -> None:
    first, second = opened("inst-1"), opened("inst-2")
    first.snapshot(tmp_path / "snap")

    for memory in (first, second, first):
        memory.restore(tmp_path / "snap", pause_background=pause_background)
        assert (memory.pending(), memory.usage(), memory.tools()) == (0, [], [])

    assert (tmp_path / "snap").is_dir()
    first.close()
    second.close()


@pytest.mark.parametrize("kind", ["absent", "file"])
def test_restore_of_what_is_not_a_directory_fails(tmp_path: Path, kind: str) -> None:
    memory = opened()
    path = tmp_path / "snap"
    if kind == "file":
        path.write_text("not a snapshot")

    with pytest.raises(FileNotFoundError):
        memory.restore(path)
    memory.close()


@pytest.mark.parametrize("was_opened", [False, True])
def test_use_without_a_session_is_an_error(tmp_path: Path, was_opened: bool) -> None:
    donor = opened()
    donor.snapshot(tmp_path / "snap")
    memory = NoMemory()
    if was_opened:
        memory.open(RunContext(run_id="r", arm="none"), "inst-1", None)
        memory.close()
    calls: list[Callable[[], object]] = [
        lambda: memory.call("read_file", {}),
        lambda: memory.context_injection(step()),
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
    # These three need no session.
    assert memory.tools() == []
    assert memory.prompt_section() == ""
    memory.close()
    memory.close()
    donor.close()


def test_opening_twice_is_an_error_and_a_closed_memory_opens_again() -> None:
    context = RunContext(run_id="r", arm="none")
    memory = opened()

    with pytest.raises(RuntimeError):
        memory.open(context, "inst-2", None)
    assert memory.pending() == 0

    memory.close()
    memory.close()
    memory.open(context, "inst-3", None)
    assert memory.pending() == 0
    memory.close()
