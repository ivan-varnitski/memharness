"""The memory interface and the raw variant of FolderMemory."""

import inspect
import itertools
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import ValidationError

import memh.memory.folder as folder_module
from memh.memory.base import HarnessWritten, MemoryClosedError, MemorySystem, RunContext
from memh.memory.folder import FolderMemory, FolderVariant, render_source, source_filename
from memh.memory.folder_tools import FolderTools, ToolError
from memh.schema import (
    Message,
    QuiesceStatus,
    Scope,
    Source,
    StepContext,
    ToolResult,
    ToolSpec,
    estimate_tokens,
)

CTX = RunContext(run_id="run-1", arm="folder-raw")
TOOL_NAMES = ["list_dir", "glob", "read_file", "grep", "write_file", "edit_file"]
PROTOCOL_METHODS = {
    "open": ["ctx", "instance_id", "scope"],
    "tools": [],
    "call": ["tool", "args"],
    "prompt_section": [],
    "context_injection": ["step"],
    "quiesce": ["timeout_s"],
    "pending": [],
    "usage": [],
    "snapshot": ["path"],
    "restore": ["path", "pause_background"],
    "close": [],
}
KEYS = ["source_id", "timestamp", "platform", "participants", "scope_labels"]

_markers = itertools.count()


def make_source(**changes: Any) -> Source:
    fields: dict[str, Any] = {
        "source_id": "s1",
        "instance_id": "i1",
        "timestamp": datetime(2026, 3, 4, 5, 6, 7),
        "platform": "slack",
        "participants": ["Ann", "Bob"],
        "content": "hello\n",
    }
    return Source(**(fields | changes))


def put(path: Path, data: str | bytes = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def tree(base: Path) -> dict[str, tuple[str, bytes]]:
    """Everything under ``base``, without following links."""
    seen: dict[str, tuple[str, bytes]] = {}
    for parent, dirs, files in os.walk(base):
        for name in dirs + files:
            path = Path(parent) / name
            key = path.relative_to(base).as_posix()
            if path.is_symlink():
                seen[key] = ("link", os.fsencode(os.readlink(path)))
            elif path.is_dir():
                seen[key] = ("dir", b"")
            else:
                seen[key] = ("file", path.read_bytes())
    return seen


def ok(memory: FolderMemory, tool: str, **args: Any) -> str:
    result = memory.call(tool, args)
    assert not result.is_error, result.content
    return result.content


def root_of(memory: FolderMemory, work: Path) -> Path:
    """The session's folder, found by writing a marker file through the tools."""
    name = f"marker-{next(_markers)}.probe"
    ok(memory, "write_file", path=name, content="m")
    [marker] = list(work.rglob(name))
    marker.unlink()
    return marker.parent


def opened(work: Path, instance_id: str = "i1") -> FolderMemory:
    memory = FolderMemory("raw", work)
    memory.open(CTX, instance_id, None)
    return memory


@pytest.fixture
def work(tmp_path: Path) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    return path


@pytest.fixture
def memory(work: Path) -> FolderMemory:
    return opened(work)


@pytest.fixture
def root(memory: FolderMemory, work: Path) -> Path:
    return root_of(memory, work)


# base.py


def test_run_context_fields_frozen_and_strict() -> None:
    context = RunContext(run_id="r9", arm="brain")
    assert (context.run_id, context.arm) == ("r9", "brain")
    with pytest.raises(ValidationError):
        context.arm = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        RunContext(run_id="r", arm="a", extra="x")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        RunContext(run_id="r")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        RunContext(arm="a")  # type: ignore[call-arg]


def test_memory_closed_error_is_a_runtime_error() -> None:
    assert issubclass(MemoryClosedError, RuntimeError)
    assert MemoryClosedError is not RuntimeError


def test_memory_system_protocol_has_exactly_the_spec_members() -> None:
    members: dict[str, Any] = {name: lambda self, *a: None for name in PROTOCOL_METHODS}
    members |= {"name": "x", "version": "1"}

    assert isinstance(type("Full", (), members)(), MemorySystem)
    for missing in members:
        partial = {key: value for key, value in members.items() if key != missing}
        assert not isinstance(type("Partial", (), partial)(), MemorySystem), missing


@pytest.mark.parametrize(("method", "parameters"), PROTOCOL_METHODS.items())
def test_method_signatures(method: str, parameters: list[str]) -> None:
    for cls in (MemorySystem, FolderMemory):
        signature = inspect.signature(getattr(cls, method))
        assert list(signature.parameters) == ["self", *parameters]
        if method == "restore":
            assert signature.parameters["pause_background"].default is False


def test_harness_written_protocol(work: Path) -> None:
    class Writer:
        def write_sources(self, sources: list[Source]) -> None:
            pass

    assert isinstance(Writer(), HarnessWritten)
    assert not isinstance(object(), HarnessWritten)
    assert isinstance(FolderMemory("raw", work), HarnessWritten)


# identity, tool specs, prompt


def test_identity_before_open_and_after_close(work: Path) -> None:
    memory = FolderMemory("raw", work)
    assert isinstance(memory, MemorySystem)
    before = (memory.name, memory.version, memory.tools(), memory.prompt_section())
    memory.open(CTX, "i1", None)
    memory.close()

    assert before[:2] == ("folder-raw", "1")
    assert (memory.name, memory.version, memory.tools(), memory.prompt_section()) == before


def schema_types(schema: dict[str, Any]) -> set[str]:
    """The JSON types of a property, however optionality is spelled."""
    if "anyOf" in schema:
        return set().union(*(schema_types(option) for option in schema["anyOf"]))
    kind = schema["type"]
    return set(kind) if isinstance(kind, list) else {kind}


NO_DEFAULT = object()
SIGNATURES: dict[str, dict[str, tuple[str, Any]]] = {
    "list_dir": {"path": ("string", "."), "depth": ("integer", 1)},
    "glob": {"pattern": ("string", NO_DEFAULT)},
    "read_file": {
        "path": ("string", NO_DEFAULT),
        "start_line": ("integer", None),
        "end_line": ("integer", None),
    },
    "grep": {
        "pattern": ("string", NO_DEFAULT),
        "path": ("string", "."),
        "regex": ("boolean", True),
        "context": ("integer", 2),
        "max_results": ("integer", 50),
    },
    "write_file": {"path": ("string", NO_DEFAULT), "content": ("string", NO_DEFAULT)},
    "edit_file": {
        "path": ("string", NO_DEFAULT),
        "old_str": ("string", NO_DEFAULT),
        "new_str": ("string", NO_DEFAULT),
    },
}


def test_tool_specs_names_and_order(memory: FolderMemory) -> None:
    specs = memory.tools()
    assert all(isinstance(spec, ToolSpec) for spec in specs)
    assert [spec.name for spec in specs] == TOOL_NAMES


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_tool_spec_schema(tool: str, work: Path) -> None:
    [spec] = [spec for spec in FolderMemory("raw", work).tools() if spec.name == tool]
    expected = SIGNATURES[tool]
    parameters = spec.parameters

    assert parameters["type"] == "object"
    assert parameters["additionalProperties"] is False
    assert set(parameters["properties"]) == set(expected)
    required = [name for name, (_, default) in expected.items() if default is NO_DEFAULT]
    assert sorted(parameters.get("required", [])) == sorted(required)
    for name, (kind, default) in expected.items():
        schema = parameters["properties"][name]
        if default is NO_DEFAULT:
            assert schema_types(schema) == {kind}, name
            assert "default" not in schema, name
        elif default is None:
            assert schema_types(schema) - {"null"} == {kind}, name
            assert schema.get("default") is None, name
        else:
            assert schema_types(schema) == {kind}, name
            assert schema["default"] == default, name
            assert type(schema["default"]) is type(default), name


@pytest.mark.parametrize("tool", TOOL_NAMES)
def test_every_path_is_said_to_be_relative(tool: str, work: Path) -> None:
    [spec] = [spec for spec in FolderMemory("raw", work).tools() if spec.name == tool]

    said = {
        name: schema["description"]
        for name, schema in spec.parameters["properties"].items()
        if "description" in schema
    }
    assert set(said) == {"path"} & set(SIGNATURES[tool])
    assert all("relative" in text for text in said.values())


def test_prompt_section_is_appendix_a_without_the_delivery_sentence(work: Path) -> None:
    section = FolderMemory("raw", work).prompt_section()

    assert " ".join(section.split()) == (
        "Your memory is a folder of files. Tools: list_dir, glob, read_file, grep, "
        "write_file, edit_file. Keep source_id references next to what you save. "
        "Prefer updating existing notes over duplicating; never delete history about "
        "what was true earlier — mark it as superseded with the date."
    )
    assert estimate_tokens(section) <= 300


def test_folder_variants_are_the_three_of_the_spec() -> None:
    assert set(get_args(FolderVariant)) == {"raw", "curated", "curated+raw"}


@pytest.mark.parametrize("variant", ["curated", "curated+raw"])
def test_curated_variants_differ_from_raw_only_in_name_and_prompt(
    variant: FolderVariant, work: Path
) -> None:
    memory = FolderMemory(variant, work)
    raw = FolderMemory("raw", work)
    section = memory.prompt_section()

    assert (memory.name, memory.version) == (f"folder-{variant}", "1")
    assert memory.tools() == raw.tools()
    assert isinstance(memory, HarnessWritten)
    # Appendix A, the default folder section.
    assert " ".join(section.split()) == (
        "Your memory is a folder of files. Tools: list_dir, glob, read_file, grep, "
        "write_file, edit_file. When new material arrives, save what you may need later "
        "(you decide what and how). Keep source_id references next to what you save. "
        "Prefer updating existing notes over duplicating; never delete history about "
        "what was true earlier — mark it as superseded with the date."
    )
    assert estimate_tokens(section) <= 300


@pytest.mark.parametrize("variant", ["curated", "curated+raw"])
def test_curated_variants_keep_sources_and_notes(variant: FolderVariant, work: Path) -> None:
    memory = FolderMemory(variant, work)
    memory.open(CTX, "i1", None)

    memory.write_sources([make_source()])
    ok(memory, "write_file", path="notes.md", content="mine")

    listing = ok(memory, "glob", pattern="**/*")
    assert "sources/" in listing and "notes.md" in listing
    memory.close()


def test_folder_has_no_push_channel_or_background_work(
    memory: FolderMemory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_sleep(_: float) -> None:
        raise AssertionError("quiesce must return at once")

    monkeypatch.setattr(time, "sleep", no_sleep)
    step = StepContext(phase="answer", step=3, messages=[Message(role="user", content="q")])
    memory.write_sources([make_source()])

    assert memory.context_injection(step) == []
    assert memory.pending() == 0
    assert memory.usage() == []
    for timeout_s in (0.0, 1e9):
        assert memory.quiesce(timeout_s) == QuiesceStatus(done=True, pending=0, waited_s=0.0)


# sessions


def test_open_starts_empty_and_leaves_the_rest_of_work_dir_alone(work: Path) -> None:
    put(work / "old.txt", "keep me")
    put(work / "i1" / "secret.txt", "other data")
    before = tree(work)
    memory = FolderMemory("raw", work)
    memory.open(CTX, "i1", Scope(audience="team"))

    assert ok(memory, "list_dir", depth=5) == "(empty)"
    assert ok(memory, "glob", pattern="**/*") == "(no matches)"
    root = root_of(memory, work)
    assert root != work and root.is_relative_to(work)
    assert str(root.relative_to(work)) not in before
    memory.close()
    after = tree(work)
    assert {key: after.get(key) for key in before} == before


def test_sessions_never_share_a_folder(work: Path) -> None:
    first = opened(work, "same")
    second = opened(work, "same")
    ok(first, "write_file", path="a.txt", content="one")
    ok(second, "write_file", path="b.txt", content="two")

    assert ok(first, "glob", pattern="*") == "a.txt"
    assert ok(second, "glob", pattern="*") == "b.txt"
    roots = [root_of(first, work), root_of(second, work)]
    assert roots[0] != roots[1]
    assert not roots[0].is_relative_to(roots[1]) and not roots[1].is_relative_to(roots[0])

    second.close()
    assert ok(first, "glob", pattern="*") == "a.txt"


def test_reopening_the_same_object_gives_a_new_empty_folder(work: Path) -> None:
    memory = FolderMemory("raw", work)
    for instance_id in ("i1", "i1", "i2", "i1"):
        memory.open(CTX, instance_id, None)
        assert ok(memory, "list_dir") == "(empty)"
        ok(memory, "write_file", path="left-over.txt", content=instance_id)
        memory.write_sources([make_source()])
        memory.close()


@pytest.mark.parametrize("instance_id", ["../../escape", "a/b/c", "/abs/olute", "..", ".", "x y\n"])
def test_hostile_instance_ids_stay_under_work_dir(
    instance_id: str, work: Path, tmp_path: Path
) -> None:
    memory = opened(work, instance_id)

    assert ok(memory, "list_dir") == "(empty)"
    root = root_of(memory, tmp_path)
    assert root != work and root.resolve().is_relative_to(work.resolve())
    memory.close()
    assert work.is_dir()


@pytest.mark.parametrize("second_id", ["i1", "i2"])
def test_opening_twice_is_an_error_and_keeps_the_session(
    second_id: str, memory: FolderMemory
) -> None:
    ok(memory, "write_file", path="a.txt", content="one")

    with pytest.raises(RuntimeError):
        memory.open(CTX, second_id, None)
    assert ok(memory, "glob", pattern="*") == "a.txt"


def test_close_deletes_the_folder_and_may_be_repeated(work: Path, tmp_path: Path) -> None:
    outside = put(tmp_path / "outside" / "keep.txt", "keep")
    memory = opened(work)
    other = opened(work)
    ok(other, "write_file", path="mine.txt", content="x")
    memory.write_sources([make_source()])
    root = root_of(memory, work)
    (root / "dir-link").symlink_to(outside.parent)
    (root / "file-link").symlink_to(outside)

    memory.close()
    memory.close()

    assert not root.exists()
    assert work.is_dir()
    assert outside.read_text() == "keep"
    assert ok(other, "glob", pattern="*") == "mine.txt"


def test_close_before_open_is_fine(work: Path) -> None:
    memory = FolderMemory("raw", work)
    memory.close()
    memory.open(CTX, "i1", None)
    assert ok(memory, "list_dir") == "(empty)"


@pytest.mark.parametrize("state", ["never opened", "closed"])
def test_methods_need_an_open_session(state: str, work: Path, tmp_path: Path) -> None:
    saved = tmp_path / "saved"
    donor = opened(work)
    donor.snapshot(saved)
    memory = FolderMemory("raw", work)
    if state == "closed":
        memory.open(CTX, "i1", None)
        memory.close()
    step = StepContext(phase="answer", step=0, messages=[])
    target = tmp_path / "new-snapshot"
    before = tree(work)

    calls = [
        lambda: memory.call("list_dir", {}),
        lambda: memory.call("no_such_tool", {}),
        lambda: memory.call("write_file", {}),
        lambda: memory.context_injection(step),
        lambda: memory.quiesce(1.0),
        memory.pending,
        memory.usage,
        lambda: memory.snapshot(target),
        lambda: memory.restore(saved),
        lambda: memory.restore(saved, pause_background=True),
        lambda: memory.write_sources([make_source()]),
        lambda: memory.write_sources([]),
    ]
    for call in calls:
        with pytest.raises(MemoryClosedError):
            call()

    assert not target.exists()
    assert tree(work) == before


# tool calls

NOTES = "alpha\nneedle one\ngamma\ndelta\nepsilon\nneedle two\n"

CALLS: list[tuple[str, dict[str, Any]]] = [
    ("list_dir", {}),
    ("list_dir", {"path": "sub", "depth": 1}),
    ("list_dir", {"depth": 3}),
    ("glob", {"pattern": "**/*.md"}),
    ("read_file", {"path": "notes.md"}),
    ("read_file", {"path": "notes.md", "start_line": 3}),
    ("read_file", {"path": "notes.md", "end_line": 2}),
    ("read_file", {"path": "notes.md", "start_line": 2, "end_line": 4}),
    ("grep", {"pattern": "needle"}),
    ("grep", {"pattern": "n..dle", "context": 0, "max_results": 1}),
    ("grep", {"pattern": "n..dle", "regex": False}),
    ("grep", {"pattern": "a", "path": "sub", "context": 1}),
    ("write_file", {"path": "new/x.txt", "content": "héllo\r\n"}),
    ("edit_file", {"path": "notes.md", "old_str": "gamma", "new_str": "GAMMA"}),
]


def fill(base: Path) -> None:
    put(base / "notes.md", NOTES)
    put(base / "sub" / "deep" / "b.md", "a needle here\n")
    put(base / "sub" / "c.txt", "abc\n")


@pytest.mark.parametrize(("tool", "args"), CALLS)
def test_call_runs_the_folder_tool(
    tool: str, args: dict[str, Any], memory: FolderMemory, root: Path, tmp_path: Path
) -> None:
    reference = tmp_path / "reference"
    reference.mkdir()
    fill(reference)
    fill(root)
    expected = getattr(FolderTools(reference), tool)(**args)

    result = memory.call(tool, dict(args))

    assert isinstance(result, ToolResult)
    assert (result.is_error, result.content) == (False, expected)
    assert result.source_ids is None
    assert tree(root) == tree(reference)


@pytest.mark.parametrize(
    ("tool", "floats", "integers"),
    [
        ("list_dir", {"depth": 3.0}, {"depth": 3}),
        (
            "read_file",
            {"path": "notes.md", "start_line": 2.0, "end_line": 4.0},
            {"path": "notes.md", "start_line": 2, "end_line": 4},
        ),
        (
            "grep",
            {"pattern": "needle", "context": 1.0, "max_results": 1.0},
            {"pattern": "needle", "context": 1, "max_results": 1},
        ),
    ],
)
def test_integral_floats_are_integers(
    tool: str,
    floats: dict[str, Any],
    integers: dict[str, Any],
    memory: FolderMemory,
    root: Path,
) -> None:
    fill(root)

    assert ok(memory, tool, **floats) == ok(memory, tool, **integers)


BAD_ARGUMENTS: list[tuple[str, dict[str, Any], str]] = [
    # missing
    ("glob", {}, "pattern"),
    ("read_file", {"start_line": 1}, "path"),
    ("grep", {"path": "."}, "pattern"),
    ("write_file", {"path": "new.txt"}, "content"),
    ("write_file", {"content": "x"}, "path"),
    ("edit_file", {"path": "notes.md", "old_str": "alpha"}, "new_str"),
    ("edit_file", {"path": "notes.md", "new_str": "b"}, "old_str"),
    # extra
    ("list_dir", {"recursive": True}, "recursive"),
    ("glob", {"pattern": "*", "path": "."}, "path"),
    ("read_file", {"path": "notes.md", "limit": 3}, "limit"),
    ("grep", {"pattern": "a", "ignore_case": True}, "ignore_case"),
    ("write_file", {"path": "new.txt", "content": "x", "mode": "a"}, "mode"),
    ("edit_file", {"path": "notes.md", "old_str": "alpha", "new_str": "b", "all": 1}, "all"),
    ("list_dir", {"self": 1}, "self"),
    ("write_file", {"_invalid": '{"path": '}, "_invalid"),
    # wrong types
    ("list_dir", {"path": 1}, "path"),
    ("list_dir", {"path": None}, "path"),
    ("list_dir", {"depth": "2"}, "depth"),
    ("list_dir", {"depth": 2.5}, "depth"),
    ("list_dir", {"depth": True}, "depth"),
    ("list_dir", {"depth": None}, "depth"),
    ("list_dir", {"depth": float("inf")}, "depth"),
    ("list_dir", {"depth": float("nan")}, "depth"),
    ("glob", {"pattern": ["*"]}, "pattern"),
    ("read_file", {"path": {"name": "notes.md"}}, "path"),
    ("read_file", {"path": "notes.md", "start_line": "1"}, "start_line"),
    ("read_file", {"path": "notes.md", "end_line": 1.5}, "end_line"),
    ("read_file", {"path": "notes.md", "end_line": False}, "end_line"),
    ("grep", {"pattern": 5}, "pattern"),
    ("grep", {"pattern": "a", "regex": "false"}, "regex"),
    ("grep", {"pattern": "a", "regex": 0}, "regex"),
    ("grep", {"pattern": "a", "context": [1]}, "context"),
    ("grep", {"pattern": "a", "max_results": "5"}, "max_results"),
    ("write_file", {"path": "new.txt", "content": 7}, "content"),
    ("write_file", {"path": "new.txt", "content": None}, "content"),
    ("write_file", {"path": "new.txt", "content": b"bytes"}, "content"),
    ("write_file", {"path": Path("new.txt"), "content": "x"}, "path"),
    ("edit_file", {"path": "notes.md", "old_str": 1, "new_str": "b"}, "old_str"),
    ("edit_file", {"path": "notes.md", "old_str": "alpha", "new_str": None}, "new_str"),
]


@pytest.mark.parametrize(("tool", "args", "culprit"), BAD_ARGUMENTS)
def test_bad_arguments_give_an_error_result(
    tool: str, args: dict[str, Any], culprit: str, memory: FolderMemory, root: Path
) -> None:
    fill(root)
    before = tree(root)

    result = memory.call(tool, args)

    assert result.is_error
    assert culprit in result.content
    assert result.source_ids is None
    assert tree(root) == before


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("read_file", {"path": "missing.txt"}),
        ("read_file", {"path": "../outside.txt"}),
        ("read_file", {"path": "/etc/hosts"}),
        ("read_file", {"path": "notes.md", "start_line": 99}),
        ("list_dir", {"depth": 0}),
        ("glob", {"pattern": "../*"}),
        ("grep", {"pattern": "("}),
        ("grep", {"pattern": "a", "context": -1}),
        ("write_file", {"path": "../escape.txt", "content": "x"}),
        ("edit_file", {"path": "notes.md", "old_str": "needle", "new_str": "x"}),
        ("edit_file", {"path": "notes.md", "old_str": "absent", "new_str": "x"}),
    ],
)
def test_tool_errors_become_error_results(
    tool: str, args: dict[str, Any], memory: FolderMemory, root: Path
) -> None:
    fill(root)
    with pytest.raises(ToolError) as raised:
        getattr(FolderTools(root), tool)(**args)
    before = tree(root)

    result = memory.call(tool, args)

    assert result.is_error
    assert str(raised.value) in result.content
    assert tree(root) == before


@pytest.mark.parametrize(
    "tool",
    ["semantic_search", "delete_file", "", "Read_File", "resolve", "_size", "_run_grep"]
    + ["__init__", "__class__", "open", "close", "snapshot"],
)
def test_unknown_tool_gives_an_error_result(tool: str, memory: FolderMemory, root: Path) -> None:
    fill(root)
    before = tree(root)

    result = memory.call(tool, {"path": "."})

    assert result.is_error
    assert result.content
    assert tool in result.content
    assert tree(root) == before


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("list_dir", {"depth": 10**30}),
        ("list_dir", {"depth": 1e300}),
        ("list_dir", {"path": "a\0b"}),
        ("list_dir", {"path": "x" * 5000}),
        ("glob", {"pattern": ""}),
        ("glob", {"pattern": "\ud800"}),
        ("glob", {"pattern": "a/" * 500}),
        ("read_file", {"path": "\ud800"}),
        ("read_file", {"path": "notes.md", "start_line": 10**30}),
        ("read_file", {"path": "notes.md", "end_line": -(10**30)}),
        ("grep", {"pattern": "a", "context": 10**30}),
        ("grep", {"pattern": "a", "max_results": 10**30}),
        ("grep", {"pattern": "x" * 3_000_000}),
        ("grep", {"pattern": "\ud800"}),
        ("write_file", {"path": "f\ud800", "content": "x"}),
        ("write_file", {"path": "new.txt", "content": "\ud800"}),
        ("write_file", {"path": "notes.md/child", "content": "x"}),
        ("edit_file", {"path": "sub", "old_str": "a", "new_str": "b"}),
    ],
)
def test_extreme_arguments_never_raise(
    tool: str, args: dict[str, Any], memory: FolderMemory, root: Path
) -> None:
    fill(root)

    result = memory.call(tool, args)

    assert isinstance(result, ToolResult)
    assert result.content


@pytest.mark.parametrize("fails", [False, True])
def test_duration_is_the_measured_time_in_milliseconds(
    fails: bool, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [1000.0]
    real = FolderTools.list_dir

    @wraps(real)
    def slow(*args: Any, **kwargs: Any) -> str:
        now[0] += 0.25
        if fails:
            raise ToolError("slow failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(FolderTools, "list_dir", slow)
    memory = opened(work)
    clocks = {
        "perf_counter": lambda: now[0],
        "monotonic": lambda: now[0],
        "time": lambda: now[0],
        "perf_counter_ns": lambda: int(now[0] * 1e9),
        "monotonic_ns": lambda: int(now[0] * 1e9),
        "time_ns": lambda: int(now[0] * 1e9),
    }
    for name, fake in clocks.items():
        original = getattr(time, name)
        # `from time import ...` in the module under test must see the fake too.
        for alias, value in list(vars(folder_module).items()):
            if value is original:
                monkeypatch.setattr(folder_module, alias, fake)
        monkeypatch.setattr(time, name, fake)

    result = memory.call("list_dir", {})
    monkeypatch.undo()

    assert result.is_error is fails
    assert result.duration_ms == pytest.approx(250.0)


# file names and rendering


@pytest.mark.parametrize(
    ("changes", "name"),
    [
        ({}, "20260304T050607__slack__s1.md"),
        (
            {"timestamp": datetime(1999, 12, 31, 23, 59, 59), "platform": "git", "source_id": "c9"},
            "19991231T235959__git__c9.md",
        ),
        # the wall time as given, not converted to UTC; microseconds are dropped
        (
            {"timestamp": datetime(2026, 1, 2, 1, 0, 9, 999999, timezone(timedelta(hours=3)))},
            "20260102T010009__slack__s1.md",
        ),
        ({"timestamp": None}, "undated__slack__s1.md"),
        (
            {"platform": "Az09._-", "source_id": "D1.2_x-Y"},
            "20260304T050607__Az09._-__D1.2_x-Y.md",
        ),
        # every other character becomes one "-"
        (
            {"platform": "e mail/x", "source_id": "a:b\\c d\n\0*?"},
            "20260304T050607__e-mail-x__a-b-c-d----.md",
        ),
        ({"timestamp": None, "source_id": "../../etc"}, "undated__slack__..-..-etc.md"),
        ({"timestamp": None, "platform": "a—b", "source_id": "💥#"}, "undated__a-b__--.md"),
    ],
)
def test_source_filename(changes: dict[str, Any], name: str) -> None:
    assert source_filename(make_source(**changes)) == name


def parts(text: str) -> tuple[dict[str, Any], str]:
    """The parsed front matter and everything after the closing ``---`` line."""
    assert text.startswith("---\n")
    front, separator, rest = text[4:].partition("\n---\n")
    assert separator
    return yaml.safe_load(front), rest


@pytest.mark.parametrize(
    "timestamp",
    [
        datetime(2026, 3, 4, 5, 6, 7),
        datetime(2001, 1, 1),
        datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC),
        datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone(timedelta(hours=-5, minutes=-30))),
        None,
    ],
)
def test_front_matter_keys_and_values(timestamp: datetime | None) -> None:
    source = make_source(
        timestamp=timestamp,
        channel="general",
        scope_labels=["team", "private"],
        meta={"k": "v"},
    )

    front, rest = parts(render_source(source))

    assert list(front) == KEYS
    assert (front["source_id"], front["platform"]) == ("s1", "slack")
    assert front["participants"] == ["Ann", "Bob"]
    assert front["scope_labels"] == ["team", "private"]
    assert rest == "\nhello\n"
    value = front["timestamp"]
    if timestamp is None:
        assert value is None
    else:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        assert value == timestamp
        assert value.utcoffset() == timestamp.utcoffset()


def test_front_matter_of_empty_lists() -> None:
    front, _ = parts(render_source(make_source(participants=[])))

    assert front["participants"] == []
    assert front["scope_labels"] == []


HOSTILE = [
    "",
    "null",
    "~",
    "true",
    "no",
    "off",
    "123",
    "0x1F",
    "1e5",
    "12:30",
    "2026-01-01",
    "a: b",
    "a #b",
    "#c",
    "- item",
    "? key",
    "[a]",
    "{b}",
    "&anchor",
    "*alias",
    "!!python/object:os.system",
    "%TAG",
    "@x",
    "`x",
    "|",
    "> folded",
    "  padded  ",
    "tab\there\t",
    "quote\"and'both",
    "back\\slash",
    "two\nlines",
    "x\n---\ny",
    "---",
    "...",
    "trailing newline\n",
    "cr\r\nlf",
    "nul\0bell\x07del\x7f",
    "next\x85line",
    "line\u2028para\u2029sep",
    "\ufeffbom",
    "long " * 60,
]


@pytest.mark.parametrize("value", HOSTILE)
def test_front_matter_round_trips_hostile_strings(value: str) -> None:
    source = make_source(
        source_id=value,
        platform=value,
        participants=[value, "ok", value],
        scope_labels=[value],
        content=value,
    )

    front, rest = parts(render_source(source))

    assert list(front) == KEYS
    assert front["source_id"] == value
    assert front["platform"] == value
    assert front["participants"] == [value, "ok", value]
    assert front["scope_labels"] == [value]
    assert rest == "\n" + value


def test_non_ascii_stays_readable() -> None:
    source = make_source(
        source_id="идент-1",
        platform="чат",
        participants=["José Ñandú", "東京太郎"],
        scope_labels=["équipe"],
        content="Grüße — 東京\n",
    )

    text = render_source(source)

    for value in ("идент-1", "чат", "José Ñandú", "東京太郎", "équipe", "Grüße — 東京"):
        assert value in text


# write_sources

CONTENTS = [
    "",
    "no final newline",
    "many final newlines\n\n\n",
    "\n\nleading newlines",
    "windows\r\nendings\r\nlone\rreturn",
    "trailing spaces   \n\t tabs \t",
    "---\nfake: front matter\n---\n",
    "\ufeffbom and \0 nul, Ünïcode 東京 🎉",
]


@pytest.mark.parametrize("content", CONTENTS)
def test_content_is_kept_byte_for_byte(content: str, memory: FolderMemory, root: Path) -> None:
    source = make_source(content=content)

    memory.write_sources([source])

    data = (root / "sources" / "20260304T050607__slack__s1.md").read_bytes()
    assert data == render_source(source).encode("utf-8")
    front = data[: len(data) - len(content.encode("utf-8"))]
    assert front.endswith(b"\n---\n\n")
    assert data[len(front) :] == content.encode("utf-8")


def test_write_sources_writes_one_file_each(memory: FolderMemory, root: Path) -> None:
    sources = (
        make_source(),
        make_source(source_id="s2", timestamp=None, platform="email", content="two"),
        make_source(source_id="../s 3", platform="a/b", content="three"),
    )

    memory.write_sources(sources)
    memory.write_sources([make_source(source_id="s4")])
    memory.write_sources([])

    names = [
        "20260304T050607__a-b__..-s-3.md",
        "20260304T050607__slack__s1.md",
        "20260304T050607__slack__s4.md",
        "undated__email__s2.md",
    ]
    assert sorted(tree(root)) == ["sources", *(f"sources/{name}" for name in names)]
    assert ok(memory, "glob", pattern="sources/*").split("\n") == [f"sources/{n}" for n in names]
    assert "two" in ok(memory, "read_file", path="sources/undated__email__s2.md")


@pytest.mark.parametrize(
    ("first", "second"),
    [("s1", "s1"), ("a/b", "a b")],
    ids=["same id", "same after cleaning"],
)
@pytest.mark.parametrize("together", [True, False])
def test_existing_source_name_is_an_error(
    first: str, second: str, together: bool, memory: FolderMemory, root: Path
) -> None:
    one = make_source(source_id=first, content="original")
    two = make_source(source_id=second, content="replacement")

    if not together:
        memory.write_sources([one])
    with pytest.raises(FileExistsError):
        memory.write_sources([one, two] if together else [two])

    path = root / "sources" / source_filename(one)
    assert path.read_bytes() == render_source(one).encode()


def test_source_does_not_overwrite_a_file_the_agent_wrote(memory: FolderMemory, root: Path) -> None:
    name = f"sources/{source_filename(make_source())}"
    ok(memory, "write_file", path=name, content="mine")

    with pytest.raises(FileExistsError):
        memory.write_sources([make_source()])
    assert (root / name).read_text() == "mine"


# snapshot and restore


def furnish(root: Path, outside: Path) -> None:
    """Files, hidden files, empty directories and every kind of symlink."""
    put(outside / "secret.txt", "outside data")
    put(root / "a.md", "original a")
    put(root / "bin", bytes(range(256)))
    put(root / ".hidden" / ".h", "hidden")
    put(root / "dir" / "inner" / "b.md", "original b")
    (root / "empty" / "nested").mkdir(parents=True)
    (root / "rel-link").symlink_to("a.md")
    (root / "dir-link").symlink_to("dir")
    (root / "dangling").symlink_to("nowhere")
    (root / "out-file").symlink_to(outside / "secret.txt")
    (root / "out-dir").symlink_to(outside)


def wreck(root: Path, outside: Path) -> None:
    """Change everything, swapping files and directories for links and each other."""
    (root / "a.md").unlink()
    (root / "a.md").symlink_to(outside / "secret.txt")
    put(root / "later.txt", "later")
    put(root / "later-dir" / "x", "later")
    (root / "later-empty").mkdir()
    (root / "later-link").symlink_to(outside)
    (root / "empty" / "nested").rmdir()
    (root / "empty").rmdir()
    put(root / "empty", "now a file")
    (root / "dir" / "inner" / "b.md").unlink()
    (root / "dir" / "inner").rmdir()
    (root / "dir").rmdir()
    (root / "dir").symlink_to(outside)
    (root / "bin").unlink()
    (root / "bin").mkdir()
    (root / "rel-link").unlink()
    put(root / "rel-link", "plain file now")
    (root / "dangling").unlink()


def test_snapshot_is_an_exact_copy(memory: FolderMemory, root: Path, tmp_path: Path) -> None:
    furnish(root, tmp_path / "outside")
    before = tree(root)

    memory.snapshot(tmp_path / "snap")

    assert tree(tmp_path / "snap") == before
    assert tree(root) == before


def test_snapshot_is_independent_of_later_changes(
    memory: FolderMemory, root: Path, tmp_path: Path
) -> None:
    put(root / "a.md", "original")
    memory.snapshot(tmp_path / "snap")
    before = tree(tmp_path / "snap")

    ok(memory, "edit_file", path="a.md", old_str="original", new_str="edited")
    ok(memory, "write_file", path="b.md", content="new")
    memory.close()

    assert tree(tmp_path / "snap") == before


@pytest.mark.parametrize("existing", ["file", "empty directory", "full directory"])
def test_snapshot_refuses_an_existing_path(
    existing: str, memory: FolderMemory, tmp_path: Path
) -> None:
    ok(memory, "write_file", path="a.md", content="a")
    base = tmp_path / "taken"
    base.mkdir()
    target = base / "snap"
    if existing == "file":
        put(target, "precious")
    else:
        target.mkdir()
        if existing == "full directory":
            put(target / "precious", "precious")
    before = tree(base)

    with pytest.raises(FileExistsError):
        memory.snapshot(target)
    assert tree(base) == before


@pytest.mark.parametrize("pause_background", [False, True])
def test_restore_makes_the_folder_equal_to_the_snapshot(
    pause_background: bool, memory: FolderMemory, work: Path, root: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    furnish(root, outside)
    memory.snapshot(tmp_path / "snap")
    saved = tree(tmp_path / "snap")
    untouched = tree(outside)

    # twice, to show that the first restore neither used up nor linked to the snapshot
    for _ in range(2):
        wreck(root_of(memory, work), outside)
        memory.restore(tmp_path / "snap", pause_background=pause_background)

        restored = root_of(memory, work)
        assert tree(restored) == saved
        assert tree(tmp_path / "snap") == saved
        assert tree(outside) == untouched

    ok(memory, "write_file", path="a.md", content="after restore")
    ok(memory, "write_file", path="dir/inner/b.md", content="after restore")
    assert tree(tmp_path / "snap") == saved


def test_restore_of_an_empty_snapshot_empties_the_folder(
    memory: FolderMemory, tmp_path: Path
) -> None:
    memory.snapshot(tmp_path / "snap")
    memory.write_sources([make_source()])

    memory.restore(tmp_path / "snap")

    assert ok(memory, "list_dir") == "(empty)"
    # the source is gone from disk, so it can be written again
    memory.write_sources([make_source()])
    assert ok(memory, "glob", pattern="sources/*") == f"sources/{source_filename(make_source())}"


@pytest.mark.parametrize("first_is_closed", [False, True])
def test_restore_into_another_session_stays_independent(
    first_is_closed: bool, tmp_path: Path
) -> None:
    work_a, work_b, outside = tmp_path / "wa", tmp_path / "wb", tmp_path / "outside"
    work_a.mkdir()
    work_b.mkdir()
    first = opened(work_a)
    root_a = root_of(first, work_a)
    furnish(root_a, outside)
    first.snapshot(tmp_path / "snap")
    saved = tree(tmp_path / "snap")
    if first_is_closed:
        first.close()
    second = opened(work_b, "other")
    ok(second, "write_file", path="mine.txt", content="gone after restore")

    second.restore(tmp_path / "snap")

    root_b = root_of(second, work_b)
    assert tree(root_b) == saved
    # writes through the copied links must land in the second folder only
    ok(second, "write_file", path="rel-link", content="from b")
    ok(second, "write_file", path="dir-link/inner/b.md", content="from b")
    assert (root_b / "a.md").read_text() == "from b"
    assert (root_b / "dir" / "inner" / "b.md").read_text() == "from b"
    assert tree(tmp_path / "snap") == saved
    if not first_is_closed:
        assert tree(root_a) == saved
        ok(first, "write_file", path="a.md", content="from a")
        ok(first, "write_file", path="only-a.md", content="from a")
        assert (root_b / "a.md").read_text() == "from b"
        assert not (root_b / "only-a.md").exists()


# semantic search


WORDS = ("apple", "banana", "cherry", "lemon")


class WordEmbedder:
    """Counts the words of a fixed vocabulary, not normalised, and records its calls."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        return [float(text.split().count(word)) for word in WORDS]

    def documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.batches.append(list(texts))
        return np.array([self._vector(text) for text in texts], dtype=np.float32)

    def query(self, text: str) -> NDArray[np.float32]:
        return np.array(self._vector(text), dtype=np.float32)


@pytest.fixture
def embedder() -> WordEmbedder:
    return WordEmbedder()


@pytest.fixture
def searching(work: Path, embedder: WordEmbedder) -> FolderMemory:
    memory = FolderMemory("raw", work, embedder=embedder)
    memory.open(CTX, "i1", None)
    return memory


def search(memory: FolderMemory, query: str = "apple", **args: Any) -> str:
    return ok(memory, "semantic_search", query=query, **args)


@pytest.mark.parametrize("variant", ["raw", "curated", "curated+raw"])
def test_without_an_embedder_nothing_changes(variant: FolderVariant, work: Path) -> None:
    memory = FolderMemory(variant, work, embedder=None)
    memory.open(CTX, "i1", None)

    assert memory.name == f"folder-{variant}"
    assert [spec.name for spec in memory.tools()] == TOOL_NAMES
    assert "semantic_search" not in memory.prompt_section()
    result = memory.call("semantic_search", {"query": "apple"})
    assert result.is_error
    assert result.content == (
        "unknown tool: 'semantic_search'; the tools are "
        "list_dir, glob, read_file, grep, write_file, edit_file"
    )


def test_the_parameter_is_keyword_only_and_off_by_default() -> None:
    parameter = inspect.signature(FolderMemory).parameters.get("embedder")

    assert parameter is not None
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


def test_the_semantic_tool_spec(work: Path, searching: FolderMemory) -> None:
    specs = {spec.name: spec for spec in searching.tools()}

    assert len(searching.tools()) == 7
    assert set(specs) == {*TOOL_NAMES, "semantic_search"}
    for spec in FolderMemory("raw", work).tools():
        assert specs[spec.name] == spec
    spec = specs["semantic_search"]
    assert spec.description == (
        "Find text by meaning; returns the closest passages with path and lines."
    )
    parameters = spec.parameters
    assert parameters["type"] == "object"
    assert parameters["additionalProperties"] is False
    assert parameters["required"] == ["query"]
    assert set(parameters["properties"]) == {"query", "k"}
    assert schema_types(parameters["properties"]["query"]) == {"string"}
    assert "default" not in parameters["properties"]["query"]
    assert schema_types(parameters["properties"]["k"]) == {"integer"}
    assert parameters["properties"]["k"]["default"] == 8


@pytest.mark.parametrize("variant", ["raw", "curated", "curated+raw"])
def test_a_semantic_variant_has_its_name_and_lists_the_tool(
    variant: FolderVariant, work: Path, embedder: WordEmbedder
) -> None:
    memory = FolderMemory(variant, work, embedder=embedder)
    plain = FolderMemory(variant, work).prompt_section()

    section = memory.prompt_section()

    assert memory.name == f"folder-{variant}+semantic"
    words = " ".join(plain.split())
    assert " ".join(section.split()) == words.replace("edit_file.", "edit_file, semantic_search.")
    assert estimate_tokens(section) < 300


def test_search_sees_what_the_agent_wrote_and_edited(
    searching: FolderMemory, embedder: WordEmbedder
) -> None:
    assert search(searching) == "(no text to search)"

    ok(searching, "write_file", path="notes/a.md", content="apple pie\n")
    ok(searching, "write_file", path="b.md", content="banana bread\n")
    assert embedder.batches == []  # embedded at the next search, not at the write

    assert search(searching) == (
        "notes/a.md:1-1 (score 1.00)\napple pie\n--\nb.md:1-1 (score 0.00)\nbanana bread"
    )
    assert len(embedder.batches) == 1

    ok(searching, "edit_file", path="b.md", old_str="banana bread", new_str="apple apple")
    assert len(embedder.batches) == 1
    assert search(searching, k=1) == "b.md:1-1 (score 1.00)\napple apple"
    assert len(embedder.batches) == 2


def test_the_sources_are_embedded_when_they_are_written(
    searching: FolderMemory, embedder: WordEmbedder
) -> None:
    sources = [
        make_source(source_id="s1", content="apple\n"),
        make_source(source_id="s2", content="banana\n"),
    ]

    searching.write_sources(sources)

    assert len(embedder.batches) == 1
    assert [text.rstrip("\n") for text in sorted(embedder.batches[0])] == sorted(
        render_source(source).rstrip("\n") for source in sources
    )
    assert f"sources/{source_filename(sources[0])}:1-" in search(searching, k=1)
    assert f"sources/{source_filename(sources[1])}:1-" in search(searching, "banana", k=1)
    assert len(embedder.batches) == 1


def test_the_index_follows_restore_and_it_costs_nothing(
    searching: FolderMemory, embedder: WordEmbedder, tmp_path: Path
) -> None:
    ok(searching, "write_file", path="a.md", content="apple")
    search(searching)
    snapshot = tmp_path / "snapshot"
    searching.snapshot(snapshot)
    assert tree(snapshot) == {"a.md": ("file", b"apple")}

    for round_number in range(3):
        ok(searching, "write_file", path="a.md", content="banana")
        ok(searching, "write_file", path="extra.md", content="cherry")
        assert "extra.md" in search(searching)
        searching.restore(snapshot)

        assert search(searching) == "a.md:1-1 (score 1.00)\napple", round_number

    assert sorted(text for batch in embedder.batches for text in batch) == [
        "apple",
        "banana",
        "cherry",
    ]


def test_a_search_leaves_no_file_and_uses_no_model_of_the_harness(
    searching: FolderMemory, work: Path
) -> None:
    searching.write_sources([make_source(content="apple")])
    before = tree(work)

    search(searching)

    assert tree(work) == before
    assert searching.usage() == []


def test_a_new_session_searches_only_its_own_files(searching: FolderMemory) -> None:
    ok(searching, "write_file", path="a.md", content="apple")
    search(searching)
    searching.close()
    with pytest.raises(MemoryClosedError):
        searching.call("semantic_search", {"query": "apple"})

    searching.open(CTX, "i2", None)

    assert search(searching) == "(no text to search)"


def test_k_is_applied_and_may_be_an_integral_float(searching: FolderMemory) -> None:
    for number in range(10):
        ok(searching, "write_file", path=f"{number}.md", content=f"apple {number}")

    assert search(searching).count("(score ") == 8
    assert search(searching, k=2.0).count("(score ") == 2
    assert search(searching, k=50).count("(score ") == 10


@pytest.mark.parametrize(
    ("args", "culprit"),
    [
        ({}, "query"),
        ({"k": 3}, "query"),
        ({"query": 5}, "query"),
        ({"query": None}, "query"),
        ({"query": "apple", "k": "3"}, "k"),
        ({"query": "apple", "k": True}, "k"),
        ({"query": "apple", "k": None}, "k"),
        ({"query": "apple", "k": 2.5}, "k"),
        ({"query": "apple", "path": "."}, "path"),
        ({"query": ""}, ""),
        ({"query": "  \n"}, ""),
        ({"query": "\ud800"}, ""),
        ({"query": "apple", "k": 0}, ""),
        ({"query": "apple", "k": 51}, ""),
    ],
)
def test_bad_search_arguments_give_an_error_result(
    args: dict[str, Any], culprit: str, searching: FolderMemory
) -> None:
    ok(searching, "write_file", path="a.md", content="apple")

    result = searching.call("semantic_search", args)

    assert result.is_error
    assert result.content
    assert "unknown tool" not in result.content
    assert culprit in result.content
