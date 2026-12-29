"""The folder tools on Windows: a backslash separates, and names have special forms."""

import os
import subprocess
from pathlib import Path

import pytest

from memh.memory.folder_tools import FolderTools, ToolError
from memh.memory.semantic import _text_files

pytestmark = pytest.mark.skipif(os.name != "nt", reason="needs Windows")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "root"
    (path / "sub").mkdir(parents=True)
    (path / "sub" / "a.txt").write_bytes(b"needle\n")
    (tmp_path / "secret.txt").write_bytes(b"needle SECRET\n")
    return path


@pytest.mark.parametrize("tool", ["read_file", "list_dir", "grep", "glob", "write_file"])
@pytest.mark.parametrize(
    "path",
    [
        "..\\secret.txt",
        "sub\\..\\..\\secret.txt",
        "sub/..\\../secret.txt",
        ".. \\secret.txt",
        "sub\\.. \\.. \\secret.txt",
        "...\\secret.txt",
        "\\Windows",
        "/Windows",
        "C:secret.txt",
        "C:\\Windows",
        "\\\\?\\C:\\Windows",
        "\\\\server\\share\\x",
        "sub\\a.txt:stream",
    ],
)
def test_nothing_outside_is_reached(root: Path, tool: str, path: str) -> None:
    before = sorted(root.parent.rglob("*"))
    tools = FolderTools(root)
    calls = {
        "grep": lambda: tools.grep("needle", path),
        "write_file": lambda: tools.write_file(path, "x"),
    }

    with pytest.raises(ToolError):
        calls.get(tool, lambda: getattr(tools, tool)(path))()

    assert sorted(root.parent.rglob("*")) == before
    assert (root.parent / "secret.txt").read_bytes() == b"needle SECRET\n"


def test_a_backslash_path_inside_works(root: Path) -> None:
    tools = FolderTools(root)

    assert tools.read_file("sub\\a.txt") == "1\tneedle"
    assert tools.read_file("sub\\..\\sub\\a.txt") == "1\tneedle"
    assert tools.glob("sub\\*") == "sub/a.txt"


@pytest.mark.parametrize("path", [".", "sub", "sub\\a.txt"])
def test_grep_shows_paths_with_slashes(root: Path, path: str) -> None:
    assert FolderTools(root).grep("needle", path) == "sub/a.txt:1:needle"


def test_a_pattern_too_long_for_a_command_line_is_the_agents_error(root: Path) -> None:
    with pytest.raises(ToolError, match="cannot run the search"):
        FolderTools(root).grep("x" * 40_000)


@pytest.mark.parametrize("inside", [True, False])
def test_a_junction_is_followed_only_inside(root: Path, inside: bool) -> None:
    target = root / "sub" if inside else root.parent
    command = ["cmd", "/c", "mklink", "/J", str(root / "link"), str(target)]
    subprocess.run(command, check=True, capture_output=True)
    tools = FolderTools(root)

    if inside:
        assert tools.read_file("link/a.txt") == "1\tneedle"
    else:
        with pytest.raises(ToolError, match="outside"):
            tools.read_file("link/secret.txt")


def test_no_tool_looks_behind_a_junction_that_leads_outside(root: Path) -> None:
    outside = root.parent / "outside"
    (outside / "deeper").mkdir(parents=True)
    (outside / "deeper" / "secret.txt").write_bytes(b"needle\n")
    command = ["cmd", "/c", "mklink", "/J", str(root / "link"), str(outside)]
    subprocess.run(command, check=True, capture_output=True)
    tools = FolderTools(root)

    assert list(_text_files(root)) == [("sub/a.txt", b"needle\n")]
    listed = "dir  link/\ndir  sub/\nfile sub/a.txt (7 bytes)"
    assert tools.list_dir(depth=5) == listed
    assert tools.grep("needle") == "sub/a.txt:1:needle"
    assert tools.glob("**/*") == "sub/\nsub/a.txt"
