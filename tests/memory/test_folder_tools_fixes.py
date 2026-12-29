"""Two fixes: ``write_file`` with a trailing slash, and failures of ripgrep in ``grep``."""

import os
import sys
from pathlib import Path

import pytest

from memh.memory.folder_tools import FolderTools, ToolError


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "root"
    path.mkdir()
    (path / "note.md").write_text("original needle\n")
    (path / "existing").mkdir()
    return path


def listing(base: Path) -> list[str]:
    return sorted(path.relative_to(base).as_posix() for path in base.rglob("*"))


@pytest.mark.parametrize(
    "path",
    ["new/", "a/b/c/", "new//", "note.md/", "existing/", "./"],
)
def test_write_file_with_a_trailing_slash_needs_a_file_name(root: Path, path: str) -> None:
    before = listing(root)

    with pytest.raises(ToolError, match=r"(?i)file\s?name"):
        FolderTools(root).write_file(path, "content")

    assert listing(root) == before
    assert (root / "note.md").read_text() == "original needle\n"


def fake_rg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    """Put a shell script named ``rg`` first on PATH."""
    directory = tmp_path / "bin"
    directory.mkdir()
    program = directory / "rg"
    program.write_text(f"#!/bin/sh\n{script}\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")


# what `rg --json` prints around a search that found nothing
NO_RESULTS = """printf '%s\\n' '{"type":"begin","data":{"path":{"text":"note.md"}}}'
printf '%s\\n' '{"type":"summary","data":{}}'
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the fake ripgrep is a shell script")
# status 2 is left out: it was already an error before this fix
@pytest.mark.parametrize(
    "script",
    [
        "exit 3",
        "echo 'rg: something broke' >&2; exit 101",
        "exit 127",
        "kill -9 $$",
        "kill -15 $$",
        NO_RESULTS + "exit 101",
        NO_RESULTS + "kill -11 $$",
    ],
    ids=["3", "101", "127", "killed", "terminated", "messages-101", "messages-segfault"],
)
def test_grep_reports_a_failed_ripgrep(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str
) -> None:
    fake_rg(tmp_path, monkeypatch, script)

    with pytest.raises(ToolError):
        FolderTools(root).grep("needle")
