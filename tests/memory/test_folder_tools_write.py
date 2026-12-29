"""grep, write_file, edit_file and the ``**`` limit of glob."""

import os
import re
import sys
from pathlib import Path

import pytest

from memh.memory.folder_tools import FolderTools, ToolError

SECRET = "TOPSECRET-do-not-leak"
NO_MATCHES = "(no matches)"


def put(path: Path, data: str | bytes = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def rows(output: str) -> list[str]:
    """Split on newlines only, tolerating one final newline."""
    return output.removesuffix("\n").split("\n")


def found(output: str) -> list[str]:
    """Rows without group separators, for searches with no context."""
    return [row for row in rows(output) if row != "--"]


def numbered_file(path: Path, count: int, hits: set[int]) -> None:
    """Line n reads ``needle n`` if n is in ``hits``, else ``line n``."""
    words = ("needle" if n in hits else "line" for n in range(1, count + 1))
    put(path, "".join(f"{word} {n}\n" for n, word in enumerate(words, start=1)))


def hit(name: str, n: int) -> str:
    return f"{name}:{n}:needle {n}"


def ctx(name: str, *numbers: int) -> list[str]:
    return [f"{name}-{n}-line {n}" for n in numbers]


def marker(count: int) -> str:
    return f"[truncated: first {count} matches shown]"


def snapshot(base: Path) -> dict[str, tuple[str, bytes]]:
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


def assert_hides_root(message: str, root: Path) -> None:
    assert str(root) not in message
    assert str(root.resolve()) not in message


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "root"
    folder.mkdir()
    return folder


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A sibling of the root holding files that must never be reachable."""
    folder = tmp_path / "outside"
    put(folder / "secret.txt", SECRET)
    put(folder / "nested" / "deep.txt", SECRET)
    return folder


@pytest.fixture
def tools(root: Path) -> FolderTools:
    return FolderTools(root)


@pytest.fixture
def escapes(root: Path, outside: Path) -> Path:
    """Symlinks inside the root that lead out of it, plus loops."""
    put(root / "ok.txt", "fine\n")
    put(root / "sub" / "s.txt", "s\n")
    put(outside.parent / "root-evil" / "x.txt", SECRET)
    links = {
        "abs_file.txt": str(outside / "secret.txt"),
        "rel_file.txt": "../outside/secret.txt",
        "chain.txt": "abs_file.txt",
        "out_dir": str(outside),
        "out_nested": str(outside / "nested"),
        "sub/out_up": "../../outside",
        "dangling_out.txt": str(outside / "created.txt"),
        "dangling_rel.txt": "../outside/created-too.txt",
        "dangling_dir": str(outside / "not-there-yet"),
        "loop": "loop",
        "sneaky": "loop/../out_dir/secret.txt",
    }
    for name, target in links.items():
        (root / name).symlink_to(target)
    return root


ESCAPING = [
    "..",
    "../outside/secret.txt",
    "../outside/new.txt",
    "../outside/new_dir/new.txt",
    "sub/../../outside/secret.txt",
    "../root-evil/x.txt",  # shares the root's name as a string prefix
    "abs_file.txt",  # a symlink as the final component
    "rel_file.txt",
    "chain.txt",
    "dangling_out.txt",
    "dangling_rel.txt",
    "out_dir",  # a symlink in a parent directory, and the directory itself
    "out_dir/secret.txt",
    "out_dir/new.txt",
    "out_dir/new_dir/deeper/new.txt",
    "out_nested/deep.txt",
    "out_nested/../secret.txt",  # `..` of the link target, which is outside
    "out_nested/../new.txt",
    "sub/out_up/secret.txt",
    "sub/out_up/new.txt",
    "dangling_dir/new.txt",
    "loop",
    "loop/new.txt",
    "loop/../out_dir/secret.txt",
    "sneaky",
]


# --- the jail --------------------------------------------------------------------------------


@pytest.mark.parametrize("given", ESCAPING)
@pytest.mark.parametrize("tool", ["grep", "write_file", "edit_file"])
def test_escapes_are_refused_and_change_nothing(
    escapes: Path, tmp_path: Path, tool: str, given: str
) -> None:
    tools = FolderTools(escapes)
    before = snapshot(tmp_path)

    with pytest.raises(ToolError) as caught:
        if tool == "grep":
            tools.grep("TOPSECRET", given)
        elif tool == "write_file":
            tools.write_file(given, "overwritten")
        else:
            tools.edit_file(given, "TOPSECRET", "changed")

    message = str(caught.value)
    assert given in message
    assert SECRET not in message
    assert_hides_root(message, escapes)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("given", ["inside", "outside", "new-outside"])
@pytest.mark.parametrize("tool", ["grep", "write_file", "edit_file"])
def test_absolute_paths_are_refused(
    root: Path, outside: Path, tmp_path: Path, tool: str, given: str
) -> None:
    put(root / "a.txt", "TOPSECRET\n")
    path = str(
        {
            "inside": root / "a.txt",
            "outside": outside / "secret.txt",
            "new-outside": outside / "new.txt",
        }[given]
    )
    tools = FolderTools(root)
    before = snapshot(tmp_path)

    with pytest.raises(ToolError):
        if tool == "grep":
            tools.grep("TOPSECRET", path)
        elif tool == "write_file":
            tools.write_file(path, "x")
        else:
            tools.edit_file(path, "TOPSECRET", "changed")

    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("given", ["a\x00.txt", "\x00", "x" * 300, "sub/" + "y" * 300])
@pytest.mark.parametrize("tool", ["grep", "write_file", "edit_file"])
def test_unusable_path_is_a_tool_error(root: Path, tool: str, given: str) -> None:
    put(root / "a.txt", "a")
    tools = FolderTools(root)

    with pytest.raises(ToolError) as caught:
        if tool == "grep":
            tools.grep("a", given)
        elif tool == "write_file":
            tools.write_file(given, "x")
        else:
            tools.edit_file(given, "a", "b")

    assert_hides_root(str(caught.value), root)


# --- grep: format ----------------------------------------------------------------------------


def test_grep_defaults_to_two_context_lines_and_separates_groups(
    root: Path, tools: FolderTools
) -> None:
    numbered_file(root / "f.txt", 20, {5, 15})

    # 5 -> lines 3..7; 15 -> lines 13..17; not adjacent
    expected = [
        *ctx("f.txt", 3, 4),
        hit("f.txt", 5),
        *ctx("f.txt", 6, 7),
        "--",
        *ctx("f.txt", 13, 14),
        hit("f.txt", 15),
        *ctx("f.txt", 16, 17),
    ]
    assert rows(tools.grep("needle")) == expected
    assert rows(tools.grep(pattern="needle", path=".", regex=True, context=2, max_results=50)) == (
        expected
    )


def test_grep_merges_adjacent_and_overlapping_groups(root: Path, tools: FolderTools) -> None:
    numbered_file(root / "f.txt", 12, {2, 5, 7})

    # context 1: 1..3, 4..6, 6..8 -> one block 1..8
    assert rows(tools.grep("needle", context=1)) == [
        *ctx("f.txt", 1),
        hit("f.txt", 2),
        *ctx("f.txt", 3, 4),
        hit("f.txt", 5),
        *ctx("f.txt", 6),
        hit("f.txt", 7),
        *ctx("f.txt", 8),
    ]


def test_grep_context_is_clipped_at_the_file_ends(root: Path, tools: FolderTools) -> None:
    numbered_file(root / "f.txt", 4, {1, 4})

    assert rows(tools.grep("needle", context=100)) == [
        hit("f.txt", 1),
        *ctx("f.txt", 2, 3),
        hit("f.txt", 4),
    ]


def test_grep_without_context_returns_only_matches(root: Path, tools: FolderTools) -> None:
    numbered_file(root / "f.txt", 30, {2, 3, 10, 29})

    assert found(tools.grep("needle", context=0)) == [hit("f.txt", n) for n in (2, 3, 10, 29)]


def test_grep_separates_groups_of_different_files(root: Path, tools: FolderTools) -> None:
    numbered_file(root / "b.txt", 3, {2})
    numbered_file(root / "a.txt", 3, {2})

    assert rows(tools.grep("needle", context=1)) == [
        *ctx("a.txt", 1),
        hit("a.txt", 2),
        *ctx("a.txt", 3),
        "--",
        *ctx("b.txt", 1),
        hit("b.txt", 2),
        *ctx("b.txt", 3),
    ]


def test_grep_results_are_sorted_by_path(root: Path, tools: FolderTools) -> None:
    for n in [*range(39, 0, -2), *range(0, 40, 2)]:
        put(root / f"f{n:02}.txt", "needle\n")
    put(root / "d" / "z.txt", "needle\n")
    put(root / "d" / "a.txt", "needle\n")

    expected = ["d/a.txt:1:needle", "d/z.txt:1:needle"]
    expected += [f"f{n:02}.txt:1:needle" for n in range(40)]
    for _ in range(3):
        assert found(tools.grep("needle", context=0)) == expected


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (".", ["sub/deep/c.txt", "sub/f.txt", "top.txt"]),
        ("sub", ["sub/deep/c.txt", "sub/f.txt"]),
        ("./sub", ["sub/deep/c.txt", "sub/f.txt"]),
        ("sub/", ["sub/deep/c.txt", "sub/f.txt"]),
        ("sub/deep", ["sub/deep/c.txt"]),
        ("sub/f.txt", ["sub/f.txt"]),
        ("./top.txt", ["top.txt"]),
        ("top.txt", ["top.txt"]),
    ],
)
def test_grep_paths_are_relative_to_the_root(
    root: Path, tools: FolderTools, given: str, expected: list[str]
) -> None:
    for name in ("top.txt", "sub/f.txt", "sub/deep/c.txt"):
        put(root / name, "needle\n")

    assert found(tools.grep("needle", given, context=0)) == [f"{n}:1:needle" for n in expected]


def test_grep_of_a_single_file_names_it_on_context_lines(root: Path, tools: FolderTools) -> None:
    numbered_file(root / "sub" / "f.txt", 9, {5})
    numbered_file(root / "other.txt", 9, {5})

    assert rows(tools.grep("needle", "sub/f.txt", context=1)) == [
        *ctx("sub/f.txt", 4),
        hit("sub/f.txt", 5),
        *ctx("sub/f.txt", 6),
    ]


not_on_windows = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows does not allow this file name"
)
ODD_NAMES = [
    pytest.param("a:12:b.txt", marks=not_on_windows),
    "b-3-c.txt",
    "my notes - draft.md",
    "-dash.txt",
    "--help",
    "café ☕.txt",
    pytest.param('q\'uote "d" $(x);.txt', marks=not_on_windows),
    pytest.param("[br]*?.txt", marks=not_on_windows),
    pytest.param("d:1:x/in:2: side.txt", marks=not_on_windows),
]


@pytest.mark.parametrize("name", ODD_NAMES)
def test_grep_handles_odd_file_names(root: Path, tools: FolderTools, name: str) -> None:
    put(root / name, "one\nneedle\nthree\n")
    expected = [f"{name}-1-one", f"{name}:2:needle", f"{name}-3-three"]

    assert rows(tools.grep("needle", context=1)) == expected
    assert rows(tools.grep("needle", name, context=1)) == expected


@pytest.mark.parametrize(
    "name", ["-dir", "my dir ☕", pytest.param("my dir: ☕", marks=not_on_windows)]
)
def test_grep_in_an_oddly_named_directory(root: Path, tools: FolderTools, name: str) -> None:
    put(root / name / "f.txt", "needle\n")
    put(root / "other.txt", "needle\n")

    assert found(tools.grep("needle", name, context=0)) == [f"{name}/f.txt:1:needle"]


@pytest.mark.parametrize("through_link", [False, True])
def test_grep_output_never_shows_the_root(
    tmp_path: Path, through_link: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / ("my root [1] ☕" if sys.platform == "win32" else "my root: [1] ☕")
    put(real / "sub" / "f.txt", "needle\n")
    given = real
    if through_link:
        given = tmp_path / "link"
        given.symlink_to(real, target_is_directory=True)
    monkeypatch.chdir(tmp_path)  # the current directory must play no part
    tools = FolderTools(given)

    for path in (".", "sub", "sub/f.txt"):
        assert rows(tools.grep("needle", path)) == ["sub/f.txt:1:needle"]


def test_grep_keeps_line_content_as_it_is(root: Path, tools: FolderTools) -> None:
    line = "  \tneedle: é ☕ a\x0cb\u2028c - 3 - [x]  "
    put(root / "f.txt", f"--\n{line}\n\n")

    assert tools.grep("needle", context=1).removesuffix("\n").split("\n") == [
        "f.txt-1---",
        f"f.txt:2:{line}",
        "f.txt-3-",
    ]


def test_grep_copes_with_content_that_is_not_utf8(root: Path, tools: FolderTools) -> None:
    put(root / "latin.txt", b"\x80\xfe-ish \xe9\ncaf\xe9 needle \x80\nplain\n")

    output = tools.grep("needle", context=1)

    output.encode("utf-8")  # no lone surrogates: the text must be sendable
    lines = rows(output)
    assert len(lines) == 3
    assert lines[0].startswith("latin.txt-1-")
    assert lines[1].startswith("latin.txt:2:caf")
    assert " needle " in lines[1]
    assert lines[2] == "latin.txt-3-plain"


def test_grep_still_finds_text_beside_a_binary_file(root: Path, tools: FolderTools) -> None:
    put(root / "blob.bin", b"\x00\x01\x02\xff" * 100)
    put(root / "a.txt", "needle\n")

    assert "a.txt:1:needle" in rows(tools.grep("needle", context=0))


# --- grep: what is searched and how ----------------------------------------------------------


def test_grep_searches_hidden_and_ignored_files(root: Path, tools: FolderTools) -> None:
    put(root / ".gitignore", "ignored.txt\n")
    put(root / ".ignore", "skip/\n")
    put(root / ".rgignore", "*.log\n")
    (root / ".git").mkdir()
    names = [".env", ".hidden/h.txt", "a.log", "ignored.txt", "skip/s.txt"]
    for name in names:
        put(root / name, "needle\n")

    assert found(tools.grep("needle", context=0)) == [f"{n}:1:needle" for n in names]


def test_grep_is_case_sensitive(root: Path, tools: FolderTools) -> None:
    put(root / "f.txt", "needle\nNeedle\nNEEDLE\n")

    for regex in (True, False):
        assert found(tools.grep("needle", regex=regex, context=0)) == ["f.txt:1:needle"]
        assert found(tools.grep("Needle", regex=regex, context=0)) == ["f.txt:2:Needle"]


PATTERN_LINES = "abc 123\na.c\naxc\n(a|b)[\n\\d+\nxxabc\n"


@pytest.mark.parametrize(
    ("pattern", "regex", "numbers"),
    [
        ("a.c", True, [1, 2, 3, 6]),
        ("a.c", False, [2]),
        (r"\d+", True, [1]),
        (r"\d+", False, [5]),
        ("^abc", True, [1]),
        ("abc$", True, [6]),
        ("(a|b)[", False, [4]),
        ("123|axc", True, [1, 3]),
    ],
)
def test_grep_regex_and_literal(
    root: Path, tools: FolderTools, pattern: str, regex: bool, numbers: list[int]
) -> None:
    put(root / "f.txt", PATTERN_LINES)
    lines = PATTERN_LINES.split("\n")

    output = tools.grep(pattern, regex=regex, context=0)

    assert found(output) == [f"f.txt:{n}:{lines[n - 1]}" for n in numbers]


DASHED_AND_SHELLISH = ["-x", "--", "-e", "--files", "--hidden", "-", "; touch pwned", "`id`", "'"]


@pytest.mark.parametrize(
    ("pattern", "regex"),
    [(pattern, regex) for pattern in DASHED_AND_SHELLISH for regex in (True, False)]
    + [("$(touch pwned)", False)],  # as a regex this would be a different search
)
def test_grep_takes_any_pattern_as_a_pattern(
    root: Path,
    tools: FolderTools,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pattern: str,
    regex: bool,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    put(root / "f.txt", f"nothing here\nhas {pattern} in it\n")

    output = tools.grep(pattern, regex=regex, context=0)

    assert f"f.txt:2:has {pattern} in it" in rows(output)
    assert not (work / "pwned").exists()
    assert not (root / "pwned").exists()


@pytest.mark.parametrize(
    "config",
    [
        ["--ignore-case"],
        ["--max-count=1"],
        ["--follow"],
        ["--column"],
        ["--max-columns=3"],
        ["--only-matching"],
    ],
    ids=lambda flags: flags[0],
)
def test_grep_ignores_the_ripgrep_config_file(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: list[str]
) -> None:
    put(root / "f.txt", "a needle here\nNEEDLE\nanother needle\n")
    (root / "link.txt").symlink_to("f.txt")
    rc = put(tmp_path / "rgrc", "".join(f"{flag}\n" for flag in config))
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(rc))

    output = FolderTools(root).grep("needle", context=0)

    assert found(output) == ["f.txt:1:a needle here", "f.txt:3:another needle"]


def test_grep_does_not_follow_symlinks(root: Path, outside: Path, tools: FolderTools) -> None:
    put(root / "real" / "f.txt", f"{SECRET} inside\n")
    (root / "alias_dir").symlink_to("real", target_is_directory=True)
    (root / "alias.txt").symlink_to("real/f.txt")
    (root / "out_dir").symlink_to(outside, target_is_directory=True)
    (root / "out.txt").symlink_to(outside / "secret.txt")
    (root / "self").symlink_to(".")

    assert found(tools.grep("TOPSECRET", context=0)) == [f"real/f.txt:1:{SECRET} inside"]


# --- grep: the limit -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("max_results", "expected"),
    [
        (1, [*ctx("f.txt", 3, 4), hit("f.txt", 5), *ctx("f.txt", 6, 7), marker(1)]),
        (
            2,
            [
                *ctx("f.txt", 3, 4),
                hit("f.txt", 5),
                *ctx("f.txt", 6, 7, 8, 9),
                hit("f.txt", 10),
                *ctx("f.txt", 11, 12),
                marker(2),
            ],
        ),
        (
            3,  # exactly as many as there are: not truncated
            [
                *ctx("f.txt", 3, 4),
                hit("f.txt", 5),
                *ctx("f.txt", 6, 7, 8, 9),
                hit("f.txt", 10),
                *ctx("f.txt", 11, 12, 13, 14),
                hit("f.txt", 15),
                *ctx("f.txt", 16, 17),
            ],
        ),
    ],
)
def test_grep_cuts_off_after_the_context_of_the_last_allowed_match(
    root: Path, tools: FolderTools, max_results: int, expected: list[str]
) -> None:
    numbered_file(root / "f.txt", 20, {5, 10, 15})

    assert rows(tools.grep("needle", max_results=max_results)) == expected


def test_grep_cut_off_drops_the_context_of_the_next_match(root: Path, tools: FolderTools) -> None:
    # line 8 is only before-context of the match on line 9
    numbered_file(root / "f.txt", 12, {5, 9})

    assert rows(tools.grep("needle", max_results=1)) == [
        *ctx("f.txt", 3, 4),
        hit("f.txt", 5),
        *ctx("f.txt", 6, 7),
        marker(1),
    ]


def test_grep_cut_off_with_the_next_match_inside_the_context(
    root: Path, tools: FolderTools
) -> None:
    numbered_file(root / "f.txt", 12, {5, 7})

    output = rows(tools.grep("needle", max_results=1))

    assert output[:4] == [*ctx("f.txt", 3, 4), hit("f.txt", 5), *ctx("f.txt", 6)]
    assert output[-1] == marker(1)
    # line 7 may appear, but only as context: one match is shown, not two
    assert output[4:-1] in ([], ["f.txt-7-needle 7"])


def test_grep_limit_counts_matches_over_all_files(root: Path, tools: FolderTools) -> None:
    for name in ("c.txt", "a.txt", "b.txt"):
        numbered_file(root / name, 3, {1, 2, 3})

    assert found(tools.grep("needle", context=0, max_results=4)) == [
        hit("a.txt", 1),
        hit("a.txt", 2),
        hit("a.txt", 3),
        hit("b.txt", 1),
        marker(4),
    ]


def test_grep_cut_off_at_the_end_of_a_file_shows_nothing_of_the_next(
    root: Path, tools: FolderTools
) -> None:
    numbered_file(root / "a.txt", 3, {3})
    numbered_file(root / "b.txt", 3, {2})

    assert rows(tools.grep("needle", context=1, max_results=1)) == [
        *ctx("a.txt", 2),
        hit("a.txt", 3),
        marker(1),
    ]


def test_grep_default_limit_is_fifty(root: Path, tools: FolderTools) -> None:
    put(root / "a.txt", "needle\n" * 30)
    put(root / "b.txt", "needle\n" * 30)
    # 30 from a.txt, then 20 from b.txt
    expected = [f"a.txt:{n}:needle" for n in range(1, 31)]
    expected += [f"b.txt:{n}:needle" for n in range(1, 21)]

    assert found(tools.grep("needle", context=0)) == [*expected, marker(50)]


@pytest.mark.parametrize("max_results", [2, 3, 10**9])
def test_grep_limit_counts_lines_not_occurrences(
    root: Path, tools: FolderTools, max_results: int
) -> None:
    put(root / "f.txt", "needle needle needle\nneedle needle\n")

    assert found(tools.grep("needle", context=0, max_results=max_results)) == [
        "f.txt:1:needle needle needle",
        "f.txt:2:needle needle",
    ]


@not_on_windows
def test_grep_limit_is_not_confused_by_colons_and_dashes(root: Path, tools: FolderTools) -> None:
    # names and context lines that look like match lines must not be counted as matches
    for name in ("log:3:x.txt", "z-4-y:5:.txt"):
        put(root / name, "at:12: start\nneedle one\nkey: 7:8:\nneedle two\nend:4:\n")

    def block(name: str) -> list[str]:
        return [
            f"{name}-1-at:12: start",
            f"{name}:2:needle one",
            f"{name}-3-key: 7:8:",
            f"{name}:4:needle two",
            f"{name}-5-end:4:",
        ]

    both = [*block("log:3:x.txt"), "--", *block("z-4-y:5:.txt")]
    assert rows(tools.grep("needle", context=1, max_results=4)) == both
    assert rows(tools.grep("needle", context=1, max_results=2)) == [
        *block("log:3:x.txt"),
        marker(2),
    ]
    assert rows(tools.grep("needle", context=1, max_results=3)) == [
        *block("log:3:x.txt"),
        "--",
        *block("z-4-y:5:.txt")[:3],
        marker(3),
    ]


def test_grep_arguments_can_be_positional(root: Path, tools: FolderTools) -> None:
    put(root / "d" / "f.txt", "a.b\naxb\na.b\n")

    assert found(tools.grep("a.b", "d", False, 0, 1)) == ["d/f.txt:1:a.b", marker(1)]


# --- grep: nothing found and errors ----------------------------------------------------------


@pytest.mark.parametrize("path", [".", "sub", "sub/f.txt", "hollow"])
def test_grep_without_matches(root: Path, tools: FolderTools, path: str) -> None:
    put(root / "sub" / "f.txt", "hay\n")
    (root / "hollow").mkdir()

    assert tools.grep("needle", path) == NO_MATCHES


def test_grep_of_an_empty_root(tools: FolderTools) -> None:
    assert tools.grep("needle") == NO_MATCHES


@pytest.mark.parametrize(
    ("pattern", "reason"),
    [
        ("(", "unclosed group"),
        ("[ab", "unclosed character class"),
        ("*x", "repetition operator missing expression"),
    ],
)
def test_grep_invalid_regex_gives_the_reason(
    root: Path, tools: FolderTools, pattern: str, reason: str
) -> None:
    put(root / "f.txt", "x\n")

    for path in (".", "f.txt"):
        with pytest.raises(ToolError) as caught:
            tools.grep(pattern, path)
        assert reason in str(caught.value)
        assert_hides_root(str(caught.value), root)


@pytest.mark.parametrize("regex", [True, False])
def test_grep_empty_pattern_is_an_error(root: Path, tools: FolderTools, regex: bool) -> None:
    put(root / "f.txt", "x\n")

    with pytest.raises(ToolError):
        tools.grep("", regex=regex)


@pytest.mark.parametrize("regex", [True, False])
@pytest.mark.parametrize(
    "pattern", ["a\x00b", "one\ntwo", "z" * 3_000_000], ids=["nul", "nl", "3M"]
)
def test_grep_awkward_pattern_raises_nothing_but_tool_error(
    root: Path, tools: FolderTools, pattern: str, regex: bool
) -> None:
    put(root / "f.txt", "x\n")

    try:
        result = tools.grep(pattern, regex=regex)
    except ToolError as error:
        assert_hides_root(str(error), root)
    else:
        assert result == NO_MATCHES


@pytest.mark.parametrize("path", ["ghost", "ghost.txt", "sub/ghost", "a.txt/child"])
def test_grep_missing_path_is_an_error(root: Path, tools: FolderTools, path: str) -> None:
    put(root / "a.txt", "a\n")

    with pytest.raises(ToolError) as caught:
        tools.grep("a", path)

    assert path in str(caught.value)
    assert_hides_root(str(caught.value), root)


@pytest.mark.parametrize(
    ("context", "max_results"), [(-1, 50), (-20, 50), (2, 0), (2, -1), (0, -50)]
)
def test_grep_bad_numbers_are_errors(
    root: Path, tools: FolderTools, context: int, max_results: int
) -> None:
    put(root / "f.txt", "needle\n")

    with pytest.raises(ToolError):
        tools.grep("needle", context=context, max_results=max_results)


def test_grep_without_ripgrep_is_a_runtime_error(
    root: Path, tools: FolderTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(root / "f.txt", "needle\n")
    empty = tmp_path / "no-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    with pytest.raises(RuntimeError):
        tools.grep("needle")


# --- write_file ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "content", "size"),
    [
        ("a.txt", "hello\n", 6),
        ("new/deeper/b.md", "no newline", 10),
        ("empty.txt", "", 0),
        ("u.txt", "héllo ☕", 10),  # h1 é2 l1 l1 o1 space1 ☕3
        ("crlf.txt", "a\r\nb\rc\n", 7),  # a \r \n b \r c \n
        ("my notes ☕/-x.txt", "\ufeff\x00", 4),  # BOM 3, NUL 1
        pytest.param("my notes: ☕/-x.txt", "x", 1, marks=not_on_windows),
        (".hidden/.env", "k=v", 3),
    ],
)
def test_write_file_writes_exactly_the_content(
    root: Path, tools: FolderTools, path: str, content: str, size: int
) -> None:
    assert tools.write_file(path, content) == f"wrote {path} ({size} bytes)"

    assert (root / path).read_bytes() == content.encode("utf-8")


def test_write_file_overwrites(root: Path, tools: FolderTools) -> None:
    put(root / "f.txt", b"a much longer old content \xff\n")

    assert tools.write_file("f.txt", "new") == "wrote f.txt (3 bytes)"
    assert (root / "f.txt").read_bytes() == b"new"


@pytest.mark.parametrize("path", [".", "", "sub/..", "sub", "sub/inner", "alias"])
def test_write_file_to_a_directory_is_an_error(
    root: Path, tools: FolderTools, tmp_path: Path, path: str
) -> None:
    put(root / "sub" / "inner" / "f.txt", "x")
    (root / "alias").symlink_to("sub", target_is_directory=True)
    before = snapshot(tmp_path)

    with pytest.raises(ToolError) as caught:
        tools.write_file(path, "data")

    assert_hides_root(str(caught.value), root)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("path", ["a.txt/x", "a.txt/x/y.txt", "sub/b.txt/c"])
def test_write_file_below_a_file_is_an_error(
    root: Path, tools: FolderTools, tmp_path: Path, path: str
) -> None:
    put(root / "a.txt", "a")
    put(root / "sub" / "b.txt", "b")
    before = snapshot(tmp_path)

    with pytest.raises(ToolError) as caught:
        tools.write_file(path, "data")

    assert path in str(caught.value)
    assert_hides_root(str(caught.value), root)
    assert snapshot(tmp_path) == before


def test_write_file_content_that_cannot_be_encoded_is_a_tool_error(tools: FolderTools) -> None:
    with pytest.raises(ToolError):
        tools.write_file("f.txt", "bad \ud800 surrogate")


@pytest.mark.parametrize(
    ("path", "target"),
    [
        ("link.txt", "real/f.txt"),  # final component
        ("alias/f.txt", "real/f.txt"),  # parent directory
        ("alias/new/n.txt", "real/new/n.txt"),
        ("dangling.txt", "real/later.txt"),  # link to a file not there yet
    ],
)
def test_write_file_follows_symlinks_that_stay_inside(
    root: Path, tools: FolderTools, path: str, target: str
) -> None:
    put(root / "real" / "f.txt", "old")
    (root / "link.txt").symlink_to("real/f.txt")
    (root / "alias").symlink_to("real", target_is_directory=True)
    (root / "dangling.txt").symlink_to("real/later.txt")

    assert tools.write_file(path, "new").startswith("wrote ")

    assert (root / target).read_bytes() == b"new"
    assert (root / "link.txt").is_symlink()
    assert (root / "alias").is_symlink()
    assert (root / "dangling.txt").is_symlink()


# --- edit_file -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "old", "new", "after"),
    [
        ("one two three\n", "two", "2", "one 2 three\n"),
        ("a\nb\nc\n", "a\nb\n", "z\n", "z\nc\n"),
        ("keep drop keep", " drop", "", "keep keep"),
        ("all of it", "all of it", "none", "none"),
        ("x = a.*b[0]\nx = aab\n", "a.*b[0]", r"\1 \g<0> $&", "x = \\1 \\g<0> $&\nx = aab\n"),
        ("naïve ☕ café", "☕", "té", "naïve té café"),
        ("aaa", "aaa", "aaaa", "aaaa"),
        ("ab", "a", "aa", "aab"),
        ("Word word", "word", "w", "Word w"),  # case-sensitive
    ],
)
def test_edit_file_replaces_the_one_occurrence(
    root: Path, tools: FolderTools, before: str, old: str, new: str, after: str
) -> None:
    put(root / "sub" / "f.txt", before)

    assert tools.edit_file("sub/f.txt", old, new) == "edited sub/f.txt"

    assert (root / "sub" / "f.txt").read_bytes() == after.encode()


@pytest.mark.parametrize(
    ("before", "old", "new", "after"),
    [
        (b"a\r\nmid\r\nz\r\n", "mid", "MID", b"a\r\nMID\r\nz\r\n"),
        (b"a\rb\nc\r\nmid", "mid", "end", b"a\rb\nc\r\nend"),
        (b"one\r\ntwo\r\nthree\r\n", "one\r\ntwo", "1\n2", b"1\n2\r\nthree\r\n"),
        (b"x\n\n\n", "x", "y\r\n", b"y\r\n\n\n\n"),
    ],
)
def test_edit_file_preserves_line_endings(
    root: Path, tools: FolderTools, before: bytes, old: str, new: str, after: bytes
) -> None:
    put(root / "f.txt", before)

    tools.edit_file("f.txt", old, new)

    assert (root / "f.txt").read_bytes() == after


@pytest.mark.parametrize(
    ("content", "old", "count"),
    [
        ("some text\n", "absent", 0),
        ("Text", "text", 0),
        ("", "x", 0),
        ("ab ab", "ab", 2),
        ("ab\nab\nab\n", "ab", 3),
        ("q" * 12, "q", 12),
        ("aaa", "aa", 2),  # overlapping: positions 0, 1
        ("aaaa", "aa", 3),  # positions 0, 1, 2
        ("ababa", "aba", 2),  # positions 0, 2
    ],
)
def test_edit_file_needs_exactly_one_occurrence(
    root: Path, tools: FolderTools, content: str, old: str, count: int
) -> None:
    put(root / "f.txt", content)

    with pytest.raises(ToolError) as caught:
        tools.edit_file("f.txt", old, "replacement")

    message = str(caught.value)
    assert re.search(rf"(?<!\d){count}(?!\d)", message), message
    assert_hides_root(message, root)
    assert (root / "f.txt").read_bytes() == content.encode()


@pytest.mark.parametrize(
    ("content", "old", "new"),
    [
        (b"abc", "", "x"),
        (b"", "", "x"),
        (b"abc", "abc", "abc"),
        (b"abc", "b", "b"),
        (b"caf\xe9 needle\n", "needle", "pin"),  # not UTF-8, although old_str is there
        (b"\xff\xfe\x00a", "a", "b"),
        (b"abc", "b", "\ud800"),  # cannot be encoded
    ],
)
def test_edit_file_refuses_and_leaves_the_file_alone(
    root: Path, tools: FolderTools, content: bytes, old: str, new: str
) -> None:
    put(root / "f.txt", content)

    with pytest.raises(ToolError) as caught:
        tools.edit_file("f.txt", old, new)

    assert_hides_root(str(caught.value), root)
    assert (root / "f.txt").read_bytes() == content


@pytest.mark.parametrize(
    "path", ["ghost.txt", "ghost/f.txt", ".", "sub", "a.txt/child", "dangling.txt"]
)
def test_edit_file_needs_an_existing_file(
    root: Path, tools: FolderTools, tmp_path: Path, path: str
) -> None:
    put(root / "a.txt", "a")
    put(root / "sub" / "b.txt", "b")
    (root / "dangling.txt").symlink_to("nowhere.txt")
    before = snapshot(tmp_path)

    with pytest.raises(ToolError) as caught:
        tools.edit_file(path, "a", "b")

    assert path in str(caught.value)
    assert_hides_root(str(caught.value), root)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("path", ["link.txt", "alias/f.txt"])
def test_edit_file_follows_symlinks_that_stay_inside(
    root: Path, tools: FolderTools, path: str
) -> None:
    put(root / "real" / "f.txt", "old value")
    (root / "link.txt").symlink_to("real/f.txt")
    (root / "alias").symlink_to("real", target_is_directory=True)

    assert tools.edit_file(path, "old", "new").startswith("edited ")

    assert (root / "real" / "f.txt").read_bytes() == b"new value"
    assert (root / "link.txt").is_symlink()


# --- glob ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern",
    [
        "**/**/**/**",
        "**/**/**/**/*.md",
        "**/a/**/b/**/c/**",
        "a/**/**/b/**/**",
        "**/" * 20 + "*",
    ],
)
def test_glob_refuses_more_than_three_double_stars(
    root: Path, tools: FolderTools, pattern: str
) -> None:
    put(root / "a" / "b" / "c" / "f.md", "x")

    with pytest.raises(ToolError) as caught:
        tools.glob(pattern)

    assert "**" in str(caught.value)
    assert_hides_root(str(caught.value), root)
    # three are still allowed
    assert rows(tools.glob("**/**/**/*.md")) == ["a/b/c/f.md"]
    assert rows(tools.glob("**/a/**/c/**/*.md")) == ["a/b/c/f.md"]
