from collections.abc import Callable
from pathlib import Path

import pytest

from memh import memory
from memh.memory.folder_tools import FolderTools, ToolError

SECRET = "TOPSECRET-do-not-leak"


def put(path: Path, data: str | bytes = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def numbered(first: int, last: int) -> list[str]:
    """Expected output for a file whose line n reads `line n`."""
    return [f"{n}\tline {n}" for n in range(first, last + 1)]


def make_lines(path: Path, count: int) -> None:
    put(path, "".join(f"line {n}\n" for n in range(1, count + 1)))


def rows(output: str) -> list[str]:
    """Split on newlines only, tolerating one final newline."""
    return output.removesuffix("\n").split("\n")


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
    """Symlinks inside the root that lead out of it."""
    put(root / "ok.txt", "fine\n")
    put(root / "secret.txt", "inside namesake\n")
    (root / "abs_file.txt").symlink_to(outside / "secret.txt")
    (root / "rel_file.txt").symlink_to(Path("..") / "outside" / "secret.txt")
    (root / "chain.txt").symlink_to("abs_file.txt")
    (root / "out_dir").symlink_to(outside, target_is_directory=True)
    (root / "out_nested").symlink_to(outside / "nested", target_is_directory=True)
    return root


def test_package_has_a_docstring() -> None:
    assert memory.__doc__


def test_tool_error_is_an_exception() -> None:
    assert issubclass(ToolError, Exception)
    assert str(ToolError("boom")) == "boom"


# --- resolve ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (".", ""),
        ("a.txt", "a.txt"),
        ("sub/b.txt", "sub/b.txt"),
        ("sub/../a.txt", "a.txt"),
        ("sub/..", ""),
        ("../root/a.txt", "a.txt"),  # leaves and comes back: the result is inside
        ("not/yet/there.txt", "not/yet/there.txt"),
    ],
)
def test_resolve_accepts_paths_that_stay_inside(
    root: Path, tools: FolderTools, given: str, expected: str
) -> None:
    put(root / "a.txt", "a")
    put(root / "sub" / "b.txt", "b")

    result = tools.resolve(given)

    assert isinstance(result, Path)
    assert result == root.resolve() / expected


def test_resolve_follows_symlinks_that_stay_inside(root: Path, tools: FolderTools) -> None:
    put(root / "real" / "f.txt", "x")
    (root / "alias").symlink_to("real", target_is_directory=True)

    assert tools.resolve("alias/f.txt") == root.resolve() / "real" / "f.txt"


@pytest.mark.parametrize(
    "given",
    [
        "..",
        "../",
        "../outside/secret.txt",
        "../../../../../../../../etc/passwd",
        "sub/../../outside/secret.txt",
        "../outside/does-not-exist.txt",
        "../root-evil/x.txt",  # shares the root's name as a string prefix
        "abs_file.txt",
        "rel_file.txt",
        "chain.txt",
        "out_dir",
        "out_dir/secret.txt",
        "out_dir/new-file.txt",
        "out_nested/deep.txt",
        # `..` after a symlink goes to the parent of the target, which is outside
        "out_nested/../secret.txt",
    ],
)
@pytest.mark.parametrize("tool", ["resolve", "read_file", "list_dir"])
def test_escapes_are_refused(escapes: Path, tool: str, given: str) -> None:
    put(escapes.parent / "root-evil" / "x.txt", SECRET)
    put(escapes / "sub" / "s.txt", "s")
    call: Callable[[str], object] = getattr(FolderTools(escapes), tool)

    with pytest.raises(ToolError) as caught:
        call(given)

    message = str(caught.value)
    assert given in message
    assert SECRET not in message
    assert_hides_root(message, escapes)


@pytest.mark.parametrize("tool", ["resolve", "read_file", "list_dir"])
@pytest.mark.parametrize("target", ["/", "/etc/passwd", "inside-file", "inside-root", "outside"])
def test_absolute_paths_are_always_refused(
    root: Path, outside: Path, tool: str, target: str
) -> None:
    put(root / "a.txt", "a")
    given = {
        "inside-file": str(root / "a.txt"),
        "inside-root": str(root),
        "outside": str(outside / "secret.txt"),
    }.get(target, target)
    call: Callable[[str], object] = getattr(FolderTools(root), tool)

    with pytest.raises(ToolError) as caught:
        call(given)

    assert given in str(caught.value)


@pytest.mark.parametrize("tool", ["resolve", "read_file", "list_dir"])
@pytest.mark.parametrize("given", ["\x00", "a\x00.txt", "sub/\x00/b", "../\x00"])
def test_nul_byte_is_a_tool_error(root: Path, tool: str, given: str) -> None:
    put(root / "a.txt", "a")
    call: Callable[[str], object] = getattr(FolderTools(root), tool)

    with pytest.raises(ToolError) as caught:
        call(given)

    assert_hides_root(str(caught.value), root)


@pytest.mark.parametrize(
    "given", ["missing", "missing/deeper", "plain.txt", "link_to_file", "dangling"]
)
def test_root_must_be_an_existing_directory(tmp_path: Path, given: str) -> None:
    put(tmp_path / "plain.txt", "x")
    (tmp_path / "link_to_file").symlink_to("plain.txt")
    (tmp_path / "dangling").symlink_to("nowhere")

    with pytest.raises(ValueError):
        FolderTools(tmp_path / given)

    assert not (tmp_path / "missing").exists()
    assert not (tmp_path / "nowhere").exists()


def test_root_reached_through_a_symlink_works(tmp_path: Path, root: Path) -> None:
    put(root / "sub" / "a.txt", "hi\n")
    link = tmp_path / "root_link"
    link.symlink_to(root, target_is_directory=True)
    tools = FolderTools(link)

    assert rows(tools.read_file("sub/a.txt")) == ["1\thi"]
    assert rows(tools.list_dir(depth=2)) == ["dir  sub/", "file sub/a.txt (3 bytes)"]
    assert rows(tools.glob("**/*.txt")) == ["sub/a.txt"]
    for given in ("nope.txt", "../outside"):
        with pytest.raises(ToolError) as caught:
            tools.read_file(given)
        assert_hides_root(str(caught.value), link)


# --- list_dir --------------------------------------------------------------------------------


@pytest.fixture
def tree(root: Path) -> Path:
    put(root / "zeta.txt", "12345")  # 5 bytes
    put(root / "alpha.md", "héllo\n")  # h, é (2 bytes), l, l, o, newline = 7 bytes
    put(root / "empty.bin")  # 0 bytes
    put(root / "mid" / "one.txt", "1")  # 1 byte
    put(root / "mid" / "inner" / "two.txt", "22")  # 2 bytes
    put(root / "mid" / "inner" / "deeper" / "three.txt", "333")  # 3 bytes
    (root / "hollow").mkdir()
    return root


TOP = [
    "file alpha.md (7 bytes)",
    "file empty.bin (0 bytes)",
    "dir  hollow/",
    "dir  mid/",
    "file zeta.txt (5 bytes)",
]


def test_list_dir_defaults_to_direct_children_of_the_root(tree: Path) -> None:
    tools = FolderTools(tree)

    assert rows(tools.list_dir()) == TOP
    assert rows(tools.list_dir(".", 1)) == TOP
    assert rows(tools.list_dir(path=".", depth=1)) == TOP


def test_list_dir_depth_two_sorts_by_relative_path(tree: Path) -> None:
    assert rows(FolderTools(tree).list_dir(depth=2)) == [
        "file alpha.md (7 bytes)",
        "file empty.bin (0 bytes)",
        "dir  hollow/",
        "dir  mid/",
        "dir  mid/inner/",
        "file mid/one.txt (1 bytes)",
        "file zeta.txt (5 bytes)",
    ]


@pytest.mark.parametrize("depth", [4, 50])
def test_list_dir_deep_shows_everything(tree: Path, depth: int) -> None:
    assert rows(FolderTools(tree).list_dir(depth=depth)) == [
        "file alpha.md (7 bytes)",
        "file empty.bin (0 bytes)",
        "dir  hollow/",
        "dir  mid/",
        "dir  mid/inner/",
        "dir  mid/inner/deeper/",
        "file mid/inner/deeper/three.txt (3 bytes)",
        "file mid/inner/two.txt (2 bytes)",
        "file mid/one.txt (1 bytes)",
        "file zeta.txt (5 bytes)",
    ]


def test_list_dir_of_a_subdirectory_keeps_paths_relative_to_the_root(tree: Path) -> None:
    tools = FolderTools(tree)

    assert rows(tools.list_dir("mid")) == ["dir  mid/inner/", "file mid/one.txt (1 bytes)"]
    assert rows(tools.list_dir("mid/inner", depth=2)) == [
        "dir  mid/inner/deeper/",
        "file mid/inner/deeper/three.txt (3 bytes)",
        "file mid/inner/two.txt (2 bytes)",
    ]


@pytest.mark.parametrize("depth", [1, 3])
def test_list_dir_empty_directory(tree: Path, depth: int) -> None:
    assert FolderTools(tree).list_dir("hollow", depth=depth) == "(empty)"


def test_list_dir_empty_root(tools: FolderTools) -> None:
    assert tools.list_dir() == "(empty)"


@pytest.mark.parametrize("depth", [0, -1, -100])
def test_list_dir_depth_below_one_is_an_error(tree: Path, depth: int) -> None:
    with pytest.raises(ToolError):
        FolderTools(tree).list_dir(depth=depth)


@pytest.mark.parametrize("given", ["ghost", "mid/ghost", "zeta.txt", "mid/one.txt"])
def test_list_dir_missing_path_or_file_is_an_error(tree: Path, given: str) -> None:
    with pytest.raises(ToolError) as caught:
        FolderTools(tree).list_dir(given)

    assert given in str(caught.value)
    assert_hides_root(str(caught.value), tree)


def test_list_dir_lists_but_does_not_enter_symlinked_directories(root: Path) -> None:
    put(root / "real" / "f.txt", "abc")
    (root / "shortcut").symlink_to("real", target_is_directory=True)

    assert rows(FolderTools(root).list_dir(depth=5)) == [
        "dir  real/",
        "file real/f.txt (3 bytes)",
        "dir  shortcut/",
    ]


def test_list_dir_never_shows_what_is_behind_an_outside_link(root: Path, outside: Path) -> None:
    put(root / "ok.txt", "ok")
    (root / "out_dir").symlink_to(outside, target_is_directory=True)

    output = FolderTools(root).list_dir(depth=5)

    assert "file ok.txt (2 bytes)" in rows(output)
    assert "out_dir/" in output
    assert "secret" not in output
    assert "nested" not in output
    assert "deep" not in output


# --- glob ------------------------------------------------------------------------------------


@pytest.fixture
def notes(root: Path) -> Path:
    put(root / "readme.md")
    put(root / "todo.txt")
    put(root / "notes" / "b.md")
    put(root / "notes" / "a.md")
    put(root / "notes" / "c.txt")
    put(root / "notes" / "old" / "z.md")
    put(root / "work" / "plan.md")
    return root


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("*.md", ["readme.md"]),
        ("*", ["notes/", "readme.md", "todo.txt", "work/"]),
        ("notes/*.md", ["notes/a.md", "notes/b.md"]),
        ("notes/*", ["notes/a.md", "notes/b.md", "notes/c.txt", "notes/old/"]),
        ("**/*.md", ["notes/a.md", "notes/b.md", "notes/old/z.md", "readme.md", "work/plan.md"]),
        ("notes/**/*.md", ["notes/a.md", "notes/b.md", "notes/old/z.md"]),
        ("**/old", ["notes/old/"]),
        ("*/plan.md", ["work/plan.md"]),
        ("notes/?.txt", ["notes/c.txt"]),
        ("notes/[ab].md", ["notes/a.md", "notes/b.md"]),
        ("todo.txt", ["todo.txt"]),
        ("wor*", ["work/"]),
    ],
)
def test_glob_matches(notes: Path, pattern: str, expected: list[str]) -> None:
    assert rows(FolderTools(notes).glob(pattern)) == expected


@pytest.mark.parametrize("pattern", ["*.py", "nothing", "notes/*.csv", "ghost/**/*.md"])
def test_glob_without_matches(notes: Path, pattern: str) -> None:
    assert FolderTools(notes).glob(pattern) == "(no matches)"


@pytest.mark.parametrize(
    "pattern",
    ["", "..", "../*", "../outside/*", "notes/../*", "**/../*", "/", "/etc/*"],
)
def test_glob_refuses_bad_patterns(notes: Path, outside: Path, pattern: str) -> None:
    with pytest.raises(ToolError) as caught:
        FolderTools(notes).glob(pattern)

    assert_hides_root(str(caught.value), notes)


def test_glob_refuses_an_absolute_pattern_inside_the_root(notes: Path) -> None:
    with pytest.raises(ToolError):
        FolderTools(notes).glob(f"{notes}/*.md")


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("*", ["inside_link.txt", "ok.txt", "secret.txt"]),
        ("*.txt", ["inside_link.txt", "ok.txt", "secret.txt"]),
        ("**/*.txt", ["inside_link.txt", "ok.txt", "secret.txt"]),
    ],
)
def test_glob_drops_matches_that_resolve_outside(
    escapes: Path, pattern: str, expected: list[str]
) -> None:
    (escapes / "inside_link.txt").symlink_to("ok.txt")

    assert rows(FolderTools(escapes).glob(pattern)) == expected


@pytest.mark.parametrize(
    "pattern",
    ["out_dir", "out_dir/*", "out_dir/secret.txt", "out_nested/*.txt", "*/deep.txt", "abs_*"],
)
def test_glob_through_an_outside_link_matches_nothing(escapes: Path, pattern: str) -> None:
    assert FolderTools(escapes).glob(pattern) == "(no matches)"


# --- symlink loops ---------------------------------------------------------------------------


@pytest.fixture
def loops(root: Path, outside: Path) -> Path:
    """Symlink loops, a way out, and links that hide one behind the other."""
    put(root / "ok.txt", "fine\n")
    (root / "sub").mkdir()
    links = {
        "loop": "loop",
        "a": "b",
        "b": "a",
        "od": str(outside),
        "sneaky": "loop/../od/secret.txt",
        # the loop sits behind one or more further links
        "hop": "loop",
        "via": "hop/../od/secret.txt",
        "far": "via",
        "behind_cycle": "b/../od",
        "sub/back": "../a/../od/secret.txt",
        # loops that are longer than a link pointing at itself
        "grow": "grow/more",
        "q": "sub/p",
        "sub/p": "../q",
    }
    for name, target in links.items():
        (root / name).symlink_to(target)
    return root


@pytest.mark.parametrize(
    "given",
    [
        "loop/../od/secret.txt",
        "loop/x/../../od/secret.txt",
        "loop/../od/new-file.txt",
        "loop/../od",
        "a/../od/secret.txt",
        "b/x/../../od/secret.txt",
        "sneaky",
        "hop/../od/secret.txt",
        "via",
        "far",
        "behind_cycle",
        "behind_cycle/secret.txt",
        "sub/back",
        "grow/../od/secret.txt",
        "q/../od/secret.txt",
        "sub/p/../../od/secret.txt",
    ],
)
@pytest.mark.parametrize("tool", ["resolve", "read_file", "list_dir"])
def test_a_symlink_loop_cannot_be_used_to_escape(loops: Path, tool: str, given: str) -> None:
    call: Callable[[str], object] = getattr(FolderTools(loops), tool)

    with pytest.raises(ToolError) as caught:
        call(given)

    message = str(caught.value)
    assert given in message
    assert SECRET not in message
    assert_hides_root(message, loops)


@pytest.mark.parametrize(
    "given",
    [
        "loop",
        "loop/x",
        "loop/..",
        "loop/../ok.txt",  # would end inside, but it meets a loop
        "a",
        "b/ok.txt",
        "a/../ok.txt",
        "hop/../ok.txt",
        "grow",
        "q",
    ],
)
@pytest.mark.parametrize("tool", ["resolve", "read_file", "list_dir"])
def test_a_path_meeting_a_loop_is_always_an_error(loops: Path, tool: str, given: str) -> None:
    call: Callable[[str], object] = getattr(FolderTools(loops), tool)

    with pytest.raises(ToolError) as caught:
        call(given)

    assert given in str(caught.value)
    assert_hides_root(str(caught.value), loops)


@pytest.mark.parametrize("pattern", ["*", "**/*"])
def test_glob_drops_links_that_leave_through_a_loop(loops: Path, pattern: str) -> None:
    matched = rows(FolderTools(loops).glob(pattern))

    assert "ok.txt" in matched
    assert "sub/" in matched
    for name in ("sneaky", "via", "far", "behind_cycle", "sub/back", "od"):
        assert name not in matched
        assert f"{name}/" not in matched
    assert not any("secret" in line for line in matched)


@pytest.mark.parametrize("pattern", ["sneaky", "via", "f?r", "sub/back", "behind_cycle"])
def test_glob_naming_a_link_through_a_loop_matches_nothing(loops: Path, pattern: str) -> None:
    assert FolderTools(loops).glob(pattern) == "(no matches)"


def test_list_dir_of_a_folder_containing_loops_still_works(loops: Path) -> None:
    output = FolderTools(loops).list_dir(depth=3)

    assert "file ok.txt (5 bytes)" in rows(output)
    assert "secret" not in output.replace("od/secret.txt", "")
    assert SECRET not in output


def test_passing_through_one_link_twice_is_not_a_loop(root: Path, tools: FolderTools) -> None:
    put(root / "ok.txt", "fine\n")
    (root / "sub").mkdir()
    (root / "self").symlink_to(".")
    (root / "sub" / "up").symlink_to("..")

    for given in ("self/self/self/ok.txt", "sub/up/sub/up/ok.txt", "self/sub/../self/ok.txt"):
        assert rows(tools.read_file(given)) == ["1\tfine"]


@pytest.mark.parametrize(
    "pattern",
    ["a/" * 1500 + "b", "*/" * 1500, "**/" * 1500 + "b"],
    ids=["deep-literal", "deep-stars", "deep-recursive"],
)
def test_glob_with_a_very_deep_pattern_does_not_crash(
    root: Path, tools: FolderTools, pattern: str
) -> None:
    put(root / "a" / "f.txt", "x")

    try:
        result = tools.glob(pattern)
    except ToolError as error:
        assert_hides_root(str(error), root)
    else:
        assert isinstance(result, str)


# --- hidden entries and sort order -----------------------------------------------------------


@pytest.fixture
def hidden(root: Path) -> Path:
    put(root / ".env", "k=1")  # 3 bytes
    put(root / ".cache" / "note.md", "ab")  # 2 bytes
    put(root / "docs" / ".draft.md", "abcd")  # 4 bytes
    put(root / "docs" / "final.md", "a")  # 1 byte
    return root


def test_list_dir_includes_hidden_entries(hidden: Path) -> None:
    tools = FolderTools(hidden)

    assert rows(tools.list_dir()) == ["dir  .cache/", "file .env (3 bytes)", "dir  docs/"]
    assert rows(tools.list_dir(depth=2)) == [
        "dir  .cache/",
        "file .cache/note.md (2 bytes)",
        "file .env (3 bytes)",
        "dir  docs/",
        "file docs/.draft.md (4 bytes)",
        "file docs/final.md (1 bytes)",
    ]
    assert rows(tools.list_dir(".cache")) == ["file .cache/note.md (2 bytes)"]


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("*", [".cache/", ".env", "docs/"]),
        ("docs/*", ["docs/.draft.md", "docs/final.md"]),
        ("*/*.md", [".cache/note.md", "docs/.draft.md", "docs/final.md"]),
        ("**/*.md", [".cache/note.md", "docs/.draft.md", "docs/final.md"]),
        (".*", [".cache/", ".env"]),
    ],
)
def test_glob_includes_hidden_entries(hidden: Path, pattern: str, expected: list[str]) -> None:
    assert rows(FolderTools(hidden).glob(pattern)) == expected


@pytest.fixture
def unordered(root: Path) -> Path:
    """Names whose plain string order differs from per-component and case-blind orders."""
    put(root / "sub" / "x")
    put(root / "sub-a")
    put(root / "sub.txt")
    put(root / "alpha")
    put(root / "Zed")
    return root


def test_list_dir_sorts_by_plain_string_of_the_path(unordered: Path) -> None:
    # "Z" (90) < "a" (97); after "sub": end < "-" (45) < "." (46) < "/" (47)
    assert rows(FolderTools(unordered).list_dir(depth=2)) == [
        "file Zed (0 bytes)",
        "file alpha (0 bytes)",
        "dir  sub/",
        "file sub-a (0 bytes)",
        "file sub.txt (0 bytes)",
        "file sub/x (0 bytes)",
    ]


def test_glob_sorts_by_plain_string_of_the_path(unordered: Path) -> None:
    # "sub" sorts before "sub-a" because the "/" is added after sorting
    assert rows(FolderTools(unordered).glob("**/*")) == [
        "Zed",
        "alpha",
        "sub/",
        "sub-a",
        "sub.txt",
        "sub/x",
    ]


# --- read_file -------------------------------------------------------------------------------


def test_read_file_numbers_every_line(root: Path, tools: FolderTools) -> None:
    put(root / "sub" / "f.txt", "first\n\n  indented\twith tab\nlast\n")

    assert rows(tools.read_file("sub/f.txt")) == [
        "1\tfirst",
        "2\t",
        "3\t  indented\twith tab",
        "4\tlast",
    ]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("solo", ["1\tsolo"]),
        ("solo\n", ["1\tsolo"]),
        ("a\nb", ["1\ta", "2\tb"]),
        ("a\n\n", ["1\ta", "2\t"]),
        ("\n", ["1\t"]),
        ("a\r\nb\r\n", ["1\ta\r", "2\tb\r"]),
        ("a\rb\n", ["1\ta\rb"]),
        ("a\x0bb\x0cc\x1cd\x85e\u2028f\u2029g\n", ["1\ta\x0bb\x0cc\x1cd\x85e\u2028f\u2029g"]),
    ],
)
def test_read_file_splits_only_on_newline(
    root: Path, tools: FolderTools, content: str, expected: list[str]
) -> None:
    put(root / "f.txt", content)

    assert rows(tools.read_file("f.txt")) == expected


@pytest.mark.parametrize(
    ("start", "end", "first", "last"),
    [
        (None, None, 1, 10),
        (3, 5, 3, 5),
        (7, 7, 7, 7),
        (8, None, 8, 10),
        (None, 2, 1, 2),
        (10, 10, 10, 10),
        (9, 500, 9, 10),
        (None, 5000, 1, 10),  # asks for more than the cap, but nothing is cut off
    ],
)
def test_read_file_bounds_are_inclusive(
    root: Path,
    tools: FolderTools,
    start: int | None,
    end: int | None,
    first: int,
    last: int,
) -> None:
    make_lines(root / "f.txt", 10)

    output = tools.read_file("f.txt", start_line=start, end_line=end)

    assert rows(output) == numbered(first, last)


def test_read_file_bounds_can_be_positional(root: Path, tools: FolderTools) -> None:
    make_lines(root / "f.txt", 10)

    assert rows(tools.read_file("f.txt", 2, 4)) == numbered(2, 4)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0, None),
        (-1, None),
        (-5, 3),
        (0, 0),
        (3, 2),
        (8, 1),
        (None, 0),  # start defaults to line 1
        (4, None),  # the file has 3 lines; its final newline does not add a fourth
        (4, 9),
        (1000, None),
    ],
)
def test_read_file_bad_ranges(
    root: Path, tools: FolderTools, start: int | None, end: int | None
) -> None:
    make_lines(root / "f.txt", 3)

    with pytest.raises(ToolError) as caught:
        tools.read_file("f.txt", start_line=start, end_line=end)

    assert_hides_root(str(caught.value), root)


@pytest.mark.parametrize("count", [1999, 2000])
def test_read_file_up_to_the_cap_is_not_truncated(
    root: Path, tools: FolderTools, count: int
) -> None:
    make_lines(root / "f.txt", count)

    assert rows(tools.read_file("f.txt")) == numbered(1, count)


@pytest.mark.parametrize(
    ("total", "start", "end", "first", "last"),
    [
        # 2,000 lines from `first` end at first + 1999
        (2001, None, None, 1, 2000),
        (4321, None, None, 1, 2000),
        (4321, 101, None, 101, 2100),
        (4321, 101, 2101, 101, 2100),  # 2101 - 101 + 1 = 2001 requested
        (2500, None, 2400, 1, 2000),
        (2500, 1, 9999, 1, 2000),
    ],
)
def test_read_file_truncates_past_the_cap(
    root: Path,
    tools: FolderTools,
    total: int,
    start: int | None,
    end: int | None,
    first: int,
    last: int,
) -> None:
    make_lines(root / "f.txt", total)

    output = rows(tools.read_file("f.txt", start, end))

    marker = f"[truncated: showing lines {first}-{last} of {total}]"
    assert output == [*numbered(first, last), marker]


@pytest.mark.parametrize(
    ("start", "end", "first", "last"),
    [
        (101, 2100, 101, 2100),  # exactly 2,000 requested
        (1001, None, 1001, 2500),  # 1,500 lines remain
        (2400, 2410, 2400, 2410),
    ],
)
def test_read_file_ranges_within_the_cap_of_a_long_file(
    root: Path, tools: FolderTools, start: int, end: int | None, first: int, last: int
) -> None:
    make_lines(root / "f.txt", 2500)

    assert rows(tools.read_file("f.txt", start, end)) == numbered(first, last)


def test_read_file_empty_file(root: Path, tools: FolderTools) -> None:
    put(root / "blank.txt")

    assert tools.read_file("blank.txt") == "(empty file)"


def test_read_file_replaces_bytes_that_are_not_utf8(root: Path, tools: FolderTools) -> None:
    put(root / "bin.dat", b"caf\xe9 ol\xc3\xa9\n\xff\xfe\nplain\n")

    output = rows(tools.read_file("bin.dat"))

    assert output == ["1\tcaf\ufffd ol\u00e9", "2\t\ufffd\ufffd", "3\tplain"]


def test_read_file_follows_a_symlink_that_stays_inside(root: Path, tools: FolderTools) -> None:
    put(root / "real.txt", "content\n")
    (root / "link.txt").symlink_to("real.txt")

    assert rows(tools.read_file("link.txt")) == ["1\tcontent"]


@pytest.mark.parametrize(
    "given", ["ghost.txt", "sub/ghost.txt", "ghost/f.txt", "a.txt/child", ".", "sub", "sub/.."]
)
def test_read_file_missing_file_or_directory(root: Path, tools: FolderTools, given: str) -> None:
    put(root / "a.txt", "a")
    put(root / "sub" / "b.txt", "b")

    with pytest.raises(ToolError) as caught:
        tools.read_file(given)

    assert given in str(caught.value)
    assert_hides_root(str(caught.value), root)
