"""Semantic search over a folder: the chunks, the index and the format of a result."""

import os
import random
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator, Sequence
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from memh.memory.folder_tools import FolderTools, ToolError
from memh.memory.semantic import MAX_CHUNK_CHARS, MAX_K, Chunk, SemanticIndex, chunks

VOCABULARY = (
    "apple",
    "banana",
    "cherry",
    "date",
    "elder",
    "fig",
    "grape",
    "kiwi",
    "lemon",
    "mango",
)
HEADER = re.compile(r"^(\S.*?):(\d+)-(\d+) \(score (-?\d\.\d\d)\)$", re.MULTILINE)
NOTHING = "(no text to search)"


class WordEmbedder:
    """Counts the words of a fixed vocabulary, not normalised, and records its calls.

    A text in `table` has that vector instead.
    """

    def __init__(self, table: dict[str, list[float]] | None = None) -> None:
        self.table = table or {}
        self.batches: list[list[str]] = []
        self.queries: list[str] = []

    def vector(self, text: str) -> list[float]:
        if text.rstrip("\n") in self.table:
            return self.table[text.rstrip("\n")]
        words = re.findall(r"[a-z]+", text)
        return [float(words.count(word)) for word in VOCABULARY]

    def documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.batches.append(list(texts))
        return np.array([self.vector(text) for text in texts], dtype=np.float32)

    def query(self, text: str) -> NDArray[np.float32]:
        self.queries.append(text)
        return np.array(self.vector(text), dtype=np.float32)

    def embedded(self) -> list[str]:
        """Every text ever given to `documents`, sorted, without final line ends."""
        return sorted(text.rstrip("\n") for batch in self.batches for text in batch)


def put(root: Path, name: str, data: str | bytes) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def tree(base: Path) -> dict[str, tuple[str, bytes]]:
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


def found(result: str) -> list[str]:
    """The `path:start-end` of each passage of a result, in its order."""
    return [f"{path}:{start}-{end}" for path, start, end, _ in HEADER.findall(result)]


def paths(result: str) -> list[str]:
    return [path for path, *_ in HEADER.findall(result)]


def shape(text: str) -> list[tuple[int, int, str]]:
    return [(one.start_line, one.end_line, one.text.rstrip("\n")) for one in chunks(text)]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "root"
    path.mkdir()
    return path


@pytest.fixture
def embedder() -> WordEmbedder:
    return WordEmbedder()


@pytest.fixture
def index(embedder: WordEmbedder) -> SemanticIndex:
    return SemanticIndex(embedder)


# Chunks


def test_limits() -> None:
    assert MAX_CHUNK_CHARS == 1200
    assert MAX_K == 50


def test_a_chunk_is_frozen() -> None:
    chunk = Chunk(start_line=1, end_line=2, text="a\nb")

    assert (chunk.start_line, chunk.end_line, chunk.text) == (1, 2, "a\nb")
    assert chunk == Chunk(1, 2, "a\nb")
    with pytest.raises(FrozenInstanceError):
        chunk.text = "c"  # type: ignore[misc]


@pytest.mark.parametrize("text", ["", "\n", "\n\n\n", "   ", " \t \n\n  \n"])
def test_blank_text_has_no_chunks(text: str) -> None:
    assert chunks(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a", [(1, 1, "a")]),
        ("a\n", [(1, 1, "a")]),
        ("a\nb\nc\n", [(1, 3, "a\nb\nc")]),
        ("\n\nx y\n", [(1, 3, "\n\nx y")]),
        ("a\n\nb", [(1, 3, "a\n\nb")]),
        ("  indented  \n", [(1, 1, "  indented  ")]),
    ],
)
def test_short_text_is_one_chunk(text: str, expected: list[tuple[int, int, str]]) -> None:
    assert shape(text) == expected


def test_only_a_newline_ends_a_line() -> None:
    text = "a\rb\x0cc\x0bd\x1ce\x85f\u2028g\u2029h"

    assert shape(text + "\n") == [(1, 1, text)]


def test_two_lines_that_just_fit_are_one_chunk() -> None:
    # 600 + 1 line end + 599 = 1200
    first, second = "a" * 600, "b" * 599

    assert shape(f"{first}\n{second}\n") == [(1, 2, f"{first}\n{second}")]


def test_two_lines_one_character_too_long_are_two_chunks() -> None:
    # 600 + 1 line end + 600 = 1201
    first, second = "a" * 600, "b" * 600

    assert shape(f"{first}\n{second}\n") == [(1, 1, first), (2, 2, second)]


def test_lines_are_taken_as_long_as_they_fit() -> None:
    # 399 + 1 + 399 + 1 + 400 = 1200; the line "d" would make 1202
    lines = ["a" * 399, "b" * 399, "c" * 400, "d", "e" * 1199]
    # "d" + line end + 1199 = 1201, so "d" is alone
    assert shape("\n".join(lines)) == [
        (1, 3, "\n".join(lines[:3])),
        (4, 4, "d"),
        (5, 5, "e" * 1199),
    ]


def test_a_line_of_the_limit_is_one_chunk() -> None:
    assert shape("a" * 1200 + "\n") == [(1, 1, "a" * 1200)]


@pytest.mark.parametrize(
    ("length", "pieces"),
    [(1201, [1200, 1]), (2400, [1200, 1200]), (3000, [1200, 1200, 600])],
)
def test_a_longer_line_is_cut_into_pieces(length: int, pieces: list[int]) -> None:
    line = "".join(random.Random(length).choice("abcdefgh") for _ in range(length))

    found_pieces = chunks(f"{line}\n")

    assert [len(one.text.rstrip("\n")) for one in found_pieces] == pieces
    assert "".join(one.text.rstrip("\n") for one in found_pieces) == line
    assert [(one.start_line, one.end_line) for one in found_pieces] == [(1, 1)] * len(pieces)


def test_pieces_of_a_long_line_join_neither_neighbour() -> None:
    long = "a" * 1200 + "b" * 5

    assert shape(f"before\n{long}\nafter\nlast\n") == [
        (1, 1, "before"),
        (2, 2, "a" * 1200),
        (2, 2, "b" * 5),
        (3, 4, "after\nlast"),
    ]


def test_a_blank_chunk_between_long_lines_is_left_out() -> None:
    # The empty line 2 fits with neither neighbour: 1200 + 1 > 1200.
    assert shape("a" * 1200 + "\n\n" + "b" * 1200 + "\n") == [
        (1, 1, "a" * 1200),
        (3, 3, "b" * 1200),
    ]


def test_a_blank_piece_of_a_long_line_is_left_out() -> None:
    line = "a" * 1200 + " " * 1200 + "b" * 3

    assert shape(line) == [(1, 1, "a" * 1200), (1, 1, "bbb")]
    assert chunks(" " * 3000) == []


@pytest.mark.parametrize("character", ["é", "東", "🎉"])
def test_the_limit_counts_characters_not_bytes(character: str) -> None:
    assert shape(character * 1200) == [(1, 1, character * 1200)]
    assert shape(character * 1201) == [(1, 1, character * 1200), (1, 1, character)]


@pytest.mark.parametrize("seed", range(12))
def test_random_text_is_chunked_without_loss(seed: int) -> None:
    chance = random.Random(seed)
    lengths = [0, 0, 1, 5, 80, 300, 599, 600, 601, 1199, 1200, 1201, 2500]
    lines = []
    for _ in range(chance.randrange(1, 40)):
        length = chance.choice(lengths)
        letter = chance.choice("abcxyz")
        # Some short lines are blank; long ones never are, so no piece of them is left out.
        lines.append(" " * length if length < 100 and chance.random() < 0.3 else letter * length)

    result = chunks("\n".join(lines) + "\n")

    pieces: dict[int, str] = {}
    covered: set[int] = set()
    previous_end = 0
    for one in result:
        text = one.text.rstrip("\n")
        start, end = one.start_line, one.end_line
        assert 1 <= start <= end <= len(lines)
        assert text.strip() and len(text) <= 1200
        covered.update(range(start, end + 1))
        if start == end and len(lines[start - 1]) > 1200:
            assert start >= previous_end
            pieces[start] = pieces.get(start, "") + text
        else:
            assert start > previous_end
            assert text == "\n".join(lines[start - 1 : end]).rstrip("\n")
            if end < len(lines):  # one more line would not have fitted
                assert len("\n".join(lines[start - 1 : end + 1])) > 1200
        previous_end = end
    for number, line in enumerate(lines, start=1):
        if line.strip():
            assert number in covered, number
        if len(line) > 1200:
            assert pieces[number] == line


# The result


def test_the_result_is_ranked_by_cosine_and_formatted(root: Path, index: SemanticIndex) -> None:
    # Against the query "apple": b is 3/3 = 1.00, a is 1/sqrt(2) = 0.71,
    # c/d is 1/sqrt(1 + 4) = 0.45 and e is 0.
    put(root, "a.txt", "banana apple\n")
    put(root, "b.txt", "apple apple apple\n")
    put(root, "c/d.txt", "apple banana\nbanana\n")
    put(root, "e.txt", "cherry")

    assert index.search(root, "apple") == (
        "b.txt:1-1 (score 1.00)\n"
        "apple apple apple\n"
        "--\n"
        "a.txt:1-1 (score 0.71)\n"
        "banana apple\n"
        "--\n"
        "c/d.txt:1-2 (score 0.45)\n"
        "apple banana\nbanana\n"
        "--\n"
        "e.txt:1-1 (score 0.00)\n"
        "cherry"
    )


def test_cosine_is_not_the_dot_product(root: Path, index: SemanticIndex) -> None:
    # Dot products with "apple" are 3 and 1; cosines are 3/sqrt(18) = 0.71 and 1.
    put(root, "a.txt", "apple apple apple banana banana banana")
    put(root, "b.txt", "apple")
    # 3 / sqrt(9 + 16) = 0.60
    put(root, "c.txt", "apple apple apple cherry cherry cherry cherry")

    result = index.search(root, "apple")

    assert [(path, score) for path, _, _, score in HEADER.findall(result)] == [
        ("b.txt", "1.00"),
        ("a.txt", "0.71"),
        ("c.txt", "0.60"),
    ]


def test_the_query_decides_the_order(root: Path, index: SemanticIndex) -> None:
    put(root, "one.txt", "lemon lemon mango")
    put(root, "two.txt", "mango mango lemon")

    assert paths(index.search(root, "lemon")) == ["one.txt", "two.txt"]
    assert paths(index.search(root, "mango")) == ["two.txt", "one.txt"]


def test_negative_and_zero_vectors(root: Path) -> None:
    embedder = WordEmbedder({"q": [2, 0], "up": [7, 0], "void": [0, 0], "down": [-0.5, 0]})
    index = SemanticIndex(embedder)
    put(root, "a.txt", "down")
    put(root, "b.txt", "void")
    put(root, "c.txt", "up")

    result = index.search(root, "q")

    assert [(path, score) for path, _, _, score in HEADER.findall(result)] == [
        ("c.txt", "1.00"),
        ("b.txt", "0.00"),
        ("a.txt", "-1.00"),
    ]


def test_a_zero_query_vector_is_similar_to_nothing(root: Path, index: SemanticIndex) -> None:
    put(root, "b.txt", "apple")
    put(root, "a.txt", "banana")
    put(root, "c.txt", "no known word")

    result = index.search(root, "zzz")

    assert [(path, score) for path, _, _, score in HEADER.findall(result)] == [
        ("a.txt", "0.00"),
        ("b.txt", "0.00"),
        ("c.txt", "0.00"),
    ]


def test_ties_go_by_path(root: Path, index: SemanticIndex) -> None:
    for name in ("m.txt", "z/a.txt", "b.txt", "a.txt"):
        put(root, name, "apple")
    put(root, "c.txt", "apple apple")  # also exactly 1.00

    result = index.search(root, "apple")

    assert paths(result) == ["a.txt", "b.txt", "c.txt", "m.txt", "z/a.txt"]
    assert paths(index.search(root, "apple", k=2)) == ["a.txt", "b.txt"]


def test_ties_within_a_file_go_by_line_number(root: Path, index: SemanticIndex) -> None:
    padding = " " + "." * 1000  # no two such lines fit into one chunk
    lines = [("apple" if number in (2, 10) else "kiwi") + padding for number in range(1, 12)]
    put(root, "a.txt", "\n".join(lines) + "\n")

    assert found(index.search(root, "apple", k=3)) == ["a.txt:2-2", "a.txt:10-10", "a.txt:1-1"]


def graded_files(root: Path, count: int) -> list[str]:
    """Files whose similarity to "apple" falls with i; path order is the reverse of that."""
    names = [f"n{count - 1 - i:02}.txt" for i in range(count)]
    for i, name in enumerate(names):
        put(root, name, "apple" + " banana" * i)  # 1 / sqrt(1 + i*i)
    return names


@pytest.mark.parametrize(("k", "shown"), [(None, 8), (1, 1), (3, 3), (9, 9), (50, 50)])
def test_k_passages_are_shown(root: Path, index: SemanticIndex, k: int | None, shown: int) -> None:
    ranked = graded_files(root, 60)

    result = index.search(root, "apple") if k is None else index.search(root, "apple", k=k)

    assert paths(result) == ranked[:shown]
    assert result.split("\n").count("--") == shown - 1


def test_fewer_passages_than_k_are_all_shown(root: Path, index: SemanticIndex) -> None:
    ranked = graded_files(root, 3)

    assert paths(index.search(root, "apple", k=50)) == ranked
    assert paths(index.search(root, "apple")) == ranked


@pytest.mark.parametrize(
    "files",
    [
        {},
        {"empty.txt": b""},
        {"blank.txt": b"  \n\n\t\n", "deep/blank": b"\n"},
        {"binary": b"apple\x00apple"},
    ],
)
def test_nothing_to_search(
    files: dict[str, bytes], root: Path, index: SemanticIndex, embedder: WordEmbedder
) -> None:
    (root / "a-folder").mkdir()
    for name, data in files.items():
        put(root, name, data)

    assert index.search(root, "apple") == NOTHING
    index.refresh(root)
    assert embedder.batches == []


@pytest.mark.parametrize("query", ["", " ", "\n\t  ", "\ud800", "apple \udfff"])
def test_a_bad_query_is_an_error_for_the_agent(
    query: str, root: Path, index: SemanticIndex
) -> None:
    put(root, "a.txt", "apple")

    with pytest.raises(ToolError):
        index.search(root, query)


@pytest.mark.parametrize("k", [0, -1, -50, 51, 1000])
def test_k_out_of_range_is_an_error_for_the_agent(k: int, root: Path, index: SemanticIndex) -> None:
    put(root, "a.txt", "apple")

    with pytest.raises(ToolError):
        index.search(root, "apple", k=k)


def test_line_numbers_agree_with_read_file(root: Path, index: SemanticIndex) -> None:
    chance = random.Random(5)
    for name in ("a.txt", "b/c.txt", "d.md"):
        lines = [
            chance.choice(["", "apple", "banana " * 60, "u\u2028v\x0cw\rz", "東京 " * 150])
            for _ in range(60)
        ]
        put(root, name, "\n".join(lines))

    result = index.search(root, "apple", k=50)

    passages = result.split("\n--\n")
    assert len(passages) > 3
    tools = FolderTools(root)
    for passage in passages:
        header, _, text = passage.partition("\n")
        match = HEADER.fullmatch(header)
        assert match is not None, header
        shown = tools.read_file(match[1], int(match[2]), int(match[3]))
        read = "\n".join(line.partition("\t")[2] for line in shown.split("\n"))
        assert text.rstrip("\n") == read.rstrip("\n")


# What is indexed


def test_files_at_any_depth_are_indexed(root: Path, index: SemanticIndex) -> None:
    names = [".hidden", ".dir/inside.txt", "a.md", "deep/er/est/b", "noext", "with space.csv"]
    for name in names:
        put(root, name, "apple")

    assert paths(index.search(root, "apple")) == sorted(names)


def test_bytes_that_are_no_utf8_are_replaced(
    root: Path, index: SemanticIndex, embedder: WordEmbedder
) -> None:
    put(root, "a.txt", b"apple \xff\xfe banana\n")

    result = index.search(root, "apple")

    assert result == "a.txt:1-1 (score 0.71)\napple \ufffd\ufffd banana"
    assert embedder.embedded() == ["apple \ufffd\ufffd banana"]


@pytest.mark.parametrize("before", [0, 5, 200_000])
def test_a_file_with_a_nul_byte_is_left_out(
    before: int, root: Path, index: SemanticIndex, embedder: WordEmbedder
) -> None:
    put(root, "bin", b"a\n" * (before // 2) + b"apple\x00apple\n")
    put(root, "text", "banana")

    assert paths(index.search(root, "apple", k=50)) == ["text"]
    assert embedder.embedded() == ["banana"]


def test_symbolic_links_are_not_followed(
    root: Path, tmp_path: Path, index: SemanticIndex, embedder: WordEmbedder
) -> None:
    outside = tmp_path / "outside"
    put(outside, "secret.txt", "apple secret")
    put(root, "real/a.txt", "apple")
    (root / "file-link").symlink_to("real/a.txt")
    (root / "dir-link").symlink_to("real")
    (root / "out-file").symlink_to(outside / "secret.txt")
    (root / "out-dir").symlink_to(outside)
    (root / "dangling").symlink_to("nowhere")
    (root / "loop").symlink_to("loop")
    (root / "real" / "up").symlink_to("..")
    (root / "device").symlink_to("/dev/zero")

    assert paths(index.search(root, "apple", k=50)) == ["real/a.txt"]
    assert embedder.embedded() == ["apple"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no FIFO files")
def test_a_fifo_is_not_opened(root: Path, index: SemanticIndex) -> None:
    put(root, "a.txt", "apple")
    fifo = root / "pipe"
    os.mkfifo(fifo)
    results: list[str] = []
    thread = threading.Thread(
        target=lambda: results.append(index.search(root, "apple")), daemon=True
    )

    thread.start()
    thread.join(5)  # only a search that hangs takes this long
    if thread.is_alive():
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))  # lets the reader end
        pytest.fail("the search opened the FIFO")

    assert [paths(result) for result in results] == [["a.txt"]]


@pytest.fixture
def locked() -> Iterator[list[Path]]:
    """Paths made unreadable by a test, made readable again afterwards."""
    if sys.platform == "win32":
        pytest.skip("chmod does not make a file unreadable on Windows")
    if os.geteuid() == 0:
        pytest.skip("root can read everything")
    made: list[Path] = []
    yield made
    for path in made:
        path.chmod(0o700)


@pytest.mark.parametrize("indexed_before", [False, True])
def test_what_cannot_be_read_is_left_out(
    indexed_before: bool, root: Path, index: SemanticIndex, locked: list[Path]
) -> None:
    put(root, "open.txt", "apple")
    closed_file = put(root, "closed.txt", "apple one")
    put(root, "closed-dir/b.txt", "apple two")
    if indexed_before:
        assert len(paths(index.search(root, "apple"))) == 3
    for path in (closed_file, root / "closed-dir"):
        path.chmod(0)
        locked.append(path)

    assert paths(index.search(root, "apple")) == ["open.txt"]


def test_the_index_leaves_no_file_behind(root: Path, index: SemanticIndex) -> None:
    put(root, "a.txt", "apple")
    put(root, "b/c.txt", "banana")
    (root / "empty").mkdir()
    before = tree(root)

    index.refresh(root)
    index.search(root, "apple")

    assert tree(root) == before


# The index follows the files


def test_refresh_follows_every_kind_of_change(root: Path, index: SemanticIndex) -> None:
    def state() -> list[str]:
        result = index.search(root, "apple", k=50)
        return [] if result == NOTHING else sorted(result.split("\n--\n"))

    def passage(name: str, text: str) -> str:
        score = {"apple": "1.00", "apple banana": "0.71", "kiwi": "0.00"}[text]
        return f"{name}:1-1 (score {score})\n{text}"

    assert state() == []
    put(root, "a.txt", "apple")
    assert state() == [passage("a.txt", "apple")]
    put(root, "a.txt", "apple banana")
    assert state() == [passage("a.txt", "apple banana")]
    put(root, "d/b.txt", "kiwi")
    assert state() == [passage("a.txt", "apple banana"), passage("d/b.txt", "kiwi")]
    (root / "d").rename(root / "e")
    assert state() == [passage("a.txt", "apple banana"), passage("e/b.txt", "kiwi")]
    (root / "a.txt").unlink()
    assert state() == [passage("e/b.txt", "kiwi")]
    put(root, "a.txt", "apple")  # back again
    assert state() == [passage("a.txt", "apple"), passage("e/b.txt", "kiwi")]
    (root / "a.txt").unlink()
    (root / "a.txt").symlink_to("e/b.txt")
    assert state() == [passage("e/b.txt", "kiwi")]
    shutil.rmtree(root / "e")
    assert state() == []


def test_a_change_that_keeps_size_and_modification_time_is_seen(
    root: Path, index: SemanticIndex
) -> None:
    path = put(root, "a.txt", "apple\n")
    stamp = path.stat()
    assert index.search(root, "apple") == "a.txt:1-1 (score 1.00)\napple"

    for word, score in (("lemon", "0.00"), ("apple", "1.00"), ("grape", "0.00")):
        path.write_bytes(f"{word}\n".encode())
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert path.stat().st_size == stamp.st_size

        assert index.search(root, "apple") == f"a.txt:1-1 (score {score})\n{word}"


def test_the_index_follows_the_root_it_is_given(
    tmp_path: Path, index: SemanticIndex, embedder: WordEmbedder
) -> None:
    put(tmp_path / "one", "a.txt", "apple")
    put(tmp_path / "two", "b.txt", "apple")

    assert paths(index.search(tmp_path / "one", "apple")) == ["a.txt"]
    assert paths(index.search(tmp_path / "two", "apple")) == ["b.txt"]
    assert embedder.embedded() == ["apple"]


# Nothing is embedded twice


def test_all_new_texts_go_in_one_call_each_once(
    root: Path, index: SemanticIndex, embedder: WordEmbedder
) -> None:
    put(root, "a.txt", "apple")
    put(root, "b.txt", "banana")
    put(root, "c/d.txt", "apple")  # the same text as a.txt
    put(root, "blank.txt", "\n  \n")
    put(root, "long.txt", "k" * 2400)  # two pieces with the same text

    index.refresh(root)

    assert len(embedder.batches) == 1
    assert embedder.embedded() == sorted(["apple", "banana", "k" * 1200])
    result = index.search(root, "apple", k=50)
    assert found(result) == [
        "a.txt:1-1",
        "c/d.txt:1-1",
        "b.txt:1-1",
        "long.txt:1-1",
        "long.txt:1-1",
    ]
    assert len(embedder.batches) == 1
    assert embedder.queries == ["apple"]

    put(root, "e.txt", "cherry")
    put(root, "f.txt", "date")
    put(root, "g.txt", "banana")  # not new
    index.search(root, "apple")

    assert len(embedder.batches) == 2
    assert sorted(text.rstrip("\n") for text in embedder.batches[1]) == ["cherry", "date"]


def test_a_text_that_left_the_folder_is_not_embedded_again(
    root: Path, tmp_path: Path, index: SemanticIndex, embedder: WordEmbedder
) -> None:
    put(root, "a.txt", "apple")
    put(root, "b.txt", "banana")
    index.refresh(root)
    saved = tmp_path / "saved"
    shutil.copytree(root, saved)

    (root / "a.txt").rename(root / "moved.txt")
    index.refresh(root)
    put(root, "b.txt", "cherry")
    index.refresh(root)
    shutil.rmtree(root)
    root.mkdir()
    index.refresh(root)
    shutil.copytree(saved, root, dirs_exist_ok=True)

    assert found(index.search(root, "banana")) == ["b.txt:1-1", "a.txt:1-1"]
    assert embedder.embedded() == ["apple", "banana", "cherry"]
    assert len(embedder.batches) == 2


# Boundaries of the module


def test_the_module_needs_neither_fastembed_nor_the_benchmarks() -> None:
    script = (
        "import sys\n"
        "sys.modules['fastembed'] = None\n"
        "import memh.memory.semantic\n"
        "assert not [name for name in sys.modules if name.startswith('memh.benchmarks')]\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )

    assert done.returncode == 0, done.stderr
