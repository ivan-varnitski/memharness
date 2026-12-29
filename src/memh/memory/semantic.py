"""Search a folder by meaning: its text in chunks, and an index of their vectors."""

import hashlib
import os
import re
import stat
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from memh.memory.folder_tools import ToolError

MAX_CHUNK_CHARS = 1_200
MAX_K = 50


class Embedder(Protocol):
    """A model that turns text into vectors; they do not have to be normalised."""

    def documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return one row for each text."""
        ...

    def query(self, text: str) -> NDArray[np.float32]:
        """Return the vector of a query."""
        ...


@dataclass(frozen=True)
class Chunk:
    """Consecutive lines of a file, or a piece of one long line; both bounds are inclusive."""

    start_line: int
    end_line: int
    text: str


def chunks(text: str) -> list[Chunk]:
    """Cut ``text`` into chunks of at most ``MAX_CHUNK_CHARS``, leaving out the blank ones."""
    lines = text.split("\n")  # as read_file does, so that the line numbers agree
    if lines[-1] == "":
        lines.pop()
    return [chunk for chunk in _cut(lines) if chunk.text.strip()]


def _cut(lines: list[str]) -> Iterator[Chunk]:
    """All chunks of ``lines``, also blank and empty ones."""
    start = 0  # lines[start:number] wait for their chunk
    size = -1  # their characters, with the line ends between them
    for number, line in enumerate(lines):
        if size + 1 + len(line) > MAX_CHUNK_CHARS:
            yield Chunk(start + 1, number, "\n".join(lines[start:number]))
            start, size = number, -1
        if len(line) > MAX_CHUNK_CHARS:
            for offset in range(0, len(line), MAX_CHUNK_CHARS):
                yield Chunk(number + 1, number + 1, line[offset : offset + MAX_CHUNK_CHARS])
            start = number + 1
        else:
            size += 1 + len(line)
    yield Chunk(start + 1, len(lines), "\n".join(lines[start:]))


if sys.platform == "win32":

    def _text_files(root: Path) -> Iterator[tuple[str, bytes]]:
        """The relative path and content of every readable text file below ``root``."""
        base = root.resolve()
        for folder, folders, names in os.walk(base):  # enters junctions, but no links
            folders[:] = [name for name in folders if not os.path.isjunction(Path(folder, name))]
            for name in names:
                path = Path(folder, name)
                try:
                    data = path.read_bytes() if stat.S_ISREG(path.lstat().st_mode) else None
                except OSError:
                    continue  # unreadable or just deleted: the search works without this file
                if data is not None and b"\0" not in data:
                    yield path.relative_to(base).as_posix(), data

else:

    def _text_files(root: Path) -> Iterator[tuple[str, bytes]]:
        """The relative path and content of every readable text file below ``root``."""
        base = root.resolve()
        # fwalk ignores a folder it cannot read, and does not enter one replaced by a link.
        for parent, _, names, parent_fd in os.fwalk(base):
            for name in names:
                try:
                    data = _read_regular(name, parent_fd)
                except OSError:
                    continue  # unreadable or just deleted: the search works without this file
                if data is not None and b"\0" not in data:
                    yield Path(parent, name).relative_to(base).as_posix(), data

    def _read_regular(name: str, parent_fd: int) -> bytes | None:
        """The content of a file, or None if it is a link, FIFO or device, which is not opened."""
        if not stat.S_ISREG(os.stat(name, dir_fd=parent_fd, follow_symlinks=False).st_mode):
            return None
        # The file may be replaced after the check: a link is refused and a FIFO does not block.
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with open(name, "rb", opener=lambda path, _: os.open(path, flags, dir_fd=parent_fd)) as f:
            return f.read() if stat.S_ISREG(os.fstat(f.fileno()).st_mode) else None


def _unit(vectors: NDArray[np.float32]) -> NDArray[np.float64]:
    """``vectors`` with length 1; a zero vector stays as it is."""
    exact = np.asarray(vectors, dtype=np.float64)
    lengths = np.linalg.norm(exact, axis=-1, keepdims=True)
    return np.asarray(exact / np.where(lengths > 0, lengths, 1.0), dtype=np.float64)


class SemanticIndex:
    """The chunks of a folder, and the vector of every text it ever held."""

    def __init__(self, embedder: Embedder) -> None:
        """Start empty; ``embedder`` may be shared with other indexes."""
        self._embedder = embedder
        self._vectors: NDArray[np.float64] | None = None  # one row for each text
        self._rows: dict[str, int] = {}  # text: its row
        self._chunks: dict[bytes, list[Chunk]] = {}  # hash of a file's content: its chunks
        self._passages: list[tuple[str, Chunk]] = []  # by path and line

    def refresh(self, root: Path) -> None:
        """Make the index match the files below ``root``, embedding only new text."""
        # Every file is read, as modification times prove nothing; only changed ones are cut.
        contents: dict[bytes, list[Chunk]] = {}
        files: list[tuple[str, bytes]] = []
        for path, data in _text_files(root):
            digest = hashlib.sha256(data).digest()
            if digest not in contents:
                known = self._chunks.get(digest)
                contents[digest] = (
                    chunks(data.decode("utf-8", errors="replace")) if known is None else known
                )
            files.append((path, digest))
        passages = [(path, chunk) for path, digest in sorted(files) for chunk in contents[digest]]
        self._embed(chunk.text for _, chunk in passages)
        self._chunks, self._passages = contents, passages

    def _embed(self, texts: Iterable[str]) -> None:
        """Add the vectors of the texts that have none, in one call."""
        new = list(dict.fromkeys(text for text in texts if text not in self._rows))
        if not new:
            return
        added = _unit(self._embedder.documents(new))
        known = self._vectors
        self._vectors = added if known is None else np.concatenate([known, added])
        self._rows.update({text: row for row, text in enumerate(new, start=len(self._rows))})

    def search(self, root: Path, query: str, k: int = 8) -> str:
        """Return the ``k`` passages below ``root`` that are closest to ``query``."""
        if not query.strip():
            raise ToolError("query must not be empty")
        if not 1 <= k <= MAX_K:
            raise ToolError(f"k must be between 1 and {MAX_K}")
        try:
            query.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ToolError("query is not valid Unicode text") from error
        self.refresh(root)
        if self._vectors is None or not self._passages:
            return "(no text to search)"
        similarities = self._vectors @ _unit(self._embedder.query(query))
        rows = [self._rows[chunk.text] for _, chunk in self._passages]
        # Rounded, so that rounding errors do not decide a tie; the stable sort keeps its order.
        scores = np.round(similarities, 12)[rows]
        best = np.argsort(-scores, kind="stable")[:k]
        return "\n--\n".join(_format(self._passages[i], float(scores[i])) for i in best)


def _format(passage: tuple[str, Chunk], score: float) -> str:
    """A passage as the agent sees it, without blank lines at its end."""
    path, chunk = passage
    text = re.sub(r"\n\s*\Z", "", chunk.text)
    # `z` turns -0.00 into 0.00.
    return f"{path}:{chunk.start_line}-{chunk.end_line} (score {score:z.2f})\n{text}"
