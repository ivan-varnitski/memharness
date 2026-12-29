"""What one stub session remembers, and how that is saved to disk."""

import json
import re
import shutil
from pathlib import Path

from pydantic import BaseModel

from memh.schema import UsageRecord, estimate_tokens

_STATE_FILE = "state.json"


class Item(BaseModel):
    """A text waiting to be processed."""

    text: str
    source_ids: list[str]


class Entry(Item):
    """A processed, searchable text."""

    recalls: int = 0
    wall_s: float

    def line(self) -> str:
        """The text on one line."""
        return " ".join(self.text.splitlines())


def _words(text: str) -> set[str]:
    return {word.casefold() for word in re.findall(r"\w+", text)}


class State(BaseModel):
    """Everything a snapshot holds; both lists are ordered oldest first."""

    entries: list[Entry] = []
    queue: list[Item] = []

    def process_next(self, wall_s: float) -> None:
        """Make the oldest queued text searchable."""
        item = self.queue.pop(0)
        self.entries.append(Entry(text=item.text, source_ids=item.source_ids, wall_s=wall_s))

    def recall(self, query: str, limit: int) -> list[Entry]:
        """The best matches for ``query``, each counted as recalled once more."""
        wanted = _words(query)
        matches = [(len(wanted & _words(entry.text)), entry) for entry in self.entries]
        # The sort is stable, so among equals the older entry stays first.
        matches.sort(key=lambda match: (-match[0], -match[1].recalls))
        best = [entry for shared, entry in matches if shared][:limit]
        for entry in best:
            entry.recalls += 1
        return best

    def usage(self) -> list[UsageRecord]:
        """What the two pretend models used: one call each per processed text."""
        calls = len(self.entries)
        if not calls:
            return []
        tokens_in = sum(estimate_tokens(entry.text) for entry in self.entries)
        wall_s = sum(entry.wall_s for entry in self.entries)
        return [
            UsageRecord(
                model=model, tokens_in=tokens_in, tokens_out=tokens_out, calls=calls, wall_s=wall_s
            )
            for model, tokens_out in (("stub-embedder", 0), ("stub-summarizer", calls))
        ]

    def to_json(self) -> str:
        """The state as text, for ``write_snapshot``."""
        return json.dumps(self.model_dump())


def write_snapshot(state_json: str, path: Path) -> None:
    """Create the snapshot directory ``path``; it is complete or not there at all."""
    path.mkdir(parents=True)  # FileExistsError if anything is there
    try:
        partial = path / f"{_STATE_FILE}.partial"
        partial.write_text(state_json, encoding="utf-8")
        partial.rename(path / _STATE_FILE)
    except BaseException:
        shutil.rmtree(path)
        raise


def read_snapshot(path: Path) -> State:
    """The state saved in ``path``; ``FileNotFoundError`` if it is no snapshot."""
    file = path / _STATE_FILE
    if not file.is_file():
        raise FileNotFoundError(f"not a snapshot directory: {path}")
    return State.model_validate(json.loads(file.read_text(encoding="utf-8")))
