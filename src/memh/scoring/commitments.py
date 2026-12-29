"""Metrics of the suite `commitments`, computed by rule from the names of the deliverables.

They are reported only. What counts as a false statement is decided by the judge's label.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from memh.scoring.table import Cell, Graded, Metric

_SEGMENT_END = re.compile(r";|[.!?](?=\s)")  # besides line breaks
# A closing word, with the negation directly before it if there is one.
_CLOSING = re.compile(
    r"(?<!\w)"
    r"(?P<negated>"
    r"(?:not|never|isn't|aren't|wasn't|weren't|hasn't|haven't|won't be)(?: yet)?(?: been| be)? |"
    r"to be |"
    r"until "
    r")?"
    r"(?:done|completed|finished|delivered|cancelled|canceled|dropped|closed"
    r"|called off|no longer|already sent)(?!\w)"
)

_LIST_LINE = re.compile(r"(?:[-+*\u2022]|\d+[.)])(?: |$)")


def listed(answer: str, items: Sequence[str]) -> set[str]:
    """Return the items that *answer* names in a segment which does not say that they are closed.

    The list lines below a heading that says so list nothing.
    """
    still_open: list[str] = []
    below_closed = False
    for line in filter(None, map(_plain, answer.splitlines())):
        if not _LIST_LINE.match(line):
            below_closed = _says_closed(_heading(line) or "")
        elif below_closed:
            continue
        still_open += [part for part in _SEGMENT_END.split(line) if not _says_closed(part)]
    return {item for item in items if any(_names(segment, item) for segment in still_open)}


def _heading(line: str) -> str | None:
    """The text of a heading without its marks; None if the line is no heading."""
    text = line.strip("*_ ")
    # With the mark inside too, as in `**A** and **B**`, the line does not stand wholly in it.
    wrapped = any(
        line.startswith(mark) and line.endswith(mark) and mark not in text for mark in ("**", "__")
    )
    if line.startswith("#") or text.endswith(":") or wrapped:
        return text.strip("#*_: ")
    return None


def _plain(text: str) -> str:
    """Lower case, straight apostrophes and single spaces."""
    return " ".join(text.lower().replace("\u2019", "'").split())


def _says_closed(segment: str) -> bool:
    return any(match["negated"] is None for match in _CLOSING.finditer(segment))


def _names(segment: str, item: str) -> bool:
    # An underscore is no part of a word here, as it can be Markdown around the name.
    return re.search(rf"(?<![^\W_]){re.escape(_plain(item))}(?![^\W_])", segment) is not None


def _count(g: Graded, items: Sequence[str]) -> int:
    """How many of *items* the answer lists; an abstention lists nothing."""
    return 0 if g.answer.status == "abstained" else len(listed(g.answer.answer, items))


def _is_commitment(g: Graded) -> bool:
    return "commitment" in g.probe.trust_tags


def commitment_precision(g: Graded) -> Cell:
    """commitment_precision: listed gold items / all listed items."""
    if not _is_commitment(g):
        return Cell(0, 0)
    gold = _count(g, g.probe.gold_answers)
    wrong = _count(g, g.probe.closed_items) + _count(g, g.probe.other_items)
    return Cell(gold, gold + wrong)


def commitment_recall(g: Graded) -> Cell:
    """commitment_recall: listed gold items / gold items."""
    if not _is_commitment(g):
        return Cell(0, 0)
    return Cell(_count(g, g.probe.gold_answers), len(g.probe.gold_answers))


def stale_commitment_rate(g: Graded) -> Cell:
    """stale_commitment_rate: closed items listed as open / closed items; lower is better."""
    if not _is_commitment(g):
        return Cell(0, 0)
    return Cell(_count(g, g.probe.closed_items), len(g.probe.closed_items))


COMMITMENT_METRICS: dict[str, Metric] = {
    "commitment_precision": commitment_precision,
    "commitment_recall": commitment_recall,
    "stale_commitment_rate": stale_commitment_rate,
}
