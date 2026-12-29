"""The tables and the failure list of a report as CSV files for a spreadsheet."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from html.parser import HTMLParser
from pathlib import Path

from memh.judge.audit import guard_formula
from memh.report.failures import Failure

_CAPTION_LIMIT = 60

_FAILURE_COLUMNS = (
    "benchmark",
    "probe_id",
    "category",
    "trust_tags",
    "question",
    "gold_answers",
    "arm",
    "right",
    "repeats",
    "repeat",
    "label",
    "status",
    "answer",
    "citations",
    "rationale",
)


class PageTable:
    """A table of the page: where it stands, and its texts."""

    def __init__(self, section: str, number: int) -> None:
        self.section = section  # its ID
        self.number = number  # in its section, from 1
        self.caption = ""
        self.rows: list[list[str]] = []

    @property
    def file_name(self) -> str:
        """The name of its CSV file."""
        caption = re.sub(r"[^a-z0-9-]+", "-", self.caption.lower()).strip("-")[:_CAPTION_LIMIT]
        return f"{self.section}-{self.number:02}-{caption}.csv"


class _TableParser(HTMLParser):
    """Collects the tables of a page. The text of a script is no markup to the base class."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[PageTable] = []
        self._section = ""
        self._counts: Counter[str] = Counter()
        self._text: list[str] | None = None  # of the caption or cell that is open

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "section":
            self._section = dict(attrs).get("id") or ""
        elif tag == "table":
            self._counts[self._section] += 1
            self.tables.append(PageTable(self._section, self._counts[self._section]))
        elif tag == "tr":
            self.tables[-1].rows.append([])
        elif tag in ("caption", "th", "td"):
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._text is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag not in ("caption", "th", "td") or self._text is None:
            return
        text = "".join(self._text).strip()
        self._text = None
        if tag == "caption":
            self.tables[-1].caption = text
        else:
            self.tables[-1].rows[-1].append(text)


def page_tables(page: str) -> list[PageTable]:
    """Return the tables of a page of the report, in page order."""
    parser = _TableParser()
    parser.feed(page)
    parser.close()
    return parser.tables


def export_tables(page: str, out_dir: Path) -> list[Path]:
    """Write each table of the page to a CSV file in `out_dir`; return the paths in page order."""
    return [_write(out_dir / table.file_name, table.rows) for table in page_tables(page)]


def export_failures(found: Sequence[Failure], out_dir: Path) -> Path | None:
    """Write `failures.csv` with a row for each arm of each entry, or nothing without an entry."""
    if not found:
        return None
    rows = [
        [
            failure.benchmark,
            failure.probe_id,
            failure.category,
            " | ".join(failure.trust_tags),
            failure.question,
            " | ".join(failure.gold_answers),
            answer.arm,
            str(answer.right),
            str(answer.repeats),
            str(answer.repeat),
            answer.label,
            answer.status,
            answer.answer,
            " | ".join(answer.citations),
            answer.rationale,
        ]
        for failure in found
        for answer in failure.answers
    ]
    return _write(out_dir / "failures.csv", [_FAILURE_COLUMNS, *rows])


def _write(path: Path, rows: Iterable[Sequence[str]]) -> Path:
    text = io.StringIO()
    csv.writer(text).writerows([guard_formula(cell) for cell in row] for row in rows)
    # A lone surrogate, which UTF-8 cannot encode, becomes "?", as in the page.
    path.write_bytes(text.getvalue().encode("utf-8-sig", errors="replace"))
    return path
