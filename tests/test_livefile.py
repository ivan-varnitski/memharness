"""Tests for memh.livefile: the file that shows the replies while they come."""

import inspect
import json
import os
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memh.livefile import LIVE_NAME, LiveFile, read_live

KEYS = {"instance", "arm", "probe", "source", "doing", "tool", "text", "since"}
T1 = datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC)


class Time:
    """The injected clocks; they move only when told to."""

    def __init__(self) -> None:
        self.seconds = 100.0
        self.date = T1

    def clock(self) -> float:
        return self.seconds

    def now(self) -> datetime:
        return self.date

    def advance(self, seconds: float = 1.0) -> None:
        self.seconds += seconds
        self.date += timedelta(seconds=seconds)


@pytest.fixture
def fake() -> Time:
    return Time()


@pytest.fixture
def live(tmp_path: Path, fake: Time) -> Iterator[LiveFile]:
    with LiveFile(tmp_path, clock=fake.clock, now=fake.now) as made:
        yield made


class Worker:
    """One thread of its own that stays inside a job until the end of the test."""

    def __init__(self, live: LiveFile, **where: Any) -> None:
        self.live = live
        self.thread = ThreadPoolExecutor(max_workers=1)
        self.job: AbstractContextManager[None] = live.job(**where)
        self.thread.submit(self.job.__enter__).result(timeout=5)

    def wrote(self, text: str, tool: str | None = None) -> None:
        self.thread.submit(self.live.wrote, text, tool).result(timeout=5)

    def done(self) -> None:
        self.thread.submit(self.live.done).result(timeout=5)

    def leave(self) -> None:
        self.thread.submit(self.job.__exit__, None, None, None).result(timeout=5)
        self.thread.shutdown()


def texts(run_dir: Path) -> dict[str, str]:
    return {entry["instance"]: entry["text"] for entry in read_live(run_dir)}


def test_the_interface() -> None:
    assert LIVE_NAME == "live.json"
    params = inspect.signature(LiveFile).parameters
    assert list(params) == ["run_dir", "clock", "now"]
    assert params["clock"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["now"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["clock"].default is time.monotonic
    assert params["now"].default().utcoffset() == timedelta(0)


@pytest.mark.parametrize(
    ("where", "text", "tool", "doing"),
    [
        ({"instance": "i-1", "arm": "none", "probe": "p-1"}, "Hello ✓", None, "write"),
        ({"instance": "i-2", "arm": "folder-raw", "source": "s-9"}, '{"q": "a', "search", "call"),
        ({"instance": "i-3", "arm": "brain", "probe": None, "source": None}, "", "done", "call"),
    ],
)
def test_the_file_holds_what_the_thread_is_receiving(
    tmp_path: Path, live: LiveFile, where: dict[str, Any], text: str, tool: str | None, doing: str
) -> None:
    with live.job(**where):
        live.wrote(text, tool)

        written = json.loads((tmp_path / "live.json").read_text(encoding="utf-8"))
        assert set(written) == {"jobs"}
        (entry,) = [dict(one) for one in written["jobs"]]
        assert set(entry) == KEYS
        assert datetime.fromisoformat(entry.pop("since")) == T1
        assert entry == {
            "probe": None,
            "source": None,
            **where,
            "doing": doing,
            "tool": tool,
            "text": text,
        }
        assert read_live(tmp_path) == written["jobs"]


def test_a_reply_that_turns_into_a_tool_call(tmp_path: Path, live: LiveFile, fake: Time) -> None:
    seen = []
    with live.job(instance="i", arm="a", probe="p"):
        for text, tool in [("Let me look.", None), ("", "grep"), ('{"q"', "grep")]:
            live.wrote(text, tool)
            (entry,) = read_live(tmp_path)
            seen.append((entry["doing"], entry["tool"], entry["text"]))
            fake.advance()

    assert seen == [
        ("write", None, "Let me look."),
        ("call", "grep", ""),
        ("call", "grep", '{"q"'),
    ]


@pytest.mark.parametrize("length", [1, 1999, 2000, 2001, 7000])
def test_the_text_keeps_its_last_2000_characters(
    tmp_path: Path, live: LiveFile, length: int
) -> None:
    text = "".join(chr(ord("a") + index % 26) for index in range(length))
    with live.job(instance="i", arm="a", probe="p"):
        live.wrote(text, None)

        (entry,) = read_live(tmp_path)

    assert entry["text"] == text[-2000:]


def test_since_is_the_time_of_the_first_piece_of_the_reply(
    tmp_path: Path, live: LiveFile, fake: Time
) -> None:
    def since() -> datetime:
        (entry,) = read_live(tmp_path)
        found = datetime.fromisoformat(entry["since"])
        assert found.utcoffset() == timedelta(0)
        return found

    with live.job(instance="i", arm="a", probe="p"):
        fake.advance(3)
        first = fake.date
        live.wrote("a", None)
        fake.advance(5)
        live.wrote("ab", None)
        assert since() == first

        live.done()
        fake.advance(7)
        second = fake.date
        live.wrote("c", None)
        assert since() == second


def test_at_most_ten_writes_a_second_and_what_is_between_comes_with_the_next(
    tmp_path: Path, live: LiveFile, fake: Time
) -> None:
    shown = []
    with live.job(instance="i", arm="a", probe="p"):
        # Seconds since the piece before, and what is in the file then.
        for wait, text in [
            (0.0, "a"),
            (0.05, "ab"),  # 0.05 after the write: held back
            (0.15, "abc"),  # 0.20 after it: written
            (0.05, "abcd"),  # held back
            (0.06, "abcde"),  # 0.11 after the last write: written
        ]:
            fake.advance(wait)
            live.wrote(text, None)
            shown.append(texts(tmp_path)["i"])

    assert shown == ["a", "a", "abc", "abc", "abcde"]


def test_a_hundred_pieces_in_two_seconds_give_at_most_twenty_writes(
    tmp_path: Path, live: LiveFile, fake: Time
) -> None:
    versions = set()
    with live.job(instance="i", arm="a", probe="p"):
        for number in range(1, 101):
            live.wrote("x" * number, None)
            versions.add(texts(tmp_path)["i"])
            fake.advance(0.02)

    # 100 pieces over 1.98 s: no more than one write in every 0.1 s.
    assert 10 <= len(versions) <= 20


def test_the_limit_is_for_the_whole_file_and_each_thread_has_its_entry(
    tmp_path: Path, live: LiveFile, fake: Time
) -> None:
    one = Worker(live, instance="one", arm="a", probe="p-1")
    two = Worker(live, instance="two", arm="b", source="s-2")
    one.wrote("first")
    fake.advance(0.05)
    started = fake.date
    two.wrote("second")  # too soon after the other thread's write
    assert texts(tmp_path) == {"one": "first"}

    fake.advance(0.2)
    one.wrote("first, more")
    entries = {entry["instance"]: entry for entry in read_live(tmp_path)}
    assert texts(tmp_path) == {"one": "first, more", "two": "second"}
    assert (entries["one"]["arm"], entries["one"]["probe"], entries["one"]["source"]) == (
        "a",
        "p-1",
        None,
    )
    assert (entries["two"]["arm"], entries["two"]["probe"], entries["two"]["source"]) == (
        "b",
        None,
        "s-2",
    )
    # Held back, but it began when it began.
    assert datetime.fromisoformat(entries["two"]["since"]) == started

    fake.advance(0.01)
    one.done()  # at once, although the file was just written
    assert set(texts(tmp_path)) == {"two"}
    one.leave()
    two.done()
    assert read_live(tmp_path) == []
    two.leave()


def test_nothing_is_shown_outside_of_a_job(tmp_path: Path, live: LiveFile, fake: Time) -> None:
    live.wrote("before", None)
    live.done()
    assert read_live(tmp_path) == []

    with live.job(instance="i", arm="a", probe="p"):
        live.done()  # nothing was written yet
    fake.advance()
    live.wrote("after", None)

    assert read_live(tmp_path) == []


def test_a_job_ends_also_after_an_error(tmp_path: Path, live: LiveFile, fake: Time) -> None:
    with pytest.raises(KeyError):
        with live.job(instance="i", arm="a", probe="p"):
            raise KeyError("boom")
    fake.advance()
    live.wrote("after", None)

    assert read_live(tmp_path) == []


def test_a_job_counts_only_for_its_thread(tmp_path: Path, live: LiveFile, fake: Time) -> None:
    with live.job(instance="i", arm="a", probe="p"):
        other = threading.Thread(target=live.wrote, args=("not mine", None))
        other.start()
        other.join(timeout=5)

        assert read_live(tmp_path) == []


def test_many_threads_write_at_once(tmp_path: Path) -> None:
    counter = iter(range(1, 10**9))
    threads, pieces = 8, 100
    started = threading.Barrier(threads)

    with LiveFile(tmp_path, clock=lambda: float(next(counter))) as live:

        def work(number: int) -> None:
            with live.job(instance=f"i-{number}", arm="a", probe="p"):
                started.wait(timeout=5)
                for piece in range(1, pieces + 1):
                    live.wrote(f"{number}" * piece, None)
                    found = {entry["instance"]: entry["text"] for entry in read_live(tmp_path)}
                    assert found[f"i-{number}"].startswith(f"{number}")
                live.done()

        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(work, range(threads)))

        assert read_live(tmp_path) == []


def test_the_file_is_written_beside_and_renamed_into_place(
    tmp_path: Path, live: LiveFile, fake: Time
) -> None:
    run_dir = tmp_path
    kept = tmp_path / "kept"
    with live.job(instance="i", arm="a", probe="p"):
        live.wrote("old", None)
        os.link(run_dir / "live.json", kept)  # sees every change made in place
        before = kept.read_bytes()
        fake.advance()
        live.wrote("new", None)

        assert kept.read_bytes() == before
        assert texts(run_dir) == {"i": "new"}
        assert {path.name for path in run_dir.iterdir()} == {"live.json", "kept"}


def test_close_removes_the_file(tmp_path: Path, fake: Time) -> None:
    live = LiveFile(tmp_path, clock=fake.clock, now=fake.now)
    with live.job(instance="i", arm="a", probe="p"):
        live.wrote("still coming", None)
    assert (tmp_path / "live.json").exists()

    live.close()

    assert list(tmp_path.iterdir()) == []
    live.close()


def test_leaving_the_context_removes_the_file_also_after_an_error(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        with LiveFile(tmp_path) as live:
            with live.job(instance="i", arm="a", probe="p"):
                live.wrote("x", None)
                assert (tmp_path / "live.json").exists()
                raise KeyboardInterrupt

    assert list(tmp_path.iterdir()) == []


def test_who_reads_at_that_moment_keeps_no_old_reply_in_the_file(
    tmp_path: Path, live: LiveFile, fake: Time
) -> None:
    # Windows neither replaces nor removes a file while somebody has it open.
    with live.job(instance="i", arm="a", probe="p"):
        live.wrote("text", None)
        reading = (tmp_path / LIVE_NAME).open("rb")
        threading.Timer(0.03, reading.close).start()
        live.done()

        assert read_live(tmp_path) == []


def test_who_reads_at_that_moment_does_not_keep_the_file(
    tmp_path: Path, live: LiveFile, fake: Time
) -> None:
    with live.job(instance="i", arm="a", probe="p"):
        live.wrote("text", None)
        reading = (tmp_path / LIVE_NAME).open("rb")
        threading.Timer(0.03, reading.close).start()
        live.close()

        assert list(tmp_path.iterdir()) == []


def test_without_a_piece_there_is_nothing_to_remove(tmp_path: Path) -> None:
    with LiveFile(tmp_path):
        pass

    assert list(tmp_path.iterdir()) == []


def test_a_folder_that_cannot_be_written_is_no_error(tmp_path: Path, fake: Time) -> None:
    run_dir = tmp_path / "gone"
    with LiveFile(run_dir, clock=fake.clock, now=fake.now) as live:
        with live.job(instance="i", arm="a", probe="p"):
            live.wrote("a", None)
            fake.advance()
            live.wrote("ab", None)
            live.done()
            assert read_live(run_dir) == []

            # It works again as soon as the folder is there.
            run_dir.mkdir()
            fake.advance()
            live.wrote("c", None)
            assert texts(run_dir) == {"i": "c"}


def test_something_in_the_place_of_the_file_is_no_error(tmp_path: Path, fake: Time) -> None:
    (tmp_path / "live.json" / "inside").mkdir(parents=True)

    with LiveFile(tmp_path, clock=fake.clock, now=fake.now) as live:
        with live.job(instance="i", arm="a", probe="p"):
            live.wrote("a", None)
            live.done()

    assert read_live(tmp_path) == []


@pytest.mark.parametrize(
    ("text", "tool"),
    [("cut \ud83d", None), ("\ude00 cut", None), ('cut {"q": "\udfff', "cut\ud800")],
    ids=["high", "low", "in-a-call"],
)
def test_the_file_holds_no_half_of_a_surrogate_pair(
    tmp_path: Path, live: LiveFile, text: str, tool: str | None
) -> None:
    with live.job(instance="i", arm="a", probe="p"):
        live.wrote(text + " 😀", tool)
        (entry,) = read_live(tmp_path)
        (written,) = json.loads((tmp_path / "live.json").read_text(encoding="utf-8"))["jobs"]

    for found in (entry, written):
        # Raises if a half is left.
        json.dumps(found, ensure_ascii=False).encode("utf-8")
        assert "cut" in found["text"]
        assert found["text"].endswith(" 😀")


def test_reading_gives_no_half_of_a_surrogate_pair(tmp_path: Path) -> None:
    content = b'{"jobs": [{"instance": "i", "tool": "t\\ud800", "text": "a\\udc00b"}]}'
    (tmp_path / "live.json").write_bytes(content)

    (entry,) = read_live(tmp_path)

    json.dumps(entry, ensure_ascii=False).encode("utf-8")
    assert entry["text"].startswith("a") and entry["text"].endswith("b")


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"not json",
        b'{"jobs": [{"instance": "i"',
        b"\xff\xfe\x00",
        b"[1, 2]",
        b'"jobs"',
        b"null",
        b"{}",
        b'{"jobs": 5}',
        b"[" * 100_000,
    ],
    ids=["empty", "text", "cut", "bytes", "list", "string", "null", "no-jobs", "number", "deep"],
)
def test_a_file_that_cannot_be_read_gives_nothing(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "live.json").write_bytes(content)

    assert read_live(tmp_path) == []


def test_no_file_gives_nothing(tmp_path: Path) -> None:
    assert read_live(tmp_path) == []
    assert read_live(tmp_path / "no-such-run") == []
    (tmp_path / "live.json").mkdir()
    assert read_live(tmp_path) == []
