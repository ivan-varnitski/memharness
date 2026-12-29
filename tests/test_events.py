"""Tests for memh.events: the event file of a run, its writer and its reader."""

import json
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import memh.events
from memh.events import EVENTS_NAME, EventError, EventLog, EventReader, NoEvents

MOMENT = datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC)


def lines_of(run_dir: Path) -> list[bytes]:
    data = (run_dir / "events.jsonl").read_bytes()
    assert data.endswith(b"\n")
    return data[:-1].split(b"\n")


def events_of(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(line.decode("utf-8")) for line in lines_of(run_dir)]


def test_the_name_of_the_file() -> None:
    assert EVENTS_NAME == "events.jsonl"


def test_one_json_line_per_event_with_the_keys_in_order(tmp_path: Path) -> None:
    with EventLog(tmp_path, now=lambda: MOMENT) as log:
        log.write("job_started", benchmark="bench", instance="ünï-1", arm="folder-raw")
        log.write("dropped", zeta=1, alpha=[["p", "c"]], middle=None, flag=True)
        log.write("run_finished")

    first, second, third = events_of(tmp_path)

    assert list(first) == ["n", "at", "kind", "benchmark", "instance", "arm"]
    assert (first["n"], first["kind"], first["instance"]) == (1, "job_started", "ünï-1")
    assert list(second) == ["n", "at", "kind", "zeta", "alpha", "middle", "flag"]
    assert (second["n"], second["alpha"], second["middle"]) == (2, [["p", "c"]], None)
    assert second["flag"] is True
    assert list(third) == ["n", "at", "kind"]
    assert third["n"] == 3
    assert b"\r" not in (tmp_path / "events.jsonl").read_bytes()


@pytest.mark.parametrize("hours", [0, 2, -5])
def test_the_time_is_iso_in_utc_with_its_offset(tmp_path: Path, hours: int) -> None:
    local = MOMENT.astimezone(timezone(timedelta(hours=hours)))

    with EventLog(tmp_path, now=lambda: local) as log:
        log.write("phase", name="answer")

    (event,) = events_of(tmp_path)
    at = datetime.fromisoformat(event["at"])
    assert at == MOMENT
    assert at.utcoffset() == timedelta(0)


def test_the_default_clock_gives_a_time_with_the_utc_offset(tmp_path: Path) -> None:
    with EventLog(tmp_path) as log:
        log.write("phase", name="answer")

    (event,) = events_of(tmp_path)
    assert datetime.fromisoformat(event["at"]).utcoffset() == timedelta(0)


def test_each_event_is_on_disk_at_once(tmp_path: Path) -> None:
    log = EventLog(tmp_path)

    for number in range(1, 4):
        log.write("reading", position=number)
        assert [event["position"] for event in events_of(tmp_path)] == list(range(1, number + 1))

    log.close()


@pytest.mark.parametrize("before", [1, 4])
def test_the_numbers_go_on_where_the_file_ended(tmp_path: Path, before: int) -> None:
    with EventLog(tmp_path) as log:
        for _ in range(before):
            log.write("old")

    with EventLog(tmp_path) as log:
        log.write("new")
        log.write("newer")

    found = events_of(tmp_path)
    assert [event["n"] for event in found] == list(range(1, before + 3))
    assert [event["kind"] for event in found][before:] == ["new", "newer"]


@pytest.mark.parametrize(
    "cut",
    [b'{"n": 3, "at": "2026-03', b"{", b'{"n": 3, "instance": "\xc3'],
    ids=["half", "brace", "half a character"],
)
def test_a_cut_off_line_is_ended_and_the_numbers_go_on(tmp_path: Path, cut: bytes) -> None:
    with EventLog(tmp_path) as log:
        log.write("one")
        log.write("two")
    path = tmp_path / "events.jsonl"
    complete = path.read_bytes()
    path.write_bytes(complete + cut)

    with EventLog(tmp_path) as log:
        log.write("three")

    data = path.read_bytes()
    assert data.startswith(complete + cut + b"\n")
    assert data.endswith(b"\n")
    last = json.loads(data[len(complete + cut) + 1 :])
    assert (last["n"], last["kind"]) == (3, "three")
    read = EventReader(tmp_path).read()
    assert [(event["n"], event["kind"]) for event in read] == [(1, "one"), (2, "two"), (3, "three")]


@pytest.mark.parametrize("content", [b"", b'{"n": 1, "kind'], ids=["empty", "only a cut line"])
def test_a_file_without_a_valid_line_starts_at_one(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "events.jsonl").write_bytes(content)

    with EventLog(tmp_path) as log:
        log.write("first")

    (event,) = EventReader(tmp_path).read()
    assert (event["n"], event["kind"]) == (1, "first")


def test_threads_write_whole_lines_and_the_numbers_always_rise(tmp_path: Path) -> None:
    threads, each = 8, 60
    ready = threading.Barrier(threads)

    with EventLog(tmp_path) as log:

        def work(worker: int) -> None:
            ready.wait()
            for number in range(each):
                log.write("answered", worker=worker, number=number, filler="x" * (worker * 700))

        running = [threading.Thread(target=work, args=(worker,)) for worker in range(threads)]
        for thread in running:
            thread.start()
        for thread in running:
            thread.join()

    found = events_of(tmp_path)
    assert [event["n"] for event in found] == list(range(1, threads * each + 1))
    assert sorted((event["worker"], event["number"]) for event in found) == [
        (worker, number) for worker in range(threads) for number in range(each)
    ]
    assert all(event["filler"] == "x" * (event["worker"] * 700) for event in found)


def test_no_events_drops_everything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    sink = NoEvents()

    sink.write("run_started", run_id="r", jobs=[[0, "a", True]])
    sink.write("run_finished")

    assert list(tmp_path.iterdir()) == []


# Errors


def test_a_file_that_cannot_be_opened_is_an_event_error(tmp_path: Path) -> None:
    (tmp_path / "events.jsonl").mkdir()

    with pytest.raises(EventError) as raised:
        EventLog(tmp_path).write("phase", name="answer")

    message = str(raised.value)
    assert message.startswith("cannot write events.jsonl: ")
    assert len(message) > len("cannot write events.jsonl: ")
    assert "\n" not in message


@pytest.mark.skipif(sys.platform == "win32", reason="needs a limit on the size of files")
def test_a_write_that_fails_is_an_event_error(tmp_path: Path) -> None:
    script = """
import os, resource, signal, sys
from pathlib import Path
from memh.events import EventError, EventLog
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
log = EventLog(Path(sys.argv[1]))
log.write("first")
size = (Path(sys.argv[1]) / "events.jsonl").stat().st_size
resource.setrlimit(resource.RLIMIT_FSIZE, (size, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
try:
    log.write("second", filler="x" * 100)
except EventError as error:
    print(error, flush=True)
    os._exit(0)
os._exit(3)
"""
    environment = os.environ | {"PYTHONPATH": str(Path(memh.events.__file__).resolve().parents[1])}

    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("cannot write events.jsonl: ")
    assert len(done.stdout.splitlines()) == 1


# The reader


def test_without_a_file_there_is_nothing_to_read(tmp_path: Path) -> None:
    reader = EventReader(tmp_path)

    assert reader.read() == []
    assert not (tmp_path / "events.jsonl").exists()
    with EventLog(tmp_path) as log:
        log.write("late")
    assert [event["kind"] for event in reader.read()] == ["late"]


def test_each_line_is_returned_once(tmp_path: Path) -> None:
    reader = EventReader(tmp_path)

    with EventLog(tmp_path, now=lambda: MOMENT) as log:
        log.write("a", value=1)
        log.write("b", value=2)
        assert reader.read() == events_of(tmp_path)
        assert reader.read() == []
        log.write("c", value=3)
        assert [(event["n"], event["value"]) for event in reader.read()] == [(3, 3)]
        assert reader.read() == []


def test_a_line_is_returned_when_its_newline_is_there(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    line = '{"n": 2, "kind": "b", "arm": "é"}'.encode()
    split = line.index("é".encode()) + 1  # inside the two bytes of the character
    path.write_bytes(b'{"n": 1, "kind": "a"}\n' + line[:split])
    reader = EventReader(tmp_path)

    assert reader.read() == [{"n": 1, "kind": "a"}]
    assert reader.read() == []
    with path.open("ab") as file:
        file.write(line[split:])
    assert reader.read() == []  # still without a newline
    with path.open("ab") as file:
        file.write(b"\n")
    assert reader.read() == [{"n": 2, "kind": "b", "arm": "é"}]


def test_lines_that_are_no_objects_are_skipped_and_the_file_is_not_changed(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    content = (
        b'{"n": 1}\n[1, 2]\n"text"\n7\nnull\n\nnot json\n{"n": 3, \xc3\n{"n": 2}\n{"n": 9, "cu'
    )
    path.write_bytes(content)

    found = EventReader(tmp_path).read()

    assert found == [{"n": 1}, {"n": 2}]
    assert path.read_bytes() == content


def test_the_old_part_is_not_read_again(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    old = b'{"n": 1}\n{"n": 2}\n{"n": 3}\n'
    path.write_bytes(old)
    reader = EventReader(tmp_path)
    assert len(reader.read()) == 3

    # Only a reader that starts again at the beginning would see that the old part changed.
    path.write_bytes(b"x" * (len(old) - 1) + b"\n" + b'{"n": 4}\n')

    assert reader.read() == [{"n": 4}]
