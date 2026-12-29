"""Tests for memh.runlock: one process at a time works on a run, and it can be asked to stop."""

import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import memh.runlock
from memh.runlock import (
    RunBusyError,
    RunLock,
    RunStopped,
    ask_to_stop,
    is_running,
    stop_point,
    stop_requested,
)

# On Windows the Python of a virtual environment only starts the real one, which ends a moment after
# it when it is killed. Waiting must be for the one that holds the lock.
PYTHON = getattr(sys, "_base_executable", sys.executable) if os.name == "nt" else sys.executable

HOLDER = """
import sys
from pathlib import Path
from memh.runlock import RunLock
with RunLock(Path(sys.argv[1])):
    print("locked", flush=True)
    sys.stdin.read()
"""


LOOKER = """
import fcntl, os, sys
fd = os.open(os.path.join(sys.argv[1], "run.lock"), os.O_RDWR)
fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
print("locked", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    made = tmp_path / "nightly-20260301T120005"
    made.mkdir()
    return made


@contextmanager
def another_process(run_dir: Path) -> Iterator[subprocess.Popen[str]]:
    """A process that holds the lock of the run until it is killed."""
    environment = os.environ | {"PYTHONPATH": str(Path(memh.runlock.__file__).resolve().parents[1])}
    process = subprocess.Popen(
        [PYTHON, "-c", HOLDER, str(run_dir)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None and process.stderr is not None
        line = process.stdout.readline()
        assert line == "locked\n", process.stderr.read()
        yield process
    finally:
        process.kill()
        process.communicate(timeout=60)


def test_a_second_holder_in_the_same_process_is_refused(run_dir: Path) -> None:
    with RunLock(run_dir):
        with pytest.raises(RunBusyError) as raised, RunLock(run_dir):
            pytest.fail("two holders at once")
        assert str(raised.value) == "another process is working on run nightly-20260301T120005"
        # The refusal did not take the lock away from its holder.
        assert is_running(run_dir) is True
    with RunLock(run_dir):
        assert is_running(run_dir) is True
    assert is_running(run_dir) is False


def test_two_runs_have_their_own_locks(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()

    with RunLock(first):
        assert (is_running(first), is_running(second)) == (True, False)
        with RunLock(second):
            assert is_running(second) is True
        assert (is_running(first), is_running(second)) == (True, False)


def test_entering_waits_a_moment_for_a_lock_that_is_about_to_be_free(run_dir: Path) -> None:
    first = RunLock(run_dir)
    first.__enter__()
    release = threading.Timer(0.2, first.__exit__, (None, None, None))
    release.start()
    try:
        with RunLock(run_dir):
            assert is_running(run_dir) is True
    finally:
        release.join()


def test_the_lock_is_released_after_an_exception(run_dir: Path) -> None:
    with pytest.raises(KeyError), RunLock(run_dir):
        raise KeyError("boom")

    assert is_running(run_dir) is False


def test_without_a_lock_file_nothing_is_running_and_none_is_made(run_dir: Path) -> None:
    assert is_running(run_dir) is False
    assert list(run_dir.iterdir()) == []


def test_leaving_keeps_the_lock_file(run_dir: Path) -> None:
    with RunLock(run_dir):
        assert (run_dir / "run.lock").is_file()

    assert (run_dir / "run.lock").is_file()
    assert is_running(run_dir) is False


def test_another_process_excludes_and_a_killed_one_leaves_no_lock(run_dir: Path) -> None:
    with another_process(run_dir) as process:
        assert is_running(run_dir) is True
        with pytest.raises(RunBusyError), RunLock(run_dir):
            pytest.fail("two holders at once")
        process.kill()
        process.wait(timeout=60)

        assert is_running(run_dir) is False
        with RunLock(run_dir):
            assert is_running(run_dir) is True


@contextmanager
def another_that_looks(run_dir: Path) -> Iterator[subprocess.Popen[str]]:
    """A process in the middle of looking whether the run goes on: it holds the shared lock."""
    (run_dir / "run.lock").touch()
    process = subprocess.Popen(
        [sys.executable, "-c", LOOKER, str(run_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None and process.stderr is not None
        line = process.stdout.readline()
        assert line == "locked\n", process.stderr.read()
        yield process
    finally:
        process.kill()
        process.communicate(timeout=60)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no shared lock here")
def test_who_looks_is_not_taken_for_a_run(run_dir: Path) -> None:
    with another_that_looks(run_dir) as process:
        assert is_running(run_dir) is False
        assert memh.runlock.working_since(run_dir) is None

        # A run that begins now waits a moment until the other one has looked.
        release = threading.Timer(0.2, process.kill)
        release.start()
        try:
            with RunLock(run_dir):
                assert is_running(run_dir) is True
                # It was taken only once the other one had let go.
                assert process.wait(timeout=60) != 0
        finally:
            release.join()


# Stop requests


def test_a_stop_is_asked_by_a_file_in_the_run(run_dir: Path) -> None:
    assert stop_requested(run_dir) is False

    ask_to_stop(run_dir)
    ask_to_stop(run_dir)  # asking twice is no error

    assert (run_dir / "stop").is_file()
    assert stop_requested(run_dir) is True


def test_the_stop_point_raises_only_after_a_stop_was_asked(run_dir: Path) -> None:
    check = stop_point(run_dir)
    check()
    check()

    ask_to_stop(run_dir)

    for _ in range(2):
        with pytest.raises(RunStopped):
            check()
    with pytest.raises(RunStopped):
        stop_point(run_dir)()


def test_entering_deletes_an_old_stop_file(run_dir: Path) -> None:
    ask_to_stop(run_dir)

    with RunLock(run_dir):
        assert not (run_dir / "stop").exists()
        assert stop_requested(run_dir) is False
        stop_point(run_dir)()
        ask_to_stop(run_dir)
        assert stop_requested(run_dir) is True


def test_a_refused_holder_leaves_the_stop_file(run_dir: Path) -> None:
    with RunLock(run_dir):
        ask_to_stop(run_dir)

        with pytest.raises(RunBusyError), RunLock(run_dir):
            pytest.fail("two holders at once")

        assert stop_requested(run_dir) is True


# Since when the present holder works on the run

LONG_AGO = datetime(2020, 1, 1, 12, 0, 0, tzinfo=UTC)
# The times of files are coarser than the clock.
SLACK = timedelta(milliseconds=100)


def make_old(run_dir: Path) -> None:
    os.utime(run_dir / "run.lock", (LONG_AGO.timestamp(), LONG_AGO.timestamp()))


def assert_taken_between(found: datetime | None, before: datetime, after: datetime) -> None:
    assert found is not None
    assert found.utcoffset() == timedelta(0)
    assert before - SLACK <= found <= after + SLACK


def test_nobody_works_on_a_run_without_a_lock_file(run_dir: Path) -> None:
    assert memh.runlock.working_since(run_dir) is None
    assert list(run_dir.iterdir()) == []


def test_working_since_is_when_the_present_holder_took_the_lock(run_dir: Path) -> None:
    (run_dir / "run.lock").touch()
    for _ in range(2):  # a first holder and a later one; the file is old each time
        make_old(run_dir)
        assert memh.runlock.working_since(run_dir) is None

        before = datetime.now(UTC)
        with RunLock(run_dir):
            after = datetime.now(UTC)
            assert_taken_between(memh.runlock.working_since(run_dir), before, after)

        assert memh.runlock.working_since(run_dir) is None


def test_a_refused_holder_and_who_only_looks_change_no_time(run_dir: Path) -> None:
    with RunLock(run_dir):
        make_old(run_dir)  # as if the lock had been taken then

        with pytest.raises(RunBusyError), RunLock(run_dir):
            pytest.fail("two holders at once")
        assert is_running(run_dir) is True

        assert memh.runlock.working_since(run_dir) == LONG_AGO
        assert memh.runlock.working_since(run_dir) == LONG_AGO

    assert is_running(run_dir) is False
    assert (run_dir / "run.lock").stat().st_mtime == LONG_AGO.timestamp()


def test_working_since_of_another_process_ends_when_it_is_killed(run_dir: Path) -> None:
    before = datetime.now(UTC)
    with another_process(run_dir) as process:
        assert_taken_between(memh.runlock.working_since(run_dir), before, datetime.now(UTC))
        process.kill()
        process.wait(timeout=60)

        assert memh.runlock.working_since(run_dir) is None


def test_a_lock_whose_time_cannot_be_set_is_taken_all_the_same(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (run_dir / "run.lock").touch()
    ask_to_stop(run_dir)

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "utime", refuse)

    with RunLock(run_dir):
        assert is_running(run_dir) is True
        assert not (run_dir / "stop").exists()
        with pytest.raises(RunBusyError), RunLock(run_dir):
            pytest.fail("two holders at once")
        assert is_running(run_dir) is True

    assert is_running(run_dir) is False
