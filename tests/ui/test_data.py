"""Tests for `memh.ui.data.Downloads`: one download after the other, in a thread of their own.

The download itself is a fake that waits until the test lets it end, so that the threads are
synchronised with events. `memh.ui.data` is imported where it is used, so that each test fails by
itself while the module is missing.
"""

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import memh.plan  # noqa: F401  (registers the benchmarks)
from memh.benchmarks.base import get_adapter
from memh.config import RunConfig
from memh.sizes import SIZED
from memh.ui.backend import Refused

WAIT = 5.0  # only reached if something is broken


class Call:
    def __init__(self, adapter: Any, data_root: Path, opts: dict[str, Any]) -> None:
        self.adapter = adapter
        self.data_root = data_root
        self.opts = opts
        self.thread = threading.current_thread()
        self.release = threading.Event()
        self.error: BaseException | None = None

    def end(self, error: BaseException | None = None) -> None:
        self.error = error
        self.release.set()


class FakeFetch:
    """Stands for `memh.benchmarks.fetch.fetch`: every call waits until the test ends it."""

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self._came = threading.Condition()

    def __call__(
        self, adapter: Any, data_root: Path, opts: dict[str, Any], client: Any = None
    ) -> list[Path]:
        call = Call(adapter, data_root, opts)
        with self._came:
            self.calls.append(call)
            self._came.notify_all()
        if not call.release.wait(WAIT):
            raise AssertionError("the test never ended this download")
        if call.error is not None:
            raise call.error
        return []

    def call(self, number: int) -> Call:
        with self._came:
            assert self._came.wait_for(lambda: len(self.calls) > number, WAIT)
            return self.calls[number]

    def count_after(self, seconds: float, number: int) -> int:
        """The number of calls, once there are *number* of them or the time is over."""
        with self._came:
            self._came.wait_for(lambda: len(self.calls) >= number, seconds)
            return len(self.calls)


def make(tmp_path: Path, fake: Callable[..., object], **more: Any) -> Any:
    from memh.ui.data import Downloads

    return Downloads(tmp_path / "data", fetch=fake, **more)


def until(downloads: Any, benchmark: str, state: str) -> dict[str, Any]:
    """The entry of *benchmark* once it has *state*."""
    end = time.monotonic() + WAIT
    pause = threading.Event()
    while True:
        entry = downloads.state().get(benchmark)
        if entry is not None and entry["state"] == state:
            return entry
        assert time.monotonic() < end, f"{benchmark} stayed {entry}, not {state}"
        pause.wait(0.002)


def test_nothing_is_downloaded_at_first(tmp_path: Path) -> None:
    fake = FakeFetch()

    assert make(tmp_path, fake).state() == {}
    assert fake.calls == []


@pytest.mark.parametrize(
    ("benchmark", "size"),
    [("locomo", "small"), ("beam", "full"), ("longmemeval", "medium"), ("pmbench", "large")],
)
def test_a_download_gets_the_adapter_and_the_options_of_the_size(
    tmp_path: Path, benchmark: str, size: Any
) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    downloads.start(benchmark, size)
    call = fake.call(0)

    assert call.adapter is get_adapter(benchmark)
    assert call.data_root == tmp_path / "data"
    assert call.opts == SIZED[benchmark].plans[size].options
    assert downloads.state() == {benchmark: {"state": "running", "error": None}}
    call.end()
    assert until(downloads, benchmark, "done") == {"state": "done", "error": None}


def test_the_thread_does_not_hold_up_the_end_of_the_program(tmp_path: Path) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    downloads.start("locomo", "small")
    call = fake.call(0)

    assert call.thread is not threading.current_thread()
    assert call.thread.daemon
    call.end()


def test_one_download_after_the_other_in_one_thread(tmp_path: Path) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    downloads.start("locomo", "small")
    first = fake.call(0)
    downloads.start("beam", "small")
    downloads.start("hipporag", "large")

    assert fake.count_after(0.1, 2) == 1  # the second has to wait
    assert downloads.state() == {
        "locomo": {"state": "running", "error": None},
        "beam": {"state": "waiting", "error": None},
        "hipporag": {"state": "waiting", "error": None},
    }

    first.end()
    second = fake.call(1)
    assert second.adapter is get_adapter("beam")
    assert second.thread is first.thread
    assert downloads.state() == {
        "locomo": {"state": "done", "error": None},
        "beam": {"state": "running", "error": None},
        "hipporag": {"state": "waiting", "error": None},
    }

    second.end()
    third = fake.call(2)
    assert third.adapter is get_adapter("hipporag")
    third.end()
    until(downloads, "hipporag", "done")


def test_an_error_is_one_line_and_the_next_download_still_runs(tmp_path: Path) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    downloads.start("locomo", "small")
    first = fake.call(0)
    downloads.start("beam", "small")
    downloads.start("memconflict", "small")
    first.end()
    fake.call(1).end(RuntimeError("hash mismatch for part 7\nexpected abc\r\ngot def"))
    third = fake.call(2)

    state = downloads.state()
    assert state["locomo"] == {"state": "done", "error": None}
    assert state["beam"]["state"] == "failed"
    assert "hash mismatch for part 7" in state["beam"]["error"]
    assert len(state["beam"]["error"].splitlines()) == 1
    assert state["memconflict"] == {"state": "running", "error": None}
    third.end(OSError("no space left on the disk"))
    assert "no space left on the disk" in until(downloads, "memconflict", "failed")["error"]


def test_the_error_of_a_download_holds_no_address(tmp_path: Path) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)
    downloads.start("locomo", "small")

    fake.call(0).end(
        RuntimeError(
            "403 for url https://files.invalid/set.bin?X-Amz-Signature=sig-4471&Expires=9\n"
            "redirected from http://bob:sekret-pass@start.invalid/set.bin after 3 tries"
        )
    )
    said = until(downloads, "locomo", "failed")["error"]

    for part in ("://", "sig-4471", "files.invalid", "bob", "sekret", "start.invalid"):
        assert part not in said, said
    assert said.count("(address)") == 2
    assert said.startswith("403 for url (address)")
    assert said.endswith("after 3 tries")


@pytest.mark.parametrize("size", ["small", "full"])
def test_a_benchmark_that_is_being_downloaded_is_refused(tmp_path: Path, size: str) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    downloads.start("locomo", "small")
    first = fake.call(0)
    downloads.start("beam", "small")

    with pytest.raises(Refused):
        downloads.start("locomo", size)  # running
    with pytest.raises(Refused):
        downloads.start("beam", size)  # waiting

    first.end()
    fake.call(1).end()
    until(downloads, "beam", "done")
    assert len(fake.calls) == 2


def test_a_download_can_be_started_again_once_it_has_ended(tmp_path: Path) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    downloads.start("locomo", "small")
    fake.call(0).end(RuntimeError("the line broke"))
    until(downloads, "locomo", "failed")

    downloads.start("locomo", "small")
    second = fake.call(1)
    assert downloads.state() == {"locomo": {"state": "running", "error": None}}
    second.end()
    until(downloads, "locomo", "done")

    downloads.start("locomo", "full")
    third = fake.call(2)
    assert downloads.state() == {"locomo": {"state": "running", "error": None}}
    third.end()
    until(downloads, "locomo", "done")


@pytest.mark.parametrize("benchmark", ["nope", "LoCoMo", ""])
def test_an_unknown_benchmark_is_a_key_error(tmp_path: Path, benchmark: str) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    with pytest.raises(KeyError):
        downloads.start(benchmark, "small")

    assert downloads.state() == {}
    assert fake.calls == []


def test_a_download_gets_the_options_that_it_is_told(tmp_path: Path) -> None:
    fake = FakeFetch()
    asked: list[tuple[str, str]] = []

    def options(benchmark: str, size: str) -> dict[str, Any]:
        asked.append((benchmark, size))
        return {"corrected_key": False, "for": f"{benchmark}-{size}"}

    downloads = make(tmp_path, fake, options=options)
    downloads.start("locomo", "large")
    call = fake.call(0)
    call.end()

    assert call.opts == {"corrected_key": False, "for": "locomo-large"}
    assert set(asked) == {("locomo", "large")}
    until(downloads, "locomo", "done")


def test_the_options_of_new_run_reach_the_download(tmp_path: Path) -> None:
    from memh.ui.draft import NewRun

    cfg = RunConfig.model_validate(
        {
            "run_name": "mine",
            "models": {
                "agent": {"base_url": "http://127.0.0.1:4000/v1", "model": "a"},
                "judge": {"base_url": "http://127.0.0.1:4000/v1", "model": "j"},
            },
            "arms": [{"type": "folder", "variant": "raw"}],
            "benchmarks": {"locomo": {"corrected_key": False}},
        }
    )
    offered = NewRun(cfg, tmp_path / "data", tmp_path / "runs", reachable=lambda one: True)
    fake = FakeFetch()
    downloads = make(tmp_path, fake, options=offered.options)

    downloads.start("locomo", "small")
    call = fake.call(0)
    call.end()

    assert call.opts == {"corrected_key": False}
    until(downloads, "locomo", "done")


@pytest.mark.parametrize("size", ["huge", "Small", ""])
def test_an_unknown_size_is_a_value_error(tmp_path: Path, size: str) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    with pytest.raises(ValueError):
        downloads.start("locomo", size)

    assert downloads.state() == {}
    assert fake.calls == []


@pytest.mark.parametrize("size", ["small", "full"])
def test_the_own_suites_are_not_downloaded(tmp_path: Path, size: str) -> None:
    fake = FakeFetch()
    downloads = make(tmp_path, fake)

    with pytest.raises(Refused) as raised:
        downloads.start("custom", size)

    assert str(raised.value) == "The own suites are not downloaded. Run memh gen once."
    assert downloads.state() == {}
    assert fake.calls == []
