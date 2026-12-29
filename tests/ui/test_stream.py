"""`live_events`, driven by a fake pause and a fake clock."""

import asyncio
import inspect
import json
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

COMMENT = ": \n\n"


class Enough(BaseException):
    """Ends the endless stream from inside the fake pause."""


def play(
    backend: Any,
    steps: dict[int, Callable[[], None]],
    *,
    pauses: int,
    seconds: float = 0.0,
) -> list[tuple[int, str]]:
    """The events, each with the number of pauses before it.

    `steps[n]` runs during pause number n. Every pause moves the clock by `seconds`.
    The stream is cut at pause number `pauses + 1`.
    """
    from memh.ui.server import live_events

    done = 0
    now = 1000.0

    async def pause(length: float) -> None:
        nonlocal done, now
        assert length == pytest.approx(0.2)
        if done == pauses:
            raise Enough
        done += 1
        now += seconds
        steps.get(done, lambda: None)()

    events: list[tuple[int, str]] = []

    async def run() -> None:
        try:
            async for event in live_events(backend, pause=pause, clock=lambda: now):
                events.append((done, event))
                assert len(events) < 100, "the stream sends without end"
        except Enough:
            pass

    asyncio.run(asyncio.wait_for(run(), 10))
    return events


def parse(events: list[tuple[int, str]]) -> list[tuple[int, str, Any]]:
    found = []
    for at, event in events:
        if event == COMMENT:
            found.append((at, "comment", None))
            continue
        assert event.endswith("\n\n")
        name_line, data_line = event[:-2].split("\n")
        assert name_line.startswith("event: ")
        assert data_line.startswith("data: ")
        found.append((at, name_line[len("event: ") :], json.loads(data_line[len("data: ") :])))
    return found


def setter(backend: Any, **values: Any) -> Callable[[], None]:
    return lambda: backend.values.update(values)


def test_first_both_and_then_only_changes(backend: Any) -> None:
    backend.values.update(live={"share": 0.1, "note": "two\nlines"}, now={"position": 1})
    events = parse(
        play(
            backend,
            {
                3: setter(backend, live={"share": 0.2}),
                5: setter(backend, now={"position": 2}),
                7: setter(backend, live={"share": 0.3}, now={"position": 3}),
                # Back to an earlier value: still a change from the last one sent.
                9: setter(backend, live={"share": 0.2}),
            },
            pauses=12,
        )
    )
    assert sorted(events[:2], key=lambda e: e[1]) == [
        (0, "live", {"share": 0.1, "note": "two\nlines"}),
        (0, "trace", {"position": 1}),
    ]
    assert events[2:4] == [(3, "live", {"share": 0.2}), (5, "trace", {"position": 2})]
    assert sorted(events[4:6], key=lambda e: e[1]) == [
        (7, "live", {"share": 0.3}),
        (7, "trace", {"position": 3}),
    ]
    assert events[6:] == [(9, "live", {"share": 0.2})]


def test_an_event_is_written_exactly(backend: Any) -> None:
    backend.values.update(live=None, now=None)
    events = [event for _, event in play(backend, {}, pauses=3)]
    assert sorted(events) == ["event: live\ndata: null\n\n", "event: trace\ndata: null\n\n"]


def test_null_states_come_and_go(backend: Any) -> None:
    backend.values.update(live=None, now=None)
    events = parse(
        play(
            backend,
            {2: setter(backend, live={"a": 1}), 4: setter(backend, live=None)},
            pauses=6,
        )
    )
    assert events[2:] == [(2, "live", {"a": 1}), (4, "live", None)]


def test_a_comment_after_15_seconds_of_silence(backend: Any) -> None:
    # 4 s a pause, everything sent at 0 s: silent for 16 s after pause 4 (not for 12 s after
    # pause 3), and again 16 s later after pause 8.
    events = parse(play(backend, {}, pauses=11, seconds=4.0))
    assert [e[:2] for e in events[2:]] == [(4, "comment"), (8, "comment")]


def test_an_event_starts_the_15_seconds_again(backend: Any) -> None:
    # The event at pause 3 is at 12 s, so the comment is due at 28 s: pause 7.
    events = parse(play(backend, {3: setter(backend, live={"a": 2})}, pauses=9, seconds=4.0))
    assert [e[:2] for e in events[2:]] == [(3, "live"), (7, "comment")]


def test_no_comment_before_15_seconds(backend: Any) -> None:
    # 70 pauses of 0.2 s are 14 s.
    events = play(backend, {}, pauses=70, seconds=0.2)
    assert len(events) == 2


@pytest.mark.parametrize(
    "error", [RuntimeError("x"), KeyError("run"), OSError("disk"), ValueError("half a line")]
)
@pytest.mark.parametrize(
    ("broken", "event", "other"), [("live", "live", "now"), ("now", "trace", "live")]
)
def test_an_error_leaves_the_event_out_for_once(
    backend: Any, error: Exception, broken: str, event: str, other: str
) -> None:
    other_event = "trace" if other == "now" else "live"
    backend.values.update({broken: {"v": 1}, other: {"o": 1}})
    backend.errors[broken] = error

    def mend() -> None:
        del backend.errors[broken]

    def break_again() -> None:
        backend.errors[broken] = error

    events = parse(
        play(
            backend,
            {
                2: setter(backend, **{other: {"o": 2}}),
                4: mend,
                6: break_again,
                # Mended with the value that was sent last: nothing to send.
                8: mend,
                10: setter(backend, **{broken: {"v": 2}}),
            },
            pauses=12,
        )
    )
    assert events == [
        (0, other_event, {"o": 1}),
        (2, other_event, {"o": 2}),
        (4, event, {"v": 1}),
        (10, event, {"v": 2}),
    ]


def test_the_backend_is_asked_in_a_thread(backend: Any) -> None:
    play(backend, {}, pauses=2)
    assert {call[0] for call in backend.calls} == {"live", "now"}
    assert threading.get_ident() not in backend.threads


def test_the_real_pause_and_clock_are_the_defaults() -> None:
    from memh.ui.server import live_events

    parameters = inspect.signature(live_events).parameters
    assert parameters["pause"].default is asyncio.sleep
    assert parameters["clock"].default is time.monotonic
