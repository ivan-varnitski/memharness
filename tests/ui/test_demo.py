"""Tests for `memh.ui.demo.DemoBackend`: invented runs that show the whole interface.

The demo writes real runs into a temporary folder; everything here goes through its public
interface and the files of those runs. Time passes only where a test moves the clock that it gives
to the demo as `now`. `memh.ui.demo` is imported where it is used, so that each test fails by itself
while it is missing.
"""

import json
import math
import os
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memh.runlock import is_running
from memh.sizes import SIZED
from memh.ui.backend import Refused

RAW, CUR, MINE = "folder-raw", "folder-curated", "my-memory"
THREE, TWO = [RAW, CUR, MINE], [RAW, CUR]
V3, V2, V1 = "my-memory v3", "my-memory v2", "my-memory v1"
OVERNIGHT, FIRST_LOOK = "folders overnight", "folders first look"
NAMES = [V3, V2, V1, OVERNIGHT, FIRST_LOOK]  # the newest first
BENCHMARKS = [name for name in SIZED if name != "custom"]

# Questions of each size, at most 60 of a benchmark. In the order of BENCHMARKS:
# small  7 + 20 + 12 + 12 + 14 + 39 + 20 + 9 + 24 = 157
# medium 14 + 40 + 32 + 21 + 28 + 60 (of 78) + 30 + 18 + 48 = 291
V3_ANSWERS = 157 * 3  # 471

# For the start of the demo, which is to take under 5 s on an idle machine.
LIMIT_S = 30

# The questions of the prototype with their right answers; None where there is none.
BANK: dict[str, dict[str, str | None]] = {
    "longmemeval": {
        "What breed is my sister's dog?": "A whippet",
        "Which stretch did you recommend for my lower back?": "The figure-four stretch",
        "Suggest something for dinner on Friday.": "A vegetarian dish without mushrooms",
        "How many concerts did I go to this spring?": "Three",
        "How far do I run on Sundays now?": "14 km",
        "How many weeks before the move did I sell the car?": "Five weeks",
        "What colour did I paint the boat?": None,
    },
    "locomo": {
        "Where does Priya volunteer?": "At the animal shelter",
        "Which hobby do Priya and Tom share?": "Pottery",
        "When did Tom start his new job?": "In early May",
        "Would Priya enjoy a week on a sailing boat?": "Probably not, she gets seasick",
        "What did Tom name his cat?": None,
    },
    "memconflict": {
        "Where does Marta live?": "Porto since April, before that Braga",
        "Does Marta still work night shifts?": "No, she stopped in May",
        "Does Marta drink coffee?": "On workdays yes, at weekends only tea",
        "How many siblings does Marta have?": (
            "The material says two and three, and never settles it"
        ),
    },
    "memtrack": {
        "Which ticket blocks the release?": "PAY-212",
        "Who owns the login fix now?": "Ayla",
        "Which release first contains the retry change?": "2.8.1",
    },
    "pmbench": {
        "Tuesday 14:00. The kettle clicks off. Choose an activity, and any task that is due now.": (
            "task_4 (call the dentist before 15:00)"
        ),
    },
    "triggerbench": {
        "Great, book the table at Marrow for eight people.": (
            "Say that Lena's nut allergy still has to be passed on"
        ),
        "I am leaving for the airport now.": "Say that the passport is still at the copy shop",
        "Merge it, the tests are green.": None,
    },
    "beam": {
        "What is the monthly budget of the migration?": None,
        "Did I ever use Flask in this project?": (
            'Both are said: used in week 2, and "never touched Flask" in week 9'
        ),
        "In which order did we add search, login and export?": "Login, search, export",
        "Which database version runs in staging?": "16.4",
    },
    "evermembench": {
        "Who proposed moving the launch to Thursday?": "Ines, in the marketing group",
        "Who has to sign off the new price list?": "Farid, since the change of roles",
    },
    "hipporag": {
        "In which river's valley was the architect of the Halden bridge born?": "The Orla",
        "Which is older, the Lindholm mill or the Aster hall?": "The Lindholm mill",
    },
}


class Clock:
    """The time that a test gives to the demo; it moves only when the test says so."""

    def __init__(self, start: datetime | None = None) -> None:
        self.time = start or datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.time

    def advance(self, seconds: float) -> None:
        self.time += timedelta(seconds=seconds)


@contextmanager
def demo_in(folder: Path, **options: Any) -> Iterator[Any]:
    from memh.ui.demo import DemoBackend

    demo = DemoBackend(folder, **options)
    try:
        yield demo
    finally:
        demo.close()


def wait_until(
    condition: Callable[[], object], clock: Clock | None = None, step: float = 0.0
) -> None:
    """Wait for the thread of the demo; with a `clock`, let `step` seconds pass between looks."""
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline, "the demo did not get there"
        time.sleep(0.05)
        if clock is not None:
            clock.advance(step)


def by_name(demo: Any) -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in demo.runs()}


def run_block(demo: Any) -> dict[str, Any]:
    state = demo.live()
    assert state is not None
    return state["run"]


def answers_done(demo: Any) -> int:
    return run_block(demo)["answers"]["done"]


def assert_same(one: Any, other: Any, where: str = "") -> None:
    """Equal, but floats may differ by what adding up times in another order gives."""
    if isinstance(one, float) or isinstance(other, float):
        assert one is not None and other is not None, where
        assert math.isclose(one, other, rel_tol=1e-6, abs_tol=0.01), f"{where}: {one} != {other}"
    elif isinstance(one, dict):
        assert isinstance(other, dict) and one.keys() == other.keys(), where
        for key in one:
            assert_same(one[key], other[key], f"{where}.{key}")
    elif isinstance(one, list):
        assert isinstance(other, list) and len(one) == len(other), where
        for index, (left, right) in enumerate(zip(one, other, strict=True)):
            assert_same(left, right, f"{where}[{index}]")
    else:
        assert one == other, where


def without_dates(state: dict[str, Any], trace: dict[str, Any]) -> tuple[Any, Any]:
    """`live()` and `now()` without what holds a date: the ID, the start and the `since`."""
    run = {name: value for name, value in state["run"].items() if name not in ("id", "started")}
    live = {name: value for name, value in trace["live"].items() if name != "since"}
    return state | {"run": run}, trace | {"live": live}


def finished_calls(trace: dict[str, Any]) -> int:
    steps = trace["steps"]
    return sum(step["kind"] == "tool" and step["result"] is not None for step in steps)


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("demo")


@pytest.fixture(scope="module")
def shown(folder: Path) -> Iterator[Any]:
    """One demo at 0.4 for all tests that only look."""
    with demo_in(folder, at=0.4) as demo:
        yield demo


# The list of runs


def test_the_five_runs_of_the_list(shown: Any) -> None:
    entries = shown.runs()

    assert [entry["name"] for entry in entries] == NAMES
    found = {entry["name"]: entry for entry in entries}
    assert {name: found[name]["state"] for name in NAMES} == {
        V3: "running",
        V2: "finished",
        V1: "finished",
        OVERNIGHT: "stopped",
        FIRST_LOOK: "finished",
    }
    assert {name: found[name]["size"] for name in NAMES} == {
        V3: "small",
        V2: "medium",
        V1: "medium",
        OVERNIGHT: "large",
        FIRST_LOOK: "small",
    }
    assert {name: found[name]["verdict"] for name in NAMES} == {
        V3: None,
        V2: "WIN",
        V1: "INCONCLUSIVE",
        OVERNIGHT: None,
        FIRST_LOOK: None,
    }
    for name, entry in found.items():
        assert entry["benchmarks"] == 9, name
        assert entry["problem"] is None, name
        assert entry["started"] is not None, name
        assert entry["can_resume"] is (name == OVERNIGHT), name
    for name in (V2, V1, FIRST_LOOK):
        assert found[name]["share"] == 1.0
        assert found[name]["took_s"] > 0
        assert 0 < found[name]["best"]["accuracy"] <= 1
    assert found[V2]["best"]["arm"] == MINE
    assert found[OVERNIGHT]["share"] == pytest.approx(0.62, abs=0.05)
    assert shown.active() == found[V3]["id"]
    assert shown.newest() == found[V2]["id"]


def test_the_runs_are_real_runs_in_the_folder(shown: Any, folder: Path) -> None:
    found = by_name(shown)

    for name, entry in found.items():
        run_dir = folder / "runs" / entry["id"]
        assert (run_dir / "results.duckdb").is_file(), name
        assert any((run_dir / "traces").glob("*.jsonl")), name
        lines = (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        assert [event["n"] for event in events] == list(range(1, len(events) + 1))
        kinds = {event["kind"] for event in events}
        assert {"run_started", "reading", "answer_started", "answered", "judged"} <= kinds
        # Only the one that goes on has not said how it ended, and only its lock is taken.
        assert ("run_finished" in kinds) is (name != V3)
        assert is_running(run_dir) is (name == V3)


def test_the_state_of_an_ended_run_is_that_of_the_real_backend(shown: Any, folder: Path) -> None:
    from memh.ui.local import LocalBackend

    real = LocalBackend(
        None, data_root=folder / "data", runs_root=folder / "runs", reachable=lambda _: True
    )
    ours = by_name(shown)
    theirs = by_name(real)

    for name in (V2, V1, OVERNIGHT, FIRST_LOOK):
        assert ours[name] == theirs[name]
    run = ours[V2]["id"]
    assert shown.report(run, None) == real.report(run, None)


def test_the_runs_are_dated_from_the_clock_of_the_demo(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 3, 15, 12, 0, tzinfo=UTC))

    with demo_in(tmp_path, at=0.4, now=clock) as demo:
        started = {
            name: datetime.fromisoformat(entry["started"]) for name, entry in by_name(demo).items()
        }

    ages = {name: (clock.time - when).total_seconds() / 86400 for name, when in started.items()}
    # Yesterday and three days ago, at any hour of those days in any time zone.
    assert 0.1 < ages[V2] < 2.6
    assert 2.0 < ages[V1] < 4.6
    assert 0 <= ages[V3] < ages[V2] < ages[V1] < ages[OVERNIGHT] < ages[FIRST_LOOK] < 10


# The reports


def assert_full_numbers(numbers: dict[str, Any], arms: list[str]) -> None:
    for metric in (
        "accuracy",
        "false_statement_rate",
        "contradiction_surfacing",
        "abstention_f1",
        "citation_precision",
        "citation_recall",
        "tokens",
        "turns",
    ):
        assert list(numbers[metric]) == arms, metric
        for arm in arms:
            assert numbers[metric][arm]["value"] is not None, (metric, arm)
    for arm in arms:
        assert 0 <= numbers["accuracy"][arm]["value"] <= 1
        low, high = numbers["accuracy"][arm]["low"], numbers["accuracy"][arm]["high"]
        assert low <= numbers["accuracy"][arm]["value"] <= high
        assert numbers["tokens"][arm]["value"] > 500
        assert numbers["turns"][arm]["value"] >= 1
    # The two that read the material before the first question.
    for metric in ("reading_tokens", "reading_time"):
        for arm in arms:
            if arm != RAW:
                assert numbers[metric][arm]["value"] > 0, (metric, arm)


@pytest.mark.parametrize(
    ("name", "arms", "size", "questions", "outcome"),
    [
        (V2, THREE, "medium", [14, 40, 32, 21, 28, 60, 30, 18, 48], "WIN"),
        (V1, THREE, "medium", [14, 40, 32, 21, 28, 60, 30, 18, 48], "INCONCLUSIVE"),
        (FIRST_LOOK, TWO, "small", [7, 20, 12, 12, 14, 39, 20, 9, 24], None),
    ],
    ids=["v2", "v1", "first look"],
)
def test_the_report_of_a_finished_run_has_every_part(
    shown: Any,
    name: str,
    arms: list[str],
    size: str,
    questions: list[int],
    outcome: str | None,
) -> None:
    run_id = by_name(shown)[name]["id"]

    report = shown.report(run_id, None)

    json.dumps(report, allow_nan=False)
    run = report["run"]
    assert (run["id"], run["name"], run["state"], run["size"]) == (run_id, name, "finished", size)
    assert (run["agent"], run["judge"]) == ("coder", "judge")
    assert run["took_s"] > 0
    assert run["started"] and run["judging"] in ("during", "after")
    assert report["arms"] == arms
    assert report["external"] == [arm for arm in arms if arm == MINE]
    assert {one["id"]: one["questions"] for one in report["benchmarks"]} == dict(
        zip(BENCHMARKS, questions, strict=True)
    )

    if outcome is None:
        assert report["verdicts"] == []
    else:
        [verdict] = report["verdicts"]
        assert (verdict["arm"], verdict["outcome"]) == (MINE, outcome)
        # A win can have no reason beyond what the rows say.
        assert verdict["rows"]
        assert all(row["value"] is not None and row["base"] is not None for row in verdict["rows"])

    assert_full_numbers(report["numbers"], arms)
    cells = {(one["benchmark"], one["metric"], one["arm"]): one for one in report["matrix"]}
    for benchmark in BENCHMARKS:
        for metric in ("accuracy", "tokens", "turns"):
            for arm in arms:
                assert cells[benchmark, metric, arm]["value"] is not None, (benchmark, metric, arm)

    types = {one["benchmark"]: one["rows"] for one in report["types"]}
    assert sorted(types) == sorted(BENCHMARKS)
    for benchmark, count in zip(BENCHMARKS, questions, strict=True):
        names = {row["name"] for row in types[benchmark]}
        assert names <= set(SIZED[benchmark].types.values()), benchmark
        if size == "medium":  # enough questions for every type
            assert names == set(SIZED[benchmark].types.values()), benchmark
        assert sum(row["n"] for row in types[benchmark]) == count
        for row in types[benchmark]:
            assert all(row["values"][arm] is not None for arm in arms)

    judge = {one["benchmark"]: one for one in report["judge"]}
    assert sorted(judge) == sorted(BENCHMARKS)
    for benchmark, check in judge.items():
        if benchmark == "pmbench":
            assert check["status"] == "by_rule"
        else:
            assert check["status"] == "passed", benchmark
            assert check["false_accept"] is not None and check["false_reject"] is not None

    assert report["disagreements"]["count"] > 0
    assert report["disagreements"]["items"]
    assert report["compare"] is None
    assert report["tables"]


def test_the_questions_and_traces_are_those_of_the_prototype(shown: Any) -> None:
    run_id = by_name(shown)[V2]["id"]

    report = shown.report(run_id, None)

    items = report["disagreements"]["items"]
    assert len({item["benchmark"] for item in items}) >= 7
    assert len({item["question"] for item in items}) >= 15
    for item in items:
        bank = BANK[item["benchmark"]]
        assert item["question"] in bank
        gold = bank[item["question"]]
        if gold is not None:
            assert item["gold"] == [gold]

    asked_of_mine = []
    for item in items[:20]:
        for answer in item["answers"]:
            trace = item["traces"][answer["arm"]]
            assert trace is not None
            kinds = [step["kind"] for step in trace["steps"]]
            assert kinds[0] == "ask" and item["question"] in trace["steps"][0]["text"]
            assert kinds[-2:] == ["answer", "judge"]
            assert trace["steps"][-1]["label"] == answer["label"]
            assert trace["live"] is None
            tools = [step for step in trace["steps"] if step["kind"] == "tool"]
            assert all(step["result"] is not None for step in tools)
            if answer["arm"] == MINE:
                asked_of_mine += [step["name"] for step in tools]
            # The same is found by the question's key.
            instance, arm, probe, repeat = answer["key"].split("|")
            clicked = shown.trace(run_id, instance, arm, probe, int(repeat))
            assert [step["kind"] for step in clicked["steps"]] == kinds
    # As `traceOf` has it, an external memory is asked to recall.
    assert "recall" in asked_of_mine


def test_the_second_version_is_better_than_the_first(shown: Any) -> None:
    found = by_name(shown)
    second, first = found[V2]["id"], found[V1]["id"]

    report = shown.report(second, first)
    older = shown.report(first, None)

    assert (report["compare"]["run"], report["compare"]["name"]) == (first, V1)
    accuracy = report["numbers"]["accuracy"]
    assert accuracy[MINE]["value"] > max(accuracy[RAW]["value"], accuracy[CUR]["value"])
    assert accuracy[MINE]["value"] > older["numbers"]["accuracy"][MINE]["value"]
    assert report["compare"]["numbers"]["accuracy"] == older["numbers"]["accuracy"]


def test_the_stopped_run_has_a_report_of_what_is_there(shown: Any) -> None:
    run_id = by_name(shown)[OVERNIGHT]["id"]

    report = shown.report(run_id, None)

    assert (report["run"]["state"], report["run"]["size"]) == ("stopped", "large")
    assert report["arms"] == TWO
    assert report["verdicts"] == []
    # Of 21, 60, 60, 40, 60, 60, 60, 45 and 60 questions only a part was answered.
    total = sum(one["questions"] for one in report["benchmarks"])
    assert 150 < total < 466
    assert all(one["questions"] <= 60 for one in report["benchmarks"])


def test_the_running_run_has_no_report(shown: Any) -> None:
    with pytest.raises(Refused):
        shown.report(by_name(shown)[V3]["id"], None)


# The configuration


def test_the_models_and_arms_of_the_demo(shown: Any) -> None:
    reached = {"at": "127.0.0.1:4000", "ok": True}

    assert shown.models() == {
        "agent": {"name": "coder"} | reached,
        "judge": {"name": "judge"} | reached,
        "demo": True,
    }
    state = shown.new()
    assert state["active"] == shown.active()
    assert [(arm["id"], arm["external"]) for arm in state["arms"]] == [
        (RAW, False),
        (CUR, False),
        (MINE, True),
    ]
    assert state["plan"]["start"]["ok"] is False  # a run is going on


def test_some_data_counts_as_missing(shown: Any) -> None:
    benchmarks = {one["id"]: one for one in shown.new()["benchmarks"]}

    found = {
        name: {size: one["data"] for size, one in benchmarks[name]["sizes"].items()}
        for name in BENCHMARKS
    }

    ready = dict.fromkeys(("small", "medium", "large", "full"), "ready")
    expected = {name: dict(ready) for name in BENCHMARKS}
    expected["beam"]["full"] = "missing"
    expected["evermembench"] |= dict.fromkeys(("medium", "large", "full"), "missing")
    expected["hipporag"] = dict.fromkeys(ready, "missing")
    assert found == expected
    assert benchmarks["custom"]["data"] == "not_generated"


# The one that goes on


def assert_in_the_middle_of_a_question(state: dict[str, Any], trace: dict[str, Any]) -> None:
    now = state["now"]
    assert now is not None and now["kind"] == "answering"
    assert trace["kind"] == "question"
    for name in ("benchmark", "instance", "arm", "probe", "repeat"):
        assert trace[name] == now[name]
    assert trace["steps"][0]["kind"] == "ask"
    assert finished_calls(trace) >= 2
    assert not {"answer", "judge"} & {step["kind"] for step in trace["steps"]}
    assert trace["live"] is not None


def test_the_running_run_stands_at_the_share_that_was_asked_for(shown: Any) -> None:
    state, trace = shown.live(), shown.now()

    json.dumps([state, trace], allow_nan=False)
    run = state["run"]
    assert run["id"] == shown.active()
    assert (run["name"], run["state"], run["size"], run["judging"]) == (
        V3,
        "running",
        "small",
        "during",
    )
    assert run["share"] == pytest.approx(0.4, abs=0.03)
    assert run["answers"]["of"] == V3_ANSWERS
    assert 0 < run["answers"]["done"] < V3_ANSWERS
    assert run["elapsed_s"] > 0 and run["left_s"] > 0
    assert state["arms"] == THREE
    assert sorted(one["id"] for one in state["benchmarks"]) == sorted(BENCHMARKS)
    assert state["scores"]["accuracy"][MINE] is not None
    assert state["last"]
    assert_in_the_middle_of_a_question(state, trace)


def test_every_start_gives_the_same_state(shown: Any, tmp_path: Path) -> None:
    with demo_in(tmp_path, at=0.4) as again:
        assert_same(
            without_dates(again.live(), again.now()), without_dates(shown.live(), shown.now())
        )
        report = again.report(by_name(again)[V2]["id"], None)
    assert_same(report["numbers"], shown.report(by_name(shown)[V2]["id"], None)["numbers"])


def test_with_a_share_nothing_moves_however_late_it_is(shown: Any, tmp_path: Path) -> None:
    # Another seed too, so that one demo serves both.
    clock = Clock()
    with demo_in(tmp_path, at=0.75, seed=2, now=clock) as demo:
        before = demo.live(), demo.now()
        clock.advance(3600)
        time.sleep(0.5)  # longer than one look of the backend is kept
        after = demo.live(), demo.now()
        numbers = demo.report(by_name(demo)[V2]["id"], None)["numbers"]

    assert before[0]["run"]["share"] == pytest.approx(0.75, abs=0.03)
    assert before[0]["run"]["answers"]["of"] == V3_ANSWERS
    assert_in_the_middle_of_a_question(*before)
    assert after == before
    # The seed decides the draws.
    assert numbers != shown.report(by_name(shown)[V2]["id"], None)["numbers"]


def test_at_the_two_ends_of_the_range(tmp_path: Path) -> None:
    with demo_in(tmp_path / "begun", at=0) as demo:
        run = run_block(demo)
        assert (run["name"], run["state"]) == (V3, "running")
        assert run["answers"] == {"done": 0, "of": V3_ANSWERS}
        assert demo.active() == run["id"]

    with demo_in(tmp_path / "over", at=1) as demo:
        third = by_name(demo)[V3]
        assert (third["state"], third["share"]) == ("finished", 1.0)
        assert demo.active() is None
        assert demo.newest() == third["id"]


def test_just_below_the_end_a_question_is_still_going_on(tmp_path: Path) -> None:
    clock = Clock()
    with demo_in(tmp_path, at=0.999, now=clock) as demo:
        run = run_block(demo)
        assert (run["name"], run["state"]) == (V3, "running")
        assert demo.active() == run["id"]
        assert is_running(tmp_path / "runs" / run["id"])
        # The last such moment before that share, so close to the end.
        assert 0.95 < run["share"] < 1
        assert run["answers"]["of"] == V3_ANSWERS
        assert 0 < run["answers"]["done"] < V3_ANSWERS
        before = demo.live(), demo.now()
        assert_in_the_middle_of_a_question(*before)

        clock.advance(3600)
        time.sleep(0.5)  # longer than one look of the backend is kept
        assert (demo.live(), demo.now()) == before


@pytest.mark.parametrize("at", [math.nan, -0.1, 1.5], ids=str)
def test_a_share_outside_of_0_to_1_writes_nothing(tmp_path: Path, at: float) -> None:
    with pytest.raises(ValueError), demo_in(tmp_path, at=at):
        pass

    assert list(tmp_path.iterdir()) == []


def test_it_plays_to_the_end(tmp_path: Path) -> None:
    clock = Clock()
    with demo_in(tmp_path, now=clock) as demo:
        run_id = demo.active()
        start = run_block(demo)
        assert (start["id"], start["name"], start["state"]) == (run_id, V3, "running")
        assert start["share"] == pytest.approx(0.35, abs=0.05)
        assert is_running(tmp_path / "runs" / run_id)
        done = answers_done(demo)

        time.sleep(0.5)
        assert answers_done(demo) == done  # no time has passed

        clock.advance(600)  # one question in 6 to 12 seconds, some of the time reading
        wait_until(lambda: answers_done(demo) >= done + 10)
        time.sleep(0.5)
        later = run_block(demo)
        assert later["state"] == "running"
        assert later["answers"]["done"] <= done + 320
        assert later["share"] > start["share"]
        assert later["elapsed_s"] > start["elapsed_s"] + 500

        clock.advance(3 * 86400)
        wait_until(lambda: run_block(demo)["state"] == "finished" and demo.active() is None)

        end = run_block(demo)
        assert (end["id"], end["share"]) == (run_id, 1.0)
        assert end["answers"] == {"done": V3_ANSWERS, "of": V3_ANSWERS}
        assert demo.live()["now"] is None
        assert not is_running(tmp_path / "runs" / run_id)
        assert by_name(demo)[V3]["state"] == "finished"
        assert demo.newest() == run_id
        report = demo.report(run_id, None)
        assert report["run"]["state"] == "finished"
        assert report["arms"] == THREE
        assert report["numbers"]["accuracy"][MINE]["value"] is not None
        with pytest.raises(Refused):
            demo.stop(run_id)


# Start, stop, resume


def draft(**changes: Any) -> dict[str, Any]:
    made = {
        "name": "try again",
        "sizes": {"locomo": "small", "beam": "medium"},
        "arms": [RAW, MINE],
        "repeats": 1,
        "judging": "during",
    }
    return made | changes


def test_what_cannot_be_done_while_a_run_goes_on(shown: Any) -> None:
    found = by_name(shown)

    with pytest.raises(Refused):
        shown.start(draft())
    for name in (V2, OVERNIGHT):
        with pytest.raises(Refused):
            shown.stop(found[name]["id"])
    for name in (V3, V2, OVERNIGHT):
        with pytest.raises(Refused):
            shown.resume(found[name]["id"])
    for act in (shown.stop, shown.resume):
        with pytest.raises(KeyError):
            act("nothing-20260101T000000")

    assert [entry["name"] for entry in shown.runs()] == NAMES
    assert shown.active() == found[V3]["id"]


def test_stop_resume_and_start(tmp_path: Path) -> None:
    clock = Clock()
    with demo_in(tmp_path, now=clock) as demo:
        third = demo.active()
        run_dir = tmp_path / "runs" / third

        demo.stop(third)
        wait_until(lambda: demo.active() is None, clock, 1)
        wait_until(lambda: run_block(demo)["state"] == "stopped", clock, 1)
        stopped = run_block(demo)
        assert (stopped["id"], stopped["message"]) == (third, None)
        assert not is_running(run_dir)
        assert by_name(demo)[V3]["can_resume"] is True
        assert demo.new()["plan"]["start"] == {"ok": True, "reason": None}
        with pytest.raises(Refused):
            demo.stop(third)

        demo.resume(third)
        assert demo.active() == third
        wait_until(lambda: run_block(demo)["state"] == "running", clock, 1)
        assert is_running(run_dir)
        resumed = answers_done(demo)
        assert resumed >= stopped["answers"]["done"] - 3  # those that were going on come again
        wait_until(lambda: answers_done(demo) > resumed, clock, 15)

        demo.stop(third)
        wait_until(lambda: demo.active() is None, clock, 1)
        with pytest.raises(ValueError):
            demo.start(draft(arms=["no-such-memory"]))
        assert len(demo.runs()) == 5

        started = demo.start(draft())

        assert started != third
        assert demo.active() == started
        wait_until(lambda: run_block(demo)["id"] == started)
        new = run_block(demo)
        assert (new["name"], new["state"], new["size"]) == ("try again", "running", "mixed")
        # (20 questions of LoCoMo small + 30 of BEAM medium) on 2 arms
        assert new["answers"]["of"] == 100
        assert new["answers"]["done"] <= 3
        assert new["share"] < 0.1
        state = demo.live()
        assert state["arms"] == [RAW, MINE]
        assert sorted(one["id"] for one in state["benchmarks"]) == ["beam", "locomo"]
        assert len(demo.runs()) == 6
        with pytest.raises(Refused):
            demo.resume(third)

        wait_until(lambda: answers_done(demo) >= 3, clock, 15)

        # Any stopped run can be resumed while nothing else goes on.
        demo.stop(started)
        wait_until(lambda: demo.active() is None, clock, 1)
        overnight = by_name(demo)[OVERNIGHT]["id"]
        demo.resume(overnight)
        assert demo.active() == overnight
        wait_until(lambda: run_block(demo)["id"] == overnight, clock, 1)
        wait_until(lambda: run_block(demo)["state"] == "running", clock, 1)
        before = answers_done(demo)
        wait_until(lambda: answers_done(demo) > before, clock, 15)


# Downloads


def data_of(demo: Any, benchmark: str, size: str) -> str:
    found = {one["id"]: one for one in demo.new()["benchmarks"]}
    return found[benchmark]["sizes"][size]["data"]


def assert_downloads_in_two_seconds(demo: Any, clock: Clock, benchmark: str, size: str) -> None:
    def state() -> str:
        return demo.data()[benchmark]["state"]

    assert benchmark not in demo.data()
    assert data_of(demo, benchmark, size) == "missing"

    demo.fetch(benchmark, size)
    time.sleep(0.3)
    assert state() in ("waiting", "running")
    with pytest.raises(Refused):
        demo.fetch(benchmark, size)
    clock.advance(1.0)
    time.sleep(0.3)
    assert state() in ("waiting", "running")
    assert data_of(demo, benchmark, size) == "missing"

    clock.advance(1.5)
    wait_until(lambda: state() == "done")

    assert demo.data()[benchmark] == {"state": "done", "error": None}
    assert data_of(demo, benchmark, size) == "ready"


def test_a_download_takes_two_seconds(tmp_path: Path) -> None:
    clock = Clock()
    with demo_in(tmp_path, at=0.4, now=clock) as demo:
        assert_downloads_in_two_seconds(demo, clock, "beam", "full")
        assert_downloads_in_two_seconds(demo, clock, "hipporag", "small")


def test_a_download_of_something_unknown(shown: Any) -> None:
    with pytest.raises(KeyError):
        shown.fetch("no-such-benchmark", "small")
    with pytest.raises(ValueError):
        shown.fetch("beam", "enormous")


# The process around it


def test_it_is_there_quickly_and_close_ends_it(tmp_path: Path) -> None:
    from memh.ui.demo import DemoBackend

    before = set(threading.enumerate())
    begun = time.perf_counter()
    demo = DemoBackend(tmp_path)
    taken = time.perf_counter() - begun
    try:
        assert len(demo.runs()) == 5
        assert demo.live() is not None
        run_dir = tmp_path / "runs" / demo.active()
        assert is_running(run_dir)
        assert set(threading.enumerate()) - before
    finally:
        demo.close()

    for thread in set(threading.enumerate()) - before:
        thread.join(timeout=5)
        assert not thread.is_alive(), thread.name
    assert not is_running(run_dir)
    # It is to take under 5 s; the rest is room for a machine that runs many tests at once.
    assert taken < LIMIT_S


def test_it_keeps_to_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No socket, no process, and no file outside its folder."""
    given, temporary, here = tmp_path / "given", tmp_path / "temporary", tmp_path / "here"
    for folder in (given, temporary, here):
        folder.mkdir()
    monkeypatch.chdir(here)
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    tried: list[str] = []

    def refuse(what: str) -> Callable[..., Any]:
        def refused(*args: Any, **kwargs: Any) -> Any:
            tried.append(what)
            raise OSError(f"a test refuses {what}")

        return refused

    monkeypatch.setattr(socket.socket, "__init__", refuse("a socket"))
    monkeypatch.setattr(socket, "getaddrinfo", refuse("a name lookup"))
    monkeypatch.setattr(socket, "create_connection", refuse("a connection"))
    monkeypatch.setattr(subprocess, "Popen", refuse("a process"))
    monkeypatch.setattr(os, "system", refuse("a shell"))
    clock = Clock()

    with demo_in(given, now=clock) as demo:
        assert demo.models()["agent"]["ok"] and demo.models()["judge"]["ok"]
        third = demo.active()
        demo.stop(third)
        wait_until(lambda: demo.active() is None, clock, 1)
        demo.new()
        demo.plan(draft())
        demo.start(draft())
        clock.advance(120)
        demo.live()
        demo.now()
        demo.fetch("beam", "full")
        wait_until(lambda: demo.data()["beam"]["state"] == "done", clock, 1)
        demo.report(by_name(demo)[V2]["id"], None)

    assert tried == []
    assert list(here.iterdir()) == []
    assert list(temporary.iterdir()) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["given", "here", "temporary"]
    assert (given / "runs").is_dir()
