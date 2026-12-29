"""Tests for `memh.ui.runs.Runs`: the list of the runs, and the processes that it starts.

`memh run` is stood in for by the small program `FAKE`, which does what a run does with its folder:
it takes the lock, writes events and waits to be stopped, or ends with an error. One test starts the
real `memh run` with a configuration that is refused at once. `memh.ui.runs` is imported where it is
used, so that each test fails by itself while the module is missing.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml

from memh.config import RunConfig, load_config
from memh.events import EventLog
from memh.runlock import RunLock, is_running, stop_requested
from memh.schema import Answer, Judgment, Probe
from memh.store import DB_NAME, Attempt, ResultStore, RunMeta, UnitKey
from memh.timing import Timings
from memh.ui.backend import Refused

T0 = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
RAW, CUR = "folder-raw", "folder-curated"
FIELDS = {
    "id",
    "name",
    "state",
    "size",
    "benchmarks",
    "started",
    "took_s",
    "share",
    "best",
    "verdict",
    "problem",
    "can_resume",
}

# What stands for `memh run`. Its first argument is the folder that tells it what to do.
FAKE = r"""
import json, os, sys, time
from datetime import UTC, datetime
from pathlib import Path

control = Path(sys.argv[1])
args = sys.argv[2:]
told = json.loads((control / "told.json").read_text(encoding="utf-8"))
call = {
    "args": args,
    "pid": os.getpid(),
    "stdin": sys.stdin.read(),
    "own_session": None if sys.platform == "win32" else os.getsid(0) == os.getpid(),
}
half = control / f"call-{os.getpid()}.half"
half.write_text(json.dumps(call), encoding="utf-8")
half.replace(half.with_suffix(".json"))
ends = time.monotonic() + 30


def wait(done=lambda: False):
    while not done() and not (control / "quit").exists() and time.monotonic() < ends:
        time.sleep(0.02)


mode = told["mode"]
if mode == "fail":
    for stream, line in told["lines"]:
        out = sys.stderr if stream == "err" else sys.stdout
        print(line, file=out, flush=True)
    sys.exit(told["code"])
if mode == "hang":
    wait()
    sys.exit(0)

from memh.config import arm_name, load_config
from memh.events import EventLog
from memh.runlock import RunLock, stop_requested
from memh.runner import new_run_id

print("a line on stdout", flush=True)
print("a line on stderr", file=sys.stderr, flush=True)
config = load_config(Path(args[1]))
runs = Path(args[args.index("--runs-dir") + 1])
runs.mkdir(parents=True, exist_ok=True)


def fields(run_id, name, resumed):
    arms = [arm_name(arm) for arm in config.arms]
    instances = [
        {
            "benchmark": benchmark,
            "instance": f"{benchmark}-1",
            "protocol": "trust",
            "sources": 2,
            "probes": [[f"{benchmark}-p1", "temporal"]],
        }
        for benchmark in config.benchmarks
    ]
    return dict(
        run_id=run_id,
        run_name=name,
        resumed=resumed,
        judging=config.judging,
        repeats=1,
        concurrency=1,
        agent="agent-model",
        judge="judge-model",
        arms=arms,
        sizes={benchmark: "small" for benchmark in config.benchmarks},
        instances=instances,
        jobs=[[index, arm, False] for index in range(len(instances)) for arm in arms],
    )


# Another run, such as one from the command line, which begins in the meantime.
if told.get("decoy"):
    other = runs / "other-20990101T000000"
    other.mkdir()
    with EventLog(other) as log:
        log.write("run_started", **fields(other.name, "other", False))

if "--resume-run" in args:
    run_id = args[args.index("--resume-run") + 1]
    resumed = True
else:
    base = new_run_id(config.run_name, datetime.now(UTC))
    run_id, number, resumed = base, 1, False
    while (runs / run_id).exists():
        number += 1
        run_id = f"{base}-{number}"
    (runs / run_id).mkdir()

run_dir = runs / run_id
with RunLock(run_dir), EventLog(run_dir) as log:
    begin = time.monotonic()
    wait(lambda: time.monotonic() >= begin + told.get("delay", 0))
    log.write("run_started", **fields(run_id, config.run_name, resumed))
    if mode == "run":
        wait(lambda: stop_requested(run_dir))
    outcome = "stopped" if stop_requested(run_dir) else "finished"
    log.write("run_finished", outcome=outcome, errors=0, message=None)
"""


def alive(pid: int) -> bool:
    if sys.platform == "win32":  # there, signal 0 is Ctrl-C
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True)
        return str(pid).encode() in listed.stdout.split()
    with suppress(ChildProcessError):
        return os.waitpid(pid, os.WNOHANG)[0] == 0
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_until(condition: Callable[[], object], timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "it did not happen in time"
        time.sleep(0.02)


class Fake:
    """The program that stands for `memh run`, and what it was started with."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir()
        self.script = folder / "fake_run.py"
        self.script.write_text(FAKE, encoding="utf-8")
        self.told("run")

    @property
    def command(self) -> list[str]:
        return [sys.executable, str(self.script), str(self.folder)]

    def told(self, mode: str, **more: Any) -> None:
        content = json.dumps({"mode": mode, **more})
        (self.folder / "told.json").write_text(content, encoding="utf-8")

    def calls(self) -> list[dict[str, Any]]:
        found = sorted(self.folder.glob("call-*.json"), key=lambda path: path.stat().st_mtime_ns)
        return [json.loads(path.read_text(encoding="utf-8")) for path in found]

    def end(self) -> None:
        """End every process that was started."""
        (self.folder / "quit").touch()
        for call in self.calls():
            pid = call["pid"]
            deadline = time.monotonic() + 3
            while alive(pid) and time.monotonic() < deadline:
                time.sleep(0.02)
            if alive(pid):
                os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))


@pytest.fixture
def fake(tmp_path: Path) -> Iterator[Fake]:
    made = Fake(tmp_path / "fake")
    yield made
    made.end()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The databases that were opened while the test ran."""
    found: list[str] = []
    connect = duckdb.connect

    def spy(database: Any = ":memory:", *args: Any, **options: Any) -> Any:
        found.append(str(database))
        return connect(database, *args, **options)

    monkeypatch.setattr(duckdb, "connect", spy)
    return found


def opened_in(found: list[str], run_dir: Path) -> list[str]:
    return [path for path in found if run_dir.name in Path(path).parts]


def runs_of(root: Path, data: Path | None = None, **options: Any) -> Any:
    from memh.ui.runs import Runs

    return Runs(root, data or root.parent / "data", **options)


def make_config(
    name: str = "nightly",
    *,
    benchmarks: dict[str, dict[str, Any]] | None = None,
    external: list[str] | None = None,
    agent_url: str = "http://model.invalid/v1",
    key: str = "NONE",
) -> RunConfig:
    agent = {"base_url": agent_url, "model": "agent-model", "api_key_env": key}
    judge = {"base_url": "http://model.invalid/v1", "model": "judge-model"}
    arms: list[dict[str, Any]] = [
        {"type": "folder", "variant": "raw"},
        {"type": "folder", "variant": "curated"},
    ]
    arms += [
        {
            "type": "external",
            "name": one,
            "mcp": "http://memory.invalid/mcp",
            "control": "http://memory.invalid/control",
        }
        for one in external or []
    ]
    return RunConfig.model_validate(
        {
            "run_name": name,
            "models": {"agent": agent, "judge": judge},
            "arms": arms,
            "benchmarks": benchmarks or {"locomo": {}, "longmemeval": {}},
        }
    )


def instance(benchmark: str, probes: int = 2) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "instance": f"{benchmark}-1",
        "protocol": "trust",
        "sources": 4,
        "probes": [[f"{benchmark}-p{number}", "temporal"] for number in range(probes)],
    }


def write_events(
    run_dir: Path,
    *,
    name: str = "nightly",
    benchmarks: tuple[str, ...] = ("locomo", "longmemeval"),
    arms: tuple[str, ...] = (RAW, CUR),
    size: str | None = "small",
    answered: int = 0,
    outcome: str | None = "stopped",
    resumed: bool = False,
    errors: int = 0,
    judging: str = "after",
    at: datetime = T0,
) -> None:
    """A run of 2 probes for each benchmark, on each arm, `answered` of them already."""
    run_dir.mkdir(parents=True, exist_ok=True)
    seconds = iter(range(1000))
    with EventLog(run_dir, now=lambda: at + timedelta(seconds=next(seconds))) as log:
        log.write(
            "run_started",
            run_id=run_dir.name,
            run_name=name,
            resumed=resumed,
            judging=judging,
            repeats=1,
            concurrency=1,
            agent="agent-model",
            judge="judge-model",
            arms=list(arms),
            sizes=dict.fromkeys(benchmarks, size),
            instances=[instance(one) for one in benchmarks],
            jobs=[[index, arm, False] for index in range(len(benchmarks)) for arm in arms],
        )
        units = [
            (one, arm, f"{one}-p{number}")
            for one in benchmarks
            for arm in arms
            for number in range(2)
        ]
        for benchmark, arm, probe in units[:answered]:
            log.write(
                "answered",
                benchmark=benchmark,
                instance=f"{benchmark}-1",
                arm=arm,
                probe=probe,
                repeat=0,
                tokens=100,
                turns=2,
                seconds=1.0,
                error=False,
            )
        if outcome is not None:
            log.write("run_finished", outcome=outcome, errors=errors, message=None)


def write_store(
    run_dir: Path,
    config: RunConfig | None = None,
    *,
    correct: dict[str, dict[str, tuple[int, int]]] | None = None,
    verdicts: tuple[tuple[str, str], ...] = (),
    created_at: datetime = T0,
) -> None:
    """The results of a run. `correct` maps arm and benchmark to (correct, all) answers."""
    run_dir.mkdir(parents=True, exist_ok=True)
    config = config or make_config()
    with ResultStore(run_dir) as store:
        meta = RunMeta(run_id=run_dir.name, created_at=created_at, harness_version="0")
        store.begin_run(config, meta)
        of_benchmark: dict[str, int] = {name: 1 for name in config.benchmarks}
        for shares in (correct or {}).values():
            for benchmark, (_, number) in shares.items():
                of_benchmark[benchmark] = max(of_benchmark[benchmark], number)
        for benchmark, number in of_benchmark.items():
            probes = [
                Probe(
                    probe_id=f"{benchmark}-p{index}",
                    instance_id=f"{benchmark}-1",
                    question="Where is Ann?",
                    gold_answers=["Riga"],
                    answer_kind="short",
                    category="temporal",
                    trust_tags=[],
                )
                for index in range(number)
            ]
            store.add_instance(benchmark, f"{benchmark}-1", probes, {})
        for arm, shares in (correct or {}).items():
            for benchmark, (right, number) in shares.items():
                for index in range(number):
                    answer = Answer(status="answered", answer="Riga", confidence=0.5)
                    store.add_attempt(
                        Attempt(
                            probe_id=f"{benchmark}-p{index}",
                            instance_id=f"{benchmark}-1",
                            benchmark=benchmark,
                            arm=arm,
                            repeat=0,
                            seed=1,
                            answer=answer,
                        )
                    )
                    label = "correct" if index < right else "incorrect"
                    store.add_judgment(
                        UnitKey(f"{benchmark}-p{index}", arm, 0, -1),
                        "judge-model",
                        Judgment(label=label, rationale="because", method="llm"),
                    )
        store.set_verdicts([(arm, outcome, "{}") for arm, outcome in verdicts])


def later(path: Path, seconds: float = 10) -> None:
    """Give a file a time that differs for sure from the one it had."""
    moment = path.stat().st_mtime + seconds
    os.utime(path, (moment, moment))


@contextmanager
def locked(run_dir: Path) -> Iterator[None]:
    run_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(run_dir):
        yield


def listed(runs: Any) -> dict[str, dict[str, Any]]:
    found = runs.list()
    json.dumps(found, allow_nan=False)
    for one in found:
        assert set(one) == FIELDS
    return {one["id"]: one for one in found}


def of_live(root: Path, run_id: str) -> dict[str, Any]:
    from memh.ui.live import LiveRun

    live = LiveRun(root / run_id, Timings.load(root))
    live.refresh()
    state = live.state()
    assert state is not None
    run: dict[str, Any] = state["run"]
    return run


# The list


def test_without_a_runs_folder_there_is_nothing(root: Path) -> None:
    runs = runs_of(root)

    assert runs.list() == []
    assert runs.active() is None
    assert runs.newest() is None
    with pytest.raises(KeyError):
        runs.folder("nightly-20260301T120000")


def test_only_folders_of_runs_are_listed(root: Path) -> None:
    write_events(root / "a-20260301T120000")
    write_store(root / "b-20260301T120001")
    (root / "c-20260301T120002").mkdir()
    (root / "c-20260301T120002" / "run.lock").touch()
    for name in ("empty", "work"):
        (root / name).mkdir()
    (root / "notes").mkdir()
    (root / "notes" / "report.html").write_text("<p>", encoding="utf-8")
    write_events(root / ".ui")
    write_events(root / ".hidden-20260301T120000")
    (root / "timings.json").write_text("{}", encoding="utf-8")
    (root / "events.jsonl").write_text("", encoding="utf-8")

    found = listed(runs_of(root))

    assert set(found) == {"a-20260301T120000", "b-20260301T120001", "c-20260301T120002"}


@pytest.mark.parametrize("name", ["empty", ".ui", ".hidden", "", ".", "..", "a/b", "nothing"])
def test_what_is_no_run_has_no_folder(root: Path, name: str) -> None:
    write_events(root / ".hidden")
    write_events(root / ".ui")
    write_events(root / "a" / "b")
    write_events(root)  # the runs folder and the one above it are no runs of it
    (root / "empty").mkdir()

    with pytest.raises(KeyError) as caught:
        runs_of(root).folder(name)

    message = str(caught.value.args[0])
    assert message.startswith("There is no run ") and message.endswith(".") and name in message


def test_the_folder_of_a_run(root: Path) -> None:
    write_events(root / "a-20260301T120000")

    assert runs_of(root).folder("a-20260301T120000") == root / "a-20260301T120000"


def test_the_newest_run_comes_first(root: Path) -> None:
    write_events(root / "brain-20260303T090000")
    write_store(root / "alpha-20260301T230000")
    write_events(root / "charlie-20260302T100000")
    write_events(root / "delta-20261105T000000")
    # The times of the files say otherwise.
    later(root / "alpha-20260301T230000" / DB_NAME, 1000)

    ids = [one["id"] for one in runs_of(root).list()]

    assert ids == [
        "delta-20261105T000000",
        "brain-20260303T090000",
        "charlie-20260302T100000",
        "alpha-20260301T230000",
    ]


@pytest.mark.parametrize(
    ("outcome", "answered", "benchmarks", "size"),
    [
        ("finished", 8, ("locomo", "longmemeval"), "small"),
        ("stopped", 3, ("locomo",), "medium"),
        ("failed", 1, ("locomo", "longmemeval", "beam"), None),
        (None, 2, ("beam", "locomo"), "large"),
    ],
    ids=["finished", "stopped", "failed", "killed"],
)
def test_a_run_with_events_is_as_the_live_view_has_it(
    root: Path,
    outcome: str | None,
    answered: int,
    benchmarks: tuple[str, ...],
    size: str | None,
) -> None:
    run_id = "weekly-20260301T120000"
    write_events(
        root / run_id,
        name="weekly",
        benchmarks=benchmarks,
        size=size,
        answered=answered,
        outcome=outcome,
    )

    one = listed(runs_of(root))[run_id]

    live = of_live(root, run_id)
    assert one["name"] == "weekly"
    assert one["state"] == (outcome or "stopped")
    assert one["size"] == size
    assert one["benchmarks"] == len(benchmarks)
    assert one["started"] == live["started"] == T0.isoformat()
    assert one["took_s"] == live["elapsed_s"] > 0
    assert one["share"] == live["share"]
    assert (one["best"], one["verdict"], one["problem"]) == (None, None, None)


@pytest.mark.parametrize(
    ("benchmarks", "size", "report", "state"),
    [
        ({"locomo": {"size": "small"}}, "small", True, "finished"),
        ({"locomo": {"size": "large"}, "beam": {"size": "large"}}, "large", False, "stopped"),
        ({"locomo": {"size": "small"}, "beam": {"size": "full"}}, "mixed", True, "finished"),
        ({"locomo": {}, "beam": {}, "longmemeval": {}}, None, False, "stopped"),
    ],
    ids=["one size", "large", "mixed", "no size"],
)
def test_a_run_without_events_comes_from_the_store(
    root: Path,
    benchmarks: dict[str, dict[str, Any]],
    size: str | None,
    report: bool,
    state: str,
) -> None:
    run_dir = root / "old-20260105T083000"
    created = datetime(2026, 1, 5, 8, 30, 0, tzinfo=UTC)
    write_store(run_dir, make_config("an old one", benchmarks=benchmarks), created_at=created)
    if report:
        (run_dir / "report.html").write_text("<p>", encoding="utf-8")

    one = listed(runs_of(root))[run_dir.name]

    assert one["name"] == "an old one"
    assert one["state"] == state
    assert one["size"] == size
    assert one["benchmarks"] == len(benchmarks)
    started = datetime.fromisoformat(one["started"])
    if started.tzinfo is not None:
        started = started.astimezone(UTC)
    assert started.replace(tzinfo=None) == datetime(2026, 1, 5, 8, 30, 0)
    assert (one["took_s"], one["share"], one["problem"]) == (None, None, None)


# The mean over the benchmarks of the share of correct answers, and not the share of all answers:
# the first case has raw (1/4 + 2/2) / 2 = 0.625 and curated (3/4 + 0/2) / 2 = 0.375, both 3 of 6.
# The second has raw (0/2 + 1/5) / 2 = 0.1 and curated (1/2 + 4/5) / 2 = 0.65.
@pytest.mark.parametrize(
    ("correct", "best", "accuracy"),
    [
        (
            {
                RAW: {"locomo": (1, 4), "longmemeval": (2, 2)},
                CUR: {"locomo": (3, 4), "longmemeval": (0, 2)},
            },
            RAW,
            0.625,
        ),
        (
            {
                RAW: {"locomo": (0, 2), "longmemeval": (1, 5)},
                CUR: {"locomo": (1, 2), "longmemeval": (4, 5)},
            },
            CUR,
            0.65,
        ),
    ],
)
def test_the_best_arm_and_the_verdict_come_from_the_store(
    root: Path, correct: dict[str, Any], best: str, accuracy: float
) -> None:
    run_dir = root / "nightly-20260301T120000"
    config = make_config(external=["zed", "abc"])
    write_events(run_dir, outcome="finished")
    write_store(
        run_dir,
        config,
        correct=correct,
        verdicts=(("zed", "WITHHELD"), ("abc", "WIN")),
    )

    one = listed(runs_of(root))[run_dir.name]

    assert one["best"] == {"arm": best, "accuracy": pytest.approx(accuracy)}
    assert one["verdict"] == "WITHHELD"  # that of the first external arm of the configuration
    assert one["problem"] is None


def test_without_labels_there_is_no_best_arm_and_no_verdict(root: Path) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_events(run_dir)
    write_store(run_dir)

    one = listed(runs_of(root))[run_dir.name]

    assert (one["best"], one["verdict"], one["problem"]) == (None, None, None)


def test_the_database_of_a_running_run_is_never_opened(root: Path, opened: list[str]) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_events(run_dir, outcome=None, answered=2)
    write_store(run_dir, correct={RAW: {"locomo": (1, 1)}}, verdicts=(("abc", "WIN"),))
    runs = runs_of(root)
    opened.clear()
    with locked(run_dir):
        for _ in range(3):
            one = listed(runs)[run_dir.name]
            assert runs.active() == run_dir.name
            assert runs.newest() is None

    assert opened == []
    assert one["state"] == "running"
    assert (one["best"], one["verdict"], one["problem"]) == (None, None, None)
    assert one["name"] == "nightly"
    assert one["took_s"] >= 0
    assert 0 < one["share"] < 1


def test_a_run_that_has_just_begun_is_listed(root: Path, opened: list[str]) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir)
    (run_dir / "events.jsonl").touch()
    opened.clear()
    with locked(run_dir):
        runs = runs_of(root)

        assert run_dir.name in listed(runs)
        assert runs.active() == run_dir.name

    assert opened == []


def test_the_list_sees_that_a_run_starts_and_ends_without_a_change_of_its_files(
    root: Path,
) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_events(run_dir, outcome=None, answered=3)
    write_store(run_dir, correct={RAW: {"locomo": (1, 2)}})
    runs = runs_of(root)
    assert listed(runs)[run_dir.name]["state"] == "stopped"

    # A resumed run holds the lock while it loads its data, before its first event.
    with locked(run_dir):
        one = listed(runs)[run_dir.name]
        assert (one["state"], one["best"]) == ("running", None)

    one = listed(runs)[run_dir.name]
    assert one["state"] == "stopped"
    assert one["best"] == {"arm": RAW, "accuracy": pytest.approx(0.5)}


def test_what_a_store_gave_is_kept_until_it_changes(root: Path, opened: list[str]) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_events(run_dir, outcome="finished")
    write_store(run_dir, correct={RAW: {"locomo": (1, 4)}})
    old = root / "old-20260101T000000"
    write_store(old, correct={CUR: {"locomo": (1, 1)}})
    runs = runs_of(root)
    first = listed(runs)
    opened.clear()

    for _ in range(3):
        assert listed(runs) == first
    assert opened == []

    with ResultStore(run_dir) as store:
        for index in (1, 2):
            key = UnitKey(f"locomo-p{index}", RAW, 0, -1)
            judgment = Judgment(label="correct", rationale="now", method="llm")
            store.add_judgment(key, "judge-model", judgment)
    later(run_dir / DB_NAME)

    second = listed(runs)
    assert second[run_dir.name]["best"] == {"arm": RAW, "accuracy": pytest.approx(0.75)}
    assert second[old.name] == first[old.name]


def test_the_list_sees_new_events(root: Path) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_events(run_dir, outcome="stopped", answered=2)
    runs = runs_of(root)
    before = listed(runs)[run_dir.name]

    write_events(run_dir, outcome="finished", resumed=True, at=T0 + timedelta(hours=1))
    later(run_dir / "events.jsonl")

    after = listed(runs)[run_dir.name]
    assert (before["state"], after["state"]) == ("stopped", "finished")
    assert after["share"] == 1


@pytest.mark.parametrize(
    ("ends", "can"),
    [
        ([("stopped", 0)], True),
        ([("failed", 0)], True),
        ([("failed", 4)], True),
        ([(None, 0)], True),  # killed
        ([("finished", 0)], False),
        ([("finished", 1)], True),
        ([("finished", 7)], True),
        # The errors of the last end count.
        ([("finished", 3), ("finished", 0)], False),
        ([("finished", 0), ("finished", 2)], True),
        ([("finished", 0), (None, 0)], True),
    ],
)
def test_the_list_says_whether_a_run_can_be_resumed(
    root: Path, ends: list[tuple[str | None, int]], can: bool
) -> None:
    run_dir = root / "nightly-20260301T120000"
    for number, (outcome, errors) in enumerate(ends):
        write_events(
            run_dir,
            outcome=outcome,
            errors=errors,
            resumed=number > 0,
            at=T0 + timedelta(hours=number),
        )
    write_store(run_dir)
    runs = runs_of(root)

    for _ in range(2):
        assert listed(runs)[run_dir.name]["can_resume"] is can


@pytest.mark.parametrize(("report", "can"), [(False, True), (True, False)])
def test_whether_a_run_without_events_can_be_resumed(root: Path, report: bool, can: bool) -> None:
    run_dir = root / "old-20260105T083000"
    write_store(run_dir, correct={RAW: {"locomo": (1, 1)}})
    if report:
        (run_dir / "report.html").write_text("<p>", encoding="utf-8")

    assert listed(runs_of(root))[run_dir.name]["can_resume"] is can


@pytest.mark.parametrize(("outcome", "errors"), [(None, 0), ("stopped", 0), ("finished", 2)])
def test_a_run_that_goes_on_cannot_be_resumed(root: Path, outcome: str | None, errors: int) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_events(run_dir, outcome=outcome, errors=errors)
    write_store(run_dir)
    other = root / "other-20260228T120000"
    write_events(other)
    write_store(other)
    runs = runs_of(root)

    with locked(run_dir):
        found = listed(runs)

        assert found[run_dir.name]["can_resume"] is False
        # That another run is active says nothing about this one.
        assert found[other.name]["can_resume"] is True

    assert listed(runs)[run_dir.name]["can_resume"] is True


def attempts(run_dir: Path, *errors: str | None) -> None:
    """One attempt for each error, None for an attempt that succeeded."""
    with ResultStore(run_dir) as store:
        for number, error in enumerate(errors):
            store.add_attempt(
                Attempt(
                    probe_id=f"locomo-p{number}",
                    instance_id="locomo-1",
                    benchmark="locomo",
                    arm=RAW,
                    repeat=0,
                    seed=1,
                    error=error,
                )
            )


@pytest.mark.parametrize(
    ("errors", "dry"),
    [
        (("planned", "planned"), True),
        (("planned", None), False),
        (("planned", "RuntimeError: model down"), False),
        ((), True),
    ],
    ids=["planned only", "one answered", "one failed", "no attempt"],
)
def test_a_dry_run_is_known_by_its_attempts(
    fake: Fake, root: Path, errors: tuple[str | None, ...], dry: bool
) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir)
    attempts(run_dir, *errors)
    runs = runs_of(root, command=fake.command)

    one = listed(runs)[run_dir.name]

    assert (one["state"], one["problem"]) == ("stopped", None)
    assert one["can_resume"] is not dry
    assert runs.newest() == (None if dry else run_dir.name)
    if dry:
        with pytest.raises(Refused) as caught:
            runs.resume(run_dir.name)
        assert str(caught.value) == "This was only a dry run."
        assert fake.calls() == []


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs folders that cannot be read"
)
def test_folders_that_cannot_be_read_stop_nothing(fake: Fake, root: Path) -> None:
    good = root / "good-20260301T120000"
    write_events(good)
    write_store(good, correct={RAW: {"locomo": (1, 1)}})
    # Newer than the good one, so that whoever looks for the newest one meets them first.
    closed = root / "closed-20260309T000000"
    write_events(closed)
    write_store(closed)
    foreign = root / "lost+found"
    foreign.mkdir()
    unreadable = root / "half-20260201T000000"
    write_events(unreadable)
    runs = runs_of(root, command=fake.command)
    locked_away = [closed, foreign, unreadable / "events.jsonl"]
    modes = [path.stat().st_mode for path in locked_away]

    try:
        for path in locked_away:
            path.chmod(0)
        found = listed(runs)
        assert good.name in found and found[good.name]["problem"] is None
        assert foreign.name not in found
        assert closed.name not in found or found[closed.name]["problem"]
        assert found[unreadable.name]["problem"]
        assert runs.active() is None
        assert runs.newest() == good.name
        run_id = runs.start(make_config())
        assert runs.active() == run_id
    finally:
        for path, mode in zip(locked_away, modes, strict=True):
            path.chmod(mode)


def damaged_store(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / DB_NAME).write_bytes(b"this is no database" * 500)


def store_without_a_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    ResultStore(run_dir).close()


def store_with_a_broken_configuration(run_dir: Path) -> None:
    write_store(run_dir)
    broken = json.dumps(
        {
            "run_name": "x",
            "models": {"agent": {"base_url": "http://bob:sekret-pass@host.invalid/v1"}},
        }
    )
    connection = duckdb.connect(str(run_dir / DB_NAME))
    connection.execute("UPDATE runs SET config = ?", [broken])
    connection.close()


def events_without_their_fields(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    line = {"n": 1, "at": T0.isoformat(), "kind": "run_started"}
    (run_dir / "events.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")


def events_are_a_folder(run_dir: Path) -> None:
    (run_dir / "events.jsonl").mkdir(parents=True)


@pytest.mark.parametrize(
    "damage",
    [
        damaged_store,
        store_without_a_run,
        store_with_a_broken_configuration,
        events_without_their_fields,
        events_are_a_folder,
    ],
)
def test_a_folder_that_cannot_be_read_has_a_problem(
    root: Path, damage: Callable[[Path], None]
) -> None:
    damage(root / "broken-20260302T000000")
    write_events(root / "good-20260301T000000", outcome="finished")
    runs = runs_of(root)

    for _ in range(2):
        found = listed(runs)
        one = found["broken-20260302T000000"]
        problem = one.pop("problem")
        assert isinstance(problem, str) and problem and "\n" not in problem
        assert "sekret" not in problem and "bob:" not in problem
        assert one.pop("id") == one.pop("name") == "broken-20260302T000000"
        assert one.pop("can_resume") is False
        assert set(one.values()) == {None}
        assert found["good-20260301T000000"]["state"] == "finished"
        assert found["good-20260301T000000"]["problem"] is None


def only_noise(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "events.jsonl").write_bytes(b'not json\n[1, 2]\n\xff\xfe\n{"kind": "run_sta')


def half_a_store(run_dir: Path) -> None:
    write_store(run_dir)
    content = (run_dir / DB_NAME).read_bytes()
    (run_dir / DB_NAME).write_bytes(content[: len(content) // 2])


def events_and_a_damaged_store(run_dir: Path) -> None:
    write_events(run_dir)
    (run_dir / DB_NAME).write_bytes(b"rubbish" * 1000)


@pytest.mark.parametrize("damage", [only_noise, half_a_store, events_and_a_damaged_store])
@pytest.mark.parametrize("name", ["odd-20260302T000000", "a strange one; $(x)"])
def test_strange_and_half_written_folders_do_not_break_the_list(
    root: Path, damage: Callable[[Path], None], name: str
) -> None:
    damage(root / name)
    write_events(root / "good-20260301T000000", outcome="finished")
    runs = runs_of(root)

    found = listed(runs)

    assert set(found) == {name, "good-20260301T000000"}
    assert found["good-20260301T000000"]["state"] == "finished"
    assert runs.active() is None
    assert runs.folder(name) == root / name


def test_the_list_is_the_same_from_several_threads(root: Path) -> None:
    for number in range(4):
        run_dir = root / f"r-2026030{number + 1}T000000"
        write_events(run_dir, outcome="finished")
        write_store(run_dir, correct={RAW: {"locomo": (number, 4)}})
    runs = runs_of(root)
    start = threading.Barrier(8)
    results: list[Any] = []

    def ask() -> None:
        start.wait()
        results.append(runs.list())

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert len(results) == 8
    assert all(one == results[0] for one in results)
    assert [one["problem"] for one in results[0]] == [None] * 4
    assert [one["best"]["accuracy"] for one in results[0]] == [0.75, 0.5, 0.25, 0]


def test_the_active_run_is_the_newest_that_goes_on(root: Path) -> None:
    older, newer, last = (root / f"r-2026030{day}T000000" for day in (1, 2, 3))
    for run_dir in (older, newer, last):
        write_events(run_dir)
    runs = runs_of(root)
    assert runs.active() is None

    with locked(older):
        assert runs.active() == older.name
        with locked(newer):
            assert runs.active() == newer.name
        assert runs.active() == older.name
    assert runs.active() is None


def test_the_newest_run_with_results_that_does_not_go_on(root: Path) -> None:
    first, second, third = (root / f"r-2026030{day}T000000" for day in (1, 2, 3))
    write_store(first, correct={RAW: {"locomo": (1, 1)}})
    write_store(second, correct={RAW: {"locomo": (0, 1)}})
    write_events(third)  # without results
    runs = runs_of(root)

    assert runs.newest() == second.name
    with locked(second):
        assert runs.newest() == first.name
    assert runs.newest() == second.name


# Start


def parsed(args: list[str]) -> dict[str, list[str]]:
    """The values of each option of the arguments after `run <file>`."""
    found: dict[str, list[str]] = {}
    left = args[2:]
    while left:
        flag, equals, value = left.pop(0).partition("=")
        assert flag.startswith("--"), args
        found.setdefault(flag, [])
        if equals:
            found[flag].append(value)
        elif flag not in ("--report", "--no-judge"):
            found[flag].append(left.pop(0))
    return found


def events_of(run_dir: Path) -> list[dict[str, Any]]:
    content = (run_dir / "events.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in content.splitlines()]


def test_start_runs_memh_run_as_a_process_of_its_own(
    fake: Fake, root: Path, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    config = make_config()
    runs = runs_of(root, data, command=fake.command)
    fake.told("run", delay=0.4)

    run_id = runs.start(config)

    run_dir = root / run_id
    assert events_of(run_dir)[0]["kind"] == "run_started"  # it waited for that
    assert is_running(run_dir)
    assert runs.active() == run_id
    [call] = fake.calls()
    file = root / ".ui" / "nightly.yaml"
    args = call["args"]
    assert args[:3] == ["run", args[1], "--report"]
    assert (args[3], args[5], len(args)) == ("--data-dir", "--runs-dir", 7)
    assert Path(args[1]).resolve() == file.resolve()
    assert Path(args[4]).resolve() == data.resolve()
    assert Path(args[6]).resolve() == root.resolve()
    assert load_config(file) == config
    assert call["stdin"] == ""
    if sys.platform != "win32":
        assert call["own_session"] is True
    log = (root / ".ui" / "nightly.log").read_text(encoding="utf-8")
    assert "a line on stdout" in log and "a line on stderr" in log


def test_the_process_gets_no_input(fake: Fake, root: Path, tmp_path: Path) -> None:
    typed = tmp_path / "typed"
    typed.write_text("typed at the terminal\n", encoding="utf-8")
    runs = runs_of(root, command=fake.command)
    before = os.dup(0)
    try:
        with typed.open("rb") as file:
            os.dup2(file.fileno(), 0)
            runs.start(make_config())
    finally:
        os.dup2(before, 0)
        os.close(before)

    assert fake.calls()[0]["stdin"] == ""


def test_names_and_paths_are_never_read_by_a_shell(
    fake: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    # Windows allows no double quote in the name of a file.
    quote = "" if sys.platform == "win32" else '"'
    name = f"it's {quote}mine{quote}; $(touch pwned1) `touch pwned2` & co"
    base = tmp_path / f"a b; $(touch pwned3) '{quote}x"
    root, data = base / "my runs", base / "my data; touch pwned4"
    config = make_config(name)
    runs = runs_of(root, data, command=fake.command)

    run_id = runs.start(config)

    assert is_running(root / run_id)
    assert events_of(root / run_id)[0]["run_name"] == name
    [call] = fake.calls()
    args = call["args"]
    assert Path(args[1]).parent.resolve() == (root / ".ui").resolve()
    assert load_config(Path(args[1])) == config
    assert Path(args[4]).resolve() == data.resolve()
    assert Path(args[6]).resolve() == root.resolve()
    assert not [path for path in tmp_path.rglob("pwned*")]


def test_start_returns_a_run_that_is_over_already(fake: Fake, root: Path) -> None:
    fake.told("end")
    runs = runs_of(root, command=fake.command)

    run_id = runs.start(make_config())

    assert events_of(root / run_id)[0]["run_id"] == run_id


def test_start_returns_the_new_run_and_no_other(fake: Fake, root: Path) -> None:
    write_events(root / "nightly-20260301T120000", outcome="finished")
    fake.told("run", delay=0.5, decoy=True)
    runs = runs_of(root, command=fake.command)

    run_id = runs.start(make_config())

    assert run_id.startswith("nightly-") and run_id != "nightly-20260301T120000"
    assert events_of(root / run_id)[0]["run_id"] == run_id


@pytest.mark.parametrize(
    ("lines", "code", "said"),
    [
        (
            [
                ["err", "error: the first"],
                ["err", "something else"],
                ["err", "error: the data of BEAM is missing: run memh fetch-data"],
                ["err", "a line after it"],
            ],
            2,
            "the data of BEAM is missing: run memh fetch-data",
        ),
        ([["out", "one"], ["out", "two"], ["out", "it broke here"]], 1, "it broke here"),
        ([["out", "nothing to do"]], 0, "nothing to do"),
    ],
    ids=["the last error", "the last line", "no failure"],
)
def test_a_process_that_ends_before_the_run_says_why(
    fake: Fake, root: Path, lines: list[list[str]], code: int, said: str
) -> None:
    fake.told("fail", lines=lines, code=code)
    runs = runs_of(root, command=fake.command)

    with pytest.raises(Refused) as caught:
        runs.start(make_config())

    assert str(caught.value) == said
    assert runs.active() is None


def test_a_second_attempt_after_a_failed_one_gives_its_own_error(fake: Fake, root: Path) -> None:
    runs = runs_of(root, command=fake.command)
    for said in ("the first problem", "another problem"):
        fake.told("fail", lines=[["err", f"error: {said}"]], code=2)

        with pytest.raises(Refused) as caught:
            runs.start(make_config())

        assert str(caught.value) == said

    fake.told("run")
    run_id = runs.start(make_config())
    assert is_running(root / run_id)


def test_a_run_that_does_not_start_in_time_is_refused(fake: Fake, root: Path) -> None:
    fake.told("hang")
    runs = runs_of(root, command=fake.command, patience_s=0.5)

    with pytest.raises(Refused) as caught:
        runs.start(make_config())

    message = str(caught.value)
    assert message.startswith("The run did not start in time. See ")
    assert message.endswith("nightly.log.")


def once_free(act: Callable[[], Any]) -> Any:
    """What `act` gives as soon as it is not refused: an ended process takes a moment to be seen."""
    deadline = time.monotonic() + 5
    while True:
        try:
            return act()
        except Refused:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


@pytest.mark.parametrize("then", ["start", "resume"])
def test_a_process_that_has_not_begun_its_run_keeps_others_waiting(
    fake: Fake, root: Path, monkeypatch: pytest.MonkeyPatch, then: str
) -> None:
    old = root / "nightly-20260101T000000"
    write_store(old)
    write_events(old)
    fake.told("hang")
    runs = runs_of(root, command=fake.command, patience_s=0.5)
    with pytest.raises(Refused):
        runs.start(make_config())
    # A busy machine may not have got it going yet; it must have read that it hangs.
    wait_until(lambda: fake.calls())
    [first] = fake.calls()
    # Only the hanging one is to be given up on: how fast the next one begins does not matter.
    monkeypatch.setattr(runs, "_patience_s", 30.0)

    fake.told("run")
    with pytest.raises(Refused):
        runs.start(make_config())
    with pytest.raises(Refused):
        runs.resume(old.name)
    assert len(fake.calls()) == 1

    os.kill(first["pid"], getattr(signal, "SIGKILL", signal.SIGTERM))
    wait_until(lambda: not alive(first["pid"]))

    if then == "start":
        run_id = once_free(lambda: runs.start(make_config()))
    else:
        once_free(lambda: runs.resume(old.name))
        run_id = old.name
    assert is_running(root / run_id)
    assert len(fake.calls()) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has other rights")
@pytest.mark.parametrize("existing", [None, 0o644, 0o666])
def test_the_files_for_a_run_are_for_their_owner_alone(
    fake: Fake, root: Path, existing: int | None
) -> None:
    files = [root / ".ui" / "nightly.yaml", root / ".ui" / "nightly.log"]
    if existing is not None:
        files[0].parent.mkdir(parents=True)
        for path in files:
            path.write_text("from before\n", encoding="utf-8")
            path.chmod(existing)
    runs = runs_of(root, command=fake.command)
    before = os.umask(0)
    try:
        runs.start(make_config())
    finally:
        os.umask(before)

    assert [oct(path.stat().st_mode & 0o777) for path in files] == ["0o600", "0o600"]
    assert load_config(files[0]) == make_config()
    assert "from before" not in files[0].read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("judgings", "no_judge"),
    [
        (["off"], True),
        (["after"], False),
        (["during"], False),
        # The last start counts.
        (["after", "off"], True),
        (["off", "during"], False),
    ],
)
def test_resume_keeps_that_nothing_is_judged(
    fake: Fake, root: Path, judgings: list[str], no_judge: bool
) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir)
    for number, judging in enumerate(judgings):
        write_events(run_dir, judging=judging, resumed=number > 0, at=T0 + timedelta(hours=number))
    runs = runs_of(root, command=fake.command)

    runs.resume(run_dir.name)

    [call] = fake.calls()
    assert ("--no-judge" in call["args"]) is no_judge


def test_a_run_that_is_too_slow_to_start_goes_on(fake: Fake, root: Path) -> None:
    fake.told("run", delay=20)
    runs = runs_of(root, command=fake.command, patience_s=0.5)

    with pytest.raises(Refused):
        runs.start(make_config())

    # On a busy machine it gets going only after it was given up on.
    wait_until(lambda: fake.calls() and runs.active())
    [call] = fake.calls()
    assert alive(call["pid"])
    run_id = runs.active()
    assert run_id is not None and run_id.startswith("nightly-")
    assert listed(runs)[run_id]["state"] == "running"


def test_no_second_run_is_started(fake: Fake, root: Path) -> None:
    runs = runs_of(root, command=fake.command)
    run_id = runs.start(make_config())

    for name in ("nightly", "another"):
        with pytest.raises(Refused):
            runs.start(make_config(name))

    assert len(fake.calls()) == 1
    assert runs.active() == run_id


def test_no_run_is_started_beside_one_of_the_command_line(fake: Fake, root: Path) -> None:
    write_events(root / "nightly-20260301T120000", outcome=None)
    runs = runs_of(root, command=fake.command)

    with locked(root / "nightly-20260301T120000"), pytest.raises(Refused):
        runs.start(make_config("another"))

    assert fake.calls() == []


def under(folder: Path) -> list[str]:
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))


def test_the_files_of_a_run_are_named_as_its_folder_is(fake: Fake, root: Path) -> None:
    config = make_config("a/b c")
    runs = runs_of(root, command=fake.command)

    run_id = runs.start(config)

    assert run_id.startswith("a-b-c-")
    assert under(root / ".ui") == ["a-b-c.log", "a-b-c.yaml"]
    # The name itself stays as it was given.
    assert load_config(root / ".ui" / "a-b-c.yaml") == config


def test_no_name_leads_out_of_the_folder_for_the_files(
    fake: Fake, root: Path, tmp_path: Path
) -> None:
    fake.told("fail", lines=[["err", "error: no"]], code=2)

    with pytest.raises(Refused):
        runs_of(root, command=fake.command).start(make_config("../../x"))

    assert under(root) == [".ui", ".ui/..-..-x.log", ".ui/..-..-x.yaml"]
    assert not list(tmp_path.glob("x.*"))


STARTER = """
import sys
from pathlib import Path
from memh.config import load_config
from memh.ui.runs import Runs

config, runs_root, *command = sys.argv[1:]
runs = Runs(Path(runs_root), Path(runs_root).parent / "data", command=command)
print(runs.start(load_config(Path(config))))
"""


def test_the_run_goes_on_when_who_started_it_ends(fake: Fake, root: Path, tmp_path: Path) -> None:
    config = tmp_path / "run.yaml"
    values = make_config().model_dump(mode="json", exclude_unset=True)
    config.write_text(yaml.safe_dump(values), encoding="utf-8")

    starter = subprocess.run(
        [sys.executable, "-c", STARTER, str(config), str(root), *fake.command],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert starter.returncode == 0, starter.stderr
    run_dir = root / starter.stdout.strip().splitlines()[-1]
    assert is_running(run_dir)
    assert events_of(run_dir)[-1]["kind"] == "run_started"


def test_the_real_memh_run_says_why_it_does_not_start(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MEMH_T1111_NO_SUCH_KEY", raising=False)
    runs = runs_of(root)

    with pytest.raises(Refused) as caught:
        runs.start(make_config(key="MEMH_T1111_NO_SUCH_KEY"))

    message = str(caught.value)
    assert "MEMH_T1111_NO_SUCH_KEY" in message
    assert not message.startswith("error:") and "\n" not in message
    assert runs.list() == []


# Stop


def test_stop_asks_the_run_to_stop(fake: Fake, root: Path) -> None:
    runs = runs_of(root, command=fake.command)
    run_id = runs.start(make_config())

    runs.stop(run_id)

    wait_until(lambda: not is_running(root / run_id))
    assert events_of(root / run_id)[-1]["outcome"] == "stopped"
    assert listed(runs)[run_id]["state"] == "stopped"


def test_stop_of_a_run_of_the_command_line(root: Path) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_events(run_dir, outcome=None)

    with locked(run_dir):
        runs_of(root).stop(run_dir.name)

        assert stop_requested(run_dir)


@pytest.mark.parametrize("outcome", ["stopped", "finished", None])
def test_a_run_that_does_not_go_on_cannot_be_stopped(root: Path, outcome: str | None) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_events(run_dir, outcome=outcome)

    with pytest.raises(Refused) as caught:
        runs_of(root).stop(run_dir.name)

    assert str(caught.value) == "This run is not going on."
    assert not stop_requested(run_dir)


def test_an_unknown_run_can_be_neither_stopped_nor_resumed(fake: Fake, root: Path) -> None:
    write_events(root / "nightly-20260301T120000")
    runs = runs_of(root, command=fake.command)

    for act in (runs.stop, runs.resume):
        with pytest.raises(KeyError):
            act("nightly-20990101T000000")

    assert fake.calls() == []


# Resume


def chosen(call: dict[str, Any], flag: str) -> set[str]:
    return set(parsed(call["args"]).get(flag, []))


@pytest.mark.parametrize(
    ("benchmarks", "arms"),
    [(("locomo",), (CUR,)), (("longmemeval", "beam"), (RAW, CUR))],
)
def test_resume_goes_on_with_what_was_chosen_last(
    fake: Fake, root: Path, tmp_path: Path, benchmarks: tuple[str, ...], arms: tuple[str, ...]
) -> None:
    config = make_config(benchmarks={"locomo": {}, "longmemeval": {}, "beam": {}})
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir, config)
    write_events(run_dir, benchmarks=("locomo", "longmemeval", "beam"), outcome="stopped")
    write_events(run_dir, benchmarks=benchmarks, arms=arms, outcome="failed", resumed=True)
    fake.told("run", delay=0.5)
    data = tmp_path / "data"
    runs = runs_of(root, data, command=fake.command)

    runs.resume(run_dir.name)

    # It waited for the start of this time, and not of those before.
    starts = [event for event in events_of(run_dir) if event["kind"] == "run_started"]
    assert len(starts) == 3
    assert is_running(run_dir)
    [call] = fake.calls()
    args, options = call["args"], parsed(call["args"])
    assert args[0] == "run"
    assert load_config(Path(args[1])) == config
    assert Path(args[1]).parent.resolve() == (root / ".ui").resolve()
    assert options["--resume-run"] == [run_dir.name]
    assert "--report" in options
    assert "--resume" not in options
    assert chosen(call, "--only") == set(benchmarks)
    assert chosen(call, "--arm") == set(arms)
    assert Path(options["--data-dir"][0]).resolve() == data.resolve()
    assert Path(options["--runs-dir"][0]).resolve() == root.resolve()
    if sys.platform != "win32":
        assert call["own_session"] is True
    assert call["stdin"] == ""


def test_resume_of_a_run_without_events_takes_everything(fake: Fake, root: Path) -> None:
    config = make_config(benchmarks={"locomo": {}, "beam": {}})
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir, config, correct={RAW: {"locomo": (1, 1)}})
    runs = runs_of(root, command=fake.command)

    runs.resume(run_dir.name)

    [call] = fake.calls()
    assert load_config(Path(call["args"][1])) == config
    assert chosen(call, "--only") in (set(), {"locomo", "beam"})
    assert chosen(call, "--arm") in (set(), {RAW, CUR})
    assert events_of(run_dir)[0]["kind"] == "run_started"


def test_resume_says_why_the_process_ended(fake: Fake, root: Path) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir)
    write_events(run_dir)
    fake.told("fail", lines=[["err", "error: the data has changed"]], code=2)
    runs = runs_of(root, command=fake.command)

    with pytest.raises(Refused) as caught:
        runs.resume(run_dir.name)

    assert str(caught.value) == "the data has changed"


def test_resume_does_not_take_an_old_start_for_the_new_one(fake: Fake, root: Path) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir)
    write_events(run_dir)
    fake.told("hang")
    runs = runs_of(root, command=fake.command, patience_s=0.5)

    with pytest.raises(Refused) as caught:
        runs.resume(run_dir.name)

    assert str(caught.value).startswith("The run did not start in time. See ")


@pytest.mark.parametrize("with_events", [True, False])
def test_a_finished_run_is_not_resumed(fake: Fake, root: Path, with_events: bool) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir)
    if with_events:
        write_events(run_dir, outcome="finished")
    else:
        (run_dir / "report.html").write_text("<p>", encoding="utf-8")

    with pytest.raises(Refused):
        runs_of(root, command=fake.command).resume(run_dir.name)

    assert fake.calls() == []


@pytest.mark.parametrize("errors", [1, 5])
def test_a_finished_run_with_errors_is_resumed(fake: Fake, root: Path, errors: int) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir)
    write_events(run_dir, outcome="finished", errors=errors)
    runs = runs_of(root, command=fake.command)

    runs.resume(run_dir.name)

    [call] = fake.calls()
    assert parsed(call["args"])["--resume-run"] == [run_dir.name]
    starts = [event for event in events_of(run_dir) if event["kind"] == "run_started"]
    assert len(starts) == 2


def test_a_run_whose_errors_are_gone_is_not_resumed(fake: Fake, root: Path) -> None:
    run_dir = root / "nightly-20260301T120000"
    write_store(run_dir)
    write_events(run_dir, outcome="finished", errors=3)
    write_events(run_dir, outcome="finished", resumed=True, at=T0 + timedelta(hours=1))

    with pytest.raises(Refused):
        runs_of(root, command=fake.command).resume(run_dir.name)

    assert fake.calls() == []


@pytest.mark.parametrize("which", ["this one", "another"])
def test_nothing_is_resumed_while_a_run_is_active(fake: Fake, root: Path, which: str) -> None:
    run_dir = root / "nightly-20260301T120000"
    other = root / "nightly-20260302T120000"
    for one in (run_dir, other):
        write_store(one)
        write_events(one)
    busy = run_dir if which == "this one" else other

    with locked(busy), pytest.raises(Refused):
        runs_of(root, command=fake.command).resume(run_dir.name)

    assert fake.calls() == []
