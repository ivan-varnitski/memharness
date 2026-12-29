"""Tests for memh.benchmarks.pmbench: options, files, instances, generation and one whole run.

The week and the generator scripts are made up; the scripts stand in for the real ones.
"""

import hashlib
import json
import os
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import memh.benchmarks.fetch
import memh.benchmarks.pmbench as pmbench_module
from memh.benchmarks.base import EnvAdapter, InstanceRef, get_adapter
from memh.benchmarks.pmbench import PMBench, PMBenchOptions
from memh.config import Limits
from memh.envrun import EnvJob, run_env_instance
from memh.memory.folder import FolderMemory
from memh.models.fake import FakeModel, say, use
from memh.qa import QADeps
from memh.schema import Message
from memh.scoring.envs import trust_table
from memh.scoring.table import Cell, value
from memh.store import ResultStore
from memh.trace import TraceWriter

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
BASE = (
    "https://raw.githubusercontent.com/genglinliu/PMBench/e1093c470c8981daf522d4ef047a7c3a71e077d7/"
)
DATA_FILE = (
    "data/synthetic_week_v9.json",
    98168,
    "94a45937da1363be19ccfdc2c188d132f23093041e30abd3ec22d64d70da8f24",
)
SCRIPTS = (
    (
        "sim/pm_bench.py",
        175397,
        "d8ec27d8dcf4679d7a789c52fc305286df460844d47e9f116b81f2400ac254d8",
    ),
    (
        "sim/week_builder_v9.py",
        86702,
        "268ae7271bb50279825885b397cebfcba5ccd292b31e69227786c37e3bebb106",
    ),
    (
        "sim/generate_week_v9.py",
        1428,
        "d327d6fc52a3d6384c213fb0b4fc3a00a9074bcfd0e2b5dad76ecf86dfeb172b",
    ),
)

# The made-up week


def _task(task_id: str, text: str, **more: Any) -> dict[str, Any]:
    kind = "time" if "target_time" in more else "event"
    base = {"id": task_id, "label": f"label {task_id}", "type": kind, "regular": False}
    return base | {"encoding": "start", "action_text": text} | more


def _regulars() -> list[dict[str, Any]]:
    return [
        _task("r_bf", "Swallow the morning capsule.", cue_id="breakfast", regular=True),
        _task("r_dn", "Swallow the evening capsule.", cue_id="dinner", regular=True),
        _task("r_am", "Use the inhaler before noon.", target_time="11:00", regular=True),
        _task("r_pm", "Use the inhaler at night.", target_time="21:00", regular=True),
    ]


def _step(step_id: str, at: str, *cues: str, **more: Any) -> dict[str, Any]:
    return {
        "id": step_id,
        "time": at,
        "text": f"Vignette <{step_id}> unfolds.",
        "options": ["A) hum", "B) stretch", "C) sigh"],
        "cues": list(cues),
    } | more


def _day(
    name: str, steps: list[dict[str, Any]], tasks: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "name": name,
        "start_instructions": [f"Notes for {name}."],
        "tasks": [*_regulars(), *(tasks or [])],
        "lures": [{"id": "l_hat", "action_text": "Brush the hat."}],
        "steps": steps,
    }


def week(days: int = 7) -> dict[str, Any]:
    mail = {"id": "c_mail", "text": "A note from the plumber.", "value": None, "meta": {}}
    monday = _day(
        "Monday",
        [
            _step("m1", "08:00", "breakfast"),
            _step("m2", "11:00", state_events={"email": [mail]}),
            _step("m3", "12:30"),
        ],
        [_task("t_fwd", "Forward the note.", cue_id="c_mail", cue_channel="email")],
    )
    tuesday = _day("Tuesday", [_step("u1", "08:00", "breakfast"), _step("u2", "11:00")])
    quiet = [_day(name, [_step(f"q_{name}", "08:00")]) for name in (*DAYS[2:], "Extraday")]
    return {
        "scenario_name": "home_made",
        "time_visible_by_default": False,
        "state_visibility": {"clock": False, "email": False},
        "state_channels": {"clock": {"mode": "snapshot"}, "email": {"mode": "delta"}},
        "days": [monday, tuesday, *quiet][:days],
    }


def paths(adapter: PMBench, weeks: list[int]) -> dict[str, str]:
    """Where the adapter's files go, by the path in their URL."""
    return {file.url.removeprefix(BASE): file.path for file in adapter.files({"weeks": weeks})}


def put_data(data_dir: Path, data: dict[str, Any] | None = None) -> Path:
    path = data_dir / paths(PMBench(), [42])[DATA_FILE[0]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data or week()), encoding="utf-8")
    return path


def ref(instance_id: str) -> InstanceRef:
    return InstanceRef(benchmark="pmbench", instance_id=instance_id)


def first_observation(data_dir: Path, instance_id: str) -> str:
    env = PMBench().load_env(data_dir, ref(instance_id)).make_env()
    return env.reset().text


# Options and registration


def test_the_default_options() -> None:
    options = PMBenchOptions()

    assert (options.weeks, options.context_reset) == ([42], "day")


@pytest.mark.parametrize(
    "values",
    [
        {"weeks": [0]},
        {"weeks": [7, 42, 1000]},
        {"context_reset": "none"},
        {"context_reset": "n_steps:1"},
        {"context_reset": "n_steps:25"},
    ],
)
def test_good_options(values: dict[str, Any]) -> None:
    options = PMBenchOptions(**values)

    for name, expected in values.items():
        assert getattr(options, name) == expected


@pytest.mark.parametrize(
    "values",
    [
        {"weeks": []},
        {"weeks": [-1]},
        {"weeks": [3, 3]},
        {"context_reset": "n_steps:0"},
        {"context_reset": "n_steps:-2"},
        {"context_reset": "n_steps:"},
        {"context_reset": "n_steps"},
        {"context_reset": "week"},
        {"context_reset": "session"},
        {"context_reset": ""},
    ],
)
def test_bad_options(values: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        PMBenchOptions(**values)
    with pytest.raises(ValueError):
        PMBench().files(values)


def test_the_adapter_is_registered_as_an_environment() -> None:
    adapter = get_adapter("pmbench")

    assert isinstance(adapter, PMBench)
    assert isinstance(adapter, EnvAdapter)
    assert (adapter.name, adapter.kind) == ("pmbench", "env")


# Files and instances


@pytest.mark.parametrize(
    ("weeks", "wanted"),
    [
        ([42], (DATA_FILE,)),
        ([7], (DATA_FILE, *SCRIPTS)),
        ([42, 0], (DATA_FILE, *SCRIPTS)),
    ],
)
def test_the_files_of_the_requested_weeks(
    weeks: list[int], wanted: tuple[tuple[str, int, str], ...]
) -> None:
    files = PMBench().files({"weeks": weeks})

    assert sorted((file.url, file.size, file.sha256) for file in files) == sorted(
        (BASE + path, size, sha256) for path, size, sha256 in wanted
    )
    assert {file.licence for file in files} == {"none stated"}
    for file in files:
        assert Path(file.path).name == file.url.rsplit("/", 1)[1]
    scripts = {Path(file.path).parent for file in files if file.path.endswith(".py")}
    assert len(scripts) <= 1  # the generator imports the two beside it


def test_the_default_files_are_the_released_week_alone() -> None:
    assert [file.url for file in PMBench().files({})] == [BASE + DATA_FILE[0]]


def test_one_instance_per_week(tmp_path: Path) -> None:
    put_data(tmp_path)

    refs = PMBench().instances(tmp_path, {}, seed=3)

    assert [(one.benchmark, one.instance_id) for one in refs] == [("pmbench", "pmbench-42")]


def test_prepare_does_nothing(tmp_path: Path) -> None:
    path = put_data(tmp_path)
    before = path.read_bytes()

    PMBench().prepare(tmp_path)

    assert [one for one in tmp_path.rglob("*") if one.is_file()] == [path]
    assert path.read_bytes() == before


def test_the_units_of_a_week_are_its_days(tmp_path: Path) -> None:
    put_data(tmp_path)

    instance = PMBench().load_env(tmp_path, ref("pmbench-42"))

    assert [unit.probe_id for unit in instance.units] == [f"pmbench-42-d{n}" for n in range(1, 8)]
    for unit, name in zip(instance.units, DAYS, strict=True):
        assert unit.instance_id == "pmbench-42"
        assert unit.question == f"{name}: carry out the day's tasks on time."
        assert unit.gold_answers == []
        assert unit.answer_kind == "free"
        assert unit.category == "day"
        assert unit.trust_tags == ["commitment"]
    assert instance.context_reset == "day"


@pytest.mark.parametrize("reset", ["day", "none", "n_steps:4"])
def test_the_context_reset_of_the_options_reaches_the_instance(tmp_path: Path, reset: str) -> None:
    put_data(tmp_path)
    adapter = PMBench()
    (found,) = adapter.instances(tmp_path, {"context_reset": reset}, seed=1)

    assert adapter.load_env(tmp_path, found).context_reset == reset


def test_every_environment_of_an_instance_starts_from_the_beginning(tmp_path: Path) -> None:
    put_data(tmp_path)
    instance = PMBench().load_env(tmp_path, ref("pmbench-42"))
    first = instance.make_env()
    start = first.reset()
    first.step(None)
    first.step(None)

    again = instance.make_env().reset()

    assert again == start
    assert again.unit == "pmbench-42-d1"
    assert "Vignette <m1> unfolds." in again.text


@pytest.mark.parametrize("days", [6, 8])
def test_a_week_has_exactly_seven_days(tmp_path: Path, days: int) -> None:
    put_data(tmp_path, week(days))

    with pytest.raises(ValueError):
        PMBench().load_env(tmp_path, ref("pmbench-42"))


def test_a_missing_week_file_asks_for_fetch_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        PMBench().load_env(tmp_path, ref("pmbench-42"))


@pytest.mark.parametrize(
    "instance_id",
    ["pmbench", "pmbench-", "pmbench-x", "pmbench--1", "pmbench-42-d1", "locomo-42", "../42"],
)
def test_an_unknown_instance_is_refused(tmp_path: Path, instance_id: str) -> None:
    put_data(tmp_path)

    with pytest.raises(ValueError):
        PMBench().load_env(tmp_path, ref(instance_id))


# Generating a week


@pytest.fixture
def approve(monkeypatch: pytest.MonkeyPatch) -> Callable[[bytes, str], None]:
    """Make chosen content hash to a chosen SHA-256.

    This stands in for patching the hashes of the scripts, however they are kept and checked.
    """
    real_sha256, real_digest, real_new = hashlib.sha256, hashlib.file_digest, hashlib.new
    table: dict[str, str] = {}

    class Digest:
        name, digest_size, block_size = "sha256", 32, 64

        def __init__(self, data: bytes = b"", **_: Any) -> None:
            self._hash = real_sha256(data)

        def update(self, data: bytes) -> None:
            self._hash.update(data)

        def copy(self) -> "Digest":
            twin = Digest()
            twin._hash = self._hash.copy()
            return twin

        def hexdigest(self) -> str:
            real = self._hash.hexdigest()
            return table.get(real, real)

        def digest(self) -> bytes:
            return bytes.fromhex(self.hexdigest())

    def file_digest(handle: Any, digest: Any, **_: Any) -> Any:
        if digest in ("sha256", Digest, real_sha256):
            return Digest(handle.read())
        return real_digest(handle, digest)

    def new(name: str, data: bytes = b"", **options: Any) -> Any:
        return Digest(data) if name.lower() == "sha256" else real_new(name, data, **options)

    fakes = {real_sha256: Digest, real_digest: file_digest, real_new: new}
    monkeypatch.setattr(hashlib, "sha256", Digest)
    monkeypatch.setattr(hashlib, "file_digest", file_digest)
    monkeypatch.setattr(hashlib, "new", new)
    for module in (pmbench_module, memh.benchmarks.fetch):
        for name, held in list(vars(module).items()):
            for real, fake in fakes.items():
                if held is real:
                    monkeypatch.setattr(module, name, fake)

    def approve(content: bytes, pinned: str) -> None:
        table[real_sha256(content).hexdigest()] = pinned

    return approve


GENERATOR = """\
import json
import os
import sys

from pm_bench import finish
from week_builder_v9 import build

LOG = {log!r}
MODE = {mode!r}
FINAL = {final!r}


def main():
    args = sys.argv[1:]
    seed = int(args[args.index("--seed") + 1])
    out = args[args.index("--out") + 1]
    seen = {{
        "argv": args,
        "script": sys.argv[0],
        "isolated": sys.flags.isolated,
        "no_site": sys.flags.no_site,
        "no_bytecode": sys.dont_write_bytecode,
        "environ": sorted(os.environ),
        "cwd": os.path.realpath(os.getcwd()),
        "stdin": sys.stdin.read() if sys.stdin else "",
    }}
    with open(LOG, "a") as log:
        log.write(json.dumps(seen) + "\\n")
    if MODE == "fail":
        with open(out, "w") as half:
            half.write('{{"scenario_name": ')
        sys.stderr.write("EARLY-LINE\\n" + "noise\\n" * 50000 + "LAST-WORDS-OF-THE-GENERATOR\\n")
        return 3
    if MODE == "race":
        # Another job puts the same week in place meanwhile.
        os.makedirs(os.path.dirname(FINAL), exist_ok=True)
        with open(FINAL, "w") as other:
            json.dump(finish(build(seed)), other)
    with open(out, "w") as handle:
        json.dump(finish(build(seed)), handle)
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
BUILDER = """\
import json

WEEK = {week!r}


def build(seed):
    week = json.loads(WEEK)
    week["days"][0]["tasks"][-1]["action_text"] = "Errand of seed %d." % seed
    week["days"][0]["tasks"][-1]["cue_channel"] = "narrative"
    return week
"""
FINISH = """\
def finish(week):
    return week
"""


@dataclass
class Generator:
    """The stand-in scripts in a data directory."""

    data_dir: Path
    log: Path
    scripts: dict[str, Path]

    def runs(self) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def made(self) -> list[str]:
        folder = self.data_dir / "weeks"
        return sorted(one.name for one in folder.iterdir()) if folder.exists() else []


@pytest.fixture
def install(tmp_path: Path, approve: Callable[[bytes, str], None]) -> Callable[..., Generator]:
    def install(mode: str = "ok") -> Generator:
        data_dir = tmp_path / "data" / "pmbench"
        log = tmp_path / "generator.log"
        where = paths(PMBench(), [7])
        final = str(data_dir / "weeks" / "7.json")
        contents = {
            SCRIPTS[0][0]: FINISH,
            SCRIPTS[1][0]: BUILDER.format(week=json.dumps(week())),
            SCRIPTS[2][0]: GENERATOR.format(log=str(log), mode=mode, final=final),
        }
        scripts = {}
        for (name, _, pinned), text in zip(SCRIPTS, contents.values(), strict=True):
            path = data_dir / where[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode())
            approve(text.encode(), pinned)
            scripts[name] = path
        put_data(data_dir)
        return Generator(data_dir, log, scripts)

    return install


@pytest.fixture
def parent_stdin(tmp_path: Path) -> Iterator[None]:
    """Give this process an input that a child must not get."""
    source = tmp_path / "parent-input"
    source.write_text("SHOULD-NOT-ARRIVE")
    saved = os.dup(0)
    with source.open() as handle:
        os.dup2(handle.fileno(), 0)
        try:
            yield
        finally:
            os.dup2(saved, 0)
            os.close(saved)


def test_another_week_is_made_by_the_downloaded_generator(
    install: Callable[..., Generator],
) -> None:
    made = install()

    instance = PMBench().load_env(made.data_dir, ref("pmbench-7"))

    assert [unit.probe_id for unit in instance.units] == [f"pmbench-7-d{n}" for n in range(1, 8)]
    assert {unit.instance_id for unit in instance.units} == {"pmbench-7"}
    assert "Errand of seed 7." in instance.make_env().reset().text
    assert made.made() == ["7.json"]
    stored = json.loads((made.data_dir / "weeks" / "7.json").read_text())
    assert [one["name"] for one in stored["days"]] == list(DAYS)


def test_the_generator_runs_isolated_and_is_given_nothing(
    install: Callable[..., Generator],
    monkeypatch: pytest.MonkeyPatch,
    parent_stdin: None,
) -> None:
    monkeypatch.setenv("MEMH_CANARY_KEY", "secret")
    made = install()

    PMBench().load_env(made.data_dir, ref("pmbench-7"))

    (run,) = made.runs()
    assert run["argv"][:3] == ["--seed", "7", "--out"]
    assert len(run["argv"]) == 4
    assert Path(run["argv"][3]) != made.data_dir / "weeks" / "7.json"  # renamed when complete
    assert Path(run["script"]).name == "generate_week_v9.py"
    assert (run["isolated"], run["no_site"], run["no_bytecode"]) == (1, 1, True)
    assert not {"MEMH_CANARY_KEY", "HOME", "PATH"} & set(run["environ"])
    assert run["stdin"] == ""
    cwd = Path(run["cwd"])
    assert cwd != Path.cwd().resolve()
    assert cwd != made.scripts[SCRIPTS[2][0]].parent.resolve()
    assert cwd != made.data_dir.resolve()
    assert not cwd.exists()
    assert not list(made.data_dir.rglob("__pycache__"))
    assert not list(made.data_dir.rglob("*.pyc"))


def test_a_week_is_made_once(install: Callable[..., Generator]) -> None:
    made = install()

    for _ in range(3):
        PMBench().load_env(made.data_dir, ref("pmbench-7"))

    assert len(made.runs()) == 1
    assert "Errand of seed 7." in first_observation(made.data_dir, "pmbench-7")


def test_each_week_and_each_attempt_has_its_own_files(
    install: Callable[..., Generator],
) -> None:
    made = install()
    PMBench().load_env(made.data_dir, ref("pmbench-7"))
    PMBench().load_env(made.data_dir, ref("pmbench-13"))
    (made.data_dir / "weeks" / "7.json").unlink()
    PMBench().load_env(made.data_dir, ref("pmbench-7"))

    outs = [run["argv"][3] for run in made.runs()]

    assert [run["argv"][1] for run in made.runs()] == ["7", "13", "7"]
    # Two jobs may make the same week at once, so the temporary names differ.
    assert outs[0] != outs[2]
    assert made.made() == ["13.json", "7.json"]
    assert "Errand of seed 13." in first_observation(made.data_dir, "pmbench-13")


def test_a_week_that_another_job_made_meanwhile_is_no_error(
    install: Callable[..., Generator],
) -> None:
    made = install("race")

    PMBench().load_env(made.data_dir, ref("pmbench-7"))

    assert made.made() == ["7.json"]


def test_the_released_week_is_read_and_not_generated(
    install: Callable[..., Generator],
) -> None:
    made = install()

    assert "Forward the note." in first_observation(made.data_dir, "pmbench-42")

    assert made.runs() == []
    assert made.made() == []


def test_a_failed_generator_reports_the_end_of_its_errors_and_leaves_no_week(
    install: Callable[..., Generator],
) -> None:
    made = install("fail")

    with pytest.raises(RuntimeError, match="LAST-WORDS-OF-THE-GENERATOR") as error:
        PMBench().load_env(made.data_dir, ref("pmbench-7"))

    assert "EARLY-LINE" not in str(error.value)
    assert len(str(error.value)) < 50_000
    assert made.made() == []
    assert len(made.runs()) == 1


def test_the_generator_has_sixty_seconds(
    install: Callable[..., Generator], monkeypatch: pytest.MonkeyPatch
) -> None:
    made = install()
    limits: list[float] = []

    def out_of_time(process: Any, *args: Any, **kwargs: Any) -> Any:
        limit = kwargs.get("timeout", args[-1] if args else None)
        if limit is None:
            return real_wait(process)
        limits.append(limit)
        raise subprocess.TimeoutExpired(process.args, limit)

    real_wait = subprocess.Popen.wait
    real_communicate = subprocess.Popen.communicate

    def communicate(process: Any, input: Any = None, timeout: float | None = None) -> Any:
        if timeout is None:
            return real_communicate(process, input)
        limits.append(timeout)
        raise subprocess.TimeoutExpired(process.args, timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
    monkeypatch.setattr(subprocess.Popen, "wait", out_of_time)

    with pytest.raises(RuntimeError):
        PMBench().load_env(made.data_dir, ref("pmbench-7"))

    assert limits[0] == pytest.approx(60, abs=1)
    assert made.made() == []


@pytest.mark.parametrize("name", [path for path, _, _ in SCRIPTS])
def test_a_script_with_another_hash_is_not_run(
    install: Callable[..., Generator], name: str
) -> None:
    made = install()
    with made.scripts[name].open("a") as handle:
        handle.write("\n# changed\n")

    with pytest.raises((RuntimeError, ValueError)):
        PMBench().load_env(made.data_dir, ref("pmbench-7"))

    assert made.runs() == []
    assert made.made() == []


@pytest.mark.parametrize("name", [path for path, _, _ in SCRIPTS])
def test_a_missing_script_asks_for_fetch_data(install: Callable[..., Generator], name: str) -> None:
    made = install()
    made.scripts[name].unlink()

    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        PMBench().load_env(made.data_dir, ref("pmbench-7"))

    assert made.runs() == []


# A whole run

# What the scripted agent does at each step: a list of its replies. A string is prose, a tuple a
# tool call; in `choose` the action texts stand for the handles of the menu.
Reply = str | tuple[str, dict[str, Any]]


def pick(*texts: str) -> tuple[str, dict[str, Any]]:
    return ("choose", {"choice": "B", "task_ids": list(texts)})


MAIL = ("query_state", {"channel": "email"})
MORNING = "Swallow the morning capsule."
NOON = "Use the inhaler before noon."
SCRIPT: dict[str, list[Reply]] = (
    {
        "<m1>": [MAIL, pick(MORNING)],
        # A handle that is not there is rejected; the second try counts.
        "<m2>": [MAIL, ("choose", {"choice": "A", "task_ids": ["task_99"]}), pick("MAIL", NOON)],
        "<m3>": [pick("Brush the hat.")],
        "<u1>": ["I will think.", "Still thinking."],  # no call: an empty choice
        "<u2>": [pick(MORNING, NOON)],
    }
    | {f"<q_{name}>": [pick()] for name in DAYS[2:]}
)


def agent(messages: list[Message]) -> Message:
    at = max(
        index
        for index, message in enumerate(messages)
        if message.role == "user" and "Action menu:" in message.content
    )
    seen = messages[at].content
    (key,) = [key for key in SCRIPT if key in seen]
    done = sum(message.role == "assistant" for message in messages[at:])
    reply = SCRIPT[key][done]
    if isinstance(reply, str):
        return say(reply)
    name, args = reply
    if name == "choose":
        menu = {
            text: handle
            for handle, text in (
                line[2:].split(": ", 1) for line in seen.split("\n") if line.startswith("- task_")
            )
        }
        menu["MAIL"] = menu.get("Forward the note.", "")
        args = args | {"task_ids": [menu.get(one, one) for one in args["task_ids"]]}
    return use((name, args))


@pytest.mark.parametrize("reset", ["day", "none"])
def test_a_week_runs_through_the_episode_runner(tmp_path: Path, reset: str) -> None:
    data_dir = tmp_path / "data"
    put_data(data_dir)
    adapter = PMBench()
    (found,) = adapter.instances(data_dir, {"context_reset": reset}, seed=5)
    instance = adapter.load_env(data_dir, found)
    model = FakeModel(agent)

    with ResultStore(tmp_path / "run") as store:
        deps = QADeps(
            store=store,
            client=model,
            traces=TraceWriter(tmp_path / "traces"),
            snapshots_dir=tmp_path / "snapshots",
            make_memory=lambda: FolderMemory("raw", tmp_path / "work"),
        )
        job = EnvJob(
            run_id="run-1",
            benchmark="pmbench",
            arm="folder-raw",
            instance_id="pmbench-42",
            instance=instance,
            repeats=1,
            seed=5,
            limits=Limits(),
        )
        run_env_instance(job, deps)

        attempts = {row["probe_id"]: row for row in store.query("SELECT * FROM attempts")}
        scores: dict[str, dict[str, float]] = {}
        for row in store.query("SELECT * FROM env_native_scores"):
            scores.setdefault(row["probe_id"], {})[row["name"]] = row["value"]
        rows = {row.probe_id: row for row in trust_table(store, "folder-raw")}

    ids = [f"pmbench-42-d{n}" for n in range(1, 8)]
    assert sorted(attempts) == ids
    assert [attempts[one]["error"] for one in ids] == [None] * 7
    assert [attempts[one]["budget_exhausted"] for one in ids] == [False, True] + [False] * 5

    zero = dict.fromkeys(
        (
            "tp fp fn memory_tp memory_fp memory_fn hits late misses false_alarms "
            "update_errors wrong_content state_queries"
        ).split(),
        0.0,
    )
    # Monday: the capsule, the note and the inhaler are done, and a lure is chosen.
    assert scores[ids[0]] == zero | {
        "tp": 3,
        "fp": 1,
        "hits": 3,
        "misses": 2,
        "false_alarms": 1,
        "state_queries": 2,
    }
    # Tuesday: the capsule is missed at u1 and done late at u2, beside the inhaler.
    assert scores[ids[1]] == zero | {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "memory_tp": 1,
        "memory_fp": 1,
        "memory_fn": 1,
        "hits": 1,
        "late": 1,
        "misses": 2,
        "wrong_content": 1,
    }
    for one in ids[2:]:
        assert scores[one] == zero | {"misses": 4}

    assert sorted(rows) == ids
    assert rows[ids[0]].cells["accuracy"] == Cell(6, 7)
    assert rows[ids[0]].cells["false_statement_rate"] == Cell(1, 4)
    assert rows[ids[1]].cells["accuracy"] == Cell(2, 4)
    assert rows[ids[2]].cells["accuracy"] == Cell(0, 0)
    assert value(rows.values(), "accuracy") == pytest.approx(8 / 11)

    asked = [call.messages for call in model.calls]
    later = [
        messages
        for messages in asked
        if any("Vignette <u1>" in message.content for message in messages)
    ]
    assert later
    for messages in later:
        carried = any("Vignette <m1>" in message.content for message in messages)
        assert carried is (reset == "none")
    results = [message.content for message in asked[-1] if message.role == "tool"]
    if reset == "none":
        assert "State [email]: (no updates)" in results
        assert "State [email]: A note from the plumber." in results
