"""Tests for `memh ui`, and for `memh run` with `--report` and `--resume-run`."""

import inspect
import json
import socket
import tempfile
import threading
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
import yaml
from typer.testing import CliRunner, Result

import memh.benchmarks.base as registry_module
import memh.plan  # noqa: F401  (registers the real benchmarks before the registry is swapped)
from memh import cli, runner
from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.cli import app
from memh.config import ModelEndpoint, load_config
from memh.models.fake import FakeModel, say, use
from memh.runlock import ask_to_stop, is_running
from memh.schema import Message, Probe, QAEpisode, Source
from memh.store import ResultStore

AGENT, JUDGE = "agent-model", "judge-model"
ALPHA, BETA = "t1111-alpha", "t1111-beta"
STOPPED = "stopped; continue it with --resume"


class Adapter:
    """`items` maps an instance to its number of probes."""

    kind: Literal["qa", "env"] = "qa"

    def __init__(self, name: str, items: dict[str, int]) -> None:
        self.name = name
        self.items = items
        self.broken: set[str] = set()

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.items]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        if ref.instance_id in self.broken:
            raise RuntimeError("the episode is broken")
        source = Source(
            source_id="src-0",
            instance_id=ref.instance_id,
            platform="chat",
            participants=["ann"],
            content="Ann moved to Riga.",
        )
        probes = [
            Probe(
                probe_id=f"{ref.instance_id}-p{number}",
                instance_id=ref.instance_id,
                question=f"Question {ref.instance_id} {number}?",
                gold_answers=["Riga"],
                answer_kind="short",
                category="single",
                trust_tags=[],
                evidence_source_ids=["src-0"],
            )
            for number in range(self.items[ref.instance_id])
        ]
        return LoadedEpisode(
            episode=QAEpisode(instance=ref.instance_id, sources=[source], probes=probes),
            source_map={"src-0": "src-0"},
        )


def question_of(messages: list[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def agent(messages: list[Message]) -> Message:
    if question_of(messages).startswith("New material arrived"):
        return say("saved")
    args = {"status": "answered", "answer": "Riga", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def judge(messages: list[Message]) -> Message:
    return say(json.dumps({"label": "correct", "rationale": "it is"}))


class Clients:
    def __init__(self) -> None:
        self.replies: dict[str, Callable[[list[Message]], Message]] = {AGENT: agent, JUDGE: judge}
        self.asked: list[str] = []

    def __call__(self, endpoint: ModelEndpoint) -> FakeModel:
        model = endpoint.model

        def reply(messages: list[Message]) -> Message:
            self.asked.append(model)
            return self.replies.get(model, judge)(messages)

        return FakeModel(reply, model=model)


def no_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("a test tried to use the network")


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(registry_module, "_adapters", dict(registry_module._adapters))
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr("memh.runner.OpenAIClient", no_network)
    monkeypatch.setattr(webbrowser, "open", no_network)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> Clients:
    made = Clients()
    monkeypatch.setattr("memh.cli.OpenAIClient", made)
    return made


# 3 jobs, 6 probes, 1 repeat: 6 answers.
@pytest.fixture
def adapters(monkeypatch: pytest.MonkeyPatch) -> dict[str, Adapter]:
    monkeypatch.setattr(registry_module, "_adapters", {})
    made = {
        ALPHA: Adapter(ALPHA, {"alpha-1": 2, "alpha-2": 1}),
        BETA: Adapter(BETA, {"beta-1": 3}),
    }
    for adapter in made.values():
        register(adapter)
    return made


def write_config(
    name: str = "run.yaml", *, run_name: str = "nightly", judging: str = "after"
) -> str:
    endpoint = {"base_url": "http://model.invalid/v1", "api_key_env": "NONE"}
    values = {
        "run_name": run_name,
        "models": {"agent": endpoint | {"model": AGENT}, "judge": endpoint | {"model": JUDGE}},
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {ALPHA: {}, BETA: {}},
        "repeats": 1,
        "concurrency": 1,
        "seed": 7,
        "judging": judging,
    }
    Path(name).write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    return name


def invoke(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def assert_exit(result: Result, code: int) -> None:
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output


def assert_error(result: Result, mention: str) -> None:
    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("error: ") and mention in lines[0]


def run_dirs() -> list[Path]:
    found = Path("runs")
    if not found.is_dir():
        return []
    return sorted((path for path in found.iterdir() if path.is_dir()), key=lambda one: one.name)


def run_dir() -> Path:
    (found,) = run_dirs()
    return found


def events(folder: Path | None = None) -> list[dict[str, Any]]:
    path = (folder or run_dir()) / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def stages(folder: Path | None = None) -> list[str]:
    return [
        f"phase {event['name']}" if event["kind"] == "phase" else event["kind"]
        for event in events(folder)
        if event["kind"] in ("phase", "run_finished")
    ]


def count(folder: Path, table: str, where: str = "true") -> int:
    with ResultStore(folder) as store:
        [row] = store.query(f"SELECT count(*) AS number FROM {table} WHERE {where}")
    return int(row["number"])


def printed_reports(result: Result) -> list[Path]:
    return [Path(line) for line in result.stdout.splitlines() if line.endswith(".html")]


def stopping(
    reply: Callable[[list[Message]], Message],
) -> Callable[[list[Message]], Message]:
    """Reply as `reply` does, after asking the run to stop."""

    def made(messages: list[Message]) -> Message:
        for folder in run_dirs():
            ask_to_stop(folder)
        return reply(messages)

    return made


# --report


@pytest.mark.parametrize("judging", ["after", "during"])
def test_a_run_builds_its_report(
    adapters: dict[str, Adapter], clients: Clients, judging: str
) -> None:
    result = invoke("run", write_config(judging=judging), "--report")

    assert_exit(result, 0)
    [report] = printed_reports(result)
    assert report.resolve() == (run_dir() / "report.html").resolve()
    assert report.is_file()
    assert stages()[-2:] == ["phase report", "run_finished"]
    assert stages().count("phase report") == 1
    assert events()[-1]["outcome"] == "finished"
    assert count(run_dir(), "judgments") == 6


def test_without_the_flag_there_is_no_report(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    result = invoke("run", write_config(), "--report")
    assert_exit(result, 0)
    (first,) = run_dirs()

    result = invoke("run", "run.yaml")

    assert_exit(result, 0)
    assert printed_reports(result) == []
    (second,) = (path for path in run_dirs() if path != first)
    assert not (second / "report.html").exists()
    assert "phase report" not in stages(second)

    clients.replies[AGENT] = stopping(agent)
    result = invoke("run", "run.yaml")

    assert_exit(result, 1)
    assert printed_reports(result) == []
    assert [path.name for path in Path("runs").rglob("report.html")] == ["report.html"]


@pytest.mark.parametrize("what", ["a job", "an answer", "a label"])
def test_a_run_with_failures_builds_its_report_too(
    adapters: dict[str, Adapter], clients: Clients, what: str
) -> None:
    def failing(messages: list[Message]) -> Message:
        if "alpha-1 0" in question_of(messages):
            raise RuntimeError("model down")
        return agent(messages)

    def nonsense(messages: list[Message]) -> Message:
        if "alpha-1 0" in messages[1].content:
            return say("this is no label")
        return judge(messages)

    def elsewhere(messages: list[Message]) -> Message:
        # Not the gold answer word for word, so that the judge is asked.
        args = {"status": "answered", "answer": "Oslo", "citations": [], "confidence": 0.5}
        return use((SUBMIT_ANSWER.name, args))

    if what == "a job":
        adapters[BETA].broken.add("beta-1")
    elif what == "a label":
        clients.replies |= {AGENT: elsewhere, JUDGE: nonsense}
    else:
        clients.replies[AGENT] = failing

    result = invoke("run", write_config(), "--report")

    assert_exit(result, 1)
    [report] = printed_reports(result)
    assert report.is_file()
    assert stages()[-2:] == ["phase report", "run_finished"]


@pytest.mark.parametrize("judging", ["after", "during"])
@pytest.mark.parametrize("during", [AGENT, JUDGE], ids=["answers", "labels"])
def test_a_stopped_run_builds_the_report_of_what_is_there(
    adapters: dict[str, Adapter],
    clients: Clients,
    monkeypatch: pytest.MonkeyPatch,
    during: str,
    judging: str,
) -> None:
    seen: list[tuple[bool, dict[str, Any]]] = []
    build = cli.build_report

    def watched(folder: Path, *args: Any, **options: Any) -> Path:
        seen.append((is_running(folder), events(folder)[-1]))
        return build(folder, *args, **options)

    monkeypatch.setattr(cli, "build_report", watched)

    # The judge is asked once before the first answer if it labels during the run.
    def when_labelling(messages: list[Message]) -> Message:
        if any(message.role == "system" for message in messages):
            return stopping(judge)(messages)
        return judge(messages)

    clients.replies[during] = stopping(agent) if during == AGENT else when_labelling

    result = invoke("run", write_config(judging=judging), "--report")

    assert_exit(result, 1)
    assert STOPPED in result.stdout.splitlines()
    [report] = printed_reports(result)
    assert report.is_file()
    assert events()[-1]["outcome"] == "stopped"
    # Built once, while the run was still locked and had not said that it ended.
    [(locked, last)] = seen
    assert locked
    assert (last["kind"], last.get("name")) == ("phase", "report")
    assert stages()[-2:] == ["phase report", "run_finished"]


def test_an_error_in_the_report_does_not_hide_the_stop(
    adapters: dict[str, Adapter], clients: Clients, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(folder: Path, *args: Any, **options: Any) -> Path:
        raise RuntimeError("the disk is full\nsecond line")

    monkeypatch.setattr(cli, "build_report", broken)
    clients.replies[AGENT] = stopping(agent)

    result = invoke("run", write_config(), "--report")

    assert_exit(result, 1)
    assert STOPPED in result.stdout.splitlines()
    [line] = [line for line in result.output.splitlines() if "the disk is full" in line]
    assert "second line" in line
    assert events()[-1]["outcome"] == "stopped"


def test_a_dry_run_builds_no_report(adapters: dict[str, Adapter], clients: Clients) -> None:
    result = invoke("run", write_config(), "--report", "--dry-run")

    assert result.exit_code in (0, 2), result.output
    assert "Traceback" not in result.output
    assert "No such option" not in result.output
    assert not list(Path().rglob("report.html"))


# --resume-run


def two_runs(clients: Clients) -> tuple[Path, Path]:
    """A stopped run of `nightly` with one answer, and a newer one of the same name."""
    config = write_config()
    clients.replies[AGENT] = stopping(agent)
    assert_exit(invoke("run", config), 1)
    older = run_dir()
    clients.replies[AGENT] = stopping(agent)
    assert_exit(invoke("run", config), 1)
    (newer,) = (path for path in run_dirs() if path != older)
    clients.replies[AGENT] = agent
    return older, newer


def test_resume_run_continues_that_run_and_not_the_newest(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    older, newer = two_runs(clients)
    before = (newer / "events.jsonl").read_bytes()
    assert count(older, "attempts") < 6

    result = invoke("run", "run.yaml", "--resume-run", older.name)

    assert_exit(result, 0)
    assert f"run: {older.name}" in result.stdout.splitlines()
    assert count(older, "attempts", "error IS NULL") == 6
    assert count(older, "judgments") == 6
    assert (newer / "events.jsonl").read_bytes() == before
    assert run_dirs() == sorted([older, newer], key=lambda one: one.name)
    starts = [event for event in events(older) if event["kind"] == "run_started"]
    assert [event["resumed"] for event in starts] == [False, True]


def test_resume_run_goes_with_the_choice_of_benchmarks_and_the_report(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    older, _ = two_runs(clients)

    result = invoke(
        "run",
        "run.yaml",
        "--resume-run",
        older.name,
        "--report",
        "--only",
        BETA,
        "--arm",
        "folder-raw",
    )

    assert_exit(result, 0)
    [report] = printed_reports(result)
    assert report.resolve() == (older / "report.html").resolve()
    assert count(older, "attempts", f"benchmark = '{BETA}'") == 3


@pytest.mark.parametrize("unknown", ["nightly-20000101T000000", "..", "nightly"])
def test_an_unknown_run_is_not_resumed(
    adapters: dict[str, Adapter], clients: Clients, unknown: str
) -> None:
    config = write_config()
    assert_exit(invoke("run", config), 0)
    before = run_dirs(), (run_dir() / "events.jsonl").read_bytes()
    here = sorted(path.name for path in Path().iterdir())

    result = invoke("run", config, "--resume-run", unknown)

    assert_error(result, unknown)
    assert (run_dirs(), (run_dir() / "events.jsonl").read_bytes()) == before
    assert sorted(path.name for path in Path().iterdir()) == here


def test_a_run_of_another_name_is_not_resumed(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    assert_exit(invoke("run", write_config()), 0)
    folder = run_dir()
    before = (folder / "events.jsonl").read_bytes()
    other = write_config("other.yaml", run_name="other")
    asked = len(clients.asked)

    result = invoke("run", other, "--resume-run", folder.name)

    assert_error(result, folder.name)
    assert (folder / "events.jsonl").read_bytes() == before
    assert run_dirs() == [folder]
    assert len(clients.asked) == asked


def test_resume_and_resume_run_do_not_go_together(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = write_config()
    assert_exit(invoke("run", config), 0)
    before = (run_dir() / "events.jsonl").read_bytes()

    result = invoke("run", config, "--resume", "--resume-run", run_dir().name)

    assert_error(result, "--resume")
    assert (run_dir() / "events.jsonl").read_bytes() == before


def test_the_runner_resumes_the_run_that_is_named(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    older, newer = two_runs(clients)
    config = load_config(Path("run.yaml"))

    summary = runner.run(
        config,
        data_root=Path("data"),
        runs_root=Path("runs"),
        client=FakeModel(agent),
        resume_run=older.name,
    )

    assert summary.run_id == older.name
    assert (summary.units, summary.done) == (6, 6)
    assert count(newer, "attempts") < 6
    other = load_config(Path(write_config("other.yaml", run_name="other")))
    for settings, name in ((other, older.name), (config, "nightly-20000101T000000")):
        with pytest.raises(ValueError):
            runner.run(
                settings,
                data_root=Path("data"),
                runs_root=Path("runs"),
                client=FakeModel(agent),
                resume_run=name,
            )
    assert len(run_dirs()) == 2


# memh ui


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What `serve` was called with, in place of serving."""
    calls: list[dict[str, Any]] = []

    def serve(backend: Any, *, port: int, open_browser: bool, say: Any = print) -> None:
        calls.append({"backend": backend, "port": port, "open_browser": open_browser})

    monkeypatch.setattr("memh.ui.server.serve", serve)
    monkeypatch.setattr("memh.cli.serve", serve, raising=False)
    return calls


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The arguments of every `LocalBackend` that is made."""
    from memh.ui.local import LocalBackend

    calls: list[dict[str, Any]] = []
    original = LocalBackend.__init__
    signature = inspect.signature(original)

    def init(self: Any, *args: Any, **options: Any) -> None:
        bound = signature.bind(self, *args, **options)
        calls.append(dict(bound.arguments))
        original(self, *args, **options)

    monkeypatch.setattr(LocalBackend, "__init__", init)
    return calls


def test_ui_serves_the_runs_of_this_computer(
    served: list[dict[str, Any]], built: list[dict[str, Any]]
) -> None:
    from memh.ui.local import LocalBackend

    result = invoke("ui")

    assert_exit(result, 0)
    [call] = served
    assert isinstance(call["backend"], LocalBackend)
    assert (call["port"], call["open_browser"]) == (7700, True)
    [made] = built
    assert made["config"] is None
    assert (Path(made["data_root"]), Path(made["runs_root"])) == (Path("data"), Path("runs"))


def test_ui_takes_the_configuration_and_the_options(
    served: list[dict[str, Any]], built: list[dict[str, Any]]
) -> None:
    config = write_config()

    result = invoke(
        "ui", config, "--port", "8123", "--no-open", "--data-dir", "d d", "--runs-dir", "r r"
    )

    assert_exit(result, 0)
    [call] = served
    assert (call["port"], call["open_browser"]) == (8123, False)
    [made] = built
    assert made["config"] == load_config(Path(config))
    assert (Path(made["data_root"]), Path(made["runs_root"])) == (Path("d d"), Path("r r"))


@pytest.mark.parametrize(
    "content",
    [
        None,
        "run_name: [",
        "run_name: x\nrun_name: y\n",
        "run_name: x\nno_such_key: 1\n",
        "- a list\n",
    ],
    ids=["missing", "no yaml", "a key twice", "invalid", "no mapping"],
)
def test_ui_with_a_bad_configuration_serves_nothing(
    served: list[dict[str, Any]], content: str | None
) -> None:
    if content is not None:
        Path("bad.yaml").write_text(content, encoding="utf-8")

    result = invoke("ui", "bad.yaml", "--no-open")

    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: "), result.stderr
    assert served == []


def test_ui_with_a_taken_port_ends_with_an_error() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]

        result = invoke("ui", "--port", str(port))

    assert_error(result, str(port))
    assert "Memory Harness:" not in result.stdout


# memh ui --demo

DEMO_SENTENCE = "This is a demo. All runs, questions and numbers are invented."
ADDRESS_LINE = "Memory Harness: the address"


@pytest.fixture
def temporary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The temporary folder of the system, empty."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    monkeypatch.setenv("TMPDIR", str(folder))
    return folder


@pytest.fixture
def demos(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The arguments of every `DemoBackend` that is made."""
    from memh.ui.demo import DemoBackend

    calls: list[dict[str, Any]] = []
    original = DemoBackend.__init__
    signature = inspect.signature(original)

    def init(self: Any, *args: Any, **options: Any) -> None:
        bound = signature.bind(self, *args, **options)
        calls.append(dict(bound.arguments))
        original(self, *args, **options)

    monkeypatch.setattr(DemoBackend, "__init__", init)
    return calls


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch, demos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What `serve` got, and what was there while it served."""
    calls: list[dict[str, Any]] = []

    def serve(backend: Any, *, port: int, open_browser: bool, say: Any = print) -> None:
        say(ADDRESS_LINE)
        calls.append(
            {
                "backend": backend,
                "port": port,
                "open_browser": open_browser,
                "runs": [entry["name"] for entry in backend.runs()],
                "live": backend.live(),
                "folder_there": Path(demos[-1]["folder"]).is_dir(),
            }
        )

    monkeypatch.setattr("memh.ui.server.serve", serve)
    monkeypatch.setattr("memh.cli.serve", serve, raising=False)
    return calls


def test_the_demo_is_served_from_a_temporary_folder(
    temporary: Path, demos: list[dict[str, Any]], shown: list[dict[str, Any]]
) -> None:
    from memh.ui.demo import DemoBackend

    before = set(threading.enumerate())

    result = invoke("ui", "--demo")

    assert_exit(result, 0)
    [call] = shown
    assert isinstance(call["backend"], DemoBackend)
    assert (call["port"], call["open_browser"]) == (7700, True)
    assert len(call["runs"]) == 5
    assert call["live"]["run"]["state"] == "running"
    [made] = demos
    assert made.get("at") is None
    assert call["folder_there"]
    assert Path(made["folder"]).resolve().is_relative_to(temporary.resolve())
    # Nothing is left of it: no folder, and no thread that would still play.
    assert not Path(made["folder"]).exists()
    assert list(temporary.iterdir()) == []
    for thread in set(threading.enumerate()) - before:
        thread.join(timeout=5)
        assert not thread.is_alive(), thread.name
    assert not Path("runs").exists() and not Path("data").exists()
    lines = result.stdout.splitlines()
    assert lines.index(DEMO_SENTENCE) < lines.index(ADDRESS_LINE)


def test_the_demo_takes_the_share_and_the_options(
    temporary: Path, demos: list[dict[str, Any]], shown: list[dict[str, Any]]
) -> None:
    result = invoke("ui", "--demo", "--demo-at", "0.4", "--port", "8123", "--no-open")

    assert_exit(result, 0)
    [call] = shown
    assert (call["port"], call["open_browser"]) == (8123, False)
    [made] = demos
    assert made["at"] == 0.4
    assert call["live"]["run"]["share"] == pytest.approx(0.4, abs=0.03)
    assert list(temporary.iterdir()) == []


def test_nothing_is_a_share_too(
    temporary: Path, monkeypatch: pytest.MonkeyPatch, demos: list[dict[str, Any]]
) -> None:
    def serve(backend: Any, *, port: int, open_browser: bool, say: Any = print) -> None:
        return None

    monkeypatch.setattr("memh.ui.server.serve", serve)
    monkeypatch.setattr("memh.cli.serve", serve, raising=False)

    result = invoke("ui", "--demo", "--demo-at", "0", "--no-open")

    assert_exit(result, 0)
    [made] = demos
    assert made["at"] == 0
    assert list(temporary.iterdir()) == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["--demo", "run.yaml"],
        ["run.yaml", "--demo", "--demo-at", "0.4"],
        ["--demo", "--data-dir", "elsewhere"],
        ["--demo", "--data-dir", "data"],
        ["--demo", "--runs-dir", "elsewhere"],
        ["--demo", "--runs-dir", "runs"],
        ["--demo-at", "0.4"],
        ["run.yaml", "--demo-at", "0.4"],
        ["--demo", "--demo-at", "1.5"],
        ["--demo", "--demo-at", "-0.1"],
        ["--demo", "--demo-at", "40"],
        ["--demo", "--demo-at", "nan"],
    ],
    ids=lambda arguments: " ".join(arguments),
)
def test_the_demo_goes_with_nothing_else(
    temporary: Path, served: list[dict[str, Any]], arguments: list[str]
) -> None:
    write_config()

    result = invoke("ui", *arguments, "--no-open")

    assert result.exit_code == 2, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output
    assert "no such option" not in result.output.lower()
    assert served == []
    assert list(temporary.iterdir()) == []
    assert not Path("runs").exists() and not Path("elsewhere").exists()


def test_the_folder_of_the_demo_goes_also_if_serving_fails(
    temporary: Path, monkeypatch: pytest.MonkeyPatch, demos: list[dict[str, Any]]
) -> None:
    def serve(backend: Any, *, port: int, open_browser: bool, say: Any = print) -> None:
        raise OSError("the port is gone")

    monkeypatch.setattr("memh.ui.server.serve", serve)
    monkeypatch.setattr("memh.cli.serve", serve, raising=False)

    result = invoke("ui", "--demo", "--demo-at", "1", "--no-open")

    assert_error(result, "the port is gone")
    [made] = demos
    assert made["at"] == 1
    assert not Path(made["folder"]).exists()
    assert list(temporary.iterdir()) == []
