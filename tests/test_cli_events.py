"""Tests for the events of `memh run` and `memh smoke`, and for stopping them."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
import yaml
from typer.testing import CliRunner, Result

import memh.benchmarks.base as registry_module
import memh.plan  # noqa: F401  (registers the real benchmarks before the registry is swapped)
from memh import cli
from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.cli import app
from memh.config import ModelEndpoint
from memh.events import EventError, EventLog
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.runlock import RunLock, ask_to_stop, is_running
from memh.schema import Message, Probe, QAEpisode, Source
from memh.store import ResultStore

AGENT, JUDGE, GEN = "agent-model", "judge-model", "gen-model"
ALPHA, BETA = "t1107c-alpha", "t1107c-beta"
STOPPED = "stopped; continue it with --resume"
SECRET = "zzsecret"


class Adapter:
    """`items` maps an instance to its number of probes; every text holds the secret mark."""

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
        if not self.items:
            raise FileNotFoundError(f"{self.name} data is missing")
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.items]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        if ref.instance_id in self.broken:
            raise RuntimeError(f"{SECRET}-job")
        source = Source(
            source_id="src-0",
            instance_id=ref.instance_id,
            platform="chat",
            participants=["ann"],
            content=f"{SECRET}-source",
        )
        probes = [
            Probe(
                probe_id=f"{ref.instance_id}-p{number}",
                instance_id=ref.instance_id,
                question=f"{SECRET}-question {ref.instance_id} {number}?",
                gold_answers=[f"{SECRET}-gold"],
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
        return say(f"{SECRET}-saved")
    args = {
        "status": "answered",
        "answer": f"{SECRET}-answer",
        "citations": [],
        "confidence": 0.5,
    }
    return use((SUBMIT_ANSWER.name, args))


def judge(messages: list[Message]) -> Message:
    answer = json.loads(messages[1].content)["answer"]
    label = "incorrect" if answer == f"{SECRET}-wrong" else "correct"
    return say(json.dumps({"label": label, "rationale": f"{SECRET}-rationale"}))


def gen(messages: list[Message]) -> Message:
    return say(json.dumps({"answer": f"{SECRET}-wrong"}))


class Clients:
    def __init__(self) -> None:
        self.replies: dict[str, Callable[[list[Message]], Message]] = {
            AGENT: agent,
            JUDGE: judge,
            GEN: gen,
        }
        self.asked: list[str] = []  # the model of each call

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
    monkeypatch.setattr(registry_module, "_adapters", {})
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr("memh.runner.OpenAIClient", no_network)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> Clients:
    made = Clients()
    monkeypatch.setattr("memh.cli.OpenAIClient", made)
    return made


# 3 jobs, 6 probes, 2 repeats: 12 answers.
@pytest.fixture
def adapters() -> dict[str, Adapter]:
    made = {
        ALPHA: Adapter(ALPHA, {"alpha-1": 2, "alpha-2": 1}),
        BETA: Adapter(BETA, {"beta-1": 3}),
    }
    for adapter in made.values():
        register(adapter)
    return made


def write_config(*, with_gen: bool = False, api_key_env: str = "NONE") -> str:
    endpoint = {"base_url": "http://model.invalid/v1", "api_key_env": api_key_env}
    models = {"agent": endpoint | {"model": AGENT}, "judge": endpoint | {"model": JUDGE}}
    if with_gen:
        models["gen"] = endpoint | {"model": GEN}
    values = {
        "run_name": "nightly",
        "models": models,
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {ALPHA: {}, BETA: {}},
        "repeats": 2,
        "concurrency": 1,
        "seed": 7,
    }
    Path("run.yaml").write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    return "run.yaml"


def invoke(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def assert_exit(result: Result, code: int) -> None:
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output


def run_dir() -> Path:
    (found,) = (path for path in Path("runs").iterdir() if path.name != "timings.json")
    return found


def events(*kinds: str) -> list[dict[str, Any]]:
    path = run_dir() / "events.jsonl"
    found = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [event for event in found if not kinds or event["kind"] in kinds]


def rows(table: str) -> list[dict[str, Any]]:
    with ResultStore(run_dir()) as store:
        return store.query(f"SELECT * FROM {table}")


def stages() -> list[str]:
    """The order of the kinds that frame a run, with repeats in a row taken together."""
    found: list[str] = []
    for event in events():
        kind = event["kind"]
        if kind == "phase":
            kind = f"phase {event['name']}"
        elif kind in (
            "job_started",
            "job_finished",
            "dropped",
            "reading",
            "answer_started",
            "answered",
        ):
            kind = "job"
        elif kind == "judge_started":
            kind = "judged"
        if not found or found[-1] != kind:
            found.append(kind)
    return found


JUDGING = ["phase check", "judge_checked", "phase judge", "judged"]
ANSWERING = ["run_started", "phase answer", "job"]


# The events of a run


def test_a_run_reports_answering_checking_and_judging(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    assert_exit(invoke("run", write_config()), 0)

    assert stages() == [*ANSWERING, *JUDGING, "run_finished"]
    (started,) = events("run_started")
    assert (started["judging"], started["judge"]) == ("after", JUDGE)
    checked = [(one["benchmark"], one["status"]) for one in events("judge_checked")]
    assert sorted(checked) == [(ALPHA, "not_run"), (BETA, "not_run")]
    assert len(events("judge_started")) == len(events("judged")) == 12
    assert all(one["label"] == "correct" for one in events("judged"))
    (end,) = events("run_finished")
    assert (end["outcome"], end["errors"], end["message"]) == ("finished", 0, None)


def test_each_benchmark_is_reported_after_its_check(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    seen: list[tuple[str, list[str]]] = []

    def watched(messages: list[Message]) -> Message:
        benchmark = ALPHA if "alpha" in messages[-1].content else BETA
        seen.append((benchmark, [one["benchmark"] for one in events("judge_checked")]))
        return gen(messages)

    clients.replies[GEN] = watched

    assert_exit(invoke("run", write_config(with_gen=True)), 0)

    order = [one["benchmark"] for one in events("judge_checked")]
    assert sorted(order) == [ALPHA, BETA]
    assert [one["status"] for one in events("judge_checked")] == ["passed", "passed"]
    assert seen and all(done == order[: order.index(benchmark)] for benchmark, done in seen)


def test_without_judging_there_is_no_check_and_no_label(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    assert_exit(invoke("run", write_config(), "--no-judge"), 0)

    assert stages() == [*ANSWERING, "run_finished"]
    (started,) = events("run_started")
    assert (started["judging"], started["judge"]) == ("off", None)


def test_the_errors_of_the_end_count_attempts_jobs_and_labels(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    adapters[ALPHA].broken = {"alpha-2"}  # one failed job

    def failing_agent(messages: list[Message]) -> Message:
        if question_of(messages).endswith("beta-1 0?"):
            raise ModelError(f"{SECRET}-model-error")
        return agent(messages)

    def failing_judge(messages: list[Message]) -> Message:
        if json.loads(messages[1].content)["question"].endswith("beta-1 1?"):
            return say(f"{SECRET}-nonsense")
        return judge(messages)

    clients.replies[AGENT] = failing_agent
    clients.replies[JUDGE] = failing_judge

    assert_exit(invoke("run", write_config()), 1)

    # 2 failed attempts, 1 failed job and 2 labels that failed.
    (end,) = events("run_finished")
    assert (end["outcome"], end["errors"]) == ("finished", 5)
    assert [one["label"] for one in events("judged")].count(None) == 2


def test_no_event_holds_a_text_an_address_or_the_name_of_a_key(
    adapters: dict[str, Adapter], clients: Clients, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMH_T1107_KEY", f"{SECRET}-key")
    adapters[ALPHA].broken = {"alpha-2"}

    def failing_agent(messages: list[Message]) -> Message:
        if question_of(messages).endswith("beta-1 0?"):
            raise ModelError(f"{SECRET}-model-error at http://model.invalid/v1")
        return agent(messages)

    clients.replies[AGENT] = failing_agent

    assert_exit(
        invoke("run", write_config(with_gen=True, api_key_env="MEMH_T1107_KEY")),
        1,
    )

    assert events("judged") and events("judge_checked") and events("answered")
    text = (run_dir() / "events.jsonl").read_text(encoding="utf-8").lower()
    for forbidden in (SECRET, "model.invalid", "memh_t1107_key"):
        assert forbidden not in text


# Stopping


def assert_stopped(result: Result) -> None:
    assert_exit(result, 1)
    lines = result.stdout.splitlines()
    assert lines[-2:] == [f"run: {run_dir().name}", STOPPED]
    assert not [line for line in lines if line.startswith("verdict ")]
    (end,) = events("run_finished")[-1:]
    assert events()[-1] == end
    assert end["outcome"] == "stopped"
    assert is_running(run_dir()) is False


def stopping(
    reply: Callable[[list[Message]], Message], when: Callable[[list[Message]], bool]
) -> Callable[[list[Message]], Message]:
    def made(messages: list[Message]) -> Message:
        if when(messages):
            ask_to_stop(run_dir())
        return reply(messages)

    return made


def test_a_stop_during_the_answers_judges_nothing_and_a_resume_finishes(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = write_config()
    clients.replies[AGENT] = stopping(agent, lambda messages: True)

    result = invoke("run", config)

    assert_stopped(result)
    assert JUDGE not in clients.asked
    assert events("judge_checked", "judged") == []
    assert len(events("job_started")) == len(events("job_finished")) == 1
    assert rows("judgments") == []

    clients.replies[AGENT] = agent
    resumed = invoke("run", config, "--resume")

    assert_exit(resumed, 0)
    assert STOPPED not in resumed.stdout
    assert len(rows("judgments")) == 12
    assert events("run_finished")[-1]["outcome"] == "finished"


def test_a_stop_in_the_last_job_prevents_the_check_of_the_judge(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    clients.replies[AGENT] = stopping(agent, lambda messages: clients.asked.count(AGENT) == 12)

    result = invoke("run", write_config(with_gen=True))

    assert_stopped(result)
    assert len(events("answered")) == 12
    assert events("judge_checked", "judged") == []
    assert set(clients.asked) == {AGENT}


def test_a_stop_during_a_check_prevents_the_next_one(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    clients.replies[GEN] = stopping(gen, lambda messages: True)

    result = invoke("run", write_config(with_gen=True))

    assert_stopped(result)
    assert len(events("judge_checked")) == 1
    assert events("judged") == []


def test_a_stop_during_the_labels_keeps_the_running_one(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = write_config()
    clients.replies[JUDGE] = stopping(judge, lambda messages: True)

    result = invoke("run", config)

    assert_stopped(result)
    assert clients.asked.count(JUDGE) == 1
    assert len(rows("judgments")) == 1
    assert len(events("judged")) == 1
    assert rows("verdicts") == []

    clients.replies[JUDGE] = judge
    assert_exit(invoke("run", config, "--resume"), 0)
    assert len(rows("judgments")) == 12


# Smoke


@pytest.fixture
def smoke_data() -> None:
    register(Adapter("locomo", {"loc-1": 2}))


def smoke(*options: str) -> Result:
    return invoke("smoke", "--model", AGENT, "--benchmark", "locomo", *options)


@pytest.mark.parametrize("judged", [True, False], ids=["judged", "not judged"])
def test_a_smoke_run_reports_the_report(smoke_data: None, clients: Clients, judged: bool) -> None:
    assert_exit(smoke(*(("--judge-model", JUDGE) if judged else ())), 0)

    middle = JUDGING if judged else []
    assert stages() == [*ANSWERING, *middle, "phase report", "run_finished"]


@pytest.mark.parametrize("during", [AGENT, JUDGE], ids=["answers", "labels"])
def test_a_stopped_smoke_run_still_builds_its_report(
    smoke_data: None, clients: Clients, monkeypatch: pytest.MonkeyPatch, during: str
) -> None:
    seen: list[tuple[bool, dict[str, Any]]] = []
    build = cli.build_report

    def watched(folder: Path, *args: Any, **options: Any) -> Path:
        seen.append((is_running(folder), events()[-1]))
        return build(folder, *args, **options)

    monkeypatch.setattr(cli, "build_report", watched)
    clients.replies[during] = stopping(clients.replies[during], lambda messages: True)

    result = smoke("--judge-model", JUDGE)

    assert_exit(result, 1)
    assert STOPPED in result.stdout.splitlines()
    assert f"run: {run_dir().name}" in result.stdout.splitlines()
    reports = [line for line in result.stdout.splitlines() if line.endswith(".html")]
    assert len(reports) == 1 and Path(reports[0]).is_file()
    assert events("run_finished")[-1]["outcome"] == "stopped"
    assert len(rows("judgments")) == (0 if during == AGENT else 1)
    # Built once, while the run was still locked and had not said that it ended.
    [(locked, last)] = seen
    assert locked
    assert (last["kind"], last.get("name")) == ("phase", "report")
    assert stages()[-2:] == ["phase report", "run_finished"]


@pytest.mark.parametrize("during", [AGENT, JUDGE], ids=["answers", "labels"])
def test_an_error_in_the_report_does_not_hide_a_stop_of_smoke(
    smoke_data: None, clients: Clients, monkeypatch: pytest.MonkeyPatch, during: str
) -> None:
    def broken(folder: Path, *args: Any, **options: Any) -> Path:
        raise RuntimeError("the disk is full\nsecond line")

    monkeypatch.setattr(cli, "build_report", broken)
    clients.replies[during] = stopping(clients.replies[during], lambda messages: True)

    result = smoke("--judge-model", JUDGE)

    assert_exit(result, 1)
    assert STOPPED in result.stdout.splitlines()
    [line] = [line for line in result.output.splitlines() if "the disk is full" in line]
    assert "second line" in line
    assert events("run_finished")[-1]["outcome"] == "stopped"


# Ctrl-C, and what the terminal says meanwhile


def interrupting(messages: list[Message]) -> Message:
    raise KeyboardInterrupt


@pytest.mark.parametrize("during", [AGENT, JUDGE], ids=["answers", "labels"])
@pytest.mark.parametrize("command", ["run", "smoke"])
def test_after_ctrl_c_there_is_a_report_and_how_to_go_on(
    request: pytest.FixtureRequest, clients: Clients, command: str, during: str
) -> None:
    request.getfixturevalue("adapters" if command == "run" else "smoke_data")
    clients.replies[during] = interrupting

    if command == "run":
        result = invoke("run", write_config(), "--report")
    else:
        result = smoke("--judge-model", JUDGE)

    assert_exit(result, 1)
    assert STOPPED in result.stdout.splitlines()
    assert f"run: {run_dir().name}" in result.stdout.splitlines()
    assert result.stdout.count("report.html") == 1
    assert state_in_report() == "stopped"


def test_ctrl_c_without_report_builds_none(adapters: dict[str, Adapter], clients: Clients) -> None:
    clients.replies[AGENT] = interrupting

    result = invoke("run", write_config())

    assert_exit(result, 1)
    assert STOPPED in result.stdout.splitlines()
    assert not (run_dir() / "report.html").exists()


def test_ctrl_c_before_the_run_begins_says_nothing_of_resuming(
    adapters: dict[str, Adapter], clients: Clients, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: Any, **options: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr("memh.runner.build_plan", interrupted)

    result = invoke("run", write_config())

    assert result.exit_code != 0
    assert STOPPED not in result.output


@pytest.mark.parametrize("terminal", [True, False])
def test_a_terminal_says_what_the_run_does(
    adapters: dict[str, Adapter],
    clients: Clients,
    monkeypatch: pytest.MonkeyPatch,
    terminal: bool,
) -> None:
    monkeypatch.setattr(cli, "_is_terminal", lambda: terminal)

    result = invoke("run", write_config(), "--report")

    assert_exit(result, 0)
    # The time at the beginning of each line is left out.
    said = [line.split(" ", 1)[1] for line in result.stderr.splitlines()]
    assert said == (
        [
            f"{run_dir().name}: 3 jobs. Ctrl-C stops it after the running job.",
            "answering",
            f"job 1 of 3: {ALPHA} alpha-1, folder-raw",
            f"job 2 of 3: {ALPHA} alpha-2, folder-raw",
            f"job 3 of 3: {BETA} beta-1, folder-raw",
            "checking the judge",
            "judging",
            "building the report",
        ]
        if terminal
        else []
    )
    assert SECRET not in result.output


# How the run ended, in the report that it builds


def state_in_report() -> str:
    """`run.state` in the JSON of the written file, which must agree with the last event."""
    page = (run_dir() / "report.html").read_text(encoding="utf-8")
    found = re.findall(r'<script type="application/json" id="state">(.*?)</script>', page, re.S)
    assert len(found) == 1, "the report holds no state"
    state: str = json.loads(found[0])["run"]["state"]
    last = events()[-1]
    assert (last["kind"], last["outcome"]) == ("run_finished", state)
    return state


def test_the_report_of_a_run_that_comes_to_its_end_says_finished(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    assert_exit(invoke("run", write_config(), "--report"), 0)

    assert state_in_report() == "finished"


def test_the_report_of_a_smoke_run_that_comes_to_its_end_says_finished(
    smoke_data: None, clients: Clients
) -> None:
    assert_exit(smoke("--judge-model", JUDGE), 0)

    assert state_in_report() == "finished"


@pytest.mark.parametrize("during", [AGENT, JUDGE], ids=["answers", "labels"])
def test_the_report_of_a_stopped_run_says_stopped(
    adapters: dict[str, Adapter], clients: Clients, during: str
) -> None:
    clients.replies[during] = stopping(clients.replies[during], lambda messages: True)

    assert_exit(invoke("run", write_config(), "--report"), 1)

    assert state_in_report() == "stopped"


@pytest.mark.parametrize("during", [AGENT, JUDGE], ids=["answers", "labels"])
def test_the_report_of_a_stopped_smoke_run_says_stopped(
    smoke_data: None, clients: Clients, during: str
) -> None:
    clients.replies[during] = stopping(clients.replies[during], lambda messages: True)

    assert_exit(smoke("--judge-model", JUDGE), 1)

    assert state_in_report() == "stopped"


@pytest.mark.parametrize(
    ("error", "state"),
    [(RuntimeError, "failed"), (KeyboardInterrupt, "stopped")],
    ids=["error", "Ctrl-C"],
)
def test_the_report_of_a_smoke_run_whose_judging_breaks_off_says_how_it_ended(
    smoke_data: None, clients: Clients, error: type[BaseException], state: str
) -> None:
    def breaking(messages: list[Message]) -> Message:
        raise error("the judging breaks off")

    clients.replies[JUDGE] = breaking

    result = smoke("--judge-model", JUDGE)

    assert result.exit_code != 0, result.output
    assert state_in_report() == state


# Expected problems


def assert_error(result: Result, mention: str) -> None:
    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("error: ") and mention in lines[0]


@pytest.mark.parametrize("kind", ["answered", "judge_checked", "judged"])
def test_a_write_that_fails_ends_with_exit_code_2(
    adapters: dict[str, Adapter],
    clients: Clients,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    original = EventLog.write
    written: list[str] = []

    def failing(self: EventLog, event: str, /, **fields: Any) -> None:
        written.append(event)
        if event == kind:
            raise EventError("cannot write events.jsonl: disk full")
        original(self, event, **fields)

    monkeypatch.setattr(EventLog, "write", failing)

    result = invoke("run", write_config())

    assert_error(result, "cannot write events.jsonl: disk full")
    assert written[-1] == kind
    assert [row["error"] for row in rows("attempts") if row["error"] is not None] == []


def test_an_event_file_that_cannot_be_written_is_one_error_line(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = write_config()
    assert_exit(invoke("run", config), 0)
    path = run_dir() / "events.jsonl"
    path.unlink()
    path.mkdir()

    assert_error(invoke("run", config, "--resume"), "cannot write events.jsonl: ")


def test_a_busy_run_is_one_error_line(adapters: dict[str, Adapter], clients: Clients) -> None:
    config = write_config()
    assert_exit(invoke("run", config), 0)

    with RunLock(run_dir()):
        result = invoke("run", config, "--resume")

    assert_error(result, f"another process is working on run {run_dir().name}")
