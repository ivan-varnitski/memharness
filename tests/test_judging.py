"""Tests for judging during or after the run: `judging` in `run.yaml`.

`memh run` is tested through the command, `runner.run` and `grade_run` through their arguments.
"""

import json
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import httpx
import pytest
import yaml
from typer.testing import CliRunner, Result

import memh.benchmarks.base as registry_module
import memh.plan  # noqa: F401  (registers the real benchmarks before the registry is swapped)
from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import (
    DataFile,
    InstanceRef,
    LoadedEpisode,
    UnknownBenchmarkError,
    register,
)
from memh.benchmarks.native import NativeProtocol, NativeScore, get_native, register_native
from memh.cli import app
from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.events import EventError, EventLog
from memh.judge.base import JudgeError
from memh.judge.grading import grade_run
from memh.memory.none import NoMemory
from memh.models.base import ModelClient, ModelError
from memh.models.fake import FakeModel, say, use
from memh.plan import Job, build_plan
from memh.runlock import RunStopped, ask_to_stop, is_running
from memh.runner import RunSummary, run
from memh.schema import Answer, Judgment, Message, Probe, QAEpisode, Source
from memh.smoke import smoke_config
from memh.store import DB_NAME, Attempt, ResultStore, RunMeta
from memh.trace import Recorder, TraceWriter

AGENT, JUDGE, GEN = "agent-model", "judge-model", "gen-model"
ALPHA, BETA, NATIVE = "t1108-alpha", "t1108-beta", "t1108-native"
RAW, CURATED = "folder-raw", "folder-curated"
STOPPED = "stopped; continue it with --resume"
NOW = datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC)
# Events of the threads that force an order; a wait this long means that the order is wrong.
PATIENCE_S = 5.0


class Adapter:
    """`items` maps an instance to its number of probes; `broken` ones cannot be loaded."""

    kind: Literal["qa", "env"] = "qa"

    def __init__(
        self, name: str, items: dict[str, int], protocol: Literal["trust", "native"] = "trust"
    ) -> None:
        self.name = name
        self.items = items
        self.protocol: Literal["trust", "native"] = protocol
        self.broken: set[str] = set()

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [
            InstanceRef(benchmark=self.name, instance_id=one, protocol=self.protocol)
            for one in self.items
        ]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        if ref.instance_id in self.broken:
            raise RuntimeError("disk on fire")
        source = Source(
            source_id="src-0",
            instance_id=ref.instance_id,
            platform="chat",
            participants=["ann"],
            content="Ann wrote a note.",
        )
        probes = [
            Probe(
                probe_id=f"{ref.instance_id}-p{number}",
                instance_id=ref.instance_id,
                question=f"Question {ref.instance_id} {number}?",
                gold_answers=["gold"],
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


def q(instance: str, number: int) -> str:
    return f"Question {instance} {number}?"


def question_of(messages: list[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def agent(messages: list[Message]) -> Message:
    asked = question_of(messages)
    if not asked.startswith("Question "):
        return say("saved")
    args = {"status": "answered", "answer": f"said {asked}", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def graded(messages: list[Message]) -> dict[str, Any] | None:
    """What the trust judge is asked to grade, or None for any other call."""
    if len(messages) < 2:
        return None
    try:
        data = json.loads(messages[1].content)
    except ValueError:
        return None
    if not isinstance(data, dict) or not {"question", "answer"} <= data.keys():
        return None
    return data


def exam(messages: list[Message]) -> str | None:
    """The question if the judge grades an answer of the agent, not one of the validation."""
    data = graded(messages)
    if data is None or not str(data["answer"]).startswith("said "):
        return None
    return str(data["question"])


def label_of(question: str) -> str:
    """Probe 0 is correct, probe 1 incorrect, probe 2 partial."""
    return ("correct", "incorrect", "partial")[int(question.removesuffix("?").split()[-1]) % 3]


def judge(messages: list[Message]) -> Message:
    data = graded(messages)
    if data is None:  # not a grading, such as a look whether the judge is there
        return say("ok")
    if data["answer"] == "gold":
        label = "correct"
    elif data["answer"] == "wrong":
        label = "incorrect"
    else:
        label = label_of(data["question"])
    return say(json.dumps({"label": label, "rationale": f"it is {label}"}))


def gen(messages: list[Message]) -> Message:
    return say(json.dumps({"answer": "wrong"}))


def unreachable(messages: list[Message]) -> Message:
    raise ModelError("connection refused")


Reply = Callable[[list[Message]], Message]


class Clients:
    def __init__(self) -> None:
        self.replies: dict[str, Reply] = {AGENT: agent, JUDGE: judge, GEN: gen}
        self.asked: list[tuple[str, list[Message]]] = []  # each call, also those that fail

    def __call__(self, endpoint: ModelEndpoint) -> FakeModel:
        model = endpoint.model

        def reply(messages: list[Message]) -> Message:
            self.asked.append((model, list(messages)))
            return self.replies[model](messages)

        return FakeModel(reply, model=model)

    def count(self, model: str) -> int:
        return sum(name == model for name, _ in self.asked)

    def exams(self) -> list[str]:
        """The question of each call that graded an answer of the agent."""
        found = [exam(messages) for name, messages in self.asked if name == JUDGE]
        return [question for question in found if question is not None]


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


# 3 jobs on one arm, 2 + 1 + 3 = 6 probes, 2 repeats: 12 answers, 4 of them in alpha-1.
@pytest.fixture
def adapters() -> dict[str, Adapter]:
    made = {
        ALPHA: Adapter(ALPHA, {"alpha-1": 2, "alpha-2": 1}),
        BETA: Adapter(BETA, {"beta-1": 3}),
    }
    for adapter in made.values():
        register(adapter)
    return made


def write_config(
    judging: str | None = "during",
    *,
    with_gen: bool = True,
    benchmarks: tuple[str, ...] = (ALPHA, BETA),
    name: str = "run.yaml",
    **changes: Any,
) -> str:
    """Write the run configuration; with `judging` None the field is left out."""
    endpoint = {"base_url": "http://model.invalid/v1"}
    models = {"agent": endpoint | {"model": AGENT}, "judge": endpoint | {"model": JUDGE}}
    if with_gen:
        models["gen"] = endpoint | {"model": GEN}
    values: dict[str, Any] = {
        "run_name": "nightly",
        "models": models,
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {benchmark: {} for benchmark in benchmarks},
        "repeats": 2,
        "concurrency": 1,
        "seed": 7,
    }
    if judging is not None:
        values["judging"] = judging
    Path(name).write_text(yaml.safe_dump(values | changes, sort_keys=False), encoding="utf-8")
    return name


def invoke(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def assert_exit(result: Result, code: int) -> None:
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output


def run_dir(root: str = "runs") -> Path:
    (found,) = (path for path in Path(root).iterdir() if path.name != "timings.json")
    return found


def events(*kinds: str, root: str = "runs") -> list[dict[str, Any]]:
    path = run_dir(root) / "events.jsonl"
    found = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [event for event in found if not kinds or event["kind"] in kinds]


def phases() -> list[str]:
    return [event["name"] for event in events("phase")]


def rows(table: str, root: str = "runs") -> list[dict[str, Any]]:
    with ResultStore(run_dir(root)) as store:
        found = store.query(f"SELECT * FROM {table}")
    return sorted(found, key=lambda row: json.dumps(row, sort_keys=True, default=str))


def labels(root: str = "runs") -> dict[tuple[str, str, int], str | None]:
    return {
        (row["probe_id"], row["arm"], row["repeat"]): row["label"]
        for row in rows("judgments", root)
    }


def expected_labels(*instances: tuple[str, int]) -> dict[tuple[str, str, int], str | None]:
    """The labels of 2 repeats of each probe of the (instance, number of probes) pairs."""
    return {
        (f"{instance}-p{number}", RAW, repeat): label_of(q(instance, number))
        for instance, probes in instances
        for number in range(probes)
        for repeat in range(2)
    }


ALL = (("alpha-1", 2), ("alpha-2", 1), ("beta-1", 3))


def counts(result: Result) -> list[str]:
    return [line for line in result.stdout.splitlines() if line.startswith(("judged:", "failed:"))]


def gradings() -> dict[tuple[str, int], int]:
    """How often the grading of each (probe, repeat) was started."""
    found: dict[tuple[str, int], int] = {}
    for event in events("judge_started"):
        key = (event["probe"], event["repeat"])
        found[key] = found.get(key, 0) + 1
    return found


def stages() -> list[str]:
    """The order of the kinds that frame a run, with repeats in a row taken together."""
    found: list[str] = []
    for event in events():
        kind = event["kind"]
        if kind == "phase":
            kind = f"phase {event['name']}"
        elif kind in ("dropped", "reading", "answer_started", "answered"):
            kind = "answer"
        elif kind == "judge_started":
            kind = "judged"
        if not found or found[-1] != kind:
            found.append(kind)
    return found


# Criterion 1: the same labels, hashes, validations, verdicts and exit code


def ask_the_judge(
    probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder
) -> NativeScore:
    messages = [Message(role="user", content=probe.question)]
    reply = judge.chat(messages, [], seed=0).message.content
    if reply == "nonsense":
        raise JudgeError("no score")
    return NativeScore(values={"j": 1.0})


@pytest.fixture
def native(adapters: dict[str, Adapter]) -> Adapter:
    try:
        get_native(NATIVE)
    except UnknownBenchmarkError:  # a protocol can be registered once only
        register_native(NativeProtocol(NATIVE, "Be brief.", ask_the_judge))
    made = Adapter(NATIVE, {"native-1": 2}, protocol="native")
    register(made)
    return made


ARMS = [
    {"type": "folder", "variant": "raw"},
    {"type": "folder", "variant": "curated"},
    {"type": "external", "name": "mem", "mcp": "stdio:x", "control": "http://x.invalid"},
]


@pytest.mark.parametrize("failing", [False, True], ids=["all judged", "one label fails"])
def test_judging_during_and_after_leave_the_same_results(
    native: Adapter, clients: Clients, monkeypatch: pytest.MonkeyPatch, failing: bool
) -> None:
    monkeypatch.setattr("memh.runner.ExternalMemory", lambda *args, **kwargs: NoMemory())
    if failing:

        def judge_with_a_hole(messages: list[Message]) -> Message:
            if exam(messages) == q("beta-1", 1):
                return say("nonsense")
            return judge(messages)

        clients.replies[JUDGE] = judge_with_a_hole

    results = {}
    for judging in ("after", "during"):
        # Its own data folder, so that each run validates the judge itself.
        config = write_config(
            judging,
            benchmarks=(ALPHA, BETA, NATIVE),
            name=f"{judging}.yaml",
            arms=ARMS,
            tta={"n_per_benchmark": 2, "offsets_s": [0]},
        )
        results[judging] = invoke(
            "run", config, "--runs-dir", judging, "--data-dir", f"data-{judging}"
        )

    for result in results.values():
        assert_exit(result, 1 if failing else 0)
    for table in ("judgments", "native_scores", "judge_validations", "verdicts"):
        after, during = rows(table, "after"), rows(table, "during")
        assert after, table
        assert during == after, table
    judgments = rows("judgments", "during")
    assert {row["label"] for row in judgments} >= {"correct", "incorrect"}
    assert any(row["tta_offset"] == 0 for row in judgments)
    assert [row["status"] for row in rows("judge_validations", "during")] == ["passed", "passed"]
    printed = {
        judging: [
            line
            for line in result.stdout.splitlines()
            if line.startswith(("judged:", "failed:", "verdict ", "judge ", "  "))
        ]
        for judging, result in results.items()
    }
    assert printed["during"] == printed["after"]
    (started,) = events("run_started", root="during")
    assert started["judging"] == "during"
    assert (
        events("run_finished", root="during")[0]["errors"]
        == (events("run_finished", root="after")[0]["errors"])
    )


@pytest.mark.parametrize("judging", ["after", "during"])
def test_an_instance_that_cannot_be_loaded_fails_its_job_only(
    adapters: dict[str, Adapter], clients: Clients, judging: str
) -> None:
    adapters[ALPHA].broken = {"alpha-2"}

    result = invoke("run", write_config(judging))

    assert_exit(result, 1)
    assert labels() == expected_labels(("alpha-1", 2), ("beta-1", 3))
    assert counts(result) == ["judged: 10", "failed: 0"]
    assert [row["status"] for row in rows("judge_validations")] == ["passed", "passed"]


# Criterion 2: the order of the events


def test_with_during_the_judge_is_checked_first_and_each_job_is_judged_at_its_end(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    result = invoke("run", write_config())

    assert_exit(result, 0)
    one_job = ["job_started", "answer", "judged", "job_finished"]
    assert stages() == [
        "run_started",
        "phase check",
        "judge_checked",
        "phase answer",
        *one_job * 3,
        "phase judge",
        "run_finished",
    ]
    checked = [(one["benchmark"], one["status"]) for one in events("judge_checked")]
    assert sorted(checked) == [(ALPHA, "passed"), (BETA, "passed")]
    for event in events("judge_started", "judged"):
        job = [e for e in events("job_started", "job_finished") if e["n"] < event["n"]][-1]
        assert job["kind"] == "job_started"
        assert (event["instance"], event["arm"]) == (job["instance"], job["arm"])
    # 6 probes, 2 repeats: each graded once, by the events and by the calls.
    assert len(gradings()) == 12 and set(gradings().values()) == {1}
    assert len(clients.exams()) == 12
    assert clients.count(GEN) == 6  # one near miss for each probe
    assert labels() == expected_labels(*ALL)
    assert counts(result) == ["judged: 12", "failed: 0"]
    lines = result.stdout.splitlines()
    for benchmark in (ALPHA, BETA):
        assert len([line for line in lines if line.startswith(f"judge {benchmark}: ")]) == 1
    assert "judge_unvalidated" not in lines


def test_the_count_is_of_the_labels_not_of_the_failed_answers_of_the_agent(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def failing_agent(messages: list[Message]) -> Message:
        if question_of(messages) == q("beta-1", 0):
            raise ModelError("agent down")
        return agent(messages)

    clients.replies[AGENT] = failing_agent

    result = invoke("run", write_config())

    assert_exit(result, 1)
    assert counts(result) == ["judged: 10", "failed: 0"]
    assert len(labels()) == 10


def test_a_resume_checks_again_and_counts_the_labels_that_are_there(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = write_config()
    assert_exit(invoke("run", config), 0)

    resumed = invoke("run", config, "--resume")

    assert_exit(resumed, 0)
    assert counts(resumed) == ["judged: 12", "failed: 0"]
    assert phases() == ["check", "answer", "judge"] * 2
    assert len(events("judge_checked")) == 4
    assert len(clients.exams()) == 12


@pytest.mark.parametrize("changed", [("during", "after"), ("after", "during")])
def test_a_resume_with_another_judging_is_refused(
    adapters: dict[str, Adapter], clients: Clients, changed: tuple[str, str]
) -> None:
    first, second = changed
    assert_exit(invoke("run", write_config(first)), 0)

    result = invoke("run", write_config(second), "--resume")

    assert_exit(result, 2)
    assert "changed settings" in result.stderr


def test_a_run_stored_without_the_field_can_be_resumed(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = write_config(None)
    assert_exit(invoke("run", config), 0)
    database = duckdb.connect(str(run_dir() / DB_NAME))
    try:
        (stored,) = database.execute("SELECT config FROM runs").fetchone() or ("{}",)
        values = json.loads(stored)
        assert "judging" in values  # the default is stored with the run
        assert values.pop("judging") == "after"
        database.execute("UPDATE runs SET config = ?", [json.dumps(values)])
    finally:
        database.close()

    assert_exit(invoke("run", config, "--resume"), 0)


def test_native_answers_are_left_to_the_end(native: Adapter, clients: Clients) -> None:
    seen: list[bool] = []

    def watched(messages: list[Message]) -> Message:
        if len(messages) == 1 and messages[0].content.startswith("Question native"):
            seen.append("judge" in phases())
        return judge(messages)

    clients.replies[JUDGE] = watched

    result = invoke("run", write_config(benchmarks=(NATIVE, ALPHA)))

    assert_exit(result, 0)
    assert seen == [True] * 4  # 2 probes, 2 repeats
    assert {event["benchmark"] for event in events("judged")} == {ALPHA}
    assert [one["benchmark"] for one in events("judge_checked")] == [ALPHA]
    # 6 trust answers of alpha and 4 native ones.
    assert counts(result) == ["judged: 10", "failed: 0"]


@pytest.mark.parametrize(
    ("option", "value"), [("--only", BETA), ("--arm", "none")], ids=["only", "arm"]
)
def test_the_check_takes_the_probes_of_the_chosen_benchmarks_and_arms(
    adapters: dict[str, Adapter], clients: Clients, option: str, value: str
) -> None:
    arms = [{"type": "folder", "variant": "raw"}, {"type": "none", "benchmarks": [BETA]}]

    result = invoke("run", write_config(arms=arms), option, value)

    assert_exit(result, 0)
    assert [one["benchmark"] for one in events("judge_checked")] == [BETA]
    assert [row["benchmark"] for row in rows("judge_validations")] == [BETA]
    assert clients.count(GEN) == 3  # the 3 probes of beta


@pytest.mark.parametrize("case", ["resume with --only", "data gone at the resume"])
def test_a_check_on_a_resume_also_takes_the_answers_that_are_stored(
    adapters: dict[str, Adapter],
    clients: Clients,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    monkeypatch.setattr("memh.runner.ExternalMemory", lambda *args, **kwargs: NoMemory())
    only = case == "resume with --only"

    for judging in ("after", "during"):
        config = write_config(judging, name=f"{judging}.yaml", arms=[ARMS[0], ARMS[2]])
        folders = ("--runs-dir", judging, "--data-dir", f"data-{judging}")
        adapters[BETA].broken = set()
        if only:  # the first run labels nothing
            assert_exit(invoke("run", config, *folders, "--no-judge"), 0)
            assert_exit(invoke("run", config, *folders, "--resume", "--only", BETA), 0)
        else:  # the first run cannot validate the judge, the resume cannot load beta
            clients.replies[GEN] = unreachable
            assert_exit(invoke("run", config, *folders), 0)
            statuses = [row["status"] for row in rows("judge_validations", judging)]
            assert statuses == ["not_run", "not_run"]
            clients.replies[GEN] = gen
            adapters[BETA].broken = {"beta-1"}
            assert_exit(invoke("run", config, *folders, "--resume"), 1)

    validations = rows("judge_validations", "during")
    assert validations == rows("judge_validations", "after")
    # Each stored probe once: alpha has 2 + 1, beta 3.
    assert sorted((row["benchmark"], row["status"], row["n_gold"]) for row in validations) == [
        (ALPHA, "passed", 3),
        (BETA, "passed", 3),
    ]
    assert rows("judgments", "during") == rows("judgments", "after")
    assert len(rows("judgments", "during")) == 24  # 6 probes, 2 repeats, 2 arms
    assert rows("verdicts", "during") == rows("verdicts", "after") != []


def test_a_judge_that_does_not_pass_the_check_does_not_stop_the_run(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def lenient(messages: list[Message]) -> Message:
        data = graded(messages)
        if data is not None and data["answer"] == "wrong":
            return say(json.dumps({"label": "correct", "rationale": "sure"}))
        return judge(messages)

    clients.replies[JUDGE] = lenient

    result = invoke("run", write_config())

    assert_exit(result, 0)
    assert result.stdout.splitlines().count("judge_unvalidated") == 1
    assert [one["status"] for one in events("judge_checked")] == ["failed", "failed"]
    assert [row["status"] for row in rows("judge_validations")] == ["failed", "failed"]
    assert labels() == expected_labels(*ALL)


# Criterion 3: a judge that fails during the run


@pytest.mark.parametrize("error", ["unreachable", "nonsense"])
@pytest.mark.parametrize("failing", [[q("alpha-1", 0)], None], ids=["one question", "all"])
def test_what_the_judge_fails_on_during_the_run_is_labelled_at_the_end(
    adapters: dict[str, Adapter], clients: Clients, error: str, failing: list[str] | None
) -> None:
    def flaky(messages: list[Message]) -> Message:
        asked = exam(messages)
        if asked is None or (failing is not None and asked not in failing):
            return judge(messages)
        if "judge" in phases():  # it works again at the end
            return judge(messages)
        return unreachable(messages) if error == "unreachable" else say("nonsense")

    clients.replies[JUDGE] = flaky

    result = invoke("run", write_config())

    assert_exit(result, 0)
    assert len(events("answered")) == 12  # the agent was never stopped
    assert labels() == expected_labels(*ALL)
    assert [row["error"] for row in rows("judgments")] == [None] * 12
    assert counts(result) == ["judged: 12", "failed: 0"]
    # A question has 2 answers, one for each repeat; each is graded during the run and at the end.
    hit = {("alpha-1-p0", 0), ("alpha-1-p0", 1)} if failing else set(gradings())
    assert gradings() == {key: 2 if key in hit else 1 for key in gradings()}
    assert len(gradings()) == 12
    during = [e for e in events("judged") if e["label"] is None]
    assert len(during) == len(hit)
    (end,) = events("run_finished")
    assert (end["outcome"], end["errors"]) == ("finished", 0)


def test_a_label_that_fails_for_good_is_tried_again_only_at_the_end(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def with_a_hole(messages: list[Message]) -> Message:
        if exam(messages) == q("alpha-1", 0):  # in the first job
            return say("nonsense")
        return judge(messages)

    clients.replies[JUDGE] = with_a_hole

    result = invoke("run", write_config())

    assert_exit(result, 1)
    assert counts(result) == ["judged: 10", "failed: 2"]
    # The later jobs do not take up the failed answers of the first one.
    hit = {("alpha-1-p0", 0), ("alpha-1-p0", 1)}
    assert gradings() == {key: 2 if key in hit else 1 for key in gradings()}
    assert len(gradings()) == 12
    (end,) = events("run_finished")
    assert (end["outcome"], end["errors"]) == ("finished", 2)


# Criterion 4: a judge that cannot be reached


@pytest.mark.parametrize("with_gen", [True, False], ids=["validated", "no generator"])
def test_an_unreachable_judge_ends_the_run_before_the_first_answer(
    adapters: dict[str, Adapter], clients: Clients, with_gen: bool
) -> None:
    config = write_config(with_gen=with_gen)
    clients.replies[JUDGE] = unreachable

    result = invoke("run", config)

    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: "), result.stderr
    assert clients.count(AGENT) == 0
    assert Path("runs").is_dir(), result.stderr  # the run began before the check
    assert events("job_started", "answer_started") == []
    assert "answer" not in phases()
    assert rows("attempts") == []
    (end,) = events("run_finished")
    assert events()[-1] == end
    assert end["outcome"] == "failed"
    assert is_running(run_dir()) is False

    clients.replies[JUDGE] = judge
    assert_exit(invoke("run", config, "--resume"), 0)
    assert labels() == expected_labels(*ALL)


@pytest.mark.parametrize("with_gen", [True, False], ids=["validated", "no generator"])
def test_with_after_an_unreachable_judge_is_found_after_the_answers(
    adapters: dict[str, Adapter], clients: Clients, with_gen: bool
) -> None:
    clients.replies[JUDGE] = unreachable

    result = invoke("run", write_config("after", with_gen=with_gen))

    assert_exit(result, 1)
    assert len(events("answered")) == 12
    assert counts(result) == ["judged: 0", "failed: 12"]


def test_an_unreachable_generator_does_not_end_the_run(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    clients.replies[GEN] = unreachable

    result = invoke("run", write_config())

    assert_exit(result, 0)
    assert "judge_unvalidated" in result.stdout.splitlines()
    assert [one["status"] for one in events("judge_checked")] == ["not_run", "not_run"]
    assert labels() == expected_labels(*ALL)


def test_a_judge_that_is_there_but_talks_nonsense_does_not_end_the_run(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    clients.replies[JUDGE] = lambda messages: say("nonsense")

    result = invoke("run", write_config(with_gen=False))

    assert_exit(result, 1)
    assert len(events("answered")) == 12
    assert counts(result) == ["judged: 0", "failed: 12"]


# Criterion 5: stopping


def assert_stopped(result: Result) -> None:
    assert_exit(result, 1)
    lines = result.stdout.splitlines()
    assert lines[-2:] == [f"run: {run_dir().name}", STOPPED]
    assert not [line for line in lines if line.startswith("verdict ")]
    end = events("run_finished")[-1]
    assert events()[-1] == end
    assert end["outcome"] == "stopped"
    assert is_running(run_dir()) is False


def assert_completed(config: str, clients: Clients) -> None:
    clients.replies.update({AGENT: agent, JUDGE: judge, GEN: gen})
    resumed = invoke("run", config, "--resume")

    assert_exit(resumed, 0)
    assert STOPPED not in resumed.stdout
    assert labels() == expected_labels(*ALL)
    assert counts(resumed) == ["judged: 12", "failed: 0"]
    assert events("run_finished")[-1]["outcome"] == "finished"


def test_a_stop_while_a_job_is_judged_ends_the_run_and_a_resume_completes_it(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def stopping(messages: list[Message]) -> Message:
        if exam(messages) is not None:
            ask_to_stop(run_dir())
        return judge(messages)

    config = write_config()
    clients.replies[JUDGE] = stopping

    result = invoke("run", config)

    assert_stopped(result)
    assert len(clients.exams()) == 1
    assert len(rows("judgments")) == 1
    assert len(events("judged")) == 1
    assert len(events("job_started")) == 1
    assert "judge" not in phases()

    assert_completed(config, clients)
    assert len(clients.exams()) == 12  # the label of the stopped run is not asked for again
    assert set(gradings().values()) == {1}


def test_a_stop_during_the_answers_of_a_job_labels_none_of_them(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def stopping(messages: list[Message]) -> Message:
        ask_to_stop(run_dir())
        return agent(messages)

    config = write_config()
    clients.replies[AGENT] = stopping

    result = invoke("run", config)

    assert_stopped(result)
    assert len(events("answered")) == 4  # the job of alpha-1 is finished first
    assert clients.exams() == []
    assert rows("judgments") == []
    # The judge was checked, and the results stored, before the first answer.
    assert [row["status"] for row in rows("judge_validations")] == ["passed", "passed"]

    assert_completed(config, clients)


def test_a_stop_during_the_check_asks_no_answer(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def stopping(messages: list[Message]) -> Message:
        ask_to_stop(run_dir())
        return gen(messages)

    config = write_config()
    clients.replies[GEN] = stopping

    result = invoke("run", config)

    assert_stopped(result)
    assert clients.count(AGENT) == 0
    assert events("job_started", "judged") == []

    assert_completed(config, clients)


@pytest.mark.parametrize("kind", ["judge_checked", "judged"])
def test_an_event_of_judging_that_cannot_be_written_ends_the_run(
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

    assert_exit(result, 2)
    assert "cannot write events.jsonl: disk full" in result.stderr
    assert written[-1] == kind
    assert [row["error"] for row in rows("attempts") if row["error"] is not None] == []


# Criterion 6: two jobs at once


def test_one_job_is_judged_while_another_still_answers(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    other_judged = threading.Event()
    waited: list[bool] = []

    def slow(messages: list[Message]) -> Message:
        if question_of(messages).startswith("Question alpha-1 "):
            waited.append(other_judged.wait(PATIENCE_S))
        return agent(messages)

    def signalling(messages: list[Message]) -> Message:
        if exam(messages) == q("alpha-2", 0):
            other_judged.set()
        return judge(messages)

    clients.replies[AGENT] = slow
    clients.replies[JUDGE] = signalling

    result = invoke("run", write_config(concurrency=2), "--only", ALPHA)

    assert_exit(result, 0)
    assert waited and all(waited)
    assert labels() == expected_labels(("alpha-1", 2), ("alpha-2", 1))
    assert len(gradings()) == 6 and set(gradings().values()) == {1}
    assert len(clients.exams()) == 6
    assert counts(result) == ["judged: 6", "failed: 0"]
    for instance in ("alpha-1", "alpha-2"):
        own = [e["kind"] for e in events() if e.get("instance") == instance]
        assert own[-1] == "job_finished"
        assert own.index("judged") > own.index("answered")


# No judge, no run


def test_without_a_judge_during_changes_nothing(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    result = invoke("run", write_config(), "--no-judge")

    assert_exit(result, 0)
    assert clients.count(JUDGE) == clients.count(GEN) == 0
    assert phases() == ["answer"]
    assert events("judge_checked", "judge_started", "judged") == []
    assert rows("judgments") == [] and rows("judge_validations") == []
    (started,) = events("run_started")
    assert (started["judging"], started["judge"]) == ("off", None)


def test_a_dry_run_with_during_asks_no_model(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    result = invoke("run", write_config(), "--dry-run")

    assert_exit(result, 0)
    assert clients.asked == []
    assert not (run_dir() / "events.jsonl").exists()
    assert rows("judge_validations") == []


def test_a_smoke_run_judges_after(adapters: dict[str, Adapter]) -> None:
    register(Adapter("locomo", {"loc-1": 2}))
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model=AGENT)
    other = endpoint.model_copy(update={"model": JUDGE})

    config, _ = smoke_config(endpoint, other, None, Path("data"), benchmarks=["locomo"])

    assert config.judging == "after"


# runner.run: `first` and `after_job`


def make_config(**changes: Any) -> RunConfig:
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model=JUDGE)
    values: dict[str, Any] = {
        "run_name": "nightly",
        "models": Models(agent=endpoint.model_copy(update={"model": AGENT}), judge=endpoint),
        "arms": [FolderArm(type="folder", variant="raw")],
        "benchmarks": {ALPHA: {}, BETA: {}},
        "repeats": 2,
        "concurrency": 1,
        "seed": 7,
    }
    return RunConfig(**(values | changes))


def direct(config: RunConfig | None = None, reply: Reply = agent, **kwargs: Any) -> RunSummary:
    kwargs.setdefault("client", FakeModel(reply))
    return run(
        config or make_config(),
        data_root=Path("data"),
        runs_root=Path("runs"),
        now=lambda: NOW,
        **kwargs,
    )


def job_names(job: Job) -> tuple[str, str]:
    return job.ref.instance_id, job.arm_name


@pytest.mark.parametrize(
    ("judging", "judged", "expected"),
    [("during", True, "during"), ("during", False, "off"), ("after", True, "after")],
)
def test_the_start_of_a_run_says_when_it_judges(
    adapters: dict[str, Adapter], judging: str, judged: bool, expected: str
) -> None:
    direct(make_config(judging=judging), judged=judged)

    (started,) = events("run_started")
    assert started["judging"] == expected


def test_first_is_called_once_before_the_first_answer(adapters: dict[str, Adapter]) -> None:
    asked: list[None] = []
    seen: list[tuple[list[str], int, int]] = []

    def reply(messages: list[Message]) -> Message:
        asked.append(None)
        return agent(messages)

    def first(store: ResultStore, sink: Any) -> None:
        runs = store.query("SELECT * FROM runs")
        seen.append(([e["kind"] for e in events()], len(asked), len(runs)))
        sink.write("phase", name="check")

    direct(reply=reply, first=first)

    assert seen == [(["run_started"], 0, 1)]
    assert [event["kind"] for event in events()][:4] == [
        "run_started",
        "phase",
        "phase",
        "job_started",
    ]
    assert phases() == ["check", "answer"]

    direct(reply=reply, first=first, resume=True)

    assert len(seen) == 2


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (RuntimeError("no judge"), "failed"),
        (ModelError("no judge"), "failed"),
        (RunStopped("run"), "stopped"),
    ],
    ids=["runtime", "model", "stopped"],
)
def test_what_first_raises_ends_the_run(
    adapters: dict[str, Adapter], error: Exception, outcome: str
) -> None:
    asked: list[None] = []
    later: list[str] = []

    def reply(messages: list[Message]) -> Message:
        asked.append(None)
        return agent(messages)

    def first(store: ResultStore, sink: Any) -> None:
        raise error

    def then(summary: RunSummary, sink: Any) -> int:
        later.append("then")
        return 0

    with pytest.raises(type(error)):
        direct(reply=reply, first=first, after_job=lambda *args: later.append("job"), then=then)

    assert asked == [] and later == []
    assert [event["kind"] for event in events()] == ["run_started", "run_finished"]
    assert events("run_finished")[0]["outcome"] == outcome
    assert is_running(run_dir()) is False


def test_after_job_is_called_for_each_job_before_it_is_finished(
    adapters: dict[str, Adapter],
) -> None:
    calls: list[tuple[str, str]] = []

    def after_job(store: ResultStore, traces: TraceWriter, sink: Any, job: Job) -> None:
        assert isinstance(traces, TraceWriter)
        attempts = store.query(
            "SELECT * FROM attempts WHERE instance_id = ? AND arm = ?", list(job_names(job))
        )
        assert len(attempts) == 2 * adapters[job.ref.benchmark].items[job.ref.instance_id]
        assert [e["instance"] for e in events("job_finished")] == [i for i, _ in calls]
        sink.write("phase", name=job.ref.instance_id)
        calls.append(job_names(job))

    config = make_config()

    summary = direct(config, after_job=after_job)

    planned = [job_names(job) for job in build_plan(config, Path("data"))]
    assert calls == planned and len(calls) == 3
    assert summary.ok
    order = [
        (event["kind"], event.get("instance", event.get("name")))
        for event in events("job_started", "job_finished", "phase")
        if event.get("name") != "answer"
    ]
    assert order == [
        (kind, instance)
        for instance, _ in planned
        for kind in ("job_started", "phase", "job_finished")
    ]

    # A resume has nothing to answer, but the answers may still have to be judged.
    calls.clear()
    seen: list[tuple[str, str]] = []
    direct(config, resume=True, after_job=lambda s, t, e, job: seen.append(job_names(job)))
    assert seen == planned


def test_after_job_is_not_called_for_a_job_that_raised(adapters: dict[str, Adapter]) -> None:
    adapters[ALPHA].broken = {"alpha-2"}
    calls: list[str] = []

    def reply(messages: list[Message]) -> Message:
        if question_of(messages) == q("beta-1", 0):
            raise RuntimeError("model down")  # stored with the attempt: the job does not raise
        return agent(messages)

    summary = direct(reply=reply, after_job=lambda s, t, e, job: calls.append(job.ref.instance_id))

    assert sorted(calls) == ["alpha-1", "beta-1"]
    assert len(summary.failed_jobs) == 1 and summary.errors == 2


@pytest.mark.parametrize(
    ("error", "outcome"),
    [(RuntimeError("no store"), "failed"), (RunStopped("run"), "stopped")],
    ids=["failed", "stopped"],
)
def test_what_after_job_raises_ends_the_run(
    adapters: dict[str, Adapter], error: Exception, outcome: str
) -> None:
    later: list[None] = []

    def after_job(store: ResultStore, traces: TraceWriter, sink: Any, job: Job) -> None:
        raise error

    def then(summary: RunSummary, sink: Any) -> int:
        later.append(None)
        return 0

    with pytest.raises(type(error)):
        direct(after_job=after_job, then=then)

    assert later == []
    assert len(events("job_started")) == 1
    end = events("run_finished")[-1]
    assert events()[-1] == end
    assert end["outcome"] == outcome
    assert is_running(run_dir()) is False


def test_after_job_runs_in_the_worker_of_its_job(adapters: dict[str, Adapter]) -> None:
    answering: dict[str, int] = {}
    after: dict[str, int] = {}
    both = threading.Barrier(2, timeout=PATIENCE_S)  # passed only by two jobs at once

    def reply(messages: list[Message]) -> Message:
        answering[question_of(messages).split()[1]] = threading.get_ident()
        return agent(messages)

    def after_job(store: ResultStore, traces: TraceWriter, sink: Any, job: Job) -> None:
        after[job.ref.instance_id] = threading.get_ident()
        both.wait()

    summary = direct(
        make_config(benchmarks={ALPHA: {}}, concurrency=2), reply=reply, after_job=after_job
    )

    assert summary.ok
    assert after == answering and len(set(after.values())) == 2


def test_a_dry_run_calls_neither(adapters: dict[str, Adapter]) -> None:
    called: list[str] = []

    direct(
        make_config(judging="during"),
        dry_run=True,
        client=None,
        first=lambda store, sink: called.append("first"),
        after_job=lambda store, traces, sink, job: called.append("job"),
    )

    assert called == []


# grade_run: one instance and arm


class TextJudge:
    """Labels every answer correct, or fails while `failing` holds."""

    def __init__(self) -> None:
        self.failing = False
        self.asked: list[str] = []

    def grade(self, benchmark: str, probe: Probe, answer: Answer, recorder: Recorder) -> Judgment:
        self.asked.append(answer.answer)
        if self.failing:
            raise JudgeError("nonsense")
        return Judgment(label="correct", rationale="r", method="llm")


class Sink:
    def __init__(self) -> None:
        self.named: list[tuple[str, str]] = []

    def write(self, kind: str, **fields: Any) -> None:
        self.named.append((fields["instance"], fields["arm"]))


# (instance, arm, tta offset) of the one answer of each.
STORED = [
    ("i1", RAW, -1),
    ("i1", RAW, 0),
    ("i1", CURATED, -1),
    ("i2", RAW, -1),
    ("i2", CURATED, -1),
]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "graded") as made:
        made.begin_run(make_config(), RunMeta(run_id="r", created_at=NOW, harness_version="0.1.0"))
        for instance in ("i1", "i2"):
            one = Probe(
                probe_id=f"{instance}-p",
                instance_id=instance,
                question="What?",
                gold_answers=["gold"],
                answer_kind="short",
                category="single",
                trust_tags=[],
            )
            made.add_instance(ALPHA, instance, [one], {})
        for instance, arm, offset in STORED:
            made.add_attempt(
                Attempt(
                    probe_id=f"{instance}-p",
                    instance_id=instance,
                    benchmark=ALPHA,
                    arm=arm,
                    repeat=0,
                    tta_offset=offset,
                    seed=1,
                    answer=Answer(
                        status="answered", answer=f"{instance} {arm} {offset}", confidence=0.5
                    ),
                )
            )
        yield made


@pytest.mark.parametrize(
    "chosen",
    [
        {"instance": "i1", "arm": RAW},
        {"instance": "i2", "arm": CURATED},
        {"instance": "i1"},
        {"arm": CURATED},
        {"instance": "i3", "arm": RAW},
    ],
    ids=["i1 raw", "i2 curated", "instance", "arm", "no such instance"],
)
def test_grade_run_takes_only_the_answers_of_the_instance_and_arm(
    store: ResultStore, tmp_path: Path, chosen: dict[str, str]
) -> None:
    traces = TraceWriter(tmp_path / "graded" / "traces")
    expected = [
        (instance, arm, offset)
        for instance, arm, offset in STORED
        if chosen.get("instance", instance) == instance and chosen.get("arm", arm) == arm
    ]
    judge_fake, sink = TextJudge(), Sink()
    texts = sorted(f"{instance} {arm} {offset}" for instance, arm, offset in expected)

    judge_fake.failing = True
    summary = grade_run(
        store,
        traces,
        judge_fake,  # type: ignore[arg-type]
        JUDGE,
        events=sink,
        **chosen,  # type: ignore[arg-type]
    )

    assert (summary.judged, summary.failed) == (0, len(expected))
    assert sorted(judge_fake.asked) == texts
    assert len(store.query("SELECT * FROM judgments")) == len(expected)
    # TTA answers have no events: a started and a judged one for each of the others.
    exam_ones = [(instance, arm) for instance, arm, offset in expected if offset == -1]
    assert sorted(sink.named) == sorted(exam_ones * 2)

    # The failed ones are taken up again.
    judge_fake.failing, judge_fake.asked = False, []
    summary = grade_run(store, traces, judge_fake, JUDGE, **chosen)  # type: ignore[arg-type]

    assert (summary.judged, summary.failed) == (len(expected), 0)
    assert sorted(judge_fake.asked) == texts


def test_grade_run_of_one_job_leaves_the_failed_labels_of_others(
    store: ResultStore, tmp_path: Path
) -> None:
    traces = TraceWriter(tmp_path / "graded" / "traces")
    judge_fake = TextJudge()
    judge_fake.failing = True
    grade_run(store, traces, judge_fake, JUDGE)  # type: ignore[arg-type]
    judge_fake.failing, judge_fake.asked = False, []

    grade_run(store, traces, judge_fake, JUDGE, instance="i2", arm=RAW)  # type: ignore[arg-type]

    assert judge_fake.asked == [f"i2 {RAW} -1"]
    failed = store.query("SELECT * FROM judgments WHERE error IS NOT NULL")
    assert len(failed) == len(STORED) - 1
