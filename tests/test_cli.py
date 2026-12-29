"""Tests for memh.cli: fetch-data, run and report, with fake models and data."""

import errno
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
import typer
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
from memh.benchmarks.native import register_trust_scorer, trust_scorers
from memh.cli import app
from memh.config import ModelEndpoint, load_config
from memh.envs.base import EnvInstance
from memh.judge.base import JudgeError
from memh.models.base import ModelClient, ModelError
from memh.models.fake import FakeModel, say, use
from memh.schema import Answer, Message, Probe, QAEpisode, Source
from memh.store import ResultStore, RunMeta, StoreError
from memh.trace import Recorder

ALPHA, BETA = "cli-alpha", "cli-beta"
ARM = "folder-raw"
AGENT, JUDGE = "agent-model", "judge-model"
TIMEOUT = 5.0


# Fakes


class Adapter:
    """A benchmark of made-up instances: `items` maps an instance to (sources, probes)."""

    kind: Literal["qa", "env"] = "qa"

    def __init__(
        self,
        name: str,
        items: dict[str, tuple[list[str], int]] | None = None,
        *,
        files: int = 0,
        licence: str = "none",
        scheme: str = "https",
    ) -> None:
        self.name = name
        self.items = items or {}
        self.licence = licence
        self.scheme = scheme
        self.contents = [f"{name} file {index}".encode() for index in range(files)]
        self.options: list[dict[str, Any]] = []
        self.failures: dict[str, Exception] = {}
        self.missing_data = False

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        self.options.append(dict(opts))
        return [
            DataFile(
                url=f"{self.scheme}://data.invalid/{self.name}/{index}",
                sha256=hashlib.sha256(content).hexdigest(),
                path=f"file{index}.txt",
                licence=self.licence,
            )
            for index, content in enumerate(self.contents)
        ]

    def place(self, data_root: Path) -> None:
        """Put the files where a download would, so that none is needed."""
        (data_root / self.name).mkdir(parents=True, exist_ok=True)
        for index, content in enumerate(self.contents):
            (data_root / self.name / f"file{index}.txt").write_bytes(content)

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        if self.missing_data:
            raise FileNotFoundError(f"no data in {data_dir}")
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.items]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        if ref.instance_id in self.failures:
            raise self.failures[ref.instance_id]
        contents, count = self.items[ref.instance_id]
        sources = [
            Source(
                source_id=f"src-{index}",
                instance_id=ref.instance_id,
                platform="chat",
                participants=["ann"],
                content=content,
            )
            for index, content in enumerate(contents)
        ]
        probes = [
            Probe(
                probe_id=f"{ref.instance_id}-p{number}",
                instance_id=ref.instance_id,
                question=question(ref.instance_id, number),
                gold_answers=["gold"],
                answer_kind="short",
                category="single",
                trust_tags=[],
            )
            for number in range(count)
        ]
        return LoadedEpisode(
            episode=QAEpisode(instance=ref.instance_id, sources=sources, probes=probes),
            source_map={source.source_id: source.source_id for source in sources},
        )


def question(instance: str, number: int) -> str:
    return f"Question {number} of {instance}?"


def submit(messages: list[Message]) -> Message:
    args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def correct(messages: list[Message]) -> Message:
    return say(json.dumps({"label": "correct", "rationale": "ok"}))


def question_of(messages: list[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def judged_question(messages: list[Message]) -> str:
    return str(json.loads(messages[1].content)["question"])


class Clients:
    """Stands in for `OpenAIClient`: one fake model per endpoint."""

    def __init__(self) -> None:
        self.built: list[str] = []
        self.refused: set[str] = set()
        self.agent_reply: Callable[[list[Message]], Message] = submit
        self.judge_reply: Callable[[list[Message]], Message] = correct
        self.agents: list[FakeModel] = []
        self.judges: list[FakeModel] = []

    def __call__(self, endpoint: ModelEndpoint) -> FakeModel:
        if endpoint.model in self.refused:
            raise ModelError(f"cannot build a client for {endpoint.model}")
        self.built.append(endpoint.model)
        if endpoint.model == AGENT:
            made = FakeModel(lambda messages: self.agent_reply(messages), model=AGENT)
            self.agents.append(made)
        else:
            made = FakeModel(lambda messages: self.judge_reply(messages), model=endpoint.model)
            self.judges.append(made)
        return made

    def agent_calls(self) -> int:
        return sum(len(model.calls) for model in self.agents)

    def judge_calls(self) -> int:
        return sum(len(model.calls) for model in self.judges)


def no_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("a test tried to use the network")


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Only the fake benchmarks are registered, and nothing can leave the machine."""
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


# Alpha has 2 + 1 probes, beta 3; with 2 repeats that is 3 jobs and 12 units.
@pytest.fixture
def adapters() -> dict[str, Adapter]:
    made = {
        ALPHA: Adapter(ALPHA, {"alpha-1": (["abcde"], 2), "alpha-2": (["fghij"], 1)}),
        BETA: Adapter(BETA, {"beta-1": (["wxyz"], 3)}),
    }
    for adapter in made.values():
        register(adapter)
    return made


def write_config(path: Path = Path("run.yaml"), **changes: Any) -> str:
    endpoint = {"base_url": "http://model.invalid/v1"}
    values: dict[str, Any] = {
        "run_name": "nightly",
        "models": {
            "agent": endpoint | {"model": AGENT},
            "judge": endpoint | {"model": JUDGE},
        },
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {ALPHA: {}, BETA: {}},
        "repeats": 2,
        "concurrency": 2,
        "seed": 7,
    }
    path.write_text(yaml.safe_dump(values | changes, sort_keys=False), encoding="utf-8")
    return str(path)


def keyed_models(agent_key: str, judge_key: str) -> dict[str, Any]:
    base = {"base_url": "http://model.invalid/v1"}
    return {
        "agent": base | {"model": AGENT, "api_key_env": agent_key},
        "judge": base | {"model": JUDGE, "api_key_env": judge_key},
    }


def invoke(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def assert_exit(result: Result, code: int) -> None:
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output


def assert_error(result: Result, *mentions: str) -> None:
    """An expected problem: exit code 2 and one `error:` line on stderr."""
    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("error: "), lines[0]
    for text in mentions:
        assert text in lines[0]


def has_count(text: str, label: str, count: int) -> bool:
    """`label: count`."""
    return re.search(rf"\b{label}: {count}\b", text) is not None


def run_dirs(root: Path = Path("runs")) -> list[Path]:
    """All that is in a runs directory, without the measured times."""
    if not root.exists():
        return []
    return sorted(path for path in root.iterdir() if path.name != "timings.json")


def table_rows(run_dir: Path, table: str) -> list[dict[str, Any]]:
    with ResultStore(run_dir) as store:
        return store.query(f"SELECT * FROM {table}")


# Verdicts. External arms cannot run yet, so `--arm` keeps the run to the folder; each external
# arm of the config gets its verdict all the same.


def with_external_arms(*names: str, **changes: Any) -> str:
    external = [
        {"type": "external", "name": name, "mcp": "stdio:x", "control": "http://x.invalid"}
        for name in names
    ]
    arms = [{"type": "folder", "variant": "raw"}, *external]
    return write_config(arms=arms, **changes)


def stored_verdicts(run_dir: Path) -> list[tuple[str, str, str]]:
    with ResultStore(run_dir) as store:
        return store.verdicts()


def printed_verdicts(stdout: str) -> list[tuple[str, list[str]]]:
    """Each `verdict` line with the indented lines under it."""
    found: list[tuple[str, list[str]]] = []
    inside = False
    for line in stdout.splitlines():
        if line.startswith("verdict "):
            found.append((line, []))
            inside = True
        elif inside and line.startswith("  "):
            found[-1][1].append(line)
        else:
            inside = False
    return found


def test_run_ends_with_the_verdict_of_each_external_arm(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    # Without a generator model the judge cannot be validated, so the verdicts are withheld.
    config = with_external_arms("mem-b", "mem-a")

    result = invoke("run", config, "--arm", ARM)

    assert_exit(result, 0)  # the verdict does not change the exit code
    printed = printed_verdicts(result.stdout)
    assert [line for line, _ in printed] == [
        "verdict mem-b: WITHHELD",
        "verdict mem-a: WITHHELD",
    ]
    (run_dir,) = run_dirs()
    rows = stored_verdicts(run_dir)
    assert [(arm, outcome) for arm, outcome, _ in rows] == [
        ("mem-b", "WITHHELD"),
        ("mem-a", "WITHHELD"),
    ]
    for (_, reasons), (arm, _, detail) in zip(printed, rows, strict=True):
        stored = json.loads(detail)
        assert stored["arm"] == arm
        assert reasons == [f"  {reason}" for reason in stored["reasons"]]
        for benchmark in (ALPHA, BETA):
            start = f"  judge not validated for {benchmark}: "
            assert any(line.startswith(start) for line in reasons), reasons
        assert "  accuracy was not measured" in reasons
    lines = result.stdout.splitlines()
    judged = next(index for index, line in enumerate(lines) if line.startswith("judged: "))
    assert lines.index("verdict mem-b: WITHHELD") > judged  # after grading


def test_a_failed_judgment_still_gives_a_verdict(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    clients.judge_reply = lambda messages: say("not json")

    result = invoke("run", with_external_arms("mem-a"), "--arm", ARM)

    assert_exit(result, 1)
    # Nothing was judged, so there is no judgment to distrust and nothing to compare.
    assert [line for line, _ in printed_verdicts(result.stdout)] == ["verdict mem-a: INCONCLUSIVE"]


@pytest.mark.parametrize("flag", ["--no-judge", "--dry-run"])
def test_a_run_without_grading_prints_no_verdict(
    adapters: dict[str, Adapter], clients: Clients, flag: str
) -> None:
    config = with_external_arms("mem-a")
    graded = invoke("run", config, "--arm", ARM)
    assert_exit(graded, 0)
    assert len(printed_verdicts(graded.stdout)) == 1

    result = invoke("run", config, "--arm", ARM, flag)

    assert_exit(result, 0)
    assert "verdict " not in result.stdout


def test_a_stored_verdict_does_not_outlive_new_results(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = with_external_arms("mem-a")
    assert_exit(invoke("run", config, "--arm", ARM, "--only", ALPHA), 0)
    (run_dir,) = run_dirs()
    assert len(stored_verdicts(run_dir)) == 1

    result = invoke("run", config, "--arm", ARM, "--resume", "--no-judge")

    assert_exit(result, 0)
    assert has_count(result.stdout, "units", 12), result.stdout  # beta was added
    assert stored_verdicts(run_dir) == []


def test_a_resumed_run_decides_again(adapters: dict[str, Adapter], clients: Clients) -> None:
    config = with_external_arms("mem-a")
    assert_exit(invoke("run", config, "--arm", ARM, "--only", ALPHA), 0)

    result = invoke("run", config, "--arm", ARM, "--resume")

    assert_exit(result, 0)
    (run_dir,) = run_dirs()
    ((arm, _, detail),) = stored_verdicts(run_dir)
    reasons = json.loads(detail)["reasons"]
    assert arm == "mem-a"
    assert any(reason.startswith(f"judge not validated for {BETA}: ") for reason in reasons)


def test_a_goalpost_with_an_unknown_metric_stops_the_run_before_it_starts(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    goalpost = {
        "baseline": "best_folder_per_metric",
        "trust": {"metrics": ["acuracy"], "rule": "none_worse_and_one_better"},
        "secondary": {"any_of": ["turns_median"], "rule": "significantly_better"},
    }

    result = invoke("run", write_config(goalpost=goalpost))

    assert_error(result, "acuracy", "goalpost.trust.metrics")
    assert run_dirs() == []
    assert clients.agent_calls() == 0


def test_app_is_a_typer_application() -> None:
    assert isinstance(app, typer.Typer)


# run


def test_run_answers_and_judges_every_unit(
    adapters: dict[str, Adapter], clients: Clients, tmp_path: Path
) -> None:
    result = invoke(
        "run",
        write_config(),
        "--data-dir",
        str(tmp_path / "d"),
        "--runs-dir",
        str(tmp_path / "r"),
    )

    assert_exit(result, 0)
    (run_dir,) = run_dirs(tmp_path / "r")
    assert run_dir.name in result.stdout.strip().splitlines()[0]
    for label, count in {"jobs": 3, "units": 12, "done": 12, "errors": 0}.items():
        assert has_count(result.stdout, label, count), (label, result.stdout)
    assert has_count(result.stdout, "judged", 12), result.stdout
    assert has_count(result.stdout, "failed", 0), result.stdout
    assert sorted(clients.built) == [AGENT, JUDGE]
    assert clients.judge_calls() == 12
    judged = table_rows(run_dir, "judgments")
    assert len(judged) == 12
    assert {(row["label"], row["judge_model"]) for row in judged} == {("correct", JUDGE)}
    assert not (tmp_path / "runs").exists()


def test_run_uses_data_and_runs_in_the_working_directory_by_default(
    adapters: dict[str, Adapter], clients: Clients, tmp_path: Path
) -> None:
    data_dirs: list[Path] = []
    load = adapters[ALPHA].load

    def noting(data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        data_dirs.append(data_dir)
        return load(data_dir, ref)

    adapters[ALPHA].load = noting  # type: ignore[method-assign]

    assert_exit(invoke("run", write_config()), 0)

    assert len(run_dirs(tmp_path / "runs")) == 1
    assert {path.resolve() for path in data_dirs} == {(tmp_path / "data" / ALPHA).resolve()}


def test_clients_are_built_before_anything_is_written(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    for refused in (AGENT, JUDGE):
        clients.refused = {refused}

        result = invoke("run", write_config())

        assert_error(result, f"cannot build a client for {refused}")
        assert not Path("runs").exists()
        assert clients.agent_calls() == 0


@pytest.mark.parametrize("unset", ["agent", "judge"])
def test_an_unset_api_key_writes_nothing(
    adapters: dict[str, Adapter], monkeypatch: pytest.MonkeyPatch, unset: str
) -> None:
    # The real client class: it refuses before any request.
    monkeypatch.setenv("MEMH_CLI_AGENT_KEY", "sk-agent-SECRET-111")
    monkeypatch.setenv("MEMH_CLI_JUDGE_KEY", "sk-judge-SECRET-222")
    monkeypatch.delenv(f"MEMH_CLI_{unset.upper()}_KEY")
    models = keyed_models("MEMH_CLI_AGENT_KEY", "MEMH_CLI_JUDGE_KEY")

    result = invoke("run", write_config(models=models))

    assert_error(result, f"MEMH_CLI_{unset.upper()}_KEY")
    assert "SECRET" not in result.output
    assert not Path("runs").exists()


def test_no_judge_builds_no_judge_client(adapters: dict[str, Adapter], clients: Clients) -> None:
    clients.refused = {JUDGE}

    result = invoke("run", write_config(), "--no-judge")

    assert_exit(result, 0)
    assert clients.built == [AGENT]
    (run_dir,) = run_dirs()
    assert len(table_rows(run_dir, "attempts")) == 12
    assert table_rows(run_dir, "judgments") == []


def test_grading_uses_the_configured_concurrency(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    gate = threading.Barrier(3)

    def together(messages: list[Message]) -> Message:
        gate.wait(TIMEOUT)  # 12 judgments: four full groups of three
        return correct(messages)

    clients.judge_reply = together

    result = invoke("run", write_config(concurrency=3))

    assert_exit(result, 0)
    assert has_count(result.stdout, "judged", 12), result.stdout


def test_a_failed_judgment_gives_exit_code_1(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def fail_one(messages: list[Message]) -> Message:
        if judged_question(messages) == question("beta-1", 0):
            return say("not json")  # twice: a JudgeError
        return correct(messages)

    clients.judge_reply = fail_one

    result = invoke("run", write_config())

    assert_exit(result, 1)
    assert has_count(result.stdout, "done", 12), result.stdout
    assert has_count(result.stdout, "judged", 10), result.stdout
    assert has_count(result.stdout, "failed", 2), result.stdout


def test_an_attempt_error_gives_exit_code_1_and_the_rest_is_judged(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def fail_one(messages: list[Message]) -> Message:
        if question_of(messages) == question("beta-1", 1):
            raise ModelError("agent unreachable")
        return submit(messages)

    clients.agent_reply = fail_one

    result = invoke("run", write_config())

    assert_exit(result, 1)
    assert has_count(result.stdout, "done", 10), result.stdout
    assert has_count(result.stdout, "errors", 2), result.stdout
    assert has_count(result.stdout, "judged", 10), result.stdout


def test_a_failed_job_is_listed_with_its_error(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    adapters[BETA].failures["beta-1"] = RuntimeError("disk on fire")

    result = invoke("run", write_config())

    assert_exit(result, 1)
    (line,) = [line for line in result.stdout.splitlines() if "disk on fire" in line]
    assert "beta-1" in line and "RuntimeError" in line
    assert has_count(result.stdout, "judged", 6), result.stdout


def test_resume_continues_the_same_run(adapters: dict[str, Adapter], clients: Clients) -> None:
    config = write_config()

    def fail_one(messages: list[Message]) -> Message:
        if question_of(messages) == question("alpha-2", 0):
            raise ModelError("agent unreachable")
        return submit(messages)

    clients.agent_reply = fail_one
    assert_exit(invoke("run", config), 1)
    (run_dir,) = run_dirs()
    agent_before, judge_before = clients.agent_calls(), clients.judge_calls()
    assert judge_before == 10
    clients.agent_reply = submit

    result = invoke("run", config, "--resume")

    assert_exit(result, 0)
    assert run_dirs() == [run_dir]
    assert run_dir.name in result.stdout.strip().splitlines()[0]
    assert clients.agent_calls() - agent_before == 2
    assert clients.judge_calls() - judge_before == 2
    # The line counts every answer that has a label now, not only those of this pass.
    assert has_count(result.stdout, "judged", 12), result.stdout
    assert len(table_rows(run_dir, "judgments")) == 12


def test_only_and_arm_limit_the_run(adapters: dict[str, Adapter], clients: Clients) -> None:
    result = invoke("run", write_config(), "--only", ALPHA, "--arm", ARM)

    assert_exit(result, 0)
    assert has_count(result.stdout, "units", 6), result.stdout

    both = invoke("run", write_config(), "--only", ALPHA, "--only", BETA)
    assert_exit(both, 0)
    assert has_count(both.stdout, "units", 12), both.stdout


def test_dry_run_prints_the_plan_and_builds_no_client(
    clients: Clients, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 3 + 2 probes in alpha and 7 in beta, 2 repeats: 10 and 14 units, 24 in total.
    # Source tokens are ceil(len / 4): 400 -> 100, 800 -> 200, 148 -> 37; 337 in total.
    register(Adapter(ALPHA, {"a1": (["a" * 400], 3), "a2": (["b" * 800], 2)}))
    register(Adapter(BETA, {"b1": (["c" * 148], 7)}))
    clients.refused = {AGENT, JUDGE}
    monkeypatch.delenv("MEMH_CLI_UNSET_KEY", raising=False)
    models = keyed_models("MEMH_CLI_UNSET_KEY", "MEMH_CLI_UNSET_KEY")

    result = invoke("run", write_config(models=models), "--dry-run")

    assert_exit(result, 0)
    assert clients.built == []
    lines = result.stdout.splitlines()
    for benchmark, instances, units in ((ALPHA, 2, 10), (BETA, 1, 14)):
        (line,) = [line for line in lines if benchmark in line and ARM in line]
        figures = re.findall(r"(?<![\w.-])\d+(?![\w-]|\.\d)", line.replace(",", " "))
        assert str(instances) in figures and str(units) in figures, line
    assert re.search(r"\b24\b", result.stdout), result.stdout
    assert re.search(r"\b337\b", result.stdout), result.stdout
    (run_dir,) = run_dirs()
    attempts = table_rows(run_dir, "attempts")
    assert [row["error"] for row in attempts] == ["planned"] * 24
    assert table_rows(run_dir, "judgments") == []


# run --dry-run: the estimate
#
# Per attempt (probe x repeat x arm) the agent takes 21,000 tokens in and 500 out, and the judge
# 1,500 in and 150 out. For an arm whose agent curates, each source of a job costs the agent
# 3 calls x (1,500 + the source) in and 600 out, once for all repeats.

NOT_COUNTED = (
    "not in the estimate: judge validation, time-to-answerable, "
    "and what memory systems spend themselves"
)
EPISODE = "cli-episode"
FOLDER_RAW = {"type": "folder", "variant": "raw"}
FOLDER_CURATED = {"type": "folder", "variant": "curated"}
NO_MEMORY = {"type": "none"}
PRICES = {AGENT: "{input: 1.25, output: 10.0}", JUDGE: "{input: 2.0, output: 8.0}"}


def write_prices(entries: dict[str, str], path: Path = Path("prices.yaml")) -> str:
    """Write the price file and return its name, as the config says it."""
    lines = [f"  {model}: {entry}" for model, entry in entries.items()]
    path.write_text("\n".join(["models:", *lines, ""]), encoding="utf-8")
    return path.name


def episode_config(**changes: Any) -> str:
    """One episode of three sources and two probes.

    The sources have 40,000, 4,001 and 5 characters: 10,000 + 1,001 + 2 = 11,003 tokens.
    """
    contents = ["a" * 40_000, "b" * 4_001, "c" * 5]
    register(Adapter(EPISODE, {"e1": (contents, 2)}))
    values: dict[str, Any] = {"benchmarks": {EPISODE: {}}, "repeats": 3}
    return write_config(**values | changes)


def dry_run(config: str, *options: str, code: int = 0) -> Result:
    result = invoke("run", config, "--dry-run", *options)
    assert_exit(result, code)
    return result


def after_source_tokens(result: Result, source_tokens: int) -> list[str]:
    """The lines that follow `estimated source tokens: N`, which is checked on the way."""
    lines = result.stdout.splitlines()
    (at,) = [
        index for index, line in enumerate(lines) if line.startswith("estimated source tokens: ")
    ]
    assert lines[at].replace(",", "") == f"estimated source tokens: {source_tokens}"
    return lines[at + 1 :]


def agent_line(tokens_in: str, tokens_out: str, cost: str) -> str:
    return f"estimate agent {AGENT}: tokens in {tokens_in}, out {tokens_out}, cost {cost}"


def judge_line(tokens_in: str, tokens_out: str, cost: str) -> str:
    return f"estimate judge {JUDGE}: tokens in {tokens_in}, out {tokens_out}, cost {cost}"


def total_line(cost: str) -> str:
    return f"estimated cost: {cost}"


def test_the_estimate_covers_raw_curated_and_no_memory_over_one_episode(
    clients: Clients,
) -> None:
    config = episode_config(
        arms=[FOLDER_RAW, FOLDER_CURATED, NO_MEMORY], prices=write_prices(PRICES)
    )
    clients.refused = {AGENT, JUDGE}

    result = dry_run(config)

    # 3 arms x 2 probes x 3 repeats = 18 attempts: 378,000 in and 9,000 out.
    # Only folder-curated reads the sources: 3 x 4,500 + 3 x 11,003 = 46,509 in, 1,800 out.
    # Agent: 424,509 x 1.25/1e6 + 10,800 x 10/1e6 = 0.530636 + 0.108 = 0.638636
    # Judge: 18 x 1,500 = 27,000; 18 x 150 = 2,700; 0.054 + 0.0216 = 0.0756
    # Total: 0.714236 (the rounded lines would add up to 0.72)
    # The source tokens of the first line are summed over all 3 jobs.
    assert after_source_tokens(result, 33_009) == [
        agent_line("424,509", "10,800", "$0.64"),
        judge_line("27,000", "2,700", "$0.08"),
        total_line("$0.71"),
        NOT_COUNTED,
    ]
    assert clients.built == []


@pytest.mark.parametrize("arm", [FOLDER_RAW, NO_MEMORY], ids=["raw", "none"])
def test_an_arm_that_is_not_given_the_sources_pays_only_for_attempts(
    clients: Clients, arm: dict[str, str]
) -> None:
    result = dry_run(episode_config(arms=[arm], prices=write_prices(PRICES)))

    # 6 attempts. Agent: 126,000 x 1.25/1e6 + 3,000 x 10/1e6 = 0.1575 + 0.03 = 0.1875
    # Judge: 9,000 x 2/1e6 + 900 x 8/1e6 = 0.018 + 0.0072 = 0.0252; total 0.2127
    assert after_source_tokens(result, 11_003) == [
        agent_line("126,000", "3,000", "$0.19"),
        judge_line("9,000", "900", "$0.03"),
        total_line("$0.21"),
        NOT_COUNTED,
    ]


@pytest.mark.parametrize(
    "arm",
    [FOLDER_CURATED, {"type": "folder", "variant": "curated+raw"}, {"type": "todo-ledger"}],
    ids=["curated", "curated+raw", "todo-ledger"],
)
def test_an_arm_whose_agent_curates_pays_for_every_source(
    clients: Clients, arm: dict[str, str]
) -> None:
    result = dry_run(episode_config(arms=[arm], prices=write_prices(PRICES)))

    # Agent: 126,000 + 46,509 = 172,509 in; 3,000 + 1,800 = 4,800 out
    #   172,509 x 1.25/1e6 + 4,800 x 10/1e6 = 0.215636 + 0.048 = 0.263636; total 0.288836
    assert after_source_tokens(result, 11_003) == [
        agent_line("172,509", "4,800", "$0.26"),
        judge_line("9,000", "900", "$0.03"),
        total_line("$0.29"),
        NOT_COUNTED,
    ]


@pytest.mark.parametrize(
    ("repeats", "agent", "judge"),
    [
        # 2 attempts: 42,000 + 46,509 in, 1,000 + 1,800 out
        (1, ("88,509", "2,800"), ("3,000", "300")),
        # 10 attempts: 210,000 + 46,509 in, 5,000 + 1,800 out
        (5, ("256,509", "6,800"), ("15,000", "1,500")),
    ],
)
def test_repeats_repeat_the_attempts_and_not_the_curation(
    clients: Clients, repeats: int, agent: tuple[str, str], judge: tuple[str, str]
) -> None:
    result = dry_run(episode_config(arms=[FOLDER_CURATED], repeats=repeats))

    assert after_source_tokens(result, 11_003)[:2] == [
        agent_line(*agent, "n/a"),
        judge_line(*judge, "n/a"),
    ]


def test_the_estimate_follows_only_and_arm_and_sums_the_jobs(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    # Alpha: two jobs of one source each (2 tokens), 2 + 1 probes; beta is left out.
    config = write_config(arms=[FOLDER_RAW, FOLDER_CURATED])

    result = dry_run(config, "--only", ALPHA, "--arm", "folder-curated")

    # 6 attempts: 126,000 in, 3,000 out; 2 sources: 2 x 3 x (1,500 + 2) = 9,012 in, 1,200 out
    assert after_source_tokens(result, 4)[:2] == [
        agent_line("135,012", "4,200", "n/a"),
        judge_line("9,000", "900", "n/a"),
    ]


class EnvOnly(Adapter):
    """A benchmark of environments, which have units and no sources."""

    kind: Literal["qa", "env"] = "env"

    def load_env(self, data_dir: Path, ref: InstanceRef) -> EnvInstance:
        units = super().load(data_dir, ref).episode.probes

        def never() -> Any:
            raise AssertionError("a dry run makes no environment")

        return EnvInstance(units=units, make_env=never, context_reset="none")


def test_environment_units_are_attempts_without_sources(clients: Clients) -> None:
    register(EnvOnly("cli-env", {"v1": ([], 4)}))
    register(Adapter(EPISODE, {"e1": (["d" * 400], 1)}))
    config = write_config(benchmarks={"cli-env": {}, EPISODE: {}}, arms=[FOLDER_CURATED])

    alone = dry_run(config, "--only", "cli-env")
    both = dry_run(config)

    # 4 units x 2 repeats = 8 attempts
    assert after_source_tokens(alone, 0)[:2] == [
        agent_line("168,000", "4,000", "n/a"),
        judge_line("12,000", "1,200", "n/a"),
    ]
    # and 2 more of the episode with one source of 100 tokens: 210,000 + 3 x 1,600 in
    assert after_source_tokens(both, 100)[:2] == [
        agent_line("214,800", "5,600", "n/a"),
        judge_line("15,000", "1,500", "n/a"),
    ]


def test_an_episode_that_does_not_load_adds_nothing(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    adapters[BETA].failures["beta-1"] = RuntimeError("disk on fire")

    result = dry_run(write_config(arms=[FOLDER_CURATED]), code=1)

    # Only alpha: 6 attempts and 2 sources of 2 tokens, as above.
    assert after_source_tokens(result, 4)[:4] == [
        agent_line("135,012", "4,200", "n/a"),
        judge_line("9,000", "900", "n/a"),
        total_line(f"n/a (no price for {AGENT}, {JUDGE})"),
        NOT_COUNTED,
    ]
    assert "disk on fire" in result.stdout


def test_a_resumed_dry_run_does_not_subtract_answered_units(clients: Clients) -> None:
    config = episode_config(arms=[FOLDER_CURATED])
    assert_exit(invoke("run", config, "--no-judge"), 0)

    result = dry_run(config, "--resume")

    assert after_source_tokens(result, 11_003)[:2] == [
        agent_line("172,509", "4,800", "n/a"),
        judge_line("9,000", "900", "n/a"),
    ]


@pytest.mark.parametrize(
    ("entries", "agent", "judge", "total"),
    [
        # folder-raw: agent 0.1875, judge 0.0252, as above
        (None, "n/a", "n/a", f"n/a (no price for {AGENT}, {JUDGE})"),
        ({"other": "{input: 1, output: 1}"}, "n/a", "n/a", f"n/a (no price for {AGENT}, {JUDGE})"),
        ({AGENT: PRICES[AGENT]}, "$0.19", "n/a", f"n/a (no price for {JUDGE})"),
        ({JUDGE: PRICES[JUDGE]}, "n/a", "$0.03", f"n/a (no price for {AGENT})"),
        # A GPU-second says nothing about tokens, even when it is free.
        (PRICES | {AGENT: "{gpu_s: 0.0005}"}, "n/a", "$0.03", f"n/a (no price for {AGENT})"),
        (
            {AGENT: "{gpu_s: 0}", JUDGE: "{gpu_s: 2}"},
            "n/a",
            "n/a",
            f"n/a (no price for {AGENT}, {JUDGE})",
        ),
        ({AGENT: "{input: 0, output: 0}", JUDGE: "{input: 0, output: 0}"}, *["$0.00"] * 3),
        (
            {AGENT: "{input: 0, output: 0}"},
            "$0.00",
            "n/a",
            f"n/a (no price for {JUDGE})",
        ),
    ],
    ids=["no-prices", "others-only", "agent", "judge", "gpu", "gpu-both", "free", "free-agent"],
)
def test_a_cost_that_is_not_known_is_never_zero(
    clients: Clients, entries: dict[str, str] | None, agent: str, judge: str, total: str
) -> None:
    changes: dict[str, Any] = {} if entries is None else {"prices": write_prices(entries)}

    result = dry_run(episode_config(**changes))

    assert after_source_tokens(result, 11_003) == [
        agent_line("126,000", "3,000", agent),
        judge_line("9,000", "900", judge),
        total_line(total),
        NOT_COUNTED,
    ]


@pytest.mark.parametrize(
    ("agent_price", "judge_price", "costs"),
    [
        # 21,000 x 0.1/1e6 = 0.0021; 1,500 x 1/1e6 = 0.0015; together 0.0036
        ("0.1", "1", ["<$0.01", "<$0.01", "<$0.01"]),
        # 0.0063 and 0.006 are each under a cent; together 0.0123
        ("0.3", "4", ["<$0.01", "<$0.01", "$0.01"]),
        # 21,000 x 1000/1e6 = 21; 1,500 x 12/1e6 = 0.018; together 21.018
        ("1000", "12", ["$21.00", "$0.02", "$21.02"]),
    ],
)
def test_costs_have_two_decimals_and_a_part_of_a_cent_is_shown_as_such(
    clients: Clients, agent_price: str, judge_price: str, costs: list[str]
) -> None:
    register(Adapter(EPISODE, {"e1": (["abcd"], 1)}))
    prices = write_prices(
        {
            AGENT: f"{{input: {agent_price}, output: 0}}",
            JUDGE: f"{{input: {judge_price}, output: 0}}",
        }
    )
    config = write_config(benchmarks={EPISODE: {}}, repeats=1, prices=prices)

    result = dry_run(config)

    assert after_source_tokens(result, 1)[:3] == [
        agent_line("21,000", "500", costs[0]),
        judge_line("1,500", "150", costs[1]),
        total_line(costs[2]),
    ]


def test_without_judging_there_is_no_judge_line_and_no_need_for_its_price(
    clients: Clients,
) -> None:
    config = episode_config(prices=write_prices({AGENT: PRICES[AGENT]}))

    result = dry_run(config, "--no-judge")

    assert after_source_tokens(result, 11_003) == [
        agent_line("126,000", "3,000", "$0.19"),
        total_line("$0.19"),
        NOT_COUNTED,
    ]


def test_native_only_runs_are_judged_in_the_estimate_too(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    native = {ALPHA: {"protocol": "native"}, BETA: {"protocols": ["native"]}}
    prices = write_prices(PRICES | {AGENT: "{input: 2.0, output: 10.0}"})

    all_native = dry_run(write_config(benchmarks=native, prices=prices))
    one_native = dry_run(write_config(benchmarks=native | {BETA: {}}, prices=prices))

    # 12 attempts, one judgment each.
    # Agent: 252,000 x 2/1e6 + 6,000 x 10/1e6 = 0.504 + 0.06 = 0.564
    # Judge: 18,000 x 2/1e6 + 1,800 x 8/1e6 = 0.036 + 0.0144 = 0.0504; total 0.6144
    expected = [
        agent_line("252,000", "6,000", "$0.56"),
        judge_line("18,000", "1,800", "$0.05"),
        total_line("$0.61"),
        NOT_COUNTED,
    ]
    assert after_source_tokens(all_native, 5) == expected
    assert after_source_tokens(one_native, 5) == expected


def memtrack_like() -> EnvOnly:
    """A stand-in for MEMTRACK: two instances with 4 and 2 questions."""
    made = EnvOnly("memtrack", {"m1": ([], 4), "m2": ([], 2)})
    register(made)
    return made


def test_the_estimate_counts_the_native_judge_calls_of_memtrack(clients: Clients) -> None:
    memtrack_like()
    register(Adapter(EPISODE, {"e1": (["d" * 400], 2)}))
    config = write_config(
        benchmarks={"memtrack": {}, EPISODE: {}},
        arms=[FOLDER_RAW, NO_MEMORY],
        prices=write_prices(PRICES),
    )

    alone = dry_run(config, "--only", "memtrack")
    both = dry_run(config)
    one_arm = dry_run(config, "--only", "memtrack", "--arm", "none")
    without = dry_run(config, "--only", EPISODE)

    # 6 questions x 2 arms x 2 repeats = 24 units; 2 instances x 2 x 2 = 8 episodes.
    # Judge: 24 attempts + 24 + 8 = 56 judgments: 84,000 in, 8,400 out
    #   84,000 x 2/1e6 + 8,400 x 8/1e6 = 0.2352
    # Agent: 504,000 x 1.25/1e6 + 12,000 x 10/1e6 = 0.63 + 0.12 = 0.75; total 0.9852
    assert after_source_tokens(alone, 0) == [
        agent_line("504,000", "12,000", "$0.75"),
        judge_line("84,000", "8,400", "$0.24"),
        total_line("$0.99"),
        NOT_COUNTED,
    ]
    # 8 more attempts of the other benchmark, with one judgment each: 64 judgments.
    # Its source of 100 tokens counts once for each of its 2 jobs.
    assert after_source_tokens(both, 200)[:2] == [
        agent_line("672,000", "16,000", "$1.00"),
        judge_line("96,000", "9,600", "$0.27"),
    ]
    # 12 units and 4 episodes: 12 + 16 = 28 judgments
    assert after_source_tokens(one_arm, 0)[1] == judge_line("42,000", "4,200", "$0.12")
    assert after_source_tokens(without, 200)[1] == judge_line("12,000", "1,200", "$0.03")


def test_every_benchmark_with_a_trust_scorer_has_native_judge_calls(clients: Clients) -> None:
    def never(*args: Any) -> Any:
        raise AssertionError("a dry run scores nothing")

    if "cli-traced" not in trust_scorers():
        register_trust_scorer("cli-traced", never)
    register(Adapter("cli-traced", {"t1": ([], 3), "t2": ([], 1)}))
    config = write_config(benchmarks={"cli-traced": {}}, repeats=3)

    result = dry_run(config)

    # 4 probes x 3 repeats = 12 units; 2 instances x 3 repeats = 6 episodes.
    # 12 + 12 + 6 = 30 judgments
    assert after_source_tokens(result, 0)[1] == judge_line("45,000", "4,500", "n/a")


def test_a_memtrack_episode_that_does_not_load_has_no_native_judge_calls(
    clients: Clients,
) -> None:
    memtrack_like().failures["m2"] = RuntimeError("disk on fire")

    result = dry_run(write_config(benchmarks={"memtrack": {}}), code=1)

    # m1 alone: 4 x 2 = 8 units and 2 episodes: 8 + 8 + 2 = 18 judgments
    assert after_source_tokens(result, 0)[:2] == [
        agent_line("168,000", "4,000", "n/a"),
        judge_line("27,000", "2,700", "n/a"),
    ]


def test_prices_are_found_next_to_the_config(clients: Clients, tmp_path: Path) -> None:
    (tmp_path / "settings").mkdir()
    name = write_prices(PRICES, tmp_path / "settings" / "my-prices.yaml")
    register(Adapter(EPISODE, {"e1": (["abcd"], 1)}))
    config = write_config(
        tmp_path / "settings" / "run.yaml", benchmarks={EPISODE: {}}, repeats=40, prices=name
    )

    result = dry_run(config)

    # 40 attempts: 840,000 x 1.25/1e6 + 20,000 x 10/1e6 = 1.05 + 0.2 = 1.25
    # judge: 60,000 x 2/1e6 + 6,000 x 8/1e6 = 0.12 + 0.048 = 0.168; total 1.418
    assert after_source_tokens(result, 1)[:3] == [
        agent_line("840,000", "20,000", "$1.25"),
        judge_line("60,000", "6,000", "$0.17"),
        total_line("$1.42"),
    ]


@pytest.mark.parametrize(
    "content",
    [
        None,  # no file
        "models: {unclosed\n",
        "nothing: here\n",
        f"models:\n  {AGENT}: {{input: -1, output: 1}}\n  {JUDGE}: {{input: 1}}\n",
    ],
    ids=["missing", "not-yaml", "no-models", "two-problems"],
)
@pytest.mark.parametrize("options", [["--dry-run"], []], ids=["dry", "real"])
def test_a_bad_price_file_is_an_error_before_any_run_exists(
    adapters: dict[str, Adapter], clients: Clients, content: str | None, options: list[str]
) -> None:
    if content is not None:
        Path("my-prices.yaml").write_text(content, encoding="utf-8")

    result = invoke("run", write_config(prices="my-prices.yaml"), *options)

    assert_error(result, "my-prices.yaml")
    assert not Path("runs").exists()
    assert clients.agent_calls() == 0


def test_only_the_dry_run_prints_an_estimate(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = write_config(prices=write_prices(PRICES))
    assert NOT_COUNTED in dry_run(config).stdout.splitlines()

    real = invoke("run", config, "--no-judge")
    judged = invoke("run", config)

    assert_exit(real, 0)
    assert_exit(judged, 0)
    name = real.stdout.splitlines()[0].removeprefix("run: ")
    assert real.stdout.splitlines() == [
        f"run: {name}",
        "jobs: 3",
        "units: 12",
        "done: 12",
        "errors: 0",
    ]
    assert "estimate" not in judged.stdout
    assert "cost" not in judged.stdout


def bad_config() -> list[str]:
    return ["run", write_config(repeats=0, nonsense=1)]  # two problems, one line


def missing_config() -> list[str]:
    return ["run", "absent.yaml"]


def unknown_only() -> list[str]:
    return ["run", write_config(), "--only", "no-such-bench"]


def unknown_arm() -> list[str]:
    return ["run", write_config(), "--arm", "no-such-arm"]


def unknown_benchmark() -> list[str]:
    return ["run", write_config(benchmarks={"no-such-bench": {}})]


def nothing_to_resume() -> list[str]:
    return ["run", write_config(), "--resume"]


@pytest.mark.parametrize(
    "arguments",
    [bad_config, missing_config, unknown_only, unknown_arm, unknown_benchmark, nothing_to_resume],
)
def test_expected_problems_of_run_are_one_line_and_exit_2(
    adapters: dict[str, Adapter], clients: Clients, arguments: Callable[[], list[str]]
) -> None:
    result = invoke(*arguments())

    assert_error(result)
    assert run_dirs() == []


def test_missing_data_is_an_expected_problem(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    adapters[ALPHA].missing_data = True

    assert_error(invoke("run", write_config()), "no data in")


def test_resuming_with_changed_settings_is_an_expected_problem(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    assert_exit(invoke("run", write_config()), 0)

    assert_error(invoke("run", write_config(seed=8), "--resume"))


# report


def test_report_builds_the_report_and_prints_its_path(
    adapters: dict[str, Adapter], clients: Clients, tmp_path: Path
) -> None:
    runs = str(tmp_path / "elsewhere")
    assert_exit(invoke("run", write_config(), "--runs-dir", runs), 0)
    (run_dir,) = run_dirs(Path(runs))
    built = len(clients.built)

    result = invoke("report", run_dir.name, "--runs-dir", runs)

    assert_exit(result, 0)
    assert (run_dir / "report.html").is_file()
    assert str(Path(run_dir.name, "report.html")) in result.stdout
    assert ALPHA in (run_dir / "report.html").read_text(encoding="utf-8")
    assert len(clients.built) == built


def test_report_looks_in_runs_by_default(adapters: dict[str, Adapter], clients: Clients) -> None:
    assert_exit(invoke("run", write_config(), "--dry-run"), 0)
    (run_dir,) = run_dirs()

    result = invoke("report", run_dir.name)

    assert_exit(result, 0)
    assert (run_dir / "report.html").is_file()


def test_an_unknown_run_id_is_an_error_and_creates_nothing(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()

    assert_error(invoke("report", "nightly-20260101T000000"), "nightly-20260101T000000")

    assert run_dirs() == []


def test_a_run_id_that_is_not_a_plain_directory_name_is_refused(
    adapters: dict[str, Adapter], clients: Clients, tmp_path: Path
) -> None:
    # Real runs outside the runs directory, at its root and below one of its directories:
    # a report could be built from each of them if the ID were used as a path.
    assert_exit(invoke("run", write_config(), "--runs-dir", "made"), 0)
    (made,) = run_dirs(Path("made"))
    database = (made / "results.duckdb").read_bytes()
    runs = tmp_path / "top" / "runs"
    targets = [tmp_path / "top", tmp_path / "top" / "outside", runs, runs / "sub" / "deep"]
    for target in targets:
        target.mkdir(parents=True, exist_ok=True)
        (target / "results.duckdb").write_bytes(database)

    for run_id in ("..", ".", "../outside", "sub/deep", str(targets[1]), "sub/../../outside"):
        result = invoke("report", run_id, "--runs-dir", str(runs))

        assert_error(result)
    assert list(tmp_path.rglob("report.html")) == []


def test_api_keys_are_never_printed_or_reported(
    adapters: dict[str, Adapter], clients: Clients, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMH_CLI_AGENT_KEY", "sk-agent-SECRET-111")
    monkeypatch.setenv("MEMH_CLI_JUDGE_KEY", "sk-judge-SECRET-222")
    config = write_config(models=keyed_models("MEMH_CLI_AGENT_KEY", "MEMH_CLI_JUDGE_KEY"))

    outputs = [invoke("run", config, "--dry-run"), invoke("run", config)]
    run_dir = run_dirs()[-1]
    outputs.append(invoke("report", run_dir.name))

    for result in outputs:
        assert_exit(result, 0)
        assert "SECRET" not in result.output
    assert "SECRET" not in (run_dir / "report.html").read_text(encoding="utf-8")


# fetch-data


def fetchable(name: str, files: int, licence: str, data_root: Path = Path("data")) -> Adapter:
    adapter = Adapter(name, files=files, licence=licence)
    adapter.place(data_root)
    register(adapter)
    return adapter


def line_of(output: str, name: str) -> str:
    (line,) = [line for line in output.splitlines() if name in line]
    return line


def test_fetch_data_fetches_every_registered_benchmark(tmp_path: Path) -> None:
    first = fetchable("fetch-one", 3, "MIT-like")
    second = fetchable("fetch-two", 5, "CC-BY-like")

    result = invoke("fetch-data")

    assert_exit(result, 0)
    one, two = line_of(result.stdout, "fetch-one"), line_of(result.stdout, "fetch-two")
    assert re.search(r"\b3\b", one) and "MIT-like" in one, one
    assert re.search(r"\b5\b", two) and "CC-BY-like" in two, two
    assert first.options == [{}] and second.options == [{}]
    manifest = json.loads((tmp_path / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 8


def test_fetch_data_fetches_only_the_named_benchmarks(tmp_path: Path) -> None:
    root = tmp_path / "kept"
    wanted = [fetchable(f"fetch-{name}", 1, "L", root) for name in ("one", "two")]
    other = fetchable("fetch-three", 1, "L", root)

    result = invoke(
        "fetch-data",
        "--benchmark",
        "fetch-one",
        "--benchmark",
        "fetch-two",
        "--data-dir",
        str(root),
    )

    assert_exit(result, 0)
    assert [adapter.options for adapter in wanted] == [[{}], [{}]]
    assert other.options == []
    assert "fetch-three" not in result.stdout
    assert (root / "manifest.json").is_file()
    assert not (tmp_path / "data").exists()


def test_fetch_data_with_a_config_uses_its_benchmarks_and_options() -> None:
    first = fetchable(ALPHA, 1, "L")
    second = fetchable(BETA, 2, "L")
    other = fetchable("fetch-other", 1, "L")
    config = write_config(benchmarks={ALPHA: {"setting": "S"}, BETA: {"n": 4}})

    result = invoke("fetch-data", "--config", config)

    assert_exit(result, 0)
    assert first.options == [{"setting": "S"}]
    assert second.options == [{"n": 4}]
    assert other.options == []


def test_a_failed_fetch_does_not_stop_the_others_and_exits_1() -> None:
    broken = Adapter("fetch-broken", files=1, scheme="http")  # refused before any request
    register(broken)
    fine = fetchable("fetch-fine", 2, "L")

    result = invoke("fetch-data", "--benchmark", "fetch-broken", "--benchmark", "fetch-fine")

    assert_exit(result, 1)
    assert "fetch-broken" in result.output
    assert fine.options == [{}]
    assert re.search(r"\b2\b", line_of(result.stdout, "fetch-fine"))


def test_fetch_data_with_an_unknown_benchmark_or_config_is_an_error() -> None:
    fetchable("fetch-one", 1, "L")

    assert_error(invoke("fetch-data", "--benchmark", "no-such-bench"), "no-such-bench")
    assert_error(invoke("fetch-data", "--config", "absent.yaml"), "absent.yaml")


def test_named_benchmarks_are_selected_from_the_config_with_its_options() -> None:
    first = fetchable(ALPHA, 1, "L")
    second = fetchable(BETA, 2, "L")
    config = write_config(benchmarks={ALPHA: {"setting": "S"}, BETA: {"n": 4}})

    result = invoke("fetch-data", "--benchmark", BETA, "--config", config)

    assert_exit(result, 0)
    assert first.options == []
    assert second.options == [{"n": 4}]
    assert ALPHA not in result.stdout


def test_a_benchmark_that_is_not_in_the_config_is_unknown(tmp_path: Path) -> None:
    inside = fetchable(ALPHA, 1, "L")
    outside = fetchable("fetch-outside", 1, "L")  # registered, but not configured
    config = write_config(benchmarks={ALPHA: {}})

    result = invoke(
        "fetch-data", "--benchmark", ALPHA, "--benchmark", "fetch-outside", "--config", config
    )

    assert_error(result, "fetch-outside")
    assert inside.options == [] and outside.options == []
    assert not (tmp_path / "data" / "manifest.json").exists()


def test_names_are_checked_before_anything_is_fetched(tmp_path: Path) -> None:
    valid = fetchable("fetch-one", 1, "L")

    result = invoke("fetch-data", "--benchmark", "fetch-one", "--benchmark", "no-such-bench")

    assert_error(result, "no-such-bench")
    assert valid.options == []
    assert not (tmp_path / "data" / "manifest.json").exists()


@pytest.mark.parametrize("error", [ValueError("odd option"), OSError("odd disk")])
def test_any_failure_of_one_benchmark_leaves_the_others(error: Exception) -> None:
    broken = fetchable("fetch-broken", 1, "L")
    fine = fetchable("fetch-fine", 2, "L")

    def fail(opts: dict[str, Any]) -> list[DataFile]:
        raise error

    broken.files = fail  # type: ignore[method-assign]

    result = invoke("fetch-data", "--benchmark", "fetch-broken", "--benchmark", "fetch-fine")

    assert_exit(result, 1)
    assert str(error) in result.output
    assert fine.options == [{}]
    assert re.search(r"\b2\b", line_of(result.stdout, "fetch-fine"))


def test_a_directory_without_results_is_an_unknown_run_and_stays_empty(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "nightly-20260101T000000"
    run_dir.mkdir(parents=True)

    assert_error(invoke("report", run_dir.name), run_dir.name)

    assert list(run_dir.iterdir()) == []


# report --compare


def stored_run(run_id: str, root: Path = Path("runs")) -> Path:
    """A run that is recorded but has no results."""
    config = load_config(Path(write_config()))
    meta = RunMeta(run_id=run_id, created_at=datetime(2026, 3, 1, tzinfo=UTC), harness_version="1")
    with ResultStore(root / run_id) as store:
        store.begin_run(config, meta)
    return root / run_id


def test_report_compares_with_another_run_and_prints_only_the_path() -> None:
    this, other = stored_run("this-run"), stored_run("other-run")

    result = invoke("report", "this-run", "--compare", "other-run")

    assert_exit(result, 0)
    (line,) = result.stdout.strip().splitlines()
    assert line.endswith(str(Path("this-run", "report.html")))
    page = (this / "report.html").read_text(encoding="utf-8")
    assert 'id="compare"' in page and "Compared with other-run" in page
    assert not (other / "report.html").exists()
    assert not (other / "exports").exists()


def test_report_looks_for_both_runs_in_the_runs_directory(tmp_path: Path) -> None:
    root = tmp_path / "elsewhere"
    this = stored_run("this-run", root)
    stored_run("other-run", root)

    result = invoke("report", "this-run", "--compare", "other-run", "--runs-dir", str(root))

    assert_exit(result, 0)
    assert "Compared with other-run" in (this / "report.html").read_text(encoding="utf-8")
    assert run_dirs() == []


@pytest.mark.parametrize("other", ["missing-run", "..", "sub/deep", "this-run"])
def test_a_run_that_cannot_be_compared_is_one_error_line(other: str) -> None:
    this = stored_run("this-run")
    # A real run, which a report could read if the ID were used as a path.
    stored_run("deep", Path("runs") / "sub")
    before = sorted(Path("runs").rglob("*"))

    result = invoke("report", "this-run", "--compare", other)

    assert_error(result)
    assert not (this / "report.html").exists()
    assert sorted(Path("runs").rglob("*")) == before


def test_the_error_names_the_unknown_other_run() -> None:
    stored_run("this-run")

    assert_error(invoke("report", "this-run", "--compare", "missing-run"), "missing-run")


# Results that cannot be opened, and other operating system errors

HOLDER = """
import sys
from pathlib import Path

from memh.store import ResultStore

with ResultStore(Path(sys.argv[1])):
    print("open", flush=True)
    sys.stdin.read()
"""


@contextmanager
def held_by_another_process(run_dir: Path) -> Iterator[None]:
    """A child process has the store of `run_dir` open for as long as the block runs."""
    child = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(run_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "open\n", "the child did not open the store"
        yield
    finally:
        try:
            child.communicate(timeout=30)  # closes its stdin, which ends it
        finally:
            child.kill()  # does nothing to a child that has ended
            child.wait()


@pytest.mark.parametrize("command", ["report", "audit-sample", "audit-import", "resume"])
def test_a_run_that_another_process_is_using_is_one_error_line(
    adapters: dict[str, Adapter], clients: Clients, command: str
) -> None:
    config = write_config()
    assert_exit(invoke("run", config, "--dry-run"), 0)
    (run_dir,) = run_dirs()
    Path("labels.csv").write_text("sample_id,human_label\n", encoding="utf-8")
    arguments = {
        "report": ["report", run_dir.name],
        "audit-sample": ["audit-sample", run_dir.name],
        "audit-import": ["audit-import", run_dir.name, "labels.csv"],
        "resume": ["run", config, "--resume"],
    }[command]

    with held_by_another_process(run_dir):
        result = invoke(*arguments)

    assert_error(result, "in use by another process", run_dir.name)
    assert "Could not set lock" not in result.stderr
    assert clients.agent_calls() == 0
    assert not (run_dir / "report.html").exists()
    assert not (run_dir / "audit.csv").exists()


def test_a_results_file_that_is_no_database_is_one_error_line() -> None:
    database = Path("runs") / "nightly-20260101T000000" / "results.duckdb"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"this is not a database\n" * 600)

    result = invoke("report", database.parent.name)

    assert_error(result, "cannot open", str(database))
    assert database.read_bytes() == b"this is not a database\n" * 600


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.ENOSPC, "No space left on device"),
        PermissionError(errno.EACCES, "Permission denied", "report.html"),
        IsADirectoryError(errno.EISDIR, "Is a directory", "report.html"),
        ConnectionResetError(errno.ECONNRESET, "Connection reset by peer"),
        OSError("first half\nsecond half"),
    ],
    ids=["full-disk", "permission", "directory", "reset", "two-lines"],
)
def test_an_os_error_is_one_error_line_but_a_broken_pipe_passes(
    monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    Path("a-folder").mkdir()
    for arguments in (
        ["run", "a-folder"],
        ["validate-judge", "--config", "a-folder"],
        ["gen", "provenance", "--config", "a-folder"],
        ["fetch-data", "--config", "a-folder"],
    ):
        assert_error(invoke(*arguments), "a-folder")
    run_dir = Path("runs") / "nightly-20260101T000000"
    ResultStore(run_dir).close()
    raised: list[OSError] = [error, BrokenPipeError(errno.EPIPE, "Broken pipe")]

    def fail(path: Path, compare: Path | None = None) -> Path:
        raise raised.pop(0)

    monkeypatch.setattr("memh.cli.build_report", fail)

    result = invoke("report", run_dir.name)

    assert_error(result, *str(error).splitlines())

    piped = invoke("report", run_dir.name)

    # Typer ends quietly when the reader of a pipe is gone: no message, exit code 1.
    assert piped.exit_code == 1, f"{piped.output}\n{piped.exception!r}"
    assert piped.output == ""


def test_the_command_knows_the_real_benchmarks_without_other_imports(tmp_path: Path) -> None:
    # In a fresh interpreter, with downloads made to fail: a failed fetch (1), not an
    # unknown benchmark (2).
    script = (
        "import sys, httpx\n"
        "def refuse(*args, **kwargs):\n"
        "    raise httpx.ConnectError('offline')\n"
        "httpx.Client.send = refuse\n"
        "from memh.cli import app\n"
        "app(['fetch-data', '--benchmark', 'longmemeval', '--data-dir', sys.argv[1]])\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "data")],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        cwd=tmp_path,
        timeout=60,
    )

    assert done.returncode == 1, done.stdout + done.stderr
    assert "longmemeval" in done.stdout + done.stderr
    assert "Traceback" not in done.stderr


# Native protocols

NATIVE = "t403cli-native"


class NativeAdapter(Adapter):
    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [
            InstanceRef(benchmark=self.name, instance_id=one, protocol="native")
            for one in self.items
        ]


def ask_the_judge(probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder) -> Any:
    from memh.benchmarks.native import NativeScore

    messages = [Message(role="user", content=probe.question)]
    if judge.chat(messages, [], seed=0).message.content == "not json":
        raise JudgeError("no label")
    return NativeScore(values={"j": 1.0})


@pytest.fixture
def mixed(adapters: dict[str, Adapter]) -> None:
    """Beside alpha, 3 trust probes, a native benchmark of 2: with 2 repeats 6 + 4 answers."""
    # Imported here, so that the other tests of this file do not depend on the module.
    from memh.benchmarks.native import NativeProtocol, get_native, register_native

    try:
        get_native(NATIVE)
    except UnknownBenchmarkError:  # a protocol can be registered once only
        register_native(NativeProtocol(NATIVE, "Be brief.", ask_the_judge))
    register(NativeAdapter(NATIVE, {"native-1": (["klmno"], 2)}))


def judge_that_fails_on(*failing: str) -> Callable[[list[Message]], Message]:
    """Replies to both graders; a native question comes as it is, a trust one inside JSON."""

    def reply(messages: list[Message]) -> Message:
        native = len(messages) == 1
        asked = messages[0].content if native else judged_question(messages)
        if asked in failing:
            return say("not json")
        return correct(messages)

    return reply


@pytest.mark.parametrize(
    ("failing", "judged", "failed", "code"),
    [
        ([], 10, 0, 0),
        # A question has 2 answers, one for each repeat.
        ([question("native-1", 0)], 8, 2, 1),
        ([question("alpha-1", 0)], 8, 2, 1),
        ([question("alpha-1", 0), question("native-1", 0), question("native-1", 1)], 4, 6, 1),
    ],
    ids=["none", "native", "trust", "both"],
)
def test_run_calls_both_graders_and_prints_the_sums(
    mixed: None, clients: Clients, failing: list[str], judged: int, failed: int, code: int
) -> None:
    clients.judge_reply = judge_that_fails_on(*failing)

    result = invoke("run", write_config(benchmarks={ALPHA: {}, NATIVE: {}}))

    assert_exit(result, code)
    counts = [
        line for line in result.stdout.splitlines() if line.startswith(("judged:", "failed:"))
    ]
    assert counts == [f"judged: {judged}", f"failed: {failed}"]
    (run_dir,) = run_dirs()
    judgments = table_rows(run_dir, "judgments")
    scored = table_rows(run_dir, "native_scores")
    assert len(judgments) == 6
    assert len(scored) == 4
    assert all(row["probe_id"].startswith("alpha") for row in judgments)
    assert all(row["probe_id"].startswith("native") for row in scored)
    assert {row["judge_model"] for row in scored} == {JUDGE}


def test_no_judge_scores_no_native_answer(mixed: None, clients: Clients) -> None:
    result = invoke("run", write_config(benchmarks={NATIVE: {}}), "--no-judge")

    assert_exit(result, 0)
    (run_dir,) = run_dirs()
    assert len(table_rows(run_dir, "attempts")) == 4
    assert table_rows(run_dir, "native_scores") == []
    assert clients.judge_calls() == 0


# Semantic search: fetching the model and running with it

MODEL_PATHS = [
    "model_optimized.onnx",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]
SEMANTIC = {"type": "folder", "variant": "raw", "semantic_search": True}
FETCHED = "embedding: files 5, licence MIT"


def model_content(path: str) -> bytes:
    return f"a small stand-in for {path}".encode()


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Small model files that download from a fake server; returns the requested URLs."""
    import memh.embedding

    files = [
        DataFile(
            url=f"https://model.invalid/{path}",
            sha256=hashlib.sha256(model_content(path)).hexdigest(),
            path=path,
            licence="MIT",
        )
        for path in MODEL_PATHS
    ]
    monkeypatch.setattr(memh.embedding, "FILES", files)
    requests: list[str] = []

    def send(client: httpx.Client, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        requests.append(str(request.url))
        path = request.url.path.removeprefix("/")
        return httpx.Response(200, content=model_content(path), request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    return requests


def manifest_keys(data: Path = Path("data")) -> set[str]:
    path = data / "manifest.json"
    return set(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else set()


MODEL_KEYS = {f"embedding/{path}" for path in MODEL_PATHS}


def test_fetch_data_fetches_the_model_for_a_config_with_semantic_search(hub: list[str]) -> None:
    fetchable(ALPHA, 1, "L")
    config = write_config(
        arms=[{"type": "folder", "variant": "raw"}, SEMANTIC], benchmarks={ALPHA: {}}
    )

    result = invoke("fetch-data", "--config", config)

    assert_exit(result, 0)
    assert FETCHED in result.stdout.splitlines()
    assert line_of(result.stdout, ALPHA)
    assert sorted(hub) == sorted(f"https://model.invalid/{path}" for path in MODEL_PATHS)
    assert manifest_keys() == MODEL_KEYS | {f"{ALPHA}/file0.txt"}
    for path in MODEL_PATHS:
        assert (Path("data") / "embedding" / path).read_bytes() == model_content(path)


def test_fetch_data_fetches_no_model_unless_the_config_needs_it(hub: list[str]) -> None:
    fetchable(ALPHA, 1, "L").place(Path("other"))
    benchmarks: dict[str, Any] = {ALPHA: {}}
    semantic = write_config(arms=[SEMANTIC], benchmarks=benchmarks)
    plain = write_config(Path("plain.yaml"), benchmarks=benchmarks)

    for arguments in (
        [],
        ["--config", plain],
        ["--benchmark", ALPHA],
        ["--benchmark", ALPHA, "--config", semantic],
    ):
        result = invoke("fetch-data", *arguments)
        assert_exit(result, 0)
        assert "embedding" not in result.output, arguments
    assert_error(
        invoke("fetch-data", "--benchmark", "embedding", "--config", semantic), "embedding"
    )
    assert hub == []
    assert manifest_keys() == {f"{ALPHA}/file0.txt"}

    assert_exit(invoke("fetch-data", "--config", semantic, "--data-dir", "other"), 0)

    assert len(hub) == 5
    assert MODEL_KEYS <= manifest_keys(Path("other"))


def test_a_failed_model_download_is_reported_like_that_of_a_benchmark(
    hub: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fetchable(ALPHA, 1, "L")

    def send(client: httpx.Client, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, content=b"not the model", request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    config = write_config(arms=[SEMANTIC], benchmarks={ALPHA: {}})

    result = invoke("fetch-data", "--config", config)

    assert_exit(result, 1)
    (line,) = result.stderr.strip().splitlines()
    assert line.startswith("error: embedding: ") and "hash mismatch" in line
    assert FETCHED not in result.stdout
    assert line_of(result.stdout, ALPHA)


def test_a_failed_benchmark_does_not_stop_the_model(hub: list[str]) -> None:
    register(Adapter(ALPHA, files=1, scheme="http"))  # refused before any request
    config = write_config(arms=[SEMANTIC], benchmarks={ALPHA: {}})

    result = invoke("fetch-data", "--config", config)

    assert_exit(result, 1)
    assert FETCHED in result.stdout.splitlines()
    assert manifest_keys() == MODEL_KEYS


def test_run_without_the_model_is_refused_but_a_dry_run_is_not(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    config = write_config(arms=[SEMANTIC])

    assert_error(invoke("run", config), "memh fetch-data --config")
    assert run_dirs() == []
    assert clients.agent_calls() == 0

    result = invoke("run", config, "--dry-run")

    assert_exit(result, 0)
    assert has_count(result.stdout, "units", 12), result.stdout


def test_run_after_fetch_data_searches_with_the_model(
    hub: list[str],
    adapters: dict[str, Adapter],
    clients: Clients,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import numpy as np

    embedded: list[str] = []

    class TextEmbedding:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            pass

        def embed(self, documents: list[str], **kwargs: Any) -> Iterator[Any]:
            embedded.extend(documents)
            return (np.ones(3, dtype=np.float32) for _ in list(documents))

        def query_embed(self, query: str, **kwargs: Any) -> Iterator[Any]:
            return iter([np.ones(3, dtype=np.float32)])

    module = types.ModuleType("fastembed")
    module.TextEmbedding = TextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    config = write_config(arms=[SEMANTIC])
    for adapter in adapters.values():
        adapter.place(Path("data"))
    assert_exit(invoke("fetch-data", "--config", config), 0)

    result = invoke("run", config, "--no-judge")

    assert_exit(result, 0)
    assert any("abcde" in text for text in embedded)
    (run_dir,) = run_dirs()
    (row,) = table_rows(run_dir, "runs")
    assert MODEL_KEYS <= set(json.loads(row["dataset_hashes"]))


@pytest.mark.parametrize("named", [False, True])
def test_fetch_data_fetches_with_the_options_of_the_size(named: bool) -> None:
    memconflict = fetchable("memconflict", 1, "L")
    beam = fetchable("beam", 2, "L")
    config = write_config(benchmarks={"memconflict": {"size": "small"}, "beam": {"size": "full"}})
    chosen = ["--benchmark", "memconflict", "--benchmark", "beam"] if named else []

    result = invoke("fetch-data", "--config", config, *chosen)

    assert_exit(result, 0)
    assert memconflict.options == [{"personas": 3, "n_per_type": 1}]
    assert beam.options == [{"tiers": ["100k", "1m"]}]


# The measured times of a run


def timings_of(runs_dir: Path = Path("runs")) -> dict[str, Any]:
    path = runs_dir / "timings.json"
    assert path.is_file(), "the run left no timings.json"
    found = json.loads(path.read_text(encoding="utf-8"))
    assert found["version"] == 1
    runs = found["runs"]
    assert isinstance(runs, dict)
    return runs


def counts(benchmark: dict[str, Any]) -> tuple[int, int, int]:
    """The numbers of sources read, of answers and of labels."""
    return benchmark["read"][1], benchmark["answer"][1], benchmark["judge"][1]


def test_a_run_leaves_the_measured_times(adapters: dict[str, Adapter], clients: Clients) -> None:
    result = invoke("run", write_config(), "--runs-dir", "kept")

    assert_exit(result, 0)
    runs = timings_of(Path("kept"))
    names = [path.name for path in Path("kept").iterdir() if path.is_dir()]
    assert len(names) == 1
    name = names[0]
    assert list(runs) == [name]
    assert runs[name]["agent"] == AGENT
    found = runs[name]["benchmarks"]
    assert set(found) == {ALPHA, BETA}
    # 3 probes each, 2 repeats; the raw arm reads nothing.
    for benchmark in (ALPHA, BETA):
        assert found[benchmark]["size"] is None
        assert counts(found[benchmark]) == (0, 6, 6)
    assert "timings not saved" not in result.output


def test_a_run_without_grading_leaves_the_times_of_reading_and_answering(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    result = invoke("run", write_config(arms=[FOLDER_CURATED]), "--no-judge")

    assert_exit(result, 0)
    ((_, run),) = timings_of().items()
    # Alpha has 2 sources, beta 1.
    assert counts(run["benchmarks"][ALPHA]) == (2, 6, 0)
    assert counts(run["benchmarks"][BETA]) == (1, 6, 0)


def test_a_dry_run_measures_nothing(adapters: dict[str, Adapter], clients: Clients) -> None:
    config = write_config()

    assert_exit(invoke("run", config, "--dry-run"), 0)
    assert not Path("runs/timings.json").exists()
    assert_exit(invoke("run", config), 0)
    assert len(timings_of()) == 1


def test_a_resumed_run_replaces_its_times_and_another_run_adds_its_own(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def fail_one(messages: list[Message]) -> Message:
        if question_of(messages) == question("beta-1", 0):
            raise ModelError("boom")
        return submit(messages)

    clients.agent_reply = fail_one
    config = write_config()
    assert_exit(invoke("run", config), 1)
    ((name, first),) = timings_of().items()
    # The errored probe of 2 repeats is not counted.
    assert counts(first["benchmarks"][BETA]) == (0, 4, 4)

    clients.agent_reply = submit
    assert_exit(invoke("run", config, "--resume"), 0)
    ((again, second),) = timings_of().items()
    assert again == name
    assert counts(second["benchmarks"][BETA]) == (0, 6, 6)

    assert_exit(invoke("run", config), 0)
    assert len(timings_of()) == 2


def test_times_that_cannot_be_saved_do_not_stop_the_run(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    # Nothing can be renamed onto a directory.
    Path("runs/timings.json").mkdir(parents=True)

    result = invoke("run", with_external_arms("rival"), "--arm", ARM)

    assert_exit(result, 0)
    lines = result.stdout.splitlines()
    found = [n for n, line in enumerate(lines) if line.startswith("timings not saved: ")]
    assert len(found) == 1, result.stdout
    saved = found[0]
    assert len(lines[saved]) > len("timings not saved: ")
    # It is said at the very end, after the verdict.
    verdicts = [n for n, line in enumerate(lines) if line.startswith("verdict ")]
    assert verdicts and max(verdicts) < saved


def assert_not_saved(result: Result, code: int) -> None:
    assert_exit(result, code)
    assert "timings not saved: the results are in use" in result.stdout.splitlines()


def test_a_store_that_cannot_be_opened_for_the_times_does_not_hide_the_result(
    adapters: dict[str, Adapter], clients: Clients, monkeypatch: pytest.MonkeyPatch
) -> None:
    def in_use(run_dir: Path) -> ResultStore:
        raise StoreError("the results are in use")

    # Without grading, the command opens the store for nothing but the times.
    monkeypatch.setattr("memh.cli.ResultStore", in_use)

    result = invoke("run", write_config(), "--no-judge")

    assert_not_saved(result, 0)
    assert "done: 12" in result.stdout.splitlines()


@pytest.mark.parametrize("code", [0, 1], ids=["good run", "run with an error"])
def test_a_store_error_while_saving_the_times_keeps_the_exit_code(
    adapters: dict[str, Adapter],
    clients: Clients,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
) -> None:
    from memh.timing import Timings

    def in_use(self: object, store: ResultStore) -> None:
        raise StoreError("the results are in use")

    def fail_one(messages: list[Message]) -> Message:
        if code and question_of(messages) == question("beta-1", 0):
            raise ModelError("boom")
        return submit(messages)

    monkeypatch.setattr(Timings, "record", in_use)
    clients.agent_reply = fail_one

    result = invoke("run", write_config())

    assert_not_saved(result, code)
