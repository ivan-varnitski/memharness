"""Tests for `memh smoke`, and for a trimmed run of `memh run` and `validate-judge`."""

import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
import yaml
from typer.testing import CliRunner, Result

import memh.benchmarks.base as registry_module
import memh.plan  # noqa: F401  (registers the real benchmarks before the registry is swapped)
from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.benchmarks.custom import Custom
from memh.cli import app
from memh.config import ModelEndpoint
from memh.gen.base import get_suite
from memh.gen.freeze import freeze, frozen_path
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.schema import Message, Probe, QAEpisode, Source
from memh.store import ResultStore

AGENT, JUDGE, GEN = "agent-model", "judge-model", "gen-model"
ARMS = ["folder-raw", "folder-curated"]
# The benchmarks of the smoke run in its order, without `custom`.
NAMES = [
    "longmemeval",
    "locomo",
    "memconflict",
    "beam",
    "evermembench",
    "hipporag",
    "triggerbench",
    "pmbench",
    "memtrack",
]
DEFAULT_URL = "http://127.0.0.1:11434/v1"
NOT_JUDGED = "not judged: no --judge-model"


def question(instance: str, number: int) -> str:
    return f"What is the value of {instance}-p{number}?"


class Adapter:
    """`items` maps an instance to (sources, probes); probe k has evidence source k."""

    kind: Literal["qa", "env"] = "qa"

    def __init__(self, name: str, items: dict[str, tuple[int, int]] | None = None) -> None:
        self.name = name
        self.items = items or {}
        self.failures: dict[str, Exception] = {}
        self.loaded_from: set[Path] = set()

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        if not self.items:
            raise FileNotFoundError(f"{self.name} data is missing\nrun `memh fetch-data`")
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.items]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        self.loaded_from.add(data_dir.resolve())
        if ref.instance_id in self.failures:
            raise self.failures[ref.instance_id]
        count, probes = self.items[ref.instance_id]
        sources = [
            Source(
                source_id=f"src-{index}",
                instance_id=ref.instance_id,
                platform="chat",
                participants=["ann"],
                content=f"<<{ref.instance_id}:{index}>>",
            )
            for index in range(count)
        ]
        return LoadedEpisode(
            episode=QAEpisode(
                instance=ref.instance_id,
                sources=sources,
                probes=[
                    Probe(
                        probe_id=f"{ref.instance_id}-p{number}",
                        instance_id=ref.instance_id,
                        question=question(ref.instance_id, number),
                        gold_answers=["gold"],
                        answer_kind="short",
                        category="single",
                        trust_tags=[],
                        evidence_source_ids=[f"src-{number}"],
                    )
                    for number in range(probes)
                ],
            ),
            source_map={source.source_id: source.source_id for source in sources},
        )


def submit(messages: list[Message]) -> Message:
    if question_of(messages).startswith("New material arrived"):
        return say("saved")
    args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def question_of(messages: list[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


class Clients:
    """Stands in for `OpenAIClient`; notes the endpoints and what the models were asked."""

    def __init__(self) -> None:
        self.endpoints: list[ModelEndpoint] = []
        self.refused: set[str] = set()
        self.agent_reply: Callable[[list[Message]], Message] = submit
        self.arrived: list[str] = []  # the text of each delivery to a curating agent
        self.generated: list[str] = []  # the questions a near miss was asked for
        self.accept_near_misses = False
        self.judge_text: str | None = None

    def __call__(self, endpoint: ModelEndpoint) -> FakeModel:
        if endpoint.model in self.refused:
            raise ModelError(f"cannot build a client for {endpoint.model}")
        self.endpoints.append(endpoint)
        replies = {AGENT: self._agent, GEN: self._gen}
        return FakeModel(replies.get(endpoint.model, self._judge), model=endpoint.model)

    def built(self) -> set[str]:
        return {endpoint.model for endpoint in self.endpoints}

    def _agent(self, messages: list[Message]) -> Message:
        if question_of(messages).startswith("New material arrived"):
            self.arrived.append(question_of(messages))
        return self.agent_reply(messages)

    def _gen(self, messages: list[Message]) -> Message:
        data = json.loads(question_of(messages))
        self.generated.append(data["question"])
        return say(json.dumps({"answer": "something wrong"}))

    def _judge(self, messages: list[Message]) -> Message:
        if self.judge_text is not None:
            return say(self.judge_text)
        answer = json.loads(messages[1].content)["answer"]
        wrong = answer == "something wrong" and not self.accept_near_misses
        return say(json.dumps({"label": "incorrect" if wrong else "correct", "rationale": "r"}))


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


# longmemeval has 3 instances of 12 sources and 5 probes, locomo one of 2 sources and 2 probes;
# the others have no data. The smoke trim keeps 1 longmemeval instance with 2 probes and
# 5 sources, and all of locomo. So: jobs (1 + 1) x 2 arms = 4, units (1 x 2 + 2) x 2 = 8,
# and the curating arm gets 1 x 5 + 2 = 7 sources.
LME = {"lme-a": (12, 5), "lme-b": (12, 5), "lme-c": (12, 5)}
LOCOMO = {"loc-a": (2, 2)}
JOBS, UNITS, DELIVERIES = 4, 8, 7


@pytest.fixture
def adapters() -> dict[str, Adapter]:
    items = {"longmemeval": dict(LME), "locomo": dict(LOCOMO)}
    made = {name: Adapter(name, items.get(name)) for name in NAMES}
    for adapter in made.values():
        register(adapter)
    register(Custom())
    return made


def invoke(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def smoke(*args: str) -> Result:
    return invoke("smoke", "--model", AGENT, *args)


JUDGED = ("--judge-model", JUDGE)


def assert_exit(result: Result, code: int) -> None:
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output


def assert_error(result: Result, *mentions: str) -> None:
    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("error: "), lines[0]
    for text in mentions:
        assert text in lines[0]


def only_run(root: Path = Path("runs")) -> Path:
    (found,) = (path for path in root.iterdir() if path.name != "timings.json")
    return found


def rows(run_dir: Path, sql: str) -> list[dict[str, Any]]:
    with ResultStore(run_dir) as store:
        return store.query(sql)


def stored_config(run_dir: Path) -> dict[str, Any]:
    (row,) = rows(run_dir, "SELECT config FROM runs")
    found: dict[str, Any] = json.loads(row["config"])
    return found


def assert_report_is_last(result: Result, run_dir: Path) -> None:
    last = result.stdout.strip().splitlines()[-1]
    report = run_dir / "report.html"
    assert Path(last).resolve() == report.resolve(), result.stdout
    assert report.is_file()


def skipped_lines(result: Result) -> list[str]:
    return [line for line in result.stdout.splitlines() if line.startswith("skipped ")]


def expected_probes(seed: int) -> set[str]:
    """The stated draws: 1 of the 3 longmemeval instances and 2 of its 5 probes."""
    instances = random.Random(f"{seed}:trust").sample(sorted(LME), 1)
    found = {f"loc-a-p{number}" for number in range(2)}
    for instance in instances:
        for number in random.Random(f"{seed}:{instance}").sample(range(5), 2):
            found.add(f"{instance}-p{number}")
    return found


# The run


@pytest.mark.parametrize("seed", [None, 5, 23])
def test_smoke_runs_the_trimmed_benchmarks_on_both_folder_arms(
    adapters: dict[str, Adapter], clients: Clients, seed: int | None
) -> None:
    args = [] if seed is None else ["--seed", str(seed)]

    result = smoke(*args)

    assert_exit(result, 0)
    run_dir = only_run()
    for line in (f"jobs: {JOBS}", f"units: {UNITS}", f"done: {UNITS}", "errors: 0"):
        assert line in result.stdout.splitlines(), result.stdout
    attempts = rows(run_dir, "SELECT * FROM attempts")
    assert len(attempts) == UNITS
    expected = expected_probes(seed or 0)
    assert {(row["probe_id"], row["arm"]) for row in attempts} == {
        (probe, arm) for probe in expected for arm in ARMS
    }
    assert len(clients.arrived) == DELIVERIES
    config = stored_config(run_dir)
    assert config["run_name"] == "smoke"
    assert config["seed"] == (seed or 0)
    assert config["trim"] == {"instances": 1, "probes": 2, "sources": 5}
    assert list(config["benchmarks"]) == ["longmemeval", "locomo"]
    assert_report_is_last(result, run_dir)


def test_the_curating_agent_gets_the_evidence_and_the_latest_sources(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    result = smoke("--benchmark", "longmemeval")

    assert_exit(result, 0)
    delivered = "\n".join(clients.arrived)
    assert len(clients.arrived) == 5
    for instance in random.Random("0:trust").sample(sorted(LME), 1):
        probes = random.Random(f"0:{instance}").sample(range(5), 2)
        # 2 evidence sources among 0 to 4, then the latest 3: 9 to 11.
        kept = {*probes, 9, 10, 11}
        for index in range(12):
            assert (f"<<{instance}:{index}>>" in delivered) == (index in kept), (instance, index)


def test_skipped_benchmarks_are_printed_with_their_reasons_before_the_run(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    result = smoke()

    assert_exit(result, 0)
    skipped = skipped_lines(result)
    without_data = [name for name in NAMES if name not in ("longmemeval", "locomo")]
    assert skipped[:-1] == [f"skipped {name}: {name} data is missing" for name in without_data]
    assert skipped[-1].startswith("skipped custom: ")
    assert "memh gen" in skipped[-1]
    lines = result.stdout.splitlines()
    run_line = next(index for index, line in enumerate(lines) if line.startswith("run: "))
    assert lines[:run_line] == skipped


def test_the_benchmarks_can_be_chosen(adapters: dict[str, Adapter], clients: Clients) -> None:
    result = smoke("--benchmark", "locomo", "--benchmark", "beam")

    assert_exit(result, 0)
    assert skipped_lines(result) == ["skipped beam: beam data is missing"]
    assert list(stored_config(only_run())["benchmarks"]) == ["locomo"]
    assert "units: 4" in result.stdout.splitlines()  # 2 probes x 2 arms


def test_data_and_runs_are_where_they_are_said_to_be(
    adapters: dict[str, Adapter], clients: Clients, tmp_path: Path
) -> None:
    result = smoke("--data-dir", str(tmp_path / "d"), "--runs-dir", str(tmp_path / "r"))

    assert_exit(result, 0)
    assert adapters["locomo"].loaded_from == {(tmp_path / "d" / "locomo").resolve()}
    assert_report_is_last(result, only_run(tmp_path / "r"))
    assert not (tmp_path / "runs").exists()


def test_data_and_runs_are_in_the_working_directory_by_default(
    adapters: dict[str, Adapter], clients: Clients, tmp_path: Path
) -> None:
    result = smoke()

    assert_exit(result, 0)
    assert adapters["locomo"].loaded_from == {(tmp_path / "data" / "locomo").resolve()}
    assert_report_is_last(result, only_run(tmp_path / "runs"))


# Endpoints


def test_the_endpoint_is_ollama_by_default(adapters: dict[str, Adapter], clients: Clients) -> None:
    result = smoke(*JUDGED, "--gen-model", GEN)

    assert_exit(result, 0)
    assert clients.built() == {AGENT, JUDGE, GEN}
    assert {(one.base_url, one.api_key_env) for one in clients.endpoints} == {(DEFAULT_URL, "NONE")}


def test_all_models_use_the_given_endpoint(adapters: dict[str, Adapter], clients: Clients) -> None:
    url = "http://box.invalid:4000/v1"

    result = smoke(
        *JUDGED, "--gen-model", GEN, "--base-url", url, "--api-key-env", "MEMH_SMOKE_KEY"
    )

    assert_exit(result, 0)
    assert clients.built() == {AGENT, JUDGE, GEN}
    assert {(one.base_url, one.api_key_env) for one in clients.endpoints} == {
        (url, "MEMH_SMOKE_KEY")
    }
    models = stored_config(only_run())["models"]
    assert [models[role]["model"] for role in ("agent", "judge", "gen")] == [AGENT, JUDGE, GEN]


# Judge


def test_without_a_judge_nothing_is_graded(adapters: dict[str, Adapter], clients: Clients) -> None:
    result = smoke()

    assert_exit(result, 0)
    lines = result.stdout.splitlines()
    assert lines.count(NOT_JUDGED) == 1
    assert not [line for line in lines if line.startswith(("judge", "verdict "))]
    assert clients.built() == {AGENT}
    assert rows(only_run(), "SELECT * FROM judgments") == []


def test_with_a_judge_it_validates_on_five_probes_and_grades(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    result = smoke(*JUDGED, "--gen-model", GEN)

    assert_exit(result, 0)
    lines = result.stdout.splitlines()
    # longmemeval has 2 kept probes, and locomo has 2.
    for name, n in (("longmemeval", 2), ("locomo", 2)):
        rates = f"false accepts 0.0% of {n}, false rejects 0.0% of {n}"
        assert f"judge {name}: passed ({rates})" in lines, result.stdout
    assert len(clients.generated) == 4
    assert f"judged: {UNITS}" in lines
    assert "failed: 0" in lines
    assert NOT_JUDGED not in result.stdout
    assert len(rows(only_run(), "SELECT * FROM judgments")) == UNITS


@pytest.mark.parametrize("gen", [True, False], ids=["judge fails", "judge not validated"])
def test_an_unvalidated_judge_does_not_fail_the_smoke_run(
    adapters: dict[str, Adapter], clients: Clients, gen: bool
) -> None:
    clients.accept_near_misses = True

    result = smoke(*JUDGED, *(("--gen-model", GEN) if gen else ()))

    assert_exit(result, 0)
    assert "judge_unvalidated" in result.stdout.splitlines()
    assert f"judged: {UNITS}" in result.stdout.splitlines()
    assert_report_is_last(result, only_run())


@pytest.mark.parametrize("judged", [True, False])
def test_smoke_prints_what_run_prints_for_its_config(
    adapters: dict[str, Adapter], clients: Clients, tmp_path: Path, judged: bool
) -> None:
    result = smoke(*((*JUDGED, "--gen-model", GEN) if judged else ()))
    assert_exit(result, 0)
    run_dir = only_run()
    (tmp_path / "run.yaml").write_text(json.dumps(stored_config(run_dir)), encoding="utf-8")

    again = invoke("run", "run.yaml", "--runs-dir", "other", *(() if judged else ("--no-judge",)))

    assert_exit(again, 0)
    ran = again.stdout.splitlines()
    smoked = [line for line in result.stdout.splitlines() if line != NOT_JUDGED]
    before = len(skipped_lines(result))
    middle = smoked[before:-1]
    assert middle[0].startswith("run: ") and ran[0].startswith("run: ")
    assert middle[1:] == ran[1:]


# Failures


def test_a_failed_job_gives_exit_1_and_still_a_report(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    adapters["locomo"].failures["loc-a"] = RuntimeError("broken episode")

    result = smoke()

    assert_exit(result, 1)
    assert "job loc-a/folder-raw: RuntimeError: broken episode" in result.stdout.splitlines()
    assert_report_is_last(result, only_run())


def test_a_failed_unit_gives_exit_1_and_still_a_report(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    def reply(messages: list[Message]) -> Message:
        if question_of(messages) == question("loc-a", 0):
            raise ModelError("the model went away")
        return submit(messages)

    clients.agent_reply = reply

    result = smoke(*JUDGED)

    assert_exit(result, 1)
    assert "errors: 2" in result.stdout.splitlines()  # one probe on two arms
    assert_report_is_last(result, only_run())


def test_a_failed_grading_gives_exit_1_and_still_a_report(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    clients.judge_text = "not json"

    result = smoke(*JUDGED)

    assert_exit(result, 1)
    assert f"failed: {UNITS}" in result.stdout.splitlines()
    assert_report_is_last(result, only_run())


# Expected problems


def test_nothing_to_run_is_one_error_with_every_reason(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    for adapter in adapters.values():
        adapter.items = {}

    result = smoke()

    assert_error(result, "memh gen", *(f"{name} data is missing" for name in NAMES))
    assert not Path("runs").exists()


def test_an_unknown_benchmark_is_an_error(adapters: dict[str, Adapter], clients: Clients) -> None:
    result = smoke("--benchmark", "nope")

    assert_error(result, "nope", "longmemeval", "memtrack", "custom")
    assert not Path("runs").exists()


@pytest.mark.parametrize("option", ["--judge-model", "--gen-model"])
def test_the_agent_model_may_not_judge_or_generate(
    adapters: dict[str, Adapter], clients: Clients, option: str
) -> None:
    result = smoke(option, AGENT)

    assert_error(result, "must differ from models.agent.model")
    assert not Path("runs").exists()


@pytest.mark.parametrize("refused", [AGENT, JUDGE])
def test_a_client_that_cannot_be_built_leaves_nothing_behind(
    adapters: dict[str, Adapter], clients: Clients, refused: str
) -> None:
    clients.refused = {refused}

    result = smoke(*JUDGED)

    assert_error(result, f"cannot build a client for {refused}")
    assert not Path("runs").exists()


def test_a_plan_that_cannot_be_made_is_one_error(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    # The agent model wrote the frozen suite, so it must not answer it.
    instance = "custom-provenance-s0-1"
    probe = Probe(
        probe_id=f"{instance}-p0",
        instance_id=instance,
        question="q?",
        gold_answers=["g"],
        answer_kind="short",
        category="single",
        trust_tags=[],
    )
    freeze(
        frozen_path(Path("data"), "provenance", 0),
        [
            LoadedEpisode(
                episode=QAEpisode(instance=instance, sources=[], probes=[probe]), source_map={}
            )
        ],
        suite="provenance",
        version=get_suite("provenance").version,
        seed=0,
        model=AGENT,
        fallbacks=lambda: 0,
    )

    result = smoke()

    assert_error(result, "generated its questions")


# A trimmed run from run.yaml


def write_config(trim: dict[str, Any]) -> str:
    endpoint = {"base_url": "http://model.invalid/v1"}
    values = {
        "run_name": "small",
        "models": {
            "agent": endpoint | {"model": AGENT},
            "judge": endpoint | {"model": JUDGE},
            "gen": endpoint | {"model": GEN},
        },
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {"longmemeval": {}},
        "repeats": 2,
        "seed": 9,
        "trim": trim,
    }
    Path("run.yaml").write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    return "run.yaml"


def test_a_dry_run_counts_the_trimmed_run(adapters: dict[str, Adapter], clients: Clients) -> None:
    config = write_config({"instances": 2, "probes": 2, "sources": 3})

    result = invoke("run", config, "--dry-run")

    assert_exit(result, 0)
    lines = result.stdout.splitlines()
    # 2 instances x 2 probes x 2 repeats; each instance keeps 3 sources of 14 characters
    # ("<<lme-a:0>>" has 11; with a two-digit index 12), which is 3 tokens each: 2 x 3 x 3 = 18.
    assert "longmemeval  folder-raw: instances 2, units 8" in lines
    assert "jobs: 2" in lines
    assert "units: 8" in lines
    assert "estimated source tokens: 18" in lines


@pytest.mark.parametrize(("instances", "probes"), [(1, 1), (2, 3)])
def test_validate_judge_takes_the_probes_of_the_trimmed_run(
    adapters: dict[str, Adapter], clients: Clients, instances: int, probes: int
) -> None:
    config = write_config({"instances": instances, "probes": probes})
    expected = [
        question(instance, number)
        for instance in random.Random("9:trust").sample(sorted(LME), instances)
        for number in random.Random(f"9:{instance}").sample(range(5), probes)
    ]

    result = invoke("validate-judge", "--config", config)

    assert_exit(result, 0)
    assert sorted(clients.generated) == sorted(expected)


def test_a_smoke_run_leaves_the_measured_times(
    adapters: dict[str, Adapter], clients: Clients
) -> None:
    assert_exit(smoke("--judge-model", JUDGE, "--runs-dir", "kept"), 0)

    path = Path("kept/timings.json")
    assert path.is_file(), "the run left no timings.json"
    ((name, run),) = json.loads(path.read_text(encoding="utf-8"))["runs"].items()
    assert (Path("kept") / name).is_dir()
    assert run["agent"] == AGENT
    assert set(run["benchmarks"]) == {"longmemeval", "locomo"}
    for found in run["benchmarks"].values():
        # Both arms answer and are judged, and the curating one reads.
        assert found["read"][1] > 0
        assert found["answer"][1] > 0
        assert found["judge"][1] > 0
