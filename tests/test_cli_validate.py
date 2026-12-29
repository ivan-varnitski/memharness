"""Tests for judge validation in memh.cli: `validate-judge` and the step inside `run`."""

import hashlib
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
from memh.benchmarks.base import (
    DataFile,
    InstanceRef,
    LoadedEpisode,
    UnknownBenchmarkError,
    register,
)
from memh.cli import app
from memh.config import ModelEndpoint
from memh.envs.base import EnvInstance
from memh.models.base import ModelClient, ModelError
from memh.models.fake import FakeModel, say, use
from memh.schema import Answer, Message, Probe, QAEpisode, Source
from memh.store import ResultStore
from memh.trace import Recorder

ALPHA, BETA = "cli-alpha", "cli-beta"
AGENT, JUDGE, GEN = "agent-model", "judge-model", "gen-model"
ALPHA_IDS = ["alpha-1-p0", "alpha-1-p1", "alpha-2-p0"]


class Adapter:
    """A benchmark of made-up instances: `items` maps an instance to its number of probes."""

    kind: Literal["qa", "env"] = "qa"

    def __init__(self, name: str, items: dict[str, int]) -> None:
        self.name = name
        self.items = items

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in self.items]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        content = f"notes of {ref.instance_id}"
        source = Source(
            source_id=hashlib.sha256(content.encode()).hexdigest()[:8],
            instance_id=ref.instance_id,
            platform="chat",
            participants=["ann"],
            content=content,
        )
        probes = [
            Probe(
                probe_id=f"{ref.instance_id}-p{number}",
                instance_id=ref.instance_id,
                question=question(f"{ref.instance_id}-p{number}"),
                gold_answers=["gold"],
                answer_kind="short",
                category="single",
                trust_tags=["update"],
                evidence_source_ids=[source.source_id],
            )
            for number in range(self.items[ref.instance_id])
        ]
        return LoadedEpisode(
            episode=QAEpisode(instance=ref.instance_id, sources=[source], probes=probes),
            source_map={source.source_id: source.source_id},
        )


def question(probe_id: str) -> str:
    return f"What is the value of {probe_id}?"


WALK = "cli-walk"
WALK_IDS = ["walk-1-d1", "walk-1-d2", "walk-2-d1"]


class EnvAdapter:
    """An env benchmark: its probes are the units, and validation never starts an environment."""

    name = WALK
    kind: Literal["env"] = "env"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in ("walk-1", "walk-2")]

    def load_env(self, data_dir: Path, ref: InstanceRef) -> EnvInstance:
        units = [
            Probe(
                probe_id=probe_id,
                instance_id=ref.instance_id,
                question=question(probe_id),
                gold_answers=["gold"],
                answer_kind="short",
                category="day",
                trust_tags=[],
            )
            for probe_id in WALK_IDS
            if probe_id.startswith(ref.instance_id)
        ]

        def make_env() -> Any:
            raise AssertionError("validation starts no environment")

        return EnvInstance(units=units, make_env=make_env, context_reset="day")


class Clients:
    """Stands in for `OpenAIClient`, and notes what each model call was for, in order.

    `accept` holds questions whose near miss the judge calls correct.
    """

    def __init__(self) -> None:
        self.built: list[str] = []
        self.refused: set[str] = set()
        self.log: list[tuple[str, str]] = []
        self.accept: set[str] = set()
        self.gen_reply: Callable[[str], str] = lambda asked: json.dumps(
            {"answer": f"wrong: {asked}"}
        )

    def __call__(self, endpoint: ModelEndpoint) -> FakeModel:
        if endpoint.model in self.refused:
            raise ModelError(f"cannot build a client for {endpoint.model}")
        self.built.append(endpoint.model)
        replies = {AGENT: self._agent, JUDGE: self._judge, GEN: self._gen}
        return FakeModel(replies[endpoint.model], model=endpoint.model)

    def made(self, *kinds: str) -> list[str]:
        """The questions of the calls of these kinds."""
        return [asked for kind, asked in self.log if kind in kinds]

    def _agent(self, messages: list[Message]) -> Message:
        self.log.append(("agent", ""))
        args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
        return use((SUBMIT_ANSWER.name, args))

    def _gen(self, messages: list[Message]) -> Message:
        data = json.loads(next(m.content for m in messages if m.role == "user"))
        (asked,) = [
            value
            for value in data.values()
            if isinstance(value, str) and value.startswith("What is the value of ")
        ]
        self.log.append(("gen", asked))
        return say(self.gen_reply(asked))

    def _judge(self, messages: list[Message]) -> Message:
        data = json.loads(messages[1].content)
        asked, answer = str(data["question"]), str(data["answer"])
        if answer == "done":
            kind, label = "grade", "correct"
        elif answer == "gold":
            kind, label = "gold", "correct"
        else:
            kind, label = "near", "correct" if asked in self.accept else "incorrect"
        self.log.append((kind, asked))
        return say(json.dumps({"label": label, "rationale": "ok"}))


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
    register(Adapter(ALPHA, {"alpha-1": 2, "alpha-2": 1}))
    register(Adapter(BETA, {"beta-1": 3}))


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> Clients:
    made = Clients()
    monkeypatch.setattr("memh.cli.OpenAIClient", made)
    return made


def write_config(*, gen: bool = True, **changes: Any) -> str:
    endpoint = {"base_url": "http://model.invalid/v1"}
    models = {"agent": endpoint | {"model": AGENT}, "judge": endpoint | {"model": JUDGE}}
    if gen:
        models["gen"] = endpoint | {"model": GEN}
    values: dict[str, Any] = {
        "run_name": "nightly",
        "models": models,
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {ALPHA: {}, BETA: {}},
        "repeats": 2,
        "concurrency": 2,
        "seed": 7,
    }
    Path("run.yaml").write_text(yaml.safe_dump(values | changes), encoding="utf-8")
    return "run.yaml"


def invoke(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def validate_judge_command(*args: str) -> Result:
    return invoke("validate-judge", "--config", "run.yaml", *args)


def assert_exit(result: Result, code: int) -> None:
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output


def judge_lines(result: Result) -> list[str]:
    return sorted(line for line in result.stdout.splitlines() if line.startswith("judge "))


def passed_line(benchmark: str, accepts: str = "0.0% of 3", rejects: str = "0.0% of 3") -> str:
    return f"judge {benchmark}: passed (false accepts {accepts}, false rejects {rejects})"


def only_run() -> Path:
    (run_dir,) = (path for path in Path("runs").iterdir() if path.name != "timings.json")
    return run_dir


def validation_rows(run_dir: Path) -> dict[str, str]:
    with ResultStore(run_dir) as store:
        found = store.query("SELECT benchmark, status FROM judge_validations")
    return {row["benchmark"]: row["status"] for row in found}


def validated(run_dir: Path) -> bool:
    """True if there is a validation and every one passed."""
    return set(validation_rows(run_dir).values()) == {"passed"}


# validate-judge


def test_validate_judge_measures_each_benchmark_and_needs_no_run(clients: Clients) -> None:
    write_config()

    result = validate_judge_command("--data-dir", "elsewhere")

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA), passed_line(BETA)]
    assert len(clients.made("gen")) == 6
    assert len(clients.made("gold")) == 6
    assert len(clients.made("near")) == 6
    assert clients.made("agent", "grade") == []
    assert AGENT not in clients.built
    assert not Path("runs").exists()
    assert not Path("data", "judge_validation").exists()
    cache = Path("elsewhere", "judge_validation")
    assert cache.is_dir()
    assert list((cache / "traces").rglob("*.jsonl"))


def test_validate_judge_uses_each_probe_once_whatever_the_arms(clients: Clients) -> None:
    register(EnvAdapter())  # type: ignore[arg-type, unused-ignore]
    arms = [{"type": "folder", "variant": "raw"}, {"type": "folder", "variant": "curated"}]
    write_config(arms=arms, benchmarks={ALPHA: {}, BETA: {}, WALK: {}})

    result = validate_judge_command()

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA), passed_line(BETA), passed_line(WALK)]
    # The probes of an env benchmark are the units of its instances.
    ids = [*ALPHA_IDS, *(f"beta-1-p{number}" for number in range(3)), *WALK_IDS]
    assert sorted(clients.made("gold")) == sorted(map(question, ids))
    assert Path("data", "judge_validation").is_dir()


def test_validate_judge_uses_the_configured_size_and_seed(clients: Clients) -> None:
    write_config(judge_validation={"n": 2}, benchmarks={ALPHA: {}})

    result = validate_judge_command()

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA, "0.0% of 2", "0.0% of 2")]
    expected = random.Random("7:judge-validation").sample(ALPHA_IDS, 2)
    assert sorted(clients.made("gold")) == sorted(map(question, expected))


def test_a_failed_validation_exits_1_and_says_why(clients: Clients) -> None:
    write_config()
    clients.accept = {question("beta-1-p1")}  # 1 of 3 = 33.3%

    result = validate_judge_command()

    assert_exit(result, 1)
    lines = judge_lines(result)
    assert len(lines) == 2, result.stdout
    alpha, beta = lines
    assert alpha == passed_line(ALPHA)
    assert beta.startswith(f"judge {BETA}: failed (")
    assert beta.endswith(")")
    assert "false accepts 33.3% > 10.0%" in beta


def test_the_configured_limits_are_used(clients: Clients) -> None:
    write_config(judge_validation={"max_false_accept": 0.5})
    clients.accept = {question("beta-1-p1")}

    result = validate_judge_command()

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA), passed_line(BETA, "33.3% of 3")]


def test_the_line_shows_the_size_of_each_set(clients: Clients) -> None:
    write_config(benchmarks={ALPHA: {}})
    usual = clients.gen_reply
    clients.gen_reply = lambda asked: "no" if asked == question("alpha-2-p0") else usual(asked)

    result = validate_judge_command()

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA, "0.0% of 2", "0.0% of 3")]


def test_without_a_gen_model_validate_judge_is_not_run(clients: Clients) -> None:
    write_config(gen=False)

    result = validate_judge_command()

    assert_exit(result, 1)
    lines = judge_lines(result)
    assert len(lines) == 2, result.stdout
    alpha, beta = lines
    for line, benchmark in ((alpha, ALPHA), (beta, BETA)):
        assert line.startswith(f"judge {benchmark}: not run (")
        assert line.endswith(")")
        assert len(line) > len(f"judge {benchmark}: not run ()")


def test_native_only_benchmarks_are_skipped(clients: Clients) -> None:
    write_config(benchmarks={ALPHA: {}, BETA: {"protocol": "native"}})

    result = validate_judge_command()

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA)]
    assert all("beta" not in asked for _, asked in clients.log)


def test_with_only_native_benchmarks_nothing_is_validated(clients: Clients) -> None:
    write_config(benchmarks={ALPHA: {"protocol": "native"}, BETA: {"protocols": ["native"]}})

    result = validate_judge_command()

    assert_exit(result, 0)
    assert judge_lines(result) == []
    assert clients.log == []


def test_a_missing_config_is_an_expected_problem(clients: Clients) -> None:
    result = invoke("validate-judge", "--config", "nothing.yaml")

    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("error: ")
    assert "nothing.yaml" in lines[0]


# run


def test_run_validates_between_answering_and_grading(clients: Clients) -> None:
    config = write_config()

    result = invoke("run", config)

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA), passed_line(BETA)]
    assert "judge_unvalidated" not in result.stdout
    order = [kind for kind, _ in clients.log]
    validation = [i for i, kind in enumerate(order) if kind in ("gen", "gold", "near")]
    grading = [i for i, kind in enumerate(order) if kind == "grade"]
    agent = [i for i, kind in enumerate(order) if kind == "agent"]
    assert (len(agent), len(validation), len(grading)) == (12, 18, 12)
    assert max(agent) < min(validation)
    assert max(validation) < min(grading)
    run_dir = only_run()
    assert validation_rows(run_dir) == {ALPHA: "passed", BETA: "passed"}
    assert validated(run_dir) is True
    assert Path("data", "judge_validation").is_dir()
    with ResultStore(run_dir) as store:
        calls = store.query("SELECT phase, model FROM model_calls WHERE phase IN ('judge', 'gen')")
    # Only the grading calls are calls of the run.
    assert calls == [{"phase": "judge", "model": JUDGE}] * 12


def test_validate_judge_fills_the_cache_for_the_run(clients: Clients) -> None:
    config = write_config()
    assert_exit(validate_judge_command(), 0)
    clients.log.clear()

    result = invoke("run", config)

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA), passed_line(BETA)]
    assert clients.made("gen", "gold", "near") == []
    assert len(clients.made("grade")) == 12
    assert validated(only_run()) is True


def test_a_failed_validation_marks_the_run_and_still_grades(clients: Clients) -> None:
    config = write_config()
    clients.accept = {question("alpha-1-p0")}

    result = invoke("run", config)

    assert_exit(result, 0)
    assert "judge_unvalidated" in result.stdout
    lines = judge_lines(result)
    assert len(lines) == 2, result.stdout
    alpha, beta = lines
    assert alpha.startswith(f"judge {ALPHA}: failed (")
    assert "false accepts 33.3% > 10.0%" in alpha
    assert beta == passed_line(BETA)
    assert len(clients.made("grade")) == 12
    run_dir = only_run()
    assert validation_rows(run_dir) == {ALPHA: "failed", BETA: "passed"}
    assert validated(run_dir) is False


def test_run_without_a_gen_model_is_unvalidated(clients: Clients) -> None:
    config = write_config(gen=False)

    result = invoke("run", config)

    assert_exit(result, 0)
    assert "judge_unvalidated" in result.stdout
    lines = judge_lines(result)
    assert [line.split(" (")[0] for line in lines] == [
        f"judge {ALPHA}: not run",
        f"judge {BETA}: not run",
    ]
    assert len(clients.made("grade")) == 12
    run_dir = only_run()
    assert validation_rows(run_dir) == {ALPHA: "not_run", BETA: "not_run"}
    assert validated(run_dir) is False


def test_a_generator_that_fails_does_not_stop_the_run(clients: Clients) -> None:
    config = write_config()

    def unreachable(asked: str) -> str:
        raise ModelError("generator unreachable")

    clients.gen_reply = unreachable

    result = invoke("run", config)

    assert_exit(result, 0)
    assert "judge_unvalidated" in result.stdout
    assert all(": not run (" in line for line in judge_lines(result))
    assert len(judge_lines(result)) == 2
    assert len(clients.made("grade")) == 12


def test_run_validates_the_probes_of_its_store(clients: Clients) -> None:
    config = write_config()

    result = invoke("run", config, "--only", ALPHA)

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA)]
    assert sorted(clients.made("gold")) == sorted(map(question, ALPHA_IDS))
    assert validation_rows(only_run()) == {ALPHA: "passed"}


def test_run_skips_native_only_benchmarks_but_grades_them(clients: Clients) -> None:
    config = write_config(benchmarks={ALPHA: {}, BETA: {"protocol": "native"}})

    result = invoke("run", config)

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA)]
    assert "judge_unvalidated" not in result.stdout
    assert len(clients.made("grade")) == 12
    assert validated(only_run()) is True
    assert validation_rows(only_run()) == {ALPHA: "passed"}  # no row for a skipped one


@pytest.mark.parametrize("gen", [True, False], ids=["gen", "no-gen"])
def test_a_run_of_only_native_benchmarks_is_not_called_unvalidated(
    clients: Clients, gen: bool
) -> None:
    native = {ALPHA: {"protocol": "native"}, BETA: {"protocols": ["native"]}}
    config = write_config(gen=gen, benchmarks=native)

    result = invoke("run", config)

    assert_exit(result, 0)
    assert judge_lines(result) == []
    assert "judge_unvalidated" not in result.stdout
    assert clients.made("gen", "gold", "near") == []
    assert len(clients.made("grade")) == 12
    # Nothing was to be validated, so there is no row. This comes first: without the
    # table the query below would fail in the database.
    assert validated(only_run()) is False
    assert validation_rows(only_run()) == {}


def block(what: str) -> None:
    """Put something where the cache of the default data directory has to write or read."""
    cache = Path("data", "judge_validation")
    if what == "cache-dir":
        cache.parent.mkdir()
        cache.write_text("", encoding="utf-8")
        return
    if what == "traces-dir":
        cache.mkdir(parents=True)
        (cache / "traces").write_text("", encoding="utf-8")
        return
    # The names of the files are found by validating once.
    assert_exit(validate_judge_command(), 0)
    traces = cache / "traces"
    kept = [p for p in cache.rglob("*") if p.is_file() and traces not in p.parents]
    assert kept
    if what == "cache-files":
        for path in kept:
            path.unlink()
            path.mkdir()
        return
    written = list(traces.glob("*.jsonl"))
    assert written
    for path in written:
        path.unlink()
        path.mkdir()
    for path in kept:  # so that there are calls to trace
        path.unlink()


BLOCKED = ["cache-files"]  # skipped
UNTRACEABLE = ["cache-dir", "traces-dir", "trace-files"]  # an error


@pytest.mark.parametrize("command", ["validate-judge", "run"])
@pytest.mark.parametrize("what", UNTRACEABLE)
def test_a_validation_trace_that_cannot_be_written_is_an_error(
    clients: Clients, what: str, command: str
) -> None:
    config = write_config()
    block(what)

    result = validate_judge_command() if command == "validate-judge" else invoke("run", config)

    assert_exit(result, 2)
    assert "error: " in result.stderr
    assert judge_lines(result) == []


@pytest.mark.parametrize("what", BLOCKED)
def test_run_grades_whatever_happens_to_the_cache_and_traces(clients: Clients, what: str) -> None:
    config = write_config()
    block(what)
    clients.log.clear()

    result = invoke("run", config)

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA), passed_line(BETA)]
    assert "judge_unvalidated" not in result.stdout
    assert len(clients.made("grade")) == 12
    assert validation_rows(only_run()) == {ALPHA: "passed", BETA: "passed"}


@pytest.mark.parametrize("accepted", [False, True], ids=["passed", "failed"])
@pytest.mark.parametrize("what", BLOCKED)
def test_validate_judge_keeps_its_exit_code_whatever_happens_to_the_cache(
    clients: Clients, what: str, accepted: bool
) -> None:
    write_config()
    block(what)
    if accepted:
        clients.accept = {question("beta-1-p1")}

    result = validate_judge_command()

    lines = judge_lines(result)
    assert len(lines) == 2, f"{result.output}\n{result.exception!r}"
    assert lines[0] == passed_line(ALPHA)
    if accepted:
        assert lines[1].startswith(f"judge {BETA}: failed (")
        assert "false accepts 33.3% > 10.0%" in lines[1]
    else:
        assert lines[1] == passed_line(BETA)
    assert_exit(result, 1 if accepted else 0)


@pytest.mark.parametrize("flag", ["--no-judge", "--dry-run"])
def test_run_does_not_validate_without_grading(clients: Clients, flag: str) -> None:
    config = write_config()

    result = invoke("run", config, flag)

    assert_exit(result, 0)
    assert judge_lines(result) == []
    assert "judge_unvalidated" not in result.stdout
    assert clients.made("gen", "gold", "near", "grade") == []
    assert not Path("data", "judge_validation").exists()
    assert validated(only_run()) is False


# Native instances

MIXED = "t403v-mixed"


class ByName(Adapter):
    """Instances are native if their name says so, whatever the options say."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [
            InstanceRef(
                benchmark=self.name,
                instance_id=one,
                protocol="native" if one.startswith("native") else "trust",
            )
            for one in self.items
        ]


def score_alone(probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder) -> Any:
    from memh.benchmarks.native import NativeScore

    return NativeScore(values={"j": 1.0})


def add_by_name(items: dict[str, int]) -> None:
    # Imported here, so that the other tests of this file do not depend on the module.
    from memh.benchmarks.native import NativeProtocol, get_native, register_native

    try:
        get_native(MIXED)
    except UnknownBenchmarkError:  # a protocol can be registered once only
        register_native(NativeProtocol(MIXED, "Be brief.", score_alone))
    register(ByName(MIXED, items))


@pytest.mark.parametrize("command", ["run", "validate-judge"])
def test_only_trust_probes_of_a_benchmark_are_validated(clients: Clients, command: str) -> None:
    add_by_name({"trust-1": 2, "native-1": 3})
    config = write_config(benchmarks={MIXED: {}})

    result = invoke("run", config) if command == "run" else validate_judge_command()

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(MIXED, "0.0% of 2", "0.0% of 2")]
    trust = [question("trust-1-p0"), question("trust-1-p1")]
    for kind in ("gen", "gold", "near"):
        assert sorted(clients.made(kind)) == trust


@pytest.mark.parametrize("command", ["run", "validate-judge"])
@pytest.mark.parametrize("gen", [True, False], ids=["gen", "no-gen"])
def test_a_benchmark_without_a_trust_instance_is_not_validated(
    clients: Clients, command: str, gen: bool
) -> None:
    add_by_name({"native-1": 2})
    config = write_config(gen=gen, benchmarks={MIXED: {}})

    result = invoke("run", config) if command == "run" else validate_judge_command()

    assert_exit(result, 0)
    assert judge_lines(result) == []
    assert "judge_unvalidated" not in result.stdout
    assert clients.made("gen", "gold", "near", "grade") == []
    if command == "run":
        assert validated(only_run()) is False
        assert validation_rows(only_run()) == {}


def test_a_native_benchmark_leaves_the_others_validated(clients: Clients) -> None:
    add_by_name({"native-1": 2})

    result = invoke("run", write_config(benchmarks={ALPHA: {}, MIXED: {}}))

    assert_exit(result, 0)
    assert judge_lines(result) == [passed_line(ALPHA)]
    assert "judge_unvalidated" not in result.stdout
    assert validation_rows(only_run()) == {ALPHA: "passed"}
    assert validated(only_run()) is True
