"""Tests for `memh gen`: generating and freezing a suite, with a fake generator."""

import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
import yaml
from typer.testing import CliRunner, Result

import memh
import memh.gen.base as gen_base
from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import LoadedEpisode, get_adapter
from memh.benchmarks.fetch import dataset_hashes, licences
from memh.cli import app
from memh.config import ModelEndpoint
from memh.gen.base import GenContext, register_suite
from memh.gen.freeze import frozen_path, load_frozen
from memh.models.base import ModelError
from memh.models.client import OpenAIClient
from memh.models.fake import FakeModel, say, use
from memh.schema import Message, Probe, QAEpisode, Source
from memh.store import ResultStore

AGENT, JUDGE, GEN = "agent-model", "judge-model", "gen-model"
SUITE, VERSION = "small", 3
PLAN = "Dana owns the Atlas plan."
REVIEW = "Lee moved the review to Friday."
REWORDED = "The Atlas plan belongs to Dana."


class SmallSuite:
    """Two episodes with 2 + 1 = 3 probes, each with one reworded source."""

    name = SUITE

    def __init__(self) -> None:
        self.version = VERSION
        self.contexts: list[GenContext] = []
        self.draws: list[float] = []
        self.failure: Exception | None = None

    def generate(self, ctx: GenContext) -> Iterable[LoadedEpisode]:
        self.contexts.append(ctx)
        self.draws = [ctx.rng.random() for _ in range(3)]
        text = ctx.paraphraser.reword(PLAN, keep=["Dana", "Atlas"], seed=ctx.seed)
        yield self.episode(ctx.seed, "plan", text, 2)
        if self.failure is not None:
            raise self.failure
        text = ctx.paraphraser.reword(REVIEW, keep=["Lee"], seed=ctx.seed)
        yield self.episode(ctx.seed, "review", text, 1)

    def episode(self, seed: int, name: str, text: str, count: int) -> LoadedEpisode:
        instance = f"custom-{SUITE}-s{seed}-{name}"
        source = Source(
            source_id="src-0001",
            instance_id=instance,
            platform="chat",
            participants=["Dana", "Lee"],
            content=text,
        )
        probes = [
            Probe(
                probe_id=f"{instance}-p{number}",
                instance_id=instance,
                question=f"Question {number} about {name}?",
                gold_answers=["gold"],
                answer_kind="short",
                category="provenance",
                trust_tags=["provenance"],
                evidence_source_ids=["src-0001"],
            )
            for number in range(count)
        ]
        return LoadedEpisode(
            episode=QAEpisode(instance=instance, sources=[source], probes=probes),
            source_map={"src-0001": f"{name}:1"},
        )


def generator_reply(messages: list[Message]) -> Message:
    """Reword the plan; never answer the review properly, so that its text is kept."""
    asked = next(message.content for message in messages if message.role == "user")
    if json.loads(asked)["text"] == PLAN:
        return say(json.dumps({"text": REWORDED}))
    return say("I cannot do that.")


def submit(messages: list[Message]) -> Message:
    args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


class Clients:
    """Stands in for `OpenAIClient`: one fake model per endpoint."""

    def __init__(self) -> None:
        self.built: list[str] = []
        self.models: list[FakeModel] = []
        self.gen_reply: Callable[[list[Message]], Message] = generator_reply
        # By model name; for these models it replaces `gen_reply`.
        self.replies: dict[str, Callable[[list[Message]], Message]] = {}

    def __call__(self, endpoint: ModelEndpoint) -> FakeModel:
        self.built.append(endpoint.model)
        if endpoint.model == AGENT:
            made = FakeModel(submit, model=AGENT)
        elif endpoint.model in self.replies:
            made = FakeModel(self.replies[endpoint.model], model=endpoint.model)
        else:
            made = FakeModel(lambda messages: self.gen_reply(messages), model=endpoint.model)
        self.models.append(made)
        return made

    def calls(self) -> int:
        return sum(len(model.calls) for model in self.models)


def no_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("a test tried to use the network")


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nothing can leave the machine, and every path is in a temporary directory."""
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr("memh.runner.OpenAIClient", no_network)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> Clients:
    made = Clients()
    monkeypatch.setattr("memh.cli.OpenAIClient", made)
    return made


@pytest.fixture
def suite(monkeypatch: pytest.MonkeyPatch) -> SmallSuite:
    """A registered suite, removed again: the registry is swapped for a copy first."""
    for name, value in list(vars(gen_base).items()):
        if not name.startswith("__") and isinstance(value, dict | list | set):
            monkeypatch.setattr(gen_base, name, value.copy())
    made = SmallSuite()
    register_suite(made)
    return made


def write_config(gen: str | None = GEN, **changes: Any) -> str:
    endpoint = {"base_url": "http://model.invalid/v1"}
    models = {"agent": endpoint | {"model": AGENT}, "judge": endpoint | {"model": JUDGE}}
    if gen is not None:
        models["gen"] = endpoint | {"model": gen}
    values: dict[str, Any] = {
        "run_name": "nightly",
        "models": models,
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {"custom": {"suites": [SUITE]}},
        "repeats": 1,
        "concurrency": 1,
        "seed": 7,
    }
    path = Path("run.yaml")
    path.write_text(yaml.safe_dump(values | changes, sort_keys=False), encoding="utf-8")
    return str(path)


def invoke(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def gen(*args: str) -> Result:
    return invoke("gen", SUITE, "--config", "run.yaml", *args)


def assert_exit(result: Result, code: int) -> None:
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output


def assert_error(result: Result, *mentions: str) -> str:
    """An expected problem: exit code 2 and one `error:` line on stderr."""
    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("error: "), lines[0]
    for text in mentions:
        assert text in lines[0]
    return lines[0]


def assert_printed(result: Result, path: Path) -> None:
    """The path, then the counts: 2 episodes, 3 probes, 1 text kept, the body's hash."""
    assert_exit(result, 0)
    lines = result.stdout.strip().splitlines()
    body = path.read_bytes().partition(b"\n")[2]
    assert Path(lines[0]).resolve() == path.resolve()
    assert lines[1:] == [
        "episodes: 2",
        "probes: 3",
        "kept as written: 1",
        f"sha256: {hashlib.sha256(body).hexdigest()}",
    ]


def nothing_frozen(data: Path = Path("data")) -> bool:
    manifest = data / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")):
        return False
    folder = data / "custom"
    return not folder.exists() or all(path.name == "traces" for path in folder.iterdir())


# generating


def test_gen_freezes_the_suite_and_prints_it(clients: Clients, suite: SmallSuite) -> None:
    write_config()

    result = gen()

    path = frozen_path(Path("data"), SUITE, 0)  # the default seed and data directory
    assert_printed(result, path)
    info, episodes = load_frozen(path)
    assert (info.suite, info.version, info.seed, info.model) == (SUITE, VERSION, 0, GEN)
    assert (info.episodes, info.probes, info.fallbacks) == (2, 3, 1)
    assert [one.episode.sources[0].content for one in episodes] == [REWORDED, REVIEW]
    assert clients.built == [GEN]  # never the agent, and this suite needs no judge
    assert clients.calls() == 3  # 1 for the plan, 2 for the review


@pytest.mark.parametrize("seed", [0, 5, 1234])
def test_the_context_follows_the_seed_and_the_data_directory(
    clients: Clients, suite: SmallSuite, tmp_path: Path, seed: int
) -> None:
    write_config()
    data = tmp_path / "elsewhere"

    result = gen("--seed", str(seed), "--data-dir", str(data))

    assert_printed(result, data / "custom" / f"{SUITE}-s{seed}.jsonl")
    (ctx,) = suite.contexts
    assert ctx.seed == seed
    assert ctx.data_root.resolve() == data.resolve()
    rng = random.Random(f"{seed}:{SUITE}:{VERSION}")
    assert suite.draws == [rng.random() for _ in range(3)]
    assert not (tmp_path / "data").exists()


def test_the_same_seed_gives_the_same_file_in_another_place(
    clients: Clients, suite: SmallSuite
) -> None:
    write_config()

    assert_exit(gen("--seed", "3", "--data-dir", "one"), 0)
    assert_exit(gen("--seed", "3", "--data-dir", "two"), 0)

    one = frozen_path(Path("one"), SUITE, 3)
    assert one.read_bytes() == frozen_path(Path("two"), SUITE, 3).read_bytes()


def test_gen_records_the_file_in_the_manifest(clients: Clients, suite: SmallSuite) -> None:
    write_config()
    data = Path("data")
    data.mkdir()
    other = {"url": "https://x.invalid/a", "sha256": "ab" * 32, "licence": "MIT", "size": 1}
    (data / "manifest.json").write_text(json.dumps({"locomo/a.json": other}), encoding="utf-8")

    assert_exit(gen("--seed", "4"), 0)

    path = frozen_path(data, SUITE, 4)
    content = path.read_bytes()
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"locomo/a.json", f"custom/{SUITE}-s4.jsonl"}
    assert manifest["locomo/a.json"] == other
    entry = manifest[f"custom/{SUITE}-s4.jsonl"]
    assert entry["size"] == len(content)
    assert entry["sha256"] == hashlib.sha256(content).hexdigest()  # header included
    assert entry["licence"] == "generated"
    assert entry["url"] == f"generated:{SUITE}:{VERSION}:4"
    assert dataset_hashes(data)[f"custom/{SUITE}-s4.jsonl"] == entry["sha256"]
    assert licences(data, [path]) == ["generated"]


def test_the_model_calls_are_traced(clients: Clients, suite: SmallSuite) -> None:
    write_config()

    assert_exit(gen(), 0)

    records = [
        json.loads(line)
        for path in Path("data/custom/traces").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert [(one["kind"], one["phase"], one["model"]) for one in records] == [
        ("model_call", "gen", GEN)
    ] * 3


# a frozen file stays


def test_a_frozen_suite_is_printed_without_any_model_call(
    clients: Clients, suite: SmallSuite
) -> None:
    write_config()
    first = gen()
    path = frozen_path(Path("data"), SUITE, 0)
    content = path.read_bytes()

    def refuse(messages: list[Message]) -> Message:
        raise AssertionError("the generator was called again")

    clients.gen_reply = refuse
    calls = clients.calls()

    second = gen()

    assert_printed(second, path)
    assert second.stdout == first.stdout
    assert clients.calls() == calls == 3
    assert path.read_bytes() == content


@pytest.mark.parametrize("lost", ["the entry", "the manifest"])
def test_a_frozen_suite_is_recorded_in_the_manifest_again(
    clients: Clients, suite: SmallSuite, lost: str
) -> None:
    write_config()
    assert_exit(gen("--seed", "2"), 0)
    data = Path("data")
    manifest = data / "manifest.json"
    key = f"custom/{SUITE}-s2.jsonl"
    other = {"url": "https://x.invalid/a", "sha256": "ab" * 32, "licence": "MIT", "size": 1}
    if lost == "the entry":
        manifest.write_text(json.dumps({"locomo/a.json": other}), encoding="utf-8")
    else:
        manifest.unlink()
    path = frozen_path(data, SUITE, 2)
    content = path.read_bytes()

    result = gen("--seed", "2")

    assert_printed(result, path)
    assert clients.calls() == 3  # those of the first time only
    assert path.read_bytes() == content
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    others = {"locomo/a.json"} if lost == "the entry" else set()
    assert set(entries) == {key} | others
    assert entries[key]["sha256"] == hashlib.sha256(content).hexdigest()
    assert entries[key]["size"] == len(content)
    assert entries[key]["licence"] == "generated"
    assert entries[key]["url"] == f"generated:{SUITE}:{VERSION}:2"


@pytest.mark.parametrize(("field", "value"), [("suite", "other"), ("seed", 5)])
def test_a_file_whose_header_does_not_fit_its_name_is_an_error(
    clients: Clients, suite: SmallSuite, field: str, value: object
) -> None:
    write_config()
    assert_exit(gen(), 0)
    path = frozen_path(Path("data"), SUITE, 0)
    header, _, body = path.read_bytes().partition(b"\n")
    fields = json.loads(header) | {field: value}
    path.write_bytes(json.dumps(fields).encode() + b"\n" + body)  # the hash still holds
    content = path.read_bytes()

    assert_error(gen())

    assert path.read_bytes() == content
    assert clients.calls() == 3


def test_another_seed_is_generated_beside_the_first(clients: Clients, suite: SmallSuite) -> None:
    write_config()

    assert_exit(gen("--seed", "1"), 0)
    assert_exit(gen("--seed", "2"), 0)

    assert clients.calls() == 6
    assert set(dataset_hashes(Path("data"))) == {
        f"custom/{SUITE}-s1.jsonl",
        f"custom/{SUITE}-s2.jsonl",
    }


@pytest.mark.parametrize("change", ["damaged", "header", "version"])
def test_a_damaged_or_outdated_file_is_not_replaced(
    clients: Clients, suite: SmallSuite, change: str
) -> None:
    write_config()
    assert_exit(gen(), 0)
    path = frozen_path(Path("data"), SUITE, 0)
    if change == "damaged":
        path.write_bytes(path.read_bytes().replace(b"belongs", b"belonged"))
    elif change == "header":
        path.write_bytes(b"nonsense\n" + path.read_bytes().partition(b"\n")[2])
    else:
        suite.version = VERSION + 1
    content = path.read_bytes()

    result = gen()

    line = assert_error(result)
    assert "move" in line.lower()
    assert path.read_bytes() == content
    assert clients.calls() == 3


# refusals


def test_a_config_without_a_generator_is_an_error(clients: Clients, suite: SmallSuite) -> None:
    write_config(gen=None)

    assert_error(gen())

    assert clients.calls() == 0
    assert nothing_frozen()


@pytest.mark.parametrize(
    "benchmarks",
    [
        {"locomo": {"protocol": "native"}},  # the config itself allows it here
        {"locomo": {"protocols": ["native"]}, "beam": {"protocol": "native"}},
        {"custom": {"suites": [SUITE]}},  # and refuses it here
    ],
)
def test_the_agent_model_is_never_the_generator(
    clients: Clients, suite: SmallSuite, benchmarks: dict[str, Any]
) -> None:
    write_config(gen=AGENT, benchmarks=benchmarks)

    assert_error(gen())

    assert clients.calls() == 0
    assert suite.contexts == []
    assert nothing_frozen()


def test_an_unknown_suite_is_an_error_that_names_the_known_ones(
    clients: Clients, suite: SmallSuite
) -> None:
    write_config()

    assert_error(invoke("gen", "no_such_suite", "--config", "run.yaml"), "no_such_suite", SUITE)

    assert clients.calls() == 0
    assert nothing_frozen()


def test_a_missing_config_is_an_error(clients: Clients, suite: SmallSuite) -> None:
    assert_error(invoke("gen", SUITE, "--config", "absent.yaml"), "absent.yaml")

    assert nothing_frozen()


@pytest.mark.parametrize(
    "failure",
    [ModelError("generator unreachable"), ValueError("the suite has no data")],
    ids=["model", "suite"],
)
def test_a_failure_is_one_error_line_and_leaves_nothing(
    clients: Clients, suite: SmallSuite, failure: Exception
) -> None:
    write_config()
    suite.failure = failure  # after the first episode

    assert_error(gen(), str(failure))

    assert nothing_frozen()


def test_bad_episodes_are_one_error_line(clients: Clients, suite: SmallSuite) -> None:
    write_config()
    make = suite.episode
    # Both episodes get the same instance ID.
    suite.episode = (  # type: ignore[method-assign]
        lambda seed, name, text, count: make(seed, "same", text, count)
    )

    assert_error(gen())

    assert nothing_frozen()


# the frozen suite as a benchmark


def test_fetch_data_works_with_the_custom_benchmark(suite: SmallSuite) -> None:
    write_config()

    result = invoke("fetch-data", "--config", "run.yaml")

    assert_exit(result, 0)
    assert "custom" in result.stdout


def test_a_run_without_the_frozen_file_names_the_command(
    clients: Clients, suite: SmallSuite
) -> None:
    write_config()

    assert_error(invoke("run", "run.yaml", "--no-judge"), f"memh gen {SUITE}")


@pytest.mark.parametrize("flags", [["--no-judge"], ["--dry-run"]], ids=["run", "dry-run"])
def test_the_generator_of_a_suite_is_never_run_on_it(
    clients: Clients, suite: SmallSuite, flags: list[str]
) -> None:
    write_config()
    assert_exit(gen("--seed", "7"), 0)  # written by GEN, which is now to be the agent
    endpoint = {"base_url": "http://model.invalid/v1"}
    models = {"agent": endpoint | {"model": GEN}, "judge": endpoint | {"model": JUDGE}}
    write_config(models=models)

    result = invoke("run", "run.yaml", *flags)

    assert_error(result, "custom", GEN)
    assert clients.calls() == 3  # those of generating
    assert not Path("runs").exists()


def test_a_run_answers_the_frozen_probes_and_stores_the_hash(
    clients: Clients, suite: SmallSuite
) -> None:
    write_config()
    assert_exit(gen("--seed", "7"), 0)  # the seed of the run

    result = invoke("run", "run.yaml", "--no-judge")

    assert_exit(result, 0)
    for line in ("jobs: 2", "units: 3", "done: 3", "errors: 0"):
        assert line in result.stdout.splitlines()
    (run_dir,) = (path for path in Path("runs").iterdir() if path.name != "timings.json")
    with ResultStore(run_dir) as store:
        (row,) = store.query("SELECT dataset_hashes FROM runs")
    content = frozen_path(Path("data"), SUITE, 7).read_bytes()
    assert json.loads(row["dataset_hashes"]) == {
        f"custom/{SUITE}-s7.jsonl": hashlib.sha256(content).hexdigest()
    }


# suites register when their module is imported


def test_the_command_imports_every_module_of_the_gen_package(tmp_path: Path) -> None:
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "zz_found.py").write_text(
        "from memh.gen.base import register_suite\n\n\n"
        "class Found:\n"
        "    name = 'zz_found'\n"
        "    version = 1\n\n"
        "    def generate(self, ctx):\n"
        "        return []\n\n\n"
        "register_suite(Found())\n",
        encoding="utf-8",
    )
    script = (
        "import sys\n"
        "import memh.gen\n"
        "memh.gen.__path__.append(sys.argv[1])\n"
        "import memh.cli\n"
        "from memh.gen.base import suite_names\n"
        "print('zz_found' in suite_names())\n"
    )
    environment = os.environ | {"PYTHONPATH": str(Path(memh.__file__).resolve().parents[1])}

    done = subprocess.run(
        [sys.executable, "-B", "-c", script, str(extra)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.stdout.strip() == "True", done.stderr


# the checker and the licence of a suite


def header_of(path: Path) -> dict[str, Any]:
    fields: dict[str, Any] = json.loads(path.read_bytes().partition(b"\n")[0])
    return fields


def manifest_entry(name: str) -> dict[str, Any]:
    entries = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
    entry: dict[str, Any] = entries[f"custom/{name}"]
    return entry


def native_config(judge: str = AGENT) -> None:
    """Only native benchmarks, so that the config allows the judge to be the agent model."""
    endpoint = {"base_url": "http://model.invalid/v1"}
    models = {
        "agent": endpoint | {"model": AGENT},
        "judge": endpoint | {"model": judge},
        "gen": endpoint | {"model": GEN},
    }
    write_config(models=models, benchmarks={"locomo": {"protocols": ["native"]}})


@pytest.mark.parametrize("judge", [JUDGE, AGENT], ids=["another judge", "the agent judges"])
def test_a_suite_that_does_not_use_the_checker_gets_a_writer_and_no_judge(
    clients: Clients, suite: SmallSuite, judge: str
) -> None:
    if judge == AGENT:
        native_config()
    else:
        write_config()

    result = gen()

    assert_exit(result, 0)
    (ctx,) = suite.contexts
    assert ctx.writer is not None and ctx.writer.model == GEN
    assert ctx.checker is None
    assert clients.built == [GEN]
    header = header_of(frozen_path(Path("data"), SUITE, 0))
    assert "checker" in header and header["checker"] is None
    assert "checked by" not in result.output


def test_a_suite_that_uses_the_checker_gets_the_judge_to_check(
    clients: Clients, suite: SmallSuite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(suite, "uses_checker", True, raising=False)
    write_config()

    assert_exit(gen(), 0)

    (ctx,) = suite.contexts
    assert ctx.writer is not None and ctx.checker is not None
    assert (ctx.writer.model, ctx.checker.model) == (GEN, JUDGE)
    assert sorted(clients.built) == sorted([GEN, JUDGE])


@pytest.mark.parametrize("name", [SUITE, "provenance", "commitments"])
def test_a_judge_without_its_key_does_not_stop_a_suite_that_does_not_use_it(
    clients: Clients, suite: SmallSuite, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    def keyed(endpoint: ModelEndpoint) -> FakeModel:
        OpenAIClient(endpoint)  # the real one refuses an unset key; it connects to nothing
        return clients(endpoint)

    monkeypatch.setattr("memh.cli.OpenAIClient", keyed)
    monkeypatch.delenv("MEMH_TEST_JUDGE_KEY", raising=False)
    if name != SUITE:
        clients.replies[GEN] = lambda messages: say("no")
    endpoint = {"base_url": "http://model.invalid/v1"}
    models = {
        "agent": endpoint | {"model": AGENT},
        "judge": endpoint | {"model": JUDGE, "api_key_env": "MEMH_TEST_JUDGE_KEY"},
        "gen": endpoint | {"model": GEN},
    }
    write_config(models=models)

    result = invoke("gen", name, "--config", "run.yaml")

    assert_exit(result, 0)
    header = header_of(frozen_path(Path("data"), name, 0))
    assert "checker" in header and header["checker"] is None


def test_a_suite_that_uses_the_checker_records_and_prints_its_name(
    clients: Clients, suite: SmallSuite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(suite, "uses_checker", True, raising=False)
    write_config()

    first = gen()
    second = gen()  # from the frozen file

    assert_exit(first, 0)
    assert_exit(second, 0)
    assert f"checked by: {JUDGE}" in first.stdout.splitlines()
    assert second.stdout == first.stdout
    assert header_of(frozen_path(Path("data"), SUITE, 0))["checker"] == JUDGE


def test_the_manifest_has_the_licence_of_the_suite(
    clients: Clients, suite: SmallSuite, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(suite, "licence", "CC0-1.0 (invented)", raising=False)
    write_config()

    assert_exit(gen(), 0)
    assert manifest_entry(f"{SUITE}-s0.jsonl")["licence"] == "CC0-1.0 (invented)"
    Path("data/manifest.json").unlink()
    assert_exit(gen(), 0)  # from the frozen file
    assert manifest_entry(f"{SUITE}-s0.jsonl")["licence"] == "CC0-1.0 (invented)"


# The hashes of the episodes as they were before the suite augmentation came, with a generator that
# never replies usably, so that every text stays as written.
BEFORE = {
    ("provenance", 0): "53e322d12a78d4919a1641cffd83bcc004e0a286c63b0ec1b989b5fe113d5f4c",
    ("provenance", 3): "9e321de784a27ea7b0e35489e627563f9b0db6750dd781494db017498b1d5faf",
    ("commitments", 0): "8b728284e541cf8521e607cd9877e7f0a87084ec9639a5964bac958a083c7792",
    ("commitments", 3): "e4cd59fed1adfd924c753a74385eed8e1115529af10286b435ddfafd3ff2a6f8",
}


@pytest.mark.parametrize(("name", "seed"), BEFORE)
def test_the_other_suites_give_the_same_episodes_as_before(
    clients: Clients, name: str, seed: int
) -> None:
    write_config()
    clients.replies[GEN] = lambda messages: say("no")

    result = invoke("gen", name, "--config", "run.yaml", "--seed", str(seed))

    assert_exit(result, 0)
    header = header_of(frozen_path(Path("data"), name, seed))
    assert "checker" in header and header["checker"] is None
    assert header["sha256"] == BEFORE[name, seed]
    assert "checked by" not in result.output
    assert manifest_entry(f"{name}-s{seed}.jsonl")["licence"] == "generated"


# the suite augmentation


def augmentation(seed: int = 0) -> Result:
    args = ["gen", "augmentation", "--config", "run.yaml", "--seed", str(seed)]
    return invoke(*args)


def fakes(clients: Clients, augworld: ModuleType) -> None:
    clients.replies[GEN] = augworld.Writer()
    clients.replies[JUDGE] = augworld.Checker()


def test_300_probes_are_generated_frozen_served_and_a_tenth_exported(
    clients: Clients, augworld: ModuleType
) -> None:
    augworld.write_data(
        Path("data"),
        [augworld.lme_item(f"m{number:03}") for number in range(71)],
        [augworld.conversation(f"k{number:02}") for number in range(10)],
    )
    fakes(clients, augworld)
    write_config(benchmarks={"custom": {"suites": ["augmentation"]}})

    result = augmentation(2)

    assert_exit(result, 0)
    path = frozen_path(Path("data"), "augmentation", 2)
    info, episodes = load_frozen(path)
    assert (info.model, info.checker) == (GEN, JUDGE)
    assert (info.episodes, info.probes) == (80, 300)
    lines = result.stdout.splitlines()
    for line in ("episodes: 80", "probes: 300", f"checked by: {JUDGE}"):
        assert line in lines
    entry = manifest_entry("augmentation-s2.jsonl")
    assert entry["licence"] == "CC BY-NC 4.0 (LoCoMo), MIT (LongMemEval)"
    assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    adapter = get_adapter("custom")
    refs = adapter.instances(Path("data/custom"), {"suites": ["augmentation"]}, 2)
    assert [adapter.load(Path("data/custom"), ref) for ref in refs] == episodes

    exported = invoke("audit-sample", "--suite", "augmentation", "--seed", "2")

    assert_exit(exported, 0)
    out = Path("data/custom/augmentation-s2-audit.csv")
    with out.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 30
    assert sorted(row["category"] for row in rows) == ["false_premise"] * 15 + ["now"] * 15
    for row in rows:
        if row["category"] == "now":
            assert re.fullmatch(
                r"amber\w+ \(2026-\d\d-\d\d\): My \w+ shade is amber\w+ since round 1\.",
                row["older"],
            ), row["older"]
            assert re.fullmatch(
                r"cobalt\w+ \(2026-\d\d-\d\d\): My \w+ shade is cobalt\w+ since round 2\.",
                row["newer"],
            ), row["newer"]
        else:
            assert row["premise"] and row["based_on"]


def test_the_judge_and_the_generator_must_differ_and_nothing_is_asked(
    clients: Clients, augworld: ModuleType
) -> None:
    augworld.small_data(Path("data"))
    fakes(clients, augworld)
    endpoint = {"base_url": "http://model.invalid/v1"}
    models = {
        "agent": endpoint | {"model": AGENT},
        "judge": endpoint | {"model": GEN},
        "gen": endpoint | {"model": GEN},
    }
    write_config(models=models)

    line = assert_error(augmentation())

    assert "unknown suite" not in line
    assert clients.calls() == 0
    assert not frozen_path(Path("data"), "augmentation", 0).exists()


def test_the_model_under_test_must_not_judge_its_own_questions(
    clients: Clients, augworld: ModuleType
) -> None:
    augworld.small_data(Path("data"))
    fakes(clients, augworld)
    native_config(judge=AGENT)

    line = assert_error(augmentation())

    assert "unknown suite" not in line
    assert clients.calls() == 0
    assert not frozen_path(Path("data"), "augmentation", 0).exists()
    assert nothing_frozen()


def test_a_frozen_suite_is_printed_even_if_the_agent_is_now_the_judge(
    clients: Clients, augworld: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("memh.gen.augmentation.PROBES", 6)
    monkeypatch.setattr("memh.gen.augmentation.HISTORIES", 1)
    augworld.small_data(Path("data"))
    fakes(clients, augworld)
    write_config()
    first = augmentation()
    assert_exit(first, 0)
    calls = clients.calls()
    native_config(judge=AGENT)

    second = augmentation()

    assert_exit(second, 0)
    assert second.stdout == first.stdout
    assert clients.calls() == calls


@pytest.mark.parametrize("missing", ["longmemeval", "locomo"])
def test_missing_data_is_an_error_before_any_model_call(
    clients: Clients, augworld: ModuleType, missing: str
) -> None:
    if missing == "locomo":
        augworld.write_longmemeval(Path("data"), [augworld.lme_item("m001")])
    else:
        augworld.write_locomo(Path("data"), [augworld.conversation("k00")])
    fakes(clients, augworld)
    write_config()

    assert_error(augmentation(), "fetch-data")

    assert clients.calls() == 0
    assert not frozen_path(Path("data"), "augmentation", 0).exists()
