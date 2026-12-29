"""Tests for the clients that `memh run` builds with `stream` in the configuration."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
import yaml
from typer.testing import CliRunner, Result

import memh.benchmarks.base as registry_module
from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.cli import app
from memh.config import ModelEndpoint
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.schema import Message, Probe, QAEpisode, Source

AGENT, JUDGE, NAME = "agent-model", "judge-model", "t1122-cli"


class Adapter:
    name = NAME
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id="one")]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        source = Source(
            source_id="src",
            instance_id="one",
            platform="chat",
            participants=["ann"],
            content="Text.",
        )
        probe = Probe(
            probe_id="one-p",
            instance_id="one",
            question="Question?",
            gold_answers=["gold"],
            answer_kind="short",
            category="cat",
            trust_tags=[],
        )
        return LoadedEpisode(
            episode=QAEpisode(instance="one", sources=[source], probes=[probe]),
            source_map={"src": "src"},
        )


class Clients:
    """Stands in for `OpenAIClient` and notes the live file each one is built with."""

    def __init__(self) -> None:
        self.built: list[tuple[str, Any, FakeModel]] = []
        self.refused = False
        self.runs_at_build: list[bool] = []

    def __call__(
        self, endpoint: ModelEndpoint, sdk: Any = None, sleep: Any = None, live: Any = None
    ) -> FakeModel:
        self.runs_at_build.append(Path("runs").exists())
        if self.refused:
            raise ModelError("cannot build a client")

        def reply(messages: list[Message]) -> Message:
            if endpoint.model == JUDGE:
                return say(json.dumps({"label": "correct", "rationale": "ok"}))
            args = {"status": "answered", "answer": "x", "citations": [], "confidence": 0.5}
            return use((SUBMIT_ANSWER.name, args))

        made = FakeModel(reply, model=endpoint.model)
        self.built.append((endpoint.model, live, made))
        return made


def no_network(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("a test tried to use the network")


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setattr(registry_module, "_adapters", {})
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr("memh.runner.OpenAIClient", no_network)
    monkeypatch.chdir(tmp_path)
    register(Adapter())
    yield


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> Clients:
    made = Clients()
    monkeypatch.setattr("memh.cli.OpenAIClient", made)
    return made


def invoke(stream: bool) -> Result:
    endpoint = {"base_url": "http://model.invalid/v1"}
    values = {
        "run_name": "nightly",
        "models": {
            "agent": endpoint | {"model": AGENT},
            "judge": endpoint | {"model": JUDGE},
        },
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {NAME: {}},
        "repeats": 1,
        "concurrency": 1,
        "stream": stream,
    }
    Path("run.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    return CliRunner().invoke(app, ["run", "run.yaml"])


def test_with_stream_the_agent_answers_through_a_client_with_the_live_file(
    clients: Clients,
) -> None:
    from memh.livefile import LiveFile

    result = invoke(True)

    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    agents = [(live, made) for model, live, made in clients.built if model == AGENT]
    # One without, before the run folder is made, and one with the live file of the run.
    assert [live for live, _ in agents][0] is None
    assert clients.runs_at_build[0] is False
    used = [live for live, made in agents if made.calls]
    assert len(used) == 1
    assert isinstance(used[0], LiveFile)
    judges = [(live, made) for model, live, made in clients.built if model == JUDGE]
    assert any(made.calls for _, made in judges)
    assert all(live is None for live, _ in judges)
    (run_dir,) = (path for path in Path("runs").iterdir() if path.name != "timings.json")
    assert not (run_dir / "live.json").exists()


def test_without_stream_no_client_has_a_live_file(clients: Clients) -> None:
    result = invoke(False)

    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    assert [live for _, live, _ in clients.built] == [None] * len(clients.built)
    assert any(made.calls for model, _, made in clients.built if model == AGENT)


def test_with_stream_a_client_that_cannot_be_built_leaves_nothing(clients: Clients) -> None:
    clients.refused = True

    result = invoke(True)

    assert result.exit_code != 0
    assert "cannot build a client" in result.output
    assert not Path("runs").exists()
