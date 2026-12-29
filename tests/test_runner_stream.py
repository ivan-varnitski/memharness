"""Tests for the live file of a run of memh.runner, and for a whole run with a streaming model."""

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk

import memh.benchmarks.base as registry_module
from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.models.base import ModelError
from memh.models.client import OpenAIClient
from memh.models.fake import FakeModel, say, use
from memh.runlock import RunStopped, ask_to_stop
from memh.runner import RunSummary, run
from memh.schema import Message, Probe, QAEpisode, Source
from memh.store import ResultStore

QA = "t1122-qa"
RAW, CURATED = "folder-raw", "folder-curated"
NOW = datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC)
RUN_ID = "nightly-20260301T120005"
INSTANCES = ("qa-1", "qa-2")


class Adapter:
    name = QA
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return [InstanceRef(benchmark=self.name, instance_id=one) for one in INSTANCES]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        sources = [
            Source(
                source_id=f"src-{index}",
                instance_id=ref.instance_id,
                platform="chat",
                participants=["ann"],
                content=f"Text {index}.",
            )
            for index in range(2)
        ]
        probes = [
            Probe(
                probe_id=f"{ref.instance_id}-p",
                instance_id=ref.instance_id,
                question=f"Question {ref.instance_id}?",
                gold_answers=["gold"],
                answer_kind="short",
                category="cat",
                trust_tags=[],
            )
        ]
        return LoadedEpisode(
            episode=QAEpisode(instance=ref.instance_id, sources=sources, probes=probes),
            source_map={source.source_id: source.source_id for source in sources},
        )


def agent(messages: list[Message]) -> Message:
    question = next(message.content for message in messages if message.role == "user")
    if question.startswith("New material arrived"):
        return say("saved")
    if messages[-1].role == "user":
        return use(("glob", {"pattern": "**/*"}))
    args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def make_config(**changes: Any) -> RunConfig:
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model="judge-model")
    values: dict[str, Any] = {
        "run_name": "nightly",
        "models": Models(
            agent=endpoint.model_copy(update={"model": "agent-model"}), judge=endpoint
        ),
        "arms": [FolderArm(type="folder", variant=one) for one in ("raw", "curated")],
        "benchmarks": {QA: {}},
        "repeats": 1,
        "concurrency": 1,
        "seed": 7,
    }
    return RunConfig(**(values | changes))


class Bench:
    def __init__(self, root: Path) -> None:
        self.data_root = root / "data"
        self.runs_root = root / "runs"
        self.data_root.mkdir(parents=True)

    @property
    def run_dir(self) -> Path:
        return self.runs_root / RUN_ID

    @property
    def live_file(self) -> Path:
        return self.run_dir / "live.json"

    def run(self, config: RunConfig, client: Any, **kwargs: Any) -> RunSummary:
        return run(
            config,
            data_root=self.data_root,
            runs_root=self.runs_root,
            client=client,
            now=lambda: NOW,
            **kwargs,
        )


class Factory:
    """A client that is built from the live file of the run."""

    def __init__(self, reply: Callable[[list[Message]], Message] = agent) -> None:
        self.given: list[Any] = []
        self.model = FakeModel(self._reply)
        self.reply = reply

    def __call__(self, live: Any) -> FakeModel:
        self.given.append(live)
        return self.model

    def _reply(self, messages: list[Message]) -> Message:
        return self.reply(messages)


@pytest.fixture(autouse=True)
def adapter() -> Iterator[None]:
    register(Adapter())
    try:
        yield
    finally:
        registry_module._adapters.pop(QA, None)


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path)


def leaves_an_entry(factory: Factory) -> Callable[[list[Message]], Message]:
    """Tell the live file of a piece and never that the reply is complete."""

    def reply(messages: list[Message]) -> Message:
        factory.given[0].wrote("piece", None)
        return agent(messages)

    return reply


@pytest.mark.parametrize("concurrency", [1, 3])
def test_with_stream_the_client_is_built_from_the_live_file_of_the_run(
    bench: Bench, concurrency: int
) -> None:
    from memh.livefile import LiveFile, read_live

    factory = Factory()
    first: list[list[dict[str, Any]]] = []

    def reply(messages: list[Message]) -> Message:
        live = factory.given[0]
        live.wrote("piece", None)
        if not first:
            first.append(read_live(bench.run_dir))
        live.done()
        return agent(messages)

    factory.reply = reply

    summary = bench.run(make_config(stream=True, concurrency=concurrency), factory)

    assert summary.done == 4
    assert summary.ok
    (live,) = factory.given
    assert isinstance(live, LiveFile)
    # The first piece of the run is written at once, into the folder of this run.
    assert first[0]
    for entry in first[0]:
        assert entry["instance"] in INSTANCES
        assert entry["arm"] in (RAW, CURATED)
        assert (entry["probe"] is None) != (entry["source"] is None)
    assert not bench.live_file.exists()


def test_without_stream_the_function_gets_no_live_file(bench: Bench) -> None:
    factory = Factory()

    summary = bench.run(make_config(stream=False), factory)

    assert factory.given == [None]
    assert summary.done == 4
    assert summary.ok
    assert not bench.live_file.exists()


@pytest.mark.parametrize("stream", [False, True])
def test_a_client_that_is_given_is_used_as_it_is(bench: Bench, stream: bool) -> None:
    client = FakeModel(agent)

    summary = bench.run(make_config(stream=stream), client)

    assert summary.done == 4
    assert client.calls
    assert not bench.live_file.exists()


def test_a_dry_run_builds_no_client(bench: Bench) -> None:
    factory = Factory()

    bench.run(make_config(stream=True), factory, dry_run=True)

    assert factory.given == []
    assert not bench.live_file.exists()


@pytest.mark.parametrize("error", [None, RuntimeError, KeyboardInterrupt])
def test_the_file_is_removed_however_the_run_ends(
    bench: Bench, error: type[BaseException] | None
) -> None:
    factory = Factory()
    factory.reply = leaves_an_entry(factory)
    there: list[bool] = []

    def then(summary: RunSummary, events: Any) -> int:
        there.append(True)
        if error is not None:
            raise error("over")
        return 0

    if error is None:
        bench.run(make_config(stream=True), factory, then=then)
    else:
        with pytest.raises(error):
            bench.run(make_config(stream=True), factory, then=then)

    assert there == [True]
    assert factory.given[0] is not None
    assert not bench.live_file.exists()


def test_the_file_is_removed_when_the_run_is_stopped(bench: Bench) -> None:
    factory = Factory()
    there: list[bool] = []

    def reply(messages: list[Message]) -> Message:
        factory.given[0].wrote("piece", None)
        there.append(bench.live_file.exists())
        ask_to_stop(bench.run_dir)
        return agent(messages)

    factory.reply = reply

    with pytest.raises(RunStopped):
        bench.run(make_config(stream=True), factory)

    assert there[0] is True
    assert not bench.live_file.exists()


def test_an_old_file_is_removed_at_the_start(bench: Bench) -> None:
    def fails(messages: list[Message]) -> Message:
        if any(message.content == "Question qa-1?" for message in messages):
            raise ModelError("agent unreachable")
        return agent(messages)

    config = make_config(stream=True)
    bench.run(config, Factory(fails))
    bench.live_file.write_text('{"jobs": [{"instance": "left over"}]}', encoding="utf-8")
    there: list[bool] = []

    def look(messages: list[Message]) -> Message:
        there.append(bench.live_file.exists())
        return agent(messages)

    factory = Factory(look)
    summary = bench.run(config, factory, resume=True)

    assert summary.ok
    assert there and not any(there)


# A whole run through `OpenAIClient`


class Stream(openai.Stream):  # type: ignore[type-arg]
    def __init__(self, pieces: list[dict[str, Any]], look: Callable[[], None]) -> None:
        self.response = httpx2.Response(200, headers={"content-type": "text/event-stream"})
        self._pieces, self._look = pieces, look

    def __stream__(self) -> Iterator[Any]:
        for piece in self._pieces:
            yield ChatCompletionChunk.construct(**piece)
            self._look()


class SDK:
    """Answers like `agent`, in one piece or in many, as it is asked."""

    def __init__(self, look: Callable[[], None]) -> None:
        self.streamed: list[bool] = []
        self.look = look
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request: Any) -> Any:
        self.streamed.append(request.get("stream") is True)
        messages = [
            Message(
                role="assistant" if sent["role"] == "assistant" else sent["role"],
                content=sent["content"] or "",
                tool_call_id=sent.get("tool_call_id"),
            )
            for sent in request["messages"]
        ]
        reply = agent(messages)
        calls = [
            {
                "index": index,
                "id": f"id-{index}",
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.args)},
            }
            for index, call in enumerate(reply.tool_calls)
        ]
        # The same numbers for both ways, and others for every call.
        size = sum(len(message.content) for message in messages)
        usage = {"prompt_tokens": size, "completion_tokens": 9, "total_tokens": size + 9}
        head: dict[str, Any] = {"id": "c", "created": 0, "model": "m"}
        if not request.get("stream"):
            message: dict[str, Any] = {"role": "assistant", "content": reply.content}
            if calls:
                message["tool_calls"] = calls
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            whole = head | {"object": "chat.completion", "choices": [choice], "usage": usage}
            return ChatCompletion.construct(**whole)  # type: ignore[arg-type]

        def piece(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            return head | {"object": "chat.completion.chunk", "choices": [choice]}

        pieces = [piece({"content": character}) for character in reply.content]
        for call in calls:
            function: Any = call["function"]
            arguments = function["arguments"]
            start = call | {"function": function | {"arguments": arguments[:2]}}
            rest = {"index": call["index"], "function": {"arguments": arguments[2:]}}
            pieces += [piece({"tool_calls": [start]}), piece({"tool_calls": [rest]})]
        pieces.append(piece({}, "stop"))
        pieces.append(head | {"object": "chat.completion.chunk", "choices": [], "usage": usage})
        return Stream(pieces, self.look)


TIMES = {"at", "latency_ms", "wall_ms", "duration_ms", "quiesce_ms", "memory_tool_ms"}


def without_times(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in TIMES | {"snapshot_path"}}


def stored(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    with ResultStore(run_dir) as store:
        return {
            table: sorted(
                (without_times(row) for row in store.query(f"SELECT * FROM {table}")),
                key=repr,
            )
            for table in ("attempts", "model_calls", "tool_calls", "internalizations")
        }


def traced(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        path.name: [
            without_times(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        for path in sorted((run_dir / "traces").glob("*.jsonl"))
    }


def test_a_streamed_run_leaves_what_any_run_leaves(tmp_path: Path) -> None:
    from memh.livefile import read_live

    shown: list[dict[str, Any]] = []
    results = {}

    def watching(run_dir: Path) -> Callable[[], None]:
        return lambda: shown.extend(read_live(run_dir))

    def building(config: RunConfig, sdk: Any) -> Callable[[Any], OpenAIClient]:
        return lambda live: OpenAIClient(config.models.agent, sdk=sdk, live=live)

    for stream in (False, True):
        bench = Bench(tmp_path / f"stream-{stream}")
        sdk = SDK(watching(bench.run_dir))
        config = make_config(stream=stream)

        summary = bench.run(config, building(config, sdk))

        assert summary.ok
        assert summary.done == 4
        assert sdk.streamed and set(sdk.streamed) == {stream}
        assert not bench.live_file.exists()
        results[stream] = (stored(bench.run_dir), traced(bench.run_dir))

    assert results[True] == results[False]
    assert results[True][0]["model_calls"]
    assert results[True][1]
    assert shown  # the file was there while the replies came
    assert {entry["instance"] for entry in shown} <= set(INSTANCES)
