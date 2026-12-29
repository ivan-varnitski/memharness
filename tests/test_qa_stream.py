"""Tests for what the QA and environment jobs tell the live file they work on."""

import dataclasses
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from memh.agent.answer import SUBMIT_ANSWER
from memh.benchmarks.base import LoadedEpisode
from memh.config import Limits
from memh.envrun import EnvJob, run_env_instance
from memh.envs.base import EnvInstance, Observation, UnitOutcome
from memh.memory.folder import FolderMemory
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.qa import Delivery, QADeps, QAJob, run_qa_instance
from memh.schema import Message, Probe, QAEpisode, Source, ToolResult, ToolSpec
from memh.store import ResultStore
from memh.trace import TraceWriter

ARM = "folder-curated"
INSTANCE = "lme-q1"
SOURCE_IDS = ["src-7", "src-2", "src-9"]
PROBES = {"p-a": "Which colour is the door?", "p-b": "Who owns the boat?"}
# What a model call found in the file: (instance, arm, probe, source), or None for no entry.
Seen = tuple[str, str, str | None, str | None] | None


class Watch:
    """A live file with a clock that never holds anything back, and what a model sees in it."""

    def __init__(self, run_dir: Path) -> None:
        from memh.livefile import LiveFile, read_live

        ticks = iter(range(100, 10_000))
        self.run_dir = run_dir
        self.read = read_live
        self.live = LiveFile(run_dir, clock=lambda: float(next(ticks)))
        self.calls: list[tuple[str, Seen]] = []  # what was asked, and what was shown

    def look(self, asked: str) -> None:
        self.live.wrote("piece", None)
        entries = self.read(self.run_dir)
        seen: Seen = None
        if entries:
            (entry,) = entries
            seen = (entry["instance"], entry["arm"], entry["probe"], entry["source"])
        self.live.done()
        self.calls.append((asked, seen))

    def assert_outside_of_every_job(self) -> None:
        self.live.wrote("piece", None)
        assert self.read(self.run_dir) == []


def question_of(messages: list[Message]) -> str:
    return next(message.content for message in messages if message.role == "user")


def submit() -> Message:
    args = {"status": "answered", "answer": "done", "citations": [], "confidence": 0.5}
    return use((SUBMIT_ANSWER.name, args))


def loaded() -> LoadedEpisode:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    sources = [
        Source(
            source_id=source_id,
            instance_id=INSTANCE,
            timestamp=start + timedelta(days=index),
            platform="chat",
            participants=["ann"],
            content=f"Text of {source_id}.",
        )
        for index, source_id in enumerate(SOURCE_IDS)
    ]
    probes = [
        Probe(
            probe_id=probe_id,
            instance_id=INSTANCE,
            question=question,
            gold_answers=["gold"],
            answer_kind="short",
            category="single",
            trust_tags=[],
            evidence_source_ids=["src-2"],
        )
        for probe_id, question in PROBES.items()
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=INSTANCE, sources=sources, probes=probes),
        source_map={source_id: source_id for source_id in SOURCE_IDS},
    )


def qa_deps(
    root: Path, store: ResultStore, reply: Callable[[list[Message]], Message], live: Any
) -> QADeps:
    return QADeps(
        store=store,
        client=FakeModel(reply),
        traces=TraceWriter(root / "traces"),
        snapshots_dir=root / "snapshots",
        make_memory=lambda: FolderMemory("raw", root / "work"),
        clock=lambda: 0.0,
        sleep=lambda seconds: None,
        live=live,
    )


def qa_job(**changes: Any) -> QAJob:
    values: dict[str, Any] = {
        "run_id": "run-1",
        "benchmark": "lme",
        "arm": ARM,
        "loaded": loaded(),
        "repeats": 2,
        "seed": 11,
        "limits": Limits(),
        "delivery": Delivery(harness_writes=False, agent_curates=True),
    }
    return QAJob(**(values | changes))


def test_the_live_file_is_the_last_of_the_dependencies_and_off_by_default() -> None:
    last = dataclasses.fields(QADeps)[-1]

    assert last.name == "live"
    assert last.default is None


@pytest.mark.parametrize("fail", [False, True], ids=["answers", "a-failing-model"])
def test_a_qa_job_says_which_source_or_probe_it_works_on(tmp_path: Path, fail: bool) -> None:
    watch = Watch(tmp_path)

    def reply(messages: list[Message]) -> Message:
        question = question_of(messages)
        watch.look(question)
        if question.startswith("New material arrived"):
            return say("saved")
        if fail and question == PROBES["p-a"]:
            raise ModelError("agent unreachable")
        return submit()

    with ResultStore(tmp_path / "store") as store:
        run_qa_instance(qa_job(), qa_deps(tmp_path, store, reply, watch.live))

    reads = [(asked, seen) for asked, seen in watch.calls if asked not in PROBES.values()]
    assert [seen for _, seen in reads] == [
        (INSTANCE, ARM, None, source_id) for source_id in SOURCE_IDS
    ]
    for (asked, _), source_id in zip(reads, SOURCE_IDS, strict=True):
        assert f"Text of {source_id}." in asked
    answers = [(asked, seen) for asked, seen in watch.calls if asked in PROBES.values()]
    assert len(answers) == 4
    for probe_id, question in PROBES.items():
        found = [seen for asked, seen in answers if asked == question]
        assert found == [(INSTANCE, ARM, probe_id, None)] * 2
    watch.assert_outside_of_every_job()


def test_tta_attempts_are_not_shown(tmp_path: Path) -> None:
    watch = Watch(tmp_path)

    def reply(messages: list[Message]) -> Message:
        question = question_of(messages)
        watch.look(question)
        return say("saved") if question.startswith("New material arrived") else submit()

    job = qa_job(tta_probes=frozenset({"p-a"}), tta_offsets=(0,))
    with ResultStore(tmp_path / "store") as store:
        run_qa_instance(job, qa_deps(tmp_path, store, reply, watch.live))

    answers = [seen for asked, seen in watch.calls if asked == PROBES["p-a"]]
    # Two exam attempts, then two TTA attempts.
    assert answers == [(INSTANCE, ARM, "p-a", None)] * 2 + [None] * 2
    watch.assert_outside_of_every_job()


# The unit of each step; None between units.
SCRIPT: list[str | None] = [None, "u-mon", None, "u-tue", "u-mon", None]


class Walk:
    def __init__(self) -> None:
        self.index = 0

    def tools(self) -> list[ToolSpec]:
        return []

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        raise AssertionError("there is no tool")

    def prompt_section(self) -> str:
        return "You walk."

    def terminal(self) -> Any:
        from memh.agent.loop import Terminal

        spec = ToolSpec(name="act", description="Act.", parameters={"type": "object"})
        return Terminal(spec=spec, validate=lambda args: None)

    def _observe(self) -> Observation:
        return Observation(text=f"Obs {self.index}.", unit=SCRIPT[self.index], segment=0)

    def reset(self) -> Observation:
        return self._observe()

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        self.index += 1
        return self._observe() if self.index < len(SCRIPT) else None

    def outcomes(self) -> dict[str, UnitOutcome]:
        return {unit: UnitOutcome(scores={"tp": 1.0}) for unit in ("u-mon", "u-tue")}

    def close(self) -> None:
        pass


def test_an_environment_job_says_which_unit_it_works_on(tmp_path: Path) -> None:
    watch = Watch(tmp_path)

    def reply(messages: list[Message]) -> Message:
        watch.look(messages[-1].content)
        return use(("act", {}))

    units = [
        Probe(
            probe_id=unit,
            instance_id="pm-77",
            question=f"What was done in {unit}?",
            gold_answers=["gold"],
            answer_kind="free",
            category="day",
            trust_tags=[],
        )
        for unit in ("u-mon", "u-tue")
    ]
    job = EnvJob(
        run_id="run-1",
        benchmark="pm",
        arm=ARM,
        instance_id="pm-77",
        instance=EnvInstance(units=units, make_env=Walk, context_reset="none"),
        repeats=2,
        seed=11,
        limits=Limits(),
    )
    with ResultStore(tmp_path / "store") as store:
        run_env_instance(job, qa_deps(tmp_path, store, reply, watch.live))

    assert watch.calls == [
        (f"Obs {step}.", ("pm-77", ARM, unit, None))
        for _ in range(2)
        for step, unit in enumerate(SCRIPT)
    ]
    watch.assert_outside_of_every_job()
