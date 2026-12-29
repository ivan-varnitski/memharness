"""Tests for memh.envrun: an episode in which the environment drives the loop."""

import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import FrozenInstanceError, dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import pytest

from memh.agent.loop import AgentLoop, LoopResult, Terminal
from memh.agent.prompts import build_system_prompt
from memh.config import Limits
from memh.envrun import EnvJob, run_env_instance
from memh.envs.base import EnvInstance, Observation, UnitOutcome
from memh.memory.base import RunContext
from memh.memory.folder import FolderMemory
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.qa import QADeps, attempt_seed
from memh.schema import (
    Answer,
    Message,
    Probe,
    QuiesceStatus,
    Scope,
    StepContext,
    ToolResult,
    ToolSpec,
    UsageRecord,
)
from memh.store import ResultStore, UnitKey
from memh.trace import TraceWriter

ARM = "folder-raw"
INSTANCE = "pm-gold-77"
UNITS = ("u-mon", "u-tue", "u-wed")

# (observation text, unit, segment). The unit u-mon spans two steps with another between them.
Script = list[tuple[str, str | None, int]]
SCRIPT: Script = [
    ("Monday morning.", "u-mon", 0),
    ("A note arrives.", None, 0),
    ("Monday evening.", "u-mon", 0),
    ("Tuesday.", "u-tue", 1),
    ("Rain starts.", None, 1),
    ("Wednesday.", "u-wed", 2),
]
TEXTS = [text for text, _, _ in SCRIPT]

PROMPT = "You walk through a small house."
# What the memory adds before every step of the loop: 10 characters, 3 tokens.
INJECTED = "N" * 10


def tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


# The agent


def turn(content: str, *calls: tuple[str, dict[str, Any]]) -> Message:
    if not calls:
        return say(content)
    return use(*calls).model_copy(update={"content": content})


def act(step: int) -> tuple[str, dict[str, Any]]:
    # Only the terminal of this very step accepts this choice.
    return ("act", {"choice": f"c{step}"})


def recall(ms: float, spend: int, ids: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    args: dict[str, Any] = {"ms": ms, "spend": spend}
    if ids is not None:
        args["ids"] = ids
    return ("recall", args)


# What the agent replies at each step of SCRIPT. The content lengths give tokens_out:
# step 0: 1 + 2, step 1: 1 + 0, step 2: 3 + 4, step 3: 5 + 0, step 4: 10, step 5: 1 + 6.
REPLIES: list[list[Message]] = [
    [turn("a" * 4, recall(2.5, 3, ["s2", "s1"])), turn("a" * 8, act(0))],
    [turn("e" * 4, recall(9.0, 5, ["n1"])), turn("", act(1))],
    [turn("a" * 12, recall(4.0, 7, ["s1", "s3"]), ("look", {})), turn("a" * 16, act(2))],
    [turn("b" * 20, recall(1.5, 11)), turn("", act(3))],
    [turn("d" * 40, recall(8.0, 13), act(4))],
    # No terminal call, also not after the reminder.
    [turn("c" * 4), turn("c" * 24)],
]


def scripted(
    script: Script = SCRIPT, replies: list[list[Message]] = REPLIES
) -> Callable[[list[Message]], Message]:
    """Reply by the latest observation and how often the agent has replied since it."""
    by_text = {text: one for (text, _, _), one in zip(script, replies, strict=True)}

    def reply(messages: list[Message]) -> Message:
        at = max(
            index
            for index, message in enumerate(messages)
            if message.role == "user" and message.content in by_text
        )
        done = sum(message.role == "assistant" for message in messages[at:])
        return by_text[messages[at].content][done]

    return reply


def step_of(messages: Sequence[Message], script: Script = SCRIPT) -> int:
    """The step whose observation is the latest in the conversation."""
    texts = [text for text, _, _ in script]
    return next(
        texts.index(message.content)
        for message in reversed(messages)
        if message.role == "user" and message.content in texts
    )


# The fakes


@dataclass
class Faults:
    """``at`` maps an event name to (the call numbers that raise, or None for all, exception)."""

    at: dict[str, tuple[set[int] | None, BaseException]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    observe: Callable[[str], None] = lambda name: None
    waited_s: float = 0.0  # what the running quiesce reports as its wait

    def hit(self, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1
        self.observe(name)
        if name in self.at:
            numbers, error = self.at[name]
            if numbers is None or self.counts[name] in numbers:
                raise error


def default_outcomes(actions: list[Any]) -> dict[str, UnitOutcome]:
    seen = json.dumps(actions)
    return {
        "u-mon": UnitOutcome(
            answer=Answer(status="answered", answer=seen, confidence=0.5),
            scores={"precision": 0.5, "recall": 1.0},
        ),
        "u-tue": UnitOutcome(scores={"precision": 0.25}),
        "u-wed": UnitOutcome(answer=Answer(status="abstained", answer="", confidence=0.0)),
    }


class Walk:
    """A scripted environment. Its terminal accepts only the choice of the current step."""

    def __init__(
        self,
        script: Script,
        log: list[tuple[str, Any]],
        faults: Faults,
        outcomes: Callable[[list[Any]], dict[str, UnitOutcome]],
    ) -> None:
        self.script = script
        self.log = log
        self.faults = faults
        self.make_outcomes = outcomes
        self.index = 0
        self.actions: list[Any] = []
        self.closed = 0

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="look", description="Look.", parameters={"type": "object"})]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        self.faults.hit("env.call")
        assert tool == "look"
        return ToolResult(content="a red door", source_ids=["env-src"], duration_ms=100.0)

    def prompt_section(self) -> str:
        self.faults.hit("env.prompt_section")
        return PROMPT

    def terminal(self) -> Terminal:
        self.faults.hit("env.terminal")
        choice = f"c{self.index}"
        spec = ToolSpec(
            name="act",
            description="Act.",
            parameters={
                "type": "object",
                "properties": {"choice": {"type": "string", "enum": [choice]}},
            },
        )

        def validate(args: dict[str, Any]) -> None:
            if args != {"choice": choice}:
                raise ValueError(f"choose {choice}")

        return Terminal(spec=spec, validate=validate)

    def _observe(self) -> Observation:
        text, unit, segment = self.script[self.index]
        return Observation(text=text, unit=unit, segment=segment)

    def reset(self) -> Observation:
        self.faults.hit("env.reset")
        return self._observe()

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        self.faults.hit("env.step")
        self.actions.append(None if action is None else action["choice"])
        self.index += 1
        return self._observe() if self.index < len(self.script) else None

    def outcomes(self) -> dict[str, UnitOutcome]:
        self.faults.hit("env.outcomes")
        self.log.append(("outcomes", None))
        return self.make_outcomes(self.actions)

    def close(self) -> None:
        self.closed += 1
        self.faults.hit("env.close")


class Notebook(FolderMemory):
    """The raw folder with a `recall` tool, an injected note and a metered model use."""

    def __init__(self, work_dir: Path, log: list[tuple[str, Any]], faults: Faults) -> None:
        super().__init__("raw", work_dir)
        self.log = log
        self.faults = faults
        self.closed = 0
        self.totals: dict[str, UsageRecord] = {}

    def _spend(self, model: str, tokens_in: int, tokens_out: int, gpu_s: float | None) -> None:
        old = self.totals.get(model)
        self.totals[model] = UsageRecord(
            model=model,
            tokens_in=tokens_in + (old.tokens_in if old else 0),
            tokens_out=tokens_out + (old.tokens_out if old else 0),
            calls=1 + (old.calls if old else 0),
            wall_s=0.5 + (old.wall_s if old else 0.0),
            gpu_s=None if gpu_s is None else gpu_s + ((old.gpu_s or 0.0) if old else 0.0),
        )

    def open(self, ctx: RunContext, instance_id: str, scope: Scope | None) -> None:
        self.log.append(("open", (ctx, instance_id)))
        self.faults.hit("memory.open")
        super().open(ctx, instance_id, scope)
        self.totals = {}
        # Spent before any step: it belongs to no unit.
        self._spend("extract", 1000, 1000, None)

    def tools(self) -> list[ToolSpec]:
        spec = ToolSpec(name="recall", description="Recall.", parameters={"type": "object"})
        return [*super().tools(), spec]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        self.faults.hit("memory.call")
        if tool != "recall":
            return super().call(tool, args)
        self._spend("extract", args["spend"], 1, None)
        self._spend("embed", 2 * args["spend"], 0, 0.25)
        return ToolResult(content="found", source_ids=args.get("ids"), duration_ms=args["ms"])

    def context_injection(self, step: StepContext) -> list[Message]:
        assert step.phase == "env"
        return [Message(role="user", content=INJECTED)]

    def quiesce(self, timeout_s: float) -> QuiesceStatus:
        self.log.append(("quiesce", timeout_s))
        self.faults.hit("memory.quiesce")
        return QuiesceStatus(
            done=False,
            pending=20 + self.faults.counts["memory.quiesce"],
            waited_s=self.faults.waited_s,
        )

    def prompt_section(self) -> str:
        self.faults.hit("memory.prompt_section")
        return super().prompt_section()

    def pending(self) -> int:
        self.log.append(("pending", None))
        self.faults.hit("memory.pending")
        return 4

    def usage(self) -> list[UsageRecord]:
        self.log.append(("usage", None))
        self.faults.hit("memory.usage")
        return list(self.totals.values())

    def snapshot(self, path: Path) -> None:
        self.log.append(("snapshot", path))

    def restore(self, path: Path, pause_background: bool = False) -> None:
        self.log.append(("restore", path))

    def close(self) -> None:
        self.closed += 1
        super().close()
        self.faults.hit("memory.close")


def wall_of(step: int) -> float:
    """The wall time the harness is told each step took."""
    return float(10 * 2**step)


@dataclass
class Loop:
    """One call of AgentLoop.run."""

    step: int
    kwargs: dict[str, Any]
    messages: list[Message]
    result: LoopResult | None = None


def unit_probe(unit: str, instance: str) -> Probe:
    return Probe(
        probe_id=unit,
        instance_id=instance,
        question=f"What was done in {unit}?",
        gold_answers=["gold"],
        answer_kind="free",
        category="day",
        trust_tags=[],
    )


@dataclass
class Harness:
    root: Path
    store: ResultStore
    traces: TraceWriter
    script: Script = field(default_factory=lambda: list(SCRIPT))
    log: list[tuple[str, Any]] = field(default_factory=list)
    memories: list[Notebook] = field(default_factory=list)
    envs: list[Walk] = field(default_factory=list)
    loops: list[Loop] = field(default_factory=list)
    faults: Faults = field(default_factory=Faults)

    def run(
        self,
        reply: Callable[[list[Message]], Message] | None = None,
        *,
        script: Script | None = None,
        units: Sequence[str] = UNITS,
        reset: str = "none",
        repeats: int = 1,
        seed: int = 11,
        limits: Limits | None = None,
        instance: str = INSTANCE,
        faults: dict[str, tuple[set[int] | None, BaseException]] | None = None,
        outcomes: Callable[[list[Any]], dict[str, UnitOutcome]] = default_outcomes,
        outcomes_per_env: Sequence[Callable[[list[Any]], dict[str, UnitOutcome]]] = (),
        script_per_env: Sequence[Script] = (),
        observe: Callable[[str], None] = lambda name: None,
    ) -> FakeModel:
        """Run one job with fresh logs, fakes and model, and return the model."""
        self.script = list(script or SCRIPT)
        self.log.clear()
        self.memories.clear()
        self.envs.clear()
        self.loops.clear()
        self.faults = Faults(dict(faults or {}), observe=observe)
        client = FakeModel(reply or scripted(self.script))

        def make_env() -> Walk:
            self.faults.hit("make_env")
            number = len(self.envs)
            walk = Walk(
                script_per_env[number] if number < len(script_per_env) else self.script,
                self.log,
                self.faults,
                outcomes_per_env[number] if number < len(outcomes_per_env) else outcomes,
            )
            self.envs.append(walk)
            return walk

        def make_memory() -> Notebook:
            self.faults.hit("make_memory")
            memory = Notebook(self.root / "work", self.log, self.faults)
            self.memories.append(memory)
            return memory

        job = EnvJob(
            run_id="run-9",
            benchmark="pm",
            arm=ARM,
            instance_id=instance,
            instance=EnvInstance(
                units=[unit_probe(unit, instance) for unit in units],
                make_env=make_env,
                context_reset=reset,
            ),
            repeats=repeats,
            seed=seed,
            limits=limits or Limits(),
        )
        deps = QADeps(
            store=self.store,
            client=client,
            traces=self.traces,
            snapshots_dir=self.root / "snapshots",
            make_memory=make_memory,
        )
        run_env_instance(job, deps)
        return client

    def rows(self, table: str = "attempts") -> list[dict[str, Any]]:
        return self.store.query(f"SELECT * FROM {table}")

    def attempts(self) -> dict[tuple[str, int], dict[str, Any]]:
        found = self.rows()
        by_unit = {(row["probe_id"], row["repeat"]): row for row in found}
        assert len(by_unit) == len(found)
        return by_unit

    def named(self, name: str) -> list[Any]:
        return [detail for one, detail in self.log if one == name]


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    with ResultStore(tmp_path / "store") as store:
        made = Harness(root=tmp_path, store=store, traces=TraceWriter(tmp_path / "traces"))
        original = AgentLoop.run

        def spy(self: AgentLoop, **kwargs: Any) -> LoopResult:
            messages = list(kwargs["messages"])
            step = step_of(messages, made.script)
            loop = Loop(step=step, kwargs=kwargs, messages=messages)
            made.loops.append(loop)
            made.log.append(("loop", step))
            result = original(self, **kwargs)
            # A real clock gives no fixed numbers, so the loop's wall time is replaced.
            loop.result = result.model_copy(update={"wall_ms": wall_of(step)})
            return loop.result

        monkeypatch.setattr(AgentLoop, "run", spy)
        yield made


def every(repeats: int, units: Sequence[str] = UNITS) -> set[tuple[str, int]]:
    return {(unit, repeat) for unit in units for repeat in range(repeats)}


# The job


def test_the_job_is_a_frozen_dataclass() -> None:
    def make_env() -> Walk:
        raise AssertionError("not made here")

    instance = EnvInstance(units=[], make_env=make_env, context_reset="none")
    job = EnvJob(
        run_id="r",
        benchmark="pm",
        arm=ARM,
        instance_id="i",
        instance=instance,
        repeats=2,
        seed=3,
        limits=Limits(),
    )

    assert (job.run_id, job.benchmark, job.arm, job.instance_id) == ("r", "pm", ARM, "i")
    assert (job.instance, job.repeats, job.seed, job.limits) == (instance, 2, 3, Limits())
    with pytest.raises(FrozenInstanceError):
        job.repeats = 3  # type: ignore[misc]


# The episode


def test_each_repeat_has_its_own_new_memory_and_environment(harness: Harness) -> None:
    harness.run(repeats=3)

    assert len(harness.memories) == 3
    assert len(harness.envs) == 3
    assert [env.actions for env in harness.envs] == [["c0", "c1", "c2", "c3", "c4", None]] * 3
    assert [env.closed for env in harness.envs] == [1, 1, 1]
    assert [memory.closed for memory in harness.memories] == [1, 1, 1]
    opened = harness.named("open")
    assert [context for context, _ in opened] == [RunContext(run_id="run-9", arm=ARM)] * 3
    ids = [instance for _, instance in opened]
    assert len(set(ids)) == 3
    for one in ids:
        assert re.fullmatch(r"inst-[0-9a-f]+", one)
        assert "gold" not in one


def test_the_memory_instance_id_is_a_hash_of_instance_and_repeat(harness: Harness) -> None:
    def ids(instance: str) -> list[str]:
        harness.run(repeats=2, instance=instance)
        return [one for _, one in harness.named("open")]

    first = ids(INSTANCE)
    # Stable: the same instance and repeat give the same ID again.
    harness.store.drop_units([UnitKey(unit, ARM, repeat, -1) for unit, repeat in every(2)])
    assert ids(INSTANCE) == first
    other = ids("pm-gold-78")
    assert not set(first) & set(other)


def test_memory_is_never_snapshotted_or_restored(harness: Harness) -> None:
    harness.run(reset="day", repeats=2)

    assert harness.named("snapshot") == []
    assert harness.named("restore") == []


def test_the_loop_gets_the_environment_and_the_limits(harness: Harness) -> None:
    limits = Limits(
        max_steps_answer=5, max_tokens_answer=900, max_tokens_reply=700, max_steps_internalize=1
    )

    client = harness.run(limits=limits, repeats=2, seed=23)

    assert [loop.step for loop in harness.loops] == [0, 1, 2, 3, 4, 5] * 2
    for number, loop in enumerate(harness.loops):
        repeat, step = divmod(number, 6)
        assert loop.kwargs["phase"] == "env"
        assert loop.kwargs["extra_tools"] is harness.envs[repeat]
        assert loop.kwargs["memory"] is harness.memories[repeat]
        assert loop.kwargs["max_steps"] == 5
        assert loop.kwargs["max_tokens"] == 900
        assert loop.kwargs["max_reply_tokens"] == 700
        assert loop.kwargs["seed"] == attempt_seed(23, f"{INSTANCE}/{step}", repeat)
        terminal = loop.kwargs["terminal"]
        assert terminal.spec.parameters["properties"]["choice"]["enum"] == [f"c{step}"]
    # The model was offered the memory's tools, the environment's and the terminal.
    assert {"recall", "look", "act"} <= {tool.name for tool in client.calls[0].tools}


def test_the_prompt_and_observations_reach_the_model(harness: Harness) -> None:
    harness.run()

    system = build_system_prompt(harness.memories[0].prompt_section(), env_section=PROMPT)
    assert isinstance(system, str)
    assert harness.loops[0].messages == [
        Message(role="system", content=system),
        Message(role="user", content=TEXTS[0]),
    ]
    # Each observation is added to the conversation the loop before it left.
    for before, loop in zip(harness.loops, harness.loops[1:], strict=False):
        assert before.result is not None
        assert loop.messages == [
            *before.result.messages,
            Message(role="user", content=TEXTS[loop.step]),
        ]


def test_an_invalid_action_is_passed_as_none(harness: Harness) -> None:
    # Step 0 tries the choice of another step until its step budget runs out.
    wrong = [turn("", ("act", {"choice": "c9"}))] * 3
    replies = [wrong, *REPLIES[1:]]

    harness.run(scripted(replies=replies), limits=Limits(max_steps_answer=3))

    assert harness.envs[0].actions == [None, "c1", "c2", "c3", "c4", None]
    attempts = harness.attempts()
    # One step of u-mon failed and the other did not: the unit counts as exhausted.
    assert attempts["u-mon", 0]["budget_exhausted"] is True
    assert attempts["u-mon", 0]["turns"] == 5  # 3 + 2
    assert attempts["u-tue", 0]["budget_exhausted"] is False


def test_a_later_step_without_a_terminal_call_also_exhausts_the_unit(harness: Harness) -> None:
    replies = [*REPLIES]
    replies[2] = [turn("hm"), turn("hm")]

    harness.run(scripted(replies=replies))

    assert harness.envs[0].actions == ["c0", "c1", None, "c3", "c4", None]
    assert harness.attempts()["u-mon", 0]["budget_exhausted"] is True


# Reset policies


def with_segments(segments: Sequence[int]) -> Script:
    return [
        (text, unit, segment) for (text, unit, _), segment in zip(SCRIPT, segments, strict=True)
    ]


@pytest.mark.parametrize(
    ("reset", "segments", "resets"),
    [
        ("none", [0, 0, 1, 1, 0, 0], []),
        # A segment that goes back also differs from the one before.
        ("day", [0, 0, 1, 1, 0, 0], [2, 4]),
        ("day", [3, 4, 5, 5, 5, 7], [1, 2, 5]),
        ("day", [2, 2, 2, 2, 2, 2], []),
        ("n_steps:1", [0, 0, 0, 0, 0, 0], [1, 2, 3, 4, 5]),
        ("n_steps:2", [0, 1, 2, 3, 4, 5], [2, 4]),
        ("n_steps:4", [0, 0, 0, 0, 0, 0], [4]),
        ("n_steps:6", [0, 0, 0, 0, 0, 0], []),
    ],
)
def test_reset_policies_start_new_conversations_and_quiesce(
    harness: Harness, reset: str, segments: list[int], resets: list[int]
) -> None:
    script = with_segments(segments)
    limits = Limits(quiesce_timeout_s=12.5)

    harness.run(script=script, reset=reset, repeats=2, limits=limits)

    one_repeat: list[tuple[str, Any]] = []
    for step in range(6):
        if step in resets:
            one_repeat.append(("quiesce", 12.5))
        one_repeat.append(("loop", step))
    # The last wait, after the last step, under every policy.
    one_repeat.append(("quiesce", 12.5))
    events = [event for event in harness.log if event[0] in ("loop", "quiesce")]
    assert events == one_repeat * 2

    for before, loop in zip(harness.loops, harness.loops[1:], strict=False):
        if loop.step == 0:
            continue
        observation = Message(role="user", content=TEXTS[loop.step])
        assert before.result is not None
        if loop.step in resets:
            assert loop.messages == [harness.loops[0].messages[0], observation]
        else:
            assert loop.messages == [*before.result.messages, observation]
    # A new repeat starts a new conversation.
    assert harness.loops[6].messages == harness.loops[0].messages


@pytest.mark.parametrize(
    "reset",
    ["", "session", "Day", "n_steps", "n_steps:", "n_steps:0", "n_steps:-1", "n_steps:two"]
    + ["n_steps:1.5", "n_sources:2"],
)
def test_an_unknown_reset_policy_is_refused_before_the_episode(
    harness: Harness, reset: str
) -> None:
    with pytest.raises(ValueError):
        harness.run(reset=reset)

    assert harness.envs == []
    assert harness.loops == []
    assert harness.named("open") == []
    assert harness.rows() == []


# What is stored


def test_the_units_are_the_probes_of_the_instance(harness: Harness) -> None:
    harness.run(repeats=2)

    assert [(row["benchmark"], row["instance_id"]) for row in harness.rows("instances")] == [
        ("pm", INSTANCE)
    ]
    assert sorted(row["probe_id"] for row in harness.rows("probes")) == list(UNITS)
    attempts = harness.attempts()
    assert set(attempts) == every(2)
    for row in attempts.values():
        assert (row["benchmark"], row["instance_id"], row["arm"]) == ("pm", INSTANCE, ARM)
        assert (row["tta_offset"], row["error"], row["carried"]) == (-1, None, False)


def test_a_unit_sums_its_steps(harness: Harness) -> None:
    client = harness.run()

    attempts = harness.attempts()
    steps = {"u-mon": [0, 2], "u-tue": [3], "u-wed": [5]}
    for unit, own in steps.items():
        calls = [one for one in client.calls if step_of(one.messages) in own]
        row = attempts[unit, 0]
        assert row["turns"] == len(calls)
        assert row["tokens_in"] == sum(tokens(m.content) for one in calls for m in one.messages)
        assert row["wall_ms"] == sum(wall_of(step) for step in own)
    # Turns: two steps of two calls, then two calls, then a say and a say after the reminder.
    assert [attempts[unit, 0]["turns"] for unit in UNITS] == [4, 2, 2]
    # 1 + 2 + 3 + 4, then 5 + 0, then 1 + 6.
    assert [attempts[unit, 0]["tokens_out"] for unit in UNITS] == [10, 5, 7]
    # Per model call 3 tokens of injected note, per recall 2 tokens of "found":
    # u-mon 4 * 3 + 2 * 2, u-tue 2 * 3 + 2, u-wed 2 * 3. What `look` returns does not count.
    assert [attempts[unit, 0]["memory_injected_tokens"] for unit in UNITS] == [16, 8, 6]
    # u-mon 2.5 + 4.0; `look` is not a memory tool.
    assert [attempts[unit, 0]["memory_tool_ms"] for unit in UNITS] == [6.5, 1.5, 0.0]
    # 10 + 40, 80, 320.
    assert [attempts[unit, 0]["wall_ms"] for unit in UNITS] == [50.0, 80.0, 320.0]
    sources = [attempts[unit, 0]["retrieved_source_ids"] for unit in UNITS]
    assert json.loads(sources[0]) == ["s2", "s1", "s3"]
    assert sources[1:] == [None, None]
    assert [attempts[unit, 0]["budget_exhausted"] for unit in UNITS] == [False, False, True]


def test_retrieved_sources_are_kept_when_only_one_step_has_any(harness: Harness) -> None:
    replies = [*REPLIES]
    replies[0] = [turn("", recall(1.0, 1), act(0))]

    harness.run(scripted(replies=replies))

    stored = harness.attempts()["u-mon", 0]["retrieved_source_ids"]
    assert json.loads(stored) == ["s1", "s3"]


def test_the_answer_and_scores_come_from_the_outcomes(harness: Harness) -> None:
    harness.run(repeats=2)

    attempts = harness.attempts()
    seen = json.dumps(["c0", "c1", "c2", "c3", "c4", None])
    for repeat in range(2):
        mon, tue, wed = (attempts[unit, repeat] for unit in UNITS)
        assert (mon["status"], mon["answer_text"]) == ("answered", seen)
        assert Answer.model_validate_json(mon["answer_json"]).confidence == 0.5
        assert (tue["status"], tue["answer_text"], tue["answer_json"]) == (None, None, None)
        assert wed["status"] == "abstained"
    stored = sorted(
        (row["probe_id"], row["arm"], row["repeat"], row["tta_offset"], row["name"], row["value"])
        for row in harness.rows("env_native_scores")
    )
    assert stored == [
        ("u-mon", ARM, 0, -1, "precision", 0.5),
        ("u-mon", ARM, 0, -1, "recall", 1.0),
        ("u-mon", ARM, 1, -1, "precision", 0.5),
        ("u-mon", ARM, 1, -1, "recall", 1.0),
        ("u-tue", ARM, 0, -1, "precision", 0.25),
        ("u-tue", ARM, 1, -1, "precision", 0.25),
    ]


def test_model_and_tool_calls_are_stored_with_their_units(harness: Harness) -> None:
    harness.run(repeats=2)

    attempts = harness.attempts()
    model_calls = harness.rows("model_calls")
    tool_calls = harness.rows("tool_calls")
    tools = {
        "u-mon": ["act", "act", "look", "recall", "recall"],
        "u-tue": ["act", "recall"],
        "u-wed": [],
    }
    for unit, repeat in every(2):
        row = attempts[unit, repeat]
        own = [c for c in model_calls if (c["probe_id"], c["repeat"]) == (unit, repeat)]
        assert len(own) == row["turns"]
        assert sum(c["tokens_in"] for c in own) == row["tokens_in"]
        assert sum(c["tokens_out"] for c in own) == row["tokens_out"]
        assert {(c["arm"], c["tta_offset"], c["phase"]) for c in own} == {(ARM, -1, "env")}
        used = [c for c in tool_calls if (c["probe_id"], c["repeat"]) == (unit, repeat)]
        assert sorted(c["tool"] for c in used) == tools[unit]
        assert {c["phase"] for c in used} <= {"env"}


def trace_lines(harness: Harness) -> list[dict[str, Any]]:
    """The lines of the one trace file of the job, in the order they were written."""
    (path,) = (harness.root / "traces").glob("*.jsonl")
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines
    for line in lines:
        assert {"unit", "env_step"} <= set(line), sorted(line)
    return lines


def steps_of_lines(lines: list[dict[str, Any]], script: Script) -> list[int]:
    """The step of each line, told by the observation that was last logged as new."""
    texts = [text for text, _, _ in script]
    found: list[int] = []
    for line in lines:
        if line["kind"] == "model_call":
            seen = [
                texts.index(message["content"])
                for message in line["new_messages"]
                if message["role"] == "user" and message["content"] in texts
            ]
            if seen:
                found.append(max(seen))
                continue
        found.append(found[-1])  # a later turn, or a tool call, of the same step
    return found


@pytest.mark.parametrize("reset", ["none", "day", "n_steps:1"])
def test_every_trace_line_names_the_unit_and_the_step_of_the_episode(
    harness: Harness, reset: str
) -> None:
    harness.run(reset=reset, repeats=2)

    lines = trace_lines(harness)
    for repeat in range(2):
        own = [line for line in lines if line["repeat"] == repeat]
        steps = steps_of_lines(own, SCRIPT)
        assert sorted(set(steps)) == [0, 1, 2, 3, 4, 5]
        assert [(line["env_step"], line["unit"]) for line in own] == [
            (step, SCRIPT[step][1]) for step in steps
        ]
        assert {line["kind"] for line in own} == {"model_call", "tool_call"}
        # `step` still counts the turns within one run of the agent loop.
        first = [line["step"] for line in own if line["env_step"] == 0]
        later = [line["step"] for line in own if line["env_step"] == 3]
        assert min(first) == min(later)


def test_trace_lines_follow_another_script(harness: Harness) -> None:
    # No unit first, then units in an order that is not the order of the instance's units.
    script: Script = [
        ("Fog.", None, 0),
        ("Late Wednesday.", "u-wed", 0),
        ("Early Monday.", "u-mon", 0),
        ("Silence.", None, 0),
        ("Tuesday at last.", "u-tue", 0),
    ]
    replies = [[turn("", act(step))] for step in range(5)]

    harness.run(scripted(script, replies), script=script)

    found = [(line["env_step"], line["unit"]) for line in trace_lines(harness)]
    # A step has a line for its model call and one for its call of `act`.
    assert list(dict.fromkeys(found)) == [
        (0, None),
        (1, "u-wed"),
        (2, "u-mon"),
        (3, None),
        (4, "u-tue"),
    ]
    assert [found.count(pair) for pair in dict.fromkeys(found)] == [2] * 5


def test_the_trace_lines_of_a_failed_repeat_have_unit_and_step_too(harness: Harness) -> None:
    # The fourth action is refused by the environment: steps 0 to 3 were traced.
    harness.run(repeats=2, faults={"env.step": ({4}, RuntimeError("world broke"))})

    lines = trace_lines(harness)
    failed = [line for line in lines if line["repeat"] == 0]
    assert sorted({line["env_step"] for line in failed}) == [0, 1, 2, 3]
    for line in lines:
        assert line["unit"] == SCRIPT[line["env_step"]][1]
    good = [line for line in lines if line["repeat"] == 1]
    assert sorted({line["env_step"] for line in good}) == [0, 1, 2, 3, 4, 5]


def usage_of(harness: Harness, where: str) -> list[tuple[Any, ...]]:
    found = harness.store.query(
        'SELECT probe_id, "repeat", model, sum(tokens_in) AS i, sum(tokens_out) AS o, '
        "sum(calls) AS c, sum(wall_s) AS w, sum(gpu_s) AS g FROM usage_background "
        f'WHERE {where} GROUP BY probe_id, "repeat", model ORDER BY probe_id, "repeat", model'
    )
    return [tuple(row.values()) for row in found]


def test_a_unit_has_the_background_usage_of_its_steps(harness: Harness) -> None:
    harness.run(repeats=2)

    # Each recall adds one call to each model: "extract" gets `spend` tokens in and one out,
    # "embed" 2 * spend in, none out and 0.25 GPU seconds; both take 0.5 s.
    # u-mon spends 3 + 7 in two calls, u-tue 11 in one, u-wed nothing. The 1000 of `open` is
    # no difference around any step.
    expected: list[tuple[Any, ...]] = []
    for unit, spend, calls in (("u-mon", 10, 2), ("u-tue", 11, 1)):
        for repeat in range(2):
            gpu, wall = 0.25 * calls, 0.5 * calls
            expected.append((unit, repeat, "embed", 2 * spend, 0, calls, wall, gpu))
            expected.append((unit, repeat, "extract", spend, calls, calls, wall, None))
    assert usage_of(harness, "probe_id IS NOT NULL") == expected


def test_steps_without_a_unit_are_one_internalization_per_repeat(harness: Harness) -> None:
    client = harness.run(repeats=2)

    stored = sorted(harness.rows("internalizations"), key=lambda row: row["position"])
    assert [row["position"] for row in stored] == [0, 1]
    for row in stored:
        assert (row["benchmark"], row["instance_id"], row["arm"]) == ("pm", INSTANCE, ARM)
        assert row["snapshot_path"] == ""
        # pending() says 4; the one quiesce of this repeat said 21 or 22.
        assert row["pending"] in (4, 21 + row["position"])
        assert row["exhausted_sources"] == 0
        # Steps 1 and 4: 20 + 160.
        assert row["wall_ms"] == 180.0
        # 1 + 0 + 10.
        assert row["tokens_out"] == 11
    # Both repeats have the same conversation, so each has half of the input tokens.
    sent = [one for one in client.calls if step_of(one.messages) in (1, 4)]
    total = sum(tokens(message.content) for one in sent for message in one.messages)
    assert [row["tokens_in"] for row in stored] == [total // 2, total // 2]
    # Steps 1 and 4 spend 5 + 13 in two recalls, and `open` spent 1000 in one call; the
    # position is the repeat.
    spent = harness.store.query(
        "SELECT position, model, sum(tokens_in) AS i, sum(calls) AS c FROM usage_background "
        "WHERE probe_id IS NULL GROUP BY position, model ORDER BY position, model"
    )
    assert [tuple(row.values()) for row in spent] == [
        (0, "embed", 36, 2),
        (0, "extract", 1018, 3),
        (1, "embed", 36, 2),
        (1, "extract", 1018, 3),
    ]


def test_a_step_without_a_unit_that_runs_out_of_steps_is_counted(harness: Harness) -> None:
    replies = [*REPLIES]
    replies[1] = [turn("", ("look", {}))] * 2
    replies[4] = [turn("", ("look", {}))] * 2

    harness.run(scripted(replies=replies), limits=Limits(max_steps_answer=2))

    (row,) = harness.rows("internalizations")
    assert row["exhausted_sources"] == 2


def test_pending_after_a_reset_comes_from_the_memory(harness: Harness) -> None:
    harness.run(reset="day")

    (row,) = harness.rows("internalizations")
    # Two resets and the last wait: the third quiesce reported 23; pending() reports 4.
    assert row["pending"] in (23, 4)


# Every step belongs to a unit.
UNIT_SCRIPT: Script = [one for one in SCRIPT if one[1] is not None]
UNIT_REPLIES: list[list[Message]] = [
    REPLIES[0],
    # The terminal of the fake follows the step number, so the choices are renumbered.
    [turn("", act(1))],
    [turn("", act(2))],
    REPLIES[5],
]


def fake_clock(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, seconds: Sequence[float]
) -> Callable[[str], None]:
    """A clock that moves only while the memory is waited for, and the observer that moves it.

    The wait of the n-th quiesce is ``seconds[n]``, on the clock and in its status.
    """
    now = [1000.0]
    waits = iter(seconds)
    for name in ("perf_counter", "monotonic"):
        monkeypatch.setattr(time, name, lambda: now[0])
        monkeypatch.setattr(f"memh.envrun.{name}", lambda: now[0], raising=False)

    def observe(name: str) -> None:
        if name == "memory.quiesce":
            harness.faults.waited_s = next(waits)
            now[0] += harness.faults.waited_s

    return observe


def test_with_every_step_in_a_unit_there_is_still_an_internalization(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    observe = fake_clock(harness, monkeypatch, [3.0, 4.0])

    harness.run(scripted(UNIT_SCRIPT, UNIT_REPLIES), script=UNIT_SCRIPT, repeats=2, observe=observe)

    assert set(harness.attempts()) == every(2)
    stored = sorted(harness.rows("internalizations"), key=lambda row: row["position"])
    assert [row["position"] for row in stored] == [0, 1]
    # One wait per repeat, the last one: 3 s, then 4 s.
    assert [row["quiesce_ms"] for row in stored] == pytest.approx([3000.0, 4000.0])
    for row in stored:
        assert (row["tokens_in"], row["tokens_out"], row["wall_ms"]) == (0, 0, 0.0)
        assert row["exhausted_sources"] == 0
        assert row["pending"] in (4, 21 + row["position"])
    # What `open` spent is all that lies outside the steps.
    spent = harness.store.query(
        "SELECT position, model, sum(tokens_in) AS i, sum(calls) AS c FROM usage_background "
        "WHERE probe_id IS NULL GROUP BY position, model ORDER BY position, model"
    )
    assert [tuple(row.values()) for row in spent] == [
        (0, "extract", 1000, 1),
        (1, "extract", 1000, 1),
    ]


def test_an_errored_repeat_has_no_internalization_and_no_background_usage(
    harness: Harness,
) -> None:
    harness.run(
        scripted(UNIT_SCRIPT, UNIT_REPLIES),
        script=UNIT_SCRIPT,
        repeats=2,
        faults={"env.step": ({1}, RuntimeError("broke"))},
    )

    assert_errored(harness, 0, "RuntimeError: broke")
    assert_succeeded(harness, 1)
    assert [row["position"] for row in harness.rows("internalizations")] == [1]
    owners = {
        row["repeat"] if row["probe_id"] else row["position"]
        for row in harness.rows("usage_background")
    }
    assert owners == {1}


# Unanswered calls


def assert_every_call_is_answered(messages: Sequence[Message]) -> None:
    waiting: list[str] = []
    for message in messages:
        if message.role == "tool":
            assert waiting and message.tool_call_id == waiting.pop(0)
        else:
            assert waiting == [], "a tool call was left without its answer"
            waiting = [call.id for call in message.tool_calls]
    assert waiting == [], "a tool call was left without its answer"


def test_calls_after_the_terminal_are_answered_but_count_as_no_call(harness: Harness) -> None:
    replies = [[turn("", act(step))] for step in range(6)]
    replies[0] = [turn("", act(0), recall(2.5, 3, ["s2"]), ("look", {}))]
    replies[1] = [turn("", recall(9.0, 5), act(1), recall(1.0, 100), ("look", {}))]
    replies[5] = [turn("", act(5), ("look", {}))]

    client = harness.run(scripted(replies=replies))

    assert len(client.calls) == 6
    for call in client.calls:
        assert_every_call_is_answered(call.messages)
    last = harness.loops[-1].result
    assert last is not None
    assert_every_call_is_answered(last.messages)
    # Not run: the environment got no call, the memory only the recall before the terminal.
    assert harness.faults.counts.get("env.call", 0) == 0
    assert harness.faults.counts["memory.call"] == 1
    # Not stored: each unit step has its terminal call only.
    stored = sorted((row["probe_id"], row["tool"]) for row in harness.rows("tool_calls"))
    assert stored == [("u-mon", "act"), ("u-mon", "act"), ("u-tue", "act"), ("u-wed", "act")]
    mon = harness.attempts()["u-mon", 0]
    # Two model calls, so two injected notes of 3 tokens and no memory result.
    assert (mon["memory_injected_tokens"], mon["memory_tool_ms"]) == (6, 0.0)
    assert mon["retrieved_source_ids"] is None


# The last quiesce and complete usage


@pytest.mark.parametrize(
    ("reset", "waits"), [("none", 1), ("day", 3), ("n_steps:2", 3), ("n_steps:6", 1)]
)
def test_the_last_quiesce_comes_before_the_last_readings(
    harness: Harness, reset: str, waits: int
) -> None:
    harness.run(reset=reset, limits=Limits(quiesce_timeout_s=12.5))

    assert harness.named("quiesce") == [12.5] * waits
    names = [name for name, _ in harness.log]
    last_loop = max(index for index, name in enumerate(names) if name == "loop")
    after = names[last_loop + 1 :]
    assert after.count("quiesce") == 1
    wait = after.index("quiesce")
    assert "usage" in after[wait:]
    assert "pending" not in after[:wait]
    (row,) = harness.rows("internalizations")
    assert row["pending"] in (4, 20 + waits)


@pytest.mark.parametrize(
    ("reset", "expected"),
    [
        # One wait per repeat: 1.5 s, then 2 s.
        ("none", [1500.0, 2000.0]),
        # Three per repeat: 1.5 + 2 + 4.5 = 8 s, then 16 + 32 + 64 = 112 s.
        ("day", [8000.0, 112000.0]),
    ],
)
def test_quiesce_ms_is_all_the_waiting_of_the_repeat(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, reset: str, expected: list[float]
) -> None:
    observe = fake_clock(harness, monkeypatch, [1.5, 2.0, 4.5, 16.0, 32.0, 64.0])

    harness.run(reset=reset, repeats=2, observe=observe)

    stored = sorted(harness.rows("internalizations"), key=lambda row: row["position"])
    assert [row["quiesce_ms"] for row in stored] == pytest.approx(expected)
    # The wait counts in no other time.
    assert [row["wall_ms"] for row in stored] == [180.0, 180.0]


def test_a_failing_last_quiesce_is_an_error_of_the_episode(harness: Harness) -> None:
    harness.run(repeats=2, faults={"memory.quiesce": ({1}, RuntimeError("late"))})

    assert_errored(harness, 0, "RuntimeError: late")
    assert_succeeded(harness, 1)
    assert [row["position"] for row in harness.rows("internalizations")] == [1]
    assert_all_closed(harness)


@pytest.mark.parametrize(("reset", "waits"), [("none", 1), ("day", 3)])
def test_everything_the_memory_spends_is_stored(harness: Harness, reset: str, waits: int) -> None:
    # What the memory spends outside the steps, by the moment at which it does.
    outside = {
        "memory.prompt_section": ("prompt", 11),
        "env.reset": ("world", 5),
        # Also after the last step's env.step, the one that ends the episode.
        "env.step": ("extract", 7),
        # Also in the last wait: work that was still running after the last step.
        "memory.quiesce": ("digest", 100),
    }

    def observe(name: str) -> None:
        if name in outside:
            model, spent = outside[name]
            harness.memories[-1]._spend(model, spent, 1, None)

    harness.run(reset=reset, repeats=2, observe=observe)

    for repeat, memory in enumerate(harness.memories):
        # Unit rows have a repeat, the internalization's rows a position.
        found = harness.store.query(
            "SELECT model, sum(tokens_in) AS i, sum(tokens_out) AS o, sum(calls) AS c, "
            "sum(wall_s) AS w, sum(gpu_s) AS g FROM usage_background "
            f'WHERE coalesce("repeat", position) = {repeat} GROUP BY model ORDER BY model'
        )
        reported = [
            (one.model, one.tokens_in, one.tokens_out, one.calls, one.wall_s, one.gpu_s)
            for one in sorted(memory.totals.values(), key=lambda one: one.model)
        ]
        assert [tuple(row.values()) for row in found] == reported
    units: list[tuple[Any, ...]] = []
    for unit, spend, calls in (("u-mon", 10, 2), ("u-tue", 11, 1)):
        for repeat in range(2):
            gpu, wall = 0.25 * calls, 0.5 * calls
            units.append((unit, repeat, "embed", 2 * spend, 0, calls, wall, gpu))
            units.append((unit, repeat, "extract", spend, calls, calls, wall, None))
    assert usage_of(harness, "probe_id IS NOT NULL") == units
    rest = harness.store.query(
        "SELECT model, sum(tokens_in) AS i FROM usage_background "
        "WHERE probe_id IS NULL AND position = 0 GROUP BY model"
    )
    by_model = {row["model"]: row["i"] for row in rest}
    assert by_model.pop("prompt") >= 11
    # extract: 1000 of `open`, 5 + 13 of the steps without a unit and 6 x 7 of env.step.
    assert by_model == {"digest": 100 * waits, "embed": 36, "extract": 1060, "world": 5}


# Closing


@pytest.mark.parametrize("closing", ["env.close", "memory.close"])
def test_a_failing_close_after_a_good_episode_keeps_the_results_and_ends_the_job(
    harness: Harness, closing: str
) -> None:
    stored_at_close: list[tuple[int, int]] = []

    def observe(name: str) -> None:
        if name in ("env.close", "memory.close"):
            stored_at_close.append((len(harness.rows()), len(harness.rows("internalizations"))))

    with pytest.raises(RuntimeError, match="close broke"):
        harness.run(
            repeats=2, faults={closing: (None, RuntimeError("close broke"))}, observe=observe
        )

    # Stored before either of the two is closed, and both are closed.
    assert stored_at_close == [(3, 1), (3, 1)]
    assert len(harness.envs) == 1
    assert_all_closed(harness)
    assert set(harness.attempts()) == every(1)
    assert_succeeded(harness, 0)
    before = harness.attempts()

    harness.run(repeats=2)

    assert len(harness.envs) == 1
    after = harness.attempts()
    assert set(after) == every(2)
    assert all(after[unit] == before[unit] for unit in before)


def test_both_are_closed_when_both_closes_fail(harness: Harness) -> None:
    with pytest.raises(RuntimeError, match="close broke"):
        harness.run(
            faults={
                "env.close": (None, RuntimeError("env close broke")),
                "memory.close": (None, RuntimeError("memory close broke")),
            }
        )

    assert_all_closed(harness)
    assert_succeeded(harness, 0)


def test_a_repeat_is_stored_at_its_end_before_the_next_one_starts(harness: Harness) -> None:
    seen: list[int] = []

    def noting(actions: list[Any]) -> dict[str, UnitOutcome]:
        # Nothing of the running repeat is in the store while its steps are done.
        seen.append(len(harness.rows()))
        assert len(harness.rows("internalizations")) == len(seen) - 1
        return default_outcomes(actions)

    harness.run(repeats=3, outcomes=noting)

    assert seen == [0, 3, 6]


@pytest.mark.parametrize("broken", ["env_native_scores", "model_calls", "internalizations"])
def test_units_and_internalization_are_stored_in_one_transaction(
    harness: Harness, broken: str
) -> None:
    # Only the columns that find rows are left: deletes work, inserts fail.
    harness.store.query(f"DROP TABLE IF EXISTS {broken}")
    harness.store.query(
        f'CREATE TABLE {broken} (probe_id VARCHAR, arm VARCHAR, "repeat" BIGINT, '
        "tta_offset BIGINT, instance_id VARCHAR, benchmark VARCHAR, position BIGINT)"
    )

    # An error of the store is not one of the episode: it ends the job.
    with pytest.raises(duckdb.Error):
        harness.run()

    for table in ("attempts", "model_calls", "internalizations", "usage_background"):
        if table != broken:
            assert harness.rows(table) == [], table
    assert_all_closed(harness)


# Errors


FAILURES = [
    "make_memory",
    "memory.open",
    "make_env",
    "env.prompt_section",
    "env.reset",
    "env.terminal",
    "memory.usage",
    "memory.call",
    "env.call",
    "env.step",
    "env.outcomes",
    "memory.pending",
    "memory.quiesce",
]


def assert_errored(harness: Harness, repeat: int, ending: str | None = None) -> None:
    attempts = harness.attempts()
    for unit in UNITS:
        row = attempts[unit, repeat]
        assert row["error"]
        assert "Traceback" not in row["error"]
        if ending is not None:
            assert row["error"].endswith(ending)
        assert (row["status"], row["answer_json"]) == (None, None)
        assert row["tta_offset"] == -1
    for table in ("model_calls", "tool_calls", "env_native_scores"):
        assert [r for r in harness.rows(table) if r["repeat"] == repeat] == [], table
    # Its numbers would be incomplete: no internalization and no background usage, neither of
    # a unit (which has a repeat) nor of the internalization (which has a position).
    assert [r for r in harness.rows("internalizations") if r["position"] == repeat] == []
    spent = harness.rows("usage_background")
    assert [r for r in spent if repeat == (r["repeat"] if r["probe_id"] else r["position"])] == []


def assert_succeeded(harness: Harness, repeat: int) -> None:
    attempts = harness.attempts()
    assert [attempts[unit, repeat]["error"] for unit in UNITS] == [None] * 3
    assert len([r for r in harness.rows("env_native_scores") if r["repeat"] == repeat]) == 3


def assert_all_closed(harness: Harness) -> None:
    assert [env.closed for env in harness.envs] == [1] * len(harness.envs)
    opened = len(harness.named("open"))
    assert [memory.closed for memory in harness.memories[:opened]] == [1] * opened


@pytest.mark.parametrize("event", FAILURES)
def test_an_error_fails_every_unit_of_its_repeat_and_the_next_one_runs(
    harness: Harness, event: str
) -> None:
    error = RuntimeError(f"{event} broke")
    # A reset by day, so that quiesce is called; pending() may then not be.
    reset = "day" if event == "memory.quiesce" else "none"

    harness.run(repeats=2, reset=reset, faults={event: ({1}, error)})

    assert set(harness.attempts()) == every(2)
    assert_errored(harness, 0, f"RuntimeError: {event} broke")
    assert_succeeded(harness, 1)
    assert_all_closed(harness)


def test_a_model_error_fails_the_repeat(harness: Harness) -> None:
    normal = scripted()
    calls: list[int] = []

    def reply(messages: list[Message]) -> Message:
        calls.append(1)
        # The fourth call: in the middle of the first episode.
        if len(calls) == 4:
            raise ModelError("the model is down")
        return normal(messages)

    harness.run(reply, repeats=2)

    assert_errored(harness, 0, "ModelError: the model is down")
    assert_succeeded(harness, 1)
    assert_all_closed(harness)


def test_lone_surrogates_in_an_error_are_replaced(harness: Harness) -> None:
    harness.run(faults={"env.step": (None, RuntimeError("bad \ud800 end"))})

    assert_errored(harness, 0, "RuntimeError: bad ? end")


@pytest.mark.parametrize("closing", ["env.close", "memory.close"])
def test_an_error_from_closing_does_not_replace_an_earlier_one(
    harness: Harness, closing: str
) -> None:
    harness.run(
        repeats=2,
        faults={
            "env.step": (None, RuntimeError("first")),
            closing: (None, RuntimeError("second")),
        },
    )

    assert_errored(harness, 0, "RuntimeError: first")
    assert_errored(harness, 1, "RuntimeError: first")
    assert_all_closed(harness)


def test_an_interrupt_is_not_stored_and_everything_is_closed(harness: Harness) -> None:
    with pytest.raises(KeyboardInterrupt):
        harness.run(repeats=2, faults={"env.step": ({3}, KeyboardInterrupt())})

    assert harness.rows() == []
    assert len(harness.envs) == 1
    assert_all_closed(harness)


def extra_unit(actions: list[Any]) -> dict[str, UnitOutcome]:
    return default_outcomes(actions) | {"u-ghost": UnitOutcome()}


def missing_unit(actions: list[Any]) -> dict[str, UnitOutcome]:
    found = default_outcomes(actions)
    del found["u-tue"]
    return found


@pytest.mark.parametrize("outcomes", [extra_unit, missing_unit])
def test_outcomes_that_do_not_match_the_units_fail_the_repeat(
    harness: Harness, outcomes: Callable[[list[Any]], dict[str, UnitOutcome]]
) -> None:
    harness.run(repeats=2, outcomes_per_env=[outcomes])

    assert set(harness.attempts()) == every(2)
    assert_errored(harness, 0)
    assert_succeeded(harness, 1)
    assert_all_closed(harness)


def test_an_observation_of_an_unknown_unit_fails_the_repeat(harness: Harness) -> None:
    ghost = list(SCRIPT)
    ghost[4] = (TEXTS[4], "u-ghost", 1)

    harness.run(repeats=2, script_per_env=[ghost])

    assert set(harness.attempts()) == every(2)
    assert_errored(harness, 0)
    assert_succeeded(harness, 1)
    assert_all_closed(harness)


# Resume


def test_a_finished_episode_is_not_run_again(harness: Harness) -> None:
    harness.run(repeats=2)
    before = (harness.rows(), harness.rows("internalizations"))

    client = harness.run(repeats=2)

    assert client.calls == []
    assert harness.envs == []
    assert harness.named("open") == []
    assert (harness.rows(), harness.rows("internalizations")) == before


def test_only_the_repeats_that_are_not_done_run(harness: Harness) -> None:
    harness.run(repeats=1)

    client = harness.run(repeats=3, seed=11)

    assert len(harness.envs) == 2
    assert {call.seed for call in client.calls} == {
        attempt_seed(11, f"{INSTANCE}/{step}", repeat) for repeat in (1, 2) for step in range(6)
    }
    assert set(harness.attempts()) == every(3)


def test_an_errored_repeat_runs_again(harness: Harness) -> None:
    harness.run(repeats=2, faults={"env.step": ({8}, RuntimeError("once"))})
    assert_errored(harness, 1, "RuntimeError: once")

    harness.run(repeats=2)

    assert len(harness.envs) == 1
    assert set(harness.attempts()) == every(2)
    assert_succeeded(harness, 0)
    assert_succeeded(harness, 1)
    assert sorted(row["position"] for row in harness.rows("internalizations")) == [0, 1]


def test_a_partly_done_repeat_is_dropped_and_run_from_the_start(harness: Harness) -> None:
    harness.run(repeats=2)
    harness.store.drop_units([UnitKey("u-tue", ARM, 1, -1)])
    replies = [*REPLIES]
    replies[0] = [turn("", act(0))]
    replies[1] = [turn("f" * 36, act(1))]

    harness.run(scripted(replies=replies), repeats=2)

    assert len(harness.envs) == 1
    assert harness.envs[0].actions == ["c0", "c1", "c2", "c3", "c4", None]
    attempts = harness.attempts()
    assert set(attempts) == every(2)
    # Repeat 0 is as it was, repeat 1 is new: u-mon now takes 3 turns instead of 4.
    assert [attempts["u-mon", repeat]["turns"] for repeat in (0, 1)] == [4, 3]
    assert_succeeded(harness, 1)
    stored = sorted(harness.rows("internalizations"), key=lambda row: row["position"])
    # 9 + 10 tokens out in the new internalization of repeat 1.
    assert [(row["position"], row["tokens_out"]) for row in stored] == [(0, 11), (1, 19)]
    calls = [r for r in harness.rows("model_calls") if (r["probe_id"], r["repeat"]) == ("u-mon", 1)]
    assert len(calls) == 3
    # u-tue 11 and u-mon 7 (step 0 recalls nothing now), each stored once.
    assert usage_of(harness, "probe_id IS NOT NULL AND \"repeat\" = 1 AND model = 'extract'") == [
        ("u-mon", 1, "extract", 7, 1, 1, 0.5, None),
        ("u-tue", 1, "extract", 11, 1, 1, 0.5, None),
    ]
    # Nothing of the old internalization is left: 1000 of `open` and 13 of step 4 in the new
    # one (step 1 recalls nothing now), beside the 1000 + 5 + 13 of repeat 0.
    spent = harness.store.query(
        "SELECT position, sum(tokens_in) AS i, sum(calls) AS c FROM usage_background "
        "WHERE probe_id IS NULL AND model = 'extract' GROUP BY position ORDER BY position"
    )
    assert [tuple(row.values()) for row in spent] == [(0, 1018, 3), (1, 1013, 2)]


# The memory section of the arm


def sections(harness: Harness) -> list[tuple[str, str]]:
    found = harness.store.query("SELECT arm, text FROM memory_sections ORDER BY rowid")
    return [(row["arm"], row["text"]) for row in found]


def test_repeats_with_one_section_store_it_once(harness: Harness) -> None:
    harness.run(repeats=3)

    assert sections(harness) == [(ARM, harness.memories[0].prompt_section())]


def test_each_repeat_stores_the_section_of_its_own_memory(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def numbered(memory: Notebook) -> str:
        return f"Session {harness.memories.index(memory)}."

    monkeypatch.setattr(Notebook, "prompt_section", numbered)

    harness.run(repeats=2)

    assert sections(harness) == [(ARM, "Session 0."), (ARM, "Session 1.")]


@pytest.mark.parametrize("event", ["make_env", "env.reset"])
def test_the_section_is_stored_as_soon_as_the_memory_is_open(harness: Harness, event: str) -> None:
    harness.run(faults={event: ({1}, RuntimeError("broke"))})

    assert sections(harness) == [(ARM, harness.memories[0].prompt_section())]
