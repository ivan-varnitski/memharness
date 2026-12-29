"""The environment episode runner: the environment shows, the agent acts, step by step."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from memh.agent.loop import AgentLoop, LoopResult
from memh.agent.prompts import build_system_prompt
from memh.config import Limits
from memh.envs.base import EnvInstance, Environment, Observation, UnitOutcome
from memh.events import EventError, EventSink
from memh.memory.base import MemorySystem, RunContext, usage_since
from memh.qa import (
    QADeps,
    attempt_seed,
    closed_after,
    describe_error,
    memory_instance_id,
    shown_in,
    write_answered,
)
from memh.schema import Answer, Message, UsageRecord
from memh.scoring.envs import unit_result
from memh.store import (
    Attempt,
    Internalization,
    ModelCallRow,
    ToolCallRow,
    UnitKey,
    UnitRecord,
)
from memh.trace import Recorder


@dataclass(frozen=True)
class EnvJob:
    """One environment instance to run on one arm."""

    run_id: str
    benchmark: str
    arm: str
    instance_id: str
    instance: EnvInstance
    repeats: int
    seed: int
    limits: Limits


@dataclass(frozen=True)
class _ResetPolicy:
    """When a new conversation starts, besides at the first step."""

    by_segment: bool = False
    every: int | None = None

    def due(self, step: int, segment: int, segment_before: int) -> bool:
        """True if the conversation is cleared before this step, which is not the first."""
        if self.by_segment:
            return segment != segment_before
        return self.every is not None and step % self.every == 0


@dataclass
class _Steps:
    """What the steps of one unit, or those of no unit, took together."""

    results: list[LoopResult] = field(default_factory=list)
    model_calls: list[ModelCallRow] = field(default_factory=list)
    tool_calls: list[ToolCallRow] = field(default_factory=list)
    usage: list[UsageRecord] = field(default_factory=list)


@dataclass(frozen=True)
class _EpisodeRecord:
    """What one successful repeat leaves for the store."""

    units: list[UnitRecord]
    internalization: Internalization
    internalization_usage: list[UsageRecord]


class _EpisodeFailed(Exception):
    """The memory, the model or the environment failed; the text is stored with the units."""


def run_env_instance(job: EnvJob, deps: QADeps) -> None:
    """Run every repeat that is not done, each from an empty memory, and store it at its end.

    Errors of the memory, the model and the environment are stored with all units of their repeat.
    An error of the store, or from closing after a good episode, ends the job.

    Raises:
        ValueError: the instance has an unknown reset policy.
        EventError: an event could not be written.
    """
    policy = _parse_reset(job.instance.context_reset)
    deps.store.add_instance(job.benchmark, job.instance_id, job.instance.units, {})
    done = deps.store.done_units()
    for repeat in range(job.repeats):
        keys = [UnitKey(unit.probe_id, job.arm, repeat, -1) for unit in job.instance.units]
        if all(key in done for key in keys):
            continue
        # The steps build on each other, so what is left of an earlier try is of no use.
        deps.store.drop_units(keys, internalization=(job.instance_id, job.arm, repeat))
        try:
            _run_repeat(job, deps, policy, repeat)
        except _EpisodeFailed as failure:
            # Kept as the result of this repeat, so that the others still run.
            failed = _failed_units(job, repeat, str(failure))
            deps.store.add_units(failed)
            _write_units(deps.events, failed)


def _write_units(events: EventSink, units: list[UnitRecord]) -> None:
    """Report the stored units of a repeat, with a label if the environment itself scored them."""
    for unit in units:
        attempt = unit.attempt
        write_answered(events, attempt)
        result = unit_result(unit.scores)
        if attempt.answer is None and result is not None:
            label, cells = result
            events.write(
                "judged",
                benchmark=attempt.benchmark,
                instance=attempt.instance_id,
                arm=attempt.arm,
                probe=attempt.probe_id,
                repeat=attempt.repeat,
                label=label,
                cells=cells,
            )


def _parse_reset(policy: str) -> _ResetPolicy:
    if policy == "none":
        return _ResetPolicy()
    if policy == "day":
        return _ResetPolicy(by_segment=True)
    if match := re.fullmatch(r"n_steps:([1-9][0-9]*)", policy):
        return _ResetPolicy(every=int(match[1]))
    raise ValueError(f"unknown context reset {policy!r}; use day, n_steps:<k> or none")


@contextmanager
def _episode() -> Iterator[None]:
    """Turn an error of the episode into `_EpisodeFailed`; storing units, closing stay outside."""
    try:
        yield
    except EventError:
        raise  # it ends the run
    except Exception as error:
        raise _EpisodeFailed(describe_error(error)) from error


def _run_repeat(job: EnvJob, deps: QADeps, policy: _ResetPolicy, repeat: int) -> None:
    """Run one episode with a new memory and environment, store it, then close both."""
    with _episode():
        memory = deps.make_memory()
    with closed_after(memory):
        with _episode():
            memory_id = memory_instance_id(json.dumps([job.instance_id, repeat]))
            memory.open(RunContext(run_id=job.run_id, arm=job.arm), memory_id, None)
            deps.store.add_memory_section(job.arm, memory.prompt_section())
            env = job.instance.make_env()
        with closed_after(env):
            with _episode():
                record = _Episode(job, deps, policy, repeat, memory, env).run()
            deps.store.add_units(record.units, record.internalization, record.internalization_usage)
            _write_units(deps.events, record.units)


class _Episode:
    """One repeat: the conversation and what its steps took, by unit."""

    def __init__(
        self,
        job: EnvJob,
        deps: QADeps,
        policy: _ResetPolicy,
        repeat: int,
        memory: MemorySystem,
        env: Environment,
    ) -> None:
        self._job = job
        self._policy = policy
        self._repeat = repeat
        self._memory = memory
        self._env = env
        context = {
            "benchmark": job.benchmark,
            "instance_id": job.instance_id,
            "arm": job.arm,
            "repeat": repeat,
        }
        self._recorder = Recorder(deps.traces, f"{job.instance_id}__{job.arm}", context)
        self._loop = AgentLoop(deps.client, self._recorder)
        self._messages: list[Message] = []
        self._steps: defaultdict[str | None, _Steps] = defaultdict(_Steps)
        self._quiesce_ms = 0.0
        self._used: list[UsageRecord] = []  # the memory's totals at the last reading
        self._events = deps.events
        self._live = deps.live
        self._names = {"benchmark": job.benchmark, "instance": job.instance_id, "arm": job.arm}
        self._read = 0  # how many steps belonged to no unit
        self._unit: str | None = None  # the unit that goes on until another one begins

    def run(self) -> _EpisodeRecord:
        """Alternate between the environment and the agent until the episode is over."""
        observation: Observation | None = self._env.reset()
        step, segment = 0, 0
        while observation is not None:
            if step == 0:
                self._new_conversation()
            elif self._policy.due(step, observation.segment, segment):
                self._quiesce()
                self._new_conversation()
            segment = observation.segment
            observation = self._env.step(self._act(step, observation))
            step += 1
        self._end_unit()
        return self._record()

    def _announce(self, unit: str | None) -> None:
        """Report what the next step is for: a new unit, the present one or none."""
        if unit is None:
            self._read += 1
            self._events.write("reading", **self._names, source=None, position=self._read, of=0)
        elif unit != self._unit:
            self._end_unit()
            self._unit = unit
            if unit not in self._steps:  # it may come back after another one
                self._events.write("answer_started", **self._names, probe=unit, repeat=self._repeat)

    def _end_unit(self) -> None:
        """Report what the present unit, if any, has taken so far."""
        if self._unit is not None:
            write_answered(self._events, self._attempt(self._unit, None))

    def _new_conversation(self) -> None:
        prompt = build_system_prompt(
            self._memory.prompt_section(), env_section=self._env.prompt_section()
        )
        self._messages = [Message(role="system", content=prompt)]

    def _quiesce(self) -> None:
        """Let the memory finish its work: at a reset, as time has passed there, and at the end."""
        started = time.perf_counter()
        self._memory.quiesce(self._job.limits.quiesce_timeout_s)
        self._quiesce_ms += (time.perf_counter() - started) * 1000

    def _read_usage(self, unit: str | None) -> None:
        """Count what the memory spent since the last reading for *unit*, None if for no unit."""
        # A copy: the memory may return the same list each time and change it in place.
        used_before, self._used = self._used, list(self._memory.usage())
        self._steps[unit].usage += usage_since(used_before, self._used)

    def _act(self, step: int, observation: Observation) -> dict[str, object] | None:
        """Let the agent work on one observation and return its action, if it is valid."""
        job, unit = self._job, observation.unit
        if unit is not None and unit not in {probe.probe_id for probe in job.instance.units}:
            raise ValueError(f"observation of unknown unit {unit!r}")
        self._announce(unit)
        terminal = self._env.terminal()
        self._read_usage(None)
        self._recorder.set_context(unit=unit, env_step=step)
        with shown_in(self._live, instance=job.instance_id, arm=job.arm, probe=unit):
            result = self._loop.run(
                memory=self._memory,
                messages=[*self._messages, Message(role="user", content=observation.text)],
                phase="env",
                max_steps=job.limits.max_steps_answer,
                max_tokens=job.limits.max_tokens_answer,
                max_reply_tokens=job.limits.max_tokens_reply,
                seed=attempt_seed(job.seed, f"{job.instance_id}/{step}", self._repeat),
                extra_tools=self._env,
                terminal=terminal,
            )
        self._read_usage(unit)
        self._messages = result.messages
        model_calls, tool_calls = self._recorder.drain()
        steps = self._steps[unit]
        steps.results.append(result)
        steps.model_calls += model_calls
        steps.tool_calls += tool_calls
        return result.terminal_args

    def _record(self) -> _EpisodeRecord:
        """Wait for the memory a last time, then put the outcomes and the steps together."""
        outcomes = self._env.outcomes()
        units = [probe.probe_id for probe in self._job.instance.units]
        if set(outcomes) != set(units):
            wrong = ", ".join(sorted(map(repr, set(outcomes) ^ set(units))))
            raise ValueError(f"outcomes and units differ in {wrong}")
        self._quiesce()
        pending = self._memory.pending()
        self._read_usage(None)  # the last use of the memory, so nothing it spent is missed
        return _EpisodeRecord(
            units=[self._unit_record(unit, outcomes[unit]) for unit in units],
            internalization=self._internalization(pending),
            internalization_usage=_total(self._steps[None].usage),
        )

    def _unit_record(self, unit: str, outcome: UnitOutcome) -> UnitRecord:
        steps = self._steps[unit]
        return UnitRecord(
            attempt=self._attempt(unit, outcome.answer),
            scores=outcome.scores,
            model_calls=steps.model_calls,
            tool_calls=steps.tool_calls,
            usage=_total(steps.usage),
        )

    def _attempt(self, unit: str, answer: Answer | None) -> Attempt:
        """The attempt of a unit with the sums of its steps so far."""
        job, results = self._job, self._steps[unit].results
        reported = [
            result.retrieved_source_ids
            for result in results
            if result.retrieved_source_ids is not None
        ]
        # A dict serves as an ordered set.
        source_ids = dict.fromkeys(source_id for ids in reported for source_id in ids)
        return Attempt(
            probe_id=unit,
            instance_id=job.instance_id,
            benchmark=job.benchmark,
            arm=job.arm,
            repeat=self._repeat,
            seed=attempt_seed(job.seed, unit, self._repeat),
            answer=answer,
            budget_exhausted=any(result.terminal_args is None for result in results),
            turns=sum(result.turns for result in results),
            tokens_in=sum(result.tokens_in for result in results),
            tokens_out=sum(result.tokens_out for result in results),
            memory_injected_tokens=sum(result.memory_injected_tokens for result in results),
            memory_tool_ms=sum(result.memory_tool_ms for result in results),
            wall_ms=sum(result.wall_ms for result in results),
            retrieved_source_ids=list(source_ids) if reported else None,
        )

    def _internalization(self, pending: int) -> Internalization:
        """Sum what belongs to no unit: the other steps, if any, and all the waiting."""
        results = self._steps[None].results
        return Internalization(
            benchmark=self._job.benchmark,
            instance_id=self._job.instance_id,
            arm=self._job.arm,
            position=self._repeat,
            tokens_in=sum(result.tokens_in for result in results),
            tokens_out=sum(result.tokens_out for result in results),
            exhausted_sources=sum(result.stop == "max_steps" for result in results),
            wall_ms=sum(result.wall_ms for result in results),
            quiesce_ms=self._quiesce_ms,
            pending=pending,
            snapshot_path="",
        )


def _total(records: list[UsageRecord]) -> list[UsageRecord]:
    """Add up the records of each model."""
    by_model: defaultdict[str, list[UsageRecord]] = defaultdict(list)
    for record in records:
        by_model[record.model].append(record)
    totals: list[UsageRecord] = []
    for model, own in by_model.items():
        gpu = [record.gpu_s for record in own if record.gpu_s is not None]
        totals.append(
            UsageRecord(
                model=model,
                tokens_in=sum(record.tokens_in for record in own),
                tokens_out=sum(record.tokens_out for record in own),
                calls=sum(record.calls for record in own),
                wall_s=sum(record.wall_s for record in own),
                gpu_s=sum(gpu) if gpu else None,
            )
        )
    return totals


def _failed_units(job: EnvJob, repeat: int, error: str) -> list[UnitRecord]:
    """Every unit of the repeat with the error, without calls, scores and usage."""
    attempts = [
        Attempt(
            probe_id=unit.probe_id,
            instance_id=job.instance_id,
            benchmark=job.benchmark,
            arm=job.arm,
            repeat=repeat,
            seed=attempt_seed(job.seed, unit.probe_id, repeat),
            error=error,
        )
        for unit in job.instance.units
    ]
    return [UnitRecord(attempt, {}, [], [], []) for attempt in attempts]
