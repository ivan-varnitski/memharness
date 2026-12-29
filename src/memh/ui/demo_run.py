"""Performs an invented run: writes what the runner, the agent and the judge of a real one write.

The agent and the judge follow the script, and all that is said of the run afterwards comes from its
files, by the code for real runs.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from memh.agent.answer import SUBMIT_ANSWER, parse_answer, to_answer
from memh.agent.loop import AgentLoop, LoopResult, Terminal
from memh.agent.prompts import INTERNALIZE_TASK, build_system_prompt, source_message
from memh.config import ExternalArm, RunConfig, arm_name
from memh.events import EventLog
from memh.judge.base import Judge
from memh.judge.grading import StoredAnswer
from memh.qa import attempt_seed, delivery_for, write_answered
from memh.runlock import RunLock, RunStopped, stop_point
from memh.schema import Message, Phase, Validation
from memh.scoring.envs import unit_result
from memh.scoring.trust import live_cells
from memh.scoring.verdict import decide
from memh.store import Attempt, Internalization, ResultStore, RunMeta, UnitKey, UnitRecord
from memh.timing import NEVER_JUDGED, is_environment
from memh.trace import Recorder
from memh.ui.demo_cast import OpenTraces, RunClock, ScriptedMemory, ScriptedModel
from memh.ui.demo_script import Agent, Instance, Question, Take, answering, instances_of, reading

# About the share of the questions that an agent gets right with each memory.
SKILLS = {"folder-raw": 0.56, "folder-curated": 0.52, "my-memory": 0.6}

# The steps of an episode that bring news before the first question.
_NEWS = {"memtrack": 4}
# How many tasks of a day are done rightly, wrongly and not at all, by the label for the day.
_DAY_SCORES = {
    "correct": (2, 0, 0),
    "partial": (1, 0, 1),
    "incorrect": (0, 1, 2),
    "abstained_bad": (0, 0, 2),
}
_CHECKED = 20  # answers of each kind in the check of the judge
_CHECK_S = 2.0

# Every one of the thousands of statements is about a few rows. To plan it well, and for all
# processors, takes longer than to do it, and all runs of the demo are written at the same time.
_FOR_SMALL_STATEMENTS = ("SET threads = 1", "PRAGMA disable_optimizer")


@dataclass(frozen=True)
class _Job:
    """An instance on an arm."""

    instance: Instance
    agent: Agent

    @property
    def names(self) -> dict[str, str]:
        """The fields that name the job in its events."""
        return {
            "benchmark": self.instance.benchmark,
            "instance": self.instance.id,
            "arm": self.agent.arm,
        }

    def key(self, question: Question, repeat: int) -> UnitKey:
        """Return the key of an answer of the job."""
        return UnitKey(question.probe.probe_id, self.agent.arm, repeat, -1)


class Performance:
    """One run, from its start or from where it was stopped."""

    def __init__(
        self,
        config: RunConfig,
        run_dir: Path,
        clock: RunClock,
        *,
        skills: Mapping[str, float] = SKILLS,
        watched: bool = True,
        on_begin: Callable[[], None] = lambda: None,
    ) -> None:
        """`skills` says how good every arm is; `on_begin` is called after the first event.

        A run that is not `watched` is written faster: its traces come later than its events, and
        without those of the reading, which nothing shows of a run that has ended.
        """
        self._config = config
        self._run_dir = run_dir
        self._clock = clock
        self._watched = watched
        self._on_begin = on_begin
        self._check_stop = stop_point(run_dir)
        agents = [
            Agent(
                arm=arm_name(arm),
                skill=skills[arm_name(arm)],
                external=isinstance(arm, ExternalArm),
                curates=delivery_for(arm).agent_curates,
            )
            for arm in config.arms
        ]
        self._instances = [
            instance
            for name, options in config.benchmarks.items()
            for instance in instances_of(name, options["size"], config.seed)
        ]
        self._jobs = [_Job(instance, agent) for instance in self._instances for agent in agents]
        self._takes: dict[UnitKey, Take] = {}
        self._agent = ScriptedModel(config.models.agent.model, clock)
        self._judge = ScriptedModel(config.models.judge.model, clock)
        self._memories = {agent.arm: ScriptedMemory(agent, run_dir.name) for agent in agents}

    def __call__(self) -> None:
        """Perform it; what the clock raises ends it as if its process was killed."""
        with RunLock(self._run_dir):
            # The lock has the time of the computer, and the events that of the demo. A run whose
            # events are all older than its lock counts as not begun.
            earlier = self._clock().timestamp() - 1
            os.utime(self._run_dir / "run.lock", (earlier, earlier))
            with EventLog(self._run_dir, self._clock) as self._events:
                outcome = "finished"
                traces = OpenTraces(self._run_dir / "traces", watched=self._watched)
                with (
                    closing(traces) as self._traces,
                    ResultStore(self._run_dir) as self._store,
                    self._store.together(),
                ):
                    for setting in _FOR_SMALL_STATEMENTS:
                        self._store.query(setting)
                    try:
                        self._work()
                    except RunStopped:  # caught in here, so that what is there is stored
                        outcome = "stopped"
                self._events.write("run_finished", outcome=outcome, errors=0, message=None)

    def _work(self) -> None:
        self._begin()
        during = self._config.judging == "during"
        if during:
            self._validate_judge()
        self._events.write("phase", name="answer")
        for job in self._jobs:
            self._check_stop()
            self._events.write("job_started", **job.names)
            if is_environment(job.instance.benchmark):
                self._live_through(job)
            else:
                self._read_and_answer(job)
            if during:
                self._judge_answers(job)
            self._events.write("job_finished", **job.names, error=False)
        if not during:
            self._validate_judge()
        self._events.write("phase", name="judge")
        for job in self._jobs:
            self._judge_answers(job)
        decide(self._store, self._config)

    # The start

    def _begin(self) -> None:
        """Record the run, and look at what an earlier start of it has done."""
        run_id, store = self._run_dir.name, self._store
        resumed = bool(store.query("SELECT 1 FROM runs"))
        store.begin_run(
            self._config,
            RunMeta(run_id=run_id, created_at=self._clock(), harness_version=version("memh")),
        )
        for arm, memory in self._memories.items():
            store.add_memory_section(arm, memory.prompt_section())
        self._answered = store.done_units()
        judged = store.query('SELECT probe_id, arm, "repeat", tta_offset FROM judgments')
        self._judged = {UnitKey(**row) for row in judged}
        filled = store.query("SELECT instance_id, arm FROM internalizations")
        self._filled = {(row["instance_id"], row["arm"]) for row in filled}
        self._events.write("run_started", run_id=run_id, resumed=resumed, **self._plan())
        self._on_begin()

    def _plan(self) -> dict[str, Any]:
        """Return what the first event says of the settings and the plan."""
        config = self._config
        positions = {instance.id: index for index, instance in enumerate(self._instances)}
        return {
            "run_name": config.run_name,
            "judging": config.judging,
            "repeats": config.repeats,
            "concurrency": config.concurrency,
            "agent": self._agent.model,
            "judge": self._judge.model,
            "arms": list(self._memories),
            "sizes": {name: options["size"] for name, options in config.benchmarks.items()},
            "instances": [_described(instance) for instance in self._instances],
            "jobs": [
                [
                    positions[job.instance.id],
                    job.agent.arm,
                    job.agent.curates and not is_environment(job.instance.benchmark),
                ]
                for job in self._jobs
            ],
        }

    def _validate_judge(self) -> None:
        """Record a check that the judge passes, with a few mistakes."""
        self._events.write("phase", name="check")
        rows = []
        for number, benchmark in enumerate(self._config.benchmarks):
            if benchmark in NEVER_JUDGED:
                continue
            self._check_stop()
            self._clock.wait(_CHECK_S)
            row = Validation(
                benchmark=benchmark,
                judge_model=self._judge.model,
                status="passed",
                n_near_miss=_CHECKED,
                false_accepts=int(number % 3 == 1),
                n_gold=_CHECKED,
                false_rejects=int(number % 4 == 3),
            )
            self._events.write("judge_checked", benchmark=benchmark, status=row.status)
            rows.append(row)
        self._store.set_judge_validations(rows)

    # Benchmarks with sources

    def _read_and_answer(self, job: _Job) -> None:
        """Fill the memory unless that is done, and answer what has no answer yet."""
        missing = [unit for unit in self._units(job) if job.key(*unit) not in self._answered]
        if not missing:
            return
        self._add_instance(job)
        if (job.instance.id, job.agent.arm) not in self._filled:
            self._events.write("dropped", **job.names)
            takes = self._read(job) if job.agent.curates else []
            self._store.add_internalization(_filling(job, job.instance.sources - 1, takes))
        for question, repeat in missing:
            self._check_stop()
            attempt = self._answer(job, question, repeat, "answer")
            self._store.add_attempt(attempt)
            self._answered.add(attempt.key())
            write_answered(self._events, attempt)

    def _units(self, job: _Job) -> list[tuple[Question, int]]:
        repeats = range(self._config.repeats)
        return [(question, repeat) for question in job.instance.questions for repeat in repeats]

    def _add_instance(self, job: _Job) -> None:
        instance = job.instance
        probes = [question.probe for question in instance.questions]
        self._store.add_instance(instance.benchmark, instance.id, probes, {})

    def _read(self, job: _Job) -> list[Take]:
        """Let the agent read all sources, one after the other."""
        instance, takes = job.instance, []
        for number in range(1, instance.sources + 1):
            self._check_stop()
            source = instance.source(number)
            position = {"position": number, "of": instance.sources}
            self._events.write("reading", **job.names, source=source.source_id, **position)
            take = reading(instance, number, job.agent, self._config.seed)
            if self._watched:
                recorder = self._recorder(job, source_id=source.source_id)
                self._act(job, take, recorder, "internalize", source_message(source))
            else:
                self._clock.wait(take.seconds)
            takes.append(take)
        return takes

    # Environments

    def _live_through(self, job: _Job) -> None:
        """Do every episode that is not complete, from its beginning."""
        self._add_instance(job)
        for repeat in range(self._config.repeats):
            keys = [job.key(question, repeat) for question in job.instance.questions]
            if self._answered.issuperset(keys):
                continue
            news = self._hear_news(job, repeat)
            units = [self._live_unit(job, question, repeat) for question in job.instance.questions]
            self._store.add_units(units, _filling(job, repeat, news))
            self._answered.update(keys)
            for unit in units:
                self._report_unit(unit)

    def _hear_news(self, job: _Job, repeat: int) -> list[Take]:
        """Let the agent see what happens before the first question."""
        takes = []
        for number in range(1, _NEWS.get(job.instance.benchmark, 0) + 1):
            self._check_stop()
            self._events.write("reading", **job.names, source=None, position=number, of=0)
            take = reading(job.instance, number, job.agent, self._config.seed)
            recorder = self._recorder(job, repeat=repeat, unit=None, env_step=number)
            self._act(job, take, recorder, "env", job.instance.source(number).content)
            takes.append(take)
        return takes

    def _live_unit(self, job: _Job, question: Question, repeat: int) -> UnitRecord:
        """Let the agent do a unit, and leave it to the judge or give it the scores of its day."""
        self._check_stop()
        attempt = self._answer(job, question, repeat, "env")
        write_answered(self._events, attempt)
        if attempt.benchmark not in NEVER_JUDGED:
            return UnitRecord(attempt, {}, [], [], [])
        counts = _DAY_SCORES[str(self._take(job, question, repeat).label)]
        scores = {
            f"{kind}{name}": float(count)
            for kind in ("", "memory_")  # every task of an invented day needs the memory
            for name, count in zip(("tp", "fp", "fn"), counts, strict=True)
        }
        return UnitRecord(attempt.model_copy(update={"answer": None}), scores, [], [], [])

    def _report_unit(self, unit: UnitRecord) -> None:
        """Report a unit of an episode that is over, with a label if it has scores."""
        attempt, result = unit.attempt, unit_result(unit.scores)
        write_answered(self._events, attempt)
        if result is not None:
            label, cells = result
            self._events.write(
                "judged",
                benchmark=attempt.benchmark,
                instance=attempt.instance_id,
                arm=attempt.arm,
                probe=attempt.probe_id,
                repeat=attempt.repeat,
                label=label,
                cells=cells,
            )

    # The agent

    def _take(self, job: _Job, question: Question, repeat: int) -> Take:
        """Return what happens with a question, which the agent and the judge both ask for."""
        key = job.key(question, repeat)
        if key not in self._takes:
            seed = self._config.seed
            self._takes[key] = answering(job.instance, question, job.agent, repeat, seed)
        return self._takes[key]

    def _answer(self, job: _Job, question: Question, repeat: int, phase: Phase) -> Attempt:
        """Let the agent answer a question, and return what it took."""
        instance, probe = job.instance, question.probe
        self._events.write("answer_started", **job.names, probe=probe.probe_id, repeat=repeat)
        named: dict[str, Any] = {"probe_id": probe.probe_id}
        if phase == "env":
            step = _NEWS.get(instance.benchmark, 0) + instance.questions.index(question) + 1
            named = {"unit": probe.probe_id, "env_step": step}
        result = self._act(
            job,
            self._take(job, question, repeat),
            self._recorder(job, repeat=repeat, **named),
            phase,
            probe.question,
        )
        return Attempt(
            probe_id=probe.probe_id,
            instance_id=instance.id,
            benchmark=instance.benchmark,
            arm=job.agent.arm,
            repeat=repeat,
            seed=attempt_seed(self._config.seed, probe.probe_id, repeat),
            answer=to_answer(result.terminal_args)[0],
            turns=result.turns,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            memory_injected_tokens=result.memory_injected_tokens,
            memory_tool_ms=result.memory_tool_ms,
            wall_ms=result.wall_ms,
        )

    def _act(
        self, job: _Job, take: Take, recorder: Recorder, phase: Phase, text: str
    ) -> LoopResult:
        """Let the agent do in a new conversation what the script says."""
        memory = self._memories[job.agent.arm]
        memory.prepare(take.results)
        self._agent.prepare(take.replies)
        asked = take.label is not None  # else it is only told something new
        system = build_system_prompt(
            memory.prompt_section(),
            task_section="" if asked else INTERNALIZE_TASK,
            answering=asked,
        )
        return AgentLoop(self._agent, recorder, clock=self._clock.seconds).run(
            memory=memory,
            messages=[Message(role="system", content=system), Message(role="user", content=text)],
            phase=phase,
            max_steps=self._config.limits.max_steps_answer,
            seed=self._config.seed,
            terminal=Terminal(SUBMIT_ANSWER, parse_answer) if asked else None,
        )

    def _recorder(self, job: _Job, *, stream: str = "", **named: Any) -> Recorder:
        """Return a recorder for a job; `named` says for what in it."""
        instance, arm = job.instance, job.agent.arm
        context = {"benchmark": instance.benchmark, "instance_id": instance.id, "arm": arm}
        return Recorder(
            self._traces, f"{stream}{instance.id}__{arm}", context | named, now=self._clock
        )

    # The judge

    def _judge_answers(self, job: _Job) -> None:
        """Give a label to the answers of a job that have none."""
        if job.instance.benchmark in NEVER_JUDGED:
            return
        for question, repeat in self._units(job):
            key = job.key(question, repeat)
            if key in self._answered and key not in self._judged:
                self._check_stop()
                self._judge_answer(job, question, key)

    def _judge_answer(self, job: _Job, question: Question, key: UnitKey) -> None:
        take, probe = self._take(job, question, key.repeat), question.probe
        answer, _ = to_answer(take.replies[-1].message.tool_calls[0].args)
        names = StoredAnswer(key, job.instance.benchmark, probe, answer).names()
        self._events.write("judge_started", **names)
        self._judge.prepare([] if take.judgment is None else [take.judgment])
        recorder = self._recorder(job, stream="judge__", **key._asdict())
        judgment = Judge(self._judge).grade(job.instance.benchmark, probe, answer, recorder)
        self._store.add_judgment(key, self._judge.model, judgment)
        self._judged.add(key)
        cells = live_cells(probe, answer, judgment)
        self._events.write("judged", **names, label=judgment.label, cells=cells)


def _described(instance: Instance) -> dict[str, Any]:
    """Return what the plan of a run says of an instance."""
    probes = [question.probe for question in instance.questions]
    return {
        "benchmark": instance.benchmark,
        "instance": instance.id,
        "protocol": "trust",
        "sources": instance.sources,
        "probes": [[probe.probe_id, probe.category] for probe in probes],
    }


def _filling(job: _Job, position: int, takes: Sequence[Take]) -> Internalization:
    """Return what it took to fill the memory of a job."""
    replies = [reply for take in takes for reply in take.replies]
    return Internalization(
        benchmark=job.instance.benchmark,
        instance_id=job.instance.id,
        arm=job.agent.arm,
        position=position,
        tokens_in=sum(reply.tokens_in for reply in replies),
        tokens_out=sum(reply.tokens_out for reply in replies),
        wall_ms=sum(reply.latency_ms for reply in replies),
        quiesce_ms=0,
        pending=0,
        snapshot_path="",
    )
