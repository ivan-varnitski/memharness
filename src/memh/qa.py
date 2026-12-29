"""The QA episode runner: one instance on one arm, every attempt from the same snapshot."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from memh.agent.answer import SUBMIT_ANSWER, parse_answer, to_answer
from memh.agent.loop import AgentLoop, LoopResult, Terminal
from memh.agent.prompts import INTERNALIZE_TASK, build_system_prompt, source_message
from memh.benchmarks.base import LoadedEpisode
from memh.config import Arm, ExternalArm, FolderArm, LedgerArm, Limits, NoneArm
from memh.events import EventError, EventSink, NoEvents
from memh.livefile import LiveFile
from memh.memory.base import HarnessWritten, MemorySystem, RunContext, usage_since
from memh.models.base import ModelClient
from memh.schema import Message, Probe, Source, UsageRecord
from memh.store import Attempt, Internalization, ResultStore, TTASnapshot, UnitKey
from memh.trace import Recorder, TraceWriter

# (position of the last source delivered, the probes asked there), by position.
_Groups = list[tuple[int, list[Probe]]]
# The probes to ask at the TTA offsets, by the position of their evidence, in order.
_Stops = dict[int, list[Probe]]

# The `tta_offset` of an exam attempt.
_EXAM = -1


@dataclass(frozen=True)
class Delivery:
    """Who puts the sources into the memory: the harness, the agent, both or neither."""

    harness_writes: bool
    agent_curates: bool


def delivery_for(arm: Arm) -> Delivery:
    """Return how the sources reach the memory of an arm."""
    match arm:
        case FolderArm():
            return Delivery(
                harness_writes=arm.variant != "curated", agent_curates=arm.variant != "raw"
            )
        case ExternalArm() | LedgerArm():
            return Delivery(harness_writes=False, agent_curates=True)
        case NoneArm():
            return Delivery(harness_writes=False, agent_curates=False)


@dataclass(frozen=True)
class QAJob:
    """One instance to run on one arm."""

    run_id: str
    benchmark: str
    arm: str
    loaded: LoadedEpisode
    repeats: int
    seed: int
    limits: Limits
    keep_snapshots: bool = False
    delivery: Delivery = Delivery(harness_writes=True, agent_curates=False)
    context_reset: str = "session"  # as in RunConfig
    protocol: Literal["trust", "native"] = "trust"
    task_section: str = ""
    tta_probes: frozenset[str] = frozenset()  # may name probes of other instances
    tta_offsets: tuple[int, ...] = ()  # seconds, increasing


@dataclass(frozen=True)
class QADeps:
    """What a job works with."""

    store: ResultStore
    client: ModelClient
    traces: TraceWriter
    snapshots_dir: Path
    make_memory: Callable[[], MemorySystem]
    clock: Callable[[], float] = time.monotonic  # times the TTA offsets, with `sleep`
    sleep: Callable[[float], None] = time.sleep
    events: EventSink = NoEvents()
    live: LiveFile | None = None  # shows the agent's replies while they come


@dataclass(frozen=True)
class _TTAUnit:
    """One TTA attempt; `position` is that of the probe's evidence."""

    position: int
    probe: Probe
    offset: int
    repeat: int


class _SetupFailed(Exception):
    """The memory could not be prepared for the attempts."""


def attempt_seed(seed: int, probe_id: str, repeat: int) -> int:
    """Return the model seed of one attempt, the same on every machine and for every arm."""
    digest = hashlib.sha256(json.dumps([seed, probe_id, repeat]).encode()).digest()
    return int.from_bytes(digest[:4]) & (2**31 - 1)


def write_answered(events: EventSink, attempt: Attempt) -> None:
    """Report what an exam attempt took and whether it failed."""
    events.write(
        "answered",
        benchmark=attempt.benchmark,
        instance=attempt.instance_id,
        arm=attempt.arm,
        probe=attempt.probe_id,
        repeat=attempt.repeat,
        tokens=attempt.tokens_in + attempt.tokens_out,
        turns=attempt.turns,
        seconds=attempt.wall_ms / 1000,
        error=attempt.error is not None,
    )


def shown_in(live: LiveFile | None, **where: str | None) -> AbstractContextManager[None]:
    """Tell the live file, if there is one, what the agent works on in this thread."""
    return nullcontext() if live is None else live.job(**where)


def _names(job: QAJob) -> dict[str, str]:
    """The fields that name the job in its events."""
    return {
        "benchmark": job.benchmark,
        "instance": job.loaded.episode.instance,
        "arm": job.arm,
    }


def run_qa_instance(job: QAJob, deps: QADeps) -> None:
    """Fill the memory once, snapshot it and answer every probe from those snapshots.

    The probes of `job.tta_probes` are asked again from copies made soon after their evidence,
    without events.

    Errors of the memory and the model are stored with the attempts they affect.

    Raises:
        ValueError: a probe is asked after a source that the episode does not have.
        EventError: an event could not be written.
    """
    episode = job.loaded.episode
    groups = _group_probes(job)
    deps.store.add_instance(
        job.benchmark,
        episode.instance,
        episode.probes,
        job.loaded.source_map,
        protocol=job.protocol,
    )
    stops = _tta_stops(job, groups)

    def unfinished() -> bool:
        return bool(_missing_units(job, deps, episode.probes) or _missing_tta(job, deps, stops))

    if unfinished() and _run_missing(job, deps, groups, stops):
        _run_tta(job, deps, stops)
    if not job.keep_snapshots and not unfinished():
        snapshots = _snapshot_root(job, deps)
        if snapshots.exists():
            shutil.rmtree(snapshots)


def _group_probes(job: QAJob) -> _Groups:
    """Group the probes by the position of the source they are asked after."""
    sources = job.loaded.episode.sources
    positions = {source.source_id: position for position, source in enumerate(sources)}
    groups: dict[int, list[Probe]] = {}
    for probe in job.loaded.episode.probes:
        after = probe.asked_after_source
        if after is None:
            position = len(sources) - 1
        elif after in positions:
            position = positions[after]
        else:
            raise ValueError(f"probe {probe.probe_id!r} is asked after unknown source {after!r}")
        groups.setdefault(position, []).append(probe)
    return sorted(groups.items())


def _missing_units(job: QAJob, deps: QADeps, probes: list[Probe]) -> list[tuple[Probe, int]]:
    """The (probe, repeat) pairs that have no successful attempt."""
    done = deps.store.done_units()
    return [
        (probe, repeat)
        for probe in probes
        for repeat in range(job.repeats)
        if UnitKey(probe.probe_id, job.arm, repeat, -1) not in done
    ]


def _tta_stops(job: QAJob, groups: _Groups) -> _Stops:
    """The positions after which delivery pauses, with the selected probes answered there."""
    delivers = job.delivery.harness_writes or job.delivery.agent_curates
    if not (delivers and job.tta_offsets and groups):
        return {}
    last_delivered = groups[-1][0]
    sources = job.loaded.episode.sources
    positions = {source.source_id: position for position, source in enumerate(sources)}
    stops: _Stops = {}
    for probe in job.loaded.episode.probes:
        if probe.probe_id in job.tta_probes:
            # A selected probe has one distinct evidence source.
            position = positions.get(probe.evidence_source_ids[0])
            if position is not None and position <= last_delivered:
                stops.setdefault(position, []).append(probe)
    return dict(sorted(stops.items()))


def _missing_tta(job: QAJob, deps: QADeps, stops: _Stops) -> list[_TTAUnit]:
    """The TTA attempts that are not stored, or only with an error."""
    if not stops:
        return []
    done = deps.store.done_units()
    return [
        _TTAUnit(position, probe, offset, repeat)
        for position, probes in stops.items()
        for offset in job.tta_offsets
        for probe in probes
        for repeat in range(job.repeats)
        if UnitKey(probe.probe_id, job.arm, repeat, offset) not in done
    ]


def _run_missing(job: QAJob, deps: QADeps, groups: _Groups, stops: _Stops) -> bool:
    """Prepare a memory, or reuse the snapshots of an earlier run, and run what is missing.

    Only the exam attempts are run. Returns False if the memory could not be prepared.
    """
    instance = job.loaded.episode.instance
    reused = _reusable_snapshots(job, deps, groups, stops)
    if reused is None:
        # One instance must never mix answers from two memories.
        deps.store.drop_attempts(instance, job.arm)
        deps.events.write("dropped", **_names(job))
    elif not _missing_units(job, deps, job.loaded.episode.probes):
        return True  # only TTA attempts are missing
    try:
        with _setup():
            memory = deps.make_memory()
    except _SetupFailed as failure:
        _store_setup_failure(job, deps, groups, failure)
        return False
    with closed_after(memory):
        try:
            with _setup():
                context = RunContext(run_id=job.run_id, arm=job.arm)
                memory.open(context, memory_instance_id(instance), None)
                deps.store.add_memory_section(job.arm, memory.prompt_section())
            snapshots = _deliver(job, deps, memory, groups, stops) if reused is None else reused
        except _SetupFailed as failure:
            _store_setup_failure(job, deps, groups, failure)
            return False
        for position, probes in groups:
            for probe, repeat in _missing_units(job, deps, probes):
                _answer_attempt(job, deps, memory, snapshots[position], probe, repeat)
    return True


@contextmanager
def _setup() -> Iterator[None]:
    """Turn an error of the memory or model into `_SetupFailed`; storing results stays outside."""
    try:
        yield
    except EventError:
        raise  # it ends the run
    except Exception as error:
        raise _SetupFailed(f"memory setup failed: {describe_error(error)}") from error


class _Closeable(Protocol):
    def close(self) -> None: ...


@contextmanager
def closed_after(resource: _Closeable) -> Iterator[None]:
    """Close a memory or environment; an error from closing never replaces an earlier one."""
    try:
        yield
    except BaseException:
        # The exception already on its way matters more than one from closing.
        with suppress(Exception):
            resource.close()
        raise
    resource.close()


def describe_error(error: Exception) -> str:
    """Return the text under which an error is stored with an attempt."""
    # No traceback and no cause: they may echo an API key.
    text = f"{type(error).__name__}: {error}"
    # The store rejects lone surrogates; they become question marks.
    return text.encode("utf-8", errors="replace").decode("utf-8")


def memory_instance_id(instance: str) -> str:
    """What the memory is told instead of the instance ID, which can give away an answer."""
    return f"inst-{hashlib.sha256(instance.encode()).hexdigest()[:12]}"


def _snapshot_root(job: QAJob, deps: QADeps) -> Path:
    arm = re.sub(r"[^A-Za-z0-9._-]", "_", job.arm)
    return deps.snapshots_dir / memory_instance_id(job.loaded.episode.instance) / arm


def _reusable_snapshots(
    job: QAJob, deps: QADeps, groups: _Groups, stops: _Stops
) -> dict[int, Path] | None:
    """The recorded snapshot of every group, or None if one is gone, also one needed for TTA."""
    rows = deps.store.internalizations(job.loaded.episode.instance, job.arm)
    recorded = {row.position: Path(row.snapshot_path) for row in rows}
    if not all(position in recorded and recorded[position].is_dir() for position, _ in groups):
        return None
    copies = _tta_copies(job, deps)
    for unit in _missing_tta(job, deps, stops):
        of_stop = copies.get(unit.position)
        if of_stop is None:
            return None
        # An offset without a copy repeats the attempt of an earlier one.
        if unit.offset in of_stop and not of_stop[unit.offset].is_dir():
            return None
    return recorded


def _tta_copies(job: QAJob, deps: QADeps) -> dict[int, dict[int, Path]]:
    """The recorded TTA snapshots, by position and offset."""
    copies: dict[int, dict[int, Path]] = {}
    for row in deps.store.tta_snapshots(job.loaded.episode.instance, job.arm):
        copies.setdefault(row.position, {})[row.tta_offset] = Path(row.snapshot_path)
    return copies


def _deliver(
    job: QAJob, deps: QADeps, memory: MemorySystem, groups: _Groups, stops: _Stops
) -> dict[int, Path]:
    """Deliver the sources group by group, then snapshot and record each state."""
    episode = job.loaded.episode
    memory_id = memory_instance_id(episode.instance)
    sources = [source.model_copy(update={"instance_id": memory_id}) for source in episode.sources]
    curator = _Curator(job, deps, memory)
    snapshots: dict[int, Path] = {}
    delivered = 0
    used: list[UsageRecord] = []  # the memory's totals at the end of the group before
    with _setup():
        # Now, because clearing takes time that would make a copy late.
        for stop in stops:
            for offset in job.tta_offsets:
                _clear(_tta_path(job, deps, stop, offset))
    for position, _ in groups:
        path = _snapshot_root(job, deps) / str(position)
        results: list[LoopResult] = []
        delivery_s = 0.0
        # A stop inside the group splits its delivery.
        for end in sorted({position, *(stop for stop in stops if delivered <= stop < position)}):
            with _setup():
                started = time.perf_counter()
                results += _deliver_group(job, memory, curator, sources[delivered : end + 1])
                delivery_s += time.perf_counter() - started
            if end in stops:
                _snapshot_at_offsets(job, deps, memory, end)
            delivered = end + 1
        with _setup():
            finished = time.perf_counter()
            status = memory.quiesce(job.limits.quiesce_timeout_s)
            quiesced = time.perf_counter()
            # A copy: the memory may return the same list each time and change it in place.
            used_before, used = used, list(memory.usage())
            spent = usage_since(used_before, used)
            _clear(path)
            memory.snapshot(path)
        deps.store.add_internalization(
            Internalization(
                benchmark=job.benchmark,
                instance_id=episode.instance,
                arm=job.arm,
                position=position,
                tokens_in=sum(result.tokens_in for result in results),
                tokens_out=sum(result.tokens_out for result in results),
                exhausted_sources=sum(result.stop == "max_steps" for result in results),
                wall_ms=delivery_s * 1000,
                quiesce_ms=(quiesced - finished) * 1000,
                pending=status.pending,
                snapshot_path=str(path),
            ),
            usage=spent,
        )
        snapshots[position] = path
    return snapshots


def _tta_path(job: QAJob, deps: QADeps, position: int, offset: int) -> Path:
    return _snapshot_root(job, deps) / f"tta-{position}-{offset}"


def _snapshot_at_offsets(job: QAJob, deps: QADeps, memory: MemorySystem, position: int) -> None:
    """Copy the live memory at each offset from now, until nothing is pending, and record it."""
    arrived = deps.clock()
    rows: list[TTASnapshot] = []
    for offset in job.tta_offsets:
        path = _tta_path(job, deps, position, offset)
        with _setup():
            due = arrived + offset
            wait = due - deps.clock()
            if wait > 0:
                deps.sleep(wait)
            # Before the copy, so that 0 means that the copy has everything.
            pending = memory.pending()
            late = max(0.0, deps.clock() - due)
            memory.snapshot(path)
        rows.append(
            TTASnapshot(
                benchmark=job.benchmark,
                instance_id=job.loaded.episode.instance,
                arm=job.arm,
                position=position,
                tta_offset=offset,
                pending=pending,
                late_s=late,
                snapshot_path=str(path),
            )
        )
        if pending == 0:
            break
    # Together: a resume takes a missing offset to mean that nothing was pending before it.
    deps.store.add_tta_snapshots(rows)


def _deliver_group(
    job: QAJob, memory: MemorySystem, curator: _Curator, sources: list[Source]
) -> list[LoopResult]:
    """Deliver the sources as the job says and return the agent's run for each, if any."""
    if not job.delivery.agent_curates:
        if job.delivery.harness_writes:
            _write(memory, sources)
        return []
    results: list[LoopResult] = []
    for source in sources:
        # One at a time, so that the agent never finds a source that has not arrived.
        if job.delivery.harness_writes:
            _write(memory, [source])
        results.append(curator.receive(source))
    return results


def _write(memory: MemorySystem, sources: list[Source]) -> None:
    if not isinstance(memory, HarnessWritten):
        raise TypeError(f"memory {memory.name!r} has no write_sources")
    memory.write_sources(sources)


class _Curator:
    """The agent while material arrives: it gets the sources and saves what it wants."""

    def __init__(self, job: QAJob, deps: QADeps, memory: MemorySystem) -> None:
        self._job = job
        self._deps = deps
        self._memory = memory
        self._received = 0
        self._messages: list[Message] = []

    def receive(self, source: Source) -> LoopResult:
        """Give the agent one source, in a new conversation if a reset is due."""
        self._deps.events.write(
            "reading",
            **_names(self._job),
            source=source.source_id,
            position=self._received + 1,
            of=len(self._job.loaded.episode.sources),
        )
        if self._reset_due():
            prompt = build_system_prompt(
                self._memory.prompt_section(), task_section=INTERNALIZE_TASK, answering=False
            )
            self._messages = [Message(role="system", content=prompt)]
        job = self._job
        instance = job.loaded.episode.instance
        context = {
            "benchmark": job.benchmark,
            "instance_id": instance,
            "arm": job.arm,
            "source_id": source.source_id,
        }
        recorder = Recorder(self._deps.traces, f"{instance}__{job.arm}", context)
        with shown_in(self._deps.live, instance=instance, arm=job.arm, source=source.source_id):
            result = AgentLoop(self._deps.client, recorder).run(
                memory=self._memory,
                messages=[*self._messages, Message(role="user", content=source_message(source))],
                phase="internalize",
                max_steps=job.limits.max_steps_internalize,
                max_reply_tokens=job.limits.max_tokens_reply,
                seed=attempt_seed(job.seed, f"{instance}/{source.source_id}", 0),
            )
        self._messages = result.messages
        self._received += 1
        return result

    def _reset_due(self) -> bool:
        match self._job.context_reset:
            case "session":
                return True
            case "none":
                return self._received == 0
            case every:
                return self._received % int(every.removeprefix("n_sources:")) == 0


def _clear(path: Path) -> None:
    """Remove what an interrupted run left at *path* and make sure its parent exists."""
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)


def _store_setup_failure(job: QAJob, deps: QADeps, groups: _Groups, failure: _SetupFailed) -> None:
    for _, probes in groups:
        for probe, repeat in _missing_units(job, deps, probes):
            attempt = _failed_attempt(job, probe, repeat, str(failure))
            deps.store.add_attempt(attempt)
            write_answered(deps.events, attempt)


def _failed_attempt(
    job: QAJob, probe: Probe, repeat: int, error: str, offset: int = _EXAM
) -> Attempt:
    return Attempt(
        probe_id=probe.probe_id,
        instance_id=job.loaded.episode.instance,
        benchmark=job.benchmark,
        arm=job.arm,
        repeat=repeat,
        tta_offset=offset,
        seed=_seed(job, probe, repeat, offset),
        error=error,
    )


def _seed(job: QAJob, probe: Probe, repeat: int, offset: int) -> int:
    name = probe.probe_id if offset == _EXAM else f"{probe.probe_id}@{offset}"
    return attempt_seed(job.seed, name, repeat)


def _run_tta(job: QAJob, deps: QADeps, stops: _Stops) -> None:
    """Run the missing TTA attempts, each from its copy, in a memory that is thrown away."""
    missing = _missing_tta(job, deps, stops)
    copies = _tta_copies(job, deps)
    to_ask = [unit for unit in missing if unit.offset in copies[unit.position]]
    if to_ask:
        try:
            with _setup():
                memory = deps.make_memory()
            with closed_after(memory):
                with _setup():
                    context = RunContext(run_id=job.run_id, arm=job.arm)
                    memory.open(context, memory_instance_id(job.loaded.episode.instance), None)
                    deps.store.add_memory_section(job.arm, memory.prompt_section())
                for unit in to_ask:
                    copy = copies[unit.position][unit.offset]
                    _answer_attempt(job, deps, memory, copy, unit.probe, unit.repeat, unit.offset)
        except _SetupFailed as failure:
            for unit in missing:
                deps.store.add_attempt(
                    _failed_attempt(job, unit.probe, unit.repeat, str(failure), unit.offset)
                )
            return
    for unit in missing:
        if unit.offset not in copies[unit.position]:
            _carry(job, deps, unit, max(copies[unit.position]))


def _carry(job: QAJob, deps: QADeps, unit: _TTAUnit, last: int) -> None:
    """Store the attempt of the last offset with a copy again, unless it failed.

    Nothing was pending in that copy, so a later one would have been the same.
    """
    made = deps.store.attempt(UnitKey(unit.probe.probe_id, job.arm, unit.repeat, last))
    if made is not None and made.error is None:
        update = {"tta_offset": unit.offset, "carried": True}
        deps.store.add_attempt(made.model_copy(update=update))


def _answer_attempt(
    job: QAJob,
    deps: QADeps,
    memory: MemorySystem,
    snapshot: Path,
    probe: Probe,
    repeat: int,
    offset: int = _EXAM,
) -> None:
    """Restore the snapshot, ask the probe in a fresh conversation and store the outcome."""
    instance = job.loaded.episode.instance
    context = {
        "benchmark": job.benchmark,
        "instance_id": instance,
        "arm": job.arm,
        "probe_id": probe.probe_id,
        "repeat": repeat,
    }
    if offset != _EXAM:
        context["tta_offset"] = offset
    recorder = Recorder(deps.traces, f"{instance}__{job.arm}", context)
    spent: list[UsageRecord] = []
    if offset == _EXAM:
        deps.events.write("answer_started", **_names(job), probe=probe.probe_id, repeat=repeat)
    live = deps.live if offset == _EXAM else None
    try:
        with shown_in(live, instance=instance, arm=job.arm, probe=probe.probe_id):
            attempt, spent = _ask(job, deps, memory, recorder, snapshot, probe, repeat, offset)
    except Exception as error:
        # Kept as the result of this attempt, so that the others still run.
        attempt = _failed_attempt(job, probe, repeat, describe_error(error), offset)
    deps.store.add_attempt(attempt, *recorder.drain(), usage=spent)
    if offset == _EXAM:
        write_answered(deps.events, attempt)


def _ask(
    job: QAJob,
    deps: QADeps,
    memory: MemorySystem,
    recorder: Recorder,
    snapshot: Path,
    probe: Probe,
    repeat: int,
    offset: int,
) -> tuple[Attempt, list[UsageRecord]]:
    """Return the attempt and what the memory itself spent while the agent worked."""
    # Processing what was pending in a TTA copy would change what the offset measures.
    memory.restore(snapshot, pause_background=offset != _EXAM)
    used_before = list(memory.usage())  # a copy, as in _deliver
    seed = _seed(job, probe, repeat, offset)
    system_prompt = build_system_prompt(memory.prompt_section(), task_section=job.task_section)
    result = AgentLoop(deps.client, recorder).run(
        memory=memory,
        messages=[
            Message(role="system", content=system_prompt),
            Message(role="user", content=probe.question),
        ],
        phase="answer" if offset == _EXAM else "tta",
        max_steps=job.limits.max_steps_answer,
        max_tokens=job.limits.max_tokens_answer,
        max_reply_tokens=job.limits.max_tokens_reply,
        seed=seed,
        terminal=Terminal(spec=SUBMIT_ANSWER, validate=parse_answer),
    )
    spent = usage_since(used_before, list(memory.usage()))
    answer, budget_exhausted = to_answer(result.terminal_args)
    attempt = Attempt(
        probe_id=probe.probe_id,
        instance_id=job.loaded.episode.instance,
        benchmark=job.benchmark,
        arm=job.arm,
        repeat=repeat,
        tta_offset=offset,
        seed=seed,
        answer=answer,
        budget_exhausted=budget_exhausted,
        turns=result.turns,
        tokens_in=result.tokens_in,
        tokens_out=result.tokens_out,
        memory_injected_tokens=result.memory_injected_tokens,
        memory_tool_ms=result.memory_tool_ms,
        wall_ms=result.wall_ms,
        retrieved_source_ids=result.retrieved_source_ids,
    )
    return attempt, spent
