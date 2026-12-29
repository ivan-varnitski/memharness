"""Run the jobs of a plan in a bounded thread pool; a stopped run can be resumed."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from itertools import count
from pathlib import Path
from typing import Any, Self

from memh.benchmarks.base import EnvAdapter, InstanceRef, LoadedEpisode, Noted, get_adapter
from memh.benchmarks.fetch import dataset_hashes
from memh.benchmarks.native import get_native
from memh.config import Arm, ExternalArm, LedgerArm, NoneArm, RunConfig, arm_name
from memh.embedding import DATA_NAME, EmbeddingError, load_embedder
from memh.envrun import EnvJob, run_env_instance
from memh.envs.base import EnvInstance
from memh.envs.todo_ledger import TodoLedger
from memh.events import EventError, EventLog, EventSink, NoEvents
from memh.livefile import LiveFile
from memh.memory.base import MemorySystem
from memh.memory.external import ExternalMemory
from memh.memory.folder import FolderMemory
from memh.memory.none import NoMemory
from memh.memory.semantic import Embedder
from memh.models.base import ModelClient
from memh.models.client import OpenAIClient
from memh.plan import Job, PlanError, build_plan, needs_embedder
from memh.pool import run_pool
from memh.qa import QADeps, QAJob, attempt_seed, delivery_for, run_qa_instance
from memh.runlock import RunLock, RunStopped, stop_point
from memh.schema import Probe, estimate_tokens
from memh.store import Attempt, ResultStore, RunMeta, UnitKey
from memh.trace import TraceWriter
from memh.trim import load_episode
from memh.tta import select

# The error of an attempt that a dry run stored.
_PLANNED = "planned"

_Loaded = LoadedEpisode | EnvInstance


@dataclass(frozen=True)
class RunSummary:
    """What a run did; units are (probe, repeat) pairs on an arm.

    `errors` also counts the failed TTA attempts, which are not units. `source_tokens` is summed
    over all jobs, `curated_sources` and `curated_tokens` over those whose agent curates.
    """

    run_id: str
    run_dir: Path
    jobs: int
    units: int
    done: int
    errors: int
    failed_jobs: dict[str, str]
    source_tokens: int
    curated_sources: int = 0
    curated_tokens: int = 0

    @property
    def ok(self) -> bool:
        """True if there are no errors and no failed jobs."""
        return not self.errors and not self.failed_jobs


@dataclass(frozen=True)
class _Outcome:
    """What one job contributes to the summary; nothing if its episode did not load."""

    units: list[UnitKey]
    sources: int
    source_tokens: int
    error: str | None = None


@dataclass(frozen=True)
class _Shared:
    """What the jobs of a real run share."""

    config: RunConfig
    run_id: str
    work_dir: Path
    memory_factory: Callable[[Arm, Path], MemorySystem]
    deps: partial[QADeps]  # all but `make_memory`, which differs per job
    tta_probes: dict[str, frozenset[str]]  # by benchmark


@dataclass(frozen=True)
class _Described:
    """What is known of the planned instances before the first job; none holds an episode."""

    instances: list[dict[str, Any]]  # as in the event `run_started`
    positions: dict[InstanceRef, int]  # in `instances`; without those that cannot be loaded
    tta_probes: dict[str, frozenset[str]]  # by benchmark


class _Frame:
    """Writes the first event of a run and, however the run ends, the last one.

    A run that ends before its first event, such as a refused resume, has no last one either.
    """

    def __init__(self, events: EventSink) -> None:
        self.errors = 0
        self._events = events
        self._started = False

    def start(self, **fields: Any) -> None:
        """Write that the run starts."""
        self._events.write("run_started", **fields)
        self._started = True

    def __enter__(self) -> Self:
        """Return the frame itself."""
        return self

    def __exit__(self, kind: object, error: BaseException | None, traceback: object) -> None:
        """Write how the run ended, unless its events cannot be written."""
        if not self._started or isinstance(error, EventError):
            return
        outcome, message = "finished", None
        if isinstance(error, RunStopped | KeyboardInterrupt):
            outcome = "stopped"
        elif error is not None:
            outcome = "failed"
            message = " ".join(f"{type(error).__name__}: {error}".split())
        self._events.write("run_finished", outcome=outcome, errors=self.errors, message=message)


def make_memory(arm: Arm, work_dir: Path, *, embedder: Embedder | None = None) -> MemorySystem:
    """Return a new memory system for the arm that keeps its files under `work_dir`.

    Only an arm with semantic search uses the `embedder`.

    Raises:
        PlanError: the arm needs an embedder and there is none.
    """
    if isinstance(arm, LedgerArm):
        return TodoLedger()
    if isinstance(arm, NoneArm):
        return NoMemory()
    if isinstance(arm, ExternalArm):
        return ExternalMemory(arm.name, arm.mcp, arm.control, work_dir=work_dir)
    if not needs_embedder(arm):
        return FolderMemory(arm.variant, work_dir)
    if embedder is None:
        raise PlanError(f"arm {arm_name(arm)!r} needs an embedder")
    return FolderMemory(arm.variant, work_dir, embedder=embedder)


def new_run_id(run_name: str, now: datetime) -> str:
    """Return `<safe run name>-<UTC time of now>`."""
    return f"{safe_name(run_name)}-{now.astimezone(UTC):%Y%m%dT%H%M%S}"


def safe_name(run_name: str) -> str:
    """Return a run name as it stands in the names of files and folders."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", run_name)


def latest_run(runs_root: Path, run_name: str) -> str | None:
    """Return the ID of the newest run directory of this run name, or None."""
    found = _runs_of(runs_root, run_name)
    return found[-1] if found else None


def _runs_of(runs_root: Path, run_name: str) -> list[str]:
    """Return the IDs of the run directories of this run name, the newest last."""
    if not runs_root.is_dir():
        return []
    pattern = re.compile(rf"{re.escape(safe_name(run_name))}-(\d{{8}}T\d{{6}})(?:-(\d+))?")
    found = [
        (match[1], int(match[2] or 1), path.name)
        for path in runs_root.iterdir()
        if (match := pattern.fullmatch(path.name)) and path.is_dir()
    ]
    return [run_id for *_, run_id in sorted(found)]


def _run_to_resume(
    runs_root: Path, run_name: str, *, resume: bool, resume_run: str | None
) -> str | None:
    """Return the ID of the run to go on with, or None for a new one.

    Raises:
        PlanError: there is no such run of this run name.
    """
    if resume_run is not None:
        if resume_run not in _runs_of(runs_root, run_name):
            raise PlanError(f"there is no run {resume_run!r} of {run_name!r} in {runs_root}")
        return resume_run
    if not resume:
        return None
    latest = latest_run(runs_root, run_name)
    if latest is None:
        raise PlanError(f"there is no run of {run_name!r} to resume in {runs_root}")
    return latest


def _utc_now() -> datetime:
    return datetime.now(UTC)


def run(
    config: RunConfig,
    *,
    data_root: Path,
    runs_root: Path,
    only: Sequence[str] = (),
    arms: Sequence[str] = (),
    resume: bool = False,
    resume_run: str | None = None,
    dry_run: bool = False,
    client: ModelClient | Callable[[LiveFile | None], ModelClient] | None = None,
    memory_factory: Callable[[Arm, Path], MemorySystem] = make_memory,
    now: Callable[[], datetime] = _utc_now,
    load_embedder: Callable[[Path], Embedder] = load_embedder,
    judged: bool = True,
    first: Callable[[ResultStore, EventSink], None] | None = None,
    after_job: Callable[[ResultStore, TraceWriter, EventSink, Job], None] | None = None,
    then: Callable[[RunSummary, EventSink], int] | None = None,
    on_stop: Callable[[Path, EventSink], None] | None = None,
    watch: EventSink | None = None,
) -> RunSummary:
    """Run every planned job, or with `dry_run` only record what would be run.

    `resume` goes on with the newest run of this run name, and `resume_run` with the one of this ID.

    `load_embedder` is only called if a planned arm needs it, and not for an own `memory_factory`.
    What happens is written to the events of the run, but not for a dry run.

    `client` may be a function that builds the client from the live file of the run, which is None
    unless the configuration says `stream`. It is not called for a dry run.

    `first` is called once before the first job, and `after_job` after each job that did not raise,
    in the worker of the job. What they raise ends the run. `then` is called after the last job,
    with the store closed and the run still locked. It judges the answers and returns how many
    could not be judged. `on_stop` is called with the folder of a run that was asked to stop or
    interrupted, also during the judging, with the store closed and the run still locked. What it
    raises becomes the cause of `RunStopped` or `KeyboardInterrupt`. None of them is called for a
    dry run. `watch` gets each event after it is written. `judged` only tells the events whether the
    answers are judged.

    Raises:
        PlanError: the run cannot be planned, there is no run to resume, or the embedding model
            cannot be loaded.
        ValueError: the run to resume has another configuration.
        ModelError: no client can be built for the agent endpoint.
        RunBusyError: another process is working on the run.
        RunStopped: the run was asked to stop; the running jobs have finished. Its text is the
            run ID.
        EventError: an event could not be written.
        KeyboardInterrupt: the run was interrupted; the running jobs have finished.
    """
    jobs = build_plan(config, data_root, only=only, arms=arms)
    previous = _run_to_resume(runs_root, config.run_name, resume=resume, resume_run=resume_run)
    if client is None and not dry_run:
        client = _client_builder(config)
    used = {job.ref.benchmark for job in jobs}
    notes = _notes(config, used)
    if any(needs_embedder(job.arm) for job in jobs):
        used.add(DATA_NAME)
        if not dry_run and memory_factory is make_memory:
            memory_factory = _load_memory_factory(load_embedder, data_root)
    hashes = {
        key: digest
        for key, digest in dataset_hashes(data_root).items()
        if key.split("/")[0] in used
    }
    harness_version, commit, started = version("memh"), _git_commit(), now()
    run_id = previous or _create_run_dir(runs_root, new_run_id(config.run_name, started))
    run_dir = runs_root / run_id

    meta = RunMeta(
        run_id=run_id,
        created_at=started,
        harness_version=harness_version,
        git_commit=commit,
        dataset_hashes=hashes,
        notes=notes,
    )

    with (
        RunLock(run_dir),
        _open_events(run_dir, now, dry_run, watch) as events,
        _Frame(events) as frame,
        _when_stopped(None if dry_run else on_stop, run_dir, events),
        LiveFile(run_dir) as live_file,  # always, to remove what a killed run left
    ):
        live = live_file if config.stream else None
        model = None if dry_run else client(live) if callable(client) else client
        with ResultStore(run_dir) as store:
            store.begin_run(config, meta)
            with closing(TraceWriter(run_dir / "traces")) as traces:
                work_dir = run_dir / "work"
                # Absolute, so that a resume from another directory still finds the snapshots.
                snapshots_dir = run_dir.resolve() / "snapshots"
                execute: Callable[[Job, _Loaded], None]
                finish: Callable[[Job], None] | None = None
                if model is None:
                    execute = partial(_record_planned, config, store, _stored_units(store))
                else:
                    store.set_verdicts([])  # a verdict must never be older than the results
                    described = _describe(config, jobs, data_root)
                    frame.start(
                        run_id=run_id,
                        run_name=config.run_name,
                        resumed=previous is not None,
                        **_plan_fields(config, jobs, described, judged=judged),
                    )
                    if first is not None:
                        first(store, events)
                    if after_job is not None:
                        finish = partial(after_job, store, traces, events)
                    events.write("phase", name="answer")
                    shared = _Shared(
                        config=config,
                        run_id=run_id,
                        work_dir=work_dir,
                        memory_factory=memory_factory,
                        deps=partial(
                            QADeps, store, model, traces, snapshots_dir, events=events, live=live
                        ),
                        tta_probes=described.tta_probes,
                    )
                    execute = partial(_execute, shared)
                one_job = partial(
                    _run_job,
                    config=config,
                    data_root=data_root,
                    execute=execute,
                    finish=finish,
                    events=events,
                    check_stop=stop_point(run_dir),
                )
                snapshots_dir.mkdir(exist_ok=True)
                try:
                    outcomes = run_pool(jobs, config.concurrency, one_job)
                finally:
                    _clean_up(work_dir, snapshots_dir)
            summary = _summarise(run_id, run_dir, jobs, outcomes, store, dry_run)
        frame.errors = summary.errors + len(summary.failed_jobs)
        if then is not None and not dry_run:
            frame.errors += then(summary, events)
    return summary


def _client_builder(config: RunConfig) -> Callable[[LiveFile | None], ModelClient]:
    """Return what builds the agent's client, after building one without a live file.

    So a client that cannot be built is found before there is a run folder.
    """
    plain = OpenAIClient(config.models.agent)
    return lambda live: plain if live is None else OpenAIClient(config.models.agent, live=live)


@contextmanager
def _open_events(
    run_dir: Path, now: Callable[[], datetime], dry_run: bool, watch: EventSink | None
) -> Iterator[EventSink]:
    """Open the event log of the run, whose events `watch` gets too; a dry run has none."""
    if dry_run:
        yield NoEvents()
        return
    with EventLog(run_dir, now) as log:
        yield log if watch is None else _Watched(log, watch)


@dataclass(frozen=True)
class _Watched:
    """Hands each event on once it is written."""

    log: EventLog
    watch: EventSink

    def write(self, kind: str, **fields: Any) -> None:
        """Write one event, and then show it."""
        self.log.write(kind, **fields)
        self.watch.write(kind, **fields)


@contextmanager
def _when_stopped(
    on_stop: Callable[[Path, EventSink], None] | None, run_dir: Path, events: EventSink
) -> Iterator[None]:
    """Call `on_stop` if the run is stopped in the block; it stays a stop if that fails."""
    try:
        yield
    except (RunStopped, KeyboardInterrupt) as stopped:
        if on_stop is not None:
            try:
                on_stop(run_dir, events)
            except EventError:
                raise  # which ends the run in any case
            except Exception as error:
                raise stopped from error
        raise


def _load_memory_factory(
    load_embedder: Callable[[Path], Embedder], data_root: Path
) -> Callable[[Arm, Path], MemorySystem]:
    """Return `make_memory` with a loaded embedder."""
    try:
        return partial(make_memory, embedder=load_embedder(data_root))
    except EmbeddingError as error:
        raise PlanError(str(error)) from error


def _clean_up(work_dir: Path, snapshots_dir: Path) -> None:
    """Remove the working folder and the empty snapshot folders."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    # Never deeper: the snapshot of a memory without a single file is an empty folder.
    if snapshots_dir.is_dir():
        for item in [*snapshots_dir.iterdir(), snapshots_dir]:
            if item.is_dir() and not item.is_symlink():
                with suppress(OSError):  # not empty: something is kept there
                    item.rmdir()


def _notes(config: RunConfig, planned: set[str]) -> dict[str, list[str]]:
    """Return what the adapters of the planned benchmarks remark, without those that do not."""
    found: dict[str, list[str]] = {}
    for benchmark in config.benchmarks:
        if benchmark not in planned:
            continue
        adapter = get_adapter(benchmark)
        if isinstance(adapter, Noted) and (notes := adapter.notes(config.options(benchmark))):
            found[benchmark] = notes
    return found


def _create_run_dir(runs_root: Path, base: str) -> str:
    """Create the directory of a new run and return its ID: `base`, `base-2` and so on."""
    runs_root.mkdir(parents=True, exist_ok=True)
    for number in count(1):
        run_id = base if number == 1 else f"{base}-{number}"
        try:
            (runs_root / run_id).mkdir()
        except FileExistsError:
            continue  # taken: try the next number
        return run_id
    raise AssertionError("unreachable")


def _git_commit() -> str | None:
    """The commit of the repository that tracks this package, or None."""
    package = Path(__file__).resolve().parent
    git = ["git", "-C", str(package)]
    try:
        # An installed copy may lie inside an unrelated repository, which does not track it.
        tracked = subprocess.run(
            [*git, "ls-files", "--error-unmatch", "__init__.py"], capture_output=True
        )
        if tracked.returncode != 0:
            return None
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    except OSError:  # git is not installed, so there is no commit to record
        return None
    return head.stdout.strip() if head.returncode == 0 else None


def _load(ref: InstanceRef, config: RunConfig, data_root: Path) -> _Loaded:
    """Load an instance as the run uses it."""
    adapter = get_adapter(ref.benchmark)
    if isinstance(adapter, EnvAdapter):
        return adapter.load_env(data_root / ref.benchmark, ref)
    return load_episode(adapter, data_root, ref, config)


def _describe(config: RunConfig, jobs: Sequence[Job], data_root: Path) -> _Described:
    """Load each planned instance once to describe it, and choose the TTA probes.

    Native instances and environments have no TTA.
    """
    instances: list[dict[str, Any]] = []
    positions: dict[InstanceRef, int] = {}
    # Only of runs with TTA. No sources are kept: those of a whole benchmark can be very large.
    tta_candidates: dict[str, list[Probe]] = {}
    # An instance has a job for each of its arms, but is loaded once.
    for ref in dict.fromkeys(job.ref for job in jobs):
        try:
            loaded = _load(ref, config, data_root)
        except Exception:
            continue  # not hidden: the jobs of this instance load it again and report the error
        if isinstance(loaded, EnvInstance):
            probes, sources = loaded.units, 0
        else:
            probes, sources = loaded.episode.probes, len(loaded.episode.sources)
            if config.tta is not None and ref.protocol != "native":
                tta_candidates.setdefault(ref.benchmark, []).extend(probes)
        positions[ref] = len(instances)
        instances.append(
            {
                "benchmark": ref.benchmark,
                "instance": ref.instance_id,
                "protocol": ref.protocol,
                "sources": sources,
                "probes": [[probe.probe_id, probe.category] for probe in probes],
            }
        )
    chosen: dict[str, frozenset[str]] = {}
    if config.tta is not None:
        chosen = select(tta_candidates, config.tta.n_per_benchmark, config.seed)
    return _Described(instances, positions, chosen)


def _plan_fields(
    config: RunConfig, jobs: Sequence[Job], described: _Described, *, judged: bool
) -> dict[str, Any]:
    """What the event `run_started` says of the settings and the plan of the run."""
    arms = {job.arm_name for job in jobs}
    benchmarks = {job.ref.benchmark for job in jobs}
    return {
        "judging": config.judging if judged else "off",
        "repeats": config.repeats,
        "concurrency": config.concurrency,
        "agent": config.models.agent.model,
        "judge": config.models.judge.model if judged else None,
        "arms": [name for name in map(arm_name, config.arms) if name in arms],
        "sizes": {
            name: options.get("size")
            for name, options in config.benchmarks.items()
            if name in benchmarks
        },
        "instances": described.instances,
        "jobs": [
            [described.positions[job.ref], job.arm_name, _agent_reads(job)]
            for job in jobs
            if job.ref in described.positions
        ],
    }


def _agent_reads(job: Job) -> bool:
    """True if the job gives its agent the sources; an environment has none."""
    if isinstance(get_adapter(job.ref.benchmark), EnvAdapter):
        return False
    return delivery_for(job.arm).agent_curates


def _run_job(
    job: Job,
    *,
    config: RunConfig,
    data_root: Path,
    execute: Callable[[Job, _Loaded], None],
    finish: Callable[[Job], None] | None,
    events: EventSink,
    check_stop: Callable[[], None],
) -> _Outcome:
    """Do a job and report its start and end, unless the run was asked to stop.

    `finish` is called for a job without an error; what it raises is no error of the job.
    """
    check_stop()
    names = {
        "benchmark": job.ref.benchmark,
        "instance": job.ref.instance_id,
        "arm": job.arm_name,
    }
    events.write("job_started", **names)
    outcome = _do_job(job, config, data_root, execute)
    if finish is not None and outcome.error is None:
        finish(job)
    events.write("job_finished", **names, error=outcome.error is not None)
    return outcome


def _do_job(
    job: Job, config: RunConfig, data_root: Path, execute: Callable[[Job, _Loaded], None]
) -> _Outcome:
    """Load the episode of a job and execute it, keeping an error as the job's outcome."""
    units: list[UnitKey] = []
    sources = source_tokens = 0
    try:
        loaded = _load(job.ref, config, data_root)
        if isinstance(loaded, EnvInstance):
            probes = loaded.units
        else:
            probes = loaded.episode.probes
            sources = len(loaded.episode.sources)
            source_tokens = sum(estimate_tokens(one.content) for one in loaded.episode.sources)
        units = [
            UnitKey(probe.probe_id, job.arm_name, repeat, -1)
            for probe in probes
            for repeat in range(config.repeats)
        ]
        execute(job, loaded)
    except EventError:
        raise  # it ends the run
    except Exception as error:
        # Reported in the summary, so that the other jobs still run. No traceback: it may
        # echo an API key.
        return _Outcome(units, sources, source_tokens, f"{type(error).__name__}: {error}")
    return _Outcome(units, sources, source_tokens)


def _execute(shared: _Shared, job: Job, loaded: _Loaded) -> None:
    """Run a job of a real run on a memory of its own."""
    deps = shared.deps(make_memory=partial(shared.memory_factory, job.arm, shared.work_dir))
    if isinstance(loaded, EnvInstance):
        _execute_env(shared, job, loaded, deps)
    else:
        _execute_qa(shared, job, loaded, deps)


def _execute_env(shared: _Shared, job: Job, instance: EnvInstance, deps: QADeps) -> None:
    env_job = EnvJob(
        run_id=shared.run_id,
        benchmark=job.ref.benchmark,
        arm=job.arm_name,
        instance_id=job.ref.instance_id,
        instance=instance,
        repeats=shared.config.repeats,
        seed=shared.config.seed,
        limits=shared.config.limits,
    )
    run_env_instance(env_job, deps)


def _execute_qa(shared: _Shared, job: Job, loaded: LoadedEpisode, deps: QADeps) -> None:
    """Run a QA job; a native instance has its own task section and no TTA."""
    config = shared.config
    task_section = ""
    tta_probes = shared.tta_probes.get(job.ref.benchmark, frozenset())
    tta_offsets = () if config.tta is None else tuple(config.tta.offsets_s)
    if job.ref.protocol == "native":
        task_section = get_native(job.ref.benchmark).task_section
        tta_probes, tta_offsets = frozenset(), ()
    qa_job = QAJob(
        run_id=shared.run_id,
        benchmark=job.ref.benchmark,
        arm=job.arm_name,
        loaded=loaded,
        repeats=config.repeats,
        seed=config.seed,
        limits=config.limits,
        keep_snapshots=config.keep_snapshots,
        delivery=delivery_for(job.arm),
        context_reset=config.context_reset,
        protocol=job.ref.protocol,
        task_section=task_section,
        tta_probes=tta_probes,
        tta_offsets=tta_offsets,
    )
    run_qa_instance(qa_job, deps)


def _stored_units(store: ResultStore) -> set[UnitKey]:
    """Return the key of every stored attempt."""
    rows = store.query('SELECT probe_id, arm, "repeat", tta_offset FROM attempts')
    return {UnitKey(**row) for row in rows}


def _record_planned(
    config: RunConfig,
    store: ResultStore,
    stored: set[UnitKey],
    job: Job,
    loaded: _Loaded,
) -> None:
    """Store the instance and a planned attempt for each of its units that has none."""
    source_map: dict[str, str] = {}
    if isinstance(loaded, EnvInstance):
        instance, probes = job.ref.instance_id, loaded.units
    else:
        instance, probes = loaded.episode.instance, loaded.episode.probes
        source_map = loaded.source_map
    store.add_instance(job.ref.benchmark, instance, probes, source_map, protocol=job.ref.protocol)
    for probe in probes:
        for repeat in range(config.repeats):
            attempt = Attempt(
                probe_id=probe.probe_id,
                instance_id=instance,
                benchmark=job.ref.benchmark,
                arm=job.arm_name,
                repeat=repeat,
                seed=attempt_seed(config.seed, probe.probe_id, repeat),
                error=_PLANNED,
            )
            if attempt.key() not in stored:
                store.add_attempt(attempt)


def _summarise(
    run_id: str,
    run_dir: Path,
    jobs: list[Job],
    outcomes: list[_Outcome],
    store: ResultStore,
    dry_run: bool,
) -> RunSummary:
    """Count the units of this plan as they are stored now."""
    done = store.done_units()
    errored = {
        UnitKey(row["probe_id"], row["arm"], row["repeat"], row["tta_offset"])
        for row in store.query("SELECT * FROM attempts WHERE error IS NOT NULL")
        if not (dry_run and row["error"] == _PLANNED)
    }
    units = [unit for outcome in outcomes for unit in outcome.units]
    # TTA attempts are no units of the summary, but their errors count like those of any attempt.
    planned = {(unit.probe_id, unit.arm) for unit in units}
    tta_errors = sum(
        unit.tta_offset != -1 and (unit.probe_id, unit.arm) in planned for unit in errored
    )
    curated = [
        outcome
        for job, outcome in zip(jobs, outcomes, strict=True)
        if delivery_for(job.arm).agent_curates
    ]
    return RunSummary(
        run_id=run_id,
        run_dir=run_dir,
        jobs=len(jobs),
        units=len(units),
        done=sum(unit in done for unit in units),
        errors=sum(unit in errored for unit in units) + tta_errors,
        failed_jobs={
            f"{job.ref.instance_id}/{job.arm_name}": outcome.error
            for job, outcome in zip(jobs, outcomes, strict=True)
            if outcome.error is not None
        },
        source_tokens=sum(outcome.source_tokens for outcome in outcomes),
        curated_sources=sum(outcome.sources for outcome in curated),
        curated_tokens=sum(outcome.source_tokens for outcome in curated),
    )
