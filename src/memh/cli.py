"""The `memh` command: fetch the data, run and judge, build the report."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Annotated, Any

import typer

# The runner imports memh.plan, which registers the benchmarks; `custom` registers the suites.
from memh import runner
from memh.benchmarks.base import (
    EnvAdapter,
    InstanceRef,
    UnknownBenchmarkError,
    adapter_names,
    get_adapter,
)
from memh.benchmarks.fetch import FetchError, fetch, licences, record_file
from memh.benchmarks.native import trust_scorers
from memh.config import ModelEndpoint, RunConfig, arm_name, load_config, native_only
from memh.embedding import DATA_NAME, fetch_model
from memh.estimate import estimate, estimate_lines
from memh.events import EventError, EventSink, NoEvents
from memh.gen.audit import export_suite_sample
from memh.gen.base import Asker, GenContext, GenError, Paraphraser, Suite, get_suite
from memh.gen.freeze import FrozenInfo, freeze, frozen_path, load_suite
from memh.judge.audit import export_sample, import_labels
from memh.judge.base import Judge
from memh.judge.grading import count_graded, grade_run, load_probes
from memh.judge.native import grade_native
from memh.judge.validate import validate_judge
from memh.livefile import LiveFile
from memh.models.base import ModelClient, ModelError
from memh.models.client import OpenAIClient
from memh.models.prices import PriceTable
from memh.plan import Job, build_plan, needs_embedder
from memh.qa import delivery_for
from memh.report.build import Outcome, build_report
from memh.runlock import RunBusyError, RunStopped, stop_point
from memh.schema import Message, Probe, Validation
from memh.scoring.verdict import decide
from memh.smoke import smoke_config
from memh.store import DB_NAME, ResultStore, StoreError
from memh.timing import Setup, Timings, size_lines
from memh.trace import Recorder, TraceWriter
from memh.trim import load_episode
from memh.ui.demo import DemoBackend
from memh.ui.local import LocalBackend
from memh.ui.server import serve

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)

_DataDir = Annotated[Path, typer.Option("--data-dir", help="Where the benchmark data is.")]
_RunsDir = Annotated[Path, typer.Option("--runs-dir", help="Where the runs are.")]


@app.command("fetch-data")
def fetch_data(
    benchmark: Annotated[list[str] | None, typer.Option(help="Fetch only these.")] = None,
    config: Annotated[
        Path | None, typer.Option(help="Take benchmarks and options from it.")
    ] = None,
    data_dir: _DataDir = Path("data"),
) -> None:
    """Download and verify the data of benchmarks, and the embedding model if an arm needs it."""
    with _expected_problems():
        settings = None if config is None else load_config(config)
        fetchers: dict[str, Callable[[], list[Path]]] = {
            name: partial(fetch, get_adapter(name), data_dir, options)
            for name, options in _benchmarks_to_fetch(benchmark or [], settings).items()
        }
        if settings is not None and not benchmark and any(map(needs_embedder, settings.arms)):
            fetchers[DATA_NAME] = partial(fetch_model, data_dir)
        failed = False
        for name, fetch_one in fetchers.items():
            try:
                paths = fetch_one()
                licence = ", ".join(licences(data_dir, paths)) or "none"
            except (FetchError, ValueError, OSError) as error:
                typer.echo(f"error: {name}: {_one_line(error)}", err=True)
                failed = True
            else:
                typer.echo(f"{name}: files {len(paths)}, licence {licence}")
    if failed:
        raise typer.Exit(1)


@app.command("gen")
def gen_command(
    suite: Annotated[str, typer.Argument(help="The suite to generate.")],
    config: Annotated[Path, typer.Option(help="Take the generator, `models.gen`, from it.")],
    seed: Annotated[int, typer.Option(help="Another seed gives other episodes.")] = 0,
    data_dir: _DataDir = Path("data"),
) -> None:
    """Generate a suite and freeze it; a frozen suite is only printed."""
    with _expected_problems():
        chosen = get_suite(suite)
        settings = load_config(config)
        generator = _generator(settings)
        path = frozen_path(data_dir, suite, seed)
        if path.exists():  # never generated again, even if it cannot be used
            info, _ = load_suite(data_dir, chosen, seed)
        else:
            uses_checker = getattr(chosen, "uses_checker", False)
            checker = OpenAIClient(_checker(settings)) if uses_checker else None
            info = _generate(chosen, seed, data_dir, OpenAIClient(generator), checker)
        url = f"generated:{suite}:{info.version}:{seed}"
        licence = getattr(chosen, "licence", "generated")
        record_file(data_dir, "custom", path.name, url=url, licence=licence)
        typer.echo(f"{path}\nepisodes: {info.episodes}\nprobes: {info.probes}")
        if info.checker is not None:
            typer.echo(f"checked by: {info.checker}")
        typer.echo(f"kept as written: {info.fallbacks}\nsha256: {info.sha256}")


@app.command("run")
def run_command(
    config: Annotated[Path, typer.Argument(help="The run configuration.")],
    only: Annotated[list[str] | None, typer.Option(help="Run only these benchmarks.")] = None,
    arm: Annotated[list[str] | None, typer.Option(help="Run only these arms.")] = None,
    resume: Annotated[bool, typer.Option("--resume", help="Continue the newest run.")] = False,
    resume_run: Annotated[
        str | None, typer.Option(metavar="RUN_ID", help="Continue this run.")
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Only print the plan.")] = False,
    no_judge: Annotated[bool, typer.Option("--no-judge", help="Do not grade.")] = False,
    report: Annotated[bool, typer.Option("--report", help="Build the report at the end.")] = False,
    data_dir: _DataDir = Path("data"),
    runs_dir: _RunsDir = Path("runs"),
) -> None:
    """Answer every probe and judge the answers."""
    with _expected_problems():
        if resume and resume_run is not None:
            raise ValueError("give either --resume or --resume-run")
        if report and dry_run:
            raise ValueError("--report does not go with --dry-run, which has no results")
        settings = load_config(config)
        # Also without a dry run: a bad price file must be found before the run, not after it.
        prices = None if settings.prices is None else PriceTable.load(settings.prices)
        clients = None if dry_run else _build_clients(settings, judged=not no_judge)
        ending = None if clients is None else _Ending(settings, clients, data_dir, report=report)
        during = None
        if settings.judging == "during" and clients is not None and clients.judge is not None:
            during = _During(
                settings, clients.judge, clients.gen, data_dir, runs_dir, only or [], arm or []
            )
        progress = _Progress(shown=_is_terminal())
        summary = progress.run(
            settings,
            data_root=data_dir,
            runs_root=runs_dir,
            only=only or [],
            arms=arm or [],
            resume=resume,
            resume_run=resume_run,
            dry_run=dry_run,
            client=None if clients is None else partial(_agent_client, settings, clients),
            judged=not no_judge,
            first=None if during is None else during.check,
            after_job=None if during is None else during.judge_job,
            then=ending,
            on_stop=_report_stopped if report else None,
        )
        if ending is None:
            typer.echo(f"run: {summary.run_id}")
            _print_plan(settings, summary, only or [], arm or [])
            _print_estimate(settings, summary, prices, only or [], arm or [], judged=not no_judge)
            _print_failed_jobs(summary)
    if not summary.ok or (ending is not None and ending.failed):
        raise typer.Exit(1)


@app.command("smoke")
def smoke_command(
    model: Annotated[str, typer.Option(help="The agent model.")],
    base_url: Annotated[
        str, typer.Option(help="The endpoint of all models; by default that of Ollama.")
    ] = "http://127.0.0.1:11434/v1",
    api_key_env: Annotated[
        str, typer.Option(help="The environment variable that holds the API key.")
    ] = "NONE",
    judge_model: Annotated[
        str | None, typer.Option(help="Grade with this model; without it nothing is graded.")
    ] = None,
    gen_model: Annotated[
        str | None, typer.Option(help="The model that helps to validate the judge.")
    ] = None,
    benchmark: Annotated[list[str] | None, typer.Option(help="Run only these.")] = None,
    seed: Annotated[int, typer.Option(help="Another seed gives another sample.")] = 0,
    data_dir: _DataDir = Path("data"),
    runs_dir: _RunsDir = Path("runs"),
) -> None:
    """Try everything together in a tiny run on the folder arms; its numbers mean nothing."""
    with _expected_problems():
        endpoint = partial(ModelEndpoint, base_url=base_url, api_key_env=api_key_env)
        settings, skipped = smoke_config(
            endpoint(model=model),
            None if judge_model is None else endpoint(model=judge_model),
            None if gen_model is None else endpoint(model=gen_model),
            data_dir,
            benchmarks=benchmark or [],
            seed=seed,
        )
        for name, reason in skipped.items():
            typer.echo(f"skipped {name}: {reason}")
        clients = _build_clients(settings, judged=judge_model is not None)
        ending = _SmokeEnding(settings, clients, data_dir)
        progress = _Progress(shown=_is_terminal())
        summary = progress.run(
            settings,
            data_root=data_dir,
            runs_root=runs_dir,
            client=clients.agent,
            judged=judge_model is not None,
            then=ending,
            on_stop=_report_stopped,
        )
    if not summary.ok or ending.failed:
        raise typer.Exit(1)


@app.command("validate-judge")
def validate_judge_command(
    config: Annotated[Path, typer.Option("--config", help="The run configuration.")],
    data_dir: _DataDir = Path("data"),
) -> None:
    """Measure how often the judge is wrong on answers of known truth, before a run."""
    with _expected_problems():
        settings = load_config(config)
        probes = _planned_probes(settings, data_dir)
        results = []
        if probes:
            judge = OpenAIClient(settings.models.judge)
            gen = _gen_client(settings)
            results = _validate(settings, probes, judge, gen, data_dir, events=NoEvents())
    if any(result.status != "passed" for result in results):
        raise typer.Exit(1)


@app.command("sizes")
def sizes_command(
    config: Annotated[
        Path | None, typer.Argument(help="Take arms, repeats and models from it.")
    ] = None,
    runs_dir: _RunsDir = Path("runs"),
) -> None:
    """Print how much each size of every benchmark asks, and how long it takes."""
    with _expected_problems():
        setup = Setup() if config is None else _setup(load_config(config))
        typer.echo("\n".join(size_lines(Timings.load(runs_dir), setup)))


@app.command("report")
def report_command(
    run_id: Annotated[str, typer.Argument(help="The ID that `run` printed.")],
    compare: Annotated[
        str | None, typer.Option(help="The ID of another run to compare this one with.")
    ] = None,
    runs_dir: _RunsDir = Path("runs"),
) -> None:
    """Build the HTML report of a run, with its tables as CSV files."""
    with _expected_problems():
        run_dir = _existing_run(runs_dir, run_id)
        other = None if compare is None else _existing_run(runs_dir, compare)
        typer.echo(str(build_report(run_dir, compare=other)))


@app.command("ui")
def ui_command(
    ctx: typer.Context,
    config: Annotated[
        Path | None, typer.Argument(help="The configuration that new runs are made from.")
    ] = None,
    port: Annotated[int, typer.Option(min=0, max=65535, help="0 takes a free one.")] = 7700,
    no_open: Annotated[bool, typer.Option("--no-open", help="Do not open the browser.")] = False,
    demo: Annotated[
        bool, typer.Option("--demo", help="Show invented runs, without a model or data.")
    ] = False,
    demo_at: Annotated[
        float | None,
        typer.Option(min=0, max=1, help="Let the run of the demo stand still at this share of it."),
    ] = None,
    data_dir: _DataDir = Path("data"),
    runs_dir: _RunsDir = Path("runs"),
) -> None:
    """Start, watch and compare runs in the browser, until Ctrl-C."""
    show = partial(serve, port=port, open_browser=not no_open, say=typer.echo)
    with _expected_problems():
        if demo:
            _refuse_beside_demo(ctx, ["config", "data_dir", "runs_dir"])
            typer.echo("This is a demo. All runs, questions and numbers are invented.")
            with (
                TemporaryDirectory(prefix="memh-demo-") as folder,
                closing(DemoBackend(Path(folder), at=demo_at)) as invented,
            ):
                show(invented)
            return
        if demo_at is not None:
            raise ValueError("--demo-at goes only with --demo")
        settings = None if config is None else load_config(config)
        show(LocalBackend(settings, data_root=data_dir, runs_root=runs_dir))


def _refuse_beside_demo(ctx: typer.Context, names: Sequence[str]) -> None:
    """Raise a ValueError if one of these parameters was given, even with its default."""
    for name in names:
        source = ctx.get_parameter_source(name)
        if source is not None and source.name != "DEFAULT":
            shown = "a configuration" if name == "config" else f"--{name.replace('_', '-')}"
            raise ValueError(f"--demo does not go with {shown}")


@app.command("audit-sample")
def audit_sample(
    run_id: Annotated[str | None, typer.Argument(help="The ID that `run` printed.")] = None,
    suite: Annotated[
        str | None, typer.Option(help="Take probes of this frozen suite, not answers of a run.")
    ] = None,
    n: Annotated[
        int | None,
        typer.Option("--n", help="How many rows at most; by default 100, or 10% of a suite."),
    ] = None,
    seed: Annotated[
        int, typer.Option(help="Another seed gives another sample; also the seed of the suite.")
    ] = 0,
    out: Annotated[
        Path | None,
        typer.Option(help="The file to write; by default beside the results or the suite."),
    ] = None,
    data_dir: _DataDir = Path("data"),
    runs_dir: _RunsDir = Path("runs"),
) -> None:
    """Write a sample of judged answers, or of a suite's probes, to a CSV file for a person."""
    with _expected_problems():
        if run_id is not None and suite is None:
            run_dir = _existing_run(runs_dir, run_id)
            path = out or run_dir / "audit.csv"
            with ResultStore(run_dir) as store:
                count = export_sample(store, path, n=100 if n is None else n, seed=seed)
        elif suite is not None and run_id is None:
            _, episodes = load_suite(data_dir, get_suite(suite), seed)
            path = out or frozen_path(data_dir, suite, seed).with_name(f"{suite}-s{seed}-audit.csv")
            count = export_suite_sample(episodes, path, n=n, seed=seed)
        else:
            raise ValueError("give either a run ID or --suite")
        typer.echo(f"wrote {count} rows to {path}")


@app.command("audit-import")
def audit_import(
    run_id: Annotated[str, typer.Argument(help="The ID that `run` printed.")],
    file: Annotated[Path, typer.Argument(help="The sample with the labels filled in.")],
    runs_dir: _RunsDir = Path("runs"),
) -> None:
    """Store the labels of a person and print how often they agree with the judge."""
    with _expected_problems():
        with ResultStore(_existing_run(runs_dir, run_id)) as store:
            result = import_labels(store, file)
        typer.echo(f"labelled: {result.overall.labelled}\nskipped: {result.skipped}")
        typer.echo(f"agreement: {_percent(result.overall.rate)}")
        for benchmark, share in result.by_benchmark.items():
            typer.echo(f"{benchmark}: {_percent(share.rate)} of {share.labelled}")


@contextmanager
def _expected_problems() -> Iterator[None]:
    """Turn an expected problem into one `error:` line and exit code 2.

    A run that was asked to stop is no problem: it says how to go on, with exit code 1.
    """
    try:
        yield
    except BrokenPipeError:
        raise
    except RunStopped as stopped:
        typer.echo(f"run: {stopped}\nstopped; continue it with --resume")
        raise typer.Exit(1) from None
    # ValueError covers ConfigError and PlanError.
    except (
        FetchError,
        ModelError,
        ValueError,
        UnknownBenchmarkError,
        OSError,
        EventError,
        RunBusyError,
    ) as error:
        # A KeyError would print its message in quotes.
        message = error.args[0] if isinstance(error, UnknownBenchmarkError) else error
        typer.echo(f"error: {_one_line(message)}", err=True)
        raise typer.Exit(2) from None


def _one_line(message: object) -> str:
    return " ".join(line.strip() for line in str(message).splitlines())


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.1%}"


def _existing_run(runs_dir: Path, run_id: str) -> Path:
    """The directory of a run, after checking that it holds results.

    Raises:
        ValueError: the ID is not a plain directory name.
        FileNotFoundError: there is no such run.
    """
    if run_id in ("", ".", "..") or run_id != Path(run_id).name:
        raise ValueError(f"unknown run: {run_id!r} is not a run ID")
    run_dir = runs_dir / run_id
    # Opening the store would create the directory.
    if not (run_dir / DB_NAME).is_file():
        raise FileNotFoundError(f"unknown run: no {DB_NAME} in {run_dir}")
    return run_dir


def _benchmarks_to_fetch(
    names: Sequence[str], config: RunConfig | None
) -> dict[str, dict[str, Any]]:
    """The options of each benchmark to fetch, after checking that all of them are known.

    Raises:
        UnknownBenchmarkError: a name is not registered or not in the config.
    """
    if config is None:
        available: dict[str, dict[str, Any]] = {name: {} for name in adapter_names()}
    else:
        available = {name: config.options(name) for name in config.benchmarks}
    wanted = list(names) or list(available)
    for name in wanted:
        if name not in available:
            known = ", ".join(available) or "none"
            raise UnknownBenchmarkError(f"unknown benchmark {name!r}; known: {known}")
        get_adapter(name)
    return {name: available[name] for name in wanted}


def _setup(config: RunConfig) -> Setup:
    """What a configuration says about the time of a run."""
    return Setup(
        agent=config.models.agent.model,
        arms=len(config.arms),
        readers=sum(delivery_for(arm).agent_curates for arm in config.arms),
        repeats=config.repeats,
        checks=config.judge_validation.n,
    )


def _generator(config: RunConfig) -> ModelEndpoint:
    """The model that generates suites, which is never the agent model."""
    generator = config.models.gen
    if generator is None:
        raise GenError("the config has no models.gen, which generates the suites")
    # The config allows this if every benchmark is native, but a suite outlives the config.
    if generator.model == config.models.agent.model:
        raise GenError("models.gen.model must differ from models.agent.model")
    return generator


def _checker(config: RunConfig) -> ModelEndpoint:
    """The model that checks the probes of a suite, which is never the agent model."""
    judge = config.models.judge
    # As for the generator: the config allows this if every benchmark is native.
    if judge.model == config.models.agent.model:
        raise GenError("models.judge.model must differ from models.agent.model for this suite")
    return judge


def _generate(
    suite: Suite, seed: int, data_dir: Path, client: ModelClient, checker: ModelClient | None
) -> FrozenInfo:
    """Generate the suite and freeze it, tracing the model calls."""
    with closing(TraceWriter(data_dir / "custom" / "traces")) as traces:
        recorder = Recorder(traces, f"{suite.name}-s{seed}", {"suite": suite.name, "seed": seed})
        paraphraser = Paraphraser(client, recorder)
        context = GenContext(
            seed=seed,
            rng=Random(f"{seed}:{suite.name}:{suite.version}"),
            paraphraser=paraphraser,
            data_root=data_dir,
            writer=Asker(client, recorder),
            checker=None if checker is None else Asker(checker, recorder),
        )
        return freeze(
            frozen_path(data_dir, suite.name, seed),
            suite.generate(context),
            suite=suite.name,
            version=suite.version,
            seed=seed,
            model=client.model,
            fallbacks=lambda: paraphraser.fallbacks,
            checker=None if checker is None else checker.model,
        )


def _print_plan(
    config: RunConfig, summary: runner.RunSummary, only: Sequence[str], arms: Sequence[str]
) -> None:
    """Print instances and units per benchmark and arm, as the dry run stored them."""
    with ResultStore(summary.run_dir) as store:
        counts = {
            (row["benchmark"], row["arm"]): (row["instances"], row["units"])
            for row in store.query(
                "SELECT benchmark, arm, count(DISTINCT instance_id) AS instances, "
                "count(*) AS units FROM attempts WHERE tta_offset = -1 GROUP BY benchmark, arm"
            )
        }
    for benchmark in config.benchmarks:
        for arm in map(arm_name, config.arms):
            selected = (not only or benchmark in only) and (not arms or arm in arms)
            if selected and (benchmark, arm) in counts:
                instances, units = counts[benchmark, arm]
                typer.echo(f"{benchmark}  {arm}: instances {instances}, units {units}")
    typer.echo(f"jobs: {summary.jobs}\nunits: {summary.units}")
    typer.echo(f"estimated source tokens: {summary.source_tokens}")


def _print_estimate(
    config: RunConfig,
    summary: runner.RunSummary,
    prices: PriceTable | None,
    only: Sequence[str],
    arms: Sequence[str],
    *,
    judged: bool,
) -> None:
    """Print the tokens and the cost to expect of the planned run."""
    with ResultStore(summary.run_dir) as store:
        # One native judge call for each unit and one for each episode.
        counts = store.query(
            'SELECT benchmark, arm, count(*) + count(DISTINCT (instance_id, "repeat")) AS calls '
            "FROM attempts WHERE tta_offset = -1 GROUP BY benchmark, arm"
        )
    scored = trust_scorers()
    native_judgments = sum(
        row["calls"]
        for row in counts
        # A resumed run also holds attempts that are not planned now.
        if row["benchmark"] in scored
        and (not only or row["benchmark"] in only)
        and (not arms or row["arm"] in arms)
    )
    estimates = estimate(
        agent=config.models.agent.model,
        judge=config.models.judge.model if judged else None,
        attempts=summary.units,
        curated_sources=summary.curated_sources,
        curated_tokens=summary.curated_tokens,
        prices=prices,
        native_judgments=native_judgments,
    )
    typer.echo("\n".join(estimate_lines(estimates)))


def _print_summary(summary: runner.RunSummary) -> None:
    """Print what a run did."""
    typer.echo(f"run: {summary.run_id}")
    typer.echo(f"jobs: {summary.jobs}\nunits: {summary.units}")
    typer.echo(f"done: {summary.done}\nerrors: {summary.errors}")
    _print_failed_jobs(summary)


def _print_failed_jobs(summary: runner.RunSummary) -> None:
    for job, message in summary.failed_jobs.items():
        typer.echo(f"job {job}: {_one_line(message)}")


@dataclass(frozen=True)
class _Clients:
    """The clients of a run; without a judge nothing is graded."""

    agent: ModelClient
    judge: ModelClient | None
    gen: ModelClient | None


def _build_clients(config: RunConfig, *, judged: bool) -> _Clients:
    """Build all clients before the run: one that cannot be built must leave nothing behind."""
    return _Clients(
        agent=OpenAIClient(config.models.agent),
        judge=OpenAIClient(config.models.judge) if judged else None,
        gen=_gen_client(config) if judged else None,
    )


def _agent_client(config: RunConfig, clients: _Clients, live: LiveFile | None) -> ModelClient:
    """The agent's client, built again if there is a live file for its replies."""
    return clients.agent if live is None else OpenAIClient(config.models.agent, live=live)


@dataclass(frozen=True)
class _During:
    """What `judging: during` adds to a run before the first job and after each job."""

    config: RunConfig
    judge: ModelClient
    gen: ModelClient | None
    data_dir: Path
    runs_dir: Path
    only: Sequence[str]
    arms: Sequence[str]

    def check(self, store: ResultStore, events: EventSink) -> None:
        """Validate the judge on the probes that the run will have at its end.

        Raises:
            ModelError: the judge cannot be reached.
        """
        events.write("phase", name="check")
        _reach(self.judge)
        _validate_run(
            self.config,
            store,
            self._probes(store),
            self.judge,
            self.gen,
            self.data_dir,
            events=events,
            before_each=self._stop_point(store),
        )

    def judge_job(
        self, store: ResultStore, traces: TraceWriter, events: EventSink, job: Job
    ) -> None:
        """Grade the answers of a job one by one; the ending takes up those that fail."""
        grade_run(
            store,
            traces,
            Judge(self.judge),
            self.config.models.judge.model,
            events=events,
            before_each=self._stop_point(store),
            instance=job.ref.instance_id,
            arm=job.arm_name,
        )

    def _probes(self, store: ResultStore) -> dict[str, list[Probe]]:
        """The planned probes and those that a resumed run has stored, by benchmark, each once."""
        planned = _planned_probes(
            self.config, self.data_dir, only=self.only, arms=self.arms, skip_broken=True
        )
        stored = _stored_probes(self.config, store)
        merged: dict[str, list[Probe]] = {}
        for benchmark in self.config.benchmarks:
            if benchmark in planned or benchmark in stored:
                # The stored ones come last and win: a resume does not replace them.
                found = [*planned.get(benchmark, []), *stored.get(benchmark, [])]
                by_key = {(probe.instance_id, probe.probe_id): probe for probe in found}
                merged[benchmark] = list(by_key.values())
        return merged

    def _stop_point(self, store: ResultStore) -> Callable[[], None]:
        # The folder of the run has its ID as its name.
        [run] = store.query("SELECT run_id FROM runs")
        return stop_point(self.runs_dir / run["run_id"])


def _is_terminal() -> bool:
    return sys.stderr.isatty()


_PHASES = {
    "check": "checking the judge",
    "answer": "answering",
    "judge": "judging",
    "report": "building the report",
}


class _Progress:
    """Says in the terminal what a run does, and how to go on with one that was interrupted."""

    def __init__(self, *, shown: bool) -> None:
        self._shown = shown
        self._run: str | None = None  # None until the run has begun
        self._jobs = 0
        self._begun = 0
        self._lock = threading.Lock()  # the jobs report from their own threads

    def run(self, config: RunConfig, **options: Any) -> runner.RunSummary:
        """Run as `runner.run` does.

        Raises:
            RunStopped: also if the run was interrupted after it had begun.
        """
        try:
            return runner.run(config, watch=self, **options)
        except KeyboardInterrupt:
            if self._run is None:
                raise
            raise RunStopped(self._run) from None

    def write(self, kind: str, **fields: Any) -> None:
        """Take one event of the run."""
        with self._lock:
            match kind:
                case "run_started":
                    self._run, self._jobs = fields["run_id"], len(fields["jobs"])
                    jobs = "1 job" if self._jobs == 1 else f"{self._jobs} jobs"
                    self._say(f"{self._run}: {jobs}. Ctrl-C stops it after the running job.")
                case "phase":
                    self._say(_PHASES[fields["name"]])
                case "job_started":
                    self._begun += 1
                    names = f"{fields['benchmark']} {fields['instance']}, {fields['arm']}"
                    self._say(f"job {self._begun} of {self._jobs}: {names}")

    def _say(self, text: str) -> None:
        if self._shown:
            with suppress(OSError):  # a closed terminal must not end the run
                typer.echo(f"{datetime.now():%H:%M:%S} {text}", err=True)


def _reach(judge: ModelClient) -> None:
    """Ask the judge anything: the validation may not call it, or hide that it is not there.

    Raises:
        ModelError: it does not reply.
    """
    try:
        judge.chat([Message(role="user", content="Reply with: ok")], [], seed=0)
    except ModelError as error:
        raise ModelError(f"the judge cannot be reached: {error}") from error


@dataclass
class _Ending:
    """What follows the answers of a run, while the runner still holds its lock."""

    config: RunConfig
    clients: _Clients
    data_dir: Path
    failed: int = 0  # the answers that could not be judged
    report: bool = False  # whether to build the report after the judging

    def __call__(self, summary: runner.RunSummary, events: EventSink) -> int:
        """Print the summary and judge the run; return how many answers could not be judged."""
        _print_summary(summary)
        self.failed = _judge_run(self.config, summary.run_dir, self.clients, self.data_dir, events)
        _save_timings(summary.run_dir)
        if self.report:
            _report(summary.run_dir, events, "finished")
        return self.failed


@dataclass
class _SmokeEnding(_Ending):
    """The same with a report at the end, also if the judging breaks off."""

    def __call__(self, summary: runner.RunSummary, events: EventSink) -> int:
        """Judge the run and build its report."""
        try:
            super().__call__(summary, events)
            if self.clients.judge is None:
                typer.echo("not judged: no --judge-model")
        finally:
            error = sys.exception()
            # After a stop `_report_stopped` builds it.
            if not isinstance(error, RunStopped | KeyboardInterrupt):
                outcome: Outcome = "finished" if error is None else "failed"
                # After an event that could not be written there must be no other.
                sink = NoEvents() if isinstance(error, EventError) else events
                _report(summary.run_dir, sink, outcome)
        return self.failed


def _report(run_dir: Path, events: EventSink, outcome: Outcome) -> None:
    """Build the report of a run and print where it is.

    The run is still locked and its last event not written, so the report is told how it ends.
    """
    events.write("phase", name="report")
    typer.echo(str(build_report(run_dir, outcome=outcome)))


def _report_stopped(run_dir: Path, events: EventSink) -> None:
    """Build the report of a stopped run; an error in it must not hide that the run was stopped."""
    try:
        _report(run_dir, events, "stopped")
    except EventError:
        raise
    except Exception as error:
        typer.echo(f"report not built: {_one_line(error)}", err=True)


def _save_timings(run_dir: Path) -> None:
    """Add the measured times of a run to those of its runs directory, for later estimates."""
    try:
        with ResultStore(run_dir) as store:
            Timings.load(run_dir.parent).record(store)
    except (OSError, StoreError) as error:  # the run is complete without them
        typer.echo(f"timings not saved: {_one_line(error)}")


def _judge_run(
    config: RunConfig, run_dir: Path, clients: _Clients, data_dir: Path, events: EventSink
) -> int:
    """Validate the judge, grade the run and decide, if there is a judge.

    With `judging: during` the judge was validated before the first answer.
    Returns how many answers could not be judged.
    """
    if clients.judge is None:
        return 0
    if config.judging == "after":
        events.write("phase", name="check")
        with ResultStore(run_dir) as store:
            _validate_run(
                config,
                store,
                _stored_probes(config, store),
                clients.judge,
                clients.gen,
                data_dir,
                events=events,
                before_each=stop_point(run_dir),
            )
    failed = _grade(config, run_dir, clients.judge, events)
    _decide(config, run_dir)
    return failed


def _gen_client(config: RunConfig) -> ModelClient | None:
    """The client of the generator model, or None if there is none or nothing to validate."""
    if config.models.gen is None or all(map(native_only, config.benchmarks.values())):
        return None
    return OpenAIClient(config.models.gen)


def _planned_probes(
    config: RunConfig,
    data_dir: Path,
    *,
    only: Sequence[str] = (),
    arms: Sequence[str] = (),
    skip_broken: bool = False,
) -> dict[str, list[Probe]]:
    """The probes of the planned `trust` instances, by benchmark.

    `only` and `arms` limit the plan. `skip_broken` leaves out what cannot be loaded.
    """
    # Each instance once, although it has a job for every arm.
    refs = dict.fromkeys(job.ref for job in build_plan(config, data_dir, only=only, arms=arms))
    probes: dict[str, list[Probe]] = {}
    for ref in refs:
        if ref.protocol == "trust" and not native_only(config.benchmarks[ref.benchmark]):
            try:
                found = _load_probes(config, data_dir, ref)
            except Exception:
                if not skip_broken:
                    raise
                continue  # not hidden: the jobs of this instance load it again and report the error
            probes.setdefault(ref.benchmark, []).extend(found)
    return probes


def _load_probes(config: RunConfig, data_dir: Path, ref: InstanceRef) -> list[Probe]:
    """The probes of an instance as the run uses it."""
    adapter = get_adapter(ref.benchmark)
    if isinstance(adapter, EnvAdapter):
        return adapter.load_env(data_dir / ref.benchmark, ref).units
    return load_episode(adapter, data_dir, ref, config).episode.probes


def _stored_probes(config: RunConfig, store: ResultStore) -> dict[str, list[Probe]]:
    """The probes of the `trust` instances in the store, by benchmark."""
    benchmark_of = {
        row["instance_id"]: row["benchmark"]
        for row in store.query("SELECT * FROM instances WHERE protocol = 'trust'")
    }
    stored = set(benchmark_of.values())
    probes: dict[str, list[Probe]] = {
        name: []
        for name, options in config.benchmarks.items()
        if name in stored and not native_only(options)
    }
    for probe in load_probes(store).values():
        benchmark = benchmark_of.get(probe.instance_id)  # None if the instance is native
        if benchmark in probes:
            probes[benchmark].append(probe)
    return probes


def _validate_run(
    config: RunConfig,
    store: ResultStore,
    probes: Mapping[str, Sequence[Probe]],
    judge: ModelClient,
    gen: ModelClient | None,
    data_dir: Path,
    *,
    events: EventSink,
    before_each: Callable[[], None],
) -> None:
    """Validate the judge on the probes of the run, store the results and print them."""
    results = _validate(
        config, probes, judge, gen, data_dir, events=events, before_each=before_each
    )
    store.set_judge_validations(results)
    if any(result.status != "passed" for result in results):
        typer.echo("judge_unvalidated")


def _validate(
    config: RunConfig,
    probes: Mapping[str, Sequence[Probe]],
    judge: ModelClient,
    gen: ModelClient | None,
    data_dir: Path,
    *,
    events: EventSink,
    before_each: Callable[[], None] = lambda: None,
) -> list[Validation]:
    """Validate the judge on each benchmark and print one line for each."""
    results = []
    for benchmark, found in probes.items():
        before_each()
        result = validate_judge(
            benchmark,
            found,
            judge_client=judge,
            gen_client=gen,
            settings=config.judge_validation,
            seed=config.seed,
            cache_dir=data_dir / "judge_validation",
            concurrency=config.concurrency,
        )
        detail = _one_line(result.reason)
        if result.status == "passed":
            detail = (
                f"false accepts {_percent(result.false_accept_rate)} of {result.n_near_miss}, "
                f"false rejects {_percent(result.false_reject_rate)} of {result.n_gold}"
            )
        typer.echo(f"judge {benchmark}: {result.status.replace('_', ' ')} ({detail})")
        events.write("judge_checked", benchmark=benchmark, status=result.status)
        results.append(result)
    return results


def _grade(config: RunConfig, run_dir: Path, client: ModelClient, events: EventSink) -> int:
    """Grade what is left by both protocols, print the counts of the run and return the failed."""
    events.write("phase", name="judge")
    check_stop = stop_point(run_dir)
    with ResultStore(run_dir) as store, closing(TraceWriter(run_dir / "traces")) as traces:
        grade_run(
            store,
            traces,
            Judge(client),
            config.models.judge.model,
            concurrency=config.concurrency,
            events=events,
            before_each=check_stop,
        )
        grade_native(store, traces, client, concurrency=config.concurrency, before_each=check_stop)
        total = count_graded(store)
    typer.echo(f"judged: {total.judged}\nfailed: {total.failed}")
    return total.failed


def _decide(config: RunConfig, run_dir: Path) -> None:
    """Decide and store the verdict of each external arm and print it with its reasons."""
    with ResultStore(run_dir) as store:
        verdicts = decide(store, config)
    for verdict in verdicts:
        typer.echo(f"verdict {verdict.arm}: {verdict.outcome}")
        for reason in verdict.reasons:
            typer.echo(f"  {_one_line(reason)}")
