"""How long a run takes: first from a table, then from what finished runs measured."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

import memh.plan  # noqa: F401  (registers the benchmarks, of which some are environments)
from memh.benchmarks.base import adapter_names, get_adapter
from memh.benchmarks.fetch import replacing
from memh.config import RunConfig
from memh.sizes import SIZE_NAMES, SIZED, Size
from memh.store import ResultStore

TIMINGS_NAME = "timings.json"

# How long the check of the judge takes for each probe that it uses.
CHECK_SECONDS = 12
# The two smaller sizes check the judge on no more probes than this.
SMALL_CHECKS = 20

# Benchmarks that score their answers without a judge.
NEVER_JUDGED = frozenset({"pmbench"})


@dataclass(frozen=True)
class Parts:
    """The seconds of a run, by what they are spent on."""

    read: float = 0.0
    answer: float = 0.0
    judge: float = 0.0

    @property
    def total(self) -> float:
        """All seconds together."""
        return self.read + self.answer + self.judge


@dataclass(frozen=True)
class Rates:
    """The seconds that one of each takes."""

    read: float  # one source on one arm; for an environment one unit on one arm
    answer: float  # one answer
    judge: float  # one label


@dataclass(frozen=True)
class Setup:
    """What `size_lines` estimates for; by default a usual run of no particular model."""

    agent: str | None = None
    arms: int = 2
    readers: int = 1  # the arms whose agent reads the sources
    repeats: int = 1
    checks: int = 200  # the probes that the judge is checked on, for the two larger sizes


# Rough values from before any size was run.
_DEFAULT_RATES = Rates(read=15, answer=15.5, judge=4.5)
_QUESTION_RATES = {
    "longmemeval": Rates(read=29, answer=15.5, judge=4.5),
    "locomo": Rates(read=15, answer=15.5, judge=4.5),
    "memconflict": Rates(read=23, answer=15.5, judge=4.5),
    "triggerbench": Rates(read=5, answer=13, judge=4.5),
    "beam": Rates(read=41, answer=15.5, judge=4.5),
    "evermembench": Rates(read=25, answer=15.5, judge=4.5),
    "hipporag": Rates(read=4, answer=15.5, judge=4.5),
}
# Of an environment: the seconds for one arm, and the share of each part in them.
_ENV_SECONDS: dict[str, dict[Size, float]] = {
    "memtrack": {"small": 870, "medium": 1680, "large": 4800, "full": 25470},
    "pmbench": {"small": 810, "medium": 1590, "large": 4800, "full": 8400},
}
_ENV_SHARES = {
    "memtrack": Rates(read=0.55, answer=0.42, judge=0.03),
    "pmbench": Rates(read=0.57, answer=0.43, judge=0),
}

# Seconds, and the number of sources, units, answers or labels that took them.
_Sum = tuple[
    Annotated[float, Field(ge=0, allow_inf_nan=False)],
    Annotated[int, Field(ge=0)],
]


class _Measured(BaseModel):
    """What one run measured on one benchmark."""

    model_config = ConfigDict(frozen=True)

    size: Size | None
    read: _Sum
    answer: _Sum
    judge: _Sum


class _Run(BaseModel):
    """What one run measured with its agent model."""

    model_config = ConfigDict(frozen=True)

    agent: str
    benchmarks: dict[str, _Measured]


class _File(BaseModel):
    """The content of the file: the runs by their ID."""

    model_config = ConfigDict(frozen=True)

    version: Literal[1]
    runs: dict[str, _Run]


class Timings:
    """The measured times of the runs in one directory, and the estimates made from them."""

    def __init__(self, path: Path, runs: Mapping[str, _Run]) -> None:
        self._path = path
        self._runs = dict(runs)

    @classmethod
    def load(cls, runs_root: Path) -> Self:
        """Read the measured times; a file that is missing or cannot be used counts as empty."""
        path = runs_root / TIMINGS_NAME
        try:
            runs = _File.model_validate_json(path.read_bytes()).runs
        except (OSError, ValidationError):  # only estimates depend on it
            runs = {}
        return cls(path, runs)

    def record(self, store: ResultStore) -> None:
        """Add what the run of a store measured, in place of its earlier numbers, and save all.

        Raises:
            OSError: the file cannot be written; the old one is left as it was.
        """
        run_id, measured = _measure(store)
        runs = self._runs | {run_id: measured}
        with replacing(self._path) as partial:
            partial.write_text(_File(version=1, runs=runs).model_dump_json(), encoding="utf-8")
        self._runs = runs

    def rates(self, benchmark: str, size: Size | None, agent: str | None) -> Rates:
        """Return the rates for a benchmark and size, each by itself from the closest source.

        Measurements with the same agent model and size come first, then for question benchmarks
        those of any size, then the table.
        """
        runs = [
            run.benchmarks[benchmark]
            for run in self._runs.values()
            if run.agent == agent and benchmark in run.benchmarks
        ]
        choices = [[run for run in runs if run.size == size]]
        if not is_environment(benchmark):
            choices.append(runs)
        table = _table_rates(benchmark, size)
        return Rates(
            read=_rate([[run.read for run in choice] for choice in choices], table.read),
            answer=_rate([[run.answer for run in choice] for choice in choices], table.answer),
            judge=_rate([[run.judge for run in choice] for choice in choices], table.judge),
        )

    def estimate(
        self,
        sizes: Mapping[str, Size],
        *,
        agent: str | None,
        arms: int,
        readers: int,
        repeats: int,
        judged: bool,
        checks: int,
    ) -> dict[str, Parts]:
        """Estimate the seconds of each benchmark at its size, with one request at a time.

        `readers` are the arms whose agent reads the sources, and `checks` the probes that the
        judge is checked on for each benchmark. Without an `agent` only the table is used.
        """
        found: dict[str, Parts] = {}
        for benchmark, size in sizes.items():
            plan = SIZED[benchmark].plans[size]
            rates = self.rates(benchmark, size, agent)
            answers = plan.questions * arms * repeats
            # An environment goes on while the agent works, so every arm and repeat reads it.
            read = answers if is_environment(benchmark) else plan.sources * readers
            judge = 0.0
            if judged and answers and benchmark not in NEVER_JUDGED:
                judge = answers * rates.judge + CHECK_SECONDS * checks
            found[benchmark] = Parts(read * rates.read, answers * rates.answer, judge)
        return found


def duration(seconds: float) -> str:
    """Return a time for people, rounded to the unit that it is shown in."""
    minutes = round(seconds / 60)
    if seconds < 60:
        return "<1 min"
    if minutes < 100:
        return f"{minutes} min"
    if minutes < 20 * 60:
        hours, rest = divmod(minutes, 60)
        return f"{hours} h {rest} min" if rest else f"{hours} h"
    hours = round(seconds / 3600)
    return f"{hours} h" if hours < 48 else f"{round(seconds / 86400)} days"


def size_lines(timings: Timings, setup: Setup) -> list[str]:
    """Return the table of all benchmarks and sizes as text, and what it is based on."""
    rows: dict[tuple[str, Size], list[str]] = {}
    any_measured = False
    for size in SIZE_NAMES:
        parts = _estimate_size(timings, setup, size, setup.agent)
        any_measured |= parts != _estimate_size(timings, setup, size, None)
        rows |= {(name, size): _cells(name, size, parts[name]) for name in SIZED}
    lines = _aligned(
        ["benchmark", "size", "questions", "sources", "reading", "answering", "judging", "total"],
        [rows[name, size] for name in SIZED for size in SIZE_NAMES],
    )
    memories = "1 memory" if setup.arms == 1 else f"{setup.arms} memories"
    lines.append(f"Estimates for {memories} and one request at a time.")
    if any_measured:
        lines.append("Measured times are used where there are any.")
    return lines


def _estimate_size(
    timings: Timings, setup: Setup, size: Size, agent: str | None
) -> dict[str, Parts]:
    """Estimate every benchmark at one size."""
    return timings.estimate(
        dict.fromkeys(SIZED, size),
        agent=agent,
        arms=setup.arms,
        readers=setup.readers,
        repeats=setup.repeats,
        judged=True,
        checks=min(SMALL_CHECKS, setup.checks) if size in ("small", "medium") else setup.checks,
    )


def _cells(benchmark: str, size: Size, parts: Parts) -> list[str]:
    """The cells of one line; a benchmark without numbers has only three."""
    plan = SIZED[benchmark].plans[size]
    if not plan.questions:
        return [benchmark, size, "after memh gen"]
    times = (parts.read, parts.answer, parts.judge, parts.total)
    return [benchmark, size, str(plan.questions), str(plan.sources), *map(duration, times)]


def _aligned(header: list[str], rows: Sequence[list[str]]) -> list[str]:
    """Align the cells in columns, the first two to the left; a shorter row sets no width."""
    full = [header, *(row for row in rows if len(row) == len(header))]
    widths = [max(map(len, column)) for column in zip(*full, strict=True)]
    lines = []
    for row in [header, *rows]:
        cells = [cell.ljust(width) for cell, width in zip(row[:2], widths[:2], strict=True)]
        if len(row) == len(header):
            cells += [cell.rjust(width) for cell, width in zip(row[2:], widths[2:], strict=True)]
        else:
            cells += row[2:]
        lines.append("  ".join(cells))
    return lines


def is_environment(benchmark: str) -> bool:
    """Return True if a benchmark is an environment, False also if it is not known."""
    return benchmark in adapter_names() and get_adapter(benchmark).kind == "env"


def _table_rates(benchmark: str, size: Size | None) -> Rates:
    """The rates to use where nothing was measured."""
    if benchmark not in _ENV_SECONDS:
        return _QUESTION_RATES.get(benchmark, _DEFAULT_RATES)
    size = size or "small"
    per_unit = _ENV_SECONDS[benchmark][size] / SIZED[benchmark].plans[size].questions
    share = _ENV_SHARES[benchmark]
    return Rates(share.read * per_unit, share.answer * per_unit, share.judge * per_unit)


def _rate(choices: Sequence[Sequence[_Sum]], otherwise: float) -> float:
    """The seconds for one, by the first choice that counted any."""
    for sums in choices:
        # A count of 0 is no measurement, but 0 seconds for a count are one.
        counted = [(seconds, count) for seconds, count in sums if count]
        if counted:
            return sum(seconds for seconds, _ in counted) / sum(count for _, count in counted)
    return otherwise


# The exam attempts without an error, those of them with a label, and the judge calls of these.
# Labels by rule count too: an estimate multiplies the rate by all answers.
_ANSWERED = """
SELECT a.benchmark, sum(a.wall_ms) AS answer_ms, count(*) AS answers,
    coalesce(sum(c.ms) FILTER (WHERE j.label IS NOT NULL), 0) AS judge_ms,
    count(j.label) AS labels
FROM attempts a
LEFT JOIN (
    SELECT probe_id, arm, "repeat", tta_offset, sum(latency_ms) AS ms
    FROM model_calls WHERE phase = 'judge'
    GROUP BY probe_id, arm, "repeat", tta_offset
) c ON c.probe_id = a.probe_id AND c.arm = a.arm
    AND c."repeat" = a."repeat" AND c.tta_offset = a.tta_offset
LEFT JOIN judgments j ON j.probe_id = a.probe_id AND j.arm = a.arm
    AND j."repeat" = a."repeat" AND j.tta_offset = a.tta_offset
    AND j.error IS NULL
WHERE a.tta_offset = -1 AND a.error IS NULL
GROUP BY a.benchmark
"""

# What filling the memory took, by instance and arm.
_READ = """
SELECT i.benchmark, sum(i.wall_ms + i.quiesce_ms) AS ms, count(*) AS times,
    sum(i.tokens_in) AS tokens_in,
    (SELECT count(*) FROM source_map s
        WHERE s.benchmark = i.benchmark AND s.instance_id = i.instance_id) AS sources,
    (SELECT count(*) FROM probes p WHERE p.instance_id = i.instance_id) AS units
FROM internalizations i
GROUP BY i.benchmark, i.instance_id, i.arm
"""


def _measure(store: ResultStore) -> tuple[str, _Run]:
    """Return the ID of a run and what it measured on each benchmark with attempts."""
    (run,) = store.query("SELECT run_id, config FROM runs")
    config = RunConfig.model_validate_json(run["config"])
    # Requests that wait for each other each count the waiting.
    per_second = 1000 * config.concurrency
    answered = {row["benchmark"]: row for row in store.query(_ANSWERED)}
    read = _reading(store)
    benchmarks = {}
    for row in store.query("SELECT DISTINCT benchmark FROM attempts ORDER BY benchmark"):
        name = row["benchmark"]
        read_ms, sources = read.get(name, (0.0, 0))
        answer = judge = (0.0, 0)
        if name in answered:
            sums = answered[name]
            answer = (sums["answer_ms"] / per_second, sums["answers"])
            judge = (sums["judge_ms"] / per_second, sums["labels"])
        benchmarks[name] = _Measured(
            size=config.benchmarks[name].get("size"),
            read=(read_ms / per_second, sources),
            answer=answer,
            judge=judge,
        )
    return run["run_id"], _Run(agent=config.models.agent.model, benchmarks=benchmarks)


def _reading(store: ResultStore) -> dict[str, tuple[float, int]]:
    """The milliseconds of reading by benchmark, and how many sources or units were read."""
    found: dict[str, tuple[float, int]] = {}
    for row in store.query(_READ):
        name = row["benchmark"]
        if is_environment(name):
            # One internalization for each repeat. All steps may belong to units: then it took
            # no tokens and no time, which is a measurement too.
            count = row["units"] * row["times"]
        elif row["tokens_in"]:
            count = row["sources"]
        else:  # no agent read: the harness only wrote files
            continue
        ms, counted = found.get(name, (0.0, 0))
        found[name] = (ms + row["ms"], counted + count)
    return found
