"""What the panels of the report share: the facts of the run, templates and number formats."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jinja2 import Environment, PackageLoader, StrictUndefined
from markupsafe import Markup

from memh.config import Arm, RunConfig, arm_name, native_only
from memh.scoring.efficiency import efficiency_table
from memh.scoring.envs import trust_table
from memh.scoring.intervals import Estimate
from memh.scoring.table import ProbeTable
from memh.store import ResultStore

NO_DATA = "–"

# A number that rests on fewer probes than this is greyed.
SMALL_N = 30

# "<" ends an element or opens one, whatever surrounds it; JSON reads the escapes as the same text.
_ESCAPES = str.maketrans({"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"})

_TEMPLATES = Environment(
    loader=PackageLoader("memh.report"),
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


@dataclass(frozen=True)
class ReportContext:
    """The recorded facts of the run that is reported."""

    run_id: str
    created_at: datetime  # in UTC
    harness_version: str
    git_commit: str | None
    dataset_hashes: dict[str, str]
    notes: dict[str, list[str]]  # by benchmark
    config: RunConfig
    run_dir: Path
    compare: OtherRun | None = None


@dataclass(frozen=True)
class OtherRun:
    """The run that the reported one is compared with."""

    store: ResultStore
    ctx: ReportContext  # its own `compare` is None


@dataclass(frozen=True)
class TableCell:
    """A cell of a table that can be greyed."""

    text: str
    small: bool = False  # rests on fewer than SMALL_N probes


@dataclass(frozen=True)
class Table:
    """A table of estimates as shown."""

    caption: str
    header: list[str]
    rows: list[list[str | TableCell]]


def trust_rows(store: ResultStore, config: RunConfig) -> dict[str, dict[str, ProbeTable]]:
    """Return the rows of `trust_table` by arm and benchmark, both in config order.

    An arm has only the benchmarks it covers, and an empty table where it has no data.
    """
    found: dict[str, dict[str, ProbeTable]] = {}
    for arm in config.arms:
        name = arm_name(arm)
        rows = trust_table(store, name)
        found[name] = {
            benchmark: [row for row in rows if row.benchmark == benchmark]
            for benchmark in config.benchmarks
            if covers(arm, benchmark)
        }
    return found


def efficiency_rows(store: ResultStore, config: RunConfig) -> dict[str, dict[str, ProbeTable]]:
    """Return the rows of `efficiency_table` by arm and benchmark, as `trust_rows` does.

    A benchmark with native instances only is left out.
    """
    benchmarks = trust_benchmarks(config)
    found: dict[str, dict[str, ProbeTable]] = {}
    for arm in config.arms:
        rows = efficiency_table(store, arm_name(arm))
        found[arm_name(arm)] = {
            benchmark: [row for row in rows if row.benchmark == benchmark]
            for benchmark in benchmarks
            if covers(arm, benchmark)
        }
    return found


def is_judged(store: ResultStore) -> bool:
    """Say whether the run has any judgment."""
    return bool(store.query("SELECT 1 FROM judgments WHERE error IS NULL LIMIT 1"))


def trust_benchmarks(config: RunConfig) -> list[str]:
    """Return the benchmarks that can have trust instances, in config order."""
    return [name for name, options in config.benchmarks.items() if not native_only(options)]


def covers(arm: Arm, benchmark: str) -> bool:
    """Say whether the arm takes part in the benchmark."""
    return arm.benchmarks is None or benchmark in arm.benchmarks


def estimate_cell(estimate: Estimate | None) -> TableCell:
    """Show a share as "44.4% (40.1 to 48.2), n 37", and None as an en dash."""
    if estimate is None:
        return TableCell(NO_DATA)
    low, high = (percent(bound).removesuffix("%") for bound in (estimate.low, estimate.high))
    text = f"{percent(estimate.value)} ({low} to {high}), n {estimate.n}"
    return TableCell(text, small=estimate.n < SMALL_N)


def interval_level(config: RunConfig) -> str:
    """Return the level of the run's confidence intervals, such as "95%"."""
    return f"{100 * (1 - config.goalpost.alpha):.10g}%"


def render_template(name: str, **values: object) -> Markup:
    """Render a template of `memh.report`, such as "verdict.html.j2"; the values are escaped."""
    return Markup(_TEMPLATES.get_template(name).render(**values))


def script_json(value: object) -> Markup:
    """Return the value as JSON that no text in it can end the `<script>` element of.

    Raises:
        ValueError: the value holds NaN or an infinity.
    """
    return Markup(json.dumps(value, allow_nan=False).translate(_ESCAPES))


def percent(share: float | None) -> str:
    """Show a share as a percentage with one decimal, and None as an en dash."""
    return NO_DATA if share is None else f"{share * 100:.1f}%"


def number(value: float | None) -> str:
    """Show a number with at most one decimal, and None as an en dash."""
    return NO_DATA if value is None else f"{value:.1f}".removesuffix(".0")
