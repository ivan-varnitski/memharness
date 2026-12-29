"""What differs between two runs apart from their results: the settings and the datasets."""

from __future__ import annotations

from memh.config import Limits, RunConfig, Trim
from memh.report.context import ReportContext


def setting_differences(this: ReportContext, other: ReportContext) -> list[tuple[str, str, str]]:
    """The settings that differ: the name, the value in this run and the one in the other."""
    settings: list[tuple[str, object, object]] = [
        ("Harness version", this.harness_version, other.harness_version)
    ]
    a, b = this.config, other.config
    settings += [
        ("Agent model", a.models.agent.model, b.models.agent.model),
        ("Judge model", a.models.judge.model, b.models.judge.model),
        ("Repeats", a.repeats, b.repeats),
        ("Seed", a.seed, b.seed),
        ("Context reset", a.context_reset, b.context_reset),
    ]
    if a.benchmarks.keys() != b.benchmarks.keys():  # another order is no difference
        settings.append(("Benchmarks", ", ".join(a.benchmarks), ", ".join(b.benchmarks)))
    settings += [
        (f"Limit {name}", getattr(a.limits, name), getattr(b.limits, name))
        for name in Limits.model_fields
    ]
    settings.append(("Trim", _trim_text(a.trim), _trim_text(b.trim)))
    settings += _sizes(a, b)
    return [(name, _text(mine), _text(its)) for name, mine, its in settings if mine != its]


def _sizes(this: RunConfig, other: RunConfig) -> list[tuple[str, object, object]]:
    """The sizes of the benchmarks that both runs have; one entry if all differ alike."""
    sizes = {
        name: (options.get("size"), other.benchmarks[name].get("size"))
        for name, options in this.benchmarks.items()
        if name in other.benchmarks
    }
    if len(sizes) > 1 and len(set(sizes.values())) == 1:
        return [("Size", *pair) for pair in set(sizes.values())]
    return [(f"Size of {name}", *pair) for name, pair in sizes.items()]


def changed_datasets(this: ReportContext, other: ReportContext) -> list[str]:
    """The files of datasets that both runs used, but with other content, by name."""
    mine, its = this.dataset_hashes, other.dataset_hashes
    return [name for name in sorted(mine.keys() & its.keys()) if mine[name] != its[name]]


def _text(value: object) -> str:
    return "none" if value is None else str(value)


def _trim_text(trim: Trim | None) -> str | None:
    if trim is None:
        return None
    probes = "all" if trim.probes is None else trim.probes
    sources = "all" if trim.sources is None else trim.sources
    return f"instances {trim.instances}, probes {probes}, sources {sources}"
