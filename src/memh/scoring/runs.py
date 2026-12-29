"""The arms of one run against those of another, on the probes that both runs have."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from memh.config import ExternalArm, RunConfig, arm_name
from memh.scoring.compare import Comparison, compare_arms, metric_spec
from memh.scoring.efficiency import MEDIAN_METRICS, efficiency_table
from memh.scoring.envs import trust_table
from memh.scoring.table import ProbeRow, ProbeTable
from memh.store import ResultStore

COMPARED: tuple[str, ...] = (
    "accuracy",
    "false_statement_rate",
    "contradiction_surfacing",
    "agent_tokens_total_median",
    "turns_median",
)

_Key = tuple[str, str]  # benchmark and probe ID
_Content = tuple[str, list[str]]  # question and gold answers


@dataclass(frozen=True)
class ArmPair:
    """The names of two arms that are compared."""

    arm: str  # in this run
    other: str  # in the other run


@dataclass(frozen=True)
class PairedMetric:
    """One metric of an arm in this run against the other run."""

    metric: str
    composite: Comparison | None  # None if the metric cannot be compared
    by_benchmark: dict[str, Comparison]


@dataclass(frozen=True)
class ArmDelta:
    """The differences of one pair of arms, and how many probes they rest on."""

    pair: ArmPair
    metrics: list[PairedMetric]
    matched: int  # probes used
    changed: int  # same benchmark and ID, but another question or gold answers
    only_this: int
    only_other: int


def pair_arms(this: RunConfig, other: RunConfig) -> list[ArmPair]:
    """Pair the arms of the same name, and the external arms if each run has one left over."""
    names, other_names = ([arm_name(arm) for arm in config.arms] for config in (this, other))
    partners = {name: name for name in names if name in other_names}
    left = _external_arms(this) - partners.keys()
    other_left = _external_arms(other) - partners.keys()
    if len(left) == len(other_left) == 1:
        partners[left.pop()] = other_left.pop()
    return [ArmPair(name, partners[name]) for name in names if name in partners]


def arm_deltas(
    this: ResultStore, other: ResultStore, this_config: RunConfig, other_config: RunConfig
) -> list[ArmDelta]:
    """Compare each pair of arms, this run minus the other, with the alpha and seed of this run."""
    contents, other_contents = _contents(this), _contents(other)
    deltas = []
    for pair in pair_arms(this_config, other_config):
        trust, other_trust = trust_table(this, pair.arm), trust_table(other, pair.other)
        efficiency = efficiency_table(this, pair.arm)
        other_efficiency = efficiency_table(other, pair.other)
        probes = _probes([*trust, *efficiency], contents)
        other_probes = _probes([*other_trust, *other_efficiency], other_contents)
        shared = probes.keys() & other_probes.keys()
        matched = {key for key in shared if probes[key] == other_probes[key]}
        trust, other_trust, efficiency, other_efficiency = (
            _only(table, matched) for table in (trust, other_trust, efficiency, other_efficiency)
        )
        deltas.append(
            ArmDelta(
                pair=pair,
                metrics=[
                    _compare(efficiency, other_efficiency, metric, this_config)
                    if metric in MEDIAN_METRICS
                    else _compare(trust, other_trust, metric, this_config)
                    for metric in COMPARED
                ],
                matched=len(matched),
                changed=len(shared) - len(matched),
                only_this=len(probes) - len(shared),
                only_other=len(other_probes) - len(shared),
            )
        )
    return deltas


def _external_arms(config: RunConfig) -> set[str]:
    return {arm.name for arm in config.arms if isinstance(arm, ExternalArm)}


def _contents(store: ResultStore) -> dict[tuple[str, str], _Content]:
    """Return what each probe asks, by instance and probe ID."""
    rows = store.query("SELECT instance_id, probe_id, question, gold_answers FROM probes")
    return {
        (row["instance_id"], row["probe_id"]): (row["question"], json.loads(row["gold_answers"]))
        for row in rows
    }


def _probes(
    rows: Sequence[ProbeRow], contents: Mapping[tuple[str, str], _Content]
) -> dict[_Key, _Content]:
    """Return what the probes of the rows ask; a probe may have a row in both tables."""
    return {(row.benchmark, row.probe_id): contents[row.instance_id, row.probe_id] for row in rows}


def _only(table: ProbeTable, probes: Collection[_Key]) -> ProbeTable:
    return [row for row in table if (row.benchmark, row.probe_id) in probes]


def _compare(a: ProbeTable, b: ProbeTable, metric: str, config: RunConfig) -> PairedMetric:
    composite, by_benchmark = compare_arms(
        a, b, metric_spec(metric), alpha=config.goalpost.alpha, seed=config.seed
    )
    return PairedMetric(metric, composite, by_benchmark)
