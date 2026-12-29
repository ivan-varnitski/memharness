"""The verdict: does a system under test beat the better folder baseline?"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from memh.config import ExternalArm, Goalpost, RunConfig
from memh.scoring.compare import (
    Comparison,
    MetricSpec,
    compare_arms,
    composites,
    defined_benchmarks,
    metric_spec,
)
from memh.scoring.efficiency import EFFICIENCY_METRICS, MEDIAN_METRICS, efficiency_table
from memh.scoring.envs import trust_table
from memh.scoring.table import ProbeTable
from memh.scoring.trust import TRUST_METRICS
from memh.store import ResultStore

Outcome = Literal["WIN", "LOSS", "INCONCLUSIVE", "WITHHELD"]
Role = Literal["trust", "secondary"]

_RAW, _CURATED = "folder-raw", "folder-curated"

# Benchmarks with judge problems: exam answers of a model without a passed validation, or a
# ``failed`` validation row.  Two sub-queries are UNION ALL'ed, then grouped and ordered.
_UNVALIDATED = """
SELECT benchmark, coalesce(max(nullif(reason, '')), 'no validation') AS reason
FROM (
    SELECT a.benchmark, v.reason
    FROM judgments j
    JOIN attempts a ON a.probe_id = j.probe_id AND a.arm = j.arm
        AND a."repeat" = j."repeat" AND a.tta_offset = j.tta_offset
    LEFT JOIN judge_validations v ON v.benchmark = a.benchmark AND v.judge_model = j.judge_model
    WHERE j.tta_offset = -1 AND j.method = 'llm' AND j.error IS NULL
        AND v.status IS DISTINCT FROM 'passed'
    UNION ALL
    SELECT benchmark, reason FROM judge_validations WHERE status = 'failed'
)
GROUP BY benchmark
ORDER BY benchmark
"""


class MetricResult(BaseModel):
    """One metric of the goalpost: the arm against the better folder."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    role: Role
    baseline: str | None
    comparison: Comparison | None  # None if the metric cannot be compared
    by_benchmark: dict[str, Comparison]


class Verdict(BaseModel):
    """The outcome for one arm with the numbers and the reasons it rests on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arm: str
    outcome: Outcome
    results: list[MetricResult]
    reasons: list[str]


def check_goalpost(goalpost: Goalpost) -> None:
    """Check that the metrics of the goalpost can be decided.

    Raises:
        ValueError: a list of metrics is empty, or has an unknown metric or one twice.
    """
    _check_metrics(goalpost.trust.metrics, TRUST_METRICS, "goalpost.trust.metrics")
    secondary = (*MEDIAN_METRICS, *EFFICIENCY_METRICS)
    _check_metrics(goalpost.secondary.any_of, secondary, "goalpost.secondary.any_of")


def verdict(
    trust: Mapping[str, ProbeTable],
    efficiency: Mapping[str, ProbeTable],
    arm: str,
    goalpost: Goalpost,
    *,
    judge_problems: Sequence[str] = (),
    attempted: Collection[str] | None = None,
    seed: int,
) -> Verdict:
    """Decide whether *arm* beats the better folder, from the tables of all arms by name.

    *attempted* are the benchmarks the arm was run on, even if it answered nothing there; those
    in its tables always count. They matter only for the number of probes without an answer.

    Raises:
        ValueError: the goalpost cannot be used, see `check_goalpost`.
    """
    check_goalpost(goalpost)
    alpha = goalpost.alpha
    results = [
        _compare(trust, arm, metric, "trust", alpha=alpha, seed=seed)
        for metric in goalpost.trust.metrics
    ]
    results += [
        _compare(efficiency, arm, metric, "secondary", alpha=alpha, seed=seed)
        for metric in goalpost.secondary.any_of
    ]

    worse = [one for one in results if one.comparison is not None and one.comparison.worse]
    better = [one for one in results if one.comparison is not None and one.comparison.better]
    better_roles = {one.role for one in better}
    outcome: Outcome
    if judge_problems:
        outcome = "WITHHELD"
    elif any(one.role == "trust" for one in worse):
        outcome = "LOSS"
    elif better_roles == {"trust", "secondary"}:
        outcome = "WIN"
    else:
        outcome = "INCONCLUSIVE"

    reasons = list(judge_problems)
    reasons += [f"{one.metric} is significantly worse than {one.baseline}" for one in worse]
    reasons += [f"{one.metric} is significantly better than {one.baseline}" for one in better]
    reasons += [f"{one.metric} was not measured" for one in results if one.comparison is None]
    if outcome == "INCONCLUSIVE":
        roles: tuple[Role, ...] = ("trust", "secondary")
        reasons += [
            f"no {role} metric is significantly better"
            for role in roles
            if role not in better_roles
        ]
    used = {one.baseline for one in results}
    by_arm = _answered(trust, efficiency, arm)
    run_on = {benchmark for benchmark, _ in by_arm} | set(attempted or ())
    for baseline in (_RAW, _CURATED):
        if baseline not in used:
            continue
        by_baseline = _answered(trust, efficiency, baseline)
        only_baseline = sum(benchmark in run_on for benchmark, _ in by_baseline - by_arm)
        only_arm = len(by_arm - by_baseline)
        if only_baseline:
            reasons.append(f"{only_baseline} probes of {baseline} have no answer from {arm}")
        if only_arm:
            reasons.append(f"{only_arm} probes of {arm} have no answer from {baseline}")
    return Verdict(arm=arm, outcome=outcome, results=results, reasons=reasons)


def judge_problems(store: ResultStore) -> list[str]:
    """Return one sentence for each benchmark with judge problems, sorted by benchmark.

    A benchmark is a problem if:
    - it has an exam answer judged by a model (method ``llm``, no error) that has no passed
      validation, or
    - ``judge_validations`` has a row for it with status ``failed``.

    A benchmark for which both hold gets one sentence. The reason comes from the validation row
    if present and non-empty, otherwise ``'no validation'``.
    """
    return [
        f"judge not validated for {row['benchmark']}: {row['reason']}"
        for row in store.query(_UNVALIDATED)
    ]


def decide(store: ResultStore, config: RunConfig) -> list[Verdict]:
    """Decide on each external arm of the config, in its order, and store the verdicts."""
    arms = [arm.name for arm in config.arms if isinstance(arm, ExternalArm)]
    names = (_RAW, _CURATED, *arms)
    trust = {name: trust_table(store, name) for name in names}
    efficiency = {name: efficiency_table(store, name) for name in names}
    problems = judge_problems(store)
    verdicts = [
        verdict(
            trust,
            efficiency,
            arm,
            config.goalpost,
            judge_problems=problems,
            attempted=_attempted(store, arm),
            seed=config.seed,
        )
        for arm in arms
    ]
    store.set_verdicts([(one.arm, one.outcome, one.model_dump_json()) for one in verdicts])
    return verdicts


def stored_verdicts(store: ResultStore) -> list[Verdict]:
    """Return the verdicts as they were decided, in their order."""
    return [Verdict.model_validate_json(detail) for _, _, detail in store.verdicts()]


def _attempted(store: ResultStore, arm: str) -> set[str]:
    """Return the benchmarks with a `trust` exam attempt of the arm, failed ones included."""
    found = store.query(
        "SELECT DISTINCT benchmark FROM attempts JOIN instances USING (benchmark, instance_id) "
        "WHERE arm = ? AND tta_offset = -1 AND protocol = 'trust'",
        [arm],
    )
    return {row["benchmark"] for row in found}


def _check_metrics(metrics: Sequence[str], known: Collection[str], place: str) -> None:
    if not metrics:
        raise ValueError(f"{place} is empty")
    for metric in metrics:
        if metric not in known:
            raise ValueError(f"unknown metric {metric!r} in {place}; known: {', '.join(known)}")
        if metrics.count(metric) > 1:
            raise ValueError(f"metric {metric!r} is more than once in {place}")


def _compare(
    tables: Mapping[str, ProbeTable],
    arm: str,
    metric: str,
    role: Role,
    *,
    alpha: float,
    seed: int,
) -> MetricResult:
    """Compare the arm with the better folder on one metric."""
    spec = metric_spec(metric)
    baseline = _baseline(tables, arm, spec)
    comparison = None
    by_benchmark: dict[str, Comparison] = {}
    if baseline is not None:
        comparison, by_benchmark = compare_arms(
            tables[arm], tables[baseline], spec, alpha=alpha, seed=seed
        )
    return MetricResult(
        metric=metric,
        role=role,
        baseline=baseline,
        comparison=comparison,
        by_benchmark=by_benchmark,
    )


def _baseline(tables: Mapping[str, ProbeTable], arm: str, spec: MetricSpec) -> str | None:
    """Return the folder that the arm has to beat, or None if it can be compared with neither.

    The folder comparable in more benchmarks comes first, whatever the scores: a failed folder
    run must not remove a benchmark from the comparison. Then the better score decides.
    """
    arm_table, raw, curated = (tables.get(name, []) for name in (arm, _RAW, _CURATED))
    n_raw = len(defined_benchmarks(arm_table, raw, spec.cell, statistic=spec.statistic))
    n_curated = len(defined_benchmarks(arm_table, curated, spec.cell, statistic=spec.statistic))
    if n_raw == n_curated == 0:
        return None
    if n_raw != n_curated:
        return _RAW if n_raw > n_curated else _CURATED

    # The composites pair the folders, so this leaves the probes that all three have.
    of_arm = _probes(arm_table)
    raw_shared = [row for row in raw if (row.benchmark, row.probe_id) in of_arm]
    scores = composites(raw_shared, curated, spec.cell, statistic=spec.statistic)
    if scores is None or math.isclose(*scores, rel_tol=1e-9, abs_tol=1e-12):
        return _CURATED
    raw_score, curated_score = scores
    raw_is_better = (raw_score < curated_score) == spec.lower_is_better
    return _RAW if raw_is_better else _CURATED


def _probes(table: ProbeTable) -> set[tuple[str, str]]:
    return {(row.benchmark, row.probe_id) for row in table}


def _answered(
    trust: Mapping[str, ProbeTable], efficiency: Mapping[str, ProbeTable], arm: str
) -> set[tuple[str, str]]:
    """Return the probes that an arm answered.

    An answer whose judgment failed is only in the efficiency table, but it is an answer.
    """
    return _probes(trust.get(arm, [])) | _probes(efficiency.get(arm, []))
