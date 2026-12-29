"""Tests for memh.timing: how long a run takes, from a table and then from what was measured."""

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import memh.plan  # noqa: F401  (registers the benchmarks, of which some are environments)
from memh.config import RunConfig
from memh.schema import Answer, Judgment, Probe
from memh.sizes import SIZE_NAMES, SIZED, Size
from memh.store import Attempt, Internalization, ModelCallRow, ResultStore, RunMeta, UnitKey
from memh.timing import TIMINGS_NAME, Parts, Rates, Timings, duration

AGENT, OTHER = "agent-model", "other-model"
CURATED, RAW = "folder-curated", "folder-raw"


def assert_rates(found: Rates, read: float, answer: float, judge: float) -> None:
    assert (found.read, found.answer, found.judge) == pytest.approx((read, answer, judge))


def assert_parts(found: Parts, read: float, answer: float, judge: float) -> None:
    assert (found.read, found.answer, found.judge) == pytest.approx((read, answer, judge))
    assert found.total == pytest.approx(read + answer + judge)


def measured(
    size: str | None,
    read: tuple[float, int] = (0, 0),
    answer: tuple[float, int] = (0, 0),
    judge: tuple[float, int] = (0, 0),
) -> dict[str, Any]:
    """What one run measured on one benchmark, as the file holds it."""
    return {"size": size, "read": list(read), "answer": list(answer), "judge": list(judge)}


def write_timings(runs_root: Path, *runs: tuple[str, Mapping[str, dict[str, Any]]]) -> Timings:
    """Write the file of runs, each an agent model and its benchmarks, and load it."""
    content = {
        "version": 1,
        "runs": {
            f"run-{number}": {"agent": agent, "benchmarks": dict(benchmarks)}
            for number, (agent, benchmarks) in enumerate(runs)
        },
    }
    (runs_root / TIMINGS_NAME).write_text(json.dumps(content), encoding="utf-8")
    return Timings.load(runs_root)


def stored(runs_root: Path) -> dict[str, Any]:
    found = json.loads((runs_root / TIMINGS_NAME).read_text(encoding="utf-8"))
    assert isinstance(found, dict)
    return found


def estimate(
    timings: Timings,
    sizes: Mapping[str, Size],
    *,
    agent: str | None = None,
    arms: int = 2,
    readers: int = 1,
    repeats: int = 1,
    judged: bool = True,
    checks: int = 20,
) -> dict[str, Parts]:
    return timings.estimate(
        sizes,
        agent=agent,
        arms=arms,
        readers=readers,
        repeats=repeats,
        judged=judged,
        checks=checks,
    )


# Parts


def test_the_total_of_parts_is_their_sum() -> None:
    assert Parts().total == 0
    assert Parts(1.5, 2, 4).total == 7.5
    assert Parts(judge=3).total == 3


# The table


@pytest.mark.parametrize(
    ("benchmark", "read", "answer"),
    [
        ("longmemeval", 29, 15.5),
        ("locomo", 15, 15.5),
        ("memconflict", 23, 15.5),
        ("triggerbench", 5, 13),
        ("beam", 41, 15.5),
        ("evermembench", 25, 15.5),
        ("hipporag", 4, 15.5),
        ("custom", 15, 15.5),  # not in the table
        ("something-new", 15, 15.5),  # not in the table either
    ],
)
def test_without_measurements_the_table_says_the_rates(
    tmp_path: Path, benchmark: str, read: float, answer: float
) -> None:
    timings = Timings.load(tmp_path)

    for size in (*SIZE_NAMES, None):
        assert_rates(timings.rates(benchmark, size, AGENT), read, answer, 4.5)
        assert_rates(timings.rates(benchmark, size, None), read, answer, 4.5)


@pytest.mark.parametrize(
    ("benchmark", "size", "seconds", "questions", "shares"),
    [
        # memtrack: 0.55, 0.42 and 0.03 of the time for one arm, by question
        ("memtrack", "small", 870, 12, (0.55, 0.42, 0.03)),  # 39.875, 30.45, 2.175
        ("memtrack", "medium", 1680, 21, (0.55, 0.42, 0.03)),  # 44, 33.6, 2.4
        ("memtrack", "large", 4800, 40, (0.55, 0.42, 0.03)),  # 66, 50.4, 3.6
        ("memtrack", "full", 25470, 125, (0.55, 0.42, 0.03)),  # 112.068, 85.5792, 6.1128
        ("pmbench", "small", 810, 14, (0.57, 0.43, 0)),  # 32.98, 24.88, 0
        ("pmbench", "medium", 1590, 28, (0.57, 0.43, 0)),  # 32.37, 24.42, 0
        ("pmbench", "large", 4800, 84, (0.57, 0.43, 0)),  # 32.57, 24.57, 0
        ("pmbench", "full", 8400, 147, (0.57, 0.43, 0)),  # 32.57, 24.57, 0
    ],
)
def test_environments_have_their_rates_by_size(
    tmp_path: Path,
    benchmark: str,
    size: Size,
    seconds: int,
    questions: int,
    shares: tuple[float, float, float],
) -> None:
    timings = Timings.load(tmp_path)
    read, answer, judge = (share * seconds / questions for share in shares)

    assert SIZED[benchmark].plans[size].questions == questions
    assert_rates(timings.rates(benchmark, size, AGENT), read, answer, judge)


def test_an_environment_without_a_size_has_the_rates_of_small(tmp_path: Path) -> None:
    timings = Timings.load(tmp_path)

    # 0.55 x 870 / 12, 0.42 x 870 / 12, 0.03 x 870 / 12
    assert_rates(timings.rates("memtrack", None, AGENT), 39.875, 30.45, 2.175)
    # 0.57 x 810 / 14 = 461.7 / 14, 0.43 x 810 / 14 = 348.3 / 14
    assert_rates(timings.rates("pmbench", None, None), 461.7 / 14, 348.3 / 14, 0)


def test_the_module_knows_the_environments_by_itself(tmp_path: Path) -> None:
    """Also in a process that has not imported the runner or the benchmarks."""
    code = (
        "import sys; from pathlib import Path; from memh.timing import Timings; "
        "print(Timings.load(Path(sys.argv[1])).rates('memtrack', 'small', None).read)"
    )

    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=30
    )

    assert done.returncode == 0, done.stderr
    assert float(done.stdout) == pytest.approx(39.875)


# The order of the rates


def test_the_rates_are_sums_of_seconds_over_sums_of_counts(tmp_path: Path) -> None:
    timings = write_timings(
        tmp_path,
        (AGENT, {"longmemeval": measured("small", (200, 10), (60, 2), (7, 1))}),
        (AGENT, {"longmemeval": measured("small", (900, 30), (40, 8), (13, 9))}),
    )

    # read 1100 / 40 (the mean of the two rates would be 25), answer 100 / 10, judge 20 / 10
    assert_rates(timings.rates("longmemeval", "small", AGENT), 27.5, 10, 2)


def test_each_number_takes_the_first_measurement_there_is_for_it(tmp_path: Path) -> None:
    timings = write_timings(
        tmp_path,
        (AGENT, {"longmemeval": measured("small", (200, 10), (60, 2))}),
        (AGENT, {"longmemeval": measured("large", (1000, 10), (0, 0), (80, 10))}),
        (AGENT, {"longmemeval": measured("full", (900, 30), (900, 18))}),
        (AGENT, {"locomo": measured("medium", (7000, 1), (7000, 1), (7000, 1))}),
        (OTHER, {"longmemeval": measured("medium", (5000, 1), (5000, 1), (5000, 1))}),
    )

    # small: read and answer of the same size; no labels there, so judge of any size: 80 / 10
    assert_rates(timings.rates("longmemeval", "small", AGENT), 20, 30, 8)
    # large: read and judge of the same size; answer of any size: (60 + 900) / (2 + 18)
    assert_rates(timings.rates("longmemeval", "large", AGENT), 100, 48, 8)
    # medium: nothing of this size with this model, so of any size:
    # read (200 + 1000 + 900) / (10 + 10 + 30), answer 960 / 20, judge 80 / 10
    assert_rates(timings.rates("longmemeval", "medium", AGENT), 42, 48, 8)
    # the other model has only its own
    assert_rates(timings.rates("longmemeval", "medium", OTHER), 5000, 5000, 5000)
    assert_rates(timings.rates("longmemeval", "small", OTHER), 5000, 5000, 5000)
    # what is measured nowhere comes from the table
    assert_rates(timings.rates("beam", "small", AGENT), 41, 15.5, 4.5)
    assert_rates(timings.rates("locomo", "small", OTHER), 15, 15.5, 4.5)
    assert_rates(timings.rates("longmemeval", "small", "unseen-model"), 29, 15.5, 4.5)
    assert_rates(timings.rates("longmemeval", "small", None), 29, 15.5, 4.5)


def test_a_number_measured_for_no_size_of_a_benchmark_comes_from_the_table(
    tmp_path: Path,
) -> None:
    timings = write_timings(tmp_path, (AGENT, {"triggerbench": measured("small", answer=(70, 10))}))

    assert_rates(timings.rates("triggerbench", "small", AGENT), 5, 7, 4.5)
    assert_rates(timings.rates("triggerbench", "large", AGENT), 5, 7, 4.5)


def test_a_run_without_a_size_counts_for_other_sizes_of_a_question_benchmark(
    tmp_path: Path,
) -> None:
    timings = write_timings(tmp_path, (AGENT, {"locomo": measured(None, (30, 10), (20, 4))}))

    assert_rates(timings.rates("locomo", "medium", AGENT), 3, 5, 4.5)


def test_an_environment_takes_no_measurement_of_another_size(tmp_path: Path) -> None:
    timings = write_timings(
        tmp_path,
        (AGENT, {"memtrack": measured("small", (100, 10), (300, 10), (0, 0))}),
        (AGENT, {"pmbench": measured("large", (50, 10), (70, 10))}),
    )

    # judge of small is not measured: 0.03 x 870 / 12
    assert_rates(timings.rates("memtrack", "small", AGENT), 10, 30, 2.175)
    assert_rates(timings.rates("memtrack", "medium", AGENT), 44, 33.6, 2.4)
    assert_rates(timings.rates("pmbench", "large", AGENT), 5, 7, 0)
    assert_rates(timings.rates("pmbench", "small", AGENT), 461.7 / 14, 348.3 / 14, 0)


# Estimates


def test_the_estimate_of_a_question_benchmark(tmp_path: Path) -> None:
    timings = Timings.load(tmp_path)

    found = estimate(timings, {"longmemeval": "small"})

    # read 49 sources x 1 reader x 29; answer 7 x 2 arms x 15.5;
    # judge 7 x 2 x 4.5 + 12 x 20 checks = 63 + 240
    assert list(found) == ["longmemeval"]
    assert_parts(found["longmemeval"], 1421, 217, 303)


def test_arms_and_repeats_change_the_time_of_the_answers_and_readers_that_of_reading(
    tmp_path: Path,
) -> None:
    timings = Timings.load(tmp_path)

    found = estimate(timings, {"locomo": "medium", "beam": "large"}, arms=3, readers=2, repeats=3)

    assert set(found) == {"locomo", "beam"}
    # locomo medium, 109 sources and 40 questions: 109 x 2 x 15; 40 x 9 x 15.5;
    # 40 x 9 x 4.5 + 240 = 1620 + 240. Repeats do not read again.
    assert_parts(found["locomo"], 3270, 5580, 1860)
    # beam large, 176 and 100: 176 x 2 x 41; 100 x 9 x 15.5; 100 x 9 x 4.5 + 240
    assert_parts(found["beam"], 14432, 13950, 4290)


def test_without_a_reader_nothing_is_read_and_the_checks_are_as_given(tmp_path: Path) -> None:
    timings = Timings.load(tmp_path)

    found = estimate(timings, {"hipporag": "medium"}, arms=1, readers=0, checks=200)

    # 48 questions: 48 x 15.5; 48 x 4.5 + 12 x 200 = 216 + 2400
    assert_parts(found["hipporag"], 0, 744, 2616)


def test_without_a_judge_there_is_no_judging_and_no_check(tmp_path: Path) -> None:
    timings = Timings.load(tmp_path)

    found = estimate(
        timings, {"triggerbench": "small", "memtrack": "small"}, judged=False, checks=200
    )

    # triggerbench: 21 x 5; 39 x 2 x 13
    assert_parts(found["triggerbench"], 105, 1014, 0)
    # memtrack: 12 x 2 x 39.875; 12 x 2 x 30.45
    assert_parts(found["memtrack"], 957, 730.8, 0)


def test_an_environment_reads_in_every_arm_and_repeat(tmp_path: Path) -> None:
    timings = Timings.load(tmp_path)

    found = estimate(
        timings, {"memtrack": "medium", "pmbench": "large"}, arms=3, readers=1, repeats=3
    )
    no_reader = estimate(timings, {"memtrack": "medium"}, arms=3, readers=0, repeats=3, checks=200)

    # memtrack medium: 21 x 9 = 189 units: x 44; x 33.6; x 2.4 = 453.6, and 240 for the check
    assert_parts(found["memtrack"], 8316, 6350.4, 693.6)
    # pmbench large: 9 x (0.57 x 4800 = 2736); 9 x (0.43 x 4800 = 2064); never judged
    assert_parts(found["pmbench"], 24624, 18576, 0)
    assert_parts(no_reader["memtrack"], 8316, 6350.4, 453.6 + 2400)


def test_own_suites_have_no_numbers(tmp_path: Path) -> None:
    timings = Timings.load(tmp_path)

    found = estimate(timings, {"custom": "large"}, arms=4, readers=3, repeats=3, checks=200)

    assert_parts(found["custom"], 0, 0, 0)


def test_the_estimate_uses_the_measured_rates_of_the_model_and_size(tmp_path: Path) -> None:
    timings = write_timings(
        tmp_path,
        (
            AGENT,
            {
                "longmemeval": measured("small", (1000, 10), (200, 10), (100, 10)),
                "memtrack": measured("small", (100, 10), (300, 10), (20, 10)),
                "pmbench": measured("small", (100, 10), (300, 10), (20, 10)),
            },
        ),
    )
    sizes: dict[str, Size] = {"longmemeval": "small", "memtrack": "small", "pmbench": "small"}

    found = estimate(timings, sizes, agent=AGENT, arms=2, readers=1, repeats=2)
    other = estimate(timings, sizes, agent=OTHER, arms=2, readers=1, repeats=2)

    # 49 x 100; 7 x 4 x 20; 7 x 4 x 10 + 240
    assert_parts(found["longmemeval"], 4900, 560, 520)
    # 12 x 4 = 48 units: x 10; x 30; x 2 + 240
    assert_parts(found["memtrack"], 480, 1440, 336)
    # 14 x 4 = 56 units; PM-Bench is not judged, whatever was measured
    assert_parts(found["pmbench"], 560, 1680, 0)
    # 49 x 29; 28 x 15.5; 28 x 4.5 + 240
    assert_parts(other["longmemeval"], 1421, 434, 366)


# Recording a run


def config(
    agent: str = AGENT,
    concurrency: int = 2,
    benchmarks: dict[str, dict[str, Any]] | None = None,
) -> RunConfig:
    endpoint = {"base_url": "http://model.invalid/v1"}
    return RunConfig.model_validate(
        {
            "run_name": "timed",
            "models": {
                "agent": endpoint | {"model": agent},
                "judge": endpoint | {"model": "judge-model"},
            },
            "arms": [
                {"type": "folder", "variant": "curated"},
                {"type": "folder", "variant": "raw"},
            ],
            "benchmarks": benchmarks
            or {
                "longmemeval": {"size": "small"},
                "memtrack": {"size": "medium"},
                "locomo": {},
            },
            "repeats": 2,
            "concurrency": concurrency,
        }
    )


def probe(instance: str, probe_id: str) -> Probe:
    return Probe(
        probe_id=probe_id,
        instance_id=instance,
        question="Which day?",
        gold_answers=["Monday"],
        answer_kind="short",
        category="single",
        trust_tags=[],
    )


def add_attempt(
    store: ResultStore,
    benchmark: str,
    instance: str,
    probe_id: str,
    arm: str = CURATED,
    *,
    wall_ms: float,
    repeat: int = 0,
    tta_offset: int = -1,
    error: str | None = None,
) -> UnitKey:
    attempt = Attempt(
        probe_id=probe_id,
        instance_id=instance,
        benchmark=benchmark,
        arm=arm,
        repeat=repeat,
        tta_offset=tta_offset,
        seed=1,
        answer=None if error else Answer(status="answered", answer="Monday", confidence=0.5),
        wall_ms=wall_ms,
        error=error,
    )
    store.add_attempt(attempt)
    return attempt.key()


def judge(
    store: ResultStore, key: UnitKey, latencies: Sequence[float], *, method: str = "llm"
) -> None:
    """Store a label, or with the method `failed` an error, after calls of these latencies."""
    calls = [
        ModelCallRow(
            phase="judge",
            step=step,
            model="judge-model",
            prompt_sha256="x",
            tokens_in=10,
            tokens_out=1,
            latency_ms=latency,
            finish_reason="stop",
            usage_estimated=False,
        )
        for step, latency in enumerate(latencies, 1)
    ]
    if method == "failed":
        store.add_judgment(key, "judge-model", None, "no valid reply", calls)
        return
    judgment = Judgment.model_validate({"label": "correct", "rationale": "it is", "method": method})
    store.add_judgment(key, "judge-model", judgment, model_calls=calls)


def add_reading(
    store: ResultStore,
    benchmark: str,
    instance: str,
    arm: str,
    position: int,
    *,
    tokens_in: int,
    wall_ms: float,
    quiesce_ms: float,
) -> None:
    store.add_internalization(
        Internalization(
            benchmark=benchmark,
            instance_id=instance,
            arm=arm,
            position=position,
            tokens_in=tokens_in,
            wall_ms=wall_ms,
            quiesce_ms=quiesce_ms,
            pending=0,
            snapshot_path="",
        )
    )


def begin(store: ResultStore, run_id: str, settings: RunConfig) -> None:
    meta = RunMeta(run_id=run_id, created_at=datetime(2026, 1, 2, tzinfo=UTC), harness_version="0")
    store.begin_run(settings, meta)


def fill_questions(store: ResultStore) -> None:
    """Two instances of longmemeval with 3 and 2 sources, on an arm that reads and one that not."""
    for instance, probes, sources in (("i1", ["p1"], 3), ("i2", ["p2", "p3"], 2)):
        store.add_instance(
            "longmemeval",
            instance,
            [probe(instance, one) for one in probes],
            {f"s{number}": f"d{number}" for number in range(sources)},
        )
    # The curating arm read at two positions of i1 and one of i2: 4 + 6 + 2 = 12 s.
    add_reading(
        store, "longmemeval", "i1", CURATED, 0, tokens_in=100, wall_ms=3000, quiesce_ms=1000
    )
    add_reading(store, "longmemeval", "i1", CURATED, 2, tokens_in=50, wall_ms=5000, quiesce_ms=1000)
    add_reading(store, "longmemeval", "i2", CURATED, 1, tokens_in=10, wall_ms=1500, quiesce_ms=500)
    # The raw arm only had the sources written.
    add_reading(store, "longmemeval", "i1", RAW, 2, tokens_in=0, wall_ms=90_000, quiesce_ms=9000)
    add_reading(store, "longmemeval", "i2", RAW, 1, tokens_in=0, wall_ms=70_000, quiesce_ms=7000)

    # Answers without an error: 8 + 4 + 6 + 2 = 20 s.
    first = add_attempt(store, "longmemeval", "i1", "p1", wall_ms=8000)
    second = add_attempt(store, "longmemeval", "i1", "p1", RAW, wall_ms=4000)
    third = add_attempt(store, "longmemeval", "i2", "p2", wall_ms=6000)
    fourth = add_attempt(store, "longmemeval", "i2", "p3", wall_ms=2000)
    add_attempt(store, "longmemeval", "i2", "p2", RAW, wall_ms=500_000, error="timed out")
    late = add_attempt(store, "longmemeval", "i1", "p1", wall_ms=900_000, tta_offset=10)

    # Three answers have a label, two of a model and one by rule; their calls took 3 + 1 + 2 = 6 s.
    # The fourth judgment failed, so neither its answer nor its call counts.
    judge(store, first, [3000, 1000])
    judge(store, second, [], method="rule")
    judge(store, third, [2000])
    judge(store, fourth, [1000], method="failed")
    judge(store, late, [400_000])


def fill_environment(store: ResultStore) -> None:
    """One instance of memtrack with 3 units: 2 repeats of an arm with reading steps, 1 without."""
    store.add_instance("memtrack", "m1", [probe("m1", f"u{number}") for number in range(3)], {})
    # An environment has one row of each repeat, at the position of its number.
    add_reading(store, "memtrack", "m1", CURATED, 0, tokens_in=100, wall_ms=4000, quiesce_ms=2000)
    add_reading(store, "memtrack", "m1", CURATED, 1, tokens_in=100, wall_ms=6000, quiesce_ms=0)
    add_reading(store, "memtrack", "m1", RAW, 0, tokens_in=0, wall_ms=9000, quiesce_ms=5000)
    add_attempt(store, "memtrack", "m1", "u0", wall_ms=10_000)
    add_attempt(store, "memtrack", "m1", "u1", wall_ms=30_000, repeat=1)


def fill_unread(store: ResultStore) -> None:
    """One instance of locomo, without a size, on an arm that does not read."""
    store.add_instance("locomo", "c1", [probe("c1", "q1")], {"a": "1", "b": "2"})
    add_reading(store, "locomo", "c1", RAW, 1, tokens_in=0, wall_ms=800, quiesce_ms=200)
    add_attempt(store, "locomo", "c1", "q1", RAW, wall_ms=1000)


def assert_measured(
    found: dict[str, Any],
    size: str | None,
    read: tuple[float, int],
    answer: tuple[float, int],
    judged: tuple[float, int],
) -> None:
    assert set(found) == {"size", "read", "answer", "judge"}
    assert found["size"] == size
    for part, expected in (("read", read), ("answer", answer), ("judge", judged)):
        assert found[part] == pytest.approx(list(expected)), part


def record(runs_root: Path, run_id: str, settings: RunConfig, *fills: Any) -> Timings:
    with ResultStore(runs_root / run_id) as store:
        begin(store, run_id, settings)
        for fill in fills:
            fill(store)
        timings = Timings.load(runs_root)
        timings.record(store)
    return timings


def test_record_stores_the_sums_of_a_run(tmp_path: Path) -> None:
    record(tmp_path, "run-a", config(), fill_questions, fill_environment, fill_unread)

    content = stored(tmp_path)
    assert set(content) == {"version", "runs"}
    assert content["version"] == 1
    assert list(content["runs"]) == ["run-a"]
    run = content["runs"]["run-a"]
    assert set(run) == {"agent", "benchmarks"}
    assert run["agent"] == AGENT
    found = run["benchmarks"]
    assert set(found) == {"longmemeval", "memtrack", "locomo"}
    # All seconds are halved, for a concurrency of 2. Sources read: 3 + 2.
    assert_measured(found["longmemeval"], "small", (6, 5), (10, 4), (3, 3))
    # (6 + 6 + 14) / 2 for 3 units in each of the 3 rows, also the one without reading tokens
    assert_measured(found["memtrack"], "medium", (13, 9), (20, 2), (0, 0))
    assert_measured(found["locomo"], None, (0, 0), (0.5, 1), (0, 0))


def test_the_seconds_are_divided_by_the_concurrency_of_the_run(tmp_path: Path) -> None:
    record(tmp_path, "run-a", config(concurrency=5), fill_questions)

    found = stored(tmp_path)["runs"]["run-a"]["benchmarks"]["longmemeval"]
    # 12 s, 20 s and 6 s, by 5
    assert_measured(found, "small", (2.4, 5), (4, 4), (1.2, 3))


def test_what_is_recorded_gives_the_rates_at_once_and_after_loading(tmp_path: Path) -> None:
    timings = record(tmp_path, "run-a", config(), fill_questions, fill_environment)

    for found in (timings, Timings.load(tmp_path)):
        # 6 / 5, 10 / 4, 3 / 3
        assert_rates(found.rates("longmemeval", "small", AGENT), 1.2, 2.5, 1)
        # 13 / 9, 20 / 2, and the table for the judge: 0.03 x 1680 / 21
        assert_rates(found.rates("memtrack", "medium", AGENT), 13 / 9, 10, 2.4)
        assert_rates(found.rates("longmemeval", "small", OTHER), 29, 15.5, 4.5)


def test_recording_a_run_again_replaces_its_numbers(tmp_path: Path) -> None:
    with ResultStore(tmp_path / "run-a") as store:
        begin(store, "run-a", config(benchmarks={"longmemeval": {"size": "small"}}))
        fill_questions(store)
        timings = Timings.load(tmp_path)
        timings.record(store)
        once = stored(tmp_path)
        timings.record(store)
        assert stored(tmp_path) == once
        Timings.load(tmp_path).record(store)
        assert stored(tmp_path) == once

        # The run was resumed and answered one more question, in 6 s.
        add_attempt(store, "longmemeval", "i2", "p3", RAW, wall_ms=6000)
        Timings.load(tmp_path).record(store)

    assert list(stored(tmp_path)["runs"]) == ["run-a"]
    found = stored(tmp_path)["runs"]["run-a"]["benchmarks"]["longmemeval"]
    assert_measured(found, "small", (6, 5), (13, 5), (3, 3))


def test_recording_keeps_the_other_runs(tmp_path: Path) -> None:
    record(tmp_path, "run-a", config(), fill_questions)
    record(tmp_path, "run-b", config(agent=OTHER, concurrency=1), fill_questions)

    runs = stored(tmp_path)["runs"]
    assert set(runs) == {"run-a", "run-b"}
    assert runs["run-a"]["agent"] == AGENT
    assert runs["run-b"]["agent"] == OTHER
    assert_measured(runs["run-b"]["benchmarks"]["longmemeval"], "small", (12, 5), (20, 4), (6, 3))
    timings = Timings.load(tmp_path)
    assert_rates(timings.rates("longmemeval", "small", AGENT), 1.2, 2.5, 1)
    assert_rates(timings.rates("longmemeval", "small", OTHER), 2.4, 5, 2)


def fill_scored_environment(store: ResultStore) -> None:
    """PM-Bench as small has it: 2 weeks of 7 days on 2 arms, every step part of a unit."""
    for week in ("w1", "w2"):
        days = [f"{week}-{number}" for number in range(7)]
        store.add_instance("pmbench", week, [probe(week, day) for day in days], {})
        for arm in (CURATED, RAW):
            add_reading(store, "pmbench", week, arm, 0, tokens_in=0, wall_ms=0, quiesce_ms=0)
            for day in days:
                add_attempt(store, "pmbench", week, day, arm, wall_ms=20_000)


def test_an_environment_without_reading_tokens_is_estimated_at_what_it_took(
    tmp_path: Path,
) -> None:
    settings = config(concurrency=1, benchmarks={"pmbench": {"size": "small"}})

    timings = record(tmp_path, "run-a", settings, fill_scored_environment)
    found = estimate(timings, {"pmbench": "small"}, agent=AGENT)

    # 7 units in each of 4 rows; no seconds for them is a measurement, not a reason for the table
    measured_of_run = stored(tmp_path)["runs"]["run-a"]["benchmarks"]["pmbench"]
    assert_measured(measured_of_run, "small", (0, 28), (560, 28), (0, 0))
    # 28 answers of 20 s
    assert_parts(found["pmbench"], 0, 560, 0)


def fill_judged_partly_by_rule(store: ResultStore, by_model: int) -> None:
    """longmemeval as small has it, 7 questions on 2 arms: a model labels the first `by_model`."""
    probes = [f"p{number}" for number in range(7)]
    store.add_instance("longmemeval", "i1", [probe("i1", one) for one in probes], {})
    keys = [
        add_attempt(store, "longmemeval", "i1", one, arm, wall_ms=1000)
        for arm in (CURATED, RAW)
        for one in probes
    ]
    for number, key in enumerate(keys):
        if number < by_model:
            judge(store, key, [4000])
        else:
            judge(store, key, [], method="rule")


@pytest.mark.parametrize("by_model", [7, 0], ids=["half by rule", "all by rule"])
def test_labels_by_rule_count_so_that_judging_is_estimated_at_what_it_took(
    tmp_path: Path, by_model: int
) -> None:
    settings = config(concurrency=1, benchmarks={"longmemeval": {"size": "small"}})

    timings = record(
        tmp_path, "run-a", settings, lambda store: fill_judged_partly_by_rule(store, by_model)
    )
    found = estimate(timings, {"longmemeval": "small"}, agent=AGENT, checks=20)

    # 14 labels; the model took 4 s for each of its own, and the check takes 12 x 20 = 240 s
    measured_of_run = stored(tmp_path)["runs"]["run-a"]["benchmarks"]["longmemeval"]
    assert measured_of_run["judge"] == pytest.approx([4 * by_model, 14])
    assert found["longmemeval"].judge == pytest.approx(4 * by_model + 240)


BROKEN = {
    "empty": b"",
    "cut off": b'{"version": 1, "runs": {',
    "not text": b"\xff\xfe\x00\x81",
    "a list": b"[1, 2]",
    "null": b"null",
    "no version": b'{"runs": {}}',
    "another version": (
        b'{"version": 2, "runs": {"r": {"agent": "agent-model", "benchmarks": {"longmemeval": '
        b'{"size": "small", "read": [1, 1], "answer": [1, 1], "judge": [1, 1]}}}}}'
    ),
    "no runs": b'{"version": 1}',
    "runs are no object": b'{"version": 1, "runs": [1]}',
    "a run is no object": b'{"version": 1, "runs": {"r": 5}}',
}


@pytest.mark.parametrize("content", BROKEN.values(), ids=BROKEN)
def test_a_broken_file_counts_as_empty_and_is_replaced(tmp_path: Path, content: bytes) -> None:
    (tmp_path / TIMINGS_NAME).write_bytes(content)

    timings = Timings.load(tmp_path)
    assert_rates(timings.rates("longmemeval", "small", AGENT), 29, 15.5, 4.5)
    record(tmp_path, "run-a", config(), fill_questions)

    assert stored(tmp_path)["version"] == 1
    assert list(stored(tmp_path)["runs"]) == ["run-a"]


def test_a_file_that_cannot_be_read_counts_as_empty(tmp_path: Path) -> None:
    (tmp_path / TIMINGS_NAME).mkdir()

    for runs_root in (tmp_path, tmp_path / "not there"):
        timings = Timings.load(runs_root)

        assert_rates(timings.rates("beam", "small", AGENT), 41, 15.5, 4.5)


def test_a_broken_write_leaves_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record(tmp_path, "run-a", config(), fill_questions)
    before = (tmp_path / TIMINGS_NAME).read_bytes()

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    # The new file cannot be renamed into place.
    monkeypatch.setattr(os, "replace", broken)
    monkeypatch.setattr(os, "rename", broken)
    with pytest.raises(OSError, match="disk full"):
        record(tmp_path, "run-b", config(), fill_questions)

    assert (tmp_path / TIMINGS_NAME).read_bytes() == before


# Times for people


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "<1 min"),
        (1, "<1 min"),
        (59, "<1 min"),
        (60, "1 min"),
        (100, "2 min"),  # 1.67 min
        (1680, "28 min"),
        (1421, "24 min"),  # 23.68 min
        (3600, "60 min"),
        (5940, "99 min"),
        (6000, "1 h 40 min"),
        (7190, "2 h"),  # 119.8 min
        (7200, "2 h"),
        (15000, "4 h 10 min"),
        (15020, "4 h 10 min"),
        (71400, "19 h 50 min"),
        (72000, "20 h"),
        (74400, "21 h"),  # 20 h 40 min: no minutes from 20 h on
        (87000, "24 h"),  # 24 h 10 min
        (169200, "47 h"),
        (172800, "2 days"),
        (230000, "3 days"),  # 2.66 days
        (777600, "9 days"),
    ],
)
def test_a_duration_is_said_in_the_unit_that_fits(seconds: float, text: str) -> None:
    assert duration(seconds) == text
