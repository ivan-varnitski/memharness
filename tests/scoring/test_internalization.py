"""Tests for memh.scoring.internalization: what filling the memory of an arm took.

zulu-mem on alpha has two trust instances, a1 with the positions 4 and 9 and a2 with 0:

    row     in    out  wall_ms  quiesce_ms  pending  exhausted
    a1, 4   1000  100  1500     3000        7        1
    a1, 9   3000  300  2500     2000        2        2
    a2, 0   500   50   1000     4000        3        0

  agent 4500 in, 450 out; wall 5 s; waiting 9 s; longest wait of one row 4 s (a1 waits 5 s in
  all); exhausted 3; still pending 2 + 3 = 5, from the last position of each instance.

Background usage of the phase internalize (model: in, out, gpu_s):
    a1, 4: local-llm 10, 5, 2    embed-model 100000, 0, unknown
    a1, 9: local-llm 20, 5, 3
    a2, 0: local-llm 30, 10, 15  embed-model 300000, 0, unknown
  embed-model 400000 in; local-llm 60 in, 20 out, 20 GPU-seconds.

Prices: agent-model-x1 2 and 8 USD per 1M, embed-model 0.5 per 1M in, local-llm 0.001 per
GPU-second:
  agent 4500 * 2e-6 + 450 * 8e-6 = 0.009 + 0.0036 = 0.0126
  embed 400000 * 0.5e-6 = 0.2; local 20 * 0.001 = 0.02
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import memh.plan  # noqa: F401  (registers the adapters, as the CLI does)
from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models, RunConfig
from memh.models.prices import PriceTable
from memh.schema import Answer, Probe, UsageRecord
from memh.store import Attempt, Internalization, ResultStore, RunMeta, UnitRecord

ALPHA, BETA, NATIVE = "alpha-bench", "beta-bench", "native-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
AGENT, EMBED, LOCAL = "agent-model-x1", "embed-model", "local-llm"
PRICES = """
models:
  agent-model-x1: {input: 2.0, output: 8.0}
  embed-model: {input: 0.5, output: 0.0}
  local-llm: {gpu_s: 0.001}
"""


def usage(
    model: str, tokens_in: int, tokens_out: int, gpu_s: float | None = None, calls: int = 1
) -> UsageRecord:
    return UsageRecord(
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        calls=calls,
        wall_s=1.0,
        gpu_s=gpu_s,
    )


def instance(store: ResultStore, benchmark: str, name: str, protocol: str = "trust") -> None:
    probe = Probe(
        probe_id=f"{name}-p",
        instance_id=name,
        question="q?",
        gold_answers=["g"],
        answer_kind="short",
        category="single",
        trust_tags=[],
    )
    store.add_instance(benchmark, name, [probe], {}, protocol)  # type: ignore[arg-type]


def row(
    store: ResultStore,
    benchmark: str,
    name: str,
    arm: str,
    position: int,
    tokens: tuple[int, int] = (0, 0),
    *,
    wall_ms: float = 10,
    quiesce_ms: float = 0,
    pending: int = 0,
    exhausted: int = 0,
    background: Sequence[UsageRecord] = (),
    path: str | None = None,  # "" for the rows of an environment
) -> None:
    made = Internalization(
        benchmark=benchmark,
        instance_id=name,
        arm=arm,
        position=position,
        tokens_in=tokens[0],
        tokens_out=tokens[1],
        exhausted_sources=exhausted,
        wall_ms=wall_ms,
        quiesce_ms=quiesce_ms,
        pending=pending,
        snapshot_path=f"/nowhere/{name}/{arm}/{position}" if path is None else path,
    )
    store.add_internalization(made, background)


def attempt(benchmark: str, name: str, arm: str, offset: int = -1) -> Attempt:
    return Attempt(
        probe_id=f"{name}-p",
        instance_id=name,
        benchmark=benchmark,
        arm=arm,
        repeat=0,
        tta_offset=offset,
        seed=1,
        answer=Answer(status="answered", answer="a", confidence=0.5),
        tokens_in=123_456,
        tokens_out=7_890,
    )


def fill(store: ResultStore) -> None:
    instance(store, ALPHA, "a1")
    instance(store, ALPHA, "a2")
    instance(store, ALPHA, "an", "native")
    # The last position is stored first: the order of storing says nothing.
    row(
        store,
        ALPHA,
        "a1",
        ZULU,
        9,
        (3000, 300),
        wall_ms=2500,
        quiesce_ms=2000,
        pending=2,
        exhausted=2,
        background=[usage(LOCAL, 20, 5, 3.0)],
    )
    row(
        store,
        ALPHA,
        "a1",
        ZULU,
        4,
        (1000, 100),
        wall_ms=1500,
        quiesce_ms=3000,
        pending=7,
        exhausted=1,
        background=[usage(LOCAL, 10, 5, 2.0), usage(EMBED, 100_000, 0)],
    )
    row(
        store,
        ALPHA,
        "a2",
        ZULU,
        0,
        (500, 50),
        wall_ms=1000,
        quiesce_ms=4000,
        pending=3,
        background=[usage(LOCAL, 30, 10, 15.0), usage(EMBED, 300_000, 0)],
    )
    # A native instance receives the sources again: nothing of it counts.
    row(
        store,
        ALPHA,
        "an",
        ZULU,
        20,
        (999_999, 999_999),
        wall_ms=1e9,
        quiesce_ms=1e9,
        pending=50,
        exhausted=50,
        background=[usage(EMBED, 10_000_000, 10_000_000), usage("native-only-model", 5, 5)],
    )
    # Usage of other phases is not internalization.
    other = usage(EMBED, 5_000_000, 5_000_000)
    store.add_attempt(attempt(ALPHA, "a1", ZULU), usage=[other])
    store.add_attempt(attempt(ALPHA, "a1", ZULU, 10), usage=[other])
    store.add_units([UnitRecord(attempt(ALPHA, "a2", ZULU), {}, [], [], [other])])
    store.query(
        "INSERT INTO usage_background (benchmark, instance_id, arm, phase, model, tokens_in, "
        "tokens_out, calls, wall_s) VALUES (?, 'a2', ?, 'tta', ?, 777, 777, 1, 1.0)",
        [ALPHA, ZULU, EMBED],
    )
    # Another arm on the same instance.
    row(store, ALPHA, "a1", RAW, 9, (0, 0))
    # One gpu_s of two is unknown.
    instance(store, BETA, "b1")
    row(store, BETA, "b1", ZULU, 1, (100, 10), background=[usage(LOCAL, 5, 1, 4.0)])
    row(store, BETA, "b1", ZULU, 2, (0, 0), background=[usage(LOCAL, 6, 2)])
    row(store, BETA, "b1", RAW, 1, (1000, 100))
    # A benchmark in which only native instances were filled.
    instance(store, NATIVE, "nn", "native")
    row(store, NATIVE, "nn", ZULU, 1, (5, 5))


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    config = RunConfig(
        run_name="int",
        models=Models(agent=endpoint(AGENT), judge=endpoint("judge")),
        arms=[
            ExternalArm(type="external", name=ZULU, mcp="stdio:x", control="http://x.invalid"),
            FolderArm(type="folder", variant="raw"),
        ],
        benchmarks={BETA: {}, ALPHA: {}, NATIVE: {}},
    )
    created = datetime(2026, 3, 1, 12, tzinfo=UTC)
    with ResultStore(tmp_path / "run") as made:
        made.begin_run(config, RunMeta(run_id="r", created_at=created, harness_version="1"))
        fill(made)
        yield made


@pytest.fixture
def prices(tmp_path: Path) -> PriceTable:
    path = tmp_path / "prices.yaml"
    path.write_text(PRICES, encoding="utf-8")
    return PriceTable.load(path)


def costs(store: ResultStore, arm: str, prices: Any, agent: str = AGENT) -> dict[str, Any]:
    from memh.scoring.internalization import internalization_costs

    found = internalization_costs(store, arm, agent_model=agent, prices=prices)
    assert [one.benchmark for one in found] == sorted({one.benchmark for one in found})
    assert all(one.arm == arm for one in found)
    return {one.benchmark: one for one in found}


def use(model: Any) -> tuple[str, int, int, float | None]:
    return (model.model, model.tokens_in, model.tokens_out, model.gpu_s)


def test_the_sums_of_the_trust_instances(store: ResultStore, prices: PriceTable) -> None:
    found = costs(store, ZULU, prices)

    assert list(found) == [ALPHA, BETA]  # sorted; native-bench has only a native instance
    alpha = found[ALPHA]
    assert alpha.instances == 2
    assert use(alpha.agent) == (AGENT, 4500, 450, None)
    assert [use(one) for one in alpha.background] == [
        (EMBED, 400_000, 0, None),
        (LOCAL, 60, 20, pytest.approx(20.0)),
    ]
    assert alpha.wall_s == pytest.approx(5.0)
    assert alpha.quiesce_s == pytest.approx(9.0)
    assert alpha.quiesce_max_s == pytest.approx(4.0)
    assert alpha.pending == 5
    assert alpha.exhausted_sources == 3


def test_the_costs(store: ResultStore, prices: PriceTable) -> None:
    alpha = costs(store, ZULU, prices)[ALPHA]

    assert alpha.agent.cost_usd == pytest.approx(0.0126)
    assert [one.cost_usd for one in alpha.background] == [
        pytest.approx(0.2),
        pytest.approx(0.02),
    ]


def test_an_unknown_gpu_second_makes_the_cost_unknown(
    store: ResultStore, prices: PriceTable
) -> None:
    beta = costs(store, ZULU, prices)[BETA]

    (local,) = beta.background
    assert use(local) == (LOCAL, 11, 3, pytest.approx(4.0))  # the sum of the known values
    assert local.cost_usd is None
    # 100 * 2e-6 + 10 * 8e-6
    assert beta.agent.cost_usd == pytest.approx(0.00028)


def test_without_prices_no_cost_is_known(store: ResultStore) -> None:
    for one in costs(store, ZULU, None).values():
        assert one.agent.cost_usd is None
        assert [model.cost_usd for model in one.background] == [None] * len(one.background)


def test_a_model_without_a_price_has_no_cost(store: ResultStore, tmp_path: Path) -> None:
    path = tmp_path / "some.yaml"
    path.write_text("models:\n  embed-model: {input: 0.5, output: 0.0}\n", encoding="utf-8")

    alpha = costs(store, ZULU, PriceTable.load(path))[ALPHA]

    assert alpha.agent.cost_usd is None
    assert [one.cost_usd for one in alpha.background] == [pytest.approx(0.2), None]


def test_a_gpu_priced_agent_model_has_no_known_cost(store: ResultStore, prices: PriceTable) -> None:
    alpha = costs(store, ZULU, prices, agent=LOCAL)[ALPHA]

    assert alpha.agent.model == LOCAL
    assert alpha.agent.gpu_s is None
    assert alpha.agent.cost_usd is None


@pytest.mark.parametrize("agent", [AGENT, "a-model-without-price", LOCAL])
def test_no_agent_tokens_cost_nothing_whatever_the_model(
    agent: str, store: ResultStore, prices: PriceTable
) -> None:
    alpha = costs(store, RAW, prices, agent=agent)[ALPHA]

    assert use(alpha.agent)[:3] == (agent, 0, 0)
    assert alpha.agent.cost_usd == 0
    assert alpha.background == []


def test_each_arm_has_its_own_entries(store: ResultStore, prices: PriceTable) -> None:
    found = costs(store, RAW, prices)

    assert list(found) == [ALPHA, BETA]
    assert (found[ALPHA].instances, found[ALPHA].pending) == (1, 0)
    assert use(found[BETA].agent) == (AGENT, 1000, 100, None)
    assert found[BETA].agent.cost_usd == pytest.approx(0.0028)  # 0.002 + 0.0008
    assert costs(store, "no-such-arm", prices) == {}


def test_pending_is_that_of_the_last_position_even_when_it_is_zero(
    store: ResultStore, prices: PriceTable
) -> None:
    instance(store, "gamma-bench", "g1")
    for position, pending in ((2, 8), (30, 0), (11, 9)):
        row(store, "gamma-bench", "g1", ZULU, position, pending=pending)

    assert costs(store, ZULU, prices)["gamma-bench"].pending == 0


def test_the_models_are_frozen_pydantic_models(store: ResultStore, prices: PriceTable) -> None:
    from memh.scoring.internalization import InternalizationCost, ModelUse

    alpha = costs(store, ZULU, prices)[ALPHA]

    assert isinstance(alpha, InternalizationCost)
    assert isinstance(alpha.agent, ModelUse)
    assert set(ModelUse.model_fields) == {
        "model",
        "tokens_in",
        "tokens_out",
        "gpu_s",
        "calls",
        "cost_usd",
    }
    assert set(InternalizationCost.model_fields) == {
        "benchmark",
        "arm",
        "instances",
        "agent",
        "background",
        "wall_s",
        "quiesce_s",
        "quiesce_max_s",
        "pending",
        "exhausted_sources",
    }
    for target, name in ((alpha, "pending"), (alpha.agent, "cost_usd")):
        with pytest.raises(ValueError):
            setattr(target, name, 1)


# --- calls: a model that reports only them was still used ---


def test_calls_are_summed_over_the_background_usage_and_0_for_the_agent(
    store: ResultStore, prices: PriceTable
) -> None:
    instance(store, "gamma-bench", "g1")
    instance(store, "gamma-bench", "gn", "native")
    row(store, "gamma-bench", "g1", ZULU, 1, (10, 1), background=[usage(LOCAL, 0, 0, calls=2)])
    row(
        store,
        "gamma-bench",
        "g1",
        ZULU,
        2,
        background=[usage(LOCAL, 0, 0, calls=5), usage(EMBED, 0, 0, calls=4)],
    )
    row(store, "gamma-bench", "gn", ZULU, 1, background=[usage(LOCAL, 0, 0, calls=100)])

    gamma = costs(store, ZULU, prices)["gamma-bench"]

    assert gamma.agent.calls == 0  # the calls of the agent are not recorded
    assert [(one.model, one.calls) for one in gamma.background] == [(EMBED, 4), (LOCAL, 7)]
    embed, local = gamma.background
    assert embed.cost_usd == 0  # priced by token, and it used none
    assert use(local) == (LOCAL, 0, 0, None)
    assert local.cost_usd is None  # priced by GPU-second, and none were reported


# --- still pending ---


def test_an_environment_sums_pending_over_its_repeats_and_qa_takes_the_last_position(
    store: ResultStore, prices: PriceTable
) -> None:
    # In an environment the position is the repeat, and each repeat fills its own memory.
    for name, pending in (("e1", (5, 0)), ("e2", (4, 1))):
        instance(store, "pmbench", name)
        for repeat, open_ in enumerate(pending):
            row(store, "pmbench", name, ZULU, repeat, pending=open_, path="")
    # In QA the later position goes on with the same memory.
    instance(store, "gamma-bench", "q1")
    instance(store, "gamma-bench", "q2")
    row(store, "gamma-bench", "q1", ZULU, 3, pending=5)
    row(store, "gamma-bench", "q1", ZULU, 9, pending=0)
    row(store, "gamma-bench", "q2", ZULU, 0, pending=2)

    found = costs(store, ZULU, prices)

    assert found["pmbench"].pending == 10  # 5 + 0 + 4 + 1; the last repeats alone give 1
    assert found["gamma-bench"].pending == 2  # 0 + 2; all rows would give 7
    assert found[ALPHA].pending == 5  # as before
    assert found["pmbench"].instances == 2
