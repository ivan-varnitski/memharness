"""Tests for the internalization panel: what filling the memory of every arm cost.

The store of `exact_run`:

zulu-mem, alpha: instances a1 (positions 4 and 9) and a2; agent 4500 in + 450 out = 4950 tokens,
  embed-model 400000 in, local-llm 60 + 20 with 20 GPU-seconds: background 400080 tokens.
  Cost 0.0126 (agent) + 0.2 (400000 * 0.5e-6) + 0.02 (20 * 0.001) = 0.2326 -> $0.23.
  Filling 1.5 + 2.5 + 1 = 5 s; waiting 3 + 2 + 4 = 9 s; longest 4 s; pending 2 + 3 = 5 at the
  last positions; out of steps 1 + 2 = 3.
folder-raw, alpha: no tokens at all -> $0.00.
zulu-mem, beta: agent 100 + 10, local-llm 5 + 1 and 6 + 2 with one GPU time unknown -> unknown,
  although the agent's part, 0.00028, is known.
folder-raw, beta: agent 1000 + 100: 0.0028 -> <$0.01.
A native instance with huge numbers does not count.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from markupsafe import Markup

import memh.plan  # noqa: F401  (registers the adapters, as the CLI does)
from memh.benchmarks import base as registry
from memh.config import ExternalArm, FolderArm, TTAConfig
from memh.report.context import ReportContext
from memh.schema import Answer, Probe, UsageRecord
from memh.store import Attempt, Internalization, ResultStore, TTASnapshot

ALPHA, BETA = "alpha-bench", "beta-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
AGENT, EMBED, LOCAL = "agent-model-x1", "embed-model", "local-llm"
DASH = "–"  # an en dash
HEADER = [
    "Arm",
    "Instances",
    "Agent tokens",
    "Background tokens",
    "Cost",
    "Filling (s)",
    "Waiting (s)",
    "Longest wait (s)",
    "Still pending",
    "Sources out of steps",
]
MODEL_HEADER = [
    "Benchmark",
    "Arm",
    "Model",
    "Used by",
    "Tokens in",
    "Tokens out",
    "GPU-seconds",
    "Cost",
]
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


def fill(store: ResultStore) -> None:
    instance(store, ALPHA, "a1")
    instance(store, ALPHA, "a2")
    instance(store, ALPHA, "an", "native")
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
        background=[
            usage(LOCAL, 30, 10, 15.0),
            usage(EMBED, 300_000, 0),
            usage("idle-model", 0, 0, calls=0),  # nothing used
        ],
    )
    row(
        store,
        ALPHA,
        "an",
        ZULU,
        20,
        (999_999, 999_999),
        wall_ms=1e9,
        pending=50,
        background=[usage("native-only-model", 5, 5)],
    )
    row(store, ALPHA, "a1", RAW, 9)
    instance(store, BETA, "b1")
    row(store, BETA, "b1", ZULU, 1, (100, 10), background=[usage(LOCAL, 5, 1, 4.0)])
    row(store, BETA, "b1", ZULU, 2, background=[usage(LOCAL, 6, 2)])
    row(store, BETA, "b1", RAW, 1, (1000, 100))


@pytest.fixture
def price_file(tmp_path: Path) -> Path:
    path = tmp_path / "secret-price-list.yaml"
    path.write_text(PRICES, encoding="utf-8")
    return path


@pytest.fixture
def make_run(new_run: Callable[..., Path], config_of: Callable[..., Any]) -> Callable[..., Path]:
    def make(filled: Callable[[ResultStore], None] = fill, **changes: Any) -> Path:
        run_dir = new_run(config_of(**changes))
        with ResultStore(run_dir) as store:
            filled(store)
        return run_dir

    return make


def context(config: Any) -> ReportContext:
    return ReportContext(
        run_id="zeta-20260301T120005",
        created_at=datetime(2026, 3, 1, 12, 0, 5),
        harness_version="9.8.7-test",
        git_commit=None,
        dataset_hashes={},
        config=config,
        notes={},
        run_dir=Path("unused-run"),
    )


def render_panel(run_dir: Path, config: Any) -> Markup:
    from memh.report.panels import internalization

    with ResultStore(run_dir) as store:
        rendered = internalization.render(store, context(config))
    assert isinstance(rendered, Markup)
    return rendered


def tables(section: Any) -> dict[str, list[list[str]]]:
    found: dict[str, list[list[str]]] = {}
    for table in section.all("table"):
        caption = table.one("caption").text
        assert caption not in found, caption
        found[caption] = table.rows()
    return found


def column(table: list[list[str]], name: str) -> list[str]:
    return [line[table[0].index(name)] for line in table[1:]]


def sentences(section: Any) -> list[str]:
    texts = [node.text for node in section.all("p", "li")]
    return [part.lower() for text in texts for part in re.split(r"(?<=[.!?])\s+", text) if part]


def has_sentence(section: Any, *patterns: str) -> bool:
    return any(all(re.search(p, s) for p in patterns) for s in sentences(section))


def test_one_table_per_benchmark_with_the_numbers(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    section = read_report(make_run(prices=price_file)).by_id("internalization")

    assert section.tag == "section"
    found = tables(section)
    assert list(found) == [ALPHA, BETA, "By model"]
    assert found[ALPHA] == [
        HEADER,
        [ZULU, "2", "4950", "400080", "$0.23", "5", "9", "4", "5", "3"],
        [RAW, "1", "0", "0", "$0.00", "0", "0", "0", "0", "0"],
    ]
    beta = found[BETA]
    assert beta[0] == HEADER
    assert column(beta, "Arm") == [ZULU, RAW]
    assert column(beta, "Agent tokens") == ["110", "1100"]
    assert column(beta, "Background tokens") == ["14", "0"]
    assert column(beta, "Cost") == ["unknown", "<$0.01"]


def test_the_table_by_model(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    section = read_report(make_run(prices=price_file)).by_id("internalization")

    header, *lines = tables(section)["By model"]

    assert header == MODEL_HEADER
    unknown = (DASH, "unknown")
    keys = [line[:4] for line in lines]
    # folder-raw used nothing on alpha, and idle-model and the native model nothing that counts.
    assert keys == [
        [ALPHA, ZULU, AGENT, "agent"],
        [ALPHA, ZULU, EMBED, "memory system"],
        [ALPHA, ZULU, LOCAL, "memory system"],
        [BETA, ZULU, AGENT, "agent"],
        [BETA, ZULU, LOCAL, "memory system"],
        [BETA, RAW, AGENT, "agent"],
    ]
    assert [line[4:6] for line in lines] == [
        ["4500", "450"],
        ["400000", "0"],
        ["60", "20"],
        ["100", "10"],
        ["11", "3"],
        ["1000", "100"],
    ]
    seconds = [line[6] for line in lines]
    assert [seconds[2], seconds[4]] == ["20", "4"]
    assert all(seconds[index] in unknown for index in (0, 1, 3, 5))
    assert [line[7] for line in lines] == [
        "$0.01",  # 0.0126
        "$0.20",
        "$0.02",
        "<$0.01",  # 0.00028
        "unknown",
        "<$0.01",  # 0.0028
    ]


def test_a_cost_above_a_dollar(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    def filled(store: ResultStore) -> None:
        instance(store, ALPHA, "a1")
        row(store, ALPHA, "a1", ZULU, 1, (600_000, 4_000))  # 1.2 + 0.032

    section = read_report(make_run(filled, prices=price_file)).by_id("internalization")

    assert column(tables(section)[ALPHA], "Cost") == ["$1.23", DASH]


def test_an_arm_without_data_has_dashes(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    def filled(store: ResultStore) -> None:
        instance(store, ALPHA, "a1")
        row(store, ALPHA, "a1", ZULU, 1, (10, 1))

    found = tables(read_report(make_run(filled, prices=price_file)).by_id("internalization"))

    assert found[ALPHA][2] == [RAW, *[DASH] * 9]
    assert found[BETA][1:] == [[ZULU, *[DASH] * 9], [RAW, *[DASH] * 9]]


def test_without_any_used_model_there_is_no_table_by_model(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    def filled(store: ResultStore) -> None:
        instance(store, ALPHA, "a1")
        row(store, ALPHA, "a1", RAW, 1)

    found = tables(read_report(make_run(filled, prices=price_file)).by_id("internalization"))

    assert "By model" not in found
    assert found[ALPHA][2][4] == "$0.00"


def test_a_model_without_a_price_makes_the_cost_unknown(
    make_run: Callable[..., Path], tmp_path: Path, read_report: Callable[[Path], Any]
) -> None:
    path = tmp_path / "agent-only.yaml"
    path.write_text("models:\n  agent-model-x1: {input: 2.0, output: 8.0}\n", encoding="utf-8")

    found = tables(read_report(make_run(prices=path)).by_id("internalization"))

    assert column(found[ALPHA], "Cost") == ["unknown", "$0.00"]
    assert column(found["By model"], "Cost")[:3] == ["$0.01", "unknown", "unknown"]


def test_the_prices_are_read_when_the_report_is_built(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    run_dir = make_run(prices=price_file)
    first = tables(read_report(run_dir).by_id("internalization"))
    price_file.write_text(PRICES.replace("input: 0.5", "input: 5.0"), encoding="utf-8")

    second = tables(read_report(run_dir).by_id("internalization"))

    assert column(first[ALPHA], "Cost")[0] == "$0.23"
    assert column(second[ALPHA], "Cost")[0] == "$2.03"  # 0.0126 + 2.0 + 0.02


@pytest.mark.parametrize("state", ["not configured", "missing", "broken"])
def test_without_a_price_file_no_cost_is_shown_and_a_sentence_says_why(
    state: str,
    make_run: Callable[..., Path],
    tmp_path: Path,
    read_report: Callable[[Path], Any],
) -> None:
    path = tmp_path / "secret-price-list.yaml"
    if state == "broken":
        path.write_text("models: [not, a, mapping]\n", encoding="utf-8")
    run_dir = make_run(prices=None if state == "not configured" else path)

    section = read_report(run_dir).by_id("internalization")

    found = tables(section)
    for caption in (ALPHA, BETA, "By model"):
        # folder-raw on alpha used nothing; whether that counts without prices is left open.
        for index, cell in enumerate(column(found[caption], "Cost")):
            allowed = ("unknown", DASH)
            if caption == ALPHA and index == 1:
                allowed = ("unknown", DASH, "$0.00")
            assert cell in allowed, (caption, index, cell)
    assert column(found[ALPHA], "Agent tokens") == ["4950", "0"]
    assert has_sentence(section, r"price")
    assert "secret-price-list" not in section.source
    assert str(tmp_path) not in section.source


def test_the_sentences_of_the_panel(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    section = read_report(make_run(prices=price_file)).by_id("internalization")

    assert has_sentence(section, r"verdict", r"\b(never|not)\b")
    assert has_sentence(section, r"hardware")
    assert has_sentence(section, r"pending", r"limit")
    assert has_sentence(section, r"native", r"left out|not counted|not included|excluded")
    assert "PM-Bench" not in section.text


def test_with_pm_bench_a_sentence_says_where_its_saving_is_counted(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    run_dir = make_run(prices=price_file, benchmarks=[ALPHA, BETA, "pmbench"])

    section = read_report(run_dir).by_id("internalization")

    assert has_sentence(section, r"pm-bench", r"efficiency")


def test_arms_and_benchmarks_follow_the_config(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    arms = [
        FolderArm(type="folder", variant="raw", benchmarks=[ALPHA]),
        ExternalArm(type="external", name=ZULU, mcp="stdio:x", control="http://control.invalid"),
    ]
    run_dir = make_run(prices=price_file, benchmarks=[BETA, ALPHA], arms=arms)

    found = tables(read_report(run_dir).by_id("internalization"))

    assert list(found) == [BETA, ALPHA, "By model"]
    assert column(found[BETA], "Arm") == [ZULU]
    assert column(found[ALPHA], "Arm") == [RAW, ZULU]
    assert [line[:3] for line in found["By model"][1:3]] == [
        [BETA, ZULU, AGENT],
        [BETA, ZULU, LOCAL],
    ]


@pytest.mark.parametrize("what", ["nothing", "only native instances"])
def test_without_data_the_panel_is_empty(
    what: str,
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
) -> None:
    config = config_of()
    run_dir = new_run(config)
    if what == "only native instances":
        with ResultStore(run_dir) as store:
            instance(store, ALPHA, "an", "native")
            row(store, ALPHA, "an", ZULU, 1, (5, 5))

    assert render_panel(run_dir, config) == Markup("")
    assert "internalization" not in read_report(run_dir).section_ids()


def test_benchmark_and_model_names_are_escaped(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    benchmark, model = "<x-bench>&amp;</script>", "<x-model></td></table>"

    def filled(store: ResultStore) -> None:
        instance(store, benchmark, "a1")
        row(store, benchmark, "a1", ZULU, 1, background=[usage(model, 3, 4)])

    page = read_report(make_run(filled, prices=price_file, benchmarks=[benchmark]))

    assert not [node.tag for node in page.walk() if node.tag.startswith("x-")]
    found = tables(page.by_id("internalization"))
    assert list(found) == [benchmark, "By model"]
    assert found["By model"][1][:3] == [benchmark, ZULU, model]


# --- a model priced by GPU-second that reports only calls ---


@pytest.mark.parametrize("agent_tokens", [(0, 0), (1000, 100)])
def test_a_model_with_calls_only_has_a_row_and_makes_the_cost_unknown(
    agent_tokens: tuple[int, int],
    make_run: Callable[..., Path],
    price_file: Path,
    read_report: Callable[[Path], Any],
) -> None:
    def filled(store: ResultStore) -> None:
        instance(store, ALPHA, "a1")
        row(store, ALPHA, "a1", ZULU, 1, agent_tokens, background=[usage(LOCAL, 0, 0, calls=3)])

    section = read_report(make_run(filled, prices=price_file)).by_id("internalization")

    found = tables(section)
    assert column(found[ALPHA], "Cost") == ["unknown", DASH]
    (local,) = [line for line in found["By model"][1:] if line[2] == LOCAL]
    assert local[:6] == [ALPHA, ZULU, LOCAL, "memory system", "0", "0"]
    assert local[6] in (DASH, "unknown")
    assert local[7] == "unknown"
    assert "$0.00" not in section.text


def test_still_pending_in_the_table_is_summed_over_the_repeats_of_an_environment(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    def filled(store: ResultStore) -> None:
        instance(store, "pmbench", "e1")
        row(store, "pmbench", "e1", ZULU, 0, pending=5, path="")
        row(store, "pmbench", "e1", ZULU, 1, pending=0, path="")
        instance(store, ALPHA, "a1")
        row(store, ALPHA, "a1", ZULU, 3, pending=5)
        row(store, ALPHA, "a1", ZULU, 9, pending=0)

    run_dir = make_run(filled, prices=price_file, benchmarks=["pmbench", ALPHA])

    found = tables(read_report(run_dir).by_id("internalization"))

    assert column(found["pmbench"], "Still pending")[0] == "5"
    assert column(found[ALPHA], "Still pending")[0] == "0"


# --- the sentences that only some runs need ---


class _Env:
    """An environment benchmark under a name that says nothing."""

    name = "zz-arena"
    kind = "env"

    def files(self, opts: dict[str, Any]) -> list[Any]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[Any]:
        return []

    def load_env(self, data_dir: Path, ref: Any) -> Any:
        raise AssertionError("the report loads nothing")


@pytest.fixture
def arena() -> Iterator[str]:
    env = _Env()
    registry.register(env)  # type: ignore[arg-type]
    yield env.name
    registry._adapters.pop(env.name, None)


def filled_for(*names: str, offsets: bool = False) -> Callable[[ResultStore], None]:
    """One row for zulu-mem in each benchmark; with `offsets`, also answers at TTA offsets."""

    def fill_them(store: ResultStore) -> None:
        for name in names:
            instance(store, name, f"{name}-1")
            row(store, name, f"{name}-1", ZULU, 1, (10, 1))
            if not offsets:
                continue
            for offset in (0, 10):
                store.add_attempt(
                    Attempt(
                        probe_id=f"{name}-1-p",
                        instance_id=f"{name}-1",
                        benchmark=name,
                        arm=ZULU,
                        repeat=0,
                        tta_offset=offset,
                        seed=1,
                        answer=Answer(status="answered", answer="a", confidence=0.5),
                    )
                )
            store.add_tta_snapshots(
                [
                    TTASnapshot(
                        benchmark=name,
                        instance_id=f"{name}-1",
                        arm=ZULU,
                        position=1,
                        tta_offset=10,
                        pending=1,
                        late_s=0,
                        snapshot_path="/nowhere/tta",
                    )
                ]
            )

    return fill_them


def says_repeats_have_their_own_memory(section: Any) -> bool:
    own = has_sentence(section, r"\brepeat", r"\bown\b")
    summed = has_sentence(section, r"\brepeat", r"\bsum")
    assert own == summed, sentences(section)
    return own


def says_waiting_can_be_too_low(section: Any) -> bool:
    about = has_sentence(section, r"waiting", r"\boffsets\b")
    if about:
        assert has_sentence(section, r"too low|\blower\b|underst"), sentences(section)
    return about


@pytest.mark.parametrize("env", ["zz-arena", "pmbench"])
def test_with_an_environment_a_sentence_says_that_the_numbers_are_sums_over_repeats(
    env: str,
    arena: str,
    make_run: Callable[..., Path],
    price_file: Path,
    read_report: Callable[[Path], Any],
) -> None:
    run_dir = make_run(filled_for(ALPHA, env), prices=price_file, benchmarks=[ALPHA, env])

    section = read_report(run_dir).by_id("internalization")

    assert says_repeats_have_their_own_memory(section)
    assert not says_waiting_can_be_too_low(section)  # the run has no TTA offsets


def test_with_tta_offsets_a_sentence_says_that_waiting_can_be_too_low(
    make_run: Callable[..., Path], price_file: Path, read_report: Callable[[Path], Any]
) -> None:
    run_dir = make_run(
        filled_for("longmemeval", offsets=True),
        prices=price_file,
        benchmarks=["longmemeval"],
        tta=TTAConfig(offsets_s=[0, 10]),
    )

    section = read_report(run_dir).by_id("internalization")

    assert says_waiting_can_be_too_low(section)
    assert not says_repeats_have_their_own_memory(section)  # no environment


def test_a_native_only_benchmark_has_no_table(
    new_run: Callable[..., Path],
    config_of: Callable[..., Any],
    read_report: Callable[[Path], Any],
) -> None:
    config = config_of()
    options: dict[str, Any] = {ALPHA: {}, BETA: {"protocols": ["native"]}}
    run_dir = new_run(config.model_copy(update={"benchmarks": options}))
    with ResultStore(run_dir) as store:
        instance(store, ALPHA, "a1")
        row(store, ALPHA, "a1", ZULU, 1, (10, 1))
        instance(store, BETA, "bn", "native")
        row(store, BETA, "bn", ZULU, 1, (999, 99), background=[usage(LOCAL, 5, 5)])

    found = tables(read_report(run_dir).by_id("internalization"))

    assert list(found) == [ALPHA, "By model"]
    assert column(found["By model"], "Benchmark") == [ALPHA]
