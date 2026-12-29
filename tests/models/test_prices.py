"""Tests for memh.models.prices: the price table and the cost of a usage record."""

from pathlib import Path

import pytest

from memh.models.prices import PriceError, PriceTable
from memh.schema import UsageRecord

TABLE = """\
models:
  gpt-5.4:   { input: 1.25, output: 10.0 }        # USD per 1M tokens
  qwen3-32b: { gpu_s: 0.0005 }                    # USD per GPU-second, for local models
  openai/whole:30b:
    input: 3
    output: 7
  free:      { input: 0, output: 0.0 }
  free-gpu:  { gpu_s: 0 }
  free-in:   { input: 0, output: 2.0 }
  free-out:  { input: 4.0, output: 0 }
"""


def write(tmp_path: Path, text: str, name: str = "my-prices.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def usage(
    model: str, tokens_in: int = 0, tokens_out: int = 0, gpu_s: float | None = None
) -> UsageRecord:
    return UsageRecord(
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        calls=3,
        wall_s=1.5,
        gpu_s=gpu_s,
    )


@pytest.mark.parametrize(
    ("record", "cost"),
    [
        # 1e6 * 1.25 / 1e6 + 1e6 * 10 / 1e6 = 1.25 + 10
        (usage("gpt-5.4", 1_000_000, 1_000_000), 11.25),
        # 90000 * 1.25 / 1e6 = 0.1125; 9000 * 10 / 1e6 = 0.09
        (usage("gpt-5.4", 90_000, 9_000), 0.2025),
        # 8 * 1.25 / 1e6 = 0.00001
        (usage("gpt-5.4", 8, 0), 0.00001),
        # 3 * 10 / 1e6
        (usage("gpt-5.4", 0, 3), 0.00003),
        # 2e6 * 3 / 1e6 + 5e5 * 7 / 1e6 = 6 + 3.5
        (usage("openai/whole:30b", 2_000_000, 500_000), 9.5),
        # Priced by token, so the GPU time of the record does not matter.
        (usage("gpt-5.4", 1_000_000, 0, gpu_s=5000.0), 1.25),
        # 120 s * 0.0005; the tokens do not matter
        (usage("qwen3-32b", 1_000_000, 1_000_000, gpu_s=120.0), 0.06),
        # 3.5 s * 0.0005
        (usage("qwen3-32b", gpu_s=3.5), 0.00175),
        # 2e6 * 2 / 1e6, the input is free
        (usage("free-in", 7_000_000, 2_000_000), 4.0),
        # 3e6 * 4 / 1e6, the output is free
        (usage("free-out", 3_000_000, 9_000_000), 12.0),
    ],
)
def test_the_cost_of_a_priced_model(tmp_path: Path, record: UsageRecord, cost: float) -> None:
    table = PriceTable.load(write(tmp_path, TABLE))

    assert table.cost_usd(record) == pytest.approx(cost, rel=1e-12)


@pytest.mark.parametrize(
    "record",
    [
        usage("free", 5_000_000, 5_000_000),
        usage("free", gpu_s=100.0),
        usage("free-gpu", 1_000, 1_000, gpu_s=100.0),
        usage("qwen3-32b", 1_000, 1_000, gpu_s=0.0),
    ],
)
def test_a_price_of_zero_or_no_use_costs_zero_and_is_not_unknown(
    tmp_path: Path, record: UsageRecord
) -> None:
    cost = PriceTable.load(write(tmp_path, TABLE)).cost_usd(record)

    assert cost is not None
    assert cost == 0.0


@pytest.mark.parametrize(
    "record",
    [
        usage("unknown", 1_000, 1_000, gpu_s=1.0),
        usage("unknown"),
        usage("GPT-5.4", 1_000, 1_000),  # names match exactly
        usage("gpt-5", 1_000, 1_000),
        usage("gpt-5.4-mini", 1_000, 1_000),
        usage("openai/gpt-5.4", 1_000, 1_000),
        usage("gpt-5.4 ", 1_000, 1_000),
        usage("whole:30b", 1_000, 1_000),
        usage("qwen3-32b", 1_000, 1_000),  # priced by GPU-second, and the record has none
        usage("free-gpu", 1_000, 1_000),
    ],
)
def test_a_cost_that_is_not_known_is_none(tmp_path: Path, record: UsageRecord) -> None:
    assert PriceTable.load(write(tmp_path, TABLE)).cost_usd(record) is None


def test_price_error_is_a_value_error() -> None:
    assert issubclass(PriceError, ValueError)


def refused(path: Path) -> str:
    with pytest.raises(PriceError) as caught:
        PriceTable.load(path)
    return str(caught.value)


def test_a_missing_file_is_a_price_error(tmp_path: Path) -> None:
    assert "absent-prices.yaml" in refused(tmp_path / "absent-prices.yaml")


def test_a_directory_is_a_price_error(tmp_path: Path) -> None:
    (tmp_path / "a-directory.yaml").mkdir()

    assert "a-directory.yaml" in refused(tmp_path / "a-directory.yaml")


def test_a_file_that_is_not_utf8_is_a_price_error(tmp_path: Path) -> None:
    path = tmp_path / "latin-prices.yaml"
    path.write_bytes(b"models:\n  caf\xe9: { input: 1, output: 1 }\n")

    assert "latin-prices.yaml" in refused(path)


@pytest.mark.parametrize(
    "text",
    [
        "models: {gpt: {input: 1, output: 1}\n",  # not YAML
        "models:\n\t- x: [\n",
        "",  # no models
        "{}\n",
        "- models\n",
        "just text\n",
        "model:\n  m: {input: 1, output: 1}\n",
        "models:\n",
        "models: 3\n",
        "models: [m]\n",
    ],
)
def test_a_file_without_a_table_of_models_is_a_price_error(tmp_path: Path, text: str) -> None:
    assert "my-prices.yaml" in refused(write(tmp_path, text))


@pytest.mark.parametrize(
    "entry",
    [
        "",
        "{}",
        "3",
        "[1, 2]",
        "{input: 1}",
        "{output: 1}",
        "{input: 1, gpu_s: 1}",
        "{output: 1, gpu_s: 1}",
        "{input: 1, output: 1, gpu_s: 1}",
        "{input: -1, output: 1}",
        "{input: 1, output: -0.5}",
        "{gpu_s: -0.0001}",
        "{input: .nan, output: 1}",
        "{input: 1, output: .inf}",
        "{gpu_s: .nan}",
        "{gpu_s: .inf}",
        "{input: true, output: 1}",
        "{input: 1, output: false}",
        "{gpu_s: true}",
        "{input: '1.25', output: 1}",
        "{input: 1, output: cheap}",
        "{gpu_s: '0'}",
        "{input: null, output: 1}",
        "{gpu_s: null}",
    ],
)
def test_a_bad_entry_is_a_price_error_that_names_the_model(tmp_path: Path, entry: str) -> None:
    text = f"models:\n  fine: {{input: 1, output: 1}}\n  culprit-model: {entry}\n"

    message = refused(write(tmp_path, text))

    assert "my-prices.yaml" in message
    assert "culprit-model" in message


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("models:\n  m: {input: 1, output: 1, cached: 2}\n", "cached"),
        ("models:\n  m: {gpu_s: 1, unit: usd}\n", "unit"),
        ("models:\n  m: {input: 1, output: 1}\ncurrency: EUR\n", "currency"),
        # repeated keys, at each level
        ("models:\n  twice: {gpu_s: 1}\n  twice: {gpu_s: 2}\n", "twice"),
        ("models:\n  m: {input: 1, output: 1, input: 2}\n", "input"),
        ("models:\n  m: {gpu_s: 1}\nmodels:\n  n: {gpu_s: 1}\n", "models"),
    ],
)
def test_an_unknown_or_repeated_key_is_a_price_error_that_names_it(
    tmp_path: Path, text: str, key: str
) -> None:
    message = refused(write(tmp_path, text))

    assert "my-prices.yaml" in message
    assert key in message


def test_every_problem_gets_its_own_line_with_file_and_key(tmp_path: Path) -> None:
    text = (
        "models:\n"
        "  first-bad: {input: -1, output: 1}\n"
        "  fine: {input: 1, output: 1}\n"
        "  second-bad: {gpu_s: lots}\n"
    )

    lines = refused(write(tmp_path, text)).splitlines()

    assert len(lines) == 2, lines
    assert all("my-prices.yaml" in line for line in lines), lines
    assert sum("first-bad" in line for line in lines) == 1, lines
    assert sum("second-bad" in line for line in lines) == 1, lines
