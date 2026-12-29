"""Tests for `memh sizes`: how much each size asks and how long it takes."""

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from typer.testing import CliRunner, Result

from memh.cli import app
from memh.sizes import SIZE_NAMES, SIZED

AGENT = "agent-model"
HEADER = "benchmark size questions sources reading answering judging total".split()
MEASURED = "Measured times are used where there are any."
TIME = r"(<1 min|\d+ h \d+ min|\d+ h|\d+ min|\d+ days?)"
ROW = re.compile(
    rf"^(\S+)\s+(small|medium|large|full)\s+(\d+)\s+(\d+)"
    rf"\s+{TIME}\s+{TIME}\s+{TIME}\s+{TIME}\s*$"
)
OWN = re.compile(r"^custom\s+(small|medium|large|full)\s+after memh gen\s*$")

Table = dict[tuple[str, str], tuple[int, int, str, str, str, str]]


def footer(memories: int) -> str:
    return f"Estimates for {memories} memories and one request at a time."


def never(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("sizes asks no model and uses no network")


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(httpx.Client, "send", never)
    monkeypatch.setattr("memh.cli.OpenAIClient", never)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.chdir(tmp_path)


def sizes(*args: str) -> Result:
    result = CliRunner().invoke(app, ["sizes", *args])
    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    return result


def table(result: Result) -> Table:
    """The rows of the benchmarks with numbers, by benchmark and size."""
    rows: Table = {}
    for line in result.stdout.splitlines():
        found = ROW.match(line)
        if found:
            name, size, questions, sources, *times = found.groups()
            reading, answering, judging, total = times
            rows[name, size] = (int(questions), int(sources), reading, answering, judging, total)
    return rows


def write_config(path: str = "run.yaml", **changes: Any) -> str:
    endpoint = {"base_url": "http://model.invalid/v1"}
    values: dict[str, Any] = {
        "run_name": "sized",
        "models": {
            "agent": endpoint | {"model": AGENT},
            "judge": endpoint | {"model": "judge-model"},
        },
        "arms": [
            {"type": "folder", "variant": "raw"},
            {"type": "folder", "variant": "curated"},
        ],
        "benchmarks": {"longmemeval": {}},
        "repeats": 1,
    }
    Path(path).write_text(yaml.safe_dump(values | changes), encoding="utf-8")
    return path


SIX_ARMS = [
    {"type": "folder", "variant": "raw"},
    {"type": "folder", "variant": "curated"},
    {"type": "folder", "variant": "curated+raw"},
    {"type": "none"},
    {"type": "todo-ledger"},
    {"type": "external", "name": "ext", "mcp": "stdio:x", "control": "http://x.invalid"},
]


def write_timings(runs_dir: str, agent: str = AGENT) -> None:
    content = {
        "version": 1,
        "runs": {
            "run-a": {
                "agent": agent,
                "benchmarks": {
                    "longmemeval": {
                        "size": "small",
                        "read": [1000, 10],
                        "answer": [200, 10],
                        "judge": [100, 10],
                    }
                },
            }
        },
    }
    Path(runs_dir).mkdir(exist_ok=True)
    (Path(runs_dir) / "timings.json").write_text(json.dumps(content), encoding="utf-8")


def test_every_benchmark_and_size_has_a_line_in_the_order_of_the_table() -> None:
    result = sizes()

    lines = result.stdout.splitlines()
    assert lines[0].split() == HEADER
    listed = [tuple(line.split()[:2]) for line in lines if line.split(" ")[0] in SIZED]
    assert listed == [(name, size) for name in SIZED for size in SIZE_NAMES]
    rows = table(result)
    assert set(rows) == {(name, size) for name in SIZED if name != "custom" for size in SIZE_NAMES}
    for name, sized in SIZED.items():
        for size, plan in sized.plans.items():
            if name != "custom":
                assert rows[name, size][:2] == (plan.questions, plan.sources), (name, size)
    own = [found.group(1) for line in lines if (found := OWN.match(line))]
    assert own == list(SIZE_NAMES)


def test_without_a_configuration_two_arms_one_of_them_reading() -> None:
    rows = table(sizes())

    # longmemeval: read sources x 29; answer questions x 2 x 15.5;
    # judge questions x 2 x 4.5 + 12 x 20 checks, 12 x 200 for large and full
    # small: 1421 s, 217 s, 303 s, together 1941 s = 32.35 min
    assert rows["longmemeval", "small"][2:] == ("24 min", "4 min", "5 min", "32 min")
    # medium: 2842, 434, 366, together 3642 = 60.7 min
    assert rows["longmemeval", "medium"][2:] == ("47 min", "7 min", "6 min", "61 min")
    # large: 9744, 651, 189 + 2400 = 2589, together 12984 = 216.4 min
    assert rows["longmemeval", "large"][2:] == ("2 h 42 min", "11 min", "43 min", "3 h 36 min")
    # full: 692143 (8.01 days), 15500, 4500 + 2400, together 714543 (8.27 days)
    assert rows["longmemeval", "full"][2:] == ("8 days", "4 h 18 min", "1 h 55 min", "8 days")
    # locomo full: 4080, 61194 (1019.9 min), 20166 (336.1 min), together 85440 (23.73 h)
    assert rows["locomo", "full"][2:] == ("68 min", "17 h", "5 h 36 min", "24 h")
    # memtrack small: 12 x 2 units of 39.875, 30.45, 2.175: 957, 730.8, 52.2 + 240
    assert rows["memtrack", "small"][2:] == ("16 min", "12 min", "5 min", "33 min")
    # pmbench small: 2 arms of 461.7 and 348.3 s, never judged: 923.4, 696.6, together 1620
    assert rows["pmbench", "small"][2:] == ("15 min", "12 min", "<1 min", "27 min")
    # triggerbench full: 692 x 5, 1265 x 2 x 13, 1265 x 9 + 2400, together 50135
    assert rows["triggerbench", "full"][2:] == ("58 min", "9 h 8 min", "3 h 50 min", "13 h 56 min")
    # beam large: 176 x 41 = 7216, 3100, 900 + 2400, together 13616
    assert rows["beam", "large"][2:] == ("2 h", "52 min", "55 min", "3 h 47 min")
    # hipporag full: 110344 (30.65 h), 93000 (25.83 h), 29400, together 232744 (64.65 h)
    assert rows["hipporag", "full"][2:] == ("31 h", "26 h", "8 h 10 min", "3 days")


def test_below_the_table_it_says_what_the_estimates_are_for() -> None:
    lines = [line.strip() for line in sizes().stdout.splitlines()]

    last_row = max(number for number, line in enumerate(lines) if line.startswith("custom"))
    assert footer(2) in "\n".join(lines[last_row + 1 :])
    assert MEASURED not in "\n".join(lines)


def test_one_arm_is_one_memory() -> None:
    result = sizes(write_config(arms=[{"type": "folder", "variant": "raw"}]))

    assert "Estimates for 1 memory and one request at a time." in result.stdout.splitlines()


def test_the_arms_repeats_and_checks_of_a_configuration_count() -> None:
    # 6 arms, of which the curating two, the ledger and the external one read
    config = write_config(arms=SIX_ARMS, repeats=2, judge_validation={"n": 50})

    result = sizes(config)

    rows = table(result)
    # small: 49 x 4 x 29 = 5684; 7 x 12 = 84 answers x 15.5 = 1302; 84 x 4.5 + 12 x 20 = 618
    assert rows["longmemeval", "small"] == (7, 49, "95 min", "22 min", "10 min", "2 h 7 min")
    # medium: 168 answers: judge 756 + 12 x 20 = 996 s = 16.6 min
    assert rows["longmemeval", "medium"][4] == "17 min"
    # large: 336 x 4 x 29 = 38976; 252 x 15.5 = 3906; 1134 + 12 x 50 = 1734; together 44616
    assert rows["longmemeval", "large"][2:] == (
        "10 h 50 min",
        "65 min",
        "29 min",
        "12 h 24 min",
    )
    # every benchmark, not only the one of the configuration
    assert len(rows) == 4 * (len(SIZED) - 1)
    assert footer(6) in result.stdout


def test_fewer_checks_than_twenty_are_used_for_every_size() -> None:
    config = write_config(arms=SIX_ARMS, repeats=2, judge_validation={"n": 8})

    rows = table(sizes(config))

    # small: 84 x 4.5 + 12 x 8 = 474 s = 7.9 min
    assert rows["longmemeval", "small"][4] == "8 min"
    # full: 500 x 12 x 4.5 + 96 = 27096 s = 451.6 min
    assert rows["longmemeval", "full"][4] == "7 h 32 min"


def test_without_measurements_a_configuration_uses_the_table() -> None:
    result = sizes(write_config())

    rows = table(result)
    # as without a configuration, but 200 checks for large only: the default of the setting
    assert rows["longmemeval", "small"][2:] == ("24 min", "4 min", "5 min", "32 min")
    assert rows["longmemeval", "large"][2:] == ("2 h 42 min", "11 min", "43 min", "3 h 36 min")
    assert MEASURED not in result.stdout


@pytest.mark.parametrize("options", [[], ["--runs-dir", "elsewhere"]], ids=["default", "given"])
def test_measured_times_of_the_agent_model_are_used(options: list[str]) -> None:
    write_timings(options[1] if options else "runs")

    result = sizes(write_config(), *options)

    rows = table(result)
    # small: 49 x 100 = 4900; 14 x 20 = 280; 14 x 10 + 240 = 380; together 5560
    assert rows["longmemeval", "small"][2:] == ("82 min", "5 min", "6 min", "93 min")
    # medium takes them too: 9800; 560; 280 + 240 = 520; together 10880
    assert rows["longmemeval", "medium"][2:] == ("2 h 43 min", "9 min", "9 min", "3 h 1 min")
    assert rows["locomo", "full"][2:] == ("68 min", "17 h", "5 h 36 min", "24 h")
    assert MEASURED in result.stdout


def test_measured_times_of_another_model_are_not_used() -> None:
    write_timings("runs", agent="other-model")

    for result in (sizes(write_config()), sizes()):
        assert table(result)["longmemeval", "small"][2:] == ("24 min", "4 min", "5 min", "32 min")
        assert MEASURED not in result.stdout


def test_without_a_configuration_no_measured_time_is_used() -> None:
    write_timings("runs")

    result = sizes()

    assert table(result)["longmemeval", "small"][2:] == ("24 min", "4 min", "5 min", "32 min")
    assert MEASURED not in result.stdout


def test_a_configuration_that_is_not_there_is_an_error() -> None:
    result = CliRunner().invoke(app, ["sizes", "missing.yaml"])

    assert result.exit_code == 2, result.output
    assert result.stderr.startswith("error: "), result.stderr
    assert "missing.yaml" in result.stderr
