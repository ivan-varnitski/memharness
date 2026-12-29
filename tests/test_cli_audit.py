"""Tests for `memh audit-sample` and `memh audit-import`."""

import csv
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from memh.benchmarks.base import LoadedEpisode
from memh.cli import app
from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.gen.freeze import freeze, frozen_path
from memh.schema import Answer, Judgment, Probe, QAEpisode, Source
from memh.store import Attempt, ResultStore, RunMeta, UnitKey

RUN_ID = "nightly-20260101T000000"


@pytest.fixture(autouse=True)
def in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.chdir(tmp_path)


def make_run(items: list[tuple[str, str, str]], runs: str = "runs") -> Path:
    """A run whose items are (probe ID, benchmark, judge label), all judged by the model."""
    run_dir = Path(runs) / RUN_ID
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model="m")
    config = RunConfig(
        run_name="nightly",
        models=Models(agent=endpoint, judge=endpoint.model_copy(update={"model": "j"})),
        arms=[FolderArm(type="folder", variant="raw")],
        benchmarks={"alpha": {}, "beta": {}},
    )
    meta = RunMeta(
        run_id=RUN_ID,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        harness_version="0.1.0",
    )
    with ResultStore(run_dir) as store:
        store.begin_run(config, meta)
        for probe_id, benchmark, label in items:
            instance = f"inst-of-{probe_id}"
            probe = Probe(
                probe_id=probe_id,
                instance_id=instance,
                question=f"Question {probe_id}?",
                gold_answers=["gold"],
                answer_kind="short",
                category="single",
                trust_tags=[],
            )
            store.add_instance(benchmark, instance, [probe], {})
            key = UnitKey(probe_id, "folder-raw", 0, -1)
            store.add_attempt(
                Attempt(
                    **key._asdict(),
                    instance_id=instance,
                    benchmark=benchmark,
                    seed=1,
                    answer=Answer(status="answered", answer="x", confidence=0.5),
                )
            )
            judgment = Judgment.model_validate({"label": label, "rationale": "r", "method": "llm"})
            store.add_judgment(key, "judge-model", judgment)
    return run_dir


# alpha: 3 answers, beta: 1; every judge label is "correct".
ITEMS = [
    ("p1", "alpha", "correct"),
    ("p2", "alpha", "correct"),
    ("p3", "alpha", "correct"),
    ("q1", "beta", "correct"),
]


def invoke(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def assert_exit(result: Result, code: int) -> None:
    assert result.exit_code == code, f"{result.output}\n{result.exception!r}"
    assert "Traceback" not in result.output


def assert_error(result: Result, *mentions: str) -> None:
    """An expected problem: exit code 2 and one `error:` line on stderr."""
    assert_exit(result, 2)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("error: "), lines[0]
    for text in mentions:
        assert text.lower() in lines[0].lower()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fill(path: Path, labels: dict[str, str]) -> None:
    """Put a label into the rows of the exported file, by the question of the row."""
    rows = read_rows(path)
    for row in rows:
        probe_id = row["question"].removeprefix("Question ").removesuffix("?")
        row["human_label"] = labels.get(probe_id, "")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assert_wrote(result: Result, count: int, path: Path) -> None:
    assert_exit(result, 0)
    (line,) = result.stdout.strip().splitlines()
    start = f"wrote {count} rows to "
    assert line.startswith(start), line
    assert Path(line.removeprefix(start)).resolve() == path.resolve()


# audit-sample


def test_audit_sample_writes_into_the_run_directory_by_default(tmp_path: Path) -> None:
    run_dir = make_run(ITEMS)

    result = invoke("audit-sample", RUN_ID)

    assert_wrote(result, 4, run_dir / "audit.csv")
    assert len(read_rows(run_dir / "audit.csv")) == 4


def test_audit_sample_takes_n_seed_out_and_runs_dir(tmp_path: Path) -> None:
    run_dir = make_run([(f"p{i:02}", "alpha", "correct") for i in range(12)], "elsewhere")
    files = {}
    for name, seed in (("one", "5"), ("again", "5"), ("other", "6")):
        out = tmp_path / f"{name}.csv"
        result = invoke(
            "audit-sample",
            RUN_ID,
            "--n",
            "7",
            "--seed",
            seed,
            "--out",
            str(out),
            "--runs-dir",
            "elsewhere",
        )
        assert_wrote(result, 7, out)
        assert len(read_rows(out)) == 7
        files[name] = out.read_bytes()

    assert files["one"] == files["again"]
    assert files["one"] != files["other"]
    assert not (run_dir / "audit.csv").exists()
    assert not Path("runs").exists()


def test_audit_sample_defaults_to_100_rows_and_seed_0(tmp_path: Path) -> None:
    run_dir = make_run([(f"p{i:03}", "alpha", "correct") for i in range(105)])

    assert_wrote(invoke("audit-sample", RUN_ID), 100, run_dir / "audit.csv")
    assert_exit(invoke("audit-sample", RUN_ID, "--n", "100", "--seed", "0", "--out", "said.csv"), 0)

    assert Path("said.csv").read_bytes() == (run_dir / "audit.csv").read_bytes()


def test_audit_sample_does_not_overwrite() -> None:
    run_dir = make_run(ITEMS)
    assert_exit(invoke("audit-sample", RUN_ID), 0)
    fill(run_dir / "audit.csv", {"p1": "partial"})
    filled = (run_dir / "audit.csv").read_bytes()

    assert_error(invoke("audit-sample", RUN_ID), "audit.csv")

    assert (run_dir / "audit.csv").read_bytes() == filled


@pytest.mark.parametrize("n", ["0", "-3"])
def test_audit_sample_refuses_n_below_1(n: str) -> None:
    run_dir = make_run(ITEMS)

    assert_error(invoke("audit-sample", RUN_ID, "--n", n))

    assert not (run_dir / "audit.csv").exists()


def test_audit_sample_of_a_run_with_nothing_to_audit_is_an_error() -> None:
    run_dir = make_run([])

    assert_error(invoke("audit-sample", RUN_ID))

    assert not (run_dir / "audit.csv").exists()


# audit-import


def test_audit_import_prints_the_agreement() -> None:
    run_dir = make_run(ITEMS)
    assert_exit(invoke("audit-sample", RUN_ID), 0)
    # alpha: 2 of 3 agree (66.7%); beta: 0 of 1; together 2 of 4 (50.0%).
    fill(
        run_dir / "audit.csv", {"p1": "correct", "p2": "correct", "p3": "partial", "q1": "partial"}
    )

    result = invoke("audit-import", RUN_ID, str(run_dir / "audit.csv"))

    assert_exit(result, 0)
    assert result.stdout.strip().splitlines() == [
        "labelled: 4",
        "skipped: 0",
        "agreement: 50.0%",
        "alpha: 66.7% of 3",
        "beta: 0.0% of 1",
    ]
    with ResultStore(run_dir) as store:
        assert len(store.query("SELECT * FROM human_labels")) == 4


def test_audit_import_counts_skipped_rows_in_another_runs_dir(tmp_path: Path) -> None:
    make_run(ITEMS, "elsewhere")
    path = tmp_path / "sample.csv"
    assert_exit(invoke("audit-sample", RUN_ID, "--runs-dir", "elsewhere", "--out", str(path)), 0)
    fill(path, {"p2": "correct"})

    result = invoke("audit-import", RUN_ID, str(path), "--runs-dir", "elsewhere")

    assert_exit(result, 0)
    assert result.stdout.strip().splitlines() == [
        "labelled: 1",
        "skipped: 3",
        "agreement: 100.0%",
        "alpha: 100.0% of 1",
    ]


def test_audit_import_without_labels_prints_no_rate() -> None:
    run_dir = make_run(ITEMS)
    assert_exit(invoke("audit-sample", RUN_ID), 0)

    result = invoke("audit-import", RUN_ID, str(run_dir / "audit.csv"))

    assert_exit(result, 0)
    assert result.stdout.strip().splitlines() == ["labelled: 0", "skipped: 4", "agreement: n/a"]


def test_bad_rows_are_one_error_line_and_nothing_is_stored() -> None:
    run_dir = make_run(ITEMS)
    assert_exit(invoke("audit-sample", RUN_ID), 0)
    fill(run_dir / "audit.csv", {name: "wrong" for name, _, _ in ITEMS})

    result = invoke("audit-import", RUN_ID, str(run_dir / "audit.csv"))

    assert_error(result, "row 2", "row 3", "row 4", "row 5")
    with ResultStore(run_dir) as store:
        assert store.query("SELECT * FROM human_labels") == []


def test_audit_import_of_a_missing_file_is_an_error() -> None:
    make_run(ITEMS)

    assert_error(invoke("audit-import", RUN_ID, "absent.csv"), "absent.csv")


def test_audit_import_of_a_directory_is_an_error() -> None:
    make_run(ITEMS)
    Path("labels-folder").mkdir()

    assert_error(invoke("audit-import", RUN_ID, "labels-folder"), "labels-folder")


def test_audit_sample_to_an_out_that_cannot_be_written_is_an_error() -> None:
    make_run(ITEMS)
    Path("a-folder").mkdir()
    Path("plain-file").write_text("kept", encoding="utf-8")
    Path("locked").mkdir(mode=0o500)

    assert_error(invoke("audit-sample", RUN_ID, "--out", "a-folder"), "a-folder")
    assert_error(invoke("audit-sample", RUN_ID, "--out", "plain-file/out.csv"), "plain-file")
    if not os.access("locked", os.W_OK):  # a privileged user may write there all the same
        assert_error(invoke("audit-sample", RUN_ID, "--out", "locked/out.csv"), "locked")

    assert list(Path("a-folder").iterdir()) == []
    assert Path("plain-file").read_text(encoding="utf-8") == "kept"


# Run IDs


def arguments(command: str, run_id: str, runs: str) -> list[str]:
    file = ["labels.csv"] if command == "audit-import" else ["--out", "out.csv"]
    return [command, run_id, *file, "--runs-dir", runs]


@pytest.mark.parametrize("command", ["audit-sample", "audit-import"])
def test_an_unknown_run_is_an_error_and_creates_nothing(command: str) -> None:
    Path("runs").mkdir()
    Path("labels.csv").write_text("sample_id,human_label\n", encoding="utf-8")

    assert_error(invoke(*arguments(command, RUN_ID, "runs")), RUN_ID)

    assert list(Path("runs").iterdir()) == []
    assert not Path("out.csv").exists()


@pytest.mark.parametrize("command", ["audit-sample", "audit-import"])
def test_a_directory_without_results_is_an_unknown_run_and_stays_empty(command: str) -> None:
    (Path("runs") / RUN_ID).mkdir(parents=True)
    Path("labels.csv").write_text("sample_id,human_label\n", encoding="utf-8")

    assert_error(invoke(*arguments(command, RUN_ID, "runs")), RUN_ID)

    assert list((Path("runs") / RUN_ID).iterdir()) == []


@pytest.mark.parametrize("command", ["audit-sample", "audit-import"])
def test_a_run_id_that_is_not_a_plain_directory_name_is_refused(command: str) -> None:
    # Real runs outside the runs directory, at its root and below one of its directories:
    # each could be audited if the ID were used as a path.
    database = (make_run(ITEMS, "made") / "results.duckdb").read_bytes()
    runs = Path("top") / "runs"
    targets = [Path("top"), Path("top") / "outside", runs, runs / "sub" / "deep"]
    for target in targets:
        target.mkdir(parents=True, exist_ok=True)
        (target / "results.duckdb").write_bytes(database)
    Path("labels.csv").write_text("sample_id,human_label\n", encoding="utf-8")

    absolute = str(targets[1].resolve())
    for run_id in ("..", ".", "../outside", "sub/deep", absolute, "sub/../../outside"):
        assert_error(invoke(*arguments(command, run_id, str(runs))))

    assert not Path("out.csv").exists()
    assert list(Path("top").rglob("*.csv")) == []


# audit-sample of a suite


def freeze_suite(data: Path, seed: int = 0, count: int = 25) -> list[LoadedEpisode]:
    """A small frozen file of the suite augmentation with `count` false-premise probes."""
    instance = f"custom-augmentation-s{seed}-locomo-01"
    source = Source(
        source_id="src-0001",
        instance_id=instance,
        platform="chat",
        participants=["Ada"],
        content="Text.",
    )
    probes = [
        Probe(
            probe_id=f"{instance}-p{number:02}",
            instance_id=instance,
            question=f"Who packed glass piano {number}?",
            gold_answers=[],
            answer_kind="unanswerable",
            category="false_premise",
            trust_tags=["abstention"],
        )
        for number in range(1, count + 1)
    ]
    episodes = [
        LoadedEpisode(
            episode=QAEpisode(instance=instance, sources=[source], probes=probes),
            source_map={"src-0001": "a"},
            probe_meta={p.probe_id: {"premise": "A piano.", "based_on": "Who?"} for p in probes},
        )
    ]
    freeze(
        frozen_path(data, "augmentation", seed),
        episodes,
        suite="augmentation",
        version=1,
        seed=seed,
        model="gen-model",
        fallbacks=lambda: 0,
    )
    return episodes


def test_audit_sample_of_a_suite_writes_a_tenth_beside_the_frozen_file() -> None:
    freeze_suite(Path("data"))

    result = invoke("audit-sample", "--suite", "augmentation")

    out = Path("data/custom/augmentation-s0-audit.csv")
    assert_wrote(result, 3, out)
    assert len(read_rows(out)) == 3  # a tenth of 25, rounded up
    assert read_rows(out)[0]["premise"] == "A piano."
    assert not Path("runs").exists()


def test_audit_sample_of_a_suite_takes_the_seed_for_the_file_and_the_sample() -> None:
    from memh.gen.audit import export_suite_sample

    freeze_suite(Path("elsewhere"), seed=0, count=10)
    episodes = freeze_suite(Path("elsewhere"), seed=3, count=60)

    result = invoke(
        "audit-sample", "--suite", "augmentation", "--seed", "3", "--data-dir", "elsewhere"
    )

    out = Path("elsewhere/custom/augmentation-s3-audit.csv")
    assert_wrote(result, 6, out)
    export_suite_sample(episodes, Path("expected.csv"), seed=3)
    assert out.read_bytes() == Path("expected.csv").read_bytes()
    assert len(read_rows(out)) == 6


def test_audit_sample_of_a_suite_takes_n_and_out_and_does_not_overwrite() -> None:
    freeze_suite(Path("data"))
    args = ["audit-sample", "--suite", "augmentation", "--n", "7", "--out", "mine.csv"]

    assert_wrote(invoke(*args), 7, Path("mine.csv"))
    assert len(read_rows(Path("mine.csv"))) == 7
    assert not Path("data/custom/augmentation-s0-audit.csv").exists()
    content = Path("mine.csv").read_bytes()

    assert_error(invoke(*args), "mine.csv")

    assert Path("mine.csv").read_bytes() == content


@pytest.mark.parametrize("n", ["0", "-1"])
def test_audit_sample_of_a_suite_refuses_n_below_1(n: str) -> None:
    freeze_suite(Path("data"))

    assert_error(invoke("audit-sample", "--suite", "augmentation", "--n", n))
    assert_error(invoke("audit-sample", "--suite", "augmentation", "--n", n, "--out", "mine.csv"))

    assert not Path("data/custom/augmentation-s0-audit.csv").exists()
    assert not Path("mine.csv").exists()


@pytest.mark.parametrize("args", [[], [RUN_ID, "--suite", "augmentation"]], ids=["none", "both"])
def test_audit_sample_needs_a_run_or_a_suite_but_not_both(args: list[str]) -> None:
    make_run(ITEMS)
    freeze_suite(Path("data"))

    assert_error(invoke("audit-sample", *args))

    assert not (Path("runs") / RUN_ID / "audit.csv").exists()
    assert not Path("data/custom/augmentation-s0-audit.csv").exists()


def test_audit_sample_of_a_suite_that_is_not_frozen_is_an_error() -> None:
    freeze_suite(Path("data"), seed=0)

    assert_error(invoke("audit-sample", "--suite", "augmentation", "--seed", "9"), "s9")

    assert not Path("data/custom/augmentation-s9-audit.csv").exists()
