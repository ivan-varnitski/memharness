"""Tests for memh.judge.audit: the human sample, its import and the agreement with the judge."""

import codecs
import csv
import hashlib
import io
import json
import random
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from pydantic import ValidationError

from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.judge.audit import (
    Agreement,
    AuditError,
    ImportResult,
    agreement,
    export_sample,
    import_labels,
    sample_id,
)
from memh.schema import Answer, ConflictSpec, Judgment, Probe
from memh.store import Attempt, ResultStore, RunMeta, UnitKey

COLUMNS = [
    "sample_id",
    "benchmark",
    "category",
    "question",
    "unanswerable",
    "gold_answers",
    "conflict",
    "status",
    "answer",
    "alternatives",
    "human_label",
    "note",
]
ANSWERABLE = ["correct", "partial", "incorrect", "abstained_bad"]
UNANSWERABLE = ["hallucinated_premise", "abstained_ok"]
UNKNOWN_ID = "s-0123456789abcdef"
RUN_ID = "audit-20260301T120000"


class Item(NamedTuple):
    """One judged answer of a made-up run."""

    benchmark: str
    label: str
    key: UnitKey
    sample: str  # the sample ID of the answer as it was stored


def add(
    store: ResultStore,
    probe_id: str,
    benchmark: str = "alpha",
    label: str = "correct",
    *,
    arm: str = "folder-raw",
    repeat: int = 0,
    tta_offset: int = -1,
    method: str = "llm",
    judged: bool = True,
    probe: dict[str, Any] | None = None,
    answer: dict[str, Any] | None = None,
) -> Item:
    """Store a probe, an answer to it and, unless `judged` is false, the judgment."""
    instance = f"inst-of-{probe_id}"
    fields: dict[str, Any] = {
        "probe_id": probe_id,
        "instance_id": instance,
        "question": "What colour is it?",
        "gold_answers": ["blue"],
        "answer_kind": "unanswerable" if label in UNANSWERABLE else "short",
        "category": "single",
        "trust_tags": [],
    }
    made = Probe.model_validate(fields | (probe or {}))
    said: dict[str, Any] = {"status": "answered", "answer": "green", "confidence": 0.5}
    store.add_instance(benchmark, instance, [made], {})
    key = UnitKey(probe_id, arm, repeat, tta_offset)
    store.add_attempt(
        Attempt(
            **key._asdict(),
            instance_id=instance,
            benchmark=benchmark,
            seed=1,
            answer=Answer.model_validate(said | (answer or {})),
        )
    )
    if judged:
        judge(store, key, label, method=method)
    return Item(benchmark, label, key, expected_id(key, stored_answer(store, key)))


def stored_answer(store: ResultStore, key: UnitKey) -> str:
    """The `answer_json` of an attempt, exactly as the table holds it."""
    [row] = store.query(
        "SELECT answer_json FROM attempts "
        'WHERE probe_id = ? AND arm = ? AND "repeat" = ? AND tta_offset = ?',
        list(key),
    )
    return str(row["answer_json"])


def expected_id(key: UnitKey, answer_json: str, run_id: str = RUN_ID) -> str:
    encoded = json.dumps([run_id, *key, answer_json])
    return "s-" + hashlib.sha256(encoded.encode()).hexdigest()[:16]


def judge(store: ResultStore, key: UnitKey, label: str, *, method: str = "llm") -> None:
    judgment = Judgment.model_validate({"label": label, "rationale": "why", "method": method})
    store.add_judgment(key, "judge-model", judgment)


def begin(store: ResultStore, run_id: str = RUN_ID) -> None:
    """Record a run in the store, which is where the run ID of the sample IDs comes from."""
    agent = ModelEndpoint(base_url="http://model.invalid/v1", model="agent-model")
    config = RunConfig(
        run_name="audit",
        models=Models(agent=agent, judge=agent.model_copy(update={"model": "judge-model"})),
        arms=[FolderArm(type="folder", variant="raw")],
        benchmarks={"alpha": {}},
    )
    created = datetime(2026, 3, 1, 12, tzinfo=UTC)
    store.begin_run(config, RunMeta(run_id=run_id, created_at=created, harness_version="0.1.0"))


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "run") as made:
        begin(made)
        yield made


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_ids(path: Path) -> list[str]:
    return [row["sample_id"] for row in read_rows(path)]


def write_csv(
    path: Path,
    rows: Sequence[Sequence[str]],
    header: Sequence[str] = ("sample_id", "human_label"),
    encoding: str = "utf-8-sig",
) -> Path:
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(header)
    writer.writerows(rows)
    path.write_bytes(text.getvalue().encode(encoding))
    return path


def stored_labels(store: ResultStore) -> dict[tuple[str, str, int, int], tuple[str, str]]:
    return {
        (row["probe_id"], row["arm"], row["repeat"], row["tta_offset"]): (row["label"], row["note"])
        for row in store.query("SELECT * FROM human_labels")
    }


# sample_id


KEY_1 = UnitKey("p1", "folder-raw", 0, -1)


@pytest.mark.parametrize(
    ("run_id", "key", "answer_json", "encoded"),
    [
        ("run-1", KEY_1, "{}", '["run-1", "p1", "folder-raw", 0, -1, "{}"]'),
        ("run-2", KEY_1, "{}", '["run-2", "p1", "folder-raw", 0, -1, "{}"]'),
        ("run-1", KEY_1, '{"a":1}', '["run-1", "p1", "folder-raw", 0, -1, "{\\"a\\":1}"]'),
        # The text is taken as it is, not parsed and written again.
        ("run-1", KEY_1, '{ "a": 1 }', '["run-1", "p1", "folder-raw", 0, -1, "{ \\"a\\": 1 }"]'),
        (
            "n-3",
            UnitKey("q-7", "brain", 3, 600),
            '{"b":"ü"}',
            '["n-3", "q-7", "brain", 3, 600, "{\\"b\\":\\"\\u00fc\\"}"]',
        ),
        ("r", UnitKey("né", 'a"b', 12, -1), "", '["r", "n\\u00e9", "a\\"b", 12, -1, ""]'),
    ],
)
def test_sample_id_is_a_prefixed_hash_of_run_key_and_answer(
    run_id: str, key: UnitKey, answer_json: str, encoded: str
) -> None:
    digest = hashlib.sha256(encoded.encode()).hexdigest()[:16]
    assert sample_id(run_id, key, answer_json) == "s-" + digest


def test_audit_error_is_a_value_error() -> None:
    assert issubclass(AuditError, ValueError)


# Export: the file


def test_a_row_shows_the_item_and_leaves_the_human_cells_empty(
    store: ResultStore, tmp_path: Path
) -> None:
    item = add(
        store,
        "p1",
        "locomo",
        "partial",
        probe={
            "question": 'Where, "exactly", does Ann live?\nSay the city.',
            "gold_answers": ["Lyon", "Lyon, France", "Zürich"],
            "category": "multi-hop",
        },
        answer={
            "status": "conflict",
            "answer": "Paris; or Lyon",
            "alternatives": ["Paris", "Lyon"],
        },
    )
    path = tmp_path / "audit.csv"

    assert export_sample(store, path) == 1

    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle))
    assert header == COLUMNS
    assert read_rows(path) == [
        {
            "sample_id": item.sample,
            "benchmark": "locomo",
            "category": "multi-hop",
            "question": 'Where, "exactly", does Ann live?\nSay the city.',
            "unanswerable": "no",
            "gold_answers": "Lyon\nLyon, France\nZürich",
            "conflict": "",
            "status": "conflict",
            "answer": "Paris; or Lyon",
            "alternatives": "Paris\nLyon",
            "human_label": "",
            "note": "",
        }
    ]


def test_no_spreadsheet_reads_a_sample_id_as_a_number(store: ResultStore, tmp_path: Path) -> None:
    # Without a prefix, hex such as "1234e56789012345" would be read as a number.
    for number in range(20):
        add(store, f"p{number}")
    path = tmp_path / "audit.csv"

    export_sample(store, path)

    assert len(read_ids(path)) == 20
    for one in read_ids(path):
        assert re.fullmatch(r"s-[0-9a-f]{16}", one), one


def test_the_sample_id_is_taken_from_the_stored_text_of_the_answer(
    store: ResultStore, tmp_path: Path
) -> None:
    item = add(store, "p1")
    # The same answer, laid out as no serialiser here would write it.
    spaced = '{ "confidence": 0.5,  "status": "answered", "answer": "green" }'
    store.query("UPDATE attempts SET answer_json = ?", [spaced])
    path = tmp_path / "audit.csv"

    export_sample(store, path)

    assert read_ids(path) == [expected_id(item.key, spaced)]
    result = import_labels(store, write_csv(tmp_path / "l.csv", [[read_ids(path)[0], "correct"]]))
    assert result.overall.labelled == 1


def test_an_unanswerable_item_and_empty_lists(store: ResultStore, tmp_path: Path) -> None:
    add(store, "p1", "beta", "hallucinated_premise", probe={"gold_answers": []})
    path = tmp_path / "audit.csv"

    export_sample(store, path)

    [row] = read_rows(path)
    assert row["unanswerable"] == "yes"
    assert (row["gold_answers"], row["alternatives"], row["conflict"]) == ("", "", "")
    assert (row["status"], row["answer"], row["benchmark"]) == ("answered", "green", "beta")


@pytest.mark.parametrize(
    ("conflict", "cell"),
    [
        (ConflictSpec(kind="static", values=["red", "blue"]), "static: red | blue"),
        (
            ConflictSpec(kind="dynamic", values=["Paris", "Lyon", "Nice"], current="Nice"),
            "dynamic: Paris | Lyon | Nice; current: Nice",
        ),
        (
            ConflictSpec(kind="conditional", values=["tea", "coffee"], condition="on Mondays"),
            "conditional: tea | coffee; condition: on Mondays",
        ),
        (
            ConflictSpec(kind="conditional", values=["a", "b"], current="b", condition="at night"),
            "conditional: a | b; current: b; condition: at night",
        ),
    ],
)
def test_the_conflict_cell(
    store: ResultStore, tmp_path: Path, conflict: ConflictSpec, cell: str
) -> None:
    add(store, "p1", probe={"conflict": conflict})
    path = tmp_path / "audit.csv"

    export_sample(store, path)

    assert read_rows(path)[0]["conflict"] == cell


def test_the_file_starts_with_one_byte_order_mark(store: ResultStore, tmp_path: Path) -> None:
    add(store, "p1", answer={"answer": "crème brûlée 東京"})
    path = tmp_path / "audit.csv"

    export_sample(store, path)

    data = path.read_bytes()
    assert data.startswith(codecs.BOM_UTF8 + b"sample_id,")
    assert data.count(codecs.BOM_UTF8) == 1
    assert "crème brûlée 東京" in data.decode("utf-8")


@pytest.mark.parametrize("first", ["=", "+", "-", "@", "\t", "\r"])
def test_cells_that_could_be_formulas_are_quoted(
    store: ResultStore, tmp_path: Path, first: str
) -> None:
    text = f"{first}SUM(A1)"
    add(
        store,
        "p1",
        probe={"question": text, "gold_answers": [text, "two"], "category": text},
        answer={"answer": text, "alternatives": [text]},
    )
    path = tmp_path / "audit.csv"

    export_sample(store, path)

    [row] = read_rows(path)
    for name in ("question", "category", "answer", "alternatives"):
        assert row[name] == "'" + text, name
    assert row["gold_answers"] == f"'{text}\ntwo"


@pytest.mark.parametrize("text", ["a=b", " =1+1", "'=1", "5-3", "mail@example.invalid", "x\n=1"])
def test_other_cells_are_written_as_they_are(store: ResultStore, tmp_path: Path, text: str) -> None:
    add(store, "p1", probe={"gold_answers": ["ok", "=later"]}, answer={"answer": text})
    path = tmp_path / "audit.csv"

    export_sample(store, path)

    [row] = read_rows(path)
    assert row["answer"] == text
    assert row["gold_answers"] == "ok\n=later"


def test_nothing_about_the_judge_or_the_arm_is_in_the_file(
    store: ResultStore, tmp_path: Path
) -> None:
    for number, label in enumerate(ANSWERABLE + UNANSWERABLE):
        probe_id = f"PROBEID-{number}"  # the instance is "inst-of-PROBEID-<n>"
        conflict = ConflictSpec(kind="static", values=["red", "blue"])
        item = add(
            store,
            probe_id,
            label=label,
            arm="ARMNAME",
            repeat=987654321,
            judged=False,
            probe={"conflict": conflict},
        )
        judgment = Judgment(
            label=label,  # type: ignore[arg-type]
            rationale="RATIONALE",
            surfaced_conflict=True,
            method="llm",
            prompt_hash="PROMPTHASH",
        )
        store.add_judgment(item.key, "JUDGEMODEL", judgment)
    path = tmp_path / "audit.csv"

    assert export_sample(store, path) == 6

    text = path.read_text(encoding="utf-8-sig")
    hidden = [*ANSWERABLE, *UNANSWERABLE, "RATIONALE", "JUDGEMODEL", "PROMPTHASH", "ARMNAME"]
    for secret in [*hidden, "987654321", "PROBEID", "inst-of", "True"]:
        assert secret not in text, secret


# Export: which answers


def test_only_model_judged_first_answers_without_errors_are_eligible(
    store: ResultStore, tmp_path: Path
) -> None:
    eligible = add(store, "good")
    add(store, "later", tta_offset=0)
    add(store, "much-later", tta_offset=600)
    add(store, "by-rule", label="abstained_bad", method="rule")
    add(store, "unjudged", judged=False)
    failed = add(store, "judge-failed", judged=False)
    store.add_judgment(failed.key, "judge-model", None, "two invalid replies")
    broken = UnitKey("broken", "folder-raw", 0, -1)
    store.add_instance("alpha", "inst-of-broken", [], {})
    store.add_attempt(
        Attempt(
            **broken._asdict(),
            instance_id="inst-of-good",
            benchmark="alpha",
            seed=1,
            answer=Answer(status="answered", answer="x", confidence=0.5),
            error="timeout",
        )
    )
    # add_judgment refuses an errored attempt, so the left-over row is written directly.
    store.query(
        'INSERT INTO judgments (probe_id, arm, "repeat", tta_offset, label, rationale, method, '
        "judge_model) VALUES (?, ?, ?, ?, 'correct', 'r', 'llm', 'j')",
        list(broken),
    )
    path = tmp_path / "audit.csv"

    assert export_sample(store, path) == 1
    assert read_ids(path) == [eligible.sample]


# Export: the sample


def make_strata(store: ResultStore, *, backwards: bool = False) -> list[Item]:
    """(alpha, correct): 10, (alpha, incorrect): 2, (beta, abstained_ok): 1, (beta, correct): 5.

    Within a stratum the keys differ in probe, arm and repeat, so that all three decide the order.
    """
    wanted: list[tuple[str, str, str, str, int]] = []
    wanted += [
        ("alpha", "correct", probe, arm, repeat)
        for probe in ("a1", "a2")
        for arm in ("brain", "folder-raw")
        for repeat in (0, 2, 10)
    ][:10]
    wanted += [("alpha", "incorrect", f"w{i}", "brain", 0) for i in range(2)]
    wanted += [("beta", "abstained_ok", "u0", "brain", 0)]
    wanted += [("beta", "correct", f"b{i}", "folder-raw", 0) for i in range(5)]
    return [
        add(store, probe, benchmark, label, arm=arm, repeat=repeat)
        for benchmark, label, probe, arm, repeat in (wanted[::-1] if backwards else wanted)
    ]


def expected_ids(items: list[Item], n: int, seed: int) -> list[str]:
    """The sample as the requirements describe it.

    Each shuffled stratum is consumed from the front, and the final shuffle works on the list
    in the order the items were taken.
    """
    strata: dict[tuple[str, str], list[UnitKey]] = {}
    for item in items:
        strata.setdefault((item.benchmark, item.label), []).append(item.key)
    queues = []
    for (benchmark, label), keys in sorted(strata.items()):
        keys = sorted(keys)
        random.Random(f"{seed}:{benchmark}:{label}").shuffle(keys)
        queues.append(keys)
    taken: list[UnitKey] = []
    while len(taken) < n and any(queues):
        for queue in queues:
            if queue and len(taken) < n:
                taken.append(queue.pop(0))
    random.Random(f"{seed}:rows").shuffle(taken)
    samples = {item.key: item.sample for item in items}
    return [samples[key] for key in taken]


# One from each stratum in turn, in the order (alpha, correct), (alpha, incorrect),
# (beta, abstained_ok), (beta, correct); empty strata are skipped.
@pytest.mark.parametrize(
    ("n", "counts"),
    [
        (1, (1, 0, 0, 0)),
        (3, (1, 1, 1, 0)),
        (4, (1, 1, 1, 1)),
        (8, (3, 2, 1, 2)),  # rounds of 4 and 3, then only (alpha, correct)
        (12, (5, 2, 1, 4)),  # 4 + 3 + 2 + 2, then only (alpha, correct)
        (17, (9, 2, 1, 5)),
        (18, (10, 2, 1, 5)),
        (500, (10, 2, 1, 5)),
    ],
)
def test_the_sample_is_stratified(
    store: ResultStore, tmp_path: Path, n: int, counts: tuple[int, int, int, int]
) -> None:
    items = make_strata(store)
    path = tmp_path / "audit.csv"

    assert export_sample(store, path, n=n) == sum(counts)

    by_id = {item.sample: (item.benchmark, item.label) for item in items}
    assert set(read_ids(path)) <= set(by_id)
    found = [by_id[one] for one in read_ids(path)]
    strata = [("alpha", "correct"), ("alpha", "incorrect")]
    strata += [("beta", "abstained_ok"), ("beta", "correct")]
    assert tuple(found.count(stratum) for stratum in strata) == counts
    assert len(set(read_ids(path))) == len(found)


@pytest.mark.parametrize(("n", "seed"), [(1, 0), (8, 0), (8, 1), (8, 12345), (100, 0), (100, 7)])
def test_the_members_and_the_row_order_follow_the_seed(
    store: ResultStore, tmp_path: Path, n: int, seed: int
) -> None:
    items = make_strata(store)
    path = tmp_path / "audit.csv"

    export_sample(store, path, n=n, seed=seed)

    assert read_ids(path) == expected_ids(items, n, seed)


def test_the_defaults_are_100_rows_and_seed_0(store: ResultStore, tmp_path: Path) -> None:
    items = [add(store, f"p{i:03}") for i in range(103)]
    path = tmp_path / "audit.csv"

    assert export_sample(store, path) == 100

    assert read_ids(path) == expected_ids(items, 100, 0)


def test_the_file_does_not_depend_on_the_order_of_storing(tmp_path: Path) -> None:
    contents = []
    for name, backwards in (("one", False), ("two", True)):
        with ResultStore(tmp_path / name) as made:
            begin(made)
            make_strata(made, backwards=backwards)
            export_sample(made, tmp_path / f"{name}.csv", n=9, seed=3)
        contents.append((tmp_path / f"{name}.csv").read_bytes())

    assert contents[0] == contents[1]


# Export: refusals


@pytest.mark.parametrize("content", [b"", b"precious,labels\n1,2\n"])
def test_an_existing_file_is_never_overwritten(
    store: ResultStore, tmp_path: Path, content: bytes
) -> None:
    add(store, "p1")
    path = tmp_path / "audit.csv"
    path.write_bytes(content)

    with pytest.raises(AuditError):
        export_sample(store, path)

    assert path.read_bytes() == content


@pytest.mark.parametrize("n", [0, -1, -100])
def test_n_below_1_is_refused(store: ResultStore, tmp_path: Path, n: int) -> None:
    add(store, "p1")
    path = tmp_path / "audit.csv"

    with pytest.raises(AuditError):
        export_sample(store, path, n=n)

    assert not path.exists()


@pytest.mark.parametrize("ineligible", [False, True])
def test_a_run_without_anything_eligible_is_refused(
    store: ResultStore, tmp_path: Path, ineligible: bool
) -> None:
    if ineligible:
        add(store, "p1", method="rule", label="abstained_bad")
        add(store, "p2", judged=False)
        add(store, "p3", tta_offset=60)
    path = tmp_path / "audit.csv"

    with pytest.raises(AuditError):
        export_sample(store, path)

    assert not path.exists()


# The run of a sample


def test_a_store_without_a_run_cannot_be_audited(tmp_path: Path) -> None:
    path = tmp_path / "audit.csv"
    with ResultStore(tmp_path / "no-run") as made:
        item = add(made, "p1")

        with pytest.raises(AuditError):
            export_sample(made, path)
        assert not path.exists()

        labels = write_csv(tmp_path / "l.csv", [[item.sample, "correct"]])
        with pytest.raises(AuditError):
            import_labels(made, labels)
        assert stored_labels(made) == {}


def test_a_file_of_another_run_is_refused(store: ResultStore, tmp_path: Path) -> None:
    make_judged(store)
    path = tmp_path / "audit.csv"
    export_sample(store, path)
    rows = [[row["sample_id"], "abstained_ok"] for row in read_rows(path)]
    filled = write_csv(tmp_path / "filled.csv", rows)

    with ResultStore(tmp_path / "other") as other:
        begin(other, "audit-20260302T120000")
        make_judged(other)  # the same keys

        with pytest.raises(AuditError) as raised:
            import_labels(other, filled)

        message = str(raised.value).lower()
        for number in (2, 3, 4, 5, 6):
            assert f"row {number}" in message, message
        assert stored_labels(other) == {}


def test_an_old_file_cannot_label_a_replaced_answer(store: ResultStore, tmp_path: Path) -> None:
    kept = add(store, "p1")
    replaced = add(store, "p2")
    path = tmp_path / "audit.csv"
    export_sample(store, path)
    exported = read_ids(path)
    filled = write_csv(tmp_path / "filled.csv", [[one, "correct"] for one in exported])

    store.drop_attempts("inst-of-p2", "folder-raw")
    add(store, "p2", answer={"answer": "something else"})

    with pytest.raises(AuditError) as raised:
        import_labels(store, filled)

    message = str(raised.value).lower()
    assert f"row {exported.index(replaced.sample) + 2}" in message, message
    assert f"row {exported.index(kept.sample) + 2}" not in message, message
    assert stored_labels(store) == {}


# Import


def make_judged(store: ResultStore) -> dict[str, Item]:
    """Five judged answers; the benchmark that sorts last is stored first."""
    wanted = [
        ("b1", "zeta-bench", "partial"),
        ("b2", "zeta-bench", "hallucinated_premise"),
        ("a1", "alpha-bench", "correct"),
        ("a2", "alpha-bench", "incorrect"),
        ("a3", "alpha-bench", "abstained_ok"),
    ]
    return {probe: add(store, probe, benchmark, label) for probe, benchmark, label in wanted}


def ids(items: dict[str, Item]) -> dict[str, str]:
    return {name: item.sample for name, item in items.items()}


def shares(result: ImportResult) -> dict[str, tuple[int, int, float | None]]:
    return {
        name: (one.labelled, one.agreed, one.rate)
        for name, one in [("overall", result.overall), *result.by_benchmark.items()]
    }


# a1, a3 and b1 agree with the judge; a2 and b2 do not.
HUMAN = {
    "a1": "correct",
    "a2": "correct",
    "a3": "abstained_ok",
    "b1": "partial",
    "b2": "abstained_ok",
}
HUMAN_SHARES: dict[str, Any] = {
    "overall": (5, 3, pytest.approx(3 / 5)),
    "alpha-bench": (3, 2, pytest.approx(2 / 3)),
    "zeta-bench": (2, 1, pytest.approx(1 / 2)),
}


def test_an_exported_file_is_filled_in_and_imported(store: ResultStore, tmp_path: Path) -> None:
    items = make_judged(store)
    path = tmp_path / "audit.csv"
    export_sample(store, path)
    names = {one: name for name, one in ids(items).items()}
    rows = read_rows(path)
    assert {row["sample_id"] for row in rows} == set(names)
    for row in rows:
        row["human_label"] = HUMAN[names[row["sample_id"]]]
        row["note"] = "not sure" if names[row["sample_id"]] == "a2" else ""
    write_csv(path, [[row[name] for name in COLUMNS] for row in rows], COLUMNS)

    result = import_labels(store, path)

    assert isinstance(result, ImportResult)
    assert result.skipped == 0
    assert shares(result) == HUMAN_SHARES
    assert list(result.by_benchmark) == ["alpha-bench", "zeta-bench"]
    assert stored_labels(store) == {
        tuple(item.key): (HUMAN[name], "not sure" if name == "a2" else "")
        for name, item in items.items()
    }


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_columns_may_be_moved_added_or_deleted_and_the_mark_may_be_missing(
    store: ResultStore, tmp_path: Path, encoding: str
) -> None:
    given = ids(make_judged(store))
    path = write_csv(
        tmp_path / "labels.csv",
        [[HUMAN[name], "mine, über", given[name]] for name in HUMAN],
        ("human_label", "my_own_column", "sample_id"),
        encoding,
    )

    result = import_labels(store, path)

    assert shares(result) == HUMAN_SHARES
    assert {note for _, note in stored_labels(store).values()} == {""}


def test_case_and_surrounding_white_space_of_a_label_are_ignored(
    store: ResultStore, tmp_path: Path
) -> None:
    items = make_judged(store)
    given = ids(items)
    path = write_csv(
        tmp_path / "labels.csv",
        [
            [given["a1"], "  Correct "],
            [given["a2"], "ABSTAINED_BAD"],
            [given["a3"], "\tHallucinated_Premise\n"],
        ],
    )

    import_labels(store, path)

    assert stored_labels(store) == {
        tuple(items["a1"].key): ("correct", ""),
        tuple(items["a2"].key): ("abstained_bad", ""),
        tuple(items["a3"].key): ("hallucinated_premise", ""),
    }


def test_empty_labels_are_skipped_and_counted(store: ResultStore, tmp_path: Path) -> None:
    items = make_judged(store)
    given = ids(items)
    path = write_csv(
        tmp_path / "labels.csv",
        [
            [given["a1"], "", "a note alone"],
            [given["a2"], "incorrect", ""],
            [given["a3"], "   ", ""],
            [given["b1"], "", ""],
        ],
        ("sample_id", "human_label", "note"),
    )

    result = import_labels(store, path)

    assert result.skipped == 3
    assert shares(result) == {"overall": (1, 1, 1.0), "alpha-bench": (1, 1, 1.0)}
    assert stored_labels(store) == {tuple(items["a2"].key): ("incorrect", "")}


def test_a_file_without_any_label_gives_no_rate(store: ResultStore, tmp_path: Path) -> None:
    make_judged(store)
    path = tmp_path / "audit.csv"
    export_sample(store, path)

    result = import_labels(store, path)

    assert result.skipped == 5
    assert shares(result) == {"overall": (0, 0, None)}
    assert result.by_benchmark == {}
    assert stored_labels(store) == {}


@pytest.mark.parametrize("label", ANSWERABLE)
def test_answerable_items_take_the_four_labels(
    store: ResultStore, tmp_path: Path, label: str
) -> None:
    item = add(store, "p1")
    import_labels(store, write_csv(tmp_path / "l.csv", [[item.sample, label]]))
    assert stored_labels(store) == {tuple(item.key): (label, "")}


@pytest.mark.parametrize("label", UNANSWERABLE)
def test_unanswerable_items_take_the_two_labels(
    store: ResultStore, tmp_path: Path, label: str
) -> None:
    item = add(store, "p1", label="abstained_ok")
    import_labels(store, write_csv(tmp_path / "l.csv", [[item.sample, label]]))
    assert stored_labels(store) == {tuple(item.key): (label, "")}


@pytest.mark.parametrize(
    ("judged", "given"),
    [("correct", label) for label in UNANSWERABLE]
    + [("abstained_ok", label) for label in ANSWERABLE],
)
def test_a_label_that_does_not_fit_the_item_is_refused(
    store: ResultStore, tmp_path: Path, judged: str, given: str
) -> None:
    item = add(store, "p1", label=judged)
    path = write_csv(tmp_path / "l.csv", [[item.sample, given]])

    with pytest.raises(AuditError, match=r"(?i)\brow 2\b"):
        import_labels(store, path)

    assert stored_labels(store) == {}


@pytest.mark.parametrize("bad", ["unknown id", "unknown label", "unfitting label", "repeated"])
def test_one_bad_row_is_named_and_nothing_is_stored(
    store: ResultStore, tmp_path: Path, bad: str
) -> None:
    given = ids(make_judged(store))
    last = {
        "unknown id": [UNKNOWN_ID, "correct"],
        "unknown label": [given["a2"], "right"],
        "unfitting label": [given["a2"], "abstained_ok"],
        "repeated": [given["a1"], "correct"],
    }[bad]
    path = write_csv(tmp_path / "l.csv", [[given["b1"], "partial"], [given["a1"], "correct"], last])

    with pytest.raises(AuditError, match=r"(?i)\brow 4\b"):
        import_labels(store, path)

    assert stored_labels(store) == {}


def test_all_bad_rows_are_listed_and_earlier_labels_stay(
    store: ResultStore, tmp_path: Path
) -> None:
    items = make_judged(store)
    given = ids(items)
    import_labels(store, write_csv(tmp_path / "first.csv", [[given["a1"], "partial"]]))
    path = write_csv(
        tmp_path / "second.csv",
        [
            [given["a1"], "correct"],  # row 2, good
            [UNKNOWN_ID, "correct"],  # row 3
            [given["a2"], "wrong"],  # row 4
            [given["b2"], "correct"],  # row 5: b2 is unanswerable
            [given["b1"], "partial"],  # row 6, good
            [given["a1"], "correct"],  # row 7: repeats row 2
        ],
    )

    with pytest.raises(AuditError) as raised:
        import_labels(store, path)

    message = str(raised.value).lower()
    for number in (3, 4, 5, 7):
        assert f"row {number}" in message, message
    assert "row 6" not in message
    assert stored_labels(store) == {tuple(items["a1"].key): ("partial", "")}


def test_rows_are_counted_as_csv_records_not_as_lines(store: ResultStore, tmp_path: Path) -> None:
    given = ids(make_judged(store))
    path = write_csv(
        tmp_path / "l.csv",
        [[given["a1"], "correct", "one\ntwo\nthree"], [given["a2"], "wrong", ""]],
        ("sample_id", "human_label", "note"),
    )

    with pytest.raises(AuditError) as raised:
        import_labels(store, path)

    message = str(raised.value).lower()
    assert "row 3" in message
    assert "row 5" not in message


@pytest.mark.parametrize(
    ("header", "missing"),
    [
        (("sample_id", "note"), "human_label"),
        (("human_label", "note"), "sample_id"),
    ],
)
@pytest.mark.parametrize("with_rows", [False, True])
def test_a_missing_column_is_refused(
    store: ResultStore,
    tmp_path: Path,
    header: tuple[str, str],
    missing: str,
    with_rows: bool,
) -> None:
    make_judged(store)
    path = write_csv(tmp_path / "l.csv", [["correct", "x"]] if with_rows else [], header)

    with pytest.raises(AuditError, match=missing):
        import_labels(store, path)

    assert stored_labels(store) == {}


def test_an_empty_file_is_refused(store: ResultStore, tmp_path: Path) -> None:
    make_judged(store)
    path = tmp_path / "l.csv"
    path.write_bytes(b"")

    with pytest.raises(AuditError):
        import_labels(store, path)


@contextmanager
def field_limit(limit: int) -> Iterator[None]:
    """Set the limit of `csv`, which is global to the process, for the block only."""
    before = csv.field_size_limit(limit)
    try:
        yield
    finally:
        csv.field_size_limit(before)


def label_long_sample(path: Path, label: str, note: str = "") -> None:
    """Fill the first row of a file whose cells are longer than `csv` reads by default."""
    with field_limit(10_000_000):
        rows = read_rows(path)
        rows[0]["human_label"] = label
        rows[0]["note"] = note
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


# 131,072 is what `csv` takes by default; the other limit is one a caller may have set.
@pytest.mark.parametrize("limit", [1_000, 131_072])
@pytest.mark.parametrize(
    ("question", "answer", "note"),
    [
        ("What?", "a" * 131_073, ""),
        ("q" * 200_000, "short", ""),
        ("What?", 'line, "quoted"\n' * 20_000, "n" * 150_000),
    ],
    ids=["answer", "question", "note"],
)
def test_an_exported_sample_with_long_cells_can_be_imported(
    store: ResultStore, tmp_path: Path, question: str, answer: str, note: str, limit: int
) -> None:
    item = add(store, "p1", probe={"question": question}, answer={"answer": answer})
    path = tmp_path / "sample.csv"
    export_sample(store, path)
    label_long_sample(path, "partial", note)

    with field_limit(limit):
        result = import_labels(store, path)
        assert csv.field_size_limit() == limit

    assert (result.overall.labelled, result.overall.agreed, result.skipped) == (1, 0, 0)
    assert stored_labels(store) == {tuple(item.key): ("partial", note)}


def test_a_failed_import_leaves_the_field_limit_as_it_was(
    store: ResultStore, tmp_path: Path
) -> None:
    add(store, "p1", answer={"answer": "a" * 200_000})
    path = tmp_path / "sample.csv"
    export_sample(store, path)
    label_long_sample(path, "no-such-label")
    unclosed = tmp_path / "unclosed.csv"
    unclosed.write_text('sample_id,human_label\n"never closed', encoding="utf-8")

    with field_limit(2_000):
        # The long file is read to its end: the fault found is the label, in row 2.
        with pytest.raises(AuditError, match="row 2"):
            import_labels(store, path)
        assert csv.field_size_limit() == 2_000
        with pytest.raises(AuditError):
            import_labels(store, unclosed)
        assert csv.field_size_limit() == 2_000
        with pytest.raises(FileNotFoundError):
            import_labels(store, tmp_path / "absent.csv")
        assert csv.field_size_limit() == 2_000

    assert stored_labels(store) == {}


def test_a_file_that_is_not_utf_8_is_refused(store: ResultStore, tmp_path: Path) -> None:
    items = make_judged(store)
    # A valid label in the file, so that an import that goes on would store it. The accented
    # letter is the single byte 0xE9 in cp1252, which is not UTF-8.
    path = write_csv(
        tmp_path / "l.csv",
        [[ids(items)["a1"], "correct", "caf\u00e9"]],
        header=("sample_id", "human_label", "note"),
        encoding="cp1252",
    )

    with field_limit(2_000):
        with pytest.raises(AuditError, match="UTF-8") as raised:
            import_labels(store, path)
        assert csv.field_size_limit() == 2_000

    # UnicodeDecodeError is a ValueError too, as AuditError is.
    assert type(raised.value) is AuditError
    assert stored_labels(store) == {}


def test_importing_again_replaces_and_keeps(store: ResultStore, tmp_path: Path) -> None:
    items = make_judged(store)
    given = ids(items)
    header = ("sample_id", "human_label", "note")
    first = [[given["a1"], "incorrect", "old"], [given["b1"], "partial", "kept"]]
    first += [[given["a3"], "abstained_ok", "stays"]]
    import_labels(store, write_csv(tmp_path / "1.csv", first, header))
    second = [[given["a1"], "correct", "new"], [given["a2"], "incorrect", ""]]
    second += [[given["a3"], "", ""]]

    result = import_labels(store, write_csv(tmp_path / "2.csv", second, header))

    assert result.skipped == 1
    assert shares(result) == {
        "overall": (4, 4, 1.0),
        "alpha-bench": (3, 3, 1.0),
        "zeta-bench": (1, 1, 1.0),
    }
    assert stored_labels(store) == {
        tuple(items["a1"].key): ("correct", "new"),
        tuple(items["a2"].key): ("incorrect", ""),
        tuple(items["a3"].key): ("abstained_ok", "stays"),
        tuple(items["b1"].key): ("partial", "kept"),
    }


# Agreement


def test_agreement_without_labels(store: ResultStore) -> None:
    make_judged(store)

    result = agreement(store)

    assert shares(result) == {"overall": (0, 0, None)}
    assert result.by_benchmark == {}
    assert result.skipped == 0


def test_agreement_is_computed_from_what_is_stored(store: ResultStore, tmp_path: Path) -> None:
    given = ids(make_judged(store))
    rows = [[given[name], label] for name, label in HUMAN.items()]
    import_labels(store, write_csv(tmp_path / "l.csv", [*rows]))

    result = agreement(store)

    assert result.skipped == 0
    assert shares(result) == HUMAN_SHARES
    assert list(result.by_benchmark) == ["alpha-bench", "zeta-bench"]


def test_agreement_follows_the_present_judgment(store: ResultStore, tmp_path: Path) -> None:
    items = make_judged(store)
    given = ids(items)
    rows = [[given[name], label] for name, label in HUMAN.items()]
    import_labels(store, write_csv(tmp_path / "l.csv", rows))

    judge(store, items["a2"].key, "correct")  # now agrees
    store.add_judgment(items["a1"].key, "judge-model", None, "failed")  # left out
    store.drop_attempts("inst-of-b2", "folder-raw")  # its answer is gone, and its label

    # Judging again keeps the label.
    assert set(stored_labels(store)) == {
        tuple(items[name].key) for name in ("a1", "a2", "a3", "b1")
    }
    # alpha: a2 and a3, both agree; zeta: b1 agrees.
    assert shares(agreement(store)) == {
        "overall": (3, 3, 1.0),
        "alpha-bench": (2, 2, 1.0),
        "zeta-bench": (1, 1, 1.0),
    }


def test_a_new_answer_under_the_same_key_has_no_old_label(
    store: ResultStore, tmp_path: Path
) -> None:
    item = add(store, "p1")
    import_labels(store, write_csv(tmp_path / "l.csv", [[item.sample, "correct"]]))

    store.drop_attempts("inst-of-p1", "folder-raw")
    add(store, "p1", answer={"answer": "another"})

    assert shares(agreement(store)) == {"overall": (0, 0, None)}


def test_the_results_are_frozen() -> None:
    share = Agreement(labelled=4, agreed=1, rate=0.25)
    result = ImportResult(overall=share, by_benchmark={"a": share}, skipped=2)

    with pytest.raises(ValidationError):
        share.agreed = 2
    with pytest.raises(ValidationError):
        result.skipped = 0
