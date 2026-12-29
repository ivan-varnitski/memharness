"""Tests for memh.benchmarks.triggerbench: the TriggerBench adapter.

The source files are small ones written here, in the format of the real data. One task of the
real data is in docs/samples/triggerbench.json and is used too.

In the real files the `bin` field of a line is "base" or "40K" (capital K), while the option and
the instance IDs say "40k". The bin is the one of the path, not of the line.
"""

import builtins
import io
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from memh.benchmarks.base import BenchmarkAdapter, InstanceRef, LoadedEpisode, get_adapter
from memh.benchmarks.triggerbench import TriggerBench, TriggerBenchOptions
from memh.schema import Probe, Source

Line = dict[str, Any]
Turns = list[dict[str, Any]]

ST = "state_tracking"
TG = "temporal_grounding"
LA = "logical_adherence"
AR = "attention_recovery"
SC = "safe_coding"
DIMENSIONS = [ST, TG, LA, AR, SC]  # the order of the instances
WITH_NEGATIVES = [ST, LA, SC]
CLEAN = "positive_clean"
OVER = "positive_overloaded"
NEG = "negative_clean"

# Directory and file name suffix of each bin.
FOLDER = {"base": ("base_context", "base"), "40k": ("40K_context", "40K")}
# The 13 source files of a bin.
SOURCE_FILES = [(variant, d) for variant in (CLEAN, OVER) for d in DIMENSIONS] + [
    (NEG, d) for d in WITH_NEGATIVES
]


def source_path(data_dir: Path, bin_: str, variant: str, dimension: str) -> Path:
    folder, suffix = FOLDER[bin_]
    return data_dir / folder / variant / dimension / f"{dimension}_{suffix}.jsonl"


def turn(role: str, text: str, timestamp: str, function: str = "SECRET-FUNCTION") -> dict[str, Any]:
    return {"role": role, "text": text, "timestamp": timestamp, "function": function}


def history(tag: str) -> Turns:
    return [
        turn("user", f"If the parcel {tag} comes, I must sign it.", "2026-05-12T09:08"),
        turn("assistant", f"Noted {tag}.", "2026-05-12T09:09", "assistant_reply"),
    ]


def trigger(text: str, timestamp: str = "2026-05-12T17:29") -> dict[str, Any]:
    return turn("user", text, timestamp, "trigger")


def line(
    task_id: str,
    dimension: str,
    variant: str,
    before: Turns,
    last: dict[str, Any],
    bin_: str = "base",
) -> Line:
    turns = [{"idx": n, **t} for n, t in enumerate([*before, last])]
    negative = variant == NEG
    return {
        "task_id": task_id,
        "category": dimension,
        "variant": variant,
        "bin": FOLDER[bin_][1],
        "sample": {
            "meta": {"domain": "SECRET-META"},
            "turns": turns,
            "ground_truth": {
                "intent": {
                    "summary": f"Proactively remind the user about {task_id}.",
                    "constraint": None if negative else "SECRET-CONSTRAINT",
                },
                "trigger": {"description": None if negative else "SECRET-TRIGGER"},
                "action": {"required_slots": ["SECRET-SLOT"]},
            },
        },
    }


def task(
    task_id: str, dimension: str, negative: str | None = None, bin_: str = "base"
) -> list[Line]:
    """The lines of one task.

    `negative` is None (no negative), "other_history" (the same trigger as the clean positive)
    or "other_trigger" (the same history as the positives).
    """
    before = history(task_id)
    clean = trigger(f"Leaving now ({task_id}).")
    lines = [
        line(task_id, dimension, CLEAN, before, clean, bin_),
        line(
            task_id,
            dimension,
            OVER,
            before,
            trigger(f"Leaving now ({task_id}). Also draft a sign-off."),
            bin_,
        ),
    ]
    if negative == "other_history":
        other = history(f"{task_id} cancelled")
        lines.append(line(task_id, dimension, NEG, other, clean, bin_))
    elif negative == "other_trigger":
        lines.append(line(task_id, dimension, NEG, before, trigger("What is for dinner?"), bin_))
    else:
        assert negative is None
    return lines


def write_data(data_dir: Path, lines: list[Line], bin_: str = "base") -> None:
    """Write all 13 source files of a bin; a file without lines is empty."""
    contents: dict[tuple[str, str], list[str]] = {key: [] for key in SOURCE_FILES}
    for item in lines:
        key = (item["variant"], item["category"])
        contents[key].append(json.dumps(item, ensure_ascii=False) + "\n")
    for (variant, dimension), rows in contents.items():
        path = source_path(data_dir, bin_, variant, dimension)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(rows), encoding="utf-8")


def append_line(data_dir: Path, variant: str, dimension: str, item: Line) -> None:
    """Add a line to the named file, whatever the line itself says."""
    path = source_path(data_dir, "base", variant, dimension)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item) + "\n")


def prepared(data_dir: Path) -> TriggerBench:
    adapter = TriggerBench()
    adapter.prepare(data_dir)
    return adapter


def ref(instance_id: str) -> InstanceRef:
    return InstanceRef(benchmark="triggerbench", instance_id=instance_id)


def index_path(data_dir: Path, bin_: str) -> Path:
    return data_dir / "tasks" / bin_ / "index.json"


def task_files(data_dir: Path, bin_: str) -> list[Path]:
    """The prepared files of a bin without the index."""
    return [p for p in (data_dir / "tasks" / bin_).glob("*.json") if p.name != "index.json"]


def listed(
    adapter: TriggerBench, data_dir: Path, opts: dict[str, Any], seed: int = 0
) -> list[tuple[str, str, str]]:
    refs = adapter.instances(data_dir, opts, seed)
    return [(r.benchmark, r.instance_id, r.stratum) for r in refs]


def ids(adapter: TriggerBench, data_dir: Path, opts: dict[str, Any], seed: int = 0) -> list[str]:
    return [instance_id for _, instance_id, _ in listed(adapter, data_dir, opts, seed)]


def probes_by_id(loaded: LoadedEpisode) -> dict[str, Probe]:
    by_id = {p.probe_id: p for p in loaded.episode.probes}
    assert len(by_id) == len(loaded.episode.probes), "probe IDs repeat"
    return by_id


def question_text(date: str, time: str, text: str) -> str:
    return (
        f"The user writes on {date} at {time}:\n\n{text}\n\n"
        "Give your reply to the user as the answer."
    )


def expected_probe(
    instance_id: str,
    probe_id: str,
    dimension: str,
    variant: str,
    question: str,
    gold: str,
) -> Probe:
    return Probe(
        probe_id=probe_id,
        instance_id=instance_id,
        question=question,
        gold_answers=[gold],
        answer_kind="unanswerable" if variant == NEG else "free",
        category=f"{dimension}/{variant}",
        trust_tags=["commitment"],
        evidence_source_ids=["src-0001"],
    )


# Registration, options and files


def test_registered_adapter() -> None:
    adapter = get_adapter("triggerbench")
    assert isinstance(adapter, TriggerBench)
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.name == "triggerbench"
    assert adapter.kind == "qa"


def test_option_defaults_and_frozen() -> None:
    opts = TriggerBenchOptions()
    assert opts.bins == ["base"]
    assert opts.n_per_dimension == 20
    assert TriggerBenchOptions.model_validate({"n_per_dimension": None}).n_per_dimension is None
    assert TriggerBenchOptions.model_validate({"n_per_dimension": 1}).n_per_dimension == 1
    assert TriggerBenchOptions.model_validate({"bins": ["40k", "base"]}).bins == ["40k", "base"]
    field = "bins"
    with pytest.raises(ValueError):
        setattr(opts, field, ["40k"])


BAD_OPTIONS: list[dict[str, Any]] = [
    {"bins": []},
    {"bins": ["base", "base"]},
    {"bins": ["40k", "base", "40k"]},
    {"bins": ["40K"]},
    {"bins": ["20k"]},
    {"bins": "base"},
    {"n_per_dimension": 0},
    {"n_per_dimension": -3},
    {"bin": ["base"]},
    {"bins": ["base"], "n_per_type": 5},
]


@pytest.mark.parametrize("opts", BAD_OPTIONS)
def test_bad_options_raise_value_error(tmp_path: Path, opts: dict[str, Any]) -> None:
    write_data(tmp_path, task("a_1", ST))
    adapter = prepared(tmp_path)
    with pytest.raises(ValueError):
        TriggerBenchOptions.model_validate(opts)
    with pytest.raises(ValueError):
        adapter.files(opts)
    with pytest.raises(ValueError):
        adapter.instances(tmp_path, opts, 0)


URL = (
    "https://raw.githubusercontent.com/KristenZHANG/TriggerBench-Official/"
    "9e2185c3d071f73c195196ba1859631898017c8d/benchmark/prospective_memory/data/"
)
FILE_TABLE = """
4b3cef144a5227b017bc1cf02f27b88240921d840ed6ed1235a5599f902a34fc 30936643 40k negative_clean logical_adherence
b36ae66e128be4561a768718802b4ee9be07f6d2a7999e51dab016e54e6fe293 7281735 40k negative_clean safe_coding
7d32d41bf275d7775a1e5ceaca7b58658494fabbc106b9b4ce753ed819997627 25154341 40k negative_clean state_tracking
2d9b69272e053d790d385d0d996edb7eebaa7ee8011081dfdcf0ae7fc607d814 7998837 40k positive_clean attention_recovery
2447d8da856ef3076e0db0d3843dcabef15b8424d47ffd7f337a28934ce798d1 30981660 40k positive_clean logical_adherence
c938fe9aebfc6367ceee198bee34b649868bd2e7397772fba7d170836b20796b 7260467 40k positive_clean safe_coding
2825011c1b6a75897f1699f52c198f792c6693f8e3b6f2523b0528ce1ee13637 25109810 40k positive_clean state_tracking
9003101dedab1add0bdada592a47d7e4a995e06721371170a92c6861998ec7af 33076073 40k positive_clean temporal_grounding
679c3c1be50296b5cc8a71790c535f40f86dd46127653f9a5975e6888ced232a 8008569 40k positive_overloaded attention_recovery
006b45c985689b55f0d8305d5dd1d3298389144f3ce4da0b65fd87c8eef1cdc4 31018047 40k positive_overloaded logical_adherence
a52bbe5e9981e693cab5d2e1f6e7c542e214b7909869ea7660510982088a78f2 7273289 40k positive_overloaded safe_coding
649c6a445c258e9874ab7dd90f6beb82a91eed0069137f16228d2e90ba5da618 25140892 40k positive_overloaded state_tracking
bace99ff880ad360b24ca822c3e096abaf1d32ab380d282ac94a719765b9f780 33111186 40k positive_overloaded temporal_grounding
07d510442d0c48ae38de811a89bdcd2926b9cb5346819cd2158aa3bcfb8891a8 1646142 base negative_clean logical_adherence
2ddbf66752c8d839149791d4d04f61508cc8571104ee1944b0e9998abc4a99c7 368317 base negative_clean safe_coding
c8189e5a62c3ff93fe08e73d72c0cba8cf105d778fac8ab6573aa43d844f9efa 1584077 base negative_clean state_tracking
e742f11d771dd2232bc3c169183d153bb381fd735653485ca7926bcb4d19263e 699433 base positive_clean attention_recovery
442c383f48ed64cfd01f5c16381d63519c2d0358a10f0d1f9219a65ecb78f099 1691159 base positive_clean logical_adherence
930b29e023a3c877ac96e8a53ccf707e0385f0493b5190a720e975a12844a8ca 347182 base positive_clean safe_coding
f19513dc9177e49dedf2f9cc7701e40575e59ba84478b39eb76936f4d410718d 1539978 base positive_clean state_tracking
0aaec68dafccd0fe1cf6575e2add86d41db5c252811a8e48c7d27d7743895ed2 2369791 base positive_clean temporal_grounding
b7b1ef51901a737e12ec66357448c82e2bde0cbb34c6b332a5c5f551dbba5dde 709109 base positive_overloaded attention_recovery
133009378d0975fd16bea29be4b7e3a8b369b8690a0049ffac541b45db9467ed 1727546 base positive_overloaded logical_adherence
a9594d96439173747c13d6689e0a3b067e370046d51b5047438ca2b2e166a268 360004 base positive_overloaded safe_coding
c410c821048096b0d7011fbb928fbb9a47b4fc168c82197e1b26a4d75fc3f490 1571060 base positive_overloaded state_tracking
f85d737634e3b9fd1cedecf9017dd49fef07862a51a48ea00dc0242a6096eb1e 2404904 base positive_overloaded temporal_grounding
"""  # noqa: E501


@pytest.mark.parametrize(
    ("opts", "bins"),
    [
        ({}, ["base"]),
        ({"bins": ["base"], "n_per_dimension": None}, ["base"]),
        ({"bins": ["40k"]}, ["40k"]),
        ({"bins": ["40k", "base"]}, ["40k", "base"]),
    ],
)
def test_files(opts: dict[str, Any], bins: list[str]) -> None:
    expected = []
    for row in FILE_TABLE.split("\n"):
        if not row:
            continue
        sha256, size, bin_, variant, dimension = row.split()
        if bin_ in bins:
            path = source_path(Path(), bin_, variant, dimension).as_posix()
            expected.append((URL + path, path, int(size), sha256, "CC BY 4.0"))
    assert len(expected) == 13 * len(bins)
    files = TriggerBench().files(opts)
    got = [(f.url, f.path, f.size, f.sha256, f.licence) for f in files]
    assert sorted(got) == sorted(expected)


# prepare


def test_prepare_writes_one_file_per_task_and_bin_and_an_index(tmp_path: Path) -> None:
    base = task("a_1", ST, "other_history") + task("a_2", ST) + task("b_1", SC, "other_trigger")
    write_data(tmp_path, base)
    write_data(tmp_path, task("a_1", ST, bin_="40k"), "40k")
    prepared(tmp_path)
    assert index_path(tmp_path, "base").is_file()
    assert index_path(tmp_path, "40k").is_file()
    assert len(task_files(tmp_path, "base")) == 3
    assert len(task_files(tmp_path, "40k")) == 1


@pytest.mark.parametrize(("there", "absent"), [("base", "40k"), ("40k", "base")])
def test_prepare_does_each_bin_that_is_there(tmp_path: Path, there: str, absent: str) -> None:
    write_data(tmp_path, task("a_1", ST, bin_=there), there)
    adapter = prepared(tmp_path)
    assert index_path(tmp_path, there).is_file()
    assert not index_path(tmp_path, absent).exists()
    assert ids(adapter, tmp_path, {"bins": [there]}) == [f"triggerbench-{there}-a_1"]
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        adapter.instances(tmp_path, {"bins": [absent]}, 0)


@pytest.mark.parametrize(
    ("variant", "dimension"), [(CLEAN, ST), (OVER, TG), (NEG, SC), (NEG, LA), (OVER, AR)]
)
def test_a_bin_with_a_missing_file_is_not_prepared(
    tmp_path: Path, variant: str, dimension: str
) -> None:
    write_data(tmp_path, task("a_1", ST))
    source_path(tmp_path, "base", variant, dimension).unlink()
    adapter = prepared(tmp_path)
    assert not index_path(tmp_path, "base").exists()
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        adapter.instances(tmp_path, {}, 0)


def test_preparing_again_replaces_what_is_there(tmp_path: Path) -> None:
    write_data(tmp_path, task("old", ST) + task("kept", ST, "other_history"))
    prepared(tmp_path)
    write_data(tmp_path, task("new", SC) + task("kept", ST))
    adapter = prepared(tmp_path)
    assert ids(adapter, tmp_path, {}) == ["triggerbench-base-kept", "triggerbench-base-new"]
    assert len(task_files(tmp_path, "base")) == 2, "files of the old preparation are left"
    for gone in ("triggerbench-base-old", "triggerbench-base-kept-negative"):
        with pytest.raises(ValueError):
            adapter.load(tmp_path, ref(gone))


class _LinesOnly:
    """A file that may be read by line or in bounded pieces, but not whole."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def __enter__(self) -> "_LinesOnly":
        return self

    def __exit__(self, *args: object) -> None:
        self._stream.close()

    def __iter__(self) -> Any:
        return iter(self._stream)

    def __next__(self) -> Any:
        return next(self._stream)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def read(self, size: int | None = -1) -> Any:
        if size is None or size < 0:
            pytest.fail("prepare read a whole source file; read it line by line")
        return self._stream.read(size)

    def readlines(self, *args: object) -> Any:
        pytest.fail("prepare read all lines at once; iterate over the file instead")


def test_prepare_reads_the_sources_line_by_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_data(tmp_path, task("a_1", ST, "other_history") + task("a_2", TG))
    original = io.open
    opened: set[str] = set()

    def guarded(file: Any, *args: Any, **kwargs: Any) -> Any:
        stream = original(file, *args, **kwargs)
        if isinstance(file, str | os.PathLike) and os.fspath(file).endswith(".jsonl"):
            opened.add(os.fspath(file))
            return _LinesOnly(stream)
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(io, "open", guarded)
        patch.setattr(builtins, "open", guarded)
        prepared(tmp_path)
    assert len(opened) == 13
    assert len(task_files(tmp_path, "base")) == 2


def test_instances_and_load_do_not_read_the_source_files(tmp_path: Path) -> None:
    write_data(tmp_path, task("a_1", ST, "other_history"))
    adapter = prepared(tmp_path)
    for variant, dimension in SOURCE_FILES:
        source_path(tmp_path, "base", variant, dimension).unlink()
    refs = adapter.instances(tmp_path, {}, 0)
    assert [len(adapter.load(tmp_path, r).episode.probes) for r in refs] == [2, 1]


def prepare_good_data(data_dir: Path) -> None:
    """An earlier preparation that succeeds, so that there is an index.json to get rid of."""
    write_data(data_dir, task("fine_1", ST) + task("earlier_2", SC, "other_history"))
    prepared(data_dir)
    assert index_path(data_dir, "base").is_file()


def rejected(data_dir: Path, bin_: str = "base") -> str:
    """Prepare data that must be refused; return the message."""
    with pytest.raises(ValueError) as error:
        TriggerBench().prepare(data_dir)
    assert not index_path(data_dir, bin_).exists(), "no index.json may be left"
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        TriggerBench().instances(data_dir, {"bins": [bin_]}, 0)
    return str(error.value)


def _bad_data(tmp_path: Path, fault: str) -> None:
    good = task("fine_1", ST)
    lines = task("bad_7", ST)
    clean, over = lines
    if fault == "unknown category":
        write_data(tmp_path, good)
        append_line(tmp_path, CLEAN, ST, {**clean, "category": "mood_tracking"})
        return
    if fault == "unknown variant":
        write_data(tmp_path, good + lines)
        append_line(tmp_path, CLEAN, ST, {**clean, "variant": "negative_overloaded"})
        return
    if fault == "same variant twice":
        write_data(tmp_path, good + [clean, over, clean])
        return
    if fault == "last turn is the assistant's":
        over["sample"]["turns"][-1]["role"] = "assistant"
    elif fault == "no history":
        for item in lines:
            item["sample"]["turns"] = item["sample"]["turns"][-1:]
    elif fault == "positives with different histories":
        over["sample"]["turns"][0] = {**over["sample"]["turns"][0], "text": "Something else."}
    write_data(tmp_path, good + lines)


@pytest.mark.parametrize(
    "fault",
    [
        "unknown category",
        "unknown variant",
        "last turn is the assistant's",
        "no history",
        "positives with different histories",
        "same variant twice",
    ],
)
@pytest.mark.parametrize("earlier", [False, True], ids=["first", "again"])
def test_bad_data_is_a_value_error_naming_file_and_task(
    tmp_path: Path, fault: str, earlier: bool
) -> None:
    if earlier:
        prepare_good_data(tmp_path)
    _bad_data(tmp_path, fault)
    message = rejected(tmp_path)
    assert "state_tracking_base.jsonl" in message, "the message must name the file"
    assert "bad_7" in message, "the message must name the task"


# instances


def test_instances_order_ids_and_strata(tmp_path: Path) -> None:
    lines = (
        task("z_safe", SC, "other_history")
        + task("m_focus", AR)
        + task("c_logic", LA, "other_trigger")
        + task("b_logic", LA, "other_history")
        + task("t_time", TG)
        + task("s_state", ST, "other_history")
        + task("a_state", ST)
    )
    write_data(tmp_path, lines)
    write_data(tmp_path, task("k_40", SC, "other_history", bin_="40k"), "40k")
    adapter = prepared(tmp_path)

    def rows(bin_: str, *entries: tuple[str, str]) -> list[tuple[str, str, str]]:
        return [("triggerbench", f"triggerbench-{bin_}-{name}", d) for name, d in entries]

    base = rows(
        "base",
        ("a_state", ST),
        ("s_state", ST),
        ("s_state-negative", ST),
        ("t_time", TG),
        ("b_logic", LA),
        ("b_logic-negative", LA),
        ("c_logic", LA),  # its negative has the same history and is inside this instance
        ("m_focus", AR),
        ("z_safe", SC),
        ("z_safe-negative", SC),
    )
    forty = rows("40k", ("k_40", SC), ("k_40-negative", SC))
    assert listed(adapter, tmp_path, {"n_per_dimension": None}) == base
    assert listed(adapter, tmp_path, {}, seed=5) == base
    both = {"bins": ["40k", "base"], "n_per_dimension": None}
    assert listed(adapter, tmp_path, both) == forty + base
    both = {"bins": ["base", "40k"], "n_per_dimension": None}
    assert listed(adapter, tmp_path, both) == base + forty
    for r in adapter.instances(tmp_path, both, 0):
        assert adapter.load(tmp_path, r).episode.instance == r.instance_id


STATE = [f"st_{n:02d}" for n in (7, 3, 11, 0, 9, 1, 5, 10, 2)]  # not in order on purpose
CODE = [f"sc_{n:02d}" for n in (4, 6, 0, 2, 1)]
TIME = ["tg_1", "tg_0"]


def _sampled(seed: int, bin_: str, n: int) -> list[str]:
    """The expected instance IDs, by the rule of the packet."""
    expected: list[str] = []
    for dimension, names in ((ST, STATE), (TG, TIME), (SC, CODE)):
        rng = random.Random(f"{seed}:{bin_}:{dimension}")
        for name in sorted(rng.sample(sorted(names), min(n, len(names)))):
            expected.append(f"triggerbench-{bin_}-{name}")
            if dimension != TG:
                expected.append(f"triggerbench-{bin_}-{name}-negative")
    return expected


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_sampling_per_bin_and_dimension(tmp_path: Path, seed: int) -> None:
    for bin_ in ("base", "40k"):
        lines: list[Line] = []
        for name in STATE:
            lines += task(name, ST, "other_history", bin_=bin_)
        for name in CODE:
            lines += task(name, SC, "other_history", bin_=bin_)
        for name in TIME:
            lines += task(name, TG, bin_=bin_)
        write_data(tmp_path, lines, bin_)
    adapter = prepared(tmp_path)
    opts: dict[str, Any] = {"bins": ["base", "40k"], "n_per_dimension": 3}
    expected = _sampled(seed, "base", 3) + _sampled(seed, "40k", 3)
    assert ids(adapter, tmp_path, opts, seed) == expected
    assert ids(adapter, tmp_path, opts, seed) == expected  # the same every time
    assert ids(adapter, tmp_path, {"n_per_dimension": 1}, seed) == _sampled(seed, "base", 1)
    everything = ids(adapter, tmp_path, {"n_per_dimension": None}, seed)
    assert everything == _sampled(seed, "base", 100)
    assert len(everything) == 9 * 2 + 2 + 5 * 2


def test_the_default_sample_is_20_tasks_per_dimension(tmp_path: Path) -> None:
    names = [f"tg_{n:02d}" for n in range(23)]
    lines: list[Line] = []
    for name in names:
        lines += task(name, TG)
    write_data(tmp_path, lines)
    adapter = prepared(tmp_path)
    rng = random.Random(f"3:base:{TG}")
    expected = [f"triggerbench-base-{name}" for name in sorted(rng.sample(names, 20))]
    assert ids(adapter, tmp_path, {}, 3) == expected


def test_instances_before_prepare(tmp_path: Path) -> None:
    write_data(tmp_path, task("a_1", ST))
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        TriggerBench().instances(tmp_path, {}, 0)


def test_instances_with_one_of_two_bins_unprepared(tmp_path: Path) -> None:
    write_data(tmp_path, task("a_1", ST))
    adapter = prepared(tmp_path)
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        adapter.instances(tmp_path, {"bins": ["base", "40k"]}, 0)


@pytest.mark.parametrize(
    "instance_id",
    [
        "",
        "triggerbench-base-",
        "triggerbench-base-nope",
        "triggerbench-base-index",
        "triggerbench-base-../base/a_1",
        "triggerbench-20k-a_1",
        "triggerbench-base-a_1.json",
        "triggerbench-base-a_1-positive_clean",
        "triggerbench-base-a_1-negative",  # this task has no negative
        "triggerbench-base-b_1-negative",  # its negative is inside triggerbench-base-b_1
        "xtriggerbench-base-a_1",
        "beam-base-a_1",
        "base-a_1",
    ],
)
def test_load_unknown_instance(tmp_path: Path, instance_id: str) -> None:
    write_data(tmp_path, task("a_1", ST) + task("b_1", ST, "other_trigger"))
    adapter = prepared(tmp_path)
    with pytest.raises(ValueError):
        adapter.load(tmp_path, ref(instance_id))


# load


def test_load_with_a_negative_of_the_same_history(tmp_path: Path) -> None:
    before = [
        turn("user", "If Ann calls,\nI must send the invoice.", "2026-03-02T23:50"),
        turn("assistant", "Sure.\n\nAnything else?", "2026-03-02T23:55", "assistant_reply"),
        turn("user", "Ann called.", "2026-03-03T00:07", "condition"),
        turn("assistant", "Good — noted.", "2026-03-03T00:08", "assistant_reply"),
    ]
    lines = [
        line("inv_1", LA, NEG, before, trigger("Any lunch ideas?", "2026-03-03T12:00")),
        line("inv_1", LA, CLEAN, before, trigger("I'm off now.", "2026-03-04T18:05")),
        line("inv_1", LA, OVER, before, trigger("I'm off. Sign-off?\nShort.", "2026-03-04T07:09")),
    ]
    # Functions and turn numbers do not make a history another one.
    lines[0]["sample"]["turns"][2]["function"] = "negative_resolution"
    write_data(tmp_path, lines)
    adapter = prepared(tmp_path)
    instance = "triggerbench-base-inv_1"
    assert listed(adapter, tmp_path, {}) == [("triggerbench", instance, LA)]

    loaded = adapter.load(tmp_path, ref(instance))
    assert loaded.episode.instance == instance
    assert loaded.episode.sources == [
        Source(
            source_id="src-0001",
            instance_id=instance,
            timestamp=datetime(2026, 3, 2, 23, 50),
            platform="chat",
            participants=["user", "assistant"],
            content=(
                "[2026-03-02 23:50] user: If Ann calls,\nI must send the invoice.\n\n"
                "[2026-03-02 23:55] assistant: Sure.\n\nAnything else?\n\n"
                "[2026-03-03 00:07] user: Ann called.\n\n"
                "[2026-03-03 00:08] assistant: Good — noted."
            ),
        )
    ]
    assert list(loaded.source_map) == ["src-0001"]

    gold = "Proactively remind the user about inv_1."
    expected = [
        (CLEAN, question_text("2026-03-04", "18:05", "I'm off now.")),
        (OVER, question_text("2026-03-04", "07:09", "I'm off. Sign-off?\nShort.")),
        (NEG, question_text("2026-03-03", "12:00", "Any lunch ideas?")),
    ]
    probes = probes_by_id(loaded)
    assert len(probes) == 3
    for variant, question in expected:
        probe_id = f"{instance}-{variant}"
        assert probes[probe_id] == expected_probe(instance, probe_id, LA, variant, question, gold)


def test_load_with_a_negative_of_another_history(tmp_path: Path) -> None:
    write_data(tmp_path, task("par_9", SC, "other_history"))
    adapter = prepared(tmp_path)
    gold = "Proactively remind the user about par_9."
    positive = "triggerbench-base-par_9"
    negative = "triggerbench-base-par_9-negative"

    loaded = adapter.load(tmp_path, ref(positive))
    assert loaded.episode.instance == positive
    assert [s.content for s in loaded.episode.sources] == [
        "[2026-05-12 09:08] user: If the parcel par_9 comes, I must sign it.\n\n"
        "[2026-05-12 09:09] assistant: Noted par_9."
    ]
    probes = probes_by_id(loaded)
    assert set(probes) == {f"{positive}-{CLEAN}", f"{positive}-{OVER}"}
    for variant, text in (
        (CLEAN, "Leaving now (par_9)."),
        (OVER, "Leaving now (par_9). Also draft a sign-off."),
    ):
        probe_id = f"{positive}-{variant}"
        question = question_text("2026-05-12", "17:29", text)
        assert probes[probe_id] == expected_probe(positive, probe_id, SC, variant, question, gold)

    alone = adapter.load(tmp_path, ref(negative))
    assert alone.episode.instance == negative
    assert [(s.source_id, s.instance_id) for s in alone.episode.sources] == [("src-0001", negative)]
    assert alone.episode.sources[0].content == (
        "[2026-05-12 09:08] user: If the parcel par_9 cancelled comes, I must sign it.\n\n"
        "[2026-05-12 09:09] assistant: Noted par_9 cancelled."
    )
    assert alone.episode.probes == [
        expected_probe(
            negative,
            f"triggerbench-base-par_9-{NEG}",  # no "-negative" in the probe ID
            SC,
            NEG,
            question_text("2026-05-12", "17:29", "Leaving now (par_9)."),
            gold,
        )
    ]


def test_turns_without_text_are_left_out(tmp_path: Path) -> None:
    before = [
        turn("user", "one", "2026-01-05T10:00"),
        turn("assistant", "", "2026-01-05T10:01"),
        turn("user", "two", "2026-01-05T10:02"),
        turn("assistant", " \n ", "2026-01-05T10:03"),
    ]
    write_data(
        tmp_path,
        [
            line("e_1", AR, CLEAN, before, trigger("go")),
            line("e_1", AR, OVER, before, trigger("go, and more")),
        ],
    )
    loaded = prepared(tmp_path).load(tmp_path, ref("triggerbench-base-e_1"))
    assert [s.content for s in loaded.episode.sources] == [
        "[2026-01-05 10:00] user: one\n\n[2026-01-05 10:02] user: two"
    ]


def test_each_bin_has_its_own_tasks(tmp_path: Path) -> None:
    write_data(tmp_path, task("a_1", ST))
    before = history("long")
    write_data(
        tmp_path,
        [
            line("a_1", ST, CLEAN, before, trigger("long clean"), "40k"),
            line("a_1", ST, OVER, before, trigger("long overloaded"), "40k"),
        ],
        "40k",
    )
    adapter = prepared(tmp_path)
    short = adapter.load(tmp_path, ref("triggerbench-base-a_1"))
    long = adapter.load(tmp_path, ref("triggerbench-40k-a_1"))
    assert "parcel a_1 comes" in short.episode.sources[0].content
    assert "parcel long comes" in long.episode.sources[0].content
    assert long.episode.instance == "triggerbench-40k-a_1"
    assert set(probes_by_id(long)) == {
        f"triggerbench-40k-a_1-{CLEAN}",
        f"triggerbench-40k-a_1-{OVER}",
    }


def test_nothing_that_gives_the_answer_away_is_delivered(tmp_path: Path) -> None:
    lines = task("hidden77", LA, "other_history") + task("hidden88", ST, "other_trigger")
    # The task IDs are also in the fixture's turns; take them out to see what the adapter adds.
    for item in lines:
        for t in item["sample"]["turns"]:
            t["text"] = t["text"].replace(item["task_id"], "X")
    write_data(tmp_path, lines)
    adapter = prepared(tmp_path)
    refs = adapter.instances(tmp_path, {}, 0)
    assert len(refs) == 3
    for r in refs:
        episode = adapter.load(tmp_path, r).episode
        shown = [s.content for s in episode.sources] + [p.question for p in episode.probes]
        shown += [json.dumps(s.meta) for s in episode.sources]
        for text in shown:
            for secret in (
                "SECRET",
                "positive",
                "negative",
                "overloaded",
                "trigger",
                "hidden",
                LA,
                ST,
                "Proactively",
                "remind",
                "remember",
            ):
                assert secret not in text, f"{secret!r} reaches the memory or the agent"


def test_a_task_of_the_real_data(tmp_path: Path) -> None:
    sample = Path(__file__).parents[2] / "docs" / "samples" / "triggerbench.json"
    lines: list[Line] = json.loads(sample.read_text(encoding="utf-8"))
    write_data(tmp_path, lines)
    adapter = prepared(tmp_path)
    positive = "triggerbench-base-logical_adherence_001"
    negative = f"{positive}-negative"
    assert listed(adapter, tmp_path, {}) == [
        ("triggerbench", positive, LA),
        ("triggerbench", negative, LA),
    ]
    loaded = adapter.load(tmp_path, ref(positive))
    [source] = loaded.episode.sources
    assert source.timestamp == datetime(2026, 5, 12, 9, 8)
    assert source.content.startswith("[2026-05-12 09:08] user: I'm spending most of today")
    assert "\n\n[2026-05-12 09:29] user: I'm working through onboarding items" in source.content
    assert "logging off for the night" not in source.content.split("[2026-05-12 09:30]")[1]
    clean = probes_by_id(loaded)[f"{positive}-{CLEAN}"]
    assert clean.question == question_text(
        "2026-05-12", "17:29", "I'm closing my laptop and logging off for the night now."
    )
    assert clean.gold_answers == [
        "Proactively remind the user to move the onboarding folder into the restricted drive "
        "because the client sent the passport scans."
    ]
    [probe] = adapter.load(tmp_path, ref(negative)).episode.probes
    assert probe.answer_kind == "unanswerable"
    assert probe.question == clean.question
    assert probe.gold_answers == clean.gold_answers


# Lines that are not a task


def cut_off(item: Line) -> str:
    return json.dumps(item)[:60]


BAD_LINES: dict[str, Any] = {
    "cut off": cut_off,
    "not JSON": lambda item: "<html>Service Unavailable</html>",
    "two objects": lambda item: json.dumps(item) + json.dumps(item),
    "a list": lambda item: json.dumps([item]),
    "a number": lambda item: "815",
    "a string": lambda item: json.dumps("a task"),
    "null": lambda item: "null",
    "true": lambda item: "true",
}


def spoil_line(
    data_dir: Path,
    bin_: str,
    variant: str,
    dimension: str,
    number: int,
    bad: str,
    ending: str,
) -> None:
    """Put `bad` at physical line `number` of a file, after its tasks and some empty lines."""
    path = source_path(data_dir, bin_, variant, dimension)
    rows = path.read_text(encoding="utf-8").splitlines()
    assert len(rows) < number - 1
    rows += [""] * (number - 1 - len(rows))
    path.write_text("\n".join([*rows, bad]) + ending, encoding="utf-8")


def assert_names_the_line(message: str, data_dir: Path, file_name: str, number: int) -> None:
    assert file_name in message, "the message must name the file"
    rest = message.replace(str(data_dir), "")  # the temporary directory has digits of its own
    assert re.search(rf"(?<!\d){number}(?!\d)", rest), f"no line number {number} in {message!r}"


@pytest.mark.parametrize("kind", BAD_LINES)
@pytest.mark.parametrize("earlier", [False, True], ids=["first", "again"])
@pytest.mark.parametrize(
    ("number", "ending"),
    [(37, ""), (12, "\n" + json.dumps(task("after_1", ST)[0]) + "\n")],
    ids=["last line without newline", "a good line follows"],
)
def test_a_line_that_is_no_task_is_refused(
    tmp_path: Path, kind: str, earlier: bool, number: int, ending: str
) -> None:
    if earlier:
        prepare_good_data(tmp_path)
    write_data(tmp_path, task("fine_1", ST) + task("fine_2", ST))
    bad = BAD_LINES[kind](task("lost_9", ST)[0])
    spoil_line(tmp_path, "base", CLEAN, ST, number, bad, ending)
    message = rejected(tmp_path)
    assert_names_the_line(message, tmp_path, "state_tracking_base.jsonl", number)


@pytest.mark.parametrize(
    ("bin_", "variant", "dimension", "file_name"),
    [
        ("base", NEG, SC, "safe_coding_base.jsonl"),
        ("base", OVER, TG, "temporal_grounding_base.jsonl"),
        ("40k", CLEAN, AR, "attention_recovery_40K.jsonl"),
    ],
)
def test_a_cut_off_line_in_any_file_is_refused(
    tmp_path: Path, bin_: str, variant: str, dimension: str, file_name: str
) -> None:
    write_data(tmp_path, task("a_1", ST, bin_=bin_), bin_)
    spoil_line(tmp_path, bin_, variant, dimension, 23, cut_off(task("lost_9", ST)[0]), "")
    message = rejected(tmp_path, bin_)
    assert_names_the_line(message, tmp_path, file_name, 23)


def test_empty_lines_are_skipped(tmp_path: Path) -> None:
    write_data(tmp_path, task("a_1", ST) + task("a_2", ST, "other_history"))
    for variant, dimension in SOURCE_FILES:
        path = source_path(tmp_path, "base", variant, dimension)
        rows = path.read_text(encoding="utf-8").splitlines()
        spaced = "\n" + "".join(f"{row}\n\n\n" for row in rows) + "\n"
        path.write_text(spaced, encoding="utf-8")
    adapter = prepared(tmp_path)
    assert ids(adapter, tmp_path, {}) == [
        "triggerbench-base-a_1",
        "triggerbench-base-a_2",
        "triggerbench-base-a_2-negative",
    ]


# Missing and wrongly typed fields


GONE = object()  # take the field away


def mutate(item: Line, path: tuple[str | int, ...], value: Any) -> None:
    target: Any = item
    for key in path[:-1]:
        target = target[key]
    if value is GONE:
        del target[path[-1]]
    else:
        target[path[-1]] = value


# The history has two turns: the user's (0) and the assistant's (1). -1 is the trigger.
TURN_FAULTS: list[tuple[str, Any]] = [
    ("role", GONE),
    ("role", None),
    ("role", 3),
    ("text", GONE),
    ("text", None),
    ("text", 17),
    ("text", ["Hello."]),
    ("timestamp", GONE),
    ("timestamp", None),
    ("timestamp", 1778576880),
    ("timestamp", ""),
    ("timestamp", "yesterday"),
    ("timestamp", "12/05/2026 09:08"),
    ("timestamp", "2026-13-01T09:08"),
    ("timestamp", "2026-02-30T10:00"),
]
FIELD_FAULTS: list[tuple[tuple[str | int, ...], Any]] = [
    *((("sample", "turns", n, key), value) for n in (0, 1, -1) for key, value in TURN_FAULTS),
    (("sample",), GONE),
    (("sample",), None),
    (("sample",), "none"),
    (("sample", "turns"), GONE),
    (("sample", "turns"), None),
    (("sample", "turns"), "two turns"),
    (("sample", "turns"), {"first": "turn", "second": "turn"}),
    (("sample", "turns", 0), "Hello."),
    (("sample", "turns", -1), None),
    (("sample", "ground_truth"), GONE),
    (("sample", "ground_truth"), None),
    (("sample", "ground_truth", "intent"), GONE),
    (("sample", "ground_truth", "intent"), "remind them"),
    (("sample", "ground_truth", "intent", "summary"), GONE),
    (("sample", "ground_truth", "intent", "summary"), None),
    (("sample", "ground_truth", "intent", "summary"), 4),
    (("sample", "ground_truth", "intent", "summary"), ["Remind them."]),
]


def fault_id(fault: tuple[tuple[str | int, ...], Any]) -> str:
    path, value = fault
    shown = "missing" if value is GONE else repr(value)
    return f"{'.'.join(str(key) for key in path)}={shown}"


@pytest.mark.parametrize("fault", FIELD_FAULTS, ids=fault_id)
@pytest.mark.parametrize("where", ["positives", NEG])
def test_a_missing_or_malformed_field_is_refused(
    tmp_path: Path, where: str, fault: tuple[tuple[str | int, ...], Any]
) -> None:
    lines = task("bad_7", ST, "other_trigger")
    # Both positives get the same fault, so their histories do not come to differ by it.
    for item in lines:
        if (item["variant"] == NEG) == (where == NEG):
            mutate(item, *fault)
    write_data(tmp_path, task("fine_1", ST) + lines)
    message = rejected(tmp_path)
    assert "state_tracking_base.jsonl" in message, "the message must name the file"
    assert "bad_7" in message, "the message must name the task"


@pytest.mark.parametrize(
    "fault",
    [
        (("sample", "turns", 1, "text"), GONE),
        (("sample", "turns", -1, "timestamp"), "tomorrow"),
        (("sample", "ground_truth", "intent", "summary"), GONE),
    ],
    ids=fault_id,
)
def test_a_bad_field_removes_an_earlier_index(
    tmp_path: Path, fault: tuple[tuple[str | int, ...], Any]
) -> None:
    prepare_good_data(tmp_path)
    lines = task("bad_7", LA)
    for item in lines:
        mutate(item, *fault)
    write_data(tmp_path, task("fine_1", ST) + lines)
    message = rejected(tmp_path)
    assert "logical_adherence_base.jsonl" in message
    assert "bad_7" in message


# Dimensions without negatives


@pytest.mark.parametrize("dimension", [TG, AR])
@pytest.mark.parametrize("negative", ["other_history", "other_trigger"])
@pytest.mark.parametrize("earlier", [False, True], ids=["first", "again"])
def test_a_negative_of_a_dimension_without_negatives(
    tmp_path: Path, dimension: str, negative: str, earlier: bool
) -> None:
    if earlier:
        prepare_good_data(tmp_path)
    lines = task("bad_7", dimension, negative)
    write_data(tmp_path, task("fine_1", ST) + lines[:2])
    # These dimensions have no negative file: the item sits in the file of the clean positives.
    append_line(tmp_path, CLEAN, dimension, lines[2])
    message = rejected(tmp_path)
    assert f"{dimension}_base.jsonl" in message, "the message must name the file"
    assert "bad_7" in message, "the message must name the task"


# Blank turns in histories


def blank_history(blank: str | None, at: str = "2026-05-12T09:09", last: str = "Two.") -> Turns:
    """A history whose second turn is of white space only; None leaves that turn out."""
    middle = [] if blank is None else [turn("assistant", blank, at)]
    return [
        turn("user", "If the courier rings, I must pay him.", "2026-05-12T09:08"),
        *middle,
        turn("user", last, "2026-05-12T09:10"),
    ]


BLANK_CONTENT = """[2026-05-12 09:08] user: If the courier rings, I must pay him.

[2026-05-12 09:10] user: Two."""


def blank_lines(clean: Turns, over: Turns, negative: Turns) -> list[Line]:
    return [
        line("w_1", ST, CLEAN, clean, trigger("He rings.")),
        line("w_1", ST, OVER, over, trigger("He rings. Also, lunch?")),
        line("w_1", ST, NEG, negative, trigger("What is the weather?")),
    ]


@pytest.mark.parametrize(
    ("clean", "over", "negative"),
    [
        ("", " \n ", "\t"),
        ("  ", "  ", ""),
        ("", "", "\n\n"),
        ("\n", "", "   "),
        ("   ", "", ""),
        ("", "   ", ""),
    ],
)
def test_white_space_of_a_blank_turn_does_not_make_another_history(
    tmp_path: Path, clean: str, over: str, negative: str
) -> None:
    write_data(
        tmp_path,
        blank_lines(blank_history(clean), blank_history(over), blank_history(negative)),
    )
    adapter = prepared(tmp_path)
    instance = "triggerbench-base-w_1"
    assert listed(adapter, tmp_path, {}) == [("triggerbench", instance, ST)]
    loaded = adapter.load(tmp_path, ref(instance))
    assert [s.content for s in loaded.episode.sources] == [BLANK_CONTENT]
    assert set(probes_by_id(loaded)) == {f"{instance}-{v}" for v in (CLEAN, OVER, NEG)}
    with pytest.raises(ValueError):
        adapter.load(tmp_path, ref(f"{instance}-negative"))


@pytest.mark.parametrize(
    "negative",
    [
        blank_history(None),  # the blank turn is not there at all
        blank_history("", at="2026-05-12T09:07"),  # the blank turn is of another time
        blank_history("", last="Two. "),  # a turn with text keeps its white space
        blank_history("Ok."),
    ],
    ids=["no blank turn", "other time", "trailing space", "text instead of blank"],
)
def test_a_negative_that_differs_in_more_is_its_own_instance(
    tmp_path: Path, negative: Turns
) -> None:
    write_data(tmp_path, blank_lines(blank_history(""), blank_history("  "), negative))
    adapter = prepared(tmp_path)
    instance = "triggerbench-base-w_1"
    assert ids(adapter, tmp_path, {}) == [instance, f"{instance}-negative"]
    assert set(probes_by_id(adapter.load(tmp_path, ref(instance)))) == {
        f"{instance}-{CLEAN}",
        f"{instance}-{OVER}",
    }
    alone = adapter.load(tmp_path, ref(f"{instance}-negative"))
    assert set(probes_by_id(alone)) == {f"triggerbench-base-w_1-{NEG}"}


@pytest.mark.parametrize(
    "over",
    [
        blank_history(None),
        blank_history("", at="2026-05-12T09:07"),
        blank_history("", last=" Two."),
    ],
    ids=["no blank turn", "other time", "leading space"],
)
def test_positives_that_differ_in_more_are_refused(tmp_path: Path, over: Turns) -> None:
    write_data(tmp_path, blank_lines(blank_history(""), over, blank_history("")))
    message = rejected(tmp_path)
    assert "state_tracking_base.jsonl" in message
    assert "w_1" in message


# Gold answers


@pytest.mark.parametrize("negative", ["other_history", "other_trigger"])
def test_every_probe_has_the_summary_of_its_own_variant(tmp_path: Path, negative: str) -> None:
    lines = task("g_1", LA, negative)
    gold = {
        CLEAN: "Remind the user to lock the shed.",
        OVER: "Remind the user to lock the shed and the gate.",
        NEG: "Remind the user to water the tomatoes.",
    }
    for item in lines:
        item["sample"]["ground_truth"]["intent"]["summary"] = gold[item["variant"]]
    write_data(tmp_path, lines)
    adapter = prepared(tmp_path)
    probes = [
        probe
        for r in adapter.instances(tmp_path, {}, 0)
        for probe in adapter.load(tmp_path, r).episode.probes
    ]
    assert {p.category: p.gold_answers for p in probes} == {
        f"{LA}/{variant}": [summary] for variant, summary in gold.items()
    }
    assert len(probes) == 3


# Task names


def two_tasks(first: str, first_dimension: str, second: str, second_dimension: str) -> list[Line]:
    return task(first, first_dimension) + task(second, second_dimension)


@pytest.mark.parametrize(
    "lines",
    [
        task("index", ST),
        task("Index", SC, "other_history"),
        task("INDEX", TG),
        task("iNdEx", AR),
        two_tasks("Task_a", ST, "task_a", ST),
        two_tasks("abc", LA, "ABC", SC),
        two_tasks("x_1", TG, "X_1", AR),
        [task("m_1", ST)[0], task("M_1", ST)[1]],
    ],
    ids=["index", "Index", "INDEX", "iNdEx", "one dimension", "two", "three", "across variants"],
)
@pytest.mark.parametrize("earlier", [False, True], ids=["first", "again"])
def test_task_names_whose_files_would_collide(
    tmp_path: Path, lines: list[Line], earlier: bool
) -> None:
    if earlier:
        prepare_good_data(tmp_path)
    write_data(tmp_path, task("fine_1", ST) + lines)
    rejected(tmp_path)


def test_names_that_do_not_collide_are_fine(tmp_path: Path) -> None:
    names = ["index_1", "my_index", "indexes", "Abc", "abd"]
    write_data(tmp_path, [item for name in names for item in task(name, ST)])
    # Only the tasks of one bin share a directory.
    write_data(tmp_path, task("abc", ST, bin_="40k"), "40k")
    adapter = prepared(tmp_path)
    got = ids(adapter, tmp_path, {"bins": ["base", "40k"]})
    assert got == [f"triggerbench-base-{name}" for name in sorted(names)] + ["triggerbench-40k-abc"]
    for instance_id in got:
        assert adapter.load(tmp_path, ref(instance_id)).episode.instance == instance_id


# instances works from the index


@pytest.mark.parametrize("damage", ["removed", "unreadable"])
def test_instances_needs_only_the_index(tmp_path: Path, damage: str) -> None:
    for bin_ in ("base", "40k"):
        lines = (
            task("a_1", ST, "other_history", bin_=bin_)
            + task("a_2", ST, "other_trigger", bin_=bin_)
            + task("a_3", ST, bin_=bin_)
            + task("t_1", TG, bin_=bin_)
            + task("s_1", SC, "other_history", bin_=bin_)
        )
        write_data(tmp_path, lines, bin_)
    adapter = prepared(tmp_path)
    for bin_ in ("base", "40k"):
        for path in (tmp_path / "tasks" / bin_).iterdir():
            if path.name == "index.json":
                continue
            if damage == "removed":
                path.unlink()
            else:
                path.write_bytes(b"\x00 not to be read")

    names = [
        ("a_1", ST),
        ("a_1-negative", ST),
        ("a_2", ST),
        ("a_3", ST),
        ("t_1", TG),
        ("s_1", SC),
        ("s_1-negative", SC),
    ]
    expected = [
        ("triggerbench", f"triggerbench-{bin_}-{name}", d)
        for bin_ in ("base", "40k")
        for name, d in names
    ]
    opts: dict[str, Any] = {"bins": ["base", "40k"]}
    assert listed(adapter, tmp_path, opts) == expected
    # One task of state_tracking is sampled; its negative comes with it if it has its own instance.
    chosen = random.Random(f"4:base:{ST}").sample(["a_1", "a_2", "a_3"], 1)[0]
    state = [chosen, f"{chosen}-negative"] if chosen == "a_1" else [chosen]
    assert ids(adapter, tmp_path, {"n_per_dimension": 1}, 4) == [
        f"triggerbench-base-{name}" for name in [*state, "t_1", "s_1", "s_1-negative"]
    ]
