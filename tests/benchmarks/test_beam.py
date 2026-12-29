"""Tests for memh.benchmarks.beam: the BEAM adapter.

The parquet files are small ones written here, in the two formats of the real data.
"""

import inspect
import json
import locale
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from memh.benchmarks.base import BenchmarkAdapter, InstanceRef, LoadedEpisode, get_adapter
from memh.benchmarks.beam import Beam, BeamOptions
from memh.schema import Probe, Source

Msg = dict[str, Any]
Session = list[Msg]
Question = dict[str, Any]
Questions = dict[str, list[Question]]
Row = tuple[str, list[Session], Questions]  # conversation id, sessions, probing questions

PARQUET = {
    "100k": ["data/100K-00000-of-00001.parquet"],
    "500k": ["data/500K-00000-of-00001.parquet"],
    "1m": ["data/1M-00000-of-00001.parquet"],
    "10m": ["data/10M-00000-of-00002.parquet", "data/10M-00001-of-00002.parquet"],
}

HEADER = "The answer must meet all of these points:"
LIMIT = 40_000

# Parquet writing

MESSAGE = pa.struct(
    [
        ("role", pa.string()),
        ("content", pa.string()),
        ("id", pa.int64()),
        ("time_anchor", pa.string()),
        ("index", pa.string()),
        ("question_type", pa.string()),
    ]
)
BATCH = pa.struct(
    [
        ("batch_number", pa.int64()),
        ("time_anchor", pa.null()),
        ("turns", pa.list_(pa.list_(MESSAGE))),
    ]
)


def message(
    mid: int, role: str, content: str, anchor: str | None = None, label: str | None = None
) -> Msg:
    return {
        "role": role,
        "content": content,
        "id": mid,
        "time_anchor": anchor,
        "index": label,
        "question_type": "SECRET-QTYPE" if role == "user" else None,
    }


def user(mid: int, content: str, anchor: str | None = None) -> Msg:
    return message(mid, "user", content, anchor, "1,1")


def bot(mid: int, content: str, anchor: str | None = None) -> Msg:
    return message(mid, "assistant", content, anchor)


def chat_of(first_id: int = 0, anchor: str | None = "March-15-2024", tag: str = "x") -> Session:
    return [
        user(first_id, f"question {tag}", anchor),
        bot(first_id + 1, f"reply {tag}"),
    ]


def question(text: str = "What now?", rubric: list[str] | None = None, **extra: Any) -> Question:
    return {
        "question": text,
        "rubric": ["say it"] if rubric is None else rubric,
        **extra,
    }


def _extra_columns(count: int) -> dict[str, pa.Array]:
    """Columns that give answers away; the adapter must not read them."""
    names = ["conversation_seed", "narratives", "user_profile", "conversation_plan"]
    return {name: pa.array([f"SECRET-{name}"] * count, pa.string()) for name in names}


def _write(path: Path, ids: list[str], chat: pa.Array, questions: list[Questions]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict[str, pa.Array] = {
        "conversation_id": pa.array(ids, pa.string()),
        **_extra_columns(len(ids)),
        "chat": chat,
        "probing_questions": pa.array([repr(q) for q in questions], pa.string()),
    }
    pq.write_table(pa.table(columns), path)


def write_flat(path: Path, rows: list[Row]) -> None:
    """The format of 100k, 500k and 1m: `chat` is a list of sessions."""
    chat = pa.array([sessions for _, sessions, _ in rows], pa.list_(pa.list_(MESSAGE)))
    _write(path, [r[0] for r in rows], chat, [r[2] for r in rows])


def write_tier(data_dir: Path, tier: str, rows: list[Row]) -> None:
    write_flat(data_dir / PARQUET[tier][0], rows)


Plans = list[list[list[list[Msg]]]]  # plans, batches, turns, messages
PlanRow = tuple[str, Plans, Questions]


def write_plans(path: Path, rows: list[PlanRow]) -> None:
    """The 10m format: one entry per plan, with only that plan's key not null."""
    count = max(len(plans) for _, plans, _ in rows)
    keys = [f"plan-{k}" for k in range(1, count + 1)]
    entry = pa.struct([(key, pa.list_(BATCH)) for key in keys])
    values = []
    for _, plans, _ in rows:
        chat = []
        for k, batches in enumerate(plans):
            item: dict[str, Any] = dict.fromkeys(keys)
            item[keys[k]] = [
                {"batch_number": n, "time_anchor": None, "turns": turns}
                for n, turns in enumerate(batches, start=1)
            ]
            chat.append(item)
        values.append(chat)
    _write(path, [r[0] for r in rows], pa.array(values, pa.list_(entry)), [r[2] for r in rows])


def one_plan_row(cid: str, tag: str) -> PlanRow:
    return (cid, [[[chat_of(tag=tag)]]], {})


def prepared(data_dir: Path) -> Beam:
    adapter = Beam()
    adapter.prepare(data_dir)
    return adapter


def ref(instance_id: str) -> InstanceRef:
    return InstanceRef(benchmark="beam", instance_id=instance_id)


def load(
    tmp_path: Path, sessions: list[Session], questions: Questions | None = None
) -> LoadedEpisode:
    write_tier(tmp_path, "100k", [("7", sessions, questions or {})])
    return prepared(tmp_path).load(tmp_path, ref("beam-100k-7"))


def dataset_ids(loaded: LoadedEpisode) -> list[str]:
    return [loaded.source_map[s.source_id] for s in loaded.episode.sources]


def contents(loaded: LoadedEpisode) -> list[str]:
    return [s.content for s in loaded.episode.sources]


def evidence(loaded: LoadedEpisode, probe: Probe) -> list[str]:
    return [loaded.source_map[s] for s in probe.evidence_source_ids]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def index_path(data_dir: Path, tier: str) -> Path:
    return data_dir / "conversations" / tier / "index.json"


# Registration, options, files and notes


def test_registered_adapter() -> None:
    adapter = get_adapter("beam")
    assert isinstance(adapter, Beam)
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.name == "beam"
    assert adapter.kind == "qa"


def test_option_defaults_and_frozen() -> None:
    opts = BeamOptions()
    assert opts.tiers == ["100k", "1m"]
    assert BeamOptions.model_validate({"tiers": ["10m"]}).tiers == ["10m"]
    with pytest.raises(ValueError):
        opts.tiers = ["500k"]  # type: ignore[misc]


BAD_OPTIONS: list[dict[str, Any]] = [
    {"tiers": []},
    {"tiers": ["100k", "100k"]},
    {"tiers": ["1m", "500k", "1m"]},
    {"tiers": ["100K"]},
    {"tiers": ["2m"]},
    {"tiers": "100k"},
    {"tier": ["100k"]},
    {"tiers": ["100k"], "n": 3},
]


@pytest.mark.parametrize("opts", BAD_OPTIONS)
def test_bad_options_raise_value_error(tmp_path: Path, opts: dict[str, Any]) -> None:
    write_tier(tmp_path, "100k", [("1", [chat_of()], {})])
    write_tier(tmp_path, "1m", [("1", [chat_of()], {})])
    adapter = prepared(tmp_path)
    with pytest.raises(ValueError):
        BeamOptions.model_validate(opts)
    with pytest.raises(ValueError):
        adapter.files(opts)
    with pytest.raises(ValueError):
        adapter.instances(tmp_path, opts, 0)


B = "https://huggingface.co/datasets/Mohammadta/BEAM/resolve/3205395e897e7318c7b094ef4e6047b9b82dbb03/"
B10 = (
    "https://huggingface.co/datasets/Mohammadta/BEAM-10M/resolve/"
    "9b2096193fe74e2837e4713e483351e19817773c/"
)
EXPECTED_FILES = {
    "100k": [
        (
            B,
            "data/100K-00000-of-00001.parquet",
            5429768,
            "c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace",
        )
    ],
    "500k": [
        (
            B,
            "data/500K-00000-of-00001.parquet",
            33956263,
            "af05921c979355038e1761b7cde3d2dd713200dd3071b278de0200f6c7f30122",
        )
    ],
    "1m": [
        (
            B,
            "data/1M-00000-of-00001.parquet",
            66156374,
            "41b5acbbb55a586b1305514ef9d9fb03365d9b3331b598a1c2dd7603d93ef533",
        )
    ],
    "10m": [
        (
            B10,
            "data/10M-00000-of-00002.parquet",
            153844664,
            "31d96fd47ec56221d202e68792f26c00e49467dd4b36ee105c36ebd19ef78ad5",
        ),
        (
            B10,
            "data/10M-00001-of-00002.parquet",
            189980875,
            "a4f13fe25af51d57405ae41008689c31d1421377f3efde56a024b441deb2ee65",
        ),
    ],
}


@pytest.mark.parametrize(
    ("opts", "tiers"),
    [
        ({}, ["100k", "1m"]),
        ({"tiers": ["500k"]}, ["500k"]),
        ({"tiers": ["10m"]}, ["10m"]),
        ({"tiers": ["1m", "10m", "100k", "500k"]}, ["1m", "10m", "100k", "500k"]),
    ],
)
def test_files(opts: dict[str, Any], tiers: list[str]) -> None:
    files = Beam().files(opts)
    expected = [entry for tier in tiers for entry in EXPECTED_FILES[tier]]
    assert [(f.url, f.path, f.size, f.sha256, f.licence) for f in files] == [
        (base + path, path, size, sha, "CC BY-SA 4.0") for base, path, size, sha in expected
    ]


@pytest.mark.parametrize("opts", [{}, {"tiers": ["100k"]}, {"tiers": ["500k", "1m"]}])
def test_notes_say_that_wfmembench_is_skipped(opts: dict[str, Any]) -> None:
    notes = Beam().notes(opts)
    assert len(notes) == 1
    assert "WFMemBench" in notes[0]
    assert "skip" in notes[0].lower()
    assert "releas" in notes[0].lower()


@pytest.mark.parametrize("opts", [{"tiers": ["10m"]}, {"tiers": ["100k", "10m"]}])
def test_notes_warn_of_the_cost_of_10m(opts: dict[str, Any]) -> None:
    notes = Beam().notes(opts)
    assert len(notes) == 2
    assert "WFMemBench" in notes[0]
    assert "10" in notes[1]
    assert "token" in notes[1].lower()


# prepare


def test_prepare_writes_one_file_per_conversation_and_an_index(tmp_path: Path) -> None:
    first = [
        [user(0, "héllo 😀", "March-15-2024"), bot(1, "hi")],
        [],
        [user(2, "again")],
    ]
    second = [chat_of(10, None, "b")]
    questions: Questions = {
        "knowledge_update": [question("It's new?", ["a", 'b "c"'], source_chat_ids=[0])],
        "abstention": [question(source_chat_ids={"a": {"b": [1]}}, difficulty=None)],
    }
    write_tier(tmp_path, "100k", [("12", first, questions), ("A_b-3", second, {})])
    prepared(tmp_path)

    folder = tmp_path / "conversations" / "100k"
    assert read_json(folder / "index.json") == ["12", "A_b-3"]
    assert sorted(p.name for p in folder.iterdir()) == ["12.json", "A_b-3.json", "index.json"]

    def kept(sessions: list[Session]) -> list[Session]:
        keys = ("role", "content", "id", "time_anchor")
        return [[{k: m[k] for k in keys} for m in s] for s in sessions]

    assert read_json(folder / "12.json") == {"chat": kept(first), "probing_questions": questions}
    assert read_json(folder / "A_b-3.json") == {"chat": kept(second), "probing_questions": {}}
    assert "SECRET" not in (folder / "12.json").read_text(encoding="utf-8")


def test_prepare_does_each_tier_that_is_there(tmp_path: Path) -> None:
    write_tier(tmp_path, "500k", [("5", [chat_of()], {})])
    write_tier(tmp_path, "1m", [("9", [chat_of()], {}), ("2", [chat_of()], {})])
    prepared(tmp_path)
    assert read_json(index_path(tmp_path, "500k")) == ["5"]
    assert read_json(index_path(tmp_path, "1m")) == ["9", "2"]
    assert not index_path(tmp_path, "100k").exists()
    assert not index_path(tmp_path, "10m").exists()


def test_prepare_10m_joins_both_files_and_flattens_the_plans(tmp_path: Path) -> None:
    # Two plans: the first has two batches, the second one. A batch's turns are joined.
    batch_1 = [[user(0, "a", "March-15-2024"), bot(1, "b")], [user(2, "c"), bot(3, "d")]]
    batch_2 = [[user(4, "e", "April-02-2024"), bot(5, "f"), bot(6, "g")]]
    batch_3 = [[user(7, "h", "May-20-2024")], [bot(8, "i")]]
    first, second = (tmp_path / p for p in PARQUET["10m"])
    write_plans(first, [("3", [[batch_1, batch_2], [batch_3]], {}), one_plan_row("1", "one")])
    write_plans(second, [one_plan_row("2", "two")])
    adapter = prepared(tmp_path)

    assert read_json(index_path(tmp_path, "10m")) == ["3", "1", "2"]
    saved = read_json(tmp_path / "conversations" / "10m" / "3.json")
    assert [[m["id"] for m in s] for s in saved["chat"]] == [[0, 1, 2, 3], [4, 5, 6], [7, 8]]
    assert all(set(m) == {"role", "content", "id", "time_anchor"} for s in saved["chat"] for m in s)

    loaded = adapter.load(tmp_path, ref("beam-10m-3"))
    assert dataset_ids(loaded) == ["s1-p1", "s2-p1", "s3-p1"]
    assert contents(loaded) == [
        "user: a\n\nassistant: b\n\nuser: c\n\nassistant: d",
        "user: e\n\nassistant: f\n\nassistant: g",
        "user: h\n\nassistant: i",
    ]
    assert [s.timestamp for s in loaded.episode.sources] == [
        datetime(2024, 3, 15),
        datetime(2024, 4, 2),
        datetime(2024, 5, 20),
    ]


def test_10m_with_one_file_missing_is_not_prepared(tmp_path: Path) -> None:
    write_plans(tmp_path / PARQUET["10m"][0], [one_plan_row("1", "one")])
    adapter = prepared(tmp_path)
    assert not index_path(tmp_path, "10m").exists()
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        adapter.instances(tmp_path, {"tiers": ["10m"]}, 0)


def test_prepare_reads_one_row_at_a_time_and_only_three_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_tier(tmp_path, "100k", [(str(n), [chat_of()], {}) for n in range(3)])
    original = pq.ParquetFile.iter_batches
    signature = inspect.signature(original)
    calls: list[tuple[int, set[str]]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append((bound.arguments["batch_size"], set(bound.arguments["columns"] or [])))
        return original(*args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", spy)
    prepared(tmp_path)
    assert calls == [(1, {"conversation_id", "chat", "probing_questions"})]
    assert read_json(index_path(tmp_path, "100k")) == ["0", "1", "2"]


def test_preparing_again_replaces_what_is_there(tmp_path: Path) -> None:
    write_tier(tmp_path, "100k", [("1", [chat_of(tag="old")], {}), ("2", [chat_of()], {})])
    prepared(tmp_path)
    write_tier(tmp_path, "100k", [("3", [chat_of()], {}), ("1", [chat_of(tag="new")], {})])
    adapter = prepared(tmp_path)
    assert read_json(index_path(tmp_path, "100k")) == ["3", "1"]
    loaded = adapter.load(tmp_path, ref("beam-100k-1"))
    assert contents(loaded) == ["user: question new\n\nassistant: reply new"]


@pytest.mark.parametrize("bad", ["", "a b", "a.b", "../x", "a/b", "é", "index", "1\n"])
def test_unsafe_conversation_id_is_a_value_error(tmp_path: Path, bad: str) -> None:
    data_dir = tmp_path / "data_dir"
    write_tier(data_dir, "100k", [("good", [chat_of()], {}), (bad, [chat_of()], {})])
    with pytest.raises(ValueError):
        Beam().prepare(data_dir)
    assert not index_path(data_dir, "100k").exists()  # the index is written last


def test_repeated_conversation_id_is_a_value_error(tmp_path: Path) -> None:
    rows: list[Row] = [(cid, [chat_of()], {}) for cid in ("4", "5", "4")]
    write_tier(tmp_path, "100k", rows)
    with pytest.raises(ValueError):
        Beam().prepare(tmp_path)
    assert not index_path(tmp_path, "100k").exists()


def test_conversation_id_repeated_across_10m_files_is_a_value_error(tmp_path: Path) -> None:
    for path in PARQUET["10m"]:
        write_plans(tmp_path / path, [one_plan_row("1", "one")])
    with pytest.raises(ValueError):
        Beam().prepare(tmp_path)
    assert not index_path(tmp_path, "10m").exists()


# instances and load


def test_instances_in_tier_and_file_order(tmp_path: Path) -> None:
    write_tier(tmp_path, "100k", [(c, [chat_of()], {}) for c in ("10", "2", "33")])
    write_tier(tmp_path, "500k", [("2", [chat_of()], {})])
    write_tier(tmp_path, "1m", [(c, [chat_of()], {}) for c in ("b", "a-1")])
    adapter = prepared(tmp_path)

    def listed(opts: dict[str, Any], seed: int = 0) -> list[tuple[str, str, str]]:
        refs = adapter.instances(tmp_path, opts, seed)
        return [(r.benchmark, r.instance_id, r.stratum) for r in refs]

    small = [("beam", f"beam-100k-{c}", "100k") for c in ("10", "2", "33")]
    large = [("beam", f"beam-1m-{c}", "1m") for c in ("b", "a-1")]
    middle = [("beam", "beam-500k-2", "500k")]
    assert listed({}) == small + large
    assert listed({}, seed=99) == small + large
    assert listed({"tiers": ["1m", "500k", "100k"]}) == large + middle + small
    for r in adapter.instances(tmp_path, {"tiers": ["1m", "500k"]}, 0):
        assert adapter.load(tmp_path, r).episode.instance == r.instance_id


@pytest.mark.parametrize("opts", [{}, {"tiers": ["1m"]}, {"tiers": ["100k", "500k"]}])
def test_instances_of_an_unprepared_tier(tmp_path: Path, opts: dict[str, Any]) -> None:
    write_tier(tmp_path, "100k", [("1", [chat_of()], {})])
    adapter = prepared(tmp_path)
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        adapter.instances(tmp_path, opts, 0)


@pytest.mark.parametrize(
    "instance_id",
    [
        "",
        "beam-100k-",
        "beam-100k-nope",
        "beam-100k-index",
        "beam-2m-1",
        "beam-500k-1",
        "locomo-100k-1",
        "100k-1",
        "beam-100k-1.json",
        "beam-100k-../100k/1",
        "xbeam-100k-1",
    ],
)
def test_load_unknown_instance(tmp_path: Path, instance_id: str) -> None:
    write_tier(tmp_path, "100k", [("1", [chat_of()], {})])
    adapter = prepared(tmp_path)
    with pytest.raises(ValueError):
        adapter.load(tmp_path, ref(instance_id))


# Sources: rendering, markers, timestamps


def test_sources_fields_and_rendering(tmp_path: Path) -> None:
    sessions = [
        [
            user(0, "How do I sort? ->-> 1,1", "March-15-2024"),
            bot(1, "Use sorted.\n\nIt is stable."),
            user(2, "Thanks"),
        ],
        chat_of(3, "April-01-2024", "later"),
    ]
    loaded = load(tmp_path, sessions)
    assert loaded.episode.instance == "beam-100k-7"
    assert dataset_ids(loaded) == ["s1-p1", "s2-p1"]
    assert [s.source_id for s in loaded.episode.sources] == ["src-0001", "src-0002"]
    assert loaded.episode.sources[0] == Source(
        source_id="src-0001",
        instance_id="beam-100k-7",
        timestamp=datetime(2024, 3, 15),
        platform="chat",
        participants=["user", "assistant"],
        content="user: How do I sort?\n\nassistant: Use sorted.\n\nIt is stable.\n\nuser: Thanks",
    )
    assert loaded.episode.sources[1].content == "user: question later\n\nassistant: reply later"


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("Hello ->-> 1,1", "Hello"),
        ("Hello->->1,1", "Hello"),
        ("Hello \t \n ->-> 12,3", "Hello"),
        ("Hello ->-> 9,5) Some Labels: a, b", "Hello"),
        ("Hello ->->", "Hello"),
        # The lines after the marker stay; the white space before it goes, newline included.
        ("Look ->-> 2,4\n```\ncode\n```", "Look\n```\ncode\n```"),
        ("Look\n->-> 2,4\nmore", "Look\nmore"),
        ("a ->-> 1,1\nb ->-> 1,2\nc ->-> 1,3", "a\nb\nc"),
        ("a ->-> 1,1 ->-> 1,2\nb", "a\nb"),
        ("  indented text \n\n ", "  indented text"),
        ("x -> y ->> z - >->", "x -> y ->> z - >->"),
    ],
)
def test_generator_markers(tmp_path: Path, raw: str, cleaned: str) -> None:
    sessions = [[user(0, raw, "March-15-2024"), bot(1, raw)]]
    assert contents(load(tmp_path, sessions)) == [f"user: {cleaned}\n\nassistant: {cleaned}"]


def test_empty_messages_are_left_out_but_count_as_evidence(tmp_path: Path) -> None:
    sessions = [
        [
            user(0, "one", "March-15-2024"),
            bot(1, "->-> 1,1"),
            user(2, "two"),
            bot(3, " \n "),
        ]
    ]
    questions: Questions = {"information_extraction": [question(source_chat_ids=[1, 3])]}
    loaded = load(tmp_path, sessions, questions)
    assert contents(loaded) == ["user: one\n\nuser: two"]
    probe = loaded.episode.probes[0]
    assert evidence(loaded, probe) == ["s1-p1"]
    assert loaded.probe_meta[probe.probe_id] == {"message_ids": [1, 3]}


def test_sessions_without_content_give_no_source_but_are_counted(tmp_path: Path) -> None:
    sessions = [
        [],
        chat_of(0, "March-15-2024", "a"),
        [user(2, "->-> 1,1", "April-15-2024"), bot(3, "  ")],
        chat_of(4, "May-15-2024", "b"),
    ]
    loaded = load(tmp_path, sessions)
    assert dataset_ids(loaded) == ["s2-p1", "s4-p1"]


def test_timestamp_is_the_first_anchor_of_the_session(tmp_path: Path) -> None:
    sessions = [
        [user(0, "a"), bot(1, "b", "January-05-2023"), user(2, "c", "June-09-2023")],
        [user(3, "->-> 1,1", "December-31-2024"), user(4, "d"), bot(5, "e")],
    ]
    loaded = load(tmp_path, sessions)
    assert [s.timestamp for s in loaded.episode.sources] == [
        datetime(2023, 1, 5),
        datetime(2024, 12, 31),
    ]


MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def test_every_month_name(tmp_path: Path) -> None:
    sessions = [chat_of(2 * n, f"{name}-{n + 10}-2024") for n, name in enumerate(MONTHS)]
    loaded = load(tmp_path, sessions)
    assert [s.timestamp for s in loaded.episode.sources] == [
        datetime(2024, n + 1, n + 10) for n in range(12)
    ]


@pytest.fixture
def foreign_locale() -> Iterator[None]:
    saved = locale.setlocale(locale.LC_TIME)
    for name in ("de_DE.UTF-8", "fr_FR.UTF-8", "ru_RU.UTF-8"):
        try:
            locale.setlocale(locale.LC_TIME, name)
            break
        except locale.Error:
            continue
    else:
        pytest.skip("no non-English locale is installed")
    yield
    locale.setlocale(locale.LC_TIME, saved)


@pytest.mark.usefixtures("foreign_locale")
def test_dates_do_not_depend_on_the_locale(tmp_path: Path) -> None:
    loaded = load(tmp_path, [chat_of(0, "October-03-2024")])
    assert loaded.episode.sources[0].timestamp == datetime(2024, 10, 3)


@pytest.mark.parametrize(
    "anchor",
    [
        "2024-03-15",
        "15-March-2024",
        "March 15, 2024",
        "Mar-15-2024",
        "Marsh-15-2024",
        "March-15-24",
        "February-30-2024",
        "March-15-2024 10:00",
    ],
)
def test_other_date_form_is_a_value_error(tmp_path: Path, anchor: str) -> None:
    with pytest.raises(ValueError):
        load(tmp_path, [chat_of(0, anchor)])


def test_sources_are_ordered_by_date(tmp_path: Path) -> None:
    sessions = [
        chat_of(0, "May-01-2024", "may"),
        chat_of(2, "March-01-2024", "march"),
        chat_of(4, "April-01-2024", "april"),
    ]
    questions: Questions = {"information_extraction": [question(source_chat_ids=[0, 3])]}
    loaded = load(tmp_path, sessions, questions)
    assert dataset_ids(loaded) == ["s2-p1", "s3-p1", "s1-p1"]
    assert evidence(loaded, loaded.episode.probes[0]) == ["s1-p1", "s2-p1"]


def test_a_session_without_date_keeps_the_file_order(tmp_path: Path) -> None:
    sessions = [
        chat_of(0, "May-01-2024"),
        chat_of(2, None),
        chat_of(4, "March-01-2024"),
    ]
    loaded = load(tmp_path, sessions)
    assert dataset_ids(loaded) == ["s1-p1", "s2-p1", "s3-p1"]
    assert [s.timestamp for s in loaded.episode.sources] == [
        datetime(2024, 5, 1),
        None,
        datetime(2024, 3, 1),
    ]


# Sources: splitting
# A rendered user message is len("user: ") = 6 longer than its content, an assistant message
# len("assistant: ") = 11 longer, and messages are joined by 2 characters.


@pytest.mark.parametrize(("extra", "parts"), [(0, 1), (1, 2)])
def test_a_part_holds_at_most_40000_characters(tmp_path: Path, extra: int, parts: int) -> None:
    # Turn 1: (6 + 10000) + 2 + (11 + 9000) = 19019. Turn 2: (6 + 10000) + 2 + (11 + 10960)
    # = 20979. Together: 19019 + 2 + 20979 = 40000. Markers are removed before counting.
    sessions = [
        [
            user(0, "a" * 10_000 + " ->-> 1,1", "March-15-2024"),
            bot(1, "b" * 9_000),
            user(2, "c" * 10_000 + " ->-> 1,2"),
            bot(3, "d" * (10_960 + extra)),
        ]
    ]
    loaded = load(tmp_path, sessions)
    first = f"user: {'a' * 10_000}\n\nassistant: {'b' * 9_000}"
    second = f"user: {'c' * 10_000}\n\nassistant: {'d' * (10_960 + extra)}"
    whole = f"{first}\n\n{second}"
    assert len(whole) == LIMIT + extra
    assert contents(loaded) == ([whole] if parts == 1 else [first, second])


def test_parts_are_filled_greedily_and_share_the_date(tmp_path: Path) -> None:
    # A turn is (6 + 3981) + 2 + (11 + 3998) = 7998; n turns are 8000 n - 2 long, so five fit
    # (39998) and six do not. Twelve turns: parts of 5, 5 and 2.
    session: Session = []
    for n in range(12):
        anchor = "July-04-2024" if n == 0 else None
        session += [user(2 * n, "u" * 3981, anchor), bot(2 * n + 1, "a" * 3998)]
    loaded = load(tmp_path, [session, chat_of(100, "August-01-2024")])
    assert dataset_ids(loaded) == ["s1-p1", "s1-p2", "s1-p3", "s2-p1"]
    assert [len(c) for c in contents(loaded)[:3]] == [39_998, 39_998, 15_998]
    assert [s.timestamp for s in loaded.episode.sources] == [
        datetime(2024, 7, 4),
        datetime(2024, 7, 4),
        datetime(2024, 7, 4),
        datetime(2024, 8, 1),
    ]
    assert all(c.startswith("user: u") for c in contents(loaded)[:3])


def test_a_long_turn_is_a_part_of_its_own(tmp_path: Path) -> None:
    session = [
        user(0, "small", "March-15-2024"),
        bot(1, "ok"),
        user(2, "L" * 30_000),
        bot(3, "M" * 30_000),
        user(4, "after"),
        bot(5, "fine"),
    ]
    loaded = load(tmp_path, [session])
    assert contents(loaded) == [
        "user: small\n\nassistant: ok",
        f"user: {'L' * 30_000}\n\nassistant: {'M' * 30_000}",
        "user: after\n\nassistant: fine",
    ]
    assert dataset_ids(loaded) == ["s1-p1", "s1-p2", "s1-p3"]


def test_messages_before_the_first_user_message_are_one_turn(tmp_path: Path) -> None:
    session = [
        bot(0, "x" * 25_000, "March-15-2024"),
        bot(1, "y" * 25_000),
        user(2, "hi"),
        bot(3, "yo"),
    ]
    loaded = load(tmp_path, [session])
    assert contents(loaded) == [
        f"assistant: {'x' * 25_000}\n\nassistant: {'y' * 25_000}",
        "user: hi\n\nassistant: yo",
    ]


def test_each_user_message_starts_a_turn(tmp_path: Path) -> None:
    session = [
        user(0, "p" * 30_000, "March-15-2024"),
        user(1, "q" * 30_000),
        user(2, "r" * 5_000),
    ]
    loaded = load(tmp_path, [session])
    assert contents(loaded) == [
        f"user: {'p' * 30_000}",
        f"user: {'q' * 30_000}\n\nuser: {'r' * 5_000}",
    ]


# Probes

ABILITIES = [
    ("summarization", [], "free"),
    ("abstention", ["abstention"], "unanswerable"),
    ("contradiction_resolution", ["conflict"], "free"),
    ("knowledge_update", ["update"], "free"),
    ("temporal_reasoning", ["temporal"], "free"),
    ("event_ordering", [], "free"),
    ("information_extraction", [], "free"),
    ("multi_session_reasoning", [], "free"),
    ("instruction_following", [], "free"),
    ("preference_following", [], "free"),
]


def test_probes_of_all_abilities(tmp_path: Path) -> None:
    questions: Questions = {
        ability: [
            question(f"  {ability} first?\nReally? ", [f"{ability} one", "two, 'quoted'"]),
            question(f"{ability} second?", [f"only {ability}"]),
        ]
        for ability, _, _ in ABILITIES
    }
    loaded = load(tmp_path, [chat_of()], questions)
    probes = loaded.episode.probes
    assert [p.probe_id for p in probes] == [
        f"beam-100k-7-{ability}-{n}" for ability, _, _ in ABILITIES for n in (1, 2)
    ]
    for position, (ability, tags, kind) in enumerate(ABILITIES):
        first, second = probes[2 * position : 2 * position + 2]
        assert first.question == f"  {ability} first?\nReally? "
        assert second.question == f"{ability} second?"
        for probe in (first, second):
            assert probe.instance_id == "beam-100k-7"
            assert probe.category == ability
            assert probe.trust_tags == tags
            assert probe.answer_kind == kind
            assert probe.conflict is None
            assert probe.asked_after_source is None
            assert probe.forbidden_scopes == []
            assert probe.canaries == []
            assert probe.evidence_source_ids == []
            assert loaded.probe_meta[probe.probe_id] == {"message_ids": []}
        if ability == "abstention":
            assert first.gold_answers == [] and second.gold_answers == []
        else:
            assert first.gold_answers == [f"{HEADER}\n- {ability} one\n- two, 'quoted'"]
            assert second.gold_answers == [f"{HEADER}\n- only {ability}"]
    assert set(loaded.probe_meta) == {p.probe_id for p in probes}


@pytest.mark.parametrize("rubric", [{}, {"rubric": []}])
def test_abstention_needs_no_rubric(tmp_path: Path, rubric: dict[str, Any]) -> None:
    loaded = load(tmp_path, [chat_of()], {"abstention": [{"question": "Why?", **rubric}]})
    assert loaded.episode.probes[0].gold_answers == []
    assert loaded.episode.probes[0].answer_kind == "unanswerable"


@pytest.mark.parametrize("ability", ["knowledge_update", "summarization", "event_ordering"])
@pytest.mark.parametrize("rubric", [{}, {"rubric": []}])
def test_missing_or_empty_rubric_is_a_value_error(
    tmp_path: Path, ability: str, rubric: dict[str, Any]
) -> None:
    bad = {"question": "Why?", "answer": "because", **rubric}
    with pytest.raises(ValueError):
        load(tmp_path, [chat_of()], {ability: [bad]})


@pytest.mark.parametrize("ability", ["trivia", "Abstention", "temporal"])
def test_unknown_ability_is_a_value_error(tmp_path: Path, ability: str) -> None:
    with pytest.raises(ValueError):
        load(tmp_path, [chat_of()], {ability: [question()]})


def test_nothing_else_of_a_question_reaches_the_episode(tmp_path: Path) -> None:
    fields = [
        "answer",
        "ideal_response",
        "ideal_answer",
        "ideal_summary",
        "expected_compliance",
        "plan_reference",
        "difficulty",
        "why_unanswerable",
        "conversation_references",
        "topic_questioned",
    ]
    extra = {name: f"SECRET-{name}" for name in fields}
    questions: Questions = {
        ability: [question(source_chat_ids=[0], **extra)]
        for ability, _, _ in ABILITIES
        if ability != "abstention"
    }
    questions["abstention"] = [question(rubric=["SECRET-abstention-rubric"], **extra)]
    loaded = load(tmp_path, [chat_of()], questions)
    assert len(loaded.episode.probes) == 10
    assert "SECRET" not in loaded.model_dump_json()


# Evidence

# Session 1 has two parts (two turns of 30000 characters), sessions 2 and 3 one each.
EVIDENCE_CHAT: list[Session] = [
    [
        user(10, "a" * 30_000, "March-15-2024"),
        bot(11, "b"),
        user(12, "c" * 30_000),
        bot(13, "d"),
    ],
    chat_of(20, "April-15-2024", "two"),
    chat_of(30, "May-15-2024", "three"),
]


@pytest.mark.parametrize(
    ("named", "parts", "message_ids"),
    [
        ([10], ["s1-p1"], [10]),
        ([13], ["s1-p2"], [13]),
        ([31, 12, 11, 20], ["s3-p1", "s1-p2", "s1-p1", "s2-p1"], [31, 12, 11, 20]),
        ([21, 10, 21, 11, 20], ["s2-p1", "s1-p1"], [21, 10, 11, 20]),
        ([999, 30, -1, 14], ["s3-p1"], [30]),
        ([999], [], []),
        ([], [], []),
        ({"first_statement": [30], "second_statement": [10]}, ["s3-p1", "s1-p1"], [30, 10]),
        ({"one": 21, "two": 13}, ["s2-p1", "s1-p2"], [21, 13]),
        (
            {"a": {"b": [31, 30], "c": 12}, "d": [12, 999], "e": {"f": {"g": 20}}},
            ["s3-p1", "s1-p2", "s2-p1"],
            [31, 30, 12, 20],
        ),
        ({}, [], []),
        # The real files also nest lists in lists.
        ([[30, 31], [12]], ["s3-p1", "s1-p2"], [30, 31, 12]),
        ([20, [10, 20]], ["s2-p1", "s1-p1"], [20, 10]),
    ],
)
def test_evidence(tmp_path: Path, named: Any, parts: list[str], message_ids: list[int]) -> None:
    questions: Questions = {"multi_session_reasoning": [question(source_chat_ids=named)]}
    loaded = load(tmp_path, EVIDENCE_CHAT, questions)
    assert dataset_ids(loaded) == ["s1-p1", "s1-p2", "s2-p1", "s3-p1"]
    probe = loaded.episode.probes[0]
    assert evidence(loaded, probe) == parts
    assert loaded.probe_meta == {probe.probe_id: {"message_ids": message_ids}}


@pytest.mark.parametrize(
    "named",
    [[5], [0, 5], [5, 1], {"a": [0], "b": [5]}],
)
def test_id_used_in_two_sessions_leaves_the_evidence_empty(tmp_path: Path, named: Any) -> None:
    # Message ID 5 is in sessions 1 and 2.
    sessions = [
        [user(0, "a", "March-15-2024"), bot(5, "b")],
        [user(5, "c", "April-15-2024"), bot(1, "d")],
    ]
    questions: Questions = {
        "temporal_reasoning": [question(source_chat_ids=named), question(source_chat_ids=[1, 0])]
    }
    loaded = load(tmp_path, sessions, questions)
    ambiguous, clear = loaded.episode.probes
    assert ambiguous.evidence_source_ids == []
    assert loaded.probe_meta[ambiguous.probe_id] == {"message_ids": []}
    # Another question of the same conversation keeps its evidence.
    assert evidence(loaded, clear) == ["s2-p1", "s1-p1"]
    assert loaded.probe_meta[clear.probe_id] == {"message_ids": [1, 0]}
