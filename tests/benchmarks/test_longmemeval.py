"""Tests for memh.benchmarks.longmemeval: the LongMemEval adapter."""

import json
import locale
import os
import shutil
import tracemalloc
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from memh.benchmarks.base import (
    BenchmarkAdapter,
    InstanceRef,
    LoadedEpisode,
    get_adapter,
    stratified_sample,
)
from memh.benchmarks.longmemeval import LongMemEval, LongMemEvalOptions

FILES = {
    "M": "longmemeval_m_cleaned.json",
    "S": "longmemeval_s_cleaned.json",
    "oracle": "longmemeval_oracle.json",
}

Item = dict[str, Any]
Session = tuple[str, str, list[dict[str, Any]]]  # session id, date, turns

# Builders


def turn(role: str, content: str, has_answer: bool | None = False) -> dict[str, Any]:
    out: dict[str, Any] = {"role": role, "content": content}
    if has_answer is not None:
        out["has_answer"] = has_answer
    return out


def session(sid: str, date: str = "2023/05/26 (Fri) 11:54", text: str = "hello") -> Session:
    return (sid, date, [turn("user", text)])


def item(
    qid: str,
    qtype: str = "single-session-user",
    sessions: list[Session] | None = None,
    evidence: list[str] | None = None,
    answer: str | int = "a yellow dress",
    question: str = "What did I buy?",
    question_date: str = "2023/05/30 (Tue) 04:48",
) -> Item:
    if sessions is None:
        sessions = [session("s-one")]
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": question,
        "answer": answer,
        "question_date": question_date,
        "haystack_dates": [date for _, date, _ in sessions],
        "haystack_session_ids": [sid for sid, _, _ in sessions],
        "haystack_sessions": [turns for _, _, turns in sessions],
        "answer_session_ids": [sessions[0][0]] if evidence is None else evidence,
    }


def write_text(data_dir: Path, setting: str, text: str) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / FILES[setting]
    path.write_text(text, encoding="utf-8")
    return path


def write_items(data_dir: Path, setting: str, items: list[Item]) -> Path:
    return write_text(data_dir, setting, json.dumps(items, indent=2, ensure_ascii=False))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def index_path(data_dir: Path, setting: str) -> Path:
    return data_dir / "items" / setting / "index.json"


def assert_prepared(data_dir: Path, setting: str, items: list[Item]) -> None:
    assert read_json(index_path(data_dir, setting)) == [
        {"question_id": i["question_id"], "question_type": i["question_type"]} for i in items
    ]
    for it in items:
        assert read_json(data_dir / "items" / setting / f"{it['question_id']}.json") == it


def ref(instance_id: str) -> InstanceRef:
    return InstanceRef(benchmark="longmemeval", instance_id=instance_id)


def load_item(tmp_path: Path, it: Item, setting: str = "M") -> LoadedEpisode:
    write_items(tmp_path, setting, [it])
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    return adapter.load(tmp_path, ref(iid(setting, it["question_id"])))


def iid(setting: str, qid: str) -> str:
    return f"longmemeval-{setting}-{qid}"


def ids_of(refs: list[InstanceRef]) -> list[str]:
    return [r.instance_id for r in refs]


# Registration, options and files


def test_registered_adapter() -> None:
    adapter = get_adapter("longmemeval")
    assert isinstance(adapter, LongMemEval)
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.name == "longmemeval"
    assert adapter.kind == "qa"


def test_option_defaults_and_frozen() -> None:
    opts = LongMemEvalOptions()
    assert opts.setting == "M"
    assert opts.n_per_type == 20
    assert opts.also == []
    assert LongMemEvalOptions(n_per_type=None).n_per_type is None
    assert LongMemEvalOptions(n_per_type=1).n_per_type == 1
    with pytest.raises(ValueError):
        opts.setting = "S"  # type: ignore[misc]


BAD_OPTIONS: list[dict[str, Any]] = [
    {"setting": "m"},
    {"setting": "L"},
    {"also": ["X"]},
    {"n_per_type": 0},
    {"n_per_type": -3},
    {"full": True},
]


@pytest.mark.parametrize("opts", BAD_OPTIONS)
def test_bad_options_raise_value_error(tmp_path: Path, opts: dict[str, Any]) -> None:
    write_items(tmp_path, "M", [item("q1")])
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    with pytest.raises(ValueError):
        LongMemEvalOptions(**opts)
    with pytest.raises(ValueError):
        adapter.files(opts)
    with pytest.raises(ValueError):
        adapter.instances(tmp_path, opts, 0)


EXPECTED_FILES = {
    "oracle": (
        "longmemeval_oracle.json",
        15388478,
        "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
    ),
    "S": (
        "longmemeval_s_cleaned.json",
        277383467,
        "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    ),
    "M": (
        "longmemeval_m_cleaned.json",
        2737100077,
        "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f",
    ),
}
BASE_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
    "98d7416c24c778c2fee6e6f3006e7a073259d48f/"
)


@pytest.mark.parametrize(
    ("opts", "settings"),
    [
        ({}, ["M"]),
        ({"setting": "S"}, ["S"]),
        ({"setting": "oracle"}, ["oracle"]),
        ({"also": ["oracle", "S"]}, ["M", "oracle", "S"]),
        ({"setting": "oracle", "also": ["S", "oracle", "S", "M"]}, ["oracle", "S", "M"]),
    ],
)
def test_files(opts: dict[str, Any], settings: list[str]) -> None:
    files = LongMemEval().files(opts)
    assert [f.path for f in files] == [EXPECTED_FILES[s][0] for s in settings]
    for file, setting in zip(files, settings, strict=True):
        path, size, sha = EXPECTED_FILES[setting]
        assert file.url == BASE_URL + path
        assert file.size == size
        assert file.sha256 == sha
        assert file.licence == "MIT"


# prepare


def test_prepare_writes_items_and_index_for_each_present_file(tmp_path: Path) -> None:
    m = [
        item("zz-9", "multi-session", answer=3),
        item("aa_1_abs", "temporal-reasoning", question="Où est le café? 😀"),
        item("Mm3", "knowledge-update"),
    ]
    s = [item("other1"), item("other2", "single-session-preference")]
    oracle = [item("only", "single-session-assistant")]
    write_items(tmp_path, "M", m)
    write_items(tmp_path, "S", s)
    write_items(tmp_path, "oracle", oracle)
    LongMemEval().prepare(tmp_path)
    assert_prepared(tmp_path, "M", m)
    assert_prepared(tmp_path, "S", s)
    assert_prepared(tmp_path, "oracle", oracle)


def test_prepare_skips_absent_files(tmp_path: Path) -> None:
    items = [item("a1"), item("a2")]
    write_items(tmp_path, "oracle", items)
    LongMemEval().prepare(tmp_path)
    assert_prepared(tmp_path, "oracle", items)
    assert not index_path(tmp_path, "M").exists()
    assert not index_path(tmp_path, "S").exists()


def test_prepare_twice_gives_the_same_result(tmp_path: Path) -> None:
    items = [item("a1"), item("a2", "multi-session")]
    write_items(tmp_path, "M", items)
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    first = read_json(index_path(tmp_path, "M"))
    adapter.prepare(tmp_path)
    assert read_json(index_path(tmp_path, "M")) == first
    assert_prepared(tmp_path, "M", items)


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        " \n[ \n ]\n\n",
    ],
)
def test_prepare_empty_array(tmp_path: Path, text: str) -> None:
    write_text(tmp_path, "M", text)
    LongMemEval().prepare(tmp_path)
    assert read_json(index_path(tmp_path, "M")) == []


@pytest.mark.parametrize(
    "layout",
    [
        {"separators": (",", ":")},  # no whitespace anywhere
        {"indent": 4},
        {"separators": (" \n\n\t , \r\n ", " : ")},
    ],
)
def test_prepare_does_not_depend_on_whitespace(tmp_path: Path, layout: dict[str, Any]) -> None:
    items = [item(f"q{n}", question="a ]}, [{ b" * n) for n in range(1, 30)]
    write_text(tmp_path, "M", "\n  " + json.dumps(items, **layout) + "  \n")
    LongMemEval().prepare(tmp_path)
    assert_prepared(tmp_path, "M", items)


# Brackets, quotes, backslashes and 2-, 3- and 4-byte characters. Repeated over megabytes, so
# that wherever a reader's chunk ends, it ends somewhere inside this.
AWKWARD = 'é"]},{"question_id":"fake"}]\\€\\"😀\n\t\u2028[{\\\\ }'


@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_prepare_large_items_split_inside_strings(tmp_path: Path, ensure_ascii: bool) -> None:
    items = [
        item("big1", question=AWKWARD * 20_000),
        *[item(f"small{n}", question=AWKWARD[n % 17 :] * (n % 7 + 1)) for n in range(600)],
        item("big2", question="x" + AWKWARD * 15_000),
    ]
    text = json.dumps(items, separators=(",", ":"), ensure_ascii=ensure_ascii)
    write_text(tmp_path, "M", text)
    LongMemEval().prepare(tmp_path)
    assert_prepared(tmp_path, "M", items)


def test_prepare_does_not_redecode_a_large_item_for_every_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [item("huge", question="y" * 4_000_000)]
    text = json.dumps(items)
    write_text(tmp_path, "M", text)
    scanned: list[int] = []
    original = json.JSONDecoder.raw_decode

    def counting(self: json.JSONDecoder, s: str, idx: int = 0) -> tuple[Any, int]:
        scanned.append(len(s) - idx)
        return original(self, s, idx)

    with monkeypatch.context() as patch:
        patch.setattr(json.JSONDecoder, "raw_decode", counting)
        LongMemEval().prepare(tmp_path)
    # Growing the buffer geometrically scans a few times the item; a fixed small chunk, dozens.
    assert sum(scanned) < 8 * len(text)
    assert_prepared(tmp_path, "M", items)


def test_prepare_streams_with_bounded_memory(tmp_path: Path) -> None:
    count, size = 128, 500_000  # 64 MB of items of 0.5 MB each
    path = tmp_path / FILES["M"]
    with path.open("w", encoding="utf-8") as out:
        out.write("[")
        for n in range(count):
            out.write("," if n else "")
            out.write(json.dumps(item(f"q{n:03d}", question="z" * size)))
        out.write("]")
    tracemalloc.start()
    try:
        LongMemEval().prepare(tmp_path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    index = read_json(index_path(tmp_path, "M"))
    shutil.rmtree(tmp_path / "items")
    path.unlink()
    assert [e["question_id"] for e in index] == [f"q{n:03d}" for n in range(count)]
    # Far above one item plus a chunk of several MB; below the 64 MB of holding the whole file.
    assert peak < 48_000_000


GOOD = json.dumps(item("g1"))
GOOD2 = json.dumps(item("g2"))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n",
        "[",
        f"[{GOOD}",
        f"[{GOOD},",
        f"[{GOOD},{GOOD2[:40]}",
        f"[{GOOD},{GOOD2[:-1]}]",
        f"[{GOOD}{GOOD2}]",
        f"[{GOOD},]",
        f"[{GOOD},,{GOOD2}]",
        f"[{GOOD}] trailing",
        f"[{GOOD},nonsense,{GOOD2}]",
        GOOD,
        "not json at all",
    ],
)
@pytest.mark.parametrize("setting", ["M", "oracle"])
def test_prepare_malformed_file(tmp_path: Path, setting: str, text: str) -> None:
    write_text(tmp_path, setting, text)
    with pytest.raises(ValueError, match=FILES[setting].replace(".", r"\.")):
        LongMemEval().prepare(tmp_path)
    assert not index_path(tmp_path, setting).exists()


def test_prepare_large_truncated_file_then_repaired(tmp_path: Path) -> None:
    items = [item(f"q{n}", question=AWKWARD * 500) for n in range(100)]
    text = json.dumps(items, ensure_ascii=False)
    write_text(tmp_path, "M", text[: len(text) * 2 // 3])
    adapter = LongMemEval()
    with pytest.raises(ValueError, match="longmemeval_m_cleaned"):
        adapter.prepare(tmp_path)
    assert not index_path(tmp_path, "M").exists()
    write_text(tmp_path, "M", text)
    adapter.prepare(tmp_path)
    assert_prepared(tmp_path, "M", items)


def assert_rejected(data_dir: Path, content: bytes, *named: str) -> None:
    """Preparing an M file with `content` fails, naming the file and `named`, without an index."""
    (data_dir / FILES["M"]).write_bytes(content)
    with pytest.raises(ValueError) as caught:
        LongMemEval().prepare(data_dir)
    message = str(caught.value).lower()
    for name in (FILES["M"], *named):
        assert name.lower() in message
    assert not index_path(data_dir, "M").exists()


# "é", "€" and "😀" take 2, 3 and 4 bytes; each is cut after its first byte and before its last.
@pytest.mark.parametrize("char", ["é", "€", "😀"])
@pytest.mark.parametrize("kept", [1, -1])
def test_prepare_file_cut_inside_a_character(tmp_path: Path, char: str, kept: int) -> None:
    items = [item("q1"), item("q2", question=f"cut {char} here")]
    content = json.dumps(items, ensure_ascii=False).encode()
    encoded = char.encode()
    cut = content.index(encoded) + len(encoded[:kept])
    assert_rejected(tmp_path, content[:cut])


@pytest.mark.parametrize("bad", [b"\xff", b"\x80", b"\xc3("])
def test_prepare_invalid_utf8_byte(tmp_path: Path, bad: bytes) -> None:
    items = [item("q1"), item("q2", question="here: MARK"), item("q3")]
    content = json.dumps(items).encode().replace(b"MARK", bad)
    assert_rejected(tmp_path, content)


@pytest.mark.parametrize("field", ["question_id", "question_type"])
def test_prepare_item_without_field(tmp_path: Path, field: str) -> None:
    broken = item("q2")
    del broken[field]
    assert_rejected(tmp_path, json.dumps([item("q1"), broken]).encode())


@pytest.mark.parametrize("value", [None, 5, True, ["a"], {"a": "b"}])
@pytest.mark.parametrize("field", ["question_id", "question_type"])
def test_prepare_field_not_a_string(tmp_path: Path, field: str, value: Any) -> None:
    broken = {**item("q2"), field: value}
    assert_rejected(tmp_path, json.dumps([item("q1"), broken]).encode())


@pytest.mark.parametrize(
    ("first", "second"),
    [("twin7", "twin7"), ("Twin7", "tWIN7"), ("ab_X_abs", "ab_x_abs")],
)
def test_prepare_question_id_twice(tmp_path: Path, first: str, second: str) -> None:
    items = [item(first), item("between"), item(second, "multi-session")]
    assert_rejected(tmp_path, json.dumps(items).encode(), first)


@pytest.mark.parametrize("qid", ["index", "Index", "INDEX"])
def test_prepare_question_id_index(tmp_path: Path, qid: str) -> None:
    assert_rejected(tmp_path, json.dumps([item("q1"), item(qid)]).encode())


@pytest.mark.parametrize(
    "qid", ["../escape", "a/b", "..", "", "a.b", "a b", "a\\b", "/abs", "abc\n"]
)
def test_prepare_rejects_unsafe_question_id(tmp_path: Path, qid: str) -> None:
    data_dir = tmp_path / "data"
    write_items(data_dir, "M", [item("fine"), item(qid)])
    with pytest.raises(ValueError):
        LongMemEval().prepare(data_dir)
    assert not index_path(data_dir, "M").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data"]
    assert not list(data_dir.rglob("escape*"))


def test_index_is_put_in_place_last_with_os_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [item(f"q{n}") for n in range(5)]
    write_items(tmp_path, "M", items)
    original = os.replace
    present: list[set[str]] = []

    def failing(src: Any, dst: Any, **kwargs: Any) -> None:
        if Path(dst).name == "index.json":
            present.append({p.name for p in Path(dst).parent.glob("q*.json")})
            raise OSError("injected")
        original(src, dst, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", failing)
        with pytest.raises(OSError, match="injected"):
            LongMemEval().prepare(tmp_path)
    assert present == [{f"q{n}.json" for n in range(5)}]
    assert not index_path(tmp_path, "M").exists()


# instances

# id, type: 8 multi-session, 7 knowledge-update, 2 assistant, 4 abstention of mixed types.
POOL = (
    [(f"multi{n}", "multi-session") for n in range(8)]
    + [(f"know{n}", "knowledge-update") for n in range(7)]
    + [(f"asst-{n}", "single-session-assistant") for n in range(2)]
    + [
        ("ab0_abs", "multi-session"),
        ("ab1_abs", "knowledge-update"),
        ("ab2_abs", "temporal-reasoning"),
        ("ab3_abs", "single-session-user"),
    ]
)


def stratum_of(qid: str, qtype: str) -> str:
    return "abstention" if qid.endswith("_abs") else qtype


@pytest.fixture
def pool_dir(tmp_path: Path) -> Path:
    """All three settings prepared with the same questions, each in a different order."""
    items = [item(qid, qtype) for qid, qtype in POOL]
    write_items(tmp_path, "M", items)
    write_items(tmp_path, "S", items[::-1])
    write_items(tmp_path, "oracle", items[5:] + items[:5])
    LongMemEval().prepare(tmp_path)
    return tmp_path


def test_instances_all_items_in_index_order(pool_dir: Path) -> None:
    refs = LongMemEval().instances(pool_dir, {"n_per_type": None}, 0)
    assert ids_of(refs) == [iid("M", qid) for qid, _ in POOL]
    assert [r.stratum for r in refs] == [f"M/{stratum_of(*p)}" for p in POOL]
    assert {r.benchmark for r in refs} == {"longmemeval"}


def test_instances_setting_then_also(pool_dir: Path) -> None:
    opts = {"setting": "S", "also": ["oracle", "M"], "n_per_type": None}
    refs = LongMemEval().instances(pool_dir, opts, 0)
    expected = [iid("S", q) for q, _ in POOL[::-1]]
    expected += [iid("oracle", q) for q, _ in POOL[5:] + POOL[:5]]
    expected += [iid("M", q) for q, _ in POOL]
    assert ids_of(refs) == expected
    assert refs[0].stratum == "S/abstention"
    assert refs[-1].stratum == "M/abstention"
    assert refs[len(POOL)].stratum == f"oracle/{stratum_of(*POOL[5])}"


@pytest.mark.parametrize(
    ("opts", "settings"),
    [
        ({"also": ["M"]}, ["M"]),
        ({"setting": "S", "also": ["S", "S"]}, ["S"]),
        ({"setting": "oracle", "also": ["S", "oracle", "S", "M"]}, ["oracle", "S", "M"]),
    ],
)
@pytest.mark.parametrize("n_per_type", [None, 3])
def test_instances_setting_named_twice_is_used_once(
    pool_dir: Path, opts: dict[str, Any], settings: list[str], n_per_type: int | None
) -> None:
    refs = LongMemEval().instances(pool_dir, {**opts, "n_per_type": n_per_type}, 0)
    size = len(POOL) if n_per_type is None else 11
    assert [r.stratum.split("/")[0] for r in refs] == [s for s in settings for _ in range(size)]
    assert len(set(ids_of(refs))) == len(refs)


@pytest.mark.parametrize("seed", [0, 1, 42, 2024])
def test_instances_sample_is_the_same_for_every_setting(pool_dir: Path, seed: int) -> None:
    drawn = stratified_sample(
        [
            InstanceRef(benchmark="longmemeval", instance_id=qid, stratum=stratum_of(qid, qtype))
            for qid, qtype in POOL
        ],
        3,
        seed,
    )
    # 3 multi-session + 3 knowledge-update + 2 assistant (all there are) + 3 abstention
    assert len(drawn) == 11
    adapter = LongMemEval()
    opts = {"setting": "M", "also": ["S", "oracle"], "n_per_type": 3}
    refs = adapter.instances(pool_dir, opts, seed)
    assert len(refs) == 33
    for offset, setting in enumerate(["M", "S", "oracle"]):
        block = refs[offset * 11 : offset * 11 + 11]
        assert {(r.instance_id, r.stratum) for r in block} == {
            (iid(setting, r.instance_id), f"{setting}/{r.stratum}") for r in drawn
        }
        alone = adapter.instances(pool_dir, {"setting": setting, "n_per_type": 3}, seed)
        assert ids_of(alone) == ids_of(block)
    assert ids_of(adapter.instances(pool_dir, opts, seed)) == ids_of(refs)


def test_instances_sample_depends_on_the_seed(pool_dir: Path) -> None:
    adapter = LongMemEval()
    draws = {
        frozenset(ids_of(adapter.instances(pool_dir, {"n_per_type": 3}, seed))) for seed in range(8)
    }
    assert len(draws) > 1


def test_instances_default_is_twenty_per_type_of_m(tmp_path: Path) -> None:
    items = [item(f"m{n}", "multi-session") for n in range(25)]
    items += [item(f"t{n}", "temporal-reasoning") for n in range(21)]
    write_items(tmp_path, "M", items)
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    refs = adapter.instances(tmp_path, {}, 7)
    strata = [r.stratum for r in refs]
    assert strata.count("M/multi-session") == 20
    assert strata.count("M/temporal-reasoning") == 20
    assert len(set(ids_of(refs))) == 40


@pytest.mark.parametrize("opts", [{}, {"setting": "S"}, {"setting": "oracle", "also": ["S"]}])
def test_instances_without_index(tmp_path: Path, opts: dict[str, Any]) -> None:
    write_items(tmp_path, "oracle", [item("q1")])
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        adapter.instances(tmp_path, opts, 0)


# load


def test_load_sources(tmp_path: Path) -> None:
    sessions: list[Session] = [
        (
            "late",
            "2024/02/29 (Thu) 23:59",
            [turn("user", "third"), turn("assistant", "reply", None)],
        ),
        ("early", "2023/01/02 (Mon) 00:05", [turn("user", "  keep my\n\nspaces  ", True)]),
        (
            "middle",
            "2023/12/31 (Sun) 13:30",
            [
                turn("user", ""),
                turn("assistant", "Grüße 😀: ok"),
                turn("user", " \n\t "),
                turn("user", "bye"),
                turn("assistant", "   "),
            ],
        ),
    ]
    loaded = load_item(tmp_path, item("q1", sessions=sessions, evidence=["early"]))
    sources = loaded.episode.sources
    assert [s.source_id for s in sources] == ["src-0001", "src-0002", "src-0003"]
    assert loaded.source_map == {"src-0001": "early", "src-0002": "middle", "src-0003": "late"}
    assert [s.timestamp for s in sources] == [
        datetime(2023, 1, 2, 0, 5),
        datetime(2023, 12, 31, 13, 30),
        datetime(2024, 2, 29, 23, 59),
    ]
    assert [s.content for s in sources] == [
        "user:   keep my\n\nspaces  ",
        "assistant: Grüße 😀: ok\n\nuser: bye",
        "user: third\n\nassistant: reply",
    ]
    for source in sources:
        assert source.instance_id == "longmemeval-M-q1"
        assert source.platform == "chat"
        assert source.participants == ["user", "assistant"]
        assert source.channel is None
        assert source.scope_labels == []
        assert source.meta == {}
    assert loaded.episode.probes[0].evidence_source_ids == ["src-0001"]


def test_load_keeps_sessions_without_text(tmp_path: Path) -> None:
    sessions: list[Session] = [
        ("blank", "2023/05/01 (Mon) 10:00", [turn("user", ""), turn("assistant", "  \n")]),
        ("none", "2023/05/02 (Tue) 10:00", []),
        ("full", "2023/05/03 (Wed) 10:00", [turn("user", "hi")]),
    ]
    loaded = load_item(tmp_path, item("q1", sessions=sessions, evidence=["blank"]))
    assert [s.content for s in loaded.episode.sources] == ["", "", "user: hi"]
    assert loaded.episode.probes[0].evidence_source_ids == ["src-0001"]


def test_load_delivers_sessions_dated_after_the_question(tmp_path: Path) -> None:
    sessions = [
        session("after2", "2025/01/01 (Wed) 00:00", "far future"),
        session("before", "2023/05/01 (Mon) 10:00", "past"),
        session("after1", "2023/05/30 (Tue) 04:49", "one minute later"),
    ]
    it = item("q1", sessions=sessions, evidence=["after1"])
    loaded = load_item(tmp_path, it)
    assert [s.content for s in loaded.episode.sources] == [
        "user: past",
        "user: one minute later",
        "user: far future",
    ]
    probe = loaded.episode.probes[0]
    assert probe.asked_after_source is None
    assert probe.evidence_source_ids == ["src-0002"]


def test_load_repeated_session_ids(tmp_path: Path) -> None:
    sessions = [
        session("dup", "2023/05/01 (Mon) 10:00", "first copy"),
        session("other", "2023/05/02 (Tue) 10:00", "other"),
        session("dup", "2023/05/03 (Wed) 10:00", "second copy"),
        session("twice", "2023/05/04 (Thu) 10:00", "t1"),
        session("dup", "2023/05/05 (Fri) 10:00", "third copy"),
        session("twice", "2023/05/06 (Sat) 10:00", "t2"),
    ]
    loaded = load_item(tmp_path, item("q1", sessions=sessions, evidence=["dup"]))
    assert [loaded.source_map[s.source_id] for s in loaded.episode.sources] == [
        "dup",
        "other",
        "dup#2",
        "twice",
        "dup#3",
        "twice#2",
    ]
    assert len(loaded.source_map) == 6
    evidence = loaded.episode.probes[0].evidence_source_ids
    assert sorted(evidence) == ["src-0001", "src-0003", "src-0005"]


def test_load_repeated_session_with_identical_date_and_text(tmp_path: Path) -> None:
    sessions = [session("same"), session("same")]
    loaded = load_item(tmp_path, item("q1", sessions=sessions, evidence=["same"]))
    assert loaded.source_map == {"src-0001": "same", "src-0002": "same#2"}
    assert sorted(loaded.episode.probes[0].evidence_source_ids) == ["src-0001", "src-0002"]


@pytest.mark.parametrize(
    ("qid", "qtype", "answer", "kind", "tags"),
    [
        ("p1", "single-session-user", "a dress", "free", []),
        ("p2", "single-session-assistant", 3, "free", []),
        ("p3", "single-session-preference", 0, "free", []),
        ("p4", "multi-session", 1250, "free", []),
        ("p-5", "knowledge-update", "five", "free", ["update"]),
        ("p6", "temporal-reasoning", "7 days", "free", ["temporal"]),
        ("p7_abs", "single-session-user", "Not enough.", "unanswerable", ["abstention"]),
        ("p8_abs", "multi-session", "No info.", "unanswerable", ["abstention"]),
        ("p9_abs", "knowledge-update", "Unknown.", "unanswerable", ["update", "abstention"]),
        ("p10_abs", "temporal-reasoning", 12, "unanswerable", ["temporal", "abstention"]),
    ],
)
def test_load_probe(
    tmp_path: Path, qid: str, qtype: str, answer: str | int, kind: str, tags: list[str]
) -> None:
    it = item(
        qid,
        qtype,
        answer=answer,
        question=f"Question about {qtype}?",
        question_date="2023/10/20 (Fri) 18:28",
    )
    loaded = load_item(tmp_path, it, "oracle")
    assert loaded.episode.instance == iid("oracle", qid)
    [probe] = loaded.episode.probes
    assert probe.probe_id == iid("oracle", qid)
    assert probe.instance_id == iid("oracle", qid)
    assert probe.question == f"Current date: 2023/10/20 (Fri) 18:28\n\nQuestion about {qtype}?"
    assert probe.gold_answers == [str(answer)]
    assert probe.category == qtype
    assert probe.answer_kind == kind
    assert probe.trust_tags == tags
    assert probe.asked_after_source is None
    assert probe.evidence_source_ids == ["src-0001"]


def test_load_no_leaks(tmp_path: Path) -> None:
    sids = ["answer_ZQXKEPT77_abs_2", "sharegpt_VVBQ31_0", "answer_ZQXKEPT77_abs_1"]
    sessions: list[Session] = [
        (sids[0], "2023/05/25 (Thu) 16:04", [turn("user", "I fly to Tokyo.", True)]),
        (sids[1], "2023/05/24 (Wed) 09:00", [turn("assistant", "Sure.", False)]),
        (sids[2], "2023/05/26 (Fri) 07:07", [turn("user", "A taxi is $60.", True)]),
        (sids[2], "2023/05/27 (Sat) 07:07", [turn("user", "Again.", False)]),
    ]
    it = item("kkj9917qid_abs", "multi-session", sessions=sessions, evidence=[sids[0], sids[2]])
    loaded = load_item(tmp_path, it)
    visible = [loaded.episode.probes[0].question]
    for source in loaded.episode.sources:
        data = source.model_dump(mode="json")
        del data["instance_id"]  # never shown to the arm
        visible.append(json.dumps(data))
    assert len(visible) == 5
    for text in visible:
        for secret in ["has_answer", "ZQXKEPT77", "VVBQ31", "kkj9917qid", "answer_", "_abs"]:
            assert secret not in text
        assert "#2" not in text
    # The dataset IDs survive only in the map.
    assert [loaded.source_map[f"src-000{n}"] for n in range(1, 5)] == [
        sids[1],
        sids[0],
        sids[2],
        sids[2] + "#2",
    ]


def test_load_reads_only_that_items_file(tmp_path: Path) -> None:
    items = [item("keep-me", question="Kept?"), item("drop")]
    path = write_items(tmp_path, "S", items)
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    [first, _] = adapter.instances(tmp_path, {"setting": "S", "n_per_type": None}, 0)
    path.unlink()
    index_path(tmp_path, "S").unlink()
    (tmp_path / "items" / "S" / "drop.json").unlink()
    probe = adapter.load(tmp_path, first).episode.probes[0]
    assert probe.instance_id == "longmemeval-S-keep-me"
    assert probe.question.endswith("\n\nKept?")


def test_load_takes_the_item_from_the_refs_setting(tmp_path: Path) -> None:
    for setting in FILES:
        write_items(tmp_path, setting, [item("q1", question=f"From {setting}?")])
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    for setting in FILES:
        probe = adapter.load(tmp_path, ref(iid(setting, "q1"))).episode.probes[0]
        assert probe.question.endswith(f"From {setting}?")


def test_load_unknown_evidence_session(tmp_path: Path) -> None:
    it = item("q1", sessions=[session("here")], evidence=["here", "missing"])
    write_items(tmp_path, "M", [it])
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    with pytest.raises(ValueError):
        adapter.load(tmp_path, ref("longmemeval-M-q1"))


@pytest.mark.parametrize(
    "instance_id",
    [
        "longmemeval-M-nope",
        "longmemeval-S-q1",  # S is not prepared
        "longmemeval-oracle-q1",  # nor is oracle
        "longmemeval-X-q1",
        "longmemeval-m-q1",
        "other-M-q1",
        "M-q1",
        "q1",
        "longmemeval-M-",
        "",
        "longmemeval-M-../M/q1",
    ],
)
def test_load_unknown_ref(tmp_path: Path, instance_id: str) -> None:
    write_items(tmp_path, "M", [item("q1")])
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    with pytest.raises(ValueError):
        adapter.load(tmp_path, ref(instance_id))


@pytest.fixture
def german_time() -> Iterator[None]:
    old = locale.setlocale(locale.LC_TIME)
    try:
        locale.setlocale(locale.LC_TIME, "de_DE.UTF-8")
    except locale.Error:
        pytest.skip("locale de_DE.UTF-8 is not installed")
    try:
        yield
    finally:
        locale.setlocale(locale.LC_TIME, old)


def test_load_dates_do_not_depend_on_the_locale(tmp_path: Path, german_time: None) -> None:
    # 2023/05/22 is a Monday; each English day name differs from its German one.
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    sessions = [session(f"s{n}", f"2023/05/{22 + n} ({d}) 08:0{n}") for n, d in enumerate(names)]
    loaded = load_item(tmp_path, item("q1", sessions=sessions))
    assert [s.timestamp for s in loaded.episode.sources] == [
        datetime(2023, 5, 22 + n, 8, n) for n in range(7)
    ]


# The native protocol


def require_protocols() -> None:
    """Fail by assertion while the option does not exist."""
    assert "protocols" in LongMemEvalOptions.model_fields, "there is no option `protocols`"


def native_iid(setting: str, qid: str) -> str:
    return f"longmemeval-native-{setting}-{qid}"


def native_ref(instance_id: str) -> InstanceRef:
    return InstanceRef(benchmark="longmemeval", instance_id=instance_id, protocol="native")


def load_native(tmp_path: Path, it: Item, setting: str = "M") -> LoadedEpisode:
    require_protocols()
    write_items(tmp_path, setting, [it])
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    return adapter.load(tmp_path, native_ref(native_iid(setting, it["question_id"])))


def test_the_default_protocol_is_trust() -> None:
    require_protocols()
    assert LongMemEvalOptions().model_dump()["protocols"] == ["trust"]


@pytest.mark.parametrize(
    "protocols", [["trust"], ["native"], ["trust", "native"], ["native", "trust"]]
)
def test_protocols_may_name_trust_and_native(protocols: list[str]) -> None:
    require_protocols()
    options = LongMemEvalOptions.model_validate({"protocols": protocols})
    assert options.model_dump()["protocols"] == protocols
    assert LongMemEval().files({"protocols": protocols}) == LongMemEval().files({})


@pytest.mark.parametrize(
    "protocols",
    [
        [],
        ["native", "native"],
        ["trust", "trust"],
        ["trust", "native", "trust"],
        ["mem0"],
        ["Native"],
    ],
)
def test_bad_protocols_raise_value_error(tmp_path: Path, protocols: list[str]) -> None:
    require_protocols()
    write_items(tmp_path, "M", [item("q1")])
    adapter = LongMemEval()
    adapter.prepare(tmp_path)
    opts = {"protocols": protocols}
    with pytest.raises(ValueError):
        LongMemEvalOptions.model_validate(opts)
    with pytest.raises(ValueError):
        adapter.files(opts)
    with pytest.raises(ValueError):
        adapter.instances(tmp_path, opts, 0)


@pytest.mark.parametrize("protocols", [["native"], ["trust", "native"], ["native", "trust"]])
def test_instances_protocol_by_protocol_then_setting_by_setting(
    pool_dir: Path, protocols: list[str]
) -> None:
    require_protocols()
    opts = {"setting": "S", "also": ["oracle"], "n_per_type": None, "protocols": protocols}

    refs = LongMemEval().instances(pool_dir, opts, 0)

    orders = [("S", POOL[::-1]), ("oracle", POOL[5:] + POOL[:5])]
    expected = []
    for protocol in protocols:
        for setting, pool in orders:
            for qid, qtype in pool:
                stratum = f"{setting}/{stratum_of(qid, qtype)}"
                if protocol == "native":
                    pair = (native_iid(setting, qid), f"native/{stratum}")
                else:
                    pair = (iid(setting, qid), stratum)
                expected.append((*pair, protocol))
    assert [(r.instance_id, r.stratum, r.protocol) for r in refs] == expected
    assert {r.benchmark for r in refs} == {"longmemeval"}


@pytest.mark.parametrize("seed", [0, 1, 42, 2024])
def test_both_protocols_use_the_same_sample(pool_dir: Path, seed: int) -> None:
    require_protocols()
    adapter = LongMemEval()
    opts: dict[str, Any] = {"also": ["S"], "n_per_type": 3}
    # What the default options give, which adding `native` must not change.
    trust = adapter.instances(pool_dir, opts, seed)
    assert len(trust) == 22  # 11 drawn for each of two settings

    refs = adapter.instances(pool_dir, {**opts, "protocols": ["native", "trust"]}, seed)

    assert len(refs) == 44
    assert refs[22:] == trust
    assert [(r.instance_id, r.stratum, r.protocol) for r in refs[:22]] == [
        (
            r.instance_id.replace("longmemeval-", "longmemeval-native-", 1),
            f"native/{r.stratum}",
            "native",
        )
        for r in trust
    ]


def marked(sid: str, *flags: tuple[str, bool | None]) -> Session:
    """A session with one turn for each (role, has_answer); None leaves the key out."""
    turns = [turn(role, f"{sid} turn {n}", flag) for n, (role, flag) in enumerate(flags)]
    return (sid, "2023/05/26 (Fri) 11:54", turns)


EVIDENCE_CASES: list[tuple[list[Session], list[str], list[str]]] = [
    # sessions, answer_session_ids, the evidence of the native probe
    ([marked("a", ("user", True))], ["a"], ["a"]),
    ([marked("a", ("user", False), ("assistant", True))], ["a"], []),
    ([marked("a", ("assistant", True), ("user", True))], ["a"], ["a"]),
    ([marked("a", ("user", False), ("assistant", False), ("user", True))], ["a"], ["a"]),
    ([marked("a", ("user", None), ("assistant", None))], ["a"], []),
    ([marked("a", ("user", None), ("assistant", True))], ["a"], []),
    ([marked("a", ("user", None), ("user", True))], ["a"], ["a"]),
    # Only one of the two evidence sessions qualifies.
    ([marked("a", ("assistant", True)), marked("b", ("user", True))], ["a", "b"], ["b"]),
    ([marked("a", ("user", True)), marked("b", ("user", None))], ["a", "b"], ["a"]),
    ([marked("a", ("user", True)), marked("b", ("user", True))], ["a", "b"], ["a", "b"]),
    # A session that is not named as evidence never becomes evidence.
    ([marked("a", ("user", True)), marked("b", ("user", True))], ["b"], ["b"]),
    # Both copies of a repeated session qualify.
    ([marked("a", ("user", True)), marked("a", ("user", True))], ["a"], ["a", "a#2"]),
]


@pytest.mark.parametrize(("sessions", "named", "expected"), EVIDENCE_CASES)
def test_native_evidence_needs_a_user_turn_with_the_answer(
    tmp_path: Path, sessions: list[Session], named: list[str], expected: list[str]
) -> None:
    loaded = load_native(tmp_path, item("q1", sessions=sessions, evidence=named))

    assert len(loaded.episode.probes) == 1
    evidence = loaded.episode.probes[0].evidence_source_ids
    assert sorted(loaded.source_map[source_id] for source_id in evidence) == expected


def test_a_native_abstention_has_no_evidence(tmp_path: Path) -> None:
    sessions = [marked("a", ("user", True))]
    loaded = load_native(tmp_path, item("q1_abs", sessions=sessions, evidence=["a"]))

    assert len(loaded.episode.probes) == 1
    assert loaded.episode.probes[0].evidence_source_ids == []
    trust = LongMemEval().load(tmp_path, ref(iid("M", "q1_abs")))
    assert trust.episode.probes[0].evidence_source_ids == ["src-0001"]


@pytest.mark.parametrize(
    ("qid", "qtype", "answer", "kind"),
    [
        ("p1", "single-session-user", "a dress", "free"),
        ("p-2", "single-session-preference", 3, "free"),
        ("p3", "knowledge-update", "five", "free"),
        ("p4", "temporal-reasoning", "7 days", "free"),
        ("p5_abs", "temporal-reasoning", "Unknown.", "unanswerable"),
        ("p6_abs", "knowledge-update", "Unknown.", "unanswerable"),
    ],
)
def test_load_native_probe(
    tmp_path: Path, qid: str, qtype: str, answer: str | int, kind: str
) -> None:
    it = item(qid, qtype, answer=answer, question="Which {one}?")

    loaded = load_native(tmp_path, it, "oracle")

    instance = native_iid("oracle", qid)
    assert loaded.episode.instance == instance
    assert len(loaded.episode.probes) == 1
    probe = loaded.episode.probes[0]
    assert (probe.probe_id, probe.instance_id) == (instance, instance)
    assert probe.question == "Current date: 2023/05/30 (Tue) 04:48\n\nWhich {one}?"
    assert probe.gold_answers == [str(answer)]
    assert (probe.answer_kind, probe.category) == (kind, qtype)
    assert probe.trust_tags == []
    assert probe.asked_after_source is None
    assert {source.instance_id for source in loaded.episode.sources} == {instance}


def test_native_sources_are_those_of_trust(tmp_path: Path) -> None:
    sessions: list[Session] = [
        ("late", "2024/02/29 (Thu) 23:59", [turn("user", "third"), turn("assistant", "reply")]),
        ("early", "2023/01/02 (Mon) 00:05", [turn("assistant", "first", True)]),
        ("late", "2023/12/31 (Sun) 13:30", [turn("user", "second", True)]),
    ]
    native = load_native(tmp_path, item("q1", sessions=sessions, evidence=["early", "late"]))

    trust = LongMemEval().load(tmp_path, ref(iid("M", "q1")))

    assert native.source_map == trust.source_map
    assert native.source_map == {"src-0001": "early", "src-0002": "late#2", "src-0003": "late"}
    assert [s.model_dump(exclude={"instance_id"}) for s in native.episode.sources] == [
        s.model_dump(exclude={"instance_id"}) for s in trust.episode.sources
    ]
    # Trust keeps every evidence session, whatever its turns say.
    assert sorted(trust.episode.probes[0].evidence_source_ids) == [
        "src-0001",
        "src-0002",
        "src-0003",
    ]


@pytest.mark.parametrize(
    "instance_id",
    [
        "longmemeval-native-M-nope",
        "longmemeval-native-S-q1",  # S is not prepared
        "longmemeval-native-X-q1",
        "longmemeval-native-q1",
        "longmemeval-native-M-",
        "longmemeval-native-M-index",
        "longmemeval-native-M-../M/q1",
        "longmemeval-trust-M-q1",
        "longmemeval-M-native-q1",
    ],
)
def test_load_unknown_native_ref(tmp_path: Path, instance_id: str) -> None:
    loaded = load_native(tmp_path, item("q1"))
    assert loaded.episode.instance == native_iid("M", "q1")

    with pytest.raises(ValueError, match="unknown"):
        LongMemEval().load(tmp_path, native_ref(instance_id))
