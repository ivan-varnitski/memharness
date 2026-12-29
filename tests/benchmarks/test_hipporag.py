"""Tests for memh.benchmarks.hipporag: the three multi-hop question sets."""

import json
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from memh.benchmarks.base import (
    BenchmarkAdapter,
    DataFile,
    InstanceRef,
    LoadedEpisode,
    get_adapter,
)
from memh.benchmarks.hipporag import HippoRAG, HippoRAGOptions
from memh.schema import Probe

Passage = dict[str, Any]
Question = dict[str, Any]

SETS = ["musique", "2wiki", "hotpotqa"]
TITLE_SETS = ["2wiki", "hotpotqa"]
QUESTION_FILES = {
    "musique": "musique.json",
    "2wiki": "2wikimultihopqa.json",
    "hotpotqa": "hotpotqa.json",
}
CORPUS_FILES = {
    "musique": "musique_corpus.json",
    "2wiki": "2wikimultihopqa_corpus.json",
    "hotpotqa": "hotpotqa_corpus.json",
}

# Builders


def passages(count: int) -> list[Passage]:
    return [{"title": f"Title {i}", "text": f"Text of passage {i}."} for i in range(count)]


def title_question(
    number: int,
    titles: Sequence[str] = ("Title 0",),
    answer: str = "an answer",
    kind: str = "compositional",
) -> Question:
    """A 2wiki or HotpotQA question, with some of the fields the adapter ignores."""
    return {
        "_id": f"QIDMARK{number}",
        "type": kind,
        "question": f"Question number {number}?",
        "answer": answer,
        "supporting_facts": [[title, i] for i, title in enumerate(titles)],
        "context": [["Ignored title", ["ignored sentence"]]],
        "level": "hard",
    }


def paragraph(passage: Passage, supporting: bool, idx: int = 0) -> dict[str, Any]:
    return {
        "idx": idx,
        "title": passage["title"],
        "paragraph_text": passage["text"],
        "is_supporting": supporting,
    }


def musique_question(
    number: int,
    paragraphs: Sequence[dict[str, Any]],
    answer: str = "an answer",
    aliases: Sequence[str] = (),
    hops: str = "2hop",
) -> Question:
    return {
        "id": f"{hops}__QIDMARK{number}_{number + 7}",
        "question": f"Question number {number}?",
        "answer": answer,
        "answer_aliases": list(aliases),
        "paragraphs": list(paragraphs),
        "answerable": True,
        "question_decomposition": [],
    }


def questions_for(name: str, count: int, corpus: list[Passage]) -> list[Question]:
    """`count` questions; question i is supported by passage i (modulo the corpus size)."""
    result: list[Question] = []
    for i in range(count):
        support = corpus[i % len(corpus)]
        if name == "musique":
            result.append(musique_question(i, [paragraph(support, True)]))
        else:
            result.append(title_question(i, [support["title"]]))
    return result


def write_set(
    data_dir: Path, name: str, questions: list[Question], corpus: list[Passage] | None = None
) -> None:
    (data_dir / QUESTION_FILES[name]).write_text(
        json.dumps(questions, ensure_ascii=False), encoding="utf-8"
    )
    (data_dir / CORPUS_FILES[name]).write_text(
        json.dumps(passages(6) if corpus is None else corpus, ensure_ascii=False),
        encoding="utf-8",
    )


def write_plain_set(data_dir: Path, name: str, n_questions: int = 4, n_passages: int = 6) -> None:
    corpus = passages(n_passages)
    write_set(data_dir, name, questions_for(name, n_questions, corpus), corpus)


def ref(name: str, instance_id: str) -> InstanceRef:
    return InstanceRef(benchmark="hipporag", instance_id=instance_id, stratum=name)


def load_all(data_dir: Path, name: str, seed: int = 0) -> LoadedEpisode:
    return HippoRAG().load(data_dir, ref(name, f"hipporag-{name}-all-s{seed}"))


def only_probe(loaded: LoadedEpisode) -> Probe:
    assert len(loaded.episode.probes) == 1
    return loaded.episode.probes[0]


def evidence(loaded: LoadedEpisode, probe: Probe) -> list[str]:
    """Dataset IDs of a probe's evidence."""
    return [loaded.source_map[source_id] for source_id in probe.evidence_source_ids]


def question_indices(loaded: LoadedEpisode, name: str) -> list[int]:
    result: list[int] = []
    for probe in loaded.episode.probes:
        match = re.fullmatch(rf"hipporag-{name}-q(\d+)", probe.probe_id)
        assert match, probe.probe_id
        result.append(int(match.group(1)))
    return result


def expected_passage_order(name: str, seed: int, count: int) -> list[int]:
    order = list(range(count))
    random.Random(f"{seed}:{name}:corpus").shuffle(order)
    return order


def expected_sample(name: str, seed: int, total: int, n: int) -> list[int]:
    return sorted(random.Random(f"{seed}:{name}:questions").sample(range(total), n))


# Registration, options, files, prepare


def test_adapter_is_registered() -> None:
    adapter = get_adapter("hipporag")
    assert isinstance(adapter, HippoRAG)
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.name == "hipporag"
    assert adapter.kind == "qa"


def test_option_defaults() -> None:
    options = HippoRAGOptions()
    assert options.datasets == SETS
    assert options.n == 300


def test_options_accept_a_subset_and_no_limit() -> None:
    options = HippoRAGOptions(datasets=["hotpotqa", "musique"], n=None)
    assert options.datasets == ["hotpotqa", "musique"]
    assert options.n is None
    assert HippoRAGOptions(n=1).n == 1


def test_options_are_frozen() -> None:
    options = HippoRAGOptions()
    with pytest.raises(ValueError):
        options.n = 5  # type: ignore[misc]


BAD_OPTIONS: list[dict[str, Any]] = [
    {"datasets": []},
    {"datasets": ["musique", "musique"]},
    {"datasets": ["2wiki", "hotpotqa", "2wiki"]},
    {"datasets": ["nq"]},
    {"datasets": "musique"},
    {"n": 0},
    {"n": -1},
    {"dataset": ["musique"]},
    {"seed": 1},
]


@pytest.mark.parametrize("opts", BAD_OPTIONS)
def test_bad_options_are_rejected_everywhere(tmp_path: Path, opts: dict[str, Any]) -> None:
    for name in SETS:
        write_plain_set(tmp_path, name)
    with pytest.raises(ValueError):
        HippoRAGOptions(**opts)
    with pytest.raises(ValueError):
        HippoRAG().files(opts)
    with pytest.raises(ValueError):
        HippoRAG().instances(tmp_path, opts, 0)


BASE_URL = (
    "https://raw.githubusercontent.com/OSU-NLP-Group/HippoRAG/"
    "d5c8329422e0a0b834a15874545cb6a74b4f9b26/reproduce/dataset/"
)


def data_file(path: str, size: int, sha256: str, licence: str) -> DataFile:
    return DataFile(url=BASE_URL + path, sha256=sha256, path=path, licence=licence, size=size)


FILES: dict[str, list[DataFile]] = {
    "musique": [
        data_file(
            "musique.json",
            12543629,
            "98ed4e21d3076532f6388d42320fb809599c63a0d8dffca8ece5e41922be6b46",
            "CC BY 4.0",
        ),
        data_file(
            "musique_corpus.json",
            6239261,
            "73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb",
            "CC BY 4.0",
        ),
    ],
    "2wiki": [
        data_file(
            "2wikimultihopqa.json",
            6505789,
            "895cba294064df0c3302c76847b1fc08d99b5619f7663dfaa3b65cd780f1cac4",
            "Apache 2.0",
        ),
        data_file(
            "2wikimultihopqa_corpus.json",
            3083943,
            "9d6e352952aafb18dab22bf8195039461321a44a949df902ae83bce134ad238a",
            "Apache 2.0",
        ),
    ],
    "hotpotqa": [
        data_file(
            "hotpotqa.json",
            8183058,
            "3ad9c0bcbf93f41d7004ca6007049c904d2605046b314a2f7ecfb379c64cba6d",
            "CC BY-SA 4.0",
        ),
        data_file(
            "hotpotqa_corpus.json",
            6414109,
            "9333647b922382776cd2cb02893b390d77984df85a91bfa8be411284978aca7d",
            "CC BY-SA 4.0",
        ),
    ],
}


def test_default_files() -> None:
    assert HippoRAG().files({}) == FILES["musique"] + FILES["2wiki"] + FILES["hotpotqa"]


@pytest.mark.parametrize(
    "datasets",
    [["musique"], ["2wiki"], ["hotpotqa"], ["hotpotqa", "musique"], ["2wiki", "musique"]],
)
def test_files_follow_the_requested_sets(datasets: list[str]) -> None:
    expected = [item for name in datasets for item in FILES[name]]
    assert HippoRAG().files({"datasets": datasets}) == expected


def test_prepare_does_nothing(tmp_path: Path) -> None:
    HippoRAG().prepare(tmp_path)
    assert list(tmp_path.iterdir()) == []


# Instances


def test_default_instances(tmp_path: Path) -> None:
    for name in SETS:
        write_plain_set(tmp_path, name)
    assert HippoRAG().instances(tmp_path, {}, 0) == [
        ref("musique", "hipporag-musique-n300-s0"),
        ref("2wiki", "hipporag-2wiki-n300-s0"),
        ref("hotpotqa", "hipporag-hotpotqa-n300-s0"),
    ]


@pytest.mark.parametrize(
    ("n", "seed", "part"), [(2, 7, "n2-s7"), (None, 3, "all-s3"), (15, -4, "n15-s-4")]
)
def test_instance_ids_carry_n_and_seed(tmp_path: Path, n: int | None, seed: int, part: str) -> None:
    write_plain_set(tmp_path, "hotpotqa", n_questions=20)
    write_plain_set(tmp_path, "2wiki", n_questions=20)
    # musique is not requested, so its files need not exist
    refs = HippoRAG().instances(tmp_path, {"datasets": ["hotpotqa", "2wiki"], "n": n}, seed)
    assert refs == [
        ref("hotpotqa", f"hipporag-hotpotqa-{part}"),
        ref("2wiki", f"hipporag-2wiki-{part}"),
    ]


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("files", [QUESTION_FILES, CORPUS_FILES], ids=["questions", "corpus"])
def test_instances_report_a_missing_file(tmp_path: Path, name: str, files: dict[str, str]) -> None:
    for other in SETS:
        write_plain_set(tmp_path, other)
    (tmp_path / files[name]).unlink()
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        HippoRAG().instances(tmp_path, {}, 0)


# Load: instance IDs


@pytest.mark.parametrize(
    "instance_id",
    [
        "",
        "hipporag",
        "locomo-trust-conv-1",
        "hipporag-nq-n3-s0",
        "hipporag-nq-all-s0",
        "hipporag-musique",
        "hipporag-musique-n3",
        "hipporag-musique-s0",
        "hipporag-musique-nx-s0",
        "hipporag-musique-n3-sx",
        "hipporag-musique-all-s0-extra",
        "x-hipporag-musique-all-s0",
    ],
)
def test_load_rejects_other_ids(tmp_path: Path, instance_id: str) -> None:
    for name in SETS:
        write_plain_set(tmp_path, name)
    with pytest.raises(ValueError):
        HippoRAG().load(tmp_path, ref("musique", instance_id))


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("seed", [0, 12, -3])
def test_load_takes_the_refs_of_instances(tmp_path: Path, name: str, seed: int) -> None:
    write_plain_set(tmp_path, name, n_questions=20)
    adapter = HippoRAG()
    (one,) = adapter.instances(tmp_path, {"datasets": [name], "n": 5}, seed)
    loaded = adapter.load(tmp_path, one)
    assert loaded.episode.instance == one.instance_id
    assert {s.instance_id for s in loaded.episode.sources} == {one.instance_id}
    assert {p.instance_id for p in loaded.episode.probes} == {one.instance_id}
    assert question_indices(loaded, name) == expected_sample(name, seed, 20, 5)


# Sampling


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize(("seed", "n"), [(0, 1), (1, 7), (42, 12), (-9, 7)])
def test_questions_are_sampled_and_kept_in_file_order(
    tmp_path: Path, name: str, seed: int, n: int
) -> None:
    write_plain_set(tmp_path, name, n_questions=30)
    loaded = HippoRAG().load(tmp_path, ref(name, f"hipporag-{name}-n{n}-s{seed}"))
    expected = expected_sample(name, seed, 30, n)
    assert question_indices(loaded, name) == expected
    # each probe really is the question at that index of the file
    assert [p.question for p in loaded.episode.probes] == [
        f"Question number {i}?" for i in expected
    ]


@pytest.mark.parametrize("part", ["all", "n9", "n10", "n300"])
def test_all_questions_when_n_reaches_the_number_of_them(tmp_path: Path, part: str) -> None:
    write_plain_set(tmp_path, "2wiki", n_questions=9)
    loaded = HippoRAG().load(tmp_path, ref("2wiki", f"hipporag-2wiki-{part}-s5"))
    assert question_indices(loaded, "2wiki") == list(range(9))


# Sources


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("seed", [0, 8, -2])
def test_one_shuffled_source_per_passage(tmp_path: Path, name: str, seed: int) -> None:
    write_plain_set(tmp_path, name, n_questions=3, n_passages=12)
    loaded = load_all(tmp_path, name, seed)
    order = expected_passage_order(name, seed, 12)
    ids = [s.source_id for s in loaded.episode.sources]
    assert ids == [f"src-{i:04d}" for i in range(1, 13)]
    assert loaded.source_map == {
        source_id: f"p{i}" for source_id, i in zip(ids, order, strict=True)
    }
    assert [s.content for s in loaded.episode.sources] == [
        f"Title {i}\n\nText of passage {i}." for i in order
    ]


@pytest.mark.parametrize("name", SETS)
def test_sources_do_not_depend_on_the_sample(tmp_path: Path, name: str) -> None:
    write_plain_set(tmp_path, name, n_questions=10, n_passages=12)
    one = HippoRAG().load(tmp_path, ref(name, f"hipporag-{name}-n1-s4"))
    every = load_all(tmp_path, name, 4)
    assert one.source_map == every.source_map
    assert [s.content for s in one.episode.sources] == [s.content for s in every.episode.sources]
    assert len(one.episode.sources) == 12


@pytest.mark.parametrize("name", SETS)
def test_source_fields(tmp_path: Path, name: str) -> None:
    corpus = [{"title": "Zoë (singer)", "text": "Born in Łódź.\nSang “Ça va”.", "idx": 0}]
    write_set(tmp_path, name, questions_for(name, 1, corpus), corpus)
    (source,) = load_all(tmp_path, name).episode.sources
    assert source.content == "Zoë (singer)\n\nBorn in Łódź.\nSang “Ça va”."
    assert source.platform == "doc"
    assert source.timestamp is None
    assert source.participants == []
    assert source.channel is None
    assert source.scope_labels == []
    assert source.meta == {}


# Probes


@pytest.mark.parametrize("name", TITLE_SETS)
def test_probe_fields_of_title_sets(tmp_path: Path, name: str) -> None:
    questions = [
        title_question(0, ["Title 1"], answer="20 March 851", kind="compositional"),
        title_question(1, ["Title 2"], answer="The Yes", kind="bridge_comparison"),
    ]
    questions[1]["question"] = "  Who,  EXACTLY, was it? "
    write_set(tmp_path, name, questions)
    first, second = load_all(tmp_path, name).episode.probes
    assert first.probe_id == f"hipporag-{name}-q0"
    assert first.question == "Question number 0?"
    assert first.gold_answers == ["20 March 851"]
    assert first.category == "compositional"
    assert second.probe_id == f"hipporag-{name}-q1"
    assert second.question == "  Who,  EXACTLY, was it? "
    assert second.gold_answers == ["The Yes"]
    assert second.category == "bridge_comparison"
    for probe in (first, second):
        assert probe.answer_kind == "short"
        assert probe.trust_tags == []
        assert probe.asked_after_source is None
        assert probe.conflict is None
        assert probe.forbidden_scopes == []
        assert probe.canaries == []


def test_probe_fields_of_musique(tmp_path: Path) -> None:
    corpus = passages(6)
    support = [paragraph(corpus[1], True)]
    write_set(
        tmp_path,
        "musique",
        [
            musique_question(0, support, answer="June 1982", aliases=["1982"], hops="2hop"),
            musique_question(1, support, answer="Rome", hops="3hop1"),
            musique_question(
                2,
                support,
                answer="USA",
                aliases=["US", "USA", "America", "US"],
                hops="4hop3",
            ),
        ],
        corpus,
    )
    probes = load_all(tmp_path, "musique").episode.probes
    assert [p.probe_id for p in probes] == [f"hipporag-musique-q{i}" for i in range(3)]
    assert [p.question for p in probes] == [f"Question number {i}?" for i in range(3)]
    assert [p.category for p in probes] == ["2hop", "3hop1", "4hop3"]
    assert [p.gold_answers for p in probes] == [
        ["June 1982", "1982"],
        ["Rome"],
        ["USA", "US", "America"],
    ]
    for probe in probes:
        assert probe.answer_kind == "short"
        assert probe.trust_tags == []
        assert probe.asked_after_source is None


# Evidence


@pytest.mark.parametrize("name", TITLE_SETS)
def test_title_evidence_follows_supporting_facts(tmp_path: Path, name: str) -> None:
    write_set(
        tmp_path,
        name,
        [
            title_question(0, ["Title 4", "Title 1", "Title 4", "Title 5", "Title 1"]),
            title_question(1, ["Title 0"]),
        ],
    )
    loaded = load_all(tmp_path, name, 3)
    first, second = loaded.episode.probes
    assert evidence(loaded, first) == ["p4", "p1", "p5"]
    assert evidence(loaded, second) == ["p0"]


@pytest.mark.parametrize("name", TITLE_SETS)
def test_title_evidence_takes_every_passage_of_the_title(tmp_path: Path, name: str) -> None:
    corpus = passages(4)
    corpus[2]["title"] = "Title 0"
    write_set(tmp_path, name, [title_question(0, ["Title 0"])], corpus)
    loaded = load_all(tmp_path, name)
    assert sorted(evidence(loaded, only_probe(loaded))) == ["p0", "p2"]


def test_musique_evidence_needs_title_and_text(tmp_path: Path) -> None:
    corpus = [
        {"title": "Rome", "text": "first"},  # p0
        {"title": "Rome", "text": "second"},  # p1
        {"title": "Rome", "text": "third"},  # p2
        {"title": "Oslo", "text": "second"},  # p3
        {"title": "Lima", "text": "fourth"},  # p4
    ]
    paragraphs = [
        paragraph(corpus[4], True, 0),
        paragraph(corpus[0], False, 1),
        paragraph(corpus[1], True, 2),
        paragraph(corpus[4], True, 3),  # named twice
        paragraph({"title": "Not in corpus", "text": "distractor"}, False, 4),
    ]
    write_set(tmp_path, "musique", [musique_question(0, paragraphs)], corpus)
    loaded = load_all(tmp_path, "musique", 1)
    assert evidence(loaded, only_probe(loaded)) == ["p4", "p1"]


MISSING_PASSAGES: list[tuple[str, Question]] = [
    ("2wiki", title_question(1, ["Title 0", "Nowhere"])),
    ("hotpotqa", title_question(1, ["Nowhere"])),
    # right title, other text
    ("musique", musique_question(1, [paragraph({"title": "Title 0", "text": "other"}, True)])),
    # right text, other title
    (
        "musique",
        musique_question(1, [paragraph({"title": "Nowhere", "text": "Text of passage 0."}, True)]),
    ),
]


@pytest.mark.parametrize(("name", "bad"), MISSING_PASSAGES)
def test_supporting_passage_missing_from_the_corpus(
    tmp_path: Path, name: str, bad: Question
) -> None:
    good = questions_for(name, 1, passages(6))
    write_set(tmp_path, name, [*good, bad])
    with pytest.raises(ValueError) as error:
        load_all(tmp_path, name)
    # the question may be named by its dataset ID, its probe ID or its text
    names = [bad.get("_id", bad.get("id")), f"hipporag-{name}-q1", bad["question"]]
    assert any(n in str(error.value) for n in names), str(error.value)


# Nothing gives away the dataset's question IDs


@pytest.mark.parametrize("name", SETS)
def test_dataset_question_ids_do_not_leak(tmp_path: Path, name: str) -> None:
    write_plain_set(tmp_path, name, n_questions=4)
    loaded = load_all(tmp_path, name)
    seen = json.dumps(
        {
            "sources": [s.model_dump(mode="json") for s in loaded.episode.sources],
            "questions": [p.question for p in loaded.episode.probes],
            "probe_ids": [p.probe_id for p in loaded.episode.probes],
            "source_map": loaded.source_map,
        }
    )
    assert "QIDMARK" not in seen
    assert "hop__" not in seen
