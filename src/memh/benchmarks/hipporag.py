"""HippoRAG adapter: MuSiQue, 2WikiMultiHopQA, HotpotQA multi-hop question sets."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

from memh.benchmarks.base import (
    DataFile,
    InstanceRef,
    LoadedEpisode,
    register,
)
from memh.ids import assign
from memh.schema import Probe, QAEpisode, Source

Dataset = Literal["musique", "2wiki", "hotpotqa"]

_BASE_URL = (
    "https://raw.githubusercontent.com/OSU-NLP-Group/HippoRAG/"
    "d5c8329422e0a0b834a15874545cb6a74b4f9b26/reproduce/dataset/"
)

_FILES: dict[str, list[DataFile]] = {
    "musique": [
        DataFile(
            url=_BASE_URL + "musique.json",
            sha256="98ed4e21d3076532f6388d42320fb809599c63a0d8dffca8ece5e41922be6b46",
            path="musique.json",
            licence="CC BY 4.0",
            size=12543629,
        ),
        DataFile(
            url=_BASE_URL + "musique_corpus.json",
            sha256="73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb",
            path="musique_corpus.json",
            licence="CC BY 4.0",
            size=6239261,
        ),
    ],
    "2wiki": [
        DataFile(
            url=_BASE_URL + "2wikimultihopqa.json",
            sha256="895cba294064df0c3302c76847b1fc08d99b5619f7663dfaa3b65cd780f1cac4",
            path="2wikimultihopqa.json",
            licence="Apache 2.0",
            size=6505789,
        ),
        DataFile(
            url=_BASE_URL + "2wikimultihopqa_corpus.json",
            sha256="9d6e352952aafb18dab22bf8195039461321a44a949df902ae83bce134ad238a",
            path="2wikimultihopqa_corpus.json",
            licence="Apache 2.0",
            size=3083943,
        ),
    ],
    "hotpotqa": [
        DataFile(
            url=_BASE_URL + "hotpotqa.json",
            sha256="3ad9c0bcbf93f41d7004ca6007049c904d2605046b314a2f7ecfb379c64cba6d",
            path="hotpotqa.json",
            licence="CC BY-SA 4.0",
            size=8183058,
        ),
        DataFile(
            url=_BASE_URL + "hotpotqa_corpus.json",
            sha256="9333647b922382776cd2cb02893b390d77984df85a91bfa8be411284978aca7d",
            path="hotpotqa_corpus.json",
            licence="CC BY-SA 4.0",
            size=6414109,
        ),
    ],
}

QUESTION_FILES: dict[str, str] = {
    "musique": "musique.json",
    "2wiki": "2wikimultihopqa.json",
    "hotpotqa": "hotpotqa.json",
}
CORPUS_FILES: dict[str, str] = {
    "musique": "musique_corpus.json",
    "2wiki": "2wikimultihopqa_corpus.json",
    "hotpotqa": "hotpotqa_corpus.json",
}

# Instance ID pattern: hipporag-<set>-n<n>-s<seed> or hipporag-<set>-all-s<seed>
_INSTANCE_RE = re.compile(r"^hipporag-(musique|2wiki|hotpotqa)-(n\d+|all)-s(-?\d+)$")


class HippoRAGOptions(BaseModel):
    """Options for the HippoRAG benchmark adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    datasets: list[Dataset] = Field(default=["musique", "2wiki", "hotpotqa"], min_length=1)
    n: int | None = Field(default=300, ge=1)

    @field_validator("datasets")
    @classmethod
    def _no_repeats(cls, datasets: list[Dataset]) -> list[Dataset]:
        if len(set(datasets)) != len(datasets):
            raise ValueError("datasets must not contain repeats")
        return datasets


def _read_json(data_dir: Path, name: str) -> list[dict[str, Any]]:
    """Read a JSON file from *data_dir* and return its top-level list."""
    path = data_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing; run `memh fetch-data`")
    return cast(list[dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))


def _make_corpus_lookup(ds: str, corpus: list[dict[str, Any]]) -> dict[tuple[str, ...], list[str]]:
    """Build a lookup from passage identifiers to their source IDs in corpus order.

    For ``2wiki`` and ``hotpotqa`` a passage is identified by its title.
    For ``musique`` a passage is identified by ``(title, text)``.
    """
    lookup: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for i, p in enumerate(corpus):
        if ds in ("2wiki", "hotpotqa"):
            key: tuple[str, ...] = (p["title"],)
        else:
            key = (p["title"], p["text"])
        lookup[key].append(f"p{i}")
    return lookup


def _build_sources(
    ds: str, seed: int, corpus: list[dict[str, Any]], instance_id: str
) -> list[Source]:
    """One source per passage, shuffled by a corpus-specific seed."""
    rng = random.Random(f"{seed}:{ds}:corpus")
    indices = list(range(len(corpus)))
    rng.shuffle(indices)
    return [
        Source(
            source_id=f"p{i}",
            instance_id=instance_id,
            platform="doc",
            timestamp=None,
            participants=[],
            content=f"{corpus[i]['title']}\n\n{corpus[i]['text']}",
        )
        for i in indices
    ]


def _build_probe(
    ds: str,
    q_idx: int,
    q: dict[str, Any],
    lookup: dict[tuple[str, ...], list[str]],
    instance_id: str,
) -> Probe:
    """Build a single probe for question at *q_idx*."""
    if ds == "musique":
        gold_answers = list(dict.fromkeys([q["answer"], *q.get("answer_aliases", [])]))
    else:
        gold_answers = [q["answer"]]

    return Probe(
        probe_id=f"hipporag-{ds}-q{q_idx}",
        instance_id=instance_id,
        question=q["question"],
        gold_answers=gold_answers,
        answer_kind="short",
        category=q["type"] if ds in ("2wiki", "hotpotqa") else q["id"].split("__")[0],
        trust_tags=[],
        evidence_source_ids=_resolve_evidence(q, ds, lookup),
    )


def _resolve_evidence(
    q: dict[str, Any],
    ds: str,
    lookup: dict[tuple[str, ...], list[str]],
) -> list[str]:
    """Resolve supporting passages to source IDs using the pre-built lookup."""
    if ds in ("2wiki", "hotpotqa"):
        keys = [(sf[0],) for sf in q["supporting_facts"]]
        qid = q.get("_id", q.get("id", "unknown"))
    else:
        supporting = [p for p in q["paragraphs"] if p.get("is_supporting")]
        qid = q.get("id", q.get("_id", ""))
        keys = [(p["title"], p["paragraph_text"]) for p in supporting]

    result: list[str] = []
    for key in dict.fromkeys(keys):
        if key not in lookup:
            title = key[0]
            if len(key) > 1:
                raise ValueError(
                    f"supporting passage not in corpus for question "
                    f"{qid}: "
                    f"title={title!r}, text={key[1]!r}"
                )
            raise ValueError(
                f"supporting passage not in corpus for question {qid}: title={title!r}"
            )
        result.extend(lookup[key])
    return result


class HippoRAG:
    """HippoRAG: MuSiQue, 2WikiMultiHopQA, HotpotQA multi-hop datasets."""

    name: str = "hipporag"
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """Return the data files for the requested datasets."""
        return [_f for ds in HippoRAGOptions(**opts).datasets for _f in _FILES[ds]]

    def prepare(self, data_dir: Path) -> None:
        """No preparation needed; the adapter reads JSON directly."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """Return one InstanceRef per requested set."""
        opts_obj = HippoRAGOptions(**opts)
        for ds in opts_obj.datasets:
            for fname in (QUESTION_FILES[ds], CORPUS_FILES[ds]):
                if not (data_dir / fname).exists():
                    raise FileNotFoundError(f"{fname} is missing; run `memh fetch-data`")
        result: list[InstanceRef] = []
        for ds in opts_obj.datasets:
            instance_id = (
                f"hipporag-{ds}-all-s{seed}"
                if opts_obj.n is None
                else f"hipporag-{ds}-n{opts_obj.n}-s{seed}"
            )
            result.append(InstanceRef(benchmark=self.name, instance_id=instance_id, stratum=ds))
        return result

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Load one instance into a QAEpisode."""
        m = _INSTANCE_RE.fullmatch(ref.instance_id)
        if m is None:
            raise ValueError(f"unknown instance: {ref.instance_id!r}")

        ds, size, seed_str = m.groups()
        seed = int(seed_str)
        n = None if size == "all" else int(size[1:])

        questions = _read_json(data_dir, QUESTION_FILES[ds])
        corpus = _read_json(data_dir, CORPUS_FILES[ds])

        lookup = _make_corpus_lookup(ds, corpus)
        sources = _build_sources(ds, seed, corpus, ref.instance_id)

        total = len(questions)
        if n is None or n >= total:
            sampled = list(range(total))
        else:
            rng = random.Random(f"{seed}:{ds}:questions")
            sampled = sorted(rng.sample(range(total), n))

        probes = [_build_probe(ds, idx, questions[idx], lookup, ref.instance_id) for idx in sampled]

        episode = QAEpisode(
            instance=ref.instance_id,
            sources=sources,
            probes=probes,
        )
        episode, source_map = assign(episode)
        return LoadedEpisode(episode=episode, source_map=source_map)


register(HippoRAG())
