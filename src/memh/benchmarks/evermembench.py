"""EverMemBench adapter: multi-party, multi-group conversations over a year."""

from __future__ import annotations

import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from memh.benchmarks.base import (
    DataFile,
    InstanceRef,
    LoadedEpisode,
    register,
)
from memh.ids import assign
from memh.schema import AnswerKind, Probe, QAEpisode, Source, TrustTag

Topic = Literal["01", "02", "03", "04", "05"]

_BASE = (
    "https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic/resolve/"
    "a6b210a32248e841967b7b64a64281d2ff3f669d/"
)

_FILES: list[tuple[str, int, str]] = [
    (
        "01/dialogue.json",
        4297448,
        "16e4fc66c47eb742cc75097ab5ea6d95e1fae8963841391e58a8e4ec35ace2dc",
    ),
    ("01/qa_01.json", 1248210, "358e22d138e24c5e655fc2c09e7f63e22e25603a065d65c946ab30ed57884d3c"),
    (
        "02/dialogue.json",
        4269292,
        "37008035d1f7804a12079e4475f612a2b194b3c1c321c7a674e50d8ee57f4e0f",
    ),
    ("02/qa_02.json", 1199366, "46ac2dbe2e88b0752f9777feae4c430b033137dd84f1fe1bd749338dc4b1b446"),
    (
        "03/dialogue.json",
        4370338,
        "eeb18a989e6b4f59ae23d91fcc69d8ddbee8c917793c81ae623ecee9388dc8b5",
    ),
    ("03/qa_03.json", 1180153, "81b35a8349bdbfb0f5232dfb00a48779170f3eaa2b499ad5b09de5704c19d9e7"),
    (
        "04/dialogue.json",
        4216786,
        "3870ce44dfef56cebdc0236c19825eb0c5ea84e028b466e9f9fdb59349cbd56c",
    ),
    ("04/qa_04.json", 1232351, "47579156659cdedab6419d5ffa2f3030ca2a917bd3c3f134eaf16db318769797"),
    (
        "05/dialogue.json",
        4247034,
        "0434cd414d01ed4fb22e37c016ee647c3d0ea5e94fe1edf7d72dcf4ae42158e8",
    ),
    ("05/qa_05.json", 1266310, "2e5038135dcc6f8ae98b3bcbf956f0d03f9086335436c84504552a2124910d2b"),
]

_TYPE_INFO: dict[str, tuple[str, list[TrustTag]]] = {
    "F_SH": ("recall-single-hop", []),
    "F_MH": ("recall-multi-hop", []),
    "F_TP": ("recall-temporal", ["temporal"]),
    "MA_C": ("awareness-constraint", []),
    "MA_P": ("awareness-proactivity", []),
    "MA_U": ("awareness-update", ["update"]),
    "P_Style": ("profile-style", []),
    "P_Skill": ("profile-skill", []),
    "P_Title": ("profile-role", []),
}

_INSTANCE_RE = re.compile(r"^evermembench-(\d{2})-(all|n(\d+))-s(-?\d+)$")


class EverMemBenchOptions(BaseModel):
    """Options for the EverMemBench benchmark adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    topics: list[Topic] = Field(default=["01", "02", "03", "04", "05"], min_length=1)
    n: int | None = Field(default=200, ge=1)

    @field_validator("topics")
    @classmethod
    def _no_repeats(cls, topics: list[Topic]) -> list[Topic]:
        if len(set(topics)) != len(topics):
            raise ValueError("topics must not contain duplicates")
        return topics


def _path(data_dir: Path, topic: str, name: str) -> Path:
    """The path of a file of *topic*, or raise if it is missing."""
    path = data_dir / topic / name
    if not path.exists():
        raise FileNotFoundError(f"{topic}/{name} is missing; run `memh fetch-data`")
    return path


def _read(data_dir: Path, topic: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read dialogue.json and qa_<topic>.json for *topic* from *data_dir*."""
    dialogue_path = _path(data_dir, topic, "dialogue.json")
    qa_path = _path(data_dir, topic, f"qa_{topic}.json")
    dialogues = json.loads(dialogue_path.read_text(encoding="utf-8"))
    questions = json.loads(qa_path.read_text(encoding="utf-8"))
    return dialogues, questions


def _build_sources(dialogues: list[dict[str, Any]], instance_id: str) -> list[Source]:
    """Build Source objects from dialogue data, sorted by first-message timestamp."""
    sources: list[Source] = []
    for day in dialogues:
        groups = day.get("dialogues") or {}
        for group_name, messages in groups.items():
            if not messages:
                continue
            # Every time is parsed, so that a bad one raises.
            times = [datetime.strptime(msg["time"], "%Y-%m-%d %H:%M:%S") for msg in messages]
            lines = [
                f"[{msg['time'].split(' ')[1][:5]}] {msg['speaker']}: {msg['dialogue']}"
                for msg in messages
            ]
            sources.append(
                Source(
                    source_id=f"{day['date']}/{group_name}",
                    instance_id=instance_id,
                    timestamp=times[0],
                    platform="chat",
                    channel=group_name,
                    participants=list(dict.fromkeys(msg["speaker"] for msg in messages)),
                    content="\n\n".join(lines),
                )
            )
    return sorted(sources, key=lambda s: s.timestamp or datetime.min)


def _parse_message_index(index_str: str) -> list[int]:
    """Parse '2-3, 6-7' into [2, 3, 6, 7]."""
    result: list[int] = []
    for part in str(index_str).split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            result.extend(range(int(start), int(end) + 1))
        else:
            result.append(int(part))
    return result


def _parse_evidence(
    refs: list[dict[str, Any]],
    source_ids: set[str],
    question_id: str,
) -> tuple[list[str], dict[str, list[str]]]:
    """Parse reference list R into evidence source IDs and message indices."""
    evidence: list[str] = []
    messages: list[str] = []
    for ref in refs:
        source_id = f"{ref['date']}/{ref['group']}"
        if source_id not in source_ids:
            raise ValueError(f"reference to {source_id} has no messages (question: {question_id})")
        evidence.append(source_id)
        messages.extend(f"{source_id}/{i}" for i in _parse_message_index(ref["message_index"]))
    return list(dict.fromkeys(evidence)), {"messages": list(dict.fromkeys(messages))}


def _build_choice_question(seed: int, question: dict[str, Any]) -> tuple[str, str]:
    """Build the question text and the gold answer for a choice question."""
    texts = [question["options"][letter].removeprefix(f"{letter}. ") for letter in "ABCD"]
    right_text = texts["ABCD".index(question["A"])]
    random.Random(f"{seed}:{question['id']}").shuffle(texts)
    lines = [f"{letter}. {text}" for letter, text in zip("ABCD", texts, strict=True)]
    # Options can have equal texts; the last line with the right text is the gold answer.
    gold = [line for line in lines if line[3:] == right_text][-1]
    return f"{question['Q']}\n\n" + "\n".join(lines), gold


def _extract_type_from_id(qid: str) -> str:
    """Extract the task type from a question ID like 'MA_C_Top01_001'."""
    return qid.split("_Top")[0]


def _sample_questions(
    questions: list[dict[str, Any]],
    topic: str,
    k: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Equal-by-type sampling: round-robin over types in list order."""
    queues: dict[str, list[str]] = {}
    for kind in _TYPE_INFO:
        queue = [q["id"] for q in questions if _extract_type_from_id(q["id"]) == kind]
        random.Random(f"{seed}:{topic}:{kind}").shuffle(queue)
        queues[kind] = queue

    taken_ids: list[str] = []
    while len(taken_ids) < k and any(queues.values()):
        for kind in _TYPE_INFO:
            if queues[kind] and len(taken_ids) < k:
                taken_ids.append(queues[kind].pop(0))

    taken_set = set(taken_ids)
    return [q for q in questions if q["id"] in taken_set]


def _build_probes(
    sampled_questions: list[dict[str, Any]],
    topic: str,
    seed: int,
    instance_id: str,
    source_ids: set[str],
) -> tuple[list[Probe], dict[str, dict[str, list[str]]]]:
    """Build Probe objects and evidence mapping for sampled questions."""
    probes: list[Probe] = []
    probe_meta: dict[str, dict[str, list[str]]] = {}
    for question in sampled_questions:
        kind = _extract_type_from_id(question["id"])
        category, tags = _TYPE_INFO[kind]
        probe_id = f"evermembench-{topic}-{kind}-{question['id'].split('_')[-1]}"
        evidence, messages = _parse_evidence(question.get("R", []), source_ids, question["id"])

        if question.get("options") is None:
            question_text, gold = question["Q"], question["A"]
            answer_kind: AnswerKind = "free"
        else:
            question_text, gold = _build_choice_question(seed, question)
            answer_kind = "short"

        probes.append(
            Probe(
                probe_id=probe_id,
                instance_id=instance_id,
                question=question_text,
                gold_answers=[gold],
                answer_kind=answer_kind,
                category=category,
                trust_tags=tags,
                evidence_source_ids=evidence,
            )
        )
        probe_meta[probe_id] = messages
    return probes, probe_meta


class EverMemBench:
    """EverMemBench: multi-party conversations with QA probes."""

    name: str = "evermembench"
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """Return the data files needed for these options."""
        options = EverMemBenchOptions(**opts)
        return [
            DataFile(
                url=_BASE + path,
                sha256=sha256,
                path=path,
                licence="Apache 2.0",
                size=size,
            )
            for topic in options.topics
            for path, size, sha256 in _FILES
            if path.startswith(topic + "/")
        ]

    def prepare(self, data_dir: Path) -> None:
        """No preparation needed; the adapter reads JSON directly."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """One InstanceRef per requested topic, with question count share."""
        options = EverMemBenchOptions(**opts)
        topics = options.topics
        for topic in topics:
            _path(data_dir, topic, "dialogue.json")
            _path(data_dir, topic, f"qa_{topic}.json")

        if options.n is None:
            sizes = ["all"] * len(topics)
        else:
            # The first topics get one more.
            share, extra = divmod(options.n, len(topics))
            sizes = [f"n{share + 1}"] * extra + [f"n{share}"] * (len(topics) - extra)
        # A topic without questions has no instance.
        return [
            InstanceRef(
                benchmark=self.name,
                instance_id=f"evermembench-{topic}-{size}-s{seed}",
                stratum=topic,
            )
            for topic, size in zip(topics, sizes, strict=True)
            if size != "n0"
        ]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Load one instance into a QAEpisode with opaque source IDs."""
        match = _INSTANCE_RE.fullmatch(ref.instance_id)
        if match is None:
            raise ValueError(f"unknown instance: {ref.instance_id!r}")

        topic = match.group(1)
        if topic not in get_args(Topic):
            raise ValueError(f"unknown topic {topic!r}")
        if topic != ref.stratum:
            raise ValueError(f"topic {topic!r} does not match stratum {ref.stratum!r}")
        seed = int(match.group(4))

        dialogues, questions = _read(data_dir, topic)
        for question in questions:
            kind = _extract_type_from_id(question["id"])
            if kind not in _TYPE_INFO:
                raise ValueError(f"unknown task type {kind!r}")

        k = len(questions) if match.group(2) == "all" else int(match.group(3))
        sampled = _sample_questions(questions, topic, k, seed)
        sources = _build_sources(dialogues, ref.instance_id)
        source_ids = {s.source_id for s in sources}
        probes, probe_meta = _build_probes(sampled, topic, seed, ref.instance_id, source_ids)
        episode = QAEpisode(instance=ref.instance_id, sources=sources, probes=probes)
        episode, source_map = assign(episode)
        return LoadedEpisode(episode=episode, source_map=source_map, probe_meta=probe_meta)


register(EverMemBench())
