"""The BEAM adapter: each long conversation becomes one `QAEpisode` with its 20 questions."""

import ast
import json
import os
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, field_validator

from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.ids import assign
from memh.schema import Probe, QAEpisode, Source, TrustTag

Tier = Literal["100k", "500k", "1m", "10m"]

_BEAM = (
    "https://huggingface.co/datasets/Mohammadta/BEAM/resolve/"
    "3205395e897e7318c7b094ef4e6047b9b82dbb03/"
)
_BEAM_10M = (
    "https://huggingface.co/datasets/Mohammadta/BEAM-10M/resolve/"
    "9b2096193fe74e2837e4713e483351e19817773c/"
)
# Tier: repository, path, size, sha256 of each file.
_FILES: dict[Tier, list[tuple[str, str, int, str]]] = {
    "100k": [
        (
            _BEAM,
            "data/100K-00000-of-00001.parquet",
            5429768,
            "c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace",
        )
    ],
    "500k": [
        (
            _BEAM,
            "data/500K-00000-of-00001.parquet",
            33956263,
            "af05921c979355038e1761b7cde3d2dd713200dd3071b278de0200f6c7f30122",
        )
    ],
    "1m": [
        (
            _BEAM,
            "data/1M-00000-of-00001.parquet",
            66156374,
            "41b5acbbb55a586b1305514ef9d9fb03365d9b3331b598a1c2dd7603d93ef533",
        )
    ],
    "10m": [
        (
            _BEAM_10M,
            "data/10M-00000-of-00002.parquet",
            153844664,
            "31d96fd47ec56221d202e68792f26c00e49467dd4b36ee105c36ebd19ef78ad5",
        ),
        (
            _BEAM_10M,
            "data/10M-00001-of-00002.parquet",
            189980875,
            "a4f13fe25af51d57405ae41008689c31d1421377f3efde56a024b441deb2ee65",
        ),
    ],
}
# The other columns give answers away.
_COLUMNS = ["conversation_id", "chat", "probing_questions"]
_MESSAGE_KEYS = ("role", "content", "id", "time_anchor")
_CONVERSATION_ID = re.compile(r"[A-Za-z0-9_-]+")
_INSTANCE_ID = re.compile(r"beam-(100k|500k|1m|10m)-([A-Za-z0-9_-]+)")

_MAX_PART = 40_000  # characters
_JOIN = "\n\n"
# The lookbehind lets a match start only at the start of a run of white space, so that long runs
# are not scanned again from each of their characters.
_MARKER = re.compile(r"(?<!\s)\s*->->[^\n]*")
_DATE = re.compile(r"([A-Za-z]+)-([0-9]{1,2})-([0-9]{4})")
_MONTHS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

_ABILITIES: dict[str, list[TrustTag]] = {
    "abstention": ["abstention"],
    "contradiction_resolution": ["conflict"],
    "knowledge_update": ["update"],
    "temporal_reasoning": ["temporal"],
    "event_ordering": [],
    "information_extraction": [],
    "multi_session_reasoning": [],
    "summarization": [],
    "instruction_following": [],
    "preference_following": [],
}

_Message = dict[str, Any]


class BeamOptions(BaseModel):
    """Options of the BEAM benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tiers: list[Tier] = Field(default=["100k", "1m"], min_length=1)

    @field_validator("tiers")
    @classmethod
    def _no_repeats(cls, tiers: list[Tier]) -> list[Tier]:
        if len(set(tiers)) != len(tiers):
            raise ValueError("tiers must not repeat")
        return tiers


def _sessions(chat: list[Any]) -> list[list[_Message]]:
    """The sessions of a `chat` value in either format, with only the needed message fields."""
    sessions: list[list[_Message]] = []
    for entry in chat:
        if isinstance(entry, dict):  # 10m: plans of batches, all but one of them null
            for batches in entry.values():
                for batch in batches or []:
                    sessions.append([message for turn in batch["turns"] for message in turn])
        else:
            sessions.append(entry)
    return [[{key: message[key] for key in _MESSAGE_KEYS} for message in s] for s in sessions]


def _prepare_tier(sources: list[Path], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    index_path = target / "index.json"
    index_path.unlink(missing_ok=True)  # incomplete until the new index is in place
    for old in target.glob("*.json"):
        old.unlink()
    index: list[str] = []
    # Case is ignored, as macOS file names ignore it; "index" would overwrite the index.
    taken = {"index"}
    for source in sources:
        with pq.ParquetFile(source) as file:
            for batch in file.iter_batches(batch_size=1, columns=_COLUMNS):
                for row in batch.to_pylist():
                    conversation_id = row["conversation_id"]
                    if not isinstance(conversation_id, str) or not _CONVERSATION_ID.fullmatch(
                        conversation_id
                    ):
                        raise ValueError(f"unsafe conversation_id in {source}: {conversation_id!r}")
                    if conversation_id.lower() in taken:
                        raise ValueError(
                            f"reserved or repeated conversation_id in {source}: {conversation_id!r}"
                        )
                    taken.add(conversation_id.lower())
                    conversation = {
                        "chat": _sessions(row["chat"]),
                        "probing_questions": ast.literal_eval(row["probing_questions"]),
                    }
                    (target / f"{conversation_id}.json").write_text(
                        json.dumps(conversation), encoding="utf-8"
                    )
                    index.append(conversation_id)
    partial = target / "index.json.tmp"
    partial.write_text(json.dumps(index), encoding="utf-8")
    os.replace(partial, index_path)


def _timestamp(session: list[_Message]) -> datetime | None:
    """The date of the first message that has one; independent of the locale."""
    for message in session:
        text = message["time_anchor"]
        if text is None:
            continue
        match = _DATE.fullmatch(text)
        if match is None or match[1] not in _MONTHS:
            raise ValueError(f"unknown date format: {text!r}")
        return datetime(int(match[3]), _MONTHS[match[1]], int(match[2]))
    return None


def _turns(session: list[_Message]) -> list[list[_Message]]:
    """Split a session before each user message."""
    turns: list[list[_Message]] = []
    for message in session:
        if message["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(message)
    return turns


def _render(turn: list[_Message]) -> str:
    """The text of a turn, without generator markers and empty messages."""
    rendered = []
    for message in turn:
        content = _MARKER.sub("", message["content"]).rstrip()
        if content:
            rendered.append(f"{message['role']}: {content}")
    return _JOIN.join(rendered)


def _parts(session: list[_Message]) -> list[tuple[str, list[int]]]:
    """Fill parts with whole turns; each part is its content and its message IDs.

    Only a session without any content gives a part without content.
    """
    parts: list[tuple[str, list[int]]] = []
    content = ""
    message_ids: list[int] = []
    for turn in _turns(session):
        text = _render(turn)
        # A turn without content adds nothing, so it never starts a part.
        if content and text and len(content) + len(_JOIN) + len(text) > _MAX_PART:
            parts.append((content, message_ids))
            content, message_ids = "", []
        content = _JOIN.join(piece for piece in (content, text) if piece)
        message_ids.extend(message["id"] for message in turn)
    parts.append((content, message_ids))
    return parts


def _leaves(value: Any) -> Iterator[Any]:
    """The values in lists and dicts nested in any way, in order."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    elif value is not None:
        yield value


class _Evidence:
    """Finds the sources that hold the messages a question names."""

    def __init__(self) -> None:
        self._sessions: dict[int, set[int]] = {}
        self._sources: dict[int, list[str]] = {}

    def add(self, session: int, message_ids: list[int], source_id: str | None) -> None:
        """Record messages of a session, and their source if the session has any."""
        for message_id in message_ids:
            self._sessions.setdefault(message_id, set()).add(session)
            sources = self._sources.setdefault(message_id, [])
            if source_id is not None:
                sources.append(source_id)

    def find(self, named: Any) -> tuple[list[str], list[int]]:
        """The source IDs and message IDs for a `source_chat_ids` value."""
        message_ids = [i for i in dict.fromkeys(_leaves(named)) if i in self._sessions]
        if any(len(self._sessions[i]) > 1 for i in message_ids):
            return [], []  # it is not known which session is meant
        sources = list(dict.fromkeys(s for i in message_ids for s in self._sources[i]))
        return sources, message_ids if sources else []


def _gold(question: dict[str, Any], probe_id: str) -> str:
    rubric = question.get("rubric")
    if not isinstance(rubric, list) or not rubric:
        raise ValueError(f"{probe_id}: the question has no rubric")
    return "\n".join(["The answer must meet all of these points:", *(f"- {i}" for i in rubric)])


def _episode(
    conversation: dict[str, Any], instance_id: str
) -> tuple[QAEpisode, dict[str, dict[str, Any]]]:
    """Build the episode with dataset source IDs, still to be made opaque, and the probe meta."""
    sources: list[Source] = []
    evidence = _Evidence()
    for number, session in enumerate(conversation["chat"], start=1):
        timestamp = _timestamp(session)
        for part, (content, message_ids) in enumerate(_parts(session), start=1):
            if not content:
                evidence.add(number, message_ids, None)
                continue
            source_id = f"s{number}-p{part}"
            evidence.add(number, message_ids, source_id)
            sources.append(
                Source(
                    source_id=source_id,
                    instance_id=instance_id,
                    timestamp=timestamp,
                    platform="chat",
                    participants=["user", "assistant"],
                    content=content,
                )
            )

    probes: list[Probe] = []
    probe_meta: dict[str, dict[str, Any]] = {}
    for ability, questions in conversation["probing_questions"].items():
        if ability not in _ABILITIES:
            raise ValueError(f"{instance_id}: unknown ability {ability!r}")
        abstention = ability == "abstention"
        for n, question in enumerate(questions, start=1):
            probe_id = f"{instance_id}-{ability}-{n}"
            source_ids, message_ids = evidence.find(question.get("source_chat_ids"))
            probes.append(
                Probe(
                    probe_id=probe_id,
                    instance_id=instance_id,
                    question=question["question"],
                    gold_answers=[] if abstention else [_gold(question, probe_id)],
                    answer_kind="unanswerable" if abstention else "free",
                    category=ability,
                    trust_tags=_ABILITIES[ability],
                    evidence_source_ids=source_ids,
                )
            )
            probe_meta[probe_id] = {"message_ids": message_ids}
    return QAEpisode(instance=instance_id, sources=sources, probes=probes), probe_meta


def _read_index(data_dir: Path, tier: str) -> list[str]:
    """The conversation IDs of a prepared tier, in file order."""
    path = data_dir / "conversations" / tier / "index.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `memh fetch-data`")
    index: list[str] = json.loads(path.read_text(encoding="utf-8"))
    return index


class Beam:
    """BEAM: conversations of 100K to 10M tokens with 20 questions each."""

    name: str = "beam"
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """The files of the requested tiers."""
        return [
            DataFile(
                url=repository + path, sha256=sha256, path=path, licence="CC BY-SA 4.0", size=size
            )
            for tier in BeamOptions(**opts).tiers
            for repository, path, size, sha256 in _FILES[tier]
        ]

    def prepare(self, data_dir: Path) -> None:
        """Split each tier whose files are all there into one file per conversation."""
        for tier, files in _FILES.items():
            paths = [data_dir / path for _, path, _, _ in files]
            if all(path.exists() for path in paths):
                _prepare_tier(paths, data_dir / "conversations" / tier)

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """One instance per conversation of the requested tiers, in file order."""
        return [
            InstanceRef(
                benchmark=self.name,
                instance_id=f"{self.name}-{tier}-{conversation_id}",
                stratum=tier,
            )
            for tier in BeamOptions(**opts).tiers
            for conversation_id in _read_index(data_dir, tier)
        ]

    def notes(self, opts: dict[str, Any]) -> list[str]:
        """What the report has to say about this benchmark."""
        notes = ["WFMemBench is skipped, because it has no public release."]
        if "10m" in BeamOptions(**opts).tiers:
            notes.append(
                "The 10m tier is costly: it has ten conversations of about 10 million tokens each."
            )
        return notes

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Read one prepared conversation and build its episode with opaque source IDs."""
        match = _INSTANCE_ID.fullmatch(ref.instance_id)
        if match is None:
            raise ValueError(f"unknown instance: {ref.instance_id!r}")
        tier, conversation_id = match.groups()
        folder = data_dir / "conversations" / tier
        # The index decides, as macOS would also find a file whose name differs in case.
        if not (folder / "index.json").exists() or conversation_id not in _read_index(
            data_dir, tier
        ):
            raise ValueError(f"unknown or unprepared instance: {ref.instance_id!r}")
        conversation = json.loads((folder / f"{conversation_id}.json").read_text(encoding="utf-8"))
        episode, probe_meta = _episode(conversation, ref.instance_id)
        episode, source_map = assign(episode)
        return LoadedEpisode(episode=episode, source_map=source_map, probe_meta=probe_meta)


register(Beam())
