"""The LongMemEval adapter: each item becomes one `QAEpisode` with one probe.

How native answers are scored is in `memh.benchmarks.longmemeval_native`.
"""

import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from memh.benchmarks.base import (
    DataFile,
    InstanceRef,
    LoadedEpisode,
    register,
    stratified_sample,
)
from memh.ids import assign
from memh.schema import Probe, QAEpisode, Source, TrustTag

Setting = Literal["M", "S", "oracle"]

_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
    "98d7416c24c778c2fee6e6f3006e7a073259d48f/"
)
# Setting: file name, size, sha256.
_FILES: dict[Setting, tuple[str, int, str]] = {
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
_CHUNK = 1 << 20  # characters
_SPACE = re.compile(r"[ \t\n\r]*")
_QUESTION_ID = re.compile(r"[A-Za-z0-9_-]+")
_INSTANCE_ID = re.compile(r"longmemeval-(native-)?(M|S|oracle)-([A-Za-z0-9_-]+)")
_DATE_LINE = re.compile(r"\ACurrent date: [^\n]*\n\n")
# The weekday name is skipped, so parsing does not depend on the locale.
_DATE = re.compile(r"(\d{4})/(\d\d)/(\d\d) \([A-Za-z]+\) (\d\d):(\d\d)")
_TAGS: dict[str, TrustTag] = {"knowledge-update": "update", "temporal-reasoning": "temporal"}


class LongMemEvalOptions(BaseModel):
    """Options of the LongMemEval benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    setting: Setting = "M"
    n_per_type: int | None = Field(default=20, ge=1)  # None means every item
    also: list[Setting] = []
    protocols: list[Literal["trust", "native"]] = Field(default=["trust"], min_length=1)

    @field_validator("protocols")
    @classmethod
    def _each_once(cls, protocols: list[str]) -> list[str]:
        if len(set(protocols)) < len(protocols):
            raise ValueError("a protocol is named more than once")
        return protocols

    def settings(self) -> list[Setting]:
        """`setting` and then `also`, without duplicates."""
        return list(dict.fromkeys([self.setting, *self.also]))


def _read_array(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the objects of a file holding one JSON array, about one in memory at a time."""
    decoder = json.JSONDecoder()
    buffer = ""
    pos = 0
    with path.open(encoding="utf-8") as stream:

        def read_more() -> bool:
            # Reading at least as much as is pending keeps the repeated decoding linear.
            nonlocal buffer, pos
            try:
                chunk = stream.read(max(_CHUNK, len(buffer) - pos))
            except UnicodeDecodeError as error:
                raise ValueError(f"file {path} is not valid UTF-8: {error.reason}") from error
            buffer = buffer[pos:] + chunk
            pos = 0
            return bool(chunk)

        def peek() -> str:
            """The next character that is not whitespace, or "" at the end of the file."""
            nonlocal pos
            while True:
                match = _SPACE.match(buffer, pos)
                assert match is not None  # the pattern matches the empty string
                pos = match.end()
                if pos < len(buffer):
                    return buffer[pos]
                if not read_more():
                    return ""

        def expect(allowed: str) -> str:
            nonlocal pos
            char = peek()
            if not char or char not in allowed:
                raise ValueError(f"malformed or truncated file {path}: expected one of {allowed!r}")
            pos += 1
            return char

        expect("[")
        if peek() == "]":
            pos += 1
        else:
            separator = ","
            while separator == ",":
                # Only objects: a cut-off object never decodes, unlike a cut-off number.
                expect("{")
                pos -= 1
                while True:
                    try:
                        item, pos = decoder.raw_decode(buffer, pos)
                        break
                    except json.JSONDecodeError as error:
                        if not read_more():
                            raise ValueError(
                                f"malformed or truncated file {path}: {error.msg}"
                            ) from error
                yield item
                separator = expect(",]")
        if peek():
            raise ValueError(f"malformed file {path}: data after the array")


def _prepare_setting(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    index_path = target / "index.json"
    index_path.unlink(missing_ok=True)  # incomplete until the new index is in place
    index: list[dict[str, str]] = []
    # Case is ignored, as macOS file names ignore it; "index" would overwrite the index.
    taken = {"index"}
    for item in _read_array(source):
        question_id = item.get("question_id")
        question_type = item.get("question_type")
        if not isinstance(question_id, str) or not isinstance(question_type, str):
            raise ValueError(f"question_id or question_type is not a string in {source}")
        if not _QUESTION_ID.fullmatch(question_id):
            raise ValueError(f"unsafe question_id in {source}: {question_id!r}")
        if question_id.lower() in taken:
            raise ValueError(f"reserved or repeated question_id in {source}: {question_id!r}")
        taken.add(question_id.lower())
        (target / f"{question_id}.json").write_text(json.dumps(item), encoding="utf-8")
        index.append({"question_id": question_id, "question_type": question_type})
    partial = target / "index.json.tmp"
    partial.write_text(json.dumps(index), encoding="utf-8")
    os.replace(partial, index_path)


def _timestamp(text: str) -> datetime:
    match = _DATE.fullmatch(text)
    if match is None:
        raise ValueError(f"unknown date format: {text!r}")
    year, month, day, hour, minute = map(int, match.groups())
    return datetime(year, month, day, hour, minute)


def _dated(question: str, date: str) -> str:
    """Put the date of the question in front of it."""
    return f"Current date: {date}\n\n{question}"


def undated(question: str) -> str:
    """Return the question of a probe as it is in the dataset, without the date in front."""
    return _DATE_LINE.sub("", question)


def _episode(item: dict[str, Any], instance_id: str, *, native: bool) -> QAEpisode:
    """Build the episode with dataset session IDs, still to be made opaque."""
    sources: list[Source] = []
    seen: Counter[str] = Counter()
    copies: dict[str, list[str]] = {}
    user_answers: set[str] = set()  # sources in which a turn of the user has the answer
    for session_id, date, turns in zip(
        item["haystack_session_ids"],
        item["haystack_dates"],
        item["haystack_sessions"],
        strict=True,
    ):
        seen[session_id] += 1
        source_id = session_id if seen[session_id] == 1 else f"{session_id}#{seen[session_id]}"
        copies.setdefault(session_id, []).append(source_id)
        if any(turn["role"] == "user" and turn.get("has_answer") for turn in turns):
            user_answers.add(source_id)
        content = "\n\n".join(
            f"{turn['role']}: {turn['content']}" for turn in turns if turn["content"].strip()
        )
        sources.append(
            Source(
                source_id=source_id,
                instance_id=instance_id,
                timestamp=_timestamp(date),
                platform="chat",
                participants=["user", "assistant"],
                content=content,
            )
        )

    evidence: list[str] = []
    for session_id in dict.fromkeys(item["answer_session_ids"]):
        if session_id not in copies:
            raise ValueError(f"{instance_id}: evidence session is not in the haystack")
        evidence.extend(copies[session_id])

    category = item["question_type"]
    abstention = item["question_id"].endswith("_abs")
    tags: list[TrustTag] = [_TAGS[category]] if category in _TAGS else []
    if abstention:
        tags.append("abstention")
    if native:
        tags = []
        # As in the published retrieval script, which leaves abstention items out.
        evidence = [] if abstention else [s for s in evidence if s in user_answers]
    probe = Probe(
        probe_id=instance_id,
        instance_id=instance_id,
        question=_dated(item["question"], item["question_date"]),
        gold_answers=[str(item["answer"])],
        answer_kind="unanswerable" if abstention else "free",
        category=category,
        trust_tags=tags,
        evidence_source_ids=evidence,
    )
    return QAEpisode(instance=instance_id, sources=sources, probes=[probe])


class LongMemEval:
    """LongMemEval: one question per chat history."""

    name: str = "longmemeval"
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """One data file per requested setting."""
        files = []
        for setting in LongMemEvalOptions(**opts).settings():
            path, size, sha256 = _FILES[setting]
            files.append(
                DataFile(url=_URL + path, sha256=sha256, path=path, licence="MIT", size=size)
            )
        return files

    def prepare(self, data_dir: Path) -> None:
        """Split each downloaded file into one file per item plus an index."""
        for setting, (path, _, _) in _FILES.items():
            if (data_dir / path).exists():
                _prepare_setting(data_dir / path, data_dir / "items" / setting)

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """The questions of each protocol and setting; the same sample for all of them."""
        options = LongMemEvalOptions(**opts)
        samples: dict[Setting, list[InstanceRef]] = {}
        for setting in options.settings():
            index_path = data_dir / "items" / setting / "index.json"
            if not index_path.exists():
                raise FileNotFoundError(f"{index_path} is missing; run `memh fetch-data`")
            questions = [
                InstanceRef(
                    benchmark=self.name,
                    instance_id=entry["question_id"],
                    stratum="abstention"
                    if entry["question_id"].endswith("_abs")
                    else entry["question_type"],
                )
                for entry in json.loads(index_path.read_text(encoding="utf-8"))
            ]
            if options.n_per_type is not None:
                questions = stratified_sample(questions, options.n_per_type, seed)
            samples[setting] = questions
        # Trust instances do not name their protocol.
        prefixes = {"trust": ("", ""), "native": ("native-", "native/")}
        return [
            InstanceRef(
                benchmark=self.name,
                instance_id=f"{self.name}-{prefixes[protocol][0]}{setting}-{question.instance_id}",
                protocol=protocol,
                stratum=f"{prefixes[protocol][1]}{setting}/{question.stratum}",
            )
            for protocol in options.protocols
            for setting, questions in samples.items()
            for question in questions
        ]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Read one prepared item and build its episode with opaque source IDs."""
        match = _INSTANCE_ID.fullmatch(ref.instance_id)
        native = ref.protocol == "native"
        if match is None or match[3] == "index" or (match[1] is not None) != native:
            raise ValueError(f"unknown instance: {ref.instance_id!r}")
        path = data_dir / "items" / match[2] / f"{match[3]}.json"
        if not path.exists():
            raise ValueError(f"unknown or unprepared instance: {ref.instance_id!r}")
        item = json.loads(path.read_text(encoding="utf-8"))
        episode, source_map = assign(_episode(item, ref.instance_id, native=native))
        return LoadedEpisode(episode=episode, source_map=source_map)


register(LongMemEval())
