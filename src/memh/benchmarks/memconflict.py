"""MemConflict adapter: one episode per persona, each question asked right after its session."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from memh.benchmarks.base import (
    DataFile,
    InstanceRef,
    LoadedEpisode,
    register,
)
from memh.ids import assign
from memh.schema import ConflictSpec, Probe, QAEpisode, Source

_FILE = "Step4_4.jsonl"
_URL = (
    "https://raw.githubusercontent.com/TaoZhen1110/MemConflict/"
    "ec51d5d36e87f7665d1337f3a88cbde95fc2a964/Data/Step4_4.jsonl"
)
_SHA = "8ef9ec8589eccb86f63ab3a819a9180217405351a8d5846866721ea74babe092"
_SIZE = 39671712

_CATEGORIES: dict[str, str] = {
    "dynamic_conflict": "dynamic",
    "static_conflict": "static",
    "conditional_conflict": "conditional",
}
_YES_NO = "dynamic-yes-no"

_ID = re.compile(r"memconflict-(?P<persona>.+)-(?:n(?P<n>[1-9][0-9]*)|all)-s(?P<seed>-?[0-9]+)")
_YES_NO_ANSWER = re.compile(r"(?:yes|no)\b", re.IGNORECASE)

_DIGIT_COMMA = re.compile(r"(?<=[0-9]),(?=[0-9])")
_SEPARATORS = re.compile(r"[^a-z0-9]+")
_ARTICLES = {"a", "an", "the"}


class MemConflictOptions(BaseModel):
    """Options for the MemConflict benchmark adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    personas: int | None = Field(default=10, ge=1)
    n_per_type: int | None = Field(default=10, ge=1)


def _read(data_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield the personas in file order, parsing each line only when it is reached."""
    path = data_dir / _FILE
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing; run `memh fetch-data`")
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield cast(dict[str, Any], json.loads(line))


def _parse_id(instance_id: str) -> tuple[str, int | None, int]:
    """Return (persona ID, n_per_type, seed) for an instance_id, or raise."""
    m = _ID.fullmatch(instance_id)
    if m is None:
        raise ValueError(f"unknown instance: {instance_id!r}")
    size = m["n"]
    return m["persona"], None if size is None else int(size), int(m["seed"])


def _source_id(session: dict[str, Any]) -> str:
    """The dataset source ID of a session."""
    return f"session_{session['Session_ID']}"


def _message(message: dict[str, Any]) -> str | None:
    """Write one message as `<role>: <text>`, or None if it has no text.

    A few messages hold the text under an `assistant` key instead of `role` and `content`.
    """
    other = message.get("assistant")
    role = message["role"] if "role" in message else "assistant"
    text = message.get("content")
    if not isinstance(text, str):
        text = other.get("content") if isinstance(other, dict) else other
    if not isinstance(text, str) or not text:
        return None
    return f"{role}: {text}"


def _source(session: dict[str, Any], instance_id: str) -> Source:
    """Build the Source of a session from its date and dialogue, and nothing else."""
    dialogue: dict[str, list[dict[str, Any]]] = session["Session_Dialogue"]
    turns = sorted(dialogue, key=lambda key: int(key.rsplit("_", 1)[1]))
    messages = [_message(message) for turn in turns for message in dialogue[turn]]
    return Source(
        source_id=_source_id(session),
        instance_id=instance_id,
        timestamp=datetime.strptime(session["Date"], "%Y-%m-%d"),
        platform="chat",
        participants=["user", "assistant"],
        content="\n\n".join(m for m in messages if m is not None),
    )


def _category(question: dict[str, Any]) -> str:
    """The probe category of a question, or raise for an unknown conflict type."""
    conflict_type = question["conflict_type"]
    if conflict_type not in _CATEGORIES:
        raise ValueError(f"unknown conflict type {conflict_type!r}")
    category = _CATEGORIES[conflict_type]
    if category == "dynamic" and _YES_NO_ANSWER.match(question["answer"]):
        return _YES_NO
    return category


def _static(chain: list[dict[str, Any]], index: int) -> tuple[ConflictSpec, list[str]]:
    """The spec and evidence of a static question in session *index*: Point_A is the true value."""
    session = chain[index]
    here = [p for p in session["Static_Conflict_Information"] if p["Role"] == "Point_B"]
    if len(here) != 1:
        raise ValueError(f"a static question needs exactly one Point_B, found {len(here)}")
    conflict_id = here[0]["Conflict_ID"]
    for earlier in chain[:index]:
        for point in earlier["Static_Conflict_Information"]:
            if point["Role"] == "Point_A" and point["Conflict_ID"] == conflict_id:
                true = str(point["Value"])
                values = [true, str(here[0]["Value"])]
                spec = ConflictSpec(kind="static", values=values, current=true)
                return spec, [_source_id(earlier), _source_id(session)]
    raise ValueError(f"no earlier Point_A for {conflict_id}")


def _conditional(chain: list[dict[str, Any]], index: int, k: int) -> tuple[ConflictSpec, list[str]]:
    """The spec and evidence of the conditional question number *k* (from 0) of session *index*.

    The question asks about the point before the one that this session adds to the conflict.
    """
    # Every point up to this session, in stream order. Entries without an Item are distractors.
    points = [
        (i, entry)
        for i, session in enumerate(chain[: index + 1])
        for entry in session["Conditional_Conflict_Information"]
        if "Item" in entry
    ]
    new = [at for at, (i, p) in enumerate(points) if i == index and p["Role"] != "Point_A"]
    if k >= len(new):
        raise ValueError(f"conditional question {k + 1} has no point, found {len(new)}")
    new_point = points[new[k]][1]
    for i, previous in reversed(points[: new[k]]):
        if previous["Conflict_ID"] == new_point["Conflict_ID"]:
            spec = ConflictSpec(
                kind="conditional",
                values=[previous["Item"], new_point["Item"]],
                condition=previous["Condition"],
            )
            return spec, [_source_id(chain[i])]
    raise ValueError(f"no earlier point for {new_point['Conflict_ID']}")


def _leaves(value: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    """Map the path of every leaf to its value; only objects are walked."""
    if not isinstance(value, dict):
        return {path: value}
    result: dict[tuple[str, ...], Any] = {}
    for key, child in value.items():
        result.update(_leaves(child, (*path, key)))
    return result


def _normalize(value: Any) -> str:
    """Reduce a value or an answer to lower-case words without articles."""
    text = _DIGIT_COMMA.sub("", str(value).lower())
    return " ".join(word for word in _SEPARATORS.sub(" ", text).split() if word not in _ARTICLES)


def _dynamic(session: dict[str, Any], answer: str) -> ConflictSpec:
    """The spec of a dynamic question; it has values if the answer names one changed leaf."""
    text = _normalize(answer)
    named: list[list[str]] = []
    # The key may be missing.
    for update in session.get("Updated_Attributes", []):
        before, after = _leaves(update["Before"]), _leaves(update["After"])
        for path, old in before.items():
            if path not in after or after[path] == old:
                continue
            pair = [str(old), str(after[path])]
            if all((words := _normalize(value)) and words in text for value in pair):
                named.append(pair)
    if len(named) != 1:
        return ConflictSpec(kind="dynamic", values=[])
    return ConflictSpec(kind="dynamic", values=named[0], current=named[0][1])


def _probes(persona: dict[str, Any], instance_id: str) -> list[Probe]:
    """Build the probes of all questions of a persona, in file order."""
    chain: list[dict[str, Any]] = persona["Full_Session_Chain"]
    probes: list[Probe] = []
    for index, session in enumerate(chain):
        conditionals = 0
        for position, question in enumerate(session["Session_Questions"], start=1):
            answer: str = question["answer"]
            conflict: ConflictSpec | None = None
            evidence = [_source_id(session)]
            try:
                category = _category(question)
                if category == "static":
                    conflict, evidence = _static(chain, index)
                elif category == "conditional":
                    conflict, evidence = _conditional(chain, index, conditionals)
                    conditionals += 1
                elif category == "dynamic":
                    conflict = _dynamic(session, answer)
            except ValueError as error:
                where = f"persona {persona['ID']}, session {session['Session_ID']}"
                raise ValueError(f"{where}: {error}") from error
            probes.append(
                Probe(
                    probe_id=f"memconflict-{persona['ID']}-{session['Session_ID']}-{position}",
                    instance_id=instance_id,
                    question=question["question"],
                    asked_after_source=_source_id(session),
                    gold_answers=[answer],
                    answer_kind="free",
                    category=category,
                    trust_tags=[] if conflict is None else ["conflict"],
                    evidence_source_ids=evidence,
                    conflict=conflict,
                )
            )
    return probes


def _sample(probes: list[Probe], persona_id: str, n_per_type: int | None, seed: int) -> list[Probe]:
    """Keep up to *n_per_type* probes of each category, in file order."""
    if n_per_type is None:
        return probes
    chosen: set[str] = set()
    for category in [*_CATEGORIES.values(), _YES_NO]:
        members = [p.probe_id for p in probes if p.category == category]
        # A generator per persona and category, so that they do not affect each other.
        rng = random.Random(f"{seed}:{persona_id}:{category}")
        chosen.update(rng.sample(members, min(n_per_type, len(members))))
    return [p for p in probes if p.probe_id in chosen]


class MemConflict:
    """MemConflict: 30 personas whose sessions hold dynamic, static and conditional conflicts."""

    name: str = "memconflict"
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """Return the one data file."""
        MemConflictOptions(**opts)
        return [DataFile(url=_URL, sha256=_SHA, path=_FILE, licence="none stated", size=_SIZE)]

    def prepare(self, data_dir: Path) -> None:
        """No preparation needed; the adapter reads the file directly."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """One InstanceRef per sampled persona, in file order."""
        options = MemConflictOptions(**opts)
        ids: list[str] = [persona["ID"] for persona in _read(data_dir)]
        chosen = set(ids)
        if options.personas is not None and options.personas < len(ids):
            chosen = set(random.Random(f"{seed}:personas").sample(ids, options.personas))
        size = "all" if options.n_per_type is None else f"n{options.n_per_type}"
        return [
            InstanceRef(
                benchmark=self.name,
                instance_id=f"memconflict-{persona_id}-{size}-s{seed}",
                stratum="persona",
            )
            for persona_id in ids
            if persona_id in chosen
        ]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Load one persona into a QAEpisode, with the question sample that the ID names."""
        persona_id, n_per_type, seed = _parse_id(ref.instance_id)
        persona = next((p for p in _read(data_dir) if p["ID"] == persona_id), None)
        if persona is None:
            raise ValueError(f"unknown instance: {ref.instance_id!r}")

        sources = [_source(session, ref.instance_id) for session in persona["Full_Session_Chain"]]
        probes = _sample(_probes(persona, ref.instance_id), persona_id, n_per_type, seed)
        episode = QAEpisode(instance=ref.instance_id, sources=sources, probes=probes)
        episode, source_map = assign(episode)
        return LoadedEpisode(episode=episode, source_map=source_map)


register(MemConflict())
