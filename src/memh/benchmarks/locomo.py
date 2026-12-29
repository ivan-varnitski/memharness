"""LoCoMo adapter: 10 conversations for the protocols `trust` and `native`.

How native answers are scored is in `memh.benchmarks.locomo_native`.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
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
from memh.schema import AnswerKind, Probe, QAEpisode, Source, TrustTag

_URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/"
    "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json"
)
_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
_SIZE = 2805274

_ERR_URL = (
    "https://raw.githubusercontent.com/dial481/locomo-audit/"
    "35ec91f846612e4b312857f7b46ef283a50571ec/errors.json"
)
_ERR_SHA = "f298ef46263fada20688a1d672be37d4f488c6da3b19343eea55ae5c1b5fe55e"
_ERR_SIZE = 150552

_CATEGORIES: dict[int, str] = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

# "1:56 pm on 8 May, 2023" — no timezone, locale-independent.
_DATE_RE = re.compile(
    r"^(\d{1,2}):(\d{2}) (am|pm) on (\d{1,2}) "
    r"([A-Za-z]+), (\d{4})$"
)

_MONTHS: dict[str, int] = {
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

# The optional colon covers typos such as "D:11:26".
_DIALOG_ID = re.compile(r"D:?(\d+):(\d+)")


def _find_dialog_ids(text: str) -> list[str]:
    """All dialog IDs in a text, without leading zeros: "D8:6; D09:07" gives D8:6 and D9:7."""
    return [f"D{int(session)}:{int(turn)}" for session, turn in _DIALOG_ID.findall(text)]


# Instance ID patterns.
_ID_NATIVE = re.compile(r"^locomo-native-(.+)$")
_ID_TRUST = re.compile(r"^locomo-trust-(.+)$")
_ID_ORIG = re.compile(r"^locomo-trust-original-(.+)$")

# Parse question_id "locomo_0_qa3" into (sample_idx, item_idx).
_QID_RE = re.compile(r"^locomo_(\d+)_qa(\d+)$")


class LoCoMoOptions(BaseModel):
    """Options for the LoCoMo benchmark adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    protocols: list[Literal["trust", "native"]] = Field(default=["trust"], min_length=1)
    corrected_key: bool = True  # for `trust` only; `native` uses the original key

    @field_validator("protocols")
    @classmethod
    def _each_once(cls, protocols: list[str]) -> list[str]:
        if len(set(protocols)) < len(protocols):
            raise ValueError("a protocol is named more than once")
        return protocols

    @property
    def needs_audit(self) -> bool:
        """True if the audit file with the corrected answers is used."""
        return self.corrected_key and "trust" in self.protocols


def _read(data_dir: Path, name: str) -> list[dict[str, Any]]:
    """Read a JSON file from *data_dir* and return its top-level list."""
    path = data_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing; run `memh fetch-data`")
    return cast(list[dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))


def _parse_ref(ref: InstanceRef) -> tuple[str, bool]:
    """Return (sample_id, corrected_key) for an instance, or raise."""
    instance_id = ref.instance_id
    if ref.protocol == "native":
        if m := _ID_NATIVE.fullmatch(instance_id):
            return m.group(1), False
    elif m := _ID_ORIG.fullmatch(instance_id):
        return m.group(1), False
    elif m := _ID_TRUST.fullmatch(instance_id):
        return m.group(1), True
    raise ValueError(f"unknown instance: {instance_id!r}")


def _sessions(conversation: dict[str, Any]) -> list[tuple[int, datetime, list[dict[str, Any]]]]:
    """Extract non-empty sessions ordered by number, with parsed timestamps."""
    result: list[tuple[int, datetime, list[dict[str, Any]]]] = []
    for key, val in conversation.items():
        m = re.match(r"^session_(\d+)$", key)
        if m and isinstance(val, list) and val:
            n = int(m.group(1))
            date_str = conversation.get(f"session_{n}_date_time", "")
            result.append((n, _parse_date(date_str), val))
    result.sort(key=lambda t: t[0])
    return result


def _sources(
    sessions: list[tuple[int, datetime, list[dict[str, Any]]]],
    conversation: dict[str, Any],
    ref: InstanceRef,
) -> tuple[list[Source], dict[int, str]]:
    """Build Source objects and map session number → dataset source ID."""
    sources: list[Source] = []
    sess_map: dict[int, str] = {}
    for n, ts, turns in sessions:
        dataset_id = f"session_{n}"
        sess_map[n] = dataset_id
        lines: list[str] = []
        for turn in turns:
            text = turn["text"]
            if blip := turn.get("blip_caption"):
                text = f"{text} [shares a photo: {blip}]"
            lines.append(f"{turn['speaker']}: {text}")
        sources.append(
            Source(
                source_id=dataset_id,
                instance_id=ref.instance_id,
                timestamp=ts,
                platform="chat",
                participants=[conversation["speaker_a"], conversation["speaker_b"]],
                content="\n\n".join(lines),
            )
        )
    return sources, sess_map


def _turn_map(
    sessions: list[tuple[int, datetime, list[dict[str, Any]]]],
) -> dict[str, int]:
    """Map normalized dialog ID → session number for the sample."""
    result: dict[str, int] = {}
    for n, _ts, turns in sessions:
        for turn in turns:
            for did in _find_dialog_ids(turn.get("dia_id", "")):
                result[did] = n
    return result


def _dialog_ids(
    evidence_list: list[str],
    turns: dict[str, int],
    sess_map: dict[int, str],
) -> tuple[list[str], list[str]]:
    """Parse evidence strings into (dialog_ids, evidence_source_ids).

    IDs are kept in order, deduplicated.  IDs that name no turn
    of the sample are dropped.
    """
    dids_list: list[str] = []
    for evid in evidence_list:
        dids_list.extend(_find_dialog_ids(str(evid)))
    dids = list(dict.fromkeys(dids_list))
    kept = [d for d in dids if d in turns]
    srcs = list(dict.fromkeys(sess_map[turns[d]] for d in kept))
    return kept, srcs


def _left_out(items: list[dict[str, Any]]) -> set[int]:
    """Return indices of items to skip because they are duplicates.

    A repeated item has the same (question, category, answer) as an
    earlier answerable item.  An unanswerable item is skipped when its
    question also appears in an answerable item (before or after).
    Uses original answers for the comparison.
    """
    answerable_questions: set[str] = set()
    for item in items:
        if item["category"] != 5 or "answer" in item:
            answerable_questions.add(item["question"])

    seen: set[tuple[str, str, str]] = set()
    unanswerable_questions: set[str] = set()
    skip: set[int] = set()

    for i, item in enumerate(items):
        question = item["question"]
        is_unanswerable = item["category"] == 5 and "answer" not in item

        if is_unanswerable:
            if question in unanswerable_questions or question in answerable_questions:
                skip.add(i)
            else:
                unanswerable_questions.add(question)
        else:
            key = (
                question,
                _CATEGORIES.get(item["category"], str(item["category"])),
                str(item.get("answer", "")),
            )
            if key in seen:
                skip.add(i)
            else:
                seen.add(key)

    return skip


def _audit_map(
    rows: list[dict[str, Any]],
    samples: list[dict[str, Any]],
) -> dict[tuple[int, int], dict[str, Any]]:
    """Build (sample_idx, item_idx) → audit_row for every row."""
    result: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        qid = row["question_id"]
        m = _QID_RE.fullmatch(qid)
        if not m:
            raise ValueError(f"malformed question_id in audit row: {qid!r}")
        si, ii = int(m.group(1)), int(m.group(2))
        if si >= len(samples):
            raise ValueError(f"audit row references sample {si} which does not exist")
        si_qa = samples[si].get("qa", [])
        if ii >= len(si_qa):
            raise ValueError(
                f"audit row references item {ii} of sample {si} "
                f"but that sample only has {len(si_qa)} items"
            )
        if si_qa[ii]["question"] != row["question"]:
            raise ValueError(
                f"audit row question {row['question']!r} does not match "
                f"item {ii} of sample {si} "
                f"(which has question {si_qa[ii]['question']!r})"
            )
        result[(si, ii)] = row
    return result


def _probe(
    ref: InstanceRef,
    item: dict[str, Any],
    i: int,
    turn_map: dict[str, int],
    sess_map: dict[int, str],
    audit: dict[str, Any] | None,
) -> tuple[Probe, dict[str, dict[str, Any]]]:
    """Build one Probe and its probe_meta entry.

    If *audit* is given it has error_type, correct_evidence, correct_answer.
    Returns (probe, {probe_id: {"dialog_ids": ...}}).
    """
    category = item["category"]
    if category not in _CATEGORIES:
        raise ValueError(f"unknown category {category}")
    category_name = _CATEGORIES[category]

    is_unanswerable = category == 5 and "answer" not in item

    if is_unanswerable:
        answer_kind: AnswerKind = "unanswerable"
        gold_answers: list[str] = []
        tags: list[TrustTag] = ["abstention"]
    else:
        answer_kind = "free"
        gold_answers = [str(item["answer"])]
        tags = []

    raw_evidence: list[str] = item["evidence"]
    if audit is not None:
        raw_evidence = audit["correct_evidence"]
        if audit["error_type"] != "WRONG_CITATION":
            correct_answer = audit["correct_answer"]
            gold_answers = [str(correct_answer)]
            # An unanswerable item that got an answer from the audit
            # becomes an ordinary free item.
            if is_unanswerable:
                answer_kind = "free"
                tags = []

    dids, srcs = _dialog_ids(raw_evidence, turn_map, sess_map)

    if category == 2:
        tags.append("temporal")

    if ref.protocol == "native":
        answer_kind = "short"
        tags = []

    probe_id = f"{ref.instance_id}-q{i}"

    probe = Probe(
        probe_id=probe_id,
        instance_id=ref.instance_id,
        question=item["question"],
        gold_answers=gold_answers,
        answer_kind=answer_kind,
        category=category_name,
        trust_tags=tags,
        evidence_source_ids=srcs,
    )
    return probe, {probe_id: {"dialog_ids": dids}}


def _parse_date(text: str) -> datetime:
    """Parse a date like '1:56 pm on 8 May, 2023' into a datetime."""
    m = _DATE_RE.fullmatch(text)
    if m is None:
        raise ValueError(f"unknown date format: {text!r}")
    hour = int(m.group(1)) % 12 + (12 if m.group(3) == "pm" else 0)
    minute = int(m.group(2))
    month = _MONTHS.get(m.group(5))
    if month is None:
        raise ValueError(f"unknown month: {m.group(5)!r}")
    return datetime(int(m.group(6)), month, int(m.group(4)), hour, minute)


class LoCoMo:
    """LoCoMo: 10 conversations, `trust` with audit-corrected answers and `native` as Mem0."""

    name: str = "locomo"
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """Return the data file(s) needed for these options."""
        opts_obj = LoCoMoOptions(**opts)
        result = [
            DataFile(
                url=_URL, sha256=_SHA, path="locomo10.json", licence="CC BY-NC 4.0", size=_SIZE
            ),
        ]
        if opts_obj.needs_audit:
            result.append(
                DataFile(
                    url=_ERR_URL,
                    sha256=_ERR_SHA,
                    path="errors.json",
                    licence="CC BY-NC 4.0",
                    size=_ERR_SIZE,
                )
            )
        return result

    def prepare(self, data_dir: Path) -> None:
        """No preparation needed; the adapter reads JSON directly."""

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """One InstanceRef per protocol and sample, in the order of the options and the file."""
        opts_obj = LoCoMoOptions(**opts)
        samples = _read(data_dir, "locomo10.json")
        if opts_obj.needs_audit:
            _read(data_dir, "errors.json")  # validate existence
        prefixes = {
            "trust": "locomo-trust-" if opts_obj.corrected_key else "locomo-trust-original-",
            "native": "locomo-native-",
        }
        return [
            InstanceRef(
                benchmark=self.name,
                instance_id=prefixes[protocol] + s["sample_id"],
                protocol=protocol,
                stratum=protocol,
            )
            for protocol in opts_obj.protocols
            for s in samples
        ]

    def notes(self, opts: dict[str, Any]) -> list[str]:
        """One note about the errors of the original key if `trust` uses it, else empty."""
        opts_obj = LoCoMoOptions(**opts)
        if opts_obj.corrected_key or "trust" not in opts_obj.protocols:
            return []
        return ["The original LoCoMo answer key is used, which has known errors."]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Load one LoCoMo instance into a QAEpisode."""
        sample_id, corrected_key = _parse_ref(ref)
        samples = _read(data_dir, "locomo10.json")

        sample: dict[str, Any] | None = None
        sample_index: int | None = None
        for idx, s in enumerate(samples):
            if s["sample_id"] == sample_id:
                sample = s
                sample_index = idx
                break
        if sample is None:
            raise ValueError(f"unknown instance: {ref.instance_id!r}")

        # Audit rows: validate all rows up-front so we catch mismatched files.
        errors: list[dict[str, Any]] = []
        if corrected_key:
            errors = _read(data_dir, "errors.json")
        audit_map = _audit_map(errors, samples)

        conversation = sample["conversation"]
        sessions = _sessions(conversation)
        sources, sess_map = _sources(sessions, conversation, ref)
        turns = _turn_map(sessions)
        qa_items = sample["qa"]

        if ref.protocol == "native":
            # As published: no adversarial items, but the repeated ones.
            skip = {i for i, item in enumerate(qa_items) if item["category"] == 5}
        else:
            # Left-out items are decided from original answers.
            skip = _left_out(qa_items)

        probes: list[Probe] = []
        probe_meta: dict[str, dict[str, Any]] = {}
        for i, item in enumerate(qa_items):
            if i in skip:
                continue
            audit_row: dict[str, Any] | None = None
            if corrected_key and sample_index is not None:
                audit_row = audit_map.get((sample_index, i))
            probe, meta = _probe(ref, item, i, turns, sess_map, audit_row)
            probes.append(probe)
            probe_meta.update(meta)

        episode = QAEpisode(instance=ref.instance_id, sources=sources, probes=probes)
        episode, source_map = assign(episode)
        return LoadedEpisode(episode=episode, source_map=source_map, probe_meta=probe_meta)


register(LoCoMo())
