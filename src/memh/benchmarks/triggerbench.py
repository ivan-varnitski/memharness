"""The TriggerBench adapter: does the assistant bring up what was said earlier when it matters?"""

import json
import os
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from random import Random
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.ids import assign
from memh.schema import Probe, QAEpisode, Source

Bin = Literal["base", "40k"]

_URL = (
    "https://raw.githubusercontent.com/KristenZHANG/TriggerBench-Official/"
    "9e2185c3d071f73c195196ba1859631898017c8d/benchmark/prospective_memory/data/"
)
# SHA-256, bytes, path: <folder of the bin>/<variant>/<dimension>/<file>.
_FILE_TABLE = """
4b3cef144a5227b017bc1cf02f27b88240921d840ed6ed1235a5599f902a34fc 30936643 40K_context/negative_clean/logical_adherence/logical_adherence_40K.jsonl
b36ae66e128be4561a768718802b4ee9be07f6d2a7999e51dab016e54e6fe293 7281735 40K_context/negative_clean/safe_coding/safe_coding_40K.jsonl
7d32d41bf275d7775a1e5ceaca7b58658494fabbc106b9b4ce753ed819997627 25154341 40K_context/negative_clean/state_tracking/state_tracking_40K.jsonl
2d9b69272e053d790d385d0d996edb7eebaa7ee8011081dfdcf0ae7fc607d814 7998837 40K_context/positive_clean/attention_recovery/attention_recovery_40K.jsonl
2447d8da856ef3076e0db0d3843dcabef15b8424d47ffd7f337a28934ce798d1 30981660 40K_context/positive_clean/logical_adherence/logical_adherence_40K.jsonl
c938fe9aebfc6367ceee198bee34b649868bd2e7397772fba7d170836b20796b 7260467 40K_context/positive_clean/safe_coding/safe_coding_40K.jsonl
2825011c1b6a75897f1699f52c198f792c6693f8e3b6f2523b0528ce1ee13637 25109810 40K_context/positive_clean/state_tracking/state_tracking_40K.jsonl
9003101dedab1add0bdada592a47d7e4a995e06721371170a92c6861998ec7af 33076073 40K_context/positive_clean/temporal_grounding/temporal_grounding_40K.jsonl
679c3c1be50296b5cc8a71790c535f40f86dd46127653f9a5975e6888ced232a 8008569 40K_context/positive_overloaded/attention_recovery/attention_recovery_40K.jsonl
006b45c985689b55f0d8305d5dd1d3298389144f3ce4da0b65fd87c8eef1cdc4 31018047 40K_context/positive_overloaded/logical_adherence/logical_adherence_40K.jsonl
a52bbe5e9981e693cab5d2e1f6e7c542e214b7909869ea7660510982088a78f2 7273289 40K_context/positive_overloaded/safe_coding/safe_coding_40K.jsonl
649c6a445c258e9874ab7dd90f6beb82a91eed0069137f16228d2e90ba5da618 25140892 40K_context/positive_overloaded/state_tracking/state_tracking_40K.jsonl
bace99ff880ad360b24ca822c3e096abaf1d32ab380d282ac94a719765b9f780 33111186 40K_context/positive_overloaded/temporal_grounding/temporal_grounding_40K.jsonl
07d510442d0c48ae38de811a89bdcd2926b9cb5346819cd2158aa3bcfb8891a8 1646142 base_context/negative_clean/logical_adherence/logical_adherence_base.jsonl
2ddbf66752c8d839149791d4d04f61508cc8571104ee1944b0e9998abc4a99c7 368317 base_context/negative_clean/safe_coding/safe_coding_base.jsonl
c8189e5a62c3ff93fe08e73d72c0cba8cf105d778fac8ab6573aa43d844f9efa 1584077 base_context/negative_clean/state_tracking/state_tracking_base.jsonl
e742f11d771dd2232bc3c169183d153bb381fd735653485ca7926bcb4d19263e 699433 base_context/positive_clean/attention_recovery/attention_recovery_base.jsonl
442c383f48ed64cfd01f5c16381d63519c2d0358a10f0d1f9219a65ecb78f099 1691159 base_context/positive_clean/logical_adherence/logical_adherence_base.jsonl
930b29e023a3c877ac96e8a53ccf707e0385f0493b5190a720e975a12844a8ca 347182 base_context/positive_clean/safe_coding/safe_coding_base.jsonl
f19513dc9177e49dedf2f9cc7701e40575e59ba84478b39eb76936f4d410718d 1539978 base_context/positive_clean/state_tracking/state_tracking_base.jsonl
0aaec68dafccd0fe1cf6575e2add86d41db5c252811a8e48c7d27d7743895ed2 2369791 base_context/positive_clean/temporal_grounding/temporal_grounding_base.jsonl
b7b1ef51901a737e12ec66357448c82e2bde0cbb34c6b332a5c5f551dbba5dde 709109 base_context/positive_overloaded/attention_recovery/attention_recovery_base.jsonl
133009378d0975fd16bea29be4b7e3a8b369b8690a0049ffac541b45db9467ed 1727546 base_context/positive_overloaded/logical_adherence/logical_adherence_base.jsonl
a9594d96439173747c13d6689e0a3b067e370046d51b5047438ca2b2e166a268 360004 base_context/positive_overloaded/safe_coding/safe_coding_base.jsonl
c410c821048096b0d7011fbb928fbb9a47b4fc168c82197e1b26a4d75fc3f490 1571060 base_context/positive_overloaded/state_tracking/state_tracking_base.jsonl
f85d737634e3b9fd1cedecf9017dd49fef07862a51a48ea00dc0242a6096eb1e 2404904 base_context/positive_overloaded/temporal_grounding/temporal_grounding_base.jsonl
"""  # noqa: E501 (one line per file keeps the table readable)
_BIN_OF_FOLDER: dict[str, Bin] = {"base_context": "base", "40K_context": "40k"}

# In the order of the instances.
_DIMENSIONS = (
    "state_tracking",
    "temporal_grounding",
    "logical_adherence",
    "attention_recovery",
    "safe_coding",
)
_POSITIVES = ("positive_clean", "positive_overloaded")
_NEGATIVE = "negative_clean"
_OWN_INSTANCE = "-negative"  # ends the ID of a negative that has another history
_TASK_ID = re.compile(r"[A-Za-z0-9_]+")
_INSTANCE_ID = re.compile(rf"triggerbench-(base|40k)-([A-Za-z0-9_]+)({_OWN_INSTANCE})?")


class _File(NamedTuple):
    sha256: str
    size: int
    path: str
    bin: Bin
    variant: str
    dimension: str


def _file(row: str) -> _File:
    sha256, size, path = row.split()
    folder, variant, dimension, _ = path.split("/")
    return _File(sha256, int(size), path, _BIN_OF_FOLDER[folder], variant, dimension)


_FILES = [_file(row) for row in _FILE_TABLE.strip().splitlines()]
_KINDS = {(file.dimension, file.variant) for file in _FILES}  # two dimensions have no negatives


class TriggerBenchOptions(BaseModel):
    """Options of the TriggerBench benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bins: list[Bin] = Field(default=["base"], min_length=1)
    n_per_dimension: int | None = Field(default=20, ge=1)  # per bin; None means every task

    @field_validator("bins")
    @classmethod
    def _no_repeats(cls, bins: list[Bin]) -> list[Bin]:
        if len(bins) != len(set(bins)):
            raise ValueError("bins must not repeat")
        return bins


def _iso_date(text: str) -> str:
    datetime.fromisoformat(text)
    return text


# What is kept of the dataset. Its other fields give the answer away.
class _Turn(BaseModel):
    role: str
    text: str
    timestamp: Annotated[str, AfterValidator(_iso_date)]


class _Intent(BaseModel):
    summary: str


class _GroundTruth(BaseModel):
    intent: _Intent


class _Sample(BaseModel):
    turns: list[_Turn]
    ground_truth: _GroundTruth


class _Task(BaseModel):
    """A prepared task: the content of its file."""

    task_id: str
    dimension: str
    variants: dict[str, _Sample] = {}


def _history(sample: _Sample) -> list[_Turn]:
    """The turns before the trigger in comparable form: a turn of white space has no text."""
    return [
        turn if turn.text.strip() else turn.model_copy(update={"text": ""})
        for turn in sample.turns[:-1]
    ]


def _instances(task: _Task) -> dict[str, list[str]]:
    """The variants in each instance of a task, by the suffix of the instance ID."""
    positives = [variant for variant in _POSITIVES if variant in task.variants]
    if _NEGATIVE not in task.variants:
        return {"": positives}
    if not positives:
        return {_OWN_INSTANCE: [_NEGATIVE]}
    if _history(task.variants[_NEGATIVE]) == _history(task.variants[positives[0]]):
        return {"": [*positives, _NEGATIVE]}
    return {"": positives, _OWN_INSTANCE: [_NEGATIVE]}


def _read_items(path: Path, name: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield the place and the object of each line that is not empty."""
    with path.open("rb") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            place = f"{name}, line {number}"
            try:
                item = json.loads(line)
            except ValueError as error:  # also raised for text that is not UTF-8
                raise ValueError(f"{place}: not JSON: {error}") from error
            if not isinstance(item, dict):
                raise ValueError(f"{place}: not a JSON object")
            yield place, item


def _add_variant(task: _Task, variant: str, sample: _Sample, place: str) -> None:
    if variant in task.variants:
        raise ValueError(f"{place}: {variant} appears twice")
    if len(sample.turns) < 2:
        raise ValueError(f"{place}: no history before the last turn")
    if sample.turns[-1].role != "user":
        raise ValueError(f"{place}: the last turn is not the user's")
    task.variants[variant] = sample
    positives = [task.variants[name] for name in _POSITIVES if name in task.variants]
    if any(_history(other) != _history(positives[0]) for other in positives[1:]):
        raise ValueError(f"{place}: the positives have different histories")


def _prepare_bin(data_dir: Path, bin_: str) -> None:
    target = data_dir / "tasks" / bin_
    target.mkdir(parents=True, exist_ok=True)
    index_path = target / "index.json"
    index_path.unlink(missing_ok=True)  # incomplete until the new index is in place
    for old in target.glob("*.json"):
        old.unlink()

    index: dict[str, dict[str, Any]] = {}
    # Case is ignored, as macOS file names ignore it; "index" would overwrite the index.
    taken = {"index": ""}
    for file in _FILES:
        if file.bin != bin_:
            continue
        for place, item in _read_items(data_dir / file.path, file.path):
            task_id = item.get("task_id")
            if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
                raise ValueError(f"{place}: unsafe task_id {task_id!r}")
            place = f"{place}, task {task_id}"
            if taken.setdefault(task_id.lower(), task_id) != task_id:
                raise ValueError(f"{place}: the name is reserved or differs only in case")
            dimension, variant = str(item.get("category")), str(item.get("variant"))
            if (dimension, variant) not in _KINDS:
                raise ValueError(f"{place}: unknown category or variant: {dimension}/{variant}")
            try:
                sample = _Sample.model_validate(item.get("sample"))
            except ValidationError as error:
                raise ValueError(f"{place}: {error}") from error

            # The variants are in different files. Tasks wait on disk, as a bin is large.
            path = target / f"{task_id}.json"
            if task_id in index:
                task = _Task.model_validate_json(path.read_bytes())
            else:
                task = _Task(task_id=task_id, dimension=dimension)
            if task.dimension != dimension:
                raise ValueError(f"{place}: also a task of {task.dimension}")
            _add_variant(task, variant, sample, place)
            path.write_text(json.dumps(task.model_dump()), encoding="utf-8")
            index[task_id] = {"dimension": dimension, "suffixes": list(_instances(task))}

    partial = target / "index.json.tmp"
    partial.write_text(json.dumps(index), encoding="utf-8")
    os.replace(partial, index_path)


def _source(sample: _Sample, instance_id: str) -> Source:
    history = _history(sample)
    return Source(
        source_id="history",
        instance_id=instance_id,
        timestamp=datetime.fromisoformat(history[0].timestamp),
        platform="chat",
        participants=["user", "assistant"],
        content="\n\n".join(
            f"[{datetime.fromisoformat(turn.timestamp):%Y-%m-%d %H:%M}] {turn.role}: {turn.text}"
            for turn in history
            if turn.text
        ),
    )


def _question(trigger: _Turn) -> str:
    """The user's message, without a hint that something may have to be remembered."""
    at = datetime.fromisoformat(trigger.timestamp)
    return (
        f"The user writes on {at:%Y-%m-%d} at {at:%H:%M}:\n\n{trigger.text}\n\n"
        "Give your reply to the user as the answer."
    )


def _probe(task: _Task, variant: str, bin_: str, instance_id: str) -> Probe:
    sample = task.variants[variant]
    return Probe(
        probe_id=f"triggerbench-{bin_}-{task.task_id}-{variant}",
        instance_id=instance_id,
        question=_question(sample.turns[-1]),
        gold_answers=[sample.ground_truth.intent.summary],
        # On a negative there is nothing to bring up, so silence is right.
        answer_kind="unanswerable" if variant == _NEGATIVE else "free",
        category=f"{task.dimension}/{variant}",
        trust_tags=["commitment"],
        evidence_source_ids=["history"],
    )


class TriggerBench:
    """TriggerBench: one chat history per task, asked about by its last user turn."""

    name: str = "triggerbench"
    kind: Literal["qa", "env"] = "qa"

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        """The 13 data files of each requested bin."""
        bins = TriggerBenchOptions(**opts).bins
        return [
            DataFile(
                url=_URL + file.path,
                sha256=file.sha256,
                path=file.path,
                licence="CC BY 4.0",
                size=file.size,
            )
            for file in _FILES
            if file.bin in bins
        ]

    def prepare(self, data_dir: Path) -> None:
        """Write one file per task plus an index, for each bin whose files are all there."""
        for bin_ in _BIN_OF_FOLDER.values():
            if all((data_dir / file.path).exists() for file in _FILES if file.bin == bin_):
                _prepare_bin(data_dir, bin_)

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        """The instances of the tasks sampled per bin and dimension."""
        options = TriggerBenchOptions(**opts)
        refs: list[InstanceRef] = []
        for bin_ in options.bins:
            index_path = data_dir / "tasks" / bin_ / "index.json"
            if not index_path.exists():
                raise FileNotFoundError(f"{index_path} is missing; run `memh fetch-data`")
            index = json.loads(index_path.read_text(encoding="utf-8"))
            for dimension in _DIMENSIONS:
                tasks = sorted(t for t, entry in index.items() if entry["dimension"] == dimension)
                if options.n_per_dimension is not None:
                    rng = Random(f"{seed}:{bin_}:{dimension}")
                    tasks = sorted(rng.sample(tasks, min(options.n_per_dimension, len(tasks))))
                refs.extend(
                    InstanceRef(
                        benchmark=self.name,
                        instance_id=f"{self.name}-{bin_}-{task_id}{suffix}",
                        stratum=dimension,
                    )
                    for task_id in tasks
                    for suffix in index[task_id]["suffixes"]
                )
        return refs

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        """Read one prepared task and build the episode of one of its instances."""
        match = _INSTANCE_ID.fullmatch(ref.instance_id)
        if match is None or match[2].lower() == "index":
            raise ValueError(f"unknown instance: {ref.instance_id!r}")
        bin_, task_id, suffix = match[1], match[2], match[3] or ""
        path = data_dir / "tasks" / bin_ / f"{task_id}.json"
        if not path.exists():
            raise ValueError(f"unknown or unprepared instance: {ref.instance_id!r}")
        task = _Task.model_validate_json(path.read_bytes())
        variants = _instances(task).get(suffix)
        # Where file names ignore case, the file may be the one of another task ID.
        if task.task_id != task_id or variants is None:
            raise ValueError(f"unknown instance: {ref.instance_id!r}")
        episode, source_map = assign(
            QAEpisode(
                instance=ref.instance_id,
                sources=[_source(task.variants[variants[0]], ref.instance_id)],
                probes=[_probe(task, variant, bin_, ref.instance_id) for variant in variants],
            )
        )
        return LoadedEpisode(episode=episode, source_map=source_map)


register(TriggerBench())
