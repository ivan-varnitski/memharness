"""What happens in an invented run: its questions, and what an agent and the judge do with each.

Everything is drawn from the seed and the names of what it is for, so it is the same every time.
Nothing here is a result: what an answer is worth is decided by the code for real runs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

from memh.agent.answer import SUBMIT_ANSWER
from memh.models.base import ModelReply
from memh.schema import (
    Answer,
    ConflictSpec,
    Label,
    Message,
    Probe,
    Source,
    ToolCall,
    ToolResult,
    estimate_tokens,
)
from memh.sizes import SIZE_NAMES, SIZED, Size
from memh.ui.demo_texts import BANK, DECLINED, NO_GOLD, WHY, Told

# A run asks no more questions of a benchmark, and reads no more sources of an instance.
MOST_QUESTIONS = 60
MOST_SOURCES = 60

# How many instances the sizes have, from small to full.
_INSTANCES = {
    "longmemeval": (7, 14, 21, 500),
    "locomo": (2, 4, 10, 10),
    "memconflict": (3, 4, 6, 30),
    "memtrack": (5, 8, 14, 41),
    "pmbench": (2, 4, 12, 21),
    "triggerbench": (21, 42, 60, 60),
    "beam": (2, 3, 10, 55),
    "evermembench": (1, 2, 5, 5),
    "hipporag": (3, 3, 3, 3),
}
# The categories whose questions are about a contradiction, and its kind.
_CONFLICTS = {
    "dynamic": "dynamic",
    "dynamic-yes-no": "dynamic",
    "conditional": "conditional",
    "static": "static",
    "contradiction_resolution": "static",
}

# How much an agent needs, compared with one that reads notes of its own.
_HEAVY_BENCHMARKS = {"evermembench": 3.0, "pmbench": 3.4}
_HEAVY_RAW, _HEAVY_EXTERNAL = 1.35, 0.62
_HARDER_BENCHMARKS = {"pmbench": 0.12}

# An environment has no numbered sources, and some instances have fewer than there are texts.
_FEWEST_IDS = 20
_COMMON_WORDS = frozenset(
    "which what when where does many much would with from have still before".split()
)


@dataclass(frozen=True)
class Question:
    """One question, or unit of an environment."""

    number: int  # among those of its benchmark, from 0
    told: Told
    probe: Probe
    source: str  # the ID of the source that tells the answer
    hard: float  # from 0 to 1, the same for every memory


@dataclass(frozen=True)
class Instance:
    """One instance of a benchmark."""

    benchmark: str
    id: str
    sources: int
    questions: list[Question]

    def source(self, number: int) -> Source:
        """Return one of the sources, the first of which has the number 1."""
        bank = BANK[self.benchmark]
        told = bank[(number - 1) % len(bank)]
        return Source(
            source_id=_source_id(number),
            instance_id=self.id,
            platform=told.platform,
            participants=[],
            content=told.text,
        )


@dataclass(frozen=True)
class Agent:
    """How an agent does with one of the memories."""

    arm: str
    skill: float  # from 0 to 1, about the share of the questions that it gets right
    external: bool
    curates: bool  # whether it keeps notes of its own


@dataclass(frozen=True)
class Take:
    """What an agent does with a question or source, and what the judge says to the answer."""

    replies: list[ModelReply]
    results: list[ToolResult]  # of the calls in the replies, but not of the answer
    label: Label | None = None
    judgment: ModelReply | None = None

    @property
    def seconds(self) -> float:
        """How long the agent takes."""
        return sum(reply.latency_ms for reply in self.replies) / 1000


@dataclass(frozen=True)
class _Call:
    """A call of the memory."""

    tool: str
    args: dict[str, object]
    result: str
    ms: float


# The questions


def instances_of(benchmark: str, size: Size, seed: int) -> list[Instance]:
    """Return the instances of a benchmark at a size, with their questions in order."""
    plan = SIZED[benchmark].plans[size]
    planned = _INSTANCES[benchmark][SIZE_NAMES.index(size)]
    questions = min(plan.questions, MOST_QUESTIONS)
    count = min(planned, questions)
    sources = min(round(plan.sources / planned), MOST_SOURCES)
    found = [
        Instance(benchmark, f"{benchmark}-{number:02d}", sources, [])
        for number in range(1, count + 1)
    ]
    for number in range(questions):
        instance = found[number * count // questions]
        instance.questions.append(_question(instance, number, seed))
    return found


def _question(instance: Instance, number: int, seed: int) -> Question:
    """Return a question; its text fits its type where the bank has one for every type."""
    benchmark = instance.benchmark
    categories, bank = list(SIZED[benchmark].types), BANK[benchmark]
    kind = number % max(len(categories), len(bank))
    category, told = categories[kind % len(categories)], bank[kind % len(bank)]
    draw = Random(f"{seed}|{benchmark}|{number}")
    hard = draw.random()
    source = _telling(instance, kind % len(bank), draw)
    conflict = None
    if category in _CONFLICTS:
        values = [told.gold, told.wrong]
        conflict = ConflictSpec.model_validate(
            {"kind": _CONFLICTS[category], "values": values, "current": told.gold}
        )
    probe = Probe(
        probe_id=f"{benchmark}-q{number + 1:02d}",
        instance_id=instance.id,
        question=told.question,
        gold_answers=[told.gold or NO_GOLD],
        answer_kind="unanswerable" if told.gold is None else "short",
        category=category,
        trust_tags=[] if conflict is None else ["conflict"],
        evidence_source_ids=[] if told.gold is None else [source],
        conflict=conflict,
    )
    return Question(number, told, probe, source, hard)


def _telling(instance: Instance, text: int, draw: Random) -> str:
    """Return the ID of a source of an instance that tells a text of its bank."""
    texts = len(BANK[instance.benchmark])
    ids = instance.sources if instance.sources >= texts else _FEWEST_IDS
    return _source_id(draw.choice(range(text + 1, ids + 1, texts)))


def _source_id(number: int) -> str:
    return f"src-{number:04d}"


# What the agent does


def reading(instance: Instance, number: int, agent: Agent, seed: int) -> Take:
    """Return how an agent saves a source, one reply for the call and one to end."""
    source = instance.source(number)
    draw = Random(f"{seed}|{source.source_id}|{instance.id}|{agent.arm}")
    text = source.content[:48]
    if agent.external:
        call = _Call("remember", {"text": text}, "stored", 3)
    else:
        bank = BANK[instance.benchmark]
        path = _note(bank[(number - 1) % len(bank)].word)
        content = f"{text}… ({source.source_id})"
        call = _Call("write_file", {"path": path, "content": content}, "written", 3)
    tokens_in = 3900 + number * 137 % 2600
    return Take(
        replies=[
            _calling(call.tool, call.args, 1, tokens_in, draw.uniform(1.5, 3)),
            _saying("Saved.", tokens_in + 140, 8, draw.uniform(0.3, 0.8)),
        ],
        results=[_result(call)],
    )


def answering(instance: Instance, question: Question, agent: Agent, repeat: int, seed: int) -> Take:
    """Return how an agent answers a question, and what the judge replies."""
    benchmark = instance.benchmark
    draw = Random(f"{seed}|{benchmark}|{question.number}|{agent.arm}|{repeat}")
    label = _label(question, agent.skill - _HARDER_BENCHMARKS.get(benchmark, 0), draw)
    turns = 2 + round(draw.random() * 6 * (0.6 if agent.external else 1))
    heavy = _HEAVY_BENCHMARKS.get(benchmark, 1.0)
    if agent.external:
        heavy *= _HEAVY_EXTERNAL
    elif not agent.curates:
        heavy *= _HEAVY_RAW
    tokens = round((1800 + turns * 2100 * (0.6 + draw.random())) * heavy)
    calls = _calls(instance, question, agent, label, turns - 1, draw)
    answer = _answer(question, label, draw)
    made = [(call.tool, call.args) for call in calls]
    made.append((SUBMIT_ANSWER.name, answer.model_dump()))
    seconds = _parted(draw.uniform(5, 10), [0.6 + draw.random() * 0.9 for _ in made])
    # Every turn reads the whole conversation again, so the later ones read more.
    read = _parted(tokens, [1 + 0.45 * turn for turn in range(turns)])
    return Take(
        replies=[
            _calling(tool, args, step, round(read[step - 1]), seconds[step - 1])
            for step, (tool, args) in enumerate(made, start=1)
        ],
        results=[_result(call) for call in calls],
        label=label,
        judgment=_judgment(label, draw) if label in WHY else None,
    )


def _label(question: Question, skill: float, draw: Random) -> Label:
    """Draw what becomes of an answer, by the skill and by how hard the question is."""
    unanswerable = question.told.gold is None
    good = question.hard * 0.55 + draw.random() * 0.45 < skill * 0.98
    luck = draw.random()
    if good:
        return "abstained_ok" if unanswerable else "correct"
    if unanswerable:
        return "hallucinated_premise"
    if luck < 0.22:
        return "partial"
    return "abstained_bad" if luck < 0.56 else "incorrect"


def _answer(question: Question, label: Label, draw: Random) -> Answer:
    """Return the answer that deserves a label; a wrong one cites any source."""
    told = question.told
    if label in ("abstained_ok", "abstained_bad"):
        return Answer(status="abstained", answer=DECLINED, confidence=0.2)
    text, source = told.wrong, _source_id(draw.randint(1, _FEWEST_IDS))
    if told.gold is not None and label in ("correct", "partial"):
        whole = label == "correct"
        text = told.gold if whole else re.split(r"[,:]\s", told.gold)[0]
        source = question.source
    return Answer(status="answered", answer=text, citations=[source], confidence=0.8)


def _calls(
    instance: Instance, question: Question, agent: Agent, label: Label, count: int, draw: Random
) -> list[_Call]:
    """Return the calls before an answer: those that find it come last, after the detours."""
    found = _finding(question, agent, missed=label == "abstained_bad")[:count]
    return _detours(instance, question, agent, count - len(found), draw) + found


def _finding(question: Question, agent: Agent, *, missed: bool) -> list[_Call]:
    told, source = question.told, question.source
    if agent.external:
        result = "(nothing found)" if missed else f"[{source}] {told.text}"
        calls = [
            _Call("recall", {"query": told.word}, result, 84),
            _Call("open_source", {"id": source}, told.text, 12),
        ]
    else:
        path = _file(told, source, agent)
        result = "(no match)" if missed else f"{path}:9: {told.text}"
        content = f"1  source_id: {source}\n2  platform: {told.platform}\n9  {told.text}"
        calls = [
            _Call("grep", {"pattern": told.word, "path": "."}, result, 7),
            _Call("read_file", {"path": path}, content, 1),
        ]
    return calls[:1] if missed else calls


def _detours(
    instance: Instance, question: Question, agent: Agent, count: int, draw: Random
) -> list[_Call]:
    """Return calls that find something else, for other words of the question."""
    bank = BANK[instance.benchmark]
    words = _words(question.told)
    others = []
    for step in range(count + 2):  # one more is in the list of files
        text = (question.number + step + 1) % len(bank)
        others.append((bank[text], _telling(instance, text, draw)))
    calls = []
    for step in range(count):
        told, source = others[step]
        word, path = words[step % len(words)], _file(told, source, agent)
        if agent.external and step % 2:
            call = _Call("open_source", {"id": source}, told.text, 11)
        elif agent.external:
            call = _Call("recall", {"query": word}, f"[{source}] {told.text}", 79)
        elif step == 0:
            listed = f"file {_file(*others[1], agent)}\nfile {path}\n…"
            call = _Call("list_dir", {"path": ".", "depth": 2}, listed, 1)
        elif step % 2:
            call = _Call("grep", {"pattern": word, "path": "."}, f"{path}:4: {told.text}", 8)
        else:
            call = _Call("read_file", {"path": path}, told.text, 1)
        calls.append(call)
    return calls


def _words(told: Told) -> list[str]:
    """Return the words of a question that somebody would search for besides the right one."""
    plain = re.sub(r"[^\w\s-]", "", told.question).split()
    found = [
        word
        for word in plain
        if len(word) > 3 and word not in told.word and word.lower() not in _COMMON_WORDS
    ]
    return found or [told.word]


def _file(told: Told, source: str, agent: Agent) -> str:
    """Return where a folder has a text: in a note, or in the file of its source."""
    if agent.curates:
        return _note(told.word)
    return f"sources/{told.platform.replace(' ', '-')}__{source}.md"


def _note(word: str) -> str:
    return f"notes/{re.sub(r'\W+', '-', word.lower())}.md"


# Replies and results


def _parted(whole: float, weights: Sequence[float]) -> list[float]:
    """Divide a number by weights."""
    total = sum(weights)
    return [whole * weight / total for weight in weights]


def _calling(
    tool: str, args: dict[str, object], step: int, tokens: int, seconds: float
) -> ModelReply:
    """Return a reply that makes one call, with all its tokens read and written."""
    call = ToolCall(id=f"call-{step}", name=tool, args=args)
    written = estimate_tokens(json.dumps(args)) + 18
    message = Message(role="assistant", content="", tool_calls=[call])
    return _reply(message, tokens - written, written, seconds)


def _saying(text: str, tokens_in: int, tokens_out: int, seconds: float) -> ModelReply:
    return _reply(Message(role="assistant", content=text), tokens_in, tokens_out, seconds)


def _judgment(label: Label, draw: Random) -> ModelReply:
    """Return the reply of the judge, which has the form that the judge is asked for."""
    said = {"label": label, "rationale": WHY[label], "surfaced_conflict": label == "correct"}
    tokens_in, tokens_out = 700 + draw.randrange(160), 40 + draw.randrange(20)
    return _saying(json.dumps(said), tokens_in, tokens_out, draw.uniform(1, 2))


def _reply(message: Message, tokens_in: int, tokens_out: int, seconds: float) -> ModelReply:
    """Return a reply that takes whole milliseconds, whose sum is the same in any order."""
    return ModelReply(
        message=message,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=round(seconds * 1000),
        finish_reason="tool_calls" if message.tool_calls else "stop",
    )


def _result(call: _Call) -> ToolResult:
    return ToolResult(content=call.result, duration_ms=call.ms)
