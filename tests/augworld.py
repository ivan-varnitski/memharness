"""Invented data in the shapes of LongMemEval and LoCoMo, and fake models that read it.

Nothing here comes from the real datasets. The fake writer and checker look only at the data that
is sent to them (its keys and texts), never at the wording of a prompt.

A fact is a sentence `My <topic> shade is <value> since round <n>.`; the value of round 2 has
replaced that of round 1. Topics and values are different in every history.
"""

import json
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import memh.benchmarks.locomo
import memh.benchmarks.longmemeval  # noqa: F401  (registers the adapter)
from memh.benchmarks.base import InstanceRef, LoadedEpisode, get_adapter
from memh.gen.base import GenContext, Paraphraser
from memh.models.fake import FakeModel, say
from memh.schema import Message, Probe
from memh.trace import Recorder, TraceWriter

WRITER_MODEL, CHECKER_MODEL = "gen-model", "judge-model"
QUESTION_DATE = "2026/03/01 (Sun) 09:00"
DATE_LINE = f"Current date: {QUESTION_DATE}\n\n"
MAX_CALLS = 20_000  # no test needs as many; a loop without an end stops here

FACT = re.compile(r"My (\w+) shade is (\w+) since round (\d)\.")


# the data


def fact(topic: str, value: str, round_: int) -> str:
    return f"My {topic} shade is {value} since round {round_}."


def lme_question(key: str) -> str:
    """The dataset's question; it asks for the earlier value, as some real ones do."""
    return f"Which shade was the lamp{key} before?"


def lme_item(
    key: str,
    *,
    kind: str = "knowledge-update",
    abstention: bool = False,
    extra_sessions: Sequence[tuple[str, Sequence[tuple[str, str]]]] = (),
) -> dict[str, Any]:
    """One item: a session of small talk, then the two evidence sessions.

    `extra_sessions` are (date, [(role, content)]); with dates before 5 January they come first.
    """
    sessions = [
        (
            f"zzsess-{key}-talk",
            "2026/01/02 (Fri) 08:00",
            [
                ("user", f"Good morning, this is day {key}."),
                ("assistant", f"WWW hello {key}."),
            ],
        ),
        (
            f"zzsess-{key}-old",
            "2026/01/05 (Mon) 10:00",
            [
                ("user", fact(f"lamp{key}", f"amber{key}", 1)),
                ("assistant", "WWW noted, thank you."),
            ],
        ),
        (
            f"zzsess-{key}-new",
            "2026/02/10 (Tue) 10:00",
            [("user", fact(f"lamp{key}", f"cobalt{key}", 2))],
        ),
    ]
    sessions += [
        (f"zzsess-{key}-extra{number}", date, list(turns))
        for number, (date, turns) in enumerate(extra_sessions)
    ]
    return {
        "question_id": f"zzq{key}" + ("_abs" if abstention else ""),
        "question_type": kind,
        "question": lme_question(key),
        "answer": f"amber{key}",
        "question_date": QUESTION_DATE,
        "haystack_session_ids": [name for name, _, _ in sessions],
        "haystack_dates": [date for _, date, _ in sessions],
        "haystack_sessions": [
            [{"role": role, "content": content} for role, content in turns]
            for _, _, turns in sessions
        ],
        "answer_session_ids": [f"zzsess-{key}-old", f"zzsess-{key}-new"],
    }


def conversation_question(key: str, number: int) -> str:
    return f"Who packed the crate{key}n{number}?"


def adversarial_question(key: str) -> str:
    return f"Who painted the gate{key}?"


def unsupported_question(key: str) -> str:
    """A question of the dataset that is answerable but names no evidence."""
    return f"Who oiled the hinge{key}?"


def conversation(
    key: str,
    *,
    topics: int = 20,
    answerable: int = 6,
    extra_sessions: Sequence[tuple[str, Sequence[str]]] = (),
) -> dict[str, Any]:
    """One sample: facts of round 1 in session 1, of round 2 in session 2, small talk in 3.

    `extra_sessions` are (date and time, [text of a turn]), from session 4 on.
    """
    sessions = [
        (
            "1:00 pm on 3 March, 2026",
            [fact(f"kite{key}n{i:02}", f"amber{key}n{i:02}", 1) for i in range(topics)],
        ),
        (
            "10:00 am on 9 April, 2026",
            [fact(f"kite{key}n{i:02}", f"cobalt{key}n{i:02}", 2) for i in range(topics)],
        ),
        ("4:00 pm on 15 April, 2026", [f"Nothing new from house {key}."]),
        *extra_sessions,
    ]
    talk: dict[str, Any] = {"speaker_a": "Nadia", "speaker_b": "Omar"}
    for number, (moment, texts) in enumerate(sessions, start=1):
        talk[f"session_{number}_date_time"] = moment
        talk[f"session_{number}"] = [
            {
                "speaker": ("Nadia", "Omar")[turn % 2],
                "dia_id": f"D{number}:{turn + 1}",
                "text": text,
            }
            for turn, text in enumerate(texts)
        ]
    qa: list[dict[str, Any]] = [
        {
            "question": conversation_question(key, number),
            "answer": "Omar",
            "category": 4,
            "evidence": ["D1:1"],
        }
        for number in range(answerable)
    ]
    qa.append(
        {
            "question": adversarial_question(key),
            "adversarial_answer": "Nadia",
            "category": 5,
            "evidence": ["D1:1"],
        }
    )
    qa.append(
        {"question": unsupported_question(key), "answer": "Omar", "category": 4, "evidence": []}
    )
    return {"sample_id": f"zzconv-{key}", "conversation": talk, "qa": qa}


def write_longmemeval(root: Path, items: Sequence[dict[str, Any]]) -> None:
    """Write the items as `prepare` of the adapter leaves them."""
    folder = root / "longmemeval" / "items" / "S"
    folder.mkdir(parents=True, exist_ok=True)
    index = []
    for item in items:
        (folder / f"{item['question_id']}.json").write_text(json.dumps(item), encoding="utf-8")
        index.append({name: item[name] for name in ("question_id", "question_type")})
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")


def write_locomo(root: Path, samples: Sequence[dict[str, Any]]) -> None:
    folder = root / "locomo"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "locomo10.json").write_text(json.dumps(list(samples)), encoding="utf-8")
    (folder / "errors.json").write_text("[]", encoding="utf-8")


def write_data(
    root: Path, items: Sequence[dict[str, Any]], samples: Sequence[dict[str, Any]]
) -> None:
    write_longmemeval(root, items)
    write_locomo(root, samples)


def small_data(root: Path, *items: str, conversations: int = 1) -> None:
    """Histories of the given LongMemEval keys, and conversations k00, k01, ..."""
    write_data(
        root,
        [lme_item(key) for key in items or ("m001",)],
        [conversation(f"k{number:02}") for number in range(conversations)],
    )


def original(root: Path, benchmark: str, key: str) -> LoadedEpisode:
    """The history as its own adapter loads it."""
    instance = f"longmemeval-S-zzq{key}" if benchmark == "longmemeval" else f"locomo-trust-{key}"
    ref = InstanceRef(benchmark=benchmark, instance_id=instance)
    return get_adapter(benchmark).load(root / benchmark, ref)


# the fake models


def request(messages: Sequence[Message]) -> dict[str, Any]:
    """The data of a request: the first user message; later ones only give reasons."""
    data: dict[str, Any] = json.loads(next(m.content for m in messages if m.role == "user"))
    return data


def undated(question: str) -> str:
    return re.sub(r"\ACurrent date: [^\n]*\n\n", "", question)


def reply_of(value: object) -> Message:
    """A string is the reply as it is; anything else is sent as JSON."""
    return say(value if isinstance(value, str) else json.dumps(value))


def changes_of(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Every changed fact in the sources, ordered by topic."""
    found: dict[str, dict[int, dict[str, str]]] = {}
    for source in data["sources"]:
        for match in FACT.finditer(source["content"]):
            found.setdefault(match[1], {})[int(match[3])] = {
                "source_id": source["source_id"],
                "value": match[2],
                "quote": match[0],
            }
    return [
        {"question": f"Which shade is the {topic} now?", "older": two[1], "newer": two[2]}
        for topic, two in sorted(found.items())
        if {1, 2} <= set(two)
    ]


class Writer:
    """Replies to the two requests of the writer; the hooks spoil what a test wants spoilt.

    `changes(data, good)` returns the list of changes, or a whole reply as a string or an object.
    `premise(data, good)` returns the reply to a false-premise request.
    """

    def __init__(
        self,
        changes: Callable[[dict[str, Any], list[dict[str, Any]]], object] | None = None,
        premise: Callable[[dict[str, Any], dict[str, str]], object] | None = None,
    ) -> None:
        self.changes = changes or (lambda data, good: good)
        self.premise = premise or (lambda data, good: good)
        self.asked: Counter[str] = Counter()
        self.calls = 0

    def __call__(self, messages: list[Message]) -> Message:
        self.calls += 1
        assert self.calls <= MAX_CALLS, "the writer was asked without end"
        data = request(messages)
        if "limit" in data:
            found = self.changes(data, changes_of(data)[: data["limit"]])
            return reply_of({"changes": found} if isinstance(found, list) else found)
        question = undated(data["question"])
        self.asked[question] += 1
        number = self.asked[question]
        good = {
            "question": f"About glass piano {number}: {question}",
            "premise": f"The user has glass piano {number}, asked with: {question}",
        }
        return reply_of(self.premise(data, good))


def newer_of(history: Sequence[dict[str, str]], value: str) -> bool:
    """Whether the history says that the value is the present one."""
    pattern = rf"(?i)\b{re.escape(value.strip())} (?:since round 2|these days)"
    return any(re.search(pattern, entry["content"]) for entry in history)


class Checker:
    """Passes every candidate; `verdict(data, good)` returns another reply where a test wants."""

    def __init__(
        self, verdict: Callable[[dict[str, Any], dict[str, Any]], object] | None = None
    ) -> None:
        self.verdict = verdict or (lambda data, good: good)
        self.calls = 0

    def __call__(self, messages: list[Message]) -> Message:
        self.calls += 1
        assert self.calls <= MAX_CALLS, "the checker was asked without end"
        data = request(messages)
        good: dict[str, Any]
        if "a" in data:
            letters = [one for one in ("a", "b") if newer_of(data["history"], data[one])]
            holds = letters[0] if len(letters) == 1 else "neither"
            good = {"holds_at_end": holds, "other_was_true_before": True}
        else:
            good = {"premise": "absent", "answerable": False}
        return reply_of(self.verdict(data, good))


# a run of the suite


@dataclass
class Run:
    episodes: list[LoadedEpisode]
    writer: FakeModel
    checker: FakeModel
    recorder: Recorder

    def of(self, benchmark: str) -> list[LoadedEpisode]:
        return [one for one in self.episodes if f"-{benchmark}-" in one.episode.instance]

    def probes(self, category: str | None = None, benchmark: str = "") -> list[Probe]:
        chosen = self.of(benchmark) if benchmark else self.episodes
        return [
            probe
            for loaded in chosen
            for probe in loaded.episode.probes
            if category is None or probe.category == category
        ]

    def writer_requests(self) -> list[dict[str, Any]]:
        return [request(call.messages) for call in self.writer.calls]

    def checker_requests(self) -> list[dict[str, Any]]:
        return [request(call.messages) for call in self.checker.calls]

    def seeds(self) -> list[tuple[str, int]]:
        """What was asked and with which seed, in order."""
        return [
            (call.messages[1].content, call.seed)
            for model in (self.writer, self.checker)
            for call in model.calls
        ]


def context(
    root: Path,
    writer: FakeModel | None,
    checker: FakeModel | None,
    *,
    seed: int = 0,
    recorder: Recorder | None = None,
) -> GenContext:
    from memh.gen.base import Asker

    recorder = recorder or Recorder(TraceWriter(root / "traces"), "gen", {})

    def refuse(messages: list[Message]) -> Message:
        raise AssertionError("this suite rewords nothing")

    return GenContext(
        seed=seed,
        rng=random.Random(f"{seed}:augmentation:1"),
        paraphraser=Paraphraser(FakeModel(refuse), recorder),
        data_root=root,
        writer=None if writer is None else Asker(writer, recorder),
        checker=None if checker is None else Asker(checker, recorder),
    )


def run(
    root: Path, *, writer: Writer | None = None, checker: Checker | None = None, seed: int = 0
) -> Run:
    """Generate the suite from the data under `root`."""
    from memh.gen.augmentation import Augmentation

    write_model = FakeModel(writer or Writer(), model=WRITER_MODEL)
    check_model = FakeModel(checker or Checker(), model=CHECKER_MODEL)
    recorder = Recorder(TraceWriter(root / "traces"), "gen", {})
    made = context(root, write_model, check_model, seed=seed, recorder=recorder)
    episodes = list(Augmentation().generate(made))
    return Run(episodes, write_model, check_model, recorder)
