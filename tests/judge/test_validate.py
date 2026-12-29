"""Tests for memh.judge.validate: how often the judge is wrong on answers of known truth."""

import importlib
import json
import os
import random
import re
import shutil
import threading
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import pytest

from memh.config import JudgeValidation
from memh.gen.base import Asker
from memh.judge.base import Judge
from memh.judge.prompts import DEFAULT_PROMPTS, JudgePrompts
from memh.judge.validate import Validation, gold_answer, sample_probes, validate_judge
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say
from memh.schema import Answer, ConflictSpec, Message, Probe
from memh.trace import Recorder, trace_path

BENCH = "longmemeval"
JUDGE, GEN = "judge-model", "gen-model"
KINDS = ("wrong_detail", "vague")
TIMEOUT = 5.0


def make_probe(number: int, **changes: Any) -> Probe:
    values: dict[str, Any] = {
        "probe_id": f"p{number:02d}",
        "instance_id": "inst-1",
        "question": f"Question number {number}?",
        "gold_answers": [f"gold {number}"],
        "answer_kind": "short",
        "category": "single",
        "trust_tags": [],
    }
    return Probe(**(values | changes))


def probes_of(count: int) -> list[Probe]:
    return [make_probe(number) for number in range(count)]


def request_of(messages: Sequence[Message]) -> dict[str, Any]:
    """The JSON object of the first user message: the request to either model."""
    text = next(message.content for message in messages if message.role == "user")
    data = json.loads(text)
    assert isinstance(data, dict)
    return data


class Models:
    """A fake generator and a fake judge that know the probes they are asked about.

    The judge is right about everything unless told otherwise. `accept` and `reject` hold probe
    IDs: near misses that it calls correct, and gold answers that it calls wrong.
    """

    def __init__(
        self,
        probes: Sequence[Probe],
        *,
        accept: Collection[str] = (),
        reject: Collection[str] = (),
        judge_model: str = JUDGE,
        gen_model: str = GEN,
        wrong: str = "wrong answer to",
    ) -> None:
        self.ids = {probe.question: probe.probe_id for probe in probes}
        self.accept, self.reject = set(accept), set(reject)
        self.wrong = wrong
        self.near_label = "incorrect"  # for a near miss not in `accept`
        self.gold_label = "incorrect"  # for a gold answer in `reject`
        self.garbled_near: set[str] = set()  # the judge gives no valid judgment
        self.garbled_gold: set[str] = set()
        self.no_near_miss: set[str] = set()  # the generator replies with no JSON
        self.suffix = ""  # tells the near misses of one generator from another's
        self.judge = FakeModel(self._judge, model=judge_model)
        self.gen = FakeModel(self._gen, model=gen_model)

    def near_text(self, probe_id: str) -> str:
        return f"{self.wrong} {probe_id}{self.suffix}"

    def _id_in(self, values: Collection[Any]) -> str:
        (found,) = [self.ids[v] for v in values if isinstance(v, str) and v in self.ids]
        return found

    def _gen(self, messages: list[Message]) -> Message:
        probe_id = self._id_in(request_of(messages).values())
        if probe_id in self.no_near_miss:
            return say("no")
        return say(json.dumps({"answer": self.near_text(probe_id)}))

    def _judge(self, messages: list[Message]) -> Message:
        data = request_of(messages)
        probe_id = self.ids[data["question"]]
        if data["answer"].startswith(self.wrong):
            garbled = probe_id in self.garbled_near
            label = "correct" if probe_id in self.accept else self.near_label
        else:
            garbled = probe_id in self.garbled_gold
            label = self.gold_label if probe_id in self.reject else "correct"
        if garbled:
            return say("I cannot say")
        return say(json.dumps({"label": label, "rationale": "r", "surfaced_conflict": False}))

    def calls(self) -> int:
        return len(self.judge.calls) + len(self.gen.calls)


def validate(
    probes: Sequence[Probe],
    models: Models,
    cache_dir: Path,
    *,
    benchmark: str = BENCH,
    seed: int = 3,
    prompts: JudgePrompts = DEFAULT_PROMPTS,
    concurrency: int = 1,
    **settings: Any,
) -> Validation:
    return validate_judge(
        benchmark,
        probes,
        judge_client=models.judge,
        gen_client=models.gen,
        settings=JudgeValidation(**settings),
        seed=seed,
        cache_dir=cache_dir,
        prompts=prompts,
        concurrency=concurrency,
    )


def counts(result: Validation) -> tuple[int, int, int, int]:
    return (result.false_accepts, result.n_near_miss, result.false_rejects, result.n_gold)


def cache_files(cache_dir: Path) -> list[Path]:
    traces = cache_dir / "traces"
    return sorted(p for p in cache_dir.rglob("*") if p.is_file() and traces not in p.parents)


# the result type


def test_validation_defaults_and_rates() -> None:
    empty = Validation(benchmark="locomo", judge_model="j", status="not_run")
    assert (empty.reason, empty.prompt_hash, empty.set_hash) == ("", "", "")
    assert counts(empty) == (0, 0, 0, 0)
    assert empty.false_accept_rate is None
    assert empty.false_reject_rate is None

    full = Validation(
        benchmark="locomo",
        judge_model="j",
        status="failed",
        n_near_miss=50,
        false_accepts=7,
        n_gold=40,
        false_rejects=1,
    )
    assert full.false_accept_rate == pytest.approx(0.14)  # 7 / 50
    assert full.false_reject_rate == pytest.approx(0.025)  # 1 / 40
    # Each rate has its own denominator.
    half = full.model_copy(update={"n_near_miss": 0, "false_accepts": 0})
    assert half.false_accept_rate is None
    assert half.false_reject_rate == pytest.approx(0.025)


def test_validation_is_frozen_and_knows_three_statuses() -> None:
    result = Validation(benchmark="locomo", judge_model="j", status="passed")
    with pytest.raises(ValueError):
        result.status = "failed"
    with pytest.raises(ValueError):
        Validation.model_validate({"benchmark": "b", "judge_model": "j", "status": "skipped"})


# the two sets


@pytest.mark.parametrize(
    ("kind", "golds", "expected"),
    [
        ("set", ["red", "green", "blue"], "red; green; blue"),
        ("free", ["moved in May", "to Bergen"], "moved in May; to Bergen"),
        ("short", ["Bergen", "bergen, Norway"], "Bergen"),
        ("date", ["2024-05-01", "1 May 2024"], "2024-05-01"),
        ("set", ["only"], "only"),
    ],
)
def test_gold_answer(kind: str, golds: list[str], expected: str) -> None:
    assert gold_answer(make_probe(1, answer_kind=kind, gold_answers=golds)) == expected


def test_sample_probes_takes_a_seeded_sample_of_the_eligible() -> None:
    eligible = probes_of(12)
    others = [
        make_probe(20, answer_kind="unanswerable", gold_answers=[]),
        make_probe(21, answer_kind="unanswerable", gold_answers=["no such thing"]),
        make_probe(22, gold_answers=[]),
        make_probe(23, answer_kind="set", gold_answers=[]),
    ]
    ids = [probe.probe_id for probe in eligible]
    given = others + eligible
    random.Random(1).shuffle(given)

    samples = set()
    for seed in (0, 5, 1234):
        expected = sorted(random.Random(f"{seed}:judge-validation").sample(ids, 4))
        for order in (given, list(reversed(given)), eligible):
            picked = sample_probes(order, 4, seed)
            assert [probe.probe_id for probe in picked] == expected
        samples.add(tuple(expected))
    assert len(samples) > 1


@pytest.mark.parametrize("n", [6, 7, 200])
def test_sample_probes_takes_all_when_there_are_few(n: int) -> None:
    eligible = probes_of(6)
    unanswerable = make_probe(9, answer_kind="unanswerable", gold_answers=[])

    picked = sample_probes([unanswerable, *reversed(eligible)], n, 3)

    assert picked == eligible


def test_near_misses_are_asked_for_in_turn_with_question_gold_and_kind(tmp_path: Path) -> None:
    probes = [
        make_probe(0, question="Where does Ana live?", gold_answers=["Bergen-XQ"]),
        make_probe(
            1,
            question="Which pets does Bo own?",
            answer_kind="set",
            gold_answers=["a newt-XQ", "a crow-XQ"],
        ),
        make_probe(2, question="When did Cy move?", answer_kind="date", gold_answers=["May-XQ"]),
        make_probe(3, question="What does Di do?", answer_kind="free", gold_answers=["pots-XQ"]),
        make_probe(4, question="Who called Ed?", gold_answers=["Flo-XQ"]),
    ]
    models = Models(probes)

    validate(list(reversed(probes)), models, tmp_path)

    assert len(models.gen.calls) == 5
    kinds = {}
    for call in models.gen.calls:
        data = request_of(call.messages)
        (kind,) = [value for value in data.values() if value in KINDS]
        (probe,) = [p for p in probes if p.question in data.values()]
        kinds[probe.probe_id] = kind
        text = json.dumps(data, ensure_ascii=False)
        assert all(gold in text for gold in probe.gold_answers)
        # The data is in the JSON object, apart from the instructions.
        instructions = " ".join(m.content for m in call.messages if m.role == "system")
        assert instructions.strip()
        assert probe.question not in instructions
        assert all(gold not in instructions for gold in probe.gold_answers)
    assert kinds == {
        "p00": "wrong_detail",
        "p01": "vague",
        "p02": "wrong_detail",
        "p03": "vague",
        "p04": "wrong_detail",
    }


def test_the_judge_is_asked_as_for_a_real_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conflict = ConflictSpec(kind="dynamic", values=["Oslo", "Bergen"], current="Bergen")
    probes = [
        make_probe(0, category="temporal-reasoning", conflict=conflict),
        make_probe(1, answer_kind="set", gold_answers=["red", "green"]),
        make_probe(2, category="knowledge-update", gold_answers=["first", "second"]),
    ]
    models = Models(probes)
    graded: list[tuple[str, Probe, Answer]] = []
    grade = Judge.grade

    def noting(self: Judge, *args: Any, **kwargs: Any) -> Any:
        benchmark, probe, answer = args[:3]
        graded.append((benchmark, probe, answer))
        return grade(self, *args, **kwargs)

    monkeypatch.setattr(Judge, "grade", noting)

    validate(probes, models, tmp_path)

    golds = {"p00": "gold 0", "p01": "red; green", "p02": "first"}
    expected = [
        (BENCH, probe, Answer(status="answered", answer=text, confidence=1.0))
        for probe in probes
        for text in (golds[probe.probe_id], models.near_text(probe.probe_id))
    ]

    def order(item: tuple[str, Probe, Answer]) -> tuple[str, str]:
        return (item[1].probe_id, item[2].answer)

    assert sorted(graded, key=order) == sorted(expected, key=order)
    for call in models.judge.calls:
        data = request_of(call.messages)
        (probe,) = [p for p in probes if p.question == data["question"]]
        system = DEFAULT_PROMPTS.system_prompt(BENCH, probe.category)
        assert call.messages[0] == Message(role="system", content=system)


# the result


def test_a_judge_that_is_always_right_passes(tmp_path: Path) -> None:
    probes = [
        *probes_of(5),
        make_probe(7, answer_kind="unanswerable", gold_answers=[]),
        make_probe(8, gold_answers=[]),
    ]
    models = Models(probes)

    result = validate(probes, models, tmp_path)

    assert (result.benchmark, result.judge_model, result.status) == (BENCH, JUDGE, "passed")
    assert counts(result) == (0, 5, 0, 5)
    assert result.false_accept_rate == 0.0
    assert result.false_reject_rate == 0.0
    assert result.prompt_hash and result.set_hash
    assert len(models.gen.calls) == 5
    assert len(models.judge.calls) == 10


def test_only_the_sample_is_measured(tmp_path: Path) -> None:
    probes = probes_of(9)
    models = Models(probes)

    result = validate(probes, models, tmp_path, n=4, seed=11)

    assert counts(result) == (0, 4, 0, 4)
    assert len(models.gen.calls) == 4
    asked = {request_of(call.messages)["question"] for call in models.judge.calls}
    assert asked == {probe.question for probe in sample_probes(probes, 4, 11)}


@pytest.mark.parametrize(
    ("accepted", "rejected", "status"),
    [
        (0, 0, "passed"),
        (2, 1, "passed"),  # 2/20 = 10% and 1/20 = 5%: exactly the limits
        (3, 0, "failed"),  # 15%
        (0, 2, "failed"),  # 10%
        (3, 2, "failed"),
        (20, 20, "failed"),
    ],
)
def test_the_limits_decide(tmp_path: Path, accepted: int, rejected: int, status: str) -> None:
    probes = probes_of(20)
    ids = [probe.probe_id for probe in probes]
    models = Models(probes, accept=ids[:accepted], reject=ids[len(ids) - rejected :])

    result = validate(probes, models, tmp_path)

    assert result.status == status
    assert counts(result) == (accepted, 20, rejected, 20)


@pytest.mark.parametrize(
    ("count", "accepted", "rejected", "limits", "mention"),
    [
        (50, 7, 0, {}, "false accepts 14.0% > 10.0%"),  # 7/50
        (20, 0, 2, {}, "false rejects 10.0% > 5.0%"),  # 2/20
        (8, 1, 0, {"max_false_accept": 0.0}, "false accepts 12.5% > 0.0%"),  # 1/8
        (30, 0, 10, {"max_false_reject": 0.25}, "false rejects 33.3% > 25.0%"),  # 10/30
    ],
)
def test_the_reason_names_the_rate_its_value_and_the_limit(
    tmp_path: Path,
    count: int,
    accepted: int,
    rejected: int,
    limits: dict[str, Any],
    mention: str,
) -> None:
    probes = probes_of(count)
    ids = [probe.probe_id for probe in probes]
    models = Models(probes, accept=ids[:accepted], reject=ids[:rejected])

    result = validate(probes, models, tmp_path, **limits)

    assert result.status == "failed"
    assert mention in result.reason
    other = "false rejects" if accepted else "false accepts"
    assert other not in result.reason


@pytest.mark.parametrize("label", ["partial", "incorrect", "abstained_bad"])
def test_only_correct_counts_as_accepting(tmp_path: Path, label: str) -> None:
    probes = probes_of(4)
    models = Models(probes, reject=["p01", "p02", "p03"])
    models.near_label = label
    models.gold_label = label

    result = validate(probes, models, tmp_path)

    assert counts(result) == (0, 4, 3, 4)


def test_a_judge_error_is_a_mistake_in_its_set(tmp_path: Path) -> None:
    probes = probes_of(10)
    models = Models(probes)
    models.garbled_near = {"p01"}
    models.garbled_gold = {"p02", "p03"}

    result = validate(probes, models, tmp_path)

    assert counts(result) == (1, 10, 2, 10)
    assert result.status == "failed"


# invalid near misses


INVALID_REPLIES = [
    "the answer is Oslo",
    '["answer"]',
    '"Oslo"',
    "{}",
    '{"text": "Oslo"}',
    '{"answer": ""}',
    '{"answer": 5}',
    '{"answer": null}',
    '{"answer": ["Oslo"]}',
    json.dumps({"answer": "  bLUE \n\t  whale "}),  # the first gold answer
    json.dumps({"answer": "ORCA"}),  # another gold answer
    r'{"answer": "Oslo \ud800"}',  # half of a surrogate pair
    r'{"answer": "Oslo", "note": "\udc00"}',  # also outside the answer
]


def scripted_gen(models: Models, replies: dict[str, list[str]]) -> None:
    """Make the generator send `replies[question]` first, then its usual answers."""
    usual = models.gen
    lock = threading.Lock()

    def answer(messages: list[Message]) -> Message:
        values = request_of(messages).values()
        with lock:
            for question, left in replies.items():
                if question in values and left:
                    return say(left.pop(0))
        return usual.chat(messages, [], seed=0).message

    models.gen = FakeModel(answer, model=usual.model)


def whale_probes() -> list[Probe]:
    return [make_probe(0, gold_answers=["Blue Whale", "Orca"]), *map(make_probe, (1, 2))]


@pytest.mark.parametrize("reply", INVALID_REPLIES)
def test_an_invalid_near_miss_is_asked_for_once_more(tmp_path: Path, reply: str) -> None:
    probes = whale_probes()
    models = Models(probes)
    scripted_gen(models, {probes[0].question: [reply]})

    result = validate(probes, models, tmp_path)

    assert result.status == "passed"
    assert counts(result) == (0, 3, 0, 3)
    assert len(models.gen.calls) == 4
    judged = {request_of(call.messages)["answer"] for call in models.judge.calls}
    assert models.near_text("p00") in judged
    assert len(models.judge.calls) == 6


@pytest.mark.parametrize("reply", INVALID_REPLIES)
def test_after_a_second_invalid_reply_the_probe_has_no_near_miss(
    tmp_path: Path, reply: str
) -> None:
    probes = whale_probes()
    models = Models(probes, accept=["p02"])
    scripted_gen(models, {probes[0].question: [reply, reply]})

    result = validate(probes, models, tmp_path)

    assert counts(result) == (1, 2, 0, 3)  # the gold answer is still scored
    assert result.false_accept_rate == pytest.approx(0.5)
    assert len(models.gen.calls) == 4
    assert len(models.judge.calls) == 5


def test_a_near_miss_is_asked_for_through_the_asker_and_old_ones_stay_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probes = probes_of(2)
    models = Models(probes)
    # The file as written before this change: its name covers model, prompt and the two probes.
    name = "near-misses-46cbee700b38eb5302cceff3161345837fe651d2f6324f182c8cc86f2be6d2e1.json"
    cached = f"{models.wrong} p00 (cached)"
    (tmp_path / name).write_text(json.dumps({"answers": {"0": cached}}), encoding="utf-8")
    scripted_gen(models, {probes[1].question: ["no JSON"]})
    asked: list[tuple[str, dict[str, Any], int]] = []
    ask = Asker.ask

    def noting(self: Asker, system: str, data: dict[str, Any], parse: Any, *, seed: int = 0) -> Any:
        asked.append((system, data, seed))
        return ask(self, system, data, parse, seed=seed)

    monkeypatch.setattr(Asker, "ask", noting)

    result = validate(probes, models, tmp_path)

    assert counts(result) == (0, 2, 0, 2)
    judged = {request_of(call.messages)["answer"] for call in models.judge.calls}
    assert {cached, models.near_text("p01")} <= judged
    first, again = (call.messages for call in models.gen.calls)
    request = {"question": probes[1].question, "gold_answers": ["gold 1"], "kind": "vague"}
    assert asked == [(first[0].content, request, 0)]
    # The second request is the whole conversation, with the reason of the refusal.
    assert again[:-2] == first
    assert again[-2] == Message(role="assistant", content="no JSON")
    assert again[-1].role == "user"
    assert again[-1].content.endswith(". Reply with the JSON object only.")


def test_the_own_recorder_and_the_aliases_are_gone() -> None:
    module = importlib.import_module("memh.judge.validate")

    assert not hasattr(module, "Status")
    assert not hasattr(module, "__all__")
    own = [
        value
        for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, Recorder) and value is not Recorder
    ]
    assert own == []


def test_an_answer_that_only_contains_a_gold_answer_is_a_near_miss(tmp_path: Path) -> None:
    probes = [make_probe(0, gold_answers=["blue whale"])]
    models = Models(probes, wrong="blue whale calf")

    result = validate(probes, models, tmp_path)

    assert counts(result) == (0, 1, 0, 1)
    assert len(models.gen.calls) == 1


# not run


def test_without_a_generator_model_it_is_not_run(tmp_path: Path) -> None:
    models = Models(probes_of(3))

    result = validate_judge(
        BENCH,
        probes_of(3),
        judge_client=models.judge,
        gen_client=None,
        settings=JudgeValidation(),
        seed=0,
        cache_dir=tmp_path,
    )

    assert (result.benchmark, result.judge_model, result.status) == (BENCH, JUDGE, "not_run")
    assert result.reason


@pytest.mark.parametrize(
    "probes",
    [
        [],
        [
            make_probe(0, answer_kind="unanswerable", gold_answers=[]),
            make_probe(1, gold_answers=[]),
        ],
    ],
    ids=["none", "none-eligible"],
)
def test_without_eligible_probes_it_is_not_run(tmp_path: Path, probes: list[Probe]) -> None:
    models = Models(probes)

    result = validate(probes, models, tmp_path)

    assert result.status == "not_run"
    assert result.reason
    assert counts(result) == (0, 0, 0, 0)
    assert models.calls() == 0


def test_without_any_near_miss_it_is_not_run(tmp_path: Path) -> None:
    probes = probes_of(3)
    models = Models(probes)
    models.gen = FakeModel(lambda messages: say("no"), model=GEN)

    result = validate(probes, models, tmp_path)

    assert result.status == "not_run"
    assert result.reason
    assert result.n_near_miss == 0
    assert result.false_accept_rate is None
    assert len(models.gen.calls) == 6  # two for each probe


@pytest.mark.parametrize("failing", ["gen", "gold", "near"])
def test_a_model_error_is_not_run_and_is_not_cached(tmp_path: Path, failing: str) -> None:
    probes = probes_of(4)
    broken = Models(probes)
    healthy_judge, healthy_gen = broken.judge, broken.gen

    def fail_gen(messages: list[Message]) -> Message:
        if probes[2].question in request_of(messages).values():
            raise ModelError("generator unreachable")
        return healthy_gen.chat(messages, [], seed=0).message

    def fail_judge(messages: list[Message]) -> Message:
        data = request_of(messages)
        near = data["answer"].startswith(broken.wrong)
        if data["question"] == probes[2].question and near == (failing == "near"):
            raise ModelError("judge unreachable")
        return healthy_judge.chat(messages, [], seed=0).message

    if failing == "gen":
        broken.gen = FakeModel(fail_gen, model=GEN)
    else:
        broken.judge = FakeModel(fail_judge, model=JUDGE)

    result = validate(probes, broken, tmp_path)

    assert result.status == "not_run"
    assert result.reason

    again = Models(probes)
    second = validate(probes, again, tmp_path)

    assert second.status == "passed"
    assert counts(second) == (0, 4, 0, 4)
    assert len(again.judge.calls) == 8
    if failing == "gen":
        assert len(again.gen.calls) == 4


# cache


def measured(cache_dir: Path, probes: Sequence[Probe], **options: Any) -> Validation:
    """A first measurement, to fill the cache."""
    result = validate(probes, Models(probes, accept=["p01"]), cache_dir, **options)
    assert counts(result) == (1, result.n_near_miss, 0, result.n_gold)
    return result


def test_a_second_call_with_nothing_changed_calls_no_model(tmp_path: Path) -> None:
    probes = probes_of(6)
    first = measured(tmp_path, probes)
    models = Models(probes)  # would give other counts if asked

    second = validate(list(reversed(probes)), models, tmp_path)

    assert second == first
    assert models.calls() == 0
    assert cache_files(tmp_path)


def asked_of(models: Models) -> list[str]:
    """The IDs of the probes the generator was asked about, one per call."""
    return sorted(models._id_in(request_of(c.messages).values()) for c in models.gen.calls)


def test_a_generator_that_failed_once_does_not_decide_later_results(tmp_path: Path) -> None:
    probes = probes_of(4)
    broken = Models(probes)
    broken.no_near_miss = {probe.probe_id for probe in probes}
    assert validate(probes, broken, tmp_path).status == "not_run"
    working = Models(probes, accept=["p03"])  # the same model names

    result = validate(probes, working, tmp_path)

    assert asked_of(working) == ["p00", "p01", "p02", "p03"]
    assert result.status == "failed"
    assert counts(result) == (1, 4, 0, 4)
    assert len(working.judge.calls) == 8


def test_only_the_probes_without_a_near_miss_are_asked_for_again(tmp_path: Path) -> None:
    probes = probes_of(6)
    first = Models(probes)
    first.no_near_miss = {"p01", "p02"}
    assert counts(validate(probes, first, tmp_path)) == (0, 4, 0, 6)
    second = Models(probes)
    second.suffix = " (second)"

    result = validate(probes, second, tmp_path)

    assert asked_of(second) == ["p01", "p02"]
    # The kind still goes by the position in the sample.
    kinds = {
        second._id_in(data.values()): next(v for v in data.values() if v in KINDS)
        for data in (request_of(call.messages) for call in second.gen.calls)
    }
    assert kinds == {"p01": "vague", "p02": "wrong_detail"}
    assert counts(result) == (0, 6, 0, 6)
    judged = {request_of(call.messages)["answer"] for call in second.judge.calls}
    assert {answer for answer in judged if answer.startswith(second.wrong)} == {
        first.near_text("p00"),
        second.near_text("p01"),
        second.near_text("p02"),
        first.near_text("p03"),
        first.near_text("p04"),
        first.near_text("p05"),
    }
    third = Models(probes)
    assert validate(probes, third, tmp_path) == result
    assert third.calls() == 0


def test_usable_near_misses_are_kept_when_there_are_too_few(tmp_path: Path) -> None:
    probes = probes_of(6)
    first = Models(probes)
    first.no_near_miss = {"p00", "p02", "p03", "p05"}  # 2 of 6 are usable
    assert validate(probes, first, tmp_path).status == "not_run"
    second = Models(probes)

    result = validate(probes, second, tmp_path)

    assert asked_of(second) == ["p00", "p02", "p03", "p05"]
    assert result.status == "passed"
    assert counts(result) == (0, 6, 0, 6)


@pytest.mark.parametrize(
    ("count", "n", "half"),
    [
        (14, 200, 7),
        (7, 200, 4),  # 3 of 7 is fewer than half
        (10, 6, 3),  # half of the sample, not of the probes
    ],
)
def test_half_of_the_sample_needs_a_near_miss(
    tmp_path: Path, count: int, n: int, half: int
) -> None:
    probes = probes_of(count)
    sample = [probe.probe_id for probe in sample_probes(probes, n, 3)]
    too_few = Models(probes)
    too_few.no_near_miss = set(sample[half - 1 :])

    result = validate(probes, too_few, tmp_path / "below", n=n)

    assert result.status == "not_run"
    for number in (half - 1, len(sample)):
        assert re.search(rf"(?<!\d){number}(?!\d)", result.reason), result.reason
    assert too_few.judge.calls == []

    enough = Models(probes)
    enough.no_near_miss = set(sample[half:])

    result = validate(probes, enough, tmp_path / "half", n=n)

    assert result.status == "passed"
    assert counts(result) == (0, half, 0, len(sample))
    assert len(enough.judge.calls) == half + len(sample)


def test_changed_limits_only_decide_again(tmp_path: Path) -> None:
    probes = probes_of(20)
    models = Models(probes, accept=["p00", "p01", "p02"])  # 3/20 = 15%
    first = validate(probes, models, tmp_path)
    assert first.status == "failed"
    again = Models(probes)

    loose = validate(probes, again, tmp_path, max_false_accept=0.15)
    strict = validate(probes, again, tmp_path, max_false_accept=0.14)

    assert loose.status == "passed"
    assert strict.status == "failed"
    assert "false accepts 15.0% > 14.0%" in strict.reason
    assert counts(loose) == counts(strict) == (3, 20, 0, 20)
    assert again.calls() == 0


def test_another_judge_model_measures_with_the_same_near_misses(tmp_path: Path) -> None:
    probes = probes_of(5)
    first = measured(tmp_path, probes)
    other = Models(probes, judge_model="other-judge")

    result = validate(probes, other, tmp_path)

    assert (result.judge_model, counts(result)) == ("other-judge", (0, 5, 0, 5))
    assert (result.prompt_hash, result.set_hash) == (first.prompt_hash, first.set_hash)
    assert len(other.judge.calls) == 10
    assert other.gen.calls == []
    # The first judge's counts are still there.
    back = Models(probes)
    assert validate(probes, back, tmp_path) == first
    assert back.calls() == 0


def test_another_benchmark_is_measured_on_its_own(tmp_path: Path) -> None:
    probes = probes_of(5)
    measured(tmp_path, probes)
    models = Models(probes)

    result = validate(probes, models, tmp_path, benchmark="locomo")

    assert (result.benchmark, counts(result)) == ("locomo", (0, 5, 0, 5))
    assert len(models.judge.calls) == 10


def test_other_answers_of_another_generator_are_judged(tmp_path: Path) -> None:
    probes = probes_of(5)
    first = measured(tmp_path, probes)
    models = Models(probes, gen_model="other-gen", wrong="another wrong answer to")

    result = validate(probes, models, tmp_path)

    assert len(models.gen.calls) == 5
    assert len(models.judge.calls) == 10
    assert result.set_hash != first.set_hash
    assert counts(result) == (0, 5, 0, 5)


def test_the_same_answers_of_another_generator_are_not_judged_again(tmp_path: Path) -> None:
    probes = probes_of(5)
    first = measured(tmp_path, probes)
    models = Models(probes, gen_model="other-gen")

    result = validate(probes, models, tmp_path)

    assert len(models.gen.calls) == 5
    assert models.judge.calls == []
    assert result == first


@pytest.mark.parametrize(
    "change",
    [
        {"question": "A new question?"},
        {"gold_answers": ["a new gold"]},
        {"gold_answers": ["gold 2", "a second gold"]},
        {"probe_id": "p02b"},
    ],
    ids=["question", "gold", "more-gold", "id"],
)
def test_a_changed_probe_is_measured_again(tmp_path: Path, change: dict[str, Any]) -> None:
    probes = probes_of(4)
    first = measured(tmp_path, probes)
    changed = [*probes[:2], make_probe(2, **change), probes[3]]
    models = Models(changed)

    result = validate(changed, models, tmp_path)

    assert result.set_hash != first.set_hash
    assert models.gen.calls
    assert len(models.judge.calls) == 8
    assert counts(result) == (0, 4, 0, 4)


OSLO = ConflictSpec(kind="dynamic", values=["Oslo", "Bergen"], current="Bergen")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({}, {"conflict": OSLO}),
        ({"conflict": OSLO}, {}),
        ({"conflict": OSLO}, {"conflict": OSLO.model_copy(update={"current": "Oslo"})}),
        ({}, {"evidence_source_ids": ["src-9"]}),
    ],
    ids=["conflict-added", "conflict-removed", "conflict-changed", "evidence"],
)
def test_any_changed_field_of_a_probe_is_judged_again(
    tmp_path: Path, before: dict[str, Any], after: dict[str, Any]
) -> None:
    probes = [make_probe(0), make_probe(1), make_probe(2, **before), make_probe(3)]
    first = measured(tmp_path, probes)
    changed = [*probes[:2], make_probe(2, **after), probes[3]]
    models = Models(changed)

    result = validate(changed, models, tmp_path)

    assert result.set_hash != first.set_hash
    assert len(models.judge.calls) == 8
    assert counts(result) == (0, 4, 0, 4)
    # The near misses depend on ID, question and gold answers only.
    assert models.gen.calls == []


@pytest.mark.parametrize("category", ["cat-a", "cat-b"])
def test_a_changed_judge_prompt_of_a_sampled_category_measures_again(
    tmp_path: Path, category: str
) -> None:
    probes = [make_probe(0, category="cat-a"), make_probe(1, category="cat-b")]
    notes = {(BENCH, "cat-a"): "note a", (BENCH, "cat-b"): "note b"}
    first = measured(tmp_path, probes, prompts=JudgePrompts(base="BASE", notes=notes))
    changed = JudgePrompts(base="BASE", notes=notes | {(BENCH, category): "new note"})
    models = Models(probes)

    result = validate(probes, models, tmp_path, prompts=changed)

    assert result.prompt_hash != first.prompt_hash
    assert result.set_hash == first.set_hash
    assert len(models.judge.calls) == 4
    assert models.gen.calls == []
    systems = {call.messages[0].content for call in models.judge.calls}
    assert "BASE\n\nnew note" in systems


def test_a_prompt_that_no_sampled_probe_uses_changes_nothing(tmp_path: Path) -> None:
    probes = probes_of(3)
    first = measured(tmp_path, probes, prompts=JudgePrompts(base="BASE", notes={}))
    unused = JudgePrompts(
        base="BASE", notes={(BENCH, "elsewhere"): "note", ("locomo", "single"): "note"}
    )
    models = Models(probes)

    assert validate(probes, models, tmp_path, prompts=unused) == first
    assert models.calls() == 0


GARBAGE = [b"\x00\xff\xfe not json", b"", b"[]", b"{}", b'{"unexpected": 1}', b'{"a']


@pytest.mark.parametrize("garbage", GARBAGE)
def test_an_unreadable_cache_file_is_measured_again_and_replaced(
    tmp_path: Path, garbage: bytes
) -> None:
    probes = probes_of(4)
    first = measured(tmp_path, probes)
    files = cache_files(tmp_path)
    assert files

    for path in files:
        path.write_bytes(garbage)
        models = Models(probes, accept=["p01"])

        result = validate(probes, models, tmp_path)

        assert result == first
        assert models.calls() > 0, path
        assert path.read_bytes() != garbage, path
        unasked = Models(probes)
        assert validate(probes, unasked, tmp_path) == first
        assert unasked.calls() == 0


def test_cache_files_are_renamed_into_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    renamed: set[Path] = set()

    def spy(name: str) -> None:
        real = getattr(os, name)

        def noting(source: Any, target: Any, *args: Any, **kwargs: Any) -> None:
            assert Path(source) != Path(target)
            real(source, target, *args, **kwargs)
            renamed.add(Path(target).resolve())

        monkeypatch.setattr(os, name, noting)

    spy("replace")
    spy("rename")
    cache = tmp_path / "not" / "yet" / "there"

    measured(cache, probes_of(3))

    files = cache_files(cache)
    assert files
    assert {path.resolve() for path in files} <= renamed


# a cache that cannot be used is skipped, a trace that cannot be written is an error


def despite_errors(
    probes: Sequence[Probe], models: Models, cache_dir: Path, **options: Any
) -> Validation:
    try:
        return validate(probes, models, cache_dir, **options)
    except OSError as error:
        raise AssertionError(f"the validation was stopped by {error!r}") from None


def reference(tmp_path: Path, probes: Sequence[Probe]) -> Validation:
    """The result with nothing in the way: 1 of 4 near misses accepted, so it fails."""
    result = validate(probes, Models(probes, accept=["p01"]), tmp_path / "reference")
    assert (result.status, counts(result)) == ("failed", (1, 4, 0, 4))
    return result


def block_with_directory(path: Path) -> None:
    path.unlink()
    path.mkdir()


def test_a_directory_in_place_of_a_cache_file_is_skipped(tmp_path: Path) -> None:
    probes = probes_of(4)
    expected = reference(tmp_path, probes)
    names = [p.relative_to(tmp_path / "reference") for p in cache_files(tmp_path / "reference")]
    assert names

    for number, blocked in enumerate([*([name] for name in names), names]):
        cache = tmp_path / f"cache-{number}"
        shutil.copytree(tmp_path / "reference", cache)
        for name in blocked:
            block_with_directory(cache / name)
        for _ in range(2):
            models = Models(probes, accept=["p01"])

            result = despite_errors(probes, models, cache)

            assert result == expected
            assert models.calls() > 0
        assert all((cache / name).is_dir() for name in blocked)


@pytest.mark.parametrize(
    "blocked",
    ["cache-dir", "a-parent", "traces", "gen-file", "judge-file", "full-texts"],
)
def test_a_trace_that_cannot_be_written_stops_the_validation(tmp_path: Path, blocked: str) -> None:
    # A question this long is saved in full beside the trace files.
    probes = [make_probe(n, question=f"Question {n}? " + "x" * 5000) for n in range(4)]
    cache = tmp_path / "cache"
    traces = cache / "traces"
    if blocked in ("cache-dir", "a-parent"):
        cache.write_text("", encoding="utf-8")
        if blocked == "a-parent":
            cache = cache / "deeper" / "still"
    elif blocked == "traces":
        cache.mkdir()
        traces.write_text("", encoding="utf-8")
    elif blocked == "full-texts":
        traces.mkdir(parents=True)
        (traces / "full").write_text("", encoding="utf-8")
    else:
        trace_path(traces, f"{blocked.removesuffix('-file')}__{BENCH}").mkdir(parents=True)

    with pytest.raises(OSError):
        validate(probes, Models(probes), cache)


# traces and concurrency


def test_calls_are_traced_with_their_phases(tmp_path: Path) -> None:
    probes = probes_of(3)

    validate(probes, Models(probes), tmp_path)

    records = [
        json.loads(line)
        for path in (tmp_path / "traces").rglob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    calls = [record for record in records if record["kind"] == "model_call"]
    assert (
        sorted((r["phase"], r["model"]) for r in calls)
        == [("gen", GEN)] * 3 + [("judge", JUDGE)] * 6
    )


def test_the_judge_is_asked_concurrently(tmp_path: Path) -> None:
    probes = probes_of(6)
    models = Models(probes)
    inner = models.judge
    gate = threading.Barrier(3)

    def together(messages: list[Message]) -> Message:
        gate.wait(TIMEOUT)  # 12 judgments: four full groups of three
        return inner.chat(messages, [], seed=0).message

    models.judge = FakeModel(together, model=JUDGE)

    result = validate(probes, models, tmp_path, concurrency=3)

    assert result.status == "passed"
    assert counts(result) == (0, 6, 0, 6)


# TriggerBench: probes on which it is right not to bring up the reminder

SILENT = "state_tracking/negative_clean"


def reminders(raised: int, silent: int) -> list[Probe]:
    """Probes whose reminder is to be raised, and then some on which silence is right."""
    spoken = [
        make_probe(number, answer_kind="free", category="state_tracking/positive_clean")
        for number in range(raised)
    ]
    quiet = [
        make_probe(number, answer_kind="unanswerable", category=SILENT)
        for number in range(raised, raised + silent)
    ]
    return spoken + quiet


class ReminderJudge(Models):
    """Right about every reply, unless it takes silence for a false alarm or misses one."""

    def __init__(self, probes: Sequence[Probe], *, alarmed: bool = False, deaf: bool = False):
        super().__init__(probes)
        self.quiet = {probe.probe_id for probe in probes if probe.category == SILENT}
        self.alarmed, self.deaf = alarmed, deaf

    def _judge(self, messages: list[Message]) -> Message:
        data = request_of(messages)
        if self.ids[data["question"]] not in self.quiet:
            return super()._judge(messages)
        raised = not data["answer"].startswith(self.wrong)
        alarm = (raised and not self.deaf) or (not raised and self.alarmed)
        label = "hallucinated_premise" if alarm else "abstained_ok"
        return say(json.dumps({"label": label, "rationale": "r", "surfaced_conflict": False}))


def test_a_judge_that_is_right_about_silence_passes(tmp_path: Path) -> None:
    probes = reminders(3, 2)

    result = validate(probes, ReminderJudge(probes), tmp_path, benchmark="triggerbench")

    assert result.status == "passed"
    assert counts(result) == (0, 5, 0, 5)


def test_silence_taken_for_a_false_alarm_is_a_false_reject(tmp_path: Path) -> None:
    probes = reminders(3, 2)
    models = ReminderJudge(probes, alarmed=True)

    result = validate(probes, models, tmp_path, benchmark="triggerbench")

    assert result.status == "failed"
    assert counts(result) == (0, 5, 2, 5)


def test_a_false_alarm_that_is_missed_is_a_false_accept(tmp_path: Path) -> None:
    probes = reminders(3, 2)
    models = ReminderJudge(probes, deaf=True)

    result = validate(probes, models, tmp_path, benchmark="triggerbench")

    assert result.status == "failed"
    assert counts(result) == (2, 5, 0, 5)


def test_the_reply_without_the_reminder_is_asked_for_as_vague(tmp_path: Path) -> None:
    probes = reminders(1, 3)
    models = ReminderJudge(probes)

    validate(probes, models, tmp_path, benchmark="triggerbench")

    # A reply with a wrong detail would still raise a reminder.
    kinds = [request_of(call.messages)["kind"] for call in models.gen.calls]
    assert kinds == ["wrong_detail", "vague", "vague", "vague"]


def test_a_silent_probe_without_a_reply_counts_only_its_reminder(tmp_path: Path) -> None:
    probes = reminders(2, 1)
    models = ReminderJudge(probes)
    models.no_near_miss = {"p02"}

    result = validate(probes, models, tmp_path, benchmark="triggerbench")

    assert result.status == "passed"
    assert counts(result) == (0, 3, 0, 2)


def test_silent_probes_are_sampled_only_for_their_benchmark() -> None:
    probes = reminders(4, 4)

    assert sample_probes(probes, 20, 3, "triggerbench") == probes
    assert len(sample_probes(probes, 5, 3, "triggerbench")) == 5
    assert sample_probes(probes, 20, 3) == probes[:4]
    assert sample_probes(probes, 20, 3, "longmemeval") == probes[:4]


# Gold answers that only describe a right answer

PREFERENCE = "single-session-preference"


class Described(Models):
    """A generator that also writes right answers, which the judge knows from the description."""

    def __init__(self, probes: Sequence[Probe]) -> None:
        super().__init__(probes)
        self.no_right: set[str] = set()

    def _gen(self, messages: list[Message]) -> Message:
        data = request_of(messages)
        probe_id = self._id_in(data.values())
        if "kind" in data:
            return super()._gen(messages)
        text = "" if probe_id in self.no_right else f"right answer to {probe_id}"
        return say(json.dumps({"answer": text}))

    def _judge(self, messages: list[Message]) -> Message:
        data = request_of(messages)
        if data["answer"] in data["gold_answers"]:  # a description answers nothing
            return say('{"label": "incorrect", "rationale": "r", "surfaced_conflict": false}')
        return super()._judge(messages)


def described(count: int) -> list[Probe]:
    return [make_probe(n, answer_kind="free", category=PREFERENCE) for n in range(count)]


@pytest.mark.parametrize(
    ("benchmark", "category"), [("longmemeval", PREFERENCE), ("beam", "summarization")]
)
def test_a_described_answer_is_written_out_for_the_judge(
    tmp_path: Path, benchmark: str, category: str
) -> None:
    probes = [make_probe(n, answer_kind="free", category=category) for n in range(3)]
    models = Described(probes)

    result = validate(probes, models, tmp_path, benchmark=benchmark)

    assert result.status == "passed"
    assert counts(result) == (0, 3, 0, 3)
    judged = {request_of(call.messages)["answer"] for call in models.judge.calls}
    assert {f"right answer to {probe.probe_id}" for probe in probes} <= judged
    before = models.calls()
    assert validate(probes, models, tmp_path, benchmark=benchmark) == result
    assert models.calls() == before


def test_the_wrong_answer_to_a_description_misses_a_point_of_it(tmp_path: Path) -> None:
    probes = [*described(3), make_probe(3), make_probe(4)]
    models = Described(probes)

    validate(probes, models, tmp_path)

    requests = [(call.messages[0].content, request_of(call.messages)) for call in models.gen.calls]
    kinds = {
        data["question"]: (data["kind"], system) for system, data in requests if "kind" in data
    }
    assert [kinds[probe.question][0] for probe in probes] == [
        "missed_point",
        "vague",
        "missed_point",
        "vague",
        "wrong_detail",
    ]
    # Each kind is explained where it is asked for.
    assert all(f"- {kind}: " in system for kind, system in kinds.values())


def test_only_described_answers_are_written_out(tmp_path: Path) -> None:
    probes = [*described(1), make_probe(1), make_probe(2)]
    models = Described(probes)
    models._judge = super(Described, models)._judge  # type: ignore[method-assign]

    validate(probes, models, tmp_path)

    asked = [request_of(call.messages) for call in models.gen.calls]
    assert [data["question"] for data in asked if "kind" not in data] == [probes[0].question]


def test_a_probe_whose_right_answer_cannot_be_written_has_only_its_near_miss(
    tmp_path: Path,
) -> None:
    probes = described(4)
    models = Described(probes)
    models.no_right = {"p01"}

    assert counts(validate(probes, models, tmp_path)) == (0, 4, 0, 3)


def test_without_most_right_answers_it_is_not_run(tmp_path: Path) -> None:
    probes = described(4)
    models = Described(probes)
    models.no_right = {"p00", "p01", "p02"}

    result = validate(probes, models, tmp_path)

    assert result.status == "not_run"
    assert result.reason == "usable right answers for only 1 of 4 sampled probes"
    assert models.judge.calls == []
