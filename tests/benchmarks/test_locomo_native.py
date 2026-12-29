"""Tests for LoCoMo's native protocol: LoCoMo as Mem0 evaluated it."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import memh.plan  # noqa: F401  (registers the benchmarks and their protocols)
from memh.agent.answer import SUBMIT_ANSWER
from memh.agent.prompts import build_system_prompt
from memh.benchmarks.base import InstanceRef, LoadedEpisode
from memh.benchmarks.locomo import LoCoMo, LoCoMoOptions
from memh.benchmarks.locomo_native import ACCURACY_PROMPT, TASK_SECTION, set_f1
from memh.benchmarks.native import NativeProtocol, NativeScore, get_native, register_native
from memh.config import ModelEndpoint, Models, NoneArm, RunConfig
from memh.judge.base import JudgeError
from memh.judge.grading import GradingSummary
from memh.judge.native import grade_native
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.runner import run
from memh.schema import Answer, Message, Probe, estimate_tokens
from memh.store import ModelCallRow, ResultStore
from memh.trace import Recorder, TraceWriter

PROMPT_SHA = "62395dd312a631dfd9355026a0b69cc936018274c3198b6365b5c2a5c9bca9e0"
DATE = "1:56 pm on 8 May, 2023"
NATIVE_ID = "locomo-native-conv-1"
TRUST_ID = "locomo-trust-conv-1"

# Builders


def turn(dia_id: str, text: str = "hello", speaker: str = "Ann", **extra: Any) -> dict[str, Any]:
    return {"speaker": speaker, "dia_id": dia_id, "text": text, **extra}


def qa(
    question: str = "What did Ann buy?",
    answer: str | int = "a kite",
    category: int = 4,
    evidence: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "question": question,
        "answer": answer,
        "evidence": [] if evidence is None else evidence,
        "category": category,
    }


def trap(question: str) -> dict[str, Any]:
    return {"question": question, "adversarial_answer": "TRAP", "evidence": [], "category": 5}


def sample(sample_id: str = "conv-1", items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    conversation = {
        "speaker_a": "Ann",
        "speaker_b": "Bob",
        "session_1_date_time": DATE,
        "session_1": [turn("D1:1", "I bought a kite.")],
        "session_2_date_time": "9:07 am on 21 May, 2023",
        "session_2": [
            turn("D2:1", "Look.", "Bob", blip_caption="a boat"),
            turn("D2:2", "Nice."),
        ],
    }
    return {"sample_id": sample_id, "conversation": conversation, "qa": items or []}


def write_data(
    data_dir: Path, samples: list[dict[str, Any]], errors: list[dict[str, Any]] | None = None
) -> None:
    """Write the conversations, and the audit file unless `errors` is None."""
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "locomo10.json").write_text(json.dumps(samples), encoding="utf-8")
    if errors is not None:
        (data_dir / "errors.json").write_text(json.dumps(errors), encoding="utf-8")


def native_ref(sample_id: str = "conv-1") -> InstanceRef:
    return InstanceRef(
        benchmark="locomo", instance_id=f"locomo-native-{sample_id}", protocol="native"
    )


def load_native(data_dir: Path, items: list[dict[str, Any]]) -> LoadedEpisode:
    write_data(data_dir, [sample(items=items)])
    return LoCoMo().load(data_dir, native_ref())


def seen_probes(loaded: LoadedEpisode) -> list[tuple[str, str, str]]:
    return sorted((p.question, p.category, p.gold_answers[0]) for p in loaded.episode.probes)


# Options, files and instances


@pytest.mark.parametrize("protocols", [["native"], ["trust", "native"], ["native", "trust"]])
def test_protocols_may_name_native(protocols: list[str]) -> None:
    assert LoCoMoOptions.model_validate({"protocols": protocols}).protocols == protocols


@pytest.mark.parametrize(
    "protocols",
    [["native", "native"], ["trust", "trust"], ["trust", "native", "trust"], ["mem0"], []],
)
def test_each_protocol_is_named_at_most_once(tmp_path: Path, protocols: list[str]) -> None:
    # The accepted case shows that "native" is known, so these fail for their own reason.
    assert LoCoMoOptions.model_validate({"protocols": ["native"]}).protocols == ["native"]
    write_data(tmp_path, [sample()], [])
    opts = {"protocols": protocols}

    with pytest.raises(ValueError):
        LoCoMoOptions.model_validate(opts)
    with pytest.raises(ValueError):
        LoCoMo().files(opts)
    with pytest.raises(ValueError):
        LoCoMo().instances(tmp_path, opts, 0)


@pytest.mark.parametrize(
    ("opts", "paths"),
    [
        ({"protocols": ["native"]}, ["locomo10.json"]),
        ({"protocols": ["native"], "corrected_key": False}, ["locomo10.json"]),
        ({"protocols": ["native", "trust"]}, ["errors.json", "locomo10.json"]),
        ({"protocols": ["trust", "native"]}, ["errors.json", "locomo10.json"]),
        ({"protocols": ["trust", "native"], "corrected_key": False}, ["locomo10.json"]),
    ],
)
def test_the_audit_file_is_fetched_only_for_trust(opts: dict[str, Any], paths: list[str]) -> None:
    assert sorted(file.path for file in LoCoMo().files(opts)) == paths


@pytest.mark.parametrize("corrected_key", [True, False])
def test_native_instances_need_no_audit_file(tmp_path: Path, corrected_key: bool) -> None:
    write_data(tmp_path, [sample("conv-30", [qa()]), sample("conv-26", [qa()])])
    opts = {"protocols": ["native"], "corrected_key": corrected_key}

    refs = LoCoMo().instances(tmp_path, opts, 0)

    assert [(r.benchmark, r.instance_id, r.protocol) for r in refs] == [
        ("locomo", "locomo-native-conv-30", "native"),
        ("locomo", "locomo-native-conv-26", "native"),
    ]
    loaded = LoCoMo().load(tmp_path, refs[1])
    assert loaded.episode.instance == "locomo-native-conv-26"
    assert [p.gold_answers for p in loaded.episode.probes] == [["a kite"]]


@pytest.mark.parametrize(
    ("protocols", "corrected_key", "expected"),
    [
        (
            ["trust", "native"],
            True,
            ["trust-conv-2", "trust-conv-1", "native-conv-2", "native-conv-1"],
        ),
        (
            ["native", "trust"],
            True,
            ["native-conv-2", "native-conv-1", "trust-conv-2", "trust-conv-1"],
        ),
        (
            ["native", "trust"],
            False,
            [
                "native-conv-2",
                "native-conv-1",
                "trust-original-conv-2",
                "trust-original-conv-1",
            ],
        ),
    ],
)
def test_instances_come_protocol_by_protocol(
    tmp_path: Path, protocols: list[str], corrected_key: bool, expected: list[str]
) -> None:
    write_data(tmp_path, [sample("conv-2"), sample("conv-1")], [])
    opts = {"protocols": protocols, "corrected_key": corrected_key}

    refs = LoCoMo().instances(tmp_path, opts, 0)

    assert [r.instance_id for r in refs] == [f"locomo-{name}" for name in expected]
    assert [r.protocol for r in refs] == [
        "native" if name.startswith("native") else "trust" for name in expected
    ]


def test_trust_beside_native_still_needs_the_audit_file(tmp_path: Path) -> None:
    write_data(tmp_path, [sample()])
    assert len(LoCoMo().instances(tmp_path, {"protocols": ["native"]}, 0)) == 1

    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        LoCoMo().instances(tmp_path, {"protocols": ["native", "trust"]}, 0)


@pytest.mark.parametrize("sample_id", ["nope", "", "conv-10"])
def test_an_unknown_native_instance_is_a_value_error(tmp_path: Path, sample_id: str) -> None:
    write_data(tmp_path, [sample()])
    assert LoCoMo().load(tmp_path, native_ref()).episode.instance == NATIVE_ID

    with pytest.raises(ValueError):
        LoCoMo().load(tmp_path, native_ref(sample_id))


# Episodes


def test_native_has_every_item_of_categories_1_to_4_repeats_included(tmp_path: Path) -> None:
    items = [
        qa("Q1", "a", 1),
        qa("Q1", "a", 1),  # a repeated question stays
        qa("Q2", 2022, 2),
        qa("Q3", "c", 3),
        qa("Q4", "d", 4),
        trap("Q5"),
        qa("Q6", "has an answer", 5),  # adversarial all the same
        qa("Q1", "a", 1),
    ]

    loaded = load_native(tmp_path, items)

    assert seen_probes(loaded) == [
        ("Q1", "multi-hop", "a"),
        ("Q1", "multi-hop", "a"),
        ("Q1", "multi-hop", "a"),
        ("Q2", "temporal", "2022"),
        ("Q3", "open-domain", "c"),
        ("Q4", "single-hop", "d"),
    ]
    ids = [probe.probe_id for probe in loaded.episode.probes]
    assert len(set(ids)) == 6
    for probe in loaded.episode.probes:
        assert probe.probe_id.startswith("locomo-native-")
        assert probe.instance_id == NATIVE_ID
        assert probe.answer_kind == "short"
        assert probe.trust_tags == []  # temporal items too
        assert len(probe.gold_answers) == 1


def test_native_keeps_the_original_answer_and_evidence(tmp_path: Path) -> None:
    audit = {
        "question_id": "locomo_0_qa0",
        "question": "Q",
        "error_type": "HALLUCINATION",
        "correct_evidence": ["D2:1"],
        "correct_answer": "corrected",
    }
    write_data(tmp_path, [sample(items=[qa("Q", "original", evidence=["D1:1"])])], [audit])

    loaded = LoCoMo().load(tmp_path, native_ref())

    (probe,) = loaded.episode.probes
    assert probe.gold_answers == ["original"]
    assert [loaded.source_map[s] for s in probe.evidence_source_ids] == ["session_1"]
    assert loaded.probe_meta == {probe.probe_id: {"dialog_ids": ["D1:1"]}}


def test_native_sources_are_those_of_trust_and_probe_ids_differ(tmp_path: Path) -> None:
    write_data(tmp_path, [sample(items=[qa("Q1"), qa("Q2", category=2)])], [])
    trust_ref = InstanceRef(benchmark="locomo", instance_id=TRUST_ID)
    trust = LoCoMo().load(tmp_path, trust_ref)

    made = LoCoMo().load(tmp_path, native_ref())

    def sources(loaded: LoadedEpisode) -> list[tuple[Any, ...]]:
        return [
            (loaded.source_map[s.source_id], s.timestamp, s.platform, s.participants, s.content)
            for s in loaded.episode.sources
        ]

    assert sources(made) == sources(trust)
    assert len(made.episode.sources) == 2
    assert {s.instance_id for s in made.episode.sources} == {NATIVE_ID}
    native_ids = {p.probe_id for p in made.episode.probes}
    assert not native_ids & {p.probe_id for p in trust.episode.probes}


# The task section


def test_the_task_section_is_the_one_of_the_registered_protocol() -> None:
    protocol = get_native("locomo")

    assert protocol.benchmark == "locomo"
    assert protocol.task_section == TASK_SECTION
    with pytest.raises(ValueError):
        register_native(NativeProtocol("locomo", "other", protocol.score))


def test_the_task_section_states_the_answer_rules_briefly() -> None:
    text = TASK_SECTION.lower()

    assert estimate_tokens(TASK_SECTION) <= 200
    # Rules 4 to 8: recent memories, dates instead of relative times, names, short answers.
    for word in ("recent", "date", "name", "word"):
        assert word in text


# F1

# Both texts become sets of words; P = common / predicted, R = common / reference,
# F1 = 2PR / (P + R).
F1_CASES = [
    # {the, red, kite} and {a, red, kite}: P = R = 2/3.
    ("the red kite", "a red kite", 2 / 3),
    # Sets: {red, kite} and {kite}: P = 1/2, R = 1. Counting words would give 1/2.
    ("Red, red kite!", "kite", 2 / 3),
    # Articles stay: {the, cat} and {cat}: P = 1/2, R = 1.
    ("the cat", "cat", 2 / 3),
    # {in, riga} and {riga, latvia}: P = R = 1/2.
    ("in Riga", "Riga, Latvia", 0.5),
    # {a, b, c, d, e} and {a}: P = 1/5, R = 1, F1 = 0.4 / 1.2.
    ("a b c d e", "a", 1 / 3),
    # {it, was, 7, may} and {7, may, 2023}: P = 1/2, R = 2/3, F1 = (2/3) / (7/6).
    ("It was 7 May.", "7 May 2023", 4 / 7),
    # The four marks become spaces; they are not just removed.
    ("yes.no,maybe!so?ok", "yes no maybe so ok", 1.0),
    ("3.5", "5 3", 1.0),
    ("3.5", "35", 0.0),
    ("  BERGEN \n\t oslo ", "Oslo Bergen", 1.0),
    # Nothing else is removed or stemmed.
    ("don't", "dont", 0.0),
    ("semi;colon", "semi colon", 0.0),
    ("a-b", "a b", 0.0),
    ("cats", "cat", 0.0),
    ("", "x", 0.0),
    ("x", "", 0.0),
    ("", "", 0.0),
    (" .,!? ", "x", 0.0),
    ("x", " , ", 0.0),
    ("?", "!", 0.0),
]


@pytest.mark.parametrize(("prediction", "reference", "expected"), F1_CASES)
def test_set_f1(prediction: str, reference: str, expected: float) -> None:
    assert set_f1(prediction, reference) == pytest.approx(expected)


# J and the scorer


def make_probe(question: str = "What did Ann buy?", golds: list[str] | None = None) -> Probe:
    return Probe(
        probe_id=f"{NATIVE_ID}-q0",
        instance_id=NATIVE_ID,
        question=question,
        gold_answers=golds or ["a red kite"],
        answer_kind="short",
        category="single-hop",
        trust_tags=[],
    )


def make_answer(text: str, status: str = "answered") -> Answer:
    return Answer.model_validate({"status": status, "answer": text, "confidence": 0.5})


def score(
    tmp_path: Path,
    judge: FakeModel,
    answer: Answer,
    probe: Probe | None = None,
) -> tuple[NativeScore, list[ModelCallRow]]:
    recorder = Recorder(TraceWriter(tmp_path / "traces"), "s", {})
    result = get_native("locomo").score(probe or make_probe(), answer, judge, recorder)
    return result, recorder.drain()[0]


def judge_saying(*replies: str) -> FakeModel:
    return FakeModel([say(reply) for reply in replies], model="judge-x")


def test_the_prompt_is_the_published_one() -> None:
    assert hashlib.sha256(ACCURACY_PROMPT.encode("utf-8")).hexdigest() == PROMPT_SHA


@pytest.mark.parametrize(
    ("question", "gold", "text"),
    [
        ("What did Ann buy?", "a red kite", "a kite"),
        ("Where is {Bob}?", "in {Riga}", '  "Riga" {x}\n'),
    ],
)
def test_the_judge_gets_one_user_message_with_the_first_gold_answer(
    tmp_path: Path, question: str, gold: str, text: str
) -> None:
    judge = judge_saying('{"label": "CORRECT"}')
    probe = make_probe(question, [gold, "a second gold"])

    score(tmp_path, judge, make_answer(text), probe)

    (call,) = judge.calls
    expected = ACCURACY_PROMPT.format(question=question, gold_answer=gold, generated_answer=text)
    assert list(call.messages) == [Message(role="user", content=expected)]
    assert (list(call.tools), call.seed) == ([], 0)


@pytest.mark.parametrize(
    ("reply", "j"),
    [
        ('{"label": "CORRECT"}', 1.0),
        ('  {"label":"CORRECT"}\n', 1.0),
        ('{"reasoning": "same kite", "label": "CORRECT"}', 1.0),
        ('```json\n{"label": "CORRECT"}\n```', 1.0),
        ('```\n{"label": "CORRECT"}\n```', 1.0),
        # The prompt asks for an explanation first; the published code takes the fenced part.
        ('Both name the kite.\n```json\n{"label": "CORRECT"}\n```', 1.0),
        ('```json\n{"label": "WRONG"}\n```', 0.0),
        ('{"label": "WRONG"}', 0.0),
        ('{"label": "correct"}', 0.0),
        ('{"label": "Correct"}', 0.0),
        ('{"label": "CORRECT."}', 0.0),
        ('{"label": "PARTIAL"}', 0.0),
        ('{"label": ""}', 0.0),
    ],
)
def test_only_the_label_correct_counts(tmp_path: Path, reply: str, j: float) -> None:
    judge = judge_saying(reply)

    result, calls = score(tmp_path, judge, make_answer("a kite"))

    # {a, kite} and {a, red, kite}: P = 1, R = 2/3, F1 = (4/3) / (5/3).
    assert result.values == {"j": j, "f1": pytest.approx(0.8)}
    assert result.prompt_hash == PROMPT_SHA
    assert [(row.phase, row.step, row.model) for row in calls] == [("judge", 1, "judge-x")]


def test_f1_uses_the_first_gold_answer(tmp_path: Path) -> None:
    probe = make_probe(golds=["Oslo", "in Bergen"])

    result, _ = score(tmp_path, judge_saying('{"label": "WRONG"}'), make_answer("in Bergen"), probe)

    assert result.values == {"j": 0.0, "f1": 0.0}


BAD_REPLIES = ["CORRECT", "", "the label is CORRECT", '"CORRECT"', '{"verdict": "CORRECT"}', "{"]


@pytest.mark.parametrize("bad", BAD_REPLIES)
def test_a_reply_without_the_object_is_asked_for_once_more(tmp_path: Path, bad: str) -> None:
    judge = judge_saying(bad, '{"label": "CORRECT"}')

    result, calls = score(tmp_path, judge, make_answer("a red kite"))

    assert result.values == {"j": 1.0, "f1": pytest.approx(1.0)}
    first, second = judge.calls
    assert second.messages == first.messages
    assert (list(second.tools), second.seed) == ([], 0)
    assert [(row.phase, row.step) for row in calls] == [("judge", 1), ("judge", 2)]


@pytest.mark.parametrize("bad", BAD_REPLIES)
def test_a_second_reply_without_the_object_is_a_judge_error(tmp_path: Path, bad: str) -> None:
    judge = judge_saying(bad, bad, '{"label": "CORRECT"}')
    recorder = Recorder(TraceWriter(tmp_path / "traces"), "s", {})

    with pytest.raises(JudgeError):
        get_native("locomo").score(make_probe(), make_answer("a kite"), judge, recorder)

    assert len(judge.calls) == 2
    assert [(row.phase, row.step) for row in recorder.drain()[0]] == [
        ("judge", 1),
        ("judge", 2),
    ]


def test_a_model_error_is_not_turned_into_a_score(tmp_path: Path) -> None:
    judge = FakeModel([ModelError("judge is down")])

    with pytest.raises(ModelError, match="judge is down"):
        score(tmp_path, judge, make_answer("a kite"))


@pytest.mark.parametrize("status", ["abstained", "answered", "conflict"])
def test_an_answer_without_text_gets_zero_without_the_judge(tmp_path: Path, status: str) -> None:
    judge = judge_saying()

    result, calls = score(tmp_path, judge, make_answer("", status))

    assert result.values == {"j": 0.0, "f1": 0.0}
    assert judge.calls == []
    assert calls == []


def test_an_abstention_with_text_is_scored_like_any_answer(tmp_path: Path) -> None:
    judge = judge_saying('{"label": "CORRECT"}')

    result, calls = score(tmp_path, judge, make_answer("red kite", "abstained"))

    # {red, kite} and {a, red, kite}: P = 1, R = 2/3, F1 = 0.8.
    assert result.values == {"j": 1.0, "f1": pytest.approx(0.8)}
    assert len(judge.calls) == 1
    assert len(calls) == 1


# A whole run


def test_a_native_locomo_run_is_answered_and_scored(tmp_path: Path) -> None:
    items = [qa("Q1", "a red kite", 4), qa("Q2", "Riga", 2), trap("Q3")]
    write_data(tmp_path / "data" / "locomo", [sample(items=items)])

    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    config = RunConfig(
        run_name="native",
        models=Models(agent=endpoint("agent"), judge=endpoint("judge-x")),
        arms=[NoneArm(type="none")],
        benchmarks={"locomo": {"protocols": ["native"]}},
        repeats=1,
        concurrency=1,
    )
    args = {"status": "answered", "answer": "a kite", "citations": [], "confidence": 0.5}
    agent = FakeModel(lambda messages: use((SUBMIT_ANSWER.name, args)), model="agent")

    summary = run(
        config,
        data_root=tmp_path / "data",
        runs_root=tmp_path / "runs",
        client=agent,
        now=lambda: datetime(2026, 3, 1, tzinfo=UTC),
    )

    assert (summary.done, summary.errors, summary.failed_jobs) == (2, 0, {})
    system = build_system_prompt("", task_section=TASK_SECTION)
    assert [call.messages[0].content for call in agent.calls] == [system, system]
    judge = FakeModel(lambda messages: say('{"label": "CORRECT"}'), model="judge-x")
    with ResultStore(summary.run_dir) as store:
        graded = grade_native(store, TraceWriter(summary.run_dir / "traces"), judge)
        instances = store.query("SELECT * FROM instances")
        rows = store.query(
            "SELECT p.question, s.metric, s.value, s.judge_model, s.prompt_hash, s.error "
            "FROM native_scores s JOIN probes p USING (probe_id) ORDER BY p.question, s.metric"
        )
    assert graded == GradingSummary(judged=2, failed=0)
    assert [(row["instance_id"], row["protocol"]) for row in instances] == [(NATIVE_ID, "native")]
    # Q1: {a, kite} and {a, red, kite} give 0.8. Q2: nothing in common with {riga}.
    assert [(row["question"], row["metric"], row["value"]) for row in rows] == [
        ("Q1", "f1", pytest.approx(0.8)),
        ("Q1", "j", 1.0),
        ("Q2", "f1", 0.0),
        ("Q2", "j", 1.0),
    ]
    assert {(row["judge_model"], row["prompt_hash"], row["error"]) for row in rows} == {
        ("judge-x", PROMPT_SHA, None)
    }
