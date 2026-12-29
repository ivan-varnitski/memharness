"""Tests for LongMemEval's native protocol: accuracy by the authors' judge prompts."""

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import memh.plan  # noqa: F401  (registers the benchmarks and their protocols)
from memh.agent.answer import SUBMIT_ANSWER
from memh.agent.prompts import build_system_prompt
from memh.benchmarks.longmemeval import LongMemEval
from memh.benchmarks.longmemeval_native import PROMPTS, TASK_SECTION, judge_prompt
from memh.benchmarks.native import NativeProtocol, NativeScore, get_native, register_native
from memh.config import ModelEndpoint, Models, NoneArm, RunConfig, arm_name
from memh.judge.base import JudgeError
from memh.judge.grading import GradingSummary
from memh.judge.native import grade_native
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say, use
from memh.runner import run
from memh.schema import Answer, Message, Probe
from memh.scoring import retrieval
from memh.store import ModelCallRow, ResultStore
from memh.trace import Recorder, TraceWriter

# The SHA-256 of each published prompt, from evaluate_qa.py of LongMemEval.
SHA = {
    "abstention": "5c0b365a1e1d06db36377c735432b56e122ca3c428f89faf61d43a0d5a7e050b",
    "default": "fba020ba3d57982efdc9a937c1c01f897b789a608c7f88e60244121f6505e5bc",
    "knowledge-update": "183a9b3a6197ec620940f610cdc1207201ec98c1113dd633ea685cfc322fafac",
    "single-session-preference": "741ee3bcbea7ff5e8ed359acef61d2f8ded3de021bbcff6ee13de455f2e2aa9b",
    "temporal-reasoning": "8d33a5fdd83afeeb4592454a965eab43d1fcb2dedc042d1d3892f4254be6c273",
}
SECTION = (
    "The memory holds earlier chats between you and the user. "
    "Answer the question from the relevant ones."
)
PREFIX = "Current date: 2023/05/30 (Tue) 04:48\n\n"
INSTANCE = "longmemeval-native-M-q1"

# category, answer_kind, the prompt that is used
ROUTES = [
    ("single-session-user", "free", "default"),
    ("single-session-assistant", "free", "default"),
    ("multi-session", "free", "default"),
    ("temporal-reasoning", "free", "temporal-reasoning"),
    ("knowledge-update", "free", "knowledge-update"),
    ("single-session-preference", "free", "single-session-preference"),
    ("single-session-user", "unanswerable", "abstention"),
    ("single-session-assistant", "unanswerable", "abstention"),
    ("multi-session", "unanswerable", "abstention"),
    ("temporal-reasoning", "unanswerable", "abstention"),
    ("knowledge-update", "unanswerable", "abstention"),
    ("single-session-preference", "unanswerable", "abstention"),
]


def make_probe(
    category: str = "single-session-user",
    answer_kind: str = "free",
    question: str = "What did I buy?",
    golds: list[str] | None = None,
) -> Probe:
    """A native probe as the adapter makes it, with the date in front of the question."""
    return Probe.model_validate(
        {
            "probe_id": INSTANCE,
            "instance_id": INSTANCE,
            "question": PREFIX + question,
            "gold_answers": golds or ["a red kite"],
            "answer_kind": answer_kind,
            "category": category,
            "trust_tags": [],
        }
    )


def make_answer(text: str, status: str = "answered") -> Answer:
    return Answer.model_validate({"status": status, "answer": text, "confidence": 0.5})


def judge_saying(*replies: str) -> FakeModel:
    return FakeModel([say(reply) for reply in replies], model="judge-x")


def score(
    tmp_path: Path, judge: FakeModel, answer: Answer, probe: Probe | None = None
) -> tuple[NativeScore, list[ModelCallRow]]:
    recorder = Recorder(TraceWriter(tmp_path / "traces"), "s", {})
    result = get_native("longmemeval").score(probe or make_probe(), answer, judge, recorder)
    return result, recorder.drain()[0]


# Prompts and task section


def test_there_are_exactly_the_five_prompts() -> None:
    assert sorted(PROMPTS) == sorted(SHA)


@pytest.mark.parametrize("name", sorted(SHA))
def test_each_prompt_is_the_published_one(name: str) -> None:
    assert hashlib.sha256(PROMPTS[name].encode("utf-8")).hexdigest() == SHA[name]


def test_the_task_section_is_the_one_of_the_registered_protocol() -> None:
    assert TASK_SECTION == SECTION
    protocol = get_native("longmemeval")

    assert protocol.benchmark == "longmemeval"
    assert protocol.task_section == SECTION
    with pytest.raises(ValueError):
        register_native(NativeProtocol("longmemeval", "other", protocol.score))


# The filled prompt


@pytest.mark.parametrize(("category", "answer_kind", "name"), ROUTES)
def test_judge_prompt_fills_the_prompt_of_the_type(
    category: str, answer_kind: str, name: str
) -> None:
    probe = make_probe(category, answer_kind, "Where is the kite?", ["in Riga", "second gold"])

    filled = judge_prompt(probe, "In the attic.")

    assert filled == PROMPTS[name].format("Where is the kite?", "in Riga", "In the attic.")
    assert "Current date" not in filled
    assert "second gold" not in filled


@pytest.mark.parametrize(
    ("question", "gold", "text"),
    [
        ("Where is {Bob}?", "in {Riga} {0}", '  "Riga" {} {x}\n'),
        ("{} {0} {question}", "}{", "{1}"),
        # Only what the adapter put in front is taken off.
        ("First part.\n\nSecond part?", "a\n\nb", "c\n\nd"),
        ("Current date: is that printed?\n\nWhy?", "gold", "answer"),
    ],
)
def test_the_texts_are_filled_in_as_they_are(question: str, gold: str, text: str) -> None:
    probe = make_probe(question=question, golds=[gold])

    assert judge_prompt(probe, text) == PROMPTS["default"].format(question, gold, text)


@pytest.mark.parametrize(
    "category", ["multi-hop", "single-session", "Temporal-Reasoning", "knowledge_update"]
)
def test_an_unknown_category_is_a_value_error_that_names_it(tmp_path: Path, category: str) -> None:
    probe = make_probe(category)
    judge = judge_saying("yes")

    with pytest.raises(ValueError, match=re.escape(category)):
        judge_prompt(probe, "a kite")
    with pytest.raises(ValueError, match=re.escape(category)):
        score(tmp_path, judge, make_answer("a kite"), probe)

    assert judge.calls == []


# The scorer


@pytest.mark.parametrize(("category", "answer_kind", "name"), ROUTES)
def test_the_judge_gets_one_user_message_with_the_prompt_of_the_type(
    tmp_path: Path, category: str, answer_kind: str, name: str
) -> None:
    probe = make_probe(category, answer_kind, "Which {one}?", ["the {first}", "the second"])
    judge = judge_saying("yes")

    result, calls = score(tmp_path, judge, make_answer(" that {one}\n"), probe)

    assert len(judge.calls) == 1
    (call,) = judge.calls
    content = PROMPTS[name].format("Which {one}?", "the {first}", " that {one}\n")
    assert list(call.messages) == [Message(role="user", content=content)]
    assert (list(call.tools), call.seed, call.max_tokens) == ([], 0, None)
    assert result.values == {"accuracy": 1.0}
    assert result.prompt_hash == SHA[name]
    assert [(row.phase, row.step, row.model) for row in calls] == [("judge", 1, "judge-x")]


@pytest.mark.parametrize(
    ("reply", "accuracy"),
    [
        ("Yes.", 1.0),
        ("yes", 1.0),
        ("YES, it does.", 1.0),
        ("no", 0.0),
        ("No.", 0.0),
        ("It is correct.", 0.0),
        # The published rule is a substring check.
        ("The eyes have it", 1.0),
        ("Yesterday", 1.0),
        ("ye s", 0.0),
        ("ye\ns", 0.0),
        ("No. Yes.", 1.0),
        # The 10th word counts, the 11th does not.
        ("a b c d e f g h i yes", 1.0),
        ("a b c d e f g h i j yes", 0.0),
        ("a b c d e f g h i eyes k", 1.0),
        # Words are split at any white space, and a run of it separates only once.
        ("a\nb\nc\nd\ne\nf\ng\nh\ni\nj\nyes", 0.0),
        ("a\tb\tc\td\te\tf\tg\th\ti\tj\tyes", 0.0),
        ("  a  b  c  d  e  f  g  h  i  yes", 1.0),
        ("a\n\nb\n\nc\n\nd\n\ne\n\nf\n\ng\n\nh\n\ni\n\nyes", 1.0),
    ],
)
def test_only_yes_in_the_first_ten_words_counts(
    tmp_path: Path, reply: str, accuracy: float
) -> None:
    judge = judge_saying(reply)

    result, calls = score(tmp_path, judge, make_answer("a kite"))

    assert result.values == {"accuracy": accuracy}
    assert result.prompt_hash == SHA["default"]
    assert len(judge.calls) == 1
    assert len(calls) == 1


@pytest.mark.parametrize("blank", ["", "  \n\t "])
@pytest.mark.parametrize(("reply", "accuracy"), [("yes", 1.0), ("no", 0.0)])
def test_a_blank_reply_is_asked_for_once_more(
    tmp_path: Path, blank: str, reply: str, accuracy: float
) -> None:
    judge = judge_saying(blank, reply)

    result, calls = score(tmp_path, judge, make_answer("a kite"))

    assert result.values == {"accuracy": accuracy}
    assert result.prompt_hash == SHA["default"]
    assert len(judge.calls) == 2
    first, second = judge.calls
    assert second.messages == first.messages
    assert (list(second.tools), second.seed, second.max_tokens) == ([], 0, None)
    assert [(row.phase, row.step, row.model) for row in calls] == [
        ("judge", 1, "judge-x"),
        ("judge", 2, "judge-x"),
    ]


@pytest.mark.parametrize("blank", ["", " \n "])
def test_a_second_blank_reply_is_a_judge_error(tmp_path: Path, blank: str) -> None:
    judge = judge_saying(blank, blank, "yes")
    recorder = Recorder(TraceWriter(tmp_path / "traces"), "s", {})

    with pytest.raises(JudgeError):
        get_native("longmemeval").score(make_probe(), make_answer("a kite"), judge, recorder)

    assert len(judge.calls) == 2
    assert [(row.phase, row.step) for row in recorder.drain()[0]] == [("judge", 1), ("judge", 2)]


def test_a_model_error_is_not_turned_into_a_score(tmp_path: Path) -> None:
    judge = FakeModel([ModelError("judge is down")])

    with pytest.raises(ModelError, match="judge is down"):
        score(tmp_path, judge, make_answer("a kite"))


@pytest.mark.parametrize("text", ["", "  \n "])
@pytest.mark.parametrize(
    ("status", "answer_kind", "accuracy"),
    [
        ("abstained", "unanswerable", 1.0),
        ("answered", "unanswerable", 0.0),
        ("conflict", "unanswerable", 0.0),
        ("abstained", "free", 0.0),
        ("answered", "free", 0.0),
        ("conflict", "free", 0.0),
    ],
)
def test_an_answer_without_text_is_scored_without_the_judge(
    tmp_path: Path, text: str, status: str, answer_kind: str, accuracy: float
) -> None:
    judge = judge_saying()

    result, calls = score(
        tmp_path, judge, make_answer(text, status), make_probe(answer_kind=answer_kind)
    )

    assert result.values == {"accuracy": accuracy}
    assert result.prompt_hash is None
    assert judge.calls == []
    assert calls == []


@pytest.mark.parametrize(
    ("answer_kind", "name", "reply", "accuracy"),
    [
        ("unanswerable", "abstention", "no", 0.0),
        ("unanswerable", "abstention", "yes", 1.0),
        ("free", "default", "no", 0.0),
        ("free", "default", "yes", 1.0),
    ],
)
def test_an_abstention_with_text_is_judged_like_any_answer(
    tmp_path: Path, answer_kind: str, name: str, reply: str, accuracy: float
) -> None:
    judge = judge_saying(reply)
    probe = make_probe(answer_kind=answer_kind)

    result, _ = score(tmp_path, judge, make_answer("I do not know.", "abstained"), probe)

    assert result.values == {"accuracy": accuracy}
    assert result.prompt_hash == SHA[name]
    assert len(judge.calls) == 1


# A whole run


def item(qid: str, qtype: str, question: str, gold: str) -> dict[str, Any]:
    turn = {"role": "user", "content": "I bought a kite.", "has_answer": True}
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": question,
        "answer": gold,
        "question_date": "2023/05/30 (Tue) 04:48",
        "haystack_dates": ["2023/05/26 (Fri) 11:54"],
        "haystack_session_ids": ["s-one"],
        "haystack_sessions": [[turn]],
        "answer_session_ids": ["s-one"],
    }


def test_a_run_with_both_protocols_is_answered_and_scored(tmp_path: Path) -> None:
    items = [
        item("q1", "single-session-user", "Q1?", "a kite"),
        item("q2", "temporal-reasoning", "Q2?", "7 days"),
        item("q3_abs", "multi-session", "Q3?", "Not said."),
    ]
    data = tmp_path / "data" / "longmemeval"
    data.mkdir(parents=True)
    (data / "longmemeval_oracle.json").write_text(json.dumps(items), encoding="utf-8")
    LongMemEval().prepare(data)

    def endpoint(model: str) -> ModelEndpoint:
        return ModelEndpoint(base_url="http://model.invalid/v1", model=model)

    options = {"setting": "oracle", "n_per_type": None, "protocols": ["trust", "native"]}
    config = RunConfig(
        run_name="native",
        models=Models(agent=endpoint("agent"), judge=endpoint("judge-x")),
        arms=[NoneArm(type="none")],
        benchmarks={"longmemeval": options},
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

    assert (summary.done, summary.errors, summary.failed_jobs) == (6, 0, {})
    plain = build_system_prompt("", task_section="")
    native = build_system_prompt("", task_section=SECTION)
    assert [call.messages[0].content for call in agent.calls] == [plain] * 3 + [native] * 3

    def reply(messages: list[Message]) -> Message:
        return say("No." if "unanswerable question" in messages[0].content else "Yes.")

    judge = FakeModel(reply, model="judge-x")
    with ResultStore(summary.run_dir) as store:
        graded = grade_native(store, TraceWriter(summary.run_dir / "traces"), judge)
        rows = store.query(
            "SELECT s.probe_id, s.metric, s.value, s.judge_model, s.prompt_hash, s.error "
            "FROM native_scores s ORDER BY s.probe_id"
        )
        # The none arm reports no sources, so it has no retrieval scores.
        found = retrieval.native_retrieval(store, arm_name(config.arms[0]), "longmemeval")

    assert graded == GradingSummary(judged=3, failed=0)
    assert [tuple(row.values()) for row in rows] == [
        ("longmemeval-native-oracle-q1", "accuracy", 1.0, "judge-x", SHA["default"], None),
        (
            "longmemeval-native-oracle-q2",
            "accuracy",
            1.0,
            "judge-x",
            SHA["temporal-reasoning"],
            None,
        ),
        ("longmemeval-native-oracle-q3_abs", "accuracy", 0.0, "judge-x", SHA["abstention"], None),
    ]
    assert sorted(call.messages[0].content for call in judge.calls) == sorted(
        [
            PROMPTS["default"].format("Q1?", "a kite", "a kite"),
            PROMPTS["temporal-reasoning"].format("Q2?", "7 days", "a kite"),
            PROMPTS["abstention"].format("Q3?", "Not said.", "a kite"),
        ]
    )
    assert found == []
