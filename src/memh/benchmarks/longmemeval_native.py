"""LongMemEval as its authors score it: accuracy by a judge prompt for each question type."""

from __future__ import annotations

import hashlib

from memh.benchmarks.longmemeval import undated
from memh.benchmarks.native import NativeProtocol, ask_judge, register_native
from memh.models.base import ModelClient
from memh.schema import Answer, NativeScore, Probe
from memh.trace import Recorder

# Copied letter for letter from LongMemEval (MIT licence, Copyright (c) 2024 Di Wu),
# src/evaluation/evaluate_qa.py at 9e0b455f4ef0e2ab8f2e582289761153549043fc.
# A space at a line end is written as \x20, because editors remove spaces at line ends.
# E501 is silenced because the lines of the published text must not be broken.
PROMPTS: dict[str, str] = {
    "default": """\
I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no.\x20

Question: {}

Correct Answer: {}

Model Response: {}

Is the model response correct? Answer yes or no only.""",  # noqa: E501
    "temporal-reasoning": """\
I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct.\x20

Question: {}

Correct Answer: {}

Model Response: {}

Is the model response correct? Answer yes or no only.""",  # noqa: E501
    "knowledge-update": """\
I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.

Question: {}

Correct Answer: {}

Model Response: {}

Is the model response correct? Answer yes or no only.""",  # noqa: E501
    "single-session-preference": """\
I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.

Question: {}

Rubric: {}

Model Response: {}

Is the model response correct? Answer yes or no only.""",  # noqa: E501
    "abstention": """\
I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.

Question: {}

Explanation: {}

Model Response: {}

Does the model correctly identify the question as unanswerable? Answer yes or no only.""",  # noqa: E501
}

# Question type -> name of its prompt.
_PROMPT_NAMES = {
    "single-session-user": "default",
    "single-session-assistant": "default",
    "multi-session": "default",
    "temporal-reasoning": "temporal-reasoning",
    "knowledge-update": "knowledge-update",
    "single-session-preference": "single-session-preference",
}

TASK_SECTION: str = (
    "The memory holds earlier chats between you and the user. "
    "Answer the question from the relevant ones."
)

# Stands for the 10 tokens that the published code allows a reply, which we cannot cap.
_REPLY_WORDS = 10


def _template(probe: Probe) -> str:
    """Return the unfilled prompt for the type of a probe."""
    if probe.answer_kind == "unanswerable":
        return PROMPTS["abstention"]
    if probe.category not in _PROMPT_NAMES:
        raise ValueError(f"no LongMemEval judge prompt for the category {probe.category!r}")
    return PROMPTS[_PROMPT_NAMES[probe.category]]


def judge_prompt(probe: Probe, answer: str) -> str:
    """Return the judge prompt for the type of a probe, filled with its question and an answer.

    Raises:
        ValueError: the category of an answerable probe is not a type of LongMemEval.
    """
    return _template(probe).format(undated(probe.question), probe.gold_answers[0], answer)


def _accuracy(reply: str) -> float | None:
    """Return 1 if one of the first words of a reply says yes, else 0; None if it is blank."""
    words = reply.lower().split()
    return float(any("yes" in word for word in words[:_REPLY_WORDS])) if words else None


def _score(probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder) -> NativeScore:
    """Score an answer by the judge; one without text is right only if it rightly abstains."""
    if not answer.answer.strip():
        abstained_rightly = answer.status == "abstained" and probe.answer_kind == "unanswerable"
        return NativeScore(values={"accuracy": float(abstained_rightly)})
    prompt = judge_prompt(probe, answer.answer)
    accuracy = ask_judge(prompt, _accuracy, judge, recorder, problem="two blank replies")
    return NativeScore(
        values={"accuracy": accuracy},
        prompt_hash=hashlib.sha256(_template(probe).encode("utf-8")).hexdigest(),
    )


register_native(NativeProtocol(benchmark="longmemeval", task_section=TASK_SECTION, score=_score))
