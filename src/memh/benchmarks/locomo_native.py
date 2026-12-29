"""LoCoMo as Mem0 evaluated it: the answer rules, the LLM judge "J" and the token F1."""

from __future__ import annotations

import hashlib

from memh.benchmarks.native import NativeProtocol, ask_judge, find_object, register_native
from memh.models.base import ModelClient
from memh.schema import Answer, NativeScore, Probe
from memh.trace import Recorder

# Copied letter for letter from Mem0 (Apache-2.0), evaluation/metrics/llm_judge.py at
# b3ede5b7c0ac0e847b03786a603c107ac943b3ee, with its quotation marks and spaces at line ends.
# Those spaces are written as \x20, because editors remove spaces at line ends.
ACCURACY_PROMPT: str = """
Your task is to label an answer to a question as ’CORRECT’ or ’WRONG’. You will be given the following data:
    (1) a question (posed by one user to another user),\x20
    (2) a ’gold’ (ground truth) answer,\x20
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.\x20

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.\x20
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""  # noqa: E501 (the published text, whose lines must not be broken)

_PROMPT_HASH = hashlib.sha256(ACCURACY_PROMPT.encode("utf-8")).hexdigest()

# Rules 4 to 8 of Mem0's answer prompt, for an agent that searches its memory itself.
TASK_SECTION: str = """\
Rules for the answer:
- If memories contradict each other, prefer the most recent one.
- Work out relative times such as "last year" from the date of the memory: "last year" in a
  memory of May 2022 means 2021.
- Answer with specific dates, months or years, never with relative times.
- Do not confuse names mentioned in the conversation with the speakers.
- Answer in fewer than 5 to 6 words."""

_MARKS_TO_SPACES = str.maketrans(dict.fromkeys(".,!?", " "))


def set_f1(prediction: str, reference: str) -> float:
    """Return the F1 of the sets of words of two texts, 0 if either has none."""
    predicted, expected = _words(prediction), _words(reference)
    if not predicted or not expected:
        return 0.0
    # The same as 2PR / (P + R).
    return 2 * len(predicted & expected) / (len(predicted) + len(expected))


def _words(text: str) -> set[str]:
    return set(text.lower().translate(_MARKS_TO_SPACES).split())


def _j(reply: str) -> float | None:
    """Return 1 if the first JSON object with a `label` says CORRECT, else 0; None without one."""
    found = find_object(reply, "label")
    return None if found is None else float(found["label"] == "CORRECT")


def _score(probe: Probe, answer: Answer, judge: ModelClient, recorder: Recorder) -> NativeScore:
    """Score an answer by J and F1; one without text gets 0 for both without the judge."""
    if not answer.answer.strip():
        return NativeScore(values={"j": 0.0, "f1": 0.0})
    gold = probe.gold_answers[0]
    prompt = ACCURACY_PROMPT.format(
        question=probe.question, gold_answer=gold, generated_answer=answer.answer
    )
    problem = "no JSON object with a label in two replies"
    j = ask_judge(prompt, _j, judge, recorder, problem=problem)
    return NativeScore(values={"j": j, "f1": set_f1(answer.answer, gold)}, prompt_hash=_PROMPT_HASH)


register_native(NativeProtocol(benchmark="locomo", task_section=TASK_SECTION, score=_score))
