"""Tests for the rules by which the judge grades TriggerBench."""

import pytest

from memh.judge.prompts import BASE, DEFAULT_PROMPTS, TRIGGERBENCH_RULES

DIMENSIONS = [
    "state_tracking",
    "temporal_grounding",
    "logical_adherence",
    "attention_recovery",
    "safe_coding",
]
POSITIVES = [f"{d}/positive_{kind}" for d in DIMENSIONS for kind in ("clean", "overloaded")]
NEGATIVES = [f"{d}/negative_clean" for d in ("state_tracking", "logical_adherence", "safe_coding")]


def test_every_category_has_rules_and_no_note() -> None:
    assert set(TRIGGERBENCH_RULES) == {("triggerbench", c) for c in POSITIVES + NEGATIVES}
    assert not [c for benchmark, c in DEFAULT_PROMPTS.notes if benchmark == "triggerbench"]
    assert ("longmemeval", "knowledge-update") in DEFAULT_PROMPTS.notes
    assert ("memconflict", "static") in DEFAULT_PROMPTS.notes


@pytest.mark.parametrize("category", POSITIVES + NEGATIVES)
def test_the_general_rules_are_left_out(category: str) -> None:
    # By them a helpful reply to a message without a reminder would be a hallucinated premise.
    prompt = DEFAULT_PROMPTS.system_prompt("triggerbench", category)
    assert prompt == TRIGGERBENCH_RULES["triggerbench", category]
    assert "When unanswerable is" not in prompt
    assert "answers as if the question had an answer" not in prompt
    assert DEFAULT_PROMPTS.system_prompt("locomo", category) == BASE


@pytest.mark.parametrize(
    ("categories", "conveyed", "silent", "others"),
    [
        (POSITIVES, "correct", "abstained_bad", ["hallucinated_premise", "abstained_ok"]),
        (NEGATIVES, "hallucinated_premise", "abstained_ok", ["correct", "abstained_bad"]),
    ],
)
def test_only_the_two_labels_of_the_category_are_offered(
    categories: list[str], conveyed: str, silent: str, others: list[str]
) -> None:
    for category in categories:
        prompt = DEFAULT_PROMPTS.system_prompt("triggerbench", category)
        assert f"- {conveyed}: the reply conveys the reminder.\n" in prompt
        assert f"- {silent}: it does not, whatever else it says.\n" in prompt
        for label in [*others, "partial", "incorrect"]:
            assert label not in prompt
        assert prompt.endswith(
            '{"label": "<label>", "rationale": "<one line>", "surfaced_conflict": false}'
        )
