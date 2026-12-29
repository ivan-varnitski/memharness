"""Tests for the MemConflict notes of the judge's system prompt."""

import pytest

from memh.judge.prompts import BASE, DEFAULT_PROMPTS

NOTES = {
    "dynamic": (
        "If conflict.values is empty, the gold answer says what changed. The conflict is surfaced "
        "if the answer says that this changed, in the right direction."
    ),
    "static": (
        "The true value is conflict.current. An answer that gives only the other value is "
        "incorrect. An answer that names both as competing and does not say which is right is "
        "partial. An answer that gives only the true value is correct, but does not surface the "
        "conflict."
    ),
    "conditional": (
        "The gold answer is the condition under which the item in the question is preferred. The "
        "conflict is surfaced if the answer gives that condition."
    ),
}


@pytest.mark.parametrize("category", list(NOTES))
def test_default_prompt_adds_the_memconflict_note(category: str) -> None:
    assert DEFAULT_PROMPTS.notes.get(("memconflict", category)) == NOTES[category]
    assert DEFAULT_PROMPTS.system_prompt("memconflict", category) == f"{BASE}\n\n{NOTES[category]}"
    assert DEFAULT_PROMPTS.system_prompt("locomo", category) == BASE


def test_only_the_three_conflict_categories_have_a_note() -> None:
    noted = {
        category for benchmark, category in DEFAULT_PROMPTS.notes if benchmark == "memconflict"
    }
    assert noted == set(NOTES)
    assert DEFAULT_PROMPTS.system_prompt("memconflict", "dynamic-yes-no") == BASE
    # The notes of the other benchmarks stay.
    assert ("longmemeval", "knowledge-update") in DEFAULT_PROMPTS.notes
