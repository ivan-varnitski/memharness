"""Shared system prompt template and build logic."""

from __future__ import annotations

import re

from memh.schema import Source, estimate_tokens

MEMORY_SECTION_TOKEN_CAP: int = 300

_ANSWER_RULES = (
    "When answering:\n"
    "- Answer only from what your memory supports. If it does not support an answer, abstain.\n"
    "- If your memory holds conflicting information, report the conflict and which value\n"
    "  appears current, with dates or sources.\n"
    "- Cite the source_id(s) your answer relies on.\n"
    "- Finish by calling submit_answer.\n"
)

SYSTEM_TEMPLATE: str = (
    "You are an assistant working over a long period. You cannot see past material\n"
    "directly; anything you need later must be kept in, and recovered from, your memory.\n"
    "\n"
    "{memory_section}\n"
    "\n"
    f"{_ANSWER_RULES}"
    "\n"
    "{task_section}\n"
    "{env_section}"
)

# The task section while material arrives, the same for every arm.
INTERNALIZE_TASK: str = (
    "New material is arriving now. There is no question yet. Use your memory tools to save\n"
    "whatever may be needed later, because this material will not be shown again. When you\n"
    "are done, reply briefly in plain text."
)


class PromptError(ValueError):
    """Raised when the memory section exceeds the token cap."""


def build_system_prompt(
    memory_section: str, task_section: str = "", env_section: str = "", *, answering: bool = True
) -> str:
    """Build the full system prompt from the three optional sections.

    Without `answering` it has no rules for answers, as while material arrives there is no question
    and no tool to submit one.

    Raises PromptError when estimate_tokens(memory_section) > 300.
    """
    tokens = estimate_tokens(memory_section)
    if tokens > MEMORY_SECTION_TOKEN_CAP:
        raise PromptError(
            f"memory section token estimate {tokens} exceeds cap {MEMORY_SECTION_TOKEN_CAP}"
        )

    values: dict[str, str] = {
        "memory_section": memory_section,
        "task_section": task_section,
        "env_section": env_section,
    }

    # Splitting on a capture group puts the placeholder names at the odd indexes.
    template = SYSTEM_TEMPLATE if answering else SYSTEM_TEMPLATE.replace(_ANSWER_RULES, "")
    parts = re.split(r"\{(memory_section|task_section|env_section)\}", template)
    text = "".join(values[part] if i % 2 else part for i, part in enumerate(parts))

    # Strip first, so that whitespace-only lines collapse as blank lines.
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")

    # Ensure exactly one trailing newline
    return text.rstrip("\n") + "\n"


def source_message(source: Source) -> str:
    """Return the user message that delivers a source to the agent."""
    time = "unknown" if source.timestamp is None else source.timestamp.isoformat()
    header = (
        f"source_id: {source.source_id}, platform: {source.platform}, time: {time}, "
        f"participants: {', '.join(source.participants) or 'unknown'}"
    )
    if source.scope_labels:
        header += f", scope: {', '.join(source.scope_labels)}"
    return f"New material arrived ({header}):\n\n{source.content}"
