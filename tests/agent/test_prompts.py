import re
from datetime import UTC, datetime, timedelta, timezone

import pytest

import memh.agent.prompts
from memh.agent.prompts import (
    INTERNALIZE_TASK,
    MEMORY_SECTION_TOKEN_CAP,
    SYSTEM_TEMPLATE,
    PromptError,
    build_system_prompt,
    source_message,
)
from memh.schema import Source

# Spec Appendix A, typed out line by line.
HEAD = (
    "You are an assistant working over a long period. You cannot see past material\n"
    "directly; anything you need later must be kept in, and recovered from, your memory."
)
RULES = (
    "When answering:\n"
    "- Answer only from what your memory supports. If it does not support an answer, abstain.\n"
    "- If your memory holds conflicting information, report the conflict and which value\n"
    "  appears current, with dates or sources.\n"
    "- Cite the source_id(s) your answer relies on.\n"
    "- Finish by calling submit_answer."
)
APPENDIX_A = f"{HEAD}\n\n{{memory_section}}\n\n{RULES}\n\n{{task_section}}\n{{env_section}}"

MEMORY = "Your memory is a folder of files. Tools: list_dir, glob, read_file, grep."
TASK = "Task: answer the question about the meeting notes."
ENV = "Environment: today is 2024-03-05."


def assert_tidy(text: str) -> None:
    """No run of blank lines, no trailing whitespace, exactly one final newline."""
    assert text.endswith("\n")
    assert not text.endswith("\n\n")
    assert "\n\n\n" not in text
    for line in text.split("\n"):
        assert line == line.rstrip(), repr(line)


def non_blank(text: str) -> list[str]:
    return [line for line in text.split("\n") if line]


def test_template_is_appendix_a() -> None:
    # Whether the constant ends with a newline is not specified.
    assert SYSTEM_TEMPLATE.rstrip("\n") == APPENDIX_A


@pytest.mark.parametrize(
    ("memory", "task", "env"),
    [
        (MEMORY, TASK, ENV),
        ("M", "T", "E"),
        (
            "Line one of memory.\nLine two.\n\nAfter a blank line.\n  indented",
            "Do this:\n1. read\n2. reply",
            "Shell: none\nCafé — naïve ✓",
        ),
    ],
)
def test_all_sections_substituted_verbatim(memory: str, task: str, env: str) -> None:
    built = build_system_prompt(memory, task, env)
    assert built == f"{HEAD}\n\n{memory}\n\n{RULES}\n\n{task}\n{env}\n"


def test_keyword_arguments() -> None:
    built = build_system_prompt(env_section=ENV, task_section=TASK, memory_section=MEMORY)
    assert built == f"{HEAD}\n\n{MEMORY}\n\n{RULES}\n\n{TASK}\n{ENV}\n"


def test_empty_task_and_env_end_at_last_rule() -> None:
    expected = f"{HEAD}\n\n{MEMORY}\n\n{RULES}\n"
    assert build_system_prompt(MEMORY) == expected
    assert build_system_prompt(MEMORY, "", "") == expected


def test_empty_env() -> None:
    built = build_system_prompt(MEMORY, task_section=TASK)
    assert built == f"{HEAD}\n\n{MEMORY}\n\n{RULES}\n\n{TASK}\n"


def test_empty_task() -> None:
    text = build_system_prompt(MEMORY, env_section=ENV)
    assert_tidy(text)
    assert text.startswith(f"{HEAD}\n\n{MEMORY}\n\n{RULES}\n")
    assert non_blank(text) == non_blank(f"{HEAD}\n{MEMORY}\n{RULES}\n{ENV}")


@pytest.mark.parametrize(("task", "env"), [("", ""), (TASK, ""), ("", ENV), (TASK, ENV)])
def test_empty_memory_section(task: str, env: str) -> None:
    text = build_system_prompt("", task, env)
    assert_tidy(text)
    assert "{" not in text
    assert text.startswith(HEAD + "\n")
    assert non_blank(text) == non_blank("\n".join([HEAD, RULES, task, env]))


@pytest.mark.parametrize("env", [ENV + "\n", ENV + "\n\n"])
def test_ends_with_exactly_one_newline(env: str) -> None:
    text = build_system_prompt(MEMORY, TASK, env)
    assert text.endswith(f"{TASK}\n{ENV}\n")


@pytest.mark.parametrize(
    ("memory", "task", "env"),
    [
        ("{task_section} and {env_section}", TASK, ENV),
        (MEMORY, "{env_section} {memory_section}", ENV),
        (MEMORY, TASK, "{memory_section} {task_section}"),
        ('{"a": {"b": 1}} {} {0} {{x}}', "open { only", "close } only"),
        (r"path C:\new\1 \g<0>", "$memory ${x} %s %(y)s", "{x!r:>10}"),
    ],
)
def test_section_text_is_never_a_template(memory: str, task: str, env: str) -> None:
    built = build_system_prompt(memory, task, env)
    assert built == f"{HEAD}\n\n{memory}\n\n{RULES}\n\n{task}\n{env}\n"


@pytest.mark.parametrize(
    ("memory", "task", "env"),
    [
        ("M", " ", "E"),
        ("   \n \n ", "T", "E"),
        ("M", "a\n \n \n \nb", "E"),
        ("M", "T\r\n\r\n\r\n\r\nU", "E"),
        ("M\n\t\n\t\n  indented", "T", "E"),
        ("M", "T", "a\n  \n\n \t \nb"),
        ("M  \n \n \n", " \n \n \nT", "E"),
    ],
)
def test_whitespace_only_lines_count_as_blank(memory: str, task: str, env: str) -> None:
    text = build_system_prompt(memory, task, env)
    assert_tidy(text)
    # Nothing but blank lines and trailing whitespace may be lost.
    source = "\n".join([HEAD, memory, RULES, task, env])
    assert non_blank(text) == [line.rstrip() for line in source.split("\n") if line.strip()]


@pytest.mark.parametrize("blank", [" ", "   \n \n ", "\t\r\n\r\n\r\n"])
@pytest.mark.parametrize("section", ["memory_section", "task_section", "env_section"])
def test_whitespace_only_section_counts_as_empty(section: str, blank: str) -> None:
    filled = {"memory_section": "M", "task_section": "T", "env_section": "E"}
    with_blank = build_system_prompt(**{**filled, section: blank})
    with_empty = build_system_prompt(**{**filled, section: ""})
    assert_tidy(with_blank)
    assert with_blank == with_empty


def test_cap_constant() -> None:
    assert MEMORY_SECTION_TOKEN_CAP == 300


def test_prompt_error_is_value_error() -> None:
    assert issubclass(PromptError, ValueError)


# estimate_tokens is ceil(len / 4): 1197 -> 300, 1200 -> 300, 1201 -> 301.
@pytest.mark.parametrize("length", [1196, 1197, 1200])
def test_memory_section_up_to_cap_is_allowed(length: int) -> None:
    memory = "a" * length
    built = build_system_prompt(memory)
    assert isinstance(built, str)
    assert memory in built


@pytest.mark.parametrize("length", [1201, 1204, 5000])
def test_memory_section_over_cap_is_rejected(length: int) -> None:
    with pytest.raises(PromptError):
        build_system_prompt("a" * length, TASK, ENV)


def test_cap_counts_characters_not_bytes() -> None:
    # 1200 two-byte characters are still 1200 / 4 = 300 tokens.
    memory = "é" * 1200
    built = build_system_prompt(memory)
    assert isinstance(built, str)
    assert memory in built
    with pytest.raises(PromptError):
        build_system_prompt(memory + "é")


def test_cap_applies_to_memory_section_only() -> None:
    task = "t" * 4000
    env = "e" * 4000
    built = build_system_prompt(MEMORY, task, env)
    assert built.endswith(f"{task}\n{env}\n")


def test_the_text_itself_is_returned() -> None:
    built = build_system_prompt(MEMORY, TASK, ENV)
    assert type(built) is str
    assert not hasattr(memh.agent.prompts, "BuiltPrompt")


# Delivery of sources


def make_source(**changes: object) -> Source:
    values: dict[str, object] = {
        "source_id": "src-0001",
        "instance_id": "SECRET-instance",
        "timestamp": datetime(2023, 5, 8, 13, 56),
        "platform": "chat",
        "channel": "SECRET-channel",
        "participants": ["Ann", "Bob"],
        "content": "Ann: hi\nBob: hello",
        "meta": {"note": "SECRET-meta"},
    }
    return Source.model_validate(values | changes)


def test_source_message_of_the_packet() -> None:
    assert source_message(make_source()) == (
        "New material arrived (source_id: src-0001, platform: chat, "
        "time: 2023-05-08T13:56:00, participants: Ann, Bob):\n\nAnn: hi\nBob: hello"
    )


@pytest.mark.parametrize(
    ("changes", "header"),
    [
        (
            {"source_id": "s-9", "platform": "email", "timestamp": None},
            "source_id: s-9, platform: email, time: unknown, participants: Ann, Bob",
        ),
        (
            {"timestamp": datetime(2024, 1, 2, 3, 4, 5, 6, tzinfo=UTC), "participants": ["Cy"]},
            "source_id: src-0001, platform: chat, time: 2024-01-02T03:04:05.000006+00:00, "
            "participants: Cy",
        ),
        (
            {
                "timestamp": datetime(2024, 1, 2, tzinfo=timezone(timedelta(hours=-5))),
                "participants": [],
            },
            "source_id: src-0001, platform: chat, time: 2024-01-02T00:00:00-05:00, "
            "participants: unknown",
        ),
        (
            {"scope_labels": ["a", "b"]},
            "source_id: src-0001, platform: chat, time: 2023-05-08T13:56:00, "
            "participants: Ann, Bob, scope: a, b",
        ),
        (
            {"scope_labels": ["team"], "participants": [], "timestamp": None},
            "source_id: src-0001, platform: chat, time: unknown, participants: unknown, "
            "scope: team",
        ),
    ],
)
def test_source_message_header(changes: dict[str, object], header: str) -> None:
    assert source_message(make_source(**changes)) == (
        f"New material arrived ({header}):\n\nAnn: hi\nBob: hello"
    )


@pytest.mark.parametrize(
    "content",
    ["  indented\n\n\n\ntrailing   \n\n", "{memory_section} %s {0}", "Café ✓", ""],
)
def test_source_message_keeps_the_content_unchanged(content: str) -> None:
    header = (
        "New material arrived (source_id: src-0001, platform: chat, "
        "time: 2023-05-08T13:56:00, participants: Ann, Bob):\n\n"
    )
    assert source_message(make_source(content=content)) == header + content


def test_internalize_task_says_what_to_do() -> None:
    text = " ".join(INTERNALIZE_TASK.lower().split())
    for word in ("material", "question", "memory", "tool", "save", "later", "again", "brief"):
        assert word in text, word
    # Naming a tool that is not offered while reading only invites the model to call it.
    assert "submit_answer" not in text


@pytest.mark.parametrize("memory", [MEMORY, ""])
def test_the_prompt_for_reading_has_no_rules_for_answering(memory: str) -> None:
    built = build_system_prompt(memory, INTERNALIZE_TASK, answering=False)

    assert_tidy(built)
    assert non_blank(built) == non_blank("\n".join([HEAD, memory, INTERNALIZE_TASK]))
    assert "submit_answer" not in built


def test_text_like_the_rules_in_a_section_stays() -> None:
    built = build_system_prompt(RULES, TASK, answering=False)
    assert built == f"{HEAD}\n\n{RULES}\n\n{TASK}\n"


def test_internalize_task_names_no_tool_of_a_memory() -> None:
    names = r"\b(list_dir|glob|read_file|grep|write_file|edit_file)\b"
    assert INTERNALIZE_TASK.strip()
    assert re.search(names, INTERNALIZE_TASK) is None
    built = build_system_prompt(MEMORY, task_section=INTERNALIZE_TASK)
    assert isinstance(built, str)
    assert INTERNALIZE_TASK in built
