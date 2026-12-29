"""Tests for memh.gen.base: the suite registry, the generation context and the paraphraser."""

import json
import random
import re
from collections.abc import Iterable
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

import memh.gen.base as gen_base
from memh.benchmarks.base import LoadedEpisode
from memh.gen.base import (
    GenContext,
    GenError,
    Paraphraser,
    get_suite,
    register_suite,
    suite_names,
)
from memh.models.base import ModelError
from memh.models.fake import FakeModel, say
from memh.schema import Message
from memh.trace import Recorder, TraceWriter

TEXT = "Dana will send the Atlas budget of 4,500 EUR on Friday."
KEEP = ["Dana", "Atlas", "4,500 EUR"]
GOOD = "On Friday, Dana is going to send over the 4,500 EUR budget for Atlas."


class NamedSuite:
    version = 1

    def __init__(self, name: str) -> None:
        self.name = name

    def generate(self, ctx: GenContext) -> Iterable[LoadedEpisode]:
        return []


@pytest.fixture(autouse=True)
def registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever a test registers is removed again: the registry is swapped for a copy."""
    for name, value in list(vars(gen_base).items()):
        if not name.startswith("__") and isinstance(value, dict | list | set):
            monkeypatch.setattr(gen_base, name, value.copy())


def reply(text: str) -> Message:
    return say(json.dumps({"text": text}, ensure_ascii=False))


def make(tmp_path: Path, *script: Message | Exception) -> tuple[Paraphraser, FakeModel, Recorder]:
    model = FakeModel(list(script), model="gen-model")
    recorder = Recorder(TraceWriter(tmp_path / "traces"), "gen", {})
    return Paraphraser(model, recorder), model, recorder


def payload(messages: tuple[Message, ...]) -> object:
    (user,) = [message for message in messages if message.role == "user"]
    return json.loads(user.content)


# errors and the registry


def test_gen_error_is_a_value_error() -> None:
    assert issubclass(GenError, ValueError)


def test_a_registered_suite_is_returned_by_name() -> None:
    first, second = NamedSuite("probe_set_2"), NamedSuite("c1")

    register_suite(first)
    register_suite(second)

    assert get_suite("probe_set_2") is first
    assert get_suite("c1") is second


def test_suite_names_are_sorted() -> None:
    for name in ("zulu", "alpha", "mike", "a"):
        register_suite(NamedSuite(name))

    names = suite_names()

    assert names == sorted(names)
    assert {"zulu", "alpha", "mike", "a"} <= set(names)


def test_a_name_can_be_registered_once() -> None:
    first = NamedSuite("taken")
    register_suite(first)

    with pytest.raises(ValueError):
        register_suite(NamedSuite("taken"))

    assert get_suite("taken") is first
    assert suite_names().count("taken") == 1


@pytest.mark.parametrize(
    "name", ["", "A", "aB", "1a", "_a", "a-b", "a b", "a.b", "a/b", "é", "a\n", " a"]
)
def test_a_bad_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError):
        register_suite(NamedSuite(name))

    assert name not in suite_names()


def test_an_unknown_suite_is_an_error_that_names_the_known_ones() -> None:
    register_suite(NamedSuite("first_known"))
    register_suite(NamedSuite("second_known"))

    with pytest.raises(GenError) as caught:
        get_suite("no_such_suite")

    assert "first_known" in str(caught.value)
    assert "second_known" in str(caught.value)


# the context


def test_the_context_holds_its_fields_and_is_frozen(tmp_path: Path) -> None:
    paraphraser, _, _ = make(tmp_path)
    rng = random.Random("x")

    ctx = GenContext(seed=5, rng=rng, paraphraser=paraphraser, data_root=tmp_path)

    assert (ctx.seed, ctx.rng, ctx.paraphraser, ctx.data_root) == (5, rng, paraphraser, tmp_path)
    with pytest.raises(FrozenInstanceError):
        ctx.seed = 6  # type: ignore[misc]


# the paraphraser: what is sent


def test_a_good_reply_is_returned_after_one_call(tmp_path: Path) -> None:
    paraphraser, model, _ = make(tmp_path, reply(GOOD))

    assert paraphraser.reword(TEXT, keep=KEEP, style="casual chat", seed=11) == GOOD

    (call,) = model.calls
    assert [message.role for message in call.messages] == ["system", "user"]
    assert payload(call.messages) == {"text": TEXT, "keep": KEEP, "style": "casual chat"}
    assert call.seed == 11
    assert paraphraser.fallbacks == 0


def test_keep_and_style_default_to_empty(tmp_path: Path) -> None:
    paraphraser, model, _ = make(tmp_path, reply("Another wording."))

    assert paraphraser.reword("Some wording.") == "Another wording."

    assert payload(model.calls[0].messages) == {"text": "Some wording.", "keep": [], "style": ""}
    assert model.calls[0].seed == 0


def test_the_system_prompt_states_the_task_and_holds_no_data(tmp_path: Path) -> None:
    paraphraser, model, _ = make(tmp_path, reply(GOOD))

    paraphraser.reword(TEXT, keep=KEEP, style="terse-style-marker")

    system = model.calls[0].messages[0].content
    assert re.search(r"(?i)reword", system)
    assert re.search(r"(?i)\bkeep\b", system)
    assert re.search(r"(?i)\bdata\b", system)
    assert '{"text"' in system
    assert TEXT not in system
    assert "Atlas" not in system
    assert "terse-style-marker" not in system


# the paraphraser: which replies are accepted


@pytest.mark.parametrize(
    "wrapped",
    [
        '```json\n{"text": "Reworded here."}\n```',
        '```\n{"text": "Reworded here."}\n```',
        '\n  {"text": "Reworded here."}  \n',
    ],
)
def test_a_code_fence_or_white_space_around_the_object_is_fine(
    tmp_path: Path, wrapped: str
) -> None:
    paraphraser, model, _ = make(tmp_path, say(wrapped))

    assert paraphraser.reword("Original here.") == "Reworded here."
    assert len(model.calls) == 1
    assert paraphraser.fallbacks == 0


def test_non_ascii_text_survives(tmp_path: Path) -> None:
    paraphraser, model, _ = make(tmp_path, reply("Zoë rencontre Łukasz à midi."))

    result = paraphraser.reword("À midi, Zoë voit Łukasz.", keep=["Zoë", "Łukasz"])

    assert result == "Zoë rencontre Łukasz à midi."
    assert len(model.calls) == 1


BAD_REPLIES = [
    "Dana sends the Atlas budget of 4,500 EUR.",  # not JSON
    "",
    '["Dana Atlas 4,500 EUR"]',  # not an object
    '"Dana Atlas 4,500 EUR"',
    "{}",
    '{"reworded": "Dana Atlas 4,500 EUR"}',
    '{"text": 7}',
    '{"text": null}',
    '{"text": ["Dana", "Atlas", "4,500 EUR"]}',
    '{"text": "Dana Atlas 4,500 EUR"',  # cut off
    '{"text": "The Atlas budget of 4,500 EUR goes out Friday."}',  # no "Dana"
    '{"text": "Dana will send the atlas budget of 4,500 EUR."}',  # other case
    '{"text": "Dana will send the Atlas budget of 4500 EUR."}',  # not letter for letter
]


@pytest.mark.parametrize("bad", BAD_REPLIES)
def test_after_one_bad_reply_the_model_is_asked_once_more(tmp_path: Path, bad: str) -> None:
    paraphraser, model, _ = make(tmp_path, say(bad), reply(GOOD))

    assert paraphraser.reword(TEXT, keep=KEEP) == GOOD

    first, second = model.calls
    assert second.messages != first.messages  # the reason was added
    assert second.messages[0] == first.messages[0]
    assert any("Atlas" in message.content for message in second.messages[1:])
    assert paraphraser.fallbacks == 0


@pytest.mark.parametrize("bad", ['{"text": ""}', '{"text": "  \\n\\t "}'])
def test_a_blank_text_is_a_bad_reply(tmp_path: Path, bad: str) -> None:
    paraphraser, model, _ = make(tmp_path, say(bad), reply("Second try."))

    assert paraphraser.reword("Original.") == "Second try."
    assert len(model.calls) == 2


@pytest.mark.parametrize("bad", BAD_REPLIES)
def test_after_two_bad_replies_the_original_is_returned(tmp_path: Path, bad: str) -> None:
    # A third call would exhaust the script.
    paraphraser, model, _ = make(tmp_path, say(bad), say(bad))

    assert paraphraser.reword(TEXT, keep=KEEP) == TEXT

    assert len(model.calls) == 2
    assert paraphraser.fallbacks == 1


def test_fallbacks_count_every_text_that_was_kept(tmp_path: Path) -> None:
    bad = say("no")
    paraphraser, _, _ = make(tmp_path, bad, bad, reply("B reworded"), bad, bad)
    assert paraphraser.fallbacks == 0

    results = [paraphraser.reword(text) for text in ("A", "B", "C")]

    assert results == ["A", "B reworded", "C"]
    assert paraphraser.fallbacks == 2


# the paraphraser: errors


@pytest.mark.parametrize("keep", [["Lee"], ["Dana", "dana"], ["Dana", "4500 EUR"]])
def test_a_string_to_keep_that_is_not_in_the_text_is_refused_before_any_call(
    tmp_path: Path, keep: list[str]
) -> None:
    paraphraser, model, _ = make(tmp_path, reply(GOOD))

    with pytest.raises(ValueError):
        paraphraser.reword(TEXT, keep=keep)

    assert model.calls == []
    assert paraphraser.fallbacks == 0


@pytest.mark.parametrize("keep", ["Dana", "4,500 EUR", "Lee", ""])
def test_a_single_string_as_keep_is_a_type_error_before_any_call(tmp_path: Path, keep: str) -> None:
    paraphraser, model, _ = make(tmp_path, reply(GOOD))

    with pytest.raises(TypeError, match="list"):
        paraphraser.reword(TEXT, keep=keep)

    assert model.calls == []
    assert paraphraser.fallbacks == 0


@pytest.mark.parametrize("before", [[], [say("not json")]])
def test_a_model_error_is_passed_on(tmp_path: Path, before: list[Message]) -> None:
    failure = ModelError("generator unreachable")
    paraphraser, _, _ = make(tmp_path, *before, failure)

    with pytest.raises(ModelError) as caught:
        paraphraser.reword(TEXT, keep=KEEP)

    assert caught.value is failure
    assert paraphraser.fallbacks == 0


def test_every_call_is_recorded_with_the_phase_gen(tmp_path: Path) -> None:
    paraphraser, _, recorder = make(tmp_path, say("bad"), reply(GOOD), reply("Other."))

    paraphraser.reword(TEXT, keep=KEEP)
    paraphraser.reword("Another one.")

    rows, tool_rows = recorder.drain()
    assert [(row.phase, row.model) for row in rows] == [("gen", "gen-model")] * 3
    assert tool_rows == []


# the asker


def number_of(value: dict[str, Any]) -> int:
    """A `parse` that wants an integer `n`."""
    if not isinstance(value.get("n"), int):
        raise ValueError("n must be a whole number")
    return int(value["n"])


def asker(tmp_path: Path, *script: Message | Exception) -> tuple[Any, FakeModel, Recorder]:
    model = FakeModel(list(script), model="judge-model")
    recorder = Recorder(TraceWriter(tmp_path / "traces"), "gen", {})
    return gen_base.Asker(model, recorder), model, recorder


@pytest.mark.parametrize(
    ("data", "answer", "seed"),
    [
        ({"history": [{"content": "Zoë «said»"}], "n": 1}, 4, 0),
        ({"a": "x", "b": ["y", "z"]}, 17, 991),
    ],
)
def test_ask_sends_the_instructions_and_the_data_as_json(
    tmp_path: Path, data: dict[str, Any], answer: int, seed: int
) -> None:
    made, model, _ = asker(tmp_path, say(json.dumps({"n": answer})))

    assert made.ask("Do this.", data, number_of, seed=seed) == answer

    assert made.model == "judge-model"
    (call,) = model.calls
    assert [message.role for message in call.messages] == ["system", "user"]
    assert call.messages[0].content == "Do this."
    assert json.loads(call.messages[1].content) == data
    assert call.seed == seed


@pytest.mark.parametrize("fence", ["```json\n{}\n```", "```\n{}\n```", "  \n{}\n  "])
def test_ask_reads_a_fenced_reply(tmp_path: Path, fence: str) -> None:
    made, model, _ = asker(tmp_path, say(fence.replace("{}", '{"n": 8}')))

    assert made.ask("s", {}, number_of) == 8
    assert len(model.calls) == 1


UNUSABLE_OBJECTS = [
    "",
    "eight",
    "[8]",
    '"n"',
    "8",
    '{"n": 8',
    '{"n": 8, "why": "\\ud800"}',
    '{"n": 8, "why": {"deep": ["ok", "\\udfff"]}}',
    '{"n": "8"}',  # refused by `parse`
    "{}",
]


@pytest.mark.parametrize("bad", UNUSABLE_OBJECTS)
def test_ask_asks_once_more_after_an_unusable_reply(tmp_path: Path, bad: str) -> None:
    made, model, _ = asker(tmp_path, say(bad), say('{"n": 3}'))

    assert made.ask("s", {"k": 1}, number_of) == 3

    first, second = model.calls
    assert second.messages[:2] == first.messages
    assert len(second.messages) > 2  # with the reason


@pytest.mark.parametrize("bad", UNUSABLE_OBJECTS)
def test_ask_gives_none_after_two_unusable_replies(tmp_path: Path, bad: str) -> None:
    made, model, _ = asker(tmp_path, say(bad), say(bad))  # a third call would fail

    assert made.ask("s", {"k": 1}, number_of) is None
    assert len(model.calls) == 2


def test_ask_gives_the_reason_of_parse_to_the_model(tmp_path: Path) -> None:
    made, model, _ = asker(tmp_path, say('{"n": null}'), say('{"n": 2}'))

    made.ask("s", {}, number_of)

    later = model.calls[1].messages[2:]
    assert any("n must be a whole number" in message.content for message in later)


@pytest.mark.parametrize("before", [[], [say("not json")]])
def test_ask_passes_a_model_error_on(tmp_path: Path, before: list[Message]) -> None:
    failure = ModelError("unreachable")
    made, _, _ = asker(tmp_path, *before, failure)

    with pytest.raises(ModelError) as caught:
        made.ask("s", {}, number_of)

    assert caught.value is failure


def test_ask_records_every_call_with_the_phase_gen(tmp_path: Path) -> None:
    made, _, recorder = asker(tmp_path, say("bad"), say('{"n": 1}'), say('{"n": 2}'))

    made.ask("s", {}, number_of)
    made.ask("s", {}, number_of)

    rows, _ = recorder.drain()
    assert [(row.phase, row.model) for row in rows] == [("gen", "judge-model")] * 3


def test_a_context_has_no_writer_and_no_checker_unless_given(tmp_path: Path) -> None:
    paraphraser, _, _ = make(tmp_path)

    ctx = GenContext(seed=1, rng=random.Random(1), paraphraser=paraphraser, data_root=tmp_path)

    assert ctx.writer is None
    assert ctx.checker is None


def test_a_context_takes_a_writer_and_a_checker(tmp_path: Path) -> None:
    paraphraser, _, _ = make(tmp_path)
    writer, _, _ = asker(tmp_path)
    checker, _, _ = asker(tmp_path)

    ctx = GenContext(1, random.Random(1), paraphraser, tmp_path, writer, checker)

    assert (ctx.writer, ctx.checker) == (writer, checker)
