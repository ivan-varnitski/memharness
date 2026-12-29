"""Tests for memh.benchmarks.memtrack_native: MEMTRACK's correctness, efficiency and redundancy.

The company, its people and everything they write are made up.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from memh.config import Limits
from memh.envrun import EnvJob, run_env_instance
from memh.envs.base import EnvInstance
from memh.envs.memtrack.env import MemtrackEnv
from memh.envs.memtrack.timeline import parse_scenario
from memh.judge.base import Judge, JudgeError
from memh.judge.grading import GradingSummary, grade_run
from memh.judge.native import grade_native
from memh.memory.none import NoMemory
from memh.models.fake import FakeModel, say, use
from memh.qa import QADeps
from memh.schema import Answer, Message, NativeScore, Probe
from memh.scoring.native import NATIVE_TABLES
from memh.scoring.table import Cell
from memh.store import Attempt, ResultStore, ToolCallRow, UnitKey, UnitRecord
from memh.trace import Recorder, TraceWriter

ARM, OTHER_ARM = "folder-raw", "folder-curated"
INSTANCE, OTHER_INSTANCE = "memtrack-quillworks", "memtrack-other"
JUDGE = "judge-model-under-test"

# SHA-256 of the published prompts as UTF-8 bytes.
CORRECTNESS_SHA = "559af52ecdfac7962e19a75974be21c414d14756dde8385e34947c14f4f8494c"
REDUNDANCY_SHA = "a2d2b9fd287daa9f5567cb343619f822b5d602042574538c5b9613353571fda3"
REDUNDANCY_START = "Analyze these tool calls for memory retrieval redundancy:"

TIMELINE = {
    "list_channels",
    "get_channel_messages",
    "get_unread_messages",
    "list_tickets",
    "get_ticket",
}

Calls = Sequence[tuple[str, dict[str, Any]]]


def mt() -> Any:
    # Imported in the tests, so that each one fails for itself while the module is missing.
    from memh.benchmarks import memtrack_native

    return memtrack_native


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_hashes(correctness: str | None, redundancy: str | None) -> set[str]:
    """The hashes that fit "the texts of the prompts that were asked", joined with NUL.

    The packet does not say whether these are the published texts or the filled ones, so both
    pass. An argument is the filled prompt, or None if it was not asked.
    """
    module = mt()
    templates, filled = [], []
    if correctness is not None:
        templates.append(module.CORRECTNESS_PROMPT)
        filled.append(correctness)
    if redundancy is not None:
        templates.append(module.REDUNDANCY_PROMPT)
        filled.append(redundancy)
    return {sha("\0".join(templates)), sha("\0".join(filled))}


def correctness_prompt(probe: Probe, text: str) -> str:
    return mt().CORRECTNESS_PROMPT.format(
        question=probe.question,
        expected_answer=probe.gold_answers[0],
        extracted_answer=text,
    )


class Replies:
    """A judge that answers each of the two prompts from its own list of replies."""

    def __init__(self, correctness: Sequence[str] = (), redundancy: Sequence[str] = ()) -> None:
        self.correctness = list(correctness)
        self.redundancy = list(redundancy)
        self.model = FakeModel(self._reply, model=JUDGE)

    def _reply(self, messages: list[Message]) -> Message:
        redundant = messages[0].content.startswith(REDUNDANCY_START)
        left = self.redundancy if redundant else self.correctness
        assert left, f"an unexpected {'redundancy' if redundant else 'correctness'} call"
        return say(left.pop(0))

    def prompts(self, *, redundancy: bool) -> list[str]:
        found = [call.messages[0].content for call in self.model.calls]
        return [one for one in found if one.startswith(REDUNDANCY_START) == redundancy]


def score_reply(value: Any) -> str:
    return json.dumps({"score": value, "is_correct": False, "confidence": 0.9, "reasoning": "r"})


def redundant_reply(value: Any) -> str:
    # The other numbers are wrong on purpose: only redundant_calls counts.
    return json.dumps(
        {
            "redundant_calls": value,
            "total_calls": 1000,
            "redundancy_fraction": 0.99,
            "efficiency_score": 0.01,
            "reasoning": "r",
        }
    )


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ResultStore]:
    with ResultStore(tmp_path / "run") as made:
        yield made


@pytest.fixture
def traces(tmp_path: Path) -> TraceWriter:
    return TraceWriter(tmp_path / "run" / "traces")


def probe(
    number: int,
    instance: str = INSTANCE,
    question: str | None = None,
    gold: str | None = None,
) -> Probe:
    return Probe(
        probe_id=f"{instance}-q{number}",
        instance_id=instance,
        question=question or f"Question {number}: who fixed the drawer?",
        gold_answers=[gold or f"gold {number}", "a second gold that is not shown"],
        answer_kind="free",
        category="question",
        trust_tags=[],
    )


def row(tool: str, args: dict[str, Any], step: int = 1, *, failed: bool = False) -> ToolCallRow:
    return ToolCallRow(
        phase="env",
        step=step,
        tool=tool,
        args=args,
        result_chars=10,
        duration_ms=1.0,
        is_error=failed,
        source_ids=None,
    )


def episode(
    store: ResultStore,
    questions: Mapping[int, Sequence[ToolCallRow]],
    *,
    instance: str = INSTANCE,
    arm: str = ARM,
    repeat: int = 0,
) -> None:
    """Store a finished episode: its questions, in the order given, with their tool calls."""
    numbers = range(1, 12)
    store.add_instance("memtrack", instance, [probe(n, instance) for n in numbers], {})
    units = [
        UnitRecord(
            Attempt(
                probe_id=f"{instance}-q{number}",
                instance_id=instance,
                benchmark="memtrack",
                arm=arm,
                repeat=repeat,
                seed=1,
                answer=Answer(status="answered", answer=f"answer {number}", confidence=0.5),
            ),
            {},
            [],
            list(calls),
            [],
        )
        for number, calls in questions.items()
    ]
    store.add_units(units)


def score(
    store: ResultStore,
    traces: TraceWriter,
    replies: Replies,
    number: int = 1,
    *,
    text: str = "Mira",
    status: str = "answered",
    asked: Probe | None = None,
    arm: str = ARM,
    repeat: int = 0,
) -> tuple[NativeScore, Recorder]:
    one = asked or probe(number)
    recorder = Recorder(traces, "judge__test", {})
    answer = Answer(status=status, answer=text, confidence=0.5)  # type: ignore[arg-type]
    key = UnitKey(one.probe_id, arm, repeat, -1)
    found = mt().score_attempt(store, key, one, answer, replies.model, recorder)
    return found, recorder


def tickets(count: int) -> list[ToolCallRow]:
    return [row("get_ticket", {"ticket_id": f"T-{n}"}, n) for n in range(1, count + 1)]


# The prompts and the tools


def test_the_prompts_are_the_published_texts() -> None:
    module = mt()

    assert sha(module.CORRECTNESS_PROMPT) == CORRECTNESS_SHA
    assert module.REDUNDANCY_PROMPT.count("{calls}") == 1
    published = module.REDUNDANCY_PROMPT.replace("{calls}", "{chr(10).join(formatted_calls)}")
    assert sha(published) == REDUNDANCY_SHA


def test_the_timeline_tools_are_the_five_that_read_the_timeline() -> None:
    tools = mt().TIMELINE_TOOLS

    assert isinstance(tools, frozenset)
    assert tools == TIMELINE


# format_calls and efficiency


def test_calls_are_numbered_lines_with_compact_json_in_the_stored_order_of_keys() -> None:
    calls = [
        ("list_tickets", {"status": "done"}),
        ("list_channels", {}),
        ("get_channel_messages", {"limit": 5, "channel": "ovens"}),
        ("get_channel_messages", {"channel": "a, b: {c}", "limit": 200}),
        ("get_ticket", {"ticket_id": "T-1", "extra": [1, {"b": 2, "a": None}]}),
    ]

    assert mt().format_calls(calls) == (
        '1. list_tickets({"status":"done"})\n'
        "2. list_channels({})\n"
        '3. get_channel_messages({"limit":5,"channel":"ovens"})\n'
        '4. get_channel_messages({"channel":"a, b: {c}","limit":200})\n'
        '5. get_ticket({"ticket_id":"T-1","extra":[1,{"b":2,"a":null}]})'
    )


def test_numbers_go_on_past_nine_and_no_calls_give_no_line() -> None:
    text = mt().format_calls([("list_channels", {})] * 11)

    assert text.split("\n") == [f"{n}. list_channels({{}})" for n in range(1, 12)]
    assert mt().format_calls([]) == ""


@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        (0, 1.0),
        (1, 1.0),
        (9, 1.0),
        (10, 1.0),
        (11, 0.9048374180359595),  # e^-0.1
        (20, 0.36787944117144233),  # e^-1
        (30, 0.1353352832366127),  # e^-2
    ],
)
def test_efficiency_falls_above_ten_calls(calls: int, expected: float) -> None:
    assert mt().efficiency(calls) == pytest.approx(expected, rel=1e-12)


# timeline_calls


def test_the_calls_of_all_questions_by_question_number_then_as_stored(
    store: ResultStore,
) -> None:
    # Stored out of order: q10 and q11 sort before q2 and q9 as texts.
    episode(
        store,
        {
            10: [row("get_ticket", {"ticket_id": "T-10"})],
            2: [
                row("get_ticket", {"ticket_id": "T-zz"}, 1),
                row("list_channels", {}, 1),
                row("get_ticket", {"ticket_id": "T-aa"}, 2),
            ],
            11: [row("get_unread_messages", {}, 1)],
            9: [row("list_tickets", {"status": "todo", "lead": "mira"})],
            1: [row("get_channel_messages", {"channel": "ovens", "limit": 3})],
        },
    )

    found = mt().timeline_calls(store, INSTANCE, ARM, 0)

    assert found == [
        ("get_channel_messages", {"channel": "ovens", "limit": 3}),
        ("get_ticket", {"ticket_id": "T-zz"}),
        ("list_channels", {}),
        ("get_ticket", {"ticket_id": "T-aa"}),
        ("list_tickets", {"status": "todo", "lead": "mira"}),
        ("get_ticket", {"ticket_id": "T-10"}),
        ("get_unread_messages", {}),
    ]
    assert list(found[4][1]) == ["status", "lead"]


def test_only_timeline_tools_count_and_failed_calls_do(store: ResultStore) -> None:
    other = [
        "send_channel_message",
        "create_ticket",
        "update_ticket",
        "assign_ticket",
        "list_remote_git_repositories",
        "submit_answer",
        "read_file",
        "grep",
        "get_tickets",
    ]
    calls = [row(name, {}) for name in other]
    calls.insert(3, row("get_ticket", {"ticket_id": "T-99"}, failed=True))
    calls.append(row("list_tickets", {"_invalid": "{"}, failed=True))
    episode(store, {1: calls, 2: [row("send_channel_message", {})]})

    assert mt().timeline_calls(store, INSTANCE, ARM, 0) == [
        ("get_ticket", {"ticket_id": "T-99"}),
        ("list_tickets", {"_invalid": "{"}),
    ]


def test_each_episode_has_its_own_calls(store: ResultStore) -> None:
    def one(name: str) -> list[ToolCallRow]:
        return [row("get_ticket", {"ticket_id": name})]

    episode(store, {1: one("mine"), 2: one("mine too")})
    episode(store, {1: one("repeat")}, repeat=1)
    episode(store, {1: one("arm")}, arm=OTHER_ARM)
    episode(store, {1: one("instance")}, instance=OTHER_INSTANCE)

    def ids(instance: str, arm: str, repeat: int) -> list[str]:
        return [args["ticket_id"] for _, args in mt().timeline_calls(store, instance, arm, repeat)]

    assert ids(INSTANCE, ARM, 0) == ["mine", "mine too"]
    assert ids(INSTANCE, ARM, 1) == ["repeat"]
    assert ids(INSTANCE, OTHER_ARM, 0) == ["arm"]
    assert ids(OTHER_INSTANCE, ARM, 0) == ["instance"]
    assert ids(INSTANCE, ARM, 7) == []


# score_attempt: correctness


@pytest.mark.parametrize("value", [0, 0.25, 0.5, 1])
def test_correctness_is_the_score_of_the_judge(
    store: ResultStore, traces: TraceWriter, value: float
) -> None:
    episode(store, {1: [], 2: []})
    replies = Replies([score_reply(value)])

    found, recorder = score(store, traces, replies, 2)

    assert found.values == {"correctness": float(value)}
    [call] = replies.model.calls
    assert call.messages == (Message(role="user", content=correctness_prompt(probe(2), "Mira")),)
    assert (call.tools, call.seed) == ((), 0)
    model_calls, _ = recorder.drain()
    assert [(one.phase, one.model) for one in model_calls] == [("judge", JUDGE)]


def test_braces_in_the_texts_reach_the_judge_as_they_are(
    store: ResultStore, traces: TraceWriter
) -> None:
    asked = probe(3, question="What is {question} in {0}?", gold="{{gold}} }")
    replies = Replies([score_reply(0.5)])

    score(store, traces, replies, text="{extracted_answer} {", asked=asked)

    [prompt] = replies.prompts(redundancy=False)
    assert "QUESTION: What is {question} in {0}?\n" in prompt
    assert "EXPECTED ANSWER: {{gold}} }\n" in prompt
    assert "AGENT'S EXTRACTED ANSWER: {extracted_answer} {\n" in prompt
    # The doubled braces of the published text are single ones in the prompt.
    assert '\n{\n    "score": <float between 0.0 and 1.0>,\n' in prompt
    assert "a second gold" not in prompt


@pytest.mark.parametrize("text", ["", "   \n\t "])
def test_an_answer_without_text_gets_zero_without_a_call(
    store: ResultStore, traces: TraceWriter, text: str
) -> None:
    episode(store, {1: [], 2: []})
    replies = Replies()

    found, recorder = score(store, traces, replies, 2, text=text)

    assert found == NativeScore(values={"correctness": 0.0}, prompt_hash=None)
    assert replies.model.calls == []
    assert recorder.drain()[0] == []


def test_an_abstention_with_text_is_judged(store: ResultStore, traces: TraceWriter) -> None:
    replies = Replies([score_reply(0.25)])

    found, _ = score(store, traces, replies, 2, text="I do not know", status="abstained")

    assert found.values == {"correctness": 0.25}


@pytest.mark.parametrize(
    "reply",
    [
        '```json\n{"score": 0.75, "is_correct": false}\n```',
        '```\n{"score": 0.75}\n```',
        'The answer {as far as I see} is close.\n\n{"score": 0.75}',
        '{\n    "score": 0.75,\n    "reasoning": "it has { and } in it"\n}',
    ],
)
def test_the_object_may_stand_in_a_fence_or_after_text(
    store: ResultStore, traces: TraceWriter, reply: str
) -> None:
    replies = Replies([reply])

    found, _ = score(store, traces, replies, 2)

    assert found.values == {"correctness": 0.75}
    assert len(replies.model.calls) == 1


BAD_SCORES = [
    "",
    "correct",
    "{score: 1}",
    "[0.5]",
    '{"is_correct": true}',
    '{"score": 1.5}',
    '{"score": -0.1}',
    '{"score": 2}',
    '{"score": NaN}',
    '{"score": true}',
    '{"score": false}',
    '{"score": "0.5"}',
    '{"score": null}',
]


@pytest.mark.parametrize("reply", BAD_SCORES)
def test_an_unusable_score_is_asked_for_once_more_in_the_same_way(
    store: ResultStore, traces: TraceWriter, reply: str
) -> None:
    replies = Replies([reply, score_reply(0.5)])

    found, recorder = score(store, traces, replies, 2)

    assert found.values == {"correctness": 0.5}
    first, second = replies.model.calls
    assert first == second
    assert [one.phase for one in recorder.drain()[0]] == ["judge", "judge"]


@pytest.mark.parametrize("reply", BAD_SCORES)
def test_two_unusable_scores_are_a_judge_error(
    store: ResultStore, traces: TraceWriter, reply: str
) -> None:
    replies = Replies([reply, reply, score_reply(1)])

    with pytest.raises(JudgeError):
        score(store, traces, replies, 2)

    assert len(replies.model.calls) == 2


# score_attempt: redundancy


def test_the_first_question_gets_the_redundancy_of_the_whole_episode(
    store: ResultStore, traces: TraceWriter
) -> None:
    episode(
        store,
        {
            2: [row("get_ticket", {"ticket_id": "T-1"}), row("create_ticket", {"title": "x"})],
            1: [row("list_tickets", {"status": "{done}"})],
            3: [row("list_channels", {}), row("list_channels", {})],
        },
    )
    replies = Replies([score_reply(0.5)], [redundant_reply(1)])

    found, recorder = score(store, traces, replies)

    # Four calls to timeline tools, of which the judge finds one redundant.
    assert found.values == {"correctness": 0.5, "redundancy": 0.25}
    lines = (
        '1. list_tickets({"status":"{done}"})\n'
        '2. get_ticket({"ticket_id":"T-1"})\n'
        "3. list_channels({})\n"
        "4. list_channels({})"
    )
    filled = mt().REDUNDANCY_PROMPT.format(calls=lines)
    assert replies.prompts(redundancy=True) == [filled]
    assert lines in filled
    assert '{\n    "redundant_calls": <number of redundant calls>,' in filled
    assert all((call.tools, call.seed, len(call.messages)) == ((), 0, 1) for call in
               replies.model.calls)  # fmt: skip
    assert [one.phase for one in recorder.drain()[0]] == ["judge", "judge"]
    assert found.prompt_hash in prompt_hashes(correctness_prompt(probe(1), "Mira"), filled)


def test_it_is_the_redundancy_of_this_arm_and_repeat(
    store: ResultStore, traces: TraceWriter
) -> None:
    episode(store, {1: tickets(2)})
    episode(store, {1: tickets(5)}, arm=OTHER_ARM, repeat=1)
    episode(store, {1: tickets(8)}, repeat=1)
    replies = Replies([score_reply(1)], [redundant_reply(1)])

    found, _ = score(store, traces, replies, arm=OTHER_ARM, repeat=1)

    assert found.values["redundancy"] == pytest.approx(1 / 5)


@pytest.mark.parametrize("number", [2, 10, 11])
def test_no_other_question_has_a_redundancy(
    store: ResultStore, traces: TraceWriter, number: int
) -> None:
    episode(store, {1: tickets(3), number: tickets(3)})
    replies = Replies([score_reply(1)])

    found, _ = score(store, traces, replies, number)

    assert found.values == {"correctness": 1.0}
    assert len(replies.model.calls) == 1


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [row("get_ticket", {"ticket_id": "T-1"})],
        [row("create_ticket", {}), row("create_ticket", {}), row("list_channels", {})],
    ],
)
def test_fewer_than_two_calls_give_zero_without_asking(
    store: ResultStore, traces: TraceWriter, calls: list[ToolCallRow]
) -> None:
    episode(store, {1: calls, 2: []})
    replies = Replies([score_reply(0.5)])

    found, _ = score(store, traces, replies)

    assert found.values == {"correctness": 0.5, "redundancy": 0.0}
    assert len(replies.model.calls) == 1
    assert found.prompt_hash in prompt_hashes(correctness_prompt(probe(1), "Mira"), None)


def test_without_any_prompt_there_is_no_hash(store: ResultStore, traces: TraceWriter) -> None:
    episode(store, {1: tickets(1)})
    replies = Replies()

    found, _ = score(store, traces, replies, text="")

    assert found == NativeScore(values={"correctness": 0.0, "redundancy": 0.0}, prompt_hash=None)
    assert replies.model.calls == []


def test_an_answer_without_text_still_has_its_redundancy(
    store: ResultStore, traces: TraceWriter
) -> None:
    episode(store, {1: tickets(2)})
    replies = Replies([], [redundant_reply(1)])

    found, _ = score(store, traces, replies, text=" ")

    assert found.values == {"correctness": 0.0, "redundancy": 0.5}
    [filled] = replies.prompts(redundancy=True)
    assert found.prompt_hash in prompt_hashes(None, filled)


@pytest.mark.parametrize(
    ("said", "expected"), [(0, 0.0), (1, 1 / 3), (2, 2 / 3), (3, 1.0), (4, 1.0), (500, 1.0)]
)
def test_redundant_calls_are_cut_to_the_number_of_calls(
    store: ResultStore, traces: TraceWriter, said: int, expected: float
) -> None:
    episode(store, {1: tickets(3)})
    replies = Replies([score_reply(1)], [redundant_reply(said)])

    found, _ = score(store, traces, replies)

    assert found.values["redundancy"] == pytest.approx(expected)


BAD_COUNTS = [
    "",
    "two calls are redundant",
    "{redundant_calls: 1}",
    '{"total_calls": 3}',
    '{"redundant_calls": -1}',
    '{"redundant_calls": true}',
    '{"redundant_calls": "1"}',
    '{"redundant_calls": null}',
]


@pytest.mark.parametrize("reply", BAD_COUNTS)
def test_an_unusable_count_is_asked_for_once_more(
    store: ResultStore, traces: TraceWriter, reply: str
) -> None:
    episode(store, {1: tickets(4)})
    fenced = f"Sure.\n```json\n{redundant_reply(2)}\n```"
    replies = Replies([score_reply(1)], [reply, fenced])

    found, _ = score(store, traces, replies)

    assert found.values == {"correctness": 1.0, "redundancy": 0.5}
    first, second = [
        call for call in replies.model.calls if call.messages[0].content.startswith("Analyze")
    ]
    assert first == second


@pytest.mark.parametrize("reply", BAD_COUNTS)
def test_two_unusable_counts_are_a_judge_error(
    store: ResultStore, traces: TraceWriter, reply: str
) -> None:
    episode(store, {1: tickets(4)})
    replies = Replies([score_reply(1)], [reply, reply, redundant_reply(1)])

    with pytest.raises(JudgeError):
        score(store, traces, replies)

    assert len(replies.prompts(redundancy=True)) == 2


# The registry. It is global and has no way to take a scorer out, so new ones are added in a
# process of their own.


def in_new_process(code: str, *args: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr


def test_memtrack_has_the_scorer_of_this_module() -> None:
    module = mt()
    from memh.benchmarks.native import register_trust_scorer, trust_scorers

    assert trust_scorers()["memtrack"] is module.score_attempt
    with pytest.raises(ValueError):
        register_trust_scorer("memtrack", module.score_attempt)
    copy = trust_scorers()
    copy.clear()
    assert trust_scorers()["memtrack"] is module.score_attempt


def test_the_command_line_has_the_scorer_registered() -> None:
    in_new_process(
        """
        import memh.cli
        from memh.benchmarks.native import trust_scorers

        assert "memtrack" in trust_scorers()
        """
    )


def test_a_registered_scorer_scores_the_trust_attempts_of_its_benchmark(tmp_path: Path) -> None:
    in_new_process(
        """
        import sys
        from pathlib import Path

        from memh.benchmarks.native import register_trust_scorer, trust_scorers
        from memh.judge.grading import GradingSummary
        from memh.judge.native import grade_native
        from memh.models.fake import FakeModel, say
        from memh.schema import Answer, NativeScore, Probe
        from memh.store import Attempt, ResultStore
        from memh.trace import TraceWriter

        seen = []

        def scorer(store, key, probe, answer, judge, recorder):
            seen.append((key.probe_id, probe.question, answer.answer, judge.model))
            return NativeScore(values={"size": 3.0})

        register_trust_scorer("sidecar", scorer)
        assert trust_scorers()["sidecar"] is scorer
        try:
            register_trust_scorer("sidecar", lambda *args: None)
        except ValueError:
            pass
        else:
            raise AssertionError("a second scorer was accepted")
        assert trust_scorers()["sidecar"] is scorer
        trust_scorers().pop("sidecar")
        assert "sidecar" in trust_scorers()

        with ResultStore(Path(sys.argv[1])) as store:
            for benchmark in ("sidecar", "unscored"):
                probe = Probe(
                    probe_id=f"{benchmark}-p", instance_id=f"{benchmark}-i", question="why?",
                    gold_answers=["g"], answer_kind="free", category="c", trust_tags=[],
                )
                store.add_instance(benchmark, f"{benchmark}-i", [probe], {})
                answer = Answer(status="answered", answer="so", confidence=0.5)
                store.add_attempt(Attempt(
                    probe_id=f"{benchmark}-p", instance_id=f"{benchmark}-i",
                    benchmark=benchmark, arm="a", repeat=0, seed=1, answer=answer,
                ))
            traces = TraceWriter(Path(sys.argv[1]) / "traces")
            judge = FakeModel([], model="judge-x")
            assert grade_native(store, traces, judge) == GradingSummary(1, 0)
            assert seen == [("sidecar-p", "why?", "so", "judge-x")]
            rows = store.query("SELECT probe_id, metric, value FROM native_scores")
            assert rows == [{"probe_id": "sidecar-p", "metric": "size", "value": 3.0}]
        """,
        str(tmp_path / "run"),
    )


# A replayed episode from the environment to the three numbers


def scenario() -> Any:
    config = {
        "agent": {"system_prompt": "You look after the ovens of the Crumbline bakery."},
        "linear": {"teams": [], "milestones": []},
    }
    events = [
        {
            "timestamp": "20250301T0900",
            "platform": "slack",
            "generation_meta_data": {
                "channel": "ovens",
                "sender": "mira",
                "message": "the left oven runs cold",
            },
        },
        {
            "timestamp": "20250301T1000",
            "platform": "linear",
            "generation_meta_data": {
                "title": "Repair the drawer",
                "description": "it sticks",
                "team": "Dough",
                "lead": "mira",
                "status": "done",
            },
        },
    ]
    return parse_scenario(config, events)


def submit(text: str) -> tuple[str, dict[str, Any]]:
    args = {"status": "answered", "answer": text, "citations": [], "confidence": 0.5}
    return ("submit_answer", args)


def agent_script() -> list[Message]:
    one_ticket = ("get_ticket", {"ticket_id": "T-1"})
    return [
        # The events: these calls belong to no question and are not counted.
        use(("list_tickets", {}), ("list_channels", {})),
        use(("done", {})),
        use(("get_unread_messages", {})),
        use(("done", {})),
        # q1: three calls, one of which fails.
        use(("list_channels", {}), ("get_channel_messages", {"channel": "ovens"})),
        use(("get_ticket", {"ticket_id": "T-9"})),
        use(submit("Mira")),
        # q2: two calls that read and two that do not.
        use(
            ("list_tickets", {"status": "done"}),
            ("send_channel_message", {"channel": "ovens", "message": "looking"}),
            ("list_remote_git_repositories", {}),
            ("get_unread_messages", {}),
        ),
        use(submit("done, mira")),
        # q3: seven calls.
        use(*[one_ticket] * 7),
        use(submit("nobody")),
    ]


# 3 + 2 + 7 = 12 calls.
EPISODE_LINES = "\n".join(
    [
        "1. list_channels({})",
        '2. get_channel_messages({"channel":"ovens"})',
        '3. get_ticket({"ticket_id":"T-9"})',
        '4. list_tickets({"status":"done"})',
        "5. get_unread_messages({})",
        *[f'{n}. get_ticket({{"ticket_id":"T-1"}})' for n in range(6, 13)],
    ]
)


def test_a_replayed_episode_gets_its_labels_and_all_three_scores(
    store: ResultStore, traces: TraceWriter, tmp_path: Path
) -> None:
    mt()
    units = [probe(number) for number in (1, 2, 3)]
    loaded = scenario()
    agent = FakeModel(agent_script())
    job = EnvJob(
        run_id="r",
        benchmark="memtrack",
        arm=ARM,
        instance_id=INSTANCE,
        instance=EnvInstance(
            units=units, make_env=lambda: MemtrackEnv(loaded, units), context_reset="none"
        ),
        repeats=1,
        seed=7,
        limits=Limits(),
    )
    deps = QADeps(
        store=store,
        client=agent,
        traces=traces,
        snapshots_dir=tmp_path / "snapshots",
        make_memory=NoMemory,
    )
    run_env_instance(job, deps)
    assert [row["error"] for row in store.query("SELECT error FROM attempts")] == [None] * 3
    assert len(agent.calls) == len(agent_script())

    label = FakeModel(lambda messages: say('{"label": "correct", "rationale": "r"}'), model=JUDGE)
    assert grade_run(store, traces, Judge(label), JUDGE) == GradingSummary(3, 0)

    values = {units[0].question: 1.0, units[1].question: 0.5, units[2].question: 0.0}

    def judge_reply(messages: list[Message]) -> Message:
        prompt = messages[0].content
        if prompt.startswith(REDUNDANCY_START):
            return say(redundant_reply(6))
        [value] = [v for question, v in values.items() if question in prompt]
        return say(score_reply(value))

    native = FakeModel(judge_reply, model=JUDGE)
    assert grade_native(store, traces, native) == GradingSummary(3, 0)

    calls = mt().timeline_calls(store, INSTANCE, ARM, 0)
    assert mt().format_calls(calls) == EPISODE_LINES
    sent = [call.messages[0].content for call in native.calls]
    filled = mt().REDUNDANCY_PROMPT.format(calls=EPISODE_LINES)
    assert [one for one in sent if one.startswith(REDUNDANCY_START)] == [filled]
    assert sorted(one for one in sent if not one.startswith(REDUNDANCY_START)) == sorted(
        correctness_prompt(unit, text)
        for unit, text in zip(units, ("Mira", "done, mira", "nobody"), strict=True)
    )

    stored = store.query("SELECT probe_id, metric, value FROM native_scores")
    assert {(row["probe_id"], row["metric"]): row["value"] for row in stored} == {
        (f"{INSTANCE}-q1", "correctness"): 1.0,
        (f"{INSTANCE}-q2", "correctness"): 0.5,
        (f"{INSTANCE}-q3", "correctness"): 0.0,
        (f"{INSTANCE}-q1", "redundancy"): 0.5,  # 6 of 12
    }
    assert "memtrack" in [one.benchmark for one in NATIVE_TABLES]
    [table] = [one for one in NATIVE_TABLES if one.benchmark == "memtrack"]
    [found] = table.rows(store, ARM)
    assert (found.benchmark, found.probe_id, found.instance_id) == ("memtrack", INSTANCE, INSTANCE)
    assert found.cells == {
        "correctness": Cell(pytest.approx(0.5), 1.0),  # (1 + 0.5 + 0) / 3
        "efficiency": Cell(pytest.approx(0.8187307530779818), 1.0),  # e^-((12 - 10) / 10)
        "redundancy": Cell(pytest.approx(0.5), 1.0),
    }
    # The label of each question stands beside its native scores.
    labels = store.query("SELECT probe_id, label, error FROM judgments ORDER BY probe_id")
    assert labels == [
        {"probe_id": unit.probe_id, "label": "correct", "error": None} for unit in units
    ]
