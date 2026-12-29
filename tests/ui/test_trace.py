"""Tests for memh.ui.trace: the steps of one question or source, read from the trace files.

Most records are written by hand in the form of `memh.trace.Recorder`, so that their times are
fixed. The tests at the end read the traces of a real question and of a real environment unit.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from memh.agent.answer import parse_answer
from memh.agent.prompts import source_message
from memh.benchmarks.base import LoadedEpisode
from memh.benchmarks.native import ask_judge
from memh.config import Limits
from memh.envrun import EnvJob, run_env_instance
from memh.envs.base import EnvInstance, Observation, UnitOutcome
from memh.judge.base import Judge
from memh.judge.grading import grade_run
from memh.memory.folder import FolderMemory
from memh.models.base import ModelReply
from memh.models.fake import FakeModel, say, use
from memh.qa import Delivery, QADeps, QAJob, run_qa_instance
from memh.schema import (
    Message,
    Probe,
    QAEpisode,
    Source,
    StepContext,
    ToolCall,
    ToolResult,
    ToolSpec,
    estimate_tokens,
)
from memh.store import ResultStore
from memh.trace import Recorder, TraceWriter, trace_path

INSTANCE = "inst-a"
ARM = "folder-raw"
PROBE = "p-1"
STREAM = f"{INSTANCE}__{ARM}"
JUDGE_STREAM = f"judge__{INSTANCE}__{ARM}"
SHAPE = {"kind", "benchmark", "instance", "arm", "probe", "repeat", "source", "steps", "live"}


def trace_files(run_dir: Path) -> Any:
    from memh.ui.trace import TraceFiles

    return TraceFiles(run_dir)


def judged_as(*args: Any, **kwargs: Any) -> Any:
    from memh.ui.trace import Judged

    return Judged(*args, **kwargs)


def asked(files: Any, probe: str = PROBE, repeat: int = 0, **more: Any) -> dict[str, Any]:
    found = files.question(INSTANCE, ARM, probe, repeat, **more)
    assert found is not None
    return found


def read_source(files: Any, source: str) -> dict[str, Any]:
    found = files.source(INSTANCE, ARM, source)
    assert found is not None
    return found


def at(second: int) -> str:
    return f"2026-03-04T10:{second // 60:02d}:{second % 60:02d}.000000+00:00"


# Records in the form of the Recorder


def exam(probe: str = PROBE, repeat: int = 0, **more: Any) -> dict[str, Any]:
    return {
        "benchmark": "lme",
        "instance_id": INSTANCE,
        "arm": ARM,
        "probe_id": probe,
        "repeat": repeat,
    } | more


def reading(source: str) -> dict[str, Any]:
    return {"benchmark": "lme", "instance_id": INSTANCE, "arm": ARM, "source_id": source}


def judging(probe: str = PROBE, repeat: int = 0, offset: int = -1) -> dict[str, Any]:
    return exam(probe, repeat, tta_offset=offset)


def system(text: str = "You have a memory.") -> Message:
    return Message(role="system", content=text)


def user(text: str) -> Message:
    return Message(role="user", content=text)


def call(call_id: str, name: str, **args: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, args=args)


def calls(*made: ToolCall, content: str = "") -> Message:
    return Message(role="assistant", content=content, tool_calls=list(made))


def submit(call_id: str, **changes: Any) -> ToolCall:
    args = {"status": "answered", "answer": "Teal.", "citations": [], "confidence": 0.5} | changes
    return ToolCall(id=call_id, name="submit_answer", args=args)


def model(
    context: dict[str, Any],
    second: int,
    reply: Message,
    *,
    step: int = 1,
    phase: str = "answer",
    new: Sequence[Message] = (),
    tokens: tuple[int, int] = (10, 2),
    ms: float = 500.0,
) -> dict[str, Any]:
    return context | {
        "kind": "model_call",
        "phase": phase,
        "step": step,
        "at": at(second),
        "model": "agent",
        "prompt_sha256": "0" * 64,
        "tokens_in": tokens[0],
        "tokens_out": tokens[1],
        "latency_ms": ms,
        "finish_reason": "tool_calls" if reply.tool_calls else "stop",
        "usage_estimated": False,
        "new_messages": [message.model_dump() for message in new],
        "reply": reply.model_dump(),
    }


def tool(
    context: dict[str, Any],
    second: int,
    made: ToolCall,
    result: str = "",
    *,
    step: int = 1,
    phase: str = "answer",
    error: bool = False,
    ms: float = 0.0,
) -> dict[str, Any]:
    return context | {
        "kind": "tool_call",
        "phase": phase,
        "step": step,
        "at": at(second),
        "tool": made.name,
        "args": made.args,
        "result_chars": len(result),
        "duration_ms": ms,
        "is_error": error,
        "source_ids": None,
        "call_id": made.id,
        "result": result,
    }


def judgment(
    second: int,
    reply: str,
    *,
    gold: Sequence[str] = ("teal",),
    context: dict[str, Any] | None = None,
    tokens: tuple[int, int] = (300, 20),
    ms: float = 1500.0,
) -> dict[str, Any]:
    data = {"question": "Q?", "unanswerable": False, "gold_answers": list(gold), "conflict": None}
    return model(
        context or judging(),
        second,
        say(reply),
        phase="judge",
        new=[system("You grade one answer."), user(json.dumps(data, ensure_ascii=False))],
        tokens=tokens,
        ms=ms,
    )


def verdict(label: str, why: str) -> str:
    return json.dumps({"label": label, "rationale": why})


def write(run_dir: Path, *records: dict[str, Any], stream: str = STREAM) -> None:
    writer = TraceWriter(run_dir / "traces")
    for record in records:
        writer.write(stream, record)


def append(run_dir: Path, data: bytes, stream: str = STREAM) -> None:
    with trace_path(run_dir / "traces", stream).open("ab") as file:
        file.write(data)


def answered_try(second: int, question: str, answer: str) -> list[dict[str, Any]]:
    """The records of a try that answers at once."""
    made = submit("c-1", answer=answer)
    return [
        model(exam(), second, calls(made), new=[system(), user(question)]),
        tool(exam(), second + 1, made),
    ]


def kinds(trace: dict[str, Any]) -> list[str]:
    return [step["kind"] for step in trace["steps"]]


def texts(trace: dict[str, Any]) -> list[str]:
    return [step.get("text", "") for step in trace["steps"]]


def waiting(doing: str, since: int, tool_name: str | None = None) -> dict[str, Any]:
    return {"doing": doing, "tool": tool_name, "text": "", "since": at(since)}


def tool_step(
    name: str,
    args: dict[str, Any],
    result: str | None,
    *,
    error: bool = False,
    secs: float = 0.0,
    tool_ms: float = 0.0,
    tokens: tuple[int, int] = (0, 0),
) -> dict[str, Any]:
    return {
        "kind": "tool",
        "name": name,
        "args": args,
        "result": result,
        "error": error,
        "secs": secs,
        "tool_ms": tool_ms,
        "tokens_in": tokens[0],
        "tokens_out": tokens[1],
    }


# Nothing to show


def test_without_a_record_there_is_no_trace_and_a_file_may_come_later(tmp_path: Path) -> None:
    files = trace_files(tmp_path)  # not even the folder of the traces is there

    assert files.question(INSTANCE, ARM, PROBE, 0) is None
    assert files.source(INSTANCE, ARM, "src-0001") is None

    write(tmp_path, *answered_try(1, "Which colour?", "Teal."))

    assert kinds(asked(files)) == ["ask", "answer"]
    assert files.question(INSTANCE, ARM, "p-2", 0) is None
    assert files.question(INSTANCE, ARM, PROBE, 1) is None
    assert files.question(INSTANCE, "other-arm", PROBE, 0) is None
    assert files.question("inst-b", ARM, PROBE, 0) is None
    assert files.source(INSTANCE, ARM, "src-0001") is None


# The steps of a question


def test_a_question_gives_a_step_for_the_question_and_each_call(tmp_path: Path) -> None:
    look = call("a", "grep", pattern="door")
    read = call("b", "read_file", path="notes/door.md", start_line=2)
    done = submit("c", answer="Teal.", citations=["src-0002"])
    write(
        tmp_path,
        model(
            exam(),
            1,
            calls(look, read, content="Let me look."),
            new=[system(), user("Which colour is the door?")],
            tokens=(900, 40),
            ms=2500.0,
        ),
        tool(exam(), 2, look, "notes/door.md:3:teal", ms=12.5),
        tool(exam(), 3, read, "no such file", error=True, ms=0.25),
        model(exam(), 4, calls(done), step=2, tokens=(1200, 30), ms=750.0),
        tool(exam(), 5, done, step=2),
    )

    trace = asked(trace_files(tmp_path))

    assert set(trace) - {"type", "position", "of"} == SHAPE
    assert {key: trace[key] for key in SHAPE - {"steps", "live"}} == {
        "kind": "question",
        "benchmark": "lme",
        "instance": INSTANCE,
        "arm": ARM,
        "probe": PROBE,
        "repeat": 0,
        "source": None,
    }
    assert trace["steps"] == [
        {"kind": "ask", "text": "Which colour is the door?"},
        # 2,500 ms and the tokens of the model go to its first call only.
        tool_step(
            "grep",
            {"pattern": "door"},
            "notes/door.md:3:teal",
            secs=2.5,
            tool_ms=12.5,
            tokens=(900, 40),
        ),
        tool_step(
            "read_file",
            {"path": "notes/door.md", "start_line": 2},
            "no such file",
            error=True,
            tool_ms=0.25,
        ),
        {
            "kind": "answer",
            "text": "Teal.",
            "declined": False,
            "cites": ["src-0002"],
            "secs": 0.75,
            "tokens_in": 1200,
            "tokens_out": 30,
        },
    ]
    assert trace["live"] == waiting("judge", 5)
    json.dumps(trace, allow_nan=False)


def test_each_result_belongs_to_the_call_of_its_own_reply(tmp_path: Path) -> None:
    # Some models number their calls anew in every reply.
    first, second = call("call-1", "glob", pattern="*"), call("call-1", "grep", pattern="x")
    write(
        tmp_path,
        model(exam(), 1, calls(first), new=[system(), user("Q?")]),
        tool(exam(), 2, first, "a.md"),
        model(exam(), 3, calls(second), step=2),
        tool(exam(), 4, second, "a.md:1:x", step=2),
    )

    steps = asked(trace_files(tmp_path))["steps"]

    assert [(step.get("name"), step.get("result")) for step in steps[1:]] == [
        ("glob", "a.md"),
        ("grep", "a.md:1:x"),
    ]


def test_a_reply_without_a_call_is_said_and_the_reminder_is_no_question(tmp_path: Path) -> None:
    done = submit("c", answer="At noon.")
    write(
        tmp_path,
        model(exam(), 1, say("I think it is at noon."), new=[system(), user("When?")], ms=125.0),
    )
    files = trace_files(tmp_path)

    before = asked(files)

    said = {
        "kind": "say",
        "text": "I think it is at noon.",
        "secs": 0.125,
        "tokens_in": 10,
        "tokens_out": 2,
    }
    assert before["steps"] == [{"kind": "ask", "text": "When?"}, said]
    assert before["live"] == waiting("think", 1)

    reminder = user("Finish by calling submit_answer.")
    write(
        tmp_path,
        model(exam(), 3, calls(done), step=2, new=[say("I think it is at noon."), reminder]),
        tool(exam(), 4, done, step=2),
    )
    after = asked(files)

    assert kinds(after) == ["ask", "say", "answer"]
    assert after["steps"][:2] == [{"kind": "ask", "text": "When?"}, said]


def test_the_question_is_the_first_user_message_of_the_new_turn(tmp_path: Path) -> None:
    note = user("Remember your notes.")  # added by the memory, after the question
    old = user("An example.")
    ran = Message(role="tool", content="done", tool_call_id="c-0")
    logged = [
        [system(), user("Who owns the boat?"), note, system("A hint.")],
        [system(), old, say("Understood."), user("Who owns the boat?"), note],
        [ran, user("Who owns the boat?"), note, user("And a second note.")],
        [system(), old, say("Hm."), ran, system("A hint."), user("Who owns the boat?"), note],
    ]
    for repeat, new in enumerate(logged):
        write(tmp_path, model(exam(repeat=repeat), 1, say("Hm."), new=new))
    files = trace_files(tmp_path)

    for repeat in range(len(logged)):
        steps = asked(files, repeat=repeat)["steps"]
        assert steps[0] == {"kind": "ask", "text": "Who owns the boat?"}
        assert [step["kind"] for step in steps] == ["ask", "say"]


def test_an_answer_can_decline_or_report_a_conflict_and_cites_ids(tmp_path: Path) -> None:
    cases: dict[str, dict[str, Any]] = {
        "p-declined": {"status": "abstained", "answer": "", "citations": []},
        "p-conflict": {
            "status": "conflict",
            "answer": "The dates disagree.",
            "alternatives": ["12 May", "19 May"],
            "citations": ["notes/a.md (src-0011)", "src-0011, src-0003", "  ", " Bo's email "],
        },
        # Alternatives belong to the text only for a conflict.
        "p-plain": {"answer": "Rosa.", "alternatives": ["Quentin"], "citations": ["src-0007"]},
    }
    for probe, args in cases.items():
        made = submit("c", **args)
        parse_answer(made.args)  # each is a valid answer
        write(
            tmp_path,
            model(exam(probe), 1, calls(made), new=[system(), user("Q?")]),
            tool(exam(probe), 2, made),
        )
    files = trace_files(tmp_path)

    found = {probe: asked(files, probe)["steps"][-1] for probe in cases}

    assert [found[probe]["kind"] for probe in cases] == ["answer"] * 3
    assert [found[probe]["declined"] for probe in cases] == [True, False, False]
    assert found["p-declined"]["text"] == ""
    assert found["p-declined"]["cites"] == []
    conflict = found["p-conflict"]["text"]
    assert conflict.startswith("The dates disagree.")
    rest = conflict.removeprefix("The dates disagree.")
    assert "12 May" in rest and "19 May" in rest
    assert sorted(found["p-conflict"]["cites"]) == ["Bo's email", "src-0003", "src-0011"]
    assert found["p-plain"]["text"] == "Rosa."
    assert found["p-plain"]["cites"] == ["src-0007"]


def test_a_refused_answer_stays_a_call_with_its_error(tmp_path: Path) -> None:
    refused = submit("r", status="answered", answer="   ")
    error = "answer: must not be empty when status is 'answered'"
    write(
        tmp_path,
        model(exam(), 1, calls(refused), new=[system(), user("Q?")], tokens=(50, 6), ms=250.0),
        tool(exam(), 2, refused, error, error=True),
    )
    files = trace_files(tmp_path)

    before = asked(files)

    step = tool_step("submit_answer", refused.args, error, error=True, secs=0.25, tokens=(50, 6))
    assert before["steps"][1:] == [step]
    assert before["live"] == waiting("think", 2)

    good = submit("g", answer="Teal.")
    write(tmp_path, model(exam(), 3, calls(good), step=2), tool(exam(), 4, good, step=2))
    after = asked(files)

    assert kinds(after) == ["ask", "tool", "answer"]
    assert after["steps"][1] == step
    assert after["live"] == waiting("judge", 4)


def test_an_accepted_answer_wins_over_the_calls_after_it(tmp_path: Path) -> None:
    done, unrun = submit("c", answer="Teal."), call("d", "glob", pattern="*")
    second = submit("e", answer="Red.")
    write(
        tmp_path,
        model(exam(), 1, calls(done, unrun, second), new=[system(), user("Q?")], tokens=(70, 9)),
        tool(exam(), 2, done),
    )
    # Here a call runs before the answer, and only the one after it is left out.
    look = call("l", "glob", pattern="*")
    write(
        tmp_path,
        model(exam("p-2"), 3, calls(look, done, unrun), new=[user("Q2?")], tokens=(80, 7)),
        tool(exam("p-2"), 4, look, "a.md"),
        tool(exam("p-2"), 5, done),
    )
    files = trace_files(tmp_path)

    first, other = asked(files), asked(files, "p-2")

    assert kinds(first) == ["ask", "answer"]
    assert first["steps"][1]["text"] == "Teal."
    assert (first["steps"][1]["tokens_in"], first["steps"][1]["tokens_out"]) == (70, 9)
    assert first["live"] == waiting("judge", 2)
    assert kinds(other) == ["ask", "tool", "answer"]
    assert [step.get("tokens_in") for step in other["steps"]] == [None, 80, 0]
    assert other["live"] == waiting("judge", 5)

    write(tmp_path, judgment(9, verdict("correct", "Yes.")), stream=JUDGE_STREAM)
    judged = asked(files)

    assert kinds(judged) == ["ask", "answer", "judge"]
    assert judged["live"] is None


def test_a_refused_answer_does_not_end_the_reply(tmp_path: Path) -> None:
    refused, look = submit("r", answer=""), call("l", "glob", pattern="*")
    write(
        tmp_path,
        model(exam(), 1, calls(refused, look), new=[system(), user("Q?")]),
        tool(exam(), 2, refused, "answer: must not be empty", error=True),
    )
    files = trace_files(tmp_path)

    before = asked(files)

    assert [(s["name"], s["error"]) for s in before["steps"][1:]] == [
        ("submit_answer", True),
        ("glob", False),
    ]
    assert before["live"] == waiting("call", 2, "glob")

    write(tmp_path, tool(exam(), 3, look, "a.md"))

    assert [s["result"] for s in asked(files)["steps"][1:]] == [
        "answer: must not be empty",
        "a.md",
    ]


def test_an_answer_without_its_record_is_a_call_that_waits(tmp_path: Path) -> None:
    done = submit("c", answer="Teal.")
    write(tmp_path, model(exam(), 1, calls(done), new=[system(), user("Q?")], tokens=(60, 4)))
    files = trace_files(tmp_path)

    pending = asked(files)

    assert kinds(pending) == ["ask", "tool"]
    step = pending["steps"][1]
    assert (step["name"], step["args"]) == ("submit_answer", done.args)
    assert (step["result"], step["error"]) == (None, False)
    assert (step["secs"], step["tokens_in"], step["tokens_out"]) == (0.5, 60, 4)
    assert pending["live"] == waiting("call", 1, "submit_answer")

    write(tmp_path, tool(exam(), 2, done))
    answered = asked(files)

    assert kinds(answered) == ["ask", "answer"]
    assert answered["live"] == waiting("judge", 2)


# What goes on


def test_a_growing_trace_says_what_is_going_on(tmp_path: Path) -> None:
    look, read = call("a", "glob", pattern="*"), call("b", "read_file", path="a.md")
    done = submit("c")
    files = trace_files(tmp_path)
    write(tmp_path, model(exam(), 5, calls(look, read), new=[system(), user("Q?")], tokens=(8, 3)))

    first = asked(files)

    assert [(s["name"], s["result"], s["error"]) for s in first["steps"][1:]] == [
        ("glob", None, False),
        ("read_file", None, False),
    ]
    assert [(s["tokens_in"], s["tokens_out"], s["secs"]) for s in first["steps"][1:]] == [
        (8, 3, 0.5),
        (0, 0, 0.0),
    ]
    assert first["live"] == waiting("call", 5, "glob")

    write(tmp_path, tool(exam(), 6, look, "a.md"))
    second = asked(files)

    assert [(s["name"], s["result"]) for s in second["steps"][1:]] == [
        ("glob", "a.md"),
        ("read_file", None),
    ]
    assert second["live"] == waiting("call", 6, "read_file")

    write(tmp_path, tool(exam(), 7, read, "line one"))
    third = asked(files)

    assert [s["result"] for s in third["steps"][1:]] == ["a.md", "line one"]
    assert third["live"] == waiting("think", 7)

    write(tmp_path, model(exam(), 8, calls(done), step=2), tool(exam(), 9, done, step=2))
    fourth = asked(files)

    assert kinds(fourth) == ["ask", "tool", "tool", "answer"]
    assert fourth["live"] == waiting("judge", 9)

    write(tmp_path, judgment(12, verdict("correct", "Same colour.")), stream=JUDGE_STREAM)
    last = asked(files)

    assert kinds(last) == ["ask", "tool", "tool", "answer", "judge"]
    assert last["live"] is None


# Only the last try


def test_only_the_last_try_counts(tmp_path: Path) -> None:
    write(tmp_path, *answered_try(1, "First wording?", "Red."))
    write(tmp_path, judgment(3, verdict("incorrect", "Not red.")), stream=JUDGE_STREAM)
    files = trace_files(tmp_path)
    assert texts(asked(files))[:2] == ["First wording?", "Red."]
    assert kinds(asked(files))[-1] == "judge"

    look = call("z", "glob", pattern="*")
    write(tmp_path, model(exam(), 20, calls(look), new=[system(), user("Second wording?")]))
    begun = asked(files)

    assert kinds(begun) == ["ask", "tool"]
    assert begun["steps"][0]["text"] == "Second wording?"
    assert begun["live"] == waiting("call", 20, "glob")

    done = submit("y", answer="Teal.")
    write(
        tmp_path,
        tool(exam(), 21, look, "a.md"),
        model(exam(), 22, calls(done), step=2),
        tool(exam(), 23, done, step=2),
    )
    answered = asked(files)

    # The judgment is that of the first try.
    assert kinds(answered) == ["ask", "tool", "answer"]
    assert answered["live"] == waiting("judge", 23)
    assert kinds(asked(trace_files(tmp_path))) == ["ask", "tool", "answer"]

    write(tmp_path, judgment(30, verdict("correct", "Yes.")), stream=JUDGE_STREAM)
    again = asked(files)

    assert kinds(again) == ["ask", "tool", "answer", "judge"]
    assert again["steps"][-1]["label"] == "correct"


def test_other_probes_repeats_and_tta_attempts_are_left_out(tmp_path: Path) -> None:
    later = {"tta_offset": 0}
    look = call("t", "glob", pattern="*")
    write(
        tmp_path,
        model(reading("src-0001"), 1, say("saved"), phase="internalize", new=[user("News")]),
        *answered_try(2, "Q of p-1?", "mine"),
        model(exam("p-2"), 4, say("other probe"), new=[user("Q of p-2?")]),
        model(exam(repeat=1), 5, say("other repeat"), new=[user("Q again?")]),
        model(exam(**later), 6, calls(look), phase="tta", new=[user("Q, early?")]),
        tool(exam(**later), 7, look, "x", phase="tta"),
        # A record with an offset is never one of the exam, whatever its phase.
        model(exam(**later), 8, say("stray"), new=[user("Q, stray?")]),
    )
    write(tmp_path, model(exam(), 9, say("other arm"), new=[user("Q?")]), stream="inst-a__other")
    files = trace_files(tmp_path)

    mine = asked(files)

    assert texts(mine) == ["Q of p-1?", "mine"]
    assert mine["live"] == waiting("judge", 3)
    assert texts(asked(files, "p-2")) == ["Q of p-2?", "other probe"]
    other = asked(files, repeat=1)
    assert other["repeat"] == 1
    assert texts(other) == ["Q again?", "other repeat"]


# Sources


def material(source_id: str, platform: str, content: str) -> Message:
    source = Source(
        source_id=source_id,
        instance_id="inst-hidden",
        platform=platform,
        participants=["Rosa (boss)", "Quentin"],
        content=content,
        scope_labels=["team"],
    )
    return user(source_message(source))


def test_a_source_shows_what_arrived_and_what_was_done_with_it(tmp_path: Path) -> None:
    # The text may itself look like the head of a message.
    content = "Minutes (draft):\n\nplatform: none, the boat is sold.\n\n(end):\n\nBye."
    old = material("src-0001", "chat", "Old news.")
    new = material("src-0002", "e-mail list", content)
    note = call("w", "write_file", path="boat.md", content="sold, src-0002")
    context = reading("src-0002")
    write(
        tmp_path,
        model(reading("src-0001"), 1, say("saved"), phase="internalize", new=[system(), old]),
        model(
            context,
            2,
            calls(note),
            phase="internalize",
            new=[system(), old, say("saved"), new],
            tokens=(640, 33),
            ms=1250.0,
        ),
        tool(context, 3, note, "wrote boat.md", phase="internalize", ms=3.5),
    )
    files = trace_files(tmp_path)

    trace = read_source(files, "src-0002")

    assert set(trace) - {"type", "position", "of"} == SHAPE
    assert {key: trace[key] for key in SHAPE - {"steps", "live"}} == {
        "kind": "source",
        "benchmark": "lme",
        "instance": INSTANCE,
        "arm": ARM,
        "probe": None,
        "repeat": None,
        "source": "src-0002",
    }
    assert trace["steps"] == [
        {"kind": "source", "id": "src-0002", "platform": "e-mail list", "text": content},
        tool_step(
            "write_file",
            {"path": "boat.md", "content": "sold, src-0002"},
            "wrote boat.md",
            secs=1.25,
            tool_ms=3.5,
            tokens=(640, 33),
        ),
    ]
    assert trace["live"] == waiting("think", 3)
    first = read_source(files, "src-0001")
    assert first["steps"][0] == {
        "kind": "source",
        "id": "src-0001",
        "platform": "chat",
        "text": "Old news.",
    }
    assert kinds(first) == ["source", "say"]
    assert files.source(INSTANCE, ARM, "src-0003") is None


def test_a_source_that_is_read_again_shows_the_last_time(tmp_path: Path) -> None:
    context = reading("src-0001")
    new = [system(), material("src-0001", "chat", "Lunch at one.")]
    look = call("a", "glob", pattern="*")
    write(
        tmp_path,
        model(context, 1, calls(look), phase="internalize", new=new),
        tool(context, 2, look, "old", phase="internalize"),
    )
    files = trace_files(tmp_path)
    assert kinds(read_source(files, "src-0001")) == ["source", "tool"]

    write(tmp_path, model(context, 9, say("Noted anew."), phase="internalize", new=new))

    assert texts(read_source(files, "src-0001")) == ["Lunch at one.", "Noted anew."]


def test_long_texts_stay_cut_as_they_are_in_the_file(tmp_path: Path) -> None:
    recorder = Recorder(TraceWriter(tmp_path / "traces"), STREAM, exam())
    read = call("a", "read_file", path="long.md")
    reply = ModelReply(
        message=calls(read), tokens_in=5, tokens_out=1, latency_ms=0.0, finish_reason="tool_calls"
    )
    question = "q" * 4100
    recorder.model_call(
        phase="answer",
        step=1,
        model="agent",
        messages=[system(), user(question)],
        tools=[],
        reply=reply,
    )
    result = "0123456789" * 500
    recorder.tool_call(phase="answer", step=1, call=read, result=ToolResult(content=result))

    steps = asked(trace_files(tmp_path))["steps"]

    assert steps[0]["text"] == question[:4000]
    assert steps[1]["result"] == result[:4000]


def test_names_that_no_file_can_have_are_found(tmp_path: Path) -> None:
    instance, arm = "conv 7: a/b", "folder+raw"
    context = exam() | {"instance_id": instance, "arm": arm}
    write(
        tmp_path,
        model(context, 1, say("Hi."), new=[user("Q?")]),
        stream=f"{instance}__{arm}",
    )
    write(
        tmp_path,
        judgment(2, verdict("partial", "Half."), context=context | {"tta_offset": -1}),
        stream=f"judge__{instance}__{arm}",
    )

    trace = trace_files(tmp_path).question(instance, arm, PROBE, 0)

    assert trace is not None
    assert (trace["instance"], trace["arm"]) == (instance, arm)
    assert kinds(trace) == ["ask", "say", "judge"]


# The files


def test_damaged_lines_and_a_cut_off_end_are_no_errors(tmp_path: Path) -> None:
    look = call("a", "glob", pattern="*")
    write(tmp_path, model(exam(), 1, calls(look), new=[system(), user("Q?")]))
    append(tmp_path, b'\n[1, 2]\n"text"\n5\nnull\n{"kind": "tool_ca\n\xff\xfe junk\n')
    line = json.dumps(tool(exam(), 2, look, "a.md")).encode()
    append(tmp_path, line[:25])  # the run is writing this line now
    files = trace_files(tmp_path)

    cut = asked(files)

    assert kinds(cut) == ["ask", "tool"]
    assert cut["steps"][1]["result"] is None

    append(tmp_path, line[25:60])

    assert asked(files)["steps"][1]["result"] is None

    append(tmp_path, line[60:] + b"\n")

    assert asked(files)["steps"][1]["result"] == "a.md"


def test_a_file_with_nothing_usable_is_no_record(tmp_path: Path) -> None:
    write(tmp_path)  # makes the folder
    append(tmp_path, b'not json\n[]\n{"kind": "mod')

    assert trace_files(tmp_path).question(INSTANCE, ARM, PROBE, 0) is None


def test_what_was_read_is_not_read_again(tmp_path: Path) -> None:
    write(tmp_path, model(exam(), 1, say("First."), new=[user("Q?")]))
    files = trace_files(tmp_path)
    assert texts(asked(files)) == ["Q?", "First."]

    path = trace_path(tmp_path / "traces", STREAM)
    size = path.stat().st_size
    with path.open("r+b") as file:
        file.write(b"#" * (size - 1))  # the old line is spoilt, its end stays
    write(tmp_path, model(exam(), 2, say("Second."), step=2))

    assert texts(asked(files)) == ["Q?", "First.", "Second."]


# The judge


def test_the_judge_by_model_is_the_last_step(tmp_path: Path) -> None:
    write(tmp_path, *answered_try(1, "Q?", "Teal."))
    write(
        tmp_path,
        judgment(3, verdict("incorrect", "An older look."), gold=["x"]),
        judgment(4, verdict("partial", "Only one colour."), gold=["teal", "blue green"]),
        judgment(5, verdict("correct", "Other probe."), context=judging("p-2")),
        judgment(6, verdict("correct", "Other repeat."), context=judging(repeat=1)),
        judgment(7, verdict("correct", "A TTA attempt."), context=judging(offset=0)),
        stream=JUDGE_STREAM,
    )

    trace = asked(trace_files(tmp_path))

    assert trace["steps"][-1] == {
        "kind": "judge",
        "label": "partial",
        "why": "Only one colour.",
        "gold": ["teal", "blue green"],
        "by_rule": False,
        "secs": 1.5,
        "tokens_in": 300,
        "tokens_out": 20,
    }
    assert kinds(trace) == ["ask", "answer", "judge"]
    assert trace["live"] is None
    json.dumps(trace, allow_nan=False)


def test_a_judge_reply_in_a_code_fence_can_be_read(tmp_path: Path) -> None:
    write(tmp_path, *answered_try(1, "Q?", "Teal."))
    fenced = f"```json\n{verdict('correct', 'Fenced.')}\n```"
    write(tmp_path, judgment(3, fenced), stream=JUDGE_STREAM)

    step = asked(trace_files(tmp_path))["steps"][-1]

    assert (step["kind"], step["label"], step["why"]) == ("judge", "correct", "Fenced.")


def test_an_unreadable_judge_reply_gives_no_label(tmp_path: Path) -> None:
    for repeat, reply in enumerate(["It is right.", "[1]", '{"label": "corr']):
        context = exam(repeat=repeat)
        write(tmp_path, model(context, 1, calls(submit("c")), new=[user("Q?")]))
        write(tmp_path, tool(context, 2, submit("c")))
        judge = judgment(3, reply, gold=["teal"], context=judging(repeat=repeat))
        write(tmp_path, judge, stream=JUDGE_STREAM)
    files = trace_files(tmp_path)

    for repeat in range(3):
        step = asked(files, repeat=repeat)["steps"][-1]
        assert (step["kind"], step["label"], step["why"]) == ("judge", None, "")
        assert step["gold"] == ["teal"]


def test_after_a_second_try_of_the_judge_the_gold_is_still_shown(tmp_path: Path) -> None:
    write(tmp_path, *answered_try(1, "Q?", "Teal."))
    complaint = [say("yes"), user("Reply is not valid JSON. Allowed labels: correct, partial")]
    write(
        tmp_path,
        judgment(2, verdict("partial", "An older judging."), gold=["old"]),
        judgment(3, "yes", gold=["teal", "aqua"]),
        model(judging(), 4, say(verdict("correct", "Now.")), step=2, phase="judge", new=complaint),
        stream=JUDGE_STREAM,
    )

    trace = asked(trace_files(tmp_path))

    assert kinds(trace) == ["ask", "answer", "judge"]
    step = trace["steps"][-1]
    assert (step["label"], step["why"], step["gold"]) == ("correct", "Now.", ["teal", "aqua"])


def test_a_given_judgment_replaces_what_the_judge_wrote(tmp_path: Path) -> None:
    write(tmp_path, *answered_try(1, "Q?", "Teal."))
    write(tmp_path, judgment(3, verdict("partial", "Half.")), stream=JUDGE_STREAM)
    given = judged_as("correct", why="By the store.", gold=("aqua", "cyan"))

    step = asked(trace_files(tmp_path), judged=given)["steps"][-1]

    assert step == {
        "kind": "judge",
        "label": "correct",
        "why": "By the store.",
        "gold": ["aqua", "cyan"],
        "by_rule": False,
        "secs": 1.5,
        "tokens_in": 300,
        "tokens_out": 20,
    }


def test_a_judgment_by_rule_has_no_record_and_takes_nothing(tmp_path: Path) -> None:
    write(tmp_path, *answered_try(1, "Q?", "Teal."))
    files = trace_files(tmp_path)

    trace = asked(files, judged=judged_as("abstained_bad", by_rule=True))

    assert trace["steps"][-1] == {
        "kind": "judge",
        "label": "abstained_bad",
        "why": "",
        "gold": [],
        "by_rule": True,
        "secs": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    assert kinds(trace) == ["ask", "answer", "judge"]
    assert trace["live"] is None
    json.dumps(trace, allow_nan=False)
    # What was given once is not kept.
    plain = asked(files)
    assert kinds(plain) == ["ask", "answer"]
    assert plain["live"] == waiting("judge", 2)


# The benchmark's own scorer in the judge's stream

# Plain text, not the judge's JSON object, even where it quotes one further down.
SCORER_PROMPT = (
    "You are checking whether an agent answered a question about a timeline.\n\n"
    'QUESTION: Which colour is the door?\nRECORD: {"question": "Which colour?"}\n'
    "Reply with a JSON object with score and reasoning."
)
SCORE = '```json\n{"score": 0.9, "is_correct": true, "reasoning": "Same colour."}\n```'


def scoring(second: int, reply: str = SCORE, *, step: int = 1) -> dict[str, Any]:
    """A record of `memh.benchmarks.native.ask_judge`, which asks again with the same messages."""
    return model(
        judging(),
        second,
        say(reply),
        phase="judge",
        step=step,
        new=[user(SCORER_PROMPT)] if step == 1 else [],
        tokens=(815, 104),
        ms=6500.0,
    )


def judge_step(
    label: str,
    why: str,
    gold: list[str],
    *,
    secs: float = 1.5,
    tokens: tuple[int, int] = (300, 20),
) -> dict[str, Any]:
    return {
        "kind": "judge",
        "label": label,
        "why": why,
        "gold": gold,
        "by_rule": False,
        "secs": secs,
        "tokens_in": tokens[0],
        "tokens_out": tokens[1],
    }


@pytest.mark.parametrize(
    "replies", [[SCORE], ["", SCORE]], ids=["scorer-asks-once", "scorer-asks-twice"]
)
def test_the_scorer_after_the_judge_changes_nothing(tmp_path: Path, replies: list[str]) -> None:
    write(tmp_path, *answered_try(1, "Which colour?", "Teal."))
    judge = judgment(3, verdict("partial", "Only one colour."), gold=["teal", "aqua"])
    write(tmp_path, judge, stream=JUDGE_STREAM)
    files = trace_files(tmp_path)
    expected = judge_step("partial", "Only one colour.", ["teal", "aqua"])
    assert asked(files)["steps"][-1] == expected

    for step, reply in enumerate(replies, start=1):
        write(tmp_path, scoring(3 + step, reply, step=step), stream=JUDGE_STREAM)

    for reader in (files, trace_files(tmp_path)):
        trace = asked(reader)
        assert kinds(trace) == ["ask", "answer", "judge"]
        assert trace["steps"][-1] == expected
        assert trace["live"] is None


@pytest.mark.parametrize(
    "replies", [[SCORE], ["", SCORE]], ids=["scorer-asks-once", "scorer-asks-twice"]
)
def test_the_scorer_alone_makes_no_judge_step(tmp_path: Path, replies: list[str]) -> None:
    write(tmp_path, *answered_try(1, "Which colour?", "Teal."))
    for step, reply in enumerate(replies, start=1):
        write(tmp_path, scoring(2 + step, reply, step=step), stream=JUDGE_STREAM)
    files = trace_files(tmp_path)

    trace = asked(files)

    assert kinds(trace) == ["ask", "answer"]
    assert trace["live"] == waiting("judge", 2)

    known = asked(files, judged=judged_as("correct", why="By the store.", gold=("aqua",)))

    assert kinds(known) == ["ask", "answer", "judge"]
    # What the scorer took is not the judge's time and tokens.
    assert known["steps"][-1] == judge_step(
        "correct", "By the store.", ["aqua"], secs=0, tokens=(0, 0)
    )
    assert known["live"] is None


def test_the_scorer_does_not_make_an_old_judgment_new(tmp_path: Path) -> None:
    write(tmp_path, *answered_try(1, "First wording?", "Red."))
    write(tmp_path, judgment(3, verdict("incorrect", "Not red.")), stream=JUDGE_STREAM)
    write(tmp_path, *answered_try(10, "Second wording?", "Teal."))
    write(tmp_path, scoring(12), stream=JUDGE_STREAM)

    trace = asked(trace_files(tmp_path))

    assert kinds(trace) == ["ask", "answer"]
    assert trace["live"] == waiting("judge", 11)


@pytest.mark.parametrize("judge_tries", [1, 2])
def test_the_judge_after_the_scorer_is_the_judgment(tmp_path: Path, judge_tries: int) -> None:
    write(tmp_path, *answered_try(1, "Q?", "Teal."))
    write(tmp_path, scoring(3, ""), scoring(4, step=2), stream=JUDGE_STREAM)
    files = trace_files(tmp_path)
    asked(files)  # a reader that has seen the scorer only
    final = verdict("correct", "Now.")
    gold = ["teal", "aqua"]

    if judge_tries == 1:
        write(tmp_path, judgment(5, final, gold=gold), stream=JUDGE_STREAM)
        expected = judge_step("correct", "Now.", gold)
    else:
        complaint = [say("yes"), user("Reply is not valid JSON. Allowed labels: correct")]
        again = model(
            judging(),
            6,
            say(final),
            step=2,
            phase="judge",
            new=complaint,
            tokens=(340, 25),
            ms=750.0,
        )
        write(tmp_path, judgment(5, "yes", gold=gold), again, stream=JUDGE_STREAM)
        expected = judge_step("correct", "Now.", gold, secs=0.75, tokens=(340, 25))
    trace = asked(files)

    assert kinds(trace) == ["ask", "answer", "judge"]
    assert trace["steps"][-1] == expected
    assert trace["live"] is None


# The lengths of the question and the answer, and the gold answers that can still be read. The
# judge's message begins with the question and ends with the answer, and the trace cuts it off
# at 4,000 characters.
CUT = {
    "short": (7, 5, ["teal", "blue green"]),
    "long-answer": (7, 6000, ["teal", "blue green"]),
    "long-question": (6000, 5, []),
}


@pytest.mark.parametrize("case", list(CUT))
def test_the_records_of_the_real_judge_and_scorer_are_told_apart(tmp_path: Path, case: str) -> None:
    question_length, answer_length, gold = CUT[case]
    writer = TraceWriter(tmp_path / "traces")
    done = submit("c", answer="a" * answer_length)
    agent = Recorder(writer, STREAM, exam())
    reply = ModelReply(
        message=calls(done), tokens_in=5, tokens_out=1, latency_ms=0.0, finish_reason="tool_calls"
    )
    agent.model_call(
        phase="answer",
        step=1,
        model="agent",
        messages=[system(), user("Which colour?")],
        tools=[],
        reply=reply,
    )
    agent.tool_call(phase="answer", step=1, call=done, result=ToolResult(content=""))

    said = verdict("partial", "Half of it.")
    judge_model = FakeModel([say(said)])
    Judge(judge_model).grade(
        "memtrack",
        probe(PROBE, "q" * question_length),
        parse_answer(done.args),
        Recorder(writer, JUDGE_STREAM, judging()),
    )
    # A blank first reply, so that the scorer asks twice.
    ask_judge(
        SCORER_PROMPT,
        lambda text: text or None,
        FakeModel([say(""), say(SCORE)]),
        Recorder(writer, JUDGE_STREAM, judging()),
        problem="two blank replies",
    )

    trace = asked(trace_files(tmp_path))

    (graded,) = judge_model.calls
    tokens = (
        sum(estimate_tokens(message.content) for message in graded.messages),
        estimate_tokens(said),
    )
    assert kinds(trace) == ["ask", "answer", "judge"]
    assert trace["steps"][-1] == judge_step("partial", "Half of it.", gold, secs=0.0, tokens=tokens)
    assert trace["live"] is None


# An environment


def at_env(unit: str | None, env_step: int, repeat: int = 0) -> dict[str, Any]:
    return {
        "benchmark": "pmbench",
        "instance_id": INSTANCE,
        "arm": ARM,
        "repeat": repeat,
        "unit": unit,
        "env_step": env_step,
    }


def act(
    second: int,
    unit: str | None,
    env_step: int,
    seen: str,
    choice: str,
    *,
    repeat: int = 0,
) -> list[dict[str, Any]]:
    """An env step with one call of the model, which acts at once."""
    made = call("a", "choose", choice=choice)
    context = at_env(unit, env_step, repeat)
    new = [user(seen)]
    return [
        model(context, second, calls(made), phase="env", new=new),
        tool(context, second, made, phase="env"),
    ]


def seen_and_chosen(trace: dict[str, Any]) -> list[str]:
    return [
        step["text"] if step["kind"] == "ask" else step["args"]["choice"] for step in trace["steps"]
    ]


def test_an_environment_unit_has_a_question_for_each_of_its_steps(tmp_path: Path) -> None:
    look = call("l", "look")
    monday = at_env("mon", 0)
    write(
        tmp_path,
        model(monday, 1, calls(look), phase="env", new=[system(), user("Monday.")], tokens=(9, 1)),
        tool(monday, 2, look, "a door", phase="env"),
        model(monday, 3, say("Hm."), step=2, phase="env", tokens=(11, 2)),
        model(
            monday,
            4,
            calls(call("a", "choose", choice="A")),
            step=3,
            phase="env",
            new=[say("Hm."), user("Finish by calling choose.")],
            tokens=(13, 3),
        ),
        tool(monday, 5, call("a", "choose", choice="A"), step=3, phase="env"),
        *act(6, None, 1, "A note.", "B"),
        *act(7, "tue", 2, "Tuesday.", "C"),
        *act(8, "mon", 3, "Monday again.", "D"),
        *act(9, "mon", 0, "Monday, repeat 1.", "E", repeat=1),
    )
    files = trace_files(tmp_path)

    trace = asked(files, "mon")

    assert (trace["kind"], trace["benchmark"], trace["probe"]) == ("question", "pmbench", "mon")
    assert (trace["repeat"], trace["source"]) == (0, None)
    assert kinds(trace) == ["ask", "tool", "say", "tool", "ask", "tool"]
    assert texts(trace) == ["Monday.", "", "Hm.", "", "Monday again.", ""]
    assert [step.get("tokens_in") for step in trace["steps"]] == [None, 9, 11, 13, None, 10]
    assert trace["live"] == waiting("think", 8)
    assert seen_and_chosen(asked(files, "tue")) == ["Tuesday.", "C"]
    assert seen_and_chosen(asked(files, "mon", repeat=1)) == ["Monday, repeat 1.", "E"]
    assert files.question(INSTANCE, ARM, "wed", 0) is None


def test_an_environment_that_starts_again_shows_only_the_new_try(tmp_path: Path) -> None:
    write(
        tmp_path,
        *act(1, "mon", 0, "Monday, old.", "A"),
        *act(2, "tue", 1, "Tuesday, old.", "B"),
        *act(3, "mon", 2, "Monday night, old.", "C"),
        *act(4, "one", 3, "Only step, old.", "D"),
    )
    files = trace_files(tmp_path)
    assert seen_and_chosen(asked(files, "mon")) == ["Monday, old.", "A", "Monday night, old.", "C"]

    write(tmp_path, *act(20, "mon", 0, "Monday, new.", "E"))

    assert seen_and_chosen(asked(files, "mon")) == ["Monday, new.", "E"]

    write(
        tmp_path,
        *act(21, "mon", 2, "Monday night, new.", "F"),
        # The same env step as before begins anew.
        *act(22, "one", 3, "Only step, new.", "G"),
    )

    assert seen_and_chosen(asked(files, "mon")) == [
        "Monday, new.",
        "E",
        "Monday night, new.",
        "F",
    ]
    assert seen_and_chosen(asked(files, "one")) == ["Only step, new.", "G"]
    assert seen_and_chosen(asked(trace_files(tmp_path), "one")) == ["Only step, new.", "G"]


# Traces of the present code

NOTE = "Memory note: look at your files."
# What the memory adds before every call of the model, if anything.
Added = Literal["user", "system"] | None
ADDED: list[Added] = [None, "user", "system"]


class Noting(FolderMemory):
    """A folder memory that adds a message of its own before every call of the model."""

    def __init__(self, variant: Literal["raw", "curated"], work: Path, added: Added) -> None:
        super().__init__(variant, work)
        self.added = added

    def context_injection(self, step: StepContext) -> list[Message]:
        return [] if self.added is None else [Message(role=self.added, content=NOTE)]


def without_notes(messages: list[Message]) -> list[Message]:
    return [message for message in messages if message.content != NOTE]


def probe(probe_id: str, question: str, instance: str = INSTANCE) -> Probe:
    return Probe(
        probe_id=probe_id,
        instance_id=instance,
        question=question,
        gold_answers=["teal", "blue green"],
        answer_kind="short",
        category="single",
        trust_tags=[],
    )


DOOR = "Which colour is the door?"
BOAT = "Who owns the boat?"


def qa_agent(messages: list[Message]) -> Message:
    """Notes what arrives; searches and hesitates about the door; declines about the boat.

    With the refusal to answer comes a further call, which is never carried out.
    """
    messages = without_notes(messages)
    first = next(message.content for message in messages if message.role == "user")
    if first.startswith("New material"):
        if messages[-1].role == "tool":
            return say("Saved.")
        number = sum(message.content.startswith("New material") for message in messages)
        args = {"path": f"note{number}.md", "content": f"door teal {number}"}
        return use(("write_file", args))
    if first == BOAT:
        args = {"status": "abstained", "answer": "", "citations": [], "confidence": 0.1}
        return use(("submit_answer", args), ("glob", {"pattern": "*"}))
    done = sum(message.role == "assistant" for message in messages)
    if done == 0:
        return use(("grep", {"pattern": "teal"}), ("glob", {"pattern": "*.md"}))
    if done == 1:
        return say("It seems to be teal.")
    args = {"status": "answered", "answer": "Teal.", "citations": ["src-0002"], "confidence": 0.9}
    return use(("submit_answer", args))


def summed(trace: dict[str, Any], key: str) -> int:
    return sum(step.get(key, 0) for step in trace["steps"] if step["kind"] != "judge")


@pytest.mark.parametrize("added", ADDED)
def test_the_trace_of_a_real_question_and_source(tmp_path: Path, added: Added) -> None:
    run_dir = tmp_path / "run"
    sources = [
        Source(
            source_id=f"src-000{number}",
            instance_id=INSTANCE,
            platform=platform,
            participants=["Rosa"],
            content=content,
        )
        for number, platform, content in [
            (1, "chat", "The boat is moored."),
            (2, "wiki", "The door was painted.\n\nIt is teal."),
        ]
    ]
    loaded = LoadedEpisode(
        episode=QAEpisode(
            instance=INSTANCE,
            sources=sources,
            probes=[probe("p-door", DOOR), probe("p-boat", BOAT)],
        ),
        source_map={source.source_id: source.source_id for source in sources},
    )
    job = QAJob(
        run_id="run-1",
        benchmark="lme",
        arm=ARM,
        loaded=loaded,
        repeats=2,
        seed=7,
        limits=Limits(),
        delivery=Delivery(harness_writes=False, agent_curates=True),
        context_reset="none",
    )
    traces = TraceWriter(run_dir / "traces")
    judge_reply = say(verdict("partial", "Only one of the two names."))
    with ResultStore(tmp_path / "store") as store:
        deps = QADeps(
            store=store,
            client=FakeModel(qa_agent),
            traces=traces,
            snapshots_dir=tmp_path / "snapshots",
            make_memory=lambda: Noting("curated", tmp_path / "work", added),
        )
        run_qa_instance(job, deps)
        grade_run(store, traces, Judge(FakeModel(lambda messages: judge_reply)), "judge")
        attempts = {
            (row["probe_id"], row["repeat"]): row
            for row in store.query("SELECT * FROM attempts WHERE error IS NULL")
        }
    assert len(attempts) == 4
    files = trace_files(run_dir)

    for repeat in range(2):
        door = asked(files, "p-door", repeat)
        assert kinds(door) == ["ask", "tool", "tool", "say", "answer", "judge"]
        ask, grep, glob, said, answer, judge = door["steps"]
        assert ask["text"] == DOOR
        assert (grep["name"], grep["args"], grep["error"]) == ("grep", {"pattern": "teal"}, False)
        assert "door teal" in grep["result"]
        assert (glob["name"], glob["args"]) == ("glob", {"pattern": "*.md"})
        assert "note1.md" in glob["result"]
        assert said["text"] == "It seems to be teal."
        assert (answer["text"], answer["declined"], answer["cites"]) == (
            "Teal.",
            False,
            ["src-0002"],
        )
        assert (judge["label"], judge["why"]) == ("partial", "Only one of the two names.")
        assert (judge["gold"], judge["by_rule"]) == (["teal", "blue green"], False)
        assert judge["tokens_in"] > 0 and judge["tokens_out"] > 0
        assert door["live"] is None
        row = attempts["p-door", repeat]
        assert summed(door, "tokens_in") == row["tokens_in"]
        assert summed(door, "tokens_out") == row["tokens_out"]
        assert (door["benchmark"], door["repeat"]) == ("lme", repeat)

    boat = asked(files, "p-boat")
    assert kinds(boat) == ["ask", "answer"]
    assert (boat["steps"][1]["declined"], boat["live"]["doing"]) == (True, "judge")
    ruled = asked(files, "p-boat", judged=judged_as("abstained_bad", by_rule=True))
    assert kinds(ruled) == ["ask", "answer", "judge"]
    assert ruled["live"] is None

    for source in sources:
        trace = read_source(files, source.source_id)
        assert kinds(trace) == ["source", "tool", "say"]
        assert trace["steps"][0] == {
            "kind": "source",
            "id": source.source_id,
            "platform": source.platform,
            "text": source.content,
        }
        assert trace["steps"][1]["name"] == "write_file"
        assert trace["steps"][2]["text"] == "Saved."
    assert [path.name for path in run_dir.iterdir()] == ["traces"]  # no database


# (what the agent sees, the unit)
WALK: list[tuple[str, str | None]] = [
    ("Monday morning.", "u-mon"),
    ("A parcel comes.", None),
    ("Monday evening.", "u-mon"),
    ("Tuesday.", "u-tue"),
]


class Walk:
    """An environment of four steps; a segment a step, so that each may be a new conversation."""

    def __init__(self) -> None:
        self.index = 0

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="look", description="Look.", parameters={"type": "object"})]

    def call(self, tool: str, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content=f"a red door at step {self.index}", duration_ms=40.0)

    def prompt_section(self) -> str:
        return "You walk through a house."

    def terminal(self) -> Any:
        from memh.agent.loop import Terminal

        spec = ToolSpec(name="act", description="Act.", parameters={"type": "object"})
        return Terminal(spec=spec, validate=lambda args: None)

    def _observe(self) -> Observation:
        text, unit = WALK[self.index]
        # A new day, and so a new conversation, before the last step only.
        return Observation(text=text, unit=unit, segment=int(self.index == 3))

    def reset(self) -> Observation:
        return self._observe()

    def step(self, action: dict[str, Any] | None) -> Observation | None:
        self.index += 1
        return self._observe() if self.index < len(WALK) else None

    def outcomes(self) -> dict[str, UnitOutcome]:
        return {"u-mon": UnitOutcome(), "u-tue": UnitOutcome()}

    def close(self) -> None:
        pass


def walker(messages: list[Message]) -> Message:
    """Looks and then acts at each step."""
    messages = without_notes(messages)
    seen = {text for text, _ in WALK}
    at_step = max(
        index
        for index, message in enumerate(messages)
        if message.role == "user" and message.content in seen
    )
    if any(message.role == "assistant" for message in messages[at_step:]):
        return use(("act", {"choice": messages[at_step].content}))
    return use(("look", {}))


@pytest.mark.parametrize("added", ADDED)
def test_the_trace_of_a_real_environment_unit(tmp_path: Path, added: Added) -> None:
    run_dir = tmp_path / "run"
    units = [probe(unit, f"What of {unit}?") for unit in ("u-mon", "u-tue")]
    job = EnvJob(
        run_id="run-1",
        benchmark="pmbench",
        arm=ARM,
        instance_id=INSTANCE,
        instance=EnvInstance(units=units, make_env=Walk, context_reset="day"),
        repeats=2,
        seed=3,
        limits=Limits(),
    )
    with ResultStore(tmp_path / "store") as store:
        deps = QADeps(
            store=store,
            client=FakeModel(walker),
            traces=TraceWriter(run_dir / "traces"),
            snapshots_dir=tmp_path / "snapshots",
            make_memory=lambda: Noting("raw", tmp_path / "work", added),
        )
        run_env_instance(job, deps)
        attempts = {
            (row["probe_id"], row["repeat"]): row
            for row in store.query("SELECT * FROM attempts WHERE error IS NULL")
        }
    assert len(attempts) == 4
    files = trace_files(run_dir)

    for repeat in range(2):
        monday = asked(files, "u-mon", repeat)
        assert kinds(monday) == ["ask", "tool", "tool", "ask", "tool", "tool"]
        steps = monday["steps"]
        assert [steps[0]["text"], steps[3]["text"]] == ["Monday morning.", "Monday evening."]
        assert [steps[i]["name"] for i in (1, 2, 4, 5)] == ["look", "act", "look", "act"]
        assert [steps[1]["result"], steps[4]["result"]] == [
            "a red door at step 0",
            "a red door at step 2",
        ]
        assert steps[5]["args"] == {"choice": "Monday evening."}
        assert [steps[1]["tool_ms"], steps[2]["tool_ms"]] == [40.0, 0.0]
        assert monday["live"]["doing"] == "think"
        row = attempts["u-mon", repeat]
        assert summed(monday, "tokens_in") == row["tokens_in"]
        assert summed(monday, "tokens_out") == row["tokens_out"]

    tuesday = asked(files, "u-tue")
    assert kinds(tuesday) == ["ask", "tool", "tool"]
    assert tuesday["steps"][0]["text"] == "Tuesday."
    assert (tuesday["benchmark"], tuesday["source"]) == ("pmbench", None)
