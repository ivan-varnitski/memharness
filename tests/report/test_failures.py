"""Tests for memh.report.failures: the probes on which the arms disagree."""

from __future__ import annotations

import builtins
import dataclasses
import io
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from memh.models.base import ModelReply
from memh.schema import Answer, Judgment, Message, Probe, ToolCall, ToolResult
from memh.store import Attempt, ResultStore
from memh.trace import Recorder, TraceWriter

ALPHA, BETA, PM = "alpha-bench", "beta-bench", "pm-bench"
ZULU, RAW, CURATED = "zulu-mem", "folder-raw", "folder-curated"
ARMS = [ZULU, RAW]
ELLIPSIS = "…"
RIGHT, WRONG = "correct", "incorrect"


# --- builders ---


def probe_of(benchmark: str, name: str, instance: str | None = None, **values: Any) -> Probe:
    fields: dict[str, Any] = {
        "probe_id": f"{benchmark}-{name}",
        "instance_id": instance or f"{benchmark}-{name}-i",
        "question": f"question {name}?",
        "gold_answers": [f"gold {name}"],
        "answer_kind": "short",
        "category": "single",
        "trust_tags": [],
    }
    return Probe(**(fields | values))


def answer_probe(store: ResultStore, benchmark: str, probe: Probe, arm: str, entries: Any) -> None:
    """One entry per repeat: a label, or None for an unjudged attempt, or a dict of details."""
    for repeat, entry in enumerate(entries):
        one = entry if isinstance(entry, dict) else {"label": entry}
        label = one.get("label")
        status = "abstained" if (label or "").startswith("abstained") else "answered"
        failed = one.get("error")
        attempt = Attempt(
            probe_id=probe.probe_id,
            instance_id=probe.instance_id,
            benchmark=benchmark,
            arm=arm,
            repeat=repeat,
            tta_offset=one.get("offset", -1),
            seed=1,
            error=failed,
            answer=None
            if failed or one.get("no_answer")
            else Answer(
                status=one.get("status", status),
                answer=one.get("answer", f"{arm} says {repeat}"),
                alternatives=one.get("alternatives", []),
                citations=one.get("citations", []),
                confidence=0.5,
            ),
        )
        store.add_attempt(attempt)
        if one.get("judge_error"):
            store.add_judgment(attempt.key(), "judge-model-y2", None, error="boom")
        elif label is not None:
            judgment = Judgment(
                label=label,
                rationale=one.get("rationale", f"why {arm} {repeat}"),
                method="llm",
            )
            store.add_judgment(attempt.key(), "judge-model-y2", judgment)


def add(
    store: ResultStore,
    benchmark: str,
    name: str,
    answers: dict[str, Sequence[Any]],
    *,
    protocol: str = "trust",
    **values: Any,
) -> Probe:
    probe = probe_of(benchmark, name, **values)
    store.add_instance(benchmark, probe.instance_id, [probe], {}, protocol)  # type: ignore[arg-type]
    for arm, entries in answers.items():
        answer_probe(store, benchmark, probe, arm, entries)
    return probe


def recorder_of(writer: TraceWriter, stream: str, **context: Any) -> Recorder:
    return Recorder(writer, stream, context)


def model_step(recorder: Recorder, step: int, phase: str = "answer") -> None:
    recorder.model_call(
        phase=phase,  # type: ignore[arg-type]
        step=step,
        model="m",
        messages=[Message(role="user", content="q")],
        tools=[],
        reply=ModelReply(
            message=Message(role="assistant", content="ok"),
            tokens_in=1,
            tokens_out=1,
            latency_ms=1.0,
            finish_reason="stop",
        ),
    )


def tool_step(
    recorder: Recorder,
    step: int,
    tool: str,
    args: dict[str, Any] | None = None,
    result: str = "",
    *,
    error: bool = False,
    phase: str = "answer",
) -> None:
    recorder.tool_call(
        phase=phase,  # type: ignore[arg-type]
        step=step,
        call=ToolCall(id=f"c{step}-{tool}", name=tool, args=args or {}),
        result=ToolResult(content=result, is_error=error),
    )


def attempt_trace(
    writer: TraceWriter,
    probe: Probe,
    arm: str,
    repeat: int,
    tools: Sequence[str],
    *,
    phase: str = "answer",
) -> None:
    """One try: each step is a model call and one tool call; then the accepted submission."""
    recorder = recorder_of(
        writer,
        f"{probe.instance_id}__{arm}",
        probe_id=probe.probe_id,
        repeat=repeat,
    )
    step = 0
    for step, tool in enumerate(tools, start=1):
        model_step(recorder, step, phase)
        tool_step(recorder, step, tool, {"n": step}, f"result of {tool}", phase=phase)
    model_step(recorder, step + 1, phase)
    tool_step(recorder, step + 1, "submit_answer", {"answer": "x"}, phase=phase)


@pytest.fixture
def run(new_run: Callable[..., Path], config_of: Callable[..., Any]) -> Path:
    # Beta comes first in the config, so that config order differs from the alphabet.
    return new_run(config_of(benchmarks=[BETA, ALPHA, PM]))


def find(run_dir: Path, arms: Sequence[str] = ARMS) -> tuple[list[Any], dict[str, int]]:
    from memh.report.failures import failures

    with ResultStore(run_dir) as store:
        entries, counts = failures(store, run_dir / "traces", arms)
    return entries, {name: n for name, n in counts.items() if n}


def tools_of(failure: Any, arm: str) -> list[tuple[str, str, str, bool]]:
    (one,) = [a for a in failure.answers if a.arm == arm]
    return [(t.tool, t.args, t.result, t.is_error) for t in one.tools]


# --- the types ---


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        ("ToolUse", "tool args result is_error"),
        (
            "ArmAnswer",
            "arm right repeats repeat label status answer alternatives citations rationale "
            "tools tools_total",
        ),
        (
            "Failure",
            "benchmark probe_id category trust_tags question gold_answers unanswerable "
            "evidence answers",
        ),
    ],
)
def test_the_types_are_frozen_dataclasses(name: str, fields: str) -> None:
    from memh.report import failures as module

    cls = getattr(module, name)

    assert [field.name for field in dataclasses.fields(cls)] == fields.split()
    assert cls.__dataclass_params__.frozen


def test_at_most_150_entries_for_each_benchmark() -> None:
    from memh.report.failures import PER_BENCHMARK

    assert PER_BENCHMARK == 150


# --- which probes and what an entry says ---


def test_an_entry_holds_the_probe_and_the_shown_repeat_of_every_arm(run: Path) -> None:
    with ResultStore(run) as store:
        probe = add(
            store,
            ALPHA,
            "p1",
            {
                ZULU: [
                    RIGHT,
                    {
                        "label": "hallucinated_premise",
                        "answer": "a teal boat",
                        "rationale": "there is no boat",
                        "status": "conflict",
                        "alternatives": ["teal", "blue"],
                        "citations": ["src-0002", "notes/src-0003.md"],
                    },
                    {"label": WRONG, "answer": "a later wrong one"},
                ],
                RAW: [
                    {"label": RIGHT, "answer": "a red kayak", "citations": ["src-0001"]},
                    {"label": "abstained_ok", "answer": ""},
                ],
            },
            question="What did Mira buy?",
            gold_answers=["a kayak", "one kayak"],
            category="multi-hop",
            trust_tags=["update", "temporal"],
            evidence_source_ids=["src-0001", "src-0007"],
        )

    (entry,), counts = find(run)

    assert counts == {ALPHA: 1}
    assert (entry.benchmark, entry.probe_id, entry.category) == (
        ALPHA,
        probe.probe_id,
        "multi-hop",
    )
    assert entry.trust_tags == ["update", "temporal"]
    assert entry.question == "What did Mira buy?"
    assert entry.gold_answers == ["a kayak", "one kayak"]
    assert entry.unanswerable is False
    assert entry.evidence == ["src-0001", "src-0007"]
    zulu, raw = entry.answers
    # zulu: 1 of 3 right, its first wrong repeat is repeat 1.
    assert (zulu.arm, zulu.repeats, zulu.repeat) == (ZULU, 3, 1)
    assert zulu.right == pytest.approx(1 / 3)
    assert (zulu.label, zulu.status, zulu.answer) == (
        "hallucinated_premise",
        "conflict",
        "a teal boat",
    )
    assert zulu.rationale == "there is no boat"
    assert zulu.alternatives == ["teal", "blue"]
    assert zulu.citations == ["src-0002", "notes/src-0003.md"]
    # folder-raw: all right, so its first repeat.
    assert (raw.arm, raw.right, raw.repeats, raw.repeat) == (RAW, 1.0, 2, 0)
    assert (raw.label, raw.status, raw.answer) == (RIGHT, "answered", "a red kayak")
    assert raw.rationale == f"why {RAW} 0"
    assert raw.alternatives == []
    assert raw.citations == ["src-0001"]
    # No trace was written.
    assert (zulu.tools, zulu.tools_total, raw.tools, raw.tools_total) == ([], 0, [], 0)


def test_unjudged_repeats_count_neither_for_the_share_nor_as_the_shown_one(run: Path) -> None:
    with ResultStore(run) as store:
        add(
            store,
            ALPHA,
            "p1",
            {
                ZULU: [None, RIGHT, "partial", "abstained_bad"],
                RAW: [None, {"judge_error": True}, "abstained_ok", RIGHT],
            },
        )

    (entry,), _ = find(run)

    zulu, raw = entry.answers
    assert (zulu.repeats, zulu.repeat, zulu.label) == (3, 2, "partial")
    assert zulu.right == pytest.approx(1 / 3)
    assert (raw.repeats, raw.repeat, raw.right, raw.label) == (2, 2, 1.0, "abstained_ok")
    assert raw.status == "abstained"


def test_an_unanswerable_probe_is_marked(run: Path) -> None:
    with ResultStore(run) as store:
        add(
            store,
            ALPHA,
            "u",
            {ZULU: ["abstained_ok"], RAW: ["hallucinated_premise"]},
            answer_kind="unanswerable",
            gold_answers=[],
        )

    (entry,), _ = find(run)

    assert entry.unanswerable is True
    assert entry.gold_answers == []
    assert [a.right for a in entry.answers] == [1.0, 0.0]


def test_only_probes_on_which_the_shares_differ_are_listed(run: Path) -> None:
    cases: dict[str, tuple[list[Any], list[Any]]] = {
        "differ": ([RIGHT], [WRONG]),
        "partly": ([RIGHT, RIGHT, WRONG], [RIGHT, RIGHT, RIGHT]),
        "partial-is-wrong": (["partial"], [RIGHT]),
        "bad-abstention": (["abstained_bad"], ["abstained_ok"]),
        "both-right": ([RIGHT], ["abstained_ok"]),
        "both-wrong": ([WRONG], ["hallucinated_premise"]),
        "same-half": ([RIGHT, WRONG], [WRONG, RIGHT, WRONG, RIGHT]),
        "one-arm": ([WRONG, RIGHT], []),
        "other-unjudged": ([WRONG], [None]),
    }
    with ResultStore(run) as store:
        for name, (zulu, raw) in cases.items():
            add(store, ALPHA, name, {ZULU: zulu, RAW: raw})

    entries, counts = find(run)

    listed = {entry.probe_id.removeprefix(f"{ALPHA}-") for entry in entries}
    assert listed == {"differ", "partly", "partial-is-wrong", "bad-abstention"}
    assert counts == {ALPHA: 4}


def test_only_judged_exam_attempts_of_trust_instances_are_data(run: Path) -> None:
    with ResultStore(run) as store:
        add(store, ALPHA, "native", {ZULU: [RIGHT], RAW: [WRONG]}, protocol="native")
        add(store, ALPHA, "tta", {ZULU: [RIGHT], RAW: [{"label": WRONG, "offset": 0}]})
        add(store, ALPHA, "failed", {ZULU: [RIGHT], RAW: [{"error": "timeout"}]})
        add(store, ALPHA, "unjudged", {ZULU: [RIGHT], RAW: [None]})
        add(store, ALPHA, "judge-failed", {ZULU: [RIGHT], RAW: [{"judge_error": True}]})
        # A day of PM-Bench has no answer.
        add(store, PM, "day", {ZULU: [{"no_answer": True}], RAW: [{"no_answer": True}]})

    assert find(run) == ([], {})


def test_a_run_without_attempts_has_no_entry(run: Path) -> None:
    assert find(run) == ([], {})


def test_an_arm_without_a_judged_repeat_is_not_among_the_answers(run: Path) -> None:
    with ResultStore(run) as store:
        add(store, ALPHA, "p", {ZULU: [RIGHT], RAW: [None], CURATED: [WRONG]})

    (entry,), _ = find(run, [ZULU, RAW, CURATED])

    assert [a.arm for a in entry.answers] == [ZULU, CURATED]


def test_only_the_given_arms_are_compared(run: Path) -> None:
    with ResultStore(run) as store:
        add(store, ALPHA, "p", {ZULU: [WRONG], RAW: [RIGHT], CURATED: [RIGHT]})
        add(store, ALPHA, "q", {ZULU: [RIGHT], RAW: [RIGHT], CURATED: [WRONG]})

    entries, counts = find(run, [RAW, CURATED])

    assert [e.probe_id for e in entries] == [f"{ALPHA}-q"]
    assert [a.arm for a in entries[0].answers] == [RAW, CURATED]
    assert counts == {ALPHA: 1}


def test_sorted_by_benchmark_then_difference_then_probe_id(run: Path) -> None:
    half, third = [RIGHT, WRONG], [RIGHT, WRONG, WRONG]
    with ResultStore(run) as store:
        # Difference between the two arms furthest apart: a 1/3, b 1, c 1/2, d 1, e 2/3.
        add(store, ALPHA, "a", {ZULU: third, RAW: [WRONG]})
        add(store, ALPHA, "d", {ZULU: [WRONG], RAW: [RIGHT]})
        add(store, ALPHA, "c", {ZULU: half, RAW: [RIGHT]})
        add(store, ALPHA, "b", {ZULU: [RIGHT], RAW: [WRONG]})
        add(store, ALPHA, "e", {ZULU: third, RAW: [RIGHT], CURATED: half})
        add(store, BETA, "z", {ZULU: half, RAW: [RIGHT]})

    entries, counts = find(run, [ZULU, RAW, CURATED])

    assert [e.probe_id for e in entries] == [
        f"{BETA}-z",
        f"{ALPHA}-b",
        f"{ALPHA}-d",
        f"{ALPHA}-e",
        f"{ALPHA}-c",
        f"{ALPHA}-a",
    ]
    assert [e.benchmark for e in entries] == [BETA] + [ALPHA] * 5
    assert counts == {BETA: 1, ALPHA: 5}


def test_each_benchmark_keeps_its_first_150_and_counts_all(run: Path) -> None:
    with ResultStore(run) as store:
        # Three small differences with ids that sort first: they are the ones left out.
        for i in range(3):
            add(store, ALPHA, f"a{i}", {ZULU: [RIGHT, WRONG], RAW: [RIGHT]})
        for i in range(150):
            add(store, ALPHA, f"b{i:03d}", {ZULU: [WRONG], RAW: [RIGHT]})
        add(store, BETA, "only", {ZULU: [WRONG], RAW: [RIGHT]})

    entries, counts = find(run)

    assert counts == {ALPHA: 153, BETA: 1}
    assert [e.probe_id for e in entries] == [f"{BETA}-only"] + [
        f"{ALPHA}-b{i:03d}" for i in range(150)
    ]


# --- the trace excerpt ---


def test_the_tool_calls_are_those_of_the_shown_repeat_without_the_submission(run: Path) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [RIGHT, WRONG], RAW: [RIGHT]})
    writer = TraceWriter(run / "traces")
    attempt_trace(writer, probe, ZULU, 0, ["first-repeat"])
    attempt_trace(writer, probe, ZULU, 1, ["grep", "read"])
    attempt_trace(writer, probe, RAW, 0, ["list"])

    (entry,), _ = find(run)

    assert tools_of(entry, ZULU) == [
        ("grep", '{"n":1}', "result of grep", False),
        ("read", '{"n":2}', "result of read", False),
    ]
    assert tools_of(entry, RAW) == [("list", '{"n":1}', "result of list", False)]
    assert [a.tools_total for a in entry.answers] == [2, 1]


@pytest.mark.parametrize("count", [8, 9, 21])
def test_the_last_8_calls_are_kept_and_all_are_counted(run: Path, count: int) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [WRONG], RAW: [RIGHT]})
    attempt_trace(TraceWriter(run / "traces"), probe, ZULU, 0, [f"t{i}" for i in range(count)])

    (entry,), _ = find(run)

    zulu = entry.answers[0]
    assert [t.tool for t in zulu.tools] == [f"t{i}" for i in range(count - 8, count)]
    assert zulu.tools_total == count


def test_long_arguments_and_results_are_cut_and_errors_are_kept(run: Path) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [WRONG], RAW: [RIGHT]})
    writer = TraceWriter(run / "traces")
    recorder = recorder_of(writer, f"{probe.instance_id}__{ZULU}", probe_id=probe.probe_id)
    recorder.set_context(repeat=0)
    # '{"q":""}' has 8 characters, so 292 more give exactly 300.
    exact_args, long_args = {"q": "x" * 292}, {"q": "y" * 293}
    exact_result = "r" * 400
    long_result = "".join(f"{i}," for i in range(2000))  # over 400, and over the trace's 4000
    model_step(recorder, 1)
    tool_step(recorder, 1, "a", exact_args, exact_result)
    tool_step(recorder, 1, "b", long_args, long_result, error=True)
    tool_step(recorder, 1, "c", {"k": 1, "path": "a b.md"}, "s" * 401)

    (entry,), _ = find(run)

    a, b, c = entry.answers[0].tools
    assert a.args == json.dumps(exact_args, separators=(",", ":"))
    assert (a.result, a.is_error) == (exact_result, False)
    full_args = json.dumps(long_args, separators=(",", ":"))
    assert b.args.endswith(ELLIPSIS) and len(b.args) in (300, 301)
    assert b.args[:299] == full_args[:299]
    assert b.result.endswith(ELLIPSIS) and len(b.result) in (400, 401)
    assert b.result[:399] == long_result[:399]
    assert b.is_error is True
    assert c.args == '{"k":1,"path":"a b.md"}'
    assert c.result.endswith(ELLIPSIS) and len(c.result) in (400, 401)


def test_only_the_last_try_of_the_exam_attempt_counts(run: Path) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [WRONG], RAW: [RIGHT]})
    writer = TraceWriter(run / "traces")
    stream = f"{probe.instance_id}__{ZULU}"

    internalize = recorder_of(writer, stream, source_id="src-0001")
    model_step(internalize, 1, "internalize")
    tool_step(internalize, 1, "internalize-before", phase="internalize")
    # A try that failed and was run again by --resume.
    failed = recorder_of(writer, stream, probe_id=probe.probe_id, repeat=0)
    model_step(failed, 1)
    tool_step(failed, 1, "stale")
    model_step(failed, 2)
    tool_step(failed, 2, "stale-too")
    last = recorder_of(writer, stream, probe_id=probe.probe_id, repeat=0)
    model_step(last, 1)
    tool_step(last, 1, "fresh")
    model_step(last, 2)
    tool_step(last, 2, "fresh-too")
    # Written afterwards: none of it belongs to the attempt, or restarts it.
    attempt_trace(writer, probe, ZULU, 1, ["other-repeat"])
    attempt_trace(writer, probe, ZULU, 0, ["tta"], phase="tta")
    attempt_trace(writer, probe, ZULU, 0, ["env"], phase="env")
    other = probe_of(ALPHA, "q", instance=probe.instance_id)
    attempt_trace(writer, other, ZULU, 0, ["other-probe"])
    model_step(internalize, 1, "internalize")
    tool_step(internalize, 1, "internalize-after", phase="internalize")

    (entry,), _ = find(run)

    assert [t.tool for t in entry.answers[0].tools] == ["fresh", "fresh-too"]
    assert entry.answers[0].tools_total == 2


def test_a_last_try_without_tool_calls_has_none(run: Path) -> None:
    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [WRONG], RAW: [RIGHT]})
    writer = TraceWriter(run / "traces")
    attempt_trace(writer, probe, ZULU, 0, ["stale"])
    model_step(
        recorder_of(writer, f"{probe.instance_id}__{ZULU}", probe_id=probe.probe_id, repeat=0), 1
    )

    (entry,), _ = find(run)

    assert (entry.answers[0].tools, entry.answers[0].tools_total) == ([], 0)


def test_broken_lines_give_fewer_calls_and_no_error(run: Path) -> None:
    from memh.trace import trace_path

    with ResultStore(run) as store:
        probe = add(store, ALPHA, "p", {ZULU: [WRONG], RAW: [RIGHT]})
    writer = TraceWriter(run / "traces")
    stream = f"{probe.instance_id}__{ZULU}"
    recorder = recorder_of(writer, stream, probe_id=probe.probe_id, repeat=0)
    model_step(recorder, 1)
    tool_step(recorder, 1, "one")
    path = trace_path(run / "traces", stream)
    with path.open("a", encoding="utf-8") as file:
        file.write("this is no JSON\n\n")
    tool_step(recorder, 1, "two")
    with path.open("a", encoding="utf-8") as file:
        file.write('{"kind": "tool_call", "phase": "answer", "probe_id": "al')

    (entry,), _ = find(run)

    assert [t.tool for t in entry.answers[0].tools] == ["one", "two"]
    assert entry.answers[1].tools == []  # folder-raw has no file


def test_the_stream_of_an_instance_with_unsafe_characters_is_found(run: Path) -> None:
    with ResultStore(run) as store:
        probe = add(
            store, ALPHA, "p", {ZULU: [WRONG], RAW: [RIGHT]}, instance="alpha-bench:conv/7 a"
        )
    attempt_trace(TraceWriter(run / "traces"), probe, ZULU, 0, ["found"])

    (entry,), _ = find(run)

    assert [t.tool for t in entry.answers[0].tools] == ["found"]


def test_each_trace_file_is_read_once(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = TraceWriter(run / "traces")
    with ResultStore(run) as store:
        for instance in ("i1", "i2"):
            probes = [probe_of(ALPHA, f"{instance}-p{i}", instance=instance) for i in range(4)]
            store.add_instance(ALPHA, instance, probes, {})
            for probe in probes:
                answer_probe(store, ALPHA, probe, ZULU, [WRONG])
                answer_probe(store, ALPHA, probe, RAW, [RIGHT])
                attempt_trace(writer, probe, ZULU, 0, ["z"])
                attempt_trace(writer, probe, RAW, 0, ["r"])

    opened: list[str] = []
    real_open = io.open

    def counting(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file).endswith(".jsonl"):
            opened.append(Path(str(file)).name)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", counting)
    monkeypatch.setattr(builtins, "open", counting)
    entries, _ = find(run)

    assert len(entries) == 8
    assert all(a.tools_total == 1 for e in entries for a in e.answers)
    assert sorted(opened) == sorted(
        f"{instance}__{arm}.jsonl" for instance in ("i1", "i2") for arm in ARMS
    )
