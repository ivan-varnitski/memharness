"""The stub memory system: its engine and ``StubMemory``.

Background work is controlled with ``hold()`` and ``release()``. The few cases about ``delay_s``
and time-outs need a short real wait; they only rely on lower bounds and generous upper bounds.
"""

import builtins
import io
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import memh
from memh.memory.base import MemoryClosedError, MemorySystem, RunContext
from memh.memory.stub import StubEngine, StubMemory
from memh.memory.stub.engine import UnknownSessionError
from memh.schema import (
    Message,
    Scope,
    StepContext,
    ToolResult,
    UsageRecord,
    estimate_tokens,
)

CTX = RunContext(run_id="run-1", arm="stub")
WAIT_S = 10.0
LONG_DELAY_S = 60.0  # an item with this delay is never finished within a test
EMBEDDER = "stub-embedder"
SUMMARIZER = "stub-summarizer"

Make = Callable[..., StubEngine]


def bounded(action: Callable[[], Any], timeout_s: float = WAIT_S) -> Any:
    """Run ``action`` in a thread and fail, rather than hang, if it does not return."""
    thread, outcome = background(action)
    return result_of(thread, outcome, timeout_s)


def background(action: Callable[[], Any]) -> tuple[threading.Thread, list[tuple[bool, Any]]]:
    outcome: list[tuple[bool, Any]] = []

    def run() -> None:
        try:
            outcome.append((True, action()))
        except BaseException as error:  # handed to the test thread
            outcome.append((False, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def result_of(
    thread: threading.Thread, outcome: list[tuple[bool, Any]], timeout_s: float = WAIT_S
) -> Any:
    thread.join(timeout_s)
    assert not thread.is_alive(), "the call did not return in time"
    succeeded, value = outcome[0]
    if not succeeded:
        raise value
    return value


@pytest.fixture
def make() -> Iterator[Make]:
    """Engines that are shut down when the test ends."""
    engines: list[StubEngine] = []

    def new(delay_s: float = 0.0) -> StubEngine:
        engines.append(StubEngine(delay_s=delay_s))
        return engines[-1]

    yield new
    for engine in engines:
        engine.release()
        bounded(engine.shutdown)


@pytest.fixture
def engine(make: Make) -> StubEngine:
    return make()


def open_session(engine: StubEngine, instance_id: str = "i1") -> str:
    return engine.open(CTX, instance_id, None)


@pytest.fixture
def sid(engine: StubEngine) -> str:
    return open_session(engine)


def remember(engine: StubEngine, sid: str, *texts: str) -> None:
    for text in texts:
        result = engine.call(sid, "remember", {"text": text})
        assert not result.is_error, result.content


def recall(engine: StubEngine, sid: str, query: str, **args: Any) -> ToolResult:
    result = engine.call(sid, "recall", {"query": query, **args})
    assert not result.is_error, result.content
    return result


def lines(result: ToolResult) -> list[str]:
    return [line for line in result.content.splitlines() if line.startswith("- ")]


def found(engine: StubEngine, sid: str, query: str, limit: int = 1000) -> list[str]:
    """The recalled texts, best first."""
    return [line[2:] for line in lines(recall(engine, sid, query, limit=limit))]


def finish(engine: StubEngine, sid: str) -> None:
    status = engine.quiesce(sid, WAIT_S)
    assert (status.done, status.pending) == (True, 0)


def start_processing(engine: StubEngine, sid: str) -> None:
    """Give the session's thread time to take the next item; needs a longer ``delay_s``."""
    assert not engine.quiesce(sid, 0.05).done


def outlast(engine: StubEngine, items: int) -> None:
    """Let ``items`` times ``delay_s`` pass, measured by the work of another session."""
    other = open_session(engine, "clock")
    remember(engine, other, *["tick"] * items)
    finish(engine, other)


def calls_made(engine: StubEngine, sid: str) -> int:
    records = engine.usage(sid)
    return records[0].calls if records else 0


def assert_usage(records: list[UsageRecord], texts: list[str]) -> None:
    tokens = sum(estimate_tokens(text) for text in texts)
    assert [(r.model, r.tokens_in, r.tokens_out, r.calls) for r in records] == [
        (EMBEDDER, tokens, 0, len(texts)),
        (SUMMARIZER, tokens, len(texts), len(texts)),
    ]
    assert all(r.wall_s >= 0 for r in records)


def step_of(*messages: tuple[str, str]) -> StepContext:
    return StepContext(
        phase="answer",
        step=1,
        messages=[Message(role=role, content=content) for role, content in messages],  # type: ignore[arg-type]
    )


def ask(text: str) -> StepContext:
    return step_of(("user", text))


# tools


def schema_of(engine: StubEngine, name: str) -> dict[str, Any]:
    [spec] = [spec for spec in engine.tools() if spec.name == name]
    assert spec.description
    return spec.parameters


def test_tool_specs(engine: StubEngine) -> None:
    assert sorted(spec.name for spec in engine.tools()) == ["recall", "remember"]

    schema = schema_of(engine, "remember")
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"text", "source_ids"}
    assert schema["required"] == ["text"]
    assert schema["properties"]["text"]["type"] == "string"
    assert schema["properties"]["source_ids"]["type"] == "array"
    assert schema["properties"]["source_ids"]["items"]["type"] == "string"

    schema = schema_of(engine, "recall")
    assert set(schema["properties"]) == {"query", "limit"}
    assert schema["required"] == ["query"]
    assert schema["properties"]["query"]["type"] == "string"
    assert schema["properties"]["limit"]["type"] == "integer"


def test_prompt_section_is_text(engine: StubEngine) -> None:
    assert engine.prompt_section().strip()


BAD_CALLS: list[tuple[str, dict[str, Any]]] = [
    ("forget", {"text": "x"}),
    ("", {}),
    ("Recall", {"query": "plum"}),
    ("snapshot", {}),
    ("remember", {}),
    ("remember", {"source_ids": ["a"]}),
    ("remember", {"text": "plum", "tag": "x"}),
    ("remember", {"text": 5}),
    ("remember", {"text": None}),
    ("remember", {"text": "plum", "source_ids": "s1"}),
    ("remember", {"text": "plum", "source_ids": [1]}),
    ("remember", {"text": "plum", "source_ids": ["a", None]}),
    ("remember", {"text": "plum", "source_ids": None}),
    ("recall", {}),
    ("recall", {"limit": 3}),
    ("recall", {"query": ["plum"]}),
    ("recall", {"query": "plum", "offset": 1}),
    ("recall", {"query": "plum", "limit": 0}),
    ("recall", {"query": "plum", "limit": -2}),
    ("recall", {"query": "plum", "limit": "3"}),
    ("recall", {"query": "plum", "limit": 2.5}),
    ("recall", {"query": "plum", "limit": True}),
    ("recall", {"query": "plum", "limit": None}),
]


@pytest.mark.parametrize(("tool", "args"), BAD_CALLS)
def test_agent_mistakes_are_error_results(
    tool: str, args: dict[str, Any], engine: StubEngine, sid: str
) -> None:
    remember(engine, sid, "plum tart")
    finish(engine, sid)
    usage = engine.usage(sid)

    result = engine.call(sid, tool, args)

    assert result.is_error
    assert result.content
    assert result.duration_ms > 0
    finish(engine, sid)
    assert engine.usage(sid) == usage
    assert found(engine, sid, "plum") == ["plum tart"]


def test_duration_is_set(engine: StubEngine, sid: str) -> None:
    assert engine.call(sid, "remember", {"text": "plum"}).duration_ms > 0
    assert engine.call(sid, "recall", {"query": "plum"}).duration_ms > 0


def test_remember_answers_without_waiting(engine: StubEngine, sid: str) -> None:
    engine.hold()

    for count, text in enumerate(["plum", "pear", "quince"], start=1):
        result = bounded(lambda t=text: engine.call(sid, "remember", {"text": t}))
        assert not result.is_error
        assert engine.pending(sid) == count


def test_recall_searches_processed_texts_only(engine: StubEngine, sid: str) -> None:
    remember(engine, sid, "plum jam")
    finish(engine, sid)
    engine.hold()
    remember(engine, sid, "plum wine")

    assert found(engine, sid, "plum") == ["plum jam"]
    assert found(engine, sid, "wine") == []

    engine.release()
    finish(engine, sid)
    assert found(engine, sid, "wine") == ["plum wine"]


def test_answer_format_with_nothing_pending(engine: StubEngine, sid: str) -> None:
    assert recall(engine, sid, "plum").content.strip() == "nothing found"
    remember(engine, sid, "plum jam", "pear jam", "quince paste")
    finish(engine, sid)

    assert recall(engine, sid, "jam").content.splitlines() == ["- plum jam", "- pear jam"]
    result = recall(engine, sid, "mango")
    assert result.content.strip() == "nothing found"
    assert not result.source_ids


@pytest.mark.parametrize("waiting", [3, 7])
def test_answer_mentions_the_pending_items(waiting: int, engine: StubEngine, sid: str) -> None:
    remember(engine, sid, "lime cordial")
    finish(engine, sid)
    engine.hold()
    remember(engine, sid, *["unripe medlar"] * waiting)

    hit = recall(engine, sid, "lime")
    miss = recall(engine, sid, "mango")

    assert lines(hit) == ["- lime cordial"]
    rest = [line for line in hit.content.splitlines() if not line.startswith("- ")]
    assert str(waiting) in " ".join(rest)
    assert lines(miss) == []
    assert "nothing found" in miss.content
    assert str(waiting) in miss.content


@pytest.mark.parametrize(
    ("text", "query", "matches"),
    [
        ("The Osprey dives", "osprey", True),
        ("the osprey dives", "OSPREY!", True),
        ("Ünïcode Ärger", "ärger", True),
        ("re-entry window", "entry", True),
        ("meet at 1430", "1430", True),
        ("category theory", "cat", False),
        ("snake_case naming", "snake", False),
        ("snake_case naming", "Snake_Case", True),
        ("the osprey dives", "heron", False),
        ("the osprey dives", "?! ...", False),
        ("the osprey dives", "", False),
    ],
)
def test_matching_is_by_whole_words(
    text: str, query: str, matches: bool, engine: StubEngine, sid: str
) -> None:
    remember(engine, sid, text)
    finish(engine, sid)

    assert found(engine, sid, query) == ([text] if matches else [])


def test_order_is_shared_words_then_recalls_then_age(engine: StubEngine, sid: str) -> None:
    pie, cake = "apple pie", "apple banana cake"
    bread, tart, mix = "banana bread", "cherry tart", "Apple, BANANA; cherry!"
    remember(engine, sid, pie, cake, bread, tart, mix)
    finish(engine, sid)
    assert found(engine, sid, "bread") == [bread]
    assert found(engine, sid, "tart") == [tart]
    assert found(engine, sid, "tart") == [tart]

    # shared words: mix 3, cake 2, the rest 1; recalls before: tart 2, bread 1, pie 0
    assert found(engine, sid, "apple banana cherry") == [mix, cake, tart, bread, pie]


def test_older_texts_come_first_among_equals(engine: StubEngine, sid: str) -> None:
    texts = ["fig zulu", "fig alpha", "fig mike"]
    remember(engine, sid, *texts)
    finish(engine, sid)

    assert found(engine, sid, "fig") == texts
    assert found(engine, sid, "fig") == texts


def test_limit_and_only_returned_texts_are_counted(engine: StubEngine, sid: str) -> None:
    notes = [f"note n{number}" for number in range(7)]
    remember(engine, sid, *notes)
    finish(engine, sid)

    assert lines(recall(engine, sid, "note")) == [f"- {note}" for note in notes[:5]]
    # recalls so far: n0..n4 once, n5 and n6 never
    assert found(engine, sid, "note", limit=2) == notes[:2]
    # n0 and n1 twice, n2..n4 once, n5 and n6 still never
    assert found(engine, sid, "note", limit=7) == notes


def test_a_recall_moves_a_text_forward(engine: StubEngine, sid: str) -> None:
    remember(engine, sid, "red one", "red two", "red three")
    finish(engine, sid)
    assert found(engine, sid, "three") == ["red three"]

    assert found(engine, sid, "red", limit=1) == ["red three"]


def test_source_ids_of_the_returned_texts(engine: StubEngine, sid: str) -> None:
    for text, ids in [("kiwi one", ["s2", "s1"]), ("kiwi two", ["s1", "s3", "s3"])]:
        assert not engine.call(sid, "remember", {"text": text, "source_ids": ids}).is_error
    remember(engine, sid, "kiwi three")
    finish(engine, sid)

    assert recall(engine, sid, "kiwi").source_ids == ["s2", "s1", "s3"]
    assert not recall(engine, sid, "three").source_ids
    # "kiwi two" now has one recall more than "kiwi one"
    assert recall(engine, sid, "two").source_ids == ["s1", "s3"]
    assert recall(engine, sid, "kiwi").source_ids == ["s1", "s3", "s2"]
    assert recall(engine, sid, "kiwi", limit=1).source_ids == ["s1", "s3"]


# context injection


def test_context_injection_gives_the_best_match_of_the_last_user_message(
    engine: StubEngine, sid: str
) -> None:
    remember(engine, sid, "apple banana cake", "cherry tart", "cherry plum crumble")
    finish(engine, sid)
    step = step_of(
        ("user", "apple banana"),
        ("assistant", "noted"),
        ("user", "cherry plum?"),
        ("assistant", "apple banana cake"),
        ("system", "apple banana"),
    )

    [message] = engine.context_injection(sid, step)

    assert message.role == "system"
    assert message.content.startswith("Recalled:")
    assert "cherry plum crumble" in message.content
    assert "cherry tart" not in message.content
    assert "apple" not in message.content


def test_context_injection_counts_as_a_recall(engine: StubEngine, sid: str) -> None:
    remember(engine, sid, "fig jam", "fig roll")
    finish(engine, sid)

    [message] = engine.context_injection(sid, ask("roll"))

    assert "fig roll" in message.content
    assert found(engine, sid, "fig") == ["fig roll", "fig jam"]


@pytest.mark.parametrize(
    "step",
    [
        step_of(),
        step_of(("system", "fig jam"), ("assistant", "fig jam")),
        ask("mango"),
        step_of(("user", "fig"), ("user", "mango")),
    ],
    ids=["no messages", "no user message", "no match", "only an earlier message matches"],
)
def test_context_injection_can_be_empty(step: StepContext, engine: StubEngine, sid: str) -> None:
    remember(engine, sid, "fig jam")
    finish(engine, sid)

    assert engine.context_injection(sid, step) == []


def test_context_injection_ignores_pending_texts(engine: StubEngine, sid: str) -> None:
    engine.hold()
    remember(engine, sid, "fig jam")

    assert engine.context_injection(sid, ask("fig")) == []


# background work, quiesce, usage


def test_usage_counts_processed_texts(engine: StubEngine, sid: str) -> None:
    assert engine.usage(sid) == []
    engine.hold()
    texts = ["abcdefgh", "abcdefghi", "x"]  # 2 + 3 + 1 tokens
    remember(engine, sid, *texts)
    assert engine.usage(sid) == []

    engine.release()
    finish(engine, sid)

    assert sum(estimate_tokens(text) for text in texts) == 6
    assert_usage(engine.usage(sid), texts)
    recall(engine, sid, "x")
    engine.context_injection(sid, ask("x"))
    assert_usage(engine.usage(sid), texts)
    remember(engine, sid, "y" * 41)
    finish(engine, sid)
    assert_usage(engine.usage(sid), [*texts, "y" * 41])


def test_hold_covers_sessions_opened_later(engine: StubEngine) -> None:
    engine.hold()
    sid = open_session(engine)
    remember(engine, sid, "plum")

    status = engine.quiesce(sid, 0.1)

    assert (status.done, status.pending) == (False, 1)
    engine.release()
    finish(engine, sid)


def test_quiesce_reports_the_time_it_waited(engine: StubEngine, sid: str) -> None:
    status = bounded(lambda: engine.quiesce(sid, 30.0))
    assert (status.done, status.pending) == (True, 0)
    assert 0 <= status.waited_s < 1

    engine.hold()
    remember(engine, sid, "plum", "pear")
    status = bounded(lambda: engine.quiesce(sid, 0.2))

    assert (status.done, status.pending) == (False, 2)
    assert 0.19 <= status.waited_s < 5


def test_waiting_quiesce_wakes_when_the_work_is_done(engine: StubEngine, sid: str) -> None:
    engine.hold()
    remember(engine, sid, "plum")
    thread, outcome = background(lambda: engine.quiesce(sid, 60.0))

    engine.release()
    status = result_of(thread, outcome)

    assert (status.done, status.pending) == (True, 0)


def test_waiting_quiesce_wakes_when_a_restore_empties_the_queue(
    engine: StubEngine, sid: str, tmp_path: Path
) -> None:
    engine.snapshot(sid, tmp_path / "empty")
    engine.hold()
    remember(engine, sid, "plum")
    thread, outcome = background(lambda: engine.quiesce(sid, 60.0))
    thread.join(0.05)  # let it start waiting

    engine.restore(sid, tmp_path / "empty")
    status = result_of(thread, outcome)

    assert (status.done, status.pending) == (True, 0)


def test_an_item_takes_delay_s_and_stays_pending(make: Make) -> None:
    engine = make(LONG_DELAY_S)
    sid = open_session(engine)
    bounded(lambda: remember(engine, sid, "plum"))

    status = engine.quiesce(sid, 0.2)

    assert (status.done, status.pending) == (False, 1)
    assert engine.pending(sid) == 1
    assert engine.usage(sid) == []
    assert found(engine, sid, "plum") == []


def test_items_are_processed_one_after_another(make: Make) -> None:
    engine = make(0.1)
    sid = open_session(engine)
    started = time.monotonic()
    remember(engine, sid, "plum a", "plum b", "plum c")

    finish(engine, sid)

    assert time.monotonic() - started >= 0.28
    assert found(engine, sid, "plum") == ["plum a", "plum b", "plum c"]


def test_processing_blocks_no_call(make: Make, tmp_path: Path) -> None:
    engine = make(LONG_DELAY_S)
    sid, other = open_session(engine), open_session(engine, "i2")
    engine.snapshot(sid, tmp_path / "empty")
    remember(engine, sid, "plum")
    start_processing(engine, sid)

    for session in (sid, other):
        bounded(lambda s=session: remember(engine, s, "pear"), 5)
        bounded(lambda s=session: recall(engine, s, "pear"), 5)
        bounded(lambda s=session: engine.pending(s), 5)
        bounded(lambda s=session: engine.usage(s), 5)
        bounded(lambda s=session: engine.context_injection(s, ask("pear")), 5)
        bounded(lambda s=session: engine.quiesce(s, 0), 5)
        bounded(lambda s=session: engine.snapshot(s, tmp_path / s), 5)
        bounded(lambda s=session: engine.restore(s, tmp_path / "empty"), 5)
        bounded(lambda s=session: engine.close(s), 5)


def test_a_waiting_session_does_not_block_another(engine: StubEngine, tmp_path: Path) -> None:
    waiting, other = open_session(engine), open_session(engine, "i2")
    engine.hold()
    remember(engine, waiting, "plum")
    thread, outcome = background(lambda: engine.quiesce(waiting, 60.0))
    thread.join(0.05)  # let it start waiting

    for session in (other, waiting):
        bounded(lambda s=session: remember(engine, s, "pear"), 5)
        bounded(lambda s=session: recall(engine, s, "pear"), 5)
        bounded(lambda s=session: engine.pending(s), 5)
        bounded(lambda s=session: engine.snapshot(s, tmp_path / s), 5)
    assert bounded(lambda: open_session(engine, "i3"), 5)

    engine.release()
    assert result_of(thread, outcome).done


def test_each_session_has_its_own_queue_worker(make: Make) -> None:
    engine = make(0.2)
    busy, quick = open_session(engine), open_session(engine, "i2")
    remember(engine, busy, *["slow plum"] * 40)  # eight seconds of work
    remember(engine, quick, "pear")

    status = bounded(lambda: engine.quiesce(quick, 4.0))

    assert (status.done, status.pending) == (True, 0)
    assert engine.pending(busy) > 0


def test_texts_from_many_threads_are_all_processed(engine: StubEngine, sid: str) -> None:
    def add(worker: int) -> None:
        remember(engine, sid, *[f"seed w{worker}n{number}" for number in range(25)])

    jobs = [background(lambda w=worker: add(w)) for worker in range(8)]
    for thread, outcome in jobs:
        result_of(thread, outcome)
    finish(engine, sid)

    assert calls_made(engine, sid) == 200
    assert len(set(found(engine, sid, "seed"))) == 200


# snapshot


def test_snapshot_does_not_wait_and_changes_nothing(
    engine: StubEngine, sid: str, tmp_path: Path
) -> None:
    remember(engine, sid, "plum jam")
    finish(engine, sid)
    usage = engine.usage(sid)
    engine.hold()
    remember(engine, sid, "pear jam", "fig jam")

    bounded(lambda: engine.snapshot(sid, tmp_path / "snap"))

    assert (tmp_path / "snap").is_dir()
    assert engine.pending(sid) == 2
    assert engine.usage(sid) == usage
    engine.release()
    finish(engine, sid)
    assert_usage(engine.usage(sid), ["plum jam", "pear jam", "fig jam"])
    assert found(engine, sid, "jam") == ["plum jam", "pear jam", "fig jam"]


def test_snapshot_of_an_item_being_processed(make: Make, tmp_path: Path) -> None:
    slow, quick = make(LONG_DELAY_S), make()
    sid = open_session(slow)
    remember(slow, sid, "plum", "pear")
    start_processing(slow, sid)

    bounded(lambda: slow.snapshot(sid, tmp_path / "snap"), 5)

    assert slow.pending(sid) == 2
    copy = open_session(quick)
    quick.restore(copy, tmp_path / "snap")
    finish(quick, copy)
    assert found(quick, copy, "plum pear") == ["plum", "pear"]
    assert_usage(quick.usage(copy), ["plum", "pear"])


def test_snapshots_taken_during_work_lose_and_repeat_nothing(
    engine: StubEngine, sid: str, tmp_path: Path
) -> None:
    texts = [f"seed n{number}" for number in range(300)]
    engine.hold()
    remember(engine, sid, *texts)
    engine.release()
    for number in range(10):
        engine.snapshot(sid, tmp_path / f"snap{number}")

    copy = open_session(engine, "copy")
    for number in range(10):
        engine.restore(copy, tmp_path / f"snap{number}")
        finish(engine, copy)

        assert_usage(engine.usage(copy), texts)
        assert found(engine, copy, "seed") == texts


@pytest.mark.parametrize("existing", ["file", "empty directory", "full directory"])
def test_snapshot_refuses_an_existing_path(
    existing: str, engine: StubEngine, sid: str, tmp_path: Path
) -> None:
    remember(engine, sid, "plum")
    finish(engine, sid)
    target = tmp_path / "base" / "snap"
    target.parent.mkdir()
    if existing == "file":
        target.write_text("precious")
    else:
        target.mkdir()
        if existing == "full directory":
            (target / "precious").write_text("precious")
    before = sorted(str(path) for path in target.parent.rglob("*"))

    with pytest.raises(FileExistsError):
        engine.snapshot(sid, target)

    assert sorted(str(path) for path in target.parent.rglob("*")) == before
    if existing == "file":
        assert target.read_text() == "precious"


def fail_writes(patch: pytest.MonkeyPatch) -> None:
    """Every attempt to open a file for writing fails, as on a full disk."""

    def refusing(real: Callable[..., Any]) -> Callable[..., Any]:
        def opener(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if set(mode) & set("wax+"):
                raise OSError(28, "no space left")
            return real(file, mode, *args, **kwargs)

        return opener

    real_os_open = os.open

    def low_level(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & (os.O_WRONLY | os.O_RDWR):
            raise OSError(28, "no space left")
        return real_os_open(path, flags, *args, **kwargs)

    patch.setattr(builtins, "open", refusing(builtins.open))
    patch.setattr(io, "open", refusing(io.open))
    patch.setattr(os, "open", low_level)


def fail_renames(patch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise OSError(5, "input/output error")

    patch.setattr(os, "rename", refuse)
    patch.setattr(os, "replace", refuse)


@pytest.mark.parametrize("break_disk", [fail_writes, fail_renames])
def test_a_snapshot_is_complete_or_absent(
    break_disk: Callable[[pytest.MonkeyPatch], None],
    engine: StubEngine,
    sid: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remember(engine, sid, "plum jam")
    finish(engine, sid)
    base = tmp_path / "base"
    base.mkdir()
    failed = False

    with monkeypatch.context() as patch:
        break_disk(patch)
        try:
            engine.snapshot(sid, base / "snap")
        except OSError:
            failed = True

    if failed:
        assert list(base.iterdir()) == []
        engine.snapshot(sid, base / "snap")  # the same path works once the disk does
    copy = open_session(engine, "copy")
    engine.restore(copy, base / "snap")
    assert found(engine, copy, "plum") == ["plum jam"]
    assert found(engine, sid, "plum") == ["plum jam"]


# restore


def test_restore_replaces_texts_recall_counts_queue_and_usage(
    engine: StubEngine, sid: str, tmp_path: Path
) -> None:
    remember(engine, sid, "red one", "red two")
    finish(engine, sid)
    engine.snapshot(sid, tmp_path / "early")
    assert found(engine, sid, "two") == ["red two"]
    engine.hold()
    remember(engine, sid, "red three")
    engine.snapshot(sid, tmp_path / "late")
    remember(engine, sid, "red four")

    engine.restore(sid, tmp_path / "early")
    assert engine.pending(sid) == 0
    engine.release()
    finish(engine, sid)
    assert_usage(engine.usage(sid), ["red one", "red two"])
    assert found(engine, sid, "red") == ["red one", "red two"]

    engine.hold()
    engine.restore(sid, tmp_path / "late")
    assert engine.pending(sid) == 1
    assert found(engine, sid, "red") == ["red two", "red one"]
    engine.release()
    finish(engine, sid)
    assert_usage(engine.usage(sid), ["red one", "red two", "red three"])


def test_restore_into_other_engines_any_number_of_times(make: Make, tmp_path: Path) -> None:
    first = make()
    sid = open_session(first)
    for text, ids in [("red one", ["a"]), ("red two", ["b"])]:
        first.call(sid, "remember", {"text": text, "source_ids": ids})
    finish(first, sid)
    found(first, sid, "two")
    first.hold()
    remember(first, sid, "red three")
    first.snapshot(sid, tmp_path / "snap")
    bounded(first.shutdown)

    for _ in range(2):
        engine = make()
        for _ in range(3):
            copy = open_session(engine)
            engine.restore(copy, tmp_path / "snap")
            finish(engine, copy)

            result = recall(engine, copy, "red")
            assert lines(result) == ["- red two", "- red one", "- red three"]
            assert result.source_ids == ["b", "a"]
            assert_usage(engine.usage(copy), ["red one", "red two", "red three"])
            remember(engine, copy, "red extra")
            finish(engine, copy)


OTHER_PROCESS = """
import sys
from pathlib import Path

from memh.memory.base import RunContext
from memh.memory.stub import StubEngine, StubMemory

engine = StubEngine()
memory = StubMemory(engine)
memory.open(RunContext(run_id="r", arm="a"), "i", None)
memory.restore(Path(sys.argv[1]))
assert memory.quiesce(10).done
print(memory.call("recall", {"query": "heron"}).content)
engine.shutdown()
"""


def test_restore_in_another_process(engine: StubEngine, sid: str, tmp_path: Path) -> None:
    remember(engine, sid, "heron one")
    finish(engine, sid)
    engine.hold()
    remember(engine, sid, "heron two")
    engine.snapshot(sid, tmp_path / "snap")
    source = str(Path(memh.__file__).parents[1])
    env = os.environ | {"PYTHONPATH": source}

    done = subprocess.run(
        [sys.executable, "-c", OTHER_PROCESS, str(tmp_path / "snap")],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["- heron one", "- heron two"]


@pytest.mark.parametrize("pause_background", [False, True])
@pytest.mark.parametrize("kind", ["missing", "file", "empty directory", "other directory"])
def test_restore_of_no_snapshot_changes_nothing(
    kind: str, pause_background: bool, engine: StubEngine, sid: str, tmp_path: Path
) -> None:
    remember(engine, sid, "plum")
    finish(engine, sid)
    engine.hold()
    remember(engine, sid, "pear")
    path = tmp_path / "not-a-snapshot"
    if kind == "file":
        path.write_text("junk")
    elif kind != "missing":
        path.mkdir()
        if kind == "other directory":
            (path / "readme.txt").write_text("junk")

    with pytest.raises(FileNotFoundError):
        engine.restore(sid, path, pause_background=pause_background)

    assert engine.pending(sid) == 1
    engine.release()
    finish(engine, sid)  # not paused either
    assert found(engine, sid, "plum pear") == ["plum", "pear"]


def test_a_held_item_of_the_old_state_never_reaches_the_new_one(
    engine: StubEngine, sid: str, tmp_path: Path
) -> None:
    engine.snapshot(sid, tmp_path / "empty")
    engine.hold()
    remember(engine, sid, "old plum")
    engine.quiesce(sid, 0.05)  # let the session's thread pick the item up, if it does so

    engine.restore(sid, tmp_path / "empty")
    engine.release()
    remember(engine, sid, "new pear")
    finish(engine, sid)

    assert found(engine, sid, "plum pear") == ["new pear"]
    assert_usage(engine.usage(sid), ["new pear"])


def test_an_item_being_processed_never_reaches_the_new_state(make: Make, tmp_path: Path) -> None:
    engine = make(0.8)
    sid = open_session(engine)
    engine.snapshot(sid, tmp_path / "empty")
    remember(engine, sid, "old plum")
    assert not engine.quiesce(sid, 0.4).done  # half of the old item's delay has passed

    engine.restore(sid, tmp_path / "empty")
    added = time.monotonic()
    remember(engine, sid, "new pear")
    finish(engine, sid)

    # the new item gets its own full delay, not what was left of the old one's
    assert time.monotonic() - added >= 0.75
    assert found(engine, sid, "plum pear") == ["new pear"]
    assert_usage(engine.usage(sid), ["new pear"])


def test_restoring_the_item_being_processed_processes_it_once(make: Make, tmp_path: Path) -> None:
    engine = make(0.3)
    sid = open_session(engine)
    remember(engine, sid, "plum")
    start_processing(engine, sid)
    engine.snapshot(sid, tmp_path / "snap")

    engine.restore(sid, tmp_path / "snap")
    assert engine.pending(sid) == 1
    finish(engine, sid)
    outlast(engine, 2)

    assert_usage(engine.usage(sid), ["plum"])
    assert found(engine, sid, "plum") == ["plum"]


@pytest.mark.parametrize("same_item", [False, True])
def test_a_paused_restore_stops_the_item_being_processed(
    same_item: bool, make: Make, tmp_path: Path
) -> None:
    engine = make(0.3)
    sid = open_session(engine)
    engine.snapshot(sid, tmp_path / "empty")
    remember(engine, sid, "plum")
    start_processing(engine, sid)
    engine.snapshot(sid, tmp_path / "busy")

    engine.restore(sid, tmp_path / ("busy" if same_item else "empty"), pause_background=True)
    outlast(engine, 2)

    assert engine.pending(sid) == int(same_item)
    assert engine.usage(sid) == []
    assert found(engine, sid, "plum") == []


def test_a_paused_queue_stands_still_until_restored_without_pause(
    engine: StubEngine, sid: str, tmp_path: Path
) -> None:
    engine.hold()
    remember(engine, sid, "plum")
    engine.snapshot(sid, tmp_path / "snap")
    engine.restore(sid, tmp_path / "snap", pause_background=True)
    engine.release()  # does not end the pause

    assert not engine.quiesce(sid, 0.2).done
    remember(engine, sid, "pear")
    status = engine.quiesce(sid, 0.2)
    assert (status.done, status.pending) == (False, 2)
    assert found(engine, sid, "plum pear") == []
    assert engine.usage(sid) == []

    other = open_session(engine, "i2")  # other sessions go on
    remember(engine, other, "fig")
    finish(engine, other)
    engine.restore(other, tmp_path / "snap")
    finish(engine, other)
    engine.hold()
    engine.release()  # still paused
    assert not engine.quiesce(sid, 0.1).done
    assert engine.pending(sid) == 2

    # a snapshot of a paused session is an ordinary one
    engine.snapshot(sid, tmp_path / "paused")
    engine.restore(other, tmp_path / "paused")
    finish(engine, other)
    assert found(engine, other, "plum pear") == ["plum", "pear"]
    assert engine.pending(sid) == 2

    engine.restore(sid, tmp_path / "paused")
    finish(engine, sid)
    assert found(engine, sid, "plum pear") == ["plum", "pear"]
    remember(engine, sid, "quince")
    finish(engine, sid)


# sessions


def test_session_ids_are_unguessable(make: Make) -> None:
    first, second = make(), make()

    ids = [open_session(engine) for engine in (first, second) for _ in range(20)]

    assert len(set(ids)) == 40
    assert all(isinstance(sid, str) and len(sid) >= 11 for sid in ids)


def test_sessions_share_nothing(engine: StubEngine) -> None:
    first = engine.open(CTX, "same", Scope(audience="team"))
    second = engine.open(CTX, "same", Scope(audience="team"))
    assert first != second
    remember(engine, first, "plum")
    finish(engine, first)

    assert engine.pending(second) == 0
    assert engine.usage(second) == []
    assert found(engine, second, "plum") == []
    engine.close(second)
    assert found(engine, first, "plum") == ["plum"]


@pytest.mark.parametrize("state", ["closed", "never opened"])
def test_unknown_sessions(state: str, engine: StubEngine, sid: str, tmp_path: Path) -> None:
    engine.snapshot(sid, tmp_path / "snap")
    gone = "no-such-session"
    if state == "closed":
        gone = open_session(engine, "i2")
        engine.close(gone)
    calls: list[Callable[[], object]] = [
        lambda: engine.call(gone, "recall", {"query": "x"}),
        lambda: engine.call(gone, "remember", {"text": "x"}),
        lambda: engine.call(gone, "no_such_tool", {}),
        lambda: engine.context_injection(gone, step_of()),
        lambda: engine.quiesce(gone, 1.0),
        lambda: engine.pending(gone),
        lambda: engine.usage(gone),
        lambda: engine.snapshot(gone, tmp_path / "new"),
        lambda: engine.restore(gone, tmp_path / "snap"),
    ]

    assert issubclass(UnknownSessionError, LookupError)
    for call in calls:
        with pytest.raises(UnknownSessionError):
            call()

    assert not (tmp_path / "new").exists()
    engine.close(gone)
    engine.close(gone)
    assert engine.pending(sid) == 0


def new_threads(before: set[threading.Thread]) -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread not in before]


def assert_stopped(threads: list[threading.Thread]) -> None:
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()


@pytest.mark.parametrize("state", ["idle", "held", "processing", "paused"])
def test_close_stops_the_session_thread(state: str, make: Make, tmp_path: Path) -> None:
    before = set(threading.enumerate())
    engine = make(LONG_DELAY_S if state == "processing" else 0.0)
    first, second = open_session(engine), open_session(engine, "i2")
    if state == "held":
        engine.hold()
    for sid in (first, second):
        if state == "paused":
            engine.snapshot(sid, tmp_path / sid)
            engine.restore(sid, tmp_path / sid, pause_background=True)
        remember(engine, sid, "plum")
    if state == "idle":
        finish(engine, first)
        finish(engine, second)
    if state == "processing":
        start_processing(engine, first)
    threads = new_threads(before)
    assert len(threads) == 2

    bounded(lambda: engine.close(first), 5)
    bounded(lambda: engine.close(second), 5)

    assert_stopped(threads)


def test_shutdown_closes_every_session_and_stops_every_thread(make: Make) -> None:
    before = set(threading.enumerate())
    engine = make(LONG_DELAY_S)
    sessions = [open_session(engine, f"i{number}") for number in range(3)]
    for sid in sessions:
        remember(engine, sid, "plum")
    threads = new_threads(before)
    engine.hold()

    bounded(engine.shutdown, 5)

    assert_stopped(threads)
    for sid in sessions:
        with pytest.raises(UnknownSessionError):
            engine.pending(sid)


# StubMemory


def opened(engine: StubEngine) -> StubMemory:
    memory = StubMemory(engine)
    memory.open(CTX, "i1", None)
    return memory


def test_stub_memory_identity_needs_no_session(engine: StubEngine) -> None:
    memory = StubMemory(engine)

    assert isinstance(memory, MemorySystem)
    assert (memory.name, memory.version) == ("stub", "1")
    assert memory.tools() == engine.tools()
    assert memory.prompt_section() == engine.prompt_section()
    memory.close()


def test_stub_memory_is_one_session_of_its_engine(engine: StubEngine, tmp_path: Path) -> None:
    memory, other = opened(engine), opened(engine)
    engine.hold()
    assert not memory.call("remember", {"text": "plum", "source_ids": ["s9"]}).is_error
    assert (memory.pending(), other.pending()) == (1, 0)
    memory.snapshot(tmp_path / "snap")
    other.restore(tmp_path / "snap", pause_background=True)
    engine.release()

    status = memory.quiesce(WAIT_S)
    assert (status.done, status.pending) == (True, 0)
    assert memory.call("recall", {"query": "plum"}).source_ids == ["s9"]
    [message] = memory.context_injection(ask("plum"))
    assert "plum" in message.content
    assert_usage(memory.usage(), ["plum"])
    assert not other.quiesce(0.1).done
    assert other.usage() == []


def test_stub_memory_cannot_be_opened_twice(engine: StubEngine) -> None:
    memory = opened(engine)
    memory.call("remember", {"text": "plum"})
    assert memory.quiesce(WAIT_S).done

    with pytest.raises(RuntimeError):
        memory.open(CTX, "i2", None)

    assert memory.call("recall", {"query": "plum"}).content.splitlines() == ["- plum"]


def test_stub_memory_close_ends_the_session_and_it_can_reopen(engine: StubEngine) -> None:
    before = set(threading.enumerate())
    memory = StubMemory(engine)
    for _ in range(3):
        memory.open(CTX, "i1", None)
        assert memory.call("recall", {"query": "plum"}).content.strip() == "nothing found"
        memory.call("remember", {"text": "plum"})
        assert memory.quiesce(WAIT_S).done
        threads = new_threads(before)
        bounded(memory.close)
        memory.close()
        assert_stopped(threads)
        with pytest.raises(MemoryClosedError):
            memory.pending()
