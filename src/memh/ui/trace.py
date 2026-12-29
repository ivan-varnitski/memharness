"""The steps of one question or source, read from the trace files while the run writes them."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, get_args

from memh.agent.answer import SUBMIT_ANSWER, parse_answer
from memh.ids import cited_ids
from memh.schema import Answer, Label
from memh.trace import trace_path

# The `tta_offset` in the judge's records of an exam answer.
_EXAM = -1

# The message of `memh.agent.prompts.source_message`.
_SOURCE_MESSAGE = re.compile(
    r"New material arrived \(source_id: .*?, platform: (?P<platform>.*?), time: .*?\):\n\n"
    r"(?P<text>.*)",
    re.DOTALL,
)
_CODE_FENCE = re.compile(r"```[A-Za-z0-9]* *\r?\n(?P<content>.*)```", re.DOTALL)
_GOLD_ANSWERS = re.compile(r'"gold_answers":\s*')
# How the judge's message begins, which can be cut off further on.
_JUDGE_MESSAGE = '{"question":'

# What a question or a source is found by: its kind, its ID and the repeat, None for a source.
type _Key = tuple[str, str, int | None]


@dataclass(frozen=True)
class Judged:
    """A judgment that the caller knows, which replaces what the judge's trace says."""

    label: str
    why: str = ""
    gold: tuple[str, ...] = ()
    by_rule: bool = False


@dataclass
class _Call:
    """One call of the model, without the messages it got, and the records of its tool calls."""

    asked: str | None  # what the agent was shown, if something new began with this call
    at: str
    text: str
    tool_calls: list[dict[str, Any]]
    took: dict[str, Any]  # the time and the tokens, as every step has them
    results: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _Try:
    """One try at a question or a source."""

    benchmark: str
    env_step: int | None = None  # that of the last call
    calls: list[_Call] = field(default_factory=list)

    def last_at(self) -> str:
        """Return the time of the last record."""
        last = self.calls[-1]
        return str(last.results[-1]["at"]) if last.results else last.at


@dataclass
class _Judging:
    """The calls of the judge for one answer."""

    gold: list[str]  # from the first call
    at: str = ""  # this and the rest from the last one
    reply: str = ""
    took: dict[str, Any] = field(default_factory=dict)


class TraceFiles:
    """Reads the traces of a run again and again, and of each file only what is new.

    Not safe to share between threads without a lock.
    """

    def __init__(self, run_dir: Path) -> None:
        self._traces_dir = run_dir / "traces"
        self._agents: dict[tuple[str, str], _AgentTrace] = {}
        self._judges: dict[tuple[str, str], _JudgeTrace] = {}

    def question(
        self, instance: str, arm: str, probe: str, repeat: int, *, judged: Judged | None = None
    ) -> dict[str, Any] | None:
        """Return the last try at a question, or at a unit of an environment, and its judgment.

        None without a record of it. `judged` replaces what the judge wrote, if it wrote anything.
        """
        last = self._last_try(instance, arm, ("question", probe, repeat))
        if last is None:
            return None
        steps = list(_steps(last))
        live = _live(last, steps)
        judge = _judge_step(self._judging(instance, arm, probe, repeat, last), judged)
        if judge is not None:
            steps.append(judge)
        return {
            "kind": "question",
            "benchmark": last.benchmark,
            "instance": instance,
            "arm": arm,
            "probe": probe,
            "repeat": repeat,
            "source": None,
            "steps": steps,
            "live": live if judge is None else None,
        }

    def source(self, instance: str, arm: str, source: str) -> dict[str, Any] | None:
        """Return the last reading of a source, or None without a record of it."""
        last = self._last_try(instance, arm, ("source", source, None))
        if last is None:
            return None
        steps = list(_steps(last, source))
        return {
            "kind": "source",
            "benchmark": last.benchmark,
            "instance": instance,
            "arm": arm,
            "probe": None,
            "repeat": None,
            "source": source,
            "steps": steps,
            "live": _live(last, steps),
        }

    def _last_try(self, instance: str, arm: str, key: _Key) -> _Try | None:
        trace = self._agents.get((instance, arm))
        if trace is None:
            path = trace_path(self._traces_dir, f"{instance}__{arm}")
            trace = self._agents[instance, arm] = _AgentTrace(path)
        trace.refresh()
        return trace.tries.get(key)

    def _judging(
        self, instance: str, arm: str, probe: str, repeat: int, last: _Try
    ) -> _Judging | None:
        """Return what the judge wrote about the last try; a judgment of an older one is none."""
        trace = self._judges.get((instance, arm))
        if trace is None:
            path = trace_path(self._traces_dir, f"judge__{instance}__{arm}")
            trace = self._judges[instance, arm] = _JudgeTrace(path)
        trace.refresh()
        judging = trace.judgings.get((probe, repeat))
        if judging is None:
            return None
        # A coarse clock can give both the same time.
        newer = datetime.fromisoformat(judging.at) >= datetime.fromisoformat(last.last_at())
        return judging if newer else None


class _GrowingFile:
    """A file of JSON lines that is read while it grows."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._offset = 0  # the end of the last complete line that was read

    def new_records(self) -> Iterator[dict[str, Any]]:
        """Return the objects in the complete lines that are new since the last call."""
        try:
            with self._path.open("rb") as file:
                file.seek(self._offset)
                new = file.read()
        except FileNotFoundError:
            return iter(())
        end = new.rfind(b"\n") + 1
        self._offset += end
        parsed = map(_parse_line, new[:end].split(b"\n"))
        return (record for record in parsed if record is not None)


class _AgentTrace:
    """The last try at each question and source in the trace of an instance on an arm."""

    def __init__(self, path: Path) -> None:
        self._file = _GrowingFile(path)
        self.tries: dict[_Key, _Try] = {}

    def refresh(self) -> None:
        """Take in what was written since the last time."""
        for record in self._file.new_records():
            key = _key(record)
            if key is None:
                continue
            if record["kind"] == "model_call":
                self._add_call(key, record)
            elif key in self.tries:
                # IDs of calls repeat, so a result belongs to the reply directly before it.
                self.tries[key].calls[-1].results.append(record)

    def _add_call(self, key: _Key, record: dict[str, Any]) -> None:
        env_step = record.get("env_step")
        current = self.tries.get(key)
        first = record["step"] == 1
        if current is None or (first and not _goes_on(current, env_step)):
            current = self.tries[key] = _Try(record["benchmark"])
        reply = record["reply"]
        call = _Call(
            asked=_asked(record["new_messages"]) if first or not current.calls else None,
            at=record["at"],
            text=reply["content"],
            tool_calls=reply["tool_calls"],
            took=_took(record),
        )
        current.calls.append(call)
        current.env_step = env_step


class _JudgeTrace:
    """The last judging of each exam answer in the judge's trace of an instance on an arm."""

    def __init__(self, path: Path) -> None:
        self._file = _GrowingFile(path)
        self.judgings: dict[tuple[str, int], _Judging] = {}
        self._by_judge: set[tuple[str, int]] = set()  # where the last first call was the judge's

    def refresh(self) -> None:
        """Take in what was written since the last time."""
        for record in self._file.new_records():
            if record.get("phase") != "judge" or record.get("tta_offset") != _EXAM:
                continue
            key = record["probe_id"], record["repeat"]
            if record["step"] == 1:
                asked = _asked(record["new_messages"])
                # A benchmark's own scorer writes here too. It gives scores and no label, so its
                # calls must not replace a judgment. Only the judge is asked with a JSON object.
                if asked.startswith(_JUDGE_MESSAGE):
                    self._by_judge.add(key)
                    self.judgings[key] = _Judging(gold=_gold(asked))
                else:
                    self._by_judge.discard(key)
            if key not in self._by_judge:
                continue
            judging = self.judgings[key]
            judging.at = record["at"]
            judging.reply = record["reply"]["content"]
            judging.took = _took(record)


def _parse_line(line: bytes) -> dict[str, Any] | None:
    """Return the JSON object in a line, or None if it holds none."""
    try:
        # A model can give a call NaN as an argument, which the JSON for the page cannot hold.
        # A damaged byte must not hide the rest of its line.
        record = json.loads(line.decode("utf-8", errors="replace"), parse_constant=str)
    except (ValueError, RecursionError):
        return None
    return record if isinstance(record, dict) else None


def _key(record: dict[str, Any]) -> _Key | None:
    """Return what a record of the agent belongs to, or None if it is never shown."""
    match record.get("phase"):
        case "answer" if record.get("tta_offset") is None:
            return "question", record["probe_id"], record["repeat"]
        case "env" if record["unit"] is not None:
            return "question", record["unit"], record["repeat"]
        case "internalize":
            return "source", record["source_id"], None
    return None


def _goes_on(current: _Try, env_step: int | None) -> bool:
    """True if a first call belongs to the present try, as one of a later step of its episode."""
    return env_step is not None and current.env_step is not None and env_step > current.env_step


def _asked(new_messages: list[dict[str, Any]]) -> str:
    """Return the first user message of the new turn; after it may come some of the memory."""
    asked = None
    for message in new_messages:
        if message["role"] in ("assistant", "tool"):
            asked = None
        elif message["role"] == "user" and asked is None:
            asked = message["content"]
    return asked or ""


def _took(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "secs": record["latency_ms"] / 1000,
        "tokens_in": record["tokens_in"],
        "tokens_out": record["tokens_out"],
    }


def _nothing() -> dict[str, Any]:
    return {"secs": 0.0, "tokens_in": 0, "tokens_out": 0}


def _steps(shown: _Try, source: str | None = None) -> Iterator[dict[str, Any]]:
    """Yield the steps of a try: what the agent was shown and what it did."""
    for call in shown.calls:
        if call.asked is not None:
            yield _ask_step(call.asked) if source is None else _source_step(source, call.asked)
        if call.tool_calls:
            yield from _call_steps(call)
        else:
            yield {"kind": "say", "text": call.text, **call.took}


def _ask_step(text: str) -> dict[str, Any]:
    return {"kind": "ask", "text": text}


def _source_step(source: str, message: str) -> dict[str, Any]:
    found = _SOURCE_MESSAGE.fullmatch(message)
    platform, text = ("", message) if found is None else (found["platform"], found["text"])
    return {"kind": "source", "id": source, "platform": platform, "text": text}


def _call_steps(call: _Call) -> Iterator[dict[str, Any]]:
    """Yield a step for each tool call of a reply up to an accepted answer, which ends it."""
    left = list(call.results)
    took = call.took  # the first step carries it, so that sums over the steps are right
    for made in call.tool_calls:
        record = next((one for one in left if one["call_id"] == made["id"]), None)
        if record is not None:
            left.remove(record)
        answer = _accepted(made, record)
        if answer is not None:
            yield _answer_step(answer, took)
            return
        yield _tool_step(made, record, took)
        took = _nothing()


def _accepted(made: dict[str, Any], record: dict[str, Any] | None) -> Answer | None:
    """Return the answer that a call submitted, or None if it is another call or was refused."""
    if made["name"] != SUBMIT_ANSWER.name or record is None or record["is_error"]:
        return None
    try:
        return parse_answer(made["args"])
    except ValueError:
        # An environment may have a tool of the same name with other arguments.
        return None


def _answer_step(answer: Answer, took: dict[str, Any]) -> dict[str, Any]:
    text = answer.answer
    if answer.status == "conflict":
        text = f"{text} ({' / '.join(answer.alternatives)})".strip()
    # A dict serves as an ordered set.
    cites = dict.fromkeys(
        cited for citation in answer.citations for cited in sorted(cited_ids([citation]))
    )
    return {
        "kind": "answer",
        "text": text,
        "declined": answer.status == "abstained",
        "cites": list(cites),
        **took,
    }


def _tool_step(
    made: dict[str, Any], record: dict[str, Any] | None, took: dict[str, Any]
) -> dict[str, Any]:
    return {
        "kind": "tool",
        "name": made["name"],
        "args": made["args"],
        "result": None if record is None else record["result"],
        "error": record is not None and record["is_error"],
        "tool_ms": 0.0 if record is None else record["duration_ms"],
        **took,
    }


def _live(shown: _Try, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Say what goes on after the last record of the agent."""
    doing, tool = "think", None
    if steps[-1]["kind"] == "answer":
        doing = "judge"
    else:
        # Only the calls of the last reply can still wait.
        waiting = [step for step in _call_steps(shown.calls[-1]) if step["result"] is None]
        if waiting:
            doing, tool = "call", waiting[0]["name"]
    return {"doing": doing, "tool": tool, "text": "", "since": shown.last_at()}


def _judge_step(judging: _Judging | None, judged: Judged | None) -> dict[str, Any] | None:
    """Return the step of the judge, or None if there is no judgment."""
    took = _nothing() if judging is None else judging.took
    if judged is not None:
        label: str | None = judged.label
        why, gold, by_rule = judged.why, list(judged.gold), judged.by_rule
    elif judging is not None:
        label, why = _verdict(judging.reply)
        gold, by_rule = judging.gold, False
    else:
        return None
    return {"kind": "judge", "label": label, "why": why, "gold": gold, "by_rule": by_rule, **took}


def _verdict(reply: str) -> tuple[str | None, str]:
    """Return the label and the reason in a reply of the judge, None and "" if it has none."""
    text = reply.strip()
    fenced = _CODE_FENCE.fullmatch(text)
    try:
        verdict = json.loads(text if fenced is None else fenced["content"])
    except (ValueError, RecursionError):
        return None, ""
    if not isinstance(verdict, dict):
        return None, ""
    label, why = verdict.get("label"), verdict.get("rationale")
    if label not in get_args(Label) or not isinstance(why, str):
        return None, ""
    return label, why


def _gold(message: str) -> list[str]:
    """Return the gold answers in the message to the judge.

    They are read on their own, because a long answer after them can have cut the message off.
    """
    found = _GOLD_ANSWERS.search(message)
    if found is None:
        return []
    try:
        gold, _ = json.JSONDecoder().raw_decode(message, found.end())
    except ValueError:  # cut off within them
        return []
    return [str(answer) for answer in gold]
