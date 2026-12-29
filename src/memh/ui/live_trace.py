"""The traces that the live view shows: that of what goes on, and what it needs of others."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from memh.ui.live_plan import Unit
from memh.ui.live_progress import Activity, Reading, Target
from memh.ui.trace import Judged, TraceFiles

# What is going on as long as there is no record of it.
_AT_FIRST = {"reading": "read", "answering": "think", "judging": "judge"}
_KEPT_CHARACTERS = 200


class LiveTraces:
    """Finds the traces of units and sources, and keeps what the state needs of them each time."""

    def __init__(self, run_dir: Path) -> None:
        self._files = TraceFiles(run_dir)
        self._questions: dict[tuple[Unit, int], str] = {}  # by unit and its last change
        self._speed: tuple[tuple[Target, int], float | None] | None = None

    def current(self, activity: Activity, writing: dict[str, Any] | None) -> dict[str, Any]:
        """Return the trace of what goes on; `writing` is its entry in the live file."""
        target = activity.target
        doing = _AT_FIRST[activity.kind]
        live = {"doing": doing, "tool": None, "text": "", "since": activity.since}
        found = self._find(target)
        if activity.kind == "judging" and found is not None:
            # A judgment that is there may be an earlier one, until the event comes.
            steps = [step for step in found["steps"] if step["kind"] != "judge"]
            return found | {"steps": steps, "live": live} | _place(target)
        if found is None or _is_older(found, activity.since):
            found = _without_steps(target, live)
        live = found["live"]
        if writing is not None and live is not None and _time(writing) >= _time(live):
            found["live"] = {name: writing[name] for name in ("doing", "tool", "text", "since")}
        return found | _place(target)

    def ended(self, target: Target) -> dict[str, Any]:
        """Return the trace of a unit or source that nobody works on."""
        found = self._find(target)
        if found is None:
            found = _without_steps(target, None)
        elif isinstance(target, Unit) and target.label is not None and not _has_judge(found):
            judged = Judged(target.label, by_rule=True)
            found = self._find(target, judged) or found
        return found | {"live": None} | _place(target)

    def speed(self, target: Target | None) -> float | None:
        """Return the tokens a second that the agent's model wrote, None if that is not known."""
        if target is None:
            return None
        key = target, target.changed if isinstance(target, Unit) else 0
        if self._speed is None or self._speed[0] != key:
            self._speed = key, _tokens_per_s(self._find(target))
        return self._speed[1]

    def questions(self, units: Sequence[Unit]) -> list[str]:
        """Return the beginning of what was asked in each unit, "" without a record of it."""
        before = self._questions
        self._questions = {}  # only those asked for now are kept
        for unit in units:
            key = unit, unit.changed
            self._questions[key] = before[key] if key in before else _asked(self._find(unit))
        return list(self._questions.values())

    def _find(self, target: Target, judged: Judged | None = None) -> dict[str, Any] | None:
        job = target.job
        if isinstance(target, Unit):
            probe = target.question.probe
            return self._files.question(job.instance, job.arm, probe, target.repeat, judged=judged)
        if target.source is None:
            return None
        return self._files.source(job.instance, job.arm, target.source)


def entry_of(target: Target, entries: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the entry of the live file for a unit or source, None if there is none."""
    names = names_of(target)
    wanted = {name: names[name] for name in ("instance", "arm", "probe", "source")}
    return next((entry for entry in entries if entry | wanted == entry), None)


def names_of(target: Target) -> dict[str, Any]:
    """Return the fields that say which unit or source it is; those that do not apply are None."""
    unit = target if isinstance(target, Unit) else None
    return {
        "benchmark": target.job.bench.id,
        "instance": target.job.instance,
        "arm": target.job.arm,
        "probe": unit and unit.question.probe,
        "repeat": unit and unit.repeat,
        "source": target.source if isinstance(target, Reading) else None,
    }


def _place(target: Target) -> dict[str, Any]:
    """Return which question of its lane, or which source of its instance, it is."""
    if isinstance(target, Unit):
        question = target.question
        of = len(question.lane.questions)
        return {"type": question.type, "position": question.position, "of": of}
    return {"type": None, "position": target.position, "of": target.of}


def _without_steps(target: Target, live: dict[str, Any] | None) -> dict[str, Any]:
    kind = "question" if isinstance(target, Unit) else "source"
    return {"kind": kind, **names_of(target), "steps": [], "live": live}


def _is_older(found: dict[str, Any], since: str) -> bool:
    """True if a trace is that of an earlier try, because its last record is from before `since`.

    A trace with a judgment is over, so it is an earlier one too.
    """
    live = found["live"]
    return live is None or _time(live) < datetime.fromisoformat(since)


def _time(live: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(live["since"])


def _has_judge(found: dict[str, Any]) -> bool:
    return any(step["kind"] == "judge" for step in found["steps"])


def _asked(found: dict[str, Any] | None) -> str:
    steps = [] if found is None else found["steps"]
    texts = (str(step["text"]) for step in steps if step["kind"] == "ask")
    return next(texts, "")[:_KEPT_CHARACTERS]


def _tokens_per_s(found: dict[str, Any] | None) -> float | None:
    steps = [] if found is None else found["steps"]
    # The judge is another model, and what was asked or read took no time.
    made = [step for step in steps if step["kind"] in ("tool", "say", "answer")]
    seconds = sum(step["secs"] for step in made)
    return sum(step["tokens_out"] for step in made) / seconds if seconds else None
