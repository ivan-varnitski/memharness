"""The failure browser: the probes on which the arms disagree, with filters."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from markupsafe import Markup

from memh.config import arm_name
from memh.report.context import ReportContext, render_template
from memh.report.failures import ArmAnswer, Failure, failures
from memh.store import ResultStore
from memh.trace import trace_path


@dataclass(frozen=True)
class _ShownAnswer:
    answer: ArmAnswer
    right: int  # number of repeats
    trace_missing: bool


@dataclass(frozen=True)
class _Entry:
    failure: Failure
    answers: list[_ShownAnswer]
    right: list[str]  # the arms that are right in all repeats
    wrong: list[str]  # the other arms with a judged repeat
    unjudged: list[str]


# The entries of the list, and how many probes each benchmark has with those that are left out.
Listed = tuple[list[Failure], dict[str, int]]


def listed_failures(store: ResultStore, ctx: ReportContext) -> Listed:
    """Return what the panel lists."""
    return failures(store, ctx.run_dir / "traces", [arm_name(arm) for arm in ctx.config.arms])


def render(store: ResultStore, ctx: ReportContext, listed: Listed | None = None) -> Markup:
    """Render the list with its filters, or nothing if the arms agree on every probe.

    `listed` is the result of `listed_failures`, if the caller has it already.
    """
    traces_dir = ctx.run_dir / "traces"
    arms = [arm_name(arm) for arm in ctx.config.arms]
    found, counts = listed or listed_failures(store, ctx)
    if not found:
        return Markup("")

    instances = {
        row["probe_id"]: row["instance_id"]
        for row in store.query("SELECT probe_id, instance_id FROM probes")
    }

    def shown(failure: Failure, answer: ArmAnswer) -> _ShownAnswer:
        # Without calls, the file may be missing or the arm may have used no tool.
        stream = f"{instances[failure.probe_id]}__{answer.arm}"
        missing = not answer.tools_total and not trace_path(traces_dir, stream).is_file()
        return _ShownAnswer(answer, round(answer.right * answer.repeats), missing)

    entries = [
        _entry(failure, [shown(failure, answer) for answer in failure.answers], arms)
        for failure in found
    ]
    entry_counts = Counter(failure.benchmark for failure in found)
    return render_template(
        "failures.html.j2",
        entries=entries,
        # Name, label and values of each filter that is a choice.
        choices=[
            ("benchmark", "Benchmark", list(entry_counts)),
            ("category", "Category", sorted({failure.category for failure in found})),
            ("tags", "Trust tag", sorted({tag for one in found for tag in one.trust_tags})),
            ("right", "Right arm", [a for a in arms if any(a in e.right for e in entries)]),
            ("wrong", "Wrong arm", [a for a in arms if any(a in e.wrong for e in entries)]),
        ],
        left_out=[
            (name, entry_counts[name], total)
            for name, total in counts.items()
            if total > entry_counts[name]
        ],
    )


def _entry(failure: Failure, answers: list[_ShownAnswer], arms: Sequence[str]) -> _Entry:
    right = [one.answer.arm for one in answers if one.right == one.answer.repeats]
    judged = [one.answer.arm for one in answers]
    return _Entry(
        failure=failure,
        answers=answers,
        right=right,
        wrong=[arm for arm in judged if arm not in right],
        unjudged=[arm for arm in arms if arm not in judged],
    )
