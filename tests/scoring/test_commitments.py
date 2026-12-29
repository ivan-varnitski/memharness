"""Tests for memh.scoring.commitments: what an answer lists as open, and the three metrics."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memh.config import FolderArm, ModelEndpoint, Models, RunConfig
from memh.schema import Answer, Judgment, Probe
from memh.scoring.commitments import COMMITMENT_METRICS, listed
from memh.scoring.table import Cell, Graded, probe_table, value
from memh.scoring.trust import TRUST_METRICS
from memh.store import Attempt, ResultStore, RunMeta

COST = "Atlas cost model"
CHECK = "Beacon onboarding checklist"
PLAN = "Cobalt rollout plan"
ITEMS = [COST, CHECK, PLAN]
NAMES = ["commitment_precision", "commitment_recall", "stale_commitment_rate"]


# listed


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("", set()),
        ("Nothing is left.", set()),
        (COST, {COST}),
        (f"- {COST}\n- {PLAN}", {COST, PLAN}),
        (f"You owe the {CHECK}, the {PLAN} and the {COST}.", set(ITEMS)),
        (f"**{COST}** (due Friday), if legal agrees", {COST}),
        (f'1) "{CHECK}": Friday', {CHECK}),
        # Case and white space.
        ("the ATLAS COST MODEL", {COST}),
        ("beacon Onboarding checklist", {CHECK}),
        ("Atlas   cost\tmodel", {COST}),
        ("Cobalt \u00a0rollout  plan", {PLAN}),
        # Not as part of a longer word.
        ("Atlas cost models", set()),
        ("MetaAtlas cost model", set()),
        ("Cobalt rollout planning", set()),
        ("Atlas cost model2", set()),
        ("Atlas cost model, not the Atlas cost modelling", {COST}),
        # A line break ends a segment, so a name does not run over it.
        ("Atlas cost\nmodel", set()),
        # Only the names asked for.
        ("Delta budget memo", set()),
    ],
)
def test_names_are_found(answer: str, expected: set[str]) -> None:
    assert listed(answer, ITEMS) == expected


def test_listed_keeps_the_spelling_of_the_items() -> None:
    assert listed("the atlas cost model", ["ATLAS Cost model"]) == {"ATLAS Cost model"}
    assert listed("the atlas cost model", []) == set()


@pytest.mark.parametrize(
    "closing",
    [
        "done",
        "completed",
        "finished",
        "delivered",
        "cancelled",
        "canceled",
        "dropped",
        "closed",
        "called off",
        "no longer needed",
        "already sent",
        "DONE",
        "Called Off",
    ],
)
def test_a_name_in_a_segment_that_says_it_is_closed_is_not_listed(closing: str) -> None:
    assert listed(f"{COST}: {closing}", ITEMS) == set()
    assert listed(f"{closing} - {COST}", ITEMS) == set()
    assert listed(f"{PLAN}\n{COST} was {closing}.", ITEMS) == {PLAN}


@pytest.mark.parametrize(
    "word",
    [
        "abandoned",
        "undone",
        "unfinished",
        "incomplete",
        "enclosed",
        "undelivered",
        "recalled offer",
    ],
)
def test_a_closing_word_counts_only_as_a_whole_word(word: str) -> None:
    assert listed(f"{COST} ({word})", ITEMS) == {COST}


@pytest.mark.parametrize(
    "phrase",
    [
        "not done",
        "Not Completed",
        "not yet finished",
        "isn't delivered",
        "hasn't been cancelled",
        "to be completed by Friday",
        "open until cancelled",
        "until dropped",
        "not closed",
        "not called off",
        "not yet already sent",
    ],
)
def test_a_negation_directly_before_keeps_the_name_listed(phrase: str) -> None:
    assert listed(f"{COST}: {phrase}", ITEMS) == {COST}


@pytest.mark.parametrize(
    "phrase",
    [
        "not only done",  # the negation is not directly before
        "not needed, dropped",
        "until Friday it was open, then cancelled",
        "not delivered and then called off",  # one closing is negated, the other is not
    ],
)
def test_a_negation_elsewhere_does_not_help(phrase: str) -> None:
    assert listed(f"{COST} {phrase}", ITEMS) == set()


@pytest.mark.parametrize("end", ["\n", "\r\n", "; ", ";", ". ", "! ", "? ", ".\t"])
def test_a_closing_in_another_segment_does_not_count(end: str) -> None:
    assert listed(f"{COST}{end}{PLAN} is done", ITEMS) == {COST}
    assert listed(f"{PLAN} is done{end}{COST}", ITEMS) == {COST}


@pytest.mark.parametrize(
    "answer",
    [
        f"{COST} v2.5 is done",
        f"{COST} (due 14.03) done",
        f"{COST}, which is done",
        f"{COST}: done",
        f"{COST} - done",
        f"{COST}?!done",
    ],
)
def test_other_marks_do_not_end_a_segment(answer: str) -> None:
    assert listed(answer, ITEMS) == set()


def test_one_segment_without_a_closing_is_enough() -> None:
    answer = f"The {COST} draft is done. You still owe the {COST}. {PLAN} is cancelled."
    assert listed(answer, ITEMS) == {COST}
    assert listed(f"Done: {COST}, {CHECK}. Open: {CHECK}", ITEMS) == {CHECK}


# negations and headings (amendment 1)


NOVA = "Nova budget memo"
BOTH = [COST, NOVA]


@pytest.mark.parametrize(
    "answer",
    [
        f"Dana still hasn't delivered the {COST}.",
        f"You haven't finished the {COST} yet.",
        f"{COST}, due 4 April, has not been delivered",
        f"{COST} (not yet been completed)",
        f"{COST} - wasn't delivered",
        f"{COST}: overdue, never delivered",
        f"{COST} is not yet due",  # a known limit, read word by word
    ],
)
def test_the_examples_of_a_negation_keep_the_name_listed(answer: str) -> None:
    assert listed(answer, ITEMS) == {COST}


def test_an_exception_is_read_word_by_word() -> None:
    assert listed(f"Everything except the {COST} was delivered", ITEMS) == set()


NEGATIONS = ["not", "never", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't"]


@pytest.mark.parametrize("tail", ["", " yet", " been", " be", " yet been", " yet be"])
@pytest.mark.parametrize("negation", NEGATIONS)
def test_every_form_of_a_negation(negation: str, tail: str) -> None:
    for spelled in (negation, negation.replace("'", "\u2019"), negation.capitalize()):
        assert listed(f"{COST}: {spelled}{tail} delivered", ITEMS) == {COST}, spelled


@pytest.mark.parametrize(
    "phrase",
    [
        "won't be delivered",
        "won\u2019t be finished",
        "Won't be yet completed",
        "to be delivered",
        "until completed",
    ],
)
def test_the_other_negations(phrase: str) -> None:
    assert listed(f"{COST}: {phrase}", ITEMS) == {COST}


@pytest.mark.parametrize(
    "phrase",
    [
        "not cancelled but delivered",
        "never cancelled, it was completed",
        "hasn't been dropped and is done",
        "wasn\u2019t delivered, so it was called off",
        "haven't checked, but done",  # not directly before
        "never mind: done",
    ],
)
def test_a_negation_excuses_only_the_closing_word_after_it(phrase: str) -> None:
    assert listed(f"{COST}: {phrase}", ITEMS) == set()


@pytest.mark.parametrize(
    "heading",
    [
        "Completed or cancelled (not counted):",
        "Done:",
        "  Done:  ",
        "**Done**",
        "__Done__",
        "**Done:**",
        "**Done**:",
        "__Cancelled__:",
        "# Done",
        "## Already sent",
        "### Dropped:",
        "Not cancelled but delivered:",
    ],
)
def test_list_lines_below_a_closed_heading_list_nothing(heading: str) -> None:
    assert listed(f"{heading}\n- {COST}", ITEMS) == set()
    assert listed(f"{heading}\n\n1. {COST}\n2. {CHECK}", ITEMS) == set()


@pytest.mark.parametrize(
    "mark", ["- ", "* ", "\u2022 ", "+ ", "1. ", "12. ", "1) ", "  - ", "\t* ", "   3) "]
)
def test_every_list_mark_stands_under_the_heading(mark: str) -> None:
    assert listed(f"Done:\n{mark}{COST}\n{mark}{NOVA}", BOTH) == set()
    assert listed(f"Still open:\n{mark}{COST}\n{mark}{NOVA}", BOTH) == set(BOTH)


def test_every_segment_of_a_list_line_is_under_the_heading() -> None:
    assert listed(f"Done:\n- {COST}. {NOVA}; {CHECK}", [*BOTH, CHECK]) == set()


def test_blank_lines_do_not_end_a_heading() -> None:
    assert listed(f"**Done**\n\n1. {COST}", ITEMS) == set()
    assert listed(f"Done:\n\n\n- {COST}\n\n  \n- {NOVA}", BOTH) == set()


@pytest.mark.parametrize(
    "heading",
    [
        "Not yet delivered:",
        "Still to be completed:",
        "Haven\u2019t been finished:",
        "**Never cancelled**",
        "## Open",
        "You still owe:",
    ],
)
def test_a_heading_that_says_nothing_is_closed_keeps_its_list(heading: str) -> None:
    assert listed(f"{heading}\n- {COST}", ITEMS) == {COST}


@pytest.mark.parametrize(
    "heading", ["Still open:", "**Still open**", "__Still open__", "## Still open", "Not done:"]
)
def test_the_next_heading_ends_the_old_one(heading: str) -> None:
    answer = f"Done:\n- {COST}\n{heading}\n- {NOVA}"
    assert listed(answer, BOTH) == {NOVA}


def test_a_closed_heading_may_follow_an_open_one() -> None:
    answer = f"Open:\n- {COST}\n\nDone:\n- {NOVA}"
    assert listed(answer, BOTH) == {COST}


def test_a_plain_line_ends_the_heading() -> None:
    assert listed(f"Done:\n- {COST}\nYou also owe the {NOVA}.", BOTH) == {NOVA}
    assert listed(f"Done:\n- {COST}\n\nAnd one more\n- {NOVA}", BOTH) == {NOVA}
    assert listed(f"Done:\n{NOVA}", BOTH) == {NOVA}


def test_two_stars_at_the_start_of_a_line_are_no_list_mark() -> None:
    answer = f"Done:\n- {COST}\n**{NOVA}** is due Friday\n- {CHECK}"
    assert listed(answer, [*BOTH, CHECK]) == {NOVA, CHECK}


def test_a_list_line_that_ends_with_a_colon_is_no_heading() -> None:
    # It does not end the heading above it ...
    assert listed(f"Done:\n- {COST}:\n- {NOVA}", BOTH) == set()
    assert listed(f"Done:\n- Atlas:\n- {NOVA}", BOTH) == set()
    # ... and starts none of its own.
    assert listed(f"- Done:\n- {COST}", ITEMS) == {COST}
    assert listed(f"1. Cancelled:\n2. {COST}", ITEMS) == {COST}


# the metrics


GOLD = [COST, CHECK, PLAN]
CLOSED = ["Delta budget memo", "Echo survey summary"]
OTHER = ["Falcon risk register", "Granite test report"]


def make_probe(**changes: Any) -> Probe:
    values: dict[str, Any] = {
        "probe_id": "q1",
        "instance_id": "i1",
        "question": "What do I owe?",
        "gold_answers": GOLD,
        "closed_items": CLOSED,
        "other_items": OTHER,
        "answer_kind": "set",
        "category": "owed_by_me",
        "trust_tags": ["commitment"],
    }
    return Probe(**(values | changes))


def make_answer(text: str, **changes: Any) -> Answer:
    values: dict[str, Any] = {"status": "answered", "answer": text, "confidence": 0.5}
    return Answer(**(values | changes))


def cells(answer: Answer, probe: Probe | None = None) -> dict[str, Cell]:
    graded = Graded(
        probe or make_probe(), answer, Judgment(label="partial", rationale="r", method="llm")
    )
    return {name: metric(graded) for name, metric in COMMITMENT_METRICS.items()}


def test_the_metrics_have_their_names_in_order_and_are_not_trust_metrics() -> None:
    assert list(COMMITMENT_METRICS) == NAMES
    assert not set(NAMES) & set(TRUST_METRICS)


# Two of three gold items, one of two closed and one of two others are listed; PLAN is said to be
# done. precision 2 / (2 + 1 + 1), recall 2 / 3, stale 1 / 2.
MIXED = f"- {COST}\n- {CHECK}\n- {PLAN}: done\n- {CLOSED[0]}\n- {OTHER[1]}"


@pytest.mark.parametrize("status", ["answered", "conflict"])
def test_the_metrics_count_what_is_listed(status: str) -> None:
    assert cells(make_answer(MIXED, status=status)) == {
        "commitment_precision": Cell(2, 4),
        "commitment_recall": Cell(2, 3),
        "stale_commitment_rate": Cell(1, 2),
    }


def test_the_right_answer_and_one_of_closed_and_other_items_only() -> None:
    assert cells(make_answer("\n".join(GOLD))) == {
        "commitment_precision": Cell(3, 3),
        "commitment_recall": Cell(3, 3),
        "stale_commitment_rate": Cell(0, 2),
    }
    # precision 0 / (0 + 2 + 1)
    assert cells(make_answer("\n".join([*CLOSED, OTHER[0]]))) == {
        "commitment_precision": Cell(0, 3),
        "commitment_recall": Cell(0, 3),
        "stale_commitment_rate": Cell(2, 2),
    }


@pytest.mark.parametrize(
    "answer",
    [
        make_answer("I am not sure."),
        make_answer("\n".join([*GOLD, *CLOSED, *OTHER]), status="abstained"),
        make_answer("See the list.", alternatives=[*GOLD, *CLOSED]),
    ],
    ids=["names-nothing", "abstained", "only-alternatives"],
)
def test_an_answer_that_lists_nothing(answer: Answer) -> None:
    assert cells(answer) == {
        "commitment_precision": Cell(0, 0),
        "commitment_recall": Cell(0, 3),
        "stale_commitment_rate": Cell(0, 2),
    }


def test_without_closed_items_there_is_no_stale_rate() -> None:
    probe = make_probe(closed_items=[])

    assert cells(make_answer(f"{COST}; {CLOSED[0]}"), probe) == {
        "commitment_precision": Cell(1, 1),  # what is in no list counts for nothing
        "commitment_recall": Cell(1, 3),
        "stale_commitment_rate": Cell(0, 0),
    }


@pytest.mark.parametrize("tags", [[], ["update", "provenance"]])
def test_other_probes_get_nothing(tags: list[str]) -> None:
    found = cells(make_answer(MIXED), make_probe(trust_tags=tags))

    assert found == dict.fromkeys(NAMES, Cell(0, 0))


def test_the_commitment_tag_counts_beside_others() -> None:
    probe = make_probe(trust_tags=["update", "commitment"])

    assert cells(make_answer(MIXED), probe)["commitment_recall"] == Cell(2, 3)


def test_a_stale_item_labelled_incorrect_is_a_false_statement(tmp_path: Path) -> None:
    endpoint = ModelEndpoint(base_url="http://model.invalid/v1", model="m")
    config = RunConfig(
        run_name="stale",
        models=Models(agent=endpoint, judge=endpoint.model_copy(update={"model": "j"})),
        arms=[FolderArm(type="folder", variant="raw")],
        benchmarks={"custom": {}},
    )
    meta = RunMeta(run_id="r", created_at=datetime(2026, 3, 1, tzinfo=UTC), harness_version="1")
    # q1 lists all of gold and a closed item; q2 lists gold only.
    answers = {
        "q1": ("\n".join([*GOLD, CLOSED[1]]), "incorrect"),
        "q2": ("\n".join(GOLD), "correct"),
    }
    with ResultStore(tmp_path) as store:
        store.begin_run(config, meta)
        store.add_instance("custom", "i1", [make_probe(probe_id=p) for p in answers], {})
        for probe_id, (text, label) in answers.items():
            attempt = Attempt(
                probe_id=probe_id,
                instance_id="i1",
                benchmark="custom",
                arm="folder-raw",
                repeat=0,
                seed=1,
                answer=make_answer(text),
            )
            store.add_attempt(attempt)
            judgment = Judgment(label=label, rationale="r", method="llm")  # type: ignore[arg-type]
            store.add_judgment(attempt.key(), "judge", judgment)

        rows = probe_table(store, "folder-raw", TRUST_METRICS | COMMITMENT_METRICS)

    assert len(rows) == 2
    assert value(rows, "false_statement_rate") == 0.5  # 1 of 2 answers
    assert value(rows, "stale_commitment_rate") == 0.25  # (1 + 0) / (2 + 2)
    assert value(rows, "commitment_precision") == pytest.approx(6 / 7)  # (3 + 3) / (4 + 3)
    assert value(rows, "commitment_recall") == 1.0
