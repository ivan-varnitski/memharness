"""Tests for the run metadata of the report."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from memh.config import ExternalArm, FolderArm, ModelEndpoint, Models
from memh.schema import Judgment
from memh.store import Internalization, ModelCallRow, ResultStore, RunMeta, UnitKey

ALPHA = "alpha-bench"
ZULU, RAW = "zulu-mem", "folder-raw"
DASH = "–"  # an en dash


def endpoint(url: str, model: str, key: str = "NONE") -> ModelEndpoint:
    return ModelEndpoint(base_url=url, model=model, api_key_env=key)


def metadata(page: Any) -> Any:
    section = page.by_id("metadata")
    assert section.tag == "section"
    assert len(section.all("dl")) >= 1
    return section


def test_the_settings_of_the_run_are_listed(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
) -> None:
    config = config_of(
        models=Models(
            agent=endpoint("http://agent.invalid:4000/v1", "agent-model-x1", "MEMH_AGENT_KEYNAME"),
            judge=endpoint("https://judge.invalid/api/v2", "judge-model-y2", "MEMH_JUDGE_KEYNAME"),
            gen=endpoint("http://gen.invalid/v1", "gen-model-z3", "MEMH_GEN_KEYNAME"),
        ),
        arms=[
            ExternalArm(
                type="external", name=ZULU, mcp="stdio:x", control="http://control.invalid"
            ),
            FolderArm(type="folder", variant="raw", semantic_search=True),
            FolderArm(type="folder", variant="curated"),
        ],
        concurrency=7,
        context_reset="n_sources:5",
    )
    hashes = {"alpha-bench/data.json": "1f2e3d4c5b6a" + "0" * 52, "b/q.jsonl": "9a8b7c6d5e4f" * 5}
    run_dir = new_run(config, dataset_hashes=hashes)

    page = read_report(run_dir)

    terms = metadata(page).terms()
    expected = {
        "Created": "2026-03-01 12:00:05 UTC",
        "Harness version": "9.8.7-test",
        "Git commit": "abc123def456",
        "Seed": "424242",
        "Repeats": "17",
        "Concurrency": "7",
        "Context reset": "n_sources:5",
        "alpha-bench/data.json": "1f2e3d4c5b6a",
        "b/q.jsonl": "9a8b7c6d5e4f",
        "Agent model": "agent-model-x1",
        "Judge model": "judge-model-y2",
        "Generator model": "gen-model-z3",
        "Agent endpoint": "http://agent.invalid:4000/v1",
        "Judge endpoint": "https://judge.invalid/api/v2",
        "Generator endpoint": "http://gen.invalid/v1",
        "Arms": "zulu-mem, folder-raw+semantic, folder-curated",
        "Time answering": DASH,
        "Time internalizing": DASH,
    }
    assert {name: terms.get(name) for name in expected} == expected
    assert "KEYNAME" not in page.source


def test_without_a_generator_or_a_commit(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    terms = metadata(read_report(new_run(git_commit=None, dataset_hashes={}))).terms()

    assert "Generator model" not in terms
    assert "Generator endpoint" not in terms
    assert terms.get("Git commit") == DASH
    assert terms.get("Arms") == "zulu-mem, folder-raw"
    assert terms.get("Concurrency") == "4"
    assert terms.get("Context reset") == "session"


@pytest.mark.parametrize(
    ("base_url", "shown"),
    [
        (
            "http://SECRETUSER:SECRETPASS@host.invalid:8443/v1/deep?key=SECRETQ#SECRETFRAG",
            "http://host.invalid:8443/v1/deep",
        ),
        ("https://SECRETTOKEN@host.invalid/v1", "https://host.invalid/v1"),
        ("http://u:SECRET@[::1]:4000/v1?api_key=SECRET", "http://[::1]:4000/v1"),
        ("http://[2001:db8::2]/v1#SECRET", "http://[2001:db8::2]/v1"),
        ("https://host.invalid?sig=SECRET", "https://host.invalid"),
        ("http://127.0.0.1:4000/v1", "http://127.0.0.1:4000/v1"),
    ],
)
def test_an_endpoint_is_shown_without_anything_that_can_hold_a_key(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
    base_url: str,
    shown: str,
) -> None:
    models = Models(
        agent=endpoint(base_url, "agent-model-x1"),
        judge=endpoint(base_url, "judge-model-y2"),
        gen=endpoint(base_url, "gen-model-z3"),
    )

    page = read_report(new_run(config_of(models=models)))

    terms = metadata(page).terms()
    for role in ("Agent", "Judge", "Generator"):
        assert terms.get(f"{role} endpoint") == shown
    assert "SECRET" not in page.source


@pytest.mark.parametrize(
    "base_url",
    [
        # An unencoded "/" ends the host early, so the rest of the credentials is read as a path.
        "http://u:12/SECRET@h/v1",
        "http://SECRET/x@h/v1",
        # So does "?" or "#": the rest is then a query or a fragment.
        "http://u:12?SECRET@h/v1",
        "http://u:12#SECRET@h/v1",
    ],
    ids=[
        "slash in a password",
        "slash in a token",
        "question mark in a password",
        "hash in a password",
    ],
)
def test_a_malformed_endpoint_with_credentials_is_not_shown(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
    base_url: str,
) -> None:
    models = Models(
        agent=endpoint(base_url, "agent-model-x1"),
        judge=endpoint(base_url, "judge-model-y2"),
        gen=endpoint(base_url, "gen-model-z3"),
    )

    page = read_report(new_run(config_of(models=models)))

    terms = metadata(page).terms()
    for role in ("Agent", "Judge", "Generator"):
        assert terms.get(f"{role} endpoint") == DASH
    assert "SECRET" not in page.source


def test_markup_in_an_endpoint_is_escaped(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
) -> None:
    url = 'http://host.invalid/<x-path a="1">&amp;'
    models = Models(
        agent=endpoint(url, "agent-model-x1"), judge=endpoint(url, "<x-judge></dd></dl>")
    )

    page = read_report(new_run(config_of(models=models)))

    assert not [node.tag for node in page.walk() if node.tag.startswith("x-")]
    terms = metadata(page).terms()
    assert terms.get("Agent endpoint") == url
    assert terms.get("Judge model") == "<x-judge></dd></dl>"


@pytest.mark.parametrize(
    ("answering", "shown"),
    [
        # 90_000_000 + 7_000_000 + 389_400 ms = 97389.4 s = 27 h 3 min 9.4 s
        ([90_000_000.0, 7_000_000.0, 389_400.0], "27:03:09"),
        # 3599.6 s rounds to 3600 s
        ([3_599_000.0, 600.0], "1:00:00"),
        # The sum is rounded, not each attempt: 1.2 s
        ([400.0, 400.0, 400.0], "0:00:01"),
        ([65_000.0], "0:01:05"),
        ([0.0], "0:00:00"),
        ([], DASH),
    ],
)
def test_time_answering_is_the_sum_over_all_attempts(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    add_probes: Callable[..., None],
    add_qa: Callable[..., None],
    answering: list[float],
    shown: str,
) -> None:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        add_probes(store, ALPHA, "p0", "p1", "p2")
        for index, wall in enumerate(answering):
            # Errored attempts and later TTA offsets take time as well.
            changes: dict[str, Any] = {"wall_ms": wall}
            if index == 1:
                changes |= {"error": "ModelError: x", "answer": None}
            if index == 2:
                changes |= {"tta_offset": 60}
            add_qa(store, ALPHA, (ZULU, RAW)[index % 2], f"p{index}", None, **changes)

    terms = metadata(read_report(run_dir)).terms()

    assert terms.get("Time answering") == shown
    assert terms.get("Time internalizing") == DASH


def test_time_internalizing_includes_the_waiting_for_the_memory(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        for position, (arm, wall, quiesce) in enumerate(
            [(ZULU, 3_000_000.0, 600_000.0), (RAW, 61_000.0, 700.0)]
        ):
            store.add_internalization(
                Internalization(
                    benchmark=ALPHA,
                    instance_id="i1",
                    arm=arm,
                    position=position,
                    wall_ms=wall,
                    quiesce_ms=quiesce,
                    pending=0,
                    snapshot_path="s",
                )
            )

    section = metadata(read_report(run_dir))

    # 3_600_000 + 61_700 ms = 3661.7 s -> 3662 s
    assert section.terms().get("Time internalizing") == "1:01:02"
    assert section.terms().get("Time answering") == DASH
    assert re.search(r"\bsum", section.text, re.IGNORECASE)


def calls(phase: Any, count: int, *, estimated: bool) -> list[ModelCallRow]:
    return [
        ModelCallRow(
            phase=phase,
            step=step,
            model="m",
            prompt_sha256="0",
            tokens_in=1,
            tokens_out=1,
            latency_ms=1.0,
            finish_reason="stop",
            usage_estimated=estimated,
        )
        for step in range(count)
    ]


@pytest.mark.parametrize(
    "estimated",
    [
        {"answer": 13},
        {"internalize": 2, "answer": 3, "tta": 1, "env": 4, "gen": 3},
    ],
    ids=["one phase", "every phase but the judge's"],
)
def test_estimated_token_counts_are_counted_in_a_notice(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    add_probes: Callable[..., None],
    add_qa: Callable[..., None],
    estimated: dict[str, int],
) -> None:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        add_probes(store, ALPHA, "p1")
        add_qa(store, ALPHA, ZULU, "p1", None)
        add_qa(store, ALPHA, RAW, "p1", None)
        rows = [row for phase, n in estimated.items() for row in calls(phase, n, estimated=True)]
        rows += calls("answer", 5, estimated=False)
        # Calls of any phase, put straight into the table.
        key = UnitKey(f"{ALPHA}-p1", ZULU, 1, -1)
        for row in rows:
            store._insert("model_calls", key._asdict() | dict(row))
        # 4 estimated calls of the judge do not count.
        store.add_judgment(
            UnitKey(f"{ALPHA}-p1", ZULU, 0, -1),
            "judge-model-y2",
            Judgment(label="correct", rationale="why", method="llm"),
            model_calls=calls("judge", 4, estimated=True),
        )

    section = metadata(read_report(run_dir))

    notices = [p for p in section.all("p") if "notice" in p.attrs.get("class", "").split()]
    assert len(notices) == 1, section.text
    (notice,) = notices
    assert "estimated" in notice.text
    # 13 calls count; 17 with the judge's and 18 or 22 with the exact ones would be wrong.
    numbers = re.findall(r"\d+", notice.text)
    assert "13" in numbers, notice.text
    assert not {"17", "18", "22"} & set(numbers), notice.text


def test_there_is_no_estimate_notice_for_the_judge_or_for_reported_counts(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    add_probes: Callable[..., None],
    add_qa: Callable[..., None],
) -> None:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        add_probes(store, ALPHA, "p1")
        add_qa(store, ALPHA, ZULU, "p1", None)
        key = {"probe_id": f"{ALPHA}-p1", "arm": ZULU, "repeat": 0, "tta_offset": -1}
        for row in calls("answer", 2, estimated=False) + calls("judge", 3, estimated=True):
            store._insert("model_calls", key | dict(row))

    section = metadata(read_report(run_dir))

    assert "estimated" not in section.text
    assert not [n for n in section.walk() if "notice" in n.attrs.get("class", "").split()]


NOTES_HEADING = "Notes on the benchmarks"


def headings(section: Any) -> list[str]:
    return [node.text for node in section.all("h2", "h3", "h4", "h5")]


def test_the_notes_are_listed_with_their_benchmarks_in_config_order(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    # The config has alpha-bench before beta-bench, whatever the order of the stored notes.
    notes = {
        "beta-bench": ["Skipped: the dataset <b>x</b> & y."],
        ALPHA: ["The original answer key is used.", "Two items have no gold answer."],
    }

    section = metadata(read_report(new_run(notes=notes, dataset_hashes={})))

    assert NOTES_HEADING in headings(section)
    assert section.all("b") == []
    said = section.text.split(NOTES_HEADING, 1)[1]
    first, second = notes[ALPHA]
    (third,) = notes["beta-bench"]
    assert said.index(first) < said.index(second) < said.index(third)
    alpha, beta = said.index(ALPHA), said.index("beta-bench")
    # Each note stands with its benchmark: all names before their notes, or all after.
    before = alpha < said.index(first) and said.index(second) < beta < said.index(third)
    after = said.index(first) < alpha < said.index(third) < beta
    assert before or after, said


def test_without_notes_there_is_no_heading_for_them(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    section = metadata(read_report(new_run(notes={})))

    assert NOTES_HEADING not in section.text


@pytest.mark.parametrize(
    "limits",
    [
        {"instances": 31, "probes": 47, "sources": 59},
        {"instances": 83, "probes": 61, "sources": 97},
    ],
)
def test_a_trimmed_run_says_so_with_its_limits(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
    limits: dict[str, int],
) -> None:
    section = metadata(read_report(new_run(config_of(trim=limits))))

    assert "memory system" in section.text
    for limit in limits.values():
        assert re.search(rf"\b{limit}\b", section.text), (limit, section.text)


def test_a_run_with_some_limits_open_says_so_too(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
) -> None:
    section = metadata(read_report(new_run(config_of(trim={"instances": 31}))))

    assert "memory system" in section.text
    assert re.search(r"\b31\b", section.text), section.text


def test_an_untrimmed_run_has_no_such_sentence(
    new_run: Callable[..., Path],
    read_report: Callable[[Path], Any],
    config_of: Callable[..., Any],
) -> None:
    section = metadata(read_report(new_run(config_of(trim=None))))

    assert "memory system" not in section.text


def test_a_size_that_cuts_the_material_has_a_notice(
    tmp_path: Path, config_of: Callable[..., Any], read_report: Callable[[Path], Any]
) -> None:
    def notices(run_id: str, benchmarks: dict[str, dict[str, str]]) -> list[str]:
        run_dir = tmp_path / run_id
        meta = RunMeta(
            run_id=run_id,
            created_at=datetime(2026, 3, 1, 12, 0, 5, tzinfo=UTC),
            harness_version="9.8.7-test",
        )
        with ResultStore(run_dir) as store:
            store.begin_run(config_of().model_copy(update={"benchmarks": benchmarks}), meta)
        section = metadata(read_report(run_dir))
        return [p.text for p in section.all("p") if "notice" in p.attrs.get("class", "").split()]

    # The small size of LongMemEval cuts the histories to 7 sessions.
    cut = {"longmemeval": {"size": "small"}, "locomo": {"size": "full"}}
    assert len(notices("cut", cut)) == 1
    # A full size cuts nothing, and neither does the large size of MemConflict.
    whole = {"longmemeval": {"size": "full"}, "memconflict": {"size": "large"}}
    assert notices("whole", whole) == []


SECTIONS_HEADING = "Memory sections of the system prompt"


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def raw_text(node: Any) -> str:
    return "".join(child if isinstance(child, str) else raw_text(child) for child in node.children)


def shown_sections(section: Any) -> list[tuple[str, str]]:
    """The arm names, hashes, texts and "empty" words below the heading, in document order."""
    found: list[tuple[str, str]] = []
    below = False

    def visit(node: Any) -> None:
        nonlocal below
        for child in node.children:
            if isinstance(child, str):
                if below:
                    found.extend(
                        ("word", word) for word in re.findall(rf"{ZULU}|{RAW}|\bempty\b", child)
                    )
            elif child.tag == "h3" and child.text == SECTIONS_HEADING:
                below = True
            elif below and child.tag == "code":
                found.append(("code", child.text))
            elif below and child.tag == "pre":
                # A line break next to the tags does not matter.
                found.append(("pre", raw_text(child).strip("\n")))
            else:
                visit(child)

    visit(section)
    return found


def test_the_memory_sections_are_shown_by_arm_in_config_order(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    zulu_first = "Your memory is a graph.\n  Tools: search, add.\n\nUse them."
    zulu_second = "A graph of facts."
    folder = "Your memory is a folder of files."
    run_dir = new_run(notes={ALPHA: ["A remark on the data."]})
    with ResultStore(run_dir) as store:
        # The config has zulu-mem before folder-raw.
        store.add_memory_section(RAW, folder)
        store.add_memory_section(ZULU, zulu_first)
        store.add_memory_section("ghost-arm", "Nobody asked for this.")
        store.add_memory_section(ZULU, zulu_second)

    section = metadata(read_report(run_dir))

    said = headings(section)
    assert said.index(NOTES_HEADING) < said.index(SECTIONS_HEADING)
    assert [node.text for node in section.all("h3")].count(SECTIONS_HEADING) == 1
    assert section.text.index("A remark on the data.") < section.text.index(SECTIONS_HEADING)
    assert shown_sections(section) == [
        ("word", ZULU),
        ("code", short_hash(zulu_first)),
        ("pre", zulu_first),
        ("word", ZULU),
        ("code", short_hash(zulu_second)),
        ("pre", zulu_second),
        ("word", RAW),
        ("code", short_hash(folder)),
        ("pre", folder),
    ]
    assert "ghost-arm" not in section.text
    assert "Nobody asked" not in section.text
    assert section.all("table") == []


@pytest.mark.parametrize("blank", ["", "  \n\t\n "], ids=["no text", "only whitespace"])
def test_a_blank_memory_section_is_shown_as_empty(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any], blank: str
) -> None:
    run_dir = new_run(notes={})
    with ResultStore(run_dir) as store:
        store.add_memory_section(ZULU, blank)
        store.add_memory_section(RAW, "Files.")

    section = metadata(read_report(run_dir))

    assert shown_sections(section) == [
        ("word", ZULU),
        ("code", short_hash(blank)),
        ("word", "empty"),
        ("word", RAW),
        ("code", short_hash("Files.")),
        ("pre", "Files."),
    ]


def test_markup_in_a_memory_section_is_escaped(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    text = '<x-mem a="1">Tools &amp; </pre></section><x-out> done'
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        store.add_memory_section(ZULU, text)

    page = read_report(run_dir)

    assert not [node.tag for node in page.walk() if node.tag.startswith("x-")]
    assert [raw_text(pre).strip("\n") for pre in metadata(page).all("pre")] == [text]


def test_a_run_without_stored_sections_has_no_heading_for_them(
    new_run: Callable[..., Path], read_report: Callable[[Path], Any]
) -> None:
    run_dir = new_run()
    with ResultStore(run_dir) as store:
        assert store.query("SELECT * FROM memory_sections") == []

    section = metadata(read_report(run_dir))

    assert SECTIONS_HEADING not in section.text
    assert section.all("pre") == []
