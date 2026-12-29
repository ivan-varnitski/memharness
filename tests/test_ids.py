import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from memh.ids import assign, cited_ids
from memh.schema import ConflictSpec, Probe, QAEpisode, Source

UTC0 = timezone.utc  # noqa: UP017
BASE = datetime(2024, 3, 1, 12, 0, 0)


def source(dataset_id: str, timestamp: datetime | None = None, **extra: Any) -> Source:
    fields: dict[str, Any] = {
        "source_id": dataset_id,
        "instance_id": "inst-1",
        "timestamp": timestamp,
        "platform": "chat",
        "participants": ["ann", "bo"],
        "content": f"text of item {dataset_id}",
    }
    fields.update(extra)
    return Source(**fields)


def probe(
    probe_id: str = "q1",
    evidence: list[str] | None = None,
    after: str | None = None,
    **extra: Any,
) -> Probe:
    fields: dict[str, Any] = {
        "probe_id": probe_id,
        "instance_id": "inst-1",
        "question": "Where is the meeting?",
        "asked_after_source": after,
        "gold_answers": ["room 4"],
        "answer_kind": "short",
        "category": "single-session",
        "trust_tags": ["temporal"],
        "evidence_source_ids": evidence or [],
    }
    fields.update(extra)
    return Probe(**fields)


def episode(sources: list[Source], probes: list[Probe] | None = None) -> QAEpisode:
    return QAEpisode(instance="inst-1", sources=sources, probes=probes or [])


def dataset_order(result: QAEpisode, mapping: dict[str, str]) -> list[str]:
    """Dataset IDs in the order of the returned sources."""
    return [mapping[s.source_id] for s in result.sources]


def opaque_ids(count: int) -> list[str]:
    return [f"src-{n:04d}" for n in range(1, count + 1)]


# Ordering and numbering


def test_sources_are_numbered_by_ascending_timestamp() -> None:
    ep = episode(
        [
            source("answer_c", BASE + timedelta(days=2)),
            source("noise_a", BASE),
            source("answer_b", BASE + timedelta(days=1)),
        ]
    )
    result, mapping = assign(ep)
    assert [s.source_id for s in result.sources] == ["src-0001", "src-0002", "src-0003"]
    assert mapping == {"src-0001": "noise_a", "src-0002": "answer_b", "src-0003": "answer_c"}
    # Each source moved together with its own content and timestamp.
    assert [s.content for s in result.sources] == [
        "text of item noise_a",
        "text of item answer_b",
        "text of item answer_c",
    ]
    assert [s.timestamp for s in result.sources] == [
        BASE,
        BASE + timedelta(days=1),
        BASE + timedelta(days=2),
    ]


def test_ordering_uses_the_full_timestamp() -> None:
    ep = episode(
        [
            source("a", datetime(2025, 1, 1, 0, 0, 0)),
            source("b", datetime(2024, 12, 31, 23, 59, 59, 2)),
            source("c", datetime(2024, 12, 31, 23, 59, 59, 1)),
            source("d", datetime(2023, 6, 15, 8, 0, 0)),
        ]
    )
    result, mapping = assign(ep)
    assert dataset_order(result, mapping) == ["d", "c", "b", "a"]


def test_equal_timestamps_keep_input_order() -> None:
    later = BASE + timedelta(hours=1)
    ep = episode(
        [
            source("zulu", later),
            source("mike", BASE),
            source("yankee", later),
            source("alpha", BASE),
            source("beta", later),
            source("kilo", BASE),
        ]
    )
    result, mapping = assign(ep)
    assert dataset_order(result, mapping) == ["mike", "alpha", "kilo", "zulu", "yankee", "beta"]
    assert [s.source_id for s in result.sources] == opaque_ids(6)


@pytest.mark.parametrize(
    "timestamps",
    [
        [BASE + timedelta(days=3), None, BASE],
        [None, BASE + timedelta(days=3), BASE],
        [BASE + timedelta(days=3), BASE, None],
        [None, None, None],
    ],
)
def test_any_missing_timestamp_keeps_input_order(timestamps: list[datetime | None]) -> None:
    names = ["sess_z", "sess_a", "sess_m"]
    ep = episode([source(n, t) for n, t in zip(names, timestamps, strict=True)])
    result, mapping = assign(ep)
    assert [s.source_id for s in result.sources] == ["src-0001", "src-0002", "src-0003"]
    assert mapping == {"src-0001": "sess_z", "src-0002": "sess_a", "src-0003": "sess_m"}
    assert [s.timestamp for s in result.sources] == timestamps


def test_aware_timestamps_are_ordered_by_instant() -> None:
    plus5 = timezone(timedelta(hours=5))
    minus3 = timezone(timedelta(hours=-3))
    # In UTC: east = 05:00, west = 06:00, zero = 07:00. Wall clocks would give west, zero, east.
    ep = episode(
        [
            source("zero", datetime(2024, 3, 1, 7, 0, tzinfo=UTC0)),
            source("east", datetime(2024, 3, 1, 10, 0, tzinfo=plus5)),
            source("west", datetime(2024, 3, 1, 3, 0, tzinfo=minus3)),
        ]
    )
    result, mapping = assign(ep)
    assert dataset_order(result, mapping) == ["east", "west", "zero"]
    # The timestamps keep their own offsets.
    assert [s.timestamp.isoformat() for s in result.sources if s.timestamp] == [
        "2024-03-01T10:00:00+05:00",
        "2024-03-01T03:00:00-03:00",
        "2024-03-01T07:00:00+00:00",
    ]


@pytest.mark.parametrize("names", [["utc", "plus2"], ["plus2", "utc"]])
def test_same_instant_in_different_zones_is_a_tie(names: list[str]) -> None:
    times = {
        "utc": datetime(2024, 3, 1, 10, 0, tzinfo=UTC0),
        "plus2": datetime(2024, 3, 1, 12, 0, tzinfo=timezone(timedelta(hours=2))),
    }
    result, mapping = assign(episode([source(n, times[n]) for n in names]))
    assert dataset_order(result, mapping) == names


def test_numbering_goes_past_four_digits() -> None:
    count = 10_001
    # Input is newest first, so item-0 is the last one delivered.
    ep = episode(
        [source(f"item-{i}", BASE + timedelta(seconds=count - i)) for i in range(count)],
        [probe(evidence=["item-0", "item-2", f"item-{count - 1}"], after="item-1")],
    )
    result, mapping = assign(ep)
    ids = [s.source_id for s in result.sources]
    assert ids[:2] == ["src-0001", "src-0002"]
    assert ids[998:1000] == ["src-0999", "src-1000"]
    assert ids[-3:] == ["src-9999", "src-10000", "src-10001"]
    assert len(set(ids)) == count
    assert len(mapping) == count
    assert mapping["src-0001"] == "item-10000"
    assert mapping["src-10000"] == "item-1"
    assert mapping["src-10001"] == "item-0"
    assert result.probes[0].evidence_source_ids == ["src-10001", "src-9999", "src-0001"]
    assert result.probes[0].asked_after_source == "src-10000"


def test_empty_episode() -> None:
    result, mapping = assign(episode([]))
    assert result.sources == []
    assert result.probes == []
    assert result.instance == "inst-1"
    assert mapping == {}


# Probe translation


def test_probe_references_are_translated_in_their_own_order() -> None:
    ep = episode(
        [
            source("s_late", BASE + timedelta(days=3)),
            source("s_first", BASE),
            source("s_mid", BASE + timedelta(days=1)),
            source("s_unused", BASE + timedelta(days=2)),
        ],
        [
            probe("q1", evidence=["s_late", "s_first", "s_mid"], after="s_late"),
            probe("q2", evidence=["s_mid"], after="s_first"),
            probe("q3", evidence=[], after=None),
        ],
    )
    # Delivery order: s_first=0001, s_mid=0002, s_unused=0003, s_late=0004.
    result, mapping = assign(ep)
    assert mapping == {
        "src-0001": "s_first",
        "src-0002": "s_mid",
        "src-0003": "s_unused",
        "src-0004": "s_late",
    }
    q1, q2, q3 = result.probes
    assert [q1.probe_id, q2.probe_id, q3.probe_id] == ["q1", "q2", "q3"]
    assert q1.evidence_source_ids == ["src-0004", "src-0001", "src-0002"]
    assert q1.asked_after_source == "src-0004"
    assert q2.evidence_source_ids == ["src-0002"]
    assert q2.asked_after_source == "src-0001"
    assert q3.evidence_source_ids == []
    assert q3.asked_after_source is None


def test_dataset_ids_that_look_opaque_are_translated_once() -> None:
    ep = episode(
        [
            source("src-0001", BASE + timedelta(days=2)),
            source("src-0002", BASE),
            source("src-0003", BASE + timedelta(days=1)),
        ],
        [probe(evidence=["src-0001", "src-0002", "src-0003"], after="src-0002")],
    )
    result, mapping = assign(ep)
    assert mapping == {"src-0001": "src-0002", "src-0002": "src-0003", "src-0003": "src-0001"}
    assert result.probes[0].evidence_source_ids == ["src-0003", "src-0001", "src-0002"]
    assert result.probes[0].asked_after_source == "src-0001"


# Errors


@pytest.mark.parametrize("timestamps", [[BASE, BASE + timedelta(days=1)], [None, None]])
def test_duplicate_dataset_id_is_rejected(timestamps: list[datetime | None]) -> None:
    ep = episode(
        [
            source("fine-one", timestamps[0]),
            source("twice_77", timestamps[0]),
            source("twice_77", timestamps[1], content="different text"),
        ]
    )
    with pytest.raises(ValueError, match=re.escape("twice_77")):
        assign(ep)


@pytest.mark.parametrize(
    ("evidence", "after", "unknown"),
    [
        (["ghost_42"], None, "ghost_42"),
        (["real-a", "ghost_43", "real-b"], "real-a", "ghost_43"),
        ([], "ghost_44", "ghost_44"),
        (["real-a"], "ghost_45", "ghost_45"),
        # An opaque ID is not a dataset ID.
        (["src-0001"], None, "src-0001"),
    ],
)
def test_unknown_probe_reference_is_rejected(
    evidence: list[str], after: str | None, unknown: str
) -> None:
    ep = episode(
        [source("real-a", BASE), source("real-b", BASE + timedelta(days=1))],
        [probe("ok", evidence=["real-b"]), probe("bad", evidence=evidence, after=after)],
    )
    with pytest.raises(ValueError, match=re.escape(unknown)):
        assign(ep)


def test_unknown_reference_in_an_episode_without_sources_is_rejected() -> None:
    with pytest.raises(ValueError, match="nowhere_9"):
        assign(episode([], [probe(evidence=["nowhere_9"])]))


@pytest.mark.parametrize(
    "timestamps",
    [
        [BASE, datetime(2024, 3, 2, tzinfo=UTC0)],
        [datetime(2024, 3, 2, tzinfo=UTC0), BASE],
        [BASE, BASE, datetime(2024, 3, 1, 12, 0, tzinfo=UTC0)],
        # A missing timestamp elsewhere does not excuse the mix.
        [None, BASE, datetime(2024, 3, 2, tzinfo=UTC0)],
    ],
)
def test_mixing_aware_and_naive_timestamps_is_rejected(
    timestamps: list[datetime | None],
) -> None:
    ep = episode([source(f"s{i}", t) for i, t in enumerate(timestamps)])
    with pytest.raises(ValueError):
        assign(ep)


# Purity and pass-through


def rich_episode() -> QAEpisode:
    return episode(
        [
            source(
                "answer_session_9",
                BASE + timedelta(days=1),
                platform="email",
                channel="#ops",
                participants=["cy", "di"],
                content="mentions answer_session_9 and noise_session_2 verbatim",
                scope_labels=["team", "private"],
                meta={"turns": 3, "nested": {"ref": "noise_session_2"}},
            ),
            source("noise_session_2", BASE, instance_id="inst-other"),
        ],
        [
            probe(
                "answer_session_9_q",
                evidence=["answer_session_9", "noise_session_2"],
                after="answer_session_9",
                question="What did noise_session_2 say?",
                gold_answers=["answer_session_9", "other"],
                answer_kind="set",
                category="multi",
                trust_tags=["update", "scope"],
                conflict=ConflictSpec(kind="dynamic", values=["a", "b"], current="b"),
                forbidden_scopes=["private"],
                canaries=["noise_session_2"],
            )
        ],
    )


def test_nothing_else_changes() -> None:
    ep = rich_episode()
    result, mapping = assign(ep)
    assert mapping == {"src-0001": "noise_session_2", "src-0002": "answer_session_9"}

    expected = ep.model_dump()
    late, early = expected["sources"]
    expected["sources"] = [early | {"source_id": "src-0001"}, late | {"source_id": "src-0002"}]
    expected["probes"][0]["evidence_source_ids"] = ["src-0002", "src-0001"]
    expected["probes"][0]["asked_after_source"] = "src-0002"
    assert result.model_dump() == expected


def test_input_is_not_changed_and_calls_are_repeatable() -> None:
    ep = rich_episode()
    before = ep.model_dump()

    first = assign(ep)
    assert ep.model_dump() == before
    assert first[0] is not ep

    second = assign(ep)
    assert ep.model_dump() == before
    assert second == first


@pytest.mark.parametrize(
    ("citation", "expected"),
    [
        ("src-0012", {"src-0012"}),
        ("src-0012.md", {"src-0012"}),
        ("sources/20230525T192000__chat__src-0041.md", {"src-0041"}),
        ("[src-0003]", {"src-0003"}),
        (" \tsrc-0009\n", {"src-0009"}),
        ("source_src-0008_v2", {"src-0008"}),
        ("src-0005a", {"src-0005"}),
        ("src-11656", {"src-11656"}),
        ("notes/src-00012.txt", {"src-00012"}),
        ("src-0003, src-0007", {"src-0003", "src-0007"}),
        ("see src-0100 and sources/src-20000.md (src-0100)", {"src-0100", "src-20000"}),
    ],
)
def test_a_citation_stands_for_every_source_id_it_contains(
    citation: str, expected: set[str]
) -> None:
    assert cited_ids([citation]) == expected


@pytest.mark.parametrize(
    ("citation", "expected"),
    [
        ("notes.md", "notes.md"),
        ("  the second chat \n", "the second chat"),
        ("s1", "s1"),
        ("src-12", "src-12"),
        (" src-123.md ", "src-123.md"),
        ("SRC-0001", "SRC-0001"),
        ("Src-0001.md", "Src-0001.md"),
        ("xsrc-0001", "xsrc-0001"),
        ("1src-0001", "1src-0001"),
        ("sources/mysrc-0042.md", "sources/mysrc-0042.md"),
        ("src_0001", "src_0001"),
    ],
)
def test_a_citation_without_a_source_id_stands_for_itself(citation: str, expected: str) -> None:
    assert cited_ids([citation]) == {expected}


def test_cited_ids_pools_all_citations() -> None:
    citations = [
        "src-0002.md",
        "",
        "src-0002",
        "   ",
        "sources/x__src-0004.md, src-0002",
        "\n\t",
        "diary",
        " diary ",
    ]

    assert cited_ids(citations) == {"src-0002", "src-0004", "diary"}
    assert cited_ids(c for c in citations) == {"src-0002", "src-0004", "diary"}
    assert cited_ids([]) == set()
    assert cited_ids(["", " \n "]) == set()
