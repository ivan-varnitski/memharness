"""Tests for storing the memory sections of the arms in memh.store."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

from memh.store import DB_NAME, ResultStore

FIRST = "Your memory is a notebook.\n  Tools: note, recall."
# Sorts before FIRST, so that only the order of storing puts it second.
SECOND = "A memory of cards: Café ✓"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stored(store: ResultStore) -> list[tuple[str, str, str]]:
    found = store.query("SELECT arm, sha256, text FROM memory_sections ORDER BY rowid")
    return [(row["arm"], row["sha256"], row["text"]) for row in found]


def test_one_row_for_each_arm_and_distinct_text_in_the_order_first_seen(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        assert stored(store) == []
        for arm, text in [
            ("zeta-mem", FIRST),
            ("zeta-mem", FIRST),
            ("alpha-mem", FIRST),
            ("zeta-mem", SECOND),
            ("zeta-mem", FIRST),
            ("alpha-mem", ""),
            ("alpha-mem", ""),
        ]:
            store.add_memory_section(arm, text)
        expected = [
            ("zeta-mem", sha(FIRST), FIRST),
            ("alpha-mem", sha(FIRST), FIRST),
            ("zeta-mem", sha(SECOND), SECOND),
            ("alpha-mem", sha(""), ""),
        ]
        assert stored(store) == expected

    # A resumed run knows what was stored before.
    with ResultStore(tmp_path) as store:
        store.add_memory_section("zeta-mem", SECOND)
        assert stored(store) == expected


def test_a_store_from_before_opens_with_an_empty_table(tmp_path: Path) -> None:
    with ResultStore(tmp_path) as store:
        store.add_instance("bench", "i1", [], {})
    with duckdb.connect(str(tmp_path / DB_NAME)) as db:
        db.execute("DROP TABLE IF EXISTS memory_sections")

    with ResultStore(tmp_path) as store:
        assert stored(store) == []
        assert len(store.query("SELECT * FROM instances")) == 1
        store.add_memory_section("zeta-mem", FIRST)
        assert stored(store) == [("zeta-mem", sha(FIRST), FIRST)]


def test_threads_that_add_the_same_sections_leave_one_row_each(tmp_path: Path) -> None:
    pairs = [(f"arm-{number % 3}", f"section {number % 2}") for number in range(120)]
    with ResultStore(tmp_path) as store:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda pair: store.add_memory_section(*pair), pairs))

        rows = stored(store)

    # 3 arms x 2 texts, as 3 and 2 have no common divisor.
    assert sorted(rows) == sorted(
        (f"arm-{arm}", sha(f"section {text}"), f"section {text}")
        for arm in range(3)
        for text in range(2)
    )
