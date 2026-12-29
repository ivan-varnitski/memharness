"""Tests for memh.gen.freeze: the frozen file of a generated suite and its hash."""

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memh.benchmarks.base import LoadedEpisode
from memh.gen.base import GenError
from memh.gen.freeze import FrozenInfo, freeze, frozen_path, load_frozen
from memh.schema import Probe, QAEpisode, Source

SUITE, SEED, VERSION, MODEL = "alpha", 4, 2, "gen-model"


def episode(
    name: str,
    *,
    probes: int = 1,
    suite: str = SUITE,
    seed: int = SEED,
    content: str = "Zoë said: ship the «Atlas» plan.",
    probe_ids: list[str] | None = None,
    evidence: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> LoadedEpisode:
    instance = f"custom-{suite}-s{seed}-{name}"
    sources = [
        Source(
            source_id="src-0001",
            instance_id=instance,
            timestamp=datetime(2026, 3, 1, 9, 30, tzinfo=UTC),
            platform="chat",
            participants=["Zoë", "Lee"],
            content=content,
        ),
        Source(
            source_id="src-0002",
            instance_id=instance,
            platform="email",
            channel="#plans",
            participants=["Lee"],
            content="Noted.\nSecond line.",
        ),
    ]
    ids = probe_ids or [f"{instance}-p{number}" for number in range(probes)]
    made = [
        Probe(
            probe_id=probe_id,
            instance_id=instance,
            question=f"Where did I learn about {name}?",
            gold_answers=["the chat"],
            answer_kind="short",
            category="provenance",
            trust_tags=["provenance"],
            evidence_source_ids=evidence if evidence is not None else ["src-0001", "src-0002"],
        )
        for probe_id in ids
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=instance, sources=sources, probes=made),
        source_map={"src-0001": f"{name}:chat", "src-0002": f"{name}:mail"},
        probe_meta={probe_id: meta or {"z": 1, "a": "ü"} for probe_id in ids},
    )


def three() -> list[LoadedEpisode]:
    """3 episodes with 2 + 1 + 3 = 6 probes, not in the sorted order of their names."""
    return [episode("m", probes=2), episode("z"), episode("a", probes=3)]


def write(
    path: Path, episodes: Iterable[LoadedEpisode], *, fallbacks: int = 0, **changes: Any
) -> FrozenInfo:
    values: dict[str, Any] = {"suite": SUITE, "version": VERSION, "seed": SEED, "model": MODEL}
    return freeze(path, episodes, fallbacks=lambda: fallbacks, **(values | changes))


@pytest.fixture
def path(tmp_path: Path) -> Path:
    directory = tmp_path / "frozen"
    directory.mkdir()
    return directory / "alpha-s4.jsonl"


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def split(path: Path) -> tuple[bytes, bytes]:
    """The header line without its line end, and every byte after it."""
    header, _, body = path.read_bytes().partition(b"\n")
    return header, body


def rewrite_header(path: Path, **changes: Any) -> None:
    header, body = split(path)
    fields = json.loads(header) | changes
    path.write_bytes(canonical(fields).encode() + b"\n" + body)


# names


@pytest.mark.parametrize(
    ("suite", "seed", "name"),
    [("alpha", 0, "alpha-s0.jsonl"), ("probe_set_2", 1234, "probe_set_2-s1234.jsonl")],
)
def test_frozen_path(tmp_path: Path, suite: str, seed: int, name: str) -> None:
    assert frozen_path(tmp_path, suite, seed) == tmp_path / "custom" / name


# what is written


def test_freeze_returns_what_the_header_says(path: Path) -> None:
    info = write(path, three(), fallbacks=5)

    _, body = split(path)
    assert info == FrozenInfo(
        suite=SUITE,
        version=VERSION,
        seed=SEED,
        model=MODEL,
        episodes=3,
        probes=6,  # 2 + 1 + 3
        fallbacks=5,
        sha256=hashlib.sha256(body).hexdigest(),
    )
    header, _ = split(path)
    assert json.loads(header) == info.model_dump()  # and nothing like a creation time
    assert load_frozen(path)[0] == info


def test_the_info_cannot_be_changed(path: Path) -> None:
    info = write(path, three())

    with pytest.raises(ValidationError):
        info.__setattr__("seed", 9)


def test_the_file_is_canonical_json_lines(path: Path) -> None:
    episodes = three()

    write(path, episodes)

    data = path.read_bytes()
    assert data.endswith(b"\n")
    assert b"\r" not in data
    lines = data.decode("utf-8").split("\n")[:-1]
    assert len(lines) == 1 + 3
    for line in lines:
        assert line == canonical(json.loads(line))
    assert "Zoë" in lines[1]  # not escaped
    assert [LoadedEpisode.model_validate(json.loads(line)) for line in lines[1:]] == episodes


def test_a_frozen_file_loads_as_it_was_written(path: Path) -> None:
    episodes = three()

    info = write(path, iter(episodes))  # an iterable that can be read once

    assert load_frozen(path) == (info, episodes)


def test_unicode_line_separators_in_a_text_do_not_split_a_line(path: Path) -> None:
    episodes = [episode("u", content="one\u2028two\u2029three\x85four\x0cfive\r\nsix")]

    write(path, episodes)

    assert load_frozen(path)[1] == episodes


def test_the_same_episodes_give_the_same_bytes_at_any_path(tmp_path: Path) -> None:
    one, two = tmp_path / "one.jsonl", tmp_path / "other" / "two.jsonl"
    two.parent.mkdir()

    first = write(one, [episode("a", meta={"x": 1, "y": {"b": 2, "a": 3}})])
    second = write(two, [episode("a", meta={"y": {"a": 3, "b": 2}, "x": 1})])

    assert first == second
    assert one.read_bytes() == two.read_bytes()


def test_other_episodes_give_another_hash(tmp_path: Path) -> None:
    first = write(tmp_path / "one.jsonl", [episode("a", content="Friday.")])
    second = write(tmp_path / "two.jsonl", [episode("a", content="Monday.")])

    assert first.sha256 != second.sha256


def test_the_fallbacks_are_asked_for_after_the_last_episode(path: Path) -> None:
    kept: list[str] = []

    def generate() -> Iterator[LoadedEpisode]:
        for name in ("a", "b", "c"):
            kept.append(name)
            yield episode(name)

    info = freeze(
        path,
        generate(),
        suite=SUITE,
        version=VERSION,
        seed=SEED,
        model=MODEL,
        fallbacks=lambda: len(kept),
    )

    assert info.fallbacks == 3
    assert load_frozen(path)[0].fallbacks == 3


def test_the_file_appears_only_when_it_is_complete(path: Path) -> None:
    seen: list[bool] = []

    def generate() -> Iterator[LoadedEpisode]:
        for name in ("a", "b"):
            seen.append(path.exists())
            yield episode(name)
        seen.append(path.exists())

    write(path, generate())

    assert seen == [False, False, False]
    assert list(path.parent.iterdir()) == [path]


# what is refused


def test_a_failure_while_generating_leaves_nothing(path: Path) -> None:
    failure = RuntimeError("the generator broke")

    def generate() -> Iterator[LoadedEpisode]:
        yield episode("a")
        yield episode("b")
        raise failure

    with pytest.raises(RuntimeError) as caught:
        write(path, generate())

    assert caught.value is failure
    assert list(path.parent.iterdir()) == []


def without_probes() -> list[LoadedEpisode]:
    bare = episode("b")
    empty = bare.episode.model_copy(update={"probes": []})
    return [episode("a"), bare.model_copy(update={"episode": empty, "probe_meta": {}})]


BAD_EPISODES: dict[str, Callable[[], list[LoadedEpisode]]] = {
    "no episodes": lambda: [],
    "no probes": without_probes,
    "the same instance twice": lambda: [
        episode("a", probe_ids=["p1"]),
        episode("a", probe_ids=["p2"]),
    ],
    "the same probe in two episodes": lambda: [
        episode("a", probe_ids=["p1"]),
        episode("b", probe_ids=["p2", "p1"]),
    ],
    "the same probe twice in one episode": lambda: [episode("a", probe_ids=["p1", "p1"])],
    "evidence that is no source": lambda: [
        episode("a"),
        episode("b", evidence=["src-0001", "src-0009"]),
    ],
    "evidence by dataset ID": lambda: [episode("a", evidence=["a:chat"])],
}


@pytest.mark.parametrize("case", BAD_EPISODES)
def test_bad_episodes_are_refused_and_nothing_is_left(path: Path, case: str) -> None:
    with pytest.raises(GenError):
        write(path, BAD_EPISODES[case]())

    assert list(path.parent.iterdir()) == []


@pytest.mark.parametrize(
    "instance",
    [
        episode("x", suite="beta"),
        episode("x", seed=5),
        episode("x", seed=41),  # "s41-" does not start with "s4-"
        episode("x", suite="alpha_2"),
    ],
    ids=["suite", "seed", "longer-seed", "longer-suite"],
)
def test_an_instance_id_of_another_suite_or_seed_is_refused(
    path: Path, instance: LoadedEpisode
) -> None:
    with pytest.raises(ValueError):
        write(path, [episode("a"), instance])

    assert list(path.parent.iterdir()) == []


# damaged files


def change_a_byte(path: Path) -> None:
    path.write_bytes(path.read_bytes().replace(b"Noted.", b"Nxted."))


def drop_the_last_line(path: Path) -> None:
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))


def repeat_the_last_line(path: Path) -> None:
    lines = path.read_bytes().split(b"\n")
    path.write_bytes(path.read_bytes() + lines[-2] + b"\n")


def add_a_blank_line(path: Path) -> None:
    path.write_bytes(path.read_bytes() + b"\n")


DAMAGE: dict[str, Callable[[Path], object]] = {
    "a changed byte": change_a_byte,
    "a missing line": drop_the_last_line,
    "a repeated line": repeat_the_last_line,
    "a blank line": add_a_blank_line,
    "another hash": lambda path: rewrite_header(path, sha256="0" * 64),
    "another episode count": lambda path: rewrite_header(path, episodes=4),
    "another probe count": lambda path: rewrite_header(path, probes=5),
    "an empty file": lambda path: path.write_bytes(b""),
    "a header that is no JSON": lambda path: path.write_bytes(b"nonsense\n" + split(path)[1]),
    "a header that is no object": lambda path: path.write_bytes(b"[1]\n" + split(path)[1]),
    "a header without its fields": lambda path: path.write_bytes(b"{}\n" + split(path)[1]),
    "a count that is no number": lambda path: rewrite_header(path, episodes="many"),
}


@pytest.mark.parametrize("case", DAMAGE)
def test_a_damaged_file_is_an_error_that_names_it(path: Path, case: str) -> None:
    write(path, three())
    DAMAGE[case](path)

    with pytest.raises(GenError) as caught:
        load_frozen(path)

    assert path.name in str(caught.value)


def test_loading_a_missing_file_is_a_file_not_found_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_frozen(tmp_path / "custom" / "alpha-s4.jsonl")


def test_freeze_creates_missing_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "data" / "custom" / "alpha-s4.jsonl"
    episodes = three()

    info = write(path, episodes)

    assert load_frozen(path) == (info, episodes)
    assert list(path.parent.iterdir()) == [path]


# the model that checked


@pytest.mark.parametrize("checker", ["judge-model", "another-model"])
def test_the_header_names_the_checker(path: Path, checker: str) -> None:
    info = write(path, three(), checker=checker)

    header, _ = split(path)
    assert info.checker == checker
    assert json.loads(header)["checker"] == checker
    assert load_frozen(path)[0].checker == checker
    assert load_frozen(path)[0] == info


def test_there_is_no_checker_unless_one_is_given(path: Path) -> None:
    assert write(path, three()).checker is None


def test_a_file_from_before_the_checker_still_loads(path: Path) -> None:
    episodes = three()
    write(path, episodes)
    header, body = split(path)
    fields = json.loads(header)
    fields.pop("checker", None)
    path.write_bytes(canonical(fields).encode() + b"\n" + body)

    info, loaded = load_frozen(path)

    assert info.checker is None
    assert loaded == episodes
