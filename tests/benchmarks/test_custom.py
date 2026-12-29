"""Tests for memh.benchmarks.custom: the benchmark that runs frozen suites."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

import memh.benchmarks.custom  # noqa: F401  (registers the adapter)
import memh.gen.base as gen_base
from memh.benchmarks.base import BenchmarkAdapter, InstanceRef, LoadedEpisode, get_adapter
from memh.benchmarks.fetch import fetch
from memh.gen.base import GenContext, GenError, register_suite
from memh.gen.freeze import freeze, frozen_path
from memh.schema import Probe, QAEpisode, Source

ONE, TWO = "cust_one", "cust_two"


class Suite:
    version = 1

    def __init__(self, name: str) -> None:
        self.name = name

    def generate(self, ctx: GenContext) -> Iterable[LoadedEpisode]:
        raise AssertionError("the benchmark must not generate anything")


@pytest.fixture(autouse=True)
def suites(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two suites, removed again: the registry is swapped for a copy first."""
    for name, value in list(vars(gen_base).items()):
        if not name.startswith("__") and isinstance(value, dict | list | set):
            monkeypatch.setattr(gen_base, name, value.copy())
    register_suite(Suite(ONE))
    register_suite(Suite(TWO))


def episode(suite: str, seed: int, name: str, content: str = "Zoë: ship it.") -> LoadedEpisode:
    instance = f"custom-{suite}-s{seed}-{name}"
    source = Source(
        source_id="src-0001",
        instance_id=instance,
        platform="chat",
        participants=["Zoë"],
        content=content,
    )
    probe = Probe(
        probe_id=f"{instance}-p0",
        instance_id=instance,
        question="Who said it?",
        gold_answers=["Zoë"],
        answer_kind="short",
        category="provenance",
        trust_tags=["provenance"],
        evidence_source_ids=["src-0001"],
    )
    return LoadedEpisode(
        episode=QAEpisode(instance=instance, sources=[source], probes=[probe]),
        source_map={"src-0001": f"dataset-{name}"},
        probe_meta={probe.probe_id: {"speaker": "Zoë"}},
    )


def put(
    data_root: Path,
    suite: str,
    seed: int,
    *names: str,
    version: int = 1,
    model: str = "gen-model",
) -> list[LoadedEpisode]:
    """Freeze a suite with one episode per name."""
    episodes = [episode(suite, seed, name) for name in names]
    path = frozen_path(data_root, suite, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    freeze(
        path,
        episodes,
        suite=suite,
        version=version,
        seed=seed,
        model=model,
        fallbacks=lambda: 0,
    )
    return episodes


def custom() -> BenchmarkAdapter:
    return get_adapter("custom")


def data_dir(data_root: Path) -> Path:
    return data_root / "custom"


def ref(instance_id: str, stratum: str = ONE) -> InstanceRef:
    return InstanceRef(benchmark="custom", instance_id=instance_id, stratum=stratum)


def listed(refs: list[InstanceRef]) -> list[tuple[str, str, str]]:
    return [(one.benchmark, one.instance_id, one.stratum) for one in refs]


def damage(path: Path) -> None:
    path.write_bytes(path.read_bytes().replace(b"ship it", b"skip it"))


def test_the_adapter_is_a_qa_benchmark() -> None:
    adapter = custom()

    assert isinstance(adapter, BenchmarkAdapter)
    assert (adapter.name, adapter.kind) == ("custom", "qa")


@pytest.mark.parametrize("opts", [{}, {"suites": [ONE]}, {"suites": [ONE, TWO], "seed": 3}])
def test_there_is_nothing_to_download(tmp_path: Path, opts: dict[str, Any]) -> None:
    # `memh fetch-data` without a config passes no options at all.
    adapter = custom()

    assert adapter.files(opts) == []
    adapter.prepare(data_dir(tmp_path))
    assert fetch(adapter, tmp_path, opts) == []


# instances


def test_instances_follow_the_order_of_the_suites_and_of_the_files(tmp_path: Path) -> None:
    put(tmp_path, ONE, 0, "m", "z", "a")
    put(tmp_path, TWO, 0, "k", "b")

    refs = custom().instances(data_dir(tmp_path), {"suites": [TWO, ONE]}, 0)

    assert listed(refs) == [
        ("custom", f"custom-{TWO}-s0-k", TWO),
        ("custom", f"custom-{TWO}-s0-b", TWO),
        ("custom", f"custom-{ONE}-s0-m", ONE),
        ("custom", f"custom-{ONE}-s0-z", ONE),
        ("custom", f"custom-{ONE}-s0-a", ONE),
    ]


def test_only_the_named_suites_are_listed(tmp_path: Path) -> None:
    put(tmp_path, ONE, 0, "a")
    put(tmp_path, TWO, 0, "b")

    refs = custom().instances(data_dir(tmp_path), {"suites": [TWO]}, 0)

    assert [one.instance_id for one in refs] == [f"custom-{TWO}-s0-b"]


@pytest.mark.parametrize(
    ("opts", "run_seed", "expected"),
    [
        ({}, 0, 0),
        ({}, 12, 12),
        ({"seed": None}, 12, 12),
        ({"seed": 12}, 0, 12),
        ({"seed": 0}, 12, 0),  # 0 is a seed, not "none"
    ],
)
def test_the_seed_is_the_option_or_else_that_of_the_run(
    tmp_path: Path, opts: dict[str, Any], run_seed: int, expected: int
) -> None:
    put(tmp_path, ONE, 0, "a")
    put(tmp_path, ONE, 12, "a")

    refs = custom().instances(data_dir(tmp_path), {"suites": [ONE]} | opts, run_seed)

    assert [one.instance_id for one in refs] == [f"custom-{ONE}-s{expected}-a"]


@pytest.mark.parametrize(
    "opts",
    [
        {},
        {"seed": 0},
        {"suites": []},
        {"suites": [ONE, ONE]},
        {"suites": [ONE, TWO, ONE]},
        {"suites": ["no_such_suite"]},
        {"suites": [ONE, "no_such_suite"]},
        {"suites": ONE},
        {"suites": [ONE], "sead": 1},
        {"suites": [ONE], "seed": "first"},
    ],
)
def test_bad_options_are_a_value_error(tmp_path: Path, opts: dict[str, Any]) -> None:
    put(tmp_path, ONE, 0, "a")
    put(tmp_path, TWO, 0, "b")

    with pytest.raises(ValueError):
        custom().instances(data_dir(tmp_path), opts, 0)


@pytest.mark.parametrize(("suite", "seed"), [(ONE, 5), (TWO, 31)])
def test_a_missing_file_names_the_command_that_makes_it(
    tmp_path: Path, suite: str, seed: int
) -> None:
    put(tmp_path, ONE, 0, "a")  # another seed does not help

    with pytest.raises(FileNotFoundError) as caught:
        custom().instances(data_dir(tmp_path), {"suites": [suite]}, seed)

    message = str(caught.value)
    assert f"memh gen {suite}" in message
    assert f"--seed {seed}" in message or f"--seed={seed}" in message


def test_one_missing_suite_of_two_is_an_error(tmp_path: Path) -> None:
    put(tmp_path, ONE, 0, "a")

    with pytest.raises(FileNotFoundError, match=f"memh gen {TWO}"):
        custom().instances(data_dir(tmp_path), {"suites": [ONE, TWO]}, 0)


# load


def test_load_returns_the_episode_as_frozen(tmp_path: Path) -> None:
    first = put(tmp_path, ONE, 0, "a", "b")
    later = put(tmp_path, ONE, 12, "a")
    other = put(tmp_path, TWO, 0, "a")
    adapter = custom()

    for expected in [first[1], later[0], other[0], first[0]]:
        assert adapter.load(data_dir(tmp_path), ref(expected.episode.instance)) == expected


def test_the_file_is_found_from_the_start_of_the_instance_id(tmp_path: Path) -> None:
    episodes = put(tmp_path, ONE, 3, f"meeting-s7-custom-{TWO}-s0-x")

    loaded = custom().load(data_dir(tmp_path), ref(episodes[0].episode.instance))

    assert loaded == episodes[0]


@pytest.mark.parametrize(
    "instance_id",
    [f"custom-{ONE}-s0-missing", f"custom-{ONE}-s0-", f"custom-{ONE}-a", "locomo-1", ""],
)
def test_an_unknown_instance_is_a_value_error(tmp_path: Path, instance_id: str) -> None:
    put(tmp_path, ONE, 0, "a")

    with pytest.raises(ValueError):
        custom().load(data_dir(tmp_path), ref(instance_id))


@pytest.mark.parametrize(
    ("suite", "seed"), [(TWO, 0), (ONE, 5)], ids=["another-suite", "another-seed"]
)
def test_a_header_that_does_not_fit_the_file_name_is_an_error(
    tmp_path: Path, suite: str, seed: int
) -> None:
    (only,) = put(tmp_path, ONE, 0, "a")
    path = frozen_path(tmp_path, ONE, 0)
    header, _, body = path.read_bytes().partition(b"\n")
    fields = json.loads(header) | {"suite": suite, "seed": seed}
    path.write_bytes(json.dumps(fields).encode() + b"\n" + body)  # the hash still holds

    with pytest.raises(GenError):
        custom().instances(data_dir(tmp_path), {"suites": [ONE]}, 0)
    with pytest.raises(GenError):
        custom().load(data_dir(tmp_path), ref(only.episode.instance))


@pytest.mark.parametrize(
    ("suite", "seed"), [(TWO, 0), (ONE, 5)], ids=["another-suite", "another-seed"]
)
def test_a_frozen_file_under_another_name_is_an_error(
    tmp_path: Path, suite: str, seed: int
) -> None:
    put(tmp_path, ONE, 0, "a")
    frozen_path(tmp_path, suite, seed).write_bytes(frozen_path(tmp_path, ONE, 0).read_bytes())

    with pytest.raises(GenError):
        custom().instances(data_dir(tmp_path), {"suites": [suite]}, seed)
    with pytest.raises(GenError):
        custom().load(data_dir(tmp_path), ref(f"custom-{suite}-s{seed}-a", suite))


def assert_outdated(error: pytest.ExceptionInfo[GenError]) -> None:
    message = str(error.value)
    assert "move" in message.lower()
    assert "memh gen" in message


@pytest.mark.parametrize("version", [0, 2])
def test_a_file_of_another_version_is_an_error(tmp_path: Path, version: int) -> None:
    put(tmp_path, ONE, 0, "a")
    (old,) = put(tmp_path, TWO, 0, "a", version=version)  # the registered version is 1

    with pytest.raises(GenError) as listing:
        custom().instances(data_dir(tmp_path), {"suites": [ONE, TWO]}, 0)
    with pytest.raises(GenError) as loading:
        custom().load(data_dir(tmp_path), ref(old.episode.instance, TWO))

    assert_outdated(listing)
    assert_outdated(loading)


def test_load_checks_the_version_every_time(tmp_path: Path) -> None:
    (only,) = put(tmp_path, ONE, 0, "a")
    adapter = custom()
    assert adapter.load(data_dir(tmp_path), ref(only.episode.instance)) == only
    newer = Suite(ONE)
    newer.version = 2
    for value in vars(gen_base).values():
        if isinstance(value, dict) and ONE in value:
            value[ONE] = newer  # the registry, which the fixture has swapped for a copy

    with pytest.raises(GenError) as caught:
        adapter.load(data_dir(tmp_path), ref(only.episode.instance))

    assert_outdated(caught)


def generators(data_root: Path, opts: dict[str, Any], seed: int) -> set[str]:
    from memh.benchmarks.base import Generated

    adapter = custom()
    assert isinstance(adapter, Generated)
    return adapter.generators(data_dir(data_root), opts, seed)


@pytest.mark.parametrize(
    ("opts", "run_seed", "expected"),
    [
        ({"suites": [ONE]}, 0, {"model-a"}),
        ({"suites": [ONE, TWO]}, 0, {"model-a", "model-b"}),
        ({"suites": [ONE]}, 3, {"model-c"}),
        ({"suites": [ONE], "seed": 3}, 0, {"model-c"}),
        ({"suites": [ONE], "seed": 0}, 3, {"model-a"}),
        ({"suites": [TWO, ONE], "seed": None}, 3, {"model-c"}),  # both written by one model
    ],
)
def test_the_generators_are_those_of_the_files_that_would_be_used(
    tmp_path: Path, opts: dict[str, Any], run_seed: int, expected: set[str]
) -> None:
    put(tmp_path, ONE, 0, "a", model="model-a")
    put(tmp_path, TWO, 0, "a", model="model-b")
    put(tmp_path, ONE, 3, "a", model="model-c")
    put(tmp_path, TWO, 3, "a", model="model-c")

    assert generators(tmp_path, opts, run_seed) == expected


def test_instances_checks_the_hash(tmp_path: Path) -> None:
    put(tmp_path, ONE, 0, "a")
    damage(frozen_path(tmp_path, ONE, 0))

    with pytest.raises(ValueError, match=f"{ONE}-s0.jsonl"):
        custom().instances(data_dir(tmp_path), {"suites": [ONE]}, 0)


def test_load_checks_the_hash_every_time(tmp_path: Path) -> None:
    (only,) = put(tmp_path, ONE, 0, "a")
    adapter = custom()
    assert adapter.load(data_dir(tmp_path), ref(only.episode.instance)) == only
    damage(frozen_path(tmp_path, ONE, 0))

    with pytest.raises(ValueError, match=f"{ONE}-s0.jsonl"):
        adapter.load(data_dir(tmp_path), ref(only.episode.instance))


# episodes


def put_with_categories(data_root: Path, suite: str, seed: int, held: dict[str, str]) -> None:
    """Freeze one episode per name, with one probe for each letter of its categories."""
    episodes = []
    for name, categories in held.items():
        base = episode(suite, seed, name)
        (probe,) = base.episode.probes
        probes = [
            probe.model_copy(update={"probe_id": f"{probe.probe_id}{k}", "category": category})
            for k, category in enumerate(categories)
        ]
        episodes.append(
            base.model_copy(
                update={
                    "episode": base.episode.model_copy(update={"probes": probes}),
                    "probe_meta": {},
                }
            )
        )
    freeze(
        _made(frozen_path(data_root, suite, seed)),
        episodes,
        suite=suite,
        version=1,
        seed=seed,
        model="gen-model",
        fallbacks=lambda: 0,
    )


def _made(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def kept(data_root: Path, opts: dict[str, Any], seed: int = 0) -> list[str]:
    """The names of the listed episodes."""
    refs = custom().instances(data_dir(data_root), {"suites": [ONE]} | opts, seed)
    return [one.instance_id.rsplit("-", 1)[1] for one in refs]


HELD = {"e1": "a", "e2": "a", "e3": "b", "e4": "abc", "e5": "d"}


@pytest.mark.parametrize("seed", range(6))
def test_the_kept_episodes_cover_as_many_categories_as_they_can(tmp_path: Path, seed: int) -> None:
    put_with_categories(tmp_path, ONE, seed, HELD)

    assert kept(tmp_path, {"episodes": 1}, seed) == ["e4"]
    assert kept(tmp_path, {"episodes": 2}, seed) == ["e4", "e5"]
    three = kept(tmp_path, {"episodes": 3}, seed)
    assert len(three) == 3 and {"e4", "e5"} <= set(three)
    assert three == sorted(three)  # the order of the file
    assert kept(tmp_path, {"episodes": 3}, seed) == three


@pytest.mark.parametrize("seed", range(6))
def test_each_next_episode_adds_the_most_that_is_not_yet_covered(tmp_path: Path, seed: int) -> None:
    # After one of the first two, the other adds 1 category and the last adds 2.
    put_with_categories(tmp_path, ONE, seed, {"m": "abc", "n": "abd", "o": "e", "p": "fg"})

    two = kept(tmp_path, {"episodes": 2}, seed)

    assert two in (["m", "p"], ["n", "p"])


@pytest.mark.parametrize("episodes", [5, 6, 99, None])
def test_as_many_episodes_as_there_are_or_more_are_all_of_them(
    tmp_path: Path, episodes: int | None
) -> None:
    put_with_categories(tmp_path, ONE, 0, HELD)

    assert kept(tmp_path, {"episodes": episodes}) == list(HELD)


def test_the_seed_of_the_suite_chooses_among_equals(tmp_path: Path) -> None:
    names = {name: "a" for name in "klmnopqrst"}
    chosen = []
    for seed in range(10):
        put_with_categories(tmp_path, ONE, seed, names)
        found = kept(tmp_path, {"episodes": 3}, seed)
        assert len(found) == 3
        assert found == sorted(found)
        # The option's seed counts, whatever that of the run is.
        assert kept(tmp_path, {"episodes": 3, "seed": seed}, seed + 100) == found
        chosen.append(tuple(found))

    assert len(set(chosen)) > 1


def test_every_suite_keeps_its_own_number_of_episodes(tmp_path: Path) -> None:
    put_with_categories(tmp_path, ONE, 0, HELD)
    put_with_categories(tmp_path, TWO, 0, {"f1": "a", "f2": "bc", "f3": "a"})

    refs = custom().instances(data_dir(tmp_path), {"suites": [TWO, ONE], "episodes": 2}, 0)

    assert [one.stratum for one in refs] == [TWO, TWO, ONE, ONE]
    names = [one.instance_id.rsplit("-", 1)[1] for one in refs]
    # Of the second suite f2 first, and then one of the two that add a.
    assert names[:2] in (["f1", "f2"], ["f2", "f3"])
    assert names[2:] == ["e4", "e5"]


def test_at_least_one_episode_is_kept(tmp_path: Path) -> None:
    put_with_categories(tmp_path, ONE, 0, HELD)
    assert len(kept(tmp_path, {"episodes": 1})) == 1

    for episodes in (0, -2):
        with pytest.raises(ValueError):
            kept(tmp_path, {"episodes": episodes})
