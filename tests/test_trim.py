"""Tests for the cut of a size in memh.trim: cut_refs, cut_episode and load_episode."""

import json
import os
import random
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import memh
from memh.benchmarks.base import InstanceRef, LoadedEpisode
from memh.config import ModelEndpoint, Models, RunConfig
from memh.schema import Probe, QAEpisode, Source
from memh.sizes import Cut
from memh.trim import cut_episode, cut_refs, load_episode

# cut_refs


def refs_of(strata: dict[tuple[str, str], int]) -> list[InstanceRef]:
    return [
        InstanceRef(
            benchmark="beam",
            instance_id=f"{protocol}-{stratum}-{number}",
            protocol=protocol,  # type: ignore[arg-type]
            stratum=stratum,
        )
        for (protocol, stratum), count in strata.items()
        for number in range(count)
    ]


STRATA = {("trust", "a"): 6, ("trust", "b"): 5, ("native", "a"): 4, ("trust", "c"): 1}


def per_stratum(refs: Sequence[InstanceRef]) -> Counter[tuple[str, str]]:
    return Counter((ref.protocol, ref.stratum) for ref in refs)


@pytest.mark.parametrize("seed", [0, 7, 1234])
def test_each_protocol_and_stratum_keeps_its_number_in_the_order_given(seed: int) -> None:
    refs = refs_of(STRATA)
    random.Random(5).shuffle(refs)

    kept = cut_refs(refs, Cut(instances=2), seed)

    assert per_stratum(kept) == {
        ("trust", "a"): 2,
        ("trust", "b"): 2,
        ("native", "a"): 2,
        ("trust", "c"): 1,
    }
    assert kept == [ref for ref in refs if ref in kept]
    assert cut_refs(refs, Cut(instances=2), seed) == kept


@pytest.mark.parametrize("cut", [Cut(), Cut(probes=1, sources=1), Cut(instances=6)])
def test_no_limit_or_one_not_exceeded_keeps_every_instance(cut: Cut) -> None:
    refs = refs_of(STRATA)

    assert cut_refs(refs, cut, 3) == refs


def test_the_choice_depends_neither_on_the_order_nor_on_the_other_strata() -> None:
    refs = refs_of(STRATA)
    for seed in range(6):
        whole = {ref.instance_id for ref in cut_refs(refs, Cut(instances=2), seed)}
        shuffled = list(reversed(refs))
        random.Random(seed).shuffle(shuffled)
        assert {ref.instance_id for ref in cut_refs(shuffled, Cut(instances=2), seed)} == whole
        for key in STRATA:
            alone = [ref for ref in refs if (ref.protocol, ref.stratum) == key]
            assert {ref.instance_id for ref in cut_refs(alone, Cut(instances=2), seed)} == {
                ref.instance_id for ref in alone if ref.instance_id in whole
            }


def test_another_seed_can_choose_other_instances() -> None:
    refs = refs_of({("trust", "a"): 10})

    chosen = {
        tuple(ref.instance_id for ref in cut_refs(refs, Cut(instances=3), seed))
        for seed in range(10)
    }

    assert len(chosen) > 1


# cut_episode


def episode(
    categories: Sequence[str],
    n_sources: int,
    *,
    instance: str = "inst-1",
    evidence: dict[int, list[int]] | None = None,
    after: dict[int, int] | None = None,
) -> LoadedEpisode:
    """Probe `i` has category `categories[i]`; evidence and `after` are source positions."""
    sources = [
        Source(
            source_id=f"src-{k}",
            instance_id=instance,
            platform="chat",
            participants=["ann"],
            content=f"text {k}",
        )
        for k in range(n_sources)
    ]
    probes = [
        Probe(
            probe_id=f"p{i}",
            instance_id=instance,
            question=f"q{i}?",
            gold_answers=["g"],
            answer_kind="short",
            category=category,
            trust_tags=[],
            evidence_source_ids=[f"src-{k}" for k in (evidence or {}).get(i, [])],
            asked_after_source=None if i not in (after or {}) else f"src-{(after or {})[i]}",
        )
        for i, category in enumerate(categories)
    ]
    return LoadedEpisode(
        episode=QAEpisode(instance=instance, sources=sources, probes=probes),
        source_map={f"src-{k}": f"data-{k}" for k in range(n_sources)},
        probe_meta={probe.probe_id: {"category": probe.category} for probe in probes},
    )


def mixed(**counts: int) -> list[str]:
    """The categories interleaved, so that the order of the probes is not by category."""
    left = dict(counts)
    found: list[str] = []
    while any(left.values()):
        for name in left:
            if left[name]:
                found.append(name)
                left[name] -= 1
    return found


def probe_ids(loaded: LoadedEpisode) -> list[str]:
    return [probe.probe_id for probe in loaded.episode.probes]


def source_numbers(loaded: LoadedEpisode) -> list[int]:
    return [int(source.source_id.removeprefix("src-")) for source in loaded.episode.sources]


def categories_of(loaded: LoadedEpisode) -> Counter[str]:
    return Counter(probe.category for probe in loaded.episode.probes)


@pytest.mark.parametrize(
    ("counts", "limit", "expected"),
    [
        # 7 over three: 3, 2 and 2.
        ({"a": 6, "b": 6, "c": 6}, 7, [2, 2, 3]),
        ({"a": 6, "b": 6, "c": 6}, 9, [3, 3, 3]),
        # Fewer places than categories: none gets two.
        ({"a": 4, "b": 4, "c": 4, "d": 4, "e": 4}, 3, [1, 1, 1]),
        ({"a": 9, "b": 1}, 2, [1, 1]),
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2, 77])
def test_the_categories_get_the_same_number_of_probes(
    counts: dict[str, int], limit: int, expected: list[int], seed: int
) -> None:
    loaded = episode(mixed(**counts), 3)

    cut = cut_episode(loaded, Cut(probes=limit), seed)

    assert sorted(categories_of(cut).values()) == expected
    assert cut.episode.probes == [p for p in loaded.episode.probes if p in cut.episode.probes]


@pytest.mark.parametrize(
    ("counts", "limit", "expected"),
    [
        # a has only 1; the other 8 go to b and c.
        ({"a": 1, "b": 10, "c": 10}, 9, {"a": 1, "b": 4, "c": 4}),
        # a has 1 and b has 2, so c gets the 6 that are left.
        ({"a": 1, "b": 2, "c": 10}, 9, {"a": 1, "b": 2, "c": 6}),
        ({"a": 2, "b": 3}, 4, {"a": 2, "b": 2}),
        ({"a": 1, "b": 20}, 12, {"a": 1, "b": 11}),
    ],
)
@pytest.mark.parametrize("seed", [0, 5, 9])
def test_a_small_category_gives_its_share_to_the_others(
    counts: dict[str, int], limit: int, expected: dict[str, int], seed: int
) -> None:
    cut = cut_episode(episode(mixed(**counts), 3), Cut(probes=limit), seed)

    assert categories_of(cut) == expected


@pytest.mark.parametrize(
    "cut", [Cut(), Cut(probes=12, sources=10), Cut(probes=99, sources=99), Cut(instances=1)]
)
def test_limits_that_are_not_exceeded_change_nothing(cut: Cut) -> None:
    loaded = episode(mixed(a=6, b=6), 10, evidence={0: [2]})

    assert cut_episode(loaded, cut, 4) == loaded


def test_which_probes_are_kept_depends_on_the_seed_and_the_instance_only() -> None:
    categories = mixed(a=8, b=8)
    plain = episode(categories, 3)
    longer = episode(categories, 40)
    for seed in range(5):
        kept = probe_ids(cut_episode(plain, Cut(probes=4), seed))
        assert probe_ids(cut_episode(plain, Cut(probes=4), seed)) == kept
        assert probe_ids(cut_episode(longer, Cut(probes=4, sources=5), seed)) == kept
        assert probe_ids(cut_episode(longer, Cut(instances=1, probes=4), seed)) == kept

    by_seed = {tuple(probe_ids(cut_episode(plain, Cut(probes=4), seed))) for seed in range(10)}
    by_instance = {
        tuple(probe_ids(cut_episode(episode(categories, 3, instance=f"i{n}"), Cut(probes=4), 0)))
        for n in range(10)
    }
    assert len(by_seed) > 1
    assert len(by_instance) > 1


@pytest.mark.parametrize(
    ("n_sources", "limit", "expected"),
    [
        # room 3 of 10: positions (2i+1)*10//6 = 1, 5, 8.
        (10, 3, [1, 5, 8]),
        # room 1: 10//2 = 5.
        (10, 1, [5]),
        # room 9: (2i+1)*10//18 = 0, 1, 2, 3, 5, 6, 7, 8, 9.
        (10, 9, [0, 1, 2, 3, 5, 6, 7, 8, 9]),
        # room 4 of 20: (2i+1)*20//8 = 2, 7, 12, 17.
        (20, 4, [2, 7, 12, 17]),
    ],
)
@pytest.mark.parametrize("seed", [0, 31])
def test_the_sources_are_spread_evenly_over_the_history(
    n_sources: int, limit: int, expected: list[int], seed: int
) -> None:
    loaded = episode(["a", "a"], n_sources)

    cut = cut_episode(loaded, Cut(sources=limit), seed)

    assert source_numbers(cut) == expected
    assert cut.episode.probes == loaded.episode.probes


def test_evidence_and_the_source_asked_after_stay_and_the_rest_is_spread() -> None:
    loaded = episode(["a"], 20, evidence={0: [3]}, after={0: 11})

    cut = cut_episode(loaded, Cut(sources=6), 0)

    # 18 others: 0 1 2 4 5 6 7 8 9 10 12 13 14 15 16 17 18 19. Room 4: indices
    # (2i+1)*18//8 = 2, 6, 11, 15, which are the sources 2, 7, 13, 17.
    assert source_numbers(cut) == [2, 3, 7, 11, 13, 17]
    assert [s.content for s in cut.episode.sources] == [f"text {k}" for k in (2, 3, 7, 11, 13, 17)]
    assert cut.source_map == {f"src-{k}": f"data-{k}" for k in (2, 3, 7, 11, 13, 17)}


@pytest.mark.parametrize("limit", [1, 3, 5])
def test_what_is_needed_stays_even_if_it_is_more_than_the_limit(limit: int) -> None:
    loaded = episode(["a", "a"], 12, evidence={0: [9, 1], 1: [4, 2]}, after={1: 6})

    cut = cut_episode(loaded, Cut(sources=limit), 0)

    assert source_numbers(cut) == [1, 2, 4, 6, 9]


@pytest.mark.parametrize("seed", range(8))
def test_only_the_kept_probes_say_which_sources_are_needed(seed: int) -> None:
    # Probe i needs source 2i+1 as evidence and is asked after source 2i+2.
    loaded = episode(
        ["a"] * 6,
        30,
        evidence={i: [2 * i + 1] for i in range(6)},
        after={i: 2 * i + 2 for i in range(6)},
    )

    cut = cut_episode(loaded, Cut(probes=1, sources=2), seed)

    (kept,) = probe_ids(cut)
    i = int(kept.removeprefix("p"))
    assert source_numbers(cut) == [2 * i + 1, 2 * i + 2]
    assert cut.probe_meta == {kept: {"category": "a"}}
    assert set(cut.source_map) == {f"src-{2 * i + 1}", f"src-{2 * i + 2}"}


def test_the_given_episode_is_not_changed() -> None:
    loaded = episode(mixed(a=5, b=5), 15, evidence={0: [1]})
    before = loaded.model_copy(deep=True)

    cut = cut_episode(loaded, Cut(probes=2, sources=4), 0)

    assert loaded == before
    assert (len(cut.episode.probes), len(cut.episode.sources)) == (2, 4)
    assert cut.episode.instance == "inst-1"
    assert set(cut.probe_meta) == set(probe_ids(cut))


def test_the_cut_is_the_same_in_another_process() -> None:
    script = """\
import json
from memh.benchmarks.base import InstanceRef, LoadedEpisode
from memh.schema import Probe, QAEpisode
from memh.sizes import Cut
from memh.trim import cut_episode, cut_refs

refs = [InstanceRef(benchmark="b", instance_id=f"i{n}", stratum="xyz"[n % 3]) for n in range(18)]
probes = [
    Probe(probe_id=f"p{n}", instance_id="inst", question="q", gold_answers=["g"],
          answer_kind="short", category="abcde"[n % 5], trust_tags=[])
    for n in range(40)
]
loaded = LoadedEpisode(
    episode=QAEpisode(instance="inst", sources=[], probes=probes), source_map={}
)
print(json.dumps([
    [r.instance_id for r in cut_refs(refs, Cut(instances=2), 3)],
    [p.probe_id for p in cut_episode(loaded, Cut(probes=12), 3).episode.probes],
]))
"""
    found = set()
    for hash_seed in ("1", "2", "3"):
        environment = os.environ | {
            "PYTHONPATH": str(Path(memh.__file__).resolve().parents[1]),
            "PYTHONHASHSEED": hash_seed,
        }
        done = subprocess.run(
            [sys.executable, "-c", script],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        found.add(done.stdout)

    assert len(found) == 1
    refs, probes = json.loads(found.pop())
    assert (len(refs), len(probes)) == (6, 12)


# load_episode


class Fixed:
    """An adapter that returns one episode."""

    name = "fixed"
    kind = "qa"

    def __init__(self, loaded: LoadedEpisode) -> None:
        self.loaded = loaded

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        return self.loaded


def config(benchmarks: dict[str, dict[str, Any]], seed: int = 0) -> RunConfig:
    agent = ModelEndpoint(base_url="http://model.invalid/v1", model="agent-model")
    judge = ModelEndpoint(base_url="http://model.invalid/v1", model="judge-model")
    return RunConfig.model_validate(
        {
            "run_name": "cut",
            "models": Models(agent=agent, judge=judge),
            "arms": [{"type": "folder", "variant": "raw"}],
            "benchmarks": benchmarks,
            "seed": seed,
        }
    )


def load(loaded: LoadedEpisode, benchmark: str, run: RunConfig) -> LoadedEpisode:
    ref = InstanceRef(benchmark=benchmark, instance_id=loaded.episode.instance)
    return load_episode(Fixed(loaded), Path("unused"), ref, run)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [0, 42])
def test_load_episode_applies_the_cut_of_the_benchmark(seed: int) -> None:
    loaded = episode(mixed(a=6, b=6, c=6), 30)
    run = config({"beam": {"size": "small"}, "locomo": {"size": "large"}}, seed)

    beam = load(loaded, "beam", run)
    locomo = load(loaded, "locomo", run)

    # beam small keeps 10 probes and 12 sources: room 12 of 30, (2i+1)*30//24.
    assert beam == cut_episode(loaded, Cut(probes=10, sources=12), seed)
    assert sorted(categories_of(beam).values()) == [3, 3, 4]
    assert source_numbers(beam) == [1, 3, 6, 8, 11, 13, 16, 18, 21, 23, 26, 28]
    # locomo large keeps 15 probes of the same episode and every source.
    assert categories_of(locomo) == {"a": 5, "b": 5, "c": 5}
    assert locomo.episode.sources == loaded.episode.sources


@pytest.mark.parametrize("benchmark", ["memconflict", "not-configured"])
def test_load_episode_leaves_a_benchmark_without_a_size_whole(benchmark: str) -> None:
    loaded = episode(mixed(a=20, b=20), 60)
    run = config({"beam": {"size": "small"}, "memconflict": {}})

    assert load(loaded, benchmark, run) == loaded
    assert len(load(loaded, "beam", run).episode.probes) == 10
