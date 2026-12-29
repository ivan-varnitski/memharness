"""Tests for memh.benchmarks.base: adapter types, the registry and stratified sampling."""

import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from memh.benchmarks.base import (
    BenchmarkAdapter,
    DataFile,
    InstanceRef,
    LoadedEpisode,
    UnknownBenchmarkError,
    adapter_names,
    get_adapter,
    register,
    stratified_sample,
)
from memh.schema import QAEpisode

# Builders


class FakeAdapter:
    kind = "qa"

    def __init__(self, name: str) -> None:
        self.name = name

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        return []

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return []

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        raise NotImplementedError


def refs(stratum: str, count: int) -> list[InstanceRef]:
    return [
        InstanceRef(benchmark="bench", instance_id=f"{stratum}-{i:03d}", stratum=stratum)
        for i in range(count)
    ]


def keys(sample: list[InstanceRef]) -> list[tuple[str, str]]:
    return [(r.stratum, r.instance_id) for r in sample]


# Types


def test_data_file_fields_and_default_size() -> None:
    f = DataFile(url="https://x.invalid/a", sha256="ab" * 32, path="d/a.json", licence="MIT")
    assert (f.url, f.sha256, f.path, f.licence, f.size) == (
        "https://x.invalid/a",
        "ab" * 32,
        "d/a.json",
        "MIT",
        None,
    )
    sized = DataFile(url="https://x.invalid/b", sha256="cd" * 32, path="b", licence="X", size=7)
    assert sized.size == 7
    with pytest.raises(ValidationError):
        sized.path = "other"  # type: ignore[misc]


@pytest.mark.parametrize("missing", ["url", "sha256", "path", "licence"])
def test_data_file_requires_field(missing: str) -> None:
    data = {"url": "https://x.invalid/a", "sha256": "0" * 64, "path": "a", "licence": "MIT"}
    del data[missing]
    with pytest.raises(ValidationError):
        DataFile(**data)


def test_instance_ref_default_stratum_and_frozen() -> None:
    ref = InstanceRef(benchmark="locomo", instance_id="conv-1")
    assert (ref.benchmark, ref.instance_id, ref.stratum) == ("locomo", "conv-1", "")
    with pytest.raises(ValidationError):
        ref.stratum = "x"  # type: ignore[misc]


def test_loaded_episode_holds_episode_and_source_map() -> None:
    episode = QAEpisode(instance="i-1", sources=[], probes=[])
    loaded = LoadedEpisode(episode=episode, source_map={"src-0001": "D1:3"})
    assert loaded.episode == episode
    assert loaded.source_map == {"src-0001": "D1:3"}
    with pytest.raises(ValidationError):
        loaded.source_map = {}  # type: ignore[misc]


def test_adapter_protocol_is_runtime_checkable() -> None:
    class NoPrepare:
        name = "n"
        kind = "qa"

        def files(self, opts: dict[str, Any]) -> list[DataFile]:
            return []

        def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
            return []

        def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
            raise NotImplementedError

    assert isinstance(FakeAdapter("proto"), BenchmarkAdapter)
    assert not isinstance(NoPrepare(), BenchmarkAdapter)
    assert not isinstance(object(), BenchmarkAdapter)


# Registry


def test_register_then_get_returns_same_object() -> None:
    first, second = FakeAdapter("reg-get-one"), FakeAdapter("reg-get-two")
    register(first)
    register(second)
    assert get_adapter("reg-get-one") is first
    assert get_adapter("reg-get-two") is second


def test_register_refuses_duplicate_name_and_keeps_the_first() -> None:
    first = FakeAdapter("reg-dup")
    register(first)
    with pytest.raises(ValueError):
        register(FakeAdapter("reg-dup"))
    assert get_adapter("reg-dup") is first
    assert adapter_names().count("reg-dup") == 1


def test_adapter_names_is_sorted() -> None:
    for name in ["reg-sort-m", "reg-sort-z", "reg-sort-a"]:
        register(FakeAdapter(name))
    names = adapter_names()
    assert names == sorted(names)
    assert {"reg-sort-a", "reg-sort-m", "reg-sort-z"} <= set(names)


def test_unknown_adapter_error_names_it_and_lists_known_ones() -> None:
    register(FakeAdapter("reg-known-alpha"))
    register(FakeAdapter("reg-known-beta"))
    with pytest.raises(UnknownBenchmarkError) as info:
        get_adapter("reg-nosuch")
    assert isinstance(info.value, KeyError)
    text = str(info.value)
    assert "reg-nosuch" in text
    assert "reg-known-alpha" in text
    assert "reg-known-beta" in text


# Stratified sampling


def test_takes_up_to_n_from_each_stratum() -> None:
    pool = refs("alpha", 5) + refs("beta", 2) + refs("gamma", 1) + refs("delta", 3)
    sample = stratified_sample(pool, 3, seed=1234)
    # min(3, size): alpha 3 of 5, beta 2 of 2, gamma 1 of 1, delta 3 of 3 -> 9 refs.
    assert Counter(r.stratum for r in sample) == {"alpha": 3, "beta": 2, "gamma": 1, "delta": 3}
    assert len({r.instance_id for r in sample}) == 9
    assert all(r in pool for r in sample)


def test_n_of_one_and_n_larger_than_every_stratum() -> None:
    pool = refs("a", 4) + refs("b", 6)
    assert Counter(r.stratum for r in stratified_sample(pool, 1, 7)) == {"a": 1, "b": 1}
    assert keys(stratified_sample(pool, 100, 7)) == sorted(keys(pool))


def test_output_is_sorted_by_stratum_then_instance_id() -> None:
    def ref(instance_id: str, stratum: str) -> InstanceRef:
        return InstanceRef(benchmark="bench", instance_id=instance_id, stratum=stratum)

    pool = [ref("q9", "b"), ref("q10", "b"), ref("z1", "a"), ref("a1", "c"), ref("m5", "a")]
    sample = stratified_sample(pool, 10, seed=0)
    assert keys(sample) == [("a", "m5"), ("a", "z1"), ("b", "q10"), ("b", "q9"), ("c", "a1")]


def test_refs_without_a_stratum_form_one_stratum() -> None:
    pool = [InstanceRef(benchmark="bench", instance_id=f"i{n}") for n in range(8)]
    sample = stratified_sample(pool, 3, seed=5)
    assert len(sample) == 3
    assert keys(sample) == sorted(keys(sample))


def test_same_seed_same_result_and_input_order_is_irrelevant() -> None:
    pool = refs("a", 30) + refs("b", 30) + refs("c", 30)
    for seed in (0, 1, 1234):
        expected = stratified_sample(pool, 5, seed)
        assert stratified_sample(pool, 5, seed) == expected
        assert stratified_sample(pool[::-1], 5, seed) == expected
        for shuffle_seed in range(3):
            shuffled = list(pool)
            random.Random(shuffle_seed).shuffle(shuffled)
            assert stratified_sample(shuffled, 5, seed) == expected


def test_seed_changes_the_sample() -> None:
    pool = refs("a", 50)
    samples = {tuple(keys(stratified_sample(pool, 5, seed))) for seed in range(10)}
    assert len(samples) > 1


def test_does_not_depend_on_global_random_state() -> None:
    pool = refs("a", 40) + refs("b", 40)
    random.seed(1)
    first = stratified_sample(pool, 6, seed=9)
    random.seed(2)
    assert stratified_sample(pool, 6, seed=9) == first


@pytest.mark.parametrize("new_stratum", ["aaa", "mmm", "zzz", ""])
def test_adding_a_stratum_does_not_change_the_others(new_stratum: str) -> None:
    pool = refs("k", 30) + refs("p", 30)
    for seed in (0, 3, 1234):
        before = stratified_sample(pool, 5, seed)
        after = stratified_sample(refs(new_stratum, 17) + pool, 5, seed)
        assert [r for r in after if r.stratum in ("k", "p")] == before
        assert len(after) == 15  # 5 from each of three strata


def test_sample_is_identical_under_another_hash_seed() -> None:
    """Guards "same on every machine": string hashing differs between processes."""
    script = (
        "import json\n"
        "from memh.benchmarks.base import InstanceRef, stratified_sample\n"
        "pool = [InstanceRef(benchmark='bench', instance_id=f'{s}-{i:03d}', stratum=s)\n"
        "        for s in ('a', 'b', 'c') for i in range(30)]\n"
        "print(json.dumps([r.instance_id for r in stratified_sample(pool, 5, 1234)]))\n"
    )
    outputs = []
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=os.pathsep.join(sys.path))
        done = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        )
        outputs.append(json.loads(done.stdout))
    here = stratified_sample(refs("a", 30) + refs("b", 30) + refs("c", 30), 5, 1234)
    assert outputs == [[r.instance_id for r in here]] * 3


def test_empty_input_gives_empty_sample() -> None:
    assert stratified_sample([], 4, seed=1) == []


@pytest.mark.parametrize("n", [0, -1, -20])
def test_n_per_stratum_below_one_is_rejected(n: int) -> None:
    with pytest.raises(ValueError):
        stratified_sample(refs("a", 3), n, seed=1)
