"""Tests for memh.smoke: cutting a run down and the config of the smoke run."""

import copy
import random
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest

import memh.benchmarks.base as registry_module
import memh.plan  # noqa: F401  (registers the real benchmarks before the registry is swapped)
from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode, register
from memh.benchmarks.custom import Custom
from memh.config import FolderArm, JudgeValidation, ModelEndpoint, Trim
from memh.gen.base import get_suite
from memh.gen.freeze import freeze, frozen_path
from memh.schema import Probe, QAEpisode, Source
from memh.smoke import SMOKE_OPTIONS, SMOKE_TRIM, smoke_config, trim_episode, trim_refs


@pytest.mark.parametrize("first", ["memh.smoke", "memh.plan", "memh.runner", "memh.cli"])
def test_the_modules_can_be_imported_in_any_order(first: str) -> None:
    code = f"import {first}; from memh.smoke import trim_refs, trim_episode; import memh.plan"

    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr


def test_the_smoke_trim_is_one_instance_two_probes_and_five_sources() -> None:
    assert SMOKE_TRIM == Trim(instances=1, probes=2, sources=5)


# trim_refs

# Not sorted, so that keeping the input order differs from sorting.
TRUST_IDS = ["t-5", "t-0", "t-8", "t-3", "t-9", "t-1", "t-7", "t-2", "t-6", "t-4"]
NATIVE_IDS = ["n-3", "n-1", "n-4", "n-0", "n-2"]


def ref(instance: str, protocol: Literal["trust", "native"] = "trust") -> InstanceRef:
    return InstanceRef(benchmark="bench", instance_id=instance, protocol=protocol)


def mixed_refs() -> list[InstanceRef]:
    """Both protocols, interleaved."""
    refs: list[InstanceRef] = []
    for position, instance in enumerate(TRUST_IDS):
        refs.append(ref(instance))
        if position < len(NATIVE_IDS):
            refs.append(ref(NATIVE_IDS[position], "native"))
    return refs


def drawn(ids: Sequence[str], n: int, seed: int, protocol: str) -> set[str]:
    """The stated draw: over the ids of one protocol, sorted."""
    return set(random.Random(f"{seed}:{protocol}").sample(sorted(ids), n))


@pytest.mark.parametrize("seed", [0, 1, 7, 1234])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_refs_are_a_seeded_sample_of_each_protocol_in_input_order(seed: int, n: int) -> None:
    refs = mixed_refs()
    keep = drawn(TRUST_IDS, n, seed, "trust") | drawn(NATIVE_IDS, n, seed, "native")

    found = trim_refs(refs, Trim(instances=n), seed)

    assert found == [one for one in refs if one.instance_id in keep]
    assert len(found) == 2 * n
    assert trim_refs(refs, Trim(instances=n), seed) == found
    assert refs == mixed_refs()


def test_another_seed_gives_other_refs() -> None:
    refs = [ref(one) for one in TRUST_IDS]

    samples = {
        tuple(one.instance_id for one in trim_refs(refs, Trim(instances=2), seed))
        for seed in range(12)
    }

    assert len(samples) > 1


def test_the_default_keeps_two_refs_of_each_protocol() -> None:
    found = trim_refs(mixed_refs(), Trim(), 0)

    assert [one.protocol for one in found].count("trust") == 2
    assert [one.protocol for one in found].count("native") == 2


@pytest.mark.parametrize("n", [10, 11, 500])
def test_with_no_more_refs_than_the_limit_nothing_changes(n: int) -> None:
    refs = mixed_refs()

    assert trim_refs(refs, Trim(instances=n), 3) == refs
    assert trim_refs([], Trim(instances=n), 3) == []


def test_a_protocol_within_the_limit_stays_whole_while_the_other_is_cut() -> None:
    refs = mixed_refs()

    found = trim_refs(refs, Trim(instances=5), 3)

    assert [one.instance_id for one in found if one.protocol == "native"] == NATIVE_IDS
    assert len([one for one in found if one.protocol == "trust"]) == 5


def test_refs_do_not_depend_on_the_probe_or_source_limits() -> None:
    refs = mixed_refs()

    assert trim_refs(refs, Trim(instances=3, probes=1, sources=1), 5) == trim_refs(
        refs, Trim(instances=3), 5
    )


# trim_episode

# Opaque ids whose sorted order is not their order in the episode.
S = ["k7", "b2", "z9", "a4", "m1", "c8", "y3", "d0", "x6", "e5"]


def episode(
    evidence: Sequence[Sequence[int]],
    asked_after: Sequence[int | None] | None = None,
    *,
    sources: int = 10,
    instance: str = "inst-1",
) -> LoadedEpisode:
    """One probe for each entry of `evidence`; sources and probes are named by position."""
    after = asked_after or [None] * len(evidence)
    start = datetime(2026, 1, 1)
    return LoadedEpisode(
        episode=QAEpisode(
            instance=instance,
            sources=[
                Source(
                    source_id=S[position],
                    instance_id=instance,
                    platform="chat",
                    participants=["ann"],
                    content=f"content {position}",
                    # Later in the episode is earlier in time: only the position counts.
                    timestamp=start - timedelta(days=position),
                )
                for position in range(sources)
            ],
            probes=[
                Probe(
                    probe_id=f"{instance}-p{number}",
                    instance_id=instance,
                    question=f"q{number}?",
                    asked_after_source=None if one is None else S[one],
                    gold_answers=["g"],
                    answer_kind="short",
                    category="single",
                    trust_tags=[],
                    evidence_source_ids=[S[i] for i in positions],
                )
                for number, (positions, one) in enumerate(zip(evidence, after, strict=True))
            ],
        ),
        source_map={S[position]: f"data-{position}" for position in range(sources)},
        # Not every probe has an entry.
        probe_meta={
            f"{instance}-p{number}": {"n": number} for number in range(0, len(evidence), 2)
        },
    )


def kept_sources(loaded: LoadedEpisode) -> list[int]:
    return [S.index(source.source_id) for source in loaded.episode.sources]


def kept_probes(loaded: LoadedEpisode) -> list[int]:
    return [int(probe.probe_id.rsplit("-p", 1)[1]) for probe in loaded.episode.probes]


@pytest.mark.parametrize(
    ("evidence", "asked_after", "limit", "expected"),
    [
        # evidence 1, 2 and asked after 0 are needed; one more: the latest, 9
        ([[1], [2]], [None, 0], 4, [0, 1, 2, 9]),
        # three more: 7, 8, 9
        ([[1], [2]], [None, 0], 6, [0, 1, 2, 7, 8, 9]),
        # no evidence at all: the latest
        ([[]], None, 3, [7, 8, 9]),
        # the latest is itself evidence, so the fill starts at 8
        ([[9]], None, 3, [7, 8, 9]),
        ([[9, 0]], None, 3, [0, 8, 9]),
        # exactly as many needed as the limit: nothing is added
        ([[0, 3], [5]], None, 3, [0, 3, 5]),
        # more needed than the limit: all of them, and nothing else
        ([[6, 0], [2, 4]], [1, None], 2, [0, 1, 2, 4, 6]),
        ([[]], [3], 1, [3]),
        # evidence that is also asked after counts once: 2, then 8 and 9
        ([[2], [2]], [2, 2], 3, [2, 8, 9]),
    ],
)
def test_sources_keep_the_needed_ones_and_then_the_latest(
    evidence: list[list[int]],
    asked_after: list[int | None] | None,
    limit: int,
    expected: list[int],
) -> None:
    loaded = episode(evidence, asked_after)

    found = trim_episode(loaded, Trim(sources=limit), 0)

    assert kept_sources(found) == expected
    assert found.source_map == {S[i]: f"data-{i}" for i in expected}
    assert found.episode.sources == [loaded.episode.sources[i] for i in expected]
    assert found.episode.probes == loaded.episode.probes
    assert found.probe_meta == loaded.probe_meta
    assert found.episode.instance == "inst-1"


EVIDENCE = [[0], [1], [2], [3], [4], [5]]
AFTER = [None, None, None, None, None, None]


def chosen_probes(seed: int, instance: str, total: int, n: int) -> list[int]:
    """The stated draw over the probes in episode order."""
    return sorted(random.Random(f"{seed}:{instance}").sample(range(total), n))


@pytest.mark.parametrize("seed", [0, 7, 99])
@pytest.mark.parametrize("instance", ["inst-1", "other-instance"])
@pytest.mark.parametrize("n", [1, 2, 4])
def test_probes_are_a_seeded_sample_in_episode_order(seed: int, instance: str, n: int) -> None:
    loaded = episode(EVIDENCE, instance=instance)
    expected = chosen_probes(seed, instance, 6, n)

    found = trim_episode(loaded, Trim(probes=n), seed)

    assert found.episode.probes == [loaded.episode.probes[i] for i in expected]
    # Without a limit on sources all of them stay.
    assert found.episode.sources == loaded.episode.sources
    assert found.source_map == loaded.source_map
    # Entries of the dropped probes go: those with an even number have one.
    assert found.probe_meta == {f"{instance}-p{i}": {"n": i} for i in expected if i % 2 == 0}
    assert trim_episode(loaded, Trim(probes=n), seed) == found


def test_another_seed_or_instance_gives_other_probes() -> None:
    by_seed = {
        tuple(kept_probes(trim_episode(episode(EVIDENCE), Trim(probes=2), seed)))
        for seed in range(12)
    }
    by_instance = {
        tuple(kept_probes(trim_episode(episode(EVIDENCE, instance=f"i{n}"), Trim(probes=2), 0)))
        for n in range(12)
    }

    assert len(by_seed) > 1
    assert len(by_instance) > 1


@pytest.mark.parametrize("seed", [0, 3, 11, 42])
def test_only_the_kept_probes_make_sources_needed(seed: int) -> None:
    # Probe k has evidence k and is asked after source k + 1 (k = 0 to 5).
    evidence = [[0], [1], [2], [3], [4], [5]]
    loaded = episode(evidence, [1, 2, 3, 4, 5, 6])
    (one,) = chosen_probes(seed, "inst-1", 6, 1)
    # Needed: one and one + 1, at most 6. Two more up to the limit of 4: the latest, 8 and 9.
    expected = [one, one + 1, 8, 9]

    found = trim_episode(loaded, Trim(probes=1, sources=4), seed)

    assert kept_probes(found) == [one]
    assert kept_sources(found) == expected
    assert found.source_map == {S[i]: f"data-{i}" for i in expected}


@pytest.mark.parametrize(
    "trim",
    [
        Trim(),
        Trim(probes=6, sources=10),
        Trim(probes=7, sources=11),
        Trim(instances=1),
    ],
    ids=["no limits", "at the limits", "under the limits", "instances only"],
)
def test_an_episode_within_the_limits_stays_as_it_is(trim: Trim) -> None:
    loaded = episode(EVIDENCE, AFTER)

    assert trim_episode(loaded, trim, 4) == loaded


def test_trimming_does_not_modify_the_input() -> None:
    loaded = episode(EVIDENCE, [1, 2, 3, 4, 5, 6])
    before = copy.deepcopy(loaded)

    found = trim_episode(loaded, Trim(probes=2, sources=3), 0)

    assert found != before
    assert loaded == before


# smoke_config

NAMES = [
    "longmemeval",
    "locomo",
    "memconflict",
    "beam",
    "evermembench",
    "hipporag",
    "triggerbench",
    "pmbench",
    "memtrack",
    "custom",
]
OPTIONS: dict[str, dict[str, Any]] = {
    "longmemeval": {"setting": "S", "n_per_type": 1},
    "locomo": {},
    "memconflict": {"personas": 2, "n_per_type": 1},
    "beam": {"tiers": ["100k"]},
    "evermembench": {"topics": ["01"], "n": 10},
    "hipporag": {"datasets": ["musique"], "n": 10},
    "triggerbench": {"n_per_dimension": 1},
    "pmbench": {},
    "memtrack": {"n": 1, "context_reset": "n_steps:4", "max_events": 12},
}
SUITES = ["augmentation", "commitments", "provenance"]


class Data:
    """A benchmark that can name its instances unless it is told to fail."""

    kind: Literal["qa", "env"] = "qa"

    def __init__(self, name: str) -> None:
        self.name = name
        self.count = 1
        self.error: Exception | None = None
        self.asked: list[tuple[Path, dict[str, Any], int]] = []
        self.needs: list[str] = []  # the paths that `files` names
        self.files_asked: list[dict[str, Any]] = []

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        self.files_asked.append(copy.deepcopy(opts))
        return [
            DataFile(url="https://data.invalid/x", sha256="0" * 64, path=path, licence="none")
            for path in self.needs
        ]

    def prepare(self, data_dir: Path) -> None:
        return None

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        self.asked.append((data_dir, copy.deepcopy(opts), seed))
        if self.error is not None:
            raise self.error
        return [
            InstanceRef(benchmark=self.name, instance_id=f"{self.name}-{n}")
            for n in range(self.count)
        ]

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        raise AssertionError("making a config loads no episode")


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Data]:
    """Fake benchmarks under the real names; `custom` is the real adapter."""
    monkeypatch.setattr(registry_module, "_adapters", {})
    made = {name: Data(name) for name in NAMES if name != "custom"}
    for adapter in made.values():
        register(adapter)
    register(Custom())
    return made


def freeze_suite(data_root: Path, suite: str, seed: int) -> None:
    instance = f"custom-{suite}-s{seed}-1"
    probe = Probe(
        probe_id=f"{instance}-p0",
        instance_id=instance,
        question="q?",
        gold_answers=["g"],
        answer_kind="short",
        category="single",
        trust_tags=[],
    )
    loaded = LoadedEpisode(
        episode=QAEpisode(instance=instance, sources=[], probes=[probe]), source_map={}
    )
    freeze(
        frozen_path(data_root, suite, seed),
        [loaded],
        suite=suite,
        version=get_suite(suite).version,
        seed=seed,
        model="writer-model",
        fallbacks=lambda: 0,
    )


AGENT = ModelEndpoint(base_url="http://agent.invalid/v1", model="agent-m", api_key_env="AGENT_K")
JUDGE = ModelEndpoint(base_url="http://judge.invalid/v1", model="judge-m", api_key_env="JUDGE_K")
GEN = ModelEndpoint(base_url="http://gen.invalid/v1", model="gen-m", api_key_env="GEN_K")


def test_the_options_are_those_stated_and_in_run_order() -> None:
    assert list(SMOKE_OPTIONS) == NAMES
    assert {name: SMOKE_OPTIONS[name] for name in OPTIONS} == OPTIONS


@pytest.mark.parametrize("seed", [0, 3])
def test_every_benchmark_with_data_is_used(
    fakes: dict[str, Data], tmp_path: Path, seed: int
) -> None:
    for suite in SUITES:
        freeze_suite(tmp_path, suite, seed)
    before = copy.deepcopy(SMOKE_OPTIONS)

    config, skipped = smoke_config(AGENT, JUDGE, GEN, tmp_path, seed=seed)

    assert skipped == {}
    assert list(config.benchmarks) == NAMES
    assert {name: config.benchmarks[name] for name in OPTIONS} == OPTIONS
    assert config.benchmarks["custom"]["suites"] == SUITES
    for name, adapter in fakes.items():
        assert adapter.asked, name
        for data_dir, opts, asked_seed in adapter.asked:
            assert (data_dir, opts, asked_seed) == (tmp_path / name, OPTIONS[name], seed)
    assert SMOKE_OPTIONS == before


@pytest.mark.parametrize("seed", [0, 41])
def test_the_config_is_a_small_run_of_the_folder_arms(
    fakes: dict[str, Data], tmp_path: Path, seed: int
) -> None:
    config, _ = smoke_config(AGENT, JUDGE, GEN, tmp_path, seed=seed)

    assert config.run_name == "smoke"
    assert config.arms == [
        FolderArm(type="folder", variant="raw"),
        FolderArm(type="folder", variant="curated"),
    ]
    assert (config.repeats, config.concurrency, config.seed) == (1, 1, seed)
    assert config.trim == SMOKE_TRIM
    assert config.tta is None
    assert config.judge_validation == JudgeValidation(n=5)
    assert config.models.agent == AGENT
    assert config.models.judge == JUDGE
    assert config.models.gen == GEN


def test_the_seed_is_zero_by_default(fakes: dict[str, Data], tmp_path: Path) -> None:
    config, _ = smoke_config(AGENT, None, None, tmp_path)

    assert config.seed == 0
    assert fakes["locomo"].asked[0][2] == 0


def test_without_a_judge_the_config_names_a_judge_that_is_never_set(
    fakes: dict[str, Data], tmp_path: Path
) -> None:
    config, _ = smoke_config(AGENT, None, None, tmp_path)

    assert config.models.judge == AGENT.model_copy(update={"model": "unset-judge"})
    assert config.models.gen is None


def test_benchmarks_that_cannot_name_instances_are_skipped_with_one_line(
    fakes: dict[str, Data], tmp_path: Path
) -> None:
    fakes["longmemeval"].error = FileNotFoundError("index is missing\nsecond line")
    fakes["beam"].error = ValueError("beam file is damaged\n  more detail\nand more")
    fakes["hipporag"].error = FileNotFoundError("no passages")
    fakes["memtrack"].count = 0

    config, skipped = smoke_config(AGENT, None, None, tmp_path)

    used = ["locomo", "memconflict", "evermembench", "triggerbench", "pmbench"]
    assert list(config.benchmarks) == used
    assert set(skipped) == {"longmemeval", "beam", "hipporag", "memtrack", "custom"}
    assert skipped["longmemeval"] == "index is missing"
    assert skipped["beam"] == "beam file is damaged"
    assert skipped["hipporag"] == "no passages"
    assert skipped["memtrack"] and "\n" not in skipped["memtrack"]
    assert "memh gen" in skipped["custom"] and "\n" not in skipped["custom"]


def test_custom_takes_the_suites_frozen_for_the_seed(
    fakes: dict[str, Data], tmp_path: Path
) -> None:
    freeze_suite(tmp_path, "provenance", 3)
    freeze_suite(tmp_path, "augmentation", 3)
    freeze_suite(tmp_path, "commitments", 4)

    for seed, suites in [(3, ["augmentation", "provenance"]), (4, ["commitments"])]:
        config, skipped = smoke_config(AGENT, None, None, tmp_path, seed=seed)

        assert config.benchmarks["custom"]["suites"] == suites
        assert "custom" not in skipped

    config, skipped = smoke_config(AGENT, None, None, tmp_path, seed=5)
    assert "custom" not in config.benchmarks
    assert "memh gen" in skipped["custom"]


def test_a_damaged_suite_file_skips_custom(fakes: dict[str, Data], tmp_path: Path) -> None:
    path = frozen_path(tmp_path, "provenance", 0)
    path.parent.mkdir(parents=True)
    path.write_text("not a header\n", encoding="utf-8")

    config, skipped = smoke_config(AGENT, None, None, tmp_path)

    assert "custom" not in config.benchmarks
    assert skipped["custom"] and "\n" not in skipped["custom"]


def test_the_choice_can_be_limited(fakes: dict[str, Data], tmp_path: Path) -> None:
    fakes["beam"].error = FileNotFoundError("no beam")

    config, skipped = smoke_config(
        AGENT, None, None, tmp_path, benchmarks=["memtrack", "beam", "locomo"]
    )

    # In the order of SMOKE_OPTIONS, whatever the order they were named in.
    assert list(config.benchmarks) == ["locomo", "memtrack"]
    assert skipped == {"beam": "no beam"}
    assert not fakes["longmemeval"].asked


@pytest.mark.parametrize("names", [["nope"], ["locomo", "nope"]])
def test_an_unknown_benchmark_names_the_known_ones(
    fakes: dict[str, Data], tmp_path: Path, names: list[str]
) -> None:
    with pytest.raises(ValueError) as info:
        smoke_config(AGENT, None, None, tmp_path, benchmarks=names)

    message = str(info.value)
    assert "nope" in message
    for known in NAMES:
        assert known in message


def test_nothing_left_is_an_error_with_every_reason(fakes: dict[str, Data], tmp_path: Path) -> None:
    for name, adapter in fakes.items():
        adapter.error = FileNotFoundError(f"reason-of-{name}")

    with pytest.raises(ValueError) as info:
        smoke_config(AGENT, None, None, tmp_path)

    message = str(info.value)
    for name in fakes:
        assert f"reason-of-{name}" in message
    assert "memh gen" in message


def test_the_real_adapters_without_data_leave_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="memh fetch-data"):
        smoke_config(AGENT, None, None, tmp_path, benchmarks=["longmemeval", "locomo"])


# A benchmark also needs the files that its adapter names.


def put(data_root: Path, benchmark: str, path: str) -> None:
    target = data_root / benchmark / path
    target.parent.mkdir(parents=True, exist_ok=True)
    # Not the content of the stated hash: only that the file is there counts.
    target.write_text("x", encoding="utf-8")


@pytest.mark.parametrize(
    ("benchmark", "needs", "missing"),
    [
        ("pmbench", ["week.json"], "week.json"),
        ("locomo", ["first.json", "nested/dir/second.json"], "nested/dir/second.json"),
        ("memtrack", ["first.zip", "second.zip"], "first.zip"),
    ],
)
def test_a_benchmark_with_a_missing_file_is_skipped_until_it_is_there(
    fakes: dict[str, Data], tmp_path: Path, benchmark: str, needs: list[str], missing: str
) -> None:
    fakes[benchmark].needs = needs
    for path in needs:
        if path != missing:
            put(tmp_path, benchmark, path)
    # Beside the benchmark's directory is not in it.
    (tmp_path / Path(missing).name).write_text("x", encoding="utf-8")

    config, skipped = smoke_config(AGENT, None, None, tmp_path)

    assert benchmark not in config.benchmarks
    reason = skipped[benchmark]
    assert missing in reason and "memh fetch-data" in reason
    assert "\n" not in reason
    assert set(skipped) == {benchmark, "custom"}

    put(tmp_path, benchmark, missing)
    config, skipped = smoke_config(AGENT, None, None, tmp_path)

    assert benchmark in config.benchmarks
    assert set(skipped) == {"custom"}


def test_the_files_are_asked_for_with_the_smoke_options(
    fakes: dict[str, Data], tmp_path: Path
) -> None:
    smoke_config(AGENT, None, None, tmp_path)

    for name, adapter in fakes.items():
        assert adapter.files_asked, name
        assert all(opts == OPTIONS[name] for opts in adapter.files_asked), name


def test_the_real_pmbench_is_skipped_without_its_data(tmp_path: Path) -> None:
    (released,) = registry_module.get_adapter("pmbench").files(OPTIONS["pmbench"])

    with pytest.raises(ValueError) as info:
        smoke_config(AGENT, None, None, tmp_path, benchmarks=["pmbench"])

    assert released.path in str(info.value)
    assert "memh fetch-data" in str(info.value)

    put(tmp_path, "pmbench", released.path)
    config, skipped = smoke_config(AGENT, None, None, tmp_path, benchmarks=["pmbench"])

    assert list(config.benchmarks) == ["pmbench"]
    assert skipped == {}


@pytest.mark.parametrize("role", ["judge", "gen"])
def test_the_agent_model_may_not_judge_or_generate(
    fakes: dict[str, Data], tmp_path: Path, role: str
) -> None:
    judge = AGENT if role == "judge" else JUDGE
    gen = AGENT if role == "gen" else GEN

    with pytest.raises(ValueError, match="must differ from models.agent.model"):
        smoke_config(AGENT, judge, gen, tmp_path)
