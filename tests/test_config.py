"""Tests for memh.config: run.yaml becomes a validated, frozen RunConfig."""

import json
import re
import shlex
import socket
from pathlib import Path
from typing import Any

import pytest
import yaml

from memh.config import (
    ConfigError,
    ExternalArm,
    FolderArm,
    Goalpost,
    Limits,
    ModelEndpoint,
    Models,
    NoneArm,
    RunConfig,
    SecondaryRule,
    TrustRule,
    TTAConfig,
    arm_name,
    load_config,
)

# A complete configuration, with `goalpost` written out in full.
FULL_EXAMPLE = """\
run_name: brain-vs-folder-2027-01
models:
  agent:  { base_url: http://localhost:11434/v1, model: qwen3-32b, api_key_env: NONE }
  judge:  { base_url: https://api.openai.com/v1, model: <pinned-later>,
            api_key_env: OPENAI_API_KEY }
  gen:    { base_url: https://api.openai.com/v1, model: gpt-5.4, api_key_env: OPENAI_API_KEY }
prices: ./prices.yaml
arms:
  - { type: folder, variant: raw }
  - { type: folder, variant: curated }
  - { type: external, name: brain, mcp: "stdio:brain-mem serve", control: http://localhost:7801 }
  - { type: none, benchmarks: [memtrack, pmbench] }
benchmarks:
  longmemeval: { setting: M, n_per_type: 20, also: [oracle] }
  locomo:      { protocols: [native, trust] }
  memconflict: {}
  memtrack:    {}
  pmbench:     { context_reset: day, n_scenarios: 20 }
  triggerbench: {}
  beam:        { tiers: [100k, 1m] }
  evermembench: { n: 200 }
  hipporag:    { datasets: [musique, 2wiki, hotpotqa], n: 300 }
  custom:      { suites: [provenance, commitments, augmentation] }
tta: { n_per_benchmark: 50, offsets_s: [0, 10, 60, 600] }
repeats: 3
concurrency: 4
seed: 1234
goalpost:
  baseline: best_folder_per_metric
  trust:
    metrics: [accuracy, false_statement_rate, contradiction_surfacing]
    rule: none_worse_and_one_better
  secondary:
    any_of: [agent_tokens_total_median, turns_median]
    rule: significantly_better
  alpha: 0.05
"""

TRUST_METRICS = ["accuracy", "false_statement_rate", "contradiction_surfacing"]
SECONDARY_METRICS = ["agent_tokens_total_median", "turns_median"]


@pytest.fixture
def cfg_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # A neutral directory name: tmp_path carries the test's name, which could show up in an
    # error message and satisfy a check for a key path by accident.
    return tmp_path_factory.mktemp("cfg")


def minimal() -> dict[str, Any]:
    """The smallest valid config: only the required keys."""
    return {
        "run_name": "r1",
        "models": {
            "agent": {"base_url": "http://agent/v1", "model": "agent-m"},
            "judge": {"base_url": "http://judge/v1", "model": "judge-m"},
        },
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {"locomo": {}},
    }


def full_goalpost() -> dict[str, Any]:
    return {
        "baseline": "best_folder_per_metric",
        "trust": {"metrics": list(TRUST_METRICS), "rule": "none_worse_and_one_better"},
        "secondary": {"any_of": list(SECONDARY_METRICS), "rule": "significantly_better"},
        "alpha": 0.05,
    }


def write_text(directory: Path, text: str) -> Path:
    path = directory / "run.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def load(directory: Path, data: dict[str, Any]) -> RunConfig:
    return load_config(write_text(directory, yaml.safe_dump(data, sort_keys=False)))


def error_of(directory: Path, data: dict[str, Any]) -> str:
    with pytest.raises(ConfigError) as info:
        load(directory, data)
    return str(info.value)


def set_at(data: dict[str, Any], dotted: str, value: Any) -> None:
    """Set data[a][b]... for a dotted path; numeric parts index lists."""
    *parents, last = dotted.split(".")
    node: Any = data
    for part in parents:
        node = node[int(part)] if isinstance(node, list) else node[part]
    node[last] = value


def delete_at(data: dict[str, Any], dotted: str) -> None:
    *parents, last = dotted.split(".")
    node: Any = data
    for part in parents:
        node = node[int(part)] if isinstance(node, list) else node[part]
    del node[last]


def rich() -> dict[str, Any]:
    """A valid config with every section present, so that any section can be broken."""
    data = minimal()
    data["models"]["gen"] = {"base_url": "http://gen/v1", "model": "gen-m"}
    data["arms"] = [
        {"type": "folder", "variant": "raw"},
        {"type": "external", "name": "brain", "mcp": "stdio:x", "control": "http://c"},
        {"type": "none"},
    ]
    data["tta"] = {}
    data["goalpost"] = full_goalpost()
    data["limits"] = {}
    return data


def names_path(message: str, dotted: str) -> bool:
    """True if *message* names the path, as `arms.0.x` or `arms[0].x`."""
    bracketed = dotted
    for index in range(10):
        bracketed = bracketed.replace(f".{index}.", f"[{index}].")
        if bracketed.endswith(f".{index}"):
            bracketed = f"{bracketed.removesuffix(f'.{index}')}[{index}]"
    return dotted in message or bracketed in message


# Loading


def test_spec_example_loads(cfg_dir: Path) -> None:
    (cfg_dir / "prices.yaml").write_text("{}\n", encoding="utf-8")
    config = load_config(write_text(cfg_dir, FULL_EXAMPLE))

    assert isinstance(config, RunConfig)
    assert config.run_name == "brain-vs-folder-2027-01"

    agent, judge, gen = config.models.agent, config.models.judge, config.models.gen
    assert (agent.base_url, agent.model, agent.api_key_env) == (
        "http://localhost:11434/v1",
        "qwen3-32b",
        "NONE",
    )
    assert (judge.base_url, judge.model, judge.api_key_env) == (
        "https://api.openai.com/v1",
        "<pinned-later>",
        "OPENAI_API_KEY",
    )
    assert gen is not None
    assert (gen.model, gen.api_key_env) == ("gpt-5.4", "OPENAI_API_KEY")

    assert config.prices is not None
    assert config.prices.resolve() == (cfg_dir / "prices.yaml").resolve()

    raw, curated, brain, none = config.arms
    assert isinstance(raw, FolderArm) and raw.variant == "raw"
    assert isinstance(curated, FolderArm) and curated.variant == "curated"
    assert isinstance(brain, ExternalArm)
    assert (brain.name, brain.mcp, brain.control) == (
        "brain",
        "stdio:brain-mem serve",
        "http://localhost:7801",
    )
    assert isinstance(none, NoneArm) and none.benchmarks == ["memtrack", "pmbench"]
    assert [arm_name(a) for a in config.arms] == ["folder-raw", "folder-curated", "brain", "none"]

    assert config.benchmarks == {
        "longmemeval": {"setting": "M", "n_per_type": 20, "also": ["oracle"]},
        "locomo": {"protocols": ["native", "trust"]},
        "memconflict": {},
        "memtrack": {},
        "pmbench": {"context_reset": "day", "n_scenarios": 20},
        "triggerbench": {},
        "beam": {"tiers": ["100k", "1m"]},
        "evermembench": {"n": 200},
        "hipporag": {"datasets": ["musique", "2wiki", "hotpotqa"], "n": 300},
        "custom": {"suites": ["provenance", "commitments", "augmentation"]},
    }
    assert config.tta is not None
    assert (config.tta.n_per_benchmark, config.tta.offsets_s) == (50, [0, 10, 60, 600])
    assert (config.repeats, config.concurrency, config.seed) == (3, 4, 1234)
    assert config.goalpost.alpha == 0.05


def test_defaults_match_spec(cfg_dir: Path) -> None:
    config = load(cfg_dir, minimal())

    assert config.run_name == "r1"
    assert config.models.gen is None
    assert config.models.agent.api_key_env == "NONE"
    assert config.models.agent.temperature == 0.0
    assert config.models.judge.api_key_env == "NONE"
    assert config.models.judge.temperature == 0.0
    assert config.prices is None
    assert config.tta is None
    assert config.repeats == 3
    assert config.concurrency == 4
    assert config.seed == 0
    assert config.keep_snapshots is False

    arm = config.arms[0]
    assert isinstance(arm, FolderArm)
    assert arm.semantic_search is False
    assert arm.benchmarks is None

    goalpost = config.goalpost
    assert goalpost.baseline == "best_folder_per_metric"
    assert goalpost.trust.metrics == TRUST_METRICS
    assert goalpost.trust.rule == "none_worse_and_one_better"
    assert goalpost.secondary.any_of == SECONDARY_METRICS
    assert goalpost.secondary.rule == "significantly_better"
    assert goalpost.alpha == 0.05

    limits = config.limits
    assert limits.max_steps_internalize == 8
    assert limits.max_steps_answer == 12
    assert limits.max_tokens_answer is None
    assert limits.max_tokens_reply == 4000
    assert limits.quiesce_timeout_s == 600


def test_class_defaults() -> None:
    tta = TTAConfig()
    assert (tta.n_per_benchmark, tta.offsets_s) == (50, [0, 10, 60, 600])
    limits = Limits()
    assert (limits.max_steps_internalize, limits.max_steps_answer) == (8, 12)
    assert (limits.max_tokens_answer, limits.quiesce_timeout_s) == (None, 600)
    goalpost = Goalpost(
        baseline="best_folder_per_metric",
        trust=TrustRule(metrics=["accuracy"], rule="none_worse_and_one_better"),
        secondary=SecondaryRule(any_of=["turns_median"], rule="significantly_better"),
    )
    assert goalpost.alpha == 0.05


def test_judging_is_after_unless_it_says_during(cfg_dir: Path) -> None:
    assert load(cfg_dir, minimal()).judging == "after"
    for judging in ("during", "after"):
        assert load(cfg_dir, minimal() | {"judging": judging}).judging == judging

    # "off" is what the events say with --no-judge; it is no setting.
    for bad in ("off", "During", "", None, True):
        assert names_path(error_of(cfg_dir, minimal() | {"judging": bad}), "judging"), bad

    # A stored configuration of an older run has no such field.
    stored = load(cfg_dir, minimal() | {"judging": "during"}).model_dump(mode="json")
    del stored["judging"]
    assert RunConfig.model_validate_json(json.dumps(stored)).judging == "after"


def test_explicit_values_override_defaults(cfg_dir: Path) -> None:
    data = minimal()
    data["run_name"] = "other"
    data["models"]["agent"].update(api_key_env="AGENT_KEY", temperature=0.7)
    data["arms"] = [
        {"type": "folder", "variant": "curated+raw", "semantic_search": True},
        {"type": "none", "benchmarks": ["beam"]},
    ]
    data["benchmarks"] = {"locomo": {"anything": {"nested": [1, 2]}}, "beam": {"tiers": ["1m"]}}
    data["tta"] = {"n_per_benchmark": 7, "offsets_s": [5, 30]}
    data.update(repeats=5, concurrency=9, seed=42, keep_snapshots=True)
    data["goalpost"] = {
        "baseline": "best_folder_per_metric",
        "trust": {"metrics": ["accuracy"], "rule": "none_worse_and_one_better"},
        "secondary": {"any_of": ["turns_median"], "rule": "significantly_better"},
        "alpha": 0.1,
    }
    data["limits"] = {
        "max_steps_internalize": 3,
        "max_steps_answer": 4,
        "max_tokens_answer": 900,
        "max_tokens_reply": None,
        "quiesce_timeout_s": 1.5,
    }
    config = load(cfg_dir, data)

    assert config.run_name == "other"
    assert config.models.agent.api_key_env == "AGENT_KEY"
    assert config.models.agent.temperature == 0.7
    first, second = config.arms
    assert isinstance(first, FolderArm)
    assert (first.variant, first.semantic_search) == ("curated+raw", True)
    assert second.benchmarks == ["beam"]
    assert config.benchmarks == {
        "locomo": {"anything": {"nested": [1, 2]}},
        "beam": {"tiers": ["1m"]},
    }
    assert config.tta is not None
    assert (config.tta.n_per_benchmark, config.tta.offsets_s) == (7, [5, 30])
    assert (config.repeats, config.concurrency, config.seed) == (5, 9, 42)
    assert config.keep_snapshots is True
    assert config.goalpost.trust.metrics == ["accuracy"]
    assert config.goalpost.secondary.any_of == ["turns_median"]
    assert config.goalpost.alpha == 0.1
    assert config.limits.max_steps_internalize == 3
    assert config.limits.max_steps_answer == 4
    assert config.limits.max_tokens_answer == 900
    assert config.limits.max_tokens_reply is None
    assert config.limits.quiesce_timeout_s == 1.5


def test_partial_sections_keep_other_defaults(cfg_dir: Path) -> None:
    data = minimal()
    data["tta"] = {}
    data["limits"] = {"max_steps_answer": 20}
    config = load(cfg_dir, data)

    assert config.tta is not None
    assert (config.tta.n_per_benchmark, config.tta.offsets_s) == (50, [0, 10, 60, 600])
    assert config.limits.max_steps_answer == 20
    assert config.limits.max_steps_internalize == 8
    assert config.limits.quiesce_timeout_s == 600


# prices


def test_prices_relative_to_run_yaml_not_cwd(
    cfg_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = cfg_dir / "runs" / "a"
    elsewhere = cfg_dir / "elsewhere"
    shared = cfg_dir / "runs" / "shared"
    for directory in (run_dir, elsewhere, shared):
        directory.mkdir(parents=True)
    (shared / "p.yaml").write_text("{}\n", encoding="utf-8")
    data = minimal()
    data["prices"] = "../shared/p.yaml"
    path = write_text(run_dir, yaml.safe_dump(data))

    monkeypatch.chdir(elsewhere)
    config = load_config(path)
    assert config.prices is not None
    assert config.prices.resolve() == (shared / "p.yaml").resolve()


def test_prices_with_relative_config_path(cfg_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = cfg_dir / "sub"
    run_dir.mkdir()
    (run_dir / "costs.yaml").write_text("{}\n", encoding="utf-8")
    data = minimal()
    data["prices"] = "costs.yaml"
    write_text(run_dir, yaml.safe_dump(data))

    monkeypatch.chdir(cfg_dir)
    config = load_config(Path("sub/run.yaml"))
    assert config.prices is not None
    assert config.prices.resolve() == (run_dir / "costs.yaml").resolve()


def test_absolute_prices_is_kept(cfg_dir: Path) -> None:
    other = cfg_dir / "other"
    run_dir = cfg_dir / "run"
    other.mkdir()
    run_dir.mkdir()
    (other / "p.yaml").write_text("{}\n", encoding="utf-8")
    data = minimal()
    data["prices"] = str(other / "p.yaml")
    config = load(run_dir, data)
    assert config.prices is not None
    assert config.prices.resolve() == (other / "p.yaml").resolve()


# Unreadable input


@pytest.mark.parametrize(
    "text",
    [
        "run_name: [unclosed\n",
        "a: b: c\n",
        "run_name: r\n\tmodels: {}\n",
        "",
        "# only a comment\n",
        "- run_name: r\n- seed: 1\n",
        "just a string\n",
        "42\n",
    ],
    ids=["bracket", "colons", "tab", "empty", "comment", "list", "string", "int"],
)
def test_bad_yaml_or_non_mapping(cfg_dir: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_config(write_text(cfg_dir, text))


def test_missing_file(cfg_dir: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(cfg_dir / "nope.yaml")


def test_path_is_a_directory(cfg_dir: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(cfg_dir)


def test_undecodable_file(cfg_dir: Path) -> None:
    path = cfg_dir / "run.yaml"
    path.write_bytes(b"run_name: \xff\xfe\xfa\n")
    with pytest.raises(ConfigError):
        load_config(path)


def test_config_error_is_value_error() -> None:
    assert issubclass(ConfigError, ValueError)


# Unknown keys, bad values and missing keys name their dotted path


def test_rich_config_is_valid(cfg_dir: Path) -> None:
    config = load(cfg_dir, rich())
    assert [arm_name(a) for a in config.arms] == ["folder-raw", "brain", "none"]


@pytest.mark.parametrize(
    "path",
    [
        "concurency",
        "models.critic",
        "models.agent.modle",
        "models.agent.api_key",
        "models.judge.top_p",
        "models.gen.max_tokens",
        "arms.0.variantt",
        "arms.0.mcp",
        "arms.1.semantic_search",
        "arms.1.variant",
        "arms.2.name",
        "tta.offsets",
        "goalpost.aplha",
        "goalpost.trust.metric",
        "goalpost.secondary.all_of",
        "limits.max_steps",
    ],
)
def test_unknown_key_names_its_path(cfg_dir: Path, path: str) -> None:
    data = rich()
    set_at(data, path, "1")
    message = error_of(cfg_dir, data)
    assert names_path(message, path), message


def test_misspelled_key_reports_both_paths(cfg_dir: Path) -> None:
    data = minimal()
    data["models"]["agent"]["modle"] = data["models"]["agent"].pop("model")
    message = error_of(cfg_dir, data)
    assert "models.agent.modle" in message
    assert "models.agent.model" in message


def test_every_bad_key_is_named(cfg_dir: Path) -> None:
    data = rich()
    set_at(data, "models.judge.tempature", 1)
    set_at(data, "limits.max_step_answer", 1)
    set_at(data, "arms.1.contrl", "x")
    message = error_of(cfg_dir, data)
    assert "models.judge.tempature" in message
    assert "limits.max_step_answer" in message
    assert names_path(message, "arms.1.contrl"), message


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("models.agent.temperature", "hot"),
        ("models.judge.base_url", ["a"]),
        ("arms.0.variant", "cooked"),
        ("arms.0.benchmarks", "locomo"),
        ("tta.n_per_benchmark", "lots"),
        ("tta.offsets_s", "soon"),
        ("benchmarks.locomo", 5),
        ("repeats", "many"),
        ("concurrency", [1]),
        ("seed", "abc"),
        ("goalpost.baseline", "folder_raw"),
        ("goalpost.trust.rule", "all_better"),
        ("goalpost.secondary.rule", "none_worse_and_one_better"),
        ("goalpost.alpha", "small"),
        ("limits.max_steps_answer", "twelve"),
    ],
)
def test_bad_value_names_its_path(cfg_dir: Path, path: str, value: Any) -> None:
    data = rich()
    set_at(data, path, value)
    message = error_of(cfg_dir, data)
    assert names_path(message, path), message


@pytest.mark.parametrize(
    "path",
    [
        "run_name",
        "models",
        "arms",
        "benchmarks",
        "models.agent",
        "models.judge",
        "models.agent.base_url",
        "models.judge.model",
        "arms.0.variant",
        "arms.1.name",
        "arms.1.mcp",
        "arms.1.control",
    ],
)
def test_missing_required_key_names_its_path(cfg_dir: Path, path: str) -> None:
    data = rich()
    delete_at(data, path)
    message = error_of(cfg_dir, data)
    assert names_path(message, path), message


@pytest.mark.parametrize("arm", [{"type": "magic"}, {"variant": "raw"}, "folder-raw"])
def test_unrecognised_arm(cfg_dir: Path, arm: Any) -> None:
    data = minimal()
    data["arms"] = [arm]
    message = error_of(cfg_dir, data)
    assert names_path(message, "arms.0"), message


# Arms and benchmarks


@pytest.mark.parametrize(
    "arms",
    [
        [{"type": "folder", "variant": "raw"}, {"type": "folder", "variant": "raw"}],
        [
            {"type": "folder", "variant": "curated", "benchmarks": ["locomo"]},
            {"type": "folder", "variant": "curated", "benchmarks": ["beam"]},
        ],
        [
            {"type": "folder", "variant": "raw", "semantic_search": True},
            {"type": "folder", "variant": "curated"},
            {"type": "folder", "variant": "raw", "semantic_search": True},
        ],
        [{"type": "none"}, {"type": "none"}],
        [
            {"type": "external", "name": "brain", "mcp": "stdio:a", "control": "http://a"},
            {"type": "external", "name": "brain", "mcp": "stdio:b", "control": "http://b"},
        ],
        [
            {"type": "folder", "variant": "raw"},
            {"type": "external", "name": "folder-raw", "mcp": "stdio:a", "control": "http://a"},
        ],
        [
            {"type": "external", "name": "none", "mcp": "stdio:a", "control": "http://a"},
            {"type": "none"},
        ],
    ],
    ids=["raw", "curated", "semantic", "none", "external", "ext-vs-folder", "ext-vs-none"],
)
def test_duplicate_arm_names(cfg_dir: Path, arms: list[dict[str, Any]]) -> None:
    data = minimal()
    data["benchmarks"] = {"locomo": {}, "beam": {}}
    data["arms"] = arms
    with pytest.raises(ConfigError):
        load(cfg_dir, data)


def test_all_distinct_arm_names_load(cfg_dir: Path) -> None:
    data = minimal()
    data["arms"] = [
        {"type": "folder", "variant": variant, "semantic_search": semantic}
        for variant in ("raw", "curated", "curated+raw")
        for semantic in (False, True)
    ]
    data["arms"] += [
        {"type": "external", "name": name, "mcp": "stdio:x", "control": "http://c"}
        for name in ("alpha", "brain")
    ]
    config = load(cfg_dir, data)
    assert [arm_name(a) for a in config.arms] == [
        "folder-raw",
        "folder-raw+semantic",
        "folder-curated",
        "folder-curated+semantic",
        "folder-curated+raw",
        "folder-curated+raw+semantic",
        "alpha",
        "brain",
    ]


@pytest.mark.parametrize(("key", "value"), [("arms", []), ("benchmarks", {})])
def test_empty_arms_or_benchmarks(cfg_dir: Path, key: str, value: Any) -> None:
    data = minimal()
    data[key] = value
    with pytest.raises(ConfigError):
        load(cfg_dir, data)


@pytest.mark.parametrize(
    "arm",
    [
        {"type": "folder", "variant": "raw", "benchmarks": ["beam"]},
        {"type": "none", "benchmarks": ["locomo", "pmbench"]},
        {
            "type": "external",
            "name": "brain",
            "mcp": "stdio:x",
            "control": "http://c",
            "benchmarks": ["LoCoMo"],
        },
    ],
    ids=["folder", "none", "external"],
)
def test_arm_names_unconfigured_benchmark(cfg_dir: Path, arm: dict[str, Any]) -> None:
    data = minimal()
    data["arms"] = [arm]
    with pytest.raises(ConfigError):
        load(cfg_dir, data)


def test_arm_may_restrict_to_configured_benchmarks(cfg_dir: Path) -> None:
    data = minimal()
    data["benchmarks"] = {"locomo": {}, "beam": {}, "pmbench": {}}
    data["arms"] = [
        {"type": "folder", "variant": "raw", "benchmarks": ["pmbench", "locomo"]},
        {
            "type": "external",
            "name": "brain",
            "mcp": "stdio:x",
            "control": "http://c",
            "benchmarks": ["beam"],
        },
    ]
    config = load(cfg_dir, data)
    assert [a.benchmarks for a in config.arms] == [["pmbench", "locomo"], ["beam"]]


# Ranges


@pytest.mark.parametrize("key", ["repeats", "concurrency"])
@pytest.mark.parametrize("value", [0, -1, -10])
def test_counts_below_one(cfg_dir: Path, key: str, value: int) -> None:
    data = minimal()
    data[key] = value
    assert key in error_of(cfg_dir, data)


@pytest.mark.parametrize("key", ["repeats", "concurrency"])
def test_count_of_one_is_allowed(cfg_dir: Path, key: str) -> None:
    data = minimal()
    data[key] = 1
    assert getattr(load(cfg_dir, data), key) == 1


@pytest.mark.parametrize("alpha", [0, 1, -0.05, 1.5])
def test_alpha_out_of_range(cfg_dir: Path, alpha: float) -> None:
    data = minimal()
    data["goalpost"] = full_goalpost() | {"alpha": alpha}
    assert "goalpost.alpha" in error_of(cfg_dir, data)


@pytest.mark.parametrize("alpha", [0.001, 0.5, 0.999])
def test_alpha_inside_range(cfg_dir: Path, alpha: float) -> None:
    data = minimal()
    data["goalpost"] = full_goalpost() | {"alpha": alpha}
    assert load(cfg_dir, data).goalpost.alpha == alpha


@pytest.mark.parametrize(
    "offsets",
    [[], [-1], [-5, 0, 10], [0, 0], [0, 10, 10, 60], [10, 5], [0, 60, 10, 600]],
)
def test_bad_offsets(cfg_dir: Path, offsets: list[int]) -> None:
    data = minimal()
    data["tta"] = {"offsets_s": offsets}
    assert "tta.offsets_s" in error_of(cfg_dir, data)


@pytest.mark.parametrize("offsets", [[0], [7], [1, 2, 3], [30, 3600]])
def test_good_offsets(cfg_dir: Path, offsets: list[int]) -> None:
    data = minimal()
    data["tta"] = {"offsets_s": offsets}
    config = load(cfg_dir, data)
    assert config.tta is not None
    assert config.tta.offsets_s == offsets


# Judge and gen must differ from the agent unless every benchmark is native-only


def shared_model(roles: tuple[str, ...], benchmarks: dict[str, Any]) -> dict[str, Any]:
    data = minimal()
    data["models"]["gen"] = {"base_url": "http://gen/v1", "model": "gen-m"}
    for role in roles:
        # A different endpoint does not matter: the rule compares model names.
        data["models"][role]["model"] = "agent-m"
    data["benchmarks"] = benchmarks
    return data


ROLE_SETS = [("judge",), ("gen",), ("judge", "gen")]


@pytest.mark.parametrize("roles", ROLE_SETS, ids=["judge", "gen", "both"])
@pytest.mark.parametrize(
    "benchmarks",
    [
        {"locomo": {}},
        {"locomo": {"protocol": "trust"}},
        {"locomo": {"protocols": ["trust"]}},
        {"locomo": {"protocols": ["native", "trust"]}},
        {"locomo": {"protocols": ["trust", "native"]}},
        {"locomo": {"protocol": "native"}, "beam": {}},
        {"beam": {"n": 3}, "locomo": {"protocols": ["native"]}},
        {"locomo": {"protocol": "native"}, "beam": {"protocol": "trust"}},
    ],
    ids=[
        "default",
        "trust",
        "trust-list",
        "native-trust",
        "trust-native",
        "one-default-last",
        "one-default-first",
        "one-trust",
    ],
)
def test_shared_model_rejected(
    cfg_dir: Path, roles: tuple[str, ...], benchmarks: dict[str, Any]
) -> None:
    with pytest.raises(ConfigError):
        load(cfg_dir, shared_model(roles, benchmarks))


@pytest.mark.parametrize("roles", ROLE_SETS, ids=["judge", "gen", "both"])
@pytest.mark.parametrize(
    "benchmarks",
    [
        {"locomo": {"protocol": "native"}},
        {"locomo": {"protocols": ["native"]}},
        {"locomo": {"protocol": "native"}, "beam": {"protocols": ["native"], "n": 3}},
    ],
    ids=["protocol", "protocols", "mixed-forms"],
)
def test_shared_model_allowed_when_all_native(
    cfg_dir: Path, roles: tuple[str, ...], benchmarks: dict[str, Any]
) -> None:
    config = load(cfg_dir, shared_model(roles, benchmarks))
    assert config.benchmarks == benchmarks
    for role in roles:
        assert getattr(config.models, role).model == "agent-m"


def test_judge_and_gen_may_share_a_model(cfg_dir: Path) -> None:
    data = minimal()
    data["models"]["gen"] = {"base_url": "http://judge/v1", "model": "judge-m"}
    config = load(cfg_dir, data)
    assert config.models.gen is not None
    assert config.models.gen.model == config.models.judge.model == "judge-m"


# API keys


def test_api_key_value_is_not_kept(cfg_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMH_TEST_KEY", "sk-secret-value-123")
    data = minimal()
    data["models"]["agent"]["api_key_env"] = "MEMH_TEST_KEY"
    config = load(cfg_dir, data)
    assert config.models.agent.api_key_env == "MEMH_TEST_KEY"
    assert "sk-secret-value-123" not in repr(config)
    assert "sk-secret-value-123" not in config.model_dump_json()


def test_unset_api_key_variable_loads(cfg_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMH_UNSET_KEY", raising=False)
    data = minimal()
    data["models"]["judge"]["api_key_env"] = "MEMH_UNSET_KEY"
    assert load(cfg_dir, data).models.judge.api_key_env == "MEMH_UNSET_KEY"


# Frozen, no unknown fields


@pytest.mark.parametrize(
    ("target", "attribute"),
    [
        ("", "seed"),
        ("models", "judge"),
        ("models.agent", "model"),
        ("arms.0", "variant"),
        ("arms.1", "name"),
        ("arms.2", "benchmarks"),
        ("tta", "n_per_benchmark"),
        ("goalpost", "alpha"),
        ("goalpost.trust", "metrics"),
        ("goalpost.secondary", "any_of"),
        ("limits", "max_steps_answer"),
    ],
)
def test_models_are_frozen(cfg_dir: Path, target: str, attribute: str) -> None:
    node: Any = load(cfg_dir, rich())
    for part in filter(None, target.split(".")):
        node = node[int(part)] if part.isdigit() else getattr(node, part)
    before = getattr(node, attribute)
    with pytest.raises((ValueError, TypeError, AttributeError)):
        setattr(node, attribute, before)


ENDPOINT = {"base_url": "http://x/v1", "model": "m"}


@pytest.mark.parametrize(
    ("cls", "fields"),
    [
        (ModelEndpoint, ENDPOINT),
        (Models, {"agent": ENDPOINT, "judge": ENDPOINT}),
        (FolderArm, {"type": "folder", "variant": "raw"}),
        (ExternalArm, {"type": "external", "name": "n", "mcp": "stdio:m", "control": "http://c"}),
        (NoneArm, {"type": "none"}),
        (TTAConfig, {}),
        (TrustRule, {"metrics": ["accuracy"], "rule": "none_worse_and_one_better"}),
        (SecondaryRule, {"any_of": ["turns_median"], "rule": "significantly_better"}),
        (Goalpost, full_goalpost()),
        (Limits, {}),
        (
            RunConfig,
            {
                "run_name": "r",
                "models": {"agent": ENDPOINT, "judge": ENDPOINT | {"model": "j"}},
                "arms": [{"type": "none"}],
                "benchmarks": {"locomo": {}},
            },
        ),
    ],
)
def test_models_reject_unknown_fields(cls: type, fields: dict[str, Any]) -> None:
    cls(**fields)
    with pytest.raises(ValueError):
        cls(**fields, surprise=1)


# arm_name


@pytest.mark.parametrize(
    ("variant", "semantic", "expected"),
    [
        ("raw", False, "folder-raw"),
        ("curated", False, "folder-curated"),
        ("curated+raw", False, "folder-curated+raw"),
        ("raw", True, "folder-raw+semantic"),
        ("curated", True, "folder-curated+semantic"),
        ("curated+raw", True, "folder-curated+raw+semantic"),
    ],
)
def test_folder_arm_name(variant: Any, semantic: bool, expected: str) -> None:
    arm = FolderArm(type="folder", variant=variant, semantic_search=semantic)
    assert arm_name(arm) == expected


@pytest.mark.parametrize("name", ["brain", "mem-zero"])
def test_external_arm_name(name: str) -> None:
    arm = ExternalArm(type="external", name=name, mcp="stdio:x", control="http://c")
    assert arm_name(arm) == name


def test_none_arm_name() -> None:
    assert arm_name(NoneArm(type="none")) == "none"
    assert arm_name(NoneArm(type="none", benchmarks=["memtrack"])) == "none"


# External arm names are safe to use as a directory name


def external(name: str, **more: Any) -> dict[str, Any]:
    return {"type": "external", "name": name, "mcp": "stdio:x", "control": "http://c"} | more


@pytest.mark.parametrize(
    ("good", "bad"),
    [
        ("a", ""),
        ("v1.2", "."),
        ("a..b", ".."),
        ("a.", ".hidden"),
        ("A-", "-a"),
        ("7_", "_a"),
        ("x" * 64, "x" * 65),
        ("Mem-0.9_b", "../escape"),
        ("a-b", "a/b"),
        ("a_b", "a\\b"),
        ("ab", "a b"),
        ("a.b", "a+b"),
        ("abc", "a:b"),
        ("mem", "mem\n"),
        ("Z9", " Z9"),
        ("me", "m\u00e9"),
        ("m2", "m\u00b2"),
    ],
)
def test_external_arm_name_must_be_safe(cfg_dir: Path, good: str, bad: str) -> None:
    data = minimal()
    data["arms"].append(external(good))
    assert arm_name(load(cfg_dir, data).arms[1]) == good

    data["arms"][1]["name"] = bad
    message = error_of(cfg_dir, data)
    assert names_path(message, "arms.1"), message
    assert not names_path(message, "arms.0"), message


def test_every_unsafe_arm_name_is_reported(cfg_dir: Path) -> None:
    data = minimal()
    data["arms"] += [external("a/b"), external("fine"), external("..")]
    message = error_of(cfg_dir, data)
    assert names_path(message, "arms.1"), message
    assert names_path(message, "arms.3"), message
    assert not names_path(message, "arms.2"), message


# No two arms share a snapshot directory


def raw_folder(variant: str = "raw", semantic: bool = False) -> dict[str, Any]:
    return {"type": "folder", "variant": variant, "semantic_search": semantic}


@pytest.mark.parametrize(
    ("first", "second", "names"),
    [
        (external("Zorvex"), external("zORVEX"), ("Zorvex", "zORVEX")),
        (
            external("Mem", benchmarks=["locomo"]),
            external("mem", benchmarks=["beam"]),
            ("Mem", "mem"),
        ),
        (
            raw_folder("curated+raw"),
            external("folder-curated_raw"),
            ("folder-curated+raw", "folder-curated_raw"),
        ),
        (
            external("Folder-Curated_RAW"),
            raw_folder("curated+raw"),
            ("Folder-Curated_RAW", "folder-curated+raw"),
        ),
        (
            raw_folder("raw", semantic=True),
            external("folder-raw_semantic"),
            ("folder-raw+semantic", "folder-raw_semantic"),
        ),
        (
            raw_folder("curated+raw", semantic=True),
            external("folder-curated_raw_semantic"),
            ("folder-curated+raw+semantic", "folder-curated_raw_semantic"),
        ),
        (raw_folder("curated"), external("FOLDER-curated"), ("folder-curated", "FOLDER-curated")),
        ({"type": "none"}, external("None"), ("none", "None")),
    ],
    ids=[
        "case",
        "case-other-benchmarks",
        "plus",
        "plus-and-case",
        "semantic",
        "both-plus",
        "folder-case",
        "none-case",
    ],
)
def test_arms_may_not_share_a_snapshot_directory(
    cfg_dir: Path,
    first: dict[str, Any],
    second: dict[str, Any],
    names: tuple[str, str],
) -> None:
    data = minimal()
    data["benchmarks"] = {"locomo": {}, "beam": {}}
    # The clashing arms are the second and the fourth.
    data["arms"] = [external("alpha"), first, external("omega"), second]
    message = error_of(cfg_dir, data)
    assert names_path(message, "arms.3"), message
    for name in names:
        assert name in message, message


def test_exact_duplicates_keep_their_message_beside_a_clash(cfg_dir: Path) -> None:
    data = minimal()
    data["arms"] = [external("Brain"), external("zed"), external("zed"), external("brain")]
    message = error_of(cfg_dir, data)
    assert "arms.2: duplicate arm name 'zed'" in message
    assert names_path(message, "arms.3"), message
    assert "Brain" in message and "brain" in message


@pytest.mark.parametrize("first_index", [10, 11, 104])
def test_clash_names_a_late_first_arm(cfg_dir: Path, first_index: int) -> None:
    first, second = "Quillon-Store_7", "quillon-store_7"
    data = minimal()
    data["arms"] = [external(f"filler{number}") for number in range(first_index)]
    data["arms"] += [external(first), external("between"), external(second)]

    message = error_of(cfg_dir, data)

    assert re.search(rf"arms\.{first_index + 2}(?!\d)", message), message
    assert re.search(rf"arms\.{first_index}(?!\d)", message), message
    assert first in message and second in message, message
    # no piece of the index is left stuck to the name
    assert f":{first}" not in message, message


@pytest.mark.parametrize(
    ("arm", "name", "other"),
    [(external("Zed-9"), "Zed-9", "zED-9"), ({"type": "none"}, "none", "None")],
    ids=["external", "none"],
)
def test_exactly_equal_names_give_only_the_present_message(
    cfg_dir: Path, arm: dict[str, Any], name: str, other: str
) -> None:
    data = minimal()
    # arms.3 repeats arms.1 exactly; arms.4 differs from both only by case
    data["arms"] = [external("alpha"), arm, external("omega"), dict(arm), external(other)]

    message = error_of(cfg_dir, data)

    # the real clash is reported, against the first arm of that name
    assert re.search(r"arms\.4(?!\d)", message), message
    assert re.search(r"arms\.1(?!\d)", message), message
    assert other in message, message
    assert message.count(name) >= 2, message  # in the duplicate and in the clash message
    # the exact duplicate gets the present message and nothing about a shared directory:
    # arms.3 is mentioned once, and arms.1 only by the clash of arms.4
    assert f"arms.3: duplicate arm name '{name}'" in message
    assert message.count("arms.3") == 1, message
    assert message.count("arms.1") == 1, message


@pytest.mark.parametrize("unknown", [False, True], ids=["plain", "unconfigured benchmark"])
@pytest.mark.parametrize(("name", "other"), [("zed", "Zed"), ("Quill", "quILL")])
def test_exact_duplicate_of_a_clashing_arm(
    cfg_dir: Path, name: str, other: str, unknown: bool
) -> None:
    data = minimal()
    # arms.2 clashes with arms.1 by case, and arms.3 repeats arms.2 exactly
    extra: dict[str, Any] = {"benchmarks": ["beam"]} if unknown else {}
    data["arms"] = [external("alpha"), external(other), external(name), external(name, **extra)]

    message = error_of(cfg_dir, data)

    assert re.search(r"arms\.2(?!\d)", message), message
    assert re.search(r"arms\.1(?!\d)", message), message
    assert name in message and other in message, message
    # the third arm of the three gets the duplicate message and nothing about a shared directory
    assert f"arms.3: duplicate arm name '{name}'" in message
    assert message.count("arms.1") == 1, message
    # but it is still checked for its benchmarks
    if unknown:
        assert names_path(message, "arms.3.benchmarks"), message
        assert "beam" in message, message
    assert message.count("arms.3") == (2 if unknown else 1), message


def test_names_with_distinct_directories_load(cfg_dir: Path) -> None:
    names = ["a.b", "a_b", "a-b", "ab", "folder-curated.raw", "folder-raw-semantic", "none_"]
    data = minimal()
    data["arms"] = [raw_folder("curated+raw"), raw_folder("raw", semantic=True), {"type": "none"}]
    data["arms"] += [external(name) for name in names]
    config = load(cfg_dir, data)
    assert [arm_name(a) for a in config.arms][3:] == names

    data["arms"].append(external("A_B"))  # now one of them clashes
    message = error_of(cfg_dir, data)
    assert names_path(message, "arms.10"), message


# context_reset


def test_context_reset_defaults_to_one_conversation_per_session(cfg_dir: Path) -> None:
    assert load(cfg_dir, minimal()).context_reset == "session"


@pytest.mark.parametrize(
    "value", ["session", "none", "n_sources:1", "n_sources:3", "n_sources:250"]
)
def test_context_reset_values(cfg_dir: Path, value: str) -> None:
    assert load(cfg_dir, minimal() | {"context_reset": value}).context_reset == value


def test_context_reset_none_may_be_written_plainly(cfg_dir: Path) -> None:
    text = yaml.safe_dump(minimal(), sort_keys=False) + "context_reset: none\n"
    assert load_config(write_text(cfg_dir, text)).context_reset == "none"


@pytest.mark.parametrize(
    "value",
    [
        "n_sources:0",
        "n_sources:-1",
        "n_sources:",
        "n_sources",
        "n_sources:two",
        "n_sources:1.5",
        "n_sources:2x",
        "xn_sources:2",
        "n_steps:3",
        "day",
        "sessions",
        "",
        3,
        None,
    ],
)
def test_bad_context_reset_names_the_key(cfg_dir: Path, value: Any) -> None:
    # The key itself is known: only the value is refused.
    assert load(cfg_dir, minimal() | {"context_reset": "none"}).context_reset == "none"

    message = error_of(cfg_dir, minimal() | {"context_reset": value})

    assert names_path(message, "context_reset"), message


# The todo-ledger arm


def test_todo_ledger_arm_loads(cfg_dir: Path) -> None:
    from memh.config import LedgerArm

    data = minimal()
    data["benchmarks"] = {"locomo": {}, "pmbench": {}}
    data["arms"] = [{"type": "todo-ledger"}, {"type": "none"}]
    ledger = load(cfg_dir, data).arms[0]
    assert isinstance(ledger, LedgerArm)
    assert (ledger.type, ledger.benchmarks) == ("todo-ledger", None)
    assert arm_name(ledger) == "todo-ledger"

    data["arms"] = [{"type": "todo-ledger", "benchmarks": ["pmbench"]}]
    ledger = load(cfg_dir, data).arms[0]
    assert ledger.benchmarks == ["pmbench"]
    assert arm_name(ledger) == "todo-ledger"


@pytest.mark.parametrize(
    "arm",
    [
        {"type": "todo-ledger", "benchmarks": ["beam"]},
        {"type": "todo-ledger", "variant": "raw"},
        {"type": "todo-ledger", "name": "mine"},
        {"type": "todo-ledger", "max_items": 9},
        {"type": "todo_ledger"},
    ],
    ids=["unconfigured-benchmark", "variant", "name", "max-items", "misspelled"],
)
def test_bad_todo_ledger_arms(cfg_dir: Path, arm: dict[str, Any]) -> None:
    data = minimal()
    data["arms"] = [{"type": "todo-ledger"}]
    load(cfg_dir, data)  # the arm itself is known
    data["arms"] = [arm]
    with pytest.raises(ConfigError):
        load(cfg_dir, data)


@pytest.mark.parametrize(
    "other",
    [
        {"type": "todo-ledger"},
        {"type": "external", "name": "todo-ledger", "mcp": "stdio:x", "control": "http://c"},
    ],
    ids=["ledger", "external"],
)
def test_todo_ledger_arm_name_is_taken_once(cfg_dir: Path, other: dict[str, Any]) -> None:
    data = minimal()
    data["arms"] = [{"type": "todo-ledger"}, other]
    assert "duplicate arm name 'todo-ledger'" in error_of(cfg_dir, data)


def test_todo_ledger_arm_is_strict_and_frozen() -> None:
    from memh.config import LedgerArm

    arm = LedgerArm(type="todo-ledger")
    with pytest.raises(ValueError):
        LedgerArm.model_validate({"type": "todo-ledger", "surprise": 1})
    with pytest.raises(ValueError):
        LedgerArm(type="none")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        arm.benchmarks = ["locomo"]


# Judge validation


def test_judge_validation_defaults(cfg_dir: Path) -> None:
    from memh.config import JudgeValidation

    default = JudgeValidation()
    assert (default.n, default.max_false_accept, default.max_false_reject) == (200, 0.10, 0.05)
    assert load(cfg_dir, minimal()).judge_validation == default


def test_judge_validation_values_and_partial_section(cfg_dir: Path) -> None:
    data = minimal()
    data["judge_validation"] = {"n": 1, "max_false_accept": 0, "max_false_reject": 1}
    section = load(cfg_dir, data).judge_validation
    assert (section.n, section.max_false_accept, section.max_false_reject) == (1, 0.0, 1.0)

    data["judge_validation"] = {"max_false_accept": 1.0, "max_false_reject": 0.0}
    section = load(cfg_dir, data).judge_validation
    assert (section.n, section.max_false_accept, section.max_false_reject) == (200, 1.0, 0.0)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n", 0),
        ("n", -5),
        ("max_false_accept", -0.01),
        ("max_false_accept", 1.01),
        ("max_false_reject", -0.01),
        ("max_false_reject", 1.01),
        ("max_false_acept", 0.1),  # an unknown key
    ],
)
def test_bad_judge_validation_names_its_path(cfg_dir: Path, key: str, value: float) -> None:
    from memh.config import JudgeValidation  # noqa: F401  (the section must exist)

    data = minimal()
    data["judge_validation"] = {key: value}

    assert names_path(error_of(cfg_dir, data), f"judge_validation.{key}")


# External arms: `mcp` and `control` are checked without connecting (T205)


@pytest.mark.parametrize(
    "mcp",
    [
        "stdio:brain-mem serve",
        "stdio:env KEY=1 'a server' --port 0",
        "http://127.0.0.1:1/mcp",
        "https://memory.invalid/mcp",
    ],
)
@pytest.mark.parametrize("control", ["http://127.0.0.1:1", "https://memory.invalid/control/"])
def test_external_arm_targets_that_parse_are_accepted(
    cfg_dir: Path, mcp: str, control: str
) -> None:
    data = minimal()
    data["arms"].append(external("brain", mcp=mcp, control=control))

    arm = load(cfg_dir, data).arms[1]

    assert isinstance(arm, ExternalArm)
    assert (arm.mcp, arm.control) == (mcp, control)

    # Accepted because they were looked at: with either of them spoilt, the arm is refused.
    for key, spoilt in (("mcp", f"x {mcp}"), ("control", f"x {control}")):
        changed = minimal()
        changed["arms"].append(external("brain", mcp=mcp, control=control) | {key: spoilt})
        assert names_path(error_of(cfg_dir, changed), f"arms.1.{key}")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("mcp", ""),
        ("mcp", "brain-mem serve"),
        ("mcp", "stdio:"),
        ("mcp", "stdio:brain 'unclosed"),
        ("mcp", "ftp://host/mcp"),
        ("control", ""),
        ("control", "localhost:7801"),
        ("control", "ftp://host"),
        ("control", "http://"),
        ("control", "http://host?x=1"),
        ("control", "http://host/#part"),
    ],
)
def test_external_arm_targets_that_do_not_parse_name_their_path(
    cfg_dir: Path, key: str, value: str
) -> None:
    data = minimal()
    data["arms"] += [external("fine"), external("broken", **{key: value})]

    message = error_of(cfg_dir, data)

    assert names_path(message, f"arms.2.{key}")
    assert "arms.1" not in message and "arms[1]" not in message


def test_validating_an_external_arm_connects_to_nothing_and_runs_nothing(
    cfg_dir: Path,
) -> None:
    marker = cfg_dir / "was-run"
    with socket.create_server(("127.0.0.1", 0)) as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        data = minimal()
        data["arms"] += [
            external("over-stdio", mcp=f"stdio:touch {shlex.quote(str(marker))}", control=url),
            external("over-http", mcp=f"{url}/mcp", control=url),
        ]
        load(cfg_dir, data)

        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
    assert not marker.exists()

    data["arms"].append(external("broken", mcp="nonsense"))  # and they are validated
    assert names_path(error_of(cfg_dir, data), "arms.3.mcp")


# Trim


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ({}, (2, None, None)),
        ({"instances": 5}, (5, None, None)),
        ({"probes": 1}, (2, 1, None)),
        ({"sources": 1}, (2, None, 1)),
        ({"instances": 1, "probes": 7, "sources": 40}, (1, 7, 40)),
        ({"probes": None, "sources": None}, (2, None, None)),
    ],
)
def test_trim_can_be_written_in_run_yaml(
    cfg_dir: Path, written: dict[str, Any], expected: tuple[int, int | None, int | None]
) -> None:
    from memh.config import Trim

    trim = load(cfg_dir, minimal() | {"trim": written}).trim

    assert isinstance(trim, Trim)
    assert (trim.instances, trim.probes, trim.sources) == expected


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("instances", 0),
        ("instances", None),
        ("probes", 0),
        ("sources", 0),
        ("sources", -3),
        ("episodes", 1),
    ],
)
def test_a_bad_trim_names_its_path(cfg_dir: Path, key: str, value: Any) -> None:
    good = load(cfg_dir, minimal() | {"trim": {"instances": 1}})
    assert good.trim is not None

    message = error_of(cfg_dir, minimal() | {"trim": {key: value}})

    assert names_path(message, f"trim.{key}")


def test_trim_is_frozen() -> None:
    from memh.config import Trim

    with pytest.raises(ValueError):
        Trim().probes = 3  # type: ignore[misc]


# Stream


def test_a_run_is_neither_trimmed_nor_streamed_by_default(cfg_dir: Path) -> None:
    config = load(cfg_dir, minimal())

    assert "stream" in RunConfig.model_fields
    assert RunConfig.model_fields["stream"].default is False
    assert config.stream is False
    assert config.trim is None


@pytest.mark.parametrize("value", [True, False])
def test_stream_can_be_written_in_run_yaml(cfg_dir: Path, value: bool) -> None:
    assert load(cfg_dir, minimal() | {"stream": value}).stream is value


@pytest.mark.parametrize("value", ["sometimes", 7, None, [True]])
def test_a_bad_stream_names_its_path(cfg_dir: Path, value: Any) -> None:
    message = error_of(cfg_dir, minimal() | {"stream": value})

    assert names_path(message, "stream")
    assert "Extra inputs" not in message  # the key is known, its value is bad


def test_a_stored_configuration_without_stream_still_loads(cfg_dir: Path) -> None:
    config = load(cfg_dir, minimal())
    stored = config.model_dump(mode="json")
    assert "stream" in stored
    assert stored.pop("stream") is False

    again = RunConfig.model_validate_json(json.dumps(stored))

    assert again == config
    assert again.stream is False


# Sizes

SIZED_NAMES = [
    "longmemeval",
    "locomo",
    "memconflict",
    "memtrack",
    "pmbench",
    "triggerbench",
    "beam",
    "evermembench",
    "hipporag",
    "custom",
]


@pytest.mark.parametrize("size", ["small", "medium", "large", "full"])
@pytest.mark.parametrize("benchmark", SIZED_NAMES)
def test_a_size_is_accepted_and_kept_as_given(cfg_dir: Path, benchmark: str, size: str) -> None:
    from memh.sizes import split_size

    given: dict[str, Any] = {"size": size}
    if benchmark == "custom":
        given["suites"] = ["provenance"]

    config = load(cfg_dir, minimal() | {"benchmarks": {benchmark: dict(given)}})
    options, cut = split_size(benchmark, given)

    assert config.options(benchmark) == options
    assert config.cut(benchmark) == cut
    assert cut is not None
    assert "size" not in config.options(benchmark)
    # The stored configuration still shows the size.
    assert config.benchmarks == {benchmark: given}
    assert config.model_dump()["benchmarks"] == {benchmark: given}


def test_the_options_and_cut_of_each_benchmark(cfg_dir: Path) -> None:
    from memh.sizes import Cut

    benchmarks: dict[str, dict[str, Any]] = {
        "locomo": {"size": "small", "protocols": ["native"]},
        "memconflict": {"size": "medium"},
        "beam": {"tiers": ["100k"]},
    }

    config = load(cfg_dir, minimal() | {"benchmarks": benchmarks})

    assert config.options("locomo") == {"protocols": ["native"]}
    assert config.cut("locomo") == Cut(instances=2, probes=10)
    assert config.options("memconflict") == {"personas": 4, "n_per_type": 2}
    assert config.cut("memconflict") == Cut(sources=22)
    assert config.options("beam") == {"tiers": ["100k"]}
    assert config.cut("beam") is None
    assert config.benchmarks == benchmarks


@pytest.mark.parametrize("method", ["options", "cut"])
def test_a_benchmark_that_is_not_configured_is_a_key_error(cfg_dir: Path, method: str) -> None:
    config = load(cfg_dir, minimal())

    with pytest.raises(KeyError):
        getattr(config, method)("beam")


@pytest.mark.parametrize("value", ["huge", 3, None])
def test_an_unknown_size_is_a_problem_of_that_benchmark(cfg_dir: Path, value: Any) -> None:
    message = error_of(cfg_dir, minimal() | {"benchmarks": {"locomo": {"size": value}}})

    assert "benchmarks.locomo: " in message
    for part in (str(value), "small", "medium", "large", "full"):
        assert part in message


@pytest.mark.parametrize(
    ("benchmark", "given", "named"),
    [
        ("longmemeval", {"setting": "S", "n_per_type": 2}, ["setting", "n_per_type"]),
        ("beam", {"tiers": ["100k"]}, ["tiers"]),
        ("custom", {"suites": ["provenance"], "episodes": 2}, ["episodes"]),
    ],
)
def test_a_sampling_option_beside_a_size_is_refused(
    cfg_dir: Path, benchmark: str, given: dict[str, Any], named: list[str]
) -> None:
    benchmarks = {benchmark: given | {"size": "small"}}

    message = error_of(cfg_dir, minimal() | {"benchmarks": benchmarks})

    assert f"benchmarks.{benchmark}: " in message
    for word in ["size", *named]:
        assert re.search(rf"\b{word}\b", message), word


def test_a_size_of_an_unknown_benchmark_is_refused(cfg_dir: Path) -> None:
    benchmarks = {"no-such-bench": {"size": "small"}}

    message = error_of(cfg_dir, minimal() | {"benchmarks": benchmarks})

    assert "benchmarks.no-such-bench: " in message


def test_a_size_and_trim_are_refused_together(cfg_dir: Path) -> None:
    data = minimal() | {
        "benchmarks": {"locomo": {"size": "small"}},
        "trim": {"instances": 1},
    }

    message = error_of(cfg_dir, data)

    assert re.search(r"\bsize\b", message)
    assert re.search(r"\btrim\b", message)


def test_all_problems_of_sizes_are_reported_together(cfg_dir: Path) -> None:
    data = minimal() | {
        "arms": [{"type": "folder", "variant": "raw"}, {"type": "folder", "variant": "raw"}],
        "benchmarks": {"locomo": {"size": "huge"}, "beam": {"size": "small", "tiers": ["1m"]}},
    }

    message = error_of(cfg_dir, data)

    assert "benchmarks.locomo: " in message
    assert "benchmarks.beam: " in message
    assert "duplicate arm name" in message
