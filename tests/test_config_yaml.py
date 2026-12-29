"""Tests for how memh.config.load_config reads YAML: duplicate keys and bad values."""

import re
from pathlib import Path

import pytest
import yaml

from memh.config import ConfigError, RunConfig, arm_name, load_config

# Six lines, then `benchmarks:` on line 7, so text appended to HEAD starts on line 8.
HEAD = """\
run_name: r1
models:
  agent: {base_url: http://agent/v1, model: agent-m}
  judge: {base_url: http://judge/v1, model: judge-m}
arms:
  - {type: folder, variant: raw}
benchmarks:
"""

# A valid config of 8 lines.
BASE = HEAD + "  locomo: {}\n"


@pytest.fixture
def cfg(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # A neutral directory name: tmp_path carries the test's name, which could show up in an
    # error message and satisfy a check by accident.
    return tmp_path_factory.mktemp("cfg") / "run.yaml"


def load(path: Path, text: str) -> RunConfig:
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def assert_duplicate(path: Path, text: str, key: str, line: int) -> None:
    with pytest.raises(ConfigError) as caught:
        load(path, text)
    message = str(caught.value)
    assert "duplicate" in message.lower()
    assert re.search(rf"(?<![\w.]){re.escape(key)}(?!\w)", message), message
    assert re.search(rf"\bline {line}\b", message), message


@pytest.mark.parametrize(
    ("text", "key", "line"),
    [
        pytest.param(BASE + "run_name: r2\n", "run_name", 9, id="top-level"),
        pytest.param(BASE + "seed: 5\nseed: 5\n", "seed", 10, id="same-value-twice"),
        pytest.param(
            # locomo is on line 8, beam on 9, locomo again on 10.
            HEAD + "  locomo: {n: 1}\n  beam: {}\n  locomo: {n: 2}\n",
            "locomo",
            10,
            id="benchmark-listed-twice",
        ),
        pytest.param(
            # The agent endpoint is on line 3.
            BASE.replace("model: agent-m}", "model: agent-m, model: other-m}"),
            "model",
            3,
            id="flow-on-one-line",
        ),
        pytest.param(
            # The mapping opens on line 8; 9 is depth, 10 blank, 11 a comment, 12 the repeat.
            HEAD + "  locomo: {width: 1,\n    depth: 2,\n\n    # note\n    width: 3}\n",
            "width",
            12,
            id="flow-over-several-lines",
        ),
        pytest.param(
            # locomo 8, opts 9, depth 10, depth 11.
            HEAD + "  locomo:\n    opts:\n      depth: 1\n      depth: 2\n",
            "depth",
            11,
            id="deep-block",
        ),
        pytest.param(
            # `- type` is on line 6, variant on 7 and again on 8.
            BASE.replace(
                "  - {type: folder, variant: raw}\n",
                "  - type: folder\n    variant: raw\n    variant: curated\n",
            ),
            "variant",
            8,
            id="mapping-in-a-list",
        ),
        pytest.param(HEAD + '  locomo: {}\n  "locomo": {}\n', "locomo", 9, id="quoted-and-plain"),
        pytest.param(
            # locomo 8, weights 9, then 4711 on 10, 4712 on 11, 4711 on 12.
            HEAD + "  locomo:\n    weights:\n      4711: a\n      4712: b\n      4711: c\n",
            "4711",
            12,
            id="integer-key",
        ),
        pytest.param(
            # Three times, on lines 8, 9 and 10: the second one is reported.
            HEAD + "  locomo: {}\n  locomo: {}\n  locomo: {}\n",
            "locomo",
            9,
            id="three-times-reports-the-second",
        ),
        pytest.param("- {zeta: 1, zeta: 2}\n", "zeta", 1, id="top-level-is-a-list"),
        pytest.param(
            HEAD + "  locomo:\n    <<: {depth: 1, depth: 2}\n",
            "depth",
            9,
            id="inside-an-inline-merge-source",
        ),
        pytest.param(
            # locomo 8, first source 9, second source 10.
            HEAD + "  locomo:\n    <<: [{depth: 1},\n         {width: 2, width: 3}]\n",
            "width",
            10,
            id="inside-a-merge-list",
        ),
        pytest.param(
            # beam 8, depth 9, depth 10, then the mapping is merged on line 11.
            HEAD + "  beam: &base\n    depth: 1\n    depth: 2\n  locomo: {<<: *base}\n",
            "depth",
            10,
            id="in-an-anchored-merge-source",
        ),
        pytest.param(
            # beam 8, locomo 9, merge 10, depth 11, depth 12.
            HEAD
            + "  beam: &base {depth: 1}\n  locomo:\n    <<: *base\n    depth: 2\n    depth: 3\n",
            "depth",
            12,
            id="beside-a-merge-key",
        ),
    ],
)
def test_duplicate_key_is_rejected_with_its_line(cfg: Path, text: str, key: str, line: int) -> None:
    assert_duplicate(cfg, text, key, line)


def test_same_key_in_different_mappings_loads_but_a_repeat_does_not(cfg: Path) -> None:
    # Lines 8 to 10. The integer 1 and the string "1" are different keys.
    text = HEAD + (
        "  locomo: {n: 1, opts: {n: 2, locomo: 3}}\n"
        "  beam: {n: 4, list: [{n: 5}, {n: 6}]}\n"
        '  custom: {by_id: {1: int, "1": str}}\n'
    )

    config = load(cfg, text)

    assert config.benchmarks == {
        "locomo": {"n": 1, "opts": {"n": 2, "locomo": 3}},
        "beam": {"n": 4, "list": [{"n": 5}, {"n": 6}]},
        "custom": {"by_id": {1: "int", "1": "str"}},
    }
    assert_duplicate(cfg, text + "  beam: {}\n", "beam", 11)


def test_merge_keys_load_and_override_but_a_repeat_does_not(cfg: Path) -> None:
    arms = (
        "  - &folder {type: folder, variant: raw}\n"
        "  - {<<: *folder, variant: curated}\n"  # overrides a merged key
    )
    text = HEAD.replace("  - {type: folder, variant: raw}\n", arms) + (
        # benchmarks: starts on line 8, so these are lines 9 to 13.
        "  beam: &base {depth: 1, width: 2}\n"
        "  locomo: {<<: *base, depth: 3}\n"
        "  pmbench: &other {width: 4, height: 5}\n"
        "  custom: {<<: [*base, *other]}\n"  # the first source wins
        "  hipporag: {height: 6, <<: *other}\n"  # own key before the merge
    )

    config = load(cfg, text)

    assert [arm_name(arm) for arm in config.arms] == ["folder-raw", "folder-curated"]
    assert config.benchmarks == {
        "beam": {"depth": 1, "width": 2},
        "locomo": {"depth": 3, "width": 2},
        "pmbench": {"width": 4, "height": 5},
        "custom": {"depth": 1, "width": 2, "height": 5},
        "hipporag": {"height": 6, "width": 4},
    }
    assert_duplicate(cfg, text + "  locomo: {}\n", "locomo", 14)


def test_nested_merge_used_before_it_is_built_is_not_a_duplicate(cfg: Path) -> None:
    # `mid` sits one level deeper than the mapping that merges it, so PyYAML flattens it into
    # that mapping before building `mid` itself. Its override of `depth` must still be accepted.
    text = HEAD + (
        "  beam: &base {depth: 1, width: 2}\n"  # line 8
        "  pmbench: {inner: &mid {<<: *base, depth: 3}}\n"
        "  locomo: {<<: *mid, width: 4}\n"
        "  custom: {again: *mid}\n"  # line 11
    )

    config = load(cfg, text)

    assert config.benchmarks == {
        "beam": {"depth": 1, "width": 2},
        "pmbench": {"inner": {"depth": 3, "width": 2}},
        "locomo": {"depth": 3, "width": 4},
        "custom": {"again": {"depth": 3, "width": 2}},
    }
    assert_duplicate(cfg, text + "  locomo: {}\n", "locomo", 12)


@pytest.mark.parametrize(
    "entry",
    [
        "x: !!bool abc",
        'x: !!bool ""',
        "x: !!timestamp abc",
        'x: !!int ""',
        'x: !!float ""',
        "x: [1, [!!bool abc]]",
        "x: {y: !!timestamp not-a-date}",
        "!!bool abc: 1",
        "? !!timestamp abc\n    : 1",
        "<<: {x: !!bool abc}",
    ],
)
def test_value_that_cannot_be_constructed_is_a_config_error(cfg: Path, entry: str) -> None:
    with pytest.raises(ConfigError):
        load(cfg, HEAD + f"  locomo:\n    {entry}\n")


@pytest.mark.parametrize(
    "entry",
    [
        "? [a, b]\n    : 1",
        "{a: 1}: 2",
        "? !!set {a: null}\n    : 1",
        "<<: {[a]: 1}",
        "? [a]\n    : 1\n    ? [a]\n    : 2",
    ],
)
def test_unhashable_key_and_bad_value_are_config_errors(cfg: Path, entry: str) -> None:
    with pytest.raises(ConfigError):
        load(cfg, HEAD + f"  locomo:\n    {entry}\n")
    with pytest.raises(ConfigError):
        load(cfg, HEAD + "  locomo:\n    x: !!bool abc\n")


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("a: \x01\n", id="in-a-value"),
        pytest.param("\x00", id="nul-only"),
        pytest.param("# bell \x07\n", id="in-a-comment"),
        pytest.param("a: \x7f\n", id="delete"),
        pytest.param("a: \ufffe\n", id="noncharacter"),
        pytest.param(BASE + "seed: 1\x0b\n", id="after-a-valid-config"),
    ],
)
def test_forbidden_character_is_a_config_error(cfg: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load(cfg, text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("\n", id="newline"),
        pytest.param("  \n\n", id="blank-lines"),
        pytest.param("# nothing here\n", id="comment"),
        pytest.param("# a\n\n# b", id="several-comments"),
        pytest.param("\ufeff", id="byte-order-mark-only"),
    ],
)
def test_file_without_a_document_says_the_top_level_must_be_a_mapping(cfg: Path, text: str) -> None:
    with pytest.raises(ConfigError, match="the top level must be a mapping"):
        load(cfg, text)


def test_strict_loading_is_safe_and_leaves_safe_loader_alone(cfg: Path) -> None:
    constructors = dict(yaml.SafeLoader.yaml_constructors)

    with pytest.raises(ConfigError):
        load(cfg, HEAD + "  locomo: {x: !!python/tuple [1, 2]}\n")
    assert_duplicate(cfg, BASE + "seed: 1\nseed: 2\n", "seed", 10)

    assert yaml.safe_load("a: 1\na: 2\n") == {"a": 2}
    assert yaml.load("a: 1\na: 3\n", Loader=yaml.SafeLoader) == {"a": 3}
    assert yaml.SafeLoader.yaml_constructors == constructors
