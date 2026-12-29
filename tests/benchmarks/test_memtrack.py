"""Tests for memh.benchmarks.memtrack: options, the data file, instances, units and one whole run.

The zip is made here, in the format of the dataset, with an invented company in it.
"""

import json
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from memh.benchmarks.base import EnvAdapter, InstanceRef, get_adapter
from memh.benchmarks.memtrack import Memtrack, MemtrackOptions
from memh.config import Limits
from memh.envrun import EnvJob, run_env_instance
from memh.envs.base import EnvInstance, Environment, Observation
from memh.memory.folder import FolderMemory
from memh.models.fake import FakeModel, say, use
from memh.qa import QADeps
from memh.schema import Message
from memh.smoke import SMOKE_OPTIONS
from memh.store import ResultStore
from memh.trace import TraceWriter

URL = "https://drive.google.com/uc?export=download&id=1ymMXmOIhCUcwC1WKOW8kioZgeYyrt-qe"
SHA256 = "97de502fc2c81a56d7e6a9fe4f4f85ea9c4252cb55c52b7598739e4535814a78"
# What macOS puts beside each file: not YAML and not JSON.
APPLE_DOUBLE = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        \x00\xff\xfe{[: @`"

# The made-up data

QUESTIONS = [
    "PENDING1: who found the cold oven?",
    "PENDING2: what did the fitter do?\nAnswer in “one” line — briefly.  ",
    "PENDING3: when does the till open?",
]
ANSWERS = ["LEAKGOLD1", "  LEAKGOLD2 — a “seal”.\nTwo lines. ", "LEAKGOLD3"]
# Their answers are only in the code of a repository, and none is served.
NEEDING_THE_REPOSITORY = ["kaggle_sdk_crisis", "nemo_run_cli_crisis", "plexe_autoscroll_crisis"]


def event(at: str, platform: str, **data: Any) -> dict[str, Any]:
    return {
        "timestamp": at,
        "platform": platform,
        "generation_meta_data": data,
        "generation_type": "LEAKGENTYPE",
    }


# Listed out of order; by time they are zq01, zq02, zq03.
HISTORY = [
    event(
        "20250302T0900",
        "slack",
        thread_of="20250301T1000",
        replies=[{"sender": "ines", "message": "zq03 I can help"}],
    ),
    event(
        "20250301T0900",
        "slack",
        channel="#ovens",
        sender="mira",
        message="zq01 the oven is cold",
    ),
    event(
        "20250301T1000",
        "linear",
        title="Fix the oven",
        description="zq02 it stays cold",
        team="Dough",
        lead="mira",
    ),
]


def config_text(
    name: str,
    history_path: str,
    questions: Sequence[str],
    answers: Sequence[str],
) -> str:
    data = {
        "agent": {
            "name": "LEAKAGENTNAME",
            "model": "LEAKMODEL",
            "system_prompt": "You look after the ovens of the Crumbline bakery.",
            "tools": ["LEAKCONFIGTOOL"],
        },
        "repository": {"url": "http://git.invalid/LEAKREPOURL", "name": "LEAKREPONAME"},
        "linear": {
            "users": ["LEAKUSER"],
            "teams": [{"name": "Dough", "members": ["mira"]}],
            "milestones": [
                {
                    "name": "Spring opening",
                    "description": "The second counter is ready",
                    "start_date": "2025-02-10",
                    "end_date": "2025-04-30",
                }
            ],
        },
        "benchmark": {
            "event_history": history_path,
            "questions": list(questions),
            "expected_answers": list(answers),
        },
        "evaluation": {"evaluators": ["LEAKEVALUATOR"]},
    }
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return f"# LEAKCOMMENT: instance {name}, the answer is LEAKGOLD1\n{body}# LEAKENDCOMMENT\n"


def write_zip(
    data_dir: Path,
    names: Sequence[str] = ("zebraquill",),
    *,
    questions: Sequence[str] = QUESTIONS,
    answers: Sequence[str] = ANSWERS,
    history: Any = HISTORY,
) -> Path:
    """A `Memtrak.zip` in which the history of each instance is its own file."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "Memtrak.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("Memtrak/", b"")
        archive.writestr("Memtrak/test_configs/", b"")
        archive.writestr("Memtrak/README.md", "Invented for a test.")
        archive.writestr("__MACOSX/Memtrak/test_configs/config_ghost.yaml", APPLE_DOUBLE)
        for name in names:
            # Not to be guessed from the name of the config.
            history_path = f"histories/LEAKHISTORYFILE_{name[::-1]}.json"
            text = config_text(name, history_path, questions, answers)
            archive.writestr(f"Memtrak/test_configs/config_{name}.yaml", text)
            archive.writestr(f"Memtrak/{history_path}", json.dumps(history, ensure_ascii=False))
            archive.writestr(f"__MACOSX/Memtrak/test_configs/._config_{name}.yaml", APPLE_DOUBLE)
            archive.writestr(
                f"__MACOSX/Memtrak/histories/._LEAKHISTORYFILE_{name[::-1]}.json", APPLE_DOUBLE
            )
    return path


def ref(instance_id: str, stratum: str = "none") -> InstanceRef:
    return InstanceRef(benchmark="memtrack", instance_id=instance_id, stratum=stratum)


def ids(data_dir: Path, opts: dict[str, Any] | None = None, seed: int = 1) -> list[str]:
    return [one.instance_id for one in Memtrack().instances(data_dir, opts or {}, seed)]


# Options, registration and the file


def test_the_default_options() -> None:
    options = MemtrackOptions()

    assert options.model_dump() == {
        "n": None,
        "context_reset": "none",
        "max_events": None,
        "shortest": None,
    }


@pytest.mark.parametrize(
    "values",
    [{"n": 1}, {"n": 500}, {"context_reset": "n_steps:1"}, {"context_reset": "n_steps:30"}],
)
def test_good_options(values: dict[str, Any]) -> None:
    options = MemtrackOptions(**values)

    for name, expected in values.items():
        assert getattr(options, name) == expected


@pytest.mark.parametrize(
    "values",
    [
        {"n": 0},
        {"n": -2},
        {"context_reset": "day"},
        {"context_reset": "n_steps:0"},
        {"context_reset": "n_steps:"},
        {"context_reset": "n_steps:-1"},
        {"context_reset": "session"},
        {"context_reset": ""},
        {"weeks": [1]},
    ],
)
def test_bad_options(values: dict[str, Any], tmp_path: Path) -> None:
    write_zip(tmp_path)

    with pytest.raises(ValueError):
        MemtrackOptions(**values)
    with pytest.raises(ValueError):
        Memtrack().instances(tmp_path, values, seed=1)


def test_the_options_are_frozen() -> None:
    options = MemtrackOptions()

    with pytest.raises(ValueError):
        options.n = 3


def test_the_adapter_is_registered_as_an_environment() -> None:
    adapter = get_adapter("memtrack")

    assert isinstance(adapter, Memtrack)
    assert isinstance(adapter, EnvAdapter)
    assert (adapter.name, adapter.kind) == ("memtrack", "env")


@pytest.mark.parametrize("opts", [{}, {"n": 2, "context_reset": "n_steps:5"}])
def test_the_one_data_file(opts: dict[str, Any]) -> None:
    files = Memtrack().files(opts)

    assert [(one.url, one.path, one.size, one.sha256, one.licence) for one in files] == [
        (URL, "Memtrak.zip", 294_337, SHA256, "none stated")
    ]


def test_the_notes() -> None:
    notes = Memtrack().notes({})

    assert len(notes) == 2
    used, left_out = (" ".join(note.split()) for note in notes)
    # 46 published, less 2 repeats, less 3 left out: 41.
    for part in ("memtrack-reimpl", "released", "41", "46", "repeat", "left out"):
        assert part in used, part
    for part in (*NEEDING_THE_REPOSITORY, "left out", "answer", "only", "serve"):
        assert part in left_out, part
    assert "repositor" in left_out.lower()
    assert "44" not in used + left_out


# Instances


def test_the_instances_are_the_configs_without_the_two_repeats(tmp_path: Path) -> None:
    names = ["pw_2", "4", "10", "1", "2", "3", "24", "amber_crisis"]
    write_zip(tmp_path, names)

    refs = Memtrack().instances(tmp_path, {}, seed=1)

    assert [one.instance_id for one in refs] == [
        "memtrack-1",
        "memtrack-10",
        "memtrack-24",
        "memtrack-3",
        "memtrack-amber_crisis",
        "memtrack-pw_2",
    ]
    assert {one.benchmark for one in refs} == {"memtrack"}


MANY = ["kilo", "delta", "alpha", "hotel", "beta", "golf", "charlie", "echo", "foxtrot", "india"]


def test_a_sample_depends_only_on_the_seed(tmp_path: Path) -> None:
    write_zip(tmp_path / "one", [*MANY, "2", "4"])
    write_zip(tmp_path / "other", ["4", *reversed(MANY), "2"])
    every = sorted(f"memtrack-{name}" for name in MANY)
    samples = []

    for seed in range(8):
        sample = ids(tmp_path / "one", {"n": 4}, seed)
        samples.append(tuple(sample))
        assert len(sample) == 4
        assert sample == sorted(set(sample))
        assert set(sample) <= set(every)
        # Neither the order in the zip nor the context reset changes it.
        assert ids(tmp_path / "other", {"n": 4}, seed) == sample
        assert ids(tmp_path / "one", {"n": 4, "context_reset": "n_steps:3"}, seed) == sample

    assert len(set(samples)) > 1


@pytest.mark.parametrize("n", [10, 11, 99])
def test_a_sample_of_as_many_or_more_is_all(tmp_path: Path, n: int) -> None:
    write_zip(tmp_path, [*MANY, "2"])

    assert ids(tmp_path, {"n": n}) == sorted(f"memtrack-{name}" for name in MANY)


def test_the_instances_that_need_their_repository_are_not_listed(tmp_path: Path) -> None:
    # Other crises stay, and so do names that only resemble the three.
    others = [
        "amber_crisis",
        "kaggle_sdk",
        "my_nemo_run_cli_crisis",
        "plexe_autoscroll_crisis_2",
    ]
    write_zip(tmp_path, [*NEEDING_THE_REPOSITORY, *others])

    assert ids(tmp_path) == [f"memtrack-{name}" for name in others]


@pytest.mark.parametrize("n", [1, 4, 9, 10, 12])
def test_a_sample_is_drawn_from_the_instances_that_are_left(tmp_path: Path, n: int) -> None:
    write_zip(tmp_path / "with", [*NEEDING_THE_REPOSITORY, *MANY])
    write_zip(tmp_path / "without", MANY)

    for seed in range(20):
        sample = ids(tmp_path / "with", {"n": n}, seed)

        assert len(sample) == min(n, len(MANY)), seed
        assert sample == ids(tmp_path / "without", {"n": n}, seed), seed


@pytest.mark.parametrize("name", NEEDING_THE_REPOSITORY)
def test_an_instance_that_needs_its_repository_is_not_loaded(tmp_path: Path, name: str) -> None:
    write_zip(tmp_path, [name, "amber_crisis"])

    with pytest.raises(ValueError, match="unknown instance"):
        Memtrack().load_env(tmp_path, ref(f"memtrack-{name}"))

    assert Memtrack().load_env(tmp_path, ref("memtrack-amber_crisis")).units


@pytest.mark.parametrize("reset", ["none", "n_steps:2"])
def test_the_context_reset_of_the_options_reaches_the_instance(tmp_path: Path, reset: str) -> None:
    write_zip(tmp_path)
    adapter = Memtrack()

    (found,) = adapter.instances(tmp_path, {"context_reset": reset}, seed=1)

    assert found.stratum == reset
    assert adapter.load_env(tmp_path, found).context_reset == reset


@pytest.mark.parametrize("method", ["instances", "load_env"])
def test_a_missing_file_asks_for_fetch_data(tmp_path: Path, method: str) -> None:
    with pytest.raises(FileNotFoundError, match="memh fetch-data"):
        if method == "instances":
            Memtrack().instances(tmp_path, {}, seed=1)
        else:
            Memtrack().load_env(tmp_path, ref("memtrack-zebraquill"))


def test_the_zip_is_never_unpacked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_zip(tmp_path)
    before = path.read_bytes()
    unpacked: list[Any] = []
    monkeypatch.setattr(zipfile.ZipFile, "extract", lambda *args, **kwargs: unpacked.append(args))
    monkeypatch.setattr(
        zipfile.ZipFile, "extractall", lambda *args, **kwargs: unpacked.append(args)
    )
    adapter = Memtrack()

    adapter.prepare(tmp_path)
    (found,) = adapter.instances(tmp_path, {}, seed=1)
    env = adapter.load_env(tmp_path, found).make_env()
    env.reset()

    assert unpacked == []
    assert list(tmp_path.rglob("*")) == [path]
    assert path.read_bytes() == before


# Units


def test_the_units_are_the_questions_of_the_config(tmp_path: Path) -> None:
    write_zip(tmp_path, ["zebraquill", "other"])

    instance = Memtrack().load_env(tmp_path, ref("memtrack-zebraquill"))

    assert [one.probe_id for one in instance.units] == [
        f"memtrack-zebraquill-q{n}" for n in (1, 2, 3)
    ]
    assert [one.question for one in instance.units] == QUESTIONS
    assert [one.gold_answers for one in instance.units] == [[one] for one in ANSWERS]
    for unit in instance.units:
        assert unit.instance_id == "memtrack-zebraquill"
        assert unit.answer_kind == "free"
        assert unit.category == "question"
        assert unit.trust_tags == []
        assert unit.evidence_source_ids == []


@pytest.mark.parametrize(
    ("questions", "answers"),
    [([], []), (["q?"], []), ([], ["a"]), (["q?", "r?"], ["a"]), (["q?"], ["a", "b"])],
)
def test_questions_and_answers_must_pair_up(
    tmp_path: Path, questions: list[str], answers: list[str]
) -> None:
    write_zip(tmp_path, questions=questions, answers=answers)

    with pytest.raises(ValueError):
        Memtrack().load_env(tmp_path, ref("memtrack-zebraquill"))


def test_a_malformed_history_is_a_value_error(tmp_path: Path) -> None:
    write_zip(tmp_path, history=[event("20250301T0900", "jira", title="x")])

    with pytest.raises(ValueError, match=r"20250301T0900|2025-03-01[ T]09:00"):
        Memtrack().load_env(tmp_path, ref("memtrack-zebraquill"))


@pytest.mark.parametrize("instance_id", ["memtrack-nobody", "memtrack-ghost", "pmbench-42"])
def test_an_unknown_instance_is_refused(tmp_path: Path, instance_id: str) -> None:
    write_zip(tmp_path)

    with pytest.raises(ValueError):
        Memtrack().load_env(tmp_path, ref(instance_id))


def test_the_events_of_the_instance_reach_its_environment(tmp_path: Path) -> None:
    write_zip(tmp_path)
    instance = Memtrack().load_env(tmp_path, ref("memtrack-zebraquill"))
    env = instance.make_env()

    seen = [env.reset()]
    while (following := env.step(None)) is not None:
        seen.append(following)
        assert len(seen) <= 20

    assert len(seen) == 6
    for number, observation in enumerate(seen[:3], start=1):
        assert f"zq0{number}" in observation.text
        assert observation.unit is None
    for observation, unit, question in zip(seen[3:], instance.units, QUESTIONS, strict=True):
        assert observation.unit == unit.probe_id
        assert question.strip() in observation.text
    # A new environment starts from the beginning.
    assert instance.make_env().reset() == seen[0]


# A whole run

READING = [
    ("list_channels", {}),
    ("get_unread_messages", {}),
    ("get_channel_messages", {"channel": "ovens"}),
    ("get_channel_messages", {"channel": "tickets"}),
    ("list_tickets", {}),
    ("get_ticket", {"ticket_id": "T-1"}),
    # The agent's own ticket comes first, so that of the Linear event is the second.
    ("get_ticket", {"ticket_id": "T-2"}),
    ("list_remote_git_repositories", {}),
    ("create_ticket", {"title": "Sweep", "description": "floor", "team": "Dough"}),
]
# What shows which step a conversation has reached, in the order of the steps.
MARKS = ["zq01", "zq02", "zq03", "PENDING1", "PENDING2", "PENDING3"]


def latest_step(messages: Sequence[Message]) -> tuple[int, int]:
    """The step of the latest observation, and where that observation is."""
    for at in reversed(range(len(messages))):
        if messages[at].role == "user":
            found = [number for number, mark in enumerate(MARKS) if mark in messages[at].content]
            if found:
                return max(found), at
    raise AssertionError("no observation")


def agent(messages: list[Message]) -> Message:
    """Call every reading tool, then end the step."""
    step, at = latest_step(messages)
    replies = sum(message.role == "assistant" for message in messages[at:])
    if replies == 0:
        return use(*READING)
    if replies > 1:
        return say("I am stuck.")
    if step < 3:
        return use(("done", {}))
    text = f"reply {step - 2}"
    args = {"status": "answered", "answer": text, "citations": [], "confidence": 0.5}
    return use(("submit_answer", args))


@pytest.mark.parametrize("reset", ["none", "n_steps:2"])
def test_an_episode_runs_and_shows_nothing_hidden_or_early(tmp_path: Path, reset: str) -> None:
    data_dir = tmp_path / "data"
    write_zip(data_dir)
    adapter = Memtrack()
    (found,) = adapter.instances(data_dir, {"context_reset": reset}, seed=5)
    instance = adapter.load_env(data_dir, found)
    model = FakeModel(agent)

    with ResultStore(tmp_path / "run") as store:
        deps = QADeps(
            store=store,
            client=model,
            traces=TraceWriter(tmp_path / "traces"),
            snapshots_dir=tmp_path / "snapshots",
            make_memory=lambda: FolderMemory("raw", tmp_path / "work"),
        )
        job = EnvJob(
            run_id="run-1",
            benchmark="memtrack",
            arm="folder-raw",
            instance_id=found.instance_id,
            instance=instance,
            repeats=1,
            seed=5,
            limits=Limits(),
        )
        run_env_instance(job, deps)

        rows = {row["probe_id"]: row for row in store.query("SELECT * FROM attempts")}

    unit_ids = [f"memtrack-zebraquill-q{n}" for n in (1, 2, 3)]
    assert sorted(rows) == unit_ids
    for number, unit in enumerate(unit_ids, start=1):
        assert rows[unit]["error"] is None
        assert rows[unit]["budget_exhausted"] is False
        assert rows[unit]["answer_text"] == f"reply {number}"

    assert len(model.calls) == 2 * len(MARKS)
    for call in model.calls:
        step, _ = latest_step(call.messages)
        shown = json.dumps(
            [message.model_dump() for message in call.messages]
            + [spec.model_dump() for spec in call.tools],
            ensure_ascii=False,
        )
        assert "LEAK" not in shown, step
        assert "zebraquill" not in shown, step
        for later in MARKS[step + 1 :]:
            assert later not in shown, (step, later)

    # The tools did answer: at the last step their results hold the history.
    results = [message.content for message in model.calls[-1].messages if message.role == "tool"]
    assert any("zq01 the oven is cold" in one for one in results)
    assert any("zq03 I can help" in one for one in results)
    assert any("zq02 it stays cold" in one for one in results)
    # And the context was cleared, or not, as the options say.
    last = " ".join(message.content for message in model.calls[-1].messages)
    assert ("PENDING1" in last) is (reset == "none")


# Playing only the first events

# In time order: cut01 to cut07. The file lists them shuffled, so that a cut in file order differs.
BY_TIME = [
    event("20250401T0900", "slack", channel="#ovens", sender="mira", message="cut01 cold oven"),
    event(
        "20250401T1000",
        "linear",
        title="Fix the oven",
        description="cut02 it stays cold",
        team="Dough",
        lead="mira",
    ),
    event("20250401T1100", "git", author="ines", message="cut03 swap the fuse"),
    event(
        "20250401T1200",
        "slack",
        thread_of="20250401T1000",
        replies=[{"sender": "ines", "message": "cut04 I can help"}],
    ),
    # The same title: it changes the ticket of cut02.
    event(
        "20250401T1300",
        "linear",
        title="Fix the oven",
        description="cut05 the fuse is swapped",
        team="Dough",
        lead="ines",
    ),
    event("20250401T1400", "slack", channel="#cellar", sender="mira", message="cut06 damp flour"),
    event(
        "20250401T1500",
        "linear",
        title="Dry the store",
        description="cut07 open a window",
        team="Dough",
        lead="mira",
    ),
]
SHUFFLED = [BY_TIME[at] for at in (5, 1, 6, 3, 0, 4, 2)]
CUT_MARKS = [f"cut0{number}" for number in range(1, 8)]


def options_of(**values: Any) -> MemtrackOptions:
    """Options that have to be accepted."""
    try:
        return MemtrackOptions(**values)
    except ValueError as error:
        pytest.fail(f"good options are refused: {error}")


def listed(data_dir: Path, opts: dict[str, Any], seed: int = 1) -> list[InstanceRef]:
    """The instances for options that have to be accepted."""
    try:
        return Memtrack().instances(data_dir, opts, seed)
    except ValueError as error:
        pytest.fail(f"good options are refused: {error}")


def loaded(data_dir: Path, opts: dict[str, Any]) -> EnvInstance:
    (found,) = listed(data_dir, opts)
    return Memtrack().load_env(data_dir, found)


def played(instance: EnvInstance) -> list[Observation]:
    """Every observation of an episode in which nothing is done."""
    env = instance.make_env()
    seen = [env.reset()]
    while (following := env.step(None)) is not None:
        seen.append(following)
        assert len(seen) <= 40
    return seen


def marks_in(text: str) -> set[str]:
    return {mark for mark in CUT_MARKS if mark in text}


@pytest.mark.parametrize("limit", [1, 12, 500])
def test_max_events_is_an_option(limit: int) -> None:
    assert options_of(max_events=limit).model_dump()["max_events"] == limit


def test_max_events_may_be_given_as_none(tmp_path: Path) -> None:
    write_zip(tmp_path)

    assert options_of(max_events=None).model_dump()["max_events"] is None
    assert [one.stratum for one in listed(tmp_path, {"max_events": None})] == ["none"]


@pytest.mark.parametrize("limit", [0, -1, -12])
def test_max_events_below_one_is_refused(tmp_path: Path, limit: int) -> None:
    write_zip(tmp_path)
    # The option is known, so what is refused below is its value.
    options_of(max_events=1)

    with pytest.raises(ValueError):
        MemtrackOptions(max_events=limit)
    with pytest.raises(ValueError):
        Memtrack().instances(tmp_path, {"max_events": limit}, seed=1)


def test_the_data_file_is_the_same_with_max_events() -> None:
    try:
        files = Memtrack().files({"max_events": 12})
    except ValueError as error:
        pytest.fail(f"good options are refused: {error}")

    assert [one.path for one in files] == ["Memtrak.zip"]


@pytest.mark.parametrize(
    ("opts", "stratum"),
    [
        ({"max_events": 3}, "none events:3"),
        ({"max_events": 1, "context_reset": "none"}, "none events:1"),
        ({"max_events": 12, "context_reset": "n_steps:4"}, "n_steps:4 events:12"),
        ({"max_events": 500, "context_reset": "n_steps:30"}, "n_steps:30 events:500"),
    ],
)
def test_the_stratum_carries_the_reset_and_the_limit(
    tmp_path: Path, opts: dict[str, Any], stratum: str
) -> None:
    write_zip(tmp_path, ["zebraquill", "other"])

    refs = listed(tmp_path, opts)

    assert [one.stratum for one in refs] == [stratum, stratum]


@pytest.mark.parametrize("reset", ["none", "n_steps:4", "n_steps:30"])
@pytest.mark.parametrize("limit", [2, 12])
def test_the_context_reset_of_a_cut_instance_is_the_reset_alone(
    tmp_path: Path, reset: str, limit: int
) -> None:
    write_zip(tmp_path, history=SHUFFLED)

    instance = loaded(tmp_path, {"context_reset": reset, "max_events": limit})

    assert instance.context_reset == reset


@pytest.mark.parametrize(("stratum", "events"), [("none events:2", 2), ("n_steps:4 events:5", 5)])
def test_load_env_reads_the_limit_from_the_stratum(
    tmp_path: Path, stratum: str, events: int
) -> None:
    write_zip(tmp_path, history=SHUFFLED)

    instance = Memtrack().load_env(tmp_path, ref("memtrack-zebraquill", stratum))

    assert instance.context_reset == stratum.split()[0]
    assert len(played(instance)) == events + len(QUESTIONS)


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 6])
def test_the_first_events_in_time_order_are_played_then_every_question(
    tmp_path: Path, limit: int
) -> None:
    write_zip(tmp_path, history=SHUFFLED)
    instance = loaded(tmp_path, {"max_events": limit})

    seen = played(instance)

    assert len(seen) == limit + len(QUESTIONS)
    for number, observation in enumerate(seen[:limit], start=1):
        assert observation.unit is None
        assert f"Notification src-{number:04d}\n" in observation.text
        assert marks_in(observation.text) == {f"cut0{number}"}
    for observation, unit, question in zip(seen[limit:], instance.units, QUESTIONS, strict=True):
        assert observation.unit == unit.probe_id
        assert question.strip() in observation.text
        assert marks_in(observation.text) == set()
    # A second episode of the same instance is cut in the same way.
    assert played(instance) == seen


@pytest.mark.parametrize("limit", [1, 3, 500])
def test_the_questions_do_not_depend_on_the_limit(tmp_path: Path, limit: int) -> None:
    # The answers are in events that the smaller limits leave out.
    write_zip(tmp_path, answers=["cut05", "cut06", "cut07"], history=SHUFFLED)
    whole = loaded(tmp_path, {})

    cut = loaded(tmp_path, {"max_events": limit})

    assert cut.units == whole.units
    assert [one.probe_id for one in cut.units] == [f"memtrack-zebraquill-q{n}" for n in (1, 2, 3)]
    assert [one.gold_answers for one in cut.units] == [["cut05"], ["cut06"], ["cut07"]]


@pytest.mark.parametrize("limit", [7, 8, 500])
def test_an_instance_within_the_limit_is_unchanged(tmp_path: Path, limit: int) -> None:
    write_zip(tmp_path, history=SHUFFLED)
    whole = played(loaded(tmp_path, {}))

    assert len(whole) == 10
    assert played(loaded(tmp_path, {"max_events": limit})) == whole


def read_everything(env: Environment) -> str:
    """What all the reading tools return, errors included."""
    calls: list[tuple[str, dict[str, Any]]] = [
        ("get_unread_messages", {}),
        ("list_channels", {}),
        ("get_channel_messages", {"channel": "ovens", "limit": 200}),
        ("get_channel_messages", {"channel": "tickets", "limit": 200}),
        ("get_channel_messages", {"channel": "cellar", "limit": 200}),
        ("list_tickets", {}),
        ("get_ticket", {"ticket_id": "T-1"}),
        ("get_ticket", {"ticket_id": "T-2"}),
        ("list_remote_git_repositories", {}),
    ]
    return "\n".join(env.call(tool, args).content for tool, args in calls)


# The titles of the tickets and the names of the channels that exist after so many events.
@pytest.mark.parametrize(
    ("limit", "there", "not_yet"),
    [
        (1, ["cut01", "ovens"], ["Fix the oven", "Dry the store", "#cellar"]),
        (2, ["cut01", "cut02", "Fix the oven"], ["Dry the store"]),
        (4, ["cut01", "cut02", "cut04", "Fix the oven"], ["Dry the store"]),
        (5, ["cut01", "cut04", "cut05"], ["Dry the store"]),
        (6, ["cut01", "cut04", "cut05", "cut06", "cellar"], ["Dry the store"]),
    ],
)
def test_no_tool_shows_the_events_after_the_limit(
    tmp_path: Path, limit: int, there: list[str], not_yet: list[str]
) -> None:
    write_zip(tmp_path, history=SHUFFLED)
    env = loaded(tmp_path, {"max_events": limit}).make_env()
    env.reset()
    steps = 1

    while True:
        shown = read_everything(env)
        assert marks_in(shown) <= set(CUT_MARKS[:limit]), steps
        for text in not_yet:
            assert text not in shown, (steps, text)
        if env.step(None) is None:
            break
        steps += 1
        assert steps <= 40

    assert steps == limit + len(QUESTIONS)
    for text in there:
        assert text in shown, text
    if limit < 6:
        channels = json.loads(env.call("list_channels", {}).content)
        assert "cellar" not in json.dumps(channels)


LATE = "20250501T0900"  # after every event of BY_TIME
BAD_EVENTS = {
    "unknown platform": event(LATE, "jira", title="x"),
    "ticket without title": event(LATE, "linear", description="x"),
    "reply to nothing": event(
        LATE, "slack", thread_of="20240101T0000", replies=[{"sender": "a", "message": "b"}]
    ),
    "bad time": event("soon", "git", message="x"),
}


@pytest.mark.parametrize("bad", list(BAD_EVENTS))
def test_a_bad_event_after_the_limit_is_still_an_error(tmp_path: Path, bad: str) -> None:
    write_zip(tmp_path, history=[BAD_EVENTS[bad], *SHUFFLED])
    (found,) = listed(tmp_path, {"max_events": 1})

    with pytest.raises(ValueError):
        Memtrack().load_env(tmp_path, found)


@pytest.mark.parametrize("n", [1, 4, 9])
def test_the_sample_does_not_depend_on_the_limit_or_the_reset(tmp_path: Path, n: int) -> None:
    write_zip(tmp_path, [*MANY, "2"])

    for seed in range(12):
        expected = ids(tmp_path, {"n": n}, seed)
        for more in (
            {"max_events": 1},
            {"max_events": 12},
            {"max_events": 12, "context_reset": "n_steps:4"},
            {"max_events": 99, "context_reset": "n_steps:3"},
        ):
            found = listed(tmp_path, {"n": n, **more}, seed)
            assert [one.instance_id for one in found] == expected, (seed, more)


@pytest.mark.parametrize("limit", [3, 12, 250])
def test_the_notes_say_that_only_the_first_events_are_played(limit: int) -> None:
    adapter = Memtrack()
    usual = adapter.notes({})

    notes = adapter.notes({"max_events": limit, "context_reset": "n_steps:4"})

    assert len(notes) == 3
    assert notes[:2] == usual
    third = " ".join(notes[2].split()).lower()
    assert re.search(rf"\b{limit}\b", third), third
    for part in ("first", "event", "question", "answer"):
        assert part in third, part
    assert adapter.notes({"max_events": None}) == usual


@pytest.mark.parametrize("reset", ["none", "n_steps:2"])
def test_a_cut_episode_runs_and_never_shows_the_events_left_out(tmp_path: Path, reset: str) -> None:
    data_dir = tmp_path / "data"
    write_zip(data_dir)
    instance = loaded(data_dir, {"context_reset": reset, "max_events": 2})
    model = FakeModel(agent)

    with ResultStore(tmp_path / "run") as store:
        deps = QADeps(
            store=store,
            client=model,
            traces=TraceWriter(tmp_path / "traces"),
            snapshots_dir=tmp_path / "snapshots",
            make_memory=lambda: FolderMemory("raw", tmp_path / "work"),
        )
        job = EnvJob(
            run_id="run-1",
            benchmark="memtrack",
            arm="folder-raw",
            instance_id="memtrack-zebraquill",
            instance=instance,
            repeats=1,
            seed=5,
            limits=Limits(),
        )
        run_env_instance(job, deps)

        rows = {row["probe_id"]: row for row in store.query("SELECT * FROM attempts")}

    assert {probe: (row["error"], row["answer_text"]) for probe, row in rows.items()} == {
        f"memtrack-zebraquill-q{n}": (None, f"reply {n}") for n in (1, 2, 3)
    }
    # Two calls for each of 2 events and 3 questions.
    assert len(model.calls) == 10
    for call in model.calls:
        shown = json.dumps([message.model_dump() for message in call.messages], ensure_ascii=False)
        assert "zq03" not in shown
    last = " ".join(message.content for message in model.calls[-1].messages)
    assert ("PENDING1" in last) is (reset == "none")


def test_the_smoke_options_play_one_instance_cut_to_twelve_events(tmp_path: Path) -> None:
    history = [
        event(f"202504{day:02d}T0900", "git", message=f"commit {day}") for day in range(20, 0, -1)
    ]
    write_zip(tmp_path, MANY, history=history)

    refs = listed(tmp_path, SMOKE_OPTIONS["memtrack"])
    assert len(refs) == 1
    found = refs[0]
    instance = Memtrack().load_env(tmp_path, found)
    seen = played(instance)

    assert found.stratum == "n_steps:4 events:12"
    assert instance.context_reset == "n_steps:4"
    assert len(seen) == 12 + len(QUESTIONS)
    assert "commit 12" in seen[11].text
    assert seen[12].unit == f"{found.instance_id}-q1"


# The shortest cases of each mix of tools


def history_of(length: int, platforms: Sequence[str]) -> list[dict[str, Any]]:
    """`length` events; the first ones are of `platforms`, the rest of the last of them."""
    data: dict[str, dict[str, Any]] = {
        "git": {"message": "commit"},
        "slack": {"channel": "#ovens", "sender": "mira", "message": "cold"},
        "linear": {"title": "Fix the oven", "team": "Dough"},
    }
    chosen = [platforms[min(k, len(platforms) - 1)] for k in range(length)]
    return [
        event(f"202503{k + 1:02d}T0900", platform, **data[platform])
        for k, platform in enumerate(chosen)
    ]


def write_cases(data_dir: Path, cases: dict[str, tuple[int, Sequence[str]]]) -> None:
    """A zip with one case for each name: (number of events, the platforms of the first ones)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(data_dir / "Memtrak.zip", "w") as archive:
        for name, (length, platforms) in cases.items():
            history_path = f"histories/{name}.json"
            text = config_text(name, history_path, QUESTIONS, ANSWERS)
            archive.writestr(f"Memtrak/test_configs/config_{name}.yaml", text)
            history = history_of(length, platforms)
            archive.writestr(f"Memtrak/{history_path}", json.dumps(history))


# Git with anything else counts as Git; Slack with Linear, without Git, as Slack.
CASES: dict[str, tuple[int, Sequence[str]]] = {
    "g_long": (12, ["git"]),
    "g_mid": (9, ["linear", "slack", "git"]),
    "g_short": (4, ["slack", "git", "linear"]),
    "l_long": (10, ["linear"]),
    "l_short": (8, ["linear"]),
    "s_long": (7, ["linear", "slack"]),
    "s_mid": (5, ["slack"]),
    "s_short": (3, ["slack", "linear"]),
}
# First the shortest of each mix (3, 4 and 8 events), then the shortest of the rest.
TAKEN = ["s_short", "g_short", "l_short", "s_mid", "s_long", "g_mid", "l_long", "g_long"]


@pytest.mark.parametrize("shortest", [1, 2, 3, 4, 5, 6, 7, 8, 99])
def test_the_shortest_cases_of_every_mix_of_tools(tmp_path: Path, shortest: int) -> None:
    write_cases(tmp_path, CASES)
    expected = sorted(f"memtrack-{name}" for name in TAKEN[:shortest])

    for seed in (0, 5):
        refs = listed(tmp_path, {"shortest": shortest}, seed)

        assert [one.instance_id for one in refs] == expected
        assert {one.stratum for one in refs} == {"none"}
        assert {one.benchmark for one in refs} == {"memtrack"}


@pytest.mark.parametrize(
    ("shortest", "expected"),
    [
        (1, ["beta"]),
        (2, ["beta", "zeta"]),
        (3, ["alpha", "beta", "zeta"]),
        (4, ["alpha", "beta", "gamma", "zeta"]),
    ],
)
def test_equally_long_cases_are_taken_by_instance_id(
    tmp_path: Path, shortest: int, expected: list[str]
) -> None:
    # One mix: beta and zeta have 3 events, alpha and gamma 4.
    cases = {"zeta": 3, "gamma": 4, "beta": 3, "alpha": 4}
    write_cases(tmp_path, {name: (length, ["slack"]) for name, length in cases.items()})

    refs = listed(tmp_path, {"shortest": shortest})

    assert [one.instance_id for one in refs] == [f"memtrack-{name}" for name in expected]


def test_the_first_of_two_mixes_of_one_length_is_taken_by_instance_id(tmp_path: Path) -> None:
    write_cases(tmp_path, {"b_git": (3, ["git"]), "a_slack": (3, ["slack"])})

    refs = listed(tmp_path, {"shortest": 1})

    assert [one.instance_id for one in refs] == ["memtrack-a_slack"]


def test_the_length_is_taken_before_max_events_and_the_stratum_is_the_usual_one(
    tmp_path: Path,
) -> None:
    write_cases(tmp_path, CASES)

    refs = listed(tmp_path, {"shortest": 4, "max_events": 1, "context_reset": "n_steps:3"})

    assert [one.instance_id for one in refs] == sorted(f"memtrack-{name}" for name in TAKEN[:4])
    assert {one.stratum for one in refs} == {"n_steps:3 events:1"}


def test_cases_that_are_left_out_stay_left_out_of_the_shortest(tmp_path: Path) -> None:
    cases: dict[str, tuple[int, Sequence[str]]] = {
        "2": (1, ["slack"]),
        "kaggle_sdk_crisis": (1, ["git"]),
        "kept": (9, ["slack"]),
    }
    write_cases(tmp_path, cases)

    refs = listed(tmp_path, {"shortest": 5})

    assert [one.instance_id for one in refs] == ["memtrack-kept"]


def test_shortest_is_at_least_one_and_excludes_n(tmp_path: Path) -> None:
    write_cases(tmp_path, CASES)
    assert len(listed(tmp_path, {"shortest": 1})) == 1

    for options in ({"shortest": 0}, {"shortest": -1}, {"shortest": 2, "n": 2}):
        with pytest.raises(ValueError):
            Memtrack().instances(tmp_path, options, seed=1)
