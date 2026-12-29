"""Tests for `memh.ui.draft`: what New run offers, the plan of a draft, and its `run.yaml`.

The benchmarks keep their names, but their data files are invented, and no model server is asked:
`reachable` is a fake, and the tests of the real question use servers of their own on 127.0.0.1.
`memh.ui.draft` is imported where it is used, so that each test fails by itself while the module
is missing.
"""

import hashlib
import json
import socket
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

import memh.plan  # noqa: F401  (registers the benchmarks)
from memh.benchmarks.base import DataFile, get_adapter
from memh.config import ModelEndpoint, RunConfig, arm_name, load_config
from memh.sizes import SIZED

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
RAW, CUR = "folder-raw", "folder-curated"
NO_VERDICT = "No verdict without a memory of your own, only a comparison of the folders."
SHORTENED = "Shortened histories are easier. Do not compare with published results."
NO_CONFIG = "Start memh ui with a run.yaml, which names the models."
BUSY = "A run is in progress. Stop it or wait for it to finish."
NO_BENCHMARK = "Choose a benchmark."
NO_MEMORY = "Choose a memory."
NOT_GENERATED = "The own suites are not generated yet. Run memh gen once."
NO_PART = "The chosen memories do not take part in the chosen benchmarks."
FIELDS = list(RunConfig.model_fields)

# The invented files: name and bytes. The second of a list is what the full size needs on top
# of BEAM's; LoCoMo has two files for every size.
LOCOMO_FILES = [("talks.json", 1_200_000), ("key.json", 700_000)]
ONE_FILE = 2_900_000


def data_file(benchmark: str, path: str, size: int | None) -> DataFile:
    return DataFile(
        url=f"https://example.invalid/{benchmark}/{path}",
        sha256=hashlib.sha256(f"{benchmark}/{path}".encode()).hexdigest(),
        path=path,
        licence="MIT",
        size=size,
    )


def files_of(benchmark: str, opts: dict[str, Any]) -> list[DataFile]:
    if benchmark == "locomo":
        return [data_file(benchmark, path, size) for path, size in LOCOMO_FILES]
    files = [data_file(benchmark, "set.bin", ONE_FILE)]
    if benchmark == "beam" and "1m" in opts.get("tiers", []):
        files.append(data_file(benchmark, "long/more.bin", 2_900_000))
    return files


@pytest.fixture(autouse=True)
def invented_files(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SIZED:
        if name != "custom":
            monkeypatch.setattr(
                get_adapter(name), "files", lambda opts, name=name: files_of(name, opts)
            )
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("all_proxy", raising=False)


def have(
    data_root: Path, benchmark: str, files: Sequence[DataFile], sha: str | None = None
) -> None:
    """Put files there and record them; their content does not fit the hash, which is not read."""
    manifest_path = data_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for file in files:
        target = data_root / benchmark / file.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"not the content")
        manifest[f"{benchmark}/{file.path}"] = {
            "url": file.url,
            "sha256": sha or file.sha256,
            "licence": file.licence,
            "size": 15,
            "fetched_at": "2026-01-02T03:04:05+00:00",
        }
    data_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest))


def ready(data_root: Path, *benchmarks: str) -> None:
    for name in benchmarks:
        have(data_root, name, files_of(name, {}))


def freeze(data_root: Path, suite: str, seed: int) -> None:
    path = data_root / "custom" / f"{suite}-s{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("frozen\n")


def endpoint(model: str, url: str = "http://127.0.0.1:4000/v1", **more: Any) -> dict[str, Any]:
    return {"base_url": url, "model": model} | more


def config(**changes: Any) -> RunConfig:
    data: dict[str, Any] = {
        "run_name": "mine",
        "models": {
            "agent": endpoint("agent-m"),
            "judge": endpoint("judge-m", "http://10.0.0.7:8080/v1"),
        },
        "arms": [{"type": "folder", "variant": "raw"}],
        "benchmarks": {"locomo": {}},
    }
    return RunConfig.model_validate(data | changes)


def external(name: str, **more: Any) -> dict[str, Any]:
    return {
        "type": "external",
        "name": name,
        "mcp": f"stdio:{name}-mem serve",
        "control": "http://localhost:7801",
    } | more


def yes(endpoint: ModelEndpoint) -> bool:
    return True


def new_run(
    tmp_path: Path,
    cfg: RunConfig | None = None,
    *,
    reachable: Any = yes,
    default: bool = False,
    **more: Any,
) -> Any:
    from memh.ui.draft import NewRun

    roots = (tmp_path / "data", tmp_path / "runs")
    if default:
        return NewRun(cfg, *roots)
    return NewRun(cfg, *roots, reachable=reachable, **more)


def draft(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "first",
        "sizes": {"locomo": "small"},
        "arms": [RAW, CUR],
        "repeats": 1,
        "judging": "during",
    }
    return base | changes


def parts(read: float, answer: float, judge: float) -> Any:
    wanted = {"read": read, "answer": answer, "judge": judge, "total": read + answer + judge}
    return pytest.approx(wanted, abs=1)


# What can be chosen


def test_the_four_sizes_are_described(tmp_path: Path) -> None:
    state = new_run(tmp_path, config()).state(None)

    assert state["sizes"] == [
        {
            "id": "small",
            "name": "Small",
            "time": "about 30 min each",
            "text": "A few questions of every type. Shows where a memory breaks, not who wins.",
        },
        {
            "id": "medium",
            "name": "Medium",
            "time": "up to 1 h each",
            "text": "Twice the breadth or depth. Good for comparing two versions of a memory.",
        },
        {
            "id": "large",
            "name": "Large",
            "time": "up to 3 h each",
            "text": "Enough questions for a verdict, with longer histories. Run it overnight.",
        },
        {
            "id": "full",
            "name": "Full",
            "time": "hours to days each",
            "text": "Everything in the benchmark, nothing cut. For results you want to publish.",
        },
    ]


def test_every_benchmark_is_offered_with_its_sizes(tmp_path: Path) -> None:
    state = new_run(tmp_path, config()).state(None)
    by_id = {one["id"]: one for one in state["benchmarks"]}

    assert [one["id"] for one in state["benchmarks"]] == list(SIZED)
    for name, one in by_id.items():
        assert (one["name"], one["tests"], one["unit"]) == (
            SIZED[name].name,
            SIZED[name].tests,
            SIZED[name].unit,
        )
        assert list(one["sizes"]) == ["small", "medium", "large", "full"]
        for size, entry in one["sizes"].items():
            plan = SIZED[name].plans[size]
            assert set(entry) == {"questions", "sources", "how", "data", "download_mb"}
            assert (entry["questions"], entry["sources"], entry["how"]) == (
                plan.questions,
                plan.sources,
                plan.how,
            )
    assert by_id["locomo"]["types"] == [
        "One fact",
        "Combined facts",
        "Time",
        "Open question",
        "Misleading",
    ]
    # Several categories share a name, which is given once.
    assert by_id["hipporag"]["types"] == [
        "Two steps",
        "Three steps",
        "Four steps",
        "Bridge",
        "Comparison",
        "Bridge and comparison",
        "Inference",
    ]
    assert by_id["custom"]["types"] == []
    assert by_id["pmbench"]["unit"] == "days"


def test_a_size_is_ready_only_with_every_file_and_its_hash(tmp_path: Path) -> None:
    data = tmp_path / "data"
    ready(data, "triggerbench")
    have(data, "locomo", files_of("locomo", {})[:1])  # the other file is not there
    have(data, "memconflict", files_of("memconflict", {}), sha="0" * 64)  # another hash
    hipporag = files_of("hipporag", {})
    have(data, "hipporag", hipporag)
    (data / "hipporag" / hipporag[0].path).unlink()  # recorded, but gone
    other = data / "memtrack" / "set.bin"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"there, but not recorded")
    ready(data, "beam")  # the file of the 100K tier, not that of the 1M tier

    state = new_run(tmp_path, config()).state(None)
    by_id = {one["id"]: one for one in state["benchmarks"]}

    def seen(name: str, size: str) -> tuple[str, Any]:
        entry = by_id[name]["sizes"][size]
        return entry["data"], entry["download_mb"]

    assert by_id["triggerbench"]["data"] == "ready"
    assert seen("triggerbench", "full") == ("ready", 0)
    # 700,000 bytes are missing; 2,900,000 are 3 MB rounded up.
    assert by_id["locomo"]["data"] == "missing"
    assert seen("locomo", "small") == ("missing", 1)
    assert seen("memconflict", "medium") == ("missing", 3)
    assert seen("hipporag", "small") == ("missing", 3)
    assert seen("memtrack", "small") == ("missing", 3)
    assert seen("longmemeval", "large") == ("missing", 3)
    # The benchmark's own state is that of small.
    assert by_id["beam"]["data"] == "ready"
    assert seen("beam", "large") == ("ready", 0)
    assert seen("beam", "full") == ("missing", 3)


def test_the_download_of_an_unknown_size_is_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [data_file("locomo", "a", 1_200_000), data_file("locomo", "b", None)]
    monkeypatch.setattr(get_adapter("locomo"), "files", lambda opts: files)
    offered = new_run(tmp_path, config())

    by_id = {one["id"]: one for one in offered.state(None)["benchmarks"]}
    plan = offered.plan(draft(), None)

    assert by_id["locomo"]["sizes"]["small"]["data"] == "missing"
    assert by_id["locomo"]["sizes"]["small"]["download_mb"] is None
    assert plan["download_mb"] is None


def test_data_that_has_arrived_is_seen(tmp_path: Path) -> None:
    offered = new_run(tmp_path, config())
    assert offered.plan(draft(), None)["start"]["ok"] is False

    ready(tmp_path / "data", "locomo")

    assert offered.plan(draft(), None)["start"] == {"ok": True, "reason": None}


def test_own_suites_are_not_generated_without_frozen_files(tmp_path: Path) -> None:
    freeze(tmp_path / "data", "provenance", 9)  # another seed than the run's

    state = new_run(tmp_path, config(seed=4)).state(None)
    custom = state["benchmarks"][-1]

    assert custom["id"] == "custom"
    assert custom["data"] == "not_generated"
    assert {entry["data"] for entry in custom["sizes"].values()} == {"not_generated"}
    assert "custom" not in state["draft"]["sizes"]


def test_own_suites_are_ready_once_frozen_for_the_seed(tmp_path: Path) -> None:
    freeze(tmp_path / "data", "commitments", 4)

    state = new_run(tmp_path, config(seed=4)).state(None)

    assert state["benchmarks"][-1]["data"] == "ready"
    assert state["draft"]["sizes"] == {"custom": "small"}


@pytest.mark.parametrize(
    ("frozen", "state"),
    [
        ([("provenance", 4), ("commitments", 4)], "ready"),
        ([("provenance", 4)], "not_generated"),
        ([("provenance", 4), ("commitments", 9)], "not_generated"),
        ([], "not_generated"),
    ],
)
def test_named_own_suites_are_ready_only_if_all_are_frozen(
    tmp_path: Path, frozen: list[tuple[str, int]], state: str
) -> None:
    for suite, seed in frozen:
        freeze(tmp_path / "data", suite, seed)
    freeze(tmp_path / "data", "augmentation", 4)  # frozen, but not named
    cfg = config(seed=4, benchmarks={"custom": {"suites": ["provenance", "commitments"]}})
    offered = new_run(tmp_path, cfg)

    assert offered.state(None)["benchmarks"][-1]["data"] == state
    said = offered.plan(draft(sizes={"custom": "small"}), None)["start"]["reason"]
    assert said == (None if state == "ready" else NOT_GENERATED)


def test_megabytes_are_millions_summed_and_then_rounded_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = {"locomo": [600_000, 600_000], "triggerbench": [1_300_000]}
    sizes |= {"beam": [39_000_000], "hipporag": [1_000_000], "memtrack": [1_000_001]}
    for name, parts_of in sizes.items():
        files = [data_file(name, f"f{i}", size) for i, size in enumerate(parts_of)]
        monkeypatch.setattr(get_adapter(name), "files", lambda opts, files=files: files)
    offered = new_run(tmp_path, config())

    by_id = {one["id"]: one for one in offered.state(None)["benchmarks"]}
    found = {name: by_id[name]["sizes"]["small"]["download_mb"] for name in sizes}
    plan = offered.plan(draft(sizes={"locomo": "small", "triggerbench": "small"}), None)

    # 1.2, 1.3, 39, 1 and 1.000001 million bytes.
    assert found == {"locomo": 2, "triggerbench": 2, "beam": 39, "hipporag": 1, "memtrack": 2}
    assert plan["download_mb"] == 3  # 2.5 million together; rounded one by one it would be 4


def test_only_the_size_of_a_missing_file_has_to_be_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [data_file("locomo", "a", None), data_file("locomo", "b", 4_200_000)]
    monkeypatch.setattr(get_adapter("locomo"), "files", lambda opts: files)
    have(tmp_path / "data", "locomo", files[:1])

    assert new_run(tmp_path, config()).plan(draft(), None)["download_mb"] == 5


# Options that change which files are needed


def files_by_key(monkeypatch: pytest.MonkeyPatch) -> list[DataFile]:
    """LoCoMo as it is: the corrected key is a file of its own."""
    talks = data_file("locomo", "talks.json", 1_200_000)
    key = data_file("locomo", "key.json", 2_000_000)
    monkeypatch.setattr(
        get_adapter("locomo"),
        "files",
        lambda opts: [talks, key] if opts.get("corrected_key", True) else [talks],
    )
    return [talks, key]


def test_the_options_of_a_size_hold_those_of_the_configuration_that_are_kept(
    tmp_path: Path,
) -> None:
    cfg = config(
        benchmarks={
            "locomo": {"corrected_key": False, "size": "full"},
            "longmemeval": {"setting": "M", "n_per_type": 5, "protocols": ["native"]},
        }
    )
    offered = new_run(tmp_path, cfg)

    assert offered.options("locomo", "small") == {"corrected_key": False}
    assert offered.options("longmemeval", "medium") == {
        "setting": "S",
        "n_per_type": 2,
        "protocols": ["native"],
    }
    # Not in the configuration: those of the size alone.
    assert offered.options("memconflict", "small") == {"personas": 3, "n_per_type": 1}
    assert new_run(tmp_path, None).options("locomo", "small") == {}


def test_the_options_of_own_suites_hold_those_that_the_configuration_names(tmp_path: Path) -> None:
    cfg = config(benchmarks={"custom": {"suites": ["commitments"], "episodes": 3}})

    assert new_run(tmp_path, cfg).options("custom", "small") == {
        "suites": ["commitments"],
        "episodes": 2,
    }


def test_the_options_of_own_suites_hold_those_that_are_frozen(tmp_path: Path) -> None:
    freeze(tmp_path / "data", "provenance", 4)
    freeze(tmp_path / "data", "commitments", 4)
    freeze(tmp_path / "data", "augmentation", 9)
    offered = new_run(tmp_path, config(seed=4))

    options = offered.options("custom", "medium")
    made = offered.configure(draft(sizes={"custom": "medium"}))

    assert options == {"suites": made.benchmarks["custom"]["suites"], "episodes": 4}
    assert sorted(options["suites"]) == ["commitments", "provenance"]


@pytest.mark.parametrize(("corrected", "data", "mb"), [(False, "ready", 0), (True, "missing", 2)])
def test_the_data_follows_the_options_of_the_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrected: bool, data: str, mb: int
) -> None:
    talks, _ = files_by_key(monkeypatch)
    cfg = config(benchmarks={"locomo": {"corrected_key": corrected}})
    offered = new_run(tmp_path, cfg)

    # Nothing there: 3.2 million bytes with the key, 1.2 without.
    assert offered.plan(draft(), None)["download_mb"] == (4 if corrected else 2)
    have(tmp_path / "data", "locomo", [talks])
    entry = offered.state(None)["benchmarks"][1]["sizes"]["small"]
    plan = offered.plan(draft(), None)

    assert (entry["data"], entry["download_mb"]) == (data, mb)
    assert plan["download_mb"] == mb
    assert plan["start"]["ok"] is (data == "ready")


def arm_rows(state: dict[str, Any]) -> list[tuple[str, str, bool, bool]]:
    return [(a["id"], a["text"], a["external"], a["reads"]) for a in state["arms"]]


SAVED = "Every source is saved as a file. The agent only searches."
NOTES = "The agent reads everything and writes its own notes."
MCP = "Your memory system, connected over MCP."
OTHER = "From the configuration."


def mixed_arms() -> list[dict[str, Any]]:
    return [
        external("zeta"),
        {"type": "none"},
        {"type": "folder", "variant": "raw"},
        external("alpha"),
        {"type": "todo-ledger"},
        {"type": "folder", "variant": "curated+raw"},
        {"type": "folder", "variant": "raw", "semantic_search": True},
    ]


def test_the_folders_come_first_then_the_other_arms_in_their_order(tmp_path: Path) -> None:
    state = new_run(tmp_path, config(arms=mixed_arms())).state(None)

    assert arm_rows(state) == [
        (RAW, SAVED, False, False),
        (CUR, NOTES, False, True),
        ("zeta", MCP, True, True),
        ("none", OTHER, False, False),
        ("alpha", MCP, True, True),
        ("todo-ledger", OTHER, False, True),
        ("folder-curated+raw", OTHER, False, True),
        ("folder-raw+semantic", OTHER, False, False),
    ]
    # All but `none` and `todo-ledger`.
    assert sorted(state["draft"]["arms"]) == sorted(
        [RAW, CUR, "zeta", "alpha", "folder-curated+raw", "folder-raw+semantic"]
    )


def test_without_a_configuration_only_the_folders_are_offered(tmp_path: Path) -> None:
    calls: list[ModelEndpoint] = []
    offered = new_run(tmp_path, None, reachable=lambda one: calls.append(one) or True)

    state = offered.state(None)

    assert offered.models() is None
    assert state["models"] is None
    assert [a["id"] for a in state["arms"]] == [RAW, CUR]
    assert state["draft"] == {
        "name": "run",
        "sizes": {},
        "arms": [RAW, CUR],
        "repeats": 1,
        "judging": "during",
    }
    assert calls == []


def test_the_first_draft_takes_what_is_ready_and_is_planned(tmp_path: Path) -> None:
    ready(tmp_path / "data", "locomo", "beam", "pmbench")
    offered = new_run(tmp_path, config(run_name="nightly-7", repeats=3, judging="after"))

    state = offered.state("run-77")

    assert state["draft"] == {
        "name": "nightly-7",
        "sizes": {"locomo": "small", "pmbench": "small", "beam": "small"},
        "arms": [RAW, CUR],
        "repeats": 1,
        "judging": "during",
    }
    assert state["active"] == "run-77"
    assert state["plan"] == offered.plan(state["draft"], "run-77")
    assert state["plan"]["start"] == {"ok": False, "reason": BUSY}
    assert offered.state(None)["active"] is None


@pytest.mark.parametrize(
    ("run_name", "name"),
    [
        (".hidden", "hidden"),
        ("..a\nb\x00", "ab"),
        ("n" * 81, "n" * 80),
        ("...", "run"),
        ("- -", "run"),
    ],
)
def test_the_first_draft_repairs_a_run_name(tmp_path: Path, run_name: str, name: str) -> None:
    ready(tmp_path / "data", "locomo")

    state = new_run(tmp_path, config(run_name=run_name)).state(None)

    assert state["draft"]["name"] == name
    assert state["plan"]["start"] == {"ok": True, "reason": None}


# The models


def test_the_models_are_given_by_name_host_and_port(tmp_path: Path) -> None:
    offered = new_run(tmp_path, config(), reachable=lambda one: one.model == "agent-m")

    models = offered.models()

    assert models == {
        "agent": {"name": "agent-m", "at": "127.0.0.1:4000", "ok": True},
        "judge": {"name": "judge-m", "at": "10.0.0.7:8080", "ok": False},
    }
    assert offered.state(None)["models"] == models


def test_both_models_are_asked_at_the_same_time(tmp_path: Path) -> None:
    both = threading.Barrier(2, timeout=2)

    def reachable(one: ModelEndpoint) -> bool:
        both.wait()  # breaks if the other is not asked meanwhile
        return True

    models = new_run(tmp_path, config(), reachable=reachable).models()

    assert (models["agent"]["ok"], models["judge"]["ok"]) == (True, True)


def test_an_answer_of_a_server_is_kept_for_five_seconds(tmp_path: Path) -> None:
    now = [100.0]
    up = [True]
    asked: list[str] = []

    def reachable(one: ModelEndpoint) -> bool:
        asked.append(one.model)
        return up[0]

    offered = new_run(tmp_path, config(), reachable=reachable, clock=lambda: now[0])
    offered.models()
    up[0] = False
    now[0] = 104.9
    offered.state(None)
    offered.plan(draft(), None)

    assert offered.models()["agent"]["ok"] is True
    assert sorted(asked) == ["agent-m", "judge-m"]

    now[0] = 105.1
    models = offered.models()

    assert (models["agent"]["ok"], models["judge"]["ok"]) == (False, False)
    assert sorted(asked) == ["agent-m", "agent-m", "judge-m", "judge-m"]


@pytest.mark.parametrize(
    ("url", "at"),
    [
        ("https://api.example.com/v1", "api.example.com"),
        ("http://alice:s3cr3t@models.internal/v1?key=k", "models.internal"),
    ],
)
def test_an_address_without_a_port_is_given_without_one(tmp_path: Path, url: str, at: str) -> None:
    cfg = config(models={"agent": endpoint("agent-m", url), "judge": endpoint("judge-m")})

    assert new_run(tmp_path, cfg).models()["agent"]["at"] == at


class ModelServer(ThreadingHTTPServer):
    status = 200
    paths: list[str]


class Handler(BaseHTTPRequestHandler):
    server: ModelServer

    def do_GET(self) -> None:
        self.server.paths.append(self.path)
        self.send_response(self.server.status)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, format: str, *args: Any) -> None:
        pass


@contextmanager
def serving(status: int) -> Iterator[ModelServer]:
    server = ModelServer(("127.0.0.1", 0), Handler)
    server.status = status
    server.paths = []
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def two_servers(agent_port: int, judge_port: int) -> RunConfig:
    return config(
        models={
            "agent": endpoint("agent-m", f"http://127.0.0.1:{agent_port}/v1"),
            "judge": endpoint("judge-m", f"http://127.0.0.1:{judge_port}/api/openai"),
        }
    )


@pytest.mark.parametrize(
    ("status", "ok"),
    [(200, True), (401, True), (404, True), (499, True), (500, False), (503, False)],
)
def test_a_server_is_reached_if_it_answers_below_500(tmp_path: Path, status: int, ok: bool) -> None:
    with serving(status) as agent, serving(200) as judge:
        cfg = two_servers(agent.server_port, judge.server_port)

        models = new_run(tmp_path, cfg, default=True).models()

        assert (models["agent"]["ok"], models["judge"]["ok"]) == (ok, True)
        assert agent.paths == ["/v1/models"]
        assert judge.paths == ["/api/openai/models"]


def test_a_server_that_is_not_there_is_not_reached(tmp_path: Path) -> None:
    with serving(200) as judge:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]  # nobody listens here once it is closed

        models = new_run(tmp_path, two_servers(port, judge.server_port), default=True).models()

    assert (models["agent"]["ok"], models["judge"]["ok"]) == (False, True)


def test_a_server_that_does_not_answer_is_given_up_after_two_seconds(tmp_path: Path) -> None:
    found: list[dict[str, Any]] = []
    with socket.socket() as silent:  # takes the connection and never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        with serving(200) as judge:
            offered = new_run(
                tmp_path, two_servers(silent.getsockname()[1], judge.server_port), default=True
            )
            thread = threading.Thread(target=lambda: found.append(offered.models()), daemon=True)
            thread.start()
            thread.join(4)

    assert found, "no answer within 4 s"
    assert found[0]["agent"]["ok"] is False


# The estimate


def test_the_seconds_of_every_benchmark_and_their_sum(tmp_path: Path) -> None:
    offered = new_run(tmp_path, config())

    plan = offered.plan(draft(sizes={"locomo": "small", "triggerbench": "small"}), None)

    assert set(plan["seconds"]) == set(SIZED)
    # LoCoMo small: 55 sources, 20 questions, 2 arms of which 1 reads, judge checked on 20.
    #   read 55 * 15 = 825, answer 40 * 15.5 = 620, judge 40 * 4.5 + 20 * 12 = 420
    assert plan["seconds"]["locomo"] == parts(825, 620, 420)
    # TriggerBench small: 21 sources, 39 questions; rates 5, 13, 4.5.
    #   read 21 * 5 = 105, answer 78 * 13 = 1014, judge 78 * 4.5 + 240 = 591
    assert plan["seconds"]["triggerbench"] == parts(105, 1014, 591)
    # One that is not chosen is estimated as small: MemConflict has 48 sources, 12 questions.
    #   read 48 * 23 = 1104, answer 24 * 15.5 = 372, judge 24 * 4.5 + 240 = 348
    assert plan["seconds"]["memconflict"] == parts(1104, 372, 348)
    # The sum is over the chosen ones only.
    assert plan["sum"] == parts(930, 1634, 1011)
    assert plan["questions"] == 59  # 20 + 39, of one arm and one repeat


def test_arms_and_repeats_change_the_time_not_the_questions(tmp_path: Path) -> None:
    offered = new_run(tmp_path, config(judge_validation={"n": 50}))

    plan = offered.plan(draft(sizes={"locomo": "large"}, repeats=2), None)

    # LoCoMo large: 272 sources, 150 questions, 2 arms, 2 repeats, judge checked on 50.
    #   read 272 * 15 = 4080, answer 600 * 15.5 = 9300, judge 600 * 4.5 + 50 * 12 = 3300
    assert plan["seconds"]["locomo"] == parts(4080, 9300, 3300)
    assert plan["sum"] == parts(4080, 9300, 3300)
    assert plan["questions"] == 150


def test_measured_times_of_the_agent_are_used(tmp_path: Path) -> None:
    measured = {"size": "small", "read": [100, 10], "answer": [60, 3], "judge": [10, 5]}
    other = {"size": "small", "read": [9000, 1], "answer": [9000, 1], "judge": [9000, 1]}
    runs = {
        "r1": {"agent": "agent-m", "benchmarks": {"locomo": measured}},
        "r2": {"agent": "another-model", "benchmarks": {"locomo": other}},
    }
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "timings.json").write_text(json.dumps({"version": 1, "runs": runs}))

    plan = new_run(tmp_path, config()).plan(draft(), None)

    # Rates 10, 20 and 2: read 55 * 10, answer 40 * 20, judge 40 * 2 + 240.
    assert plan["seconds"]["locomo"] == parts(550, 800, 320)


def test_nothing_chosen_takes_no_time_and_has_no_yaml(tmp_path: Path) -> None:
    offered = new_run(tmp_path, config())

    plan = offered.plan(draft(sizes={}), None)

    assert plan["sum"] == parts(0, 0, 0)
    assert plan["questions"] == 0
    assert plan["download_mb"] == 0
    assert plan["yaml"] == ""
    assert offered.plan(draft(arms=[]), None)["yaml"] == ""


def test_the_download_is_that_of_the_chosen_sizes_that_are_missing(tmp_path: Path) -> None:
    offered = new_run(tmp_path, config())
    sizes = {"locomo": "small", "triggerbench": "small"}

    # 1,900,000 and 2,900,000 bytes.
    assert offered.plan(draft(sizes=sizes), None)["download_mb"] == 5
    assert offered.plan(draft(), None)["download_mb"] == 2
    ready(tmp_path / "data", "triggerbench", "beam")
    assert offered.plan(draft(sizes=sizes), None)["download_mb"] == 2
    assert offered.plan(draft(sizes={"beam": "large"}), None)["download_mb"] == 0
    assert offered.plan(draft(sizes={"beam": "full"}), None)["download_mb"] == 3


@pytest.mark.parametrize(
    ("sizes", "arms", "notices"),
    [
        ({"locomo": "small"}, [RAW, CUR], [NO_VERDICT, SHORTENED]),
        ({"locomo": "small"}, [RAW, "zeta"], [SHORTENED]),
        ({"locomo": "large"}, ["zeta"], [SHORTENED]),
        ({"longmemeval": "medium", "locomo": "full"}, ["alpha"], [SHORTENED]),
        ({"locomo": "full"}, [RAW], [NO_VERDICT]),
        ({"locomo": "full"}, ["zeta"], []),
        # Environments are not shortened in the sense of the notice.
        ({"memtrack": "small", "pmbench": "medium"}, ["zeta"], []),
        ({"memtrack": "small", "beam": "full"}, [CUR], [NO_VERDICT]),
        # While no benchmark is chosen, only the arms say whether there can be a verdict.
        ({}, [RAW], [NO_VERDICT]),
        ({}, ["zeta"], []),
        ({}, [RAW, "alpha"], []),
    ],
)
def test_the_notices(
    tmp_path: Path, sizes: dict[str, str], arms: list[str], notices: list[str]
) -> None:
    offered = new_run(tmp_path, config(arms=mixed_arms()))

    assert offered.plan(draft(sizes=sizes, arms=arms), None)["notices"] == notices


def test_an_arm_counts_only_where_it_takes_part(tmp_path: Path) -> None:
    cfg = config(
        benchmarks={"locomo": {}, "triggerbench": {}},
        arms=[external("zeta", benchmarks=["locomo"])],
    )
    sizes = {"locomo": "small", "triggerbench": "small"}

    plan = new_run(tmp_path, cfg).plan(draft(sizes=sizes, arms=[RAW, "zeta"]), None)

    # LoCoMo: 2 arms, of which zeta reads.
    #   read 55 * 15 = 825, answer 40 * 15.5 = 620, judge 40 * 4.5 + 240 = 420
    assert plan["seconds"]["locomo"] == parts(825, 620, 420)
    # TriggerBench: folder-raw alone, and it does not read.
    #   read 0, answer 39 * 13 = 507, judge 39 * 4.5 + 240 = 415.5
    assert plan["seconds"]["triggerbench"] == parts(0, 507, 415.5)
    assert plan["sum"] == parts(825, 1127, 835.5)
    assert plan["questions"] == 59


@pytest.mark.parametrize(
    ("chosen", "arms", "verdict"),
    [
        (["locomo"], [RAW, "alpha"], False),  # alpha takes part in MemConflict only
        (["hipporag"], [RAW, "zeta", "alpha"], False),
        (["locomo", "memconflict"], [RAW, "alpha"], True),
        (["locomo"], [RAW, "zeta"], True),
    ],
)
def test_there_is_no_verdict_without_an_external_arm_that_takes_part(
    tmp_path: Path, chosen: list[str], arms: list[str], verdict: bool
) -> None:
    sizes = dict.fromkeys(chosen, "small")

    plan = new_run(tmp_path, limited()).plan(draft(sizes=sizes, arms=arms), None)

    assert (NO_VERDICT not in plan["notices"]) is verdict


# Whether it can be started


def reason(offered: Any, active: str | None = None, **changes: Any) -> str | None:
    start = offered.plan(draft(**changes), active)["start"]
    assert start["ok"] is (start["reason"] is None)
    return start["reason"]


def test_a_run_can_start_when_nothing_is_in_the_way(tmp_path: Path) -> None:
    ready(tmp_path / "data", "locomo")

    assert new_run(tmp_path, config()).plan(draft(), None)["start"] == {"ok": True, "reason": None}


def test_the_first_reason_that_applies_is_given(tmp_path: Path) -> None:
    def nobody(one: ModelEndpoint) -> bool:
        return False

    without = new_run(tmp_path, None, reachable=nobody)
    offered = new_run(tmp_path, config(), reachable=nobody)

    assert reason(without, "r9", sizes={}, arms=[]) == NO_CONFIG
    assert reason(without) == NO_CONFIG
    assert without.plan(draft(), None)["yaml"] == ""
    assert reason(offered, "r9", sizes={}, arms=[]) == BUSY
    assert reason(offered, sizes={}, arms=[]) == NO_BENCHMARK
    assert reason(offered, sizes={"locomo": "small"}, arms=[]) == NO_MEMORY
    both = {"locomo": "small", "custom": "small"}
    assert reason(offered, sizes=both) == "The data of LoCoMo is missing. Download it first."
    ready(tmp_path / "data", "locomo")
    assert reason(offered, sizes=both) == NOT_GENERATED
    assert reason(offered) == "The agent cannot be reached at 127.0.0.1:4000."


def test_every_missing_benchmark_is_named(tmp_path: Path) -> None:
    ready(tmp_path / "data", "triggerbench", "beam")
    offered = new_run(tmp_path, config())

    sizes = {"locomo": "small", "triggerbench": "small", "hipporag": "large"}
    assert reason(offered, sizes=sizes) == (
        "The data of LoCoMo, HippoRAG sets is missing. Download it first."
    )
    # The chosen size decides, not the small one.
    assert reason(offered, sizes={"beam": "small"}) is None
    assert reason(offered, sizes={"beam": "full"}) == (
        "The data of BEAM is missing. Download it first."
    )


@pytest.mark.parametrize(
    ("down", "said"),
    [
        ("judge-m", "The judge cannot be reached at 10.0.0.7:8080."),
        ("agent-m", "The agent cannot be reached at 127.0.0.1:4000."),
    ],
)
def test_a_model_that_cannot_be_reached_is_named(tmp_path: Path, down: str, said: str) -> None:
    ready(tmp_path / "data", "locomo")
    offered = new_run(tmp_path, config(), reachable=lambda one: one.model != down)

    assert reason(offered) == said


# A draft that is wrong


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"sizes": {"nope": "small"}}, "nope"),
        ({"sizes": {"locomo": "huge"}}, "huge"),
        ({"sizes": {"locomo": 3}}, "locomo|size"),
        ({"sizes": ["locomo"]}, "sizes"),
        ({"arms": [RAW, "mystery"]}, "mystery"),
        ({"arms": RAW}, "arms"),
        ({"arms": [7]}, "arm"),
        ({"repeats": 0}, "repeats"),
        ({"repeats": 4}, "repeats"),
        ({"repeats": "2"}, "repeats"),
        ({"repeats": 1.5}, "repeats"),
        ({"name": 12}, "name"),
        ({"judging": "later"}, "judging"),
    ],
)
def test_a_wrong_draft_is_a_value_error_that_names_it(
    tmp_path: Path, changes: dict[str, Any], named: str
) -> None:
    offered = new_run(tmp_path, config())

    with pytest.raises(ValueError, match=named):
        offered.plan(draft(**changes), None)
    with pytest.raises(ValueError, match=named):
        offered.configure(draft(**changes))


@pytest.mark.parametrize("missing", ["name", "sizes", "arms", "repeats", "judging"])
def test_a_draft_without_a_field_is_a_value_error(tmp_path: Path, missing: str) -> None:
    wrong = draft()
    del wrong[missing]
    offered = new_run(tmp_path, config())

    with pytest.raises(ValueError, match=missing):
        offered.plan(wrong, None)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "../x",
        "...",
        ".hidden",
        "---",
        "   ",
        "a\nb",
        "a\tb",
        "a\x00b",
        "a\x7fb",
        "n" * 81,
    ],
)
def test_a_name_that_cannot_be_used_is_a_value_error(tmp_path: Path, name: str) -> None:
    offered = new_run(tmp_path, config())

    with pytest.raises(ValueError, match="name"):
        offered.plan(draft(name=name), None)
    with pytest.raises(ValueError, match="name"):
        offered.configure(draft(name=name))


@pytest.mark.parametrize(
    "name", ["7", "a/b", "May 3 / try 2", "Zo\u00eb l\u00e4uft", "\u00dc", "v1.2", "n" * 80]
)
def test_any_other_name_is_kept_as_it_is(tmp_path: Path, name: str) -> None:
    offered = new_run(tmp_path, config())

    assert offered.configure(draft(name=name)).run_name == name
    assert yaml.safe_load(offered.plan(draft(name=name), None)["yaml"])["run_name"] == name


@pytest.mark.parametrize("changes", [{"sizes": {}}, {"arms": []}])
def test_nothing_chosen_cannot_be_configured(tmp_path: Path, changes: dict[str, Any]) -> None:
    offered = new_run(tmp_path, config())

    with pytest.raises(ValueError):
        offered.configure(draft(**changes))


# The configuration of a draft


def test_without_a_configuration_there_is_none_to_make(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as raised:
        new_run(tmp_path, None).configure(draft())

    assert str(raised.value) == NO_CONFIG


def limited() -> RunConfig:
    return config(
        benchmarks={"locomo": {}, "beam": {}, "memconflict": {}},
        arms=[
            {"type": "folder", "variant": "raw"},
            external("zeta", benchmarks=["locomo", "beam"]),
            external("alpha", benchmarks=["memconflict"]),
        ],
    )


@pytest.mark.parametrize(
    ("sizes", "arms"),
    [
        (["locomo"], {RAW: None, "zeta": ["locomo"]}),
        (["locomo", "memconflict"], {RAW: None, "zeta": ["locomo"], "alpha": ["memconflict"]}),
        (["beam", "hipporag"], {RAW: None, "zeta": ["beam"]}),
    ],
)
def test_the_benchmarks_of_an_arm_are_those_that_are_chosen(
    tmp_path: Path, sizes: list[str], arms: dict[str, list[str] | None]
) -> None:
    offered = new_run(tmp_path, limited())
    chosen = draft(sizes=dict.fromkeys(sizes, "small"), arms=[RAW, "zeta", "alpha"])

    made = offered.configure(chosen)

    assert {arm_name(arm): arm.benchmarks for arm in made.arms} == arms
    path = tmp_path / "limited.yaml"
    path.write_text(offered.plan(chosen, None)["yaml"], encoding="utf-8")
    # The arguments of the commands are not shown, so only the rest reads back.
    shown = load_config(path)
    assert {arm_name(arm): arm.benchmarks for arm in shown.arms} == arms
    assert shown.benchmarks == made.benchmarks


def test_an_arm_that_is_left_out_stays_in_the_draft(tmp_path: Path) -> None:
    ready(tmp_path / "data", "locomo")

    state = new_run(tmp_path, limited()).state(None)

    assert state["draft"]["sizes"] == {"locomo": "small"}
    assert state["draft"]["arms"] == [RAW, CUR, "zeta", "alpha"]
    assert state["plan"]["start"] == {"ok": True, "reason": None}


def test_chosen_memories_that_take_no_part_are_the_reason(tmp_path: Path) -> None:
    offered = new_run(tmp_path, limited(), reachable=lambda one: False)
    alone = {"sizes": {"locomo": "small"}, "arms": ["alpha"]}

    with pytest.raises(ValueError):
        offered.configure(draft(**alone))
    assert offered.plan(draft(**alone), None)["yaml"] == ""
    assert reason(offered, "r9", **alone) == BUSY
    assert reason(offered, sizes={}, arms=["alpha"]) == NO_BENCHMARK
    assert reason(offered, sizes={"locomo": "small"}, arms=[]) == NO_MEMORY
    # Before the data that is missing and the server that cannot be reached.
    assert reason(offered, **alone) == NO_PART


def test_the_draft_sets_name_arms_repeats_judging_and_sizes(tmp_path: Path) -> None:
    cfg = config(
        run_name="old",
        arms=mixed_arms(),
        benchmarks={"locomo": {}, "beam": {}},
        repeats=3,
        judging="after",
    )
    made = new_run(tmp_path, cfg).configure(
        draft(
            name="new-one",
            sizes={"triggerbench": "medium", "memtrack": "large"},
            arms=["alpha", CUR, "zeta", RAW],
            repeats=2,
            judging="during",
        )
    )

    assert (made.run_name, made.repeats, made.judging) == ("new-one", 2, "during")
    assert [arm_name(arm) for arm in made.arms] == [RAW, CUR, "zeta", "alpha"]
    assert made.arms[2] == cfg.arms[0]
    assert made.benchmarks == {"triggerbench": {"size": "medium"}, "memtrack": {"size": "large"}}
    other = new_run(tmp_path, cfg).configure(draft(arms=["none"], repeats=3, judging="after"))
    assert [arm_name(arm) for arm in other.arms] == ["none"]
    assert (other.repeats, other.judging) == (3, "after")


def test_options_that_choose_no_sample_stay(tmp_path: Path) -> None:
    cfg = config(
        benchmarks={
            "locomo": {"protocols": ["trust", "native"], "corrected_key": False, "size": "full"},
            "longmemeval": {"setting": "M", "n_per_type": 5, "also": [], "protocols": ["trust"]},
            "memtrack": {"n": 3, "context_reset": "n_steps:4"},
            "hipporag": {"datasets": ["musique"], "n": 10},
        }
    )
    sizes = dict.fromkeys(["locomo", "longmemeval", "memtrack", "hipporag"], "medium")

    made = new_run(tmp_path, cfg).configure(draft(sizes=sizes))

    assert made.benchmarks == {
        "locomo": {"protocols": ["trust", "native"], "corrected_key": False, "size": "medium"},
        "longmemeval": {"protocols": ["trust"], "size": "medium"},
        "memtrack": {"context_reset": "n_steps:4", "size": "medium"},
        "hipporag": {"size": "medium"},
    }


def test_own_suites_are_those_of_the_configuration(tmp_path: Path) -> None:
    for suite in ("provenance", "commitments", "augmentation"):
        freeze(tmp_path / "data", suite, 0)
    cfg = config(benchmarks={"custom": {"suites": ["commitments"], "episodes": 3}})

    made = new_run(tmp_path, cfg).configure(draft(sizes={"custom": "medium"}))

    assert made.benchmarks == {"custom": {"suites": ["commitments"], "size": "medium"}}


def test_own_suites_are_otherwise_all_frozen_for_the_seed(tmp_path: Path) -> None:
    freeze(tmp_path / "data", "provenance", 4)
    freeze(tmp_path / "data", "commitments", 4)
    freeze(tmp_path / "data", "augmentation", 9)

    made = new_run(tmp_path, config(seed=4)).configure(draft(sizes={"custom": "small"}))

    assert set(made.benchmarks["custom"]) == {"suites", "size"}
    assert sorted(made.benchmarks["custom"]["suites"]) == ["commitments", "provenance"]
    assert made.benchmarks["custom"]["size"] == "small"


def test_trim_and_tta_are_dropped_and_the_rest_stays(tmp_path: Path) -> None:
    cfg = config(
        models={
            "agent": endpoint("agent-m", api_key_env="AGENT_KEY", temperature=0.3),
            "judge": endpoint("judge-m"),
            "gen": endpoint("gen-m"),
        },
        prices=tmp_path / "prices.yaml",
        tta={"n_per_benchmark": 7},
        trim={"instances": 1},
        concurrency=9,
        seed=13,
        limits={"max_steps_answer": 5},
        keep_snapshots=True,
        context_reset="none",
        goalpost={
            "baseline": "best_folder_per_metric",
            "trust": {"metrics": ["accuracy"], "rule": "none_worse_and_one_better"},
            "secondary": {"any_of": ["turns_median"], "rule": "significantly_better"},
            "alpha": 0.01,
        },
    )

    made = new_run(tmp_path, cfg).configure(draft())

    assert made.trim is None
    assert made.tta is None
    for field in ("models", "prices", "concurrency", "seed", "goalpost", "limits"):
        assert getattr(made, field) == getattr(cfg, field), field
    assert (made.keep_snapshots, made.context_reset) == (True, "none")


@pytest.mark.parametrize(
    ("sizes", "n"),
    [
        ({"locomo": "small"}, 20),
        ({"locomo": "medium", "beam": "small"}, 20),
        ({"locomo": "small", "beam": "large"}, 80),
        ({"locomo": "full"}, 80),
    ],
)
def test_the_smaller_sizes_check_the_judge_on_20(
    tmp_path: Path, sizes: dict[str, str], n: int
) -> None:
    cfg = config(judge_validation={"n": 80, "max_false_accept": 0.2})

    made = new_run(tmp_path, cfg).configure(draft(sizes=sizes))

    assert made.judge_validation.n == n
    assert made.judge_validation.max_false_accept == 0.2
    assert made.judge_validation.max_false_reject == 0.05


@pytest.mark.parametrize("size", ["small", "medium", "large", "full"])
def test_a_judge_check_below_20_is_not_raised(tmp_path: Path, size: str) -> None:
    cfg = config(judge_validation={"n": 8})

    made = new_run(tmp_path, cfg).configure(draft(sizes={"locomo": size}))

    assert made.judge_validation.n == 8


@pytest.mark.parametrize(
    ("given", "stream"), [({}, True), ({"stream": True}, True), ({"stream": False}, False)]
)
def test_a_run_of_the_page_streams_unless_the_file_says_no(
    tmp_path: Path, given: dict[str, Any], stream: bool
) -> None:
    ready(tmp_path / "data", "locomo")
    offered = new_run(tmp_path, config(**given))

    made = offered.configure(draft())
    shown = yaml.safe_load(offered.plan(draft(), None)["yaml"])

    assert made.stream is stream
    assert shown.get("stream", False) is stream


def test_the_yaml_of_the_plan_is_that_of_the_configuration(tmp_path: Path) -> None:
    from memh.ui.draft import to_yaml

    # A command without arguments is shown as it is.
    arms = [external("zeta", mcp="stdio:zeta-mem"), {"type": "folder", "variant": "raw"}]
    offered = new_run(tmp_path, config(arms=arms, seed=5))
    chosen = draft(sizes={"locomo": "medium"}, arms=["zeta", RAW], repeats=2)

    text = offered.plan(chosen, None)["yaml"]

    assert text == to_yaml(offered.configure(chosen))
    path = tmp_path / "shown.yaml"
    path.write_text(text, encoding="utf-8")
    assert load_config(path) == offered.configure(chosen)


# to_yaml


@pytest.mark.parametrize(
    ("command", "shown"),
    [
        ("stdio:zeta-mem serve", "stdio:zeta-mem …"),
        ("stdio:zeta-mem --api-key sekret-key-123", "stdio:zeta-mem …"),
        ('stdio:/opt/zeta/run --token=sekret-9 "sekret two words"', "stdio:/opt/zeta/run …"),
        ("stdio:env ZETA_KEY=sekret-env zeta-mem", "stdio:env …"),
    ],
)
def test_the_page_shows_only_the_program_of_a_command(
    tmp_path: Path, command: str, shown: str
) -> None:
    ready(tmp_path / "data", "locomo")
    # A command without arguments stays as it is.
    arms = [external("zeta", mcp=command), external("bare", mcp="stdio:bare-mem")]
    offered = new_run(tmp_path, config(arms=arms))
    chosen = draft(arms=["zeta", "bare"])

    for text in (offered.plan(chosen, None)["yaml"], offered.state(None)["plan"]["yaml"]):
        assert "sekret" not in text
        found = {one["name"]: one["mcp"] for one in yaml.safe_load(text)["arms"] if "mcp" in one}
        assert found == {"zeta": shown, "bare": "stdio:bare-mem"}
    made = offered.configure(chosen).arms
    assert [one.mcp for one in made] == [command, "stdio:bare-mem"]  # type: ignore[union-attr]


def test_a_program_with_a_space_in_its_path_is_shown_whole(tmp_path: Path) -> None:
    command = 'stdio:"/opt/zeta memory/server" --token sekret-77'
    offered = new_run(tmp_path, config(arms=[external("zeta", mcp=command)]))

    text = offered.plan(draft(arms=["zeta"]), None)["yaml"]

    (arm,) = yaml.safe_load(text)["arms"]
    assert "/opt/zeta memory/server" in arm["mcp"]
    assert arm["mcp"].startswith("stdio:") and arm["mcp"].endswith(" …")
    assert "sekret" not in text and "--token" not in text


def round_trip(tmp_path: Path, cfg: RunConfig) -> dict[str, Any]:
    from memh.ui.draft import to_yaml

    folder = tmp_path / "written"
    folder.mkdir(exist_ok=True)
    path = folder / "run.yaml"
    path.write_text(to_yaml(cfg), encoding="utf-8")
    assert load_config(path) == cfg
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert list(data) == [name for name in FIELDS if name in data]
    return data


@pytest.mark.parametrize("name", ["smoke-local.yaml", "two-servers.yaml"])
def test_the_yaml_of_the_shipped_configurations_reads_back(tmp_path: Path, name: str) -> None:
    round_trip(tmp_path, load_config(CONFIGS / name))


def test_the_yaml_leaves_out_what_has_its_default(tmp_path: Path) -> None:
    # Some of these are given, but with the value that they have anyway.
    data = round_trip(tmp_path, config(repeats=3, seed=0, judging="after", stream=False))

    assert list(data) == ["run_name", "models", "arms", "benchmarks"]
    assert data["models"]["agent"] == endpoint("agent-m")
    assert data["arms"] == [{"type": "folder", "variant": "raw"}]
    assert data["benchmarks"] == {"locomo": {}}


def test_the_yaml_holds_every_other_setting(tmp_path: Path) -> None:
    cfg = config(
        run_name="all-of-it",
        models={
            "agent": endpoint("agent-m", api_key_env="AGENT_KEY", temperature=0.7),
            "judge": endpoint("judge-m"),
            "gen": endpoint("gen-m"),
        },
        prices=tmp_path / "prices.yaml",
        arms=[*mixed_arms(), external("delta", benchmarks=["memconflict"])],
        benchmarks={
            "memconflict": {"personas": None, "n_per_type": 2},
            "evermembench": {"topics": ["01", "02"], "n": None},
        },
        tta={"offsets_s": [0, 5]},
        repeats=2,
        concurrency=1,
        seed=42,
        limits={"max_tokens_answer": 500},
        judge_validation={"n": 20},
        keep_snapshots=True,
        context_reset="n_sources:3",
        judging="during",
        trim={"instances": 1, "probes": 2},
        stream=True,
    )

    data = round_trip(tmp_path, cfg)

    assert "goalpost" not in data
    assert data["limits"] == {"max_tokens_answer": 500}
    assert data["judge_validation"] == {"n": 20}
    assert data["models"]["agent"]["api_key_env"] == "AGENT_KEY"


@pytest.mark.parametrize("name", ["yes", "null", "0123", "2026-01-01", "a: b # c", "Zoë's run"])
def test_strings_that_look_like_other_things_stay_strings(tmp_path: Path, name: str) -> None:
    cfg = config(run_name=name, models={"agent": endpoint(name), "judge": endpoint("off")})

    round_trip(tmp_path, cfg)


# Safety


SECRETS = ["alice", "s3cr3t", "bob", "hunter2", "tok-991", "key-552", "AGENT_KEY_VAR", "JUDGE_VAR"]


def secret_config() -> RunConfig:
    return config(
        models={
            "agent": endpoint(
                "agent-m",
                "http://alice:s3cr3t@10.1.2.3:8443/v1/deep-path?token=tok-991",
                api_key_env="AGENT_KEY_VAR",
            ),
            "judge": endpoint(
                "judge-m",
                "https://bob:hunter2@judge.example:9000/v1?key=key-552",
                api_key_env="JUDGE_VAR",
            ),
        },
        arms=[external("zeta", control="http://alice:s3cr3t@localhost:7801")],
    )


@pytest.mark.parametrize("ok", [True, False])
def test_the_page_gets_no_secret_of_an_address(tmp_path: Path, ok: bool) -> None:
    ready(tmp_path / "data", "locomo")
    offered = new_run(tmp_path, secret_config(), reachable=lambda one: ok)
    chosen = draft(arms=["zeta", RAW])

    models = offered.models()
    state = offered.state(None)
    plan = offered.plan(chosen, None)

    assert models["agent"]["at"] == "10.1.2.3:8443"
    assert models["judge"]["at"] == "judge.example:9000"
    if not ok:
        assert plan["start"]["reason"] == "The agent cannot be reached at 10.1.2.3:8443."
    plan.pop("yaml")
    state["plan"].pop("yaml")
    said = json.dumps([models, state, plan])
    for secret in [*SECRETS, "deep-path"]:
        assert secret not in said, secret


def test_the_yaml_of_the_page_names_the_key_but_no_user_password_or_query(
    tmp_path: Path,
) -> None:
    cfg = config(
        models={
            "agent": endpoint(
                "agent-m",
                "http://alice:s3cr3t@10.1.2.3:8443/v1?token=tok-991",
                api_key_env="AGENT_KEY_VAR",
            ),
            "judge": endpoint("judge-m", "https://bob:hunter2@judge.example:9000/v1?key=key-552"),
            "gen": endpoint("gen-m", "http://carol:pw-314@gen.example:81/v1"),
        },
        arms=[
            external(
                "zeta",
                mcp="https://dora:pw-577@mcp.example:7443/mcp?sig=sig-808",
                control="http://emil:pw-646@control.example:7801/ctl",
            ),
            external("alpha"),
        ],
    )
    ready(tmp_path / "data", "locomo")
    offered = new_run(tmp_path, cfg)
    chosen = draft(arms=["zeta", "alpha"])
    secrets = ["alice", "s3cr3t", "tok-991", "bob", "hunter2", "key-552", "carol", "pw-314"]
    secrets += ["dora", "pw-577", "sig-808", "emil", "pw-646"]

    for text in (offered.plan(chosen, None)["yaml"], offered.state(None)["plan"]["yaml"]):
        for secret in secrets:
            assert secret not in text, secret
        shown = yaml.safe_load(text)
        models = shown["models"]
        assert models["agent"]["base_url"] == "http://10.1.2.3:8443/v1"
        assert models["agent"]["api_key_env"] == "AGENT_KEY_VAR"
        assert models["judge"]["base_url"] == "https://judge.example:9000/v1"
        assert models["gen"]["base_url"] == "http://gen.example:81/v1"
        arms = {one["name"]: one for one in shown["arms"] if one["type"] == "external"}
        assert arms["zeta"]["mcp"] == "https://mcp.example:7443/mcp"
        assert arms["zeta"]["control"] == "http://control.example:7801/ctl"
        # A command is no address; its arguments are left out.
        assert arms["alpha"]["mcp"] == "stdio:alpha-mem …"
    # The run itself still gets the addresses as they are.
    made = offered.configure(chosen)
    assert made.models == cfg.models
    assert made.arms == cfg.arms
    round_trip(tmp_path, made)
