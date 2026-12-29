"""The embedding model: its pinned files, their download and the loaded embedder."""

import hashlib
import json
import subprocess
import sys
import threading
import types
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

import memh.embedding as embedding
import memh.plan  # noqa: F401  (registers the benchmarks)
from memh.benchmarks.base import DataFile, adapter_names
from memh.benchmarks.fetch import FetchError, dataset_hashes

REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BASE = f"https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/{REVISION}"
# path, file in the repository, size, SHA-256
TABLE = [
    (
        "model_optimized.onnx",
        "onnx/model.onnx",
        133093490,
        "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    ),
    (
        "config.json",
        "config.json",
        743,
        "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
    ),
    (
        "tokenizer.json",
        "tokenizer.json",
        711396,
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    (
        "tokenizer_config.json",
        "tokenizer_config.json",
        366,
        "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    ),
    (
        "special_tokens_map.json",
        "special_tokens_map.json",
        125,
        "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    ),
]
PATHS = [path for path, *_ in TABLE]


def content(path: str) -> bytes:
    return f"a small stand-in for {path}".encode()


def small_files() -> list[DataFile]:
    return [
        DataFile(
            url=f"{BASE}/{remote}",
            sha256=hashlib.sha256(content(path)).hexdigest(),
            path=path,
            licence="MIT",
        )
        for path, remote, _, _ in TABLE
    ]


class Server:
    def __init__(self, broken: str | None = None) -> None:
        self.requests: list[str] = []
        self.broken = broken

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        (path,) = [path for path, remote, _, _ in TABLE if url == f"{BASE}/{remote}"]
        return httpx.Response(200, content=b"wrong" if path == self.broken else content(path))

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle))


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embedding, "FILES", small_files())


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(httpx.Client, "send", refuse)


def place(data_root: Path) -> Path:
    folder = data_root / "embedding"
    folder.mkdir(parents=True)
    for path in PATHS:
        (folder / path).write_bytes(content(path))
    return folder


# The pinned files


def test_the_model_and_its_files_are_pinned() -> None:
    assert embedding.MODEL == "BAAI/bge-small-en-v1.5"
    assert [(f.url, f.path, f.size, f.sha256, f.licence) for f in embedding.FILES] == [
        (f"{BASE}/{remote}", path, size, sha256, "MIT") for path, remote, size, sha256 in TABLE
    ]


def test_the_model_is_no_benchmark() -> None:
    assert "embedding" not in adapter_names()


def test_the_error_is_a_runtime_error() -> None:
    assert issubclass(embedding.EmbeddingError, RuntimeError)


def test_importing_needs_no_fastembed() -> None:
    script = (
        "import sys\n"
        "sys.modules['fastembed'] = None\n"
        "import memh.embedding, memh.runner, memh.cli\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )

    assert done.returncode == 0, done.stderr


# fetch_model


@pytest.mark.usefixtures("small")
def test_fetch_model_downloads_checks_and_records(tmp_path: Path) -> None:
    server = Server()

    with server.client() as client:
        paths = embedding.fetch_model(tmp_path, client)

    assert paths == [tmp_path / "embedding" / path for path in PATHS]
    assert [path.read_bytes() for path in paths] == [content(path) for path in PATHS]
    assert sorted(server.requests) == sorted(f"{BASE}/{remote}" for _, remote, _, _ in TABLE)
    assert dataset_hashes(tmp_path) == {
        f"embedding/{path}": hashlib.sha256(content(path)).hexdigest() for path in PATHS
    }
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert {entry["licence"] for entry in manifest.values()} == {"MIT"}


@pytest.mark.usefixtures("small")
def test_files_with_the_right_hash_are_not_fetched_again(tmp_path: Path) -> None:
    folder = place(tmp_path)
    (folder / "config.json").write_bytes(b"damaged")
    (folder / "tokenizer.json").unlink()
    server = Server()

    with server.client() as client:
        embedding.fetch_model(tmp_path, client)

    assert sorted(server.requests) == [f"{BASE}/config.json", f"{BASE}/tokenizer.json"]
    assert (folder / "config.json").read_bytes() == content("config.json")
    # Those that were there are recorded too.
    assert sorted(dataset_hashes(tmp_path)) == sorted(f"embedding/{path}" for path in PATHS)

    again = Server()
    with again.client() as client:
        embedding.fetch_model(tmp_path, client)
    assert again.requests == []


@pytest.mark.usefixtures("small")
def test_a_download_with_another_hash_is_an_error(tmp_path: Path) -> None:
    server = Server(broken="tokenizer.json")

    with server.client() as client, pytest.raises(FetchError):
        embedding.fetch_model(tmp_path, client)

    assert not (tmp_path / "embedding" / "tokenizer.json").exists()
    assert "embedding/tokenizer.json" not in dataset_hashes(tmp_path)


# load_embedder


class FakeTextEmbedding:
    """Stands in for `fastembed.TextEmbedding`; like it, `embed` is lazy."""

    made: list["FakeTextEmbedding"] = []

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.options = kwargs
        self.documents: list[str] = []
        self.queries: list[str] = []
        self.active = 0
        self.most_active = 0
        self.lock = threading.Lock()
        self.never = threading.Event()
        FakeTextEmbedding.made.append(self)

    def _work(self, texts: list[str], first: float) -> Iterator[np.ndarray]:
        with self.lock:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        self.never.wait(0.02)  # long enough for another thread to come in
        for text in texts:
            yield np.array([first, len(text), 1.0], dtype=np.float32)
        with self.lock:
            self.active -= 1

    def embed(self, documents: Iterable[str], **kwargs: Any) -> Iterator[np.ndarray]:
        texts = [documents] if isinstance(documents, str) else list(documents)
        self.documents.extend(texts)
        return self._work(texts, 1.0)

    def query_embed(self, query: str | Iterable[str], **kwargs: Any) -> Iterator[np.ndarray]:
        texts = [query] if isinstance(query, str) else list(query)
        self.queries.extend(texts)
        return self._work(texts, 2.0)


@pytest.fixture
def fastembed(monkeypatch: pytest.MonkeyPatch) -> list[FakeTextEmbedding]:
    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    monkeypatch.setattr(FakeTextEmbedding, "made", [])
    return FakeTextEmbedding.made


@pytest.mark.usefixtures("small", "offline")
def test_load_embedder_uses_the_model_in_the_data_folder(
    tmp_path: Path, fastembed: list[FakeTextEmbedding]
) -> None:
    folder = place(tmp_path)  # no manifest: the files themselves are checked

    embedder = embedding.load_embedder(tmp_path)

    (model,) = fastembed
    assert model.model_name == "BAAI/bge-small-en-v1.5"
    assert Path(model.options["specific_model_path"]) == folder

    rows = embedder.documents(["ab", "abcd", "a"])
    assert rows.dtype == np.float32
    assert rows.tolist() == [[1, 2, 1], [1, 4, 1], [1, 1, 1]]
    assert model.documents == ["ab", "abcd", "a"]
    assert model.queries == []

    vector = embedder.query("abcde")
    assert vector.dtype == np.float32
    assert vector.tolist() == [2, 5, 1]
    assert model.queries == ["abcde"]
    assert len(fastembed) == 1


@pytest.mark.usefixtures("small", "offline")
def test_calls_to_the_model_run_one_at_a_time(
    tmp_path: Path, fastembed: list[FakeTextEmbedding]
) -> None:
    place(tmp_path)
    embedder = embedding.load_embedder(tmp_path)
    start = threading.Barrier(8, timeout=10)
    results: dict[int, list[float]] = {}

    def work(number: int) -> None:
        start.wait()
        if number % 2:
            results[number] = embedder.query("x" * number).tolist()
        else:
            results[number] = embedder.documents(["x" * number])[0].tolist()

    threads = [threading.Thread(target=work, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)

    (model,) = fastembed
    assert model.most_active == 1
    assert results == {n: [2 if n % 2 else 1, n, 1] for n in range(8)}


@pytest.mark.usefixtures("small", "offline")
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_a_missing_or_changed_file_says_to_fetch(
    path: str, damage: str, tmp_path: Path, fastembed: list[FakeTextEmbedding]
) -> None:
    folder = place(tmp_path)
    if damage == "missing":
        (folder / path).unlink()
    else:
        (folder / path).write_bytes(content(path) + b"!")

    with pytest.raises(embedding.EmbeddingError, match="memh fetch-data --config"):
        embedding.load_embedder(tmp_path)

    assert fastembed == []
    assert (folder / path).exists() is (damage == "changed")


@pytest.mark.usefixtures("offline")
def test_without_any_file_nothing_is_downloaded(
    tmp_path: Path, fastembed: list[FakeTextEmbedding]
) -> None:
    with pytest.raises(embedding.EmbeddingError, match="memh fetch-data --config"):
        embedding.load_embedder(tmp_path / "data")

    assert fastembed == []
    assert not (tmp_path / "data" / "embedding" / "model_optimized.onnx").exists()


@pytest.mark.usefixtures("small", "offline")
def test_without_fastembed_it_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    place(tmp_path)
    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes the import fail

    with pytest.raises(embedding.EmbeddingError, match="uv sync --extra semantic"):
        embedding.load_embedder(tmp_path)
