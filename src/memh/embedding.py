"""The local embedding model of the semantic search: its pinned files and how it is loaded."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Any

import httpx
import numpy as np
from numpy.typing import NDArray

from memh.benchmarks.base import DataFile
from memh.benchmarks.fetch import fetch_files, is_intact
from memh.memory.semantic import Embedder

MODEL = "BAAI/bge-small-en-v1.5"
DATA_NAME = "embedding"  # the folder below the data root, and the prefix in the manifest

_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def _file(remote: str, path: str, size: int, sha256: str) -> DataFile:
    url = f"https://huggingface.co/{MODEL}/resolve/{_REVISION}/{remote}"
    return DataFile(url=url, sha256=sha256, path=path, licence="MIT", size=size)


FILES: list[DataFile] = [
    _file(
        "onnx/model.onnx",
        "model_optimized.onnx",  # the name that fastembed looks for
        133093490,
        "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    ),
    _file(
        "config.json",
        "config.json",
        743,
        "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
    ),
    _file(
        "tokenizer.json",
        "tokenizer.json",
        711396,
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    _file(
        "tokenizer_config.json",
        "tokenizer_config.json",
        366,
        "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    ),
    _file(
        "special_tokens_map.json",
        "special_tokens_map.json",
        125,
        "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    ),
]


class EmbeddingError(RuntimeError):
    """The embedding model cannot be loaded; the text says what to do."""


def fetch_model(data_root: Path, client: httpx.Client | None = None) -> list[Path]:
    """Download and verify the files of the model and return their paths."""
    return fetch_files(data_root, DATA_NAME, FILES, client)


def load_embedder(data_root: Path) -> Embedder:
    """Load the model from the files that `fetch_model` left; nothing is downloaded.

    Raises:
        EmbeddingError: a file is missing or changed, or `fastembed` is not installed.
    """
    folder = data_root / DATA_NAME
    damaged = [file.path for file in FILES if not is_intact(folder / file.path, file)]
    if damaged:
        raise EmbeddingError(
            f"files of the embedding model are missing or changed in {folder}: "
            f"{', '.join(damaged)}; run memh fetch-data --config <your config>"
        )
    try:
        from fastembed import TextEmbedding
    except ImportError as error:
        raise EmbeddingError(
            f"semantic search needs fastembed ({error}); run uv sync --extra semantic"
        ) from error
    return _FastEmbedder(TextEmbedding(MODEL, specific_model_path=str(folder)))


class _FastEmbedder:
    """An `Embedder` that lets one thread at a time use the model."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._lock = Lock()

    def documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Return one row for each text."""
        with self._lock:  # the model is lazy: it works while the list is built
            rows = list(self._model.embed(list(texts)))
        return np.array(rows, dtype=np.float32)

    def query(self, text: str) -> NDArray[np.float32]:
        """Return the vector of a query."""
        with self._lock:
            (vector,) = list(self._model.query_embed(text))
        return np.array(vector, dtype=np.float32)
