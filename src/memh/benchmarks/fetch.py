"""Verified downloads of benchmark data, recorded in `manifest.json`."""

import hashlib
import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from memh.benchmarks.base import AnyAdapter, DataFile

# Timeouts apply to each network operation, not the whole download, so large files are fine.
_TIMEOUT = httpx.Timeout(60.0, connect=15.0)
_MAX_REDIRECTS = 20


class FetchError(RuntimeError):
    """A data file could not be fetched safely."""


def fetch(
    adapter: AnyAdapter,
    data_root: Path,
    opts: dict[str, Any],
    client: httpx.Client | None = None,
) -> list[Path]:
    """Download and verify the adapter's files, prepare them, and return their paths."""
    files = adapter.files(opts)
    targets = _download_missing(data_root, adapter.name, files, client)

    prepared = _prepared_marker(data_root, adapter.name)
    if not prepared.exists():
        adapter.prepare(data_root / adapter.name)
        prepared.parent.mkdir(parents=True, exist_ok=True)
        prepared.touch()

    _update_manifest(data_root, adapter.name, files, targets)
    return targets


def fetch_files(
    data_root: Path, name: str, files: list[DataFile], client: httpx.Client | None = None
) -> list[Path]:
    """Download and verify files that belong to no benchmark into `<data_root>/<name>`."""
    targets = _download_missing(data_root, name, files, client)
    _update_manifest(data_root, name, files, targets)
    return targets


def is_intact(path: Path, file: DataFile) -> bool:
    """True if `path` is there and has the hash of `file`."""
    return path.is_file() and _sha256(path) == file.sha256.lower()


def record_file(data_root: Path, benchmark: str, name: str, *, url: str, licence: str) -> None:
    """Record `<benchmark>/<name>`, a file that was made here, in the manifest."""
    path = data_root / benchmark / name
    file = DataFile(url=url, sha256=_sha256(path), path=name, licence=licence)
    _update_manifest(data_root, benchmark, [file], [path])


def dataset_hashes(data_root: Path) -> dict[str, str]:
    """SHA-256 of every file in the manifest, keyed by `<benchmark>/<path>`."""
    return {key: entry["sha256"] for key, entry in _read_manifest(data_root).items()}


def licences(data_root: Path, paths: list[Path]) -> list[str]:
    """The licences the manifest records for these fetched files, each once, sorted."""
    recorded = {
        os.path.normpath(data_root / key): entry["licence"]
        for key, entry in _read_manifest(data_root).items()
    }
    return sorted({recorded[os.path.normpath(path)] for path in paths})


def _prepared_marker(data_root: Path, name: str) -> Path:
    """The empty file that says the data of a benchmark is prepared."""
    return data_root / f"{name}.prepared"


def _download_missing(
    data_root: Path, name: str, files: list[DataFile], client: httpx.Client | None
) -> list[Path]:
    """Download the files that are not there with the right hash; return the paths of all."""
    targets = [_target(data_root / name, file) for file in files]  # checks all before any request
    prepared = _prepared_marker(data_root, name)
    with nullcontext(client) if client else httpx.Client(timeout=_TIMEOUT) as http:
        for file, target in zip(files, targets, strict=True):
            if not is_intact(target, file):
                _download(http, file, target, prepared, data_root)
    return targets


def _target(data_dir: Path, file: DataFile) -> Path:
    """Check a file's URL and path, and return where it goes."""
    try:
        scheme = httpx.URL(file.url).scheme
    except httpx.InvalidURL as error:
        raise FetchError(f"invalid URL {file.url}: {error}") from error
    if scheme != "https":
        raise FetchError(f"only https URLs are accepted: {file.url}")
    relative = Path(os.path.normpath(file.path))
    if relative.is_absolute() or not relative.parts or relative.parts[0] == "..":
        raise FetchError(f"path leaves the benchmark directory: {file.path!r} ({file.url})")
    return data_dir / relative


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def replacing(target: Path) -> Iterator[Path]:
    """Yield a temporary path beside `target`, moved over it only if the block succeeds."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
    try:
        yield temporary
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _download(
    client: httpx.Client, file: DataFile, target: Path, prepared: Path, data_root: Path
) -> None:
    """Stream `file` to `target`, replacing it only once the hash matches."""
    digest = hashlib.sha256()
    with replacing(target) as temporary:
        try:
            response = _open(client, file.url)
            try:
                response.raise_for_status()
                with temporary.open("xb") as handle:
                    for chunk in response.iter_bytes():
                        digest.update(chunk)
                        handle.write(chunk)
            finally:
                response.close()
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            raise FetchError(f"download failed for {file.url}: {error}") from error
        if digest.hexdigest() != file.sha256.lower():
            raise FetchError(
                f"hash mismatch for {file.url}: expected {file.sha256}, got {digest.hexdigest()}"
            )
        # The data is about to change, so it has to be prepared again and its
        # manifest entry must be dropped so a subsequent failure does not leave
        # a stale hash behind.
        prepared.unlink(missing_ok=True)
        _clear_manifest_entry(target, data_root)


def _open(client: httpx.Client, url: str) -> httpx.Response:
    """Open a streaming GET, following redirects only to https URLs."""
    request = client.build_request("GET", url)
    for _ in range(_MAX_REDIRECTS + 1):
        response = client.send(request, stream=True, follow_redirects=False)
        if response.next_request is None:
            return response
        response.close()
        request = response.next_request
        if request.url.scheme != "https":
            raise FetchError(f"redirect from {url} to a non-https URL refused: {request.url}")
    raise FetchError(f"too many redirects for {url}")


def _read_manifest(data_root: Path) -> dict[str, dict[str, Any]]:
    path = data_root / "manifest.json"
    if not path.exists():
        return {}
    manifest: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return manifest


def _write_manifest(data_root: Path, manifest: dict[str, dict[str, Any]]) -> None:
    """Atomically replace the manifest file with the given entries."""
    with replacing(data_root / "manifest.json") as temporary:
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _clear_manifest_entry(target: Path, data_root: Path) -> None:
    """Remove a file's entry from the manifest if it exists."""
    manifest = _read_manifest(data_root)
    key = target.relative_to(data_root).as_posix()
    manifest.pop(key, None)
    _write_manifest(data_root, manifest)


def _update_manifest(
    data_root: Path,
    name: str,
    files: list[DataFile],
    targets: list[Path],
) -> None:
    manifest = _read_manifest(data_root)
    now = datetime.now(UTC).isoformat()
    for file, target in zip(files, targets, strict=True):
        key = f"{name}/{file.path}"
        sha256 = file.sha256.lower()
        old = manifest.get(key)
        if old is not None and old["sha256"] == sha256:
            fetched_at = old["fetched_at"]
        else:
            fetched_at = now
        manifest[key] = {
            "url": file.url,
            "sha256": sha256,
            "licence": file.licence,
            "size": target.stat().st_size,
            "fetched_at": fetched_at,
        }
    _write_manifest(data_root, manifest)
