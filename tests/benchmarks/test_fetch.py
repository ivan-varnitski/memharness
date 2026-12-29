"""Tests for memh.benchmarks.fetch: safe, verified downloads and the data manifest."""

import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from memh.benchmarks.base import DataFile, InstanceRef, LoadedEpisode
from memh.benchmarks.fetch import FetchError, dataset_hashes, fetch

BASE = "https://data.invalid"
OLD_TIME = "2001-02-03T04:05:06+00:00"

# Fakes


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Chunks(httpx.SyncByteStream):
    """A response body delivered in pieces, with a hook before each and an optional failure."""

    def __init__(
        self,
        parts: list[bytes],
        hook: Callable[[int], None] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.parts = parts
        self.hook = hook
        self.error = error

    def __iter__(self) -> Iterator[bytes]:
        for index, part in enumerate(self.parts):
            if self.hook:
                self.hook(index)
            yield part
        if self.error:
            raise self.error


def ok(data: bytes) -> httpx.Response:
    return httpx.Response(200, stream=Chunks([data[:3], data[3:]]))


class Server:
    """Serves `routes` (URL -> bytes or a response factory) and records requested URLs."""

    def __init__(self, routes: dict[str, Any] | None = None) -> None:
        self.routes: dict[str, Any] = dict(routes or {})
        self.requests: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        route = self.routes[url]
        if isinstance(route, bytes):
            return ok(route)
        return route(request)

    def client(self) -> httpx.Client:
        # Deliberately left at the default follow_redirects=False.
        return httpx.Client(transport=httpx.MockTransport(self.handle))


class Adapter:
    kind = "qa"

    def __init__(self, files: list[DataFile], name: str = "fake") -> None:
        self.name = name
        self._files = files
        self.prepared: list[Path] = []
        self.on_prepare: Callable[[Path], None] | None = None

    def files(self, opts: dict[str, Any]) -> list[DataFile]:
        if "only" in opts:
            return [f for f in self._files if f.path in opts["only"]]
        return list(self._files)

    def prepare(self, data_dir: Path) -> None:
        self.prepared.append(data_dir)
        if self.on_prepare:
            self.on_prepare(data_dir)

    def instances(self, data_dir: Path, opts: dict[str, Any], seed: int) -> list[InstanceRef]:
        return []

    def load(self, data_dir: Path, ref: InstanceRef) -> LoadedEpisode:
        raise NotImplementedError


def data_file(path: str, content: bytes, licence: str = "MIT", url: str | None = None) -> DataFile:
    return DataFile(
        url=url or f"{BASE}/{path}", sha256=sha(content), path=path, licence=licence, size=None
    )


A = b'{"a": 1}\n' * 3
B = b"second file, a different length"
FA = data_file("z.json", A, licence="MIT")
FB = data_file("sub/dir/a.jsonl", B, licence="CC-BY-4.0")


def server() -> Server:
    return Server({FA.url: A, FB.url: B})


def run(
    adapter: Adapter, root: Path, srv: Server, opts: dict[str, Any] | None = None
) -> list[Path]:
    with srv.client() as client:
        return fetch(adapter, root, opts or {}, client=client)


def files_under(directory: Path) -> list[str]:
    if not directory.exists():
        return []
    return sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())


def manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / "manifest.json").read_text())


def age_manifest(root: Path) -> None:
    """Set every fetched_at to a recognisable old value, so no test depends on the clock."""
    data = manifest(root)
    for entry in data.values():
        entry["fetched_at"] = OLD_TIME
    (root / "manifest.json").write_text(json.dumps(data))


def place(root: Path, path: str, content: bytes, name: str = "fake") -> Path:
    target = root / name / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


# Downloading


def test_downloads_each_file_and_returns_paths_in_order(tmp_path: Path) -> None:
    root = tmp_path / "data"
    srv = server()
    paths = run(Adapter([FA, FB]), root, srv)
    assert paths == [root / "fake" / "z.json", root / "fake" / "sub" / "dir" / "a.jsonl"]
    assert [p.read_bytes() for p in paths] == [A, B]
    assert sorted(srv.requests) == sorted([FA.url, FB.url])


def test_opts_are_passed_to_the_adapter(tmp_path: Path) -> None:
    srv = server()
    paths = run(Adapter([FA, FB]), tmp_path, srv, {"only": ["sub/dir/a.jsonl"]})
    assert paths == [tmp_path / "fake" / "sub" / "dir" / "a.jsonl"]
    assert srv.requests == [FB.url]
    assert not (tmp_path / "fake" / "z.json").exists()


def test_large_body_in_many_chunks_is_verified_and_written(tmp_path: Path) -> None:
    parts = [bytes([i]) * 100_000 for i in range(30)]
    content = b"".join(parts)
    big = data_file("big.bin", content)
    srv = Server({big.url: lambda _: httpx.Response(200, stream=Chunks(parts))})
    (path,) = run(Adapter([big]), tmp_path, srv)
    assert path.read_bytes() == content
    assert manifest(tmp_path)["fake/big.bin"]["size"] == 3_000_000  # 30 * 100_000


def test_present_file_with_right_hash_is_not_downloaded_again(tmp_path: Path) -> None:
    adapter = Adapter([FA, FB])
    first = run(adapter, tmp_path, server())
    srv = server()
    assert run(adapter, tmp_path, srv) == first
    assert srv.requests == []


def test_only_the_missing_or_wrong_files_are_downloaded(tmp_path: Path) -> None:
    place(tmp_path, "z.json", A)
    srv = server()
    run(Adapter([FA, FB]), tmp_path, srv)
    assert srv.requests == [FB.url]

    (tmp_path / "fake" / "z.json").write_bytes(b"corrupted")
    srv = server()
    (path, _) = run(Adapter([FA, FB]), tmp_path, srv)
    assert srv.requests == [FA.url]
    assert path.read_bytes() == A


def test_wrong_file_is_kept_when_the_new_download_does_not_verify(tmp_path: Path) -> None:
    target = place(tmp_path, "z.json", b"old content")
    srv = Server({FA.url: b"still not right"})
    with pytest.raises(FetchError):
        run(Adapter([FA]), tmp_path, srv)
    assert target.read_bytes() == b"old content"
    assert files_under(tmp_path / "fake") == ["z.json"]


def test_streams_to_a_temporary_file_beside_the_target(tmp_path: Path) -> None:
    target = place(tmp_path, "sub/x.bin", b"old content")
    content = b"new-" * 3000
    seen: list[tuple[bytes, int]] = []

    def look(index: int) -> None:
        seen.append((target.read_bytes(), len(list(target.parent.iterdir()))))

    parts = [content[:4000], content[4000:8000], content[8000:]]
    file = data_file("sub/x.bin", content)
    srv = Server({file.url: lambda _: httpx.Response(200, stream=Chunks(parts, hook=look))})
    run(Adapter([file]), tmp_path, srv)
    assert target.read_bytes() == content
    assert len(seen) == 3
    for old, entries in seen:
        assert old == b"old content"  # not touched while downloading
        assert entries == 2  # the old target and the temporary file


def test_verified_file_is_moved_into_place_with_os_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_replace = os.replace
    moves: list[tuple[Path, Path, bytes]] = []

    def spy(src: Any, dst: Any, **kwargs: Any) -> None:
        moves.append((Path(src), Path(dst), Path(src).read_bytes()))
        real_replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", spy)
    target = tmp_path / "fake" / "sub" / "dir" / "a.jsonl"
    run(Adapter([FB]), tmp_path, server())
    into_target = [m for m in moves if m[1] == target]
    assert len(into_target) == 1
    source, _, moved = into_target[0]
    assert source.parent == target.parent
    assert source != target
    assert moved == B
    assert not source.exists()


@pytest.mark.parametrize("follow", [False, True])
@pytest.mark.parametrize("hops", [0, 1])
def test_redirect_to_a_non_https_url_is_refused(tmp_path: Path, hops: int, follow: bool) -> None:
    insecure = "http://cdn.invalid/blob"
    srv = Server({insecure: A})
    chain = [FA.url, f"{BASE}/hop"][: hops + 1]
    for url, location in zip(chain, [*chain[1:], insecure], strict=True):
        srv.routes[url] = lambda _, to=location: httpx.Response(302, headers={"Location": to})
    adapter = Adapter([FA])
    transport = httpx.MockTransport(srv.handle)
    with httpx.Client(transport=transport, follow_redirects=follow) as client:
        with pytest.raises(FetchError) as info:
            fetch(adapter, tmp_path, {}, client=client)
    assert FA.url in str(info.value)
    assert srv.requests == chain  # the http target is never requested
    assert_nothing_left(tmp_path, adapter)


def test_redirects_are_followed(tmp_path: Path) -> None:
    final = "https://cdn.invalid/blob/123"
    srv = Server(
        {
            FA.url: lambda _: httpx.Response(302, headers={"Location": "/hop"}),
            f"{BASE}/hop": lambda _: httpx.Response(301, headers={"Location": final}),
            final: A,
        }
    )
    (path,) = run(Adapter([FA]), tmp_path, srv)
    assert path.read_bytes() == A
    assert srv.requests == [FA.url, f"{BASE}/hop", final]
    assert manifest(tmp_path)["fake/z.json"]["url"] == FA.url


def test_works_without_a_client_argument(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fake the real transport, so a client made by fetch itself never reaches the network.
    srv = Server({FA.url: lambda _: httpx.Response(302, headers={"Location": "/moved"})})
    srv.routes[f"{BASE}/moved"] = A
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, req: srv.handle(req))
    (path,) = fetch(Adapter([FA]), tmp_path, {})
    assert path.read_bytes() == A
    assert srv.requests == [FA.url, f"{BASE}/moved"]


# Failures


def assert_nothing_left(root: Path, adapter: Adapter) -> None:
    assert files_under(root / adapter.name) == []
    assert dataset_hashes(root) == {}
    assert adapter.prepared == []


def test_hash_mismatch_names_url_and_both_hashes_and_leaves_nothing(tmp_path: Path) -> None:
    served = b"tampered bytes"
    adapter = Adapter([FA])
    with pytest.raises(FetchError) as info:
        run(adapter, tmp_path, Server({FA.url: served}))
    assert isinstance(info.value, RuntimeError)
    message = str(info.value)
    assert FA.url in message
    assert sha(A) in message
    assert sha(served) in message
    assert_nothing_left(tmp_path, adapter)


def test_failure_on_a_later_file_leaves_no_partial_target(tmp_path: Path) -> None:
    adapter = Adapter([FA, FB])
    with pytest.raises(FetchError, match="a.jsonl"):
        run(adapter, tmp_path, Server({FA.url: A, FB.url: B[:-1]}))
    assert set(files_under(tmp_path / "fake")) <= {"z.json"}
    assert adapter.prepared == []


@pytest.mark.parametrize("status", [403, 404, 500, 503])
def test_http_error_status_raises_fetch_error(tmp_path: Path, status: int) -> None:
    # The body has the right hash: the status alone must fail the download.
    srv = Server({FA.url: lambda _: httpx.Response(status, stream=Chunks([A]))})
    adapter = Adapter([FA])
    with pytest.raises(FetchError) as info:
        run(adapter, tmp_path, srv)
    assert FA.url in str(info.value)
    assert_nothing_left(tmp_path, adapter)


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout])
def test_transport_error_raises_fetch_error(tmp_path: Path, error: type[Exception]) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error("boom")

    adapter = Adapter([FA])
    with pytest.raises(FetchError) as info:
        run(adapter, tmp_path, Server({FA.url: fail}))
    assert FA.url in str(info.value)
    assert_nothing_left(tmp_path, adapter)


def test_connection_lost_mid_stream_leaves_nothing(tmp_path: Path) -> None:
    body = Chunks([A[:5], A[5:9]], error=httpx.ReadError("lost"))
    adapter = Adapter([FA])
    with pytest.raises(FetchError) as info:
        run(adapter, tmp_path, Server({FA.url: lambda _: httpx.Response(200, stream=body)}))
    assert FA.url in str(info.value)
    assert_nothing_left(tmp_path, adapter)


def test_other_errors_mid_stream_also_leave_nothing(tmp_path: Path) -> None:
    body = Chunks([A[:5]], error=OSError("disk full"))
    adapter = Adapter([FA])
    # Which exception comes out is not specified, only that nothing is left behind.
    with pytest.raises((OSError, FetchError)):
        run(adapter, tmp_path, Server({FA.url: lambda _: httpx.Response(200, stream=body)}))
    assert_nothing_left(tmp_path, adapter)


@pytest.mark.parametrize(
    "url", ["http://data.invalid/z.json", "ftp://data.invalid/z.json", "file:///etc/hosts"]
)
def test_only_https_urls_are_accepted(tmp_path: Path, url: str) -> None:
    srv = Server({url: A})
    adapter = Adapter([data_file("z.json", A, url=url)])
    with pytest.raises(FetchError):
        run(adapter, tmp_path, srv)
    assert srv.requests == []
    assert_nothing_left(tmp_path, adapter)


@pytest.mark.parametrize(
    "path",
    [
        "ABSOLUTE",
        "../escape.json",
        "../../escape.json",
        "sub/../../escape.json",
        "../fake-sibling/escape.json",
        "../other/escape.json",
    ],
)
def test_path_outside_the_benchmark_dir_fails_before_any_request(tmp_path: Path, path: str) -> None:
    root = tmp_path / "deep" / "data"
    if path == "ABSOLUTE":
        path = str(tmp_path / "escape.json")
    bad = DataFile(url=f"{BASE}/bad", sha256=sha(A), path=path, licence="MIT")
    srv = Server({FA.url: A, bad.url: A})
    adapter = Adapter([FA, bad])  # the good file comes first and must not be requested either
    with pytest.raises(FetchError):
        run(adapter, root, srv)
    assert srv.requests == []
    assert files_under(tmp_path) == []
    assert adapter.prepared == []


# prepare


def test_prepare_runs_once_after_all_files_are_in_place(tmp_path: Path) -> None:
    adapter = Adapter([FA, FB])
    contents: list[list[bytes]] = []
    adapter.on_prepare = lambda d: contents.append(
        [(d / "z.json").read_bytes(), (d / "sub/dir/a.jsonl").read_bytes()]
    )
    run(adapter, tmp_path, server())
    assert adapter.prepared == [tmp_path / "fake"]
    assert contents == [[A, B]]
    run(adapter, tmp_path, server())
    assert len(adapter.prepared) == 1


def test_prepare_completion_is_remembered_on_disk(tmp_path: Path) -> None:
    run(Adapter([FA]), tmp_path / "one", server())
    later = Adapter([FA])
    run(later, tmp_path / "one", server())
    assert later.prepared == []
    run(later, tmp_path / "two", server())
    assert later.prepared == [tmp_path / "two" / "fake"]


def test_prepare_completion_is_per_benchmark(tmp_path: Path) -> None:
    first, second = Adapter([FA], name="first"), Adapter([FA], name="second")
    run(first, tmp_path, server())
    run(second, tmp_path, server())
    assert first.prepared == [tmp_path / "first"]
    assert second.prepared == [tmp_path / "second"]


def test_prepare_runs_when_files_were_already_there_but_never_prepared(tmp_path: Path) -> None:
    place(tmp_path, "z.json", A)
    adapter = Adapter([FA])
    srv = server()
    run(adapter, tmp_path, srv)
    assert srv.requests == []
    assert adapter.prepared == [tmp_path / "fake"]


def test_prepare_runs_again_after_any_new_download(tmp_path: Path) -> None:
    adapter = Adapter([FA, FB])
    run(adapter, tmp_path, server(), {"only": ["z.json"]})
    run(adapter, tmp_path, server())  # FB is new
    assert len(adapter.prepared) == 2
    (tmp_path / "fake" / "z.json").write_bytes(b"corrupted")
    run(adapter, tmp_path, server())
    assert len(adapter.prepared) == 3


@pytest.mark.parametrize("change", ["new file", "repaired file"])
def test_new_download_clears_completion_until_prepare_succeeds(tmp_path: Path, change: str) -> None:
    class PrepareError(Exception):
        pass

    def explode(data_dir: Path) -> None:
        raise PrepareError("split failed")

    adapter = Adapter([FA, FB])
    run(adapter, tmp_path, server(), {"only": ["z.json"]})
    assert len(adapter.prepared) == 1
    opts: dict[str, Any] = {}
    if change == "repaired file":
        opts = {"only": ["z.json"]}
        (tmp_path / "fake" / "z.json").write_bytes(b"corrupted")

    adapter.on_prepare = explode
    with pytest.raises((PrepareError, FetchError)):
        run(adapter, tmp_path, server(), opts)
    assert len(adapter.prepared) == 2

    adapter.on_prepare = None
    srv = server()
    run(adapter, tmp_path, srv, opts)
    assert srv.requests == []
    assert len(adapter.prepared) == 3
    run(adapter, tmp_path, server(), opts)
    assert len(adapter.prepared) == 3


def test_failed_prepare_is_retried_without_downloading(tmp_path: Path) -> None:
    class PrepareError(Exception):
        pass

    def explode(data_dir: Path) -> None:
        raise PrepareError("split failed")

    adapter = Adapter([FA])
    adapter.on_prepare = explode
    for _ in range(2):
        with pytest.raises((PrepareError, FetchError)):
            run(adapter, tmp_path, server())
    assert len(adapter.prepared) == 2

    adapter.on_prepare = None
    srv = server()
    run(adapter, tmp_path, srv)
    assert srv.requests == []
    assert len(adapter.prepared) == 3
    run(adapter, tmp_path, server())
    assert len(adapter.prepared) == 3
    assert dataset_hashes(tmp_path) == {"fake/z.json": sha(A)}


# Manifest


def test_manifest_records_url_hash_licence_size_and_time(tmp_path: Path) -> None:
    run(Adapter([FA, FB]), tmp_path, server())
    data = manifest(tmp_path)
    assert set(data) == {"fake/z.json", "fake/sub/dir/a.jsonl"}
    for key, file, content in [("fake/z.json", FA, A), ("fake/sub/dir/a.jsonl", FB, B)]:
        entry = data[key]
        assert entry["url"] == file.url
        assert entry["sha256"] == sha(content)
        assert entry["licence"] == file.licence
        assert entry["size"] == len(content)  # 27 and 31 bytes; DataFile.size was None
        assert datetime.fromisoformat(entry["fetched_at"]).utcoffset() == timedelta(0)


def test_manifest_covers_files_that_were_already_present(tmp_path: Path) -> None:
    place(tmp_path, "z.json", A)
    run(Adapter([FA]), tmp_path, server())
    entry = manifest(tmp_path)["fake/z.json"]
    assert (entry["sha256"], entry["licence"], entry["size"]) == (sha(A), "MIT", len(A))
    assert datetime.fromisoformat(entry["fetched_at"]).utcoffset() == timedelta(0)


def test_fetched_at_is_kept_only_for_files_not_downloaded_again(tmp_path: Path) -> None:
    run(Adapter([FA, FB]), tmp_path, server())
    age_manifest(tmp_path)
    (tmp_path / "fake" / "z.json").write_bytes(b"corrupted")
    run(Adapter([FA, FB]), tmp_path, server())
    data = manifest(tmp_path)
    assert data["fake/sub/dir/a.jsonl"]["fetched_at"] == OLD_TIME
    assert data["fake/z.json"]["fetched_at"] != OLD_TIME


def test_manifest_shows_the_current_licence(tmp_path: Path) -> None:
    run(Adapter([FA]), tmp_path, server())
    age_manifest(tmp_path)
    run(Adapter([data_file("z.json", A, licence="Apache-2.0")]), tmp_path, server())
    entry = manifest(tmp_path)["fake/z.json"]
    assert (entry["licence"], entry["fetched_at"]) == ("Apache-2.0", OLD_TIME)


def test_manifest_keeps_other_benchmarks_and_unnamed_files(tmp_path: Path) -> None:
    run(Adapter([FA, FB]), tmp_path, server())
    age_manifest(tmp_path)
    before = manifest(tmp_path)

    run(Adapter([FA], name="other"), tmp_path, server())
    data = manifest(tmp_path)
    assert set(data) == {"fake/z.json", "fake/sub/dir/a.jsonl", "other/z.json"}
    assert {k: data[k] for k in before} == before

    run(Adapter([FA, FB]), tmp_path, server(), {"only": ["z.json"]})
    data = manifest(tmp_path)
    assert set(data) == {"fake/z.json", "fake/sub/dir/a.jsonl", "other/z.json"}
    assert data["fake/sub/dir/a.jsonl"] == before["fake/sub/dir/a.jsonl"]


@pytest.mark.skipif(sys.platform == "win32", reason="an open file cannot be replaced there")
def test_manifest_is_replaced_not_rewritten_in_place(tmp_path: Path) -> None:
    run(Adapter([FA]), tmp_path, server())
    old_text = (tmp_path / "manifest.json").read_text()
    with (tmp_path / "manifest.json").open() as handle:
        run(Adapter([FB]), tmp_path, server())
        assert handle.read() == old_text  # a reader of the old file still sees all of it
    assert set(manifest(tmp_path)) == {"fake/z.json", "fake/sub/dir/a.jsonl"}


# Stale entries


A2 = b"first file, version two"
B2 = b"second file, version two"
FA2 = data_file("z.json", A2)
FB2 = data_file("sub/dir/a.jsonl", B2)


class Boom(Exception):
    pass


def boom(data_dir: Path) -> None:
    raise Boom("prepare failed")


def fetch_version_one(root: Path) -> None:
    """Fetch A and B, plus another benchmark that must stay untouched, with old timestamps."""
    run(Adapter([FA, FB]), root, server())
    run(Adapter([FA], name="other"), root, server())
    age_manifest(root)


def test_failed_update_drops_the_entry_of_each_replaced_file(tmp_path: Path) -> None:
    fetch_version_one(tmp_path)
    adapter = Adapter([FA2, FB2])
    with pytest.raises(FetchError):
        run(adapter, tmp_path, Server({FA2.url: A2, FB2.url: b"bad"}))
    assert (tmp_path / "fake" / "z.json").read_bytes() == A2
    assert (tmp_path / "fake" / "sub" / "dir" / "a.jsonl").read_bytes() == B
    assert dataset_hashes(tmp_path) == {"fake/sub/dir/a.jsonl": sha(B), "other/z.json": sha(A)}

    run(adapter, tmp_path, Server({FB2.url: B2}))  # A is already in place
    assert dataset_hashes(tmp_path) == {
        "fake/z.json": sha(A2),
        "fake/sub/dir/a.jsonl": sha(B2),
        "other/z.json": sha(A),
    }
    data = manifest(tmp_path)
    assert data["fake/z.json"]["fetched_at"] != OLD_TIME
    assert data["fake/sub/dir/a.jsonl"]["fetched_at"] != OLD_TIME
    assert data["other/z.json"]["fetched_at"] == OLD_TIME


def test_failed_prepare_after_an_update_drops_the_replaced_entries(tmp_path: Path) -> None:
    fetch_version_one(tmp_path)
    adapter = Adapter([FA2, FB2])
    adapter.on_prepare = boom
    with pytest.raises((Boom, FetchError)):
        run(adapter, tmp_path, Server({FA2.url: A2, FB2.url: B2}))
    assert dataset_hashes(tmp_path) == {"other/z.json": sha(A)}

    adapter.on_prepare = None
    run(adapter, tmp_path, Server())
    assert dataset_hashes(tmp_path) == {
        "fake/z.json": sha(A2),
        "fake/sub/dir/a.jsonl": sha(B2),
        "other/z.json": sha(A),
    }
    data = manifest(tmp_path)
    assert data["fake/z.json"]["fetched_at"] != OLD_TIME
    assert data["fake/sub/dir/a.jsonl"]["fetched_at"] != OLD_TIME


def test_repair_followed_by_failed_prepare_gets_a_new_fetched_at(tmp_path: Path) -> None:
    fetch_version_one(tmp_path)
    (tmp_path / "fake" / "z.json").write_bytes(b"corrupted")
    adapter = Adapter([FA, FB])
    adapter.on_prepare = boom
    with pytest.raises((Boom, FetchError)):
        run(adapter, tmp_path, server())
    assert dataset_hashes(tmp_path) == {"fake/sub/dir/a.jsonl": sha(B), "other/z.json": sha(A)}

    adapter.on_prepare = None
    run(adapter, tmp_path, Server())
    data = manifest(tmp_path)
    assert data["fake/z.json"]["sha256"] == sha(A)
    assert data["fake/z.json"]["fetched_at"] != OLD_TIME
    assert data["fake/sub/dir/a.jsonl"]["fetched_at"] == OLD_TIME


# dataset_hashes


def test_dataset_hashes_without_a_manifest_is_empty(tmp_path: Path) -> None:
    assert dataset_hashes(tmp_path) == {}
    assert dataset_hashes(tmp_path / "does-not-exist") == {}


def test_dataset_hashes_reads_every_entry(tmp_path: Path) -> None:
    run(Adapter([FA, FB]), tmp_path, server())
    run(Adapter([FB], name="other"), tmp_path, server())
    assert dataset_hashes(tmp_path) == {
        "fake/z.json": sha(A),
        "fake/sub/dir/a.jsonl": sha(B),
        "other/sub/dir/a.jsonl": sha(B),
    }


def test_dataset_hashes_comes_from_the_manifest(tmp_path: Path) -> None:
    entry = {
        "url": f"{BASE}/q",
        "sha256": "9" * 64,
        "licence": "MIT",
        "size": 1,
        "fetched_at": OLD_TIME,
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"bench/q": entry}))
    assert dataset_hashes(tmp_path) == {"bench/q": "9" * 64}
