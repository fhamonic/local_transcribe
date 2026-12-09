import fnmatch
import hashlib
import multiprocessing
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_transcribe import models

CONTENT = bytes(range(256)) * 1000


class Handler(BaseHTTPRequestHandler):
    """Serves files with byte ranges, as Hugging Face does, over HTTP/1.0, so that a body without Content-Length ends
    when the connection closes. Records each request's Range header and the body bytes sent; `server.state` sets how
    it misbehaves."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        s = self.server.state
        rng = self.headers.get("Range")
        s.ranges.append(rng)
        if s.delays:  # seconds before answering this request
            time.sleep(s.delays.pop(0))
        if s.statuses:  # an error answer instead of this request's file
            self.send_error(s.statuses.pop(0))
            return
        data = (s.folder / self.path.lstrip("/")).read_bytes()
        start = int(rng.split("=")[1].split("-")[0]) if rng and s.honour_range else 0
        body = data[start:]
        # after `where` bytes of the body, drop the connection (then=None), or call then() and send the rest
        where, then = s.breaks.pop(0) if s.breaks else (len(body), None)
        try:
            self.send_response(206 if start else 200)
            if s.content_length:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:where])
            if then:
                then()
                self.wfile.write(body[where:])
                where = len(body)
        except OSError:  # the client gave up
            return
        s.sent.append(where)


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "CHUNK", 1000)  # a cut on a block boundary leaves exactly what was sent on disk
    monkeypatch.setattr(models, "RETRY_PAUSE_S", 0)
    state = SimpleNamespace(folder=tmp_path / "served", ranges=[], sent=[], delays=[], statuses=[], breaks=[],
                            honour_range=True, content_length=True)
    state.folder.mkdir()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.state = state
    state.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield state
    httpd.shutdown()
    httpd.server_close()


def entry_for(server, content: bytes, sha=None):
    (server.folder / "m.bin").write_bytes(content)
    return {"file": "m.bin", "url": f"{server.url}/m.bin", "bytes": len(content),
            "sha256": sha or hashlib.sha256(content).hexdigest()}


def test_download_verify_and_remember(server, tmp_path, monkeypatch):
    entry = entry_for(server, b"x" * 100_000)
    path = models.ensure("m", tmp_path / "models", entry=entry)
    assert path.read_bytes() == b"x" * 100_000
    assert path.with_name("m.bin.verified").exists()
    monkeypatch.setattr(models, "sha256", lambda path: pytest.fail(f"{path.name} hashed again"))
    monkeypatch.setattr(models, "locked", lambda path: pytest.fail("waited for the lock"))
    assert models.ensure("m", tmp_path / "models", entry=entry) == path
    assert server.sent == [100_000]  # verified once: no download, no hashing, and no lock to wait for


def test_a_partial_download_is_resumed(server, tmp_path):
    entry = entry_for(server, CONTENT)
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "m.bin.part").write_bytes(CONTENT[:100_000])
    assert models.ensure("m", folder, entry=entry).read_bytes() == CONTENT
    assert server.ranges == ["bytes=100000-"] and server.sent == [len(CONTENT) - 100_000]


def test_a_server_that_ignores_the_range_gives_a_fresh_download(server, tmp_path):
    server.honour_range = False
    entry = entry_for(server, CONTENT)
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "m.bin.part").write_bytes(b"?" * 100_000)
    assert models.ensure("m", folder, entry=entry).read_bytes() == CONTENT
    assert server.ranges == ["bytes=100000-"] and server.sent == [len(CONTENT)]


def test_a_part_longer_than_the_model_is_downloaded_again(server, tmp_path):
    entry = entry_for(server, CONTENT)
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "m.bin.part").write_bytes(CONTENT + b"more")
    assert models.ensure("m", folder, entry=entry).read_bytes() == CONTENT
    assert server.ranges == [None]


@pytest.mark.parametrize("content_length", [True, False], ids=["with Content-Length", "without Content-Length"])
def test_a_dropped_connection_is_resumed_as_long_as_bytes_come(server, tmp_path, content_length):
    server.content_length = content_length  # without it, the body just ends early: only its length shows the cut
    server.breaks = [(50_000, None)] * (models.RETRIES + 2)  # more drops than retries, each after some progress
    entry = entry_for(server, CONTENT)
    assert models.ensure("m", tmp_path / "models", entry=entry).read_bytes() == CONTENT
    assert server.ranges == [None] + [f"bytes={50_000 * n}-" for n in range(1, 3 + models.RETRIES)]


@pytest.mark.parametrize("content_length", [True, False], ids=["with Content-Length", "without Content-Length"])
def test_a_download_that_stops_bringing_bytes_is_kept_for_the_next_run(server, tmp_path, content_length):
    server.content_length = content_length
    server.breaks = [(50_000, None)] + [(0, None)] * (1 + models.RETRIES)
    entry = entry_for(server, CONTENT)
    folder = tmp_path / "models"
    with pytest.raises(RuntimeError, match="run again to resume"):
        models.ensure("m", folder, entry=entry)
    assert server.ranges == [None] + ["bytes=50000-"] * (1 + models.RETRIES)
    kept = 50_000
    assert (folder / "m.bin.part").read_bytes() == CONTENT[:kept] and not (folder / "m.bin").exists()
    assert models.ensure("m", folder, entry=entry).read_bytes() == CONTENT
    assert server.ranges[-1] == f"bytes={kept}-"


@pytest.mark.parametrize("where", ["before the headers", "in the body"])
def test_a_stalled_download_is_resumed(server, tmp_path, monkeypatch, where):
    monkeypatch.setattr(models, "TIMEOUT_S", 0.5)
    if where == "before the headers":
        server.delays = [2]
    else:
        server.breaks = [(50_000, lambda: time.sleep(2))]
    entry = entry_for(server, CONTENT)
    assert models.ensure("m", tmp_path / "models", entry=entry).read_bytes() == CONTENT
    assert server.ranges == [None, None if where == "before the headers" else "bytes=50000-"]


def test_a_busy_server_is_retried_and_a_missing_file_is_not(server, tmp_path):
    entry = entry_for(server, CONTENT)
    server.statuses = [503, 429]
    assert models.ensure("m", tmp_path / "a", entry=entry).read_bytes() == CONTENT
    assert server.ranges == [None] * 3
    server.statuses = [404]
    with pytest.raises(models.requests.HTTPError, match="404"):
        models.ensure("m", tmp_path / "b", entry=entry)
    assert len(server.ranges) == 4


def test_waiting_for_the_lock_is_told_once(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "LOCK_POLL_S", 0.02)
    lock, told, done = tmp_path / "m.bin.lock", [], threading.Event()

    def second():
        with models.locked(lock, on_wait=lambda: told.append(time.monotonic())):
            done.set()
    with models.locked(lock):
        waiter = threading.Thread(target=second)
        waiter.start()
        time.sleep(0.3)
        assert len(told) == 1 and not done.is_set()
    waiter.join(5)
    assert done.is_set() and len(told) == 1
    with models.locked(lock, on_wait=lambda: pytest.fail("told without waiting")):
        pass


def test_a_wrong_checksum_removes_the_download(server, tmp_path):
    entry = entry_for(server, b"y" * 1000, sha="0" * 64)
    with pytest.raises(RuntimeError, match="sha256"):
        models.ensure("m", tmp_path / "models", entry=entry)
    assert not (tmp_path / "models/m.bin").exists() and not (tmp_path / "models/m.bin.part").exists()


@pytest.mark.parametrize("short", [1, 0], ids=["one byte short", "just enough"])
def test_the_free_space_is_checked_before_downloading(server, tmp_path, monkeypatch, short):
    entry = entry_for(server, CONTENT)
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "m.bin.part").write_bytes(CONTENT[:100_000])
    seen = []
    monkeypatch.setattr(models.shutil, "disk_usage",
                        lambda p: seen.append(p) or SimpleNamespace(free=len(CONTENT) - 100_000 - short))
    if short:
        with pytest.raises(RuntimeError, match=re.escape(f"not enough space in {folder} for m.bin: it needs 0.2 MB")):
            models.ensure("m", folder, entry=entry)
        assert server.ranges == [] and (folder / "m.bin.part").stat().st_size == 100_000
    else:
        assert models.ensure("m", folder, entry=entry).read_bytes() == CONTENT
    assert seen == [folder]


def ensure_elsewhere(entry, folder, chunk, results, refused=None):
    """models.ensure in a spawned process. Puts the names of the files it hashed, or its error, in `results`, and
    sets `refused` when the lock is held by another process."""
    models.CHUNK = chunk
    hashed = []
    sha256, try_lock = models.sha256, models.try_lock

    def counted(path):
        hashed.append(path.name)
        return sha256(path)

    def watched(fd):
        got = try_lock(fd)
        if not got and refused is not None:
            refused.set()
        return got

    models.sha256, models.try_lock = counted, watched
    try:
        models.ensure("m", folder, entry=entry)
        results.put(hashed)
    except Exception as e:
        results.put(repr(e))


def test_a_second_process_waits_for_the_first_ones_download(server, tmp_path):
    entry = entry_for(server, CONTENT)
    folder = tmp_path / "models"
    midway, release = threading.Event(), threading.Event()
    server.breaks = [(100_000, lambda: (midway.set(), release.wait(60)))]
    ctx = multiprocessing.get_context("spawn")  # as on Windows, and no fork of this process's server thread
    first_results, second_results, refused = ctx.Queue(), ctx.Queue(), ctx.Event()
    first = ctx.Process(target=ensure_elsewhere, args=(entry, folder, models.CHUNK, first_results))
    second = ctx.Process(target=ensure_elsewhere, args=(entry, folder, models.CHUNK, second_results, refused))
    try:
        first.start()
        assert midway.wait(60)
        second.start()
        deadline = time.monotonic() + 60
        while not refused.is_set() and len(server.ranges) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        release.set()
        assert first_results.get(timeout=60) == ["m.bin.part"]
        assert second_results.get(timeout=60) == []  # it found the first one's model verified: no hashing
        assert refused.is_set() and server.ranges == [None]
        assert (folder / "m.bin").read_bytes() == CONTENT
    finally:
        release.set()
        for p in (first, second):
            p.join(10)
            if p.is_alive():
                p.kill()


WHISPER = {"large-v3", "large-v3-turbo", "large-v3-turbo-q8_0"}


def test_the_manifest_lists_each_model_with_its_checksum():
    m = models.manifest()
    assert WHISPER | {"silero-v6.2.0", "nemotron-3-diarization-q8_0"} <= set(m)
    for name, entry in m.items():
        assert len(entry["sha256"]) == 64 and entry["bytes"] > 0 and entry["url"].startswith("https://")
        assert entry["licence"]
        # pipeline.whisper_models() takes every entry with DTW heads for a Whisper model
        assert ("dtw" in entry) == (name in WHISPER)
    assert all(m[name]["dtw"].startswith("large.v3") for name in WHISPER)


def test_the_diarization_model_is_pinned_to_a_revision_and_credited():
    entry = models.manifest()["nemotron-3-diarization-q8_0"]
    # The repository's main has moved on since: only this revision has the hash above
    assert re.search(r"/resolve/[0-9a-f]{40}/", entry["url"]) and entry["url"].endswith("/" + entry["file"])
    assert entry["licence_url"].startswith("https://") and "NVIDIA" in entry["attribution"]


def test_every_licence_file_named_ships_with_the_package():
    try:
        import tomllib
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    shipped = pyproject["tool"]["setuptools"]["package-data"]["local_transcribe"]
    named = [entry["licence_file"] for entry in models.manifest().values() if "licence_file" in entry]
    assert named
    for name in named:
        assert resources.files("local_transcribe").joinpath(name).is_file()
        # The tests run from the source tree: only package-data puts the file in a wheel
        assert any(fnmatch.fnmatch(name, pattern) for pattern in shipped)
