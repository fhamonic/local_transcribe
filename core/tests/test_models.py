import hashlib
import threading
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler

import pytest

from local_transcribe import models


class RangeHandler(SimpleHTTPRequestHandler):
    """Serves files with byte ranges, as Hugging Face does, and counts the bytes it sends."""
    sent = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        data = (self.directory_path / self.path.lstrip("/")).read_bytes()
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])
        RangeHandler.sent.append(len(data) - start)


@pytest.fixture
def server(tmp_path):
    files = tmp_path / "served"
    files.mkdir()
    handler = partial(RangeHandler, directory=str(files))
    RangeHandler.directory_path = files
    RangeHandler.sent = []
    httpd = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield files, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def entry_for(files, base, content: bytes, sha=None):
    (files / "m.bin").write_bytes(content)
    return {"file": "m.bin", "url": f"{base}/m.bin", "bytes": len(content),
            "sha256": sha or hashlib.sha256(content).hexdigest()}


def test_download_verify_and_remember(server, tmp_path):
    files, base = server
    entry = entry_for(files, base, b"x" * 100_000)
    path = models.ensure("m", tmp_path / "models", entry=entry)
    assert path.read_bytes() == b"x" * 100_000
    assert path.with_name("m.bin.verified").exists()
    RangeHandler.sent.clear()
    assert models.ensure("m", tmp_path / "models", entry=entry) == path
    assert RangeHandler.sent == []  # verified once: no download, and no hashing either


def test_a_partial_download_is_resumed(server, tmp_path):
    files, base = server
    content = bytes(range(256)) * 1000
    entry = entry_for(files, base, content)
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "m.bin.part").write_bytes(content[:100_000])
    path = models.ensure("m", folder, entry=entry)
    assert path.read_bytes() == content
    assert RangeHandler.sent == [len(content) - 100_000]


def test_a_wrong_checksum_removes_the_download(server, tmp_path):
    files, base = server
    entry = entry_for(files, base, b"y" * 1000, sha="0" * 64)
    with pytest.raises(RuntimeError, match="sha256"):
        models.ensure("m", tmp_path / "models", entry=entry)
    assert not (tmp_path / "models/m.bin").exists() and not (tmp_path / "models/m.bin.part").exists()


def test_the_manifest_lists_each_model_with_its_checksum():
    m = models.manifest()
    assert {"large-v3", "large-v3-turbo", "large-v3-turbo-q8_0", "silero-v6.2.0"} <= set(m)
    for name, entry in m.items():
        assert len(entry["sha256"]) == 64 and entry["bytes"] > 0 and entry["url"].startswith("https://")
        assert name == "silero-v6.2.0" or entry["dtw"].startswith("large.v3")
