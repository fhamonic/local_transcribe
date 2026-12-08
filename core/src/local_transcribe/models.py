"""The model files the engines load: where they come from, and downloading them with resume and a checksum."""
import hashlib
import json
import os
from importlib import resources
from pathlib import Path

import requests

CHUNK = 1 << 20


def manifest() -> dict:
    return json.loads(resources.files("local_transcribe").joinpath("models.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def ensure(name: str, folder: Path, on_progress=None, entry: dict | None = None) -> Path:
    """The path of model `name` in `folder`, downloaded first if missing. A file is used only once its sha256 has
    matched; the match is remembered in a `.verified` file next to it, so a 3 GB model is hashed once."""
    entry = entry or manifest()[name]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / entry["file"]
    stamp = path.with_name(path.name + ".verified")
    if path.exists() and stamp.exists() and stamp.read_text().strip() == f"{entry['sha256']} {path.stat().st_size}":
        return path
    if path.exists() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]:
        stamp.write_text(f"{entry['sha256']} {path.stat().st_size}")
        return path
    partial = path.with_name(path.name + ".part")
    have = partial.stat().st_size if partial.exists() else 0
    if have > entry["bytes"]:
        partial.unlink()
        have = 0
    if have < entry["bytes"]:
        headers = {"Range": f"bytes={have}-"} if have else {}
        with requests.get(entry["url"], headers=headers, stream=True, timeout=60) as r:
            r.raise_for_status()
            if have and r.status_code != 206:  # the server ignored the range: start over
                have = 0
            with open(partial, "ab" if have else "wb") as f:
                for block in r.iter_content(CHUNK):
                    f.write(block)
                    have += len(block)
                    if on_progress:
                        on_progress(have, entry["bytes"])
    digest = sha256(partial)
    if digest != entry["sha256"]:
        partial.unlink()
        raise RuntimeError(f"{entry['file']}: sha256 {digest} instead of {entry['sha256']}; the download was removed")
    os.replace(partial, path)
    stamp.write_text(f"{entry['sha256']} {path.stat().st_size}")
    return path
