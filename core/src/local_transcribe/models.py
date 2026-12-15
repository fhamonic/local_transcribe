"""The model files the engines load: where they come from, and downloading them with resume, retries and a checksum,
one process at a time."""
import hashlib
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
from importlib import resources
from pathlib import Path

import requests

from local_transcribe import proc

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

CHUNK = 1 << 20
TIMEOUT_S = 60  # to connect, and between two reads: a stalled download is retried
RETRIES = 3  # attempts in a row that bring no byte; one that does starts the count again
RETRY_PAUSE_S = 3  # times the retry's number, so that a dropped Wi-Fi can come back
LOCK_POLL_S = 0.5
RETRYABLE = (requests.ConnectionError, requests.exceptions.ChunkedEncodingError, requests.Timeout)


def _retryable(e: Exception) -> bool:
    if isinstance(e, requests.HTTPError):  # a busy or failing mirror, not a missing file
        status = e.response.status_code if e.response is not None else 0
        return status == 429 or status >= 500
    return isinstance(e, RETRYABLE)


def manifest() -> dict:
    return json.loads(resources.files("local_transcribe").joinpath("models.json").read_text(encoding="utf-8"))


def whisper_models() -> list[str]:
    """The manifest's Whisper models: the values transcribe's `model` takes besides "auto"."""
    return [name for name, entry in manifest().items() if "dtw" in entry]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def amount(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def try_lock(fd: int) -> bool:
    """Takes an exclusive lock on the open file `fd`, unless another process holds it."""
    try:
        if sys.platform == "win32":
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # LK_LOCK gives up after 10 tries, a download takes minutes
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except (BlockingIOError, PermissionError):  # EWOULDBLOCK on POSIX, EACCES on Windows
        return False


@contextmanager
def locked(path: Path, on_wait=None):
    """Holds an exclusive lock on the file `path` against other processes, waiting for it as long as it takes;
    on_wait() is called once if it has to wait. The system drops the lock of a process that dies. The file stays:
    removing it would let a process that waits on it and a newcomer each lock a different file."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)  # msvcrt locks the byte at the offset: never read or write it
    try:
        waited = False
        while not try_lock(fd):
            if on_wait and not waited:
                on_wait()
            waited = True
            time.sleep(LOCK_POLL_S)
        try:
            yield
        finally:
            if sys.platform == "win32":
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def verified(path: Path, stamp: Path, entry: dict) -> bool:
    return path.exists() and stamp.exists() and stamp.read_text().strip() == f"{entry['sha256']} {path.stat().st_size}"


def download(entry: dict, partial: Path, on_progress) -> None:
    """Fills `partial` up to entry['bytes'], resuming what it holds. A dropped connection, a body that ends early, a
    stall or an HTTP 429 or 5xx is retried from what reached the disk; after RETRIES attempts in a row that bring
    nothing, the file is left for the next run to resume."""
    total, error, attempt, before = entry["bytes"], None, 0, -1
    while True:
        have = size(partial)
        if have >= total:
            return
        attempt = 0 if have > before else attempt + 1
        before = have
        if attempt > RETRIES:
            raise RuntimeError(f"{entry['file']}: the download stopped at {amount(have)} of {amount(total)} "
                               f"({error or 'the server ended it early'}); run again to resume it")
        if attempt:
            time.sleep(RETRY_PAUSE_S * attempt)
        free = shutil.disk_usage(partial.parent).free
        if free < total - have:
            raise RuntimeError(f"not enough space in {partial.parent} for {entry['file']}: it needs "
                               f"{amount(total - have)} more and {amount(free)} is free")
        error = None
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(entry["url"], headers=headers, stream=True, timeout=TIMEOUT_S) as r:
                r.raise_for_status()
                if have and r.status_code != 206:  # the server ignored the range: start over
                    have = 0
                with open(partial, "ab" if have else "wb") as f:
                    for block in r.iter_content(CHUNK):
                        f.write(block)
                        have += len(block)
                        if on_progress:
                            on_progress(have, total)
        except Exception as e:
            if not _retryable(e):
                raise
            error = e


def ensure(name: str, folder: Path, on_progress=None, entry: dict | None = None, on_wait=None) -> Path:
    """The path of model `name` in `folder`, downloaded first if missing. A file is used only once its sha256 has
    matched; the match is remembered in a `.verified` file next to it, so a 3 GB model is hashed once. Processes that
    need the same model take turns, so the second waits for the first one's download instead of corrupting it;
    on_wait() tells when that happens."""
    entry = entry or manifest()[name]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / entry["file"]
    stamp = path.with_name(path.name + ".verified")
    if verified(path, stamp, entry):
        return path
    with locked(path.with_name(path.name + ".lock"), on_wait):
        if verified(path, stamp, entry):  # another process got it while this one waited
            return path
        if path.exists() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]:
            stamp.write_text(f"{entry['sha256']} {path.stat().st_size}")
            return path
        partial = path.with_name(path.name + ".part")
        if size(partial) > entry["bytes"]:
            partial.unlink()
        download(entry, partial, on_progress)
        digest = sha256(partial)
        if digest != entry["sha256"]:
            partial.unlink()
            raise RuntimeError(f"{entry['file']}: sha256 {digest} instead of {entry['sha256']}; "
                               "the download was removed")
        proc.replace(partial, path)
        stamp.write_text(f"{entry['sha256']} {path.stat().st_size}")
        return path
