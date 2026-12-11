"""Writes that leave a file whole, in a project folder and in the voice library: the text goes to a file beside
the target, which then replaces it in one step, so that the target holds the old content or the new, never part
of it. The JSON reads and the hash that go with those writes are here too."""
import hashlib
import json
from pathlib import Path

from local_transcribe import proc, steps


def write_text(path: Path, text: str) -> None:
    """`path` holds the old content or the new, never part of it. Lines end in "\\n" on every system."""
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_text(text, encoding="utf-8", newline="\n")
        proc.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=1))


def read_json(path: Path) -> dict:
    """The JSON object in `path`; {} when there is none or it cannot be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json_if_changed(path: Path, data) -> None:
    """write_json() unless `path` holds that JSON already, its keys in any order: its bytes and its time stay."""
    new = json.dumps(data, ensure_ascii=False, indent=1)
    try:
        # Not ==, for which true, 1 and 1.0 are equal
        if steps.canonical_sha256(json.loads(path.read_text(encoding="utf-8"))) == steps.canonical_sha256(
                json.loads(new)):
            return
    except (OSError, ValueError):
        pass
    write_text(path, new)
