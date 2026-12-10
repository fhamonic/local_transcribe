"""Step records (PLAN.md 5.5): what a step's output was made from, stored with the output under "steps". A step is
done again unless the record it would write has the key of the stored one. The rest of a record tells what happened
(the device, the language found) and is never compared."""
import hashlib
import json
import re
from pathlib import Path

from local_transcribe import media, models, voiceprint, whisper

KEY = ("input", "engine", "model", "parameters")


def stored(data, step: str) -> dict | None:
    """The record of `step` in the content of an output file, if it has one."""
    records = data.get("steps") if isinstance(data, dict) else None
    record = records.get(step) if isinstance(records, dict) else None
    return record if isinstance(record, dict) else None


def same(record, expected: dict) -> bool:
    # Stored records went through JSON: a tuple expected here would never equal the list read back
    key = json.loads(json.dumps({k: expected.get(k) for k in KEY}))
    return isinstance(record, dict) and {k: record.get(k) for k in KEY} == key


def audio(source: dict) -> dict:
    """The audio step's key: the source's file name, bytes and mtime as project.json records them, ffmpeg's version line
    and the extraction options. Not its folder: a project moved with its video, or reached through a link, is the same
    project (pipeline._is_source)."""
    return {"input": {"file": Path(source["path"]).name, "bytes": source["bytes"], "mtime": source["mtime"]},
            "engine": media.version(), "parameters": {"input": media.INPUT_OPTIONS, "output": media.WAV_OPTIONS}}


def _file(path: Path) -> dict:
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": models.sha256(path)}


# whisper.cpp's model code is in these, not in the binary: an update can change them and leave whisper-server unchanged
_LIBRARY = re.compile(r"(lib)?(whisper|ggml)[^/\\]*\.(dll|dylib|so(\.\d+)*)", re.IGNORECASE)


def engine(binary: Path) -> dict:
    """The engine's key: the binary, and the whisper and ggml libraries beside the file it is (libwhisper.so.1.9.5,
    libggml-*.so; whisper.dll, ggml-*.dll). A link to a library is not counted: the file it names is."""
    libraries = [p for p in sorted(binary.resolve().parent.iterdir())
                 if _LIBRARY.fullmatch(p.name) and not p.is_symlink() and p.is_file()]
    return {**_file(binary), "libraries": [_file(p) for p in libraries]}


# Every shared library, not only ggml's: nemo-speech's code is also in libllama*, libnemo_speech_* and the OpenMP
# runtime it ships
_SHARED = re.compile(r".+\.(dll|dylib|so(\.\d+)*)", re.IGNORECASE)


def nemo_engine(binary: Path) -> dict:
    """nemo-speech's engine key: the binary, and every shared library beside the file it is (Windows) and in ../lib
    from it (Linux, as its RPATH $ORIGIN/../lib finds them). A link to a library is not counted: the file it names
    is."""
    real = binary.resolve()
    libraries = [p for folder in (real.parent, real.parent.parent / "lib") if folder.is_dir()
                 for p in sorted(folder.iterdir()) if _SHARED.fullmatch(p.name) and not p.is_symlink() and p.is_file()]
    return {**_file(binary), "libraries": [_file(p) for p in libraries]}


def transcribe(pcm_sha256: str, engine: dict, model: str, vad_model: str, language: str) -> dict:
    """The transcription's key. `model` is a manifest name, never "auto": with "auto" the device decides it.
    `language` is the one asked, "auto" included."""
    manifest = models.manifest()
    return {"input": {"pcm_sha256": pcm_sha256},
            "engine": engine,
            "model": {"name": model, "sha256": manifest[model]["sha256"], "dtw": manifest[model]["dtw"],
                      "vad": {"name": vad_model, "sha256": manifest[vad_model]["sha256"]}},
            "parameters": {"language": language, "request": whisper.TRANSCRIBE}}


def diarize(pcm_sha256: str, engine: dict, model: str, preset: str) -> dict:
    """The diarization's key: `engine` from nemo_engine(), `model` a manifest name. Not the device: results differ
    little from one device to another, and one is not redone because another device happens to work this time."""
    return {"input": {"pcm_sha256": pcm_sha256},
            "engine": engine,
            "model": {"name": model, "sha256": models.manifest()[model]["sha256"]},
            "parameters": {"preset": preset}}


def canonical_sha256(data) -> str:
    """The sha256 of `data` as JSON with sorted keys and no spaces: the same data gives the same hash."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def embed(pcm_sha256: str, turns: dict, engine: dict, min_speech_ms: int) -> dict:
    """The voiceprints' key: the audio, and the overlapping `turns` diarize.turns() rebuilds from nemo-speech's output,
    by the sha256 of their canonical JSON; `engine`, voiceprint.Embedder.versions(); the model and how its input is
    made (voiceprint.RECIPE); the rules that choose the pieces and the least speech a voiceprint needs."""
    return {"input": {"pcm_sha256": pcm_sha256, "turns_sha256": canonical_sha256(turns)},
            "engine": engine,
            "model": {"name": voiceprint.MODEL, "sha256": models.manifest()[voiceprint.MODEL]["sha256"],
                      "recipe": voiceprint.RECIPE},
            "parameters": {"rules": voiceprint.RULES, "min_speech_ms": min_speech_ms}}
