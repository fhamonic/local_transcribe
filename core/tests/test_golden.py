"""What the program writes, frozen whole in golden/, and the step keys of fixed files: a change to a byte of a project's
files, or to what decides whether a step is done again, fails here even where no other test looks. Fields that differ
from one run or machine to another are written as NOT_COMPARED, each named in NORMALISED.

After a deliberate change, LT_WRITE_GOLDEN=1 writes the files again and fails the tests, so that the change is read in
`git diff` before it is committed. The project's audio must be that of golden/first/project.json: its samples are those
ffmpeg 4.4.2 (Ubuntu 22.04's) decodes two_voices.mp3 into."""
import difflib
import json
import os
import re
import shutil
from pathlib import Path

import pytest

from local_transcribe import diarize, media, paths, steps, voiceprint
from test_pipeline import FIXTURES, run  # noqa: F401  run: the Run harness, which skips on Windows

GOLDEN = Path(__file__).parent / "golden"
WRITE = os.environ.get("LT_WRITE_GOLDEN") == "1"
NOT_COMPARED = "<not compared>"
# What the fake whisper-server hears (one word per segment, spread over the audio), and where fake nemo-speech puts the
# two voices: where they change in two_voices.mp3 (fixtures/README.md), with an overlap and a gap
TEXT = ("And so, my fellow Americans: ask not what your country can do for you, ask what you can do for your country. "
        "My fellow citizens of the world: ask not what America will do for you, but what together we can do for the "
        "freedom of man.")
SEGMENTS = [[0, 4.85, 1], [4.6, 18.0, 2], [18.6, 30.75, 2], [30.75, 40, 1]]
MTIME = 1765400000.0  # the video's, in the audio step's key
PERSON = "0123456789abcdef0123456789abcdef"
# Per file, the fields that are not compared: the ids made at random, the timings, the paths of the run's folder,
# ffmpeg's version line, and the fake engines' launchers, which hold the path of this Python and of the tests
RECORD = (("engine", "bytes"), ("engine", "sha256"), ("seconds",))
NORMALISED = {
    "project.json": [("id",), ("source", "path"), ("seconds", "*"), ("steps", "audio", "engine"),
                     *(("steps", step, *field) for step in ("transcribe", "diarize") for field in RECORD)],
    "whisper.json": [("steps", "transcribe", *field) for field in RECORD],
    "diarization.json": [("steps", "diarize", *field) for field in RECORD],
}


def masked(data, field: tuple):
    """`data` with the value at `field` NOT_COMPARED ("*": every value of a mapping); a field it lacks fails."""
    key, rest = field[0], field[1:]
    if key == "*":
        return {k: masked(v, rest) if rest else NOT_COMPARED for k, v in data.items()}
    assert isinstance(data, dict) and key in data, f"no {key} where {field} was expected"
    return {**data, key: masked(data[key], rest) if rest else NOT_COMPARED}


def normalised(name: str, content: bytes) -> str:
    text = content.decode("utf-8")
    if name not in NORMALISED:
        return text
    data = json.loads(text)
    # As the core writes JSON: compared after the fields are masked, the layout and the order of the keys count too
    assert text == json.dumps(data, ensure_ascii=False, indent=1), f"{name} is not laid out as the core writes JSON"
    for field in NORMALISED[name]:
        data = masked(data, field)
    return json.dumps(data, ensure_ascii=False, indent=1)


def told(messages: list[str], tmp: Path) -> list[str]:
    """`messages` with the run's folder as <tmp> and the time steps took as T."""
    return [re.sub(r" in \d+(\.\d+)? s( \(\d+(\.\d+)?x real time\))?", " in T s", m.replace(str(tmp), "<tmp>"))
            for m in messages]


def snapshot(folder: Path) -> dict[str, str]:
    """The project's files, but its audio and the engines' logs, normalised."""
    return {p.name: normalised(p.name, p.read_bytes()) for p in sorted(folder.iterdir())
            if p.is_file() and p.name != diarize.WAV}


def check(expected: dict[str, str], folders: tuple[str, ...] = ()) -> None:
    """Compares `expected` ({path below golden/: text}) with golden/, whose `folders` hold those files and no other; or
    writes them there under LT_WRITE_GOLDEN=1."""
    held = {f"{f}/{p.name}" for f in folders if (GOLDEN / f).is_dir() for p in (GOLDEN / f).iterdir()}
    if WRITE:
        for name in held - set(expected):
            (GOLDEN / name).unlink()
        for name, text in expected.items():
            (GOLDEN / name).parent.mkdir(parents=True, exist_ok=True)
            (GOLDEN / name).write_bytes(text.encode("utf-8"))
        pytest.fail(f"written again in {GOLDEN}: read the changes with git diff, then run without LT_WRITE_GOLDEN")
    assert sorted(held - set(expected)) == [], "golden files this run did not write"
    differ = []
    for name, text in expected.items():
        frozen = (GOLDEN / name).read_bytes().decode("utf-8") if (GOLDEN / name).is_file() else ""
        if text != frozen:
            # The line ends kept and shown: files that differ only there differ all the same
            differ += [line.rstrip("\n").replace("\r", "\\r") for line in difflib.unified_diff(
                frozen.splitlines(keepends=True), text.splitlines(keepends=True), f"golden/{name}", "this run", n=1)]
    assert not differ, "\n".join(differ[:80])


def test_a_project_transcribed_then_transcribed_again_with_names_is_the_golden_one(run, monkeypatch):
    """two_voices.mp3 transcribed with speakers; then, the voice library holding A's voice as a sample of this
    recording and edits.json naming the other speaker on an earlier diarization, transcribed again: its three steps
    reused, A named by voice, the other by the decision carried, B's voiceprint made."""
    monkeypatch.setenv("FAKE_WHISPER_TEXT", TEXT)
    monkeypatch.setenv("FAKE_NEMO_SEGMENTS", json.dumps(SEGMENTS))
    source = run.tmp / "videos/two_voices.mp3"
    shutil.copyfile(FIXTURES / "two_voices.mp3", source)
    os.utime(source, (MTIME, MTIME))
    folder = run(source=source)
    first, messages = snapshot(folder), told(run.messages, run.tmp)
    project = json.loads((folder / "project.json").read_text(encoding="utf-8"))
    if not WRITE and project["steps"]["audio"]["output"] != json.loads(
            (GOLDEN / "first/project.json").read_text(encoding="utf-8"))["steps"]["audio"]["output"]:
        pytest.fail(f"{media.version()} decodes two_voices.mp3 into other samples than the golden files were made of")
    output = json.loads((folder / "diarization.json").read_text(encoding="utf-8"))["engine_output"]
    # A sample of this recording, label and turns is taken as A's voiceprint, none being made: any vector will do
    sample = {"id": "0123456789abcdef", "model": voiceprint.RECIPE, "rules": voiceprint.RULES,
              "vector": [round(voiceprint.DIM ** -0.5, 7)] * voiceprint.DIM, "seconds": 10.0, "pieces": 1,
              "added": "2026-12-11", "recording": project["steps"]["audio"]["output"]["pcm_sha256"],
              "source": {"kind": "project-speaker", "project_id": project["id"], "folder": str(folder),
                         "file": str(source), "label": "speaker_2",
                         "turns_sha256": steps.canonical_sha256(diarize.turns(output)["diarization"])}}
    voices = paths.voices_dir()
    voices.mkdir(parents=True)
    (voices / f"{PERSON}.json").write_text(json.dumps({"format": 1, "id": PERSON, "name": "Zorblat",
                                                       "created": "2026-12-11", "samples": [sample]}), encoding="utf-8")
    (folder / "edits.json").write_text(json.dumps({"format": 1, "speakers": {"turns_sha256": "0" * 64, "labels": {
        "speaker_7": {"name": "Trellum Ézquiv", "turns": [[0, 4600], [30750, 36972]]}}}}), encoding="utf-8")
    run.messages.clear()
    run(source=source)
    second = snapshot(folder)
    messages += ["", *told(run.messages, run.tmp)]
    assert json.loads(second["project.json"])["reused"] == ["audio", "transcribe", "diarize"]
    check({**{f"first/{name}": text for name, text in first.items()},
           **{f"second/{name}": text for name, text in second.items()},
           "messages.txt": "\n".join(messages) + "\n"}, folders=("first", "second"))


def write_files(folder: Path, names: list[str]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(f"{name}, a stand-in".encode())
    return folder / names[0]


def test_the_step_keys_of_fixed_files_are_the_frozen_ones(tmp_path, monkeypatch):
    """The keys a step's record is compared with (steps.py), on files written here and a stand-in ffmpeg version: an
    existing project is reused as long as these do not change."""
    monkeypatch.setattr(media, "version", lambda: "ffmpeg version 4.4.2 (a stand-in)")
    server = write_files(tmp_path / "whisper", ["whisper-server", "libwhisper.so.1.9.5", "libggml.so.0.26.0",
                                                "libggml-vulkan.so", "whisper-cli", "LICENSE"])
    nemo = write_files(tmp_path / "nemo/bin", ["nemo-speech"])
    write_files(tmp_path / "nemo/lib", ["libnemo_speech_asr.so", "libggml-base.so.0.25.1", "libgomp.so.1"])
    pcm, engine, nemo_engine = "ab" * 32, steps.engine(server), steps.nemo_engine(nemo)
    keys = {"audio": steps.audio({"path": "videos/talk.mp4", "bytes": 123456, "mtime": MTIME}),
            "engine": engine, "nemo_engine": nemo_engine,
            "transcribe": [steps.transcribe(pcm, engine, model, "silero-v6.2.0", language)
                           for model, language in (("large-v3", "auto"), ("large-v3-turbo-q8_0", "fr"))],
            "diarize": steps.diarize(pcm, nemo_engine, "nemotron-3-diarization-q8_0", "v3-offline")}
    check({"step_keys.json": json.dumps(keys, ensure_ascii=False, indent=1) + "\n"})
