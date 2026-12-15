"""Step reuse below the pipeline: the engine and step keys, and the parts the pipeline tests cannot reach on Windows,
the subtitles' record and the removal of earlier logs."""
import hashlib
import os
import sys
from pathlib import Path

import pytest

from local_transcribe import models, proc, settings, steps, whisper
from local_transcribe.pipeline import logfiles, protected_exports

# As the whisper.cpp builds ship them: whisper-vulkan-win-x64 and the Linux build
WINDOWS = ["whisper-server.exe", "whisper.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu-x64.dll", "ggml-vulkan.dll",
           "msvcp140.dll", "vcomp140.dll", "vcruntime140.dll", "BUILD_INFO.txt", "LICENSE"]
LINUX = ["whisper-server", "whisper-cli", "libwhisper.so.1.9.5", "libggml.so.0.26.0", "libggml-base.so.0.26.0",
         "libggml-cpu-x64.so", "libggml-vulkan.so", "LICENSE"]


@pytest.mark.parametrize("names, libraries", [
    (WINDOWS, ["ggml-base.dll", "ggml-cpu-x64.dll", "ggml-vulkan.dll", "ggml.dll", "whisper.dll"]),
    (LINUX, ["libggml-base.so.0.26.0", "libggml-cpu-x64.so", "libggml-vulkan.so", "libggml.so.0.26.0",
             "libwhisper.so.1.9.5"]),
], ids=["windows", "linux"])
def test_the_engine_key_holds_the_binary_and_the_whisper_and_ggml_libraries_beside_it(tmp_path, names, libraries):
    for i, name in enumerate(names):
        (tmp_path / name).write_bytes(bytes([i]) * (i + 1))
    binary = tmp_path / names[0]
    key = steps.engine(binary)
    assert {k: key[k] for k in ("file", "bytes", "sha256")} == {"file": names[0], "bytes": 1,
                                                                "sha256": models.sha256(binary)}
    assert key["libraries"] == [{"file": name, "bytes": (tmp_path / name).stat().st_size,
                                 "sha256": models.sha256(tmp_path / name)} for name in libraries]


def write_files(folder: Path, names: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(name.encode())


def library_entry(path: Path) -> dict:
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": models.sha256(path)}


@pytest.mark.skipif(sys.platform == "win32", reason="the Linux archive's links")
def test_the_nemo_engine_key_holds_the_binary_and_every_library_in_its_lib_folder(tmp_path):
    """As NeMo-Speech.cpp's Linux archive lays it out: bin/nemo-speech, and lib/ with real files and links to them."""
    root = tmp_path / "nemo-speech-0.3.1-linux-x86_64-vulkan"
    write_files(root / "bin", ["nemo-speech"])
    write_files(root / "lib", ["libggml-base.so.0.25.1", "libllama.so.0.5.0", "libnemo_speech_asr.so", "libgomp.so.1",
                               "libatomic.so.1"])
    write_files(root / "share/doc", ["README.md"])
    (root / "lib/cmake").mkdir()
    for link, target in (("libggml-base.so.0", "libggml-base.so.0.25.1"), ("libggml-base.so", "libggml-base.so.0")):
        (root / "lib" / link).symlink_to(target)
    # Reached through a link, as an install script may leave it: the libraries are found from the real file
    (tmp_path / "nemo-speech").symlink_to(root / "bin/nemo-speech")
    key = steps.nemo_engine(tmp_path / "nemo-speech")
    assert {k: key[k] for k in ("bytes", "sha256")} == {k: library_entry(root / "bin/nemo-speech")[k]
                                                         for k in ("bytes", "sha256")}
    assert key["libraries"] == [library_entry(root / "lib" / name) for name in (
        "libatomic.so.1", "libggml-base.so.0.25.1", "libgomp.so.1", "libllama.so.0.5.0", "libnemo_speech_asr.so")]


def test_the_nemo_engine_key_on_windows_holds_the_dlls_beside_the_exe(tmp_path):
    write_files(tmp_path / "bin", ["nemo-speech.exe", "ggml.dll", "llama.dll", "nemo_speech_asr.dll", "msvcp140.dll",
                                   "LICENSE.txt"])
    key = steps.nemo_engine(tmp_path / "bin/nemo-speech.exe")
    assert key["file"] == "nemo-speech.exe"
    assert [entry["file"] for entry in key["libraries"]] == ["ggml.dll", "llama.dll", "msvcp140.dll",
                                                            "nemo_speech_asr.dll"]


def test_a_prompt_is_in_the_transcription_key_by_its_text_and_rule():
    def parameters(*prompt: str) -> dict:
        key = steps.transcribe("ab" * 32, {"file": "whisper-server"}, "large-v3", "silero-v6.2.0", "auto", *prompt)
        return key["parameters"]
    # Written out, as golden/step_keys.json has the one without a prompt: a change here transcribes again every video
    # that was given a prompt
    assert parameters("Zorblat, l'été") == {"language": "auto", "request": {
        "response_format": "verbose_json", "beam_size": "5", "temperature": "0.0", "temperature_inc": "0.4",
        "entropy_thold": "2.20", "logprob_thold": "-0.8", "no_speech_thold": "0.4", "max_context": "prompt+1",
        "suppress_nst": "true", "split_on_word": "true", "vad": "true", "vad_threshold": "0.6",
        "vad_min_silence_duration_ms": "500", "vad_max_speech_duration_s": "20", "vad_speech_pad_ms": "400",
        "max_len": "1", "prompt": "Zorblat, l'été", "carry_initial_prompt": "true"}}
    assert parameters("") == parameters() == {"language": "auto", "request": whisper.TRANSCRIBE}


def test_what_a_record_was_asked_is_read_from_any_shape():
    def asked(language: str = "auto", model: str = "auto", prompt: str = "") -> settings.Transcribe:
        return settings.Transcribe(language, model, prompt, speakers=True)
    engine = {"file": "whisper-server"}
    record = steps.transcribe("ab" * 32, engine, "large-v3", "silero-v6.2.0", "fr", "Zorblat")
    # record["language"], the one found, is not the one asked
    assert steps.asked_otherwise({**record, "language": "en"}, asked("fr", prompt="Zorblat")) == {}
    assert list(steps.asked_otherwise(record, asked(model="large-v3-turbo", prompt="Quibbix")).items()) == [
        ("language", ("auto", "fr")), ("model", ("large-v3-turbo", "large-v3")), ("prompt", ("Quibbix", "Zorblat"))]
    without = steps.transcribe("ab" * 32, engine, "large-v3", "silero-v6.2.0", "auto")
    assert steps.asked_otherwise(without, asked(model="large-v3")) == {}
    assert steps.asked_otherwise(without, asked(prompt="Zorblat")) == {"prompt": ("Zorblat", "")}
    # What a damaged record does not say is no difference
    now = asked("fr", "large-v3-turbo", "Zorblat")
    for damaged in (None, {}, {"parameters": 3, "model": "x"}, {"parameters": {"request": []}, "model": {"name": None}},
                    {"parameters": {"language": 3, "request": {"prompt": ["x"]}}}):
        assert steps.asked_otherwise(damaged, now) == {}
    assert steps.asked_otherwise({"parameters": {"language": "en"}}, now) == {"language": ("fr", "en")}


def test_the_diarize_key_changes_with_the_audio_engine_model_and_preset_only(tmp_path, monkeypatch):
    write_files(tmp_path / "bin", ["nemo-speech", "libnemo_speech_asr.so"])
    engine = steps.nemo_engine(tmp_path / "bin/nemo-speech")
    key = steps.diarize("ab" * 32, engine, "nemotron-3-diarization-q8_0", "v3-offline")
    assert key == {"input": {"pcm_sha256": "ab" * 32}, "engine": engine,
                   "model": {"name": "nemotron-3-diarization-q8_0",
                             "sha256": models.manifest()["nemotron-3-diarization-q8_0"]["sha256"]},
                   "parameters": {"preset": "v3-offline"}}
    # What the record holds beyond the key, the device included, is not compared
    record = {**key, "device": {"attempt": "CPU", "flags": ["--device", "cpu"]}, "labels": 2}
    assert steps.same(record, steps.diarize("ab" * 32, engine, "nemotron-3-diarization-q8_0", "v3-offline"))
    assert not steps.same(record, steps.diarize("cd" * 32, engine, "nemotron-3-diarization-q8_0", "v3-offline"))
    assert not steps.same(record, steps.diarize("ab" * 32, engine, "nemotron-3-diarization-q8_0", "v3-streaming"))
    (tmp_path / "bin/libnemo_speech_asr.so").write_bytes(b"an update")
    assert not steps.same(record, steps.diarize("ab" * 32, steps.nemo_engine(tmp_path / "bin/nemo-speech"),
                                                "nemotron-3-diarization-q8_0", "v3-offline"))
    manifest = models.manifest()
    manifest["nemotron-3-diarization-q8_0"]["sha256"] = "0" * 64
    monkeypatch.setattr(models, "manifest", lambda: manifest)
    assert not steps.same(record, steps.diarize("ab" * 32, engine, "nemotron-3-diarization-q8_0", "v3-offline"))


TEXT = "1\n00:00:00,000 --> 00:00:01,500\nÉté, 日本\n\n2\n00:00:01,500 --> 00:00:02,000\nfin\n"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_recorded_subtitles_hash_is_the_hash_of_the_written_file(tmp_path):
    # The pipeline tests that reach _export skip on Windows, where a newline translation would make every second run
    # take the core's own SRT for an edited one
    path, warnings, pending = tmp_path / "talk.srt", [], []
    recorded = protected_exports._export(path, TEXT, None, warnings.append, pending.append)
    assert recorded == models.sha256(path)
    newer = TEXT.replace("fin", "end")
    assert protected_exports._export(path, newer, {path.name: recorded}, warnings.append,
                                     pending.append) == models.sha256(path)
    assert path.read_text(encoding="utf-8") == newer and warnings == []
    written = models.sha256(path)
    path.write_bytes(path.read_bytes() + b"\n")  # the user's edit
    edited = path.read_bytes()
    assert protected_exports._export(path, TEXT, {path.name: written}, warnings.append, pending.append) == written
    assert path.read_bytes() == edited and len(warnings) == 1


def test_the_hashes_the_subtitles_may_hold_are_recorded_before_they_are_replaced(tmp_path):
    """A run that stops before project.json records the new hash leaves this record: either hash is the core's."""
    path, warnings, pending = tmp_path / "talk.srt", [], []
    path.write_bytes(TEXT.encode("utf-8"))
    newer = TEXT.replace("fin", "end")
    recorded = protected_exports._export(path, newer, {path.name: sha256(TEXT)}, warnings.append,
                                         lambda hashes: pending.append((hashes, path.read_text(encoding="utf-8"))))
    assert pending == [([sha256(TEXT), sha256(newer)], TEXT)] and recorded == sha256(newer)
    entry = [sha256(TEXT), sha256(newer)]
    for text in (TEXT, newer):
        assert protected_exports._export(path, text, {path.name: entry}, warnings.append,
                                         lambda hashes: None) == sha256(text)
        assert path.read_text(encoding="utf-8") == text and warnings == []
    path.write_bytes(b"the user's edit")
    pending.clear()
    assert protected_exports._export(path, TEXT, {path.name: entry}, warnings.append, pending.append) == entry
    # A list holding the edit's hash would make it the core's
    assert path.read_bytes() == b"the user's edit" and len(warnings) == 1 and pending == []
    path.unlink()  # as the warning says
    assert protected_exports._export(path, TEXT, {path.name: entry}, warnings.append, pending.append) == sha256(TEXT)
    assert pending == [[sha256(TEXT)]] and len(warnings) == 1


def test_subtitles_that_already_hold_the_text_are_not_replaced(tmp_path, monkeypatch):
    """A player holding them open on Windows would fail a run that has nothing to change."""
    path, warnings, pending = tmp_path / "talk.srt", [], []
    path.write_bytes(TEXT.encode("utf-8"))

    def held(src, dst):
        raise PermissionError(13, "in use by another program", str(dst))
    monkeypatch.setattr(proc, "replace", held)
    for exports in (None, {path.name: sha256(TEXT)}, {path.name: "0" * 64}):
        assert protected_exports._export(path, TEXT, exports, warnings.append, pending.append) == sha256(TEXT)
    assert warnings == [] and pending == []


@pytest.mark.parametrize("there", ["the same file", "another file", "no file"])
def test_subtitles_named_in_another_case_have_the_record_of_the_same_file(tmp_path, there):
    """A source typed in another case on a disk that ignores case (NTFS, exFAT) names the subtitles that way too."""
    named, path = tmp_path / "Talk.srt", tmp_path / "talk.srt"
    edited = TEXT.replace("fin", "fin (sic)").encode("utf-8")
    named.write_bytes(edited)
    ignores_case = path.exists()
    if there == "another file":
        if ignores_case:
            pytest.skip("the disk ignores case: the other spelling is the same file")
        path.write_bytes(b"another file, which has no record")
    elif there == "the same file" and not ignores_case:
        os.link(named, path)  # stands for the other spelling of the same file
    elif there == "no file":
        named.unlink()  # deleted, as the warning says
    warnings = []
    assert protected_exports._export(path, TEXT, {named.name: sha256(TEXT)}, warnings.append,
                                     lambda hashes: None) == sha256(TEXT)
    if there == "the same file":
        assert path.read_bytes() == edited and len(warnings) == 1
    else:
        assert path.read_text(encoding="utf-8") == TEXT and warnings == []
        assert there == "no file" or named.read_bytes() == edited


def test_a_log_that_cannot_be_removed_is_left_in_its_folder(tmp_path, monkeypatch):
    """A log a viewer holds open on Windows: it must not fail the run that clears the logs."""
    logs = tmp_path / "logs"
    held, other = logs / "attempt0/whisper-server.log", logs / "attempt1/whisper-server.log"
    for log in (held, other):
        log.parent.mkdir(parents=True)
        log.write_text("# a log")
    unlink = Path.unlink

    def held_open(self, missing_ok=False):
        if self == held:
            raise PermissionError(13, "in use by another program", str(self))
        unlink(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", held_open)
    logfiles.clear_logs(logs, [])
    assert held.is_file() and [p.name for p in logs.iterdir()] == ["attempt0"]


def test_clearing_a_steps_logs_removes_what_its_attempt_folders_can_hold_and_nothing_else(tmp_path):
    logs = tmp_path / "logs/diarize"
    # A killed core can leave the output's .tmp and, on Windows, the model's link
    write_files(logs / "attempt0", ["nemo-speech.log", "diarize.nemo.yaml", "diarization.nemo.json",
                                    "diarization.nemo.json.tmp", "nemotron.4242.gguf"])
    write_files(logs / "attempt1", ["nemo-speech.log", "notes.txt"])
    write_files(tmp_path / "logs/attempt0", ["whisper-server.log"])
    logfiles.clear_logs(logs, [])
    assert [p.name for p in logs.iterdir()] == ["attempt1"] and [p.name for p in (logs / "attempt1").iterdir()] == [
        "notes.txt"]
    # Another step's attempt folders are not this step's to clear
    assert (tmp_path / "logs/attempt0/whisper-server.log").is_file()
