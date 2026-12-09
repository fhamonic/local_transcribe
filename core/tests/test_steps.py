"""The parts of step reuse that the pipeline tests cannot reach on Windows: the engine key, the subtitles' record and
the removal of earlier logs."""
import hashlib
import os
from pathlib import Path

import pytest

from local_transcribe import models, pipeline, proc, steps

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


TEXT = "1\n00:00:00,000 --> 00:00:01,500\nÉté, 日本\n\n2\n00:00:01,500 --> 00:00:02,000\nfin\n"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_recorded_subtitles_hash_is_the_hash_of_the_written_file(tmp_path):
    # The pipeline tests that reach _export skip on Windows, where a newline translation would make every second run
    # take the core's own SRT for an edited one
    path, warnings, pending = tmp_path / "talk.srt", [], []
    recorded = pipeline._export(path, TEXT, None, warnings.append, pending.append)
    assert recorded == models.sha256(path)
    newer = TEXT.replace("fin", "end")
    assert pipeline._export(path, newer, {path.name: recorded}, warnings.append, pending.append) == models.sha256(path)
    assert path.read_text(encoding="utf-8") == newer and warnings == []
    written = models.sha256(path)
    path.write_bytes(path.read_bytes() + b"\n")  # the user's edit
    edited = path.read_bytes()
    assert pipeline._export(path, TEXT, {path.name: written}, warnings.append, pending.append) == written
    assert path.read_bytes() == edited and len(warnings) == 1


def test_the_hashes_the_subtitles_may_hold_are_recorded_before_they_are_replaced(tmp_path):
    """A run that stops before project.json records the new hash leaves this record: either hash is the core's."""
    path, warnings, pending = tmp_path / "talk.srt", [], []
    path.write_bytes(TEXT.encode("utf-8"))
    newer = TEXT.replace("fin", "end")
    recorded = pipeline._export(path, newer, {path.name: sha256(TEXT)}, warnings.append,
                                lambda hashes: pending.append((hashes, path.read_text(encoding="utf-8"))))
    assert pending == [([sha256(TEXT), sha256(newer)], TEXT)] and recorded == sha256(newer)
    entry = [sha256(TEXT), sha256(newer)]
    for text in (TEXT, newer):
        assert pipeline._export(path, text, {path.name: entry}, warnings.append, lambda hashes: None) == sha256(text)
        assert path.read_text(encoding="utf-8") == text and warnings == []
    path.write_bytes(b"the user's edit")
    pending.clear()
    assert pipeline._export(path, TEXT, {path.name: entry}, warnings.append, pending.append) == entry
    # A list holding the edit's hash would make it the core's
    assert path.read_bytes() == b"the user's edit" and len(warnings) == 1 and pending == []
    path.unlink()  # as the warning says
    assert pipeline._export(path, TEXT, {path.name: entry}, warnings.append, pending.append) == sha256(TEXT)
    assert pending == [[sha256(TEXT)]] and len(warnings) == 1


def test_subtitles_that_already_hold_the_text_are_not_replaced(tmp_path, monkeypatch):
    """A player holding them open on Windows would fail a run that has nothing to change."""
    path, warnings, pending = tmp_path / "talk.srt", [], []
    path.write_bytes(TEXT.encode("utf-8"))

    def held(src, dst):
        raise PermissionError(13, "in use by another program", str(dst))
    monkeypatch.setattr(proc, "replace", held)
    for exports in (None, {path.name: sha256(TEXT)}, {path.name: "0" * 64}):
        assert pipeline._export(path, TEXT, exports, warnings.append, pending.append) == sha256(TEXT)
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
    assert pipeline._export(path, TEXT, {named.name: sha256(TEXT)}, warnings.append, lambda hashes: None) == sha256(
        TEXT)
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
    pipeline._clear_logs(logs, [])
    assert held.is_file() and [p.name for p in logs.iterdir()] == ["attempt0"]
