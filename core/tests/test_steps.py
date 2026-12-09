"""The step keys' parts that the pipeline tests cannot reach on Windows."""
import pytest

from local_transcribe import models, steps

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


def test_the_recorded_subtitles_hash_is_the_hash_of_the_written_file(tmp_path):
    # The pipeline tests that reach _export skip on Windows, where a newline translation would make every second run
    # take the core's own SRT for an edited one
    from local_transcribe import pipeline
    path, warnings = tmp_path / "talk.srt", []
    text = "1\n00:00:00,000 --> 00:00:01,500\nÉté, 日本\n\n2\n00:00:01,500 --> 00:00:02,000\nfin\n"
    recorded = pipeline._export(path, text, None, warnings.append)
    assert recorded == models.sha256(path)
    newer = text.replace("fin", "end")
    assert pipeline._export(path, newer, {path.name: recorded}, warnings.append) == models.sha256(path)
    assert path.read_text(encoding="utf-8") == newer and warnings == []
    written = models.sha256(path)
    path.write_bytes(path.read_bytes() + b"\n")  # the user's edit
    edited = path.read_bytes()
    assert pipeline._export(path, text, {path.name: written}, warnings.append) == written
    assert path.read_bytes() == edited and len(warnings) == 1
