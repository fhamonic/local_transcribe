import hashlib
import io
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from conftest import make_bundle
from local_transcribe import media, proc

FIXTURES = Path(__file__).parent / "fixtures"


def test_probe_and_extract_an_mp3(ffmpeg):
    info = media.probe(FIXTURES / "jfk.mp3")
    assert info.has_audio and info.fps is None and 10.5 < info.duration_s < 11.5


def test_extract_gives_16k_mono_pcm(ffmpeg, tmp_path):
    out = tmp_path / "sub/audio.wav"
    media.extract_wav(FIXTURES / "jfk.mp3", out)
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert 10.5 < w.getnframes() / 16000 < 11.5
    assert not list(tmp_path.glob("sub/*.part*"))


def test_a_video_reports_its_frame_rate(ffmpeg, tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-filter_complex", "testsrc=size=64x64:rate=25:duration=1;"
                    "sine=frequency=440:duration=1", "-shortest", "-pix_fmt", "yuv420p", str(video)], check=True)
    info = media.probe(video)
    assert info.has_audio and info.fps == pytest.approx(25) and not info.variable_fps


def test_a_file_without_audio_fails_clearly(ffmpeg, tmp_path):
    video = tmp_path / "silent.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-filter_complex", "testsrc=size=64x64:rate=10:duration=1",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    assert not media.probe(video).has_audio
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        media.extract_wav(video, tmp_path / "a.wav")
    assert not (tmp_path / "a.wav").exists()


def test_a_rename_that_keeps_failing_leaves_no_partial(ffmpeg, tmp_path, monkeypatch):
    def locked(a, b):
        raise PermissionError(32, "The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(proc, "REPLACE_WAITS_S", (0,) * 9)
    monkeypatch.setattr(proc.os, "replace", locked)
    with pytest.raises(PermissionError):
        media.extract_wav(FIXTURES / "jfk.mp3", tmp_path / "audio.wav")
    assert list(tmp_path.iterdir()) == []


def test_the_source_is_never_replaced_by_its_audio(ffmpeg, tmp_path):
    source = tmp_path / "audio.wav"
    subprocess.run([ffmpeg, "-v", "error", "-filter_complex", "sine=frequency=440:duration=1", "-ar", "48000", "-ac",
                    "2", str(source)], check=True)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="source itself"):
        media.extract_wav(source, tmp_path / "." / "audio.wav")
    assert source.read_bytes() == before


def test_tool_takes_a_file_not_a_folder_of_that_name(tmp_path, monkeypatch):
    (tmp_path / "ffmpeg").mkdir()
    (tmp_path / "ffmpeg.exe").write_text("")
    monkeypatch.setenv("LT_FFMPEG_DIR", str(tmp_path))
    assert media.tool("ffmpeg") == str(tmp_path / "ffmpeg.exe")


def test_a_windows_bundles_ffmpeg_comes_after_the_variable_and_the_path_never(tmp_path, monkeypatch):
    given, bundled = tmp_path / "given", make_bundle(tmp_path / "bundle", monkeypatch) / "engines/ffmpeg"
    for folder in (given, bundled):
        folder.mkdir(parents=True)
        (folder / "ffmpeg").write_text("")
    monkeypatch.setattr(media.shutil, "which", lambda name: "the path's")
    monkeypatch.setattr(proc, "WINDOWS", True)
    monkeypatch.setenv("LT_FFMPEG_DIR", str(given))
    assert media.tool("ffmpeg") == str(given / "ffmpeg")
    monkeypatch.delenv("LT_FFMPEG_DIR")
    assert media.tool("ffmpeg") == str(bundled / "ffmpeg")
    (bundled / "ffmpeg").unlink()
    with pytest.raises(FileNotFoundError, match="ffmpeg is missing: extract the archive"):
        media.tool("ffmpeg")
    monkeypatch.setattr(proc, "WINDOWS", False)  # Linux's bundle has none
    assert media.tool("ffmpeg") == "the path's"


def riff(*chunks: tuple[bytes, bytes]) -> bytes:
    """A RIFF WAVE file of (id, content) chunks, each padded to an even size."""
    body = b"WAVE" + b"".join(cid + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2) for cid, data in chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def chunks(content: bytes) -> list[tuple[bytes, bytes]]:
    out, i = [], 12
    while i + 8 <= len(content):
        size = struct.unpack("<I", content[i + 4:i + 8])[0]
        out.append((content[i:i + 4], content[i + 8:i + 8 + size]))
        i += 8 + size + size % 2
    return out


SAMPLES = struct.pack("<5h", 0, 1000, -1000, 32767, -32768)
FMT = (b"fmt ", struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16))  # PCM, mono, 16 kHz, 16-bit
INFO = (b"LIST", b"INFOISFT\x0e\x00\x00\x00Lavf58.76.100\x00")  # as ffmpeg 4.4 writes it


def test_riff_builds_what_wave_writes():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(SAMPLES)
    assert riff(FMT, (b"data", SAMPLES)) == buf.getvalue()


@pytest.mark.parametrize("layout", [
    [FMT, (b"data", SAMPLES)],
    [FMT, INFO, (b"data", SAMPLES)],
    [FMT, (b"data", SAMPLES), INFO],
    [FMT, (b"junk", b"odd"), (b"data", SAMPLES)],  # 3 bytes and a pad byte
], ids=["without LIST", "LIST before data", "LIST after data", "odd chunk"])
def test_the_audio_hash_is_that_of_the_samples_alone(tmp_path, layout):
    path = tmp_path / "audio.wav"
    path.write_bytes(riff(*layout))
    assert media.pcm_sha256(path) == hashlib.sha256(SAMPLES).hexdigest()


def test_other_samples_hash_differently(tmp_path):
    path = tmp_path / "audio.wav"
    path.write_bytes(riff(FMT, INFO, (b"data", SAMPLES[:-2] + b"\0\0")))
    assert media.pcm_sha256(path) != hashlib.sha256(SAMPLES).hexdigest()


def test_a_data_chunk_longer_than_the_file_is_read_to_its_end(tmp_path):
    content = bytearray(riff(FMT, (b"data", SAMPLES)))
    content[40:44] = b"\xff\xff\xff\xff"  # the size a writer that cannot seek back leaves
    path = tmp_path / "audio.wav"
    path.write_bytes(content)
    assert media.pcm_sha256(path) == hashlib.sha256(SAMPLES).hexdigest()


@pytest.mark.parametrize("content, error", [(b"RIFX\0\0\0\0WAVE", "not a RIFF WAVE"), (riff(FMT, INFO), "no data chunk"),
                                            (b"", "not a RIFF WAVE")])
def test_a_file_that_is_not_a_wav_is_refused(tmp_path, content, error):
    path = tmp_path / "audio.wav"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=error):
        media.pcm_sha256(path)


def test_ffmpegs_wav_hashes_as_the_samples_wave_reads(ffmpeg, tmp_path):
    path = tmp_path / "audio.wav"
    media.extract_wav(FIXTURES / "jfk.mp3", path)
    assert b"LIST" in [cid for cid, _ in chunks(path.read_bytes())]
    with wave.open(str(path)) as w:
        samples = w.readframes(w.getnframes())
    assert media.pcm_sha256(path) == hashlib.sha256(samples).hexdigest()


def test_version_is_ffmpegs_first_line(ffmpeg):
    assert media.version().startswith("ffmpeg version ")
