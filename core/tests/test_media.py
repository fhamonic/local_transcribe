import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from local_transcribe import media

FIXTURES = Path(__file__).parent / "fixtures"
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not on PATH")


@needs_ffmpeg
def test_probe_and_extract_an_mp3():
    info = media.probe(FIXTURES / "jfk.mp3")
    assert info.has_audio and info.fps is None and 10.5 < info.duration_s < 11.5


@needs_ffmpeg
def test_extract_gives_16k_mono_pcm(tmp_path):
    out = tmp_path / "sub/audio.wav"
    media.extract_wav(FIXTURES / "jfk.mp3", out)
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert 10.5 < w.getnframes() / 16000 < 11.5
    assert not list(tmp_path.glob("sub/*.part*"))


@needs_ffmpeg
def test_a_video_reports_its_frame_rate(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=1", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=1", "-shortest", "-pix_fmt", "yuv420p", str(video)], check=True)
    info = media.probe(video)
    assert info.has_audio and info.fps == pytest.approx(25) and not info.variable_fps


@needs_ffmpeg
def test_a_file_without_audio_fails_clearly(tmp_path):
    video = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=1",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    assert not media.probe(video).has_audio
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        media.extract_wav(video, tmp_path / "a.wav")
    assert not (tmp_path / "a.wav").exists()
