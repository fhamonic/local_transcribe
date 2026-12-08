"""With a real whisper-server: the three failures Milestone 0 found on an AMD machine (PLAN.md 3.6), and the command
line end to end. Skipped without LT_WHISPER_SERVER and LT_MODELS_DIR (see conftest.py)."""
import shutil
from pathlib import Path

import pytest

from local_transcribe import cli, media, supervisor, transcript, vulkan, whisper
from conftest import ENGINE_MODEL, VAD_MODEL

pytestmark = pytest.mark.engine
FIXTURES = Path(__file__).parent / "fixtures"
DTW = "large.v3.turbo"


@pytest.fixture
def jfk_wav(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not on PATH")
    wav = tmp_path / "jfk.wav"
    media.extract_wav(FIXTURES / "jfk.mp3", wav)
    return wav


def start(engine, attempts, tmp_path, messages=None):
    server, folder = engine
    return supervisor.start_first_working(server, folder / ENGINE_MODEL, folder / VAD_MODEL, DTW, attempts,
                                          tmp_path / "logs", report=(messages.append if messages is not None else lambda m: None))


def test_with_nothing_set_a_gpu_transcribes(engine, tmp_path, jfk_wav, monkeypatch):
    for var in ("VK_ICD_FILENAMES", "GGML_VK_VISIBLE_DEVICES", "GGML_VK_DISABLE_COOPMAT", "MESA_VK_DEVICE_SELECT"):
        monkeypatch.delenv(var, raising=False)
    attempts = [a for a in supervisor.ladder(engine[0]) if a.device is not None]
    if not attempts:
        pytest.skip("no discrete GPU here")
    srv = start(engine, attempts, tmp_path)
    try:
        assert srv.backend.startswith("Vulkan")
        probabilities = whisper.detect_language(srv.url, jfk_wav)
        assert whisper.pick_language(probabilities) == "en"
        words = transcript.whisper_words(whisper.transcribe(srv.url, jfk_wav, "en"))
        text = transcript.join(w.text for w in words).lower()
        assert "ask not what your country can do for you" in text
    finally:
        srv.stop()


def test_a_device_the_engine_silently_leaves_for_the_cpu_is_refused(engine, tmp_path):
    gpus = [a for a in supervisor.ladder(engine[0]) if a.device is not None]
    if not gpus:
        pytest.skip("no GPU here")
    # An index past the end makes ggml drop Vulkan and load the model on the CPU, still answering HTTP 200
    bad = supervisor.Attempt("index past the end", {**gpus[0].env, "GGML_VK_VISIBLE_DEVICES": "99"}, gpus[0].flags,
                             gpus[0].device)
    with pytest.raises(supervisor.EngineError, match="fell back"):
        start(engine, [bad], tmp_path)


def test_amd_driver_without_its_workaround_crashes_and_the_next_attempt_is_used(engine, tmp_path):
    amd = [d for d in vulkan.candidates(engine[0]) if d.amd_packaged_driver and not d.integrated]
    if not amd:
        pytest.skip("AMD's packaged Vulkan driver is not installed here")
    d = amd[0]
    without = supervisor.Attempt("AMD driver, cooperative-matrix shaders on", dict(d.env), ["-dev", str(d.index)], d)
    fallback = supervisor.Attempt("CPU", flags=["-ng", "-t", "4"])
    messages = []
    srv = start(engine, [without, fallback], tmp_path, messages)
    try:
        assert srv.attempt is fallback
        assert any("first request failed" in m or "exited" in m for m in messages), messages
    finally:
        srv.stop()


def test_command_line_end_to_end(engine, tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not on PATH")
    server, folder = engine
    out = tmp_path / "project"
    code = cli.main(["transcribe", str(FIXTURES / "jfk.mp3"), "-o", str(out), "--model", "large-v3-turbo-q8_0",
                     "--whisper-server", str(server), "--models-dir", str(folder)])
    assert code == 0
    srt_text = (out / "jfk.srt").read_text(encoding="utf-8")
    assert "country" in srt_text and srt_text.startswith("1\n00:00:")
    for name in ("audio.wav", "whisper.json", "transcript.json", "project.json"):
        assert (out / name).is_file()
