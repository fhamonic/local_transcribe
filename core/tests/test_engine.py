"""With a real whisper-server: the three failures Milestone 0 found on an AMD machine (PLAN.md 3.6), a prompt's count
and effect, and the command line end to end. Skipped without LT_WHISPER_SERVER and LT_MODELS_DIR (see conftest.py)."""
import re
import runpy
import socket
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest

from local_transcribe import cli, http, media, supervisor, transcript, vulkan, whisper, whisper_prompt
from conftest import ENGINE_MODEL, VAD_MODEL
from conftest import ffmpeg_or_skip
from test_supervisor import Impostor, taken_first

pytestmark = pytest.mark.engine
FIXTURES = Path(__file__).parent / "fixtures"
DTW = "large.v3.turbo"


@pytest.fixture
def jfk_wav(tmp_path):
    ffmpeg_or_skip()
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
    attempts = [a for a in supervisor.ladder(engine[0], lister=vulkan.list_devices) if a.device is not None]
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
    gpus = [a for a in supervisor.ladder(engine[0], lister=vulkan.list_devices) if a.device is not None]
    if not gpus:
        pytest.skip("no GPU here")
    # An index past the end makes ggml drop Vulkan and load the model on the CPU, still answering HTTP 200
    bad = supervisor.Attempt("index past the end", {**gpus[0].env, "GGML_VK_VISIBLE_DEVICES": "99"}, gpus[0].device)
    srv = None
    try:
        with pytest.raises(supervisor.EngineError, match="fell back"):
            srv = start(engine, [bad], tmp_path)
    finally:
        if srv:
            srv.stop()


def test_amd_driver_with_matrix_cores_is_tried_with_them_on_then_off(engine, tmp_path, jfk_wav, monkeypatch):
    """Whichever attempt is kept must transcribe. AMD's packaged driver runs cooperative matrices under Windows, and
    under Linux aborts with them during the warm-up, which must then reject that attempt. Both systems try them on
    here, though Linux does not by default."""
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", True)
    gpus = supervisor.gpu_attempts(engine[0], lister=vulkan.list_devices)
    n = next((n for n, (first, *_) in enumerate(gpus)
              if first.device.coopmat_off_attempt and not first.device.integrated), None)
    if n is None:
        pytest.skip("no discrete GPU with matrix cores on AMD's packaged Vulkan driver here")
    attempts = supervisor.ladder(engine[0], f"gpu:{n}", lister=vulkan.list_devices)
    assert [a.env.get("GGML_VK_DISABLE_COOPMAT") for a in attempts] == [None, "1"]
    srv = start(engine, attempts, tmp_path)
    try:
        words = transcript.whisper_words(whisper.transcribe(srv.url, jfk_wav, "en"))
        assert "ask not what your country can do for you" in transcript.join(w.text for w in words).lower()
    finally:
        srv.stop()


def test_a_port_taken_while_the_model_loads_is_not_blamed_on_the_device(engine, tmp_path, monkeypatch):
    cpu = supervisor.Attempt("CPU")
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken_first(monkeypatch, busy.getsockname()[1])
        srv = start(engine, [cpu], tmp_path)
        try:
            assert srv.attempt is cpu and srv.backend == "CPU"
            assert "couldn't bind" in srv.log_path.read_text(encoding="utf-8")
        finally:
            srv.stop()


def test_another_program_answering_on_the_port_is_not_taken_for_the_engine(engine, tmp_path, monkeypatch):
    impostor = HTTPServer(("127.0.0.1", 0), Impostor)
    threading.Thread(target=impostor.serve_forever, daemon=True).start()
    try:
        taken_first(monkeypatch, impostor.server_address[1])
        srv = start(engine, [supervisor.Attempt("CPU")], tmp_path)
        try:
            assert not srv.url.endswith(f":{impostor.server_address[1]}")
            assert srv.log_path.read_text(encoding="utf-8").count("# CPU:") == 2
            r = http.LOCAL.post(f"{srv.url}/inference", files={"file": ("s.wav", supervisor.silence_wav(), "audio/wav")},
                                data={"response_format": "json"}, timeout=120)
            assert r.status_code == 200  # the impostor has no /inference
        finally:
            srv.stop()
    finally:
        impostor.shutdown()
        impostor.server_close()


def test_a_prompt_is_counted_as_whisper_server_counts_it(engine, tmp_path, jfk_wav):
    """whisper-server drops the beginning of a prompt longer than max_context allows, and ignores it all at 0, with no
    error either time. Counted right, the prompt is whole in the request, and it changes what is written."""
    vocabulary = runpy.run_path(str(Path(__file__).parent / "tools/make_vocabulary.py"))["vocabulary"]
    assert {*vocabulary(engine[1] / ENGINE_MODEL)} - {b""} == whisper_prompt._vocabulary()[0]
    # The longest words allowed, of 100 letters and of 300 bytes: std::regex, which finds the words, is recursive
    longest = f"L'été déjà, {('Zorblat' * 15)[:100]} {('日本語' * 34)[:100]}"
    longest += " x" * (whisper_prompt.MAX_TOKENS - whisper_prompt.tokens(longest))
    assert whisper_prompt.error(longest) is None and whisper_prompt.tokens(longest) == whisper_prompt.MAX_TOKENS
    srv = start(engine, supervisor.ladder(engine[0], lister=vulkan.list_devices), tmp_path)

    def asked(request) -> tuple[dict, str]:
        """The answer, and the lines of the log since the request."""
        at = whisper.log_size(srv.log_path)
        return request(), whisper.log_since(srv.log_path, at)

    def heard(prompt: str) -> str:
        result, log = asked(lambda: whisper.transcribe(srv.url, jfk_wav, "en", srv.log_path, prompt=prompt))
        assert whisper.vad_speech(log) and not whisper.prompt_cut(log)
        return transcript.join(w.text for w in transcript.whisper_words(result))

    try:
        for text in ("Zorblat, Quibbix, Trellum", "L'été déjà, Émission nº 2", "日本 ♪", longest):
            # With room for one token, the server logs how many there are
            fields = {**whisper.TRANSCRIBE, **whisper_prompt.fields(text), "max_context": "2", "vad": "false"}
            _, log = asked(lambda: whisper._post(srv.url, fields, "silence.wav", supervisor.silence_wav(), 600))
            assert whisper.prompt_cut(log)
            assert re.findall(r"too long \((\d+) tokens\)", log) == [str(whisper_prompt.tokens(text))], text
        assert "ask not what your country can do for you" in heard("")
        assert "ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU" in heard("AND SO, MY FRIENDS, WE WENT HOME.")
        assert heard(longest)  # how it is written with so long a prompt differs from one device to another
    finally:
        srv.stop()


def test_command_line_end_to_end(engine, tmp_path, monkeypatch):
    ffmpeg_or_skip()
    server, folder = engine
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "project"
    # Speakers off: test_engine_nemo.py runs both engines end to end
    code = cli.main(["transcribe", str(FIXTURES / "jfk.mp3"), "-o", str(out), "--model", "large-v3-turbo-q8_0",
                     "--whisper-server", str(server), "--models-dir", str(folder), "--no-speakers"])
    assert code == 0
    srt_text = (out / "jfk.srt").read_text(encoding="utf-8")
    assert "country" in srt_text and srt_text.startswith("1\n00:00:")
    for name in ("audio.wav", "whisper.json", "transcript.json", "project.json"):
        assert (out / name).is_file()
    assert not (out / "diarization.json").exists()
