"""whisper.py against a stand-in for whisper-server: the multipart body it streams, the slice and fields of language
detection and its flag, progress and stalls. Then language detection on a real engine (see conftest.py)."""
import array
import email.parser
import email.policy
import io
import json
import re
import subprocess
import threading
import time
import tracemalloc
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from local_transcribe import media, supervisor, vulkan, whisper
from conftest import ENGINE_MODEL, VAD_MODEL

FIXTURES = Path(__file__).parent / "fixtures"
VAD_FIELDS = {"vad": "true", "vad_threshold": "0.6", "vad_min_silence_duration_ms": "500",
              "vad_max_speech_duration_s": "20", "vad_speech_pad_ms": "400"}


class Stub:
    """Stands in for whisper-server's /inference. Records each request (headers, and unless `keep` is off its fields and
    files) and answers with JSON from `answer(request)`."""

    def __init__(self):
        self.requests = []
        self.keep = True
        self.answer = lambda request: {"segments": []}
        self.release = threading.Event()  # ends any answer still waiting when the test is over

    def hang(self, request) -> dict:
        self.release.wait(10)
        return {"segments": []}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        stub = self.server.stub
        request = {"headers": dict(self.headers)}
        stub.requests.append(request)
        if "Content-Length" not in self.headers:
            self.send_error(411)
            return
        left, body = int(self.headers["Content-Length"]), bytearray()
        while left:
            block = self.rfile.read(min(left, 1 << 16))
            if not block:
                break
            left -= len(block)
            if stub.keep:
                body += block
        request["received"] = int(self.headers["Content-Length"]) - left
        if stub.keep:
            request["tail"] = bytes(body[-64:])
            request.update(parse_multipart(self.headers["Content-Type"], bytes(body)))
        answer = json.dumps(stub.answer(request)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args):
        pass


def parse_multipart(content_type: str, body: bytes) -> dict:
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
    fields, files = {}, {}
    for part in message.iter_parts():
        name, content = part.get_param("name", header="content-disposition"), part.get_payload(decode=True)
        if part.get_filename() is None:
            fields[name] = content.decode()
        else:
            files[name] = (part.get_filename(), part.get_content_type(), content)
    return {"fields": fields, "files": files, "defects": message.defects}


@pytest.fixture
def stub():
    s = Stub()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.stub = s
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    s.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield s
    s.release.set()
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def fast_poll(monkeypatch):
    monkeypatch.setattr(whisper, "_POLL_S", 0.05)


def make_wav(path: Path, seconds: float, counting=True) -> Path:
    """16 kHz mono; samples counting up tell a slice from the rest."""
    n = int(16000 * seconds)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(array.array("h", (i % 65536 - 32768 for i in range(n))).tobytes() if counting else bytes(2 * n))
    return path


def wav_frames(content: bytes) -> tuple:
    with wave.open(io.BytesIO(content)) as w:
        return w.getparams()[:3], w.readframes(w.getnframes())


def test_transcribe_sends_the_wav_and_its_fields_as_multipart_with_a_length(stub, tmp_path):
    wav = make_wav(tmp_path / "audio.wav", 1)
    whisper.transcribe(stub.url, wav, "fr", timeout=10)  # a Content-Length too long would wait for bytes that never come
    (request,) = stub.requests
    assert "Transfer-Encoding" not in request["headers"]
    assert request["received"] == int(request["headers"]["Content-Length"])
    boundary = request["headers"]["Content-Type"].split("boundary=")[1]
    assert request["tail"].endswith(f"\r\n--{boundary}--\r\n".encode())  # one too short loses the last byte
    assert request["fields"] == {**whisper.TRANSCRIBE, "language": "fr"} and not request["defects"]
    assert request["files"] == {"file": ("audio.wav", "audio/wav", wav.read_bytes())}


def test_transcribe_does_not_hold_the_wav_in_memory(stub, tmp_path):
    wav = make_wav(tmp_path / "audio.wav", 1024, counting=False)  # 32 MiB
    stub.keep = False
    tracemalloc.start()
    try:
        whisper.transcribe(stub.url, wav, "fr")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert stub.requests[0]["received"] > wav.stat().st_size
    assert peak < 8 << 20, f"{peak / 2**20:.0f} MiB"


def test_requests_to_the_engine_ignore_the_proxy_settings(stub, tmp_path, monkeypatch):
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    for var in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")  # nothing listens there
    wav = make_wav(tmp_path / "audio.wav", 1)
    stub.answer = lambda request: {"segments": [], "language_probabilities": {"fr": 0.99}}
    whisper.detect_language(stub.url, wav)
    whisper.transcribe(stub.url, wav, "fr")
    assert len(stub.requests) == 2


@pytest.mark.parametrize("seconds, sent", [(3, 1), (0.5, 0.5)])
def test_detection_sends_the_start_of_the_audio_with_vad(stub, tmp_path, seconds, sent):
    wav = make_wav(tmp_path / "audio.wav", seconds)
    whisper.detect_language(stub.url, wav, seconds=1)
    (request,) = stub.requests
    assert request["fields"] == {"detect_language": "true", "response_format": "verbose_json", **VAD_FIELDS}
    assert VAD_FIELDS.items() <= whisper.TRANSCRIBE.items()
    params, sent_frames = wav_frames(request["files"]["file"][2])
    with wave.open(str(wav)) as w:
        assert params == w.getparams()[:3]
        assert sent_frames == w.readframes(int(16000 * sent))


@pytest.mark.parametrize("probabilities, clear", [
    ({"fr": 0.99, "en": 0.004}, True),
    ({"en": 0.91, "fr": 0.013}, True),
    ({"en": 0.31, "ru": 0.13, "fr": 0.06}, False),  # 60 s of silence before English speech, sent without VAD
    ({"de": 0.97, "fr": 0.002}, False),
    ({}, False),
    (None, False),
])
def test_detection_flags_audio_without_clear_french_or_english(stub, tmp_path, probabilities, clear):
    answer = {"segments": []} if probabilities is None else {"segments": [], "language_probabilities": probabilities}
    stub.answer = lambda request: answer
    detection = whisper.detect_language(stub.url, make_wav(tmp_path / "audio.wav", 1))
    assert detection == (probabilities or {}) and detection.clear is clear


def test_detection_without_speech_drops_the_previous_requests_probabilities(stub, tmp_path):
    log = tmp_path / "whisper-server.log"
    log.write_text("whisper_full_with_state: auto-detected language: en (p = 0.967)\n")
    wav = make_wav(tmp_path / "audio.wav", 1)
    stale = {"en": 0.967, "es": 0.007}
    stub.answer = lambda request: {"segments": [], "language_probabilities": stale}  # what VAD finding nothing gives
    detection = whisper.detect_language(stub.url, wav, log)
    assert detection == {} and not detection.clear

    def detected(request):
        with open(log, "a") as f:
            f.write("whisper_full_with_state: auto-detected language: en (p = 0.967)\n")
        return {"segments": [], "language_probabilities": stale}
    stub.answer = detected
    detection = whisper.detect_language(stub.url, wav, log)
    assert detection == stale and detection.clear


# As whisper-server at 140136e writes them
VAD_LOG = """whisper_vad: detected 2 speech segments
whisper_vad: Including segment 0: 0.00 - 2.74 (duration: 2.74)
whisper_vad: Including segment 1: 62.90 - 3661.01 (duration: 3598.11)
whisper_vad: vad_segment_info: orig_start: 0.00, orig_end: 2.64, vad_start: 0.00, vad_end: 2.64
whisper_vad: vad_segment_info: orig_start: 62.90, orig_end: 3661.01, vad_start: 2.84, vad_end: 3600.95
"""
CUT_LOG = "whisper_full_with_state: initial prompt is too long (224 tokens), will use only the last 223 tokens\n"


def test_the_speech_vad_found_and_a_cut_prompt_are_read_in_the_log(tmp_path):
    log = tmp_path / "whisper-server.log"
    assert whisper.log_size(log) == 0 and whisper.log_since(log, 0) == ""
    # An earlier request's lines, a language detection's say, are not this one's
    earlier = VAD_LOG.replace("62.90", "30.00")
    for line_end in ("\n", "\r\n"):
        for before, since in ((earlier + CUT_LOG, VAD_LOG), (earlier, VAD_LOG + CUT_LOG)):
            log.write_bytes(before.replace("\n", line_end).encode())
            start = whisper.log_size(log)
            with open(log, "ab") as f:
                f.write(since.replace("\n", line_end).encode())
            read = whisper.log_since(log, start)
            assert whisper.vad_speech(read) == [(0, 2640), (62_900, 3_661_010)]
            assert whisper.prompt_cut(read) is (CUT_LOG in since)


def test_pick_language_does_not_guess():
    assert whisper.pick_language({"fr": 0.3, "en": 0.6, "de": 0.9}) == "en"
    for probabilities in ({}, {"de": 0.97, "es": 0.02}):
        with pytest.raises(ValueError, match="fr or en"):
            whisper.pick_language(probabilities)


def progress_lines(log: Path, *percents: int, every: float = 0.0) -> None:
    for p in percents:
        time.sleep(every)
        with open(log, "a") as f:
            f.write(f"whisper_print_progress_callback: progress = {p:3d}%\n")


def test_progress_reports_zero_at_once_then_follows_the_log(stub, tmp_path, fast_poll):
    log = tmp_path / "whisper-server.log"
    log.write_text("whisper_print_progress_callback: progress = 100%\n")  # an earlier request's
    seen, zero, before_answer = [], threading.Event(), []

    def on_progress(percent):
        seen.append(percent)
        if percent == 0:
            zero.set()

    def answer(request):
        before_answer.append(zero.wait(2))
        progress_lines(log, 5, 10, every=0.2)
        time.sleep(0.2)
        return {"segments": []}
    stub.answer = answer
    whisper.transcribe(stub.url, make_wav(tmp_path / "audio.wav", 1), "fr", log, on_progress=on_progress)
    assert before_answer == [True] and seen[0] == 0 and seen[-1] == 10 and seen == sorted(set(seen))


def test_a_stalled_server_raises_naming_its_log(stub, tmp_path, fast_poll):
    log = tmp_path / "whisper-server.log"
    log.touch()

    def answer(request):
        progress_lines(log, 5, 10)
        return stub.hang(request)
    stub.answer = answer
    t = time.monotonic()
    with pytest.raises(whisper.Stalled, match=f"10%.*{re.escape(str(log))}"):
        whisper.transcribe(stub.url, make_wav(tmp_path / "audio.wav", 1), "fr", log, stall_s=0.5)
    assert time.monotonic() - t < 3


def test_progress_that_moves_is_not_a_stall(stub, tmp_path, fast_poll):
    log = tmp_path / "whisper-server.log"
    log.touch()

    def answer(request):
        progress_lines(log, *range(5, 45, 5), every=0.2)  # 1.6 s in all
        return {"segments": []}
    stub.answer = answer
    whisper.transcribe(stub.url, make_wav(tmp_path / "audio.wav", 1), "fr", log, stall_s=1)


def test_the_default_stall_limit_grows_with_the_audio(stub, tmp_path, fast_poll, monkeypatch):
    monkeypatch.setattr(whisper, "STALL_S", 0.3)
    log = tmp_path / "whisper-server.log"
    log.touch()

    def answer(request):
        progress_lines(log, 5)
        return stub.hang(request)
    stub.answer = answer
    t = time.monotonic()
    with pytest.raises(whisper.Stalled, match="stayed at 5%"):
        whisper.transcribe(stub.url, make_wav(tmp_path / "audio.wav", 12), "fr", log)
    assert 1.2 <= time.monotonic() - t < 4  # a tenth of 12 s, over STALL_S


def test_a_server_that_prints_no_progress_gets_the_whole_file_at_half_real_time(stub, tmp_path, fast_poll):
    """Its first line comes after VAD, the mel and 5% of the decoding, and a buffered stderr may hold them all until
    the end: before any line, only twice the audio's length is a stall."""
    log = tmp_path / "whisper-server.log"
    log.touch()
    wav = make_wav(tmp_path / "audio.wav", 0.8)

    def slow(request):
        time.sleep(1.2)  # over stall_s, under twice the audio
        return {"segments": []}
    stub.answer = slow
    assert whisper.transcribe(stub.url, wav, "fr", log, stall_s=0.3) == {"segments": []}
    stub.answer = stub.hang
    t = time.monotonic()
    with pytest.raises(whisper.Stalled, match="no progress"):
        whisper.transcribe(stub.url, wav, "fr", log, stall_s=0.3)
    assert 1.6 <= time.monotonic() - t < 4


MUSIC = ("0.25*sin(2*PI*220*pow(2,mod(floor(t*4)*7,12)/12)*t)*(1-0.7*mod(t*4,1))"
         "+0.15*sin(2*PI*110*pow(2,mod(floor(t/2)*5,12)/12)*t)+0.03*(2*random(0)-1)")


def intro_then_jfk(out: Path, expression: str, seconds: int, speech=True) -> Path:
    # A source filter, not -f lavfi: the Windows bundle's ffmpeg has no libavdevice, which that input belongs to
    made, given = f"aevalsrc=exprs='{expression}':s=16000:d={seconds}", []
    if speech:
        made += ",aformat=channel_layouts=mono[intro];[intro][0:a]concat=n=2:v=0:a=1"
        given = ["-i", str(FIXTURES / "jfk.mp3")]
    cmd = [media.tool("ffmpeg"), "-v", "error", *given, "-filter_complex", made]
    subprocess.run(cmd + ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out)], check=True)
    return out


@pytest.mark.engine
def test_detection_finds_speech_after_a_minute_of_silence_or_music(engine, ffmpeg, tmp_path):
    server, folder = engine
    silence_jfk = intro_then_jfk(tmp_path / "silence_jfk.wav", "0", 60)
    music_jfk = intro_then_jfk(tmp_path / "music_jfk.wav", MUSIC, 60)
    music = intro_then_jfk(tmp_path / "music.wav", MUSIC, 60, speech=False)
    srv = supervisor.start_first_working(server, folder / ENGINE_MODEL, folder / VAD_MODEL, "large.v3.turbo",
                                         supervisor.ladder(server, lister=vulkan.list_devices), tmp_path / "logs",
                                         report=lambda m: None)
    try:
        # Sent whole and without VAD, these gave en 0.31 and 0.51: Whisper heard only the intro
        for wav in (silence_jfk, music_jfk):
            detection = whisper.detect_language(srv.url, wav, srv.log_path)
            assert detection.clear and detection["en"] > 0.8 and whisper.pick_language(detection) == "en", detection
        # Right after speech, a request without any: the server answers with the previous request's probabilities
        detection = whisper.detect_language(srv.url, music, srv.log_path)
        assert detection == {} and not detection.clear
    finally:
        srv.stop()
