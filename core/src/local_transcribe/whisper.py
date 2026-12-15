"""whisper-server's device flags, and requests to its /inference."""
import io
import os
import re
import threading
import time
import wave
from pathlib import Path

from local_transcribe import http, media, whisper_prompt


def cpu_threads() -> int:
    # whisper-server defaults to 4; the physical cores are what helps, and os.cpu_count() counts logical ones
    return max(4, (os.cpu_count() or 8) // 2)


def flags(attempt) -> list[str]:
    """whisper-server's flags for a supervisor.Attempt: its GPU by the engine's -dev number, or the CPU."""
    if attempt.device is not None:
        return ["-dev", str(attempt.device.index)]
    return ["-ng", "-t", str(cpu_threads())]


# The request of sniff_machine (helpers/whisper_client.py), whose word-time mapping transcript.whisper_words() expects:
# one word per segment, DTW token times, Silero VAD
TRANSCRIBE = {
    "response_format": "verbose_json",
    "beam_size": "5",
    "temperature": "0.0",
    "temperature_inc": "0.4",
    "entropy_thold": "2.20",
    "logprob_thold": "-0.8",
    "no_speech_thold": "0.4",
    "max_context": "0",
    "suppress_nst": "true",
    "split_on_word": "true",
    "vad": "true",
    "vad_threshold": "0.6",
    "vad_min_silence_duration_ms": "500",
    "vad_max_speech_duration_s": "20",
    "vad_speech_pad_ms": "400",
    "max_len": "1",
}
_VAD = {k: v for k, v in TRANSCRIBE.items() if k.startswith("vad")}

LANGUAGES = ("fr", "en")  # the languages the app is built and tested for (PLAN.md, decision 4)

# With VAD, the server runs VAD and the mel over all it is sent, then detects on the first 30 s of the speech VAD
# kept. The slice only has to reach 30 s of speech past an intro; each minute more costs about 0.1 s and 18 MiB of the
# server's memory. An intro longer than the slice gives an unclear detection, not a guess.
DETECT_S = 600
CLEAR = 0.5  # jfk after a minute of music or silence: en 0.90-0.93 (without VAD, 0.31-0.51)


class Detection(dict):
    """Whisper's probability for each language. `clear` is False when neither French nor English reaches CLEAR: no
    speech in the slice, speech in another language, or too little of it to tell."""

    def __init__(self, probabilities: dict[str, float], clear: bool):
        super().__init__(probabilities)
        self.clear = clear


def detect_language(url: str, wav: Path, log_path: Path | None = None, *, seconds: float = DETECT_S,
                    timeout: float = 600) -> Detection:
    """The language of the speech in the first `seconds` of `wav`. Pass the server's log: when VAD finds no speech the
    server answers with the probabilities of its previous request, and only its log tells them apart."""
    start = log_size(log_path)
    result = _post(url, {"detect_language": "true", "response_format": "verbose_json", **_VAD}, wav.name,
                   _head(wav, seconds), timeout)
    probabilities = result.get("language_probabilities") or {}
    if log_path and "auto-detected language" not in log_since(log_path, start):
        probabilities = {}
    return Detection(probabilities, max(probabilities.get(lang, 0.0) for lang in LANGUAGES) >= CLEAR)


def pick_language(probabilities: dict[str, float], allowed=LANGUAGES) -> str:
    """The most probable of the allowed languages; ValueError when none of them has a probability."""
    present = [lang for lang in allowed if lang in probabilities]
    if not present:
        raise ValueError(f"Whisper gave no probability for {' or '.join(allowed)}")
    return max(present, key=probabilities.get)


_PROGRESS = re.compile(r"progress =\s*(\d+)%")
STALL_S = 20 * 60  # over 3 times a 5% step of a 3 h video on a slow CPU at 1.5x real time (6 min)
_POLL_S = 0.5


class Stalled(RuntimeError):
    pass


def transcribe(url: str, wav: Path, language: str, log_path: Path | None = None, on_progress=None,
               timeout: float = 24 * 3600, stall_s: float | None = None, prompt: str = "") -> dict:
    """The verbose_json result for `wav` in `language`. on_progress(0) is called once the request is sent. With
    `log_path` (the server's log, written with --print-progress), on_progress(percent) follows the server, and
    Stalled is raised when the percentage has not moved for `stall_s`; the caller then stops the server, which ends the
    request. The server prints every 5% of the audio, so by default `stall_s` is STALL_S, or a 5% step at half real
    time when that is longer (audio over 3 h 20 min). Until the first percentage, the limit is the whole file at half
    real time: that line comes only after VAD, the mel and 5% of the decoding, and a server whose stderr is buffered
    (a file on Windows may be) prints none before it ends. `prompt` is as whisper_prompt.normalised() gives it."""
    result, error = {}, []

    def post():
        try:
            fields = {**TRANSCRIBE, "language": language, **whisper_prompt.fields(prompt)}
            result.update(_post(url, fields, wav.name, wav, timeout))
        except BaseException as e:  # noqa: BLE001  re-raised in the caller's thread
            error.append(e)

    if log_path and stall_s is None:
        stall_s = max(STALL_S, media.wav_seconds(wav) / 10)
    first_s = max(stall_s, 2 * media.wav_seconds(wav)) if log_path else None
    start = log_size(log_path)
    thread = threading.Thread(target=post, daemon=True)
    thread.start()
    if on_progress:
        on_progress(0)
    last, moved, printed = 0, time.monotonic(), False
    while thread.is_alive():
        thread.join(_POLL_S)
        if not log_path:
            continue
        found = _PROGRESS.findall(log_since(log_path, start))
        if found and int(found[-1]) != last:
            last, moved, printed = int(found[-1]), time.monotonic(), True
            if on_progress:
                on_progress(last)
        elif thread.is_alive() and time.monotonic() - moved > (stall_s if printed else first_s):
            what = f"has stayed at {last}% for {stall_s / 60:.0f} min" if printed else \
                f"has printed no progress in {first_s / 60:.0f} min"
            raise Stalled(f"whisper-server {what}; see its log {log_path}")
    if error:
        raise error[0]
    if "segments" not in result:
        raise RuntimeError(f"whisper-server answered without segments: {str(result)[:200]}")
    return result


def _post(url: str, fields: dict, filename: str, content: Path | bytes, timeout: float) -> dict:
    body = http.Multipart(fields, "file", filename, content, "audio/wav")
    r = http.LOCAL.post(f"{url}/inference", data=body, headers={"Content-Type": body.content_type}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _head(wav: Path, seconds: float) -> bytes:
    """The first `seconds` of `wav`, as a WAV file."""
    with wave.open(str(wav)) as w:
        params, frames = w.getparams(), w.readframes(int(seconds * w.getframerate()))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams(params)
        out.writeframes(frames)
    return buf.getvalue()


def log_size(log_path: Path | None) -> int:
    """The length of the server's log now: from there, log_since() gives the next request's lines."""
    return log_path.stat().st_size if log_path and log_path.exists() else 0


def log_since(log_path: Path, start: int) -> str:
    if not log_path.exists():
        return ""
    with open(log_path, encoding="utf-8", errors="replace") as f:
        f.seek(start)
        return f.read()


_VAD_SPEECH = re.compile(r"vad_segment_info: orig_start: ([\d.]+), orig_end: ([\d.]+)")


def vad_speech(log: str) -> list[tuple[int, int]]:
    """The speech VAD found, each stretch's start and end in ms, as `log` lists it. The language detection lists the
    first minutes' too: `log` must start at the transcription's request."""
    return [(round(1000 * float(start)), round(1000 * float(end))) for start, end in _VAD_SPEECH.findall(log)]


def prompt_cut(log: str) -> bool:
    """Whether the server says in `log` that it dropped the beginning of the prompt."""
    return "initial prompt is too long" in log
