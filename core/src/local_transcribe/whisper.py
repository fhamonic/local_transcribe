"""Requests to whisper-server's /inference."""
import re
import threading
from pathlib import Path

import requests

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

LANGUAGES = ("fr", "en")  # the languages the app is built and tested for (PLAN.md, decision 4)


def detect_language(url: str, wav: Path, timeout: float = 600) -> dict[str, float]:
    """Whisper's probability for each language, from the first 30 s of `wav` (the server returns after detection)."""
    with open(wav, "rb") as f:
        r = requests.post(f"{url}/inference", files={"file": (wav.name, f, "audio/wav")},
                          data={"detect_language": "true", "response_format": "verbose_json"}, timeout=timeout)
    r.raise_for_status()
    return r.json().get("language_probabilities") or {}


def pick_language(probabilities: dict[str, float], allowed=LANGUAGES) -> str:
    """The most probable of the allowed languages."""
    return max(allowed, key=lambda lang: probabilities.get(lang, 0.0))


_PROGRESS = re.compile(r"progress =\s*(\d+)%")


def transcribe(url: str, wav: Path, language: str, log_path: Path | None = None, on_progress=None,
               timeout: float = 24 * 3600) -> dict:
    """The verbose_json result for `wav` in `language`. With `log_path` (the server's log, written with
    --print-progress), on_progress(percent) is called as the server advances."""
    result, error = {}, []

    def post():
        try:
            with open(wav, "rb") as f:
                r = requests.post(f"{url}/inference", files={"file": (wav.name, f, "audio/wav")},
                                  data={**TRANSCRIBE, "language": language}, timeout=timeout)
            r.raise_for_status()
            result.update(r.json())
        except BaseException as e:  # noqa: BLE001  re-raised in the caller's thread
            error.append(e)

    start = log_path.stat().st_size if log_path and log_path.exists() else 0
    thread = threading.Thread(target=post, daemon=True)
    thread.start()
    last = -1
    while thread.is_alive():
        thread.join(0.5)
        if on_progress and log_path and log_path.exists():
            with open(log_path, encoding="utf-8", errors="replace") as f:
                f.seek(start)
                found = _PROGRESS.findall(f.read())
            if found and int(found[-1]) != last:
                last = int(found[-1])
                on_progress(last)
    if error:
        raise error[0]
    if "segments" not in result:
        raise RuntimeError(f"whisper-server answered without segments: {str(result)[:200]}")
    return result
