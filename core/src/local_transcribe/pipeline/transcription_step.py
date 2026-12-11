"""The audio and transcription steps of a run: audio.wav extracted from the source, or kept when its record matches;
then whisper-server started down the ladder of devices until one detects the language and transcribes, or the
result whose record has the key taken instead; and the Whisper models a run picks from."""
import itertools
import json
import subprocess
import time
from pathlib import Path

import requests

from local_transcribe import media, models, proc, steps, supervisor, vulkan, whisper
from local_transcribe.pipeline import logfiles
from local_transcribe.proc import EngineError

GPU_MODEL = "large-v3"  # 4.6-4.7 GiB on the GPU, 8x real time on an RX 7900 GRE with Vulkan (PLAN.md 3.6)
CPU_MODEL = "large-v3-turbo-q8_0"  # 3.8x real time on an 8-core desktop CPU, against 1.7x for large-v3
VAD_MODEL = "silero-v6.2.0"
FULL_NAMES = {"fr": "french", "en": "english"}  # verbose_json names languages in full


def whisper_models() -> list[str]:
    """The manifest's Whisper models: the values `model` takes besides "auto"."""
    return [name for name, entry in models.manifest().items() if "dtw" in entry]


def _unclear(language: str) -> str:
    return (f"no clear French or English speech in the first {whisper.DETECT_S / 60:.0f} min: transcribing in "
            f"{FULL_NAMES[language]}; if that is wrong, run again with --language fr or --language en")


def _device_failure(e: Exception, server: supervisor.Server) -> str | None:
    """Why the device failed during a request, or None when `e` is not the device's doing."""
    if isinstance(e, requests.RequestException) and not isinstance(e, requests.HTTPError):
        try:
            server.process.wait(timeout=1)  # a dying server drops the connection before it can be reaped
        except subprocess.TimeoutExpired:
            pass
    if not server.alive():
        return f"the server exited ({proc.exit_reason(server.process.returncode)})"
    if isinstance(e, whisper.Stalled):
        return "it stopped making progress"
    if isinstance(e, requests.HTTPError):
        status = e.response.status_code if e.response is not None else 0
        return f"the server answered HTTP {status}" if status >= 500 else None
    if isinstance(e, (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)):
        return f"the request failed ({e.__class__.__name__})"
    return None


class Transcription:
    """The engine part of a run: the device ladder walked until a server has detected the language (if asked) and
    transcribed. A GPU that fails at start, during detection or during transcription gives way to the next attempt;
    with model "auto", the CPU attempt gets the CPU model. Before the attempts of each model, a result whose record has
    the key that model would give is taken instead (PLAN.md 5.5). With "auto", a result of the GPU model is taken before
    any attempt, also by a run without a GPU; one the CPU model made is reused by a run without a GPU, or once the GPUs
    have failed again, and redone when one works."""

    def __init__(self, server_bin: Path, attempts: list[supervisor.Attempt], model: str, fetch, logs: Path, report,
                 key, stored, keep: list[Path], progress=None):
        """`key(model)` is the step key a result of `model` gets; `stored(key)` the (whisper.json content, record) that
        has it, or None; `keep` the log folders logfiles.clear_logs() spares."""
        self.server_bin, self.attempts, self.model, self.fetch = server_bin, attempts, model, fetch
        self.logs, self.report, self.progress = logs, report, progress
        self.key, self.stored, self.keep = key, stored, keep
        self.failures: list[str] = []  # what failed on the way, for project.json
        self.detection: whisper.Detection | None = None
        self.unclear: str | None = None  # the warning this run's detection gave

    def model_for(self, attempt: supervisor.Attempt) -> str:
        if self.model != "auto":
            return self.model
        return GPU_MODEL if attempt.device is not None else CPU_MODEL

    def run(self, wav: Path, language: str, warn) -> tuple[dict, dict, bool]:
        """(verbose_json result, its transcribe record, whether this run made it)."""
        # Not redundant with the first group's check: a ladder without a GPU has no group of the GPU model, and would
        # replace its result with the CPU model's
        if self.model == "auto" and (stored := self.stored(self.key(GPU_MODEL))) is not None:
            return (*stored, False)
        remaining = list(self.attempts)
        cleared = False
        while remaining:
            model = self.model_for(remaining[0])
            stored = self.stored(self.key(model))
            if stored is not None:
                return (*stored, False)
            if not cleared:
                logfiles.clear_logs(self.logs, self.keep)
                cleared = True
            vad = self.fetch(VAD_MODEL)
            group = list(itertools.takewhile(lambda a: self.model_for(a) == model, remaining))
            remaining = remaining[len(group):]
            server = self.start(group, model, vad, last=not remaining)
            if server is None:
                continue
            step = "language detection"
            try:
                if language == "auto":
                    language = self.detect(server, wav, warn)
                step = "transcription"
                on_progress = self.progress and (lambda p: self.progress("transcribing", p))
                t = time.monotonic()
                result = whisper.transcribe(server.url, wav, language, server.log_path, on_progress=on_progress)
                return result, self.record(model, server, language, time.monotonic() - t), True
            except Exception as e:
                reason = _device_failure(e, server)
                if reason is None:
                    raise
                failure = (f"{server.attempt.description} failed during {step}: {reason}{logfiles._ITS_LOG}"
                           f"{server.log_path}")
                self.failures.append(failure)
                remaining = group[[a is server.attempt for a in group].index(True) + 1:] + remaining
                if not remaining:
                    raise EngineError(failure + self.hint(group)) from e
                self.report(f"{failure}; going on with {remaining[0].description}")
            finally:
                server.stop()
        raise EngineError("no device to try")

    def record(self, model: str, server: supervisor.Server, language: str, took: float) -> dict:
        detection = self.detection
        return {
            **self.key(model),
            "device": {"attempt": server.attempt.description, "backend": server.backend, "env": server.attempt.env,
                       "flags": whisper.flags(server.attempt),
                       "log": server.log_path.relative_to(self.logs.parent).as_posix(), "failures": self.failures},
            "language": language,
            "language_probabilities": ({k: detection[k] for k in whisper.LANGUAGES if k in detection}
                                       if detection else {}),
            "language_clear": detection.clear if detection is not None else None,  # None: chosen by the user
            "seconds": round(took, 1),
        }

    @staticmethod
    def hint(group: list[supervisor.Attempt]) -> str:
        # Only a GPU chosen with --device has no CPU attempt after it
        return "; to use the CPU instead, pass --device cpu" if group[-1].device is not None else ""

    def start(self, group: list[supervisor.Attempt], model: str, vad: Path, last: bool) -> supervisor.Server | None:
        """A working server among `group`; None when none works and other attempts follow."""
        def report(message: str) -> None:
            # An attempt that fails before a later one of its group works is told only here
            if message.strip().startswith("not usable: "):
                self.failures.append(message.strip()[len("not usable: "):])
            self.report(message)

        try:
            server = supervisor.start_first_working(self.server_bin, self.fetch(model), vad,
                                                    models.manifest()[model]["dtw"], group, self.logs, report=report)
        except EngineError as e:
            reasons = [line.strip() for line in str(e).splitlines()[1:]]
            if last:
                raise EngineError(f"{e}\n  logs: {self.logs}{self.hint(group)}") from e
            self.report(f"no GPU works ({'; '.join(reasons)}; logs: {self.logs}): going on with the CPU")
            return None
        self.report(f"whisper-server ready: {server.attempt.description}, model {model} on {server.backend}")
        return server

    def detect(self, server: supervisor.Server, wav: Path, warn) -> str:
        if self.detection is None:  # kept when a device fails after it
            self.detection = whisper.detect_language(server.url, wav, server.log_path)
        detection = self.detection
        try:
            language = whisper.pick_language(detection)
        except ValueError:  # no speech heard at all
            language = whisper.LANGUAGES[0]
        self.report(f"language: {language} (fr {detection.get('fr', 0):.2f}, en {detection.get('en', 0):.2f})")
        if not detection.clear:
            self.unclear = _unclear(language)
            warn(self.unclear)
        return language


def _audio_step(source: Path, recorded_source: dict, wav: Path, stored: dict | None, duration_s: float,
                report) -> tuple[dict, bool]:
    """The audio step's record, and whether the audio.wav already there was kept."""
    expected = steps.audio(recorded_source)
    if steps.same(stored, expected):
        try:
            # The record matching is not enough: audio.wav may have been replaced since
            kept = media.pcm_sha256(wav) == stored["output"]["pcm_sha256"]
        except (OSError, ValueError, KeyError, TypeError):
            kept = False
        if kept:
            report("reusing audio.wav: same source, ffmpeg and options")
            return {**expected, "output": stored["output"]}, True
    report(f"extracting the audio ({duration_s / 60:.1f} min)")
    media.extract_wav(source, wav)
    return {**expected, "output": {"pcm_sha256": media.pcm_sha256(wav)}}, False


def _stored_transcription(result: dict, expected: dict) -> tuple[dict, dict] | None:
    """(whisper.json's content `result`, its transcription record) when its record has the expected key and holds what
    project.json takes from it."""
    record = steps.stored(result, "transcribe")
    if (not steps.same(record, expected) or not isinstance(result.get("segments"), list)
            or not isinstance(record.get("device"), dict) or record.get("language") not in whisper.LANGUAGES):
        return None
    return result, record


def _listed_once(lister):
    """`lister(binary, env)` asking the engine once per driver environment: `--device gpu:N` needs whisper-server's
    GPUs again to find the same GPU for nemo-speech, after its ladder has listed them."""
    listings = {}

    def listing(binary: Path, env: dict | None) -> list[vulkan.Device]:
        key = (str(binary), json.dumps(env, sort_keys=True))
        if key not in listings:
            try:
                listings[key] = lister(binary, env)
            except vulkan.ListingFailed as e:
                listings[key] = e
        if isinstance(listings[key], vulkan.ListingFailed):
            raise listings[key]
        return listings[key]
    return listing
