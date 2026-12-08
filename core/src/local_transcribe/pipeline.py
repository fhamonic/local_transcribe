"""A video in, a project folder out: audio, raw Whisper result, transcript and subtitles (PLAN.md 5.5, milestone 1)."""
import contextlib
import errno
import itertools
import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import requests

from local_transcribe import __version__, media, models, paths, proc, srt, supervisor, transcript, whisper
from local_transcribe.proc import EngineError

GPU_MODEL = "large-v3"  # 4.6-4.7 GiB on the GPU, 8x real time on an RX 7900 GRE with Vulkan (PLAN.md 3.6)
CPU_MODEL = "large-v3-turbo-q8_0"  # 3.8x real time on an 8-core desktop CPU, against 1.7x for large-v3
VAD_MODEL = "silero-v6.2.0"
FULL_NAMES = {"fr": "french", "en": "english"}  # verbose_json names languages in full


def whisper_models() -> list[str]:
    """The manifest's Whisper models: the values `model` takes besides "auto"."""
    return [name for name, entry in models.manifest().items() if "dtw" in entry]


def write_text(path: Path, text: str) -> None:
    """`path` holds the old content or the new, never part of it. Lines end in "\\n" on every system."""
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_text(text, encoding="utf-8", newline="\n")
        proc.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=1))


def outputs(source: Path, folder: Path) -> list[Path]:
    return [folder / name for name in ("audio.wav", "whisper.json", "transcript.json", "project.json",
                                       f"{source.stem}.srt")]


def _same_file(a: Path, b: Path) -> bool:
    # samefile also sees through links and case-insensitive disks
    return a.exists() and b.exists() and os.path.samefile(a, b)


def _project_source(folder: Path) -> dict | None:
    """The source recorded by the project.json in `folder` (path, bytes, mtime); {} when there is none."""
    try:
        recorded = json.loads((folder / "project.json").read_text(encoding="utf-8"))["source"]
        return recorded if isinstance(recorded.get("path"), str) else None
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None  # not a project.json of this app


def _is_source(recorded: dict, source: Path) -> bool:
    owner = Path(recorded["path"])
    if os.path.normcase(os.path.abspath(owner)) == os.path.normcase(str(source)) or _same_file(owner, source):
        return True
    # Moved with its folder, or on a drive that came back under another letter or mount point: the recorded path is
    # gone, and the name and size still match
    return (not owner.exists() and owner.name == source.name
            and recorded.get("bytes") == source.stat().st_size)


def _writable(folder: Path) -> bool:
    """Tried rather than read from permissions, which say nothing of read-only mounts, network shares or Windows ACLs.
    Leaves no trace."""
    try:
        if folder.is_dir():
            tempfile.TemporaryFile(dir=folder).close()
        else:
            folder.mkdir()
            with contextlib.suppress(OSError):  # an indexer briefly holding the new folder: it was writable
                folder.rmdir()
        return True
    except PermissionError:
        return False
    except OSError as e:
        if e.errno == errno.EROFS:
            return False
        raise


def project_folder(source: Path, out_dir: Path | None = None, report=print) -> Path:
    """`out_dir` as given; else "<file name>.transcript" next to the source, or in the app's data folder when the
    source's folder is not writable. A default folder that holds another source's project is refused: only an explicit
    `out_dir` may replace it."""
    if out_dir is not None:
        return Path(os.path.abspath(out_dir))
    name = source.name + ".transcript"  # talk.mp3 and talk.wav must not share a project
    folder = source.parent / name
    if not _writable(folder):
        folder = paths.data_dir() / "projects" / name
        report(f"{source.parent} is not writable: the project goes to {folder}")
    recorded = _project_source(folder)
    if recorded == {} or (recorded is not None and _is_source(recorded, source)):
        return folder
    owner = recorded["path"] if recorded else "another file"
    raise ValueError(f"{folder} holds the project of {owner}: pass -o to replace it, or choose another folder")


def _clear_logs(logs: Path) -> None:
    # The supervisor numbers attempt folders after those present: without this, logs of earlier runs pile up
    for folder in logs.glob("attempt*"):
        (folder / "whisper-server.log").unlink(missing_ok=True)
        try:
            folder.rmdir()
        except OSError:
            pass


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
    with model "auto", the CPU attempt gets the CPU model."""

    def __init__(self, server_bin: Path, attempts: list[supervisor.Attempt], model: str, fetch, logs: Path, report,
                 progress=None):
        self.server_bin, self.attempts, self.model, self.fetch = server_bin, attempts, model, fetch
        self.logs, self.report, self.progress = logs, report, progress
        self.failures: list[str] = []  # what failed on the way, for project.json
        self.detection: whisper.Detection | None = None

    def model_for(self, attempt: supervisor.Attempt) -> str:
        if self.model != "auto":
            return self.model
        return GPU_MODEL if attempt.device is not None else CPU_MODEL

    def run(self, wav: Path, language: str, warn) -> tuple[dict, str, supervisor.Server, str, float]:
        """(verbose_json result, language, the server that made it, its model, seconds it took)."""
        vad = self.fetch(VAD_MODEL)
        remaining = list(self.attempts)
        while remaining:
            model = self.model_for(remaining[0])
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
                return result, language, server, model, time.monotonic() - t
            except Exception as e:
                reason = _device_failure(e, server)
                if reason is None:
                    raise
                failure = f"{server.attempt.description} failed during {step}: {reason}; its log: {server.log_path}"
                self.failures.append(failure)
                remaining = group[[a is server.attempt for a in group].index(True) + 1:] + remaining
                if not remaining:
                    raise EngineError(failure + self.hint(group)) from e
                self.report(f"{failure}; going on with {remaining[0].description}")
            finally:
                server.stop()
        raise EngineError("no device to try")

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
            warn(f"no clear French or English speech in the first {whisper.DETECT_S / 60:.0f} min: transcribing in "
                 f"{FULL_NAMES[language]}; if that is wrong, run again with --language fr or --language en")
        return language


def transcribe_video(source: Path, out_dir: Path | None, server_bin: Path, models_dir: Path, model: str = "auto",
                     language: str = "auto", device: str = "auto", report=print, progress=None) -> Path:
    """Transcribes `source` into its project folder (`out_dir`, or project_folder()'s default); returns the path of
    the subtitles. `report(message)` gets each step; `progress(what, percent)`, if given, the progress of downloads and
    of the transcription. Everything that can be refused is checked before anything is written."""
    t0 = time.monotonic()
    source = Path(os.path.abspath(source))
    if model != "auto" and model not in whisper_models():
        raise ValueError(f"unknown model {model!r}: use auto or one of {', '.join(whisper_models())}")
    if language != "auto" and language not in whisper.LANGUAGES:
        raise ValueError(f"unknown language {language!r}: use auto or one of {', '.join(whisper.LANGUAGES)}")
    if not source.is_file():
        raise FileNotFoundError(f"{source}: no such file")
    stat = source.stat()
    folder = project_folder(source, out_dir, report)
    for path in outputs(source, folder):
        if _same_file(source, path):
            raise ValueError(f"{source} is the project's own {path.name}: it would be overwritten; choose another "
                             "output folder")
    info = media.probe(source)
    if not info.has_audio:
        raise ValueError(f"{source.name} has no audio stream")
    attempts = supervisor.ladder(server_bin, device, report)

    folder.mkdir(parents=True, exist_ok=True)
    wav, json_path, transcript_path, project_path, subtitles = outputs(source, folder)
    project = {"app": f"local-transcribe-core {__version__}",
               "source": {"path": str(source), "bytes": stat.st_size, "mtime": stat.st_mtime}}
    write_json(project_path, project)  # claims the folder, even for a run that does not finish
    logs = folder / "logs"
    _clear_logs(logs)
    report(f"extracting the audio ({info.duration_s / 60:.1f} min)")
    media.extract_wav(source, wav)

    fetched = {}

    def fetch(name: str) -> Path:
        if name not in fetched:
            on_progress = progress and (lambda have, total: progress(f"downloading {name}", 100 * have / total))
            fetched[name] = models.ensure(name, models_dir, on_progress=on_progress, on_wait=lambda: report(
                f"waiting for another copy of local-transcribe to finish fetching {name}"))
        return fetched[name]

    warnings = []

    def warn(message: str) -> None:
        warnings.append(message)
        report(f"warning: {message}")

    engine = Transcription(server_bin, attempts, model, fetch, logs, report, progress)
    result, language, server, used_model, seconds = engine.run(wav, language, warn)
    write_json(json_path, result)
    heard = result.get("detected_language")
    if heard and result.get("segments") and heard != FULL_NAMES[language]:
        warn(f"Whisper hears {heard} ({result.get('detected_language_probability', 0):.2f}) in the audio it "
             f"transcribed in {FULL_NAMES[language]}; if the subtitles are in the wrong language, run again with "
             "--language fr or --language en")
    words = transcript.whisper_words(result)
    sentences = transcript.sentences(words)
    write_json(transcript_path, {
        "language": language,
        "words": [[w.start_ms, w.end_ms, w.text, w.prob] for w in words],
        "sentences": [[s.first, s.last, s.start_ms, s.end_ms, s.text] for s in sentences],
    })
    write_text(subtitles, srt.render(srt.cues(words, sentences)))
    detection = engine.detection
    write_json(project_path, {
        **project,
        "media": asdict(info),
        "language": language,
        "language_probabilities": {k: detection[k] for k in whisper.LANGUAGES if k in detection} if detection else {},
        "language_clear": detection.clear if detection is not None else None,  # None: chosen by the user
        "model": used_model,
        "engine": {"attempt": server.attempt.description, "backend": server.backend, "env": server.attempt.env,
                   "flags": server.attempt.flags, "log": server.log_path.relative_to(folder).as_posix(),
                   "failures": engine.failures},
        "warnings": warnings,
        "seconds": {"transcription": round(seconds, 1), "total": round(time.monotonic() - t0, 1)},
    })
    report(f"{len(words)} words, {len(sentences)} sentences in {seconds:.0f} s "
           f"({info.duration_s / max(seconds, 1e-9):.1f}x real time); subtitles: {subtitles}")
    return subtitles
