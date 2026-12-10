"""A video in, a project folder out: audio, raw Whisper result, speakers, transcript, subtitles and text, the speakers
named by the user or by voice (PLAN.md 5.5, milestones 1 and 2)."""
import contextlib
import errno
import hashlib
import itertools
import json
import os
import re
import secrets
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

import requests

from local_transcribe import (__version__, diarize, edits, library, media, models, naming, nemo, paths, proc, settings,
                              speakers, srt, steps, supervisor, text, transcript, voiceprint, vulkan, whisper)
from local_transcribe.proc import EngineError

GPU_MODEL = "large-v3"  # 4.6-4.7 GiB on the GPU, 8x real time on an RX 7900 GRE with Vulkan (PLAN.md 3.6)
CPU_MODEL = "large-v3-turbo-q8_0"  # 3.8x real time on an 8-core desktop CPU, against 1.7x for large-v3
VAD_MODEL = "silero-v6.2.0"
FULL_NAMES = {"fr": "french", "en": "english"}  # verbose_json names languages in full
# The defaults of unlabelled_warning()'s share and minimum, explained in settings.toml
UNLABELLED_WARN_SHARE = settings.DEFAULTS.speakers.unlabelled_warn_share
UNLABELLED_WARN_MIN = settings.DEFAULTS.speakers.unlabelled_warn_min_words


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


def outputs(source: PurePath, folder: Path) -> list[Path]:
    """The files the core writes in the project `folder`; the last, the subtitles with speakers beside subtitles
    edited by hand, only when needed."""
    return [folder / name for name in ("audio.wav", "whisper.json", "diarization.json", "transcript.json",
                                       "project.json", f"{source.stem}.srt", f"{source.stem}.txt",
                                       f"{source.stem}.speakers.srt")]


def _same_file(a: Path, b: Path) -> bool:
    # samefile also sees through links and case-insensitive disks
    return a.exists() and b.exists() and os.path.samefile(a, b)


def _read_json(path: Path) -> dict:
    """The JSON object in `path`; {} when there is none or it cannot be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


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


def _is_project_of(project: dict, source: Path) -> bool:
    recorded = project.get("source")
    return isinstance(recorded, dict) and isinstance(recorded.get("path"), str) and _is_source(recorded, source)


def _another_video(project: dict, source: Path, info: media.MediaInfo) -> str | None:
    """The video of the `project` a folder holds when it is not `source`'s and its decisions cannot be about
    `source`'s audio: that video is still there, or its length is not `source`'s. None otherwise: a video renamed
    since, or moved, is still the same recording, whose decisions follow it."""
    recorded = project.get("source")
    if not project or _is_project_of(project, source) or not isinstance(recorded, dict):
        return None
    path = recorded.get("path") if isinstance(recorded.get("path"), str) else None
    media_info = project.get("media") if isinstance(project.get("media"), dict) else {}
    length = media_info.get("duration_s")
    if (path is not None and Path(path).exists()) or not isinstance(length, (int, float)) or abs(
            length - info.duration_s) > 0.05:
        return path or "another video"
    return None


_ID = re.compile(r"[0-9a-f]{16,64}")


def _project_id(project: dict) -> str:
    """The id `project` has, or a new one. Random: two folders of the same video are two projects."""
    kept = project.get("id")
    # Only hex is kept: the id is meant to name a folder of the data folder
    return kept if isinstance(kept, str) and _ID.fullmatch(kept) else secrets.token_hex(16)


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


# What an attempt folder can hold: whisper-server's log, or nemo-speech's log, settings file and output, the .tmp a
# run that ended early leaves, and on Windows the model's link that a killed core could not remove
_ATTEMPT_FILES = ("whisper-server.log", nemo.LOG, nemo.CONFIG, nemo.OUTPUT, nemo.OUTPUT + ".tmp")


def _remove_log(folder: Path) -> None:
    # A log a viewer holds open on Windows cannot be removed: it stays, and attempt folders are numbered around it
    for path in [*(folder / name for name in _ATTEMPT_FILES), *folder.glob("nemotron.*.gguf")]:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        folder.rmdir()


def _clear_logs(logs: Path, keep: list[Path]) -> None:
    # The supervisor numbers attempt folders after those present: without this, logs of earlier runs pile up. `keep`,
    # the logs the step's output file and project.json name, stays until project.json names a new result. `logs` is
    # one step's: whisper's logs/attempt*, or the speakers' logs/diarize/attempt*
    for folder in logs.glob("attempt*"):
        if folder not in keep:
            _remove_log(folder)


_ITS_LOG = supervisor.ITS_LOG  # ends a failure that has a log, before the log's path


def _result_logs(device, logs: Path, folder: Path) -> list[Path]:
    """The attempt folders of `logs` that hold the logs a device record names, and are there: a result's own, and
    those of the attempts that failed with a log before it. Paths in a record are relative to the project `folder`."""
    if not isinstance(device, dict):
        return []
    failures = device.get("failures") if isinstance(device.get("failures"), list) else []
    named = [device.get("log"), *(f.rpartition(_ITS_LOG)[2] for f in failures if isinstance(f, str) and _ITS_LOG in f)]
    folders = [(folder / log).parent for log in named if isinstance(log, str)]
    return [f for f in folders if f.parent == logs and f.name.startswith("attempt") and f.is_dir()]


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
        has it, or None; `keep` the log folders _clear_logs() spares."""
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
                _clear_logs(self.logs, self.keep)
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
                failure = f"{server.attempt.description} failed during {step}: {reason}{_ITS_LOG}{server.log_path}"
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


def _speakers(binary: Path | None, folder: Path, pcm_sha256: str, device: str, redo: bool, earlier_block, fetch,
              report, warn, whisper_gpus) -> tuple[dict, dict | None, bool, list[Path], dict | None]:
    """The speakers step: (project.json's `diarization` block, the step's record or None when it failed, whether this
    run made the result, the log folders to remove once project.json names it, diarization.json's content or None
    when it failed). An engine that is missing or fails leaves the run without speakers and with a warning;
    diarization.json is written when the run made a result, and when a reused one's turns are not those its
    engine_output gives under this code."""
    if binary is None:
        reason = diarize.not_installed()
        warn(f"no speakers: {reason}")
        return {"failures": [], "error": reason}, None, False, [], None
    path, logs = folder / "diarization.json", folder / "logs/diarize"
    earlier = _read_json(path)
    # diarization.json's and project.json's, as for the transcription; a failure block names the logs of its attempts
    keep = (_result_logs((steps.stored(earlier, "diarize") or {}).get("device"), logs, folder)
            + _result_logs(earlier_block, logs, folder))
    step = diarize.Diarization(binary, folder, pcm_sha256, device, None if redo else earlier, fetch, report, warn,
                               clear_logs=lambda: _clear_logs(logs, keep), whisper_gpus=whisper_gpus)
    try:
        data, record, made = step.run()
    except EngineError as e:
        warn(f"no speakers: {e}")
        return {"failures": step.failures, "error": str(e)}, None, False, [], None
    if made:
        write_json(path, data)
    else:
        # From NeMo's own output: a file made under another overlap rule, or edited by hand, gives this code's turns
        rebuilt = diarize.turns(data["engine_output"])
        if any(data[k] != turns for k, turns in rebuilt.items()):
            data = {**data, **rebuilt}
            write_json(path, data)
    return diarize.summary(record, reused=not made), record, made, keep, data


class _OnFirstUse:
    """voiceprint.Embedder, made when a label first needs it, with the model `fetch` gives: no model is fetched or
    loaded when no label has speech enough for a voiceprint. `fetching_s` is the time the fetch took."""

    def __init__(self, fetch):
        self.fetch, self.embedder, self.fetching_s = fetch, None, 0.0

    def embed(self, pieces: list[bytes]) -> list:
        if self.embedder is None:
            voiceprint.Embedder.versions()  # without the voices extra, refused before the model is fetched
            t = time.monotonic()
            # Offline, a full disk, a damaged download (requests' errors are OSErrors): the run still ends normally
            try:
                model = self.fetch(voiceprint.MODEL)
            except (RuntimeError, OSError) as e:
                raise voiceprint.VoicesUnavailable(f"cannot fetch {voiceprint.MODEL}: {e}") from e
            self.fetching_s = time.monotonic() - t
            self.embedder = voiceprint.Embedder(model)
        return self.embedder.embed(pieces)


MADE, FROM_LIBRARY = "made", "from the voice library"  # a label's status in project.json's `voiceprints`
NOT_THE_AUDIO = ("audio.wav is not the audio the speakers were found in: run local-transcribe transcribe on its video "
                 "again")


class NotTheAudio(Exception):
    """audio.wav does not hold the audio the speakers were found in: no voiceprint is made of it."""


def _made(wav: Path, turns: dict, labels, embedder, min_speech_ms: int) -> dict[str, dict]:
    """The voiceprints of `labels`, made from the 16 kHz mono WAV `wav` as voiceprint.label_vectors() makes those of
    every label of `turns`, diarization.json's overlapping ones, from which each label's clean stretches come: {label:
    {"vector", "seconds", "pieces", "status"}}, `pieces` counted. The vector is rounded to 7 decimals, as a sample of
    the voice library is: a voiceprint made again and the one its sample holds are then the same. `embedder` is
    called only for the labels of `labels` that get a vector."""
    out = {}
    with voiceprint.open_wav(wav) as w:
        n = w.getnframes() // voiceprint.HOP + 1
        for label, stretches in voiceprint.clean_stretches(turns, n).items():
            if label not in labels:
                continue
            picked = voiceprint.pieces(stretches)
            frames = sum(b - a for a, b in picked)
            vector = None
            if frames * 1000 // voiceprint.FPS >= min_speech_ms:
                vector = voiceprint.vector_of(embedder.embed(
                    [voiceprint.read_pcm(w, a * voiceprint.HOP, b * voiceprint.HOP) for a, b in picked]))
            out[label] = {"vector": None if vector is None else [round(x, 7) for x in vector],
                          "seconds": frames / voiceprint.FPS, "pieces": len(picked),
                          "status": voiceprint.LITTLE_SPEECH if vector is None else MADE}
    return out


class _Voiceprints:
    """The voiceprints of a project's speakers for one command: made from its audio.wav when first asked for, on the
    CPU, and kept in memory only. Voiceprints are biometric: only those the user registers are kept, in the voice
    library (PLAN.md 5.5)."""

    def __init__(self, folder: Path, content: dict, recording: str | None, min_speech_ms: int, fetch, report,
                 checked: bool):
        """`content`: diarization.json's; `recording`: the PCM sha256 of the audio its speakers were found in, which
        audio.wav must hold. With `checked`, it is known to (this run's audio step); else it is checked before the
        first voiceprint is made."""
        # Not the stored turns, which a hand may change: those nemo-speech's output gives, as _turns_sha256() hashes
        self.wav, self.turns = folder / diarize.WAV, diarize.turns(content["engine_output"])["diarization"]
        self.turns_sha256 = steps.canonical_sha256(self.turns)
        self.recording, self.min_speech_ms, self.report = recording, min_speech_ms, report
        self.checked = True if checked else None  # None: not known yet
        self.embedder, self.made, self.seconds = _OnFirstUse(fetch), {}, None  # seconds: None until one is made

    def found(self, voices: library.Library) -> dict[str, dict]:
        """{label: its sample}, for the labels whose voiceprint the voice library holds (Library.voiceprints())."""
        if self.recording is None:
            return {}
        return {label: s for label, s in voices.voiceprints(self.recording, self.turns_sha256,
                                                             self.min_speech_ms).items() if label in self.turns}

    def of(self, labels, from_library: int = 0) -> dict[str, dict]:
        """The voiceprints of `labels` ({label: {"vector", "seconds", "pieces", "status"}}): those not made yet are, in
        one go, with a line that tells it and how many others come `from_library`. Raises NotTheAudio, or
        VoicesUnavailable for what keeps voiceprints from being made here."""
        wanted = [label for label in labels if label not in self.made]
        if wanted:
            if self.checked is None:
                try:
                    self.checked = media.pcm_sha256(self.wav) == self.recording
                except (OSError, ValueError):
                    self.checked = False
            if not self.checked:
                raise NotTheAudio(NOT_THE_AUDIO)
            t, fetching = time.monotonic(), self.embedder.fetching_s
            made = _made(self.wav, self.turns, wanted, self.embedder, self.min_speech_ms)
            took = time.monotonic() - t - (self.embedder.fetching_s - fetching)
            self.made.update(made)
            self.seconds = (self.seconds or 0.0) + took
            little = sum(1 for v in made.values() if v["vector"] is None)
            self.report(f"voiceprints of {diarize.speakers(len(made))} in {took:.1f} s"
                        + (f" ({little} with too little speech of {'its' if little == 1 else 'their'} own)"
                           if little else "")
                        + (f"; {from_library} from the voice library" if from_library else ""))
        return {label: self.made[label] for label in labels}


def _for_naming(prints: _Voiceprints, voices: library.Library, decided: dict | None,
                warn) -> tuple[dict[str, dict] | None, dict | None]:
    """The voiceprints naming compares with the voice library, by label, and project.json's `voiceprints` block, None
    when none was made. Naming needs none, and none is made or read, when the library has no one to compare with (no
    sample under this version's recipe) or edits.json decides every label. Else every label gets one, since naming
    also compares the labels the user named with the others (step 4): its sample's when the library has it, else
    made. Those that cannot be made are warned of, and their labels have none: the library's are still compared."""
    decisions = edits.decisions(decided)
    if (not any(p.reference is not None for p in voices.candidates())
            or all(edits.fixed(decisions.get(label)) for label in prints.turns)):
        return None, None
    found = prints.found(voices)
    vectors = {label: {"vector": s["vector"], "seconds": s["seconds"]} for label, s in found.items()}
    missing = [label for label in prints.turns if label not in found]
    if not missing:
        return vectors, None
    try:
        made = prints.of(missing, from_library=len(found))
    except NotTheAudio as e:
        warn(str(e))
        return vectors, None
    except voiceprint.VoicesUnavailable as e:
        warn(f"no voiceprints: {e}")
        return vectors, {"error": str(e)}
    status = {label: FROM_LIBRARY if label in found else made[label]["status"] for label in prints.turns}
    return {**vectors, **made}, {"model": voiceprint.RECIPE, "status": status}


def _fetcher(models_dir: Path, report, progress=None):
    """`fetch(name)`: the path of the model `name` in `models_dir`, downloaded and verified when needed, once per
    command."""
    fetched = {}

    def fetch(name: str) -> Path:
        if name not in fetched:
            on_progress = progress and (lambda have, total: progress(f"downloading {name}", 100 * have / total))
            fetched[name] = models.ensure(name, models_dir, on_progress=on_progress, on_wait=lambda: report(
                f"waiting for another copy of local-transcribe to finish fetching {name}"))
        return fetched[name]
    return fetch


def _recorded(exports, path: Path):
    """`path`'s entry in project.json's `exports`. A source typed in another case on a disk that ignores case names
    the subtitles in that case too: the entry of the same file then counts."""
    if not isinstance(exports, dict):
        return None
    if path.name in exports:
        return exports[path.name]
    return next((entry for name, entry in exports.items() if _same_file(path.parent / name, path)), None)


def _hashes(entry) -> list | None:
    """The hashes of an entry of project.json's `exports`: a str, or a list after a run that stopped; None for none."""
    return [entry] if isinstance(entry, str) else entry if isinstance(entry, list) else None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _export(path: Path, text: str, exports, warn, pending, ours_only: bool = False) -> str | list | None:
    """Writes `text` to `path` unless the file there is to be kept, which `warn` is told; returns the entry to record
    in project.json's `exports`, None for none. A file is kept when it was edited since the core wrote it, which its
    entry in `exports` tells, and, with `ours_only`, when it has no entry and differs from `text`: the core did not
    write it. Without `ours_only`, a file with no entry is written over, as Milestone 1 did. Before the file is
    replaced, `pending(hashes)` records the hashes it may then hold, for a run that stops before project.json gets the
    new entry: an entry that is a list holds such hashes, each of them the core's."""
    recorded = _recorded(exports, path)
    new = _sha256(text)
    there = models.sha256(path) if path.is_file() else None
    if there == new:
        return new  # not replaced: a player holding it open on Windows would fail the run for nothing
    ours = _hashes(recorded)
    if there is not None and ours is None and ours_only:
        warn(f"{path.name} is in the project folder but local-transcribe did not write it: kept as it is; to have it "
             "written, delete or rename it and run again")
        return None
    if there is not None and ours is not None and there not in ours:
        warn(f"{path.name} was edited since it was written: kept as it is, without this run's changes; to have it "
             "written again, delete it and run again")
        return recorded
    pending([h for h in (there, new) if h is not None])
    write_text(path, text)
    return new


@dataclass(frozen=True)
class _Exported:
    """What _exports() did: project.json's `exports`, and the files that hold this run's subtitles and text, None for
    one that was kept and so holds none."""
    entries: dict
    subtitles: Path | None
    text: Path | None


def _exports(subtitles: Path, speakers_srt: Path, text_path: Path, srt_text: str, named: bool, plain: str, earlier,
             warn, record) -> _Exported:
    """Writes the subtitles `srt_text` and the text `plain` through _export(): project.json's `exports` then has an
    entry per file the core wrote. Subtitles edited by hand are kept; when this run names speakers (`named`) and its
    subtitles are none of those recorded for the edited ones, they go to `speakers_srt` instead. In any other run,
    `speakers_srt` holds an earlier run's subtitles and is removed, unless it was edited, the core did not write it, or
    it cannot be read or removed. `record(exports)` writes the entries known so far to project.json, before a file is
    replaced."""
    known = {}  # by name: the earlier entries of these files, replaced as each is exported
    for path in (subtitles, speakers_srt, text_path):
        if _hashes(entry := _recorded(earlier, path)) is not None:
            known[path.name] = entry

    def export(path: Path, content: str, ours_only: bool) -> str | None:
        """The warning when the file was kept, else None."""
        told = []
        entry = _export(path, content, known, told.append, lambda hashes: record({**known, path.name: hashes}),
                        ours_only)
        if entry is None:
            known.pop(path.name, None)
        else:
            known[path.name] = entry
        return told[0] if told else None

    kept = export(subtitles, srt_text, ours_only=False)
    told, holds = kept, None if kept else subtitles
    # Kept, the subtitles were edited: they miss this run's names unless this run's subtitles are those recorded
    if kept and named and _sha256(srt_text) not in _hashes(known[subtitles.name]):
        if export(speakers_srt, srt_text, ours_only=True) is None:
            holds = speakers_srt
            told = (f"{subtitles.name} was edited since it was written: kept as it is; this run's subtitles, with the "
                    f"speakers, are in {speakers_srt.name}; to have {subtitles.name} written again, delete it and run "
                    "again")
        else:
            why = "edited as well" if speakers_srt.name in known else "which local-transcribe did not write"
            told = (f"{subtitles.name} was edited since it was written: kept as it is; this run's subtitles, with the "
                    f"speakers, would go to {speakers_srt.name}, {why}: kept as it is too; to have this run's "
                    "subtitles written, delete one of the two and run again")
    elif speakers_srt.name in known and speakers_srt.is_file():
        # An edited copy stays, with its entry; so does one held open on Windows, readable or not, for a later run
        with contextlib.suppress(OSError):
            if models.sha256(speakers_srt) in _hashes(known[speakers_srt.name]):
                speakers_srt.unlink()
                known.pop(speakers_srt.name)
                if kept:
                    told = f"{kept}; {speakers_srt.name}, an earlier run's subtitles with the speakers, was removed"
    if not speakers_srt.is_file():
        known.pop(speakers_srt.name, None)
    # Before the text's export, which may stop the run: a copy removed above is not there for a later run to tell of
    if told:
        warn(told)
    text_kept = export(text_path, plain, ours_only=True)
    if text_kept:
        warn(text_kept)
    return _Exported(known, holds, None if text_kept else text_path)


@dataclass(frozen=True)
class _Said:
    """Who says what: the speakers of the words and sentences, as transcript.json, the exports and project.json take
    them."""
    sentences: list[transcript.Sentence]  # cut at speaker changes as well when two speakers have words
    labels: list[str | None]  # each word's speaker
    sentence_labels: list[str | None]  # each sentence's
    names: list[str | None] | None  # srt.cues()'s and text.render()'s: None for fewer than two speakers
    letters: dict[str, str]  # {label: letter}, in letter order; {} without speakers
    seconds: dict[str, float]  # each label's exclusive speech
    attachment: speakers.Attachment | None  # None without speakers
    display: dict[str, str]  # {label: its display name}, in letter order


def _said(words: list[transcript.Word], content: dict | None, values: settings.Settings = settings.DEFAULTS,
          named: dict[str, str] | None = None) -> _Said:
    """The speakers of `words` from diarization.json's `content`, under the settings `values`; None: without
    speakers. `named` gives labels their names ({label: name}), the others being speakers.name with their letter.
    What groups words by speaker goes by those display names, not by label: two labels of one name are one speaker in
    the sentences' cuts and in the names of the subtitles and the text."""
    if content is None:
        attachment, labels, letters, seconds = None, [None] * len(words), {}, {}
    else:
        exclusive = content["exclusive_diarization"]
        # Grouped at the subtitles' width: a speaker change then never starts a cue with punctuation
        attachment = speakers.attach(words, exclusive, content["diarization"], values.speakers.nearest_ms,
                                     values.speakers.join_gap_ms, values.subtitles.max_line)
        labels, letters, seconds = attachment.labels, speakers.letters(exclusive), speakers.seconds(exclusive)
    display = speakers.display(letters, values.speakers.name, named)
    by_name = [None if label is None else display[label] for label in labels]
    sentences = transcript.sentences(words, transcript.speaker_starts([w.text for w in words], by_name))
    sentence_labels = transcript.sentence_labels(sentences, labels)
    return _Said(sentences, labels, sentence_labels,
                 speakers.names(sentence_labels, letters, values.speakers.name, named), letters, seconds, attachment,
                 display)


def _transcript(language: str, words: list[transcript.Word], said: _Said) -> dict:
    """transcript.json: the speakers in letter order; each word and sentence as in Milestone 1, then its speaker's
    index in `speakers` (None for none); and each word that other speakers' turns overlap, with their indexes."""
    index = {None: None, **{label: k for k, label in enumerate(said.letters)}}
    overlaps = said.attachment.overlaps if said.attachment is not None else []
    return {
        "language": language,
        "speakers": [{"label": label, "letter": letter, "seconds": said.seconds[label]}
                     for label, letter in said.letters.items()],
        "words": [[w.start_ms, w.end_ms, w.text, w.prob, index[label]] for w, label in zip(words, said.labels)],
        "sentences": [[s.first, s.last, s.start_ms, s.end_ms, s.text, index[label]]
                      for s, label in zip(said.sentences, said.sentence_labels)],
        "overlaps": [[i, sorted(index[label] for label in others)] for i, others in enumerate(overlaps) if others],
    }


def _score(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def _project_speakers(said: _Said, outcomes: dict[str, naming.Outcome] | None = None) -> list[dict]:
    """project.json's `speakers`: transcript.json's, each with how many words it has, its display name, and from
    naming's `outcomes`, the person it names (an id, or None), who named it ("you", "voice" or None) and its best
    score against the voice library (None when it was not compared)."""
    found = outcomes or {}
    return [{"label": label, "letter": letter, "seconds": said.seconds[label], "words": said.labels.count(label),
             "name": said.display[label], "person": found[label].person if label in found else None,
             "by": found[label].by if label in found else None,
             "score": _score(found[label].score) if label in found else None}
            for label, letter in said.letters.items()]


def _questions(said: _Said, outcomes: dict[str, naming.Outcome]) -> list[dict]:
    """project.json's `questions`: the labels naming asks about, in letter order."""
    return [{"label": label, "letter": letter,
             "ask": {"people": ask.people, "names": ask.names, "scores": [_score(x) for x in ask.scores],
                     "too": ask.too, "twin": _score(ask.twin)}}
            for label, letter in said.letters.items() if (ask := outcomes[label].ask) is not None]


def _beside(value: float, *limits: float, decimals: int = 2) -> str:
    """`value` for a message, where it is read against `limits`: with `decimals` decimals, or more when those would
    put it on the other side of one of them (0.5996, under 0.6, is not 0.60)."""
    for n in range(decimals, 17):
        shown = f"{value:.{n}f}"
        if all((float(shown) < limit) == (value < limit) for limit in limits):
            return shown
    return repr(value)


def _not_in_the_library(unreadable: bool) -> str:
    """What is said of a person the voice library does not hold; with `unreadable`, it leaves out files they may be
    in (Library.may_hold())."""
    return "is not in the voice library" + (", or in a file it leaves out" if unreadable else "")


# Special inside double quotes: in bash and zsh; in PowerShell, which also reads typographic double quotes as quotes
_SPECIAL = {False: set('"$`\\!'), True: set('"$`\u201c\u201d\u201e')}
_POWERSHELL_SINGLE_QUOTES = "'\u2018\u2019\u201a\u201b"


def shell_word(text: str, windows: bool = os.name == "nt") -> str:
    """`text` as one argument of a command printed for the user to paste: in double quotes, which let an apostrophe
    through; in single quotes when it holds a character special inside double quotes, an apostrophe then written as
    bash and zsh read it ('\\''), or doubled as PowerShell reads it, typographic ones included. cmd.exe has no way to
    quote a double quote."""
    if not set(text) & _SPECIAL[windows]:
        return f'"{text}"'
    if windows:
        return "'" + "".join(c * 2 if c in _POWERSHELL_SINGLE_QUOTES else c for c in text) + "'"
    return "'" + text.replace("'", "'\\''") + "'"


def _told(outcomes: dict[str, naming.Outcome], letters: dict[str, str], folder: Path,
          limits: settings.Voices = settings.DEFAULTS.voices, unreadable: bool = False,
          left_out: frozenset[str] = frozenset()) -> list[str]:
    """What a run says of naming: the speakers named by voice, on one line; then, a line each, the names the voice
    library does not know (E1), and the questions, with the commands that answer them. Each score is shown on its
    side of the `limits` it was read against. A person not in the library may be in a file it leaves out: any, with
    `unreadable`; else those whose ids are in `left_out`."""
    command = f"local-transcribe name {shell_word(str(folder))}"
    voiced = [f"{letters[label]} {o.name} ({_beside(o.score, limits.name_min_score)})" for label, o in outcomes.items()
              if o.by == naming.VOICE]
    lines = [f"named by voice: {', '.join(voiced)}"] if voiced else []
    for label, o in outcomes.items():
        b = letters[label]
        if o.unknown:
            lines.append(f"{b}: {o.name} {_not_in_the_library(unreadable or o.person in left_out)} (kept as named)")
        if o.ask is None:
            continue
        names = o.ask.names
        scores = [_beside(s, limits.name_min_score, limits.ask_min_score) for s in o.ask.scores]
        if len(names) == 2:
            lines.append(f"{b}: {names[0]} or {names[1]}? ({scores[0]}, {scores[1]}); if {names[0]}: {command} "
                         f"{b} {shell_word(names[0])}, if {names[1]}: {command} {b} {shell_word(names[1])}")
            continue
        if o.ask.too:
            twin = (f"{_beside(o.ask.twin, limits.twin_min_score)} with {letters[o.ask.twin_label]}"
                    if o.ask.twin is not None else scores[0])
            question = f"is this {names[0]} too? ({twin})"
        else:
            question = f"is this {names[0]}? ({scores[0]})"
        lines.append(f"{b}: {question}; if so: {command} {b} {shell_word(names[0])}, if not: {command} {b} --not "
                     f"{shell_word(names[0])}")
    return lines


def unlabelled_warning(labels: list[str | None], share: float = UNLABELLED_WARN_SHARE,
                       minimum: int = UNLABELLED_WARN_MIN) -> str | None:
    """The warning for the words left without a speaker (`labels`, each word's), when there are some, `share` of the
    words or more and `minimum` words or more; else None."""
    n = labels.count(None)
    if n == 0 or n < minimum or n / len(labels) < share:
        return None
    return (f"{n} {'word' if n == 1 else 'words'} ({100 * n / len(labels):.1f}%) {'has' if n == 1 else 'have'} no "
            "speaker: nemo-speech found none at or near them")


def _how_many(words: int, sentences: int) -> str:
    """"1 word, 1 sentence", "14 words, 6 sentences"."""
    return ", ".join(f"{n} {what}" if n == 1 else f"{n} {what}s" for n, what in ((words, "word"),
                                                                                (sentences, "sentence")))


def _write_json_if_changed(path: Path, data) -> None:
    """write_json() unless `path` holds that JSON already, its keys in any order: its bytes and its time stay."""
    new = json.dumps(data, ensure_ascii=False, indent=1)
    try:
        # Not ==, for which true, 1 and 1.0 are equal
        if steps.canonical_sha256(json.loads(path.read_text(encoding="utf-8"))) == steps.canonical_sha256(
                json.loads(new)):
            return
    except (OSError, ValueError):
        pass
    write_text(path, new)


@dataclass(frozen=True)
class _Voices:
    """What naming takes beside the turns: each label's voiceprint entry ({label: {"vector", "status", "pieces",
    "seconds"}}, None when none could be read), the voice library's people and the user's decisions."""
    vectors: dict[str, dict] | None
    people: list[naming.Person]
    decisions: dict[str, naming.Decision]
    left_out: frozenset[str] = frozenset()  # the people decided, by id, the library may hold in a file it leaves out


@dataclass(frozen=True)
class _Rendered:
    said: _Said
    outcomes: dict[str, naming.Outcome]  # naming's, by label; {} without speakers
    speakers: list[dict]  # project.json's `speakers`
    questions: list[dict]  # project.json's `questions`


def _in_ms(turns: list) -> list[list[int]]:
    return [[round(a * 1000), round(b * 1000)] for a, b in turns]


def _outcomes(content: dict, values: settings.Settings, voices: _Voices) -> dict[str, naming.Outcome]:
    """naming.decide() for the labels of diarization.json's `content`, in letter order."""
    letters = speakers.letters(content["exclusive_diarization"])
    shown = speakers.display(letters, values.speakers.name)
    vectors = voices.vectors or {}
    labels = [naming.Label(label, shown[label], vectors.get(label, {}).get("vector"),
                           vectors.get(label, {}).get("seconds", 0.0), _in_ms(content["diarization"].get(label, [])))
              for label in letters]
    return naming.decide(labels, voices.people, voices.decisions, values.voices)


def _render(source: PurePath, folder: Path, language: str, words: list[transcript.Word], content: dict | None,
            values: settings.Settings, voices: _Voices, earlier_exports, warn, report, record, final, always: bool,
            took: str = "") -> _Rendered:
    """What transcribe_video() and name_project() share once the words and the speakers' turns are known: naming the
    speakers (naming.decide(), with `voices`), the words' speakers, transcript.json, the subtitles and the text of
    `source` (through _exports(), which keeps files edited by hand), the last write of project.json and the lines that
    tell what was named and asked (when the library has a person or the user a decision) and which files hold the
    result. `record(exports)` writes project.json before an export is replaced; `final(rendered, exports)` gives the
    project.json to write at the end. With `always`, transcript.json and project.json are written even when they hold
    that already (a run's result); else only when they change. `took` goes after the counts in the last line."""
    outcomes = _outcomes(content, values, voices) if content is not None else {}
    said = _said(words, content, values, {label: o.name for label, o in outcomes.items()})
    if said.attachment is not None:
        unlabelled = unlabelled_warning(said.labels, values.speakers.unlabelled_warn_share,
                                        values.speakers.unlabelled_warn_min_words)
        if unlabelled is not None:
            warn(unlabelled)
    write = write_json if always else _write_json_if_changed
    *_, transcript_path, project_path, subtitles, text_path, speakers_srt = outputs(source, folder)
    write(transcript_path, _transcript(language, words, said))
    srt_text = srt.render(srt.cues(words, said.sentences, said.names, values.subtitles))
    plain = text.render(said.sentences, said.names, values.text.paragraph_pause_ms, values.text.paragraph_max_ms)
    exported = _exports(subtitles, speakers_srt, text_path, srt_text, said.names is not None, plain, earlier_exports,
                        warn, record)
    rendered = _Rendered(said, outcomes, _project_speakers(said, outcomes), _questions(said, outcomes))
    write(project_path, final(rendered, exported.entries))
    if voices.people or voices.decisions:
        for line in _told(outcomes, said.letters, folder, values.voices, left_out=voices.left_out):
            report(line)
    # The files that hold this run's output: the subtitles may have gone to their copy with the speakers
    files = "; ".join(f"{what}: {held}" if held else f"{what}: none written ({path} kept)"
                      for what, held, path in (("subtitles", exported.subtitles, subtitles),
                                               ("text", exported.text, text_path)))
    report(f"{_how_many(len(words), len(said.sentences))}{took}; {files}")
    return rendered


def _turns_sha256(content: dict) -> str:
    """The diarization edits.json's decisions, and the samples the voice library takes from a project's speakers, are
    about: the canonical sha256 of the overlapping turns diarize.turns() rebuilds from nemo-speech's output. Not the
    diarize step's key, which a redo on another device path keeps while the labels change."""
    return steps.canonical_sha256(diarize.turns(content["engine_output"])["diarization"])


def _carried(decided: dict | None, content: dict, voices: library.Library) -> tuple[dict | None, list[str]]:
    """`decided` without the decisions naming a person removed from the voice library (edits.without()), then carried
    to diarization.json's `content` (edits.carry()): (edits.json's new content, or `decided` itself when unchanged; the
    lines that tell each drop and move)."""
    exclusive = content["exclusive_diarization"]
    sha, letters = _turns_sha256(content), speakers.letters(exclusive)
    kept, dropped = edits.without(decided, voices.removed, sha, letters)
    carried, moved = edits.carry(kept, sha, {label: _in_ms(t) for label, t in exclusive.items()}, letters,
                                 lambda i: (p := voices.get(i)) and p.name)
    return carried, dropped + moved


def _voices(voices: library.Library, decided: dict | None, vectors: dict[str, dict] | None) -> _Voices:
    decisions = edits.decisions(decided)
    left_out = frozenset(d.person for d in decisions.values() if d.person is not None and voices.get(d.person) is None
                         and voices.may_hold(person=d.person))
    return _Voices(vectors, voices.candidates(), decisions, left_out)


def _left_out(voices: library.Library) -> list[str]:
    """A warning per file the voice library leaves out, as `voices list` gives them; but removed.json's, which says
    what is lost while it cannot be read."""
    return [f"{voices.folder / name} cannot be read: people removed from the voice library may be named again until "
            "it is corrected" if name == library.REMOVED else f"{voices.folder / name} {voices.why(name)}: left out"
            for name in voices.unreadable]


def transcribe_video(source: Path, out_dir: Path | None, server_bin: Path, models_dir: Path, model: str = "auto",
                     language: str = "auto", device: str = "auto", report=print, progress=None,
                     redo: bool = False, nemo_bin: Path | None = None, speakers: bool = True) -> Path:
    """Transcribes `source` into its project folder (`out_dir`, or project_folder()'s default), and with `speakers`
    finds who speaks when with nemo-speech `nemo_bin` (None: not installed); returns the path of the subtitles.
    `report(message)` gets each step; `progress(what, percent)`, if given, the progress of downloads and of the
    transcription. Everything that can be refused is checked before anything is written (edits.json, read again before
    its decisions are carried, is refused then too when it became unusable meanwhile). The audio, the transcription
    and the speakers already in the folder are kept when their step records match (PLAN.md 5.5), unless `redo`. When
    the speakers cannot be found, the run ends normally without them, with a warning; so does a run that cannot make
    the voiceprints naming needs, which are made in memory only (_for_naming()). The subtitles and the text
    (<stem>.txt) name the speakers when two or more have words: by the user's decisions in edits.json, carried to this
    diarization, else by voice from the voice library, which is read and never created here (_render()). The
    settings.toml of the data folder, then that of the project folder, change the settings that shape them
    (settings.load()); each value changed is reported."""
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
    # Read before anything is written: a settings file or an edits.json that cannot be used ends the run here
    chosen = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE)
    for name, value, origin in chosen.changed():
        report(f"setting {name} = {settings.shown(value)}, from {origin}")
    values = chosen.settings
    held = edits.read(folder)  # for the refusals alone: the decisions are read again before they are carried
    for path in outputs(source, folder):
        if _same_file(source, path):
            raise ValueError(f"{source} is the project's own {path.name}: it would be overwritten; choose another "
                             "output folder")
    info = media.probe(source)
    if not info.has_audio:
        raise ValueError(f"{source.name} has no audio stream")
    if edits.has_decisions(held) and (other := _another_video(_read_json(folder / "project.json"), source, info)):
        raise ValueError(f"{folder / edits.FILE} holds decisions on the speakers of {other}, whose project the folder "
                         f"holds: to replace that project with {source.name}'s, delete {edits.FILE}; or choose "
                         "another output folder")
    whisper_lister = _listed_once(vulkan.list_devices)
    attempts = supervisor.ladder(server_bin, device, report, lister=whisper_lister)

    folder.mkdir(parents=True, exist_ok=True)
    wav, json_path, _, _, project_path, subtitles, *_ = outputs(source, folder)
    # A folder given with -o may hold another source's project: its id and records are not this one's
    before = _read_json(project_path)
    if not _is_project_of(before, source):
        before = {}
    project = {"app": f"local-transcribe-core {__version__}", "id": _project_id(before),
               "source": {"path": str(source), "bytes": stat.st_size, "mtime": stat.st_mtime}, "media": asdict(info)}
    # Until this run has a result, project.json goes on describing the one the folder holds, with this run's source
    earlier = {k: v for k, v in before.items() if k not in project}
    earlier_steps = earlier["steps"] if isinstance(earlier.get("steps"), dict) else {}
    # Claims the folder, even for a run that does not finish
    write_json(project_path, {**project, **earlier})
    seconds, reused = {}, []

    t = time.monotonic()
    audio, kept = _audio_step(source, project["source"], wav, None if redo else steps.stored(before, "audio"),
                              info.duration_s, report)
    interim = {**project, **earlier, "steps": {**earlier_steps, "audio": audio}}
    if kept:
        reused.append("audio")
    else:
        seconds["audio"] = round(time.monotonic() - t, 1)
        write_json(project_path, interim)

    fetch = _fetcher(models_dir, report, progress)
    warnings = []

    def warn(message: str) -> None:
        # A GPU's language detection, then the result reused after it failed, can give the same warning
        if message not in warnings:
            warnings.append(message)
            report(f"warning: {message}")

    logs = folder / "logs"
    pcm, engine_key, asked = audio["output"]["pcm_sha256"], steps.engine(server_bin), language
    earlier_result = _read_json(json_path)
    earlier_record = steps.stored(earlier_result, "transcribe") or {}
    engine = Transcription(
        server_bin, attempts, model, fetch, logs, report,
        key=lambda name: steps.transcribe(pcm, engine_key, name, VAD_MODEL, asked),
        stored=lambda expected: None if redo else _stored_transcription(earlier_result, expected),
        # whisper.json's and project.json's: after a run stopped between their writes, they name different results;
        # without a record (Milestone 1, or whisper.json deleted), only project.json names one
        keep=(_result_logs(earlier_record.get("device"), logs, folder)
              + _result_logs(earlier.get("engine"), logs, folder)),
        progress=progress)
    result, record, made = engine.run(wav, language, warn)
    if made:
        seconds["transcription"] = record["seconds"]
        write_json(json_path, {"steps": {"transcribe": record}, **result})
    else:
        reused.append("transcribe")
        details = (f"{record['model']['name']}, language {record['language']}, made on "
                   f"{record['device'].get('attempt')}")
        if model == "auto" and record["model"]["name"] != CPU_MODEL and all(a.device is None for a in attempts):
            report(f"reusing whisper.json: same audio, whisper-server and settings ({details}), kept over {CPU_MODEL} "
                   f"on the CPU; --redo transcribes again with {CPU_MODEL}")
        else:
            report(f"reusing whisper.json: same audio, whisper-server, model and settings ({details}); --redo "
                   "transcribes again")
        # A GPU that detected the language before it failed warned about its own detection, not the reused one's
        unclear = _unclear(record["language"]) if record.get("language_clear") is False else None
        if engine.unclear not in (None, unclear):
            warnings.remove(engine.unclear)
        if unclear is not None:
            warn(unclear)
    language = record["language"]
    heard = result.get("detected_language")
    if heard and result.get("segments") and heard != FULL_NAMES[language]:
        warn(f"Whisper hears {heard} ({result.get('detected_language_probability', 0):.2f}) in the audio it "
             f"transcribed in {FULL_NAMES[language]}; if the subtitles are in the wrong language, run again with "
             "--language fr or --language en")
    diarization, diarize_record, diarized, diarize_keep, content = None, None, False, [], None
    if speakers:
        diarization, diarize_record, diarized, diarize_keep, content = _speakers(
            nemo_bin, folder, pcm, device, redo, earlier.get("diarization"), fetch, report, warn,
            whisper_gpus=lambda: vulkan.candidates(server_bin, lister=whisper_lister))
        if diarized:
            seconds["diarization"] = diarize_record["seconds"]
        elif diarize_record is not None:
            reused.append("diarize")
    words = transcript.whisper_words(result)
    # Naming: read without the library's lock, its files being replaced whole. edits.json follows the diarization
    voices, vectors, voiceprints = library.read(), None, None
    # Read again: a `name` run while the engines ran may have written decisions, and exports that are then the core's,
    # not edited by hand
    decided = edits.read(folder)
    now = _read_json(project_path)
    exports = now.get("exports") if now.get("id") == project["id"] else earlier.get("exports")
    if content is not None:
        for line in _left_out(voices):
            warn(line)
        carried, told = _carried(decided, content, voices)
        if carried is not decided:
            write_json(folder / edits.FILE, carried)
            for line in told:
                report(line)
            decided = carried
        # After both engines have stopped: the voiceprints are made on the CPU
        prints = _Voiceprints(folder, content, pcm, values.voices.min_speech_ms, fetch, report, checked=True)
        vectors, voiceprints = _for_naming(prints, voices, decided, warn)
        if prints.seconds is not None:
            seconds["voiceprints"] = round(prints.seconds, 1)

    def final(rendered: _Rendered, exports: dict) -> dict:
        said = rendered.said
        return {
            **project,
            "language": language,
            "language_probabilities": record.get("language_probabilities", {}),
            "language_clear": record.get("language_clear"),
            "model": record["model"]["name"],
            "engine": record["device"],
            "diarization": diarization,
            "voiceprints": voiceprints,
            "speakers": rendered.speakers,
            "questions": rendered.questions,
            "attach": said.attachment.counts if said.attachment is not None else None,
            # Here only: until this write, project.json describes the folder's earlier result
            "settings": asdict(values),
            "warnings": warnings,
            "reused": reused,
            "seconds": {**seconds, "total": round(time.monotonic() - t0, 1)},
            "exports": exports,
            # A diarization.json that failed this run's key, of other audio say, is never described as this run's
            "steps": {"audio": audio, "transcribe": record, **({"diarize": diarize_record} if diarize_record else {})},
        }

    took = (f" in {record['seconds']:.0f} s ({info.duration_s / max(record['seconds'], 1e-9):.1f}x real time)"
            if made else "")
    _render(source, folder, language, words, content, values, _voices(voices, decided, vectors), exports, warn, report,
            record=lambda known: write_json(project_path, {**interim, "exports": known}), final=final, always=True,
            took=took)
    # Only now: until project.json names the new results, it names these logs
    for log in (engine.keep if made else []) + (diarize_keep if diarized else []):
        _remove_log(log)
    return subtitles


@dataclass(frozen=True)
class Change:
    """What `name PROJECT B ...` changes before the project is rendered again. B (`speaker`) is a letter, as the
    subtitles show it, or a label. B is `person` (a person of the voice library when the name is one's, else a free
    name), and with `register` that person gets B's voiceprint as a sample (made with them when there is none; E3
    unless `same_person`); or the person `refuse` is never proposed for B; or B stays `unnamed`; or with `auto` B goes
    back to naming by voice. Without a speaker, `register` registers every named speaker (_register_all())."""
    speaker: str | None
    person: str | None = None
    register: bool = False
    same_person: bool = False
    refuse: str | None = None
    unnamed: bool = False
    auto: bool = False


@dataclass(frozen=True)
class _Project:
    """A project folder as `name` and `voices add` read it, without the source video or any engine."""
    folder: Path
    project: dict  # project.json
    content: dict | None  # diarization.json's, its turns rebuilt from nemo-speech's output; None without speakers
    letters: dict[str, str]  # {label: letter}; {} without speakers

    def label(self, speaker: str) -> str:
        """The label of `speaker`, a letter (any case) or a label; raises ValueError for none."""
        if speaker in self.letters:
            return speaker
        found = next((label for label, letter in self.letters.items() if letter == speaker.upper()), None)
        if found is None:
            known = ", ".join(self.letters.values())
            raise ValueError(f"{self.folder} has no speaker {speaker}"
                             + (f": its speakers are {known}" if known else ": it has no speakers"))
        return found

    @property
    def recording(self) -> str | None:
        """The PCM sha256 of the audio the speakers were found in, as the speakers step's record has it."""
        made_of = (steps.stored(self.project, "diarize") or {}).get("input")
        return made_of.get("pcm_sha256") if isinstance(made_of, dict) else None

    def voiceprints(self, values: settings.Settings, fetch, report) -> _Voiceprints:
        """Its speakers' voiceprints, made from audio.wav once it is known to hold the speakers' audio."""
        return _Voiceprints(self.folder, self.content, self.recording, values.voices.min_speech_ms, fetch, report,
                            checked=False)

    def source(self, label: str) -> dict:
        """Where a sample of `label`'s voice comes from, as the voice library records it."""
        return {"kind": library.PROJECT_SPEAKER, "project_id": self.project["id"], "folder": str(self.folder),
                "file": self.project["source"]["path"], "label": label, "turns_sha256": _turns_sha256(self.content)}

    def holder(self, voices: library.Library, label: str) -> library.Person | None:
        """The person whose sample `label`'s voice is already, whatever made it."""
        return library.holder(voices, {"recording": self.recording, "source": self.source(label)})

    def sample(self, label: str, made: dict) -> dict:
        """The library sample of `label`'s voiceprint `made` (_Voiceprints.of())."""
        return library.sample(made["vector"], made["seconds"], made["pieces"], self.recording, self.source(label))


def _opened(folder: Path) -> _Project:
    """The project in `folder`; raises ValueError when there is none, or its files are not the result its project.json
    describes. A path that is not there, a file (a video's project folder named when there is one where
    project_folder() puts it) and a project.json that cannot be read each get their own message."""
    path = folder / "project.json"
    again = "run local-transcribe transcribe on its video again"
    if not folder.exists():
        raise ValueError(f"{folder}: no such folder")
    if not folder.is_dir():
        name = folder.name + ".transcript"
        found = next((f for f in (folder.parent / name, paths.data_dir() / "projects" / name)
                      if (f / "project.json").is_file()), None)
        raise ValueError(f"{folder} is a file: give its project folder" + (f", {found}" if found else ""))
    try:
        p = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        p = {}
    except OSError as e:
        raise ValueError(f"{path} cannot be read: {e.strerror or type(e).__name__}") from None
    except ValueError as e:  # UnicodeDecodeError included
        raise ValueError(f"{path} cannot be read: not JSON ({e})") from None
    if not isinstance(p, dict) or not p:
        raise ValueError(f"{folder} holds no project of local-transcribe: run local-transcribe transcribe first")
    if "id" not in p and "app" in p:  # Milestone 1's projects have no id
        raise ValueError(f"{folder / 'project.json'} was made by an earlier version of local-transcribe: {again}")
    try:
        whole = (_ID.fullmatch(p["id"]) and isinstance(p["source"]["path"], str) and p["language"] in whisper.LANGUAGES
                 and isinstance(p["steps"]["audio"]["output"]["pcm_sha256"], str) and steps.stored(p, "transcribe"))
    except (KeyError, TypeError):
        whole = False
    if not whole:
        raise ValueError(f"{folder / 'project.json'} does not describe a finished transcription: {again}")
    content = None
    if (record := steps.stored(p, "diarize")) is not None:
        data = _read_json(folder / "diarization.json")
        if not steps.same(steps.stored(data, "diarize"), record) or not isinstance(data.get("engine_output"), dict):
            raise ValueError(f"{folder / 'diarization.json'} is not the diarization project.json names: {again}")
        try:
            content = {**data, **diarize.turns(data["engine_output"])}
        except (KeyError, TypeError) as e:
            raise ValueError(f"{folder / 'diarization.json'} cannot be read ({e!r}): {again}") from None
    letters = speakers.letters(content["exclusive_diarization"]) if content is not None else {}
    return _Project(folder, p, content, letters)


def _recorded_source(path: str) -> PurePath:
    """A source path project.json records, as the system that recorded it reads it: an absolute path starts with "/"
    on POSIX, where a file name may hold a backslash, and with a drive or "\\\\" on Windows. Its name gives the
    exports' (outputs()), whichever system opens the project."""
    return PurePosixPath(path) if path.startswith("/") else PureWindowsPath(path)


_NOT_IN_WINDOWS_NAMES = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _plain_name(name: str, system: type[PurePath] = type(PurePath())) -> bool:
    """Whether `name` is the name of a file directly in a folder as the paths of `system` (the running system's) join
    it there: no folder separator, drive or share, and no character the system refuses in a file name."""
    path = system(name)
    if path.name != name or path.anchor or name == ".." or "\0" in name:
        return False
    return not issubclass(system, PureWindowsPath) or not _NOT_IN_WINDOWS_NAMES.search(name)


def name_project(folder: Path, change: Change | None = None, report=print, models_dir: Path | None = None,
                 progress=None) -> None:
    """`name`: names the speakers of the project in `folder` again with the voice library, the settings and edits.json
    (carried to the diarization, as transcribe_video() does), after `change` if given, and renders it (_render())
    without the source video, ffmpeg or an engine: from whisper.json and diarization.json, and the voiceprints naming
    needs (_for_naming()), the library's samples of its speakers or made from audio.wav with the voices extra and the
    model in `models_dir` (paths.models_dir() by default), as transcribe_video() makes them. When audio.wav is not
    the speakers' audio, none is made, which a line says, and the user's decisions still apply. Only project.json's
    `speakers`, `questions`, `settings` and `exports` are rewritten; it, transcript.json, the subtitles and the text
    are written only when they change. Refusals raise ValueError (library.Refused for the library's) before anything
    is written."""
    folder = Path(os.path.abspath(folder))
    opened = _opened(folder)
    p, content = opened.project, opened.content
    # Named after the video on the system that made the project: on this one, a name may leave the folder
    source = _recorded_source(p["source"]["path"])
    for name in (f"{source.stem}.srt", f"{source.stem}.txt", f"{source.stem}.speakers.srt"):
        if not _plain_name(name):
            raise ValueError(f"{json.dumps(name, ensure_ascii=False)}, named after the video, is not a file name in "
                             f"{folder} on this system: run local-transcribe transcribe on its video again on this "
                             "system")
    chosen = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE)
    for name, value, origin in chosen.changed():
        report(f"setting {name} = {settings.shown(value)}, from {origin}")
    values = chosen.settings
    decided = edits.read(folder)
    result = _read_json(folder / "whisper.json")
    if not steps.same(steps.stored(result, "transcribe"), steps.stored(p, "transcribe")) or not isinstance(
            result.get("segments"), list):
        raise ValueError(f"{folder / 'whisper.json'} is not the transcription project.json names: run "
                         "local-transcribe transcribe on its video again")
    try:
        words = transcript.whisper_words(result)
    except (KeyError, TypeError, AttributeError, IndexError) as e:
        raise ValueError(f"{folder / 'whisper.json'} cannot be read ({e!r}): run local-transcribe transcribe on its "
                         "video again") from None
    voices = library.read()
    if change is not None and content is None:
        raise ValueError(f"{folder} has no speakers: run local-transcribe transcribe on its video with speakers")
    warnings = []

    def warn(message: str) -> None:
        if message not in warnings:
            warnings.append(message)
            report(f"warning: {message}")

    new, told, vectors, prints = decided, [], None, None
    if content is not None:
        for line in _left_out(voices):
            warn(line)
        new, told = _carried(decided, content, voices)
        prints = opened.voiceprints(values, _fetcher(models_dir or paths.models_dir(), report, progress), report)
    if change is not None and change.speaker is None:
        new = _register_all(opened, new, voices, prints, values, change.same_person, report, warn)
    elif change is not None:
        new = _changed(opened, new, change, voices, prints, values, report)
    # A choice that changes nothing makes no file
    if new != decided and (decided is not None or edits.has_decisions(new)):
        write_json(folder / edits.FILE, new)
    for line in told:
        report(line)
    if content is not None:
        voices = library.read() if change is not None and change.register else voices
        vectors, _ = _for_naming(prints, voices, new, warn)
    project_path = folder / "project.json"
    _render(source, folder, p["language"], words, content, values, _voices(voices, new, vectors), p.get("exports"),
            warn, report, record=lambda known: write_json(project_path, {**p, "exports": known}),
            final=lambda r, exports: {**p, "speakers": r.speakers, "questions": r.questions,
                                      "settings": asdict(values), "exports": exports},
            always=False)


def _changed(opened: _Project, decided: dict | None, change: Change, voices: library.Library, prints: _Voiceprints,
             values: settings.Settings, report) -> dict:
    """edits.json's content with `change` made; with `register`, the sample added to the library first, once the
    project folder is known to be writable. A name that is no person's, while the library leaves out a file that may
    be theirs (Library.may_hold()), is warned of."""
    label = opened.label(change.speaker)
    letter, turns = opened.letters[label], _in_ms(opened.content["exclusive_diarization"][label])
    sha = _turns_sha256(opened.content)
    if change.refuse is not None:
        person = voices.find(change.refuse)
        if person is None:
            raise ValueError(f"{change.refuse} {_not_in_the_library(bool(voices.may_hold(change.refuse)))}: --not "
                             "takes the name of one of its people")
        return edits.refused(decided, sha, label, turns, person.id, person.name)
    if change.unnamed:
        return edits.decided(decided, sha, label, turns, unnamed=True)
    if change.auto:
        return edits.automatic(decided, sha, label, turns)
    person = voices.find(change.person)
    if change.register:
        library.checked_name(change.person)
        if not _writable(opened.folder):
            raise ValueError(f"{opened.folder} is not writable: {letter} cannot be named there, so its voiceprint is "
                             "not stored")
        made = _to_add(opened, label, voices, prints, "register")
        added = library.add(change.person, opened.sample(label, made), change.same_person,
                            values.voices.same_person_min_score)
        _added([(added, f"{letter}'s voiceprint")], report)
        person = added.person
    if person is not None:
        return edits.decided(decided, sha, label, turns, person=person.id, name=person.name)
    name = library.checked_name(change.person)
    if voices.may_hold(name):
        report(f"warning: {name} may be in a file the voice library leaves out: {letter} is named {name}, but not as "
               f"that person; once the file is corrected: local-transcribe name {shell_word(str(opened.folder))} "
               f"{letter} {shell_word(name)}")
    return edits.decided(decided, sha, label, turns, name=name)


def _to_add(opened: _Project, label: str, voices: library.Library, prints: _Voiceprints, verb: str) -> dict:
    """`label`'s voiceprint, made to be added to the voice library. Refused (`verb`, "register" or "add", says what
    for) when it is a sample already, before anything is made; when it cannot be made; and when its label has too
    little speech of its own."""
    other = opened.holder(voices, label)
    if other is not None:
        raise library.Refused(f"this voice is already a sample of {other.name}")
    letter = opened.letters[label]
    try:
        made = prints.of([label])[label]
    except (NotTheAudio, voiceprint.VoicesUnavailable) as e:
        raise ValueError(f"{letter} has no voiceprint to {verb}: {e}") from None
    if made["vector"] is None:
        raise ValueError(f"{letter} has no voiceprint to {verb}: too little speech of its own")
    return made


def _register_all(opened: _Project, decided: dict | None, voices: library.Library, prints: _Voiceprints,
                  values: settings.Settings, same_person: bool, report, warn) -> dict | None:
    """`name PROJECT --register`: the voiceprint of every speaker named, by the user (a person of the voice library,
    or a free name, who becomes one) or by voice, added as a sample of that person, then the user's decision. A
    speaker not named, whose voice is a sample already, or with too little speech of its own is left out, a line
    telling each. All or nothing: every voiceprint is made and every sample checked (library.add_all()) before anything
    is written, and one refused refuses all, giving every reason. Returns edits.json's new content."""
    letters, sha = opened.letters, _turns_sha256(opened.content)
    vectors, _ = _for_naming(prints, voices, decided, warn)
    outcomes = _outcomes(opened.content, values, _voices(voices, decided, vectors))
    decisions = edits.decisions(decided)
    named, refused = {}, {}  # by label: the name its voice goes under; why it cannot
    for label, o in outcomes.items():
        d, other = decisions.get(label), opened.holder(voices, label)
        free = d is not None and d.person is None and d.name is not None
        if o.person is None and not free:
            report(f"{letters[label]} is not registered: it is not named")
        elif o.unknown:
            refused[label] = (f"{o.name} {_not_in_the_library(bool(voices.may_hold(person=o.person)))}: name "
                              f"{letters[label]} again, then register it")
        elif other is not None:
            report(f"{letters[label]} is not registered: its voice is already a sample of {other.name}")
        else:
            named[label] = o.name
    if not named and not refused:
        return decided
    if not _writable(opened.folder):
        raise ValueError(f"{opened.folder} is not writable: its speakers cannot be named there, so their voiceprints "
                         "are not stored")
    try:
        made = prints.of(list(named))
    except (NotTheAudio, voiceprint.VoicesUnavailable) as e:
        raise ValueError(f"the voiceprints to register cannot be made: {e}") from None
    for label in [label for label in named if made[label]["vector"] is None]:
        report(f"{letters[label]} is not registered: too little speech of its own")
        del named[label]
    added = []
    if named:
        try:
            added = library.add_all([(name, opened.sample(label, made[label])) for label, name in named.items()],
                                    same_person, values.voices.same_person_min_score, write=not refused)
        except library.Refused as e:
            refused.update((list(named)[k], why) for k, why in e.reasons.items())
    if refused:
        raise library.Refused("no voice is registered:" + "".join(
            f"\n  {letter}: {refused[label]}" for label, letter in letters.items() if label in refused))
    if not added:
        return decided
    _added([(a, f"{letters[label]}'s voiceprint") for label, a in zip(named, added)], report)
    new = decided
    for label, a in zip(named, added):
        new = edits.decided(new, sha, label, _in_ms(opened.content["exclusive_diarization"][label]),
                            person=a.person.id, name=a.person.name)
    return new


def _added(added: list[tuple[library.Added, str]], report) -> None:
    """Tells that each voiceprint was stored, with `what` it is: Q1's line first, once."""
    report(library.CONSENT)
    for a, what in added:
        how = ("new in the voice library" if a.created else
               f"{a.score:.2f} against {a.person.name}'s voice" if a.score is not None else
               f"{len(a.person.samples)} samples")
        report(f"{what} is now a sample of {a.person.name} ({how})")


def add_from_project(name: str, folder: Path, speaker: str, same_person: bool, report=print,
                     models_dir: Path | None = None, progress=None) -> None:
    """`voices add NAME --project DIR --speaker B`: B's voiceprint, made from the project's audio.wav with the model in
    `models_dir` (paths.models_dir() by default), as a sample of NAME. Refused when the user decided B is someone else
    (or unnamed; a person the library does not hold, the refusal then giving the `name --register` that does it, or
    naming the files left out they may be in), when B's voice is a sample already, and when B has no voiceprint. The
    project's files are left as they are."""
    folder = Path(os.path.abspath(folder))
    opened = _opened(folder)
    if opened.content is None:
        raise ValueError(f"{folder} has no speakers: run local-transcribe transcribe on its video with speakers")
    label = opened.label(speaker)
    letter = opened.letters[label]
    # The project's settings too, as `name` takes them: its voiceprints are those `name` would make
    values = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE).settings
    voices = library.read()
    decided = edits.read(folder)
    decision = edits.decisions(_carried(decided, opened.content, voices)[0]).get(label)
    target = voices.find(name)
    if edits.fixed(decision):
        same = (decision.person == target.id if decision.person is not None and target is not None
                else decision.person is None and decision.name is not None
                and library.key(decision.name) == library.key(name))
        if not same:
            known = voices.get(decision.person) if decision.person is not None else None
            if decision.person is not None and known is None:
                left_out = voices.may_hold(person=decision.person)
                if left_out:
                    raise ValueError(f"{letter} is named {decision.name} in {folder}, a voice not in this voice "
                                     f"library, or in a file it leaves out: {library.to_correct(voices, left_out)}")
                raise ValueError(f"{letter} is named {decision.name} in {folder}, a voice not in this voice library; "
                                 f"to register {letter}'s voice as {name}'s and name {letter} so there: "
                                 f"local-transcribe name {shell_word(str(folder))} {letter} {shell_word(name)} "
                                 "--register")
            was = "kept unnamed" if decision.unnamed and decision.person is None and decision.name is None else (
                f"named {known.name if known else decision.name}")
            raise ValueError(f"{letter} is {was} in {folder}: its voice is not {name}'s")
    library.checked_name(name)
    prints = opened.voiceprints(values, _fetcher(models_dir or paths.models_dir(), report, progress), report)
    made = _to_add(opened, label, voices, prints, "add")
    added = library.add(name, opened.sample(label, made), same_person, values.voices.same_person_min_score)
    _added([(added, f"the voiceprint of {letter} in {folder}")], report)
    report(f"to name it there: local-transcribe name {shell_word(str(folder))} {letter} "
           f"{shell_word(added.person.name)}")


MIN_RANGE_MS, SHORT_RANGE_MS = voiceprint.MIN_STRETCH * 1000 // voiceprint.FPS, 3000


def add_from_file(name: str, video: Path, ranges_ms: list[tuple[int, int]], same_person: bool, models_dir: Path,
                  report=print) -> None:
    """`voices add NAME --file VIDEO --range A-B ...`: one sample of NAME made from the ranges of VIDEO's audio, taken
    as the stretches a label's voiceprint is made from (voiceprint.pieces()): each lasts 1 s or more (warned under
    3 s), and the pieces made of them voices.min_speech_ms or more. Needs ffmpeg and the voices extra. What can be
    refused without the audio is, before it is extracted."""
    library.checked_name(name)
    video = Path(os.path.abspath(video))
    if not video.is_file():
        raise FileNotFoundError(f"{video}: no such file")
    voiceprint.Embedder.versions()  # without the voices extra, refused before the audio is extracted
    values = settings.load(paths.data_dir() / settings.FILE).settings
    ranges = sorted((int(a), int(b)) for a, b in ranges_ms)
    for (a, b), after in zip(ranges, ranges[1:] + [None]):
        if b - a < MIN_RANGE_MS:
            raise ValueError(f"{library._clock(a)}-{library._clock(b)} lasts under 1 s: a range lasts 1 s or more")
        if after is not None and after[0] < b:
            raise ValueError(f"{library._clock(a)}-{library._clock(b)} and {library._clock(after[0])}-"
                             f"{library._clock(after[1])} overlap")
        if b - a < SHORT_RANGE_MS:
            report(f"warning: {library._clock(a)}-{library._clock(b)} lasts under 3 s: a voiceprint of short "
                   "stretches is less reliable")
    picked = voiceprint.pieces([(a * voiceprint.FPS // 1000, b * voiceprint.FPS // 1000) for a, b in ranges])
    speech_ms = sum(b - a for a, b in picked) * 1000 // voiceprint.FPS
    if speech_ms < values.voices.min_speech_ms:
        raise ValueError(f"the ranges give {_beside(speech_ms / 1000, values.voices.min_speech_ms / 1000, decimals=1)} "
                         "s of speech (20 ranges at most, evenly spread, and 10 s at most of each), under "
                         f"voices.min_speech_ms = {values.voices.min_speech_ms}")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / diarize.WAV
        media.extract_wav(video, wav)
        recording = media.pcm_sha256(wav)
        with voiceprint.open_wav(wav) as w:
            end_ms = w.getnframes() * 1000 // voiceprint.SR
            if ranges[-1][1] > end_ms:
                raise ValueError(f"{library._clock(ranges[-1][0])}-{library._clock(ranges[-1][1])} ends after the "
                                 f"audio, which lasts {library._clock(end_ms)}")
            pcm = [voiceprint.read_pcm(w, a * voiceprint.HOP, b * voiceprint.HOP) for a, b in picked]
        embedder = voiceprint.Embedder(models.ensure(voiceprint.MODEL, models_dir, on_wait=lambda: report(
            f"waiting for another copy of local-transcribe to finish fetching {voiceprint.MODEL}")))
        vector = voiceprint.vector_of(embedder.embed(pcm))
    if vector is None:
        raise ValueError("no voiceprint could be made of these ranges")
    source = {"kind": library.FILE_RANGES, "file": str(video), "bytes": video.stat().st_size,
              "ranges_ms": [list(r) for r in ranges]}
    added = library.add(name, library.sample(vector, speech_ms / 1000, len(picked), recording, source), same_person,
                        values.voices.same_person_min_score)
    _added([(added, f"the voiceprint of {video.name} at "
                    f"{', '.join(f'{library._clock(a)}-{library._clock(b)}' for a, b in ranges)}")], report)


def remove_person(name: str, report=print) -> None:
    """`voices remove NAME`: the person's file, with every sample of their voice, deleted, their id kept in
    removed.json. A project drops the decisions naming them the next time `name` or `transcribe` runs on it."""
    person = library.remove(name)
    samples = f"{len(person.samples)} sample" + ("" if len(person.samples) == 1 else "s")
    report(f"removed {person.name} from the voice library, with the {samples} of their voice; a project drops the "
           "decisions naming them the next time local-transcribe name or transcribe runs on it")


def rename_person(old: str, new: str, report=print) -> None:
    """`voices rename OLD NEW`: the person's file alone. A project names them anew the next time `name` or
    `transcribe` runs on it."""
    before, after = library.rename(old, new)
    report(f"renamed {before.name} to {after.name}; a project shows the new name the next time local-transcribe name "
           "or transcribe runs on it")
