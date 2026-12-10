"""A video in, a project folder out: audio, raw Whisper result, speakers, transcript, subtitles and text; and the
speakers' voiceprints, in the data folder (PLAN.md 5.5, milestones 1 and 2)."""
import contextlib
import errno
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from local_transcribe import (__version__, diarize, media, models, nemo, paths, proc, settings, speakers, srt, steps,
                              supervisor, text, transcript, voiceprint, vulkan, whisper)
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


def outputs(source: Path, folder: Path) -> list[Path]:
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


EMBEDDING_KEYS = ("embedding_model", "embedding_status")  # what the embed step adds to diarization.json


class _OnFirstUse:
    """voiceprint.Embedder, made when a label first needs it, with the model `fetch` gives: no model is fetched or
    loaded when no label has speech enough for a voiceprint. `fetching_s` is the time the fetch took."""

    def __init__(self, fetch):
        self.fetch, self.embedder, self.fetching_s = fetch, None, 0.0

    def embed(self, pieces: list[bytes]) -> list:
        if self.embedder is None:
            t = time.monotonic()
            # Offline, a full disk, a damaged download (requests' errors are OSErrors): the run still ends normally
            try:
                model = self.fetch(voiceprint.MODEL)
            except (RuntimeError, OSError) as e:
                raise voiceprint.VoicesUnavailable(f"cannot fetch {voiceprint.MODEL}: {e}") from e
            self.fetching_s = time.monotonic() - t
            self.embedder = voiceprint.Embedder(model)
        return self.embedder.embed(pieces)


def _a_vector(vector) -> bool:
    return (isinstance(vector, list) and len(vector) == voiceprint.DIM
            and all(type(x) in (int, float) and math.isfinite(x) for x in vector))


def _cached_voiceprints(path: Path, expected: dict, labels) -> tuple[dict, dict] | None:
    """(the cache entry's record, its {label: entry}) when the file `path` has the key `expected` and an entry for
    each of `labels`: a voiceprint of DIM finite numbers, or none for a label with little speech."""
    data = _read_json(path)
    record, entries = steps.stored(data, "embed"), data.get("labels")
    if not steps.same(record, expected) or not isinstance(entries, dict):
        return None
    for label in labels:
        entry = entries.get(label)
        if not isinstance(entry, dict):
            return None
        status, vector = entry.get("status"), entry.get("vector")
        if not (status == voiceprint.LITTLE_SPEECH and vector is None
                or status == voiceprint.CACHED and _a_vector(vector)):
            return None
    return record, entries


def _write_voiceprints(path: Path, record: dict, made: dict[str, voiceprint.Voiceprint]) -> None:
    """Writes the cache entry `path`, data_dir()/vectors/<project id>/<key>.json. On POSIX, whatever the umask, the
    vectors folder and the project's are the user's alone (0700), and the entry too (0600): voiceprints are
    biometric."""
    vectors = path.parent.parent
    vectors.parent.mkdir(parents=True, exist_ok=True)
    for folder in (vectors, path.parent):
        folder.mkdir(mode=0o700, exist_ok=True)  # the mode is masked by the umask, and left alone for a folder there
        if os.name == "posix" and folder.stat().st_mode & 0o077:
            with contextlib.suppress(OSError):  # a file system without modes
                folder.chmod(0o700)
    write_text(path, json.dumps({"steps": {"embed": record}, "labels": {
        label: {"vector": None if v.vector is None else [round(x, 7) for x in v.vector], "status": v.status,
                "pieces": v.pieces_ms, "seconds": v.seconds} for label, v in made.items()}}))
    if os.name == "posix":
        with contextlib.suppress(OSError):
            path.chmod(0o600)


def _embed(folder: Path, project_id: str, pcm_sha256: str, turns: dict, min_speech_ms: int, redo: bool, fetch,
           report) -> tuple[dict, dict[str, str], bool, Path]:
    """The voiceprints of the overlapping `turns`, from their cache entry or made: (the step's record, each label's
    status, whether they were made, the cache entry). Raises VoicesUnavailable for what ends the step with a
    warning."""
    key = steps.embed(pcm_sha256, turns, voiceprint.Embedder.versions(), min_speech_ms)
    path = paths.data_dir() / "vectors" / project_id / f"{steps.canonical_sha256(key)[:16]}.json"
    found = None if redo else _cached_voiceprints(path, key, turns)
    if found is not None:
        record, entries = found
        report(f"reusing the voiceprints: same turns, onnxruntime, model and rules ({diarize.speakers(len(turns))}); "
               "--redo makes them again")
        return record, {label: entries[label]["status"] for label in turns}, False, path
    t, embedder = time.monotonic(), _OnFirstUse(fetch)
    made = voiceprint.label_vectors(folder / diarize.WAV, turns, embedder, min_speech_ms)
    took = time.monotonic() - t - embedder.fetching_s
    record = {**key, "seconds": round(took, 1)}
    try:
        _write_voiceprints(path, record, made)
    except OSError as e:
        # No path, not even in the error's text: the reason goes to project.json, which never says where the
        # voiceprints are
        raise voiceprint.VoicesUnavailable("cannot write the voiceprints' cache in the app's data folder: "
                                           f"{e.strerror or type(e).__name__}") from e
    little = sum(1 for v in made.values() if v.vector is None)
    report(f"voiceprints of {diarize.speakers(len(made))} in {took:.1f} s"
           + (f" ({little} with too little speech of {'its' if little == 1 else 'their'} own)" if little else ""))
    return record, {label: v.status for label, v in made.items()}, True, path


def _voiceprints(folder: Path, project_id: str, pcm_sha256: str, content: dict, min_speech_ms: int, redo: bool, fetch,
                 report, warn) -> tuple[dict, dict | None, bool, Path | None]:
    """The embed step, on the CPU, once the speakers step gave diarization.json's `content`: (project.json's
    `voiceprints` block, the step's record or None when it failed, whether this run made the voiceprints, the cache
    entry that holds them or None). Voiceprints are biometric: they go to the data folder, under
    vectors/<project id>/, one file per key, never to the project folder, where diarization.json only gets each label's
    status. A missing voices extra, a model that cannot be had or read, or a cache that cannot be written leave the
    run without voiceprints and with a warning."""
    turns = diarize.turns(content["engine_output"])["diarization"]  # not the stored turns, which a hand may change
    try:
        record, status, made, entry = _embed(folder, project_id, pcm_sha256, turns, min_speech_ms, redo, fetch, report)
    except voiceprint.VoicesUnavailable as e:
        warn(f"no voiceprints: {e}")
        block, record, made, entry, added = {"error": str(e)}, None, False, None, {}
    else:
        block = {"model": voiceprint.RECIPE, "status": status, "reused": not made}
        added = {"embedding_model": voiceprint.RECIPE, "embedding_status": status}
    # speaker_embeddings stays null for each label: the vectors are in the cache entry alone
    data = {**{k: v for k, v in content.items() if k not in EMBEDDING_KEYS}, **added}
    if data != content:
        write_json(folder / "diarization.json", data)
    return block, record, made, entry


def _keep_one_voiceprints_entry(entry: Path) -> None:
    """Removes the project's other cache entries, once project.json names `entry`. One that cannot be removed (held
    open on Windows) is left for a later run."""
    with contextlib.suppress(OSError):
        for path in entry.parent.iterdir():
            if path != entry:
                with contextlib.suppress(OSError):
                    path.unlink()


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


def _said(words: list[transcript.Word], content: dict | None, values: settings.Settings = settings.DEFAULTS) -> _Said:
    """The speakers of `words` from diarization.json's `content`, under the settings `values`; None: without
    speakers."""
    if content is None:
        attachment, labels, letters, seconds = None, [None] * len(words), {}, {}
    else:
        exclusive = content["exclusive_diarization"]
        # Grouped at the subtitles' width: a speaker change then never starts a cue with punctuation
        attachment = speakers.attach(words, exclusive, content["diarization"], values.speakers.nearest_ms,
                                     values.speakers.join_gap_ms, values.subtitles.max_line)
        labels, letters, seconds = attachment.labels, speakers.letters(exclusive), speakers.seconds(exclusive)
    sentences = transcript.sentences(words, transcript.speaker_starts([w.text for w in words], labels))
    sentence_labels = transcript.sentence_labels(sentences, labels)
    return _Said(sentences, labels, sentence_labels, speakers.names(sentence_labels, letters, values.speakers.name),
                 letters, seconds, attachment)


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


def _project_speakers(said: _Said) -> list[dict]:
    """project.json's `speakers`: transcript.json's, each with how many words it has."""
    return [{"label": label, "letter": letter, "seconds": said.seconds[label], "words": said.labels.count(label)}
            for label, letter in said.letters.items()]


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


def transcribe_video(source: Path, out_dir: Path | None, server_bin: Path, models_dir: Path, model: str = "auto",
                     language: str = "auto", device: str = "auto", report=print, progress=None,
                     redo: bool = False, nemo_bin: Path | None = None, speakers: bool = True) -> Path:
    """Transcribes `source` into its project folder (`out_dir`, or project_folder()'s default), and with `speakers`
    finds who speaks when with nemo-speech `nemo_bin` (None: not installed); returns the path of the subtitles.
    `report(message)` gets each step; `progress(what, percent)`, if given, the progress of downloads and of the
    transcription. Everything that can be refused is checked before anything is written. The audio, the transcription
    and the speakers already in the folder are kept when their step records match (PLAN.md 5.5), unless `redo`. When
    the speakers cannot be found, the run ends normally without them, with a warning; so does a run that cannot make
    their voiceprints, which go to the data folder (_voiceprints()). The subtitles and the text (<stem>.txt) name the
    speakers when two or more have words. The settings.toml of the data folder, then that of the
    project folder, change the settings that shape them (settings.load()); each value changed is reported."""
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
    # Read before anything is written: a settings file that cannot be used ends the run here
    chosen = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE)
    for name, value, origin in chosen.changed():
        report(f"setting {name} = {settings.shown(value)}, from {origin}")
    values = chosen.settings
    for path in outputs(source, folder):
        if _same_file(source, path):
            raise ValueError(f"{source} is the project's own {path.name}: it would be overwritten; choose another "
                             "output folder")
    info = media.probe(source)
    if not info.has_audio:
        raise ValueError(f"{source.name} has no audio stream")
    whisper_lister = _listed_once(vulkan.list_devices)
    attempts = supervisor.ladder(server_bin, device, report, lister=whisper_lister)

    folder.mkdir(parents=True, exist_ok=True)
    wav, json_path, _, transcript_path, project_path, subtitles, text_path, speakers_srt = outputs(source, folder)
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

    fetched = {}

    def fetch(name: str) -> Path:
        if name not in fetched:
            on_progress = progress and (lambda have, total: progress(f"downloading {name}", 100 * have / total))
            fetched[name] = models.ensure(name, models_dir, on_progress=on_progress, on_wait=lambda: report(
                f"waiting for another copy of local-transcribe to finish fetching {name}"))
        return fetched[name]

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
    # After both engines have stopped: the voiceprints are made on the CPU
    voiceprints, embed_record, embedded, entry = None, None, False, None
    if content is not None:
        voiceprints, embed_record, embedded, entry = _voiceprints(
            folder, project["id"], pcm, content, values.voices.min_speech_ms, redo, fetch, report, warn)
        if embedded:
            seconds["voiceprints"] = embed_record["seconds"]
        elif embed_record is not None:
            reused.append("embed")
    words = transcript.whisper_words(result)
    said = _said(words, content, values)
    if said.attachment is not None:
        unlabelled = unlabelled_warning(said.labels, values.speakers.unlabelled_warn_share,
                                        values.speakers.unlabelled_warn_min_words)
        if unlabelled is not None:
            warn(unlabelled)
    write_json(transcript_path, _transcript(language, words, said))
    srt_text = srt.render(srt.cues(words, said.sentences, said.names, values.subtitles))
    plain = text.render(said.sentences, said.names, values.text.paragraph_pause_ms, values.text.paragraph_max_ms)
    exported = _exports(subtitles, speakers_srt, text_path, srt_text, said.names is not None, plain,
                        earlier.get("exports"), warn,
                        record=lambda known: write_json(project_path, {**interim, "exports": known}))
    write_json(project_path, {
        **project,
        "language": language,
        "language_probabilities": record.get("language_probabilities", {}),
        "language_clear": record.get("language_clear"),
        "model": record["model"]["name"],
        "engine": record["device"],
        "diarization": diarization,
        "voiceprints": voiceprints,
        "speakers": _project_speakers(said),
        "attach": said.attachment.counts if said.attachment is not None else None,
        "settings": asdict(values),  # here only: until this write, project.json describes the folder's earlier result
        "warnings": warnings,
        "reused": reused,
        "seconds": {**seconds, "total": round(time.monotonic() - t0, 1)},
        "exports": exported.entries,
        # A diarization.json that failed this run's key, of other audio say, is never described as this run's
        "steps": {"audio": audio, "transcribe": record, **({"diarize": diarize_record} if diarize_record else {}),
                  **({"embed": embed_record} if embed_record else {})},
    })
    # Only now: until project.json names the new results, it names these logs and that cache entry
    for log in (engine.keep if made else []) + (diarize_keep if diarized else []):
        _remove_log(log)
    if entry is not None:
        _keep_one_voiceprints_entry(entry)
    # The files that hold this run's output: the subtitles may have gone to their copy with the speakers
    files = "; ".join(f"{what}: {held}" if held else f"{what}: none written ({path} kept)"
                      for what, held, path in (("subtitles", exported.subtitles, subtitles),
                                               ("text", exported.text, text_path)))
    if made:
        took = record["seconds"]
        report(f"{_how_many(len(words), len(said.sentences))} in {took:.0f} s "
               f"({info.duration_s / max(took, 1e-9):.1f}x real time); {files}")
    else:
        report(f"{_how_many(len(words), len(said.sentences))}; {files}")
    return subtitles
