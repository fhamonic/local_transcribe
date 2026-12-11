"""A video in, a project folder out: audio, raw Whisper result, speakers, transcript, subtitles and text, the speakers
named by the user or by voice (PLAN.md 5.5, milestones 1 and 2)."""
import itertools
import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from local_transcribe import (__version__, diarize, edits, fileio, library, media, models, paths, proc, settings,
                              speakers, steps, supervisor, transcript, voiceprint, vulkan, whisper)
from local_transcribe.pipeline import layout, logfiles, render, wording
from local_transcribe.pipeline.layout import project_folder
from local_transcribe.proc import EngineError

__all__ = ["transcribe_video", "name_project", "Change", "add_from_project", "add_from_file", "remove_person",
           "rename_person", "whisper_models", "project_folder"]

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
                logfiles._clear_logs(self.logs, self.keep)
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
    earlier = fileio._read_json(path)
    # diarization.json's and project.json's, as for the transcription; a failure block names the logs of its attempts
    keep = (logfiles._result_logs((steps.stored(earlier, "diarize") or {}).get("device"), logs, folder)
            + logfiles._result_logs(earlier_block, logs, folder))
    step = diarize.Diarization(binary, folder, pcm_sha256, device, None if redo else earlier, fetch, report, warn,
                               clear_logs=lambda: logfiles._clear_logs(logs, keep), whisper_gpus=whisper_gpus)
    try:
        data, record, made = step.run()
    except EngineError as e:
        warn(f"no speakers: {e}")
        return {"failures": step.failures, "error": str(e)}, None, False, [], None
    if made:
        fileio.write_json(path, data)
    else:
        # From NeMo's own output: a file made under another overlap rule, or edited by hand, gives this code's turns
        rebuilt = diarize.turns(data["engine_output"])
        if any(data[k] != turns for k, turns in rebuilt.items()):
            data = {**data, **rebuilt}
            fileio.write_json(path, data)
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
    folder = layout.project_folder(source, out_dir, report)
    # Read before anything is written: a settings file or an edits.json that cannot be used ends the run here
    chosen = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE)
    for name, value, origin in chosen.changed():
        report(f"setting {name} = {settings.shown(value)}, from {origin}")
    values = chosen.settings
    held = edits.read(folder)  # for the refusals alone: the decisions are read again before they are carried
    for path in layout.outputs(source, folder):
        if layout._same_file(source, path):
            raise ValueError(f"{source} is the project's own {path.name}: it would be overwritten; choose another "
                             "output folder")
    info = media.probe(source)
    if not info.has_audio:
        raise ValueError(f"{source.name} has no audio stream")
    if edits.has_decisions(held) and (other := layout._another_video(
            fileio._read_json(folder / "project.json"), source, info)):
        raise ValueError(f"{folder / edits.FILE} holds decisions on the speakers of {other}, whose project the folder "
                         f"holds: to replace that project with {source.name}'s, delete {edits.FILE}; or choose "
                         "another output folder")
    whisper_lister = _listed_once(vulkan.list_devices)
    attempts = supervisor.ladder(server_bin, device, report, lister=whisper_lister)

    folder.mkdir(parents=True, exist_ok=True)
    wav, json_path, _, _, project_path, subtitles, *_ = layout.outputs(source, folder)
    # A folder given with -o may hold another source's project: its id and records are not this one's
    before = fileio._read_json(project_path)
    if not layout._is_project_of(before, source):
        before = {}
    project = {"app": f"local-transcribe-core {__version__}", "id": layout._project_id(before),
               "source": {"path": str(source), "bytes": stat.st_size, "mtime": stat.st_mtime}, "media": asdict(info)}
    # Until this run has a result, project.json goes on describing the one the folder holds, with this run's source
    earlier = {k: v for k, v in before.items() if k not in project}
    earlier_steps = earlier["steps"] if isinstance(earlier.get("steps"), dict) else {}
    # Claims the folder, even for a run that does not finish
    fileio.write_json(project_path, {**project, **earlier})
    seconds, reused = {}, []

    t = time.monotonic()
    audio, kept = _audio_step(source, project["source"], wav, None if redo else steps.stored(before, "audio"),
                              info.duration_s, report)
    interim = {**project, **earlier, "steps": {**earlier_steps, "audio": audio}}
    if kept:
        reused.append("audio")
    else:
        seconds["audio"] = round(time.monotonic() - t, 1)
        fileio.write_json(project_path, interim)

    fetch = _fetcher(models_dir, report, progress)
    warnings = []

    def warn(message: str) -> None:
        # A GPU's language detection, then the result reused after it failed, can give the same warning
        if message not in warnings:
            warnings.append(message)
            report(f"warning: {message}")

    logs = folder / "logs"
    pcm, engine_key, asked = audio["output"]["pcm_sha256"], steps.engine(server_bin), language
    earlier_result = fileio._read_json(json_path)
    earlier_record = steps.stored(earlier_result, "transcribe") or {}
    engine = Transcription(
        server_bin, attempts, model, fetch, logs, report,
        key=lambda name: steps.transcribe(pcm, engine_key, name, VAD_MODEL, asked),
        stored=lambda expected: None if redo else _stored_transcription(earlier_result, expected),
        # whisper.json's and project.json's: after a run stopped between their writes, they name different results;
        # without a record (Milestone 1, or whisper.json deleted), only project.json names one
        keep=(logfiles._result_logs(earlier_record.get("device"), logs, folder)
              + logfiles._result_logs(earlier.get("engine"), logs, folder)),
        progress=progress)
    result, record, made = engine.run(wav, language, warn)
    if made:
        seconds["transcription"] = record["seconds"]
        fileio.write_json(json_path, {"steps": {"transcribe": record}, **result})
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
    now = fileio._read_json(project_path)
    exports = now.get("exports") if now.get("id") == project["id"] else earlier.get("exports")
    if content is not None:
        for line in render._left_out(voices):
            warn(line)
        carried, told = render._carried(decided, content, voices)
        if carried is not decided:
            fileio.write_json(folder / edits.FILE, carried)
            for line in told:
                report(line)
            decided = carried
        # After both engines have stopped: the voiceprints are made on the CPU
        prints = _Voiceprints(folder, content, pcm, values.voices.min_speech_ms, fetch, report, checked=True)
        vectors, voiceprints = _for_naming(prints, voices, decided, warn)
        if prints.seconds is not None:
            seconds["voiceprints"] = round(prints.seconds, 1)

    def final(rendered: render._Rendered, exports: dict) -> dict:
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
    render._render(source, folder, language, words, content, values, render._voices(voices, decided, vectors), exports,
                   warn, report, record=lambda known: fileio.write_json(project_path, {**interim, "exports": known}),
                   final=final, always=True, took=took)
    # Only now: until project.json names the new results, it names these logs
    for log in (engine.keep if made else []) + (diarize_keep if diarized else []):
        logfiles._remove_log(log)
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
                "file": self.project["source"]["path"], "label": label,
                "turns_sha256": render._turns_sha256(self.content)}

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
        whole = (layout._ID.fullmatch(p["id"]) and isinstance(p["source"]["path"], str)
                 and p["language"] in whisper.LANGUAGES and isinstance(p["steps"]["audio"]["output"]["pcm_sha256"], str)
                 and steps.stored(p, "transcribe"))
    except (KeyError, TypeError):
        whole = False
    if not whole:
        raise ValueError(f"{folder / 'project.json'} does not describe a finished transcription: {again}")
    content = None
    if (record := steps.stored(p, "diarize")) is not None:
        data = fileio._read_json(folder / "diarization.json")
        if not steps.same(steps.stored(data, "diarize"), record) or not isinstance(data.get("engine_output"), dict):
            raise ValueError(f"{folder / 'diarization.json'} is not the diarization project.json names: {again}")
        try:
            content = {**data, **diarize.turns(data["engine_output"])}
        except (KeyError, TypeError) as e:
            raise ValueError(f"{folder / 'diarization.json'} cannot be read ({e!r}): {again}") from None
    letters = speakers.letters(content["exclusive_diarization"]) if content is not None else {}
    return _Project(folder, p, content, letters)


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
    source = layout._recorded_source(p["source"]["path"])
    for name in (f"{source.stem}.srt", f"{source.stem}.txt", f"{source.stem}.speakers.srt"):
        if not layout._plain_name(name):
            raise ValueError(f"{json.dumps(name, ensure_ascii=False)}, named after the video, is not a file name in "
                             f"{folder} on this system: run local-transcribe transcribe on its video again on this "
                             "system")
    chosen = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE)
    for name, value, origin in chosen.changed():
        report(f"setting {name} = {settings.shown(value)}, from {origin}")
    values = chosen.settings
    decided = edits.read(folder)
    result = fileio._read_json(folder / "whisper.json")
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
        for line in render._left_out(voices):
            warn(line)
        new, told = render._carried(decided, content, voices)
        prints = opened.voiceprints(values, _fetcher(models_dir or paths.models_dir(), report, progress), report)
    if change is not None and change.speaker is None:
        new = _register_all(opened, new, voices, prints, values, change.same_person, report, warn)
    elif change is not None:
        new = _changed(opened, new, change, voices, prints, values, report)
    # A choice that changes nothing makes no file
    if new != decided and (decided is not None or edits.has_decisions(new)):
        fileio.write_json(folder / edits.FILE, new)
    for line in told:
        report(line)
    if content is not None:
        voices = library.read() if change is not None and change.register else voices
        vectors, _ = _for_naming(prints, voices, new, warn)
    project_path = folder / "project.json"
    render._render(source, folder, p["language"], words, content, values, render._voices(voices, new, vectors),
                   p.get("exports"), warn, report,
                   record=lambda known: fileio.write_json(project_path, {**p, "exports": known}),
                   final=lambda r, exports: {**p, "speakers": r.speakers, "questions": r.questions,
                                             "settings": asdict(values), "exports": exports},
                   always=False)


def _changed(opened: _Project, decided: dict | None, change: Change, voices: library.Library, prints: _Voiceprints,
             values: settings.Settings, report) -> dict:
    """edits.json's content with `change` made; with `register`, the sample added to the library first, once the
    project folder is known to be writable. A name that is no person's, while the library leaves out a file that may
    be theirs (Library.may_hold()), is warned of."""
    label = opened.label(change.speaker)
    letter, turns = opened.letters[label], render._in_ms(opened.content["exclusive_diarization"][label])
    sha = render._turns_sha256(opened.content)
    if change.refuse is not None:
        person = voices.find(change.refuse)
        if person is None:
            raise ValueError(f"{change.refuse} {wording._not_in_the_library(bool(voices.may_hold(change.refuse)))}: "
                             "--not takes the name of one of its people")
        return edits.refused(decided, sha, label, turns, person.id, person.name)
    if change.unnamed:
        return edits.decided(decided, sha, label, turns, unnamed=True)
    if change.auto:
        return edits.automatic(decided, sha, label, turns)
    person = voices.find(change.person)
    if change.register:
        library.checked_name(change.person)
        if not layout._writable(opened.folder):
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
               "that person; once the file is corrected: local-transcribe name "
               f"{wording.shell_word(str(opened.folder))} {letter} {wording.shell_word(name)}")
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
    letters, sha = opened.letters, render._turns_sha256(opened.content)
    vectors, _ = _for_naming(prints, voices, decided, warn)
    outcomes = render._outcomes(opened.content, values, render._voices(voices, decided, vectors))
    decisions = edits.decisions(decided)
    named, refused = {}, {}  # by label: the name its voice goes under; why it cannot
    for label, o in outcomes.items():
        d, other = decisions.get(label), opened.holder(voices, label)
        free = d is not None and d.person is None and d.name is not None
        if o.person is None and not free:
            report(f"{letters[label]} is not registered: it is not named")
        elif o.unknown:
            refused[label] = (f"{o.name} {wording._not_in_the_library(bool(voices.may_hold(person=o.person)))}: name "
                              f"{letters[label]} again, then register it")
        elif other is not None:
            report(f"{letters[label]} is not registered: its voice is already a sample of {other.name}")
        else:
            named[label] = o.name
    if not named and not refused:
        return decided
    if not layout._writable(opened.folder):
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
        new = edits.decided(new, sha, label, render._in_ms(opened.content["exclusive_diarization"][label]),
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
    decision = edits.decisions(render._carried(decided, opened.content, voices)[0]).get(label)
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
                                 f"local-transcribe name {wording.shell_word(str(folder))} {letter} "
                                 f"{wording.shell_word(name)} --register")
            was = "kept unnamed" if decision.unnamed and decision.person is None and decision.name is None else (
                f"named {known.name if known else decision.name}")
            raise ValueError(f"{letter} is {was} in {folder}: its voice is not {name}'s")
    library.checked_name(name)
    prints = opened.voiceprints(values, _fetcher(models_dir or paths.models_dir(), report, progress), report)
    made = _to_add(opened, label, voices, prints, "add")
    added = library.add(name, opened.sample(label, made), same_person, values.voices.same_person_min_score)
    _added([(added, f"the voiceprint of {letter} in {folder}")], report)
    report(f"to name it there: local-transcribe name {wording.shell_word(str(folder))} {letter} "
           f"{wording.shell_word(added.person.name)}")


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
        raise ValueError("the ranges give "
                         f"{wording._beside(speech_ms / 1000, values.voices.min_speech_ms / 1000, decimals=1)} "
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
