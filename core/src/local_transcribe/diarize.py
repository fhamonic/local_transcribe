"""Speakers: who speaks when, from nemo-speech's turns, as a step of a run that is reused like the transcription
(PLAN.md 5.5). The step is optional: when it fails, the run goes on without speakers."""
import bisect
import ctypes
import re
import wave
from pathlib import Path

from local_transcribe import models, nemo, paths, proc, steps, supervisor, vulkan
from local_transcribe.proc import EngineError

WAV = "audio.wav"
MAX_LABELS = 8  # Nemotron 3 Diarization tells at most eight speakers apart
AT_CAP = ("nemo-speech found 8 speakers, the most it can tell apart: if more people speak, some of them share a "
          "speaker")
GIB = 2 ** 30
# Measured in Milestone 0: 3.06 GiB for 171.7 min, 7.8 GiB for 7 h
RAM_PER_HOUR, RAM_BASE = 1.1 * GIB, 0.5 * GIB
# Discrete GPUs ran at 409-532x real time and the CPU at 41-45x; on 10 min of audio, a 2 s start still leaves 300x
SLOW_AUDIO_S, SLOW_BELOW_X = 600, 100


def speakers(n: int) -> str:
    return f"{n} speaker" if n == 1 else f"{n} speakers"


def counted(exclusive: dict) -> str:
    """The speakers of `exclusive_diarization` for a report line: "3 speakers". A label NeMo found only while another
    speaks has no time of its own, so no words, and is told apart: "2 speakers, plus 1 found only while another
    speaks"."""
    alone = sum(1 for pieces in exclusive.values() if not pieces)
    heard = speakers(len(exclusive) - alone)
    return f"{heard}, plus {alone} found only while another speaks" if alone else heard


def not_installed() -> str:
    return (f"nemo-speech is not installed (put it in {paths.nemo_dir()}, set LT_NEMO_SPEECH or pass --nemo-speech; "
            "--no-speakers turns speakers off)")


def exclusive(turns) -> dict:
    """One speaker at each instant: an overlapped instant goes to the turn already running, so a turn that starts
    inside another keeps only what outlasts it. Not Milestone 0's rule (score.py's grid_from_turns), which gave it to
    the turn that started last: listening to whose words overlaps hold found the running turn right far more often
    (PLAN.md 3.6). `turns`, NeMo's (start s, end s, label) in its order, are laid down at 1 ms from the last start to
    the first, each over the others where they overlap. Turns that start together keep NeMo's order (a stable sort),
    and the later one wins, as in Milestone 0. Pieces of a label that touch are merged. Returns {label: [[start s,
    end s], ...]}, labels in the order of their first turn; a label left with no time of its own keeps an empty
    list."""
    labels = {label: [] for _, _, label in sorted(turns, key=lambda t: t[0])}
    # The pieces laid down so far, disjoint and in order, in integer ms: the grid's runs
    starts, ends, owners = [], [], []
    for start, end, label in sorted(turns, key=lambda t: -t[0]):
        a, b = int(round(start * 1000)), int(round(end * 1000))  # score.py's rounding, ties to even included
        if a >= b:
            continue
        i = bisect.bisect_right(ends, a)  # the first piece this turn overlaps, if any: one that ends after it starts
        j = bisect.bisect_left(starts, b)
        new = [(a, b, label)]
        if i < j and starts[i] < a:
            new.insert(0, (starts[i], a, owners[i]))
        if i < j and ends[j - 1] > b:
            new.append((b, ends[j - 1], owners[j - 1]))
        starts[i:j], ends[i:j], owners[i:j] = ([p[k] for p in new] for k in range(3))
    for a, b, label in zip(starts, ends, owners):
        pieces = labels[label]
        if pieces and pieces[-1][1] == a:
            pieces[-1][1] = b
        else:
            pieces.append([a, b])
    return {label: [[a / 1000, b / 1000] for a, b in pieces] for label, pieces in labels.items()}


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def describe_model(name: str, preset: str) -> str:
    """"nvidia/Nemotron-3-Diarization@f667ed7 q8_0, v3-offline": the repository and revision the manifest pins, the
    quantisation and the preset."""
    entry = models.manifest()[name]
    m = re.search(r"huggingface\.co/([^/]+/[^/]+)/resolve/([0-9a-f]{7})", entry["url"])
    source = f"{m[1]}@{m[2]}" if m else entry["file"]
    return f"{source} {name.rpartition('-')[2]}, {preset}"


def turns(output: dict) -> dict:
    """diarization.json's turns from nemo-speech's output: `diarization`, each label's turns as NeMo gave them (they
    may overlap another label's), and `exclusive_diarization`, the same turns made exclusive."""
    found = [(s["start"], s["end"], f"speaker_{s['speaker']}") for s in output["segments"]]
    overlapping = {}
    for start, end, label in sorted(found, key=lambda t: t[0]):  # the labels in exclusive()'s order
        overlapping.setdefault(label, []).append([start, end])
    return {"diarization": overlapping, "exclusive_diarization": exclusive(found)}


def content(output: dict, record: dict, duration_s: float) -> dict:
    """diarization.json from nemo-speech's output: its turns(), and NeMo's output with its input named by its bare
    name."""
    derived = turns(output)
    return {**derived,
            "speaker_embeddings": {label: None for label in derived["diarization"]},
            "duration": round(duration_s, 3),
            "model": describe_model(record["model"]["name"], record["parameters"]["preset"]),
            # Its own "file" is the input's absolute path: a project folder moved or shared must not carry it
            "engine_output": {**output, "file": WAV},
            "steps": {"diarize": record}}


def summary(record: dict, reused: bool) -> dict:
    """project.json's `diarization` block for a result."""
    device = record["device"]
    flag, value = device["flags"]
    if flag != "--device" or not all(isinstance(x, str) for x in (record["version"], device["attempt"], value)):
        raise ValueError("not a record of the diarize step")
    return {"engine": record["version"], "model": record["model"]["name"], "preset": record["parameters"]["preset"],
            "attempt": device["attempt"], "env": device["env"], "device": value, "failures": device["failures"],
            "log": device["log"], "gpu_engine_ms": device["gpu_engine_ms"], "labels": record["labels"],
            "at_cap": record["at_cap"], "reused": reused}


def stored(data: dict | None, expected: dict, duration_s: float) -> tuple[dict, dict] | None:
    """(diarization.json's content `data`, its record) when the record has the expected key and the file holds turns
    of this audio and what project.json takes from it."""
    record = steps.stored(data, "diarize")
    if not steps.same(record, expected) or not all(
            isinstance(data.get(k), dict) for k in ("diarization", "exclusive_diarization", "engine_output")):
        return None
    try:
        nemo.check_output(data["engine_output"], duration_s)
        summary(record, True)
    except (ValueError, KeyError, TypeError):
        return None
    return data, record


def available_ram() -> int | None:
    """The bytes of RAM a new process can take without swapping; None where that is not known."""
    if proc.LINUX:
        try:
            with open(_MEMINFO, encoding="ascii", errors="replace") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        return None
    if proc.WINDOWS:
        status = _MemoryStatus(dwLength=ctypes.sizeof(_MemoryStatus))
        if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullAvailPhys
    return None


_MEMINFO = "/proc/meminfo"


class _MemoryStatus(ctypes.Structure):  # MEMORYSTATUSEX
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                             "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


class Diarization:
    """The speakers part of a run: nemo-speech's diarize, one process per attempt of its device ladder, until one
    gives turns; any fault of an attempt gives way to the next. Before anything else, a result in diarization.json
    whose record has this run's key is taken instead: no device is listed and no model fetched for it. The device is
    not part of the key, so a result made on the CPU stays when a GPU works again."""

    def __init__(self, binary: Path, folder: Path, pcm_sha256: str, device: str, earlier: dict | None, fetch, report,
                 warn, clear_logs, whisper_gpus):
        """`earlier` is diarization.json's content (None: not to be reused); `fetch(name)` gives a model's path;
        `clear_logs()` is called before the first attempt of a new diarization; `whisper_gpus()` lists
        whisper-server's GPUs as `--device gpu:N` counts them."""
        self.binary, self.folder, self.pcm, self.device, self.earlier = binary, folder, pcm_sha256, device, earlier
        self.fetch, self.report, self.warn = fetch, report, warn
        self.clear_logs, self.whisper_gpus = clear_logs, whisper_gpus
        self.logs = folder / "logs/diarize"
        self.failures: list[str] = []  # the attempts that failed on the way, for project.json

    def key(self) -> dict:
        try:
            engine = steps.nemo_engine(self.binary)
        except OSError as e:
            raise EngineError(f"cannot read {self.binary}: {e.strerror or e}") from e
        return steps.diarize(self.pcm, engine, nemo.MODEL, nemo.PRESET)

    def run(self) -> tuple[dict, dict, bool]:
        """(diarization.json's content, its record, whether this run made it). Raises EngineError when nemo-speech or
        its model cannot be had, or every attempt failed; `failures` then holds the attempts that failed on their
        device."""
        key, duration = self.key(), wav_seconds(self.folder / WAV)
        found = stored(self.earlier, key, duration)
        if found is not None:
            data, record = found
            self.report(f"reusing diarization.json: same audio, nemo-speech, model and preset "
                        f"({counted(turns(data['engine_output'])['exclusive_diarization'])}, made on "
                        f"{record['device']['attempt']}); --redo diarizes again")
            self.told(record)
            return data, record, False
        # Before the model's download: its progress line must not run on from the transcription's
        self.report("finding the speakers")
        # Offline, a full disk, a damaged download (requests' errors are OSErrors): the transcription done by now
        # must still give its subtitles
        try:
            model = self.fetch(nemo.MODEL)
        except (RuntimeError, OSError) as e:
            raise EngineError(f"cannot fetch {nemo.MODEL}: {e}") from e
        version = nemo.version(self.binary)
        attempts = self.ladder()
        nemo.check_folder(self.folder)
        self.clear_logs()
        self.check_memory(duration)
        for n, attempt in enumerate(attempts):
            attempt_dir = supervisor._new_log_dir(self.logs)
            log = (attempt_dir / nemo.LOG).relative_to(self.folder).as_posix()
            self.report(f"diarizing with nemo-speech: {attempt.description}")
            try:
                result = nemo.run(self.binary, attempt, model, self.folder, WAV, attempt_dir, duration,
                                  report=self.report)
            except nemo.Fault as e:
                self.failures.append(f"{attempt.description}: {e}{supervisor.ITS_LOG}{log}")
                if n + 1 == len(attempts):
                    raise EngineError(self.reason(attempts, f"{attempt.description}: {e}{supervisor.ITS_LOG}{log}")
                                      ) from e
                self.report(f"{attempt.description} failed: {e}{supervisor.ITS_LOG}{log}; going on with "
                            f"{attempts[n + 1].description}")
                continue
            labels = {s["speaker"] for s in result.output["segments"]}
            record = {
                **key,
                "version": version,
                "device": {"attempt": attempt.description, "env": attempt.env, "flags": nemo.flags(attempt),
                           "log": log, "failures": self.failures, "gpu_engine_ms": result.gpu_engine_ms},
                "seconds": round(result.seconds, 1),
                "labels": len(labels),
                "at_cap": len(labels) >= MAX_LABELS,
            }
            data = content(result.output, record, duration)
            speed = duration / max(result.seconds, 1e-9)
            self.report(f"{counted(data['exclusive_diarization'])} in {result.seconds:.1f} s ({speed:.0f}x real time) "
                        f"on {attempt.description}")
            if (attempt.device is not None and not attempt.device.integrated and duration >= SLOW_AUDIO_S
                    and speed < SLOW_BELOW_X):
                self.warn(f"nemo-speech ran at {speed:.0f}x real time on {attempt.description}: probably not on the "
                          "GPU")
            self.told(record)
            return data, record, True
        raise EngineError("no device to try")

    def told(self, record: dict) -> None:
        if record["at_cap"]:
            self.warn(AT_CAP)

    @staticmethod
    def reason(attempts: list[supervisor.Attempt], failure: str) -> str:
        where = "on every attempt, the last on" if len(attempts) > 1 else "on"
        # Only a GPU chosen with --device has no CPU attempt after it
        hint = "; to use the CPU instead, pass --device cpu" if attempts[-1].device is not None else ""
        return f"nemo-speech failed {where} {failure}{hint}"

    def ladder(self) -> list[supervisor.Attempt]:
        """nemo-speech's attempts for --device: by default its discrete GPUs then the CPU; with gpu:N, the GPU that is
        whisper-server's gpu:N, as nemo-speech reaches it, or the CPU when nemo-speech does not list it."""
        lister, cpu_env = nemo.lister(self.warn), nemo.cpu_env()
        if not self.device.startswith("gpu:"):
            return supervisor.ladder(self.binary, self.device, self.report, lister=lister, cpu_env=cpu_env)
        n, listed = int(self.device[4:]), self.whisper_gpus()
        attempts = supervisor.same_gpu(n, listed, vulkan.candidates(self.binary, self.report, lister=lister))
        if attempts is not None:
            return attempts
        self.warn(f"nemo-speech does not list gpu:{n} ({listed[n].name}, {listed[n].driver}): speakers are found on "
                  "the CPU")
        return [supervisor.Attempt("CPU", cpu_env)]

    def check_memory(self, duration_s: float) -> None:
        need, free = RAM_BASE + RAM_PER_HOUR * duration_s / 3600, available_ram()
        if free is not None and need > free:
            self.warn(f"nemo-speech may need {need / GIB:.1f} GiB of memory for {duration_s / 60:.0f} min of audio, "
                      f"and {free / GIB:.1f} GiB is available: if it runs out, the run ends without speakers")
