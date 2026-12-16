"""nemo-speech (NeMo-Speech.cpp), the diarization engine: its devices, its settings file and one run of `diarize` on
one attempt of the device ladder. One process per run, not a server: its exit is what gives the GPU memory back.

What its 0.3.1 build does, as probed, and what this module does about it:
- it never falls back to the CPU on its own: a GPU it cannot use, or a wrong index, ends it with exit 1 at once, and
  supervisor.ladder's next attempt is tried;
- under AMD's packaged Linux driver with cooperative matrices on, it is killed by SIGABRT without an error line: a
  failure's reason comes from its --json error line when there is one, else from how it ended;
- its NEMO_SPEECH_* variables override the settings file, and a model it does not find is downloaded with curl: they
  are removed, and its download folder is an empty one of the core's;
- `--device cpu` still opens the GPUs: the CPU attempt hides the Vulkan drivers."""
import contextlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from local_transcribe import paths, proc, vulkan
from local_transcribe.proc import EngineError

MODEL = "nemotron-3-diarization-q8_0"
PRESET = "v3-offline"  # Milestone 0's choice; the default preset streams, 6.6x slower on the CPU
TIMEOUT_BASE_S = 120
SAMPLE_S = 0.2
LOG, CONFIG, OUTPUT = "nemo-speech.log", "diarize.nemo.yaml", "diarization.nemo.json"
# The names _windows_model_path() gives the model's link or copy in an attempt folder: change the two together
MODEL_COPIES = "nemotron.*.gguf"
MISMATCH = ("nemo-speech's device lines and its JSON list different GPUs (a version this core does not know?): the "
            "JSON's are used, their drivers unknown")


class Fault(EngineError):
    """The attempt failed on its device: the next attempt of the ladder may work."""


def no_downloads() -> Path:
    """The empty folder nemo-speech is given to download models into. The core always passes it a verified model, so
    anything that appears here is a bug."""
    folder = paths.nemo_dir() / "no-downloads"
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        # Not left an OSError: where nemo-speech is started, an OSError reads as nemo-speech that cannot run
        raise EngineError(f"cannot create {folder}: {e.strerror or e}") from e
    return folder


def child_env(extra: dict | None = None) -> dict:
    """vulkan.clean_env(extra) without the NEMO_SPEECH_* variables, which rank above the settings file and would
    change the model or preset the core chose, and with downloads sent to no_downloads()."""
    env = {k: v for k, v in vulkan.clean_env(extra).items() if not k.startswith("NEMO_SPEECH_")}
    env["NEMO_SPEECH_MODEL_DIR"] = str(no_downloads())
    return env


def cpu_env() -> dict:
    """The CPU attempt's environment: the Vulkan drivers hidden behind a driver file that does not exist. The results
    are the same, and no GPU is opened (281 MB at the peak instead of 403 MB)."""
    missing = str(no_downloads() / "no-vulkan-driver.json")
    return {"VK_ICD_FILENAMES": missing, "VK_DRIVER_FILES": missing}


def flags(attempt) -> list[str]:
    """nemo-speech's flags for a supervisor.Attempt: its GPU by the number doctor gives it (VulkanN), or the CPU."""
    return ["--device", f"vulkan:{attempt.device.index}" if attempt.device is not None else "cpu"]


def version(binary: Path) -> str:
    """The first line of `nemo-speech --version`, as "nemo-speech 0.3.1"."""
    binary = Path(os.path.abspath(binary))
    try:
        out = proc.run([str(binary), "--version"], cwd=binary.parent, env=child_env(), timeout=60)
    except subprocess.TimeoutExpired:
        raise EngineError(f"{binary} --version took over 60 s") from None
    except OSError as e:
        raise EngineError(f"cannot run {binary}: {e.strerror or e}") from e
    lines = out.stdout.strip().splitlines()
    if out.returncode != 0 or not lines:
        missing = vulkan.NO_LIBRARY.search(out.stderr)
        raise EngineError(f"{binary} cannot start: {missing[0]}" if missing else
                          f"{binary} --version printed no version ({_exit_reason(out.returncode, binary)})")
    return lines[0].strip()


def list_devices(binary: Path, env: dict | None = None, timeout: float = 60, warn=None) -> list[vulkan.Device]:
    """The Vulkan devices nemo-speech sees with `env` added, from the ggml_vulkan lines `doctor` prints on stderr, the
    same as whisper-server's: the JSON on stdout drops the driver's name under AMD's packaged driver. Raises as
    vulkan.list_devices does, except that doctor's exit 1 without a GPU is no failure: it is how doctor says there is
    none. When the lines and the JSON's GPUs differ, the JSON's are taken, their drivers unknown, and `warn` is told."""
    binary = Path(os.path.abspath(binary))
    try:
        # Run from its own folder: ggml also loads backend libraries it finds in the current one
        out = proc.run([str(binary), "--verbose", "doctor", "--json"], cwd=binary.parent, env=child_env(env),
                       timeout=timeout)
    except subprocess.TimeoutExpired:
        raise vulkan.ListingFailed(f"{binary} doctor took over {timeout:.0f} s") from None
    except OSError as e:
        raise EngineError(f"cannot run {binary}: {e.strerror or e}") from e
    devices = vulkan.parse_devices(out.stderr, env)
    missing = vulkan.NO_LIBRARY.search(out.stderr)
    # Before the exit-1 rule below: a missing library is an install fault, not a machine without a GPU
    if not devices and (out.returncode == proc.STATUS_DLL_NOT_FOUND or (out.returncode != 0 and missing)):
        raise EngineError(f"{binary} cannot start: {missing[0] if missing else _exit_reason(out.returncode, binary)}")
    report = _json_object(out.stdout)
    if out.returncode == 1 and (not devices or report.get("accelerator_available") is False):
        return []
    if not devices and out.returncode != 0:
        raise vulkan.ListingFailed(f"{binary} doctor ended with {_exit_reason(out.returncode, binary)}")
    listed = _json_gpus(report, env)
    if listed is None or _same_gpus(devices, listed):
        return devices
    if warn:
        warn(MISMATCH)
    return listed


def lister(warn=None):
    """list_devices as vulkan.candidates calls it, `lister(binary, env)`, once per driver environment: `warn` hears of
    the first mismatch only."""
    told = []

    def tell(message: str) -> None:
        if not told:
            told.append(message)
            warn(message)
    return lambda binary, env: list_devices(binary, env, warn=tell if warn else None)


def _json_object(text: str) -> dict:
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _json_gpus(report: dict, env: dict | None) -> list[vulkan.Device] | None:
    """The GPUs of doctor's JSON as devices whose driver and matrix cores are unknown; None when it has no usable
    device list, and nothing to check the lines against."""
    entries = report.get("devices")
    if not isinstance(entries, list):
        return None
    gpus = []
    for e in entries:
        if not isinstance(e, dict) or e.get("type") not in ("gpu", "integrated-gpu"):
            continue
        # --device vulkan:N counts as the names VulkanN do; "index" numbers every backend's devices
        m = re.fullmatch(r"Vulkan(\d+)", str(e.get("name")))
        if not m or not isinstance(e.get("description"), str):
            return None
        gpus.append(vulkan.Device(int(m[1]), e["description"], vulkan.UNKNOWN_DRIVER, e["type"] == "integrated-gpu",
                                  "unknown", dict(env or {})))
    return gpus


def _same_gpus(devices: list[vulkan.Device], listed: list[vulkan.Device]) -> bool:
    # A name, not the whole description: under RADV the line's name holds the description, under AMD's driver both are
    # the bare name, and a description may add to it
    return len(devices) == len(listed) and all(
        d.index == j.index and j.name.startswith(d.name) for d, j in zip(devices, listed))


_BACKEND = re.compile(r"libggml-.*|ggml-.*\.dll", re.IGNORECASE)


def check_folder(folder: Path) -> None:
    """Raises EngineError when `folder`, where run() starts nemo-speech, holds ggml backend libraries: ggml loads the
    backends it finds in the current folder, and another build's would run in place of nemo-speech's own."""
    found = sorted(p.name for p in folder.iterdir() if _BACKEND.fullmatch(p.name))
    if found:
        raise EngineError(f"nemo-speech is not started in {folder}: it holds {', '.join(found)}, which ggml would load "
                          "as a backend of its own; move them out of the project folder")


def timeout(duration_s: float, on_gpu: bool) -> float:
    """How long a run may take before it counts as hung: under 10x real time on a GPU (the slowest seen, an
    integrated one, ran at 23x), under 2x on the CPU (41-45x seen), after TIMEOUT_BASE_S."""
    return TIMEOUT_BASE_S + duration_s / (10 if on_gpu else 2)


def write_config(path: Path, model: Path, cwd: Path) -> Path | None:
    """Writes at `path` the settings file that names `model` to nemo-speech running in `cwd`. Its reader decodes no
    escapes: the path goes in as it is, in UTF-8, and one holding '"' or a control character cannot be written. Returns
    the copy of the model made for nemo-speech (Windows only), else None: run() removes every one its attempt folder
    holds after the run, whatever happened."""
    model = Path(os.path.abspath(model))
    text, copy = model.as_posix(), None
    if '"' in text or any(unicodedata.category(c) == "Cc" for c in text):
        raise EngineError(f"nemo-speech cannot be given a model in {model.parent}: the path holds a '\"' or a control "
                          "character; use another models folder (--models-dir or LT_MODELS_DIR)")
    if sys.platform == "win32" and not text.isascii():
        text, copy = _windows_model_path(model, path.parent, cwd)
    path.write_text(f'diar:\n  model_path: "{text}"\n', encoding="utf-8", newline="\n")
    return copy


def _windows_model_path(model: Path, folder: Path, cwd: Path) -> tuple[str, Path | None]:
    """An ASCII model_path for nemo-speech.exe, which opens files in the ANSI code page: the model's short (8.3) path
    when its volume has one, else a hard link to the model in `folder`, or a copy where a link fails (another volume),
    named relative to the working folder `cwd`, against which nemo-speech resolves it. (model_path, the link or copy to
    remove after the run.)"""
    short = _short_path(model)
    if short.isascii():
        return short.replace("\\", "/"), None
    copy = folder / f"nemotron.{os.getpid()}.gguf"
    try:
        os.link(model, copy)
    except OSError:
        shutil.copyfile(model, copy)
    return copy.relative_to(cwd).as_posix(), copy


def _in_ansi(text: str) -> bool:
    """Whether `text` can be written in Windows' ANSI code page, with no character replaced."""
    try:
        text.encode("mbcs")  # strict: no best-fit character stands in for one the code page lacks
    except UnicodeEncodeError:
        return False
    return True


def _needs_link(model: Path) -> bool:
    """Whether _windows_model_path() gives nemo-speech.exe a link to `model` in its working folder, or a copy."""
    return sys.platform == "win32" and not str(model).isascii() and not _short_path(model).isascii()


def working_folder(folder: Path, linked_model: bool = False, windows: bool = sys.platform == "win32") -> Path | None:
    """The path to start nemo-speech in, to run in `folder`: `folder` itself, but on Windows when that path holds a
    character outside the ANSI code page, its short (8.3) path. nemo-speech.exe makes its input's path absolute in that
    code page, from the working folder's path: there it fails on such a character, even with relative arguments. With
    `linked_model`, the model is in that folder too, and there it fails on every character that is not ASCII.
    None when there is no path it can take: Windows makes short names on its own disk, and by default on no other."""
    takes = str.isascii if linked_model else _in_ansi
    if not windows or takes(str(folder)):
        return folder
    short = _short_path(folder)
    return Path(short) if takes(short) else None


ASIDE_KEPT_S = 24 * 3600


def sweep_aside() -> None:
    """Removes what runs that were killed left in aside/, each with a copy of what was said. Those of a day or less may
    be of a run that goes on in another window. Every run that looks for speakers calls it, even to reuse them."""
    with contextlib.suppress(OSError):
        for left in (paths.nemo_dir() / "aside").iterdir():
            if time.time() - left.stat().st_mtime > ASIDE_KEPT_S:
                shutil.rmtree(left, ignore_errors=True)


@contextlib.contextmanager
def _workplace(folder: Path, attempt_dir: Path, wav_name: str, model: Path):
    """Where nemo-speech runs on the project `folder`: (that folder, the folder in it for the settings file and the
    output, the path to start in). The project folder and `attempt_dir`, or, when nemo-speech can take no path to the
    project, a folder of the data folder that holds a copy of the sound. At the end, that one is removed, and the
    settings file and the output go to `attempt_dir`."""
    linked = _needs_link(model)
    cwd = working_folder(folder, linked)
    if cwd is not None:
        yield folder, attempt_dir, cwd
        return
    elsewhere = "give the project a folder whose path has plain letters only (-o)"
    # Not tempfile's: on Windows it takes a refusal for a name already taken, and tries two billion others
    aside = Path(os.path.abspath(paths.nemo_dir())) / "aside" / secrets.token_hex(8)
    try:
        try:
            aside.mkdir(parents=True)
            shutil.copyfile(folder / wav_name, aside / wav_name)  # not a link, which a program holding the sound keeps
        except OSError as e:
            raise EngineError(f"nemo-speech cannot take the path of {folder}, and {wav_name} cannot be copied to "
                              f"{aside}: {e.strerror or e}; {elsewhere}") from e
        cwd = working_folder(aside, linked)
        if cwd is None:
            raise EngineError(f"nemo-speech cannot read some characters of the paths {folder} and {aside}; {elsewhere}"
                              + (", or the models one (--models-dir)" if linked else ""))
        yield aside, aside, cwd
    finally:
        try:
            for name in (CONFIG, OUTPUT):
                with contextlib.suppress(OSError):  # they are there for whoever looks into the run: it has its result
                    shutil.copyfile(aside / name, attempt_dir / name)
        finally:
            for wait in (0, *proc.REPLACE_WAITS_S):  # an antivirus may be reading a file just written
                time.sleep(wait)
                shutil.rmtree(aside, ignore_errors=True)
                if not os.path.exists(aside):  # Path.exists() may raise, and lose the run's result
                    break


def _short_path(path: Path) -> str:
    """GetShortPathNameW's form of `path`; `path` itself when it has none."""
    import ctypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetShortPathNameW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32)
    k.GetShortPathNameW.restype = ctypes.c_uint32
    buffer = ctypes.create_unicode_buffer(32768)
    n = k.GetShortPathNameW(str(path), buffer, len(buffer))
    return buffer.value if 0 < n < len(buffer) else str(path)


@dataclass
class Result:
    output: dict  # nemo-speech's JSON: {"file": its input's absolute path, "segments": [{start, end, speaker}, ...]}
    seconds: float
    gpu_engine_ms: dict  # {PCI address: ms its GPU engines ran for this process}, Linux only; {} on the CPU


def run(binary: Path, attempt, model: Path, folder: Path, wav_name: str, attempt_dir: Path, duration_s: float,
        report=print) -> Result:
    """Diarizes `wav_name`, `duration_s` long, in the project folder `folder` on one supervisor.Attempt. nemo-speech
    runs in `folder`, which check_folder() must have passed, or aside when it can take no path to it (_workplace()); its
    settings file, output and log go to `attempt_dir`, a new folder inside it. Raises Fault when the attempt failed on
    its device, with the reason; EngineError when nemo-speech cannot be run or given the model. On Ctrl+C or SystemExit,
    nemo-speech is stopped before the exception goes on."""
    binary, folder, attempt_dir = (Path(os.path.abspath(p)) for p in (binary, folder, attempt_dir))
    model = Path(os.path.abspath(model))
    with _workplace(folder, attempt_dir, wav_name, model) as (root, work, cwd):
        return _run(binary, attempt, model, root, cwd, work, wav_name, attempt_dir / LOG, duration_s, report)


def _run(binary: Path, attempt, model: Path, root: Path, cwd: Path, work: Path, wav_name: str, log_path: Path,
         duration_s: float, report) -> Result:
    """run() in the folder `root`, of which `cwd` is a path nemo-speech can take, with its settings file and output in
    `work`, `root` itself or a folder inside it."""
    config, out = work / CONFIG, work / OUTPUT
    # Every path it gets is relative to its working folder, and ASCII: nemo-speech.exe reads its arguments in the ANSI
    # code page
    cmd = [str(binary), "--verbose", "--json", "diarize", wav_name, "--config", config.relative_to(root).as_posix(),
           "--preset", PRESET, *flags(attempt), "--format", "json", "-o", out.relative_to(root).as_posix(), "--force"]
    limit = timeout(duration_s, attempt.device is not None)
    tmp, clients = out.with_name(out.name + ".tmp"), {}
    try:
        try:
            write_config(config, model, root)
        except OSError as e:  # not left one: the run would end without its subtitles
            raise EngineError(f"cannot write nemo-speech's settings file, or its copy of the model, in {work}: "
                              f"{e.strerror or e}") from e
        out.unlink(missing_ok=True)  # --force alone would let a run that writes nothing pass for one that did
        # A folder named in bytes that are not UTF-8, which Linux allows, must not end the run
        with open(log_path, "a", encoding="utf-8", errors="backslashreplace") as log:
            log.write(f"# {attempt.description}: {' '.join(cmd)}\n# in {root}\n# env {attempt.env}\n")
            log.flush()
            start = log.tell()
            try:
                # Not its own folder, unlike every other engine and listing: there the paths it is given would be
                # absolute, and nemo-speech.exe reads them in the ANSI code page. Hence check_folder()
                process = proc.popen(cmd, cwd=cwd, env=child_env(attempt.env), stdout=log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            except OSError as e:
                raise EngineError(f"{attempt.description}: cannot run {binary}: {e.strerror or e}") from e
        try:
            if getattr(process, "tied_to_core", True) is False:
                report("  warning: Windows did not put nemo-speech in this process's job: it would outlive a killed "
                       "local-transcribe")
            t = time.monotonic()
            code = _wait(process, t + limit, clients)
            seconds = time.monotonic() - t
        finally:
            proc.stop(process)  # a timeout, Ctrl+C or SystemExit: a nemo-speech left running would keep the GPU
    finally:
        # Written before the output is renamed into place: a run that ended early leaves it
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        # The model's link or copy (Windows), also one that write_config() could not return: a copy cut short, or made
        # for a settings file that could not be written
        for copy in work.glob(MODEL_COPIES):
            with contextlib.suppress(OSError):
                copy.unlink()
    # Before the exit code: stopped by the core, it reads as killed
    if code is None:
        raise Fault(f"timed out after {limit:.0f} s")
    if code != 0:
        raise Fault(_json_error(log_path.read_bytes()[start:].decode("utf-8", errors="replace"))
                    or _exit_reason(code, binary))
    try:
        # Its "file" is the input's path in the file system's bytes (the ANSI code page on Windows), which the core
        # does not keep: replaced, not escaped, so that nothing written from it can fail on a surrogate
        output = json.loads(out.read_bytes().decode("utf-8", errors="replace"))
        check_output(output, duration_s)
    except FileNotFoundError:
        raise Fault("unreadable output: nemo-speech ended without writing it") from None
    except (OSError, ValueError) as e:
        raise Fault(f"unreadable output: {e}") from e
    return Result(output, seconds, _engine_ms(clients))


def _wait(process: subprocess.Popen, deadline: float, clients: dict) -> int | None:
    """The exit code, or None once `deadline` has passed. Samples the GPU engine time meanwhile."""
    while True:
        try:
            return process.wait(timeout=SAMPLE_S)
        except subprocess.TimeoutExpired:
            pass
        if proc.LINUX:
            _sample_drm(process.pid, clients)
        if time.monotonic() >= deadline:
            return None


def _json_error(text: str) -> str | None:
    """"type: message" of the error line nemo-speech's --json ends its stderr with, if it ends with one."""
    lines = [line for line in text.splitlines() if line.strip()]
    try:
        error = json.loads(lines[-1])["error"]
        return f"{error['type']}: {error['message']}"
    except (IndexError, ValueError, KeyError, TypeError):
        return None


def _exit_reason(code: int, binary: Path | None = None) -> str:
    # Linux's out-of-memory killer sends SIGKILL, and nemo-speech needs about 1.1 GiB per hour of audio
    memory = " (out of memory?)" if proc.LINUX and code == -signal.SIGKILL else ""
    return proc.exit_reason(code, binary, vulkan=True) + memory


def _number(x, kind=(int, float)) -> bool:
    return isinstance(x, kind) and not isinstance(x, bool)  # JSON's true would pass for 1


def check_output(output, duration_s: float) -> None:
    """Raises ValueError unless `output` is nemo-speech's JSON with turns inside the audio. No turn at all is valid:
    silence has no speaker."""
    segments = output.get("segments") if isinstance(output, dict) else None
    if not isinstance(segments, list):
        raise ValueError("no list of segments")
    for n, s in enumerate(segments):
        if not (isinstance(s, dict) and _number(s.get("start")) and _number(s.get("end"))
                and 0 <= s["start"] < s["end"] <= duration_s + 1
                and _number(s.get("speaker"), int) and s["speaker"] >= 1):
            raise ValueError(f"segment {n} is not a turn of the audio: {json.dumps(s)[:200]}")


_PROC = "/proc"


def _sample_drm(pid: int, clients: dict) -> None:
    """Records in `clients`, by (PCI address, DRM client id), the most GPU engine time (graphics and compute, in ns)
    seen so far in the fdinfo of `pid`'s open GPU files. A hint for the record, never a failure: whatever cannot be read
    is skipped."""
    try:
        fds = os.listdir(f"{_PROC}/{pid}/fdinfo")
    except OSError:
        return
    for fd in fds:
        try:
            with open(f"{_PROC}/{pid}/fdinfo/{fd}", encoding="utf-8", errors="replace") as f:
                info = {k: v.strip() for k, v in (line.split(":", 1) for line in f if ":" in line)}
            if "drm-pdev" not in info:
                continue
            ns = sum(int(info[k].split()[0]) for k in ("drm-engine-gfx", "drm-engine-compute") if k in info)
        except (OSError, ValueError, IndexError):
            continue
        # Each client's counters only grow, and a client's files (dup'ed descriptors) show the same ones: the most
        # seen, not a sum over files
        key = (info["drm-pdev"], info.get("drm-client-id", ""))
        clients[key] = max(clients.get(key, 0), ns)


def _engine_ms(clients: dict) -> dict:
    total = {}
    for (pdev, _), ns in clients.items():
        total[pdev] = total.get(pdev, 0) + ns
    return {pdev: round(ns / 1e6) for pdev, ns in total.items()}
