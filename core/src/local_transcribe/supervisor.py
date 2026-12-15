"""Starts whisper-server on a device that works, and stops it.

Milestone 0 (PLAN.md 3.6) found three ways a GPU engine fails on a user's machine, and this module guards each:
- with nothing set, AMD's packaged Vulkan driver aborts on Linux on the first request while compiling ggml's
  cooperative-matrix shaders, which it runs on Windows: a device on that driver that reports matrix cores is tried on
  Windows as it is, then with those shaders off, and elsewhere with them off only; every GPU attempt sends a warm-up
  request before it is trusted;
- a wrong device, or no usable Vulkan device, falls back to the CPU without any error: the server's log must show
  the model loaded on the chosen device;
- the device order depends on the installed Vulkan layers: devices are picked by what the engine reports, not by a
  number decided in advance.
Attempts go down a ladder: each GPU the engine can reach (discrete first, AMD's packaged driver after the others),
then the CPU."""
import io
import os
import re
import socket
import subprocess
import sys
import time
import wave
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import requests

from local_transcribe import http, proc, vulkan, whisper
from local_transcribe.proc import EngineError

HEALTH_TIMEOUT_S = 300  # loading large-v3 from a slow disk
PORT_TRIES = 3
ITS_LOG = "; its log: "  # in a recorded failure, before the path of the attempt's log, which is kept while it is named


@dataclass
class Attempt:
    """One way to run an engine. Engine-neutral: each engine turns it into its own flags (whisper.flags)."""
    description: str
    env: dict = field(default_factory=dict)
    device: vulkan.Device | None = None  # None: CPU only


@dataclass
class Server:
    url: str
    attempt: Attempt
    process: subprocess.Popen
    log_path: Path
    backend: str  # "Vulkan0", "CPU", ... as the server's log names where the model went
    # Where this process's lines begin: the log holds every port try of the attempt, and an earlier try's lines must
    # not count for this one
    log_start: int = 0

    def log(self) -> str:
        return self.log_path.read_bytes()[self.log_start:].decode("utf-8", errors="replace")

    def alive(self) -> bool:
        return self.process.poll() is None

    def exit_reason(self) -> str:
        return proc.exit_reason(self.process.returncode, self.process.args[0])

    def stop(self) -> None:
        # Not a longer wait: on SIGTERM whisper-server first finishes the request in flight, tens of seconds, for a
        # result nobody reads
        proc.stop(self.process)


# Outside Windows, AMD's packaged driver aborted with cooperative matrices on in every run since Milestone 0: trying
# them would cost every run that reaches such a GPU a model load and a crash, and record a failure in a project that
# worked
TRY_COOPMAT_ON = sys.platform == "win32"


def device_attempts(d: vulkan.Device) -> list[Attempt]:
    """The attempts on one GPU, in the order they are tried."""
    on = Attempt(f"{d.name} ({d.driver})", dict(d.env), d)
    if not d.coopmat_off_attempt:
        return [on]
    off = Attempt(f"{d.name} ({d.driver}), cooperative matrices off", {**d.env, "GGML_VK_DISABLE_COOPMAT": "1"}, d)
    return [on, off] if TRY_COOPMAT_ON else [off]


def gpu_attempts(binary: Path, report=None, *, lister) -> list[list[Attempt]]:
    """For every GPU the engine can reach, integrated ones included, in the order `--device gpu:N` counts them (the
    list `local-transcribe devices` prints): its attempts, in the order they are tried. `lister(binary, env)` is the
    engine's own listing (vulkan.list_devices for whisper-server); `report` hears of listings that failed."""
    return [device_attempts(d) for d in vulkan.candidates(binary, report, lister=lister)]


def ladder(binary: Path, device: str = "auto", report=None, *, lister, cpu_env: dict | None = None) -> list[Attempt]:
    """The attempts for `device`: "auto" (the discrete GPUs, then the CPU), "cpu", or "gpu:N" (the attempts of the
    N-th GPU of gpu_attempts(), and nothing else). `cpu_env` is what the CPU attempt sets (nemo.cpu_env())."""
    if not re.fullmatch(r"auto|cpu|gpu:\d+", device):
        raise EngineError(f"unknown device {device!r}: use auto, cpu or gpu:N")
    cpu = Attempt("CPU", dict(cpu_env or {}))
    if device == "cpu":
        return [cpu]
    gpus = gpu_attempts(binary, report, lister=lister)
    if device.startswith("gpu:"):
        n = int(device[4:])
        if n >= len(gpus):
            raise EngineError(f"no GPU number {n}: {len(gpus)} found")
        return gpus[n]
    # A small integrated GPU is slower than the CPU (Milestone 0: 2.5x against 3.8x real time), and larger ones are
    # unmeasured: by default only discrete GPUs are tried
    return [a for attempts in gpus if not attempts[0].device.integrated for a in attempts] + [cpu]


def gpu_keys(devices: list[vulkan.Device]) -> list[tuple[str, str, int]]:
    """(name, driver, nth) of each device of a vulkan.candidates() list, nth counting the devices of that name and
    driver before it: what tells one GPU from another across engines, whose own numbers differ."""
    nth, keys = Counter(), []
    for d in devices:
        keys.append((d.name, d.driver, nth[d.name, d.driver]))
        nth[d.name, d.driver] += 1
    return keys


def same_gpu(n: int, listed: list[vulkan.Device], other: list[vulkan.Device]) -> list[Attempt] | None:
    """The attempts on the GPU that is `listed[n]`, as the engine that listed `other` reaches it: whisper-server's
    `gpu:N` for nemo-speech, both lists from vulkan.candidates(). None when `other` does not list that GPU."""
    if n >= len(listed):
        raise EngineError(f"no GPU number {n}: {len(listed)} found")
    key, keys = gpu_keys(listed)[n], gpu_keys(other)
    return device_attempts(other[keys.index(key)]) if key in keys else None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_MODEL_ON = re.compile(r"whisper_model_load: +(\S+?) total size")
_USING = re.compile(r"whisper_backend_init_gpu: using (\S+) backend")
_LOADED = re.compile(r"whisper_init_state: compute buffer \(decode\)")  # its last line before it binds the port
_NO_BIND = "couldn't bind"


def silence_wav(seconds: float = 1.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return buf.getvalue()


def warm_up(url: str, timeout: float = 600) -> None:
    """One request with the transcription's own settings (beam search, one word per segment) but without VAD, so the
    encoder runs on the silence: the GPU compiles its pipelines and allocates what a real request needs. AMD's packaged
    driver on Linux aborts on this request, and a card short of memory fails here rather than minutes into a video.
    ggml compiles each pipeline when a graph first uses it, so a real request can still compile some this one does not
    use (the DTW pass over a segment's tokens, say): pipeline.transcription_step.Transcription moves on when a device
    fails then. Raises if the server does not answer."""
    r = http.LOCAL.post(f"{url}/inference", files={"file": ("warmup.wav", silence_wav(), "audio/wav")},
                        data={**whisper.TRANSCRIBE, "language": "en", "vad": "false"}, timeout=timeout)
    r.raise_for_status()


def start(server: Path, model: Path, vad_model: Path, dtw: str, attempt: Attempt, log_dir: Path) -> Server:
    """Starts the server for one attempt and checks it; raises EngineError, after stopping it, if it is not usable. A
    port another program takes while the model loads is not the device's fault: the attempt is made again on another
    port."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "whisper-server.log"
    log_path.write_bytes(b"")
    reason = ""
    for _ in range(PORT_TRIES):
        srv = _launch(server, model, vad_model, dtw, attempt, log_path)
        try:
            reason = _port_taken(srv) or _check(srv)
        except BaseException:
            srv.stop()
            raise
        if not reason:
            return srv
        srv.stop()
    raise EngineError(f"{attempt.description}: {reason}, {PORT_TRIES} times")


def _launch(server: Path, model: Path, vad_model: Path, dtw: str, attempt: Attempt, log_path: Path) -> Server:
    server, model, vad_model = (Path(os.path.abspath(p)) for p in (server, model, vad_model))
    # whisper-server.exe gets its arguments in the ANSI code page and decodes model paths as UTF-8, so a path with
    # any non-ASCII character (an accented user name under C:\Users) fails: started in the models folder, it gets bare
    # file names, and the folder reaches Windows in UTF-16
    if model.parent == vad_model.parent:
        model_arg, vad_arg = model.name, vad_model.name
    else:
        model_arg, vad_arg = str(model), str(vad_model)
    port = free_port()
    cmd = [str(server), "--host", "127.0.0.1", "--port", str(port), "--model", model_arg, "--no-flash-attn",
           "--dtw", dtw, "--vad-model", vad_arg, "--print-progress"] + whisper.flags(attempt)
    log_start = log_path.stat().st_size
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"# {attempt.description}: {' '.join(cmd)}\n# in {model.parent}\n# env {attempt.env}\n")
        log.flush()
        try:
            process = proc.popen(cmd, cwd=model.parent, env=vulkan.clean_env(attempt.env), stdout=log,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        except OSError as e:
            raise EngineError(f"{attempt.description}: cannot run {server}: {e.strerror or e}") from e
    return Server(f"http://127.0.0.1:{port}", attempt, process, log_path, backend="", log_start=log_start)


def _port_taken(srv: Server) -> str:
    """Waits until the server answers on its port. Returns why the port was not its own ("" when it is); raises
    EngineError if the server fails otherwise."""
    deadline = time.monotonic() + HEALTH_TIMEOUT_S
    while True:
        if not srv.alive():
            if _NO_BIND in srv.log():
                return "the port was taken while the model loaded"
            raise EngineError(f"{srv.attempt.description}: the server exited while loading "
                              f"({srv.exit_reason()})")
        try:
            if http.LOCAL.get(f"{srv.url}/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            pass
        if time.monotonic() > deadline:
            raise EngineError(f"{srv.attempt.description}: not ready after {HEALTH_TIMEOUT_S} s")
        time.sleep(0.25)
    # The server binds only once its model and state are loaded: an answer before its log says so came from another
    # program. The model's 'total size' line comes too early for this, before the weights are read.
    if not _LOADED.search(srv.log()):
        return "another program answered on the port"
    return ""


def _check(srv: Server) -> str:
    """Checks where the model went and, on a GPU, the first request. Returns "" when usable, or why the port was not
    the server's own; raises EngineError otherwise."""
    attempt = srv.attempt
    text = srv.log()
    m = _MODEL_ON.search(text)
    srv.backend = m[1] if m else "unknown"
    if attempt.device is not None:
        using = _USING.search(text)
        expected = f"Vulkan{attempt.device.index}"
        if srv.backend != expected or (using and using[1] != expected):
            raise EngineError(f"{attempt.description}: the model went to {srv.backend}, not {expected} "
                              "(the engine fell back without an error)")
        try:
            warm_up(srv.url)
        except requests.RequestException as e:
            try:
                # A dying server drops the connection before it can be reaped: unwaited, it reads as still running
                srv.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            state = f"exited ({srv.exit_reason()})" if not srv.alive() else "still running"
            raise EngineError(f"{attempt.description}: the first request failed ({e.__class__.__name__}); "
                              f"server {state}") from e
    if not srv.alive():
        if _NO_BIND in srv.log():
            return "the port was taken while the model loaded"
        raise EngineError(f"{attempt.description}: the server exited "
                          f"({srv.exit_reason()}) after "
                          + ("its first request" if attempt.device is not None else "starting"))
    return ""


def new_log_dir(log_dir: Path) -> Path:
    # Numbered after the folders already there: numbering from 0 on each call would let the CPU fallback overwrite the
    # log of the GPU attempt that failed
    log_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    while True:
        folder = log_dir / f"attempt{n}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            n += 1


def start_first_working(server: Path, model: Path, vad_model: Path, dtw: str, attempts: list[Attempt], log_dir: Path,
                        report=print) -> Server:
    """The first attempt of the ladder that starts, loads where it should and survives a first request. Each attempt
    logs into a new attemptN folder of `log_dir`."""
    errors = []
    for attempt in attempts:
        report(f"starting whisper-server: {attempt.description}")
        try:
            srv = start(server, model, vad_model, dtw, attempt, new_log_dir(log_dir))
        except EngineError as e:
            report(f"  not usable: {e}")
            errors.append(str(e))
            continue
        if getattr(srv.process, "tied_to_core", True) is False:
            report("  warning: Windows did not put whisper-server in this process's job: it would outlive a killed "
                   "local-transcribe")
        return srv
    raise EngineError("no device works:\n  " + "\n  ".join(errors))
