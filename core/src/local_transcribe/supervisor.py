"""Starts whisper-server on a device that works, and stops it.

Milestone 0 (PLAN.md 3.6) found three ways a GPU engine fails on a user's machine, and this module guards each:
- with nothing set, AMD's packaged Vulkan driver aborts on the first request while compiling ggml's
  cooperative-matrix shaders: the attempt on that driver turns those shaders off, and every GPU attempt sends a
  warm-up request before it is trusted;
- a wrong device, or no usable Vulkan device, falls back to the CPU without any error: the server's log must show
  the model loaded on the chosen device;
- the device order depends on the installed Vulkan layers: devices are picked by what the engine reports, not by a
  number decided in advance.
Attempts go down a ladder: each GPU the engine can reach (discrete first, driver needing no workaround first), then
the CPU."""
import io
import os
import re
import socket
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import requests

from local_transcribe import vulkan

HEALTH_TIMEOUT_S = 300  # loading large-v3 from a slow disk


@dataclass
class Attempt:
    description: str
    env: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    device: vulkan.Device | None = None  # None: CPU only


@dataclass
class Server:
    url: str
    attempt: Attempt
    process: subprocess.Popen
    log_path: Path
    backend: str  # "Vulkan0", "CPU", ... as the server's log names where the model went

    def log(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def alive(self) -> bool:
        return self.process.poll() is None

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class EngineError(RuntimeError):
    pass


def cpu_threads() -> int:
    # whisper-server defaults to 4; the physical cores are what helps, and os.cpu_count() counts logical ones
    return max(4, (os.cpu_count() or 8) // 2)


def ladder(server: Path, device: str = "auto") -> list[Attempt]:
    """The attempts for `device`: "auto" (the discrete GPUs, then the CPU), "cpu", or "gpu:N" (the N-th GPU of the
    list `local-transcribe devices` prints, and nothing else)."""
    cpu = Attempt("CPU", flags=["-ng", "-t", str(cpu_threads())])
    if device == "cpu":
        return [cpu]
    gpus = []
    for d in vulkan.candidates(server):
        env = dict(d.env)
        if d.amd_packaged_driver:
            env["GGML_VK_DISABLE_COOPMAT"] = "1"
        gpus.append(Attempt(f"{d.name} ({d.driver})", env, ["-dev", str(d.index)], d))
    if device.startswith("gpu:"):
        n = int(device[4:])
        if not 0 <= n < len(gpus):
            raise EngineError(f"no GPU number {n}: {len(gpus)} found")
        return [gpus[n]]
    # A small integrated GPU is slower than the CPU (Milestone 0: 2.5x against 3.8x real time), and larger ones are
    # unmeasured: by default only discrete GPUs are tried
    return [a for a in gpus if not a.device.integrated] + [cpu]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_MODEL_ON = re.compile(r"whisper_model_load: +(\S+?) total size")
_USING = re.compile(r"whisper_backend_init_gpu: using (\S+) backend")


def silence_wav(seconds: float = 1.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return buf.getvalue()


def warm_up(url: str, timeout: float = 600) -> None:
    """One request without VAD, so the encoder runs and the GPU compiles its pipelines: the request on which AMD's
    packaged driver aborts. Raises if the server does not answer."""
    r = requests.post(f"{url}/inference", files={"file": ("warmup.wav", silence_wav(), "audio/wav")},
                      data={"response_format": "json", "language": "en", "vad": "false"}, timeout=timeout)
    r.raise_for_status()


def start(server: Path, model: Path, vad_model: Path, dtw: str, attempt: Attempt, log_dir: Path) -> Server:
    """Starts the server for one attempt and checks it; raises EngineError, after stopping it, if it is not usable."""
    port = free_port()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "whisper-server.log"
    cmd = [str(server), "--host", "127.0.0.1", "--port", str(port), "--model", str(model), "--no-flash-attn",
           "--dtw", dtw, "--vad-model", str(vad_model), "--print-progress"] + attempt.flags
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"# {attempt.description}: {' '.join(cmd)}\n# env {attempt.env}\n")
        log.flush()
        process = subprocess.Popen(cmd, env=vulkan.clean_env(attempt.env), stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, creationflags=flags)
    srv = Server(f"http://127.0.0.1:{port}", attempt, process, log_path, backend="")
    try:
        deadline = time.monotonic() + HEALTH_TIMEOUT_S
        while True:
            if not srv.alive():
                raise EngineError(f"{attempt.description}: the server exited with code {process.returncode} while loading")
            try:
                if requests.get(f"{srv.url}/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            if time.monotonic() > deadline:
                raise EngineError(f"{attempt.description}: not ready after {HEALTH_TIMEOUT_S} s")
            time.sleep(0.25)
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
                raise EngineError(f"{attempt.description}: the first request failed ({e.__class__.__name__}); "
                                  f"server {'exited' if not srv.alive() else 'still running'}") from e
            if not srv.alive():
                raise EngineError(f"{attempt.description}: the server exited after its first request")
        return srv
    except BaseException:
        srv.stop()
        raise


def start_first_working(server: Path, model: Path, vad_model: Path, dtw: str, attempts: list[Attempt], log_dir: Path,
                        report=print) -> Server:
    """The first attempt of the ladder that starts, loads where it should and survives a first request."""
    errors = []
    for i, attempt in enumerate(attempts):
        report(f"starting whisper-server: {attempt.description}")
        try:
            return start(server, model, vad_model, dtw, attempt, log_dir / f"attempt{i}")
        except EngineError as e:
            report(f"  not usable: {e}")
            errors.append(str(e))
    raise EngineError("no device works:\n  " + "\n  ".join(errors))
