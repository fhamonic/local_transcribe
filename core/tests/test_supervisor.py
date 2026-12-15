"""The supervisor against a stand-in for whisper-server: a script that logs and serves as the real one does, driven
through its attempt's environment."""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_vulkan
from local_transcribe import http, proc, supervisor, vulkan, whisper

FAKE = r'''
import json, os, re, signal, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
record = os.environ.get("FAKE_RECORD")


def note(entry):
    if record:
        with open(record, "a") as f:
            f.write(json.dumps(entry) + "\n")


note({"argv": sys.argv, "cwd": os.getcwd(), "pid": os.getpid()})
if os.environ.get("FAKE_IGNORE_TERM"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if os.environ.get("FAKE_EXIT"):
    sys.exit(int(os.environ["FAKE_EXIT"]))
backend = os.environ.get("FAKE_BACKEND", "CPU")
print(f"whisper_model_load: {backend} total size =   874.00 MB", file=sys.stderr, flush=True)
time.sleep(float(os.environ.get("FAKE_LOAD_S", "0")))  # reading the weights
if backend != "CPU":
    print(f"whisper_backend_init_gpu: using {backend} backend", file=sys.stderr, flush=True)
print("whisper_init_state: compute buffer (decode) =  136.12 MB", file=sys.stderr, flush=True)
time.sleep(float(os.environ.get("FAKE_AFTER_LOAD_S", "0")))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.reply(b'{"status":"ok"}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        note({"fields": {k.decode(): v.decode() for k, v in re.findall(rb'name="(\w+)"\r\n\r\n([^\r]*)\r\n', body)}})
        self.reply(b'{"text":"","segments":[]}')

    def reply(self, data):
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


try:
    httpd = HTTPServer(("127.0.0.1", port), Handler)
except OSError:
    print(f"couldn't bind to server socket: hostname=127.0.0.1 port={port}", file=sys.stderr, flush=True)
    sys.exit(1)
httpd.serve_forever()
'''

GPU = vulkan.Device(0, "Radeon RX 7900 GRE (RADV GFX1100)", "radv", False, "none")


@pytest.fixture
def fake_paths(tmp_path):
    """(server, model, vad model, record file); the models share a folder, as models.ensure() puts them. Nothing is
    written at the server's path."""
    server, models = tmp_path / "bin/whisper-server", tmp_path / "models"
    server.parent.mkdir()
    models.mkdir()
    return server, models / "m.bin", models / "v.bin", tmp_path / "record.jsonl"


@pytest.fixture
def fake(fake_paths):
    """fake_paths with the stand-in written at the server's path."""
    if sys.platform == "win32":
        pytest.skip("the stand-in server is a script run by its shebang")
    fake_paths[0].write_text(f"#!{sys.executable}\n{FAKE}")
    fake_paths[0].chmod(0o755)
    return fake_paths


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def attempt(fake, description="CPU", device=None, **env) -> supervisor.Attempt:
    return supervisor.Attempt(description, {"FAKE_RECORD": str(fake[3]), **env}, device)


def start(fake, a, log_dir) -> supervisor.Server:
    return supervisor.start(fake[0], fake[1], fake[2], "large.v3.turbo", a, log_dir)


def gone(pid: int, within: float = 5) -> bool:
    deadline = time.monotonic() + within
    while True:
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except FileNotFoundError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def test_the_server_runs_in_the_models_folder_with_bare_model_names(fake, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server, model, vad, record = fake
    srv = supervisor.start(Path("bin/whisper-server"), model, vad, "large.v3.turbo", attempt(fake), tmp_path / "logs")
    try:
        assert srv.backend == "CPU"
        started = records(record)[0]
        argv = started["argv"]
        assert started["cwd"] == str(model.parent)
        assert argv[argv.index("--model") + 1] == "m.bin" and argv[argv.index("--vad-model") + 1] == "v.bin"
    finally:
        srv.stop()


def test_models_in_different_folders_are_passed_whole(fake, tmp_path):
    server, model, _, record = fake
    vad = tmp_path / "elsewhere/v.bin"
    srv = supervisor.start(server, model, vad, "large.v3.turbo", attempt(fake), tmp_path / "logs")
    srv.stop()
    argv = records(record)[0]["argv"]
    assert argv[argv.index("--model") + 1] == str(model) and argv[argv.index("--vad-model") + 1] == str(vad)


def test_a_gpu_warm_up_is_a_transcription_request_without_vad(fake, tmp_path):
    srv = start(fake, attempt(fake, "GPU", GPU, FAKE_BACKEND="Vulkan0"), tmp_path / "logs")
    srv.stop()
    assert srv.backend == "Vulkan0"
    fields = [r["fields"] for r in records(fake[3]) if "fields" in r]
    assert fields == [{**whisper.TRANSCRIBE, "language": "en", "vad": "false"}]


def test_a_model_on_another_device_is_refused(fake, tmp_path):
    with pytest.raises(supervisor.EngineError, match="fell back"):
        start(fake, attempt(fake, "GPU", GPU, FAKE_BACKEND="CPU"), tmp_path / "logs")


def test_the_engine_is_reached_without_the_system_proxy(fake, tmp_path, monkeypatch):
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setattr(supervisor, "HEALTH_TIMEOUT_S", 5)
    srv = start(fake, attempt(fake, "GPU", GPU, FAKE_BACKEND="Vulkan0"), tmp_path / "logs")
    srv.stop()
    assert any("fields" in r for r in records(fake[3]))


def taken_first(monkeypatch, port: int):
    ports = iter([port])
    real = supervisor.free_port
    monkeypatch.setattr(supervisor, "free_port", lambda: next(ports, None) or real())


def test_a_port_taken_while_the_model_loads_is_retried_on_another(fake, tmp_path, monkeypatch):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        taken_first(monkeypatch, taken)
        srv = start(fake, attempt(fake), tmp_path / "logs")
        try:
            assert srv.alive() and not srv.url.endswith(f":{taken}")
            log = srv.log_path.read_text()
            assert log.count("# CPU:") == 2 and "couldn't bind" in log and "couldn't bind" not in srv.log()
        finally:
            srv.stop()


class Impostor(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


def test_another_program_answering_on_the_port_is_not_taken_for_the_server(fake, tmp_path, monkeypatch):
    log = tmp_path / "logs/whisper-server.log"

    class Late(Impostor):
        def do_GET(self):
            # Answers once the stand-in has started loading its model, which it reads for a second before it binds
            while "whisper_model_load" not in log.read_text():
                time.sleep(0.02)
            super().do_GET()

    impostor = HTTPServer(("127.0.0.1", 0), Late)
    threading.Thread(target=impostor.serve_forever, daemon=True).start()
    try:
        taken_first(monkeypatch, impostor.server_address[1])
        srv = start(fake, attempt(fake, FAKE_LOAD_S="1"), tmp_path / "logs")
        try:
            assert not srv.url.endswith(f":{impostor.server_address[1]}")
            assert srv.alive() and srv.log_path.read_text().count("# CPU:") == 2
        finally:
            srv.stop()
    finally:
        impostor.shutdown()
        impostor.server_close()


def test_a_cpu_server_that_dies_right_after_answering_is_refused(fake, tmp_path, monkeypatch):
    launched = []
    real_popen = proc.popen
    monkeypatch.setattr(proc, "popen", lambda *a, **k: launched.append(real_popen(*a, **k)) or launched[-1])

    def health(url, timeout):
        # Answers for the loaded server, then makes it die before start() looks again
        while "compute buffer (decode)" not in (tmp_path / "logs/whisper-server.log").read_text():
            time.sleep(0.02)
        launched[-1].kill()
        launched[-1].wait()
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(http.LOCAL, "get", health)
    with pytest.raises(supervisor.EngineError, match="exited .* after starting"):
        start(fake, attempt(fake, FAKE_AFTER_LOAD_S="30"), tmp_path / "logs")


def test_an_exit_while_loading_names_the_code(fake, tmp_path):
    with pytest.raises(supervisor.EngineError, match=r"exited while loading \(exit code 3\)"):
        start(fake, attempt(fake, FAKE_EXIT="3"), tmp_path / "logs")


def test_a_server_that_cannot_be_run_is_an_engine_error(fake, tmp_path):
    fake[0].chmod(0o644)
    with pytest.raises(supervisor.EngineError, match="cannot run"):
        start(fake, attempt(fake), tmp_path / "logs")


def test_each_attempt_logs_to_its_own_folder_across_calls(fake, tmp_path):
    logs = tmp_path / "logs"
    attempts = [attempt(fake, "first", FAKE_EXIT="3"), attempt(fake, "second")]
    first = supervisor.start_first_working(fake[0], fake[1], fake[2], "large.v3.turbo", attempts, logs, lambda m: None)
    first.stop()
    # The pipeline's second group (the CPU after the GPUs) uses the same folder
    second = supervisor.start_first_working(fake[0], fake[1], fake[2], "large.v3.turbo", [attempt(fake, "third")],
                                            logs, lambda m: None)
    second.stop()
    assert [(p.parent.name, p.read_text().splitlines()[0].split(":")[0]) for p in sorted(logs.glob("*/*.log"))] == [
        ("attempt0", "# first"), ("attempt1", "# second"), ("attempt2", "# third")]
    assert second.log_path.parent.name == "attempt2"


def test_stop_does_not_wait_for_the_request_in_flight(fake, tmp_path):
    srv = start(fake, attempt(fake, FAKE_IGNORE_TERM="1"), tmp_path / "logs")
    t = time.monotonic()
    srv.stop()
    assert not srv.alive() and time.monotonic() - t < 5


class Hung:
    """A process that never ends on its own, and a wait() that a second Ctrl+C interrupts."""
    def __init__(self):
        self.killed = False

    def poll(self):
        return -9 if self.killed else None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        if not self.killed:
            raise KeyboardInterrupt
        return -9

    def kill(self):
        self.killed = True


def test_a_second_ctrl_c_during_stop_still_kills_the_server():
    hung = Hung()
    srv = supervisor.Server("http://127.0.0.1:1", supervisor.Attempt("CPU"), hung, Path("x.log"), "CPU")
    with pytest.raises(KeyboardInterrupt):
        srv.stop()
    assert hung.killed


PARENT = """
import sys, time
from pathlib import Path
from local_transcribe import supervisor
server, model, vad, record, logs = map(Path, sys.argv[1:])
cpu = supervisor.Attempt("CPU", {"FAKE_RECORD": str(record)})
srv = supervisor.start(server, model, vad, "large.v3.turbo", cpu, logs)
print(srv.process.pid, flush=True)
time.sleep(60)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux's")
def test_the_server_dies_with_a_killed_core(fake, tmp_path):
    core = subprocess.Popen([sys.executable, "-c", PARENT, *map(str, fake), str(tmp_path / "logs")],
                            stdout=subprocess.PIPE, text=True)
    pid = None
    try:
        pid = int(core.stdout.readline())
        assert not gone(pid, within=0.2)
    finally:
        core.kill()
        core.wait()
    try:
        assert gone(pid)
    finally:
        if pid is not None and not gone(pid, within=0):  # a regression must not leave a server behind
            os.kill(pid, signal.SIGKILL)


def test_every_child_gets_no_window_and_utf8(fake_paths, tmp_path, monkeypatch):
    # fake_paths, not fake: Popen is replaced, nothing runs, and the stand-in's shebang would skip this on Windows
    fake = fake_paths
    calls = []

    class Recorded(Exception):
        pass

    def spy(cmd, **kwargs):
        calls.append((Path(cmd[0]).name, kwargs))
        raise Recorded

    monkeypatch.setattr(proc, "NO_WINDOW", 0x08000000)
    monkeypatch.setattr(subprocess, "Popen", spy)
    tools = tmp_path / "ffmpeg"
    tools.mkdir()
    for name in ("ffmpeg", "ffprobe"):
        (tools / name).write_text("")
    monkeypatch.setenv("LT_FFMPEG_DIR", str(tools))
    from local_transcribe import media
    for call in (lambda: media.probe(tmp_path / "a.mp4"),
                 lambda: media.extract_wav(tmp_path / "a.mp4", tmp_path / "a.wav"),
                 lambda: vulkan.list_devices(fake[0]), lambda: start(fake, attempt(fake), tmp_path / "logs")):
        with pytest.raises(Recorded):
            call()
    assert [name for name, _ in calls] == ["ffprobe", "ffmpeg", "whisper-server", "whisper-server"]
    assert all(kw["creationflags"] == 0x08000000 for _, kw in calls)
    assert [(kw.get("encoding"), kw.get("errors")) for _, kw in calls[:3]] == [("utf-8", "replace")] * 3
    assert calls[2][1]["cwd"] == fake[0].parent and calls[3][1]["cwd"] == fake[1].parent
    if sys.platform.startswith("linux"):
        assert calls[1][1]["preexec_fn"] and calls[3][1]["preexec_fn"]


def test_exit_reasons():
    assert proc.exit_reason(3) == "exit code 3"
    assert proc.exit_reason(0xC0000135).startswith("exit code 0xC0000135: a DLL it needs is missing")
    assert proc.exit_reason(0xC0000139).startswith("exit code 0xC0000139: a DLL it needs is too old")
    assert proc.exit_reason(0xC0000005) == "exit code 0xC0000005"
    assert proc.exit_reason(-signal.SIGABRT) == "killed by SIGABRT"


@pytest.mark.parametrize("tied, warned", [(False, True), (True, False), (None, False)])
def test_a_server_outside_the_cores_job_is_reported(monkeypatch, tmp_path, tied, warned):
    process = SimpleNamespace() if tied is None else SimpleNamespace(tied_to_core=tied)  # None: not Windows
    monkeypatch.setattr(supervisor, "start", lambda *a, **k: SimpleNamespace(process=process))
    told = []
    supervisor.start_first_working(Path("s"), Path("m"), Path("v"), "large.v3", [supervisor.Attempt("CPU")],
                                   tmp_path, report=told.append)
    assert any("would outlive a killed local-transcribe" in m for m in told) == warned


def test_the_cpu_attempt_gets_the_engines_own_environment(monkeypatch):
    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [])
    hidden = {"VK_ICD_FILENAMES": "none.json", "VK_DRIVER_FILES": "none.json"}

    def lister(binary, env):
        return vulkan.parse_devices(test_vulkan.RADV, env)
    for device in ("auto", "cpu"):
        cpu = supervisor.ladder(Path("x"), device, lister=lister, cpu_env=hidden)[-1]
        assert cpu == supervisor.Attempt("CPU", hidden)
        # whisper-server's, by default
        assert supervisor.ladder(Path("x"), device, lister=lister)[-1] == supervisor.Attempt("CPU")
    # A copy: an attempt that changes its environment must not change the next ladder's
    assert supervisor.ladder(Path("x"), "cpu", lister=lister, cpu_env=hidden)[0].env is not hidden


def devices(*entries: tuple[str, str]) -> list[vulkan.Device]:
    return [vulkan.Device(n, name, driver, False, "none") for n, (name, driver) in enumerate(entries)]


GRE, RTX = "Radeon RX 7900 GRE", "NVIDIA GeForce RTX 3090"


def test_another_engine_reaches_whisper_servers_gpu_n_by_name_driver_and_rank():
    """nemo-speech counts its GPUs in its own order: gpu:N, as `devices` lists whisper-server's, is matched by name,
    driver and how many of that name and driver come before it."""
    whisper = devices((GRE, "radv"), (GRE, "AMD proprietary driver"), (RTX, "NVIDIA"), (RTX, "NVIDIA"))
    nemo = devices((RTX, "NVIDIA"), (GRE, "AMD proprietary driver"), (RTX, "NVIDIA"))
    assert supervisor.gpu_keys(whisper) == [(GRE, "radv", 0), (GRE, "AMD proprietary driver", 0), (RTX, "NVIDIA", 0),
                                            (RTX, "NVIDIA", 1)]
    assert [a.device for a in supervisor.same_gpu(1, whisper, nemo)] == [nemo[1]]
    # Twin cards: the first is the other engine's first, the second its second
    assert [a.device.index for a in supervisor.same_gpu(2, whisper, nemo)] == [0]
    assert [a.device.index for a in supervisor.same_gpu(3, whisper, nemo)] == [2]
    # Not listed by the other engine: no attempt, and the caller says so
    assert supervisor.same_gpu(0, whisper, nemo) is None
    assert supervisor.same_gpu(3, whisper, nemo[:2]) is None
    with pytest.raises(supervisor.EngineError, match="no GPU number 4: 4 found"):
        supervisor.same_gpu(4, whisper, nemo)


def test_the_same_gpu_gets_the_other_engines_own_attempts(monkeypatch):
    whisper = devices((GRE, "AMD proprietary driver"))
    nemo = [vulkan.Device(3, GRE, "AMD proprietary driver", False, "KHR_coopmat", {"VK_ICD_FILENAMES": "amd.json"})]
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", False)
    (off,) = supervisor.same_gpu(0, whisper, nemo)
    assert off.device.index == 3 and off.env == {"VK_ICD_FILENAMES": "amd.json", "GGML_VK_DISABLE_COOPMAT": "1"}
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", True)
    assert [a.env for a in supervisor.same_gpu(0, whisper, nemo)] == [
        {"VK_ICD_FILENAMES": "amd.json"}, {"VK_ICD_FILENAMES": "amd.json", "GGML_VK_DISABLE_COOPMAT": "1"}]
