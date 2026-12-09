"""The command line: its options, the messages and exit codes of a failed or stopped run, a file dropped on the
executable, and `devices`."""
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import fake_whisper_server
from local_transcribe import cli, pipeline, proc, supervisor
from test_pipeline import run  # noqa: F401  the fixture

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def stub(monkeypatch, tmp_path):
    """cli.main with transcribe_video replaced by `stub.body(progress)`; records its arguments."""
    server = tmp_path / "whisper-server"
    server.touch()
    monkeypatch.setenv("LT_WHISPER_SERVER", str(server))
    s = SimpleNamespace(calls=[], body=lambda progress: None)

    def transcribe_video(source, out, server_bin, models_dir, model, language, device, report, progress, redo):
        s.calls.append(SimpleNamespace(source=source, out=out, model=model, language=language, device=device,
                                       redo=redo))
        s.body(progress)
        return Path("x.srt")
    monkeypatch.setattr(pipeline, "transcribe_video", transcribe_video)
    return s


@pytest.mark.parametrize("option, message", [
    (["--device", "gpu0"], "argument --device: 'gpu0': use auto, cpu or gpu:N"),
    (["--device", "gpu:x"], "argument --device: 'gpu:x'"),
    (["--model", "large-v3-turb"], "argument --model: invalid choice: 'large-v3-turb'"),
    (["--model", "silero-v6.2.0"], "argument --model: invalid choice: 'silero-v6.2.0'"),
])
def test_bad_options_are_usage_errors(stub, capsys, option, message):
    with pytest.raises(SystemExit) as e:
        cli.main(["transcribe", "talk.mp3", *option])
    assert e.value.code == 2 and message in capsys.readouterr().err and not stub.calls


def test_every_whisper_model_and_device_form_is_accepted(stub):
    for model in pipeline.whisper_models():
        for device in ("auto", "cpu", "gpu:0", "gpu:12"):
            assert cli.main(["transcribe", "talk.mp3", "--model", model, "--device", device]) == 0
            assert (stub.calls[-1].model, stub.calls[-1].device) == (model, device)


def test_without_o_the_pipeline_picks_the_folder(stub):
    cli.main(["transcribe", "talk.mp3"])
    assert stub.calls[-1].out is None


def test_redo_is_off_unless_asked_and_its_help_says_what_it_replaces_on_the_cpu(stub, capsys, monkeypatch):
    cli.main(["transcribe", "talk.mp3"])
    cli.main(["transcribe", "talk.mp3", "--redo"])
    assert [c.redo for c in stub.calls] == [False, True]
    monkeypatch.setenv("COLUMNS", "1000")  # argparse wraps the help at the terminal's width, across the phrase
    with pytest.raises(SystemExit):
        cli.main(["transcribe", "--help"])
    assert ("(on the CPU with --model auto, also one of the GPU model, then replaced by the CPU model's)"
            in capsys.readouterr().out)


@pytest.mark.parametrize("error", [PermissionError(13, "Permission denied", "/media/dvd/talk.mp3.transcript"),
                                   OSError(28, "No space left on device"), RuntimeError("no device works")])
def test_errors_end_the_progress_line_and_exit_1(stub, capsys, error):
    def body(progress):
        progress("transcribing", 10)
        raise error
    stub.body = body
    assert cli.main(["transcribe", "talk.mp3"]) == 1
    assert capsys.readouterr().err == f"\rtranscribing: 10%\nerror: {error}\n"


def test_ctrl_c_is_cancelled_with_130(stub, capsys):
    def body(progress):
        progress("transcribing", 5)
        raise KeyboardInterrupt
    stub.body = body
    try:
        code = cli.main(["transcribe", "talk.mp3"])
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C left main as a traceback")
    assert code == 130
    assert capsys.readouterr().err == "\rtranscribing: 5%\ncancelled\n"


def test_a_file_alone_is_transcribed(stub, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(supervisor, "gpu_attempts", lambda server, report=None, *, lister: [])
    Path("devices").touch()
    video = FIXTURES / "jfk.mp3"
    assert cli.main([str(video)]) == 0 and stub.calls[-1].source == video
    assert cli.main(["devices"]) == 0 and len(stub.calls) == 1  # a command wins over a file of that name
    with pytest.raises(SystemExit):
        cli.main([str(tmp_path / "missing.mp4")])


def test_error_dialogs_are_turned_off_first(stub, monkeypatch):
    calls = []
    monkeypatch.setattr(proc, "suppress_error_dialogs", lambda: calls.append(len(stub.calls)))
    cli.main(["transcribe", "talk.mp3"])
    assert calls == [0]


@pytest.mark.parametrize("processes, pauses", [(1, True), (2, False)])
def test_a_console_of_its_own_waits_for_enter(stub, monkeypatch, processes, pauses):
    class Kernel32:
        def GetConsoleProcessList(self, ids, size):
            return processes
    monkeypatch.setattr(proc, "suppress_error_dialogs", lambda: None)
    monkeypatch.setattr(proc, "WINDOWS", True)
    monkeypatch.setattr(ctypes, "WinDLL", lambda name: Kernel32(), raising=False)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt="": prompts.append(prompt) or "")
    assert cli.main([str(FIXTURES / "jfk.mp3")]) == 0
    with pytest.raises(SystemExit):
        cli.main([])  # a usage error must stay readable too
    assert len(prompts) == (2 if pauses else 0)


@pytest.mark.skipif(sys.platform == "win32", reason="no SIGHUP")
def test_signal_handlers_are_restored_after_a_run(stub):
    def callers_own(signum, frame):
        pass
    signals = (signal.SIGTERM, signal.SIGHUP)
    saved = {s: signal.signal(s, callers_own) for s in signals}
    try:
        seen = {}
        stub.body = lambda progress: seen.update({s: signal.getsignal(s) for s in signals})
        cli.main(["transcribe", "talk.mp3"])
        assert all(seen[s] is cli._on_signal for s in signals)
        assert all(signal.getsignal(s) is callers_own for s in signals)
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)


@pytest.mark.skipif(sys.platform == "win32", reason="no SIGHUP")
def test_a_signal_ignored_by_the_caller_stays_ignored(stub):
    """`nohup local-transcribe ...` over SSH: the hangup at logout must not end the run."""
    saved = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        stub.body = lambda progress: os.kill(os.getpid(), signal.SIGHUP)
        assert cli.main(["transcribe", "talk.mp3"]) == 0
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, saved)


def test_devices_lists_every_gpu_as_gpu_n_counts_them(tmp_path, monkeypatch, capsys):
    if sys.platform == "win32":
        pytest.skip("the fake server is started through its shebang")
    server = fake_whisper_server.executable(tmp_path)
    monkeypatch.setenv("FAKE_WHISPER_GPUS", "Fake iGPU,radv,integrated;Fake GPU B,AMD proprietary driver,coopmat;"
                                            "Fake GPU C,AMD proprietary driver")
    monkeypatch.setattr("local_transcribe.vulkan.other_driver_envs", lambda: [])
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", True)  # Windows
    assert cli.main(["devices", "--whisper-server", str(server)]) == 0
    # Without matrix cores, AMD's driver never builds the shaders that crash it on Linux
    assert capsys.readouterr().out.splitlines() == [
        "gpu:0  Fake GPU B (AMD proprietary driver), discrete, tried with cooperative matrices on, then off if that "
        "fails",
        "gpu:1  Fake GPU C (AMD proprietary driver), discrete",
        "gpu:2  Fake iGPU (radv), integrated: used only with --device gpu:2"]
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", False)
    cli.main(["devices", "--whisper-server", str(server)])
    assert capsys.readouterr().out.splitlines()[0] == (
        "gpu:0  Fake GPU B (AMD proprietary driver), discrete, cooperative matrices off")
    monkeypatch.setenv("FAKE_WHISPER_GPUS", "Fake iGPU,radv,integrated")
    cli.main(["devices", "--whisper-server", str(server)])
    assert capsys.readouterr().out.splitlines()[-1] == "no discrete GPU: by default transcription runs on the CPU"


def test_transcribe_end_to_end(run, capsys):
    code = cli.main(["transcribe", str(run.source), "--whisper-server", str(run.server), "--models-dir",
                     str(run.tmp / "models")])
    err = capsys.readouterr().err
    assert code == 0, err
    assert "\rtranscribing: 100%\n" in err and "\rdownloading large-v3: 100%\n" in err
    assert (run.source.parent / "talk.mp3.transcript/talk.srt").is_file()


CHILD = """
import sys
from pathlib import Path
from local_transcribe import cli, models, vulkan

def ensure(name, folder, on_progress=None, entry=None, on_wait=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / models.manifest()[name]["file"]
    path.touch()
    return path

models.ensure = ensure
vulkan.other_driver_envs = lambda: []
sys.exit(cli.main(sys.argv[1:]))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="POSIX signals, and the fake's shebang")
# Not signal.SIGHUP: Windows has none, and the AttributeError at import would stop pytest before any test of any file
@pytest.mark.parametrize("sig", [getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)])
def test_a_polite_kill_stops_the_engine_on_the_way_out(run, monkeypatch, sig):
    r = run
    monkeypatch.setenv("FAKE_WHISPER_FAULTS", "gpu0=stall")
    core = subprocess.Popen([sys.executable, "-c", CHILD, "transcribe", str(r.source), "--whisper-server",
                             str(r.server), "--models-dir", str(r.tmp / "models")],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 30
        while not any(x["request"] == "transcribe" for x in r.records("request")):
            assert time.monotonic() < deadline and core.poll() is None, core.stderr.read()
            time.sleep(0.05)
        core.send_signal(sig)
        assert core.wait(timeout=20) == 128 + sig
    finally:
        core.kill()
        core.wait()
    # Stopped by Server.stop(), not killed with the core
    (started,) = r.records("started")
    assert r.records("terminated") == [{"terminated": "gpu0", "pid": started["pid"]}]
