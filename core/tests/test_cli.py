"""The command line: its options, the messages and exit codes of a failed or stopped run, a file dropped on the
executable, and `devices`."""
import ctypes
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import fake_nemo_speech
import fake_whisper_server
from conftest import make_bundle
from local_transcribe import (__version__, cli, diarize, nemo, pipeline, proc, profiles, settings, startup, supervisor,
                              vcruntime, voiceprint)
from test_pipeline import (M1_SENTENCES, M1_SRT, M1_TEXT, SPEAKERS_SRT, SPEAKERS_TEXT, run,  # noqa: F401
                           stand_in_embedder)  # run: the fixture

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def stub(monkeypatch, tmp_path):
    """cli.main with transcribe_video replaced by `stub.body(progress)`; records its arguments. nemo-speech is not
    installed."""
    server = tmp_path / "whisper-server"
    server.touch()
    monkeypatch.setenv("LT_WHISPER_SERVER", str(server))
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("LT_NEMO_SPEECH", raising=False)
    s = SimpleNamespace(calls=[], body=lambda progress: None)

    def transcribe_video(source, out, server_bin, models_dir, model, language, device, report, progress, redo,
                         nemo_bin, speakers, prompt, profile):
        s.calls.append(SimpleNamespace(source=source, out=out, model=model, language=language, device=device,
                                       redo=redo, nemo_bin=nemo_bin, speakers=speakers, prompt=prompt,
                                       profile=profile))
        s.body(progress)
        return Path("x.srt")
    monkeypatch.setattr(pipeline, "transcribe_video", transcribe_video)
    return s


@pytest.mark.parametrize("option, message", [
    (["--device", "gpu0"], "argument --device: 'gpu0': use auto, cpu or gpu:N"),
    (["--device", "gpu:x"], "argument --device: 'gpu:x'"),
    (["--model", "large-v3-turb"], "argument --model: invalid choice: 'large-v3-turb'"),
    (["--model", "silero-v6.2.0"], "argument --model: invalid choice: 'silero-v6.2.0'"),
    (["--profile", "podcast", "--no-profile"], "argument --no-profile: not allowed with argument --profile"),
    (["--profile="], "argument --profile: a profile's name is wanted"),
    (["--profile", " "], "argument --profile: a profile's name is wanted"),
])
def test_bad_options_are_usage_errors(stub, capsys, option, message):
    with pytest.raises(SystemExit) as e:
        cli.main(["transcribe", "talk.mp3", *option])
    assert e.value.code == 2 and message in capsys.readouterr().err and not stub.calls


def events(capsys) -> list[dict]:
    """The events of a run with --events jsonl, which writes nothing else, and nothing but ASCII."""
    out, err = capsys.readouterr()
    assert err == "" and out.isascii()
    return [json.loads(line) for line in out.splitlines()]


def test_events_give_each_message_the_progress_and_the_result_as_a_json_object_a_line(stub, monkeypatch, capsys):
    folder = Path("videos/talk.mp3.transcript")

    def transcribe_video(source, out, server_bin, models_dir, model, language, device, report, progress, **options):
        report("extracting the audio")
        report("warning: Whisper hears french (0.61) in the audio")
        progress("transcribing", 12.345)
        report("named by voice: A Trellum \u00c9zquiv (0.71), B \u65e5\u672c (0.66)")
        return folder / "talk.srt"
    monkeypatch.setattr(pipeline, "transcribe_video", transcribe_video)
    assert cli.main(["transcribe", "talk.mp3", "--events", "jsonl"]) == 0
    assert events(capsys) == [
        {"event": "message", "text": "extracting the audio"},
        {"event": "warning", "text": "Whisper hears french (0.61) in the audio"},
        {"event": "progress", "what": "transcribing", "percent": 12.3},
        {"event": "message", "text": "named by voice: A Trellum \u00c9zquiv (0.71), B \u65e5\u672c (0.66)"},
        {"event": "done", "project": str(folder), "subtitles": str(folder / "talk.srt")}]


@pytest.mark.parametrize("raised, code, event", [
    (ValueError("talk.mp3 has no audio stream"), 1, {"event": "error", "text": "talk.mp3 has no audio stream"}),
    (KeyboardInterrupt(), 130, {"event": "cancelled"}),
])
def test_events_give_an_error_and_a_stop_as_an_event_with_the_exit_code_of_each(stub, capsys, raised, code, event):
    def body(progress):
        raise raised
    stub.body = body
    assert cli.main(["transcribe", "talk.mp3", "--events", "jsonl"]) == code
    assert events(capsys) == [event]


def test_only_a_run_on_a_console_of_its_own_and_without_events_waits_for_enter(stub, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(startup, "own_console", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt))
    assert cli.main(["transcribe", "talk.mp3"]) == 0 and asked == ["Press Enter to close this window."]
    assert cli.main(["transcribe", "talk.mp3", "--events", "jsonl"]) == 0 and len(asked) == 1
    assert events(capsys) == [{"event": "done", "project": ".", "subtitles": "x.srt"}]


def test_a_double_click_shows_what_to_do(stub, capsys):
    assert cli.main([]) == 2
    err = capsys.readouterr().err
    assert "usage: local-transcribe" in err and not stub.calls
    # No command to type: in a bundle the program is not on the PATH
    assert err.splitlines()[-1] == "Drop a video on this program, or start it in a terminal with a video's path."


def test_version_names_the_core_and_the_python_that_runs_it(monkeypatch, capsys):
    monkeypatch.setattr(vcruntime, "system32", lambda: None)
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    lines = capsys.readouterr().out.splitlines()
    assert e.value.code == 0 and lines[0] == f"local-transcribe {__version__}"
    assert lines[1].startswith(f"Python {sys.version.split()[0]}, ")


def test_version_of_a_bundle_names_its_components_and_its_commit(tmp_path, monkeypatch):
    components = [{"name": "whisper-server", "version": "140136e"}, {"name": "nemo-speech", "version": "0.3.1"}]
    make_bundle(tmp_path / "bundle", monkeypatch, target="windows-x64", commit="0" * 40, own_tests_only=True,
                components=components)
    assert cli.version().splitlines()[2:5] == [
        f"bundle windows-x64, commit {'0' * 40}, for its author's own tests only", "whisper-server 140136e",
        "nemo-speech 0.3.1"]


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
    help_text = capsys.readouterr().out
    assert "extract, transcribe and find the speakers again" in help_text
    assert "(on the CPU with --model auto, also one of the GPU model, then replaced by the CPU model's)" in help_text


def test_an_option_a_settings_file_can_replace_is_none_when_it_is_not_given(stub, capsys, monkeypatch):
    def given(*options) -> tuple:
        assert cli.main(["transcribe", "talk.mp3", *options]) == 0
        return tuple(getattr(stub.calls[-1], key) for key in ("language", "model", "prompt", "speakers", "profile"))
    assert given() == (None, None, None, None, None)
    assert given("--language", "auto", "--model", "auto", "--prompt=", "--speakers") == ("auto", "auto", "", True, None)
    assert given("--prompt", "Zorblat, l'\u00e9t\u00e9") == (None, None, "Zorblat, l'\u00e9t\u00e9", None, None)
    # A profile not given is the one the project keeps: to take none is asked too
    assert given("--profile", "podcast") == (None, None, None, None, "podcast")
    assert given("--no-profile") == (None, None, None, None, profiles.NONE)
    monkeypatch.setenv("COLUMNS", "1000")
    with pytest.raises(SystemExit):
        cli.main(["transcribe", "--help"])
    help_text = capsys.readouterr().out
    assert help_text.count("(default: the settings', auto unless they change it)") == 2
    assert "default: None" not in help_text and "(default: the settings', on unless they change it)\n" in help_text


def test_speakers_are_on_unless_turned_off_and_nemo_speech_is_found_before_anything_runs(stub, tmp_path, monkeypatch,
                                                                                         capsys):
    cli.main(["transcribe", "talk.mp3"])
    # None: as the settings say; nemo-speech is not installed, and the run warns
    assert (stub.calls[-1].speakers, stub.calls[-1].nemo_bin) == (None, None)
    nemo = tmp_path / "nemo-speech"
    nemo.touch()
    cli.main(["transcribe", "talk.mp3", "--nemo-speech", str(nemo)])
    assert (stub.calls[-1].speakers, stub.calls[-1].nemo_bin) == (None, nemo)
    monkeypatch.setenv("LT_NEMO_SPEECH", str(nemo))
    cli.main(["transcribe", "talk.mp3"])
    assert stub.calls[-1].nemo_bin == nemo
    capsys.readouterr()
    # A path given and not found ends the run before it starts
    assert cli.main(["transcribe", "talk.mp3", "--nemo-speech", str(tmp_path / "nowhere")]) == 1
    assert len(stub.calls) == 3
    assert capsys.readouterr().err == (f"error: nemo-speech not found: {tmp_path / 'nowhere'} (from --nemo-speech) is "
                                       "not a file\n")
    # Without speakers it is not looked for
    monkeypatch.setenv("LT_NEMO_SPEECH", str(tmp_path / "nowhere"))
    assert cli.main(["transcribe", "talk.mp3", "--no-speakers"]) == 0
    assert (stub.calls[-1].speakers, stub.calls[-1].nemo_bin) == (False, None)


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
    # With transcribe's options too, even one that names something that exists
    assert cli.main([str(video), "--model", "large-v3-turbo-q8_0", "-o", str(tmp_path)]) == 0
    assert (stub.calls[-1].source, stub.calls[-1].model, stub.calls[-1].out) == (video, "large-v3-turbo-q8_0", tmp_path)


def test_an_argument_that_can_be_no_files_name_is_no_dropped_file(stub, capsys):
    video, prompt = str(FIXTURES / "jfk.mp3"), ", ".join(["Zorblat"] * 40)  # a file's name has 255 bytes at most
    assert cli.main([video, f"--prompt={prompt}"]) == 0 and stub.calls[-1].prompt == prompt
    for argv in ([""], ["x" * 300], [video, ""]):  # empty: a script's variable that is not set
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 2 and "one video at a time" not in capsys.readouterr().err
    assert len(stub.calls) == 1


@pytest.mark.parametrize("argument, named", [("/videos/my", "/videos/my"), ("transcrib", "transcrib"),
                                             ("", "an empty argument")])
def test_a_first_argument_that_is_no_file_and_no_command_is_said_to_be_neither(stub, capsys, argument, named):
    with pytest.raises(SystemExit) as e:
        cli.main([argument, "talk.mp4"])
    err = capsys.readouterr().err
    assert e.value.code == 2 and not stub.calls and "invalid choice" not in err
    assert f"error: {named} is neither a file nor a command. A path with spaces goes in quotes" in err


def test_several_files_or_a_folder_dropped_are_refused_in_words(stub, tmp_path, capsys):
    for dropped in ([str(FIXTURES / "jfk.mp3"), str(FIXTURES / "two_voices.mp3")], [str(tmp_path)]):
        assert cli.main(dropped) == 2
        assert capsys.readouterr().err == (
            "error: one video at a time: drop or give a single file, not several and not a folder\n")
    assert not stub.calls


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
        cli.main(["--no-such-option"])  # a usage error must stay readable too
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
        assert all(seen[s] is startup._on_signal for s in signals)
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


@pytest.fixture
def engines(tmp_path, monkeypatch):
    """The fake whisper-server and the fake nemo-speech, with nothing else installed and one driver environment."""
    if sys.platform == "win32":
        pytest.skip("the fake engines are started through their shebang")
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    for var in ("LT_NEMO_SPEECH", "FAKE_NEMO_GPUS", "FAKE_NEMO_FAULTS", "FAKE_NEMO_DRIVER_GPUS", "FAKE_NEMO_RECORD",
                "FAKE_WHISPER_DRIVER_GPUS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("local_transcribe.vulkan.other_driver_envs", lambda: [])
    monkeypatch.setattr(voiceprint, "Embedder", stand_in_embedder([]))  # its line then holds without the voices extra
    return fake_whisper_server.executable(tmp_path / "whisper"), fake_nemo_speech.executable(tmp_path / "nemo/bin")


VOICEPRINTS = "voiceprints: on the CPU, with onnxruntime 1-stand-in"


def test_devices_lists_every_gpu_as_gpu_n_counts_them(engines, monkeypatch, capsys):
    server, _ = engines
    monkeypatch.setenv("FAKE_WHISPER_GPUS", "Fake iGPU,radv,integrated;Fake GPU B,AMD proprietary driver,coopmat;"
                                            "Fake GPU C,AMD proprietary driver")
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", True)  # Windows
    assert cli.main(["devices", "--whisper-server", str(server)]) == 0
    # Without matrix cores, AMD's driver never builds the shaders that crash it on Linux
    assert capsys.readouterr().out.splitlines() == [
        "gpu:0  Fake GPU B (AMD proprietary driver), discrete, tried with cooperative matrices on, then off if that "
        "fails",
        "gpu:1  Fake GPU C (AMD proprietary driver), discrete",
        "gpu:2  Fake iGPU (radv), integrated: used only with --device gpu:2",
        f"speakers: {diarize.not_installed()}", VOICEPRINTS]
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", False)
    cli.main(["devices", "--whisper-server", str(server)])
    assert capsys.readouterr().out.splitlines()[0] == (
        "gpu:0  Fake GPU B (AMD proprietary driver), discrete, cooperative matrices off")
    monkeypatch.setenv("FAKE_WHISPER_GPUS", "Fake iGPU,radv,integrated")
    cli.main(["devices", "--whisper-server", str(server)])
    assert capsys.readouterr().out.splitlines()[1:] == ["no discrete GPU: by default transcription runs on the CPU",
                                                        f"speakers: {diarize.not_installed()}", VOICEPRINTS]


def test_devices_says_where_speakers_are_found_for_each_gpu_n(engines, monkeypatch, capsys):
    server, nemo_speech = engines
    # Twin cards, of which nemo-speech lists one; a GPU each engine alone lists; integrated ones
    monkeypatch.setenv("FAKE_WHISPER_GPUS", "Fake GPU A,radv;Fake GPU A,radv;Fake GPU M,AMD proprietary driver,coopmat;"
                                            "Fake iGPU,radv,integrated")
    monkeypatch.setenv("FAKE_NEMO_GPUS", "Fake GPU M,AMD proprietary driver,coopmat;Fake GPU A,radv;Fake GPU N,radv;"
                                         "Fake iGPU 2,radv,integrated")
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", False)
    assert cli.main(["devices", "--whisper-server", str(server), "--nemo-speech", str(nemo_speech)]) == 0
    assert capsys.readouterr().out.splitlines()[4:] == [
        "speakers with gpu:0: the same GPU, nemo-speech's vulkan:1",
        "speakers with gpu:1: on the CPU: nemo-speech does not list it",
        "speakers with gpu:2: the same GPU, nemo-speech's vulkan:0, cooperative matrices off",
        "speakers with gpu:3: on the CPU: nemo-speech does not list it",
        "speakers only: Fake GPU N (radv), nemo-speech's vulkan:2, discrete: used by default",
        "speakers only: Fake iGPU 2 (radv), nemo-speech's vulkan:3, integrated: not used", VOICEPRINTS]
    monkeypatch.setenv("FAKE_NEMO_GPUS", "Fake iGPU 2,radv,integrated")
    monkeypatch.setenv("LT_NEMO_SPEECH", str(nemo_speech))
    cli.main(["devices", "--whisper-server", str(server)])
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "no discrete GPU for nemo-speech: by default speakers are found on the CPU", VOICEPRINTS]


def test_devices_warns_when_nemo_speechs_device_lines_and_json_disagree(engines, monkeypatch, capsys):
    """The command run to find out why speakers use a GPU's unknown driver must say why."""
    server, nemo_speech = engines
    monkeypatch.setenv("FAKE_WHISPER_GPUS", "Fake GPU A,radv")
    monkeypatch.setenv("FAKE_NEMO_GPUS", "Fake GPU A,radv")
    list_devices = nemo.list_devices

    def disagree(binary, env=None, timeout=60, warn=None):
        if warn:
            warn(nemo.MISMATCH)  # as a nemo-speech of a version the core does not know would make it
        return list_devices(binary, env, timeout)
    monkeypatch.setattr(nemo, "list_devices", disagree)
    assert cli.main(["devices", "--whisper-server", str(server), "--nemo-speech", str(nemo_speech)]) == 0
    assert capsys.readouterr().err.splitlines().count(f"warning: {nemo.MISMATCH}") == 1


def test_devices_with_a_nemo_speech_that_cannot_be_used(engines, tmp_path, monkeypatch, capsys):
    server, nemo_speech = engines
    monkeypatch.setenv("FAKE_WHISPER_GPUS", "Fake GPU A,radv")
    nemo_speech.chmod(0o644)
    # Speakers are optional: the transcription's GPUs are listed all the same
    assert cli.main(["devices", "--whisper-server", str(server), "--nemo-speech", str(nemo_speech)]) == 0
    first, speakers, voiceprints = capsys.readouterr().out.splitlines()
    assert first == "gpu:0  Fake GPU A (radv), discrete"
    assert speakers.startswith(f"speakers: nemo-speech cannot list its GPUs: cannot run {nemo_speech}: ")
    assert voiceprints == VOICEPRINTS
    # A path given and not found is an error, as for whisper-server
    assert cli.main(["devices", "--whisper-server", str(server), "--nemo-speech", str(tmp_path / "nowhere")]) == 1
    assert "nemo-speech not found" in capsys.readouterr().err


def test_devices_redirected_writes_a_character_its_output_cannot_hold_as_an_escape(stub, tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "gpu_attempts", lambda server, report=None, *, lister: [])
    nemo_speech = tmp_path / "日本/nemo-speech"
    nemo_speech.parent.mkdir()
    nemo_speech.write_bytes(b"no program")
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict", newline="\n")
    monkeypatch.setattr(sys, "stdout", out)
    assert cli.main(["devices", "--nemo-speech", str(nemo_speech)]) == 0
    out.flush()
    assert b"speakers: nemo-speech cannot list its GPUs: cannot run " in out.buffer.getvalue()
    assert rb"\u65e5\u672c" in out.buffer.getvalue()


def test_transcribe_end_to_end(run, capsys):
    code = cli.main(["transcribe", str(run.source), "--whisper-server", str(run.server), "--nemo-speech", str(run.nemo),
                     "--models-dir", str(run.tmp / "models")])
    err = capsys.readouterr().err
    assert code == 0, err
    assert "\rtranscribing: 100%\n" in err and "\rdownloading large-v3: 100%\n" in err
    assert "\rdownloading nemotron-3-diarization-q8_0: 100%\n" in err and "warning" not in err
    folder = run.source.parent / "talk.mp3.transcript"
    assert (folder / "talk.srt").read_text(encoding="utf-8") == SPEAKERS_SRT
    assert (folder / "talk.txt").read_text(encoding="utf-8") == SPEAKERS_TEXT
    assert (folder / "diarization.json").is_file()
    assert err.splitlines()[-1].endswith(f"; subtitles: {folder / 'talk.srt'}; text: {folder / 'talk.txt'}")


def test_transcribe_without_speakers_writes_milestone_1s_subtitles_byte_for_byte(run, capsys):
    folder = run.tmp / "project"
    code = cli.main(["transcribe", str(run.source), "-o", str(folder), "--no-speakers", "--whisper-server",
                     str(run.server), "--nemo-speech", str(run.nemo), "--models-dir", str(run.tmp / "models")])
    err = capsys.readouterr().err
    assert code == 0, err
    assert run.nemo_runs() == [] and "warning" not in err
    assert (folder / "talk.srt").read_bytes() == M1_SRT.encode("utf-8")
    assert (folder / "talk.txt").read_text(encoding="utf-8") == M1_TEXT
    t = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
    assert [s[:5] for s in t["sentences"]] == M1_SENTENCES and [s[5] for s in t["sentences"]] == [None]
    assert {len(w) for w in t["words"]} == {5} and {w[4] for w in t["words"]} == {None}
    assert (t["speakers"], t["overlaps"]) == ([], [])
    p = json.loads((folder / "project.json").read_text(encoding="utf-8"))
    assert (p["diarization"], p["speakers"], p["attach"]) == (None, [], None)
    assert err.splitlines()[-1].startswith("14 words, 1 sentence in ")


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


@pytest.fixture
def data(tmp_path, monkeypatch):
    """The data folder in tmp_path, and no engine anywhere: `settings` needs none."""
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    for var in ("LT_WHISPER_SERVER", "LT_NEMO_SPEECH"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path / "data"


def shown(origins: dict | None = None) -> list[str]:
    """The lines `settings` prints after the file's: every default, but those `origins` ({name: (value, file)}) set."""
    origins = origins or {}
    return [f"{name} = {origins[name][0]}  (from {origins[name][1]})" if name in origins
            else f"{name} = {settings.shown(value)}  (default)"
            for name, value in settings.flat(settings.DEFAULTS).items()]


WRITTEN = (': written, every setting in it commented out at its default; to change one, remove the "# " before its '
           "line and edit its value")


def test_settings_writes_the_data_folders_file_once_and_shows_where_each_value_comes_from(data, capsys):
    assert cli.main(["settings"]) == 0
    path = data / "settings.toml"
    assert capsys.readouterr().out.splitlines() == [f"{path}{WRITTEN}", *shown()]
    assert path.read_bytes() == settings.template(settings.EVERY).encode("utf-8")
    path.write_text(settings.template(settings.EVERY).replace("# max_line = 42", "max_line = 36"), encoding="utf-8")
    edited = path.read_bytes()
    assert cli.main(["settings"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{path}: there already, left as it is",
                                                    *shown({"subtitles.max_line": ("36", path)})]
    assert path.read_bytes() == edited


def test_settings_of_a_video_writes_its_project_folders_file_and_shows_both_files_values(data, tmp_path, capsys):
    video = tmp_path / "videos/talk.mp3"
    video.parent.mkdir()
    video.write_bytes(b"never read")
    data.mkdir()
    (data / "settings.toml").write_text("[speakers]\njoin_gap_ms = 1000\nnearest_ms = 300\n", encoding="utf-8")
    assert cli.main(["settings", str(video)]) == 0
    path = tmp_path / "videos/talk.mp3.transcript/settings.toml"
    origins = {"speakers.nearest_ms": ("300", data / "settings.toml"), "speakers.join_gap_ms": ("1000",
                                                                                               data / "settings.toml")}
    assert capsys.readouterr().out.splitlines() == [f"{path}{WRITTEN}", *shown(origins)]
    assert path.read_bytes() == settings.template(settings.VIDEO).encode("utf-8")
    path.write_text("[speakers]\njoin_gap_ms = 3000\n", encoding="utf-8")
    assert cli.main(["settings", str(video)]) == 0
    origins["speakers.join_gap_ms"] = ("3000", path)
    assert capsys.readouterr().out.splitlines() == [f"{path}: there already, left as it is", *shown(origins)]
    # -o names the project folder, as for transcribe
    assert cli.main(["settings", str(video), "-o", str(tmp_path / "elsewhere")]) == 0
    assert capsys.readouterr().out.splitlines()[0] == f"{tmp_path / 'elsewhere/settings.toml'}{WRITTEN}"


def test_settings_refuses_a_file_that_cannot_be_used_and_what_transcribe_refuses(data, tmp_path, capsys):
    video = tmp_path / "videos/talk.mp3"
    video.parent.mkdir()
    video.write_bytes(b"never read")
    data.mkdir()
    (data / "settings.toml").write_text("[subtitles]\nmax_line = 100\n", encoding="utf-8")
    # Refused before anything is written or printed: no project folder, no template in it
    for args in (["settings"], ["settings", str(video)], ["settings", str(video), "-o", str(tmp_path / "new")]):
        assert cli.main(args) == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert err == (f"error: {data / 'settings.toml'}: subtitles.max_line = 100: a whole number from 33 to 80 is "
                       "wanted\n")
    assert [p.name for p in video.parent.iterdir()] == ["talk.mp3"] and not (tmp_path / "new").exists()
    (data / "settings.toml").unlink()
    folder = video.parent / "talk.mp3.transcript"
    folder.mkdir()
    (folder / "project.json").write_text(json.dumps({"source": {"path": str(tmp_path / "other.mp3")}}))
    for args, message in ((["settings", str(video)], f"{folder} holds the project of {tmp_path / 'other.mp3'}"),
                          (["settings", str(tmp_path / "missing.mp3")], f"{tmp_path / 'missing.mp3'}: no such file"),
                          (["settings", "-o", str(folder)], "-o is a video's project folder: give the video too")):
        assert cli.main(args) == 1
        out, err = capsys.readouterr()
        assert out == "" and err.startswith(f"error: {message}")
    assert sorted(p.name for p in folder.iterdir()) == ["project.json"] and list(data.iterdir()) == []


def test_a_lone_settings_argument_is_the_command_not_a_video(data, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for name in ("settings", "profiles"):
        Path(name).write_bytes(b"a video of that name")
        assert cli.main([name]) == 0 and not (tmp_path / f"{name}.transcript").exists()
    assert (data / "settings.toml").is_file()


def test_a_settings_file_that_cannot_be_used_ends_a_transcription_before_anything_is_written(data, tmp_path,
                                                                                             monkeypatch, capsys):
    server = tmp_path / "whisper-server"
    server.touch()
    monkeypatch.setenv("LT_WHISPER_SERVER", str(server))
    video = tmp_path / "videos/talk.mp3"
    video.parent.mkdir()
    video.write_bytes(b"never read: the settings are read before the video is probed")
    own = video.parent / "talk.mp3.transcript/settings.toml"
    own.parent.mkdir()
    own.write_text('[speakers]\nname = "Speaker"\n', encoding="utf-8")
    before = sorted(p for p in tmp_path.rglob("*"))
    assert cli.main(["transcribe", str(video)]) == 1
    assert capsys.readouterr().err == (f'error: {own}: speakers.name = "Speaker": {{letter}} must be in it once, where '
                                       "the speaker's letter goes, and no other { or }\n")
    assert sorted(p for p in tmp_path.rglob("*")) == before
    own.write_text("", encoding="utf-8")
    assert cli.main(["transcribe", str(video), "--prompt", "Zorblat\0"]) == 1
    assert capsys.readouterr().err == ('error: this run\'s options: transcribe.prompt = "Zorblat\\u0000": no control '
                                       "character may be in it\n")
    assert sorted(p for p in tmp_path.rglob("*")) == before


def test_settings_of_a_video_named_from_its_folder_shows_full_paths_and_writes_its_file_only(data, tmp_path,
                                                                                               monkeypatch, capsys):
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "talk.mp3").write_bytes(b"never read")
    monkeypatch.chdir(videos)
    assert cli.main(["settings", "talk.mp3"]) == 0
    path = videos / "talk.mp3.transcript/settings.toml"
    assert capsys.readouterr().out.splitlines() == [f"{path}{WRITTEN}", *shown()]
    assert path.is_file() and not data.exists()  # the data folder's file is not made for a video's


def test_settings_writes_a_character_its_output_cannot_hold_as_an_escape(data, monkeypatch):
    # Redirected to a file on Windows, stdout writes the ANSI code page, here cp1252, which has no "ł"
    data.mkdir()
    (data / "settings.toml").write_text('[speakers]\nname = "Głos {letter}"\n', encoding="utf-8")
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict", newline="\n")
    monkeypatch.setattr(sys, "stdout", out)
    assert cli.main(["settings"]) == 0
    out.flush()
    expected = [f"{data / 'settings.toml'}: there already, left as it is",
                *shown({"speakers.name": ('"Głos {letter}"', data / "settings.toml")})]
    assert out.buffer.getvalue().decode("cp1252").splitlines() == [
        line.encode("cp1252", "backslashreplace").decode("cp1252") for line in expected]
    assert '"G\\u0142os {letter}"' in out.buffer.getvalue().decode("cp1252")
