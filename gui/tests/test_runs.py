"""A run of the core in its own process: its command, its events, the words for its steps, why it failed, and
stopping it."""
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_transcribe_gui import runs, texts


def test_the_core_runs_in_the_windows_python_as_the_window_does():
    assert runs.core(SimpleNamespace(isolated=0, dont_write_bytecode=0)) == [sys.executable, "-m", "local_transcribe"]
    # In a package: apart from the user's own Python packages and variables, and writing nothing beside its files
    assert runs.core(SimpleNamespace(isolated=1, dont_write_bytecode=1)) == [
        sys.executable, "-I", "-B", "-m", "local_transcribe"]
    assert runs.core(SimpleNamespace(isolated=0, dont_write_bytecode=1)) == [
        sys.executable, "-B", "-m", "local_transcribe"]
    assert runs.CORE == runs.core()


def test_the_commands_ask_the_core_for_events():
    core = runs.CORE
    video, folder = Path("/v/talk.mp4"), Path("/v/talk.mp4.transcript")  # as the system writes them: \v\... on Windows
    assert runs.transcribe(video, ["--profile", "podcast"]) == [
        *core, "transcribe", str(video), "--profile", "podcast", "--events", "jsonl"]
    assert runs.name(folder, "B", "-Zorblat", "--register") == [
        *core, "name", "--register", "--events", "jsonl", "--", str(folder), "B", "-Zorblat"]
    assert runs.name(Path("talk.mp4.transcript"), "A", None, "--not=Quibbix") == [
        *core, "name", "--not=Quibbix", "--events", "jsonl", "--", "talk.mp4.transcript", "A"]
    # No speaker: the text and the subtitles written again as the settings and the spelling list are now
    assert runs.name(Path("talk.mp4.transcript")) == [*core, "name", "--events", "jsonl", "--", "talk.mp4.transcript"]


def test_a_line_is_an_event_or_output():
    assert runs.parsed('{"event": "progress", "what": "transcribing", "percent": 12.3}\n') == {
        "event": "progress", "what": "transcribing", "percent": 12.3}
    for line in ("Traceback (most recent call last):\n", '{"percent": 3}\n', "[1, 2]\n", '"event"\n', "\n"):
        assert runs.parsed(line) == {"event": "output", "text": line[:-1]}


@pytest.mark.parametrize("event, shown", [
    ({"event": "message", "text": "extracting the audio (12.0 min)"}, ("Extracting the sound", None)),
    ({"event": "message", "text": "starting whisper-server: Zorblat GPU (radv)"}, ("Starting the transcription", None)),
    ({"event": "message", "text": "language: fr (fr 0.98, en 0.01)"}, ("Transcribing", None)),
    ({"event": "progress", "what": "transcribing", "percent": 41.5}, ("Transcribing", 41.5)),
    ({"event": "progress", "what": "downloading large-v3", "percent": 3}, ("Downloading the model large-v3", 3.0)),
    ({"event": "message", "text": "finding the speakers"}, ("Finding who speaks", None)),
    ({"event": "message", "text": "voiceprints of 2 speakers in 1.2 s"}, ("Comparing the voices", None)),
    ({"event": "message", "text": "reusing audio.wav: same source, ffmpeg and options"}, None),
    ({"event": "warning", "text": "extracting the audio"}, None),
    ({"event": "done", "project": "/v/talk.mp4.transcript"}, None),
])
def test_each_step_has_its_words(event, shown):
    assert runs.step(event) == shown


def test_the_steps_are_said_in_the_window_s_language_and_one_it_does_not_know_in_the_core_s_word():
    texts.use("fr")
    assert runs.step({"event": "message", "text": "finding the speakers"}) == ("Recherche de qui parle", None)
    assert runs.step({"event": "progress", "what": "downloading large-v3", "percent": 3}) == (
        "Téléchargement du modèle large-v3", 3.0)
    assert runs.step({"event": "progress", "what": "zorbling", "percent": 5}) == ("Zorbling", 5.0)
    assert runs.failure(2, None, []) == "la transcription s'est arrêtée trop tôt (exit code 2)"


def test_why_a_run_failed_is_its_error_else_its_last_words_else_its_exit_code():
    assert runs.failure(0, None, ["a warning of Python's"]) is None
    assert runs.failure(1, "talk.mp4 has no audio stream", ["noise"]) == "talk.mp4 has no audio stream"
    assert runs.failure(1, None, ["Traceback", "  File x", "", "KeyError: 'id'", " "]) == (
        "Traceback\n  File x\nKeyError: 'id'")
    # Windows has no signal to name: a run that something ended there has an exit code like any other
    killed = "exit code -9" if sys.platform == "win32" else "killed by SIGKILL"
    assert runs.failure(-9, None, []) == f"the run ended early ({killed})"
    assert runs.failure(2, None, []) == "the run ended early (exit code 2)"


def ended(command: list[str], during=None, stop_wait_s=None) -> tuple[list[dict], int, str | None, runs.Run]:
    """The events of a run of `command`, its exit code and why it failed; `during(run)` is called once it has given
    its first event."""
    events, end, first = [], [], threading.Event()

    def on_event(event):
        events.append(event)
        first.set()
    run = runs.Run(command, on_event, lambda code, error: end.append((code, error)), stop_wait_s)
    run.start()
    if during is not None:
        assert first.wait(20)
        during(run)
    run.thread.join(30)
    assert not run.thread.is_alive() and len(end) == 1
    return events, *end[0], run


def script(body: str) -> list[str]:
    return [sys.executable, "-c", body]


def test_a_run_gives_its_events_in_order_then_ends():
    events, code, error, _ = ended(script(
        'import json\nfor e in ("message", "progress", "done"):\n    print(json.dumps({"event": e}), flush=True)'))
    assert ([e["event"] for e in events], code, error) == (["message", "progress", "done"], 0, None)


def test_a_run_that_fails_tells_why():
    events, code, error, _ = ended(script(
        'import json, sys\nprint(json.dumps({"event": "error", "text": "no audio stream"}))\nsys.exit(1)'))
    assert (code, error) == (1, "no audio stream")
    events, code, error, _ = ended(script('raise SystemExit("usage: local-transcribe")'))
    assert (code, error) == (1, "usage: local-transcribe") and events == [
        {"event": "output", "text": "usage: local-transcribe"}]
    _, code, error, _ = ended(["/no/such/program"])
    assert code == 1 and error.startswith("the run could not start: ")


@pytest.mark.skipif(sys.platform == "win32", reason="a stop is Ctrl+C's signal there")
def test_a_stop_ends_the_run_as_ctrl_c_does_and_is_no_failure():
    started = time.monotonic()
    events, code, error, run = ended(script(
        'import json, time\nprint(json.dumps({"event": "message"}), flush=True)\n'
        'try:\n    time.sleep(60)\nexcept KeyboardInterrupt:\n'
        '    print(json.dumps({"event": "cancelled"}), flush=True)\n    raise SystemExit(130)'), runs.Run.stop)
    assert ([e["event"] for e in events], code, error, run.stopped) == (["message", "cancelled"], 130, None, True)
    assert time.monotonic() - started < 20
    run.stop()  # after its end: nothing to stop


@pytest.mark.skipif(sys.platform == "win32", reason="a stop ends the run at once there")
def test_a_run_that_does_not_end_when_asked_is_ended_at_once_after_the_wait_of_the_settings():
    assert runs.Run([], print, print).stop_wait_s == 10 and runs.Run([], print, print, 0.5).stop_wait_s == 0.5
    started = time.monotonic()
    events, code, error, run = ended(script(
        'import json, signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n'
        'print(json.dumps({"event": "message"}), flush=True)\ntime.sleep(60)'), runs.Run.stop, 0.5)
    assert (code, error, run.stopped) == (-9, None, True) and 0.4 < time.monotonic() - started < 20


def test_a_header_of_the_text_gives_its_time():
    assert runs.clock_ms("[00:00:05]") == 5000 and runs.clock_ms(" [01:02:03]\n") == 3_723_000
    assert runs.clock_ms("[100:00:00]") == 360_000_000
    for text in ("[0:05]", "00:00:05", "[00:00:05] Zorblat", ""):
        assert runs.clock_ms(text) is None
