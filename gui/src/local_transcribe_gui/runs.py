"""A run of the core in a process of its own, without Qt: the command that starts it, the events it writes
(`--events jsonl`), and the few words the window shows for each step."""
import json
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

from local_transcribe import proc
from local_transcribe_gui import window_settings
from local_transcribe_gui.texts import t


def core(flags=sys.flags) -> list[str]:
    """The command that starts the core: the window's own Python, run as the window itself is. A package starts its
    Python apart from the user's own packages and Python variables (-I), and so that it writes nothing beside its
    files (-B): the core it starts must run the same way."""
    options = [option for option, on in (("-I", flags.isolated), ("-B", flags.dont_write_bytecode)) if on]
    return [sys.executable, *options, "-m", "local_transcribe"]


CORE = core()


def transcribe(video: Path, profile: list[str]) -> list[str]:
    return [*CORE, "transcribe", str(video), *profile, "--events", "jsonl"]


def name(folder: Path, speaker: str | None = None, person: str | None = None, *options: str) -> list[str]:
    """`name FOLDER B [NAME]` with `options`: --register, --same-person, --not=NAME, --unnamed or --auto. The folder,
    the speaker and the name go after "--": a name may start with a dash. Without a speaker, `name FOLDER`: the
    text and the subtitles written again with the settings and the spelling list as they are now."""
    return [*CORE, "name", *options, "--events", "jsonl", "--", str(folder),
            *(given for given in (speaker, person) if given is not None)]


def parsed(line: str) -> dict:
    """An event of the core; a line that is none, such as Python's own words when it fails, is an `output` event."""
    try:
        event = json.loads(line)
    except ValueError:
        event = None
    if isinstance(event, dict) and isinstance(event.get("event"), str):
        return event
    return {"event": "output", "text": line.rstrip("\r\n")}


_STEPS = (  # what a message of the core starts with, in the core's English, and the step it opens: a key of [step]
    ("extracting the audio", "extract"),
    ("starting whisper-server", "start"),
    ("whisper-server ready", "language"),
    ("language:", "transcribe"),
    ("finding the speakers", "speakers"),
    ("diarizing with nemo-speech", "speakers"),
    ("voiceprints of", "voiceprints"),
    ("waiting for another copy", "waiting"),
)


def step(event: dict) -> tuple[str, float | None] | None:
    """(the words for what runs, in the window's language, its percent or None) when `event` opens a step or tells
    its progress; else None."""
    if event.get("event") == "progress":
        what, percent = str(event.get("what", "")), event.get("percent")
        percent = float(percent) if type(percent) in (int, float) else None
        if what.startswith("downloading "):
            return t("step.download", model=what[len("downloading "):]), percent
        if what == "transcribing":
            return t("step.transcribe"), percent
        return what[:1].upper() + what[1:], percent  # a progress the window does not know yet: in the core's word
    if event.get("event") == "message":
        text = str(event.get("text", "")).strip()
        return next(((t(f"step.{step}"), None) for start, step in _STEPS if text.startswith(start)), None)
    return None


def failure(code: int, error: str | None, output: list[str]) -> str | None:
    """Why a run that ended with `code` failed, None when it did not: its `error` event, else the last lines it wrote
    that were no event, else its exit code in words."""
    if code == 0 and error is None:
        return None
    if error is not None:
        return error
    said = [line for line in output if line.strip()][-3:]
    return "\n".join(said) if said else t("run.ended_early", reason=proc.exit_reason(code))


class Run:
    """A command of the core running in a process of its own, started from a thread that lives as long as it: on
    Linux an engine's process ends with the thread that started it, and so does this one (proc.popen()). `on_event`
    and `on_end` are called from that thread."""

    def __init__(self, command: list[str], on_event, on_end, stop_wait_s: float | None = None):
        self.command, self.on_event, self.on_end = command, on_event, on_end
        # After a stop is asked for, how long the run may take to end by itself: window.toml's, unless one is given
        self.stop_wait_s = window_settings.defaults().stop_wait_s if stop_wait_s is None else stop_wait_s
        self.process, self.stopped = None, False
        self._started = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        self._started.wait()

    def _run(self) -> None:
        error, output, code = None, [], 1
        try:
            # Python's own words go the same way as the events: they tell why a run that gave none failed
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            self.process = proc.popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace", env=env)
        except OSError as e:
            self._started.set()
            self.on_end(1, t("run.could_not_start", error=e))
            return
        self._started.set()
        try:
            for line in self.process.stdout:
                event = parsed(line)
                if event["event"] == "error":
                    error = str(event.get("text", ""))
                elif event["event"] == "output":
                    output.append(event["text"])
                self.on_event(event)
            code = self.process.wait()
        finally:
            if self.process.poll() is None:
                self.process.kill()
        self.on_end(code, None if self.stopped else failure(code, error, output))

    def stop(self) -> None:
        """Asks the run to end as Ctrl+C does, which stops its engine and leaves the project as it was; on Windows,
        where a process without a console gets no Ctrl+C, it is ended at once, and the system ends its engines with
        it. A run that has not ended `stop_wait_s` later is ended at once too."""
        process = self.process
        if process is None or process.poll() is not None:
            return
        self.stopped = True
        if proc.WINDOWS:
            process.kill()
            return
        process.send_signal(signal.SIGINT)
        timer = threading.Timer(self.stop_wait_s, lambda: process.poll() is None and process.kill())
        timer.daemon = True  # a window that closes does not wait for it
        timer.start()


_CLOCK = re.compile(r"\[(\d+):(\d\d):(\d\d)\]")


def clock_ms(text: str) -> int | None:
    """The time of a `[hh:mm:ss]` header of the text export, in ms; None for anything else."""
    found = _CLOCK.fullmatch(text.strip())
    return None if found is None else 1000 * (3600 * int(found[1]) + 60 * int(found[2]) + int(found[3]))
