"""Command line: `local-transcribe transcribe VIDEO`, `local-transcribe devices`, `local-transcribe settings [VIDEO]`,
`local-transcribe name PROJECT [B ...]`, `local-transcribe voices list|add|rename|remove`, and `local-transcribe VIDEO`, which
is what a video dropped on the executable gives."""
import argparse
import ctypes
import os
import re
import signal
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from local_transcribe import (diarize, library, nemo, paths, pipeline, proc, settings, supervisor, voiceprint, vulkan,
                              whisper)
from local_transcribe.proc import EngineError

COMMANDS = ("transcribe", "devices", "settings", "name", "voices")


class Console:
    """Messages on stderr, and one progress line rewritten in place until the next message ends it."""

    def __init__(self):
        self.stream = sys.stderr
        self.open = False

    def report(self, message: str = "") -> None:
        self.end_line()
        print(message, file=self.stream, flush=True)

    def progress(self, what: str, percent: float) -> None:
        print(f"\r{what}: {percent:.0f}%", end="", file=self.stream, flush=True)
        self.open = True

    def end_line(self) -> None:
        if self.open:
            print(file=self.stream, flush=True)
            self.open = False


def device(text: str) -> str:
    if not re.fullmatch(r"auto|cpu|gpu:\d+", text):
        raise argparse.ArgumentTypeError(f"{text!r}: use auto, cpu or gpu:N")
    return text


def _ms(text: str) -> int:
    """[[h:]m:]s[.fff] in milliseconds, minutes and seconds under 60 after a colon. Raises ValueError, saying how to
    write it."""
    parts = text.split(":")
    if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+", x) for x in parts[:-1]) or not re.fullmatch(
            r"\d+(\.\d{1,3})?", parts[-1]):
        raise ValueError("use start-end, each as [h:]m:ss or seconds, such as 1:02-1:15")
    if any(float(x) >= 60 for x in parts[1:]):
        raise ValueError("minutes and seconds after a colon must be under 60")
    whole = 0
    for part in parts[:-1]:
        whole = 60 * (whole + int(part))
    return round(1000 * (whole + float(parts[-1])))


def time_range(text: str) -> tuple[int, int]:
    """"1:02-1:15" as (62000, 75000) ms."""
    start, _, end = text.partition("-")
    try:
        a, b = _ms(start.strip()), _ms(end.strip())
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text!r}: {e}")
    if a >= b:
        raise argparse.ArgumentTypeError(f"{text!r}: the end must come after the start")
    return a, b


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="local-transcribe", description="Local transcription with word times.")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transcribe", help="a video or audio file in, a project folder with subtitles out")
    t.add_argument("source", type=Path)
    t.add_argument("-o", "--out", type=Path, help="project folder (default: <file name>.transcript next to the "
                                                  "source, or in the app's data folder if the source's is read-only)")
    t.add_argument("--language", default="auto", choices=["auto", *whisper.LANGUAGES])
    t.add_argument("--model", default="auto", choices=["auto", *pipeline.whisper_models()])
    t.add_argument("--device", default="auto", type=device,
                   help="auto, cpu, or gpu:N as `local-transcribe devices` lists them")
    # Not default=True: the action then adds "(default: True)" to the help, on Python 3.10 at least
    t.add_argument("--speakers", action=argparse.BooleanOptionalAction,
                   help="find who speaks when, with nemo-speech (default: on)")
    t.set_defaults(speakers=True)
    t.add_argument("--whisper-server", help="path of the whisper-server binary")
    t.add_argument("--nemo-speech", help="path of the nemo-speech binary, which finds the speakers")
    t.add_argument("--models-dir", type=Path, help="where models are kept (default: the app's data folder)")
    t.add_argument("--redo", action="store_true", help="extract, transcribe and find the speakers again, even when "
                                                       "the project folder holds a result of the same audio, engine, "
                                                       "model and settings (on the CPU with --model auto, also one of "
                                                       "the GPU model, then replaced by the CPU model's); needed after "
                                                       "replacing the video with another file of the same name, size "
                                                       "and modification time")
    d = sub.add_parser("devices", help="the GPUs whisper-server can use, in the order --device gpu:N counts them, "
                                       "where speakers are found for each, and whether voiceprints can be made")
    d.add_argument("--whisper-server", help="path of the whisper-server binary")
    d.add_argument("--nemo-speech", help="path of the nemo-speech binary")
    s = sub.add_parser("settings", help="write a settings file to edit, for every video or for one, unless there is "
                                        "one already, and show the settings in effect and where each comes from")
    s.add_argument("source", nargs="?", type=Path, help="the video whose own settings file to write (default: the data "
                                                        "folder's, for every video)")
    s.add_argument("-o", "--out", type=Path, help="the video's project folder, as transcribe -o gives it")
    n = sub.add_parser("name", help="name a project's speakers again with the voice library and your decisions, after "
                                    "the one given, and write its subtitles and text again")
    n.add_argument("project", type=Path, help="the project folder")
    n.add_argument("speaker", nargs="?", metavar="B", help="a speaker, by its letter as the subtitles show it, or its "
                                                           "label")
    n.add_argument("person", nargs="?", metavar="NAME", help="the speaker's name: a person of the voice library, or "
                                                             "any other name")
    n.add_argument("--register", action="store_true", help="also store the speaker's voiceprint in the voice library, "
                                                           "as a sample of NAME's voice, with their agreement; without "
                                                           "a speaker, that of every speaker named, as a sample of "
                                                           "their name's")
    n.add_argument("--same-person", action="store_true", help="with --register: store it even when it does not sound "
                                                              "like NAME's other samples")
    n.add_argument("--not", dest="refuse", metavar="NAME", help="NAME, a person of the voice library, is never "
                                                                "proposed for the speaker")
    n.add_argument("--unnamed", action="store_true", help="the speaker stays unnamed, never named by voice")
    n.add_argument("--auto", action="store_true", help="drop your decision on the speaker, who is named by voice again "
                                                       "(the people refused with --not stay refused)")
    n.add_argument("--models-dir", type=Path, help="where models are kept, for the voiceprints naming needs (default: "
                                                   "the app's data folder)")
    v = sub.add_parser("voices", help="the voice library: the people whose voices name the speakers")
    actions = v.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="each person, with their samples")
    a = actions.add_parser("add", help="add a sample of a person's voice, made with them when there is none, with "
                                       "their agreement")
    a.add_argument("person", metavar="NAME")
    a.add_argument("--project", type=Path, help="a project folder: the sample is the voiceprint of its --speaker")
    a.add_argument("--speaker", metavar="B", help="with --project: a speaker's letter, or its label")
    a.add_argument("--file", type=Path, help="a video or audio file: the sample is made of its --range stretches")
    a.add_argument("--range", dest="ranges", action="append", type=time_range, metavar="START-END",
                   help="with --file: a stretch of NAME's speech alone, such as 1:02-1:15, 1 s or more; give several: "
                        "20 at most are used, evenly spread")
    a.add_argument("--same-person", action="store_true", help="add it even when it does not sound like NAME's other "
                                                              "samples")
    a.add_argument("--models-dir", type=Path, help="where models are kept (default: the app's data folder)")
    r = actions.add_parser("rename", help="rename a person; a project shows the new name the next time name or "
                                          "transcribe runs on it")
    r.add_argument("old", metavar="OLD")
    r.add_argument("new", metavar="NEW")
    x = actions.add_parser("remove", help="remove a person and every sample of their voice; a project drops the "
                                          "decisions naming them the next time name or transcribe runs on it")
    x.add_argument("person", metavar="NAME")
    x.add_argument("--yes", action="store_true", help="remove without asking: there is no undoing it")
    return p


def check(p: argparse.ArgumentParser, args) -> None:
    """What argparse cannot check alone: the options that go together. A usage error exits with 2."""
    if args.command == "name":
        chosen = (args.person is not None) + (args.refuse is not None) + args.unnamed + args.auto
        if args.speaker is None and chosen:
            p.error("name: give the speaker B, then NAME, --not NAME, --unnamed or --auto")
        if args.speaker is not None and chosen != 1:
            p.error("name: after the speaker B, give one of NAME, --not NAME, --unnamed and --auto")
        if args.register and args.speaker is not None and args.person is None:
            p.error("name: --register goes with a NAME, or with no speaker for every speaker named")
        if args.same_person and not args.register:
            p.error("name: --same-person goes with --register")
    elif args.command == "voices" and args.action == "add":
        if (args.project is None) == (args.file is None):
            p.error("voices add: give --project DIR with --speaker B, or --file VIDEO with --range START-END")
        if args.project is not None and (args.speaker is None or args.ranges):
            p.error("voices add: --project goes with --speaker B, and without --range")
        if args.file is not None and (not args.ranges or args.speaker is not None):
            p.error("voices add: --file goes with one --range START-END or more, and without --speaker")


def _on_signal(signum, frame):
    raise SystemExit(128 + signum)


@contextmanager
def _signals_end_the_run():
    """SIGTERM, SIGHUP (a closed terminal) and SIGBREAK would end Python without running its finally blocks, which stop
    the engine and remove partial files: they raise SystemExit instead. Restored afterwards, for callers in-process."""
    if threading.current_thread() is not threading.main_thread():  # signal.signal works only there
        yield
        return
    previous = {}
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        # Ignored on purpose (nohup, a launcher): left ignored, as Python itself leaves an ignored SIGINT
        if sig is not None and signal.getsignal(sig) != signal.SIG_IGN:
            previous[sig] = signal.signal(sig, _on_signal)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            if handler is not None:
                signal.signal(sig, handler)


def _own_console() -> bool:
    """True on Windows when no other process shares this console: Explorer opened it for a file dropped on the
    executable, and closes it, messages included, as soon as the process ends. A launcher in front of Python (pip's
    script .exe, a venv's python.exe, PyInstaller's one-file bootloader) shares the console too: only a one-process
    build gets the pause."""
    if not proc.WINDOWS:
        return False
    ids = (ctypes.c_uint32 * 2)()
    return ctypes.WinDLL("kernel32").GetConsoleProcessList(ids, 2) == 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) == 1 and argv[0] not in COMMANDS and not argv[0].startswith("-") and Path(argv[0]).is_file():
        argv = ["transcribe", argv[0]]
    proc.suppress_error_dialogs()
    console = Console()
    try:
        p = parser()
        args = p.parse_args(argv)
        check(p, args)
        with _signals_end_the_run():
            return run(args, console)
    except KeyboardInterrupt:
        console.report("cancelled")
        return 130
    # OSError: a full disk, a read-only folder, a file another program holds open (requests' errors are OSErrors too)
    except (OSError, ValueError, RuntimeError) as e:
        console.report(f"error: {e}")
        return 1
    finally:
        console.end_line()
        if _own_console():
            try:
                input("Press Enter to close this window.")
            except (EOFError, OSError, KeyboardInterrupt):
                pass


def _coopmat(attempts: list[supervisor.Attempt]) -> str:
    return (", tried with cooperative matrices on, then off if that fails" if len(attempts) > 1
            else ", cooperative matrices off" if "GGML_VK_DISABLE_COOPMAT" in attempts[0].env else "")


def speaker_devices(binary: Path | None, whisper_gpus: list[vulkan.Device], console: Console) -> None:
    """Where speakers are found: for each of whisper-server's gpu:N, the same GPU as nemo-speech lists it, or the CPU;
    then the GPUs only nemo-speech lists, which it uses by default when they are discrete."""
    if binary is None:
        print(f"speakers: {diarize.not_installed()}")
        return
    try:
        listed = vulkan.candidates(binary, console.report, lister=nemo.lister(
            lambda message: console.report(f"warning: {message}")))
    except EngineError as e:  # speakers are optional: the transcription's GPUs above still hold
        print(f"speakers: nemo-speech cannot list its GPUs: {e}")
        return
    for n in range(len(whisper_gpus)):
        attempts = supervisor.same_gpu(n, whisper_gpus, listed)
        where = (f"the same GPU, nemo-speech's vulkan:{attempts[0].device.index}{_coopmat(attempts)}" if attempts
                 else "on the CPU: nemo-speech does not list it")
        print(f"speakers with gpu:{n}: {where}")
    known = set(supervisor.gpu_keys(whisper_gpus))
    for d, key in zip(listed, supervisor.gpu_keys(listed)):
        if key not in known:
            use = "integrated: not used" if d.integrated else "discrete: used by default"
            print(f"speakers only: {d.name} ({d.driver}), nemo-speech's vulkan:{d.index}, {use}"
                  f"{_coopmat(supervisor.device_attempts(d))}")
    if all(d.integrated for d in listed):
        print("no discrete GPU for nemo-speech: by default speakers are found on the CPU")


def voiceprints_line() -> str:
    """Whether voiceprints can be made, on the CPU, and with which onnxruntime; or why not."""
    try:
        versions = voiceprint.Embedder.versions()
    except voiceprint.VoicesUnavailable as e:
        return f"voiceprints: {e}"
    return f"voiceprints: on the CPU, with onnxruntime {versions['onnxruntime']}"


def show_settings(source: Path | None, out: Path | None, console: Console) -> int:
    """`settings`: writes the template of the data folder's settings.toml, or with `source` that of its project folder
    (project_folder(), which may refuse it), unless the file is there; then prints the settings in effect for every
    video, or for that one, and where each comes from. A settings file that cannot be used raises SettingsError, before
    anything is written."""
    _stdout_escapes()
    user = paths.data_dir() / settings.FILE
    project = None
    if source is not None:
        source = Path(os.path.abspath(source))
        if not source.is_file():
            raise FileNotFoundError(f"{source}: no such file")
        project = pipeline.project_folder(source, out, console.report) / settings.FILE
    elif out is not None:
        raise ValueError("-o is a video's project folder: give the video too")
    path = project or user
    chosen = settings.load(user, project)  # the template written below changes nothing
    if settings.create(path, video=project is not None):
        print(f"{path}: written, every setting in it commented out at its default; to change one, remove the \"# \" "
              "before its line and edit its value")
    else:
        print(f"{path}: there already, left as it is")
    for name, value in settings.flat(chosen.settings).items():
        origin = chosen.origins.get(name)
        print(f"{name} = {settings.shown(value)}  ({'default' if origin is None else f'from {origin}'})")
    return 0


def _stdout_escapes() -> None:
    # Redirected on Windows, stdout writes the ANSI code page and fails on a character outside it (a name, a path):
    # such a character is written as \uXXXX instead, as stderr writes it
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")


def voices(args, console: Console) -> int:
    """`voices list`, `voices add`, `voices rename` and `voices remove`; list and add --file read the data folder's
    settings.toml alone. remove asks first, on a terminal, unless --yes; elsewhere it needs --yes."""
    if args.action == "list":
        values = settings.load(paths.data_dir() / settings.FILE).settings
        found = library.read()
        for name in found.unreadable:
            console.report(f"warning: {found.folder / name} {found.why(name)}: left out")
        _stdout_escapes()
        for line in library.listing(found, values.voices.same_person_min_score):
            print(line)
    elif args.action == "add" and args.project is not None:
        pipeline.add_from_project(args.person, args.project, args.speaker, args.same_person, console.report,
                                  args.models_dir or paths.models_dir(), console.progress)
    elif args.action == "add":
        pipeline.add_from_file(args.person, args.file, args.ranges, args.same_person,
                               args.models_dir or paths.models_dir(), console.report)
    elif args.action == "rename":
        pipeline.rename_person(args.old, args.new, console.report)
    else:
        person = library.read().find(args.person)
        if person is None:
            raise ValueError(f"{args.person} is not in the voice library")
        if not args.yes:
            if sys.stdin is None or not sys.stdin.isatty():
                raise ValueError(f"removing {person.name} cannot be undone: run it in a terminal to be asked, or add "
                                 "--yes")
            console.end_line()
            print(f"remove {person.name} and every sample of their voice from the voice library? [y/N] ", end="",
                  file=console.stream, flush=True)
            if sys.stdin.readline().strip().lower() not in ("y", "yes"):
                raise ValueError(f"{person.name} is not removed")
        pipeline.remove_person(person.name, console.report)
    return 0


def run(args, console: Console) -> int:
    if args.command == "settings":  # needs no engine
        return show_settings(args.source, args.out, console)
    if args.command == "name":  # nor these
        change = None if args.speaker is None and not args.register else pipeline.Change(
            args.speaker, args.person, args.register, args.same_person, args.refuse, args.unnamed, args.auto)
        pipeline.name_project(args.project, change, console.report, args.models_dir or paths.models_dir(),
                              console.progress)
        return 0
    if args.command == "voices":
        return voices(args, console)
    server = paths.whisper_server(args.whisper_server)
    # Before anything is written or listed: a path given and not found is an error, not a run without speakers
    nemo_bin = paths.nemo_speech(args.nemo_speech) if getattr(args, "speakers", True) else None
    if args.command == "devices":
        gpus = supervisor.gpu_attempts(server, console.report, lister=vulkan.list_devices)
        for n, attempts in enumerate(gpus):
            d = attempts[0].device
            kind = f"integrated: used only with --device gpu:{n}" if d.integrated else "discrete"
            print(f"gpu:{n}  {d.name} ({d.driver}), {kind}{_coopmat(attempts)}")
        if not any(not attempts[0].device.integrated for attempts in gpus):
            print("no discrete GPU: by default transcription runs on the CPU")
        speaker_devices(nemo_bin, [attempts[0].device for attempts in gpus], console)
        print(voiceprints_line())
        return 0
    pipeline.transcribe_video(args.source, args.out, server, args.models_dir or paths.models_dir(), args.model,
                              args.language, args.device, report=console.report, progress=console.progress,
                              redo=args.redo, nemo_bin=nemo_bin, speakers=args.speakers)
    return 0
