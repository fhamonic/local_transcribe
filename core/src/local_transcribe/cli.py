"""Command line: `local-transcribe transcribe VIDEO`, `local-transcribe devices`, `local-transcribe settings [VIDEO]`,
and `local-transcribe VIDEO`, which is what a video dropped on the executable gives."""
import argparse
import ctypes
import os
import re
import signal
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from local_transcribe import diarize, nemo, paths, pipeline, proc, settings, supervisor, voiceprint, vulkan, whisper
from local_transcribe.proc import EngineError

COMMANDS = ("transcribe", "devices", "settings")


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
    return p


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
        args = parser().parse_args(argv)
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
    # Redirected on Windows, stdout writes the ANSI code page and fails on a character outside it (a name, a path):
    # such a character is written as \uXXXX instead, as stderr writes it
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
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


def run(args, console: Console) -> int:
    if args.command == "settings":  # needs no engine
        return show_settings(args.source, args.out, console)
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
