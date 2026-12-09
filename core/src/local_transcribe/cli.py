"""Command line: `local-transcribe transcribe VIDEO`, `local-transcribe devices`, and `local-transcribe VIDEO`, which
is what a video dropped on the executable gives."""
import argparse
import ctypes
import re
import signal
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from local_transcribe import paths, pipeline, proc, supervisor, vulkan, whisper

COMMANDS = ("transcribe", "devices")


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
    t.add_argument("--whisper-server", help="path of the whisper-server binary")
    t.add_argument("--models-dir", type=Path, help="where models are kept (default: the app's data folder)")
    t.add_argument("--redo", action="store_true", help="extract and transcribe again, even when the project folder "
                                                       "holds a result of the same audio, engine, model and settings "
                                                       "(on the CPU with --model auto, also one of the GPU model, then "
                                                       "replaced by the CPU model's); needed after replacing the video "
                                                       "with another file of the same name, size and modification time")
    d = sub.add_parser("devices", help="the GPUs whisper-server can use, in the order --device gpu:N counts them")
    d.add_argument("--whisper-server", help="path of the whisper-server binary")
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


def run(args, console: Console) -> int:
    server = paths.whisper_server(args.whisper_server)
    if args.command == "devices":
        gpus = supervisor.gpu_attempts(server, console.report, lister=vulkan.list_devices)
        for n, attempts in enumerate(gpus):
            d = attempts[0].device
            kind = f"integrated: used only with --device gpu:{n}" if d.integrated else "discrete"
            coopmat = (", tried with cooperative matrices on, then off if that fails" if len(attempts) > 1
                       else ", cooperative matrices off" if "GGML_VK_DISABLE_COOPMAT" in attempts[0].env else "")
            print(f"gpu:{n}  {d.name} ({d.driver}), {kind}{coopmat}")
        if not any(not attempts[0].device.integrated for attempts in gpus):
            print("no discrete GPU: by default transcription runs on the CPU")
        return 0
    pipeline.transcribe_video(args.source, args.out, server, args.models_dir or paths.models_dir(), args.model,
                              args.language, args.device, report=console.report, progress=console.progress,
                              redo=args.redo)
    return 0
