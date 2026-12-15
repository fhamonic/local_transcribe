"""What a front end in this process sets up around a run: error dialogs off before any engine starts (prepare()), the
signals that would end Python without its finally blocks, whether the process is alone on its console, and stdout's
escapes for the characters its code page lacks. cli.py uses each of them."""
import ctypes
import signal
import sys
import threading
from contextlib import contextmanager

from local_transcribe import proc


def prepare() -> None:
    """Once at startup, before any child starts: proc.suppress_error_dialogs()."""
    proc.suppress_error_dialogs()


def _on_signal(signum, frame):
    raise SystemExit(128 + signum)


@contextmanager
def signals_end_the_run():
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


def own_console() -> bool:
    """True on Windows when no other process shares this console: Explorer opened it for a file dropped on the
    executable, and closes it, messages included, as soon as the process ends. A launcher in front of Python (pip's
    script .exe, a venv's python.exe, PyInstaller's one-file bootloader) shares the console too: only a one-process
    build gets the pause."""
    if not proc.WINDOWS:
        return False
    ids = (ctypes.c_uint32 * 2)()
    return ctypes.WinDLL("kernel32").GetConsoleProcessList(ids, 2) == 1


def stdout_escapes() -> None:
    # Redirected on Windows, stdout writes the ANSI code page and fails on a character outside it (a name, a path):
    # such a character is written as \uXXXX instead, as stderr writes it
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
