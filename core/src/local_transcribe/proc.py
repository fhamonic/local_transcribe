"""Child processes (ffprobe, ffmpeg, whisper-server): no console window, output decoded as UTF-8, and engines that die
with the core, however the core ends."""
import ctypes
import os
import signal
import subprocess
import sys
import time

from local_transcribe import vcruntime

WINDOWS = sys.platform == "win32"
LINUX = sys.platform.startswith("linux")
# Under a host without a console (pythonw, a GUI sidecar), Windows opens a new console window for each console program
NO_WINDOW = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
STATUS_DLL_NOT_FOUND = 0xC0000135
STATUS_ENTRYPOINT_NOT_FOUND = 0xC0000139


class EngineError(RuntimeError):
    pass


def run(cmd: list[str], timeout: float | None = None, **kwargs) -> subprocess.CompletedProcess:
    """subprocess.run for a short-lived tool, its output captured as text. ffprobe writes UTF-8 whatever the system
    code page, and a Chinese or Japanese code page breaks the escaped backslashes of a Windows path in its JSON."""
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
                          creationflags=NO_WINDOW, timeout=timeout, **kwargs)


def popen(cmd: list[str], **kwargs) -> subprocess.Popen:
    """subprocess.Popen for a child that must not outlive the core, even when the core is killed or its console
    closed: an orphaned whisper-server keeps its GPU memory. On Linux the child is killed when the *thread* that
    started it ends, not the process: start it from a thread that lives as long as the child."""
    if LINUX:
        kwargs["preexec_fn"] = _die_with_parent()
    process = subprocess.Popen(cmd, creationflags=NO_WINDOW, **kwargs)
    if WINDOWS:
        process.tied_to_core = _tie_to_core(process)
    return process


def stop(process: subprocess.Popen) -> None:
    """Asks `process` to end, and kills it if it has not within 2 s. Does nothing to a process that has ended."""
    try:
        process.terminate()
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # Also reached when a second Ctrl+C lands in the wait: a hung engine must not keep the GPU
        if process.poll() is None:
            process.kill()
            process.wait()


def exit_reason(code: int, program: str | os.PathLike | None = None, vulkan: bool = False) -> str:
    """How a process ended, in words. `program` is what ran, which the words about a DLL are for; `vulkan`: it does not
    start without the Vulkan loader."""
    if code == STATUS_DLL_NOT_FOUND:
        return f"exit code 0xC0000135: a DLL it needs is missing{vcruntime.not_found(program, vulkan)}"
    if code == STATUS_ENTRYPOINT_NOT_FOUND:
        return f"exit code 0xC0000139: a DLL it needs is too old{vcruntime.too_old(program, vulkan)}"
    if code > 0xFFFF:  # a Windows NTSTATUS
        return f"exit code 0x{code:08X}"
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            pass
    return f"exit code {code}"


REPLACE_WAITS_S = (0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5)


def replace(src, dst) -> None:
    """os.replace that waits out a short lock: on Windows it fails while a program holds either file open without
    FILE_SHARE_DELETE (an antivirus or OneDrive reading a new file, a player holding the old one)."""
    for wait in REPLACE_WAITS_S:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(wait)
    os.replace(src, dst)


SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX = 0x0001, 0x0002, 0x8000


def suppress_error_dialogs() -> None:
    """Once at startup, before any child starts. On Windows a missing DLL or a crash in a child otherwise opens a dialog
    box that the windowless child waits on, and the core sees only its own timeouts, minutes later. Children inherit
    the mode."""
    if WINDOWS:
        kernel32 = _kernel32()
        kernel32.SetErrorMode(kernel32.GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX
                              | SEM_NOOPENFILEERRORBOX)


PR_SET_PDEATHSIG = 1


def _die_with_parent():
    # Looked up before the fork: between fork and exec the child must not take a lock another thread may have held
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    parent = os.getpid()

    def in_child():
        prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL))
        if os.getppid() != parent:  # the core died before prctl took effect
            os._exit(1)
    return in_child


# Fixed-width fields: wintypes.DWORD is 8 bytes on Linux, where the layout is tested
class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _ExtendedLimits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_kernel32_dll = None
_job = None


def _kernel32():
    global _kernel32_dll
    if _kernel32_dll is None:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        # HANDLEs are pointer-sized: the default int return type would truncate them
        k.CreateJobObjectW.restype = ctypes.c_void_p
        k.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
        k.SetInformationJobObject.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
        k.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        k.CloseHandle.argtypes = (ctypes.c_void_p,)
        k.GetErrorMode.restype = ctypes.c_uint
        k.SetErrorMode.argtypes = (ctypes.c_uint,)
        _kernel32_dll = k
    return _kernel32_dll


def _tie_to_core(process: subprocess.Popen) -> bool:
    """Puts `process` in a job that Windows closes when the core ends, killing what it holds. Only the core holds the
    job's handle. False where this fails: the child still runs, and would only outlive a killed core."""
    global _job
    k = _kernel32()
    if _job is None:
        job = k.CreateJobObjectW(None, None)
        if not job:
            return False
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits),
                                         ctypes.sizeof(limits)):
            k.CloseHandle(job)
            return False
        _job = job
    return bool(k.AssignProcessToJobObject(_job, int(process._handle)))
