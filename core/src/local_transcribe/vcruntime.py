"""Microsoft's Visual C++ runtime, which the engines and onnxruntime need on Windows: which of its DLLs are missing, the
copy that this process loads, and what a run says of them. A bundle holds them beside its programs; for a core run from
source, the user installs Microsoft's package. Off Windows, nothing is missing."""
import ctypes
import json
import os
import posixpath
import sys
from pathlib import Path

from local_transcribe import paths

LINK = "https://aka.ms/vc14/vc_redist.x64.exe"
EXTRACT = "Extract the archive of local-transcribe again"
ENGINE_DLLS = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll")
VULKAN = "vulkan-1.dll"  # the Vulkan loader, without which nemo-speech does not start
# onnxruntime 1.23 never initialises its mutexes, and a runtime before 14.38 locks such a mutex through a null pointer:
# it would take the whole core down, since it is loaded in its process
ONNXRUNTIME_DLLS, ONNXRUNTIME_NEEDS = ("msvcp140.dll", "msvcp140_1.dll"), (14, 38)


def system32() -> Path | None:
    """Where Windows looks for a program's DLLs after its own folder; None off Windows."""
    return Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32" if sys.platform == "win32" else None


def missing(dlls, beside: Path | None = None) -> list[str]:
    """Those of `dlls` that are neither in the folder `beside`, the program's own, nor in System32."""
    system = system32()
    folders = [f for f in (beside, system) if f is not None]
    return [name for name in dlls if system is not None and not any((f / name).is_file() for f in folders)]


def loaded(name: str = ONNXRUNTIME_DLLS[0]) -> Path | None:
    """The copy of `name` that onnxruntime gets in this process; None when there is none, and off Windows.

    It is loaded to find out. By its name alone, ctypes has Windows look where it looks for what an extension module
    needs: python.exe's folder, then System32. It stays loaded on purpose: Windows gives a DLL already loaded to
    whatever asks for that name next, so onnxruntime gets the very copy that was looked at."""
    if sys.platform != "win32":
        return None
    try:
        module = ctypes.WinDLL(name)
    except OSError:
        return None
    path = ctypes.create_unicode_buffer(32768)
    # c_void_p: passed as a plain number, the handle would lose its upper half
    if not ctypes.WinDLL("kernel32").GetModuleFileNameW(ctypes.c_void_p(module._handle), path, len(path)):
        return None
    return Path(path.value)


def version(dll: Path) -> tuple[int, ...] | None:
    """The version of a DLL's file, such as (14, 44, 35211, 0); None off Windows, and when it has none to read."""
    if sys.platform != "win32":
        return None
    api, path = ctypes.WinDLL("version"), str(dll)
    size = api.GetFileVersionInfoSizeW(path, None)
    data = ctypes.create_string_buffer(size)
    found, length = ctypes.POINTER(ctypes.c_uint32)(), ctypes.c_uint32()
    if not size or not api.GetFileVersionInfoW(path, 0, size, data) or not api.VerQueryValueW(
            data, "\\", ctypes.byref(found), ctypes.byref(length)):
        return None
    high, low = found[2], found[3]  # VS_FIXEDFILEINFO's dwFileVersionMS and dwFileVersionLS
    return high >> 16, high & 0xFFFF, low >> 16, low & 0xFFFF


def described() -> str:
    """The copy this process loads, for a report of a problem."""
    copy = loaded()
    if copy is None:
        return "Visual C++ runtime not found"
    return f"Visual C++ runtime {_dotted(version(copy))}, {copy}"


def unfit_for_onnxruntime() -> str | None:
    """Why onnxruntime must not be loaded here; None when it can be."""
    if system32() is None:
        return None
    app = paths.app_dir()
    # The first alone: msvcp140_1.dll, whole or not, does not load without msvcp140.dll
    lacking = next((name for name in ONNXRUNTIME_DLLS if loaded(name) is None), None)
    if lacking:
        return (f"{lacking}, of Microsoft's Visual C++ runtime, is missing. "
                + (f"Install it: {LINK}" if app is None else EXTRACT))
    copy = loaded()
    found = version(copy)
    if found is None or found[:2] >= ONNXRUNTIME_NEEDS:
        return None
    if app is not None and not (app / "runtime/python" / copy.name).is_file():
        advice = EXTRACT
    elif copy.parent == system32():  # taken before the bundle's own, if this is a bundle
        advice = f"Install the current one: {LINK}"
    else:
        advice = "Another program brought this copy, and Microsoft's package does not replace it: update that program"
    return (f"{copy}, of Microsoft's Visual C++ runtime, is {_dotted(found)}, and onnxruntime needs "
            f"{_dotted(ONNXRUNTIME_NEEDS)} or later. {advice}")


def not_found(program: str | os.PathLike | None, vulkan: bool) -> str:
    """What follows "a DLL it needs is missing" when Windows could not start `program`: which one, and what to do.
    `vulkan`: the program does not start without the Vulkan loader."""
    folder = None if program is None else Path(program).parent
    gone, said = lost(program), []
    if gone:
        said.append(f"{_and(gone)}. {EXTRACT}")
    elif gone is None and missing(ENGINE_DLLS, folder):
        said.append(f"{_and(missing(ENGINE_DLLS, folder))}, of Microsoft's Visual C++ runtime. Install it: {LINK}")
    if vulkan and missing((VULKAN,), folder):
        said.append(f"{VULKAN}, which the graphics driver installs: install or update the driver")
    if said:
        return ": " + "; and ".join(said)
    return " (the VC++ runtime?)" if gone is None else f". {EXTRACT}"


def too_old(program: str | os.PathLike | None, vulkan: bool) -> str:
    """What follows "a DLL it needs is too old", as not_found()."""
    if vulkan:  # it comes with its own copies of the runtime
        return f" ({VULKAN}?). Update the graphics driver"
    if lost(program) is None:
        return f" (Microsoft's Visual C++ runtime?). Install the current one: {LINK}"
    return f". {EXTRACT}"


def lost(program: str | os.PathLike | None) -> list[str] | None:
    """The DLLs that a bundle held beside `program`, by its bundle.json, and that are gone (an antivirus took them, the
    archive was not extracted whole); None for a program that is not of the bundle this core runs from."""
    app = paths.app_dir()
    if app is None or program is None:
        return None
    app, folder = Path(os.path.abspath(app)), Path(os.path.abspath(program)).parent
    if not folder.is_relative_to(app):
        return None
    try:
        files = json.loads((app / "bundle.json").read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError):
        return []
    there = folder.relative_to(app).as_posix()
    return [posixpath.basename(file) for file in files if posixpath.dirname(file) == there
            and file.lower().endswith(".dll") and not (app / file).is_file()]


def _dotted(numbers: tuple[int, ...] | None) -> str:
    return ".".join(map(str, numbers)) if numbers else "of an unknown version"


def _and(names: list[str]) -> str:
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
