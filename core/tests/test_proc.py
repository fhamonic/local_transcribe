"""The Windows parts run here against a stand-in for kernel32: what they call, with which values."""
import ctypes
import subprocess
import sys

import pytest

from local_transcribe import proc


def test_replace_waits_out_a_short_lock(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.part", tmp_path / "a"
    src.write_text("new")
    dst.write_text("old")
    real, calls = proc.os.replace, []

    def locked_twice(a, b):
        calls.append(a)
        if len(calls) <= 2:
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        real(a, b)

    monkeypatch.setattr(proc, "REPLACE_WAITS_S", (0,) * 9)
    monkeypatch.setattr(proc.os, "replace", locked_twice)
    proc.replace(src, dst)
    assert len(calls) == 3 and dst.read_text() == "new" and not src.exists()


def test_replace_gives_up_after_its_tries(tmp_path, monkeypatch):
    calls = []

    def locked(a, b):
        calls.append(a)
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(proc, "REPLACE_WAITS_S", (0,) * 9)
    monkeypatch.setattr(proc.os, "replace", locked)
    with pytest.raises(PermissionError):
        proc.replace(tmp_path / "a.part", tmp_path / "a")
    assert len(calls) == 10


class Kernel32:
    def __init__(self, error_mode=0x0004, refused=()):
        self.calls, self.error_mode, self.refused = [], error_mode, refused

    def GetErrorMode(self):
        return self.error_mode

    def SetErrorMode(self, mode):
        self.calls.append(("SetErrorMode", mode))

    def CreateJobObjectW(self, attributes, name):
        self.calls.append(("CreateJobObjectW",))
        return 0x1234

    def SetInformationJobObject(self, job, info_class, info, size):
        limits = ctypes.cast(info, ctypes.POINTER(proc._ExtendedLimits)).contents
        self.calls.append(("SetInformationJobObject", job, info_class, limits.BasicLimitInformation.LimitFlags, size))
        return 1

    def AssignProcessToJobObject(self, job, handle):
        self.calls.append(("AssignProcessToJobObject", job, handle))
        return 0 if handle in self.refused else 1


def test_error_dialogs_are_turned_off_on_windows(monkeypatch):
    k = Kernel32()
    monkeypatch.setattr(proc, "WINDOWS", True)
    monkeypatch.setattr(proc, "_kernel32", lambda: k)
    proc.suppress_error_dialogs()
    assert k.calls == [("SetErrorMode", 0x8007)]  # the inherited bit 0x0004 kept


def layout(structure) -> list[tuple]:
    return [(name, getattr(structure, name).offset, getattr(structure, name).size) for name, _ in structure._fields_]


@pytest.mark.skipif(ctypes.sizeof(ctypes.c_void_p) != 8, reason="the layout checked is the 64-bit one")
def test_the_job_limits_have_windows_layout():
    # Offsets and sizes in JOBOBJECT_BASIC_LIMIT_INFORMATION and JOBOBJECT_EXTENDED_LIMIT_INFORMATION on x64 Windows
    assert layout(proc._BasicLimits) == [
        ("PerProcessUserTimeLimit", 0, 8), ("PerJobUserTimeLimit", 8, 8), ("LimitFlags", 16, 4),
        ("MinimumWorkingSetSize", 24, 8), ("MaximumWorkingSetSize", 32, 8), ("ActiveProcessLimit", 40, 4),
        ("Affinity", 48, 8), ("PriorityClass", 56, 4), ("SchedulingClass", 60, 4)]
    assert layout(proc._ExtendedLimits) == [
        ("BasicLimitInformation", 0, 64), ("IoInfo", 64, 48), ("ProcessMemoryLimit", 112, 8),
        ("JobMemoryLimit", 120, 8), ("PeakProcessMemoryUsed", 128, 8), ("PeakJobMemoryUsed", 136, 8)]
    assert ctypes.sizeof(proc._ExtendedLimits) == 144


def test_children_go_into_one_job_killed_when_the_core_ends(monkeypatch):
    k = Kernel32()
    monkeypatch.setattr(proc, "_kernel32", lambda: k)
    monkeypatch.setattr(proc, "_job", None)
    for handle in (11, 12):
        assert proc._tie_to_core(type("Process", (), {"_handle": handle})()) is True
    assert k.calls == [("CreateJobObjectW",), ("SetInformationJobObject", 0x1234, 9, 0x2000, 144),
                       ("AssignProcessToJobObject", 0x1234, 11), ("AssignProcessToJobObject", 0x1234, 12)]


def test_a_child_windows_refuses_to_put_in_the_job_is_flagged(monkeypatch):
    k = Kernel32(refused=(13,))
    monkeypatch.setattr(proc, "_kernel32", lambda: k)
    monkeypatch.setattr(proc, "_job", None)
    assert proc._tie_to_core(type("Process", (), {"_handle": 13})()) is False


def test_popen_ties_the_child_on_windows(monkeypatch):
    tied = []
    monkeypatch.setattr(proc, "WINDOWS", True)
    monkeypatch.setattr(proc, "LINUX", False)
    monkeypatch.setattr(proc, "_tie_to_core", lambda p: tied.append(p) or False)
    child = proc.popen([sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL)
    child.wait()
    assert tied == [child] and child.tied_to_core is False
