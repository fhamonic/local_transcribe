"""Microsoft's Visual C++ runtime: which copy counts, and what a run says when Windows finds none, or too old a one. In
a bundle, which holds it, that is an archive to extract again; from source, a package to install."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_bundle
from local_transcribe import cli, media, nemo, proc, supervisor, vcruntime, voiceprint, vulkan

INSTALL = f"Install it: {vcruntime.LINK}"
NOT_FOUND = "exit code 0xC0000135: a DLL it needs is missing"
RUNTIME = (*vcruntime.ENGINE_DLLS, "msvcp140_1.dll")
BUNDLED = {"runtime/python": ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"),
           "engines/whisper": (*vcruntime.ENGINE_DLLS, "ggml.dll"), "engines/nemo/bin": vcruntime.ENGINE_DLLS,
           "engines/ffmpeg": ("avcodec-63.dll",)}


@pytest.fixture
def windows(monkeypatch, tmp_path):
    """A Windows whose System32 and python.exe's folder are folders to fill: System32 holds every DLL at first. A copy
    is of 14.44 unless `versions` says otherwise. A name in `first` is loaded from there, whatever the folders hold."""
    w = SimpleNamespace(system32=tmp_path / "System32", python=tmp_path / "python", versions={}, first={})
    w.system32.mkdir()
    w.python.mkdir()
    for name in (*RUNTIME, vcruntime.VULKAN):
        (w.system32 / name).touch()

    def loaded(name="msvcp140.dll"):
        found = [w.first.get(name), w.python / name, w.system32 / name]
        return next((p for p in found if p is not None and p.is_file()), None)
    monkeypatch.setattr(vcruntime, "system32", lambda: w.system32)
    monkeypatch.setattr(vcruntime, "loaded", loaded)
    monkeypatch.setattr(vcruntime, "version", lambda dll: w.versions.get(dll, (14, 44, 35211, 0)))
    return w


@pytest.fixture
def clean(windows):
    """As on a Windows where nobody installed the runtime: only the graphics driver's DLL."""
    for name in RUNTIME:
        (windows.system32 / name).unlink()
    return windows


@pytest.fixture
def bundle(windows, tmp_path, monkeypatch):
    """A whole bundle that the core runs from."""
    files = [f"{folder}/{name}" for folder, names in BUNDLED.items() for name in names]
    root = make_bundle(tmp_path / "bundle", monkeypatch, files=dict.fromkeys([*files, "engines/whisper/LICENSE"], "0"))
    for file in (*files, "engines/whisper/whisper-server.exe", "engines/nemo/bin/nemo-speech.exe",
                 "engines/ffmpeg/ffmpeg.exe"):
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).touch()
    windows.python = root / "runtime/python"
    return root


def test_this_systems_own_runtime_is_read():
    if sys.platform != "win32":
        assert vcruntime.missing(RUNTIME) == [] and vcruntime.loaded() is None and vcruntime.version(Path("x")) is None
        assert vcruntime.unfit_for_onnxruntime() is None
        return
    assert vcruntime.missing(("kernel32.dll", "no such.dll")) == ["no such.dll"]
    assert vcruntime.loaded("no such.dll") is None
    kernel32 = vcruntime.loaded("kernel32.dll")
    assert kernel32.is_file() and kernel32.name.lower() == "kernel32.dll" and vcruntime.version(kernel32)
    copy = vcruntime.loaded()
    if copy is None:
        assert vcruntime.missing(("msvcp140.dll",))
    else:
        assert vcruntime.version(copy)[0] == 14


def test_from_source_an_engine_that_lacks_the_runtime_says_what_to_install(windows, tmp_path):
    server = tmp_path / "engines/whisper-server.exe"
    server.parent.mkdir()
    assert proc.exit_reason(0xC0000135, server) == f"{NOT_FOUND} (the VC++ runtime?)"
    (windows.system32 / "msvcp140.dll").unlink()
    (windows.system32 / "vcomp140.dll").unlink()
    (windows.system32 / "msvcp140_1.dll").unlink()  # onnxruntime's need, not the engines'
    assert proc.exit_reason(0xC0000135, server) == (
        f"{NOT_FOUND}: msvcp140.dll and vcomp140.dll, of Microsoft's Visual C++ runtime. {INSTALL}")
    (server.parent / "msvcp140.dll").touch()  # beside the program, Windows finds it
    assert proc.exit_reason(0xC0000135, server) == (
        f"{NOT_FOUND}: vcomp140.dll, of Microsoft's Visual C++ runtime. {INSTALL}")


def test_an_engine_that_lacks_the_vulkan_loader_is_told_apart(clean, tmp_path):
    (clean.system32 / "vulkan-1.dll").unlink()
    for name in vcruntime.ENGINE_DLLS:
        (tmp_path / name).touch()  # as NVIDIA's package has them
    driver = "vulkan-1.dll, which the graphics driver installs: install or update the driver"
    assert proc.exit_reason(0xC0000135, tmp_path / "nemo-speech.exe", vulkan=True) == f"{NOT_FOUND}: {driver}"
    assert "vulkan" not in proc.exit_reason(0xC0000135, tmp_path / "whisper-server.exe")  # it starts without it
    (tmp_path / "vcomp140.dll").unlink()
    assert proc.exit_reason(0xC0000135, tmp_path / "nemo-speech.exe", vulkan=True) == (
        f"{NOT_FOUND}: vcomp140.dll, of Microsoft's Visual C++ runtime. {INSTALL}; and {driver}")


@pytest.mark.parametrize("ask", [nemo.version, nemo.list_devices])
def test_a_nemo_speech_that_does_not_start_for_want_of_the_vulkan_loader_says_so(windows, monkeypatch, tmp_path, ask):
    monkeypatch.setattr(proc, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0xC0000135, "", ""))
    (windows.system32 / "vulkan-1.dll").unlink()
    with pytest.raises(RuntimeError, match="vulkan-1.dll, which the graphics driver installs"):
        ask(tmp_path / "nemo-speech.exe")


def test_in_a_bundle_a_dll_that_is_gone_means_extracting_it_again(clean, bundle, tmp_path):
    server, nemo_speech = bundle / "engines/whisper/whisper-server.exe", bundle / "engines/nemo/bin/nemo-speech.exe"
    assert proc.exit_reason(0xC0000135, server) == f"{NOT_FOUND}. {vcruntime.EXTRACT}"
    for name in ("ggml.dll", "vcomp140.dll", "LICENSE"):
        (bundle / "engines/whisper" / name).unlink(missing_ok=True)
    assert proc.exit_reason(0xC0000135, str(server)) == f"{NOT_FOUND}: vcomp140.dll and ggml.dll. {vcruntime.EXTRACT}"
    (clean.system32 / "vulkan-1.dll").unlink()
    assert proc.exit_reason(0xC0000135, nemo_speech, vulkan=True) == (
        f"{NOT_FOUND}: vulkan-1.dll, which the graphics driver installs: install or update the driver")
    # An engine given with --whisper-server is not the bundle's
    assert INSTALL in proc.exit_reason(0xC0000135, tmp_path / "mine/whisper-server.exe")


def test_a_dll_that_is_too_old(windows, bundle, tmp_path):
    engines, reason = bundle / "engines", "exit code 0xC0000139: a DLL it needs is too old"
    assert proc.exit_reason(0xC0000139, tmp_path / "whisper-server.exe") == (
        f"{reason} (Microsoft's Visual C++ runtime?). Install the current one: {vcruntime.LINK}")
    assert proc.exit_reason(0xC0000139, engines / "whisper/whisper-server.exe") == f"{reason}. {vcruntime.EXTRACT}"
    assert proc.exit_reason(0xC0000139, engines / "nemo/bin/nemo-speech.exe", vulkan=True) == (
        f"{reason} (vulkan-1.dll?). Update the graphics driver")


@pytest.mark.parametrize("folder, fail", [
    ("engines/whisper", lambda b: vulkan.list_devices(b / "engines/whisper/whisper-server.exe")),
    ("engines/whisper", lambda b: pytest.fail(supervisor.Server(
        "", supervisor.Attempt("CPU"), SimpleNamespace(args=[str(b / "engines/whisper/whisper-server.exe")],
                                                       returncode=0xC0000135), Path("x.log"), "").exit_reason())),
    ("engines/nemo/bin", lambda b: nemo.version(b / "engines/nemo/bin/nemo-speech.exe")),
    ("engines/nemo/bin", lambda b: nemo.list_devices(b / "engines/nemo/bin/nemo-speech.exe")),
    ("engines/ffmpeg", lambda b: media.version()),
    ("engines/ffmpeg", lambda b: media.probe(Path("talk.mp4"))),
], ids=["whisper-server's devices", "whisper-server", "nemo-speech's version", "nemo-speech's devices", "ffmpeg",
        "ffprobe"])
def test_each_program_is_looked_at_where_it_is(clean, bundle, monkeypatch, folder, fail):
    monkeypatch.setattr(proc, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0xC0000135, "", ""))
    monkeypatch.setattr(media, "tool", lambda name: str(bundle / f"engines/ffmpeg/{name}.exe"))
    gone = BUNDLED[folder][0]
    (bundle / folder / gone).unlink()
    with pytest.raises((RuntimeError, pytest.fail.Exception)) as e:
        fail(bundle)
    assert f"{NOT_FOUND}: {gone}. {vcruntime.EXTRACT}" in str(e.value) and vcruntime.LINK not in str(e.value)


def test_a_whisper_server_that_lists_no_gpu_for_want_of_a_dll_of_the_bundle_says_so(bundle, monkeypatch):
    monkeypatch.setattr(proc, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "usage:", ""))
    server = bundle / "engines/whisper/whisper-server.exe"
    assert vulkan.list_devices(server) == []
    (server.parent / "ggml.dll").unlink()
    with pytest.raises(vulkan.ListingFailed) as e:  # the run goes on, on the CPU
        vulkan.list_devices(server)
    assert str(e.value) == f"{server} lacks ggml.dll. {vcruntime.EXTRACT}"
    assert vulkan.list_devices(server, {"VK_DRIVER_FILES": "another.json"}) == []  # told once


def refused(monkeypatch) -> str:
    """Why voiceprints cannot be made, said before a package is imported."""
    def import_module(name):
        pytest.fail(f"{name} was imported")
    monkeypatch.setattr(voiceprint.importlib, "import_module", import_module)
    with pytest.raises(voiceprint.VoicesUnavailable) as e:
        voiceprint.Embedder.versions()
    return str(e.value)


def test_from_source_voiceprints_are_refused_without_the_runtime_or_with_an_old_one(windows, monkeypatch):
    installed = windows.system32 / "msvcp140.dll"
    windows.versions[installed] = (14, 37, 32825, 0)
    assert refused(monkeypatch) == (
        f"{installed}, of Microsoft's Visual C++ runtime, is 14.37.32825.0, and onnxruntime needs 14.38 or later. "
        f"Install the current one: {vcruntime.LINK}")
    (windows.system32 / "msvcp140_1.dll").unlink()
    assert refused(monkeypatch) == f"msvcp140_1.dll, of Microsoft's Visual C++ runtime, is missing. {INSTALL}"


def test_a_runtime_that_onnxruntime_takes_is_not_refused(windows):
    (windows.system32 / "vcomp140.dll").unlink()  # whisper-server's need, not onnxruntime's
    for version in ((14, 38, 33135, 0), (14, 52, 37029, 0), None):  # None: a version that cannot be read
        windows.versions[windows.system32 / "msvcp140.dll"] = version
        assert vcruntime.unfit_for_onnxruntime() is None


@pytest.mark.parametrize("system32", ["empty", "old"])
def test_the_bundles_own_runtime_is_enough_whatever_system32_holds(clean, bundle, system32):
    if system32 == "old":
        for name in RUNTIME:
            (clean.system32 / name).touch()
            clean.versions[clean.system32 / name] = (14, 28, 29910, 0)
    assert vcruntime.unfit_for_onnxruntime() is None


def test_in_a_bundle_that_lost_its_runtime_voiceprints_ask_for_it_to_be_extracted_again(clean, bundle, monkeypatch):
    for name in vcruntime.ONNXRUNTIME_DLLS:
        (bundle / "runtime/python" / name).unlink()
    assert refused(monkeypatch) == (
        f"msvcp140.dll, of Microsoft's Visual C++ runtime, is missing. {vcruntime.EXTRACT}")
    for name in vcruntime.ONNXRUNTIME_DLLS:  # Windows then finds these, which are too old
        (clean.system32 / name).touch()
    clean.versions[clean.system32 / "msvcp140.dll"] = (14, 28, 29910, 0)
    assert refused(monkeypatch).endswith(f"is 14.28.29910.0, and onnxruntime needs 14.38 or later. {vcruntime.EXTRACT}")
    clean.versions.clear()  # or new enough: they do
    assert vcruntime.unfit_for_onnxruntime() is None


def test_an_old_copy_that_windows_took_before_the_bundles_is_named(windows, bundle, monkeypatch, tmp_path):
    (tmp_path / "msvcp140.dll").touch()
    for other, advice in (
            (windows.system32, f"Install the current one: {vcruntime.LINK}"),
            (tmp_path, "Another program brought this copy, and Microsoft's package does not replace it: update that "
                       "program")):
        copy = windows.first["msvcp140.dll"] = other / "msvcp140.dll"
        windows.versions[copy] = (14, 28, 29910, 0)
        assert refused(monkeypatch) == (
            f"{copy}, of Microsoft's Visual C++ runtime, is 14.28.29910.0, and onnxruntime needs 14.38 or later. "
            f"{advice}")


def test_version_names_the_copy_that_this_process_loads(clean, bundle):
    copy = bundle / "runtime/python/msvcp140.dll"
    clean.versions[copy] = (14, 52, 37029, 0)
    assert cli.version().splitlines()[-1] == f"Visual C++ runtime 14.52.37029.0, {copy}"
    copy.unlink()
    assert cli.version().splitlines()[-1] == "Visual C++ runtime not found"
