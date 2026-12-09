import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_transcribe import proc, supervisor, vulkan, whisper

# Device lines whisper-server printed on the Milestone 0 machine (RX 7900 GRE and its CPU's integrated Radeon)
RADV = """ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = Radeon RX 7900 GRE (RADV GFX1100) (radv) | uma: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | matrix cores: none
ggml_vulkan: 1 = AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (radv) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | matrix cores: none
"""
AMD = """ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = Radeon RX 7900 GRE (AMD proprietary driver) | uma: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 1 | matrix cores: KHR_coopmat
ggml_vulkan: 1 = AMD Radeon Graphics (AMD proprietary driver) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 1 | matrix cores: none
"""
# The same machine under Windows, CI build 140136e: a field Linux did not print, "(TM)" in a name, and a matrix-cores value
# that is not "none"
WINDOWS = """ggml_vulkan: 0 = AMD Radeon RX 7900 GRE (AMD proprietary driver) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 1 | matrix cores: KHR_coopmat_m1
ggml_vulkan: 1 = AMD Radeon(TM) Graphics (AMD proprietary driver) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 32768 | int dot: 1 | matrix cores: none
"""


def test_parse_devices():
    d = vulkan.parse_devices(RADV)
    assert [(x.index, x.name, x.driver, x.integrated, x.matrix_cores) for x in d] == [
        (0, "Radeon RX 7900 GRE (RADV GFX1100)", "radv", False, "none"),
        (1, "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", "radv", True, "none")]
    amd = vulkan.parse_devices(AMD, {"VK_ICD_FILENAMES": "amd.json"})
    assert amd[0].amd_packaged_driver and amd[0].matrix_cores == "KHR_coopmat"
    assert amd[0].env == {"VK_ICD_FILENAMES": "amd.json"}
    assert vulkan.parse_devices("whisper_init: no GPU found\nload_backend: loaded CPU backend") == []
    win = vulkan.parse_devices(WINDOWS)
    assert [(x.index, x.name, x.integrated, x.matrix_cores, x.coopmat_off_attempt) for x in win] == [
        (0, "AMD Radeon RX 7900 GRE", False, "KHR_coopmat_m1", True), (1, "AMD Radeon(TM) Graphics", True, "none", False)]


def test_clean_env_drops_device_and_library_overrides(monkeypatch):
    # GGML_DISABLE_VULKAN: nemo-speech's ggml would run on the CPU, as if no GPU were there
    dropped = ("LD_LIBRARY_PATH", "GGML_VK_VISIBLE_DEVICES", "GGML_BACKEND_PATH", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES",
               "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE", "VK_INSTANCE_LAYERS", "GGML_DISABLE_VULKAN")
    for var in dropped:
        monkeypatch.setenv(var, "leftover")
    monkeypatch.setenv("HOME_TEST_KEEP", "1")
    env = vulkan.clean_env({"VK_DRIVER_FILES": "x.json"})
    assert not [var for var in dropped if var in env]
    assert env["HOME_TEST_KEEP"] == "1" and env["VK_DRIVER_FILES"] == "x.json"


def test_icd_manifests_are_found_in_the_loader_folders(tmp_path, monkeypatch):
    if not vulkan.sys.platform.startswith("linux"):
        assert vulkan.icd_manifests() == []
        return
    (tmp_path / "data/vulkan/icd.d").mkdir(parents=True)
    (tmp_path / "data/vulkan/icd.d/b.json").write_text("{}")
    (tmp_path / "data/vulkan/icd.d/a.json").write_text("{}")
    for var in ("XDG_CONFIG_HOME", "XDG_CONFIG_DIRS", "XDG_DATA_HOME"):
        monkeypatch.setenv(var, str(tmp_path / "none"))
    monkeypatch.setenv("XDG_DATA_DIRS", str(tmp_path / "data"))
    found = [p for p in vulkan.icd_manifests() if str(p).startswith(str(tmp_path))]
    assert [p.name for p in found] == ["a.json", "b.json"]


def test_candidates_merge_the_drivers_and_put_discrete_and_workaround_free_first(monkeypatch):
    # On Windows other_driver_envs() ignores the driver manifests, and the RADV listing below would never be asked for
    monkeypatch.setattr(vulkan, "sys", SimpleNamespace(platform="linux"))
    lists = {None: vulkan.parse_devices(AMD), "radv.json": vulkan.parse_devices(RADV, {"VK_ICD_FILENAMES": "radv.json"}),
             "amd.json": vulkan.parse_devices(AMD, {"VK_ICD_FILENAMES": "amd.json"})}
    monkeypatch.setattr(vulkan, "icd_manifests", lambda: [Path("radv.json"), Path("amd.json")])
    got = vulkan.candidates(Path("whisper-server"),
                            lister=lambda binary, env: lists[(env or {}).get("VK_ICD_FILENAMES")])
    assert [(d.name.split(" (")[0], d.driver, d.env.get("VK_ICD_FILENAMES")) for d in got] == [
        ("Radeon RX 7900 GRE", "radv", "radv.json"),
        ("Radeon RX 7900 GRE", "AMD proprietary driver", None),
        ("AMD Radeon Graphics", "radv", "radv.json"),
        ("AMD Radeon Graphics", "AMD proprietary driver", None)]


AMD_ON = "Radeon RX 7900 GRE (AMD proprietary driver)"
AMD_OFF = AMD_ON + ", cooperative matrices off"


def both_drivers(monkeypatch):
    """The lister of the Milestone 0 machine on Linux: AMD's driver by default, RADV through its own manifest."""
    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [{"VK_ICD_FILENAMES": "radv.json"}])
    return lambda binary, env: vulkan.parse_devices(RADV if env else AMD, env)


def test_ladder(monkeypatch):
    lister = both_drivers(monkeypatch)
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", True)  # Windows
    auto = supervisor.ladder(Path("whisper-server"), lister=lister)
    # The discrete GPUs only, AMD's driver with cooperative matrices on and then off, then the CPU
    assert [a.description for a in auto] == ["Radeon RX 7900 GRE (RADV GFX1100) (radv)", AMD_ON, AMD_OFF, "CPU"]
    assert whisper.flags(auto[0]) == ["-dev", "0"] and auto[0].env == {"VK_ICD_FILENAMES": "radv.json"}
    assert [(a.env, whisper.flags(a), a.device) for a in auto[1:3]] == [
        ({}, ["-dev", "0"], auto[1].device), ({"GGML_VK_DISABLE_COOPMAT": "1"}, ["-dev", "0"], auto[1].device)]
    assert auto[3].device is None and whisper.flags(auto[3])[0] == "-ng"
    assert [a.description for a in supervisor.ladder(Path("x"), "cpu", lister=lister)] == ["CPU"]
    picked = supervisor.ladder(Path("x"), "gpu:2", lister=lister)  # the integrated GPU, asked for by number
    assert len(picked) == 1 and picked[0].device.integrated and whisper.flags(picked[0]) == ["-dev", "1"]


def test_whisper_server_gets_the_gpus_number_or_the_cpu_with_half_the_logical_cores(monkeypatch):
    igpu = vulkan.parse_devices(RADV)[1]
    assert whisper.flags(supervisor.Attempt("iGPU", {}, igpu)) == ["-dev", "1"]
    monkeypatch.setattr(whisper.os, "cpu_count", lambda: 12)
    assert whisper.flags(supervisor.Attempt("CPU")) == ["-ng", "-t", "6"]
    monkeypatch.setattr(whisper.os, "cpu_count", lambda: 2)
    assert whisper.flags(supervisor.Attempt("CPU")) == ["-ng", "-t", "4"]


def test_the_ladder_asks_the_engines_own_lister_once_per_driver_environment(monkeypatch):
    m0 = both_drivers(monkeypatch)
    asked = []

    def lister(binary, env):
        asked.append((binary, env))
        return m0(binary, env)
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", False)
    engine = Path("another-engine")
    attempts = supervisor.ladder(engine, lister=lister)
    assert asked == [(engine, None), (engine, {"VK_ICD_FILENAMES": "radv.json"})]
    assert [a.description for a in attempts] == ["Radeon RX 7900 GRE (RADV GFX1100) (radv)", AMD_OFF, "CPU"]
    assert supervisor.ladder(engine, "cpu", lister=lister) == [supervisor.Attempt("CPU")] and len(asked) == 2


def test_no_entry_point_falls_back_to_whisper_servers_listing(monkeypatch):
    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [])
    for call in (lambda: vulkan.candidates(Path("another-engine")),
                 lambda: supervisor.gpu_attempts(Path("another-engine")),
                 lambda: supervisor.ladder(Path("another-engine"))):
        with pytest.raises(TypeError, match="lister"):
            call()


def test_an_amd_driver_device_with_matrix_cores_is_tried_with_them_on_then_off(monkeypatch):
    amd = vulkan.parse_devices(AMD)
    assert [d.coopmat_off_attempt for d in amd + vulkan.parse_devices(RADV)] == [True, False, False, False]
    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [])
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", True)  # Windows
    gpus = supervisor.gpu_attempts(Path("x"), lister=lambda binary, env: amd)
    assert [[(a.description, a.env) for a in attempts] for attempts in gpus] == [
        [(AMD_ON, {}), (AMD_OFF, {"GGML_VK_DISABLE_COOPMAT": "1"})],
        [("AMD Radeon Graphics (AMD proprietary driver)", {})]]
    d = vulkan.parse_devices(AMD, {"VK_ICD_FILENAMES": "amd.json"})[0]
    assert [a.env for a in supervisor.device_attempts(d)] == [
        {"VK_ICD_FILENAMES": "amd.json"}, {"VK_ICD_FILENAMES": "amd.json", "GGML_VK_DISABLE_COOPMAT": "1"}]


def test_outside_windows_an_amd_driver_device_with_matrix_cores_gets_them_off_only(monkeypatch):
    assert supervisor.TRY_COOPMAT_ON == (sys.platform == "win32")
    lister = both_drivers(monkeypatch)
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", False)
    assert [(a.description, a.env) for a in supervisor.ladder(Path("x"), lister=lister)] == [
        ("Radeon RX 7900 GRE (RADV GFX1100) (radv)", {"VK_ICD_FILENAMES": "radv.json"}),
        (AMD_OFF, {"GGML_VK_DISABLE_COOPMAT": "1"}), ("CPU", {})]
    assert [a.description for a in supervisor.ladder(Path("x"), "gpu:1", lister=lister)] == [AMD_OFF]
    # No matrix cores: nothing to turn off
    assert [a.env for a in supervisor.ladder(Path("x"), "gpu:3", lister=lister)] == [{}]
    d = vulkan.parse_devices(AMD, {"VK_ICD_FILENAMES": "amd.json"})[0]
    assert [a.env for a in supervisor.device_attempts(d)] == [
        {"VK_ICD_FILENAMES": "amd.json", "GGML_VK_DISABLE_COOPMAT": "1"}]


def test_gpu_n_takes_every_attempt_on_the_nth_gpu_that_devices_lists(monkeypatch):
    lister = both_drivers(monkeypatch)
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", True)  # Windows
    listed = supervisor.gpu_attempts(Path("x"), lister=lister)
    assert [[(a.device.integrated, a.device.driver) for a in attempts] for attempts in listed] == [
        [(False, "radv")], [(False, "AMD proprietary driver")] * 2, [(True, "radv")], [(True, "AMD proprietary driver")]]
    for n, attempts in enumerate(listed):
        assert supervisor.ladder(Path("x"), f"gpu:{n}", lister=lister) == attempts
    assert [a.description for a in supervisor.ladder(Path("x"), "gpu:1", lister=lister)] == [AMD_ON, AMD_OFF]
    with pytest.raises(supervisor.EngineError, match="no GPU number 4: 4 found"):
        supervisor.ladder(Path("x"), "gpu:4", lister=lister)


@pytest.mark.parametrize("windows", [False, True])
def test_a_device_whose_driver_is_unknown_is_treated_as_on_amds_driver(monkeypatch, windows):
    """nemo.list_devices builds devices from doctor's JSON, which drops the driver's name, when its lines cannot be
    trusted: such a GPU may be on AMD's packaged driver, which aborts with cooperative matrices on outside Windows."""
    unknown = vulkan.Device(0, "Radeon RX 7900 GRE", vulkan.UNKNOWN_DRIVER, False, "unknown")
    assert unknown.coopmat_off_attempt and not unknown.amd_packaged_driver
    assert not vulkan.Device(0, "Radeon RX 7900 GRE", vulkan.UNKNOWN_DRIVER, False, "none").coopmat_off_attempt
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", windows)
    assert [a.env for a in supervisor.device_attempts(unknown)] == (
        [{}, {"GGML_VK_DISABLE_COOPMAT": "1"}] if windows else [{"GGML_VK_DISABLE_COOPMAT": "1"}])
    off = supervisor.device_attempts(unknown)[-1]
    assert off.description == "Radeon RX 7900 GRE (unknown), cooperative matrices off"


@pytest.mark.parametrize("device", ["gpu0", "cuda", "GPU:0", "gpu:", "gpu:x", "gpu:-1", ""])
def test_an_unknown_device_is_refused(device):
    with pytest.raises(supervisor.EngineError, match="unknown device"):
        supervisor.ladder(Path("x"), device, lister=lambda binary, env: vulkan.parse_devices(RADV))


TWINS = """ggml_vulkan: 0 = NVIDIA GeForce RTX 3090 (NVIDIA) | uma: 0 | fp16: 1 | matrix cores: NV_coopmat2
ggml_vulkan: 1 = NVIDIA GeForce RTX 3090 (NVIDIA) | uma: 0 | fp16: 1 | matrix cores: NV_coopmat2
"""


def test_twin_cards_both_stay(monkeypatch):
    monkeypatch.setattr(vulkan, "icd_manifests", lambda: [Path("nvidia.json")])
    got = vulkan.candidates(Path("x"), lister=lambda binary, env: vulkan.parse_devices(TWINS, env))
    assert [(d.index, d.env) for d in got] == [(0, {}), (1, {})]


SWITCHABLE = """ggml_vulkan: 0 = AMD Radeon 780M Graphics (AMD proprietary driver) | uma: 1 | fp16: 1 | matrix cores: KHR_coopmat
"""
BOTH = """ggml_vulkan: 0 = NVIDIA GeForce RTX 4060 Laptop GPU (NVIDIA) | uma: 0 | fp16: 1 | matrix cores: NV_coopmat2
ggml_vulkan: 1 = AMD Radeon 780M Graphics (AMD proprietary driver) | uma: 1 | fp16: 1 | matrix cores: KHR_coopmat
"""


def test_on_windows_a_gpu_hidden_by_amds_layer_is_found(monkeypatch):
    monkeypatch.setattr(vulkan, "sys", SimpleNamespace(platform="win32"))
    off = {"DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1": "1"}
    got = vulkan.candidates(Path("x"),
                            lister=lambda binary, env: vulkan.parse_devices(BOTH if env == off else SWITCHABLE, env))
    assert [(d.name, d.index, d.env) for d in got] == [("NVIDIA GeForce RTX 4060 Laptop GPU", 0, off),
                                                        ("AMD Radeon 780M Graphics", 0, {})]


def script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


needs_sh = pytest.mark.skipif(sys.platform == "win32", reason="stand-in engines are shell scripts")


@needs_sh
def test_the_engine_is_asked_from_its_own_folder_whatever_path_names_it(tmp_path, monkeypatch):
    server = script(tmp_path / "bin/whisper-server",
                    'echo "ggml_vulkan: 0 = $(pwd) (radv) | uma: 0 | fp16: 1 | matrix cores: none"\n')
    monkeypatch.chdir(tmp_path)
    assert [d.name for d in vulkan.list_devices(Path("bin/whisper-server"))] == [str(server.parent)]
    monkeypatch.chdir(server.parent)
    # pathlib makes './whisper-server' a bare name, which subprocess would look up on the PATH
    assert [d.name for d in vulkan.list_devices(Path("./whisper-server"))] == [str(server.parent)]


@needs_sh
def test_an_engine_that_cannot_start_is_reported_not_taken_for_no_gpu(tmp_path):
    missing = script(tmp_path / "a/whisper-server", "echo 'whisper-server: error while loading shared libraries: "
                     "libwhisper.so.1: cannot open shared object file' >&2\nexit 127\n")
    with pytest.raises(vulkan.EngineError, match="libwhisper.so.1"):
        vulkan.list_devices(missing)
    unrunnable = script(tmp_path / "b/whisper-server", "exit 0\n")
    unrunnable.chmod(0o644)
    with pytest.raises(vulkan.EngineError, match="cannot run"):
        vulkan.list_devices(unrunnable)
    with pytest.raises(vulkan.ListingFailed, match="exit code 1"):
        vulkan.list_devices(script(tmp_path / "c/whisper-server", "exit 1\n"))


def test_a_listing_that_fails_is_reported_and_leaves_the_others_and_the_cpu(monkeypatch):
    """A driver that crashes while the GPUs are listed must hide neither the GPUs of the other passes nor the CPU."""
    crash = vulkan.ListingFailed("whisper-server --help ended with killed by SIGSEGV")
    lists = {None: vulkan.parse_devices(RADV), "amd.json": crash}

    def list_devices(server, env=None):
        found = lists[(env or {}).get("VK_ICD_FILENAMES")]
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [{"VK_ICD_FILENAMES": "amd.json",
                                                                "VK_DRIVER_FILES": "amd.json"}])
    told = []
    assert [a.description for a in supervisor.ladder(Path("x"), report=told.append, lister=list_devices)] == [
        "Radeon RX 7900 GRE (RADV GFX1100) (radv)", "CPU"]
    assert told == ["no GPU listed with VK_ICD_FILENAMES=amd.json VK_DRIVER_FILES=amd.json: whisper-server --help "
                    "ended with killed by SIGSEGV"]
    lists[None] = crash  # the default listing fails too: the CPU is still tried
    assert [a.description for a in supervisor.ladder(Path("x"), report=told.append, lister=list_devices)] == ["CPU"]
    assert len(told) == 3


def test_a_missing_windows_dll_is_named(monkeypatch):
    monkeypatch.setattr(proc, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, proc.STATUS_DLL_NOT_FOUND, "", ""))
    with pytest.raises(vulkan.EngineError, match="DLL it needs is missing"):
        vulkan.list_devices(Path("whisper-server.exe"))
