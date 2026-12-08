from pathlib import Path

from local_transcribe import supervisor, vulkan

# Device lines whisper-server printed on the Milestone 0 machine (RX 7900 GRE and its CPU's integrated Radeon)
RADV = """ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = Radeon RX 7900 GRE (RADV GFX1100) (radv) | uma: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | matrix cores: none
ggml_vulkan: 1 = AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (radv) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | matrix cores: none
"""
AMD = """ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = Radeon RX 7900 GRE (AMD proprietary driver) | uma: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 1 | matrix cores: KHR_coopmat
ggml_vulkan: 1 = AMD Radeon Graphics (AMD proprietary driver) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 1 | matrix cores: none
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


def test_clean_env_drops_device_and_library_overrides(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/other/lib")
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "5")
    monkeypatch.setenv("HOME_TEST_KEEP", "1")
    env = vulkan.clean_env({"VK_ICD_FILENAMES": "x.json"})
    assert "LD_LIBRARY_PATH" not in env and "GGML_VK_VISIBLE_DEVICES" not in env
    assert env["HOME_TEST_KEEP"] == "1" and env["VK_ICD_FILENAMES"] == "x.json"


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
    lists = {None: vulkan.parse_devices(AMD), "radv.json": vulkan.parse_devices(RADV, {"VK_ICD_FILENAMES": "radv.json"}),
             "amd.json": vulkan.parse_devices(AMD, {"VK_ICD_FILENAMES": "amd.json"})}
    monkeypatch.setattr(vulkan, "icd_manifests", lambda: [Path("radv.json"), Path("amd.json")])
    monkeypatch.setattr(vulkan, "list_devices", lambda server, env=None: lists[(env or {}).get("VK_ICD_FILENAMES")])
    got = vulkan.candidates(Path("whisper-server"))
    assert [(d.name.split(" (")[0], d.driver, d.env.get("VK_ICD_FILENAMES")) for d in got] == [
        ("Radeon RX 7900 GRE", "radv", "radv.json"),
        ("Radeon RX 7900 GRE", "AMD proprietary driver", None),
        ("AMD Radeon Graphics", "radv", "radv.json"),
        ("AMD Radeon Graphics", "AMD proprietary driver", None)]


def test_ladder(monkeypatch):
    devices = vulkan.parse_devices(RADV, {"VK_ICD_FILENAMES": "radv.json"}) + vulkan.parse_devices(AMD)
    monkeypatch.setattr(vulkan, "candidates", lambda server: sorted(devices, key=lambda d: (d.integrated, d.amd_packaged_driver)))
    auto = supervisor.ladder(Path("whisper-server"))
    # discrete GPUs only, the AMD driver with its workaround, then the CPU
    assert [a.description for a in auto] == ["Radeon RX 7900 GRE (RADV GFX1100) (radv)",
                                             "Radeon RX 7900 GRE (AMD proprietary driver)", "CPU"]
    assert auto[0].flags == ["-dev", "0"] and auto[0].env == {"VK_ICD_FILENAMES": "radv.json"}
    assert auto[1].env == {"GGML_VK_DISABLE_COOPMAT": "1"}
    assert auto[2].device is None and auto[2].flags[0] == "-ng"
    assert [a.description for a in supervisor.ladder(Path("x"), "cpu")] == ["CPU"]
    picked = supervisor.ladder(Path("x"), "gpu:2")  # the integrated GPU, asked for by number
    assert len(picked) == 1 and picked[0].device.integrated and picked[0].flags == ["-dev", "1"]
