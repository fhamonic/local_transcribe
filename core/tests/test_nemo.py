"""nemo-speech's adapter: its device listing from doctor, its environment and settings file, and one run on one
attempt, against inline copies of what doctor printed on the M0 machine and against fake_nemo_speech.py."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import fake_nemo_speech
from local_transcribe import nemo, proc, supervisor, vulkan
from test_supervisor import gone

# The shape of `nemo-speech --verbose doctor --json` on the Milestone 0 machine (RX 7900 GRE and its CPU's integrated
# Radeon) through RADV, through AMD's packaged driver, and through lavapipe alone: stderr, stdout, exit code
RADV_LINES = """ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = Radeon RX 7900 GRE (RADV GFX1100) (radv) | uma: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 0 | matrix cores: none
ggml_vulkan: 1 = AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (radv) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 65536 | int dot: 0 | matrix cores: none
"""
RADV_JSON = """{"accelerator_available": true, "accelerator_compiled": true, "devices": [
 {"async": true, "description": "Radeon RX 7900 GRE (RADV GFX1100)", "events": true, "index": 0, "memory_free": 16277340160, "memory_total": 17163091968, "name": "Vulkan0", "type": "gpu"},
 {"async": true, "description": "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", "events": true, "index": 1, "memory_free": 16867864576, "memory_total": 16909975552, "name": "Vulkan1", "type": "integrated-gpu"},
 {"async": false, "description": "x86-64 CPU", "events": false, "index": 2, "memory_free": 32746213376, "memory_total": 32746213376, "name": "CPU", "type": "cpu"}],
 "driver_runtime_compatible": true, "features": {"backend_vulkan": true, "diarization": true, "model_pull": true},
 "model_download": {"available": true, "executable": "curl"}, "runtime_warnings": [], "version": "0.3.1"}
"""
AMD_LINES = """ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = Radeon RX 7900 GRE (AMD proprietary driver) | uma: 0 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 0 | matrix cores: KHR_coopmat
ggml_vulkan: 1 = AMD Radeon Graphics (AMD proprietary driver) | uma: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 32768 | int dot: 0 | matrix cores: none
"""
# Under AMD's driver the description has no driver name
AMD_JSON = """{"accelerator_available": true, "accelerator_compiled": true, "devices": [
 {"async": true, "description": "Radeon RX 7900 GRE", "events": true, "index": 0, "memory_free": 16304936960, "memory_total": 17163091968, "name": "Vulkan0", "type": "gpu"},
 {"async": true, "description": "AMD Radeon Graphics", "events": true, "index": 1, "memory_free": 16063869536, "memory_total": 16909336576, "name": "Vulkan1", "type": "integrated-gpu"},
 {"async": false, "description": "x86-64 CPU", "events": false, "index": 2, "memory_free": 32746213376, "memory_total": 32746213376, "name": "CPU", "type": "cpu"}],
 "driver_runtime_compatible": true, "features": {"backend_vulkan": true, "diarization": true, "model_pull": true},
 "model_download": {"available": true, "executable": "curl"}, "runtime_warnings": [], "version": "0.3.1"}
"""
LVP_LINES = "ggml_vulkan: No devices found.\n"
LVP_JSON = """{"accelerator_available": false, "accelerator_compiled": true, "devices": [
 {"async": false, "description": "x86-64 CPU", "events": false, "index": 0, "memory_free": 32746213376, "memory_total": 32746213376, "name": "CPU", "type": "cpu"}],
 "driver_runtime_compatible": false, "features": {"backend_vulkan": true, "diarization": true, "model_pull": true},
 "model_download": {"available": true, "executable": "curl"},
 "runtime_warnings": ["this build includes a GPU backend, but no compatible accelerator/driver was discovered; use --device cpu or repair the driver/runtime installation"],
 "version": "0.3.1"}
"""


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """The data folder (and so the no-downloads folder) in tmp_path, no driver environment of this machine's, and no
    stand-in setting left from the shell."""
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [])
    for var in ("LT_NEMO_SPEECH", "FAKE_NEMO_GPUS", "FAKE_NEMO_DRIVER_GPUS", "FAKE_NEMO_FAULTS", "FAKE_NEMO_SEGMENTS",
                "FAKE_NEMO_RECORD"):
        monkeypatch.delenv(var, raising=False)


def doctor(monkeypatch, stderr: str, stdout: str, code: int = 0) -> list:
    """proc.run answering as doctor did; the calls it got."""
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, code, stdout, stderr)
    monkeypatch.setattr(proc, "run", run)
    return calls


def described(devices: list[vulkan.Device]) -> list[tuple]:
    return [(d.index, d.name, d.driver, d.integrated, d.matrix_cores) for d in devices]


def test_doctor_lists_the_gpus_its_lines_name(monkeypatch):
    doctor(monkeypatch, RADV_LINES, RADV_JSON)
    told = []
    assert described(nemo.list_devices(Path("nemo-speech"), warn=told.append)) == [
        (0, "Radeon RX 7900 GRE (RADV GFX1100)", "radv", False, "none"),
        (1, "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", "radv", True, "none")]
    doctor(monkeypatch, AMD_LINES, AMD_JSON)
    amd = nemo.list_devices(Path("nemo-speech"), {"VK_ICD_FILENAMES": "amd.json"}, warn=told.append)
    # The lines name the driver the JSON drops, and say which GPU has matrix cores
    assert described(amd) == [(0, "Radeon RX 7900 GRE", "AMD proprietary driver", False, "KHR_coopmat"),
                              (1, "AMD Radeon Graphics", "AMD proprietary driver", True, "none")]
    assert amd[0].coopmat_off_attempt and amd[0].env == {"VK_ICD_FILENAMES": "amd.json"}
    assert told == []


def test_doctor_without_a_usable_gpu_is_an_empty_list_not_a_failure(monkeypatch):
    doctor(monkeypatch, LVP_LINES, LVP_JSON, code=1)
    assert nemo.list_devices(Path("nemo-speech")) == []
    # No driver at all: no ggml_vulkan line, and nothing else to go by
    doctor(monkeypatch, "", "", code=1)
    assert nemo.list_devices(Path("nemo-speech")) == []
    # The JSON's word goes before a line: exit 1 with no accelerator is no GPU, and no mismatch
    doctor(monkeypatch, RADV_LINES, LVP_JSON, code=1)
    told = []
    assert nemo.list_devices(Path("nemo-speech"), warn=told.append) == [] and told == []


@pytest.mark.parametrize("code", [127, 1])
def test_a_nemo_speech_that_cannot_start_is_reported_not_taken_for_no_gpu(monkeypatch, code):
    # Exit 1 with no GPU line is how doctor says there is no GPU, unless a library is missing
    doctor(monkeypatch, "nemo-speech: error while loading shared libraries: libggml.so.0: cannot open shared object "
                        "file: No such file or directory\n", "", code=code)
    with pytest.raises(vulkan.EngineError, match="libggml.so.0") as e:
        nemo.list_devices(Path("nemo-speech"))
    assert not isinstance(e.value, vulkan.ListingFailed)
    doctor(monkeypatch, "", "", code=proc.STATUS_DLL_NOT_FOUND)
    with pytest.raises(vulkan.EngineError, match="DLL it needs is missing"):
        nemo.list_devices(Path("nemo-speech.exe"))

    def cannot_run(cmd, **kwargs):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(proc, "run", cannot_run)
    with pytest.raises(vulkan.EngineError, match="cannot run .*Permission denied"):
        nemo.list_devices(Path("nemo-speech"))


def test_a_run_names_the_library_nemo_speech_lacks(monkeypatch):
    doctor(monkeypatch, "nemo-speech: error while loading shared libraries: libvulkan.so.1: cannot open shared object "
                        "file: No such file or directory\n", "", code=127)
    with pytest.raises(vulkan.EngineError, match="cannot start: error while loading .* libvulkan.so.1: cannot open"):
        nemo.version(Path("nemo-speech"))
    doctor(monkeypatch, "", "", code=3)
    with pytest.raises(vulkan.EngineError, match=r"printed no version \(exit code 3\)"):
        nemo.version(Path("nemo-speech"))


@pytest.mark.parametrize("code", [-signal.SIGSEGV, 2])
def test_a_doctor_that_fails_without_listing_a_gpu_is_a_listing_failure(monkeypatch, code):
    doctor(monkeypatch, "", "", code=code)
    with pytest.raises(vulkan.ListingFailed, match="doctor ended with"):
        nemo.list_devices(Path("nemo-speech"))


def test_a_doctor_that_hangs_is_a_listing_failure(monkeypatch):
    def hangs(cmd, timeout=None, **kwargs):
        raise subprocess.TimeoutExpired(cmd, timeout)
    monkeypatch.setattr(proc, "run", hangs)
    with pytest.raises(vulkan.ListingFailed, match="doctor took over 5 s"):
        nemo.list_devices(Path("nemo-speech"), timeout=5)


ONE_LINE = AMD_LINES.splitlines()[0] + "\n" + AMD_LINES.splitlines()[1] + "\n"
RENAMED = AMD_LINES.replace("Radeon RX 7900 GRE (AMD", "Radeon RX 7900 XTX (AMD")


@pytest.mark.parametrize("lines", [ONE_LINE, RENAMED, ""], ids=["fewer lines", "another name", "no line"])
def test_lines_the_json_contradicts_give_way_to_the_json_with_the_driver_unknown(monkeypatch, lines):
    doctor(monkeypatch, lines, AMD_JSON)
    told = []
    found = nemo.list_devices(Path("nemo-speech"), {"VK_ICD_FILENAMES": "amd.json"}, warn=told.append)
    assert described(found) == [(0, "Radeon RX 7900 GRE", vulkan.UNKNOWN_DRIVER, False, "unknown"),
                                (1, "AMD Radeon Graphics", vulkan.UNKNOWN_DRIVER, True, "unknown")]
    assert all(d.env == {"VK_ICD_FILENAMES": "amd.json"} for d in found)
    assert told == [nemo.MISMATCH]
    # It may be AMD's packaged driver: outside Windows, its matrix cores stay off
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", False)
    attempts = supervisor.ladder(Path("nemo-speech"), lister=nemo.lister(), cpu_env=nemo.cpu_env())
    assert [(a.description, a.env.get("GGML_VK_DISABLE_COOPMAT")) for a in attempts] == [
        ("Radeon RX 7900 GRE (unknown), cooperative matrices off", "1"), ("CPU", None)]


def test_a_json_description_that_adds_to_the_lines_name_is_the_same_gpu(monkeypatch):
    longer = AMD_JSON.replace('"Radeon RX 7900 GRE"', '"Radeon RX 7900 GRE (AMD proprietary driver)"')
    doctor(monkeypatch, AMD_LINES, longer)
    told = []
    assert [d.driver for d in nemo.list_devices(Path("nemo-speech"), warn=told.append)] == [
        "AMD proprietary driver", "AMD proprietary driver"]
    assert told == []


def test_lines_that_number_the_gpus_otherwise_than_the_json_give_way_to_it(monkeypatch):
    swapped = AMD_JSON.replace('"Vulkan0"', '"VulkanX"').replace('"Vulkan1"', '"Vulkan0"').replace('"VulkanX"',
                                                                                                    '"Vulkan1"')
    doctor(monkeypatch, AMD_LINES, swapped)
    told = []
    assert described(nemo.list_devices(Path("nemo-speech"), warn=told.append)) == [
        (1, "Radeon RX 7900 GRE", vulkan.UNKNOWN_DRIVER, False, "unknown"),
        (0, "AMD Radeon Graphics", vulkan.UNKNOWN_DRIVER, True, "unknown")]
    assert told == [nemo.MISMATCH]


def test_doctor_output_that_is_not_json_leaves_the_lines_trusted(monkeypatch):
    for stdout in ("", "not json", "[]", '{"devices": "none"}'):
        doctor(monkeypatch, RADV_LINES, stdout)
        told = []
        assert [d.driver for d in nemo.list_devices(Path("nemo-speech"), warn=told.append)] == ["radv", "radv"]
        assert told == []


def test_the_lister_warns_once_for_all_the_driver_environments(monkeypatch):
    doctor(monkeypatch, ONE_LINE, AMD_JSON)
    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [{"VK_ICD_FILENAMES": "a.json"},
                                                               {"VK_ICD_FILENAMES": "b.json"}])
    told = []
    found = vulkan.candidates(Path("nemo-speech"), lister=nemo.lister(told.append))
    assert told == [nemo.MISMATCH] and len(found) == 2
    assert vulkan.candidates(Path("nemo-speech"), lister=nemo.lister()) == found  # no warn: nobody told


def test_the_environment_keeps_no_nemo_speech_variable_and_points_downloads_at_an_empty_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_SPEECH_DIAR_MODEL_PATH", "/elsewhere/model.gguf")
    monkeypatch.setenv("NEMO_SPEECH_DIAR_PRESET", "streaming")
    monkeypatch.setenv("NEMO_SPEECH_MODEL_DIR", "/elsewhere/models")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/elsewhere/lib")
    env = nemo.child_env({"VK_ICD_FILENAMES": "radv.json", "NEMO_SPEECH_DEVICE": "vulkan:1"})
    folder = tmp_path / "data/engines/nemo/no-downloads"
    assert {k: v for k, v in env.items() if k.startswith("NEMO_SPEECH_")} == {"NEMO_SPEECH_MODEL_DIR": str(folder)}
    assert folder.is_dir() and list(folder.iterdir()) == []
    assert env["VK_ICD_FILENAMES"] == "radv.json" and "LD_LIBRARY_PATH" not in env


def test_the_cpu_attempt_hides_the_vulkan_drivers_behind_a_file_that_does_not_exist(tmp_path):
    missing = tmp_path / "data/engines/nemo/no-downloads/no-vulkan-driver.json"
    assert nemo.cpu_env() == {"VK_ICD_FILENAMES": str(missing), "VK_DRIVER_FILES": str(missing)}
    assert missing.parent.is_dir() and not missing.exists()


def test_flags_name_the_gpu_by_its_vulkan_number_or_the_cpu():
    gpu = vulkan.Device(1, "AMD Radeon Graphics", "radv", True, "none")
    assert nemo.flags(supervisor.Attempt("iGPU", {}, gpu)) == ["--device", "vulkan:1"]
    assert nemo.flags(supervisor.Attempt("CPU", nemo.cpu_env())) == ["--device", "cpu"]


def test_the_timeout_grows_with_the_audio_faster_on_a_gpu():
    # 2 min, for a first run's shader compilation, then 10x real time on a GPU and 2x on the CPU
    assert nemo.timeout(3600, on_gpu=True) == 480
    assert nemo.timeout(3600, on_gpu=False) == 1920


def yaml_path(config: Path) -> str:
    text = config.read_text(encoding="utf-8")
    assert text.startswith('diar:\n  model_path: "') and text.endswith('"\n') and text.count("\n") == 2
    return text[len('diar:\n  model_path: "'):-2]


def test_the_settings_file_names_the_model_in_raw_utf8_and_forward_slashes(tmp_path, monkeypatch):
    monkeypatch.setattr(nemo, "sys", SimpleNamespace(platform="linux"))  # Windows passes it an ASCII path instead
    model = tmp_path / "données 日本/Nemotron-3-Diarization.q8_0.gguf"
    config = tmp_path / "diarize.nemo.yaml"
    assert nemo.write_config(config, model, tmp_path) is None
    assert yaml_path(config) == model.as_posix()
    assert "données 日本" in config.read_bytes().decode("utf-8")  # no escape: the reader decodes none
    # A relative path would be read against nemo-speech's working folder, not the core's
    monkeypatch.chdir(tmp_path)
    nemo.write_config(config, Path("données 日本/m.gguf"), tmp_path / "elsewhere")
    assert yaml_path(config) == (tmp_path / "données 日本/m.gguf").as_posix()


@pytest.mark.skipif(sys.platform == "win32", reason="a backslash is a separator there")
def test_a_backslash_in_a_posix_folder_name_goes_in_as_it_is(tmp_path):
    config = tmp_path / "diarize.nemo.yaml"
    nemo.write_config(config, tmp_path / "a\\b/m.gguf", tmp_path)
    assert yaml_path(config) == str(tmp_path / "a\\b/m.gguf")


@pytest.mark.parametrize("name", ['say "hi"', "line\nbreak", "tab\there", "del\x7f", "c1\x85"])
def test_a_model_path_the_settings_file_cannot_hold_is_an_install_error_naming_the_folder(tmp_path, name):
    config = tmp_path / "diarize.nemo.yaml"
    with pytest.raises(vulkan.EngineError, match="(?s)cannot be given a model in .*models folder") as e:
        nemo.write_config(config, tmp_path / name / "m.gguf", tmp_path)
    assert not isinstance(e.value, nemo.Fault) and str(tmp_path / name) in str(e.value)
    assert not config.exists()


def on_windows(monkeypatch, short: str | None = None):
    """write_config as on Windows, GetShortPathNameW giving `short` (None: the path as it is, no short name)."""
    monkeypatch.setattr(nemo, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(nemo, "_short_path", lambda path: str(path) if short is None else short)


def test_on_windows_a_non_ascii_model_path_is_replaced_by_its_short_path(tmp_path, monkeypatch):
    on_windows(monkeypatch, short="C:\\Users\\ELVE~1\\AppData\\Local\\LOCAL-~1\\models\\NEMOTR~1.GGU")
    config = tmp_path / "diarize.nemo.yaml"
    assert nemo.write_config(config, tmp_path / "élève/Nemotron-3-Diarization.q8_0.gguf", tmp_path) is None
    assert yaml_path(config) == "C:/Users/ELVE~1/AppData/Local/LOCAL-~1/models/NEMOTR~1.GGU"


@pytest.mark.parametrize("links", [True, False], ids=["hard link", "copy"])
def test_on_windows_a_model_with_no_ascii_short_path_is_linked_into_the_attempt_folder(tmp_path, monkeypatch, links):
    on_windows(monkeypatch)
    model = tmp_path / "élève/Nemotron-3-Diarization.q8_0.gguf"
    model.parent.mkdir()
    model.write_bytes(b"GGUF")
    if not links:
        def refused(src, dst):
            raise OSError(17, "not on the same volume")
        monkeypatch.setattr(nemo.os, "link", refused)
    project = tmp_path / "project"
    attempt_dir = project / "logs/diarize/attempt0"
    attempt_dir.mkdir(parents=True)
    copy = nemo.write_config(attempt_dir / nemo.CONFIG, model, project)
    assert copy == attempt_dir / f"nemotron.{os.getpid()}.gguf" and copy.read_bytes() == b"GGUF"
    assert copy.stat().st_nlink == (2 if links else 1)
    # Relative to the working folder, against which nemo-speech reads it
    assert yaml_path(attempt_dir / nemo.CONFIG) == f"logs/diarize/attempt0/nemotron.{os.getpid()}.gguf"


class Project:
    """A project folder with an 11 s audio.wav, a model file, and the stand-in installed as the archive lays it out."""

    def __init__(self, tmp_path: Path, monkeypatch):
        self.binary = fake_nemo_speech.executable(tmp_path / "nemo/bin")
        self.record = tmp_path / "record.jsonl"
        monkeypatch.setenv("FAKE_NEMO_RECORD", str(self.record))
        monkeypatch.setenv("FAKE_NEMO_GPUS", "Fake GPU A,radv;Fake GPU B,radv;Fake iGPU,radv,integrated")
        self.folder = tmp_path / "project"
        self.folder.mkdir()
        (self.folder / "audio.wav").write_bytes(supervisor.silence_wav(11))
        self.model = tmp_path / "models/Nemotron-3-Diarization.q8_0.gguf"
        self.model.parent.mkdir()
        self.model.write_bytes(b"GGUF")
        self.told = []
        self.attempt_dir = None

    def ladder(self, device: str = "auto") -> list[supervisor.Attempt]:
        return supervisor.ladder(self.binary, device, lister=nemo.lister(), cpu_env=nemo.cpu_env())

    def run(self, attempt: supervisor.Attempt, model: Path | None = None, duration_s: float = 11) -> nemo.Result:
        self.attempt_dir = supervisor.new_log_dir(self.folder / "logs/diarize")
        return nemo.run(self.binary, attempt, model or self.model, self.folder, "audio.wav", self.attempt_dir,
                        duration_s, report=self.told.append)

    def records(self, key: str = "run") -> list[dict]:
        lines = self.record.read_text().splitlines() if self.record.exists() else []
        return [r for r in map(json.loads, lines) if key in r]

    def diarized(self) -> list[dict]:
        return [r for r in self.records() if r["run"] == "diarize"]

    def leftovers(self) -> list[str]:
        return sorted(p.name for p in self.attempt_dir.iterdir() if p.name not in (nemo.LOG, nemo.CONFIG))


@pytest.fixture
def project(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("the stand-in is started through its shebang")
    p = Project(tmp_path, monkeypatch)
    yield p
    assert all(gone(r["pid"]) for r in p.diarized()), "a nemo-speech was left running"


def gpu(project: Project, n: int) -> supervisor.Attempt:
    return supervisor.gpu_attempts(project.binary, lister=nemo.lister())[n][0]


def test_doctor_runs_from_the_binarys_folder_without_nemo_speech_variables(project, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_SPEECH_DIAR_MODEL_PATH", "/elsewhere/model.gguf")
    assert [(d.name, d.integrated) for d in nemo.list_devices(project.binary)] == [
        ("Fake GPU A", False), ("Fake GPU B", False), ("Fake iGPU", True)]
    (listed,) = project.records()
    assert listed["run"] == "doctor" and listed["cwd"] == str(project.binary.parent)
    # The device lines come with --verbose
    assert listed["argv"] == ["--verbose", "doctor", "--json"]
    assert listed["env"] == {"NEMO_SPEECH_MODEL_DIR": str(tmp_path / "data/engines/nemo/no-downloads")}


def test_the_cpu_environment_hides_every_gpu_from_doctor(project):
    assert nemo.list_devices(project.binary, nemo.cpu_env()) == []


def test_a_driver_the_default_choice_hides_is_listed_under_its_own_manifest(project, monkeypatch):
    monkeypatch.setenv("FAKE_NEMO_DRIVER_GPUS", json.dumps({"radv.json": "Fake GPU A,radv"}))
    monkeypatch.setenv("FAKE_NEMO_GPUS", "Fake GPU A,AMD proprietary driver,coopmat")
    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [{"VK_ICD_FILENAMES": "radv.json"}])
    assert [(d.driver, d.env) for d in vulkan.candidates(project.binary, lister=nemo.lister())] == [
        ("radv", {"VK_ICD_FILENAMES": "radv.json"}), ("AMD proprietary driver", {})]


def test_the_version_is_the_first_line_of_version(project):
    assert nemo.version(project.binary) == "nemo-speech 0.3.1"


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="a read-only folder that root writes into")
def test_a_data_folder_that_cannot_be_written_is_named_not_taken_for_nemo_speech(project, tmp_path):
    """A shared install whose data folder the user cannot write: nemo-speech itself runs."""
    data = tmp_path / "data"
    data.mkdir()
    data.chmod(0o555)
    try:
        expected = f"^cannot create {re.escape(str(data / 'engines/nemo/no-downloads'))}: Permission denied$"
        for asked in (lambda: nemo.version(project.binary), lambda: nemo.list_devices(project.binary),
                      lambda: project.run(supervisor.Attempt("CPU", {}))):
            with pytest.raises(vulkan.EngineError, match=expected) as e:
                asked()
            assert not isinstance(e.value, nemo.Fault)
    finally:
        data.chmod(0o755)
    assert project.diarized() == []


def test_a_cpu_run_gets_relative_ascii_paths_the_cores_environment_and_no_gpu(project, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_SPEECH_DIAR_PRESET", "streaming")
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "1")
    cpu = project.ladder("cpu")[0]
    result = project.run(cpu)
    assert result.output["file"] == str(project.folder / "audio.wav")
    assert result.output["segments"][:2] == [{"start": 0.0, "end": 2.0, "speaker": 1},
                                             {"start": 1.5, "end": 4.0, "speaker": 2}]
    assert result.output["segments"][-1] == {"start": 10.0, "end": 11.0, "speaker": 2}
    assert result.gpu_engine_ms == {} and result.seconds > 0
    (ran,) = project.diarized()
    assert ran["cwd"] == str(project.folder) and ran["device"] == "cpu"
    assert ran["argv"] == ["--verbose", "--json", "diarize", "audio.wav", "--config",
                           "logs/diarize/attempt0/diarize.nemo.yaml", "--preset", "v3-offline", "--device", "cpu",
                           "--format", "json", "-o", "logs/diarize/attempt0/diarization.nemo.json", "--force"]
    no_downloads = tmp_path / "data/engines/nemo/no-downloads"
    assert ran["env"] == {"NEMO_SPEECH_MODEL_DIR": str(no_downloads),
                          "VK_ICD_FILENAMES": str(no_downloads / "no-vulkan-driver.json"),
                          "VK_DRIVER_FILES": str(no_downloads / "no-vulkan-driver.json")}
    assert list(no_downloads.iterdir()) == []
    assert yaml_path(project.attempt_dir / nemo.CONFIG) == project.model.as_posix()
    assert project.leftovers() == [nemo.OUTPUT]  # its .tmp renamed into place
    log = (project.attempt_dir / nemo.LOG).read_text().splitlines()
    assert log[0].startswith("# CPU: ") and log[0].endswith(" --force") and log[1] == f"# in {project.folder}"
    assert "[nemo-speech] diarize finished" in log
    assert project.told == []


def test_a_gpu_run_names_the_gpu_by_its_vulkan_number(project):
    result = project.run(gpu(project, 1))
    (ran,) = project.diarized()
    assert ran["argv"][ran["argv"].index("--device") + 1] == "vulkan:1" and ran["device"] == "gpu1"
    assert ran["env"].get("VK_ICD_FILENAMES") is None and len(result.output["segments"]) == 6


@pytest.mark.parametrize("name, refused", [("libggml-vulkan.so", True), ("ggml-vulkan.dll", True),
                                           ("GGML-VULKAN.DLL", True), ("ggml.txt", False)])
def test_ggml_backends_in_its_working_folder_keep_nemo_speech_from_starting(tmp_path, name, refused):
    """ggml loads the backends it finds in the current folder: libggml-*.so, or ggml-*.dll in any case, as Windows
    finds a file."""
    (tmp_path / "audio.wav").touch()
    (tmp_path / name).touch()
    if refused:
        with pytest.raises(vulkan.EngineError, match=f"^nemo-speech is not started in .*: it holds {re.escape(name)},"):
            nemo.check_folder(tmp_path)
    else:
        nemo.check_folder(tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is started through its shebang")
def test_a_models_folder_and_a_project_folder_named_with_accents_and_kanji_work(tmp_path, monkeypatch):
    p = Project(tmp_path / "élève 日本", monkeypatch)
    model = p.model.rename(p.model.with_name("modèle 日本.gguf"))
    assert len(p.run(p.ladder("cpu")[0], model=model).output["segments"]) == 6
    assert all(arg.isascii() for arg in p.diarized()[0]["argv"])


GPU0 = "Fake GPU A (radv)"


@pytest.mark.parametrize("fault, reason", [
    ("crash", "killed by SIGSEGV"),
    ("abort", "killed by SIGABRT"),
    ("exit1", "runtime_error: vk::Device::createComputePipeline: ErrorUnknown"),
    ("exit2", "invalid_argument: invalid value"),
    ("garbage", "unreadable output: "),
])
def test_each_fault_on_a_gpu_is_the_devices_with_its_reason(project, monkeypatch, fault, reason):
    monkeypatch.setenv("FAKE_NEMO_FAULTS", f"gpu0={fault}")
    with pytest.raises(nemo.Fault) as e:
        project.run(gpu(project, 0))
    assert str(e.value).startswith(reason)
    assert f"{nemo.OUTPUT}.tmp" not in project.leftovers()  # a crash leaves it half written
    # The next attempt is not affected
    assert len(project.run(gpu(project, 1)).output["segments"]) == 6


def test_a_gpu_it_does_not_list_fails_at_once_with_its_json_error(project):
    ghost = supervisor.Attempt("Ghost GPU (radv)", {}, vulkan.Device(5, "Ghost GPU", "radv", False, "none"))
    with pytest.raises(nemo.Fault, match=r"^runtime_error: use_gpu=true but no matching GPU device found "
                                         r"\(gpu_device_idx=5\)$"):
        project.run(ghost)


def test_a_missing_model_is_its_json_error(project, tmp_path):
    with pytest.raises(nemo.Fault, match="^missing_model: "):
        project.run(project.ladder("cpu")[0], model=tmp_path / "models/gone.gguf")


@pytest.mark.parametrize("segments, duration_s", [([[0, 1, 0]], 11), ([[0, 11, 1]], 5)],
                         ids=["speaker 0", "a turn past the audio"])
def test_an_exit_0_with_turns_that_are_not_the_audios_is_the_devices_fault(project, monkeypatch, segments, duration_s):
    """A GPU that computes wrongly may still end well: its turns go to the next attempt, not into the project."""
    monkeypatch.setenv("FAKE_NEMO_SEGMENTS", json.dumps(segments))
    with pytest.raises(nemo.Fault, match="^unreadable output: segment 0 is not a turn of the audio: "):
        project.run(gpu(project, 0), duration_s=duration_s)


def test_a_slow_run_is_still_a_result_with_the_gpu_time_seen_meanwhile(project, monkeypatch):
    monkeypatch.setenv("FAKE_NEMO_FAULTS", "gpu0=slow")
    sampled = []

    def sample(pid, clients):
        sampled.append(pid)
        clients[("0000:03:00.0", "1")] = 5_000_000
    monkeypatch.setattr(nemo, "_sample_drm", sample)
    result = project.run(gpu(project, 0))
    assert result.seconds >= 1.1 and result.gpu_engine_ms == {"0000:03:00.0": 5}
    assert set(sampled) == {project.diarized()[0]["pid"]}


@pytest.mark.parametrize("device, duration_s", [("gpu0", 10), ("cpu", 2)])
def test_a_hung_run_is_stopped_at_its_timeout(project, monkeypatch, device, duration_s):
    monkeypatch.setattr(nemo, "TIMEOUT_BASE_S", 0)
    monkeypatch.setenv("FAKE_NEMO_FAULTS", f"{device}=hang")
    with pytest.raises(nemo.Fault, match=r"^timed out after 1 s$"):  # 10 s / 10 on a GPU, 2 s / 2 on the CPU
        project.run(gpu(project, 0) if device == "gpu0" else project.ladder("cpu")[0], duration_s=duration_s)
    (ran,) = project.diarized()
    assert project.records("terminated") == [{"terminated": ran["pid"]}] and gone(ran["pid"])
    assert f"{nemo.OUTPUT}.tmp" not in project.leftovers()


@pytest.mark.parametrize("exception", [KeyboardInterrupt, SystemExit])
def test_ctrl_c_or_a_signal_stops_nemo_speech_before_going_on(project, monkeypatch, exception):
    monkeypatch.setenv("FAKE_NEMO_FAULTS", "gpu0=hang")

    def interrupted(pid, clients):
        # Once it is busy: it has started writing
        if (project.attempt_dir / f"{nemo.OUTPUT}.tmp").exists():
            raise exception
    monkeypatch.setattr(nemo, "_sample_drm", interrupted)
    with pytest.raises(exception):
        project.run(gpu(project, 0))
    (ran,) = project.diarized()
    assert gone(ran["pid"]) and project.records("terminated") == [{"terminated": ran["pid"]}]
    assert f"{nemo.OUTPUT}.tmp" not in project.leftovers()


@pytest.mark.parametrize("windows", [False, True])
def test_matrix_cores_are_tried_on_amds_driver_only_on_windows(project, monkeypatch, windows):
    monkeypatch.setenv("FAKE_NEMO_GPUS", "Fake GPU,AMD proprietary driver,coopmat")
    monkeypatch.setenv("FAKE_NEMO_FAULTS", "gpu0+coopmat=abort")
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", windows)
    attempts = project.ladder()
    assert [a.description for a in attempts] == (["Fake GPU (AMD proprietary driver)"] if windows else []) + [
        "Fake GPU (AMD proprietary driver), cooperative matrices off", "CPU"]
    if windows:
        with pytest.raises(nemo.Fault, match="^killed by SIGABRT$"):
            project.run(attempts.pop(0))
    project.run(attempts[0])
    assert [r["coopmat"] for r in project.diarized()] == ([True] if windows else []) + [False]


def test_a_run_that_writes_nothing_does_not_pass_for_one_that_did(project, tmp_path):
    """--force overwrites an output already there; a run that writes none must not leave it to be read as its own."""
    attempt_dir = supervisor.new_log_dir(project.folder / "logs/diarize")
    (attempt_dir / nemo.OUTPUT).write_text(json.dumps({"file": "audio.wav", "segments": []}))
    silent = tmp_path / "silent/nemo-speech"
    silent.parent.mkdir()
    silent.write_text("#!/bin/sh\nexit 0\n")
    silent.chmod(0o755)
    with pytest.raises(nemo.Fault, match="^unreadable output: nemo-speech ended without writing it$"):
        nemo.run(silent, project.ladder("cpu")[0], project.model, project.folder, "audio.wav", attempt_dir, 11)


def test_a_nemo_speech_that_cannot_be_run_is_an_install_error_not_a_device_fault(project):
    project.binary.chmod(0o644)
    with pytest.raises(vulkan.EngineError, match="CPU: cannot run") as e:
        project.run(project.ladder("cpu")[0])
    assert not isinstance(e.value, nemo.Fault)


def test_a_model_path_it_cannot_be_given_starts_nothing(project, tmp_path):
    model = tmp_path / 'say "models"/m.gguf'
    with pytest.raises(vulkan.EngineError, match="models folder") as e:
        project.run(project.ladder("cpu")[0], model=model)
    assert not isinstance(e.value, nemo.Fault) and project.diarized() == []


@pytest.mark.parametrize("fault", ["", "cpu=exit1"], ids=["a result", "a failure"])
def test_on_windows_the_models_link_is_read_from_the_working_folder_and_removed_after_the_run(project, monkeypatch,
                                                                                              fault):
    on_windows(monkeypatch)
    monkeypatch.setenv("FAKE_NEMO_FAULTS", fault)
    model = project.model.rename(project.model.with_name("modèle.gguf"))
    if fault:
        with pytest.raises(nemo.Fault, match="^runtime_error: "):
            project.run(project.ladder("cpu")[0], model=model)
    else:
        assert len(project.run(project.ladder("cpu")[0], model=model).output["segments"]) == 6
    assert yaml_path(project.attempt_dir / nemo.CONFIG) == f"logs/diarize/attempt0/nemotron.{os.getpid()}.gguf"
    assert project.leftovers() == ([] if fault else [nemo.OUTPUT]) and model.is_file()


FULL = OSError(28, "No space left on device")


@pytest.mark.parametrize("stop, error", [("copy", KeyboardInterrupt()), ("copy", FULL), ("settings file", FULL)],
                         ids=["Ctrl+C during the copy", "a full disk during the copy", "a full disk for the settings"])
def test_on_windows_a_models_copy_or_link_is_removed_when_nemo_speech_is_never_started(project, monkeypatch, stop,
                                                                                       error):
    """A model on another volume than the project is copied (107 MB) beside the settings file: a copy cut short, or
    one made for a settings file that could not be written, must not stay in the project folder."""
    on_windows(monkeypatch)
    model = project.model.rename(project.model.with_name("modèle.gguf"))
    if stop == "copy":
        def refused(src, dst):
            raise OSError(18, "not on the same volume")

        def cut_short(src, dst):
            Path(dst).write_bytes(b"GG")
            raise error
        monkeypatch.setattr(nemo.os, "link", refused)
        monkeypatch.setattr(nemo.shutil, "copyfile", cut_short)
    else:
        write_text = Path.write_text

        def full(path, *args, **kwargs):
            if path.name == nemo.CONFIG:
                raise error
            return write_text(path, *args, **kwargs)
        monkeypatch.setattr(Path, "write_text", full)
    # A full disk is an engine that cannot run: the transcription is done, and its subtitles must come
    with pytest.raises(proc.EngineError if error is FULL else KeyboardInterrupt) as e:
        project.run(project.ladder("cpu")[0], model=model)
    assert not isinstance(e.value, nemo.Fault) and (error is not FULL or "No space left on device" in str(e.value))
    assert list(project.attempt_dir.glob("nemotron.*.gguf")) == [] and model.is_file()
    assert project.diarized() == []


def test_a_nemo_speech_outside_the_cores_windows_job_is_reported(project, monkeypatch):
    popen = proc.popen

    def untied(*args, **kwargs):
        process = popen(*args, **kwargs)
        process.tied_to_core = False
        return process
    monkeypatch.setattr(proc, "popen", untied)
    project.run(project.ladder("cpu")[0])
    assert project.told == ["  warning: Windows did not put nemo-speech in this process's job: it would outlive a "
                            "killed local-transcribe"]


def turn(start=0.0, end=1.0, speaker=1) -> dict:
    return {"start": start, "end": end, "speaker": speaker}


@pytest.mark.parametrize("output", [
    {"segments": []}, {"file": "/x/audio.wav", "segments": [turn(), turn(0.5, 11.9, 2), turn(1, 2, 8)]},
], ids=["silence", "turns"])
def test_output_that_is_nemos_json_inside_the_audio_is_taken(output):
    nemo.check_output(output, 11)


@pytest.mark.parametrize("output", [
    [], {"file": "audio.wav"}, {"segments": {}}, {"segments": [[0, 1, 1]]},
    {"segments": [turn(speaker=0)]}, {"segments": [turn(speaker=1.0)]}, {"segments": [turn(speaker=True)]},
    {"segments": [turn(speaker="1")]}, {"segments": [turn(start=-0.1)]}, {"segments": [turn(start=1.0)]},
    {"segments": [turn(end=12.01)]}, {"segments": [turn(start=float("nan"))]}, {"segments": [turn(end=True)]},
    {"segments": [turn(start=None)]},
])
def test_output_that_is_not_is_refused(output):
    with pytest.raises(ValueError):
        nemo.check_output(output, 11)


def test_the_reason_is_the_last_json_error_line():
    error = {"error": {"message": "model not found", "type": "missing_model", "command": "diarize", "exit_code": 3}}
    assert nemo._json_error(f"[nemo-speech] diarize session started\n{json.dumps(error)}\n\n") == (
        "missing_model: model not found")
    assert nemo._json_error(f"{json.dumps(error)}\nterminate called after throwing an instance\n") is None
    assert nemo._json_error("") is None and nemo._json_error('{"error": "no type"}') is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux's out-of-memory killer")
def test_a_sigkill_on_linux_suggests_the_memory():
    assert nemo._exit_reason(-signal.SIGKILL) == "killed by SIGKILL (out of memory?)"
    assert nemo._exit_reason(-signal.SIGABRT) == "killed by SIGABRT" and nemo._exit_reason(1) == "exit code 1"


def fdinfo(folder: Path, fd: int, **fields) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / str(fd)).write_text("pos:\t0\nflags:\t02100002\n" + "".join(
        f"{k.replace('_', '-')}:\t{v}\n" for k, v in fields.items()))


def test_gpu_engine_time_is_the_most_seen_per_client_summed_per_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(nemo, "_PROC", str(tmp_path / "proc"))
    fds = tmp_path / "proc/42/fdinfo"
    fdinfo(fds, 3, drm_pdev="0000:03:00.0", drm_client_id=10, drm_engine_gfx="1200000 ns",
           drm_engine_compute="2000000 ns", drm_engine_dma="9000000000 ns")
    fdinfo(fds, 4, drm_pdev="0000:03:00.0", drm_client_id=10, drm_engine_gfx="900000 ns")  # the same client, dup'ed
    fdinfo(fds, 5, drm_pdev="0000:03:00.0", drm_client_id=11, drm_engine_compute="800000 ns")
    fdinfo(fds, 6)  # not a GPU file
    fdinfo(fds, 7, drm_pdev="0000:10:00.0", drm_client_id=12, drm_engine_gfx="unreadable")
    (fds / "8").mkdir()
    clients = {}
    nemo._sample_drm(42, clients)
    fdinfo(fds, 3, drm_pdev="0000:03:00.0", drm_client_id=10, drm_engine_compute="4200000 ns")
    nemo._sample_drm(42, clients)
    nemo._sample_drm(43, clients)  # gone
    assert clients == {("0000:03:00.0", "10"): 4200000, ("0000:03:00.0", "11"): 800000}
    assert nemo._engine_ms(clients) == {"0000:03:00.0": 5}


def test_on_windows_nemo_speech_starts_in_the_folders_short_path_when_its_own_holds_what_the_code_page_lacks(
        monkeypatch, tmp_path):
    # nemo-speech.exe makes its input's path absolute in the ANSI code page: 日本 is not in 1252, é is
    monkeypatch.setattr(nemo, "_in_ansi", lambda text: "\u65e5" not in text)
    shorts = {}
    monkeypatch.setattr(nemo, "_short_path", lambda path: shorts.get(str(path), str(path)))
    plain, kanji = tmp_path / "projet \u00e9", tmp_path / "projet \u65e5\u672c"
    assert nemo.working_folder(plain, windows=True) == plain
    assert nemo.working_folder(kanji, windows=False) == kanji
    shorts[str(kanji)] = str(tmp_path / "PROJET~1")
    assert nemo.working_folder(kanji, windows=True) == tmp_path / "PROJET~1"
    shorts.clear()  # no short name: 8.3 names off on its volume, or exFAT
    assert nemo.working_folder(kanji, windows=True) is None


def test_on_windows_a_model_linked_into_the_working_folder_needs_an_ascii_path_to_it(monkeypatch):
    monkeypatch.setattr(nemo, "_in_ansi", lambda text: "\u65e5" not in text)
    monkeypatch.setattr(nemo, "_short_path", str)  # a disk without short names
    accented = Path("/videos/\u00e9t\u00e9")
    assert nemo.working_folder(accented, linked_model=False, windows=True) == accented
    assert nemo.working_folder(accented, linked_model=True, windows=True) is None
    assert nemo.working_folder(Path("/videos"), linked_model=True, windows=True) == Path("/videos")
    monkeypatch.setattr(nemo, "sys", SimpleNamespace(platform="win32"))
    assert nemo._needs_link(Path("/mod\u00e8les/m.gguf")) and not nemo._needs_link(Path("/models/m.gguf"))


MODEL = Path("/models/m.gguf")


@pytest.fixture
def no_path(tmp_path, monkeypatch):
    """A project that nemo-speech can take no path to, as on a Windows disk without short names: (the project's folder,
    its attempt's, the folder where it runs aside)."""
    folder, attempt = tmp_path / "project", tmp_path / "project/attempt0"
    attempt.mkdir(parents=True)
    (folder / "audio.wav").write_bytes(b"RIFF")
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(nemo, "working_folder", lambda path, linked: None if path == folder else path)
    return folder, attempt, tmp_path / "data/engines/nemo/aside"


def test_a_project_nemo_speech_can_take_no_path_to_is_run_aside_on_a_copy_of_the_sound(no_path):
    folder, attempt, asides = no_path
    with nemo._workplace(folder, attempt, "audio.wav", MODEL) as (root, work, cwd):
        assert root == work == cwd and root.parent == asides
        assert [p.name for p in root.iterdir()] == ["audio.wav"] and (root / "audio.wav").read_bytes() == b"RIFF"
        assert not (root / "audio.wav").samefile(folder / "audio.wav")
        (work / nemo.CONFIG).write_text("settings")
        (work / nemo.OUTPUT).write_text("turns")
    assert (attempt / nemo.CONFIG).read_text() == "settings" and (attempt / nemo.OUTPUT).read_text() == "turns"
    assert not list(asides.iterdir()) and (folder / "audio.wav").read_bytes() == b"RIFF"


def test_no_folder_aside_is_an_install_error_and_leaves_nothing(no_path, monkeypatch):
    folder, attempt, asides = no_path

    def full(src, dst):
        Path(dst).write_bytes(Path(src).read_bytes()[:2])
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(nemo.shutil, "copyfile", full)
        with pytest.raises(proc.EngineError, match="audio.wav cannot be copied to .*: No space left on device; give "
                                                   "the project a folder whose path has plain letters only") as e:
            with nemo._workplace(folder, attempt, "audio.wav", MODEL):
                pass
    assert not isinstance(e.value, nemo.Fault) and not list(asides.iterdir())
    monkeypatch.setattr(nemo, "working_folder", lambda path, linked: None)
    with pytest.raises(proc.EngineError, match="nemo-speech cannot read some characters of .*; give the project a "):
        with nemo._workplace(folder, attempt, "audio.wav", MODEL):
            pass
    assert not list(asides.iterdir()) and not list(attempt.iterdir())


def test_the_folder_aside_is_removed_once_nothing_holds_it(no_path, monkeypatch):
    folder, attempt, asides = no_path
    remove, waits = nemo.shutil.rmtree, []

    def refused(path):  # as Python 3.12 may, where False was expected
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(Path, "exists", refused)
    monkeypatch.setattr(nemo.time, "sleep", waits.append)
    monkeypatch.setattr(nemo.shutil, "rmtree", lambda path, **kwargs: len(waits) > 2 and remove(path, **kwargs))
    with nemo._workplace(folder, attempt, "audio.wav", MODEL):
        pass
    assert not list(asides.iterdir()) and waits == [0, *proc.REPLACE_WAITS_S[:2]]


def test_what_a_killed_run_left_aside_is_removed_a_day_later(no_path):
    asides = no_path[2]
    nemo.sweep_aside()  # no folder yet
    old, recent = asides / "old", asides / "recent"
    for left in (old, recent):
        left.mkdir(parents=True)
        (left / "audio.wav").touch()
    os.utime(old, (time.time() - nemo.ASIDE_KEPT_S - 60,) * 2)
    nemo.sweep_aside()
    assert list(asides.iterdir()) == [recent]


@pytest.mark.parametrize("fault", ["", "cpu=exit1"], ids=["a result", "a failure"])
def test_a_run_aside_gives_what_a_run_in_the_project_gives(project, monkeypatch, fault):
    monkeypatch.setattr(nemo, "working_folder", lambda path, linked: None if path == project.folder else path)
    monkeypatch.setenv("FAKE_NEMO_FAULTS", fault)
    if fault:
        with pytest.raises(nemo.Fault, match="^runtime_error: "):
            project.run(project.ladder("cpu")[0])
    else:
        assert len(project.run(project.ladder("cpu")[0]).output["segments"]) == 6
    argv = project.diarized()[0]["argv"]
    assert "audio.wav" in argv and nemo.CONFIG in argv and nemo.OUTPUT in argv
    assert project.leftovers() == ([] if fault else [nemo.OUTPUT]) and (project.attempt_dir / nemo.CONFIG).is_file()
    assert not list((nemo.paths.nemo_dir() / "aside").iterdir())
