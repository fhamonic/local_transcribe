"""The GPUs a ggml engine can use, as the engine itself reports them.

whisper-server loads its ggml backends before reading its arguments, so `whisper-server --help` prints one line per
Vulkan device it would use, in the order its `-dev N` option counts them:

    ggml_vulkan: 0 = Radeon RX 7900 GRE (RADV GFX1100) (radv) | uma: 0 | fp16: 1 | ... | matrix cores: none

Asking the engine, rather than the Vulkan loader, gives exactly the list the engine will pick from: ggml drops CPU
devices and keeps one driver per GPU, and implicit layers can hide drivers (AMD's packaged driver hides RADV)."""
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

_DEVICE = re.compile(r"^ggml_vulkan: (\d+) = (.*) \(([^()]*)\) \| uma: (\d) \|.*\| matrix cores: (\S+)")


@dataclass(frozen=True)
class Device:
    index: int  # the engine's -dev number
    name: str
    driver: str  # "radv", "AMD proprietary driver", "NVIDIA", ...
    integrated: bool
    matrix_cores: str  # "none", "KHR_coopmat", "NV_coopmat2", ...
    env: dict = field(default_factory=dict, compare=False)  # what was set to see it this way (driver choice)

    @property
    def amd_packaged_driver(self) -> bool:
        # Aborts while compiling ggml's cooperative-matrix shaders on the first request (Milestone 0, PLAN.md 3.6)
        return self.driver == "AMD proprietary driver"


def parse_devices(log: str, env: dict | None = None) -> list[Device]:
    devices = []
    for line in log.splitlines():
        m = _DEVICE.match(line.strip())
        if m:
            devices.append(Device(int(m[1]), m[2].strip(), m[3], m[4] == "1", m[5], dict(env or {})))
    return devices


def list_devices(server: Path, env: dict | None = None, timeout: float = 60) -> list[Device]:
    """The Vulkan devices `server` sees with `env` added to the environment."""
    run_env = clean_env(env)
    try:
        out = subprocess.run([str(server), "--help"], env=run_env, capture_output=True, text=True, errors="replace",
                             timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_devices(out.stdout + "\n" + out.stderr, env)


def clean_env(extra: dict | None = None) -> dict:
    """The current environment without the variables that change which libraries or devices an engine gets, plus
    `extra`. A shell profile can point LD_LIBRARY_PATH at another C++ runtime, and a leftover device setting would
    silently override the choice made here."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "GGML_VK_VISIBLE_DEVICES",
                        "GGML_VK_DISABLE_COOPMAT", "MESA_VK_DEVICE_SELECT", "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE")}
    env.update(extra or {})
    return env


def icd_manifests() -> list[Path]:
    """The Vulkan driver manifests installed on Linux, in the loader's search folders. Windows registers drivers in the
    registry instead, and there the loader's default choice is used."""
    if not sys.platform.startswith("linux"):
        return []
    home = Path.home()
    config_dirs = [os.environ.get("XDG_CONFIG_HOME") or str(home / ".config")]
    config_dirs += (os.environ.get("XDG_CONFIG_DIRS") or "/etc/xdg").split(":")
    data_dirs = [os.environ.get("XDG_DATA_HOME") or str(home / ".local/share")]
    data_dirs += (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")
    folders = [Path(d) / "vulkan/icd.d" for d in config_dirs] + [Path("/etc/vulkan/icd.d")]
    folders += [Path(d) / "vulkan/icd.d" for d in data_dirs]
    seen, out = set(), []
    for folder in folders:
        for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
            if path.resolve() not in seen:
                seen.add(path.resolve())
                out.append(path)
    return out


def candidates(server: Path) -> list[Device]:
    """Every (driver, device) way the engine can reach a GPU: first as the loader offers them by default, then, on
    Linux, through each installed driver alone. Discrete GPUs come before integrated ones; duplicates (the same
    device through the same driver) are dropped."""
    found = list_devices(server)
    for manifest in icd_manifests():
        found += list_devices(server, {"VK_ICD_FILENAMES": str(manifest), "VK_DRIVER_FILES": str(manifest)})
    unique, seen = [], set()
    for d in found:
        if (d.name, d.driver) not in seen:
            seen.add((d.name, d.driver))
            unique.append(d)
    return sorted(unique, key=lambda d: (d.integrated, d.amd_packaged_driver))
