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
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from local_transcribe import proc, vcruntime
from local_transcribe.proc import EngineError

_DEVICE = re.compile(r"^ggml_vulkan: (\d+) = (.*) \(([^()]*)\) \| uma: (\d) \|.*\| matrix cores: (\S+)")
# The driver of a device known only from an engine's JSON listing (nemo.list_devices), which may not name it
UNKNOWN_DRIVER = "unknown"


@dataclass(frozen=True)
class Device:
    index: int  # the engine's -dev number
    name: str
    driver: str  # "radv", "AMD proprietary driver", "NVIDIA", ...
    integrated: bool
    matrix_cores: str  # "none", "KHR_coopmat", "KHR_coopmat_m1", "NV_coopmat2", ...
    env: dict = field(default_factory=dict, compare=False)  # what was set to see it this way (driver choice)

    @property
    def amd_packaged_driver(self) -> bool:
        return self.driver == "AMD proprietary driver"

    @property
    def coopmat_off_attempt(self) -> bool:
        """True when the device gets an attempt with ggml's cooperative-matrix shaders off: AMD's packaged driver
        aborts while compiling them on the first request on Linux (Milestone 0, PLAN.md 3.6), and runs them on Windows,
        faster (large-v3 on the RX 7900 GRE: 70-74 s against 80 s for 12 min of audio). supervisor.device_attempts
        decides whether they are tried on first. A device that reports no matrix cores never builds them; one whose
        driver is unknown may be on AMD's."""
        return (self.amd_packaged_driver or self.driver == UNKNOWN_DRIVER) and self.matrix_cores != "none"


def parse_devices(log: str, env: dict | None = None) -> list[Device]:
    devices = []
    for line in log.splitlines():
        m = _DEVICE.match(line.strip())
        if m:
            devices.append(Device(int(m[1]), m[2].strip(), m[3], m[4] == "1", m[5], dict(env or {})))
    return devices


NO_LIBRARY = re.compile(r"error while loading shared libraries: .*")


class ListingFailed(EngineError):
    """`--help` ended in an error without listing a device: a Vulkan driver that crashes while it is asked, for
    instance. The CPU may still work, so callers go on without these GPUs."""


def list_devices(server: Path, env: dict | None = None, timeout: float = 60) -> list[Device]:
    """The Vulkan devices `server` sees with `env` added to the environment. Raises EngineError when the engine cannot
    start at all, which would otherwise look like a machine without a GPU, and ListingFailed when it started but
    failed before listing any device."""
    server = Path(os.path.abspath(server))
    try:
        # Run from its own folder: ggml also loads backend libraries it finds in the current one
        out = proc.run([str(server), "--help"], cwd=server.parent, env=clean_env(env), timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ListingFailed(f"{server} --help took over {timeout:.0f} s") from None
    except OSError as e:
        raise EngineError(f"cannot run {server}: {e.strerror or e}") from e
    text = out.stdout + "\n" + out.stderr
    devices = parse_devices(text, env)
    missing = NO_LIBRARY.search(text)
    if not devices and (out.returncode == proc.STATUS_DLL_NOT_FOUND or (out.returncode != 0 and missing)):
        reason = missing[0] if missing else proc.exit_reason(out.returncode, server)
        raise EngineError(f"{server} cannot start: {reason}")
    if not devices and out.returncode != 0:  # --help exits 0 with or without a GPU
        raise ListingFailed(f"{server} --help ended with {proc.exit_reason(out.returncode, server)}")
    # Without ggml-vulkan.dll it runs, and lists no GPU. Told once: for the listing without another driver's variables
    gone = None if devices or env else vcruntime.lost(server)
    if gone:
        raise ListingFailed(f"{server} lacks {', '.join(gone)}. {vcruntime.EXTRACT}")
    return devices


def clean_env(extra: dict | None = None) -> dict:
    """The current environment without the variables that change which libraries or devices an engine gets, plus
    `extra`. A shell profile can point LD_LIBRARY_PATH at another C++ runtime, GGML_BACKEND_PATH at another tool's
    backend, and a leftover device or driver setting would silently override the choice made here."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "GGML_BACKEND_PATH", "GGML_VK_VISIBLE_DEVICES",
                        "GGML_VK_DISABLE_COOPMAT", "GGML_DISABLE_VULKAN", "MESA_VK_DEVICE_SELECT",
                        "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "VK_ICD_FILENAMES", "VK_DRIVER_FILES",
                        "VK_ADD_DRIVER_FILES", "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE",
                        "VK_INSTANCE_LAYERS", "VK_LOADER_LAYERS_ENABLE")}
    env.update(extra or {})
    return env


def icd_manifests() -> list[Path]:
    """The Vulkan driver manifests installed on Linux, in the loader's search folders. Windows registers drivers in the
    registry instead."""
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


def other_driver_envs() -> list[dict]:
    """Environments that show the engine the drivers the loader's default choice may hide: on Linux each installed
    driver alone; on Windows the default with AMD's switchable-graphics layer off, the layer that hides RADV on Linux
    (whether it hides anything on Windows, such as the NVIDIA GPU of a Ryzen laptop, is unmeasured)."""
    if sys.platform == "win32":
        return [{"DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1": "1"}]
    return [{"VK_ICD_FILENAMES": str(m), "VK_DRIVER_FILES": str(m)} for m in icd_manifests()]


def candidates(binary: Path, report=None, *, lister) -> list[Device]:
    """Every (driver, device) way the engine can reach a GPU, as `lister(binary, env)` lists them: first as the loader
    offers them by default, then through other_driver_envs(). Discrete GPUs come before integrated ones; duplicates
    (the same device through the same driver) are dropped. A listing that fails is told to `report` and skipped: one
    broken driver must not hide the others, nor the CPU."""
    listings = []
    for env in [None, *other_driver_envs()]:
        try:
            listings.append(lister(binary, env))
        except ListingFailed as e:
            if report:
                report(f"no GPU listed{' with ' + ' '.join(f'{k}={v}' for k, v in env.items()) if env else ''}: {e}")
    unique, seen = [], set()
    for devices in listings:
        # Twin cards share a name and a driver: counted within one listing, both stay, and the next listing of the
        # same pair adds nothing
        nth = Counter()
        for d in devices:
            key = (d.name, d.driver, nth[d.name, d.driver])
            nth[d.name, d.driver] += 1
            if key not in seen:
                seen.add(key)
                unique.append(d)
    return sorted(unique, key=lambda d: (d.integrated, d.amd_packaged_driver))
