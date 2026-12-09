"""A stand-in for nemo-speech 0.3.1, to test diarization without a GPU or a model. It takes the real binary's arguments,
prints what the core reads, ends as the real one does, and writes its output as the real one does: through `<o>.tmp`
and a rename, with `file` the input's absolute path in the file system's bytes, which need not be UTF-8.

- `--version` prints "nemo-speech 0.3.1".
- `--verbose doctor --json` prints on stderr one ggml_vulkan line per entry of FAKE_NEMO_GPUS ("name,driver
  [,integrated][,coopmat]", entries separated by ";"), and doctor's JSON on stdout. With no GPU it exits 1, its JSON
  saying accelerator_available false. FAKE_NEMO_DRIVER_GPUS (JSON, driver manifest: entries) replaces that list while
  VK_ICD_FILENAMES names one of its manifests: a driver the loader's default choice hides. A VK_ICD_FILENAMES naming
  no file that exists hides every GPU, as for the real loader.
- `--verbose --json diarize audio.wav --config F --preset P --device vulkan:N|cpu --format json -o OUT --force`, with
  the real one's exit codes and its last stderr line a JSON error: 2 for an unknown option, a missing input or any
  argument that is not ASCII (what reaches nemo-speech.exe through the ANSI code page); 3 unless the settings file's
  model_path names a file (relative to the working folder, as the real one reads it); 1 for a GPU it does not list. It
  writes FAKE_NEMO_SEGMENTS (JSON [[start, end, speaker], ...]; by default two speakers taking turns every 2 s, the
  second's first turn starting 0.5 s early, over the first), cut at the end of the WAV.

FAKE_NEMO_FAULTS gives devices a fault, as in "gpu0=abort,cpu=exit1"; "gpuN+coopmat=..." applies only while gpuN runs
with cooperative matrices on (its entry has coopmat, and GGML_VK_DISABLE_COOPMAT is not 1):
- crash: killed by SIGSEGV while writing its output, leaving `<o>.tmp`;
- exit1: a runtime error, exit 1 and its JSON line;
- exit2: an invalid argument, exit 2 and its JSON line;
- hang: never ends, after writing part of `<o>.tmp`;
- garbage: exits 0 with an output that is not NeMo's JSON;
- slow: works at 10x real time;
- abort: killed by SIGABRT at once, with no output and no JSON line, as AMD's packaged Linux driver kills the real one
  with cooperative matrices on.

FAKE_NEMO_RECORD names a file that gets a JSON line for each run, {"run": "version"|"doctor"|"diarize", ...} with the
arguments, the working folder, the GGML_*, VK_* and NEMO_SPEECH_* variables as received and the pid (and for diarize
the device and whether cooperative matrices were on), and a {"terminated": pid} line on SIGTERM.

executable() writes a launcher the core starts like the real binary, as fake_whisper_server's: Linux only."""
import ctypes
import json
import os
import signal
import sys
import threading
import time
import wave
from pathlib import Path

GLOBAL_FLAGS = {"--verbose", "--json"}
DIARIZE_OPTIONS = {"--config", "--preset", "--device", "--format", "-o"}
PR_SET_DUMPABLE = 4


def executable(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "nemo-speech"
    path.write_text(f"#!{sys.executable}\nimport runpy\n"
                    f"runpy.run_path({str(Path(__file__).resolve())!r}, run_name='__main__')\n")
    path.chmod(0o755)
    return path


def note(entry: dict) -> None:
    if os.environ.get("FAKE_NEMO_RECORD"):
        with open(os.environ["FAKE_NEMO_RECORD"], "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def steering_env() -> dict:
    return {k: v for k, v in os.environ.items() if k.startswith(("GGML_", "VK_", "NEMO_SPEECH_"))}


def log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def gpus() -> list[list[str]]:
    icd = os.environ.get("VK_ICD_FILENAMES")
    by_driver = json.loads(os.environ.get("FAKE_NEMO_DRIVER_GPUS") or "{}")
    if icd in by_driver:
        listed = by_driver[icd]
    elif icd and not os.path.isfile(icd):
        listed = ""
    else:
        listed = os.environ.get("FAKE_NEMO_GPUS", "")
    return [entry.split(",") for entry in listed.split(";") if entry]


def fail(code: int, kind: str, message: str, as_json: bool, command: str = "diarize"):
    if as_json:
        log(json.dumps({"error": {"message": message, "type": kind, "command": command, "exit_code": code}}))
    else:
        log(f"error: {message}")
    sys.exit(code)


def die(sig: int) -> None:
    # Not dumpable: the system's crash handler (apport on Ubuntu) would file a report for the Python running this
    ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0)
    signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)
    time.sleep(10)


def doctor() -> None:
    found = gpus()
    if found:
        log(f"ggml_vulkan: Found {len(found)} Vulkan devices:")
    else:
        log("ggml_vulkan: No devices found.")
    devices = []
    for n, (name, driver, *flags) in enumerate(found):
        log(f"ggml_vulkan: {n} = {name} ({driver}) | uma: {int('integrated' in flags)} | fp16: 1 | bf16: 0 | fp4: 0 | "
            f"warp size: 64 | shared memory: 65536 | int dot: 0 | "
            f"matrix cores: {'KHR_coopmat' if 'coopmat' in flags else 'none'}")
        devices.append({"async": True, "description": name, "events": True, "index": n, "name": f"Vulkan{n}",
                        "type": "integrated-gpu" if "integrated" in flags else "gpu"})
    devices.append({"async": False, "description": "Fake CPU", "events": False, "index": len(found), "name": "CPU",
                    "type": "cpu"})
    print(json.dumps({"accelerator_available": bool(found), "accelerator_compiled": True, "devices": devices,
                      "runtime_warnings": [] if found else ["no compatible accelerator/driver was discovered"],
                      "version": "0.3.1"}, indent=2))
    sys.exit(0 if found else 1)


def model_path(config: str) -> str:
    """diar.model_path of the settings file, read as the real reader does: quotes taken off, no escape decoded."""
    path = ""
    for line in Path(config).read_text(encoding="utf-8").splitlines():
        key, _, value = line.strip().partition(":")
        if line.startswith(" ") and key == "model_path":
            value = value.strip()
            path = value[1:-1] if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"" else value
        elif line.startswith(" ") and key:
            raise ValueError(f"unknown key diar.{key}")
    return path


def segments(seconds: float) -> list[list]:
    given = os.environ.get("FAKE_NEMO_SEGMENTS")
    if given:
        turns = json.loads(given)
    else:
        turns = [[2.0 * k, 2.0 * (k + 1), 1 + k % 2] for k in range(int(seconds // 2) + 1)]
        if len(turns) > 1:
            turns[1][0] -= 0.5
    return [[round(start, 3), round(min(end, seconds), 3), speaker] for start, end, speaker in turns
            if start < seconds]


def diarize(args: list[str], as_json: bool) -> None:
    def invalid(message: str):
        fail(2, "invalid_argument", message, as_json)

    options, inputs, rest = {}, [], list(args)
    while rest:
        item = rest.pop(0)
        if item == "--force":
            options[item] = True
        elif item in DIARIZE_OPTIONS and rest:
            options[item] = rest.pop(0)
        elif item.startswith("-"):
            invalid(f"unknown option {item}")
        else:
            inputs.append(item)
    if len(inputs) != 1 or options.get("--format") != "json" or "-o" not in options or "--config" not in options:
        invalid("usage: diarize INPUT --config F --format json -o OUT")
    device = options.get("--device", "cpu")
    if device != "cpu" and not (device.startswith("vulkan:") and device[7:].isdigit()):
        invalid(f"bad --device {device}")
    device = "cpu" if device == "cpu" else f"gpu{device[7:]}"
    listed = gpus()
    entry = listed[int(device[3:])] if device != "cpu" and int(device[3:]) < len(listed) else []
    coopmat = "coopmat" in entry[2:] and os.environ.get("GGML_VK_DISABLE_COOPMAT") != "1"
    note({"run": "diarize", "device": device, "coopmat": coopmat, "argv": sys.argv[1:], "cwd": os.getcwd(),
          "pid": os.getpid(), "env": steering_env()})

    def terminated(*_):
        note({"terminated": os.getpid()})
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
    signal.signal(signal.SIGTERM, terminated)

    faults = dict(item.split("=") for item in os.environ.get("FAKE_NEMO_FAULTS", "").split(",") if item)
    fault = (faults.get(f"{device}+coopmat") if coopmat else None) or faults.get(device)
    source = inputs[0]
    if not os.path.isfile(source):
        invalid(f"input file not found: {os.path.abspath(source)}")
    try:
        model = model_path(options["--config"])
    except (OSError, ValueError) as e:
        invalid(f"bad config {options['--config']}: {e}")
    if not model or not os.path.isfile(model):
        fail(3, "missing_model", f"diarization model not found: {model}", as_json)
    if device != "cpu" and not entry:
        fail(1, "runtime_error", f"use_gpu=true but no matching GPU device found (gpu_device_idx={device[3:]})",
             as_json)
    if fault == "abort":
        die(signal.SIGABRT)
    if fault == "exit1":
        fail(1, "runtime_error", "vk::Device::createComputePipeline: ErrorUnknown", as_json)
    if fault == "exit2":
        fail(2, "invalid_argument", "invalid value", as_json)
    try:
        with wave.open(source) as w:
            seconds = w.getnframes() / w.getframerate()
    except (OSError, EOFError, wave.Error) as e:
        fail(1, "runtime_error", f"cannot read audio {os.path.abspath(source)}: {e}", as_json)
    log("[nemo-speech] diarize session started")
    log(f"diarize: model={model} mode=streaming preset={options.get('--preset')} "
        f"device={device[3:] if device != 'cpu' else -1}")
    out = options["-o"]
    # Not escaped: a folder named in Latin-1 on Linux, or any non-ASCII one under Windows' ANSI code page, gives bytes
    # that are not UTF-8
    data = json.dumps({"file": os.path.abspath(source),
                       "segments": [{"start": s, "end": e, "speaker": n} for s, e, n in segments(seconds)]}, indent=2,
                      ensure_ascii=False).encode("utf-8", "surrogateescape")
    if fault == "slow":
        time.sleep(seconds / 10)
    if fault in ("crash", "hang"):
        Path(out + ".tmp").write_bytes(data[:len(data) // 2])
        if fault == "crash":
            die(signal.SIGSEGV)
        threading.Event().wait()
    if fault == "garbage":
        data = data[:len(data) // 2]
    Path(out + ".tmp").write_bytes(data)
    Path(out).unlink(missing_ok=True)
    os.rename(out + ".tmp", out)
    log(f"{os.path.abspath(source)} -> {out}")
    log("[nemo-speech] diarize finished")


def main(args: list[str]) -> None:
    if any(not item.isascii() for item in args):
        fail(2, "invalid_argument", "an argument is not ASCII", "--json" in args, command="")
    if args[:1] == ["--version"]:
        note({"run": "version", "argv": args, "cwd": os.getcwd(), "pid": os.getpid(), "env": steering_env()})
        print("nemo-speech 0.3.1")
        return
    flags = set()
    while args and args[0] in GLOBAL_FLAGS:
        flags.add(args.pop(0))
    command, args = (args[0], args[1:]) if args else ("", [])
    if command == "doctor" and args == ["--json"]:
        note({"run": "doctor", "argv": sys.argv[1:], "cwd": os.getcwd(), "pid": os.getpid(), "env": steering_env()})
        doctor()
    elif command == "diarize":
        diarize(args, "--json" in flags)
    else:
        fail(2, "invalid_argument", f"unknown command {command!r}", "--json" in flags, command=command)


if __name__ == "__main__":
    main(sys.argv[1:])
