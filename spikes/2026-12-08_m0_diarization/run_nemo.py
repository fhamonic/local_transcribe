"""Candidate B: Nemotron 3 Diarization in NeMo-Speech.cpp (prebuilt v0.3.1 Linux Vulkan archive), on each recording.

    python3 run_nemo.py --engine-name nemo_v3_vulkan --device vulkan:0 --icd radv [--set test|tune] [--keys R01]
    python3 run_nemo.py --engine-name nemo_v3_cpu --device cpu
    options: --preset v3-streaming|v3-offline (default: none passed, the engine's streaming default)

`nemo-speech diarize` never names the device it runs on (its log says only device=N, even with --verbose), so
"device" is the description that `nemo-speech doctor --json` gives for the same device under the same environment,
plus the ICD file and its package version. The amdgpu fdinfo sampled during the run (in "notes" and "run.gpu") shows
which PCI device actually did the work.

Install layout under <work>/engines/nemo/: nemo-speech-0.3.1-linux-x86_64-vulkan/ (the extracted archive) and
models/Nemotron-3-Diarization.q8_0.gguf."""
import json
import os
import subprocess

import run_common as rc

BIN = os.path.join(rc.ENGINES, "nemo", "nemo-speech-0.3.1-linux-x86_64-vulkan", "bin", "nemo-speech")
MODEL = os.path.join(rc.ENGINES, "nemo", "models", "Nemotron-3-Diarization.q8_0.gguf")
ICDS = {"radv": "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json", "amdvlk": "/etc/vulkan/icd.d/amd_icd64.json"}


def icd_package(icd):
    try:
        lib = json.load(open(icd))["ICD"]["library_path"]
        # Keep the ":amd64" qualifier: with the i386 package also installed, a bare name prints both versions.
        pkg = subprocess.run(["dpkg", "-S", lib], capture_output=True, text=True).stdout.split(": ")[0].strip()
        ver = subprocess.run(["dpkg-query", "-W", "-f", "${Version}", pkg], capture_output=True, text=True).stdout
        return f"{pkg} {ver}".strip() or lib
    except (OSError, ValueError, KeyError):
        return "package unknown"


def vulkan_device(binary, env, index):
    """Description of Vulkan<index> in `nemo-speech doctor --json` run with env, or None."""
    r = subprocess.run([binary, "doctor", "--json"], capture_output=True, text=True, env=env)
    try:
        devices = json.loads(r.stdout)["devices"]
    except (ValueError, KeyError):
        return None
    for d in devices:
        if d.get("name") == f"Vulkan{index}":
            return f"{d['description']} ({d['memory_total'] / 1024 ** 3:.1f} GiB, nemo-speech doctor: Vulkan{index})"
    return None


def main():
    p = rc.parser(__doc__.split("\n")[0])
    p.add_argument("--device", default="vulkan:0", help="cpu or vulkan:N (N as listed by nemo-speech doctor)")
    p.add_argument("--icd", default="radv",
                   help="Vulkan driver for vulkan devices: radv, amdvlk or a path to an ICD json (ignored for cpu)")
    p.add_argument("--preset", help="v3-streaming or v3-offline; default: not passed (engine default, streaming)")
    p.add_argument("--binary", default=BIN)
    p.add_argument("--model", default=MODEL)
    args = p.parse_args()
    runs, raw = rc.dirs(args.engine_name)
    version = subprocess.run([args.binary, "--version"], capture_output=True, text=True,
                             env=rc.engine_env()[0]).stdout.strip()
    if args.device == "cpu":
        env, env_note = rc.engine_env(rc.env_args(args) or None)
        device = rc.cpu_model()
    elif args.device.startswith("vulkan"):
        icd = ICDS.get(args.icd, args.icd)
        if not os.path.exists(icd):
            raise SystemExit(f"no ICD file {icd}")
        env, env_note = rc.engine_env({"VK_ICD_FILENAMES": icd, **rc.env_args(args)})
        index = int(args.device.split(":")[1]) if ":" in args.device else 0
        name = vulkan_device(args.binary, env, index)
        if name is None:
            raise SystemExit(f"nemo-speech doctor lists no Vulkan{index} under {icd}")
        device = f"{name}, ICD {os.path.basename(icd)} ({icd_package(icd)})"
    else:
        raise SystemExit("--device must be cpu or vulkan[:N]")
    preset = args.preset or "default (not passed; v3-streaming for this model)"
    for rec in rc.selected(args):
        key = rec["key"]
        skip = rc.should_skip(runs, key, args.retry_failed)
        if skip:
            print(f"{key} skipped: {skip}")
            continue
        base = os.path.join(raw, key)
        rc.warm(rec["wav"])
        argv = [args.binary, "diarize", rec["wav"], "--model", args.model, "--device", args.device,
                "--format", "json", "--recording-id", key, "-o", base + ".nemo.json", "--force"]
        if args.preset:
            argv += ["--preset", args.preset]
        res = rc.run_guarded(argv, env, base + ".stdout", base + ".log", base + ".time",
                             args.max_rss_gb, not args.no_backstop)
        turns, error = None, None
        if res["ok"]:
            try:
                segs = json.load(open(base + ".nemo.json"))["segments"]
                turns = [[s["start"], s["end"], f"speaker_{s['speaker']}"] for s in segs]
            except (OSError, ValueError, KeyError, TypeError) as e:
                error = f"JSON output did not parse: {e}"
        busy = sorted(pci for pci, g in res["gpu"].items() if g["engine_ms"] > 0)
        if res["ok"] and error is None and args.device != "cpu" and not busy:
            # A Vulkan run that did no GPU work fell back to the CPU: recorded as failed, not under a GPU name.
            error = "no GPU engine time on any device (amdgpu fdinfo): not a Vulkan run"
        ok = res["ok"] and error is None
        out = {
            "engine": args.engine_name, "key": key, "duration": rc.wav_duration(rec["wav"]), "turns": turns or [],
            "seconds": res["seconds"],
            "device": device + (f", GPU work on PCI {' '.join(busy)}" if args.device != "cpu" and busy else ""),
            "peak_rss_mb": round(res["peak_rss_mb"], 1),
            "engine_version": version, "preset": preset, "model": os.path.basename(args.model),
            "command": rc.public_argv(argv, rec["wav"], key), "run": res,
        }
        notes = [f"{version}, --device {args.device}, preset {preset}; timing and RSS from {res['seconds_source']}",
                 "device name from nemo-speech doctor --json under the same env (diarize does not log it)"
                 if args.device != "cpu" else "", rc.WARM_NOTE,
                 f"load average before {res['loadavg_before']}, after {res['loadavg_after']}",
                 f"peak threads {res['peak_threads']}", rc.gpu_note(res["gpu"]), env_note]
        if not ok:
            out["error"] = error or ("killed over the memory limit" if res["killed_over_limit"]
                                     else f"engine failed (exit {res['exit_status']}, signal {res['signal']})")
            notes.append(out["error"])
        out["notes"] = "; ".join(n for n in notes if n)
        path = rc.record(runs, key, out, ok)
        print(rc.summary_line(key, rec, res, turns if ok else None, ok) + ("" if ok else f"  -> {os.path.basename(path)}: {out['error']}"))


if __name__ == "__main__":
    main()
