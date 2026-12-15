"""Shared by run_speakrs.py and run_nemo.py: recording selection, one guarded engine run, and the run records.

A run that succeeds is written to <work>/runs/<engine>/<key>.json in the format of score.py. A run that fails (killed
over the memory limit, nonzero exit, output that does not parse) is written to <key>.failed.json instead, so score.py
neither scores it as empty turns nor counts its seconds; a later call skips it unless --retry-failed. Raw engine
output, its stderr and the /usr/bin/time report stay in <work>/raw/<engine>/<key>.*"""
import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import wave

from m0common import CONFIG, recordings

WORK = CONFIG["work"]
ENGINES = os.path.join(WORK, "engines")
TIME = "/usr/bin/time"
POLL = 0.2


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--set", choices=["test", "tune"], default="test")
    p.add_argument("--keys", help="comma-separated subset, e.g. R01,R02")
    p.add_argument("--engine-name", required=True, help="output folder under runs/ and raw/, e.g. speakrs_cpu")
    p.add_argument("--max-rss-gb", type=float, default=18.0, help="kill the run above this resident memory")
    p.add_argument("--no-backstop", action="store_true", help="do not run the engine in a memory-capped systemd scope")
    p.add_argument("--retry-failed", action="store_true", help="run again the recordings that have a .failed.json")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                   help="set for the engine, after the shell's driver, device and thread variables are removed "
                        "(repeatable; recorded under 'env set'), e.g. GGML_VK_DISABLE_COOPMAT=1")
    return p


def env_args(args):
    """{KEY: VALUE} of the --env options."""
    out = {}
    for item in args.env:
        k, sep, v = item.partition("=")
        if not sep or not k:
            sys.exit(f"--env wants KEY=VALUE, got {item!r}")
        out[k] = v
    return out


def selected(args):
    recs = recordings(args.set)
    if not args.keys:
        return recs
    want = [k.strip() for k in args.keys.split(",") if k.strip()]
    unknown = sorted(set(want) - {r["key"] for r in recs})
    if unknown:
        sys.exit(f"unknown keys for set {args.set}: {' '.join(unknown)}")
    return [r for r in recs if r["key"] in want]


def dirs(name):
    runs, raw = os.path.join(WORK, "runs", name), os.path.join(WORK, "raw", name)
    os.makedirs(runs, exist_ok=True)
    os.makedirs(raw, exist_ok=True)
    return runs, raw


def should_skip(runs, key, retry_failed):
    if os.path.exists(os.path.join(runs, f"{key}.json")):
        return "done"
    failed = os.path.join(runs, f"{key}.failed.json")
    if os.path.exists(failed):
        if not retry_failed:
            return "failed before (use --retry-failed)"
        os.remove(failed)
    return None


DROP = {"LD_LIBRARY_PATH", "LD_PRELOAD", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "NODEVICE_SELECT", "DRI_PRIME"}
# Driver, device and thread selection left over from a whisper bench in the same shell (MESA_VK_DEVICE_SELECT,
# GGML_VK_DISABLE_COOPMAT, AMD_VULKAN_ICD, DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1, OMP_NUM_THREADS...) would
# otherwise reach the engine without showing in its record.
DROP_PREFIXES = ("VK_", "GGML_", "MESA_VK_", "AMD_VULKAN_", "DISABLE_LAYER_AMD_", "OMP_", "RAYON_", "ORT_")


def engine_env(extra=None):
    """os.environ minus what changes which libraries load, which driver, device or thread count is used, or sends
    credentials, plus extra. Returns (env, note).

    Starting from an empty env breaks Mesa and systemd-run (HOME, XDG_RUNTIME_DIR, D-Bus). Keeping LD_LIBRARY_PATH
    makes nemo-speech resolve libstdc++ from the user's /opt toolchain instead of the system one."""
    env = dict(os.environ)
    removed = sorted(k for k in list(env) if k in DROP or k.startswith(DROP_PREFIXES))
    for k in removed:
        del env[k]
    env.update(extra or {})
    parts = []
    if removed:
        parts.append("env removed: " + ", ".join(removed))
    if extra:
        parts.append("env set: " + ", ".join(f"{k}={v}" for k, v in extra.items()))
    return env, "; ".join(parts)


def cpu_model():
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            return f"{line.split(':', 1)[1].strip()} ({os.cpu_count()} threads)"
    return f"unknown CPU ({os.cpu_count()} threads)"


def wav_duration(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


WARM_NOTE = "wav read into the page cache before the timed run"


def warm(path):
    """Reads the file once, untimed, into the page cache. The wavs sit on a rotational drive: without this the first
    engine to touch a recording pays its cold read (about 5 s on R06) and the engines that follow do not."""
    with open(path, "rb") as f:
        while f.read(1 << 24):
            pass


def loadavg():
    return " ".join(open("/proc/loadavg").read().split()[:3])


def _descendants(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        for task in glob.glob(f"/proc/{p}/task/*/children"):
            try:
                todo.extend(int(c) for c in open(task).read().split())
            except OSError:
                pass
    return out


def _status(pid):
    rss, threads = 0, 0
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
            elif line.startswith("Threads:"):
                threads = int(line.split()[1])
    except OSError:
        pass
    return rss, threads


def _drm(pid, clients):
    """Updates clients[(pci, client id)] = {engine ns, vram KiB} from the amdgpu fdinfo of pid's /dev/dri files."""
    for fd in glob.glob(f"/proc/{pid}/fd/*"):
        try:
            if not os.readlink(fd).startswith("/dev/dri/"):
                continue
            info = dict(l.split(":", 1) for l in open(f"/proc/{pid}/fdinfo/{os.path.basename(fd)}") if ":" in l)
        except OSError:
            continue
        if "drm-pdev" not in info:
            continue
        key = (info["drm-pdev"].strip(), info.get("drm-client-id", "").strip())
        ns = sum(int(v.split()[0]) for k, v in info.items() if k.startswith("drm-engine-"))
        vram = int(info.get("drm-memory-vram", "0").split()[0])
        c = clients.setdefault(key, {"ns": 0, "vram": 0})
        c["ns"], c["vram"] = max(c["ns"], ns), max(c["vram"], vram)


def _backstop_ok():
    if not shutil.which("systemd-run"):
        return False
    return subprocess.run(["systemd-run", "--user", "--scope", "-q", "--", "true"], capture_output=True).returncode == 0


def _parse_time(path):
    """/usr/bin/time -v report -> (elapsed seconds, max RSS bytes, exit status, signal)."""
    elapsed = rss = status = sig = None
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return elapsed, rss, status, sig
    for line in lines:
        s = line.strip()
        if s.startswith("Elapsed (wall clock) time"):
            # The label itself holds colons; the value is after the last "): " and is m:ss.ss or h:mm:ss.
            parts = s.rsplit("): ", 1)[1].split(":")
            elapsed = sum(float(x) * 60 ** i for i, x in enumerate(reversed(parts)))
        elif s.startswith("Maximum resident set size (kbytes):"):
            rss = int(s.rsplit(":", 1)[1]) * 1024
        elif s.startswith("Exit status:"):
            status = int(s.rsplit(":", 1)[1])
        elif s.startswith("Command terminated by signal"):
            sig = int(s.rsplit(" ", 1)[1])
    return elapsed, rss, status, sig


def run_guarded(argv, env, stdout_path, stderr_path, time_path, max_rss_gb, backstop=True):
    """Runs argv under /usr/bin/time -v, killing its process group if the summed RSS of the tree exceeds max_rss_gb.

    With backstop, the run sits in a systemd user scope capped 2 GB above the limit with no swap: the 0.2 s poll can
    miss a fast allocation, and the cap keeps the kernel's OOM killer inside the scope. Returns a dict; "ok" is False
    when the run was killed or exited nonzero."""
    limit = int(max_rss_gb * 1024 ** 3)
    have_time = os.path.exists(TIME)
    cmd = ([TIME, "-v", "-o", time_path] if have_time else []) + list(argv)
    use_scope = backstop and _backstop_ok()
    if use_scope:
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={int(max_rss_gb + 2)}G",
               "-p", "MemorySwapMax=0", "--"] + cmd
    peak_rss, peak_threads, clients, killed = 0, 0, {}, False
    load_before = loadavg()
    t0 = time.monotonic()
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        p = subprocess.Popen(cmd, stdout=out, stderr=err, env=env, start_new_session=True)
        try:
            while p.poll() is None:
                tree = _descendants(p.pid)
                rss = 0
                for pid in tree:
                    r, th = _status(pid)
                    rss += r
                    peak_threads = max(peak_threads, th)
                    _drm(pid, clients)
                peak_rss = max(peak_rss, rss)
                if rss > limit:
                    killed = True
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                    break
                time.sleep(POLL)
        except BaseException:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise
    wall = time.monotonic() - t0
    elapsed, time_rss, status, sig = _parse_time(time_path) if have_time else (None, None, None, None)
    gpu = {}
    for (pci, _), c in clients.items():
        g = gpu.setdefault(pci, {"engine_ms": 0.0, "vram_mb": 0.0})
        g["engine_ms"] += c["ns"] / 1e6
        g["vram_mb"] += c["vram"] / 1024
    res = {
        "ok": not killed and p.returncode == 0 and status in (0, None) and sig is None,
        "killed_over_limit": killed, "returncode": p.returncode, "exit_status": status, "signal": sig,
        "seconds": elapsed if elapsed is not None and not killed else wall,
        "seconds_source": "/usr/bin/time -v" if elapsed is not None and not killed else "time.monotonic",
        "peak_rss_mb": (time_rss if time_rss and not killed else peak_rss) / 1024 ** 2,
        "peak_rss_source": "/usr/bin/time -v" if time_rss and not killed else f"/proc poll every {POLL} s",
        "poll_peak_rss_mb": peak_rss / 1024 ** 2, "peak_threads": peak_threads,
        "gpu": {k: {"engine_ms": round(v["engine_ms"], 1), "vram_mb": round(v["vram_mb"], 1)} for k, v in gpu.items()},
        "memory_cap": f"systemd scope MemoryMax={int(max_rss_gb + 2)}G" if use_scope else "none",
        "loadavg_before": load_before, "loadavg_after": loadavg(),
    }
    if not res["ok"] and not killed and sig == signal.SIGKILL and use_scope:
        res["note"] = "SIGKILL from outside the poll: probably the scope's memory cap"
    return res


def gpu_note(gpu):
    busy = [f"{pci} ({g['engine_ms']:.0f} ms engine time, peak VRAM {g['vram_mb']:.0f} MB)"
            for pci, g in sorted(gpu.items()) if g["engine_ms"] > 0]
    idle = [pci for pci, g in sorted(gpu.items()) if g["engine_ms"] == 0]
    s = "GPU work (amdgpu fdinfo): " + (", ".join(busy) if busy else "none")
    return s + (f"; opened but idle: {', '.join(idle)}" if idle else "")


def public_argv(argv, wav, key):
    """argv with the recording's path replaced, so records never carry the source file name."""
    return [f"<wav {key}>" if a == wav else os.path.relpath(a, WORK) if a.startswith(WORK) else a for a in argv]


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def record(runs, key, obj, ok):
    path = os.path.join(runs, f"{key}.json" if ok else f"{key}.failed.json")
    write_json(path, obj)
    return path


def summary_line(key, rec, res, turns=None, ok=None):
    """ok: the run's final verdict when the runner rejected a run the engine itself finished (default res["ok"])."""
    ok = res["ok"] if ok is None else ok
    rt = f"{rec['minutes'] * 60 / res['seconds']:6.1f}x RT" if ok and res["seconds"] else "     - x RT"
    spk = len({t[2] for t in turns}) if turns is not None else "-"
    state = "ok" if ok else ("KILLED over memory limit" if res["killed_over_limit"] else "FAILED")
    return (f"{key} {rec['minutes']:6.1f} min  {state:<8} {res['seconds']:8.1f} s  {rt}  "
            f"peak RSS {res['peak_rss_mb']:7.0f} MB  threads {res['peak_threads']:3d}  speakers {spk}")
