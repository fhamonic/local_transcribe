"""Candidate A: speakrs (pyannote community-1 pipeline in Rust), prebuilt CLI, on each recording of a set.

Two passes per recording, because the CLI prints one variant per call: the exclusive pass (at most one speaker at a
time, like the reference's exclusive diarization) is the one timed and scored; the overlapping pass runs after it and
is kept as raw/<engine>/<key>.overlap.rttm, its time recorded under "overlap_pass" only.

    python3 run_speakrs.py --engine-name speakrs_cpu [--set test|tune] [--keys R01,R02] [--mode cpu] [--skip-overlap]

Install layout under <work>/engines/speakrs/: bin/speakrs (v0.8.1 x86_64 Linux release) and models/ (the 9 CPU-mode
files of avencera/speakrs-models at revision 67f963b6a1d94fcd4678948237b3cc8bd69bf1d8)."""
import os
import subprocess

import run_common as rc

BIN = os.path.join(rc.ENGINES, "speakrs", "bin", "speakrs")
MODELS = os.path.join(rc.ENGINES, "speakrs", "models")


def parse_rttm(path):
    """RTTM lines -> [[start, end, label]]. Field 5 is a duration, not an end time."""
    turns = []
    for line in open(path):
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            start, dur = float(f[3]), float(f[4])
            turns.append([round(start, 6), round(start + dur, 6), f[7]])
    return turns


def main():
    p = rc.parser(__doc__.split("\n")[0])
    p.add_argument("--mode", default="cpu", help="speakrs execution mode (this build: cpu, cuda, cuda-fast)")
    p.add_argument("--binary", default=BIN)
    p.add_argument("--model-dir", default=MODELS)
    p.add_argument("--skip-overlap", action="store_true", help="skip the second, overlapping pass")
    args = p.parse_args()
    runs, raw = rc.dirs(args.engine_name)
    version = subprocess.run([args.binary, "--version"], capture_output=True, text=True).stdout.strip()
    env, env_note = rc.engine_env(rc.env_args(args) or None)
    device = rc.cpu_model() if args.mode == "cpu" else f"speakrs mode {args.mode}"
    for rec in rc.selected(args):
        key = rec["key"]
        skip = rc.should_skip(runs, key, args.retry_failed)
        if skip:
            print(f"{key} skipped: {skip}")
            continue
        base = os.path.join(raw, key)
        rc.warm(rec["wav"])
        argv = [args.binary, "diarize", "--mode", args.mode, "--model-dir", args.model_dir, "--file-id", key]
        res = rc.run_guarded(argv + ["--exclusive", rec["wav"]], env, base + ".rttm", base + ".log", base + ".time",
                             args.max_rss_gb, not args.no_backstop)
        turns, error = None, None
        if res["ok"]:
            try:
                turns = parse_rttm(base + ".rttm")
            except (OSError, ValueError, IndexError) as e:
                error = f"RTTM did not parse: {e}"
        out = {
            "engine": args.engine_name, "key": key, "duration": rc.wav_duration(rec["wav"]), "turns": turns or [],
            "seconds": res["seconds"], "device": device, "peak_rss_mb": round(res["peak_rss_mb"], 1),
            "engine_version": version, "mode": args.mode, "output": "exclusive (--exclusive)",
            "command": rc.public_argv(argv + ["--exclusive", rec["wav"]], rec["wav"], key), "run": res,
        }
        notes = [f"{version}, --mode {args.mode}, exclusive segments; timing and RSS from {res['seconds_source']}",
                 rc.WARM_NOTE, f"load average before {res['loadavg_before']}, after {res['loadavg_after']}",
                 f"peak threads {res['peak_threads']}", rc.gpu_note(res["gpu"]), env_note]
        ok = res["ok"] and error is None
        if ok and not args.skip_overlap:
            # Written before the overlap pass: on a multi-hour recording an interruption there must not lose the
            # timed pass. The record is rewritten below with the overlap pass added.
            out["notes"] = "; ".join(n for n in notes + ["overlapping pass not finished"] if n)
            rc.record(runs, key, out, True)
            ov = rc.run_guarded(argv + [rec["wav"]], env, base + ".overlap.rttm", base + ".overlap.log",
                                base + ".overlap.time", args.max_rss_gb, not args.no_backstop)
            out["overlap_pass"] = {"rttm": os.path.relpath(base + ".overlap.rttm", rc.WORK), **ov}
            notes.append(f"overlapping pass {'ok' if ov['ok'] else 'FAILED'} in {ov['seconds']:.1f} s, kept in raw/ only")
        if not ok:
            out["error"] = error or ("killed over the memory limit" if res["killed_over_limit"]
                                     else f"engine failed (exit {res['exit_status']}, signal {res['signal']})")
            notes.append(out["error"])
        out["notes"] = "; ".join(n for n in notes if n)
        path = rc.record(runs, key, out, ok)
        print(rc.summary_line(key, rec, res, turns if ok else None, ok) + ("" if ok else f"  -> {os.path.basename(path)}: {out['error']}"))


if __name__ == "__main__":
    main()
