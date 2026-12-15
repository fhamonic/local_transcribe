"""Candidate D: no diarization model. SaT sentences of the stored transcript, Silero speech inside each sentence,
one WeSpeaker embedding per sentence piece, pieces grouped by voice. All on CPU through route_d.py.

    venv-d/bin/python -W ignore run_route_d.py [--set test|tune] [--keys R01,R02] [--engine-name route_d_cpu]
                                               [--overwrite] [--reuse-cache] [--embed-all] [clustering options]

Per recording:
1. Words of the stored transcript (text, start), read-only from the database. Not timed. Speaker labels are not read.
2. SaT sat-12l-sm sentences (route_d.sat_sentences); sentence spans by the old rule (route_d.sentence_spans: first word
   to next sentence, at most 1.5 s after the last word's start).
3. Silero speech probability of every 10 ms frame of the recording.
4. Units: a sentence whose span is longer than split_s is cut at the word starts nearest to equal parts, so each
   piece is at most about split_s; each piece is a unit of its own (it may get its own group).
5. Each unit's audio is its speech frames only (probability >= vad), joined. A unit with at least min_speech_s of
   speech is embedded (WeSpeaker ResNet34-LM, L2-normalised); the others are not.
6. Grouping (cluster()): average-linkage agglomerative clustering on cosine distance, cut at threshold, of the units
   with at least core_s of speech; every embedded unit then joins the group whose centroid is closest (core units too
   when reassign is set); groups holding less than min_group_s of speech are dissolved into the closest remaining group.
7. Units without an embedding (too little speech) take the group of the nearest grouped unit in time (gap between
   spans; previous one on a tie), so every word of the transcript gets a speaker. Nothing is left unlabelled.
8. Output in the format of score.py: turns = the speech frames of each unit with its group label (runs of 10 ms
   frames, merged across units); vectors = one L2-normalised, speech-weighted mean embedding per group.

"seconds" is the wall time of steps 2 to 8 for that recording: loading the audio and the three ONNX models (sessions
are recreated for every recording, as a separate engine process would), SaT, VAD, embeddings and grouping. Python
imports, the database read and one untimed read of the wav into the page cache (as run_common.warm does for the
other engines) are outside it.

Cache: <work>/cache/route_d/<key>/ holds the SaT sentence starts, the VAD probabilities and the unit embeddings with
the seconds each stage took. It is always written but read only with --reuse-cache (tuning, where only the grouping
changes). A run that reuses the cache reports the cached stage seconds plus the grouping it ran, and says so in
"notes". Measurement runs must not pass --reuse-cache. --embed-all embeds every unit with 0.5 s or more of speech, so
min_speech_s can be tuned from the cache."""
import argparse
import hashlib
import json
import os
import resource
import time
import traceback

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

import m0common as m
import route_d as d
import run_common as rc

CACHE = os.path.join(rc.WORK, "cache", "route_d")

# Tuned on T01..T20 (tune_route_d.py, <work>/tune_route_d.tsv): median frames 86.4%, words 95.2%, other speakers frames 75.4% / words 84.0%, same speaker count 8 of 20.
DEFAULTS = dict(split_s=6.0, vad=0.5, min_speech_s=0.5, core_s=3.0, threshold=0.55, reassign=True, min_group_s=0.0)


def unit_rows(X):
    """Rows of X divided by their norm (NaN rows stay NaN)."""
    return X / np.linalg.norm(X, axis=1, keepdims=True)


# ---- stages ----

def words_of(db, cid):
    """(texts, start seconds) of the stored transcript, in order."""
    rows = db.execute("select text, start_ms from words where content_id = ? order by idx", (cid,)).fetchall()
    return [r[0] for r in rows], [r[1] / 1000 for r in rows]


def fingerprint(texts, starts):
    return hashlib.sha256("\n".join(f"{t}\t{s:.3f}" for t, s in zip(texts, starts)).encode()).hexdigest()[:16]


def units_of(word_starts, starts, split_s):
    """[(start, end, sentence index)]: each sentence's span, cut into pieces of at most about split_s at word starts."""
    out = []
    for k, (s, e) in enumerate(d.sentence_spans(word_starts, starts)):
        n = int(np.ceil((e - s) / split_s)) if split_s else 1
        if n <= 1:
            out.append((s, e, k))
            continue
        stop = starts[k + 1] if k + 1 < len(starts) else len(word_starts)
        inner = sorted({w for w in word_starts[starts[k] + 1:stop] if s < w < e})
        cuts = []
        for j in range(1, n):
            target = s + j * (e - s) / n
            cuts.append(min(inner, key=lambda w: abs(w - target)) if inner else target)
        bounds = sorted({s, e, *cuts})
        out.extend((a, b, k) for a, b in zip(bounds, bounds[1:]))
    return out


def frames(start, end):
    return int(round(start * 100)), int(round(end * 100))


def speech_seconds(prob, units, vad):
    return np.array([(prob[a:b] >= vad).sum() / 100 for a, b in (frames(s, e) for s, e, _ in units)])


def reset_models():
    """Drop route_d's loaded models so the next recording loads them again (and pays for it in its seconds)."""
    d._sat = None
    d._sessions.clear()


def compute(rec, texts, word_starts, cfg, reuse, embed_all):
    """{starts, prob, units, speech, E, stage seconds, cached stages}: steps 2 to 5 for one recording."""
    folder = os.path.join(CACHE, rec["key"])
    os.makedirs(folder, exist_ok=True)
    fp = fingerprint(texts, word_starts)
    out = {"cached": []}
    reset_models()

    path = os.path.join(folder, "sat.json")
    cached = json.load(open(path)) if reuse and os.path.exists(path) else None
    if cached and cached["fingerprint"] == fp:
        out["starts"], out["t_sat"] = cached["starts"], cached["seconds"]
        out["cached"].append("sat")
    else:
        t0 = time.monotonic()
        out["starts"] = d.sat_sentences(texts)
        out["t_sat"] = time.monotonic() - t0
        rc.write_json(path, {"fingerprint": fp, "starts": out["starts"], "seconds": out["t_sat"]})

    wav = None
    path = os.path.join(folder, "vad.npz")
    if reuse and os.path.exists(path):
        z = np.load(path)
        out["prob"], out["t_vad"], out["duration"] = z["prob"], float(z["seconds"]), float(z["duration"])
        out["cached"].append("vad")
    else:
        t0 = time.monotonic()
        wav = d.load_wav(rec["wav"])
        out["prob"] = d.speech_mask(wav)
        out["t_vad"] = time.monotonic() - t0
        out["duration"] = len(wav) / d.SR
        np.savez(path, prob=out["prob"], seconds=out["t_vad"], duration=out["duration"])

    out["units"] = units_of(word_starts, out["starts"], cfg["split_s"])
    out["speech"] = speech_seconds(out["prob"], out["units"], cfg["vad"])
    embed_min = d.MIN_EMBED_S if embed_all else max(d.MIN_EMBED_S, cfg["min_speech_s"])
    path = os.path.join(folder, f"emb_split{cfg['split_s']:g}_vad{cfg['vad']:g}.npz")
    z = np.load(path) if reuse and os.path.exists(path) else None
    if z is not None and str(z["fingerprint"]) == fp and float(z["embed_min"]) <= embed_min \
            and np.array_equal(z["units"], np.array(out["units"])):
        out["E"], out["t_embed"] = z["E"], float(z["seconds"])
        out["cached"].append("embed")
    else:
        t0 = time.monotonic()
        if wav is None:
            wav = d.load_wav(rec["wav"])
        E = np.full((len(out["units"]), 256), np.nan, dtype=np.float32)
        for i, (s, e, _) in enumerate(out["units"]):
            if out["speech"][i] >= embed_min:
                E[i] = d.embed([d.speech_audio(wav, out["prob"], s, e, cfg["vad"])])[0]
        out["E"] = E
        out["t_embed"] = time.monotonic() - t0
        np.savez(path, fingerprint=fp, units=np.array(out["units"]), E=E, embed_min=embed_min, seconds=out["t_embed"])
    return out


def centroids(X, w, groups, ids):
    C = np.stack([np.average(X[groups == g], axis=0, weights=w[groups == g]) for g in ids])
    return unit_rows(C)


def cluster(E, speech, cfg):
    """Group of each unit (0 = most speech), -1 where the unit is not embedded or under min_speech_s."""
    n = len(E)
    labels = np.full(n, -1, dtype=np.int64)
    ok = np.isfinite(E[:, 0]) & (speech >= cfg["min_speech_s"])
    if not ok.any():
        return labels
    X = np.zeros_like(E, dtype=np.float64)
    X[ok] = unit_rows(E[ok].astype(np.float64))
    core = ok & (speech >= cfg["core_s"])
    if core.sum() < 2:
        core = ok
    idx = np.nonzero(core)[0]
    if len(idx) == 1:
        labels[idx] = 0
    else:
        labels[idx] = fcluster(linkage(X[idx], method="average", metric="cosine"), t=cfg["threshold"],
                               criterion="distance") - 1
    ids = np.unique(labels[core])
    C = centroids(X, speech, labels, ids)
    join = ok if cfg["reassign"] else ok & ~core
    labels[join] = ids[np.argmax(X[join] @ C.T, axis=1)]
    while cfg["min_group_s"] > 0:
        ids = np.unique(labels[ok])
        size = np.array([speech[labels == g].sum() for g in ids])
        if len(ids) < 2 or size.min() >= cfg["min_group_s"]:
            break
        drop = ids[np.argmin(size)]  # smallest first, one at a time: its units join the closest remaining group
        keep = ids[ids != drop]
        C = centroids(X, speech, labels, keep)
        moved = labels == drop
        labels[moved] = keep[np.argmax(X[moved] @ C.T, axis=1)]
    ids = np.unique(labels[ok])
    order = ids[np.argsort([-speech[labels == g].sum() for g in ids], kind="stable")]
    remap = {int(g): i for i, g in enumerate(order)}
    return np.array([remap[int(g)] if g >= 0 else -1 for g in labels], dtype=np.int64)


def attach_by_time(units, labels):
    """Each unlabelled unit takes the label of the nearest labelled unit in time (previous one on a tie)."""
    labels = labels.copy()
    have = np.nonzero(labels >= 0)[0]
    if not len(have):
        labels[:] = 0
        return labels
    starts = np.array([u[0] for u in units])
    ends = np.array([u[1] for u in units])
    for i in np.nonzero(labels < 0)[0]:
        j = np.searchsorted(have, i)
        best, gap = None, np.inf
        for c in ([have[j - 1]] if j > 0 else []) + ([have[j]] if j < len(have) else []):
            g = max(0.0, starts[c] - ends[i], starts[i] - ends[c])
            if g < gap:
                best, gap = c, g
        labels[i] = labels[best]
    return labels


def name(g):
    return f"SPEAKER_{g:02d}"


def output(units, labels, prob, vad, E, speech, grouped):
    """(turns, vectors): the speech frames of each unit under its label; one vector per group from its grouped units."""
    n = len(prob)
    grid = np.full(n, -1, dtype=np.int64)
    for (s, e, _), g in zip(units, labels):
        a, b = frames(s, e)
        sel = np.arange(a, min(b, n))
        sel = sel[prob[sel] >= vad]
        grid[sel] = g
    turns = []
    change = np.nonzero(np.diff(np.concatenate([[-1], grid, [-1]])))[0]
    for a, b in zip(change[:-1], change[1:]):
        if grid[a] >= 0:
            turns.append([round(a / 100, 2), round(b / 100, 2), name(int(grid[a]))])
    vectors = {}
    for g in np.unique(labels[grouped]):
        sel = grouped & (labels == g)
        v = np.average(unit_rows(E[sel].astype(np.float64)), axis=0, weights=speech[sel])
        vectors[name(int(g))] = [round(float(x), 6) for x in v / np.linalg.norm(v)]
    return turns, vectors


def route(rec, texts, word_starts, cfg, reuse=False, embed_all=False):
    """The run record of one recording (format of score.py, plus stage seconds and counts)."""
    t_start = time.monotonic()
    c = compute(rec, texts, word_starts, cfg, reuse, embed_all)
    t_computed = time.monotonic()
    t0 = time.monotonic()
    grouped_labels = cluster(c["E"], c["speech"], cfg)
    labels = attach_by_time(c["units"], grouped_labels)
    turns, vectors = output(c["units"], labels, c["prob"], cfg["vad"], c["E"], c["speech"], grouped_labels >= 0)
    t_cluster = time.monotonic() - t0
    stages = {"sat": c["t_sat"], "vad": c["t_vad"], "embed": c["t_embed"], "cluster": t_cluster}
    if c["cached"]:
        seconds = sum(stages.values())
    else:
        seconds = time.monotonic() - t_start
        stages["other"] = seconds - sum(stages.values())
    speech = c["speech"]
    return {
        "engine": None, "key": rec["key"], "duration": c["duration"], "turns": turns, "vectors": vectors,
        "seconds": seconds, "device": rc.cpu_model(), "config": cfg,
        "stages": {k: round(v, 3) for k, v in stages.items()}, "cached_stages": c["cached"],
        "counts": {"words": len(texts), "sentences": len(c["starts"]), "units": len(c["units"]),
                   "grouped_units": int((grouped_labels >= 0).sum()),
                   "grouped_speech_s": round(float(speech[grouped_labels >= 0].sum()), 1),
                   "attached_by_time_units": int((grouped_labels < 0).sum()),
                   "attached_by_time_speech_s": round(float(speech[grouped_labels < 0].sum()), 1),
                   "groups": len(vectors)},
        "compute_wall_s": round(t_computed - t_start, 3),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--set", choices=["test", "tune"], default="test")
    p.add_argument("--keys", help="comma-separated subset, e.g. R01,R02")
    p.add_argument("--engine-name", default="route_d_cpu", help="output folder under <work>/runs/")
    p.add_argument("--overwrite", action="store_true", help="run again recordings that already have an output")
    p.add_argument("--reuse-cache", action="store_true", help="tuning only: read cached stages; seconds are then not a measurement")
    p.add_argument("--embed-all", action="store_true", help="embed every unit with 0.5 s+ of speech (for tuning min_speech_s)")
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), type=(lambda s: s.lower() in ("1", "true", "yes")) if isinstance(v, bool) else float, default=v)
    args = p.parse_args()
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    runs = os.path.join(rc.WORK, "runs", args.engine_name)
    os.makedirs(runs, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import wtpsplit  # noqa: F401  imported before any timing, like the other imports
    db = m.connect()
    threads = f"ONNX Runtime intra-op threads {d.THREADS or 'default'} for SaT and WeSpeaker, 1 for Silero"
    print(f"config {json.dumps(cfg)}; {threads}" + ("; REUSING CACHE: seconds are not a measurement" if args.reuse_cache else ""))
    for rec in rc.selected(args):
        key = rec["key"]
        done = os.path.join(runs, f"{key}.json")
        if os.path.exists(done) and not args.overwrite:
            print(f"{key} skipped: done (use --overwrite)")
            continue
        texts, word_starts = words_of(db, rec["cid"])
        rc.warm(rec["wav"])
        load_before = rc.loadavg()
        try:
            out = route(rec, texts, word_starts, cfg, args.reuse_cache, args.embed_all)
        except Exception as e:  # recorded as failed, so score.py neither scores it nor counts its seconds
            hide = lambda s: s.replace(rec["wav"], f"<wav {key}>")  # records never carry the source file name
            rc.record(runs, key, {"engine": args.engine_name, "key": key, "error": hide(repr(e)),
                                  "traceback": hide(traceback.format_exc()), "config": cfg}, False)
            print(f"{key} FAILED: {hide(repr(e))}")
            continue
        out["engine"] = args.engine_name
        out["process_peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        out["loadavg_before"], out["loadavg_after"] = load_before, rc.loadavg()
        st = out["stages"]
        out["notes"] = "; ".join(filter(None, [
            f"stages (s): " + ", ".join(f"{k} {v:.1f}" for k, v in st.items()),
            threads, rc.WARM_NOTE, f"load average before {load_before}, after {out['loadavg_after']}",
            f"cached stages {', '.join(out['cached_stages'])}: their seconds are those of the run that filled the cache"
            if out["cached_stages"] else "all stages computed in this run",
            "process_peak_rss_mb is the peak of the runner process so far, earlier recordings included"]))
        if os.path.exists(os.path.join(runs, f"{key}.failed.json")):
            os.remove(os.path.join(runs, f"{key}.failed.json"))
        rc.record(runs, key, out, True)
        c = out["counts"]
        print(f"{key} {rec['minutes']:6.1f} min  {out['seconds']:7.1f} s  {rec['minutes'] * 60 / out['seconds']:6.1f}x RT  "
              f"sat {st['sat']:.1f} vad {st['vad']:.1f} embed {st['embed']:.1f} cluster {st['cluster']:.2f}  "
              f"{c['sentences']} sentences, {c['units']} units ({c['grouped_units']} grouped), {c['groups']} groups"
              + ("  [cached: " + ",".join(out["cached_stages"]) + "]" if out["cached_stages"] else ""), flush=True)


if __name__ == "__main__":
    main()
