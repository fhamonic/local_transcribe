"""Tuning of run_route_d.py's grouping, on the TUNING recordings (T01..T20) only. Scores come from score.score(), the
function behind `python3 score.py --set tune`; every evaluation appends one row to <work>/tune_route_d.tsv.

    venv-d/bin/python -W ignore tune_route_d.py prepare 10 6 15 0   # fill the cache for these split lengths (0 = no split)
    venv-d/bin/python -W ignore tune_route_d.py oracle               # each unit gets its majority reference label: the ceiling
    venv-d/bin/python -W ignore tune_route_d.py scale T08 T12 T17    # cosine distance between units, same or other reference label
    venv-d/bin/python -W ignore tune_route_d.py eval tag key=value ...   # one configuration (DEFAULTS of run_route_d.py otherwise)

Objective, fixed before the search: median "words" + median "words on other speakers" (score.py's w.oth, over the
recordings where other speakers hold 5%+), tie-breaker: same speaker count. Prints recording keys and labels only."""
import json
import os
import sys
import time

import numpy as np

import m0common as m
import run_route_d as rr
import score

TSV = os.path.join(rr.rc.WORK, "tune_route_d.tsv")
COLUMNS = ["time", "tag", *rr.DEFAULTS, "frames", "words", "frames_others", "words_others", "objective", "same_count",
           "n_recordings", "n_others", "groups_median", "words_by_key"]
RECS = m.recordings("tune")
db = m.connect()
WORDS = {rec["key"]: rr.words_of(db, rec["cid"]) for rec in RECS}


def summarize(rows):
    """The medians of score.py's summary line, by the same rules."""
    fe = [r["frames_either"] for r in rows]
    words = [r["words"] for r in rows if r["words"] is not None]
    fo = [r["frames_others"] for r in rows if r["frames_others"] is not None and r["others_share"] >= 0.05]
    wo = [r["words_others"] for r in rows if r["words_others"] is not None and r["others_share"] >= 0.05]
    s = {"frames": np.median(fe), "words": np.median(words), "frames_others": np.median(fo),
         "words_others": np.median(wo), "same_count": sum(r["ref_speakers"][0] == r["cand_speakers"][0] for r in rows),
         "n_recordings": len(rows), "n_others": len(wo)}
    s["objective"] = s["words"] + s["words_others"]
    return s


def log(tag, cfg, s, rows, groups):
    new = not os.path.exists(TSV)
    with open(TSV, "a") as f:
        if new:
            f.write("\t".join(COLUMNS) + "\n")
        vals = {"time": time.strftime("%H:%M:%S"), "tag": tag, **cfg, **s, "groups_median": float(np.median(groups)),
                "words_by_key": " ".join(f"{r['key']}:{100 * r['words']:.1f}" for r in rows)}
        f.write("\t".join(f"{100 * vals[c]:.2f}" if c in ("frames", "words", "frames_others", "words_others", "objective")
                          else str(vals[c]) for c in COLUMNS) + "\n")
    print(f"{tag:<28} frames {100 * s['frames']:5.1f}  words {100 * s['words']:5.1f}  oth.frames {100 * s['frames_others']:5.1f}  "
          f"oth.words {100 * s['words_others']:5.1f}  objective {100 * s['objective']:6.2f}  same count {s['same_count']}/{s['n_recordings']}  "
          f"groups median {np.median(groups):.0f}", flush=True)


def evaluate(tag, cfg):
    rows, groups = [], []
    for rec in RECS:
        texts, starts = WORDS[rec["key"]]
        run = rr.route(rec, texts, starts, cfg, reuse=True, embed_all=True)
        rows.append(score.score(rec, run, db))
        groups.append(run["counts"]["groups"])
    s = summarize(rows)
    log(tag, cfg, s, rows, groups)
    return s, rows


def reference_grid(rec, n):
    g, labels = score.grid_from_reference(m.reference(rec), n)
    return g, labels


def unit_truth(rec, c, vad):
    """Majority reference label of each unit's speech frames (else of its whole span), -1 if none; and its purity."""
    g, _ = reference_grid(rec, len(c["prob"]))
    lab, purity = np.full(len(c["units"]), -1), np.zeros(len(c["units"]))
    for i, (s, e, _) in enumerate(c["units"]):
        a, b = rr.frames(s, e)
        seg, p = g[a:b], c["prob"][a:b]
        sel = seg[(p >= vad) & (seg >= 0)]
        if not len(sel):
            sel = seg[seg >= 0]
        if len(sel):
            counts = np.bincount(sel)
            lab[i], purity[i] = int(np.argmax(counts)), counts.max() / len(sel)
    return lab, purity


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "prepare":
        for split in [float(x) for x in args] or [rr.DEFAULTS["split_s"]]:
            cfg = dict(rr.DEFAULTS, split_s=split)
            tot_audio = tot = 0.0
            for rec in RECS:
                texts, starts = WORDS[rec["key"]]
                run = rr.route(rec, texts, starts, cfg, reuse=True, embed_all=True)
                st = run["stages"]
                tot_audio += run["duration"]
                tot += run["seconds"]
                print(f"split {split:g} {rec['key']} {rec['minutes']:5.1f} min: sat {st['sat']:.1f} s, vad {st['vad']:.1f} s, "
                      f"embed {st['embed']:.1f} s, cluster {st['cluster']:.2f} s; {run['counts']['units']} units; "
                      f"cached before: {','.join(run['cached_stages']) or '-'}", flush=True)
            print(f"split {split:g}: {tot:.0f} s for {tot_audio / 3600:.2f} h of audio (stage sum, cached stages included)")
    elif mode == "oracle":
        for split in [float(x) for x in args] or [rr.DEFAULTS["split_s"]]:
            cfg = dict(rr.DEFAULTS, split_s=split)
            rows = []
            for rec in RECS:
                texts, starts = WORDS[rec["key"]]
                c = rr.compute(rec, texts, starts, cfg, reuse=True, embed_all=True)
                lab, _ = unit_truth(rec, c, cfg["vad"])
                labels = rr.attach_by_time(c["units"], lab)
                turns, _ = rr.output(c["units"], labels, c["prob"], cfg["vad"], c["E"], c["speech"], lab >= 0)
                rows.append(score.score(rec, {"turns": turns}, db))
            s = summarize(rows)
            log(f"oracle_split{split:g}", cfg, s, rows, [0])
            print("  self (floor of the word method), median: "
                  f"{100 * np.median([r['words_self'] for r in rows if r['words_self'] is not None]):.1f}")
    elif mode == "scale":
        cfg = dict(rr.DEFAULTS)
        for key in args:
            rec = next(r for r in RECS if r["key"] == key)
            texts, starts = WORDS[key]
            c = rr.compute(rec, texts, starts, cfg, reuse=True, embed_all=True)
            lab, purity = unit_truth(rec, c, cfg["vad"])
            for lo, hi in ((1, 2), (2, 4), (4, 1e9)):
                sel = np.isfinite(c["E"][:, 0]) & (lab >= 0) & (purity >= 0.9) & (c["speech"] >= lo) & (c["speech"] < hi)
                X = rr.unit_rows(c["E"][sel].astype(np.float64))
                D = 1 - X @ X.T
                same = lab[sel][:, None] == lab[sel][None, :]
                iu = np.triu_indices(len(X), 1)
                ds, dd = D[iu][same[iu]], D[iu][~same[iu]]
                q = lambda v: " ".join(f"{x:.2f}" for x in np.percentile(v, [10, 25, 50, 75, 90])) if len(v) else "-"
                print(f"{key} units with {lo}-{hi:g} s of speech, purity 0.9+: n={sel.sum()}; cosine distance percentiles 10/25/50/75/90: "
                      f"same label {q(ds)} | other label {q(dd)}")
    elif mode == "eval":
        cfg = dict(rr.DEFAULTS)
        for kv in args[1:]:
            k, v = kv.split("=")
            cfg[k] = (v.lower() in ("1", "true", "yes")) if isinstance(rr.DEFAULTS[k], bool) else float(v)
        evaluate(args[0], cfg)


if __name__ == "__main__":
    main()
