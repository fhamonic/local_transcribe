"""Scores diarization candidates against the stored pyannote community-1 results, recording by recording.

A candidate writes one JSON per recording to <work>/runs/<engine>/<key>.json:
    {"engine": str, "key": "R01", "duration": seconds,
     "turns": [[start_s, end_s, label], ...],          # overlapping turns allowed
     "vectors": {label: [float, ...]},                   # optional: one voice vector per speaker
     "seconds": wall-clock seconds of the run, "device": what ran it (CPU model or GPU + driver), "notes": str}

Scores (decided before any candidate ran):
- frames: 10 ms frames, best one-to-one mapping of labels. "either" = share of the frames where either side has
  speech that get the same speaker: the measure of ../2026-12-08_backend_probe/compare_diar.py, whose noise floor
  (pyannote on CPU against itself on GPU) is 98.66%. "both" = same, over frames where both have speech.
  Where a candidate's turns overlap, a frame goes to the turn that started last; the reference uses pyannote's own
  exclusive diarization.
- words: each word of the stored transcript that sniff_machine put in a pyannote turn keeps that turn's speaker as
  truth. The candidate's speaker for the word is its label at the word's anchor (middle of [start, min(end, next
  start)]), or the nearest labelled frame within 0.5 s; otherwise none, which counts as wrong. Best one-to-one
  mapping. The same rule applied to the reference frames gives "words_self": the floor of the method.
- others: the same two scores restricted to the reference speech of everyone except the recording's main speaker,
  with the mapping found on all frames (or all words). Added after a check: a fake candidate that gives every frame
  to one speaker reaches a median of 83.6% on frames and 90.1% on words over the 30 recordings, because most are
  dominated by one voice; it scores 0 here.
- speakers: labels holding at least 2% of the speech time (and the raw count).
- speech: missed = reference speech the candidate leaves without a speaker; extra = candidate speech outside the
  reference speech, both as a share of the reference speech.

    python3 score.py <engine> [<engine> ...]     # prints a table and writes <work>/scores/<engine>.json
    python3 score.py --set tune <engine> ...    # the tuning recordings (T01..); writes <work>/scores/<engine>.tune.json"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from m0common import CONFIG, connect, recordings, reference

WORK = CONFIG["work"]
FPS = 100


def grid_from_turns(turns, n):
    labels = sorted({t[2] for t in turns})
    g = np.full(n, -1, dtype=np.int32)
    for start, end, label in sorted(turns, key=lambda t: t[0]):
        g[int(round(start * FPS)):int(round(end * FPS))] = labels.index(label)
    return g, labels


def grid_from_reference(ref, n):
    labels = sorted(ref["exclusive_diarization"])
    g = np.full(n, -1, dtype=np.int32)
    for k, label in enumerate(labels):
        for start, end in ref["exclusive_diarization"][label]:
            g[int(round(start * FPS)):int(round(end * FPS))] = k
    return g, labels


def mapping(a, b, na, nb, mask):
    """{b label: a label}: the best one-to-one mapping on the masked frames (or words)."""
    conf = np.zeros((max(na, 1), max(nb, 1)))
    sel = mask & (a >= 0) & (b >= 0)
    np.add.at(conf, (a[sel], b[sel]), 1)
    r, c = linear_sum_assignment(-conf)
    return {int(j): int(i) for i, j in zip(r, c)}


def agree(a, b, m, mask):
    """Share of the masked items where b, mapped through m, equals a."""
    if mask.sum() == 0:
        return None
    mapped = np.array([m.get(int(x), -2) for x in range(-1, int(b.max()) + 1 if len(b) else 0)])
    return float(((mapped[b[mask] + 1]) == a[mask]).sum() / mask.sum())


def speakers(g, nlabels):
    t = np.bincount(g[g >= 0], minlength=nlabels)
    return int((t >= 0.02 * t.sum()).sum()) if t.sum() else 0, int((t > 0).sum())


def word_labels(words, g):
    """Label of each word in grid g at its anchor, or nearest labelled frame within 0.5 s, else -1."""
    out = np.full(len(words), -1, dtype=np.int32)
    n = len(g)
    for k, (start, end, nxt) in enumerate(words):
        stop = min(end, nxt) if nxt is not None else end
        stop = max(stop, start + 10)
        f = min(int((start + stop) / 2 / 1000 * FPS), n - 1)
        if g[f] >= 0:
            out[k] = g[f]
            continue
        lo, hi = max(0, f - FPS // 2), min(n, f + FPS // 2 + 1)
        idx = np.nonzero(g[lo:hi] >= 0)[0]
        if len(idx):
            out[k] = g[lo + idx[np.argmin(np.abs(idx + lo - f))]]
    return out


def score(rec, run, db):
    ref = reference(rec)
    n = int(ref["duration"] * FPS) + 1
    a, la = grid_from_reference(ref, n)
    b, lb = grid_from_turns(run["turns"], n)
    either, both = (a >= 0) | (b >= 0), (a >= 0) & (b >= 0)
    rows = db.execute("select w.start_ms, w.end_ms, t.speaker from words w left join turns t on t.id = w.turn_id "
                      "where w.content_id = ? order by w.idx", (rec["cid"],)).fetchall()
    starts = [r[0] for r in rows]
    words = [(r[0], r[1], starts[i + 1] if i + 1 < len(rows) else None) for i, r in enumerate(rows)]
    keep = [i for i, r in enumerate(rows) if r[2] is not None and r[2] in la]
    truth = np.array([la.index(rows[i][2]) for i in keep], dtype=np.int32)
    cand = word_labels([words[i] for i in keep], b)
    self_ = word_labels([words[i] for i in keep], a)

    main = int(np.argmax(np.bincount(a[a >= 0], minlength=len(la))))
    m = mapping(a, b, len(la), len(lb), either)
    everyone = np.ones(len(truth), dtype=bool)

    def word_share(x, others=False):
        if len(truth) == 0:
            return None
        wm = mapping(truth, x, len(la), max(len(lb), len(la)), everyone)
        return agree(truth, x, wm, (truth != main) if others else everyone)

    ref_speech = (a >= 0).sum()
    return {
        "key": rec["key"], "minutes": rec["minutes"],
        "frames_either": agree(a, b, m, either), "frames_both": agree(a, b, m, both),
        "frames_others": agree(a, b, m, (a >= 0) & (a != main)),
        "words": word_share(cand), "words_self": word_share(self_), "words_others": word_share(cand, True),
        "others_share": float(((a >= 0) & (a != main)).sum() / ref_speech), "n_words": int(len(truth)),
        "missed": float(((a >= 0) & (b < 0)).sum() / ref_speech), "extra": float(((a < 0) & (b >= 0)).sum() / ref_speech),
        "ref_speakers": speakers(a, len(la)), "cand_speakers": speakers(b, len(lb)),
        "seconds": run.get("seconds"), "rtf": (ref["duration"] / run["seconds"]) if run.get("seconds") else None,
        "device": run.get("device"),
    }


def main():
    args = sys.argv[1:]
    which = "test"
    if "--set" in args:
        i = args.index("--set")
        if i + 1 >= len(args) or args[i + 1] not in ("test", "tune"):
            sys.exit("usage: score.py [--set test|tune] <engine> [<engine> ...]")
        which = args[i + 1]
        del args[i:i + 2]
    db = connect()
    os.makedirs(os.path.join(WORK, "scores"), exist_ok=True)
    for engine in args:
        rows, missing = [], []
        for rec in recordings(which):
            path = os.path.join(WORK, "runs", engine, f"{rec['key']}.json")
            if not os.path.exists(path):
                missing.append(rec["key"])
                continue
            rows.append(score(rec, json.load(open(path)), db))
        out = f"{engine}.json" if which == "test" else f"{engine}.{which}.json"  # a tune run never overwrites test scores
        json.dump(rows, open(os.path.join(WORK, "scores", out), "w"), indent=1)
        print(f"\n{engine}: {len(rows)} recordings scored" + (f"; missing: {' '.join(missing)}" if missing else ""))
        print(f"{'key':>4} {'min':>6} {'frames':>7} {'both':>6} {'others':>7} {'words':>6} {'self':>6} {'w.oth':>6} {'oth%':>5} {'missed':>7} {'extra':>6} {'spk ref':>8} {'spk cand':>9} {'x RT':>6}")
        for r in rows:
            w = f"{100 * r['words']:.1f}" if r["words"] is not None else "-"
            s = f"{100 * r['words_self']:.1f}" if r["words_self"] is not None else "-"
            rt = f"{r['rtf']:.1f}" if r["rtf"] else "-"
            fo = f"{100 * r['frames_others']:.1f}" if r["frames_others"] is not None else "-"
            wo = f"{100 * r['words_others']:.1f}" if r["words_others"] is not None else "-"
            fb = f"{100 * r['frames_both']:.1f}" if r["frames_both"] is not None else "-"  # None when no frame has speech on both sides
            print(f"{r['key']:>4} {r['minutes']:>6.1f} {100 * r['frames_either']:>7.1f} {fb:>6} {fo:>7} {w:>6} {s:>6} {wo:>6} {100 * r['others_share']:>5.1f} "
                  f"{100 * r['missed']:>7.1f} {100 * r['extra']:>6.1f} {str(r['ref_speakers'][0]) + '/' + str(r['ref_speakers'][1]):>8} "
                  f"{str(r['cand_speakers'][0]) + '/' + str(r['cand_speakers'][1]):>9} {rt:>6}")
        if rows:
            fe = np.array([r["frames_either"] for r in rows])
            same = sum(r["ref_speakers"][0] == r["cand_speakers"][0] for r in rows)
            total_audio = sum(reference(rec)["duration"] for rec in recordings(which) if any(r["key"] == rec["key"] for r in rows))
            secs = [r["seconds"] for r in rows if r["seconds"]]
            words = [r["words"] for r in rows if r["words"] is not None]
            fo = [r["frames_others"] for r in rows if r["frames_others"] is not None and r["others_share"] >= 0.05]
            wo = [r["words_others"] for r in rows if r["words_others"] is not None and r["others_share"] >= 0.05]
            print(f"median frames {100 * np.median(fe):.1f}% (pass: 90% or more); median words {100 * np.median(words):.1f}%; "
                  f"median on other speakers' speech, over the {len(fo)} recordings where they hold 5%+: frames {100 * np.median(fo):.1f}%, words {100 * np.median(wo):.1f}%; "
                  f"same speaker count on {same} of {len(rows)} (pass: 8 in 10 = {0.8 * len(rows):.0f}); "
                  + (f"overall {total_audio / sum(secs):.1f}x real time over {len(secs)} runs (pass: 10x or more)" if len(secs) == len(rows) else "timing incomplete"))
            worst = sorted(rows, key=lambda r: r["frames_either"])[:5]
            print("worst five by frames: " + ", ".join(f"{r['key']} ({100 * r['frames_either']:.1f}%)" for r in worst))


if __name__ == "__main__":
    main()
