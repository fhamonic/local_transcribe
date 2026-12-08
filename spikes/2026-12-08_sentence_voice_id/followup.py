"""Follow-up to sentence_e2e.py, from its cache: (1) per-sentence scores when the reference comes from ANOTHER video,
for the right person and for other people; (2) the same decision taken once per GROUP of sentences (clustered by voice)
and (3) once per pyannote label (the stored turn embeddings), instead of once per sentence.

    python3 followup.py <cache dir>"""
import json, sys
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from common import *

cache = sys.argv[1]; CONTENTS = tuple(map(cid_of, ("R22", "R20", "R11", "R02", "R23"))); THRESHOLDS = (0.3, 0.4, 0.5)
db = connect(); refs = reference_voices(db); ids = sorted(refs)
named = {}
for cid, label, sid in db.execute("select d.content_id, l.speaker, l.speaker_id from speaker_labels l join diarizations d on d.id = l.diarization_id where l.source = 'human'"):
    named[(cid, label)] = sid or 0

genuine, impostor = [], []  # (duration s, similarity): reference of another video, right person / someone else
best_wrong = []  # per sentence of a named label: its highest similarity to a reference that is NOT that person
groups_rows = []
for cid in CONTENTS:
    z = np.load(f"{cache}/{key_of(cid)}.npz"); emb = z["emb"]; spans = z["spans"]; dur = (spans[:, 1] - spans[:, 0]) / 1000
    labels = [json.loads(x) for x in z["labels"]]; dom = [max(l, key=l.get) if l else None for l in labels]
    cross = [i for i in ids if cid not in refs[i][1]]  # references made from other videos only
    R = np.stack([refs[i][0] for i in cross])
    ok = ~np.isnan(emb[:, 0])
    for i in np.where(ok)[0]:
        truth = named.get((cid, dom[i]))
        if truth is None:
            continue  # nobody said who this label is
        s = emb[i] @ R.T
        for k, sid in enumerate(cross):
            (genuine if sid == truth else impostor).append((dur[i], float(s[k]), cid))
        best_wrong.append(max((float(s[k]) for k, sid in enumerate(cross) if sid != truth), default=-1.0))
    # (2) one decision per group of sentences
    idx = np.where(ok & np.array([d is not None for d in dom]))[0]; core = idx[dur[idx] >= 2.0]
    g = fcluster(linkage(emb[core], method="average", metric="cosine"), t=0.7, criterion="distance")
    for gid in sorted(set(g)):
        members = core[g == gid]; share = dur[members].sum() / dur[core].sum()
        if share < 0.02:
            continue
        v = np.average(emb[members], axis=0, weights=dur[members]); v /= np.linalg.norm(v)
        votes = {}
        for m in members:
            votes[dom[m]] = votes.get(dom[m], 0) + dur[m]
        label = max(votes, key=votes.get); truth = named.get((cid, label))
        sims = {sid: float(v @ refs[sid][0]) for sid in cross}
        best = max(sims, key=sims.get)
        wrong = max((x for sid, x in sims.items() if sid != truth), default=None)  # best score of a reference that is NOT this person
        groups_rows.append((cid, share, dur[members].sum(), label, truth, best, sims[best], sims.get(truth) if truth else None, wrong))

def rate(rows, t, lo=0, hi=1e9):
    x = [s for d, s, _ in rows if lo <= d < hi]
    return f"{100 * np.mean(np.array(x) >= t):.0f}% (n={len(x)})" if x else "-"

print("(1) Per sentence, reference from another video. Share of comparisons that pass the threshold:")
print(f"    right person: {len(genuine)} comparisons from contents {keys_of({c for _, _, c in genuine})} (one person); other people: {len(impostor)} comparisons from contents {keys_of({c for _, _, c in impostor})}")
for name, lo, hi in (("all sentences", 0, 1e9), ("under 3 s", 0, 3), ("3 s and more", 3, 1e9)):
    print(f"    {name:>14}: " + "; ".join(f"thr {t}: right person accepted {rate(genuine, t, lo, hi)}, other person accepted {rate(impostor, t, lo, hi)}" for t in THRESHOLDS))
for c in sorted({c for _, _, c in genuine}):
    rows = [r for r in genuine if r[2] == c]
    print(f"    content {key_of(c)}, right person only: " + "; ".join(f"thr {t}: all {rate(rows, t)}, under 3 s {rate(rows, t, 0, 3)}, 3 s and more {rate(rows, t, 3, 1e9)}" for t in THRESHOLDS))
g = np.array([s for _, s, _ in genuine]); im = np.array([s for _, s, _ in impostor])
print(f"    similarity, right person: median {np.median(g):.2f}, 10th percentile {np.percentile(g, 10):.2f}; other people: median {np.median(im):.2f}, 99th percentile {np.percentile(im, 99):.2f}, max {im.max():.2f}")

print(f"    other people, exact: " + ", ".join(f"thr {t}: {100 * np.mean(im >= t):.1f}% of comparisons" for t in THRESHOLDS)
      + f"; sentences whose best wrong reference passes ({len(best_wrong)} sentences): " + ", ".join(f"thr {t}: {100 * np.mean(np.array(best_wrong) >= t):.1f}%" for t in THRESHOLDS))

print("\n(2) Per group of sentences (clustered by voice, groups with 2%+ of the time), references from other videos:")
for cid, share, seconds, label, truth, best, sim, sim_truth, wrong in groups_rows:
    who = "nobody named this voice" if truth is None else "marked nobody known" if truth == 0 else f"is speaker {truth}"
    print(f"    content {key_of(cid)}: group of {seconds:.0f} s ({100 * share:.0f}%), mostly {label} ({who}); closest registered voice from another video: speaker {best} at {sim:.2f}"
          + (f"; right voice at {sim_truth:.2f}" if sim_truth is not None else "") + (f"; best wrong voice at {wrong:.2f}" if truth is not None and wrong is not None else ""))
right = [(r[7], r[0], r[3]) for r in groups_rows if r[7] is not None]
wrongs = [(r[8], r[0], r[3]) for r in groups_rows if r[4] is not None and r[8] is not None]
unnamed = [(r[6], r[0], r[3]) for r in groups_rows if r[4] is None]
shown = lambda r: (r[0], key_of(r[1]), r[2])  # (score, content, label)
print(f"    groups of a person registered from another video: {len(right)}, lowest score against their own reference: {shown(min(right))}")
print(f"    named groups against the references of OTHER people: {len(wrongs)} groups, highest score: {shown(max(wrongs))}")
print(f"    groups nobody named: {len(unnamed)}" + (f", highest score against any reference: {shown(max(unnamed))}" if unnamed else ""))

print("\n(3) Per pyannote label (mean of its clean turns, as sniff_machine identifies), references from other videos:")
for (cid, label), truth in sorted(named.items()):
    did = db.execute("select id from diarizations where content_id = ? order by id desc limit 1", (cid,)).fetchone()[0]
    rows = db.execute("select t.end_ms - t.start_ms, e.embedding from turns t join turn_embeddings e on e.turn_id = t.id and e.model = ? "
                      "where t.diarization_id = ? and t.speaker = ? and t.exclusive = 1 and e.embedding is not null "
                      "and t.end_ms - t.start_ms >= 3000 and t.overlap_ms <= 0.1 * (t.end_ms - t.start_ms)", (ECAPA, did, label)).fetchall()
    if not rows:
        continue
    v = np.average(np.stack([vec(b) for _, b in rows]), axis=0, weights=[d for d, _ in rows]); v /= np.linalg.norm(v)
    sims = {sid: float(v @ refs[sid][0]) for sid in ids if cid not in refs[sid][1]}
    if not sims:
        continue
    best = max(sims, key=sims.get)
    who = "marked nobody known" if truth == 0 else f"is speaker {truth}"
    print(f"    content {key_of(cid)} {label} ({who}, {len(rows)} clean turns): closest registered voice from another video: speaker {best} at {sims[best]:.2f}"
          + (f"; right voice at {sims[truth]:.2f}" if truth in sims else ""))
