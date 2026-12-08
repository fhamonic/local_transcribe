"""Two scores for the grouping of sentence_e2e.py. (1) Per WORD: the share of the words pyannote gives to a speaker whose
sentence group maps to that speaker (what a transcript shows). (2) Per FRAME, like ../2026-12-08_backend_probe/compare_diar.py: on 10 ms frames, against the
stored pyannote exclusive diarization, over the frames where either side has speech, after the best one-to-one mapping
of groups to speakers. In both, a sentence holding two speakers costs its minority part. The frame score also counts
the pauses inside a sentence span, which pyannote marks as non-speech: sentence spans are coarse.

    python3 frame_agreement.py <cache dir>"""
import json, sys
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from common import *

cache = sys.argv[1]; db = connect()
RESULTS = CONFIG["pyannote_results"]
for cid in map(cid_of, ("R22", "R20", "R11", "R02", "R23")):
    platform, external_id = db.execute("select platform, external_id from contents where id = ?", (cid,)).fetchone()
    did = db.execute("select diarization_id from transcriptions where content_id = ?", (cid,)).fetchone()[0]
    ref = json.load(open(f"{RESULTS}/{platform}_{external_id}_{did}.json"))
    n = int(ref["duration"] * 100) + 1
    labels = sorted(ref["exclusive_diarization"]); a = np.full(n, -1)
    for k, label in enumerate(labels):
        for start, end in ref["exclusive_diarization"][label]:
            a[int(start * 100):int(end * 100)] = k
    z = np.load(f"{cache}/{key_of(cid)}.npz"); emb = z["emb"]; spans = z["spans"]; dur = (spans[:, 1] - spans[:, 0]) / 1000
    ok = np.where(~np.isnan(emb[:, 0]))[0]; core = ok[dur[ok] >= 2.0]
    out = []
    for cut in (0.6, 0.7, 0.8):
        g = fcluster(linkage(emb[core], method="average", metric="cosine"), t=cut, criterion="distance")
        cents = np.stack([emb[core][g == x].mean(axis=0) for x in sorted(set(g))]); cents /= np.linalg.norm(cents, axis=1, keepdims=True)
        b = np.full(n, -1)
        for i, group in zip(ok, np.argmax(emb[ok] @ cents.T, axis=1)):  # every embedded sentence joins the closest group
            b[int(spans[i, 0] / 10):int(spans[i, 1] / 10)] = group
        conf = np.zeros((len(labels), cents.shape[0]))
        for i in range(len(labels)):
            for j in range(cents.shape[0]):
                conf[i, j] = np.sum((a == i) & (b == j))
        r, c = linear_sum_assignment(-conf)
        either = np.sum((a >= 0) | (b >= 0)); both_frames = np.sum((a >= 0) & (b >= 0))
        wconf = np.zeros((len(labels), cents.shape[0]))  # words: pyannote label of the word x group of its sentence
        for i, group in zip(ok, np.argmax(emb[ok] @ cents.T, axis=1)):
            for label, count in json.loads(str(z["labels"][i])).items():
                wconf[labels.index(label), group] += count
        wr, wc = linear_sum_assignment(-wconf)
        nowhere = sum(sum(json.loads(str(x)).values()) for k, x in enumerate(z["labels"]) if np.isnan(emb[k, 0]))
        out.append(f"cut {cut}: words {100 * wconf[wr, wc].sum() / (wconf.sum() + nowhere):.1f}%, frames where both have speech {100 * conf[r, c].sum() / both_frames:.1f}%, "
                   f"frames where either has speech {100 * conf[r, c].sum() / either:.1f}%")
    both = np.sum((a >= 0) & (b >= 0)) / 100
    print(f"content {key_of(cid)}: pyannote speech {np.sum(a >= 0) / 100:.0f} s, sentence audio {np.sum(b >= 0) / 100:.0f} s, both {both:.0f} s; " + "; ".join(out))
