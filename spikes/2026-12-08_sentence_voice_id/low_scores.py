"""Why does part of a label score low against the person it was named as? Lists the sentences mostly in that label whose
similarity to that person's reference is under 0.3, with the share of their audio pyannote calls speech and their
number of words, then does the same for pyannote's own turns of that label (stored ECAPA turn embeddings).

    python3 low_scores.py <cache dir> <recording key, as R20> <label> <speaker id>"""
import json, sys
import numpy as np
from common import *

cache, key, label, sid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cid = cid_of(key)
db = connect(); ref = reference_voices(db)[sid][0]
did = db.execute("select id from diarizations where content_id = ? order by id desc limit 1", (cid,)).fetchone()[0]
turns = db.execute("select start_ms, end_ms from turns where diarization_id = ? and exclusive = 1", (did,)).fetchall()
speech = np.zeros(max(e for _, e in turns) // 10 + 1, dtype=bool)
for s, e in turns:
    speech[s // 10:e // 10] = True
mmss = lambda ms: f"{int(ms // 60000):02d}:{int(ms // 1000 % 60):02d}"

z = np.load(f"{cache}/{key}.npz"); emb = z["emb"]; spans = z["spans"]; dur = (spans[:, 1] - spans[:, 0]) / 1000
labels = [json.loads(x) for x in z["labels"]]
mine = [i for i, l in enumerate(labels) if l and max(l, key=l.get) == label and not np.isnan(emb[i, 0])]
sim = emb @ ref; low = [i for i in mine if sim[i] < 0.3]
cover = lambda i: float(speech[spans[i, 0] // 10:spans[i, 1] // 10].mean()) if spans[i, 1] // 10 > spans[i, 0] // 10 else 0.0
print(f"content {key} {label} against speaker {sid}: {len(mine)} sentences ({dur[mine].sum():.0f} s); under 0.3: {len(low)} sentences, {dur[low].sum():.0f} s")
for name, rows in (("under 0.3", low), ("0.3 and over", [i for i in mine if sim[i] >= 0.3])):
    c = np.array([cover(i) for i in rows]); n = np.array([sum(labels[i].values()) for i in rows]); d = dur[rows]
    print(f"    {name}: median sentence {np.median(d):.1f} s, median words {np.median(n):.0f}, pyannote speech in their audio: {100 * (c * d).sum() / d.sum():.0f}% of the time")
for i in low:
    if dur[i] >= 3:
        print(f"    {mmss(spans[i, 0])}-{mmss(spans[i, 1])} ({dur[i]:.0f} s, {sum(labels[i].values())} words, pyannote speech {100 * cover(i):.0f}%): {sim[i]:.2f}")
rows = db.execute("select t.start_ms, t.end_ms, e.embedding from turns t join turn_embeddings e on e.turn_id = t.id and e.model = ? "
                  "where t.diarization_id = ? and t.speaker = ? and t.exclusive = 1 and e.embedding is not null order by t.start_ms", (ECAPA, did, label)).fetchall()
s = np.array([float(vec(b) @ ref / np.linalg.norm(vec(b))) for _, _, b in rows]); d = np.array([(e - st) / 1000 for st, e, _ in rows])
print(f"pyannote's own turns of {label} with a stored embedding: {len(s)} ({d.sum():.0f} s); under 0.3: {int((s < 0.3).sum())} turns, {d[s < 0.3].sum():.0f} s")
