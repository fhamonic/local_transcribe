"""No GPU: how well ONE stretch of speech names a registered voice, by its length, from the ECAPA embeddings
sniff_machine already stores for each pyannote turn of the labels a person named. A proxy for per-sentence
identification: a sentence of d seconds is embedded like a turn of d seconds. Speaker ids only, no names."""
import numpy as np
from common import *

THRESHOLDS = (0.3, 0.4, 0.5, 0.6)
db = connect()
refs = reference_voices(db)
ids = sorted(refs); R = np.stack([refs[i][0] for i in ids])
print("reference voices:", {i: f"samples from content(s) {keys_of(refs[i][1])}, {sum(e - s for s, e in refs[i][2]) / 1000:.0f} s" for i in ids})
labels = db.execute("select l.diarization_id, d.content_id, l.speaker, l.speaker_id from speaker_labels l "
                    "join diarizations d on d.id = l.diarization_id where l.source = 'human'").fetchall()

def turns(diarization_id, label):
    return db.execute("select t.start_ms, t.end_ms, e.embedding from turns t join turn_embeddings e on e.turn_id = t.id and e.model = ? "
                      "where t.diarization_id = ? and t.speaker = ? and t.exclusive = 1 and e.embedding is not null", (ECAPA, diarization_id, label)).fetchall()

for scope in ("cross-video", "same-video"):
    stats = {}  # bucket -> [n, rank1, {thr: [correct, unknown, wrong]}]
    for did, cid, label, sid in labels:
        if sid is None or sid not in refs:
            continue
        same = cid in refs[sid][1]
        if same != (scope == "same-video"):
            continue
        for s, e, blob in turns(did, label):
            if same and any(s < re_ and rs < e for rs, re_ in refs[sid][2]):
                continue  # the turn overlaps a sample the reference was made from
            sims = R @ vec(blob)
            best = int(np.argmax(sims)); right = ids[best] == sid
            st = stats.setdefault(bucket((e - s) / 1000), [0, 0, {t: [0, 0, 0] for t in THRESHOLDS}])
            st[0] += 1; st[1] += right
            for t in THRESHOLDS:
                st[2][t][0 if (sims[best] >= t and right) else 1 if sims[best] < t else 2] += 1
    print(f"\n{scope}: turns of labels named by a person, against the {len(ids)} reference voices")
    print(f"{'turn':>8} {'n':>6} {'closest is right':>17} | correct / unknown / wrong name (%) at threshold " + "  ".join(f"{t}" for t in THRESHOLDS))
    for b in sorted(stats):
        n, r1, by_t = stats[b]
        print(f"{bucket_name(b):>8} {n:>6} {100 * r1 / n:>16.1f}% | " + "   ".join("/".join(f"{100 * x / n:.0f}" for x in by_t[t]) for t in THRESHOLDS))

print("\nlabels a person marked as 'nobody known' (any name given is a false accept):")
for did, cid, label, sid in labels:
    if sid is None:
        rows = turns(did, label)
        best = np.array([float((R @ vec(blob)).max()) for _, _, blob in rows])
        print(f"  content {key_of(cid)} {label}: {len(rows)} turns; given a name at threshold " + ", ".join(f"{t}: {100 * np.mean(best >= t):.0f}%" for t in THRESHOLDS))
