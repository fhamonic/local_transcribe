"""Which vectors recognise a named person in another recording better: pyannote community-1's own speaker vectors
(one per label, stored in every result) or the ECAPA embeddings of sniff_machine (one per turn, in the database)?
Leave one recording out, as sniff_machine's speakers/evaluate_speakers.py, ported here without its database layer.

Trials: every label a person decided (named, or marked as nobody known) is compared with the reference of every
named speaker, built only from other recordings. A trial is genuine when the label is that speaker.
Three ways of building vectors:
  ecapa/samples  label = duration-weighted mean of its clean turns (3 s or more, overlap 10% or less), reference =
                 duration-weighted mean of the speaker's samples: what sniff_machine does today
  ecapa/labels   reference = mean of the label vectors (as above) of the labels holding the speaker's samples
  pyannote       label = pyannote's stored vector of that label; reference = mean of the pyannote vectors of the
                 labels holding the speaker's samples
Prints speaker ids and recording keys (R01.., or 'unlisted' for a recording outside local/m0_sets.json).

    python3 voices_compare.py"""
import json
import os

import numpy as np

from m0common import CONFIG, SETS, connect

ECAPA = "speechbrain/spkrec-ecapa-voxceleb"
db = connect()
KEY = {r["cid"]: r["key"] for rows in json.load(open(SETS)).values() for r in rows}  # content id -> key to print
unit = lambda v: v / max(np.linalg.norm(v), 1e-12)
vec = lambda b: np.frombuffer(b, dtype=np.float32)


def result_path(did):
    plat, ext = db.execute("select c.platform, c.external_id from diarizations d join contents c on c.id = d.content_id where d.id = ?", (did,)).fetchone()
    return os.path.join(CONFIG["pyannote_results"], f"{plat}_{ext}_{did}.json")


def ecapa_label(did, label):
    rows = db.execute("select t.end_ms - t.start_ms, t.overlap_ms, e.embedding from turns t join turn_embeddings e on e.turn_id = t.id and e.model = ? "
                      "where t.diarization_id = ? and t.speaker = ? and t.exclusive = 1 and e.embedding is not null", (ECAPA, did, label)).fetchall()
    clean = [(d, vec(b)) for d, o, b in rows if d >= 3000 and o <= 0.1 * d]
    if not clean:
        return None
    return unit(np.average(np.stack([v for _, v in clean]), axis=0, weights=[d for d, _ in clean]))


pyannote_cache = {}


def pyannote_label(did, label):
    if did not in pyannote_cache:
        pyannote_cache[did] = json.load(open(result_path(did)))["speaker_embeddings"]
    v = pyannote_cache[did].get(label)
    return None if v is None or not np.all(np.isfinite(v)) else unit(np.array(v, dtype=np.float64))


trials_labels = db.execute("select l.diarization_id, d.content_id, l.speaker, l.speaker_id from speaker_labels l "
                           "join diarizations d on d.id = l.diarization_id where l.source = 'human' order by d.content_id, l.speaker").fetchall()
samples = db.execute("select s.speaker_id, s.content_id, s.diarization_id, s.speaker, s.end_ms - s.start_ms, e.embedding from speaker_samples s "
                     "join sample_embeddings e on e.sample_id = s.id and e.model = ? where e.embedding is not null", (ECAPA,)).fetchall()
sample_labels = {}  # speaker id -> {(content id, diarization id, label): sample milliseconds}
for sid, cid, did, label, ms, _ in samples:
    key = (cid, did, label)
    sample_labels.setdefault(sid, {})[key] = sample_labels.get(sid, {}).get(key, 0) + ms


def references(method, exclude_cid):
    refs = {}
    for sid in sorted(sample_labels):
        if method == "ecapa/samples":
            rows = [(ms, vec(b)) for s, cid, _, _, ms, b in samples if s == sid and cid != exclude_cid]
            if rows:
                refs[sid] = unit(np.average(np.stack([v for _, v in rows]), axis=0, weights=[m for m, _ in rows]))
            continue
        f = ecapa_label if method == "ecapa/labels" else pyannote_label
        vs = [(ms, f(did, label)) for (cid, did, label), ms in sample_labels[sid].items() if cid != exclude_cid]
        vs = [(ms, v) for ms, v in vs if v is not None]
        if vs:
            refs[sid] = unit(np.average(np.stack([v for _, v in vs]), axis=0, weights=[m for m, _ in vs]))
    return refs


print("speakers with samples, and the recordings their samples come from:",
      {sid: len({k[0] for k in v}) for sid, v in sample_labels.items()})
for method in ("ecapa/samples", "ecapa/labels", "pyannote"):
    genuine, impostor, rank1 = [], [], []
    for did, cid, label, truth in trials_labels:
        v = (pyannote_label if method == "pyannote" else ecapa_label)(did, label)
        if v is None:
            continue
        refs = references(method, cid)
        scores = {sid: float(v @ r) for sid, r in refs.items()}
        for sid, s in scores.items():
            (genuine if sid == truth else impostor).append((s, cid, label, sid))
        if truth in refs:
            rank1.append(max(scores, key=scores.get) == truth)
    g = sorted(s for s, *_ in genuine)
    i = sorted((s for s, *_ in impostor), reverse=True)
    both = [(s, 1) for s in g] + [(s, 0) for s in i]
    auc = np.mean([[1.0 if a > b else 0.5 if a == b else 0.0 for b in i] for a in g]) if g and i else float("nan")
    print(f"\n{method}: {len(genuine)} genuine trials, {len(impostor)} impostor trials; genuine scores {[round(x, 2) for x in g]}; "
          f"top impostor scores {[round(x, 2) for x in i[:5]]}; margin (lowest genuine - highest impostor) {g[0] - i[0]:.2f}; "
          f"AUC {auc:.3f}; right speaker ranked first in {sum(rank1)} of {len(rank1)}")
    top = sorted(impostor, reverse=True)[:3]
    print("    highest impostor trials (score, recording key, label, reference speaker): " + "; ".join(f"{s:.2f} {KEY.get(c, 'unlisted')} {l} vs {sid}" for s, c, l, sid in top))
