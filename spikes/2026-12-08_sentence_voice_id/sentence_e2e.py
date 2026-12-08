"""The proposal, end to end, on the contents where a person named speakers: sentences cut by wtpsplit SaT
WITHOUT diarization, one ECAPA embedding per sentence, compared with one reference vector per registered voice.
Truth = the pyannote label most of the sentence's words fall in, and the name a person gave that label.

    python3 sentence_e2e.py compute <cache dir>   # needs the amd_wtpsplit server on 8077 and amd_speechbrain on 8076
    python3 sentence_e2e.py compute <cache dir> trim   # same sentences, pauses between words left out of the audio
    python3 sentence_e2e.py report <cache dir>

Speaker ids only, no names. The cache holds voice embeddings: keep it out of the repository."""
import bisect, itertools, json, os, sys, time
import numpy as np
from common import *

CONTENTS = tuple(map(cid_of, ("R22", "R20", "R11", "R02", "R23")))
THRESHOLDS = (0.3, 0.4, 0.5)
WAVS = CONFIG["wavs"]
mode, cache = sys.argv[1], sys.argv[2]
db = connect()


def sat_starts(texts):
    import requests
    text = " ".join(texts)
    r = requests.post("http://127.0.0.1:8077/split", json={"text_or_texts": [text], "split_on_input_newlines": False,
                      "strip_whitespace": False, "weighting": "hat", "stride": 32}, timeout=3600)
    r.raise_for_status()
    sentences = r.json()["sentences"][0]
    assert "".join(sentences) == text
    offsets = list(itertools.accumulate((len(t) + 1 for t in texts[:-1]), initial=0))
    ends = list(itertools.accumulate(len(s) for s in sentences))
    sentence_of = [bisect.bisect_right(ends, o) for o in offsets]
    return [i for i in range(len(texts)) if i == 0 or sentence_of[i] != sentence_of[i - 1]]


PAUSE_MS = 1000  # with "trim": a word brings at most this much audio after its start, so longer pauses are left out


def pieces_of(words, first, end):
    """[(start_ms, end_ms)]: the audio of words[first:end] without the pauses longer than PAUSE_MS."""
    raw = []
    for i in range(first, end):
        s = words[i][1]
        nxt = words[i + 1][1] if i + 1 < len(words) else s + PAUSE_MS
        raw.append((s, min(max(nxt, s), s + PAUSE_MS)))
    out = []
    for s, e in sorted(raw):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e > s]


if mode == "compute":
    import requests
    trim = len(sys.argv) > 3 and sys.argv[3] == "trim"
    os.makedirs(cache, exist_ok=True)
    for cid in CONTENTS:
        platform, external_id, duration_s = db.execute("select platform, external_id, duration_s from contents where id = ?", (cid,)).fetchone()
        words = words_of(db, cid)
        texts = [w[0] for w in words]
        t0 = time.monotonic(); starts = sat_starts(texts); t_split = time.monotonic() - t0
        spans = sentences_from(words, starts)
        punct = sentences_from(words, punctuation_starts(texts))
        if trim:
            bounds = list(starts) + [len(words)]
            pieces = [pieces_of(words, bounds[k], bounds[k + 1]) for k in range(len(starts))]
            owner = [k for k, ps in enumerate(pieces) for _ in ps]
            segments = [[s / 1000, e / 1000] for ps in pieces for s, e in ps]
        else:
            segments = [[s / 1000, e / 1000] for s, e, _, _ in spans]
        t0 = time.monotonic()
        with open(f"{WAVS}/{platform}_{external_id}.wav", "rb") as f:
            r = requests.post("http://127.0.0.1:8076/embed", files={"file": ("audio.wav", f, "audio/wav")},
                              data={"params": json.dumps({"segments": segments, "min_duration": 0.5, "max_duration": 30.0})}, timeout=3600)
        r.raise_for_status()
        t_embed = time.monotonic() - t0
        emb = np.array([e if e is not None else [np.nan] * 192 for e in r.json()["embeddings"]], dtype=np.float32)
        if trim:  # a sentence's embedding is the duration-weighted mean of its pieces (pieces under 0.5 s have none)
            piece_emb = emb; emb = np.full((len(spans), 192), np.nan, dtype=np.float32)
            for k in range(len(spans)):
                mine = [j for j in range(len(owner)) if owner[j] == k and not np.isnan(piece_emb[j, 0])]
                if mine:
                    v = np.average(piece_emb[mine], axis=0, weights=[segments[j][1] - segments[j][0] for j in mine])
                    emb[k] = v / np.linalg.norm(v)
        np.savez(f"{cache}/{key_of(cid)}.npz", emb=emb, spans=np.array([(s, e) for s, e, _, _ in spans]),
                 labels=np.array([json.dumps(l) for _, _, l, _ in spans]), punct=np.array([(s, e) for s, e, _, _ in punct]))
        speech = sum(e - s for s, e in segments)
        print(f"content {key_of(cid)}: {duration_s / 60:.0f} min, {len(words)} words -> {len(spans)} SaT sentences ({len(punct)} on punctuation), "
              f"split {t_split:.1f} s, embed {t_embed:.1f} s for {speech / 60:.1f} min of {'trimmed ' if trim else ''}sentence audio in {len(segments)} segments (GPU), {int(np.isnan(emb[:, 0]).sum())} too short", flush=True)
    sys.exit()

# ---- report ----
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment

refs = reference_voices(db)
ids = sorted(refs)
named = {}  # (content, label) -> speaker id, or 0 for "nobody known"
for cid, label, sid in db.execute("select d.content_id, l.speaker, l.speaker_id from speaker_labels l join diarizations d on d.id = l.diarization_id where l.source = 'human'"):
    named[(cid, label)] = sid or 0

data = {}
for cid in CONTENTS:
    z = np.load(f"{cache}/{key_of(cid)}.npz")
    labels = [json.loads(x) for x in z["labels"]]
    dom = [max(l, key=l.get) if l else None for l in labels]
    mixed = np.array([len(l) > 1 and (sum(l.values()) - max(l.values())) >= 0.2 * sum(l.values()) for l in labels])
    data[cid] = dict(emb=z["emb"], spans=z["spans"], dom=dom, mixed=mixed, punct=z["punct"], dur=(z["spans"][:, 1] - z["spans"][:, 0]) / 1000)

print("Sentences cut without diarization on these contents (SaT sat-12l-sm against punctuation only):")
for name, key in (("SaT", "spans"), ("punctuation", "punct")):
    d = np.concatenate([(data[c][key][:, 1] - data[c][key][:, 0]) / 1000 for c in CONTENTS])
    print(f"  {name:>11}: {len(d)} sentences, median {np.median(d):.1f} s; under 1 s {100 * np.mean(d < 1):.0f}%, under 2 s {100 * np.mean(d < 2):.0f}%, under 3 s {100 * np.mean(d < 3):.0f}% of sentences"
          f" ({100 * d[d < 3].sum() / d.sum():.0f}% of time); over 10 s: {100 * d[d > 10].sum() / d.sum():.0f}% of time")
allmixed = np.concatenate([data[c]["mixed"] for c in CONTENTS]); alldur = np.concatenate([data[c]["dur"] for c in CONTENTS])
print(f"  SaT sentences with 20%+ of words from a second pyannote speaker: {100 * allmixed.mean():.1f}% of sentences, {100 * alldur[allmixed].sum() / alldur.sum():.1f}% of time")


def sims_of(cid, without=None, smooth=False):
    use = [i for i in ids if i != without]
    R = np.stack([refs[i][0] for i in use])
    d = data[cid]
    S = np.nan_to_num(d["emb"], nan=0.0) @ R.T
    if smooth:  # each sentence scored with its neighbours (gap under 2 s), weighted by duration
        w = d["dur"] * ~np.isnan(d["emb"][:, 0])
        num = S * w[:, None]; den = w.copy()
        for shift in (-1, 1):
            j = np.arange(len(S)) + shift
            ok = (j >= 0) & (j < len(S))
            gap = np.full(len(S), 1e9)
            jj = j[ok]
            gap[ok] = np.where(shift > 0, d["spans"][jj, 0] - d["spans"][np.arange(len(S))[ok], 1], d["spans"][np.arange(len(S))[ok], 0] - d["spans"][jj, 1])
            ok &= gap < 2000
            num[ok] += S[j[ok]] * w[j[ok], None]; den[ok] += w[j[ok]]
        S = num / np.maximum(den, 1e-9)[:, None]
    return S, use


def evaluate(scope, smooth):
    stats = {}; total = {t: np.zeros(3) for t in THRESHOLDS}; total_time = {t: np.zeros(3) for t in THRESHOLDS}
    for cid in CONTENTS:
        d = data[cid]; S, use = sims_of(cid, smooth=smooth)
        for i, label in enumerate(d["dom"]):
            sid = named.get((cid, label))
            if not sid or sid not in refs:
                continue
            same = cid in refs[sid][1]
            if same != (scope == "same-video"):
                continue
            s, e = d["spans"][i]
            if same and any(s < re_ and rs < e for rs, re_ in refs[sid][2]):
                continue
            has = not np.isnan(d["emb"][i, 0])
            best = int(np.argmax(S[i])); right = use[best] == sid
            st = stats.setdefault(bucket(d["dur"][i]), [0, {t: np.zeros(3) for t in THRESHOLDS}])
            st[0] += 1
            for t in THRESHOLDS:
                k = 1 if (not has or S[i, best] < t) else 0 if right else 2
                st[1][t][k] += 1; total[t][k] += 1; total_time[t][k] += d["dur"][i]
    n = sum(st[0] for st in stats.values())
    print(f"\n{scope}{', scored with neighbouring sentences' if smooth else ''}: {n} sentences of registered speakers; correct / unknown / wrong name (%)")
    print(f"{'sentence':>9} {'n':>6}   " + "      ".join(f"thr {t}" for t in THRESHOLDS))
    for b in sorted(stats):
        print(f"{bucket_name(b):>9} {stats[b][0]:>6}   " + "   ".join("/".join(f"{100 * x / stats[b][0]:.0f}" for x in stats[b][1][t]).rjust(10) for t in THRESHOLDS))
    if n:
        print(f"{'all':>9} {n:>6}   " + "   ".join("/".join(f"{100 * x / n:.0f}" for x in total[t]).rjust(10) for t in THRESHOLDS))
        print(f"{'by time':>9} {'':>6}   " + "   ".join("/".join(f"{100 * x / total_time[t].sum():.0f}" for x in total_time[t]).rjust(10) for t in THRESHOLDS))


for scope in ("cross-video", "same-video"):
    for smooth in (False, True):
        evaluate(scope, smooth)

print("\nFalse accepts: sentences of people who are NOT registered, given a registered name anyway (%)")
for smooth in (False, True):
    cid = cid_of("R20"); d = data[cid]; S, _ = sims_of(cid, smooth=smooth)
    idx = [i for i, l in enumerate(d["dom"]) if named.get((cid, l)) == 0 and not np.isnan(d["emb"][i, 0])]
    print(f"  content R20, label marked 'nobody known' ({len(idx)} sentences){', with neighbours' if smooth else ''}: " + ", ".join(f"thr {t}: {100 * np.mean(S[idx].max(axis=1) >= t):.0f}%" for t in THRESHOLDS))
    for sid in (3, 4, 5, 6):  # R22 with this speaker's reference removed
        cid = cid_of("R22"); d = data[cid]; S, _ = sims_of(cid, without=sid, smooth=smooth)
        idx = [i for i, l in enumerate(d["dom"]) if named.get((cid, l)) == sid and not np.isnan(d["emb"][i, 0])]
        print(f"  content R22, speaker {sid} unregistered ({len(idx)} sentences){', with neighbours' if smooth else ''}: " + ", ".join(f"thr {t}: {100 * np.mean(S[idx].max(axis=1) >= t):.0f}%" for t in THRESHOLDS))

print("\nGrouping sentences by voice with no registered voice at all (average-linkage clustering of the sentence embeddings):")
print("agreement = share of sentence time whose group maps to its pyannote speaker (best one-to-one mapping)")
for cid in CONTENTS:
    d = data[cid]
    idx = np.array([i for i in range(len(d["dom"])) if d["dom"][i] is not None and not np.isnan(d["emb"][i, 0])])
    core = idx[d["dur"][idx] >= 2.0]
    pyl = sorted({d["dom"][i] for i in idx}); row = []
    for cut in (0.6, 0.7, 0.8):  # cosine distance at which two groups stop merging
        groups = fcluster(linkage(d["emb"][core], method="average", metric="cosine"), t=cut, criterion="distance")
        cents = np.stack([d["emb"][core][groups == g].mean(axis=0) for g in sorted(set(groups))])
        cents /= np.linalg.norm(cents, axis=1, keepdims=True)
        assign = np.argmax(d["emb"][idx] @ cents.T, axis=1)  # every sentence joins the closest group
        conf = np.zeros((len(pyl), cents.shape[0]))
        for k, i in enumerate(idx):
            conf[pyl.index(d["dom"][i]), assign[k]] += d["dur"][i]
        r, c = linear_sum_assignment(-conf)
        big = int((conf.sum(axis=0) >= 0.02 * conf.sum()).sum())
        row.append(f"cut {cut}: {cents.shape[0]} groups ({big} with 2%+ of time), agreement {100 * conf[r, c].sum() / conf.sum():.1f}%")
    share = sorted((conf.sum(axis=1) / conf.sum()).round(2), reverse=True)
    print(f"  content {key_of(cid)}: pyannote has {len(pyl)} speakers (time shares {share}); " + "; ".join(row))
