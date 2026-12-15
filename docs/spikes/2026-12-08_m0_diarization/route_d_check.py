"""Checks of route_d.py on TUNING recordings only. Prints recording keys and pyannote labels, nothing else.

    venv-d/bin/python route_d_check.py embed T08 T11 T12 T16 T17   # our WeSpeaker path against pyannote's stored vectors
    venv-d/bin/python route_d_check.py sat T12                     # SaT ONNX on the words of one recording
    venv-d/bin/python route_d_check.py vad <wav>                   # Silero share of speech at 0.5

embed: for each label with 60 s or more of exclusive speech, up to 20 of its exclusive turns of 3 s or more (evenly
spread over the recording) are embedded one by one; the label vector is the normalised mean of the normalised turn
vectors. It is compared by cosine with pyannote's stored vector of the same label and of the other labels."""
import sys
import time

import numpy as np

import m0common as m
import route_d as d

unit = lambda v: v / max(np.linalg.norm(v), 1e-12)
mode, args = sys.argv[1], sys.argv[2:]
by_key = {r["key"]: r for r in m.recordings("tune")}


def label_vectors(rec, ref, labels, variants):
    """{variant: {label: (unit mean of unit turn vectors, norm of the raw mean, n turns, seconds)}}."""
    out = {v: {} for v in variants}
    for label in labels:
        turns = sorted((s, e) for s, e in ref["exclusive_diarization"][label] if e - s >= 3.0)
        pick = [turns[i] for i in np.unique(np.linspace(0, len(turns) - 1, min(20, len(turns))).round().astype(int))]
        audio = [d.load_wav(rec["wav"], s, e) for s, e in pick]
        for name, opts in variants.items():
            E = d.embed(audio, **opts)
            out[name][label] = (unit(np.mean([unit(e) for e in E], axis=0)), float(np.linalg.norm(E.mean(axis=0))),
                                len(pick), sum(e - s for s, e in pick))
    return out


if mode == "embed":
    variants = {"reference (hamming, snip_edges true)": {},
                "snip_edges false": {"snip_edges": False},
                "povey window": {"window_type": "povey"}}
    same_all = {v: [] for v in variants}; cross_all = {v: [] for v in variants}
    for key in args:
        rec = by_key[key]; ref = m.reference(rec)
        stored = {l: np.array(v, dtype=np.float64) for l, v in ref["speaker_embeddings"].items() if v is not None}
        excl = {l: sum(e - s for s, e in t) for l, t in ref["exclusive_diarization"].items()}
        labels = [l for l in sorted(excl) if excl[l] >= 60 and l in stored]
        t0 = time.monotonic()
        vecs = label_vectors(rec, ref, labels, variants)
        print(f"{key}: {len(labels)} labels with 60 s+ of exclusive speech; {len(stored)} stored vectors; embedding took {time.monotonic() - t0:.1f} s")
        for l1 in labels:
            pp = ", ".join(f"{l2} {unit(stored[l1]) @ unit(stored[l2]):.2f}" for l2 in labels if l2 != l1)
            print(f"  {l1}: {excl[l1]:.0f} s exclusive, stored vector norm {np.linalg.norm(stored[l1]):.2f}; stored vs stored of other 60 s labels: {pp}")
            for name in variants:
                v, raw_norm, n, secs = vecs[name][l1]
                same = float(v @ unit(stored[l1]))
                cross = {l2: float(v @ unit(stored[l2])) for l2 in stored if l2 != l1}
                cross_big = {l2: x for l2, x in cross.items() if l2 in labels}
                ours = {l2: float(v @ vecs[name][l2][0]) for l2 in labels if l2 != l1}
                same_all[name].append(same); cross_all[name].extend(cross_big.values())
                print(f"    {name:<38} {n:>2} turns {secs:>5.0f} s, raw mean norm {raw_norm:.2f} | same label {same:.3f} | "
                      f"other 60 s labels: " + ", ".join(f"{l2} {x:.3f}" for l2, x in cross_big.items())
                      + f" | max over all {len(cross)} other stored: {max(cross.values()):.3f}"
                      + " | ours vs ours: " + ", ".join(f"{l2} {x:.3f}" for l2, x in ours.items()))
    print("\nSummary over all labels:")
    for name in variants:
        s, c = np.array(same_all[name]), np.array(cross_all[name])
        print(f"  {name:<38} same label: n={len(s)} min {s.min():.3f} median {np.median(s):.3f} max {s.max():.3f}; "
              f"cross label (60 s labels): n={len(c)} min {c.min():.3f} median {np.median(c):.3f} max {c.max():.3f}")

elif mode == "sat":
    rec = by_key[args[0]]
    db = m.connect()
    words = db.execute("select w.text, w.start_ms from words w where w.content_id = ? order by w.idx", (rec["cid"],)).fetchall()
    texts = [w[0] for w in words]; starts_s = [w[1] / 1000 for w in words]
    t0 = time.monotonic(); d.sat_sentences(["warm up ."]); t_load = time.monotonic() - t0
    t0 = time.monotonic(); first = d.sat_sentences(texts); t_run = time.monotonic() - t0
    spans = d.sentence_spans(starts_s, first)
    dur = np.array([e - s for s, e in spans])
    print(f"{args[0]}: {rec['minutes']:.1f} min, {len(texts)} words -> {len(first)} sentences; median {np.median(dur):.2f} s, "
          f"under 3 s {100 * np.mean(dur < 3):.0f}% of sentences ({100 * dur[dur < 3].sum() / dur.sum():.0f}% of time), "
          f"over 10 s {100 * dur[dur > 10].sum() / dur.sum():.0f}% of time; load {t_load:.1f} s, split {t_run:.1f} s "
          f"(CPU, ONNX Runtime threads={d.THREADS or 'default'})")
    if len(args) > 1:  # save the starts to compare with another implementation
        np.save(args[1], np.array(first))

elif mode == "vad":
    wav = d.load_wav(args[0])
    t0 = time.monotonic(); p = d.speech_mask(wav); t = time.monotonic() - t0
    print(f"{len(wav) / d.SR:.0f} s of audio, {len(p)} frames of 10 ms: speech at 0.5 = {100 * np.mean(p >= 0.5):.1f}% "
          f"(at 0.3: {100 * np.mean(p >= 0.3):.1f}%, at 0.7: {100 * np.mean(p >= 0.7):.1f}%); wall {t:.1f} s on one thread")
