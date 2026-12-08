"""The diarization engines scored against people instead of pyannote's labels, then on what the app is for: a
YouTuber registers their own voice, and the transcript should give that person their words and nobody else's.

    venv-d/bin/python persons_eval.py [engine ...]     # default: reference speakrs_cpu nemo_v3off_vulkan route_d_cpu

Truth. Each label of the stored pyannote result is mapped to a person: the database's labels decided by a person
(speaker_labels, source 'human'), completed by local/listening_2026-12-08.json for labels the database leaves open.
Labels of the same person are merged; a label marked as nobody known, or 'unknown', is a person of its own; a label
marked 'mixed', or that nobody annotated (all under 2% of the speech), is left out of the scoring (its frames and
words): who speaks there is not known. Recordings: the test recordings where every label holding 2% or more of the
speech has a person.

Part 1, people. The score.py measures (10 ms frames, the 'either' share with a one-to-one mapping; words at their
anchor), computed against people. Plus: people and engine labels holding 2% or more; 'merged', the share of frames
(both sides speaking) whose engine label mostly belongs to someone else (a merge the naming step cannot undo); and
'split', engine labels beyond one per person (which naming can undo, when each part is recognised).

Part 2, naming person 1, the recordings' main person. For each recording, person 1's voice is registered from the
other recordings only: up to 10 exclusive pyannote turns of 3 s or more of each other recording's person-1 labels,
embedded with WeSpeaker ResNet34-LM (route_d.py), the normalised mean per recording, then over recordings. Each engine
label gets a vector the same way from up to 20 of its stretches of 1 s or more where it is the only speaker (none
below 2 s in all), and is named person 1 when its cosine reaches the threshold. Per word: person 1's words named
person 1 (found), and other people's words named person 1 (wrong name), at several thresholds.

Part 3, guests: where the words of everyone but person 1 go (a label that is mostly theirs, person 1's label,
another person's label, no label), and the people holding 2%+ of the speech with no label of their own.

Part 4, naming a guest: each guest with 60 s or more of exclusive speech in a recording's first half is registered from
that half (pyannote's turns, as for person 1); engine labels get vectors from the second half only, are compared with
person 1's and the guest's voices, and take the best one at or above the threshold. Scored on the second half's words.

Prints recording keys, labels and speaker ids only."""
import json
import os
import sys

import numpy as np

import m0common as m
import route_d as d
import score as S

WORK = m.CONFIG["work"]
OVERRIDES = os.path.join(m.ROOT, "local", "listening_2026-12-08.json")
THRESHOLDS = (0.4, 0.5, 0.6, 0.7)
REGISTERED = 1  # speaker id of the recordings' main person
unit = lambda v: v / max(np.linalg.norm(v), 1e-12)  # noqa: E731


def persons_of(rec, db, overrides, labels):
    """{label: person}: a speaker id, 'U:<label>' (unknown, a person of its own), or 'left out' (marked mixed, or
    not annotated: who speaks there is not known)."""
    human = {s: sid for s, sid in db.execute(
        "select speaker, speaker_id from speaker_labels where diarization_id = ? and source = 'human'", (rec["did"],))}
    out = {}
    for label in labels:
        v = overrides.get(rec["key"], {}).get(label, human.get(label, "missing"))
        if label in human and label in overrides.get(rec["key"], {}):
            v = human[label]  # the database wins
        out[label] = f"U:{label}" if v is None or v == "unknown" else "left out" if v in ("missing", "mixed") else v
    return out


def runs_of(grid, value, min_frames):
    on = np.concatenate([[False], grid == value, [False]])
    edges = np.flatnonzero(on[1:] != on[:-1])
    return [(s, e) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_frames]


def vector(wav, stretches, cap, min_total):
    if sum(e - s for s, e in stretches) < min_total * S.FPS or not stretches:
        return None
    pick = [stretches[i] for i in np.unique(np.linspace(0, len(stretches) - 1, min(cap, len(stretches))).round().astype(int))]
    E = d.embed([wav[s * 160:e * 160] for s, e in pick])
    ok = [unit(x) for x in E if np.isfinite(x).all()]
    return unit(np.mean(ok, axis=0)) if ok else None


def main():
    engines = sys.argv[1:] or ["reference", "speakrs_cpu", "nemo_v3off_vulkan", "route_d_cpu"]
    db = m.connect()
    overrides = json.load(open(OVERRIDES))["labels"]
    data = {}
    for rec in m.recordings("test"):
        ref = m.reference(rec)
        n = int(ref["duration"] * S.FPS) + 1
        a, la = S.grid_from_reference(ref, n)
        person = persons_of(rec, db, overrides, la)
        share = np.bincount(a[a >= 0], minlength=len(la)) / max((a >= 0).sum(), 1)
        annotated = all(person[l] != "left out" or l in overrides.get(rec["key"], {}) for l, s in zip(la, share) if s >= 0.02)
        has_registered = any(p == REGISTERED for p in person.values())
        if annotated or has_registered:
            data[rec["key"]] = (rec, ref, n, a, la, person, share, annotated)
    evaluated = [k for k, v in data.items() if v[7]]
    print(f"recordings fully annotated: {len(evaluated)} ({' '.join(evaluated)}); recordings with person {REGISTERED}: "
          f"{sum(1 for v in data.values() if REGISTERED in v[5].values())}")

    # person-1 vector of each recording that has person-1 labels, from pyannote's exclusive turns
    reg = {}
    wavs = {}
    for k, (rec, ref, n, a, la, person, share, _) in data.items():
        labels = [l for l in la if person[l] == REGISTERED]
        if not labels:
            continue
        wav = d.load_wav(rec["wav"])
        if data[k][7]:
            wavs[k] = wav  # kept for part 2; reference-only recordings are dropped
        turns = sorted((int(round(s * S.FPS)), int(round(e * S.FPS))) for l in labels
                       for s, e in ref["exclusive_diarization"][l] if e - s >= 3.0)
        reg[k] = vector(wav, turns, 10, 3.0)
        del wav
    print(f"person {REGISTERED} registered from {sum(v is not None for v in reg.values())} recordings (each recording "
          f"scored against the others only)")

    rows = {e: [] for e in engines}
    for k in evaluated:
        rec, ref, n, a, la, person, share, _ = data[k]
        wav = wavs.get(k)
        if wav is None:
            wav = wavs[k] = d.load_wav(rec["wav"])
        keys = sorted({p for p in person.values() if p != "left out"}, key=str)
        pid = {p: i for i, p in enumerate(keys)}
        lut = np.array([-1] + [pid.get(person[l], -3) for l in la])  # -3 = left out
        pg = lut[a + 1]
        keep = pg != -3
        main = int(np.argmax(np.bincount(pg[pg >= 0], minlength=len(keys))))
        speech = (pg >= 0).sum()
        pshare = np.bincount(pg[pg >= 0], minlength=len(keys)) / speech
        n_people = int((pshare >= 0.02).sum())
        others = [o for o in reg if o != k and reg[o] is not None]
        ref1 = unit(np.mean([reg[o] for o in others], axis=0))
        w = db.execute("select w.start_ms, w.end_ms, t.speaker from words w left join turns t on t.id = w.turn_id "
                       "where w.content_id = ? order by w.idx", (rec["cid"],)).fetchall()
        starts = [x[0] for x in w]
        words = [(x[0], x[1], starts[i + 1] if i + 1 < len(w) else None) for i, x in enumerate(w)]
        kept = [i for i, x in enumerate(w) if x[2] in la and person[x[2]] != "left out"]
        wtruth = np.array([pid[person[w[i][2]]] for i in kept])
        p1 = pid.get(REGISTERED)
        # part 4: each guest with 60 s+ of exclusive pyannote speech (turns of 3 s+) in the first half and 30 s+ of
        # speech in the second half is registered from the first half only
        mid = n // 2
        guests = []
        for gi, pp in enumerate(keys):
            if gi == p1:
                continue
            turns1 = sorted((int(round(s * S.FPS)), int(round(e * S.FPS))) for l in la if person[l] == pp
                            for s, e in ref["exclusive_diarization"][l] if e - s >= 3.0 and e * S.FPS <= mid)
            if sum(e - s for s, e in turns1) >= 60 * S.FPS and (pg[mid:] == gi).sum() >= 30 * S.FPS:
                rg = vector(wav, turns1, 20, 3.0)
                if rg is not None:
                    guests.append((gi, rg))
        second = np.array([w[i][0] // 10 >= mid for i in kept], dtype=bool)
        for engine in engines:
            if engine == "reference":
                b, lb = a.copy(), la
            else:
                path = os.path.join(WORK, "runs", engine, f"{k}.json")
                if not os.path.exists(path):
                    continue
                b, lb = S.grid_from_turns(json.load(open(path))["turns"], n)
            either = ((pg >= 0) | (b >= 0)) & keep
            mp = S.mapping(pg, b, len(keys), len(lb), either)
            frames = S.agree(pg, b, mp, either)
            oth_mask = (pg >= 0) & (pg != main)
            frames_oth = S.agree(pg, b, mp, oth_mask) if oth_mask.sum() >= 0.05 * speech else None
            wc = S.word_labels([words[i] for i in kept], b)
            wm = S.mapping(wtruth, wc, len(keys), max(len(lb), len(keys)), np.ones(len(wtruth), bool))
            wscore = S.agree(wtruth, wc, wm, np.ones(len(wtruth), bool))
            both = (pg >= 0) & (b >= 0)
            majority = {}
            for j in range(len(lb)):
                sel = both & (b == j)
                if sel.any():
                    majority[j] = int(np.bincount(pg[sel]).argmax())
            merged = sum(int((both & (b == j) & (pg != mj)).sum()) for j, mj in majority.items()) / max(both.sum(), 1)
            bshare = np.bincount(b[b >= 0], minlength=len(lb)) / max((b >= 0).sum(), 1)
            big = [j for j in range(len(lb)) if bshare[j] >= 0.02]
            split = len([j for j in big if j in majority]) - len({majority[j] for j in big if j in majority})
            # naming person 1
            cos = {}
            for j in range(len(lb)):
                v = vector(wav, runs_of(b, j, S.FPS), 20, 2.0)
                cos[j] = float(v @ ref1) if v is not None else None
            named = {}
            for t in THRESHOLDS:
                is1 = np.array([wc[i] >= 0 and cos.get(int(wc[i])) is not None and cos[int(wc[i])] >= t for i in range(len(wc))])
                truth1 = wtruth == p1 if p1 is not None else np.zeros(len(wtruth), bool)
                named[t] = (int((is1 & truth1).sum()), int(truth1.sum()), int((is1 & ~truth1).sum()), int((~truth1).sum()))
            label_cos = []
            for j in range(len(lb)):
                sel = both & (b == j)
                if sel.any() and cos[j] is not None:
                    frac1 = float((pg[sel] == p1).mean()) if p1 is not None else 0.0
                    label_cos.append((cos[j], frac1, int((b == j).sum())))
            # where the wrong names at 0.6 come from: (other people's words in the label, label, cosine, whose words)
            wrong_from = []
            for j in range(len(lb)):
                inj = wc == j
                if cos.get(j) is not None and cos[j] >= 0.6 and p1 is not None:
                    o = inj & (wtruth != p1)
                    if o.sum():
                        whose = {str(keys[x]): int((o & (wtruth == x)).sum()) for x in np.unique(wtruth[o])}
                        wrong_from.append((int(o.sum()), f"{k} {lb[j]}", round(cos[j], 2), whose))
            # part 3: where other people's words go
            g3 = {"own label": 0, "person 1's label": 0, "another person's label": 0, "no label": 0}
            for i in range(len(wc)):
                tp = int(wtruth[i])
                if p1 is not None and tp == p1:
                    continue
                j = int(wc[i])
                g3["no label" if j < 0 else "own label" if majority.get(j) == tp else
                   "person 1's label" if p1 is not None and majority.get(j) == p1 else "another person's label"] += 1
            no_own = [str(keys[gi]) for gi in range(len(keys)) if gi != p1 and pshare[gi] >= 0.02 and gi not in majority.values()]
            # a tiny label can be 'mostly theirs': count instead the people with under half their words in their own label
            under_half = []
            for gi in range(len(keys)):
                mine = wtruth == gi
                if gi != p1 and pshare[gi] >= 0.02 and mine.any():
                    own = sum(1 for i in np.flatnonzero(mine) if wc[i] >= 0 and majority.get(int(wc[i])) == gi)
                    if own < 0.5 * mine.sum():
                        under_half.append(f"{keys[gi]} {own}/{int(mine.sum())}")
            # part 4: naming a guest registered from the first half, with person 1 registered too
            gnaming = {t: [0, 0, 0, 0, 0] for t in (0.5, 0.6, 0.7)}
            if guests:
                v2 = {j: vector(wav, [(s + mid, e + mid) for s, e in runs_of(b[mid:], j, S.FPS)], 20, 2.0) for j in range(len(lb))}
                for gi, rg in guests:
                    regs = ([(p1, ref1)] if p1 is not None else []) + [(gi, rg)]
                    best = {j: max((float(v @ r), who) for who, r in regs) for j, v in v2.items() if v is not None}
                    for th in gnaming:
                        nm = np.full(len(wc), -9)
                        for i in np.flatnonzero(second):
                            j = int(wc[i])
                            if j in best and best[j][0] >= th:
                                nm[i] = best[j][1]
                        g = second & (wtruth == gi)
                        o = second & (wtruth != gi)
                        gnaming[th][0] += int((g & (nm == gi)).sum())
                        gnaming[th][1] += int(g.sum())
                        gnaming[th][2] += int((g & (nm == (p1 if p1 is not None else -99))).sum())
                        gnaming[th][3] += int((o & (nm == gi)).sum())
                        gnaming[th][4] += int(o.sum())
            rows[engine].append(dict(key=k, people=n_people, labels=len(big), frames=frames, frames_oth=frames_oth,
                                     words=wscore, merged=merged, split=split, named=named, label_cos=label_cos,
                                     wrong_from=wrong_from, g3=g3, no_own=no_own, under_half=under_half, guests=[str(keys[gi]) for gi, _ in guests],
                                     gnaming=gnaming))

    pct = lambda x: "-" if x is None else f"{100 * x:.1f}"  # noqa: E731
    print("\nPart 1, against people (per recording: frames / words / others' frames, people found of people, merged %, split)")
    for engine in engines:
        rs = rows[engine]
        print(f"\n{engine}:")
        for r in rs:
            print(f"  {r['key']}: {pct(r['frames'])} / {pct(r['words'])} / {pct(r['frames_oth'])}, "
                  f"{r['labels']} labels for {r['people']} people, merged {pct(r['merged'])}%, split {r['split']}")
        med = lambda xs: float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else None  # noqa: E731
        print(f"  median frames {pct(med([r['frames'] for r in rs]))}%, words {pct(med([r['words'] for r in rs]))}%, "
              f"others' frames {pct(med([r['frames_oth'] for r in rs]))}% (n={sum(r['frames_oth'] is not None for r in rs)}); "
              f"same count as people on {sum(r['labels'] == r['people'] for r in rs)} of {len(rs)}; "
              f"merged frames: median {pct(med([r['merged'] for r in rs]))}%, max {pct(max(r['merged'] for r in rs))}%; "
              f"split labels: {sum(r['split'] for r in rs)} in all")

    print(f"\nPart 2, naming person {REGISTERED} (words, summed over the recordings): found = person {REGISTERED}'s words "
          f"named {REGISTERED}; wrong = other people's words named {REGISTERED}")
    for engine in engines:
        rs = rows[engine]
        parts = []
        for t in THRESHOLDS:
            f1 = sum(r["named"][t][0] for r in rs); t1 = sum(r["named"][t][1] for r in rs)
            w1 = sum(r["named"][t][2] for r in rs); o1 = sum(r["named"][t][3] for r in rs)
            parts.append(f"at {t}: found {100 * f1 / max(t1, 1):.1f}%, wrong {100 * w1 / max(o1, 1):.1f}% ({w1} of {o1})")
        print(f"  {engine}: " + "; ".join(parts))
        lc = [x for r in rs for x in r["label_cos"]]
        mostly1 = [c for c, f, _ in lc if f >= 0.8]
        mostly_other = [c for c, f, _ in lc if f <= 0.2]
        mixed = [(round(c, 2), round(f, 2)) for c, f, _ in lc if 0.2 < f < 0.8]
        top = sorted((x for r in rs for x in r["wrong_from"]), reverse=True)[:6]
        print("    largest sources of wrong names at 0.6 (other people's words, label, cosine, whose words): " + "; ".join(
            f"{n} in {where} ({c}) {whose}" for n, where, c, whose in top))
        print(f"    labels mostly person {REGISTERED}: {len(mostly1)}, cosine {min(mostly1):.2f} to {max(mostly1):.2f}; "
              f"mostly others: {len(mostly_other)}, cosine {min(mostly_other):.2f} to {max(mostly_other):.2f}; "
              f"mixed labels (cosine, share of person {REGISTERED}): {mixed}")

    print("\nPart 3, other people's words (everyone but person 1): in a label that is mostly theirs, in person 1's label, "
          "in another person's label, or in no label; then people holding 2%+ of the speech with no label of their own")
    for engine in engines:
        rs = rows[engine]
        tot = {c: sum(r["g3"][c] for r in rs) for c in rs[0]["g3"]}
        n_all = sum(tot.values())
        print(f"  {engine}: " + ", ".join(f"{c} {100 * v / max(n_all, 1):.1f}% ({v})" for c, v in tot.items()) +
              f" of {n_all} words; without a label of their own: {sum(len(r['no_own']) for r in rs)} people "
              f"({'; '.join(r['key'] + ' ' + ','.join(r['no_own']) for r in rs if r['no_own'])}); with under half their "
              f"words in a label of their own: {sum(len(r['under_half']) for r in rs)} "
              f"({'; '.join(r['key'] + ' ' + ', '.join(r['under_half']) for r in rs if r['under_half'])})")
        no1 = [r for r in rs if r["key"] != "R22"]  # R22 has no person 1
        n1 = sum(sum(r["g3"].values()) for r in no1)
        into1 = sum(r["g3"]["person 1's label"] for r in no1)
        print(f"    without R22 (no person 1 there): in person 1's label {100 * into1 / max(n1, 1):.1f}% ({into1} of {n1})")
        for r in rs:
            if r["key"] in ("R08", "R18", "R25", "R26", "R28"):
                print(f"    {r['key']}: " + ", ".join(f"{c} {v}" for c, v in r["g3"].items()))

    print("\nPart 4, a guest registered from the first half of a recording (person 1 registered too, where the recording "
          "has one), named in the "
          "second half: guest's words named the guest (found), named person 1, and other people's words named the guest")
    for engine in engines:
        rs = rows[engine]
        n_g = sum(len(r["guests"]) for r in rs)
        parts = []
        for th in (0.5, 0.6, 0.7):
            f, tg, g1, og, to = (sum(r["gnaming"][th][x] for r in rs) for x in range(5))
            parts.append(f"at {th}: found {100 * f / max(tg, 1):.1f}%, named person 1 {100 * g1 / max(tg, 1):.1f}%, "
                         f"others named the guest {100 * og / max(to, 1):.2f}% ({og})")
        print(f"  {engine}: {n_g} guests ({' '.join(r['key'] + ':' + ','.join(r['guests']) for r in rs if r['guests'])}), "
              f"{sum(r['gnaming'][0.6][1] for r in rs)} guest words; " + "; ".join(parts))


if __name__ == "__main__":
    main()
