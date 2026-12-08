"""Voice vectors computed on an engine's turns, against pyannote's stored vectors. TUNING recordings only.

    venv-d/bin/python vectors_on_turns.py <engine> T08 T11 T12 T16 T17     # engine = a folder of <work>/runs/
    venv-d/bin/python vectors_on_turns.py reference T08 ...                # the reference's own turns, as a control

Neither speakrs's command line nor NeMo gives a vector per speaker, so the app would compute one with the WeSpeaker
ONNX model of route_d.py from the engine's turns. For each engine label holding 60 s or more: the label's stretches
of 3 s or more where it is the only speaker (later-starting turns win, as in score.py), up to 20 spread over the
recording, each embedded; the label's vector is the normalised mean of the normalised turn vectors. The label is
matched to a reference label by the best one-to-one mapping on frames (score.py), and its vector compared by cosine
with pyannote's stored vector of that label ("same") and of every other stored label ("other")."""
import json
import os
import sys

import numpy as np

import m0common as m
import route_d as d
import score as S

unit = lambda v: v / max(np.linalg.norm(v), 1e-12)  # noqa: E731


def runs_of(grid, label, min_frames):
    """[(start_s, end_s)] of the stretches where grid == label, at least min_frames long."""
    on = np.concatenate([[False], grid == label, [False]])
    edges = np.flatnonzero(on[1:] != on[:-1])
    return [(s / S.FPS, e / S.FPS) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_frames]


def main():
    engine, keys = sys.argv[1], sys.argv[2:]
    by_key = {r["key"]: r for r in m.recordings("tune")}
    same_all, other_all, gaps = [], [], []
    for key in keys:
        rec = by_key[key]
        ref = m.reference(rec)
        n = int(ref["duration"] * S.FPS) + 1
        a, la = S.grid_from_reference(ref, n)
        if engine == "reference":
            b, lb, mp = a, la, {i: i for i in range(len(la))}
        else:
            run = json.load(open(os.path.join(m.CONFIG["work"], "runs", engine, f"{key}.json")))
            b, lb = S.grid_from_turns(run["turns"], n)
            mp = S.mapping(a, b, len(la), len(lb), (a >= 0) | (b >= 0))
        stored = {l: unit(np.array(v, dtype=np.float64)) for l, v in ref["speaker_embeddings"].items() if v is not None}
        print(f"{key}: {len(lb)} {engine} labels, {len(la)} reference labels, {len(stored)} stored vectors")
        for j, label in enumerate(lb):
            stretches = runs_of(b, j, 3 * S.FPS)
            if sum(e - s for s, e in stretches) < 60 or j not in mp or la[mp[j]] not in stored:
                continue
            pick = [stretches[i] for i in np.unique(np.linspace(0, len(stretches) - 1, min(20, len(stretches))).round().astype(int))]
            E = d.embed([d.load_wav(rec["wav"], s, e) for s, e in pick])
            v = unit(np.nanmean([unit(e) for e in E if np.isfinite(e).all()], axis=0))
            target = la[mp[j]]
            same = float(v @ stored[target])
            others = {l: float(v @ w) for l, w in stored.items() if l != target}
            best_other = max(others.values()) if others else float("nan")
            same_all.append(same); other_all.extend(others.values()); gaps.append(same - best_other)
            print(f"  {label} -> reference {target}: {len(pick)} stretches, {sum(e - s for s, e in pick):.0f} s | "
                  f"same {same:.3f} | highest other {best_other:.3f} | gap {same - best_other:+.3f}")
    if same_all:
        print(f"\n{engine}: {len(same_all)} labels. Same label: min {min(same_all):.3f}, median {np.median(same_all):.3f}. "
              f"Other labels: median {np.median(other_all):.3f}, max {max(other_all):.3f}. "
              f"Gap to the highest other: min {min(gaps):+.3f}, median {np.median(gaps):+.3f}.")


if __name__ == "__main__":
    main()
