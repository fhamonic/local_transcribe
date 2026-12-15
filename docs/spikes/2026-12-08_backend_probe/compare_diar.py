"""usage: compare_diar.py <reference.json> <candidate.json>: share of time where both give the same speaker
(exclusive diarization, best one-to-one mapping of labels, 10 ms frames)."""
import itertools, json, sys
import numpy as np

def frames(path):
    r = json.load(open(path))
    n = int(r["duration"] * 100) + 1
    labels = sorted(r["exclusive_diarization"])
    grid = np.full(n, -1)
    for i, s in enumerate(labels):
        for b, e in r["exclusive_diarization"][s]:
            grid[int(b * 100):int(e * 100)] = i
    return grid, labels

a, la = frames(sys.argv[1]); b, lb = frames(sys.argv[2])
n = min(len(a), len(b)); a, b = a[:n], b[:n]
conf = np.zeros((len(la), len(lb)))
for i in range(len(la)):
    for j in range(len(lb)):
        conf[i, j] = np.sum((a == i) & (b == j))
best = max(sum(conf[i, p[i]] for i in range(len(la)) if p[i] < len(lb)) for p in itertools.permutations(range(max(len(la), len(lb))), len(la)))
speech = np.sum((a >= 0) | (b >= 0))
print(f"reference speakers={len(la)} candidate speakers={len(lb)}; speech frames in either: {speech / 100:.0f} s; "
      f"same speaker (after mapping labels): {100 * best / speech:.2f}%; "
      f"speech/non-speech agreement: {100 * np.mean((a >= 0) == (b >= 0)):.2f}%")
