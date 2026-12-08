"""Chooses NeMo's preset from the tuning scores (README rule 1) and prints the chosen engine name.

    python3 pick_nemo_preset.py nemo_v3_vulkan nemo_v3off_vulkan

The first name is the default preset: it wins ties. Reads <work>/scores/<engine>.tune.json, written by
score.py --set tune."""
import json
import os
import sys

import numpy as np

from m0common import CONFIG

WORK = CONFIG["work"]


def objective(engine):
    rows = json.load(open(os.path.join(WORK, "scores", f"{engine}.tune.json")))
    words = [r["words"] for r in rows if r["words"] is not None]
    others = [r["words_others"] for r in rows if r["words_others"] is not None and r["others_share"] >= 0.05]
    same = sum(r["ref_speakers"][0] == r["cand_speakers"][0] for r in rows)
    return 100 * (np.median(words) + np.median(others)), same, len(rows)


def main():
    engines = sys.argv[1:]
    if len(engines) < 2:
        sys.exit(__doc__)
    results = []
    for e in engines:
        obj, same, n = objective(e)
        if n != 20:
            sys.exit(f"{e}: {n} tuning recordings scored, not 20")
        print(f"{e}: objective {obj:.2f} (median words + median other-speaker words), same speaker count {same} of {n}",
              file=sys.stderr)
        results.append((round(obj, 2), same, e))
    best = max(results, key=lambda t: (t[0], t[1]))  # max() keeps the first of equal items: the default preset
    print(best[2])


if __name__ == "__main__":
    main()
