"""Builds the Milestone 0 tables from the raw outputs, with the rules of ../2026-12-08_m0_diarization/README.md.

    python3 m0_tables.py > <work>/m0_logs/tables.md

Diarization: score.py's per-recording rows (<work>/scores/<engine>.json) and the runners' *.failed.json records.
Medians are given per engine on what it completed, and on the recordings every main engine completed; a recording an
engine failed or did not run counts as a miss in the speaker count. NeMo's devices are compared on the recordings all
of them ran. The engines are also compared with each other, since the reference shares models with two of them. For
each main engine's five worst recordings by frames, the longest stretches where it disagrees with the reference, for
listening.
Whisper: <work>/whisper/<configuration>/meta.txt, and each configuration's last request compared word by word with
HIP large-v3's second request (../2026-12-08_backend_probe/compare_words.py, then a normalised comparison)."""
import glob
import json
import os
import re
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2026-12-08_m0_diarization"))
import score as S  # noqa: E402
from m0common import CONFIG, recordings, reference  # noqa: E402

WORK = CONFIG["work"]
TEST = recordings("test")
KEYS = [r["key"] for r in TEST]
LONG = max(TEST, key=lambda r: r["minutes"])["key"]
CHOICE = open(os.path.join(WORK, "m0_logs", "nemo_choice.txt")).read().strip()  # e.g. nemo_v3off_vulkan
PRE = CHOICE[:-len("_vulkan")]
MAIN = [("A speakrs, CPU", "speakrs_cpu"), ("B NeMo, Vulkan dGPU", CHOICE), ("D sentences, CPU", "route_d_cpu")]
DEVICES = [("B NeMo, dGPU, RADV", CHOICE), ("B NeMo, dGPU, AMD driver", PRE + "_vulkan_amdvlk"),
           ("B NeMo, iGPU, RADV", PRE + "_igpu"), ("B NeMo, CPU", PRE + "_cpu")]


def load(engine):
    path = os.path.join(WORK, "scores", f"{engine}.json")
    rows = {r["key"]: r for r in json.load(open(path))} if os.path.exists(path) else {}
    runs = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(WORK, "runs", engine, "R*.json"))
            if not p.endswith(".failed.json")}
    if runs != set(rows):
        print(f"\n**Warning:** {engine}: runs without scores {sorted(runs - set(rows))}, scores without runs "
              f"{sorted(set(rows) - runs)}. Rerun score.py.\n")
    failed = sorted(os.path.basename(p).split(".")[0] for p in glob.glob(os.path.join(WORK, "runs", engine, "R*.failed.json")))
    return rows, failed


def pct(x):
    return "-" if x is None else f"{x:.1f}"


def med(vals):
    vals = [v for v in vals if v is not None]
    return 100 * float(np.median(vals)) if vals else None


def summary(rows, keys):
    rs = [rows[k] for k in keys if k in rows]
    oth = [r for r in rs if r["others_share"] >= 0.05]
    timed = [r for r in rs if r["seconds"]]
    dur = lambda r: r["rtf"] * r["seconds"]  # noqa: E731  audio seconds
    overall = lambda xs: sum(dur(r) for r in xs) / sum(r["seconds"] for r in xs) if xs else None  # noqa: E731
    return {
        "n": len(rs), "frames": med([r["frames_either"] for r in rs]), "words": med([r["words"] for r in rs]),
        "oth_frames": med([r["frames_others"] for r in oth]), "oth_words": med([r["words_others"] for r in oth]),
        "n_oth": len(oth), "same": sum(r["ref_speakers"][0] == r["cand_speakers"][0] for r in rs),
        "rt_median": float(np.median([r["rtf"] for r in timed])) if timed else None,
        "rt_overall": overall(timed), "rt_no_long": overall([r for r in timed if r["key"] != LONG]),
    }


def table(title, engines, keys_for):
    print(f"\n### {title}\n")
    print("| engine | recordings | failed | frames | words | others' frames | others' words | same speaker count "
          "| × real time, median | overall | overall without the long one |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, engine in engines:
        rows, failed = load(engine)
        keys = keys_for(rows)
        s = summary(rows, keys)
        rt = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
        print(f"| {name} (`{engine}`) | {s['n']} of {len(keys)} | {' '.join(failed) or '-'} | {pct(s['frames'])} | "
              f"{pct(s['words'])} | {pct(s['oth_frames'])} | {pct(s['oth_words'])} (n={s['n_oth']}) | "
              f"{s['same']} of {len(keys)} | {rt(s['rt_median'])} | {rt(s['rt_overall'])} | {rt(s['rt_no_long'])} |")


def per_recording(engines):
    loaded = [(name, load(engine)[0]) for name, engine in engines]
    print("\n### Per recording: words / other speakers' words / speakers found (reference speakers in the third column)\n")
    print("| key | minutes | speakers | " + " | ".join(n for n, _ in loaded) + " |")
    print("| --- | --- | --- | " + " | ".join("---" for _ in loaded) + " |")
    for rec in sorted(TEST, key=lambda r: r["key"]):
        k = rec["key"]
        ref_spk = next((rows[k]["ref_speakers"][0] for _, rows in loaded if k in rows), "?")
        cells = []
        for _, rows in loaded:
            r = rows.get(k)
            if r is None:
                cells.append("failed or not run")
            else:
                wo = pct(100 * r["words_others"]) if r["words_others"] is not None and r["others_share"] >= 0.05 else "-"
                cells.append(f"{pct(100 * r['words'])} / {wo} / {r['cand_speakers'][0]}")
        print(f"| {k} | {rec['minutes']:.1f} | {ref_spk} | " + " | ".join(cells) + " |")


def boundaries(engines):
    print("\n### Where the frames are lost (medians over the 30)\n")
    print("both = frames where both sides have speech that get the same speaker; missed = reference speech the engine "
          "leaves without a speaker; extra = engine speech outside the reference's, both as a share of the reference's "
          "speech.\n")
    print("| engine | frames | both | missed | extra |")
    print("| --- | --- | --- | --- | --- |")
    for name, engine in engines:
        rs = list(load(engine)[0].values())
        print(f"| {name} | {pct(med([r['frames_either'] for r in rs]))} | {pct(med([r['frames_both'] for r in rs]))} | "
              f"{pct(med([r['missed'] for r in rs]))} | {pct(med([r['extra'] for r in rs]))} |")


def pairwise(engines):
    """Agreement between the engines themselves, beside their agreement with the reference (README rule 6)."""
    grids, counts = {}, {}
    for rec in TEST:
        ref = reference(rec)
        n = int(ref["duration"] * S.FPS) + 1
        a, la = S.grid_from_reference(ref, n)
        grids[rec["key"]] = {"reference": (a, len(la))}
        counts[rec["key"]] = {"reference": S.speakers(a, len(la))[0]}
        for _, engine in engines:
            path = os.path.join(WORK, "runs", engine, f"{rec['key']}.json")
            if os.path.exists(path):
                g, lg = S.grid_from_turns(json.load(open(path))["turns"], n)
                grids[rec["key"]][engine] = (g, len(lg))
                counts[rec["key"]][engine] = S.speakers(g, len(lg))[0]
    names = [("reference", "reference")] + [(n.split(",")[0], e) for n, e in engines]
    print("\n### Agreement between engines (median frames, 'either' measure, best mapping)\n")
    print("All speech, then the reference's speech other than its main speaker (recordings where that holds 5%+). "
          "Speaker count: recordings where the two give the same count.\n")
    print("| pair | all speech | other speakers | same speaker count |")
    print("| --- | --- | --- | --- |")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            (n1, e1), (n2, e2) = names[i], names[j]
            allv, oth, same, total = [], [], 0, 0
            for rec in TEST:
                g = grids[rec["key"]]
                if e1 not in g or e2 not in g:
                    continue
                (x, nx), (y, ny) = g[e1], g[e2]
                allv.append(S.agree(x, y, S.mapping(x, y, nx, ny, (x >= 0) | (y >= 0)), (x >= 0) | (y >= 0)))
                ra = g["reference"][0]
                main = int(np.argmax(np.bincount(ra[ra >= 0])))
                other = (ra >= 0) & (ra != main)
                if other.sum() >= 0.05 * (ra >= 0).sum():
                    oth.append(S.agree(x, y, S.mapping(x, y, nx, ny, (x >= 0) | (y >= 0)), other))
                same += counts[rec["key"]][e1] == counts[rec["key"]][e2]
                total += 1
            print(f"| {n1} – {n2} | {pct(med(allv))} | {pct(med(oth))} (n={len(oth)}) | {same} of {total} |")
    under = [k for k, c in counts.items()
             if all(e in c for _, e in engines) and c[engines[0][1]] == c["reference"]
             and all(c[e] < c["reference"] for _, e in engines[1:])]
    print(f"\nRecordings where the first engine finds the reference's speaker count and every other engine finds "
          f"fewer: {len(under)} ({' '.join(sorted(under))}).")


def split_listening(engines, per_label=2, min_s=1.0):
    """For the recordings where the first engine finds the reference's speaker count and the others find fewer: the
    longest reference turns of each speaker other than the main one, with the label each engine gives there. Listening
    to them says whether those speakers exist (the first engine and the reference are right) or are the main speaker
    split off (the others are right)."""
    data = {}
    for rec in TEST:
        ref = reference(rec)
        n = int(ref["duration"] * S.FPS) + 1
        a, la = S.grid_from_reference(ref, n)
        runs = {}
        for _, engine in engines:
            path = os.path.join(WORK, "runs", engine, f"{rec['key']}.json")
            if not os.path.exists(path):
                break
            b, lb = S.grid_from_turns(json.load(open(path))["turns"], n)
            m = S.mapping(a, b, len(la), len(lb), (a >= 0) | (b >= 0))
            runs[engine] = (np.array([-1] + [m.get(j, -2) for j in range(len(lb))])[b + 1], S.speakers(b, len(lb))[0])
        else:
            data[rec["key"]] = (ref, a, la, runs)
    first, rest = engines[0][1], [e for _, e in engines[1:]]
    keys = [k for k, (ref, a, la, runs) in data.items()
            if runs[first][1] == S.speakers(a, len(la))[0] and all(runs[e][1] < S.speakers(a, len(la))[0] for e in rest)]
    rows = {k: load(rest[0])[0].get(k) for k in keys}
    keys.sort(key=lambda k: (rows[k]["words_others"] if rows[k] and rows[k]["words_others"] is not None else 1, k))
    print(f"\n### For listening: do the minority speakers exist? ({len(keys)} recordings)\n")
    print(f"On these, {engines[0][0].split(',')[0]} finds the reference's speaker count and "
          f"{', '.join(n.split(',')[0] for n, _ in engines[1:])} find fewer. Ordered by "
          f"{engines[1][0].split(',')[0]}'s score on other speakers' words, lowest first. For each speaker other than "
          f"the main one: its share of the speech, then its {per_label} longest turns of {min_s:.0f} s or more, with "
          f"the label each engine gives most of that turn ('main' = the reference's main speaker).\n")
    short = [(n.split(",")[0].split()[0], e) for n, e in engines]
    for k in keys:
        ref, a, la, runs = data[k]
        main = int(np.argmax(np.bincount(a[a >= 0], minlength=len(la))))
        total = (a >= 0).sum()
        print(f"- **{k}** ({len(la)} reference labels, main {la[main]})")
        for li, label in enumerate(la):
            share = (a == li).sum() / total
            if li == main or share < 0.02:
                continue
            turns = sorted(((s, e) for s, e in ref["exclusive_diarization"][label] if e - s >= min_s),
                           key=lambda t: t[0] - t[1])[:per_label]
            parts = []
            for s, e in sorted(turns):
                fs, fe = int(round(s * S.FPS)), int(round(e * S.FPS))
                said = []
                for tag, engine in short:
                    v = int(np.bincount(runs[engine][0][fs:fe] + 2).argmax()) - 2
                    said.append(f"{tag} " + ("none" if v == -1 else "unmatched" if v == -2 else "main" if v == main else la[v]))
                parts.append(f"{mmss(fs)}–{mmss(fe)} ({', '.join(said)})")
            print(f"  - {label}, {100 * share:.1f}% of the speech: " + ("; ".join(parts) or f"no turn of {min_s:.0f} s or more"))


def mmss(frame):
    s = frame // S.FPS
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def stretches(rec, engine, top=3, min_s=2.0, gap_s=0.5):
    """Longest stretches where the engine's mapped label differs from the reference (speech on either side)."""
    ref = reference(rec)
    run = json.load(open(os.path.join(WORK, "runs", engine, f"{rec['key']}.json")))
    n = int(ref["duration"] * S.FPS) + 1
    a, la = S.grid_from_reference(ref, n)
    b, lb = S.grid_from_turns(run["turns"], n)
    m = S.mapping(a, b, len(la), len(lb), (a >= 0) | (b >= 0))
    lut = np.array([-1] + [m.get(j, -2) for j in range(len(lb))])  # -1 no speech, -2 a label with no partner
    mb = lut[b + 1]
    bad = ((a >= 0) | (b >= 0)) & (mb != a)
    idx = np.nonzero(bad)[0]
    if not len(idx):
        return []
    out, s, e = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - e <= gap_s * S.FPS:
            e = i
        else:
            out.append((s, e + 1)); s = e = i
    out.append((s, e + 1))
    out = sorted((x for x in out if x[1] - x[0] >= min_s * S.FPS), key=lambda x: x[0] - x[1])[:top]

    def name(vals, labels):  # majority over the disagreeing frames only; -1 = no speech, -2 = unmatched label
        v = int(np.bincount(vals + 2).argmax()) - 2
        return {-1: "none", -2: "unmatched label"}.get(v) or labels[v]

    return [(mmss(s), mmss(e), name(a[s:e][bad[s:e]], la), name(mb[s:e][bad[s:e]], la)) for s, e in sorted(out)]


def worst(engines):
    print("\n### For listening: each main engine's five worst recordings by frames, longest disagreements\n")
    print("Reference label against the engine's label mapped onto the reference's; 'none' = no speech on that side.\n")
    for name, engine in engines:
        rows, _ = load(engine)
        print(f"- **{name}**")
        for r in sorted(rows.values(), key=lambda r: r["frames_either"])[:5]:
            rec = next(x for x in TEST if x["key"] == r["key"])
            parts = "; ".join(f"{s}–{e} reference {ra}, engine {rb}" for s, e, ra, rb in stretches(rec, engine))
            print(f"  - {r['key']} (frames {pct(100 * r['frames_either'])}%, words {pct(100 * r['words'])}%): {parts or 'no stretch of 2 s or more'}")


def meta(path):
    d = {"runs": [], "words": [], "env": []}
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("name="):
            d.update(dict(x.split("=", 1) for x in line.split() if "=" in x))
        elif line.startswith("env "):
            d["env"].append(line[4:])
        elif re.match(r"run\d+ seconds=", line):
            d["runs"].append((float(line.split()[1].split("=")[1]), line.split()[2]))
        elif "words_with_t_dtw=" in line:
            kv = dict(x.split("=", 1) for x in line.split())
            d["words"].append((int(kv["words"]), int(kv["words_with_t_dtw"])))
        elif line.startswith(("memory after load", "memory before start")):
            d[line.split(" (MB)")[0]] = {m[0]: (int(m[1]), int(m[2])) for m in re.findall(r"(card\d\([^)]*\)) vram=(\d+) gtt=(\d+)", line)}
        elif line.startswith("memory peak"):
            d["peak"] = {k: int(v) for k, v in re.findall(r"(\S+)=(\d+)", line.split(":", 1)[1])}
    return d


def normalised_words(path):
    """The words compare_words.py extracts (one-word segments with text), lower case, punctuation removed."""
    import unicodedata
    out = []
    for seg in json.load(open(path, encoding="utf-8"))["segments"]:
        if len(seg["text"]) == 0:
            continue
        w = "".join(ch for ch in seg["text"].strip().lower() if not unicodedata.category(ch).startswith("P"))
        if w.strip():
            out.append(w.strip())
    return out


def compare(ref_json, cand_json):
    out = subprocess.run([sys.executable, "-I", os.path.join(HERE, "..", "2026-12-08_backend_probe", "compare_words.py"),
                          ref_json, cand_json], capture_output=True, text=True).stdout
    same = re.search(r"identical words in order: \d+ = ([\d.]+)% of the reference, ([\d.]+)% of the candidate", out)
    dtw = re.search(r"DTW word start difference .*?median (\d+).*?within 100 ms: ([\d.]+)%", out)
    import difflib
    r, c = normalised_words(ref_json), normalised_words(cand_json)
    matched = sum(b.size for b in difflib.SequenceMatcher(None, r, c, autojunk=False).get_matching_blocks())
    norm = f"{100 * (1 - matched / len(r)):.1f}"  # share of the reference's words with no match after normalisation
    wer = f"{100 * levenshtein(r, c) / len(r):.1f}"  # substitutions + deletions + insertions, over the reference's words
    return ((same.group(1), same.group(2)) if same else ("-", "-"),
            (dtw.group(1), dtw.group(2)) if dtw else ("-", "-"), norm, wer, len(r), len(c))


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def whisper_table():
    base = os.path.join(WORK, "whisper")
    ref_json = os.path.join(base, "hip_large-v3", "run2.json")
    print("\n### whisper-server on the 12-minute sample\n")
    print("Seconds per request with the model loaded; × real time from the last request (configurations with one "
          "request report a first request). Word tokens: the entries of the segments' word lists (sub-word pieces), "
          "all of which have a DTW time when the second count equals the first. Memory: the rise over the reading taken "
          "before the server started, on the device that holds the model (dGPU VRAM; iGPU GTT + VRAM; nothing for the "
          "CPU rows, whose model sits in RAM), once loaded and at its peak during the requests. Comparison with HIP "
          "large-v3's second request, over one-word segments: identical words in order as compare_words.py counts them "
          "(share of HIP's / of the configuration's); after normalising (lower case, no punctuation), the share of "
          "HIP's words left unmatched and the word error rate (substitutions + deletions + insertions over HIP's words); "
          "DTW start difference on matched words.\n")
    print("| configuration | request 1 s | request 2 s | × real time | word tokens (with DTW) | memory after load, MB | "
          "net peak, MB | same words, % of HIP / own | normalised words (HIP / own) | unmatched % | WER % "
          "| DTW start: median ms, within 100 ms |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for d in sorted(glob.glob(os.path.join(base, "*", "meta.txt"))):
        name = os.path.basename(os.path.dirname(d))
        if name.startswith(("smoke", "zz")):
            continue
        m = meta(d)
        audio = os.path.join(WORK, "audio", m.get("audio", "sample12.wav"))
        with wave.open(audio) as w:
            secs = w.getnframes() / w.getframerate()
        runs = m["runs"]
        ok = [s for s, h in runs if h == "http=200"]
        rt = f"{secs / ok[-1]:.1f}" if ok and len(ok) == len(runs) else "failed"
        before, after, peak = m.get("memory before start", {}), m.get("memory after load", {}), m.get("peak", {})
        pci, kinds = ("0000:18:00.0", ("gtt", "vram")) if "igpu" in name else ("0000:03:00.0", ("vram",))
        card = next((k for k in before if pci in k), None)
        idx = {"vram": 0, "gtt": 1}
        if name.startswith("cpu_") or card is None:
            mem_load = mem_peak = "-"
        else:
            base = sum(before[card][idx[k]] for k in kinds)
            mem_load = sum(after[card][idx[k]] for k in kinds) - base if card in after else "-"
            pk = [peak.get(f"{card}_{k}") for k in kinds]
            mem_peak = sum(pk) - base if peak and None not in pk else "-"
        words = f"{m['words'][-1][0]} ({m['words'][-1][1]})" if m["words"] else "-"
        last = os.path.join(os.path.dirname(d), f"run{len(runs)}.json")
        if ok and len(ok) == len(runs) and os.path.exists(last) and name != "hip_large-v3":
            (sr, sc), (dm, dw), nu, wer, nr, nc = compare(ref_json, last)
        elif name == "hip_large-v3":
            (sr, sc), (dm, dw), nu, wer, nr, nc = compare(ref_json, os.path.join(os.path.dirname(d), "run1.json"))
            name += " (request 1 against 2)"
        else:
            (sr, sc), (dm, dw), nu, wer, nr, nc = ("-", "-"), ("-", "-"), "-", "-", "-", "-"
        # a crashed server leaves curl with its interim "100 Continue" code and an empty reply
        r1 = (f"{runs[0][0]:.1f}" + ("" if runs[0][1] == "http=200" else " (server aborted)")) if runs else "-"
        r2 = f"{runs[1][0]:.1f}" if len(runs) > 1 else "-"
        print(f"| {name} | {r1} | {r2} | {rt} | {words} | {mem_load} | {mem_peak} | {sr} / {sc} | {nr} / {nc} | "
              f"{nu} | {wer} | {dm}, {dw}% |")


def main():
    print(f"# Milestone 0 tables\n\nNeMo preset chosen on the tuning set: `{CHOICE}`. Long recording: {LONG}.")
    whisper_table()
    # the floor: every frame and word given to one speaker (written by score.py's check, no engine)
    table("Diarization, each engine on what it completed (speaker count out of all 30)",
          MAIN + [("baseline: one speaker for everything", "onespeaker")], lambda rows: KEYS)
    common = sorted(set.intersection(*[set(load(e)[0]) for _, e in MAIN]))
    table(f"Diarization, the {len(common)} recordings every main engine completed", MAIN, lambda rows: common)
    five = sorted(load(PRE + "_vulkan_amdvlk")[0])  # the recordings every NeMo device ran
    table(f"NeMo on each device, the same {len(five)} recordings ({' '.join(five)})", DEVICES, lambda rows: five)
    table("NeMo on the CPU, all 30", DEVICES[-1:], lambda rows: KEYS)
    boundaries(MAIN)
    pairwise(MAIN)
    per_recording(MAIN)
    split_listening(MAIN)
    worst(MAIN)


if __name__ == "__main__":
    main()
