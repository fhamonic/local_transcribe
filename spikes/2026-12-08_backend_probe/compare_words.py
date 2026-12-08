"""usage: compare_words.py <reference.json> <candidate.json>
Word extraction copied from sniff_machine helpers/whisper_client.py whisper_words() (DTW times mapped
through the VAD offset of each one-word segment)."""
import difflib, json, statistics, sys

def words(path):
    result = json.load(open(path, encoding="utf-8"))
    out, no_dtw = [], 0
    for segment in result["segments"]:
        if len(segment["text"]) == 0:
            continue
        ws = segment.get("words") or []
        if len(ws) > 0 and ws[0]["t_dtw"] >= 0 and ws[-1]["t_dtw"] >= 0:
            start = ws[0]["t_dtw"] + round(100 * (segment["start"] - ws[0]["start"]))
        else:
            start, no_dtw = round(100 * segment["start"]), no_dtw + 1
        out.append((segment["text"].strip().lower(), 10 * start, round(1000 * segment["start"])))
    return out, no_dtw

ref, ref_no_dtw = words(sys.argv[1])
cand, cand_no_dtw = words(sys.argv[2])
print(f"reference: {len(ref)} words ({ref_no_dtw} without DTW time)   candidate: {len(cand)} words ({cand_no_dtw} without DTW time)")
matcher = difflib.SequenceMatcher(None, [w[0] for w in ref], [w[0] for w in cand], autojunk=False)
same = sum(block.size for block in matcher.get_matching_blocks())
print(f"identical words in order: {same} = {100 * same / len(ref):.1f}% of the reference, {100 * same / len(cand):.1f}% of the candidate")
dtw_diffs, seg_diffs = [], []
for block in matcher.get_matching_blocks():
    for k in range(block.size):
        dtw_diffs.append(abs(ref[block.a + k][1] - cand[block.b + k][1]))
        seg_diffs.append(abs(ref[block.a + k][2] - cand[block.b + k][2]))
for name, diffs in (("DTW word start", dtw_diffs), ("segment start", seg_diffs)):
    diffs.sort()
    print(f"{name} difference on matched words (ms): median {statistics.median(diffs):.0f}, p90 {diffs[int(0.9 * len(diffs))]}, p99 {diffs[int(0.99 * len(diffs))]}, max {diffs[-1]}; "
          f"within 100 ms: {100 * sum(d <= 100 for d in diffs) / len(diffs):.1f}%")
