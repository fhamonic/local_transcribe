"""No GPU: what sentences look like when they are cut WITHOUT diarization, on every diarized transcript
of sniff_machine. How long they are, and how many hold words of more than one pyannote speaker."""
import sys
import numpy as np
from common import *

db = connect()
contents = [r[0] for r in db.execute("select content_id from transcriptions where diarization_id is not null")]
count = np.zeros(len(BUCKETS)); time = np.zeros(len(BUCKETS))
mixed_count = np.zeros(len(BUCKETS)); mixed_time = np.zeros(len(BUCKETS))
any_second = 0; total = 0
for cid in contents:
    words = words_of(db, cid)
    if not words:
        continue
    for start_ms, end_ms, labels, n in sentences_from(words, punctuation_starts([w[0] for w in words])):
        seconds = (end_ms - start_ms) / 1000
        b = bucket(seconds)
        count[b] += 1; time[b] += seconds; total += 1
        if len(labels) > 1:
            any_second += 1
            ordered = sorted(labels.values(), reverse=True)
            if sum(ordered[1:]) >= 0.2 * sum(ordered):  # at least 20% of its words belong to other speakers
                mixed_count[b] += 1; mixed_time[b] += seconds
print(f"{len(contents)} contents, {total} sentences cut on punctuation without diarization, {time.sum() / 3600:.0f} h of sentence audio")
print(f"{'duration':>9} {'sentences':>10} {'% count':>8} {'% time':>7} {'mixed, % of bucket':>19}")
for i in range(len(BUCKETS)):
    print(f"{bucket_name(i):>9} {int(count[i]):>10} {100 * count[i] / count.sum():>7.1f}% {100 * time[i] / time.sum():>6.1f}% {100 * mixed_count[i] / max(count[i], 1):>18.1f}%")
print(f"sentences with words of 2+ speakers: {100 * any_second / total:.1f}%; with at least 20% of words from another speaker: "
      f"{100 * mixed_count.sum() / total:.1f}% of sentences, {100 * mixed_time.sum() / time.sum():.1f}% of time")
short = count[:3].sum(); print(f"under 3 s: {100 * short / count.sum():.1f}% of sentences, {100 * time[:3].sum() / time.sum():.1f}% of time")

print("\nStored turn embeddings (exclusive turns):")
rows = db.execute("select (t.end_ms - t.start_ms) / 1000.0, e.embedding is null from turns t join turn_embeddings e on e.turn_id = t.id "
                  "where t.exclusive = 1 and e.model = ?", (ECAPA,)).fetchall()
d_null = [d for d, isnull in rows if isnull]; d_ok = [d for d, isnull in rows if not isnull]
print(f"  {len(rows)} turns embedded or tried: {len(d_null)} without a vector (longest {max(d_null):.2f} s), {len(d_ok)} with one (shortest {min(d_ok):.2f} s)")
