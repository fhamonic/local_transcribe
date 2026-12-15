"""Chooses, once, the 30 test recordings and the 20 tuning recordings (disjoint) among the stored diarizations,
and writes them to local/m0_sets.json. Deterministic: within each speaker-count bucket, recordings are taken in
the order of a hash of their id. The recordings where a person named speakers are always in the test set.

    python3 select_sets.py MUST_INCLUDE_IDS     # e.g. a comma-separated list of content ids"""
import hashlib, json, os, sys
from m0common import CONFIG, SETS, connect

must = [int(x) for x in sys.argv[1].split(",")]
db = connect()
rows = db.execute("select d.id, c.id, c.platform, c.external_id, c.duration_s, c.channel_id from diarizations d "
                  "join contents c on c.id = d.content_id").fetchall()
recs = []
for did, cid, plat, ext, dur, ch in rows:
    ref = os.path.join(CONFIG["pyannote_results"], f"{plat}_{ext}_{did}.json")
    wav = os.path.join(CONFIG["wavs"], f"{plat}_{ext}.wav")
    words = db.execute("select count(*) from words where content_id = ?", (cid,)).fetchone()[0]
    if not (os.path.exists(ref) and os.path.exists(wav)) or words < 50:
        continue
    r = json.load(open(ref))
    t = [sum(e - b for b, e in v) for v in r["exclusive_diarization"].values()]
    n2 = sum(1 for x in t if x >= 0.02 * sum(t))
    recs.append(dict(cid=cid, did=did, wav=wav, reference=ref, minutes=round(dur / 60, 1), channel=ch, speakers=n2,
                     order=hashlib.sha256(f"m0-{cid}".encode()).hexdigest()))
by_id = {r["cid"]: r for r in recs}
bucket = lambda r: min(r["speakers"], 5)
TEST_TARGET = {1: 5, 2: 7, 3: 6, 4: 6, 5: 6}   # 5 = five speakers or more
TUNE_TARGET = {1: 3, 2: 5, 3: 4, 4: 4, 5: 4}


def take(target, chosen):
    out = [r for r in chosen]
    for b, n in target.items():
        have = sum(1 for r in out if bucket(r) == b)
        pool = sorted((r for r in recs if bucket(r) == b and r not in out and r not in used), key=lambda r: r["order"])
        out += pool[:max(0, n - have)]
    return out


used = []
test = take(TEST_TARGET, [by_id[c] for c in must])
used += test
tune = take(TUNE_TARGET, [])
assert not {r["cid"] for r in test} & {r["cid"] for r in tune}
strip = lambda rs, p: [dict(key=f"{p}{i + 1:02d}", **{k: r[k] for k in ("cid", "did", "wav", "reference", "minutes", "channel", "speakers")})
                       for i, r in enumerate(sorted(rs, key=lambda r: (r["speakers"], r["minutes"])))]
sets = {"test": strip(test, "R"), "tune": strip(tune, "T")}
json.dump(sets, open(SETS, "w"), indent=1)
for name, rs in sets.items():
    print(f"{name}: {len(rs)} recordings, {sum(r['minutes'] for r in rs) / 60:.1f} h; speakers (2%+ of speech): "
          f"{[r['speakers'] for r in rs]}; minutes: {[r['minutes'] for r in rs]}; distinct channels: {len({r['channel'] for r in rs})}")
