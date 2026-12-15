"""Shared by the probes of this folder: read-only access to the sniff_machine database, sentences
built WITHOUT diarization (the proposal under test), and the reference voices. Machine paths and recording ids live
in local/ (ignored), never in this folder: local/config.json holds the paths, local/m0_sets.json the recordings."""
import json
import os
import re
import sqlite3
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CONFIG = json.load(open(os.path.join(ROOT, "local", "config.json")))
_CID = {r["key"]: r["cid"] for rows in json.load(open(os.path.join(ROOT, "local", "m0_sets.json"))).values() for r in rows}
_KEY = {cid: key for key, cid in _CID.items()}
ECAPA = "speechbrain/spkrec-ecapa-voxceleb"
TAIL_MS = 1500  # a sentence's audio ends at most this long after the start of its last word (word end times are unreliable)
_SENTENCE_END = re.compile(r"[.?!…][»\"')\]]*$")  # as sniff_machine helpers/transcripts.py


def connect():
    return sqlite3.connect(f"file:{CONFIG['database']}?mode=ro", uri=True)


def cid_of(key):
    """The content id of a recording key of local/m0_sets.json (R01.., T01..)."""
    return _CID[key]


def key_of(cid):
    """What to print for a content: its recording key, never its id ("unlisted" outside local/m0_sets.json)."""
    return _KEY.get(cid, "unlisted")


def keys_of(cids):
    """'[R.., R..]' for printing a set of contents, in content id order."""
    return "[" + ", ".join(map(key_of, sorted(cids))) + "]"


def words_of(db, content_id):
    """[(text, start_ms, label or None)] in order; the label is the pyannote exclusive turn the word falls in."""
    return db.execute(
        "select w.text, w.start_ms, t.speaker from words w left join turns t on t.id = w.turn_id "
        "where w.content_id = ? order by w.idx", (content_id,)).fetchall()


def punctuation_starts(texts):
    """Index of the first word of each sentence: split_on_punctuation() of sniff_machine, on ONE run (no speakers)."""
    starts, ended = [0], False
    for i, text in enumerate(texts):
        if ended and (any(ch.isalnum() for ch in text) or (text[:1] != "" and text[:1] in "«(\"[")):
            starts.append(i)
            ended = False
        if _SENTENCE_END.search(text):
            ended = True
    return starts


def sentences_from(words, starts):
    """[(start_ms, end_ms, {label: words}, n_words)]: the audio span of each sentence and the labels of its words."""
    out = []
    for k, first in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(words)
        chunk = words[first:end]
        start_ms = min(w[1] for w in chunk)
        last_ms = max(w[1] for w in chunk)
        next_ms = words[end][1] if end < len(words) else last_ms + TAIL_MS
        end_ms = max(start_ms + 1, min(max(next_ms, last_ms), last_ms + TAIL_MS))
        labels = {}
        for _, _, label in chunk:
            if label is not None:
                labels[label] = labels.get(label, 0) + 1
        out.append((start_ms, end_ms, labels, len(chunk)))
    return out


def vec(blob):
    return np.frombuffer(blob, dtype=np.float32)


def reference_voices(db):
    """{speaker id: (unit vector, content id of its samples, [(start_ms, end_ms)])}: the duration-weighted mean
    of the speaker's sample embeddings, as helpers/speakers.py mean_voice(). One 'reference file' per person."""
    by = {}
    for sid, cid, s, e, blob in db.execute(
            "select s.speaker_id, s.content_id, s.start_ms, s.end_ms, e.embedding from speaker_samples s "
            "join sample_embeddings e on e.sample_id = s.id and e.model = ? where e.embedding is not null", (ECAPA,)):
        v, w, cids, ranges = by.setdefault(sid, ([], [], set(), []))
        v.append(vec(blob)); w.append(e - s); cids.add(cid); ranges.append((s, e))
    refs = {}
    for sid, (v, w, cids, ranges) in by.items():
        m = np.average(np.stack(v), axis=0, weights=w)
        refs[sid] = (m / np.linalg.norm(m), cids, ranges)
    return refs


BUCKETS = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 1e9)]


def bucket(seconds):
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= seconds < hi:
            return i


def bucket_name(i):
    lo, hi = BUCKETS[i]
    return f"{lo}-{hi} s" if hi < 1e9 else f">{lo} s"
