"""Shared by the Milestone 0 diarization scripts. Machine paths and recording ids live in local/ (ignored),
never in this folder: local/config.json holds the paths, local/m0_sets.json the chosen recordings."""
import json
import os
import sqlite3

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CONFIG = json.load(open(os.path.join(ROOT, "local", "config.json")))
SETS = os.path.join(ROOT, "local", "m0_sets.json")


def connect():
    """The sniff_machine database, read-only."""
    return sqlite3.connect(f"file:{CONFIG['database']}?mode=ro", uri=True)


def recordings(name):
    """[{key, cid, did, wav, reference, minutes}] of a set ('test' or 'tune'). key is R01..: use it in anything shown."""
    return json.load(open(SETS))[name]


def reference(rec):
    """The stored pyannote community-1 result of a recording."""
    return json.load(open(rec["reference"]))
