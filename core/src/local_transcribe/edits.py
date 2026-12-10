"""edits.json, in a project folder: the user's decisions on its speakers (PLAN.md 5.5), and how they follow the
speakers to another diarization of the same audio (E4). It holds ids of the voice library, names the user typed and
turns, never a voiceprint.

    {"format": 1,
     "speakers": {"turns_sha256": "<the diarization the decisions are about>",
                  "labels": {"speaker_2": {"person": "<id>", "name": "<its name when written>", "turns": [[ms, ms]]},
                             "speaker_3": {"name": "<free text>", "turns": [...]},
                             "speaker_4": {"unnamed": true, "turns": [...]},
                             "speaker_1": {"not": ["<id>", ...], "turns": [...]}},
                  "removed": [{"label": "speaker_5", "person": "<id>", "turns": [...]}]}}

A label's turns are its exclusive turns when it was decided: they carry its decision to another diarization."""
import json
from pathlib import Path

from local_transcribe import library, naming

FILE = "edits.json"
FORMAT = 1
CARRY_SHARE = 0.8  # a decision moves to the label whose turns hold this share of its speech or more


def _turns(value) -> bool:
    return isinstance(value, list) and all(
        isinstance(t, list) and len(t) == 2 and all(type(x) is int for x in t) for t in value)


def _ids(value) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def _problem(data) -> str | None:
    """What makes `data` no edits.json of this version, or None."""
    if not isinstance(data, dict):
        return "not a JSON object"
    if data.get("format") != FORMAT:
        newer = type(data.get("format")) is int and data["format"] > FORMAT
        return "written by a newer version of local-transcribe" if newer else f"no \"format\": {FORMAT}"
    speakers = data.get("speakers")
    if speakers is None:
        return None
    if not isinstance(speakers, dict) or not isinstance(speakers.get("turns_sha256"), str):
        return "\"speakers\" is not an object with \"turns_sha256\""
    labels, removed = speakers.get("labels", {}), speakers.get("removed", [])
    if not isinstance(labels, dict) or not isinstance(removed, list):
        return "\"speakers\" holds no \"labels\" object or no \"removed\" list"
    for label, entry in labels.items():
        if (not isinstance(entry, dict) or not _turns(entry.get("turns", []))
                or not isinstance(entry.get("person", ""), str) or not isinstance(entry.get("name", ""), str)
                or ("person" in entry and "name" not in entry)
                or entry.get("unnamed", True) is not True or not _ids(entry.get("not", []))):
            return f"the entry of {label} is not a decision"
        if "name" in entry and (error := library.name_error(entry["name"])) is not None:
            return f"the entry of {label} is not a decision: {error}"
    for entry in removed:
        if (not isinstance(entry, dict) or not isinstance(entry.get("label"), str)
                or not isinstance(entry.get("person"), str) or not _turns(entry.get("turns"))):
            return "an entry of \"removed\" is not a label, a person and turns"
    return None


def read(folder: Path) -> dict | None:
    """edits.json in the project `folder`, checked; None when there is none. A file that cannot be used raises
    ValueError, naming it: the decisions it holds are never dropped unseen."""
    path = folder / FILE
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except ValueError as e:  # UnicodeDecodeError included
        problem = f"not JSON ({e})"
    else:
        problem = _problem(data)
    if problem is not None:
        raise ValueError(f"{path}: {problem}: correct it, or delete it to drop the decisions it holds")
    return data


def _speakers(data: dict | None) -> dict:
    """{"turns_sha256", "labels", "removed"} of `data`, empty ones for none."""
    found = (data or {}).get("speakers") or {}
    return {"turns_sha256": found.get("turns_sha256"), "labels": found.get("labels", {}),
            "removed": found.get("removed", [])}


def has_decisions(data: dict | None) -> bool:
    s = _speakers(data)
    return bool(s["labels"] or s["removed"])


def ids(data: dict | None) -> set[str]:
    """Every person id `data` holds: its decisions', its refusals' and its tombstones'."""
    s = _speakers(data)
    found = {e["person"] for e in s["labels"].values() if "person" in e}
    found.update(i for e in s["labels"].values() for i in e.get("not", []))
    return found | {t["person"] for t in s["removed"]}


def decisions(data: dict | None, removed: frozenset[str] = frozenset()) -> dict[str, naming.Decision]:
    """{label: its decision} as naming takes them. A decision naming a `removed` person is left out: `voices remove`
    cleans it."""
    s = _speakers(data)
    tombstones = {}
    for t in s["removed"]:
        tombstones.setdefault(t["label"], []).append(t["person"])
    out = {}
    for label in dict.fromkeys([*s["labels"], *tombstones]):
        entry = s["labels"].get(label, {})
        refused, removed_here = tuple(entry.get("not", [])), tuple(tombstones.get(label, []))
        person = entry.get("person")
        if person is not None and person not in removed:
            out[label] = naming.Decision(person=person, name=entry.get("name"), refused=refused, removed=removed_here)
        elif person is None and "name" in entry:
            out[label] = naming.Decision(name=entry["name"], refused=refused, removed=removed_here)
        else:
            out[label] = naming.Decision(unnamed=entry.get("unnamed", False), refused=refused, removed=removed_here)
    return out


def _named(entry: dict, name_of, removed: frozenset[str] = frozenset()) -> str | None:
    """The name a label entry gives: its person's in the library, else the one written with it; None for none, and
    for a `removed` person, whose name is never shown."""
    if "person" in entry:
        if entry["person"] in removed:
            return None
        return name_of(entry["person"]) or entry.get("name") or "a voice not in the library"
    return entry.get("name")


def _described(entry: dict, name_of, removed: frozenset[str] = frozenset()) -> str:
    """How a label entry's decision is told: "named X", "of a removed voice", "kept unnamed", "said not to be X or
    Y"."""
    if entry.get("person") in removed:
        return "of a removed voice"
    named = _named(entry, name_of)
    if named is not None:
        return f"named {named}"
    if entry.get("unnamed"):
        return "kept unnamed"
    return f"said not to be {_refusals(entry.get('not', []), name_of)}"


def _refusals(ids, name_of) -> str:
    """The people of refusals, for a message: "X or Y"."""
    return " or ".join(name_of(i) or "a voice not in the library" for i in ids)


def _rank(entry: dict, removed: frozenset[str]) -> int:
    """How a label entry's decision ranks when several reach one label: 2 for one naming acts on (a person, a free
    name, unnamed), 1 for a `removed` person's, which naming leaves out, 0 for refusals only."""
    if not any(k in entry for k in ("person", "name", "unnamed")):
        return 0
    return 1 if entry.get("person") in removed else 2


def _same(a: dict, b: dict) -> bool:
    """Whether two label entries hold one decision: the same person, the same free name (case ignored), or unnamed."""
    if "person" in a or "person" in b:
        return a.get("person") == b.get("person")
    if "name" in a or "name" in b:
        return "name" in a and "name" in b and library.key(a["name"]) == library.key(b["name"])
    return bool(a.get("unnamed")) and bool(b.get("unnamed"))


def _holder(turns: list[list[int]], exclusive: dict[str, list[list[int]]]) -> tuple[str | None, float]:
    """The label of `exclusive` whose turns hold most of `turns`' time, and that share; (None, 0) for none."""
    total = naming.overlap_ms(turns, turns)
    if total <= 0:
        return None, 0.0
    shares = [(naming.overlap_ms(turns, theirs) / total, label) for label, theirs in exclusive.items()]
    share, label = max(shares, key=lambda s: s[0], default=(0.0, None))
    return (label, share) if share > 0 else (None, 0.0)


def carry(data: dict | None, turns_sha256: str, exclusive: dict[str, list[list[int]]], letters: dict[str, str],
          name_of, removed: frozenset[str] = frozenset()) -> tuple[dict | None, list[str]]:
    """`data` for the diarization of `turns_sha256`, whose labels have the `exclusive` turns (ms) and `letters`: when
    it was about another, each label entry and each tombstone moves to the label whose exclusive turns hold
    CARRY_SHARE of its stored turns' time or more, with that label's turns, and the others are dropped. A label that
    several entries reach keeps one decision: a decision before refusals alone, one naming acts on before a `removed`
    person's, then the one whose stored turns it holds the most time of (then the highest share, then the first
    written). The others' decisions are dropped; their refusals join the kept ones, but the kept person. Returns (the
    new data, or `data` itself when nothing changes; a line per move and per drop). `name_of(id)` is a person's name
    in the library, or None; a `removed` person's is never shown."""
    s = _speakers(data)
    if data is None or s["turns_sha256"] in (None, turns_sha256):
        return data, []
    found = []  # (the label reached or None, share, time held, index, entry), in the order written
    for k, entry in enumerate(s["labels"].values()):
        target, share = _holder(entry.get("turns", []), exclusive)
        reached = target if share >= CARRY_SHARE else None
        held = naming.overlap_ms(entry.get("turns", []), exclusive[reached]) if reached is not None else 0
        found.append((reached, share, held, k, entry))
    kept = {}  # label: the found entry whose decision it keeps
    for m in found:
        if m[0] is not None:
            kept[m[0]] = max(kept.get(m[0], m), m, key=lambda n: (_rank(n[4], removed), n[2], n[1], -n[3]))
    labels = {}
    for target, keeper in kept.items():
        group = [m[4] for m in found if m[0] == target]
        labels[target] = {**keeper[4], "turns": exclusive[target]}
        if len(group) > 1:
            refused = dict.fromkeys(i for entry in (keeper[4], *group) for i in entry.get("not", []))
            labels[target] = _entry({k: v for k, v in keeper[4].items() if k not in ("not", "turns")},
                                    [i for i in refused if i != keeper[4].get("person")], exclusive[target])

    def told_first(m) -> tuple:
        """The entries whose speech is found most first; one that joins a label right after the entry whose decision
        that label keeps."""
        keeper = kept.get(m[0], m)
        return -keeper[1], keeper[3], m[3] != keeper[3]

    told = []
    for target, share, _, k, entry in sorted(found, key=told_first):
        keeps = kept[target][4] if target is not None and kept[target][3] != k else None  # None for the kept entry
        # A refusal of the person its label keeps is dropped by the merge, not moved with the others
        lost = keeps is not None and keeps.get("person") in entry.get("not", [])
        if target is not None and (keeps is None or _same(entry, keeps) or not (_rank(entry, removed) or lost)):
            told.append(f"the speaker {_described(entry, name_of, removed)} on an earlier diarization is now "
                        f"{letters[target]}, which holds {100 * share:.0f}% of that speech")
        elif target is not None:
            # Found, but in a label that keeps another decision: its speech is that label's now
            then = "its own is dropped" if _named(entry, name_of, removed) is None else "name it again"
            if lost:
                dropped = f"its refusal of {_refusals([keeps['person']], name_of)} is dropped"
                then = f"{then}; {dropped}" if _rank(entry, removed) else dropped
            told.append(f"the speaker {_described(entry, name_of, removed)} on an earlier diarization is now in "
                        f"{letters[target]} with the speaker {_described(labels[target], name_of, removed)}, whose "
                        f"decision {letters[target]} keeps: {then}")
        elif (named := _named(entry, name_of, removed)) is not None:
            told.append(f"{named}'s speaker of an earlier diarization is no longer found: name it again")
        else:
            told.append(f"the speaker {_described(entry, name_of, removed)} on an earlier diarization is no longer "
                        "found: its decision is dropped")
    tombstones = []
    for t in s["removed"]:
        target, share = _holder(t["turns"], exclusive)
        if target is not None and share >= CARRY_SHARE:
            tombstones.append({**t, "label": target, "turns": exclusive[target]})
            told.append(f"the speaker of a removed voice on an earlier diarization is now {letters[target]}, which "
                        f"holds {100 * share:.0f}% of that speech")
        else:
            told.append("the speaker of a removed voice on an earlier diarization is no longer found")
    order = {label: k for k, label in enumerate(letters)}
    return {**data, "format": FORMAT, "speakers": {
        "turns_sha256": turns_sha256, "labels": dict(sorted(labels.items(), key=lambda kv: order[kv[0]])),
        "removed": tombstones}}, told


def _with(data: dict | None, turns_sha256: str, label: str, entry: dict | None) -> dict:
    """`data` about the diarization `turns_sha256`, with `label`'s entry replaced by `entry`, or removed for None."""
    s = _speakers(data)
    labels = {k: v for k, v in s["labels"].items() if k != label}
    if entry is not None:
        labels[label] = entry
    return {**(data or {}), "format": FORMAT, "speakers": {"turns_sha256": turns_sha256, "labels": labels,
                                                           "removed": s["removed"]}}


def _entry(decision: dict, refused: list[str], turns: list[list[int]]) -> dict:
    return {**decision, **({"not": refused} if refused else {}), "turns": turns}


def decided(data: dict | None, turns_sha256: str, label: str, turns: list[list[int]], person: str | None = None,
            name: str | None = None, unnamed: bool = False) -> dict:
    """`data` with `label` decided: the person `person` (whose name is `name`), the free name `name`, or unnamed. Its
    refusals stay, but `person`."""
    refused = [i for i in _speakers(data)["labels"].get(label, {}).get("not", []) if i != person]
    decision = ({"person": person, "name": name} if person is not None else {"name": name} if name is not None
                else {"unnamed": True} if unnamed else {})
    return _with(data, turns_sha256, label, _entry(decision, refused, turns))


def refused(data: dict | None, turns_sha256: str, label: str, turns: list[list[int]], person: str,
            name: str) -> dict:
    """`data` where the person `person`, named `name`, is never proposed for `label`; a decision that was that person
    (or a free name that is `name`) is cleared."""
    entry = _speakers(data)["labels"].get(label, {})
    was = entry.get("person") == person or ("person" not in entry and "name" in entry
                                            and library.key(entry["name"]) == library.key(name))
    decision = {k: entry[k] for k in ("person", "name", "unnamed") if k in entry and not was}
    return _with(data, turns_sha256, label, _entry(decision, list(dict.fromkeys([*entry.get("not", []), person])),
                                                   turns))


def automatic(data: dict | None, turns_sha256: str, label: str, turns: list[list[int]]) -> dict:
    """`data` without the user's decision on `label`; its refusals stay."""
    refusals = _speakers(data)["labels"].get(label, {}).get("not", [])
    return _with(data, turns_sha256, label, _entry({}, refusals, turns) if refusals else None)
