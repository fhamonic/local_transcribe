"""Naming: which speakers of a project are which people of the voice library, by their voiceprints, and what to ask
about the others (PLAN.md 5.3). The user's decisions come first. Pure Python, on lists of floats: naming needs
nothing of the voices extra."""
import math
from dataclasses import dataclass

from local_transcribe import settings

YOU, VOICE = "you", "voice"  # who named a label


@dataclass(frozen=True)
class Label:
    """A speaker of the project as naming sees it."""
    label: str
    shown: str  # its name while it is not named: speakers.name with its letter
    vector: list[float] | None  # its voiceprint; None for little speech, or none read
    seconds: float  # the speech of the pieces its voiceprint was made from
    turns: list[list[int]]  # its overlapping turns, [start ms, end ms]


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    reference: list[float] | None  # None: no sample under this version's recipe, so never a candidate


@dataclass(frozen=True)
class Decision:
    """The user's decision on a label (edits.json): a person, a free name or unnamed, and the people it is not."""
    person: str | None = None  # a person's id
    name: str | None = None  # a free name; with `person`, the person's name when the decision was written
    unnamed: bool = False
    refused: tuple[str, ...] = ()  # ids never proposed for it
    removed: tuple[str, ...] = ()  # ids of its tombstones: never proposed either


@dataclass(frozen=True)
class Ask:
    """A question on a label: "is this X?", "X or Y?", or with `too` "is this X too?" when X already names another
    label, `twin_label`, `twin` then being the cosine with it (None when no label of X has a voiceprint)."""
    people: list[str]
    names: list[str]
    scores: list[float]
    too: bool = False
    twin: float | None = None
    twin_label: str | None = None


@dataclass(frozen=True)
class Outcome:
    name: str  # the display name
    person: str | None
    by: str | None  # YOU, VOICE or None
    score: float | None  # the best cosine against the candidates; None when not compared
    ask: Ask | None
    unknown: bool = False  # the person's id is not in the library: `name` is the one edits.json keeps (E1)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm > 0 else 0.0


def _joined(turns: list[list[int]]) -> list[list[int]]:
    """Turns joined where they overlap or touch, in order."""
    out = []
    for a, b in sorted(turns):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        elif a < b:
            out.append([a, b])
    return out


def overlap_ms(a: list[list[int]], b: list[list[int]]) -> int:
    """The time two sets of turns share, each counted once where its own turns overlap."""
    a, b = _joined(a), _joined(b)
    shared, i, j = 0, 0, 0
    while i < len(a) and j < len(b):
        shared += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return shared


def overlap_share(a: list[list[int]], b: list[list[int]]) -> float:
    """The share of the shorter of two labels' time that the other's turns overlap."""
    shorter = min(sum(e - s for s, e in _joined(a)), sum(e - s for s, e in _joined(b)))
    return overlap_ms(a, b) / shorter if shorter > 0 else 0.0


def decide(labels: list[Label], people: list[Person], decisions: dict[str, Decision],
           limits: settings.Voices) -> dict[str, Outcome]:
    """Each label's outcome, in the order of `labels` (the letters'): PLAN.md 5.3.

    1. A label with the user's decision (a person, a free name, unnamed) keeps it; its person counts as assigned.
    2. Any other label with a vector is compared with the people that have a reference, but those it is not and those
       of its tombstones: `best` and `second` (0 with one candidate). It passes for its best person when best is
       name_min_score or more, best - second name_min_lead or more, and its pieces last name_min_speech_ms or more.
    3. A person not yet assigned goes to the passing label with the highest score (then the most speech, then the first
       label): one label per person by voice, the one-to-one assignment that maximises the summed cosine.
    4. Another passing label whose person is assigned is named that person too when its cosine with that person's
       label (the highest, when several) is twin_min_score or more and their turns overlap at most
       twin_max_overlap_share of the shorter one's time; else it is asked "is this X too?".
    5. A label that does not pass is asked "is this X?" when best is ask_min_score or more; "X or Y?" when second is
       too and the lead is under name_min_lead.
    6. Any other label, and a label without a vector, stays unnamed."""
    known = {p.id: p for p in people}
    candidates = [p for p in people if p.reference is not None]
    order = {lab.label: k for k, lab in enumerate(labels)}
    out: dict[str, Outcome] = {}
    assigned: dict[str, list[Label]] = {}  # person id: its labels, the user's and step 3's
    for lab in labels:
        d = decisions.get(lab.label)
        if d is None:
            continue
        if d.person is not None:
            person = known.get(d.person)
            out[lab.label] = Outcome(person.name if person else (d.name or lab.shown), d.person, YOU, None, None,
                                     unknown=person is None)
            assigned.setdefault(d.person, []).append(lab)
        elif d.name is not None:
            out[lab.label] = Outcome(d.name, None, YOU, None, None)
        elif d.unnamed:
            out[lab.label] = Outcome(lab.shown, None, YOU, None, None)
    ranked: dict[str, list[tuple[float, Person]]] = {}
    for lab in labels:
        if lab.label in out or lab.vector is None:
            continue
        d = decisions.get(lab.label, Decision())
        excluded = set(d.refused) | set(d.removed)
        scores = [(cosine(lab.vector, p.reference), p) for p in candidates if p.id not in excluded]
        ranked[lab.label] = sorted(scores, key=lambda s: -s[0])  # stable: equal scores keep the library's order

    def best(label: str) -> tuple[float | None, float]:
        r = ranked.get(label) or []
        return (r[0][0] if r else None), (r[1][0] if len(r) > 1 else 0.0)

    by_label = {lab.label: lab for lab in labels}
    passing = {}
    for label, r in ranked.items():
        top, second = best(label)
        if (top is not None and top >= limits.name_min_score and top - second >= limits.name_min_lead
                and round(by_label[label].seconds * 1000) >= limits.name_min_speech_ms):
            passing[label] = r[0][1]
    for person in {p.id: p for p in passing.values()}.values():  # each person once, in the order first met
        if person.id in assigned:
            continue
        winner = max((label for label, p in passing.items() if p.id == person.id),
                     key=lambda label: (best(label)[0], by_label[label].seconds, -order[label]))
        out[winner] = Outcome(person.name, person.id, VOICE, best(winner)[0], None)
        assigned[person.id] = [by_label[winner]]
    for label, person in passing.items():
        if label in out:
            continue
        lab, score = by_label[label], best(label)[0]
        twins = [(cosine(lab.vector, other.vector), other) for other in assigned[person.id] if other.vector is not None]
        twin, other = max(twins, key=lambda t: t[0]) if twins else (None, None)
        if (twin is not None and twin >= limits.twin_min_score
                and overlap_share(lab.turns, other.turns) <= limits.twin_max_overlap_share):
            out[label] = Outcome(person.name, person.id, VOICE, score, None)
        else:
            out[label] = Outcome(lab.shown, None, None, score, Ask([person.id], [person.name], [score], too=True,
                                                                  twin=twin, twin_label=other and other.label))
    for lab in labels:
        if lab.label in out:
            continue
        top, second = best(lab.label)
        ask = None
        if top is not None and top >= limits.ask_min_score:
            r = ranked[lab.label]
            n = 2 if len(r) > 1 and second >= limits.ask_min_score and top - second < limits.name_min_lead else 1
            ask = Ask([p.id for _, p in r[:n]], [p.name for _, p in r[:n]], [s for s, _ in r[:n]])
        out[lab.label] = Outcome(lab.shown, None, None, top, ask)
    return {lab.label: out[lab.label] for lab in labels}
