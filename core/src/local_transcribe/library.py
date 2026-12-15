"""The voice library (PLAN.md 5.5), in paths.voices_dir(): one file per person, <id>.json, with the voiceprints of the
samples of their voice; removed.json, the ids of the people removed (written by `voices remove`), never shown or
proposed again. It is the only place voiceprints are kept. Read without its lock, since every file is replaced whole;
written under it. Pure Python: reading the library and naming with it need nothing of the voices extra. Voiceprints are
biometric: the folder and its files are the user's alone."""
import contextlib
import datetime
import json
import math
import os
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from local_transcribe import fileio, models, naming, paths, voiceprint

FORMAT = 1
REMOVED, LOCK = "removed.json", "voices.lock"
MAX_NAME = 60  # characters
CONSENT = "a voiceprint is biometric data: register someone's voice only with their agreement"
PROJECT_SPEAKER, FILE_RANGES = "project-speaker", "file-ranges"  # the kinds of a sample's source
_PERSON = re.compile(r"[0-9a-f]{32}\.json")
NOT_A_PERSONS = "is not named as a person's file is (32 hexadecimal digits, then .json)"


class Refused(ValueError):
    """What a library command cannot do, and why; nothing was written. For samples added together (add_all()),
    `reasons` holds why each one refused is, by its place among them."""

    def __init__(self, message: str, reasons: dict[int, str] | None = None):
        super().__init__(message)
        self.reasons = reasons or {}


def key(name: str) -> str:
    """What makes two names one: the same text once NFC-normalised and case-folded."""
    return unicodedata.normalize("NFC", name).casefold()


def name_error(name: str) -> str | None:
    """What is wrong with a person's name (NFC-normalised first), or None: the rules of speakers.name, without its
    {letter}, and at most MAX_NAME characters."""
    name = unicodedata.normalize("NFC", name)
    if not name:
        return "a name may not be empty"
    # A byte of the command line that is not UTF-8 reaches Python as a lone surrogate, which no file can be written with
    if any(unicodedata.category(ch) == "Cs" for ch in name):
        return "a name must be valid UTF-8 text"
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") for ch in name):
        return "no line break, control or format character may be in a name"
    if name[0].isspace() or name[-1].isspace():
        return "a name may not start or end with a space"
    if len(name) > MAX_NAME:
        return f"a name has {MAX_NAME} characters at most, this one has {len(name)}"
    return None


def checked_name(name: str) -> str:
    """`name`, NFC-normalised; raises Refused when name_error() finds it wrong."""
    error = name_error(name)
    if error is not None:
        raise Refused(f"{json.dumps(name, ensure_ascii=False)}: {error}")
    return unicodedata.normalize("NFC", name)


def _a_vector(vector) -> bool:
    return (isinstance(vector, list) and len(vector) == voiceprint.DIM
            and all(type(x) in (int, float) and math.isfinite(x) for x in vector))


def usable(sample) -> bool:
    """Whether a sample can be compared with this version's voiceprints: made under its recipe, with a whole vector."""
    return isinstance(sample, dict) and sample.get("model") == voiceprint.RECIPE and _a_vector(sample.get("vector"))


def reference(samples: list[dict]) -> list[float] | None:
    """A person's reference for this version's recipe: per recording, unit(mean(unit(samples))); then the unit mean of
    those, each recording weighing the same. None without a usable() sample."""
    by_recording = {}
    for s in samples:
        if usable(s):
            by_recording.setdefault(str(s.get("recording")), []).append(s["vector"])
    per = [v for v in (voiceprint.vector_of(vectors) for vectors in by_recording.values()) if v is not None]
    return voiceprint.vector_of(per) if per else None


@dataclass(frozen=True)
class Person:
    id: str
    name: str
    created: str
    samples: list[dict] = field(default_factory=list)  # as the file holds them

    def reference(self) -> list[float] | None:
        return reference(self.samples)

    def content(self) -> dict:
        return {"format": FORMAT, "id": self.id, "name": self.name, "created": self.created, "samples": self.samples}


@dataclass(frozen=True)
class Library:
    folder: Path
    people: list[Person]  # by name, case ignored; but the removed
    removed: frozenset[str]  # the ids of removed.json
    unreadable: list[str]  # the files left out: not a person's, not readable, or of a name not allowed or another's
    reasons: dict[str, str] = field(default_factory=dict)  # why a file of unreadable is left out; none: unread
    misnamed: dict[str, str] = field(default_factory=dict)  # the name read in each person's file of a name not allowed

    def why(self, name: str) -> str:
        """Why the file `name` of unreadable is left out, for a message."""
        return self.reasons.get(name, "cannot be read")

    def may_hold(self, name: str | None = None, person: str | None = None) -> list[str]:
        """The files of unreadable the person named `name`, or of the id `person`, may be in: a person's file that
        cannot be read, which may be anyone's; `person`'s own file; one whose name, not allowed, is `name` once the
        spaces at its ends are taken out (case ignored). Never one of another person's name: it is theirs."""
        return [n for n in self.unreadable if _PERSON.fullmatch(n) and (
            n not in self.reasons or n == f"{person}.json"
            or name is not None and n in self.misnamed and key(self.misnamed[n].strip()) == key(name))]

    def find(self, name: str) -> Person | None:
        """The person named `name`, case ignored (after NFC)."""
        return next((p for p in self.people if key(p.name) == key(name)), None)

    def get(self, person_id: str) -> Person | None:
        return next((p for p in self.people if p.id == person_id), None)

    def candidates(self) -> list[naming.Person]:
        """The people as naming takes them, each with its reference (None: never a candidate)."""
        return [naming.Person(p.id, p.name, p.reference()) for p in self.people]

    def voiceprints(self, recording: str, turns_sha256: str, min_speech_ms: int) -> dict[str, dict]:
        """{label: its sample} for a project's speakers whose voiceprint is a sample here and is the one this version
        would make of them: of the recording whose PCM has the sha256 `recording`, of the label and the turns
        (`turns_sha256`) its source names, made under this version's recipe and rules for the pieces, from
        `min_speech_ms` of pieces or more."""
        found = {}
        for person in self.people:
            for s in person.samples:
                source = s.get("source")
                if (usable(s) and s.get("rules") == voiceprint.RULES and s.get("recording") == recording
                        and isinstance(source, dict) and source.get("kind") == PROJECT_SPEAKER
                        and source.get("turns_sha256") == turns_sha256 and isinstance(source.get("label"), str)
                        and type(s.get("seconds")) in (int, float) and round(s["seconds"] * 1000) >= min_speech_ms):
                    found.setdefault(source["label"], s)
        return found


def _person(path: Path) -> Person | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(data, dict) or data.get("format") != FORMAT or data.get("id") != path.stem
            or not isinstance(data.get("name"), str) or not isinstance(data.get("samples"), list)
            or not all(isinstance(s, dict) for s in data["samples"])):
        return None
    return Person(data["id"], data["name"], str(data.get("created", "")), data["samples"])


def _removed(folder: Path) -> frozenset[str] | None:
    """The ids of removed.json; None when it cannot be read; empty when there is none."""
    try:
        data = json.loads((folder / REMOVED).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return frozenset()
    except (OSError, ValueError):
        return None
    entries = data.get("removed") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not all(isinstance(e, dict) and isinstance(e.get("id"), str) for e in entries):
        return None
    return frozenset(e["id"] for e in entries)


def read(folder: Path | None = None) -> Library:
    """The library in `folder` (voices_dir() by default), without its lock; empty, and nothing created, when there is
    no folder. A person's file whose name is not allowed, or is another person's (case ignored), is left out as one
    that cannot be read is: of the people of one name, the first made (then by id) is kept."""
    folder = paths.voices_dir() if folder is None else folder
    if not folder.is_dir():
        return Library(folder, [], frozenset(), [])
    removed, left_out, reasons, misnamed, people = _removed(folder), [], {}, {}, []
    for path in sorted(folder.glob("*.json")):
        if path.name == REMOVED:
            continue
        if not _PERSON.fullmatch(path.name):
            reasons[path.name] = NOT_A_PERSONS
            continue
        person = _person(path)
        if person is None:
            left_out.append(path.name)
        elif person.id in (removed or ()):
            continue
        elif (error := name_error(person.name)) is not None:
            reasons[path.name], misnamed[path.name] = f"has a name that is not allowed ({error})", person.name
        else:
            people.append(person)
    kept = {}
    for person in sorted(people, key=lambda p: (p.created, p.id)):
        first = kept.setdefault(key(person.name), person)
        if first is not person:
            reasons[f"{person.id}.json"] = f"has the name of another person, {first.name} of {first.id}.json"
    unreadable = ([] if removed is not None else [REMOVED]) + sorted(left_out + list(reasons))
    return Library(folder, sorted(kept.values(), key=lambda p: (key(p.name), p.id)), removed or frozenset(),
                   unreadable, reasons, misnamed)


def find(name: str, folder: Path | None = None) -> str | None:
    """The name of the person named `name`, case ignored (after NFC), as the library in `folder` (voices_dir() by
    default) holds it; None when there is no such person. The name alone: never a sample."""
    person = read(folder).find(name)
    return None if person is None else person.name


def _private(folder: Path) -> None:
    """Makes `folder` and those above it; on POSIX, whatever the umask, `folder` is the user's alone (0700)."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir(mode=0o700, exist_ok=True)  # the mode is masked by the umask, and left alone for a folder there
    if os.name == "posix" and folder.stat().st_mode & 0o077:
        with contextlib.suppress(OSError):  # a file system without modes
            folder.chmod(0o700)


@contextlib.contextmanager
def locked(folder: Path | None = None, on_wait=None):
    """Holds the library's lock, made with its folder when there is none. Not re-entrant: a second lock taken by the
    same process waits forever."""
    folder = paths.voices_dir() if folder is None else folder
    _private(folder)
    with models.locked(folder / LOCK, on_wait=on_wait):
        yield folder


def _write(path: Path, text: str) -> None:
    fileio.write_text(path, text)
    if os.name == "posix":
        with contextlib.suppress(OSError):
            path.chmod(0o600)


def _write_person(folder: Path, person: Person) -> None:
    _write(folder / f"{person.id}.json", json.dumps(person.content(), ensure_ascii=False))


def today() -> str:
    return datetime.date.today().isoformat()


def sample(vector: list[float], seconds: float, pieces: int, recording: str, source: dict) -> dict:
    """A sample as a person's file holds it: `vector` made under this version's recipe and rules for the pieces, from
    `pieces` pieces lasting `seconds` in all, of the audio whose PCM has the sha256 `recording`; `source`, where it
    comes from."""
    return {"id": secrets.token_hex(8), "model": voiceprint.RECIPE, "rules": voiceprint.RULES,
            "vector": [round(x, 7) for x in vector], "seconds": seconds, "pieces": pieces, "added": today(),
            "recording": recording, "source": source}


def _same_source(a: dict, b: dict) -> bool:
    sa, sb = a.get("source"), b.get("source")
    if a.get("recording") != b.get("recording") or not isinstance(sa, dict) or not isinstance(sb, dict):
        return False
    if sa.get("kind") != sb.get("kind"):
        return False
    if sa.get("kind") == PROJECT_SPEAKER:
        return (sa.get("label"), sa.get("turns_sha256")) == (sb.get("label"), sb.get("turns_sha256"))
    return sa.get("ranges_ms") == sb.get("ranges_ms")


def to_correct(library: Library, left_out: list[str]) -> str:
    """The files `left_out` of `library`, each with why, and what to do with them, for a refusal."""
    them = "it" if len(left_out) == 1 else "them"
    return (f"{'; '.join(f'{n} {library.why(n)}' for n in left_out)}. Correct {them}, or move {them} out of "
            f"{library.folder}, then run again")


def holder(library: Library, new: dict) -> Person | None:
    """The person who has a sample of the same recording and label (and turns), or of the same ranges, as `new`."""
    return next((p for p in library.people if any(_same_source(s, new) for s in p.samples)), None)


@dataclass(frozen=True)
class Added:
    person: Person
    created: bool
    score: float | None  # the sample's cosine with the person's reference before it; None for none


def add(name: str, new: dict, same_person: bool, min_score: float, folder: Path | None = None,
        on_wait=None) -> Added:
    """Adds the sample `new` to the person named `name`, made when there is none: add_all() of that one sample."""
    return add_all([(name, new)], same_person, min_score, folder, on_wait)[0]


def add_all(samples: list[tuple[str, dict]], same_person: bool, min_score: float, folder: Path | None = None,
            on_wait=None, write: bool = True) -> list[Added]:
    """Adds each sample `new` of `samples`, (name, new) pairs, to the person named `name`, made when there is none, in
    order and as one change: each is checked against the library as the samples before it leave it, and when one is
    refused nothing is written, and Refused gives every reason. Refused when `name` is not a name a person may have,
    when a person already has that sample, when `name` is a person whose reference the sample scores under
    `min_score` against (E3), unless `same_person`, or when `name` would be a new person while a file they may be in
    is left out (Library.may_hold()). With `write` False, only the checks are made, without the lock."""
    reasons, names = {}, []
    # Before the lock, which makes the library's folder: a name refused creates no library
    for k, (name, _) in enumerate(samples):
        try:
            names.append(checked_name(name))
        except Refused as e:
            reasons[k] = str(e)
    if reasons:
        raise _refused(reasons)
    folder = paths.voices_dir() if folder is None else folder
    with locked(folder, on_wait) if write else contextlib.nullcontext():
        library = read(folder)
        changed, added = {}, []  # changed: by id, each person as the samples so far leave them
        for k, ((_, new), name) in enumerate(zip(samples, names)):
            other = next((p for p in [*changed.values(), *library.people] if any(_same_source(s, new)
                                                                                 for s in p.samples)), None)
            if other is not None:
                reasons[k] = f"this voice is already a sample of {other.name}"
                continue
            found = library.find(name)
            person = changed.get(found.id, found) if found is not None else next(
                (p for p in changed.values() if key(p.name) == key(name)), None)
            score, created = None, person is None
            if created:
                left_out = library.may_hold(name)
                if left_out:
                    what = "a file that may be a person's" if len(left_out) == 1 else "files that may be people's"
                    reasons[k] = (f"{name} would be new in the voice library, which leaves out {what}: "
                                  f"{to_correct(library, left_out)}")
                    continue
                person = Person(secrets.token_hex(16), name, today())
            elif (ref := person.reference()) is not None and usable(new):
                score = naming.cosine(new["vector"], ref)
                if score < min_score and not same_person:
                    reasons[k] = (f"this voice scores {_under(score, min_score)} against {person.name}'s, under voices."
                                  f"same_person_min_score = {min_score}: it may be another person's. If it is "
                                  f"{person.name}'s, add --same-person; if it is someone else's, give another name")
                    continue
            person = Person(person.id, person.name, person.created, [*person.samples, new])
            changed[person.id] = person
            added.append(Added(person, created, score))
        if reasons:
            raise _refused(reasons)
        if write:
            for person in changed.values():
                _write_person(folder, person)
    return added


def _refused(reasons: dict[int, str]) -> Refused:
    return Refused("; ".join(reasons[k] for k in sorted(reasons)), reasons)


def rename(old: str, new: str, folder: Path | None = None, on_wait=None) -> tuple[Person, Person]:
    """Renames the person `old` to `new`: (before, after). Refused when there is no such person, or `new` is another
    person's name."""
    folder = paths.voices_dir() if folder is None else folder
    if not folder.is_dir():  # no one to rename; and the lock would make the folder
        raise Refused(f"{old} is not in the voice library")
    with locked(folder, on_wait) as folder:
        library = read(folder)
        person = library.find(old)
        if person is None:
            raise Refused(f"{old} is not in the voice library")
        name = checked_name(new)
        other = library.find(name)
        if other is not None and other.id != person.id:
            raise Refused(f"{other.name} is in the voice library already: give another name")
        renamed = Person(person.id, name, person.created, person.samples)
        if renamed != person:
            _write_person(folder, renamed)
    return person, renamed


def _removed_entries(folder: Path) -> list[dict] | None:
    """removed.json's entries, as written; [] when there is none, None when it cannot be read."""
    try:
        data = json.loads((folder / REMOVED).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return None
    return data["removed"] if _removed(folder) is not None else None


def remove(name: str, folder: Path | None = None, on_wait=None) -> Person:
    """Removes the person named `name`: their id goes into removed.json (with the date, never the name), then their
    file, with every sample of their voice, is deleted; so is the file of anyone removed before whose deletion was
    stopped. Refused when there is no such person, or removed.json cannot be read, which would lose earlier removals."""
    folder = paths.voices_dir() if folder is None else folder
    if not folder.is_dir():  # no one to remove; and the lock would make the folder
        raise Refused(f"{name} is not in the voice library")
    with locked(folder, on_wait) as folder:
        library = read(folder)
        person = library.find(name)
        if person is None:
            raise Refused(f"{name} is not in the voice library")
        entries = _removed_entries(folder)
        if entries is None:
            raise Refused(f"{folder / REMOVED} cannot be read: correct it, or move it out of {folder}, then run again")
        entries = [*entries, {"id": person.id, "date": today()}]
        _write(folder / REMOVED, json.dumps({"format": FORMAT, "removed": entries}, ensure_ascii=False, indent=1))
        for entry in entries:
            if _PERSON.fullmatch(f"{entry['id']}.json"):
                (folder / f"{entry['id']}.json").unlink(missing_ok=True)
    return person


def clock(ms: int) -> str:
    s = ms // 1000
    return (f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}") + (
        f".{ms % 1000:03d}" if ms % 1000 else "")


def described(source) -> str:
    """Where a sample comes from, for a message."""
    if not isinstance(source, dict):
        return "unknown source"
    if source.get("kind") == PROJECT_SPEAKER:
        return f"{source.get('label')} of {source.get('folder')}"
    ranges = source.get("ranges_ms") if isinstance(source.get("ranges_ms"), list) else []
    return f"{source.get('file')} {', '.join(f'{clock(a)}-{clock(b)}' for a, b in ranges)}"


def _under(score: float, limit: float) -> str:
    """`score`, which is under `limit`, for a message beside it: with 2 decimals, or more when 2 would round it up to
    `limit` (0.5996 under 0.6)."""
    for decimals in range(2, 17):
        shown = f"{score:.{decimals}f}"
        if float(shown) < limit:
            return shown
    return repr(score)


def _counted(n: int, what: str) -> str:
    return f"{n} {what}" if n == 1 else f"{n} {what}s"


@dataclass(frozen=True)
class Outlier:
    """A sample that scores under the least score against the reference of the person's other samples (E3)."""
    sample: str | None  # its id
    score: float
    source: str  # where it comes from, as described() says it


@dataclass(frozen=True)
class Summary:
    """A person of the library as `voices list` shows them."""
    id: str
    name: str
    samples: int
    recordings: int
    speech: float  # seconds, all their samples together
    other_model: int  # the samples of another recipe, never compared
    outliers: list[Outlier]


def summary(library: Library, min_score: float) -> list[Summary]:
    """Each person of `library`: their samples, from how many recordings, their speech, the samples of another recipe,
    and the samples that score under `min_score` against the reference of the person's others (E3's outliers). Counts,
    ids, scores and words only: never a voiceprint."""
    found = []
    for p in library.people:
        current = [s for s in p.samples if usable(s)]
        outliers = []
        for s in current:
            others = reference([x for x in current if x is not s])
            if others is not None and (score := naming.cosine(s["vector"], others)) < min_score:
                outliers.append(Outlier(s.get("id"), score, described(s.get("source"))))
        found.append(Summary(p.id, p.name, len(p.samples), len({str(s.get("recording")) for s in p.samples}),
                             sum(s["seconds"] for s in p.samples if type(s.get("seconds")) in (int, float)),
                             len(p.samples) - len(current), outliers))
    return found


def listing(library: Library, min_score: float) -> list[str]:
    """`voices list`: a line per person, with their samples, recordings and speech; and what to look at: samples of
    another recipe, never compared, and samples that score under `min_score` against the reference of the person's
    others (E3's outliers), each on a line of its own."""
    if not library.people:
        return ["the voice library is empty"]
    lines = []
    for p in summary(library, min_score):
        line = (f"{p.name}: {_counted(p.samples, 'sample')} from {_counted(p.recordings, 'recording')}, "
                f"{p.speech:.1f} s of speech")
        if p.other_model:
            line += f"; {p.other_model} of another model, never compared"
        if p.other_model == p.samples:
            line += "; never named by voice: no sample of this version's model"
        lines.append(line)
        for o in p.outliers:
            lines.append(f"  sample {o.sample} scores {_under(o.score, min_score)} against {p.name}'s others, "
                         f"under voices.same_person_min_score = {min_score}: perhaps another person's voice "
                         f"({o.source})")
    return lines
