"""The voice library: its folder, the person files and the reference made per recording, adding a sample (E3, the
duplicates) and samples together (all or nothing), renaming, removing, the names allowed, removed.json, the samples that stand
for a project's speakers, `voices list`'s lines and the lock."""
import dataclasses
import json
import math
import os
import re
import stat
import threading
from pathlib import Path

import pytest

from local_transcribe import cli, library, models, naming, paths, voiceprint
from local_transcribe.library import Refused

DIM = voiceprint.DIM


def vector(parts: dict[int, float]) -> list[float]:
    v = [0.0] * DIM
    for axis, value in parts.items():
        v[axis] = value
    return v


def speaker(label: str = "speaker_1", recording: str = "r1", turns: str = "t1") -> dict:
    return {"kind": library.PROJECT_SPEAKER, "project_id": "c" * 32, "folder": "/projects/talk.mp3.transcript",
            "file": "/videos/talk.mp3", "label": label, "turns_sha256": turns}


def sample(parts: dict[int, float], recording: str = "r1", label: str = "speaker_1", turns: str = "t1",
           seconds: float = 30.0) -> dict:
    return library.sample(vector(parts), seconds, 3, recording, speaker(label, recording, turns))


@pytest.fixture
def voices(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("LT_VOICES_DIR", raising=False)
    return tmp_path / "data/voices"


def test_the_library_is_in_the_data_folder_unless_lt_voices_dir_says(voices, tmp_path, monkeypatch):
    assert paths.voices_dir() == voices
    monkeypatch.setenv("LT_VOICES_DIR", str(tmp_path / "elsewhere"))
    assert paths.voices_dir() == tmp_path / "elsewhere"


def test_reading_no_library_creates_nothing(voices):
    found = library.read()
    assert (found.people, found.removed, found.unreadable) == ([], frozenset(), [])
    assert not voices.parent.exists()
    # Nor does a refusal: renaming someone of no library
    with pytest.raises(Refused, match="^Trellum is not in the voice library$"):
        library.rename("Trellum", "Grozzik")
    assert not voices.parent.exists()


def test_a_sample_creates_its_person_in_a_file_of_the_users_alone(voices, monkeypatch):
    monkeypatch.setattr(library, "today", lambda: "2026-12-10")  # a run across midnight would see two dates
    new = sample({0: 0.123456789})
    added = library.add("Zorblat", new, same_person=False, min_score=0.6)
    assert added.created and added.score is None and added.person.name == "Zorblat"
    path = voices / f"{added.person.id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"format": 1, "id": added.person.id, "name": "Zorblat", "created": "2026-12-10",
                    "samples": [new]}
    assert set(data["samples"][0]) == {"id", "model", "rules", "vector", "seconds", "pieces", "added", "recording",
                                       "source"}
    assert len(new["id"]) == 16 and (new["model"], new["rules"]) == (voiceprint.RECIPE, voiceprint.RULES)
    assert new["vector"][0] == 0.1234568
    assert len(added.person.id) == 32 and int(added.person.id, 16) >= 0
    assert sorted(p.name for p in voices.iterdir()) == [path.name, "voices.lock"]
    if os.name == "posix":
        assert stat.S_IMODE(voices.stat().st_mode) == 0o700 and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert library.read().people == [added.person]
    if os.name == "posix":  # opened to others by hand: the next write makes it the user's alone again
        voices.chmod(0o755)
        library.add("Quibbix", sample({1: 1.0}, "r2"), same_person=False, min_score=0.6)
        assert stat.S_IMODE(voices.stat().st_mode) == 0o700


def test_a_reference_is_the_unit_mean_of_each_recordings_unit_mean_and_ignores_other_recipes():
    # Two samples of one recording, one of another: each recording weighs half
    samples = [sample({0: 2.0}, "r1"), sample({1: 1.0}, "r1"), sample({2: 3.0}, "r2"),
               {**sample({3: 1.0}, "r3"), "model": "another/recipe"}]
    first = [1 / math.sqrt(2), 1 / math.sqrt(2)]  # unit(mean(unit(e0), unit(e1)))
    expected = [first[0] / 2, first[1] / 2, 0.5]
    norm = math.sqrt(sum(x * x for x in expected))
    assert library.reference(samples)[:4] == pytest.approx([x / norm for x in expected] + [0.0])
    assert library.reference(samples[3:]) is None and library.reference([]) is None
    # A broken vector is no sample: of another length, or with a number that is not finite
    assert library.reference([{**samples[0], "vector": [float("nan")] * DIM}]) is None
    assert library.usable(samples[0]) and not library.usable({**samples[0], "vector": samples[0]["vector"][:-1]})
    assert not library.usable({**samples[0], "vector": [float("inf")] + samples[0]["vector"][1:]})


def test_a_sample_added_to_a_person_must_score_their_reference_unless_said_to_be_theirs(voices):
    library.add("Zorblat", sample({0: 1.0}, "r1"), same_person=False, min_score=0.6)
    # 0.8 against Zorblat's reference: taken, the score said
    added = library.add("zorblat", sample({0: 0.8, 1: 0.6}, "r2"), same_person=False, min_score=0.6)
    assert not added.created and added.score == pytest.approx(0.8) and len(added.person.samples) == 2
    reference = library.read().people[0].reference()
    low = {0: 0.3, 2: math.sqrt(1 - 0.09)}
    score = naming.cosine(vector(low), reference)
    before = sorted((p.name, p.read_bytes()) for p in voices.iterdir())
    with pytest.raises(Refused) as e:
        library.add("Zorblat", sample(low, "r3"), same_person=False, min_score=0.6)
    assert str(e.value) == (f"this voice scores {score:.2f} against Zorblat's, under voices.same_person_min_score = "
                            "0.6: it may be another person's. If it is Zorblat's, add --same-person; if it is someone "
                            "else's, give another name")
    assert sorted((p.name, p.read_bytes()) for p in voices.iterdir()) == before
    added = library.add("Zorblat", sample(low, "r3"), same_person=True, min_score=0.6)
    assert added.score == pytest.approx(score) and len(added.person.samples) == 3
    # At the score exactly: taken
    again = sample(low, "r4")
    exact = naming.cosine(again["vector"], library.read().people[0].reference())
    assert library.add("Zorblat", again, same_person=False, min_score=exact).score == exact


def test_the_same_recording_label_and_turns_again_is_refused_for_anyone(voices):
    library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6)
    for name in ("Zorblat", "Quibbix"):
        with pytest.raises(Refused, match="^this voice is already a sample of Zorblat$"):
            library.add(name, sample({0: 1.0}), same_person=True, min_score=0.6)
    # Another label, other turns or another recording are other samples
    for other in (sample({0: 1.0}, label="speaker_2"), sample({0: 1.0}, turns="t2"), sample({0: 1.0}, "r2")):
        library.add("Zorblat", other, same_person=False, min_score=0.6)
    ranges = {"kind": library.FILE_RANGES, "file": "/v.mp3", "bytes": 3, "ranges_ms": [[0, 5000]]}
    library.add("Zorblat", library.sample(vector({0: 1.0}), 5.0, 1, "r1", ranges), same_person=False, min_score=0.6)
    with pytest.raises(Refused, match="already a sample of Zorblat"):
        library.add("Zorblat", library.sample(vector({0: 1.0}), 5.0, 1, "r1", ranges), same_person=False,
                    min_score=0.6)
    # Other ranges of that recording are another sample
    library.add("Zorblat", library.sample(vector({0: 1.0}), 5.0, 1, "r1", {**ranges, "ranges_ms": [[6000, 11000]]}),
                same_person=False, min_score=0.6)
    assert len(library.read().people[0].samples) == 6


@pytest.mark.parametrize("name, error", [
    ("", "a name may not be empty"),
    ("Zor\nblat", "no line break, control or format character may be in a name"),
    ("Zor\u2029blat", "no line break, control or format character may be in a name"),
    ("Zor\u200bblat", "no line break, control or format character may be in a name"),
    ("Zor\u2028blat", "no line break, control or format character may be in a name"),
    (" Zorblat", "a name may not start or end with a space"),
    ("Zorblat\u00a0", "a name may not start or end with a space"),
    ("Z" * 61, "a name has 60 characters at most, this one has 61"),
    ("Zorbl\udce9t", "a name must be valid UTF-8 text"),  # a Latin-1 byte of the command line
])
def test_a_name_with_a_control_or_format_character_a_space_at_an_end_or_too_long_is_refused(voices, name, error):
    assert library.name_error(name) == error
    with pytest.raises(Refused, match=f": {error}$"):
        library.add(name, sample({0: 1.0}), same_person=False, min_score=0.6)
    assert library.read().people == [] and not voices.exists()


def test_names_are_one_ignoring_case_after_nfc_and_kept_as_typed_in_nfc(voices):
    decomposed = "Zorble\u0301"  # e and a combining acute accent: NFC makes them one character
    assert library.name_error("Z" * 60) is None and library.name_error(f"{decomposed} de Plindra") is None
    # Counted after NFC: 61 code points typed, 60 characters
    assert library.name_error("Z" * 59 + "e\u0301") is None
    assert library.name_error("Z" * 60 + "e\u0301") == "a name has 60 characters at most, this one has 61"
    added = library.add(decomposed, sample({0: 1.0}), same_person=False, min_score=0.6)
    assert added.person.name == "Zorbl\u00e9"
    found = library.read()
    assert found.find("ZORBL\u00c9") == found.find(decomposed) == added.person and found.find("Zorble") is None


def test_rename_keeps_the_person_and_refuses_another_persons_name(voices):
    first = library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6).person
    library.add("Quibbix", sample({1: 1.0}, "r2"), same_person=False, min_score=0.6)
    before, after = library.rename("zorblat", "Vexmorn")
    assert (before, after.id, after.name, after.samples) == (first, first.id, "Vexmorn", first.samples)
    assert [p.name for p in library.read().people] == ["Quibbix", "Vexmorn"]
    assert library.rename("Vexmorn", "VEXMORN")[1].name == "VEXMORN"  # a change of case alone is allowed
    with pytest.raises(Refused, match="^Quibbix is in the voice library already: give another name$"):
        library.rename("vexmorn", "quibbix")
    with pytest.raises(Refused, match="^Trellum is not in the voice library$"):
        library.rename("Trellum", "Grozzik")
    with pytest.raises(Refused, match="may not start or end with a space"):
        library.rename("Vexmorn", "Grozzik ")


def test_remove_deletes_the_persons_file_and_keeps_only_their_id_and_the_date(voices, monkeypatch):
    monkeypatch.setattr(library, "today", lambda: "2026-12-11")
    with pytest.raises(Refused, match="^Zorblat is not in the voice library$"):
        library.remove("Zorblat")
    assert not voices.exists()  # no library made to refuse
    gone = library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6).person
    kept = library.add("Quibbix", sample({1: 1.0}, "r2"), same_person=False, min_score=0.6).person
    assert library.remove("zorblat") == gone
    assert not (voices / f"{gone.id}.json").exists() and library.read().people == [kept]
    assert json.loads((voices / "removed.json").read_text(encoding="utf-8")) == {
        "format": 1, "removed": [{"id": gone.id, "date": "2026-12-11"}]}
    if os.name == "posix":
        assert stat.S_IMODE((voices / "removed.json").stat().st_mode) == 0o600
    # A removal stopped between its two writes left the file: the next removal deletes it
    (voices / f"{gone.id}.json").write_text(json.dumps(gone.content()), encoding="utf-8")
    library.remove("Quibbix")
    assert sorted(p.name for p in voices.iterdir()) == ["removed.json", "voices.lock"]
    assert [e["id"] for e in json.loads((voices / "removed.json").read_text())["removed"]] == [gone.id, kept.id]
    # A removed.json that cannot be read would lose the removals it holds: refused, with nothing written
    vexmorn = library.add("Vexmorn", sample({2: 1.0}, "r3"), same_person=False, min_score=0.6).person
    (voices / "removed.json").write_text("{", encoding="utf-8")
    with pytest.raises(Refused, match=f"^{re.escape(str(voices / 'removed.json'))} cannot be read: correct it, or move "
                       "it out of "):
        library.remove("Vexmorn")
    assert (voices / f"{vexmorn.id}.json").exists() and (voices / "removed.json").read_text() == "{"


def test_a_removed_person_is_never_read_and_files_that_are_not_people_are_told(voices):
    kept = library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6).person
    gone = library.add("Quibbix", sample({1: 1.0}, "r2"), same_person=False, min_score=0.6).person
    (voices / "removed.json").write_text(json.dumps({"format": 1, "removed": [{"id": gone.id, "date": "x"}]}))
    found = library.read()
    assert found.people == [kept] and found.removed == {gone.id} and found.find("Quibbix") is None
    # Its name is free again
    again = library.add("Quibbix", sample({1: 1.0}, "r3"), same_person=False, min_score=0.6)
    assert again.created and again.person.id != gone.id
    (voices / f"{'d' * 32}.json").write_text("{", encoding="utf-8")
    (voices / "notes.json").write_text("{}", encoding="utf-8")
    # A person's file renamed by hand: its id is no longer its name
    (voices / f"{'a' * 32}.json").write_text(json.dumps({**kept.content(), "name": "Plindra"}), encoding="utf-8")
    # A name edited by hand into one no command takes
    for c, name in (("b", " Plindra"), ("c", "Plin\ndra")):
        (voices / f"{c * 32}.json").write_text(json.dumps({**kept.content(), "id": c * 32, "name": name}))
    found = library.read()
    assert found.people == [again.person, kept]
    assert found.unreadable == [f"{c * 32}.json" for c in "abcd"] + ["notes.json"]
    assert [found.why(name) for name in found.unreadable] == [
        "cannot be read", "has a name that is not allowed (a name may not start or end with a space)",
        "has a name that is not allowed (no line break, control or format character may be in a name)",
        "cannot be read", "is not named as a person's file is (32 hexadecimal digits, then .json)"]
    # A file that cannot be read may be anyone's; one read, the person of its id, or of its name once corrected
    unread = [f"{'a' * 32}.json", f"{'d' * 32}.json"]
    assert found.may_hold("Vexmorn") == unread and found.may_hold(person="e" * 32) == unread
    assert found.may_hold("plindra") == [unread[0], f"{'b' * 32}.json", unread[1]]
    assert found.may_hold(person="c" * 32) == [unread[0], f"{'c' * 32}.json", unread[1]]
    (voices / "removed.json").write_text("{", encoding="utf-8")
    assert library.read().unreadable[0] == "removed.json"


def test_no_one_is_made_while_a_file_that_may_be_a_persons_is_left_out(voices, tmp_path):
    zorblat = library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6).person
    library.add("Quibbix", sample({1: 1.0}, "r2"), same_person=False, min_score=0.6)
    # Zorblat's file, from a newer version; files that are no person's do not count
    damaged = voices / f"{zorblat.id}.json"
    damaged.write_text(json.dumps({**zorblat.content(), "format": 2}), encoding="utf-8")
    (voices / "notes.json").write_text("{}", encoding="utf-8")
    (voices / "removed.json").write_text("{", encoding="utf-8")
    before = sorted((p.name, p.read_bytes()) for p in voices.iterdir())
    with pytest.raises(Refused) as e:  # it would make a second Zorblat once the file is read again
        library.add("zorblat", sample({0: 1.0}, "r3"), same_person=False, min_score=0.6)
    assert str(e.value) == (f"zorblat would be new in the voice library, which leaves out a file that may be a "
                            f"person's: {damaged.name} cannot be read. Correct it, or move it out of {voices}, then "
                            "run again")
    assert sorted((p.name, p.read_bytes()) for p in voices.iterdir()) == before
    # A person of the library takes a sample still
    assert not library.add("quibbix", sample({1: 1.0}, "r3"), same_person=False, min_score=0.6).created
    broken = voices / f"{'0' * 32}.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(Refused) as e:
        library.add("Vexmorn", sample({2: 1.0}, "r4"), same_person=False, min_score=0.6)
    assert str(e.value) == (f"Vexmorn would be new in the voice library, which leaves out files that may be people's: "
                            f"{broken.name} cannot be read; {damaged.name} cannot be read. Correct them, or move them "
                            f"out of {voices}, then run again")
    for path in (damaged, broken):
        path.rename(tmp_path / path.name)
    assert library.add("Zorblat", sample({0: 1.0}, "r5"), same_person=False, min_score=0.6).created


def test_a_file_left_out_for_its_name_keeps_out_only_the_new_person_it_may_be_once_corrected(voices):
    zorblat = library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6).person
    # Zorblat's name again, in a file made later; a name edited by hand with a space at its end
    for c, name in (("0", "ZORBLAT"), ("b", "Plindra ")):
        (voices / f"{c * 32}.json").write_text(json.dumps({**zorblat.content(), "id": c * 32, "name": name,
                                                           "created": "9999-12-31"}), encoding="utf-8")
    assert library.add("Vexmorn", sample({1: 1.0}, "r2"), same_person=False, min_score=0.6).created
    with pytest.raises(Refused) as e:
        library.add("plindra", sample({2: 1.0}, "r3"), same_person=False, min_score=0.6)
    assert str(e.value) == (f"plindra would be new in the voice library, which leaves out a file that may be a "
                            f"person's: {'b' * 32}.json has a name that is not allowed (a name may not start or end "
                            f"with a space). Correct it, or move it out of {voices}, then run again")


def test_of_two_people_of_one_name_the_first_made_is_kept_and_the_other_left_out(voices, capsys):
    first = library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6).person
    # Made by hand, or kept from a library of another version: a lower id, made later; made the same day, a higher id
    later = library.Person("0" * 32, "ZORBLAT", "9999-12-31")
    higher = library.Person("f" * 32, "Zorblat", first.created)
    for person in (later, higher):
        (voices / f"{person.id}.json").write_text(json.dumps(person.content()), encoding="utf-8")
    found = library.read()
    assert found.people == [first] and found.find("zorblat") == first
    assert found.unreadable == [f"{later.id}.json", f"{higher.id}.json"]
    assert {found.why(name) for name in found.unreadable} == {
        f"has the name of another person, Zorblat of {first.id}.json"}
    assert cli.main(["voices", "list"]) == 0
    out, err = capsys.readouterr()
    assert out == "Zorblat: 1 sample from 1 recording, 30.0 s of speech\n"
    assert err.splitlines() == [f"warning: {voices / person.id}.json has the name of another person, Zorblat of "
                                f"{first.id}.json: left out" for person in (later, higher)]


def test_samples_added_together_are_checked_in_order_and_written_all_or_none(voices):
    library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6)
    before = {p.name: p.read_bytes() for p in voices.iterdir()}
    # The second scores against the person the first makes; the third is under E3 against Zorblat; the fourth is
    # Zorblat's sample already
    together = [("Quibbix", sample({1: 1.0}, "r2")), ("quibbix", sample({1: 0.9, 2: math.sqrt(0.19)}, "r3")),
                ("Zorblat", sample({0: 0.3, 3: math.sqrt(0.91)}, "r4")), ("Vexmorn", sample({0: 1.0}))]
    with pytest.raises(Refused) as e:
        library.add_all(together, same_person=False, min_score=0.6)
    assert e.value.reasons == {
        2: "this voice scores 0.30 against Zorblat's, under voices.same_person_min_score = 0.6: it may be another "
           "person's. If it is Zorblat's, add --same-person; if it is someone else's, give another name",
        3: "this voice is already a sample of Zorblat"}
    assert str(e.value) == "; ".join(e.value.reasons.values())
    assert {p.name: p.read_bytes() for p in voices.iterdir()} == before
    # Only checked: the same reasons, nothing written, the lock not taken
    with pytest.raises(Refused) as checked:
        library.add_all(together[:3], same_person=False, min_score=0.6, write=False)
    assert checked.value.reasons == {2: e.value.reasons[2]}
    added = library.add_all(together[:3], same_person=True, min_score=0.6)
    assert [(a.person.name, a.created, a.score and round(a.score, 2), len(a.person.samples)) for a in added] == [
        ("Quibbix", True, None, 1), ("Quibbix", False, 0.9, 2), ("Zorblat", False, 0.3, 2)]
    assert [(p.name, len(p.samples)) for p in library.read().people] == [("Quibbix", 2), ("Zorblat", 2)]


def test_a_sample_stands_for_a_projects_speaker_only_of_its_recording_label_turns_recipe_rules_and_speech(voices):
    library.add("Zorblat", sample({0: 1.0}, "r1", "speaker_1", "t1", seconds=10.0), same_person=False, min_score=0.6)
    library.add("Quibbix", sample({1: 1.0}, "r1", "speaker_2", "t1", seconds=2.5), same_person=False, min_score=0.6)
    found = library.read().voiceprints("r1", "t1", 2000)
    assert {label: s["vector"] for label, s in found.items()} == {"speaker_1": vector({0: 1.0}),
                                                                  "speaker_2": vector({1: 1.0})}
    assert library.read().voiceprints("r1", "t1", 2500).keys() == {"speaker_1", "speaker_2"}
    # Less speech than a voiceprint needs now, another recording, other turns
    assert library.read().voiceprints("r1", "t1", 2501).keys() == {"speaker_1"}
    assert library.read().voiceprints("r2", "t1", 2000) == {} == library.read().voiceprints("r1", "t2", 2000)
    # Made under other rules for the pieces (or before they were recorded), or another recipe; or ranges of a file
    path = voices / f"{library.read().find('Zorblat').id}.json"
    for change in ({"rules": voiceprint.RULES + 1}, {"rules": None}, {"model": "another/recipe"}):
        person = json.loads(path.read_text())
        person["samples"][0] = {k: v for k, v in {**person["samples"][0], **change}.items() if v is not None}
        path.write_text(json.dumps(person))
        assert library.read().voiceprints("r1", "t1", 2000).keys() == {"speaker_2"}
    ranges = {"kind": library.FILE_RANGES, "file": "/v.mp3", "bytes": 1, "ranges_ms": [[0, 5000]]}
    library.add("Vexmorn", library.sample(vector({2: 1.0}), 5.0, 1, "r1", ranges), same_person=False, min_score=0.6)
    assert library.read().voiceprints("r1", "t1", 2000).keys() == {"speaker_2"}


def test_voices_list_says_each_persons_samples_and_what_to_look_at(voices):
    assert library.listing(library.read(), 0.6) == ["the voice library is empty"]
    library.add("Zorblat", sample({0: 1.0}, "r1", seconds=20.5), same_person=False, min_score=0.6)
    library.add("Zorblat", sample({0: 1.0}, "r1", label="speaker_2", seconds=10.0), same_person=False, min_score=0.6)
    odd = sample({0: 0.5, 1: math.sqrt(0.75)}, "r2", seconds=12.0)
    library.add("Zorblat", odd, same_person=True, min_score=0.6)
    old = {**sample({2: 1.0}, "r3", seconds=5.0), "model": "another/recipe"}
    path = next(voices.glob("*.json"))
    person = json.loads(path.read_text())
    person["samples"].append(old)
    path.write_text(json.dumps(person))
    library.add("Quibbix", {**sample({2: 1.0}, "r4", seconds=7.0), "model": "another/recipe"}, same_person=False,
                min_score=0.6)
    assert library.listing(library.read(), 0.6) == [
        "Quibbix: 1 sample from 1 recording, 7.0 s of speech; 1 of another model, never compared; never named by "
        "voice: no sample of this version's model",
        "Zorblat: 4 samples from 3 recordings, 47.5 s of speech; 1 of another model, never compared",
        f"  sample {odd['id']} scores 0.50 against Zorblat's others, under voices.same_person_min_score = 0.6: "
        "perhaps another person's voice (speaker_1 of /projects/talk.mp3.transcript)"]
    # At the score exactly: not pointed out
    zorblat = library.read().find("Zorblat")
    exact = naming.cosine(odd["vector"], library.reference([s for s in zorblat.samples if s["id"] != odd["id"]]))
    assert not any(odd["id"] in line for line in library.listing(library.read(), exact))
    assert library.described({"kind": library.FILE_RANGES, "file": "/v.mp3", "ranges_ms": [[62000, 75500],
                                                                                           [3600000, 3601000]]}) == (
        "/v.mp3 1:02-1:15.500, 1:00:00-1:00:01")


def test_the_summary_holds_what_voices_list_shows_and_never_a_voiceprint(voices):
    library.add("Zorblat", sample({0: 1.0}, "r1", seconds=20.5), same_person=False, min_score=0.6)
    library.add("Zorblat", sample({0: 1.0}, "r1", label="speaker_2", seconds=10.0), same_person=False, min_score=0.6)
    odd = sample({0: 0.5, 1: math.sqrt(0.75)}, "r2", seconds=12.0)
    library.add("Zorblat", odd, same_person=True, min_score=0.6)
    library.add("Quibbix", {**sample({2: 1.0}, "r4", seconds=7.0), "model": "another/recipe"}, same_person=False,
                min_score=0.6)
    found = library.read()
    people = library.summary(found, 0.6)
    assert [(p.id, p.name, p.samples, p.recordings, p.speech, p.other_model) for p in people] == [
        (found.find("Quibbix").id, "Quibbix", 1, 1, 7.0, 1), (found.find("Zorblat").id, "Zorblat", 3, 2, 42.5, 0)]
    assert people[0].outliers == []
    (outlier,) = people[1].outliers
    assert (outlier.sample, f"{outlier.score:.2f}", outlier.source) == (
        odd["id"], "0.50", "speaker_1 of /projects/talk.mp3.transcript")
    seen = []

    def walk(value):
        if isinstance(value, dict):
            seen.extend(value)
            value = list(value.values())
        if isinstance(value, (list, tuple)):
            assert len(value) != DIM
            for item in value:
                walk(item)
    walk([dataclasses.asdict(p) for p in people])
    assert "vector" not in seen and {"id", "name", "outliers", "score"} <= set(seen)


def test_a_score_just_under_its_limit_is_shown_under_it(voices):
    library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6)
    library.add("Zorblat", sample({0: 1.0}, "r2"), same_person=False, min_score=0.6)
    close = sample({0: 0.5996, 1: math.sqrt(1 - 0.5996 ** 2)}, "r3")  # 0.60 with 2 decimals
    with pytest.raises(Refused) as e:
        library.add("Zorblat", close, same_person=False, min_score=0.6)
    assert str(e.value).startswith("this voice scores 0.5996 against Zorblat's, under voices.same_person_min_score = "
                                   "0.6: ")
    library.add("Zorblat", close, same_person=True, min_score=0.6)
    assert library.listing(library.read(), 0.6)[1].startswith(
        f"  sample {close['id']} scores 0.5996 against Zorblat's others, under voices.same_person_min_score = 0.6: ")
    assert [library._under(x, 0.6) for x in (0.58, 0.3, 0.59996)] == ["0.58", "0.30", "0.59996"]


@pytest.mark.parametrize("write", ["add", "rename", "add_all", "remove"])
def test_a_write_waits_for_the_lock_another_holds(voices, monkeypatch, write):
    monkeypatch.setattr(models, "LOCK_POLL_S", 0.01)
    voices.mkdir(parents=True)
    if write != "add":
        library.add("Zorblat", sample({0: 1.0}), same_person=False, min_score=0.6)
    calls = {"add": lambda on_wait: library.add("Quibbix", sample({1: 1.0}, "r2"), False, 0.6, on_wait=on_wait),
             "rename": lambda on_wait: library.rename("Zorblat", "Vexmorn", on_wait=on_wait),
             "remove": lambda on_wait: library.remove("Zorblat", on_wait=on_wait),
             "add_all": lambda on_wait: library.add_all([("Quibbix", sample({1: 1.0}, "r2")),
                                                         ("Vexmorn", sample({2: 1.0}, "r3"))], False, 0.6,
                                                        on_wait=on_wait)}

    def seen():
        return [p.name for p in library.read().people]
    before, waited, done = seen(), threading.Event(), []
    with models.locked(voices / "voices.lock"):
        worker = threading.Thread(target=lambda: done.append(calls[write](waited.set)))
        worker.start()
        assert waited.wait(5) and not done and seen() == before
    worker.join(5)
    assert done and seen() != before
