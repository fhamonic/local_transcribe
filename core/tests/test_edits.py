"""edits.json: what is read and refused, the decisions naming takes from it, the changes `name` makes to it, and how
its decisions follow the speakers to another diarization (E4): at 80% of their speech and over, and how each move and
drop is told."""
import json

import pytest

from local_transcribe import edits
from local_transcribe.naming import Decision

ZORBLAT, QUIBBIX, GONE = "1" * 32, "2" * 32, "9" * 32
NAMES = {ZORBLAT: "Zorblat", QUIBBIX: "Quibbix"}
OLD, NEW = "a" * 64, "b" * 64


def data(labels: dict, removed: list | None = None, sha: str = OLD) -> dict:
    return {"format": 1, "speakers": {"turns_sha256": sha, "labels": labels, "removed": removed or []}}


def write(tmp_path, content) -> None:
    (tmp_path / "edits.json").write_text(content if isinstance(content, str) else json.dumps(content),
                                         encoding="utf-8")


def test_none_is_no_decision_and_a_file_is_read_as_written(tmp_path):
    assert edits.read(tmp_path) is None and not edits.has_decisions(None) and edits.ids(None) == set()
    written = data({"speaker_2": {"person": ZORBLAT, "name": "Zorblat", "turns": [[0, 1000]]}})
    write(tmp_path, written)
    assert edits.read(tmp_path) == written and edits.has_decisions(written)
    write(tmp_path, {"format": 1})
    assert edits.read(tmp_path) == {"format": 1} and not edits.has_decisions({"format": 1})
    # Saved with a BOM, as Notepad may save it
    (tmp_path / "edits.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(written).encode("utf-8"))
    assert edits.read(tmp_path) == written


@pytest.mark.parametrize("content, problem", [
    ("{", "not JSON"),
    ([], "not a JSON object"),
    ({"format": 2}, "written by a newer version of local-transcribe"),
    ({"speakers": {}}, 'no "format": 1'),
    ({"format": 1, "speakers": {"labels": {}}}, '"speakers" is not an object with "turns_sha256"'),
    (data({"speaker_1": {"person": 3, "turns": []}}), "the entry of speaker_1 is not a decision"),
    (data({"speaker_1": {"unnamed": False, "turns": []}}), "the entry of speaker_1 is not a decision"),
    (data({"speaker_1": {"not": "x", "turns": []}}), "the entry of speaker_1 is not a decision"),
    (data({"speaker_1": {"name": "x", "turns": [[0.5, 1]]}}), "the entry of speaker_1 is not a decision"),
    # A person decision keeps the name it was written with; every name is one a command takes
    (data({"speaker_1": {"person": ZORBLAT, "turns": []}}), "the entry of speaker_1 is not a decision"),
    (data({"speaker_1": {"person": ZORBLAT, "name": "", "turns": []}}),
     "the entry of speaker_1 is not a decision: a name may not be empty"),
    (data({"speaker_1": {"name": "Zor\n\nblat", "turns": []}}),
     "the entry of speaker_1 is not a decision: no line break, control or format character may be in a name"),
    (data({"speaker_1": {"name": "Q" * 61, "turns": []}}),
     "the entry of speaker_1 is not a decision: a name has 60 characters at most, this one has 61"),
    (data({}, [{"label": "speaker_1", "turns": []}]), 'an entry of "removed" is not a label, a person and turns'),
    (data({}, [{"label": "speaker_1", "person": GONE}]), 'an entry of "removed" is not a label, a person and turns'),
])
def test_a_file_that_cannot_be_used_is_refused_naming_it_and_how_to_go_on(tmp_path, content, problem):
    write(tmp_path, content)
    with pytest.raises(ValueError) as e:
        edits.read(tmp_path)
    assert str(e.value).startswith(f"{tmp_path / 'edits.json'}: {problem}")
    assert str(e.value).endswith(": correct it, or delete it to drop the decisions it holds")


def test_the_decisions_naming_takes_and_every_id_written():
    d = data({"speaker_1": {"person": ZORBLAT, "name": "Zorblat", "not": [QUIBBIX], "turns": []},
              "speaker_2": {"name": "Trellum", "turns": []}, "speaker_3": {"unnamed": True, "turns": []},
              "speaker_4": {"not": [GONE], "turns": []}, "speaker_6": {"person": GONE, "name": "Gone", "turns": []}},
             [{"label": "speaker_5", "person": GONE, "turns": []}, {"label": "speaker_4", "person": QUIBBIX,
                                                                   "turns": []}])
    assert edits.decisions(d, removed=frozenset({GONE})) == {
        "speaker_1": Decision(person=ZORBLAT, name="Zorblat", refused=(QUIBBIX,)),
        "speaker_2": Decision(name="Trellum"), "speaker_3": Decision(unnamed=True),
        "speaker_4": Decision(refused=(GONE,), removed=(QUIBBIX,)),
        # A removed person's decision is left out until `voices remove` cleans it
        "speaker_6": Decision(), "speaker_5": Decision(removed=(GONE,))}
    assert edits.decisions(d)["speaker_6"] == Decision(person=GONE, name="Gone")
    assert edits.ids(d) == {ZORBLAT, QUIBBIX, GONE}
    # Each kind of id counts alone: a refusal's, a tombstone's
    assert edits.ids(data({"speaker_1": {"not": [QUIBBIX], "turns": []}})) == {QUIBBIX}
    assert edits.ids(data({}, [{"label": "speaker_1", "person": GONE, "turns": []}])) == {GONE}


TURNS = [[0, 10000]]


def test_name_sets_a_decision_keeping_refusals_but_its_person():
    d = edits.decided(None, NEW, "speaker_1", TURNS, person=ZORBLAT, name="Zorblat")
    assert d == data({"speaker_1": {"person": ZORBLAT, "name": "Zorblat", "turns": TURNS}}, sha=NEW)
    d = edits.refused(d, NEW, "speaker_1", TURNS, QUIBBIX, "Quibbix")
    assert d["speakers"]["labels"]["speaker_1"] == {"person": ZORBLAT, "name": "Zorblat", "not": [QUIBBIX],
                                                    "turns": TURNS}
    d = edits.decided(d, NEW, "speaker_1", TURNS, person=QUIBBIX, name="Quibbix")
    assert d["speakers"]["labels"]["speaker_1"] == {"person": QUIBBIX, "name": "Quibbix", "turns": TURNS}
    d = edits.decided(d, NEW, "speaker_2", TURNS, name="Trellum")
    d = edits.decided(d, NEW, "speaker_3", TURNS, unnamed=True)
    assert d["speakers"]["labels"]["speaker_2"] == {"name": "Trellum", "turns": TURNS}
    assert d["speakers"]["labels"]["speaker_3"] == {"unnamed": True, "turns": TURNS}


def test_a_refusal_clears_that_persons_decision_or_the_same_free_name_and_auto_keeps_refusals_only():
    d = edits.decided(None, NEW, "speaker_1", TURNS, person=ZORBLAT, name="Zorblat")
    d = edits.refused(d, NEW, "speaker_1", TURNS, ZORBLAT, "Zorblat")
    assert d["speakers"]["labels"]["speaker_1"] == {"not": [ZORBLAT], "turns": TURNS}
    d = edits.decided(d, NEW, "speaker_2", TURNS, name="zorblat")
    d = edits.refused(d, NEW, "speaker_2", TURNS, ZORBLAT, "Zorblat")
    assert d["speakers"]["labels"]["speaker_2"] == {"not": [ZORBLAT], "turns": TURNS}
    d = edits.decided(d, NEW, "speaker_2", TURNS, name="Trellum")
    d = edits.refused(d, NEW, "speaker_2", TURNS, ZORBLAT, "Zorblat")  # twice: listed once
    assert d["speakers"]["labels"]["speaker_2"] == {"name": "Trellum", "not": [ZORBLAT], "turns": TURNS}
    d = edits.automatic(d, NEW, "speaker_2", TURNS)
    assert d["speakers"]["labels"]["speaker_2"] == {"not": [ZORBLAT], "turns": TURNS}
    d = edits.decided(d, NEW, "speaker_3", TURNS, unnamed=True)
    d = edits.automatic(d, NEW, "speaker_3", TURNS)
    assert "speaker_3" not in d["speakers"]["labels"]


# The new diarization: speaker_7 (A) holds 0-8 s, speaker_8 (B) 8-20 s
EXCLUSIVE = {"speaker_7": [[0, 8000]], "speaker_8": [[8000, 20000]]}
LETTERS = {"speaker_7": "A", "speaker_8": "B"}


def carry(d):
    return edits.carry(d, NEW, EXCLUSIVE, LETTERS, NAMES.get)


def test_a_decision_moves_to_the_label_holding_80_percent_of_its_speech_with_that_labels_turns():
    # speaker_1 was 0-10 s: 8 s of it in speaker_7, 80%
    d = data({"speaker_1": {"person": ZORBLAT, "name": "Zorblat", "turns": [[0, 10000]]}})
    new, told = carry(d)
    assert new == data({"speaker_7": {"person": ZORBLAT, "name": "Zorblat", "turns": [[0, 8000]]}}, sha=NEW)
    assert told == ["the speaker named Zorblat on an earlier diarization is now A, which holds 80% of that speech"]
    # 7.999 s of 10: dropped, and told to name it again
    d = data({"speaker_1": {"person": ZORBLAT, "name": "Zorblat", "turns": [[0, 7999], [12000, 14001]]}})
    new, told = carry(d)
    assert new == data({}, sha=NEW)
    assert told == ["Zorblat's speaker of an earlier diarization is no longer found: name it again"]
    # A tombstone likewise
    new, told = carry(data({}, [{"label": "speaker_1", "person": GONE, "turns": [[0, 10000]]}]))
    assert new == data({}, [{"label": "speaker_7", "person": GONE, "turns": [[0, 8000]]}], sha=NEW)
    assert told == ["the speaker of a removed voice on an earlier diarization is now A, which holds 80% of that speech"]
    new, told = carry(data({}, [{"label": "speaker_1", "person": GONE, "turns": [[0, 7999], [12000, 14001]]}]))
    assert new == data({}, sha=NEW)
    assert told == ["the speaker of a removed voice on an earlier diarization is no longer found"]


def test_each_kind_of_entry_is_told_as_it_moves_or_goes_and_the_library_name_wins():
    d = data({"speaker_1": {"person": QUIBBIX, "name": "Old name", "turns": [[8000, 20000]]},
              "speaker_2": {"name": "Trellum", "turns": [[30000, 40000]]},
              "speaker_3": {"unnamed": True, "turns": [[0, 7000]]},
              "speaker_4": {"person": GONE, "name": "Grozzik", "turns": [[50000, 60000]]},
              "speaker_5": {"not": [ZORBLAT, GONE], "turns": [[60000, 70000]]}},
             [{"label": "speaker_9", "person": GONE, "turns": [[9000, 19000]]},
              {"label": "speaker_1", "person": GONE, "turns": []}])
    new, told = carry(d)
    assert new["speakers"]["labels"] == {"speaker_7": {"unnamed": True, "turns": [[0, 8000]]},
                                         "speaker_8": {"person": QUIBBIX, "name": "Old name",
                                                       "turns": [[8000, 20000]]}}
    assert new["speakers"]["removed"] == [{"label": "speaker_8", "person": GONE, "turns": [[8000, 20000]]}]
    assert told == [
        "the speaker named Quibbix on an earlier diarization is now B, which holds 100% of that speech",
        "the speaker kept unnamed on an earlier diarization is now A, which holds 100% of that speech",
        "Trellum's speaker of an earlier diarization is no longer found: name it again",
        "Grozzik's speaker of an earlier diarization is no longer found: name it again",
        "the speaker said not to be Zorblat or a voice not in the library on an earlier diarization is no longer "
        "found: its decision is dropped",
        "the speaker of a removed voice on an earlier diarization is now B, which holds 100% of that speech",
        "the speaker of a removed voice on an earlier diarization is no longer found"]


def test_two_decisions_for_one_new_label_keep_the_one_it_holds_more_time_of_and_the_other_is_told_where_it_went():
    # B holds all of Trellum's 10 s, but 11 s of Plorvic's 12
    d = data({"speaker_1": {"name": "Trellum", "turns": [[8000, 18000]]},
              "speaker_2": {"name": "Plorvic", "turns": [[9000, 20000], [0, 1000]]}})
    new, told = carry(d)
    assert new["speakers"]["labels"] == {"speaker_8": {"name": "Plorvic", "turns": [[8000, 20000]]}}
    # Found, not lost: its speech is B's, which keeps the other decision
    assert told == ["the speaker named Plorvic on an earlier diarization is now B, which holds 92% of that speech",
                    "the speaker named Trellum on an earlier diarization is now in B with the speaker named Plorvic, "
                    "whose decision B keeps: name it again"]


def test_refusals_never_drop_a_decision_they_join_it_and_equal_times_go_by_share_then_order():
    exclusive = {"speaker_7": [[0, 20000]], "speaker_8": [[20000, 40000]], "speaker_9": [[40000, 60000]]}
    d = data({  # A: a person, and two speakers said not to be someone, each all in A and shorter
              "speaker_1": {"not": [QUIBBIX, GONE], "turns": [[0, 5000]]},
              "speaker_2": {"person": ZORBLAT, "name": "Zorblat", "not": [GONE],
                            "turns": [[5000, 15000], [25000, 26000]]},
              "speaker_3": {"not": [ZORBLAT], "turns": [[15000, 20000]]},
              # B: 2 s kept unnamed, all in B, against 18 s of a free name's 20
              "speaker_4": {"unnamed": True, "turns": [[20000, 22000]]},
              "speaker_5": {"name": "Trellum", "turns": [[22000, 40000], [70000, 72000]]},
              # C: 10 s of each; all of Vexmorn's, 10 of Quibbix's 11
              "speaker_6": {"person": QUIBBIX, "name": "Quibbix", "turns": [[50000, 60000], [80000, 81000]]},
              "speaker_0": {"name": "Vexmorn", "turns": [[40000, 50000]]}})
    new, told = edits.carry(d, NEW, exclusive, {"speaker_7": "A", "speaker_8": "B", "speaker_9": "C"}, NAMES.get)
    # Every refusal reaching A stays, but of its person
    assert new["speakers"]["labels"] == {
        "speaker_7": {"person": ZORBLAT, "name": "Zorblat", "not": [GONE, QUIBBIX], "turns": [[0, 20000]]},
        "speaker_8": {"name": "Trellum", "turns": [[20000, 40000]]},
        "speaker_9": {"name": "Vexmorn", "turns": [[40000, 60000]]}}
    assert told == [
        "the speaker named Vexmorn on an earlier diarization is now C, which holds 100% of that speech",
        "the speaker named Quibbix on an earlier diarization is now in C with the speaker named Vexmorn, whose "
        "decision C keeps: name it again",
        "the speaker named Zorblat on an earlier diarization is now A, which holds 91% of that speech",
        "the speaker said not to be Quibbix or a voice not in the library on an earlier diarization is now A, which "
        "holds 100% of that speech",
        "the speaker said not to be Zorblat on an earlier diarization is now in A with the speaker named Zorblat, "
        "whose decision A keeps: its refusal of Zorblat is dropped",
        "the speaker named Trellum on an earlier diarization is now B, which holds 90% of that speech",
        "the speaker kept unnamed on an earlier diarization is now in B with the speaker named Trellum, whose decision "
        "B keeps: its own is dropped"]
    # Equal time and share: the first written
    new, _ = carry(data({"speaker_1": {"name": "Plindra", "turns": [[0, 8000]]},
                         "speaker_2": {"name": "Trellum", "turns": [[0, 8000]]}}))
    assert new["speakers"]["labels"] == {"speaker_7": {"name": "Plindra", "turns": [[0, 8000]]}}


def test_a_refusal_of_the_person_a_label_keeps_is_told_as_dropped_and_the_others_join_it():
    d = data({"speaker_1": {"person": ZORBLAT, "name": "Zorblat", "turns": [[0, 4000]]},
              "speaker_2": {"not": [ZORBLAT, QUIBBIX], "turns": [[4000, 8000]]},
              "speaker_3": {"name": "Trellum", "turns": [[8000, 16000]]},
              "speaker_4": {"unnamed": True, "not": [QUIBBIX], "turns": [[16000, 20000]]}})
    new, told = carry(d)
    assert new["speakers"]["labels"] == {
        "speaker_7": {"person": ZORBLAT, "name": "Zorblat", "not": [QUIBBIX], "turns": [[0, 8000]]},
        "speaker_8": {"name": "Trellum", "not": [QUIBBIX], "turns": [[8000, 20000]]}}
    assert told[1] == ("the speaker said not to be Zorblat or Quibbix on an earlier diarization is now in A with the "
                       "speaker named Zorblat, whose decision A keeps: its refusal of Zorblat is dropped")
    # A decision dropped says so of its refusal of the kept person, and of that one only
    assert told[3] == ("the speaker kept unnamed on an earlier diarization is now in B with the speaker named Trellum, "
                       "whose decision B keeps: its own is dropped")
    d = data({"speaker_1": {"person": ZORBLAT, "name": "Zorblat", "turns": [[0, 8000]]},
              "speaker_2": {"name": "Trellum", "not": [ZORBLAT], "turns": [[0, 4000]]}})
    assert carry(d)[1][1] == ("the speaker named Trellum on an earlier diarization is now in A with the speaker named "
                              "Zorblat, whose decision A keeps: name it again; its refusal of Zorblat is dropped")


def test_two_entries_of_one_decision_both_move_to_the_label_that_keeps_it():
    d = data({"speaker_1": {"person": ZORBLAT, "name": "Zorblat", "turns": [[0, 4000]]},
              "speaker_2": {"person": ZORBLAT, "name": "Zorblat", "turns": [[4000, 8000]]},
              "speaker_3": {"name": "Trellum", "turns": [[8000, 14000]]},
              "speaker_4": {"name": "trellum", "turns": [[14000, 20000]]}})
    new, told = carry(d)
    assert new["speakers"]["labels"] == {"speaker_7": {"person": ZORBLAT, "name": "Zorblat", "turns": [[0, 8000]]},
                                         "speaker_8": {"name": "Trellum", "turns": [[8000, 20000]]}}
    zorblat = "the speaker named Zorblat on an earlier diarization is now A, which holds 100% of that speech"
    assert told == [zorblat, zorblat,
                    "the speaker named Trellum on an earlier diarization is now B, which holds 100% of that speech",
                    "the speaker named trellum on an earlier diarization is now B, which holds 100% of that speech"]


def test_a_decision_for_a_removed_person_is_told_as_a_removed_voice_and_drops_no_other_decision():
    d = data({"speaker_1": {"person": GONE, "name": "Grozzik", "turns": [[0, 8000]]},
              "speaker_2": {"person": GONE, "name": "Grozzik", "turns": [[30000, 40000]]},
              # 12 s in B, against a free name's 4 s
              "speaker_3": {"person": GONE, "name": "Grozzik", "turns": [[8000, 20000]]},
              "speaker_4": {"name": "Trellum", "turns": [[16000, 20000]]}})
    new, told = edits.carry(d, NEW, EXCLUSIVE, LETTERS, NAMES.get, removed=frozenset({GONE}))
    assert new["speakers"]["labels"] == {"speaker_7": {"person": GONE, "name": "Grozzik", "turns": [[0, 8000]]},
                                         "speaker_8": {"name": "Trellum", "turns": [[8000, 20000]]}}
    assert told == [
        "the speaker of a removed voice on an earlier diarization is now A, which holds 100% of that speech",
        "the speaker named Trellum on an earlier diarization is now B, which holds 100% of that speech",
        "the speaker of a removed voice on an earlier diarization is now in B with the speaker named Trellum, whose "
        "decision B keeps: its own is dropped",
        "the speaker of a removed voice on an earlier diarization is no longer found: its decision is dropped"]


def test_the_same_diarization_or_none_carries_nothing():
    d = data({"speaker_1": {"name": "Trellum", "turns": [[0, 1]]}}, sha=NEW)
    assert carry(d) == (d, []) and carry(None) == (None, []) and carry({"format": 1}) == ({"format": 1}, [])
    # Without decisions, about an earlier diarization: rewritten with the current hash, nothing to tell
    assert carry(data({})) == (data({}, sha=NEW), [])
