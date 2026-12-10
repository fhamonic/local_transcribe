"""Naming by voice (naming.decide): each outcome at its edges, the lead, the speech floor, one label per person, twins,
the user's decisions and refusals, tombstones, the people never compared, and an id the library does not know. The
vectors are built so that each cosine is the one written: a label's component on a person's axis."""
import math
from dataclasses import replace

import pytest

from local_transcribe import naming, settings
from local_transcribe.naming import Ask, Decision, Label, Outcome, Person

DIM = 256
LIMITS = settings.DEFAULTS.voices
X, Y, Z = (Person(f"{k:032x}", name, [1.0 if i == k else 0.0 for i in range(DIM)])
           for k, name in ((1, "Zorblat"), (2, "Quibbix"), (3, "Vexmorn")))


def vector(parts: dict[int, float], rest: int = DIM - 1) -> list[float]:
    """A unit vector with the components `parts` ({axis: value}, their squares adding up to 1 at most), the rest of
    its length on the axis `rest`: its cosine with person k's reference is parts[k]."""
    assert sum(x * x for x in parts.values()) <= 1
    v = [0.0] * DIM
    for axis, value in parts.items():
        v[axis] = value
    v[rest] = math.sqrt(max(0.0, 1 - sum(x * x for x in v)))
    return v


def label(name: str, parts: dict[int, float] | None, seconds: float = 30.0, turns=None, rest: int = DIM - 1) -> Label:
    """speaker_<name>, shown as "Speaker <name>", its vector made of `parts` (None: no vector)."""
    return Label(f"speaker_{name}", f"Speaker {name}", None if parts is None else vector(parts, rest), seconds,
                 turns if turns is not None else [[0, int(seconds * 1000)]])


def decide(labels, people=(X, Y, Z), decisions=None, **limits) -> dict[str, Outcome]:
    return naming.decide(list(labels), list(people), decisions or {}, replace(LIMITS, **limits))


def named(outcome: Outcome) -> tuple:
    return outcome.name, outcome.person, outcome.by


def test_the_defaults_are_the_settings_files():
    assert (LIMITS.name_min_score, LIMITS.name_min_lead, LIMITS.ask_min_score, LIMITS.name_min_speech_ms,
            LIMITS.same_person_min_score, LIMITS.twin_min_score, LIMITS.twin_max_overlap_share) == (
        0.6, 0.1, 0.5, 10000, 0.6, 0.6, 0.1)


def test_a_label_is_named_from_the_naming_score_up_and_asked_below_it():
    a = label("A", {1: 0.61})
    out = decide([a])["speaker_A"]
    assert named(out) == ("Zorblat", X.id, "voice") and out.ask is None and out.score == pytest.approx(0.61)
    # At the score exactly: still named; a hair above it: asked
    score = naming.cosine(a.vector, X.reference)
    assert named(decide([a], name_min_score=score)["speaker_A"]) == ("Zorblat", X.id, "voice")
    out = decide([a], name_min_score=math.nextafter(score, 1))["speaker_A"]
    assert named(out) == ("Speaker A", None, None)
    assert out.ask == Ask([X.id], ["Zorblat"], [score]) and out.score == score


def test_a_label_under_the_naming_score_is_asked_from_the_ask_floor_and_unnamed_below_it():
    a = label("A", {1: 0.55})
    assert decide([a])["speaker_A"].ask == Ask([X.id], ["Zorblat"], [pytest.approx(0.55)])
    score = naming.cosine(a.vector, X.reference)
    assert decide([a], ask_min_score=score)["speaker_A"].ask is not None
    out = decide([a], ask_min_score=math.nextafter(score, 1))["speaker_A"]
    assert (out.name, out.person, out.by, out.ask, out.score) == ("Speaker A", None, None, None, score)


def test_the_lead_over_the_second_decides_between_naming_and_asking_which_of_two():
    # 0.75 and 0.6: a lead of 0.15, named
    assert named(decide([label("A", {1: 0.75, 2: 0.6})])["speaker_A"]) == ("Zorblat", X.id, "voice")
    # 0.68 and 0.62: asked which of the two, best first
    out = decide([label("A", {1: 0.62, 2: 0.68})])["speaker_A"]
    assert named(out) == ("Speaker A", None, None)
    assert out.ask == Ask([Y.id, X.id], ["Quibbix", "Zorblat"], [pytest.approx(0.68), pytest.approx(0.62)])
    # At the lead exactly: named
    a = label("A", {1: 0.7, 2: 0.6})
    lead = naming.cosine(a.vector, X.reference) - naming.cosine(a.vector, Y.reference)
    assert decide([a], name_min_lead=lead)["speaker_A"].by == "voice"
    assert decide([a], name_min_lead=math.nextafter(lead, 1))["speaker_A"].ask.people == [X.id, Y.id]
    # "X or Y?" from a second at the ask floor exactly; a lead of name_min_lead exactly is "is this X?" alone
    a = label("A", {1: 0.58, 2: 0.52})
    second = naming.cosine(a.vector, Y.reference)
    assert decide([a], ask_min_score=second)["speaker_A"].ask.people == [X.id, Y.id]
    assert decide([a], ask_min_score=math.nextafter(second, 1))["speaker_A"].ask.people == [X.id]
    lead = naming.cosine(a.vector, X.reference) - second
    assert decide([a], ask_min_score=0.45, name_min_lead=lead)["speaker_A"].ask.people == [X.id]
    assert decide([a], ask_min_score=0.45, name_min_lead=math.nextafter(lead, 1))["speaker_A"].ask.people == [
        X.id, Y.id]
    # Under the naming score, with a second under the ask floor: "is this X?" alone
    assert decide([label("A", {1: 0.55, 2: 0.49})])["speaker_A"].ask.people == [X.id]
    # Both over the ask floor but apart by the lead: "is this X?" alone too
    assert decide([label("A", {1: 0.59, 2: 0.5})], ask_min_score=0.45, name_min_lead=0.05
                  )["speaker_A"].ask.people == [X.id]


def test_with_one_candidate_the_second_is_zero():
    a = label("A", {1: 0.65})
    score = naming.cosine(a.vector, X.reference)
    assert named(decide([a], people=[X], name_min_lead=score)["speaker_A"]) == ("Zorblat", X.id, "voice")
    assert decide([a], people=[X], name_min_lead=math.nextafter(score, 1))["speaker_A"].ask.people == [X.id]


def test_a_clear_match_from_too_little_speech_is_only_asked():
    assert decide([label("A", {1: 0.9}, seconds=10.0)])["speaker_A"].by == "voice"
    out = decide([label("A", {1: 0.9}, seconds=9.5)])["speaker_A"]
    assert named(out) == ("Speaker A", None, None) and out.ask.people == [X.id]
    assert decide([label("A", {1: 0.9}, seconds=9.5)], name_min_speech_ms=9500)["speaker_A"].by == "voice"
    # Pieces lasting the floor exactly pass, though 201 frames of 10 ms make 2009.9999999999998 ms in floats
    assert decide([label("A", {1: 0.9}, seconds=201 / 100)], name_min_speech_ms=2010)["speaker_A"].by == "voice"
    assert decide([label("A", {1: 0.9}, seconds=200 / 100)], name_min_speech_ms=2010)["speaker_A"].ask.people == [X.id]


def test_a_label_without_a_vector_or_without_candidates_stays_unnamed_without_a_score():
    out = decide([label("A", None)])["speaker_A"]
    assert (out.name, out.person, out.by, out.score, out.ask) == ("Speaker A", None, None, None, None)
    # People without a reference (only samples of another recipe) are never candidates
    never = [Person(p.id, p.name, None) for p in (X, Y, Z)]
    out = decide([label("A", {1: 0.95})], people=never)["speaker_A"]
    assert (out.by, out.score, out.ask) == (None, None, None)
    assert decide([label("A", {1: 0.95})], people=[])["speaker_A"].score is None


def test_a_person_names_one_label_by_voice_the_highest_and_the_other_is_asked_too():
    # A and B pass for Zorblat; their own cosine is 0.7 * 0.9 = 0.63 over the twin score, but they overlap much
    a, b = label("A", {1: 0.9}, rest=200, turns=[[0, 30000]]), label("B", {1: 0.7}, rest=201, turns=[[0, 30000]])
    out = decide([a, b])
    assert named(out["speaker_A"]) == ("Zorblat", X.id, "voice")
    twin = naming.cosine(a.vector, b.vector)
    assert named(out["speaker_B"]) == ("Speaker B", None, None) and out["speaker_B"].score == pytest.approx(0.7)
    assert out["speaker_B"].ask == Ask([X.id], ["Zorblat"], [pytest.approx(0.7)], too=True, twin=twin,
                                       twin_label="speaker_A")
    # The label order of the result is the labels', whoever won
    assert list(decide([b, a])) == ["speaker_B", "speaker_A"]
    assert named(decide([b, a])["speaker_A"]) == ("Zorblat", X.id, "voice")


def test_the_highest_score_wins_then_on_equal_scores_more_speech_then_the_first_label():
    a, b = label("A", {1: 0.9}, seconds=20, rest=200), label("B", {1: 0.7}, seconds=30, rest=201)
    out = decide([a, b])
    assert named(out["speaker_A"]) == ("Zorblat", X.id, "voice") and out["speaker_B"].ask.too
    a, b = label("A", {1: 0.8}, seconds=20), label("B", {1: 0.8}, seconds=25)
    assert decide([a, b])["speaker_B"].by == "voice" and decide([a, b])["speaker_A"].ask.too
    a, b = label("A", {1: 0.8}, seconds=25), label("B", {1: 0.8}, seconds=25)
    assert decide([b, a])["speaker_B"].by == "voice" and decide([a, b])["speaker_A"].by == "voice"


def test_two_people_each_name_their_label_even_when_one_label_scores_both():
    # A is Zorblat's at 0.8 and also scores 0.55 for Quibbix; B is Quibbix's at 0.85
    out = decide([label("A", {1: 0.8, 2: 0.55}), label("B", {2: 0.85, 1: 0.1})])
    assert (named(out["speaker_A"]), named(out["speaker_B"])) == (("Zorblat", X.id, "voice"),
                                                                  ("Quibbix", Y.id, "voice"))


def twins(overlap_ms: int, own: float = 0.8):
    """Two labels of Zorblat, A over 30 s and B over 10 s, sharing `overlap_ms` of their turns, B's cosine with A
    `own` (both carry it on axis 100)."""
    second = own - 0.9 * 0.85  # their components on Zorblat's axis already give 0.9 * 0.85
    a = label("A", {1: 0.9, 100: 0.4}, rest=200, turns=[[0, 30000]])
    b = label("B", {1: 0.85, 100: second / 0.4}, rest=201, turns=[[30000 - overlap_ms, 40000 - overlap_ms]])
    return a, b


def test_a_second_label_of_a_person_is_named_too_when_close_to_the_first_and_barely_overlapping():
    a, b = twins(overlap_ms=1000)  # 10% of B's 10 s
    assert naming.cosine(a.vector, b.vector) == pytest.approx(0.8)
    out = decide([a, b])
    assert named(out["speaker_A"]) == named(out["speaker_B"]) == ("Zorblat", X.id, "voice")
    assert out["speaker_B"].ask is None and out["speaker_B"].score == pytest.approx(0.85)
    # Overlapping 10.01% of the shorter: asked, with their cosine
    a, b = twins(overlap_ms=1001)
    out = decide([a, b])["speaker_B"]
    assert out.ask.too and out.ask.twin == pytest.approx(0.8) and out.ask.twin_label == "speaker_A" and out.by is None
    # Not overlapping, but their cosine under the twin score
    a, b = twins(overlap_ms=0, own=0.6)
    twin = naming.cosine(a.vector, b.vector)
    assert decide([a, b], twin_min_score=twin)["speaker_B"].by == "voice"
    assert decide([a, b], twin_min_score=math.nextafter(twin, 1))["speaker_B"].ask.twin == twin
    assert decide([a, b], twin_min_score=0.6, twin_max_overlap_share=0)["speaker_B"].by == "voice"


def test_the_overlap_is_a_share_of_the_shorter_labels_time_each_counted_once():
    assert naming.overlap_share([[0, 30000]], [[29000, 39000]]) == 0.1
    # B's own turns overlap each other: its time is 10 s, not 15
    assert naming.overlap_share([[0, 30000]], [[29000, 34000], [29000, 39000]]) == 0.1
    assert naming.overlap_share([[0, 1000]], []) == 0.0 and naming.overlap_ms([[0, 10], [20, 30]], [[5, 25]]) == 10


def test_the_users_decisions_are_kept_whatever_the_voices():
    a, b, c = label("A", {1: 0.9}), label("B", {2: 0.9}), label("C", {3: 0.9})
    decisions = {"speaker_A": Decision(person=Y.id, name="Quibbix"), "speaker_B": Decision(name="Trellum"),
                 "speaker_C": Decision(unnamed=True)}
    out = decide([a, b, c], decisions=decisions)
    assert named(out["speaker_A"]) == ("Quibbix", Y.id, "you")
    assert named(out["speaker_B"]) == ("Trellum", None, "you") and named(out["speaker_C"]) == ("Speaker C", None, "you")
    assert all(o.ask is None and o.score is None for o in out.values())


def test_a_person_the_user_named_is_assigned_and_a_label_that_passes_for_them_is_a_twin_or_asked():
    # The user named A Zorblat; B passes for Zorblat too
    a, b = twins(overlap_ms=0)
    decisions = {"speaker_A": Decision(person=X.id, name="Zorblat")}
    out = decide([a, b], decisions=decisions)
    assert named(out["speaker_A"]) == ("Zorblat", X.id, "you") and named(out["speaker_B"]) == ("Zorblat", X.id,
                                                                                                "voice")
    # A label named by the user without a vector: nothing to compare with, so asked
    out = decide([label("A", None), b], decisions=decisions)
    assert out["speaker_B"].ask == Ask([X.id], ["Zorblat"], [pytest.approx(0.85)], too=True, twin=None)
    # The user may name several labels one person
    both = {**decisions, "speaker_B": Decision(person=X.id, name="Zorblat")}
    assert [o.by for o in decide([a, b], decisions=both).values()] == ["you", "you"]
    # A third that passes for them is compared with the closest of those labels: B, not A
    a = label("A", {1: 0.5}, rest=200, turns=[[0, 30000]])
    b = label("B", {1: 0.9, 101: 0.4}, rest=201, turns=[[30000, 60000]])
    c = label("C", {1: 0.85, 101: 0.3}, rest=202, turns=[[100000, 130000]])
    assert naming.cosine(c.vector, a.vector) < LIMITS.twin_min_score <= naming.cosine(c.vector, b.vector)
    assert named(decide([a, b, c], decisions=both)["speaker_C"]) == ("Zorblat", X.id, "voice")


def test_a_refused_person_and_a_tombstoned_one_are_never_proposed_for_that_label():
    a = label("A", {1: 0.78, 2: 0.6})
    for decision in (Decision(refused=(X.id,)), Decision(removed=(X.id,))):
        out = decide([a], decisions={"speaker_A": decision})["speaker_A"]
        assert named(out) == ("Quibbix", Y.id, "voice") and out.score == pytest.approx(0.6)
    # Refusing both: no candidate left over the ask floor
    out = decide([a], decisions={"speaker_A": Decision(refused=(X.id,), removed=(Y.id,))})["speaker_A"]
    assert (out.by, out.ask) == (None, None)
    # A refusal on another label changes nothing here
    assert decide([a], decisions={"speaker_B": Decision(refused=(X.id,))})["speaker_A"].person == X.id


def test_an_id_the_library_does_not_know_keeps_the_name_written_with_it():
    out = decide([label("A", {1: 0.9})], decisions={"speaker_A": Decision(person="f" * 32, name="Grozzik")})
    assert named(out["speaker_A"]) == ("Grozzik", "f" * 32, "you") and out["speaker_A"].unknown
    assert not decide([label("A", None)], decisions={"speaker_A": Decision(person=X.id, name="old")})[
        "speaker_A"].unknown
