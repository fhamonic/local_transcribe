"""Words to speakers (speakers.attach) rule by rule, against Milestone 0's word rule on random words and turns, and the
letters, seconds and names of the speakers."""
import math
import random
import re
from dataclasses import replace

import pytest

from local_transcribe import cue_units, diarize, settings, speakers, srt
from local_transcribe.transcript import Word, sentence_labels, sentences, speaker_starts, split_on_punctuation

S1, S2, S3 = "speaker_1", "speaker_2", "speaker_3"


def at(*anchors, text=" mot"):
    """One word per anchor (ms): it starts 5 ms before it and ends where it starts, so MIN_SPAN_MS puts its anchor
    there whatever the next word does."""
    return [Word(text, x - 5, x - 5, 1.0) for x in anchors]


def attach(words, exclusive, overlapping=None):
    return speakers.attach(words, exclusive, exclusive if overlapping is None else overlapping)


def labels(words, exclusive, overlapping=None):
    return attach(words, exclusive, overlapping).labels


def counted(att, *names):
    return [att.counts[n] for n in names]


@pytest.mark.parametrize("start, end, next_start, anchor", [
    (1000, 1400, None, 1200),
    (1000, 1015, None, 1007.5),
    (1000, 1400, 1300, 1150),  # the next word starts before this one ends
    (1000, 900, None, 1005),  # an end before the start
    (1000, 1003, None, 1005),
    (1000, 1400, 1004, 1005),  # the next word starts within 10 ms
    (1000, 1400, 800, 1005),  # the next word starts before this one
])
def test_the_anchor_is_the_middle_of_the_word_until_the_next_one(start, end, next_start, anchor):
    words = [Word(" un", start, end, 1.0)] + ([Word(" deux", next_start, next_start, 1.0)] if next_start else [])
    assert speakers.anchor(words, 0) == anchor


def test_a_hosts_anchor_stops_at_the_next_words_start_even_a_punctuation_words():
    # " oui" runs to 2000, but "," starts at 1100: the anchor is 1050, in S1's turn, not 1500, in S2's
    words = [Word(" oui", 1000, 2000, 1.0), Word(",", 1100, 1100, 1.0), Word(" donc", 3000, 3000, 1.0)]
    assert labels(words, {S1: [[0.0, 1.2]], S2: [[1.2, 2.5]]}) == [S1, S1, S1]


def test_a_turn_holds_an_anchor_from_its_start_to_just_before_its_end():
    exclusive = {S1: [[1.0, 2.0]], S2: [[2.0, 3.0]], S3: [[5.0, 6.0]]}
    att = attach(at(1000, 1999, 2000, 6000), exclusive)
    assert att.labels == [S1, S1, S2, S3]
    assert counted(att, "in_turn", "nearest") == [3, 1]  # 6000 is S3's end: nearest, at 0 ms


def test_turn_times_are_rounded_to_the_millisecond():
    # 1.001 * 1000 is 1000.9999999999999: truncated, the anchor at 1000 would fall in S2's turn
    assert labels(at(1000, 1001), {S1: [[0.5, 1.001]], S2: [[1.001, 2.0]]}) == [S1, S2]


@pytest.mark.parametrize("anchor, label", [(2500, S1), (2501, None), (500, S1), (499, None)])
def test_the_nearest_turn_is_taken_up_to_500_ms_away(anchor, label):
    att = attach(at(anchor), {S1: [[1.0, 2.0]]})
    assert att.labels == [label]
    assert counted(att, "nearest", "unlabelled") == ([1, 0] if label else [0, 1])


@pytest.mark.parametrize("anchor, label", [(2500, S1), (2501, S2), (2499, S1)])
def test_between_two_turns_the_nearer_is_taken_and_the_one_before_on_a_tie(anchor, label):
    assert labels(at(anchor), {S1: [[1.0, 2.0]], S2: [[3.0, 4.0]]}) == [label]


def test_half_a_millisecond_decides_between_two_turns():
    # " un" spans 2495 to 2506: its anchor is 2500.5, 500.5 ms after S1 and 499.5 ms before S2
    assert speakers.anchor([Word(" un", 2495, 2506, 1.0)], 0) == 2500.5
    assert labels([Word(" un", 2495, 2506, 1.0)], {S1: [[1.0, 2.0]], S2: [[3.0, 4.0]]}) == [S2]


@pytest.mark.parametrize("comma_end, start, label", [(1800, 3800, S1), (1800, 3801, None), (9000, 5000, S1)])
def test_a_word_far_from_every_turn_joins_the_host_before_it_across_2_s_at_most(comma_end, start, label):
    # The first group ends where its comma does: the gap runs from there to the next host's start (in the last case,
    # word times that go back, from 9000 to 5000)
    words = [Word(" oui", 1495, 1495, 1.0), Word(",", 1500, comma_end, 1.0), Word(" donc", start, start, 1.0)]
    att = attach(words, {S1: [[1.0, 1.6]]})
    assert att.labels == [S1, S1, label]
    assert counted(att, "in_turn", "joined", "unlabelled", "unit") == [1, 1 if label else 0, 0 if label else 1, 1]


@pytest.mark.parametrize("end, label", [(1495, S1), (1494, None)])
def test_a_word_before_every_labelled_host_joins_the_first_one_across_2_s_at_most(end, label):
    words = [Word(" alors", end - 300, end, 1.0), Word(" oui", 3495, 3495, 1.0)]  # the second starts at 3495
    att = attach(words, {S1: [[3.0, 4.0]]})
    assert att.labels == [label, S1]
    assert counted(att, "in_turn", "joined", "unlabelled") == [1, 1 if label else 0, 0 if label else 1]


def test_a_joined_word_is_not_joined_to():
    # Each word is 2 s after the one before: the second joins the first, the third would only join the second
    words = [Word(" un", 1495, 1495, 1.0), Word(" deux", 3495, 3495, 1.0), Word(" trois", 5495, 5495, 1.0)]
    after, before = attach(words, {S1: [[1.0, 2.0]]}), attach(words, {S1: [[5.0, 6.0]]})
    assert after.labels == [S1, S1, None] and before.labels == [None, S1, S1]
    assert counted(after, "joined", "unlabelled") == counted(before, "joined", "unlabelled") == [1, 1]


@pytest.mark.parametrize("times, exclusive", [((1495, 2700, 2900), {S1: [[1.0, 1.6]]}),
                                              ((1600, 1800, 3495), {S1: [[3.0, 4.0]]})])
def test_every_word_of_a_stretch_joins_the_same_labelled_host(times, exclusive):
    # Both words without a turn are within 2 s of the labelled one, after it or before it
    words = [Word(text, t, t, 1.0) for text, t in zip((" un", " deux", " trois"), times)]
    att = attach(words, exclusive)
    assert att.labels == [S1, S1, S1] and counted(att, "joined", "unlabelled") == [2, 0]


@pytest.mark.parametrize("words, exclusive, expected", [
    # After: the labelled group ends at its latest time, a word's start or end, whichever word it is
    ([(" oui", 1495, 1495), (",", 1800, 1500), (" donc", 3800, 3800)], {S1: [[1.0, 1.6]]}, [S1, S1, S1]),
    ([(" oui", 1495, 3000), (",", 1500, 1500), (" donc", 5000, 5000)], {S1: [[1.0, 1.6]]}, [S1, S1, S1]),
    # Before: so does the group without a turn
    ([(" alors", 1000, 1200), (",", 1495, 1495), (" oui", 3495, 3495)], {S1: [[3.0, 4.0]]}, [S1, S1, S1]),
    # A host after an opening « starts where it does, not where its group does: 2105 ms, then 2095 ms
    ([(" oui", 1495, 1495), (" «", 3400, 3400), (" non", 3600, 3600)], {S1: [[1.0, 1.6]]}, [S1, None, None]),
    ([(" alors", 1100, 1400), (" «", 3300, 3300), (" oui", 3495, 3495)], {S1: [[3.0, 4.0]]}, [None, S1, S1]),
])
def test_a_join_runs_from_the_end_of_a_group_to_the_start_of_a_host(words, exclusive, expected):
    assert labels([Word(text, start, end, 1.0) for text, start, end in words], exclusive) == expected


def test_without_any_labelled_word_no_word_has_a_speaker():
    att = attach(at(1000, 1500), {S1: [[5.0, 6.0]]})
    assert att.labels == [None, None] and counted(att, "unlabelled", "joined") == [2, 0]
    assert attach([], {S1: [[5.0, 6.0]]}).counts == dict.fromkeys(speakers.COUNTS, 0)


def groups(texts):
    return [[texts[i] for i in g] for g in speakers.units([Word(t, 0, 0, 1.0) for t in texts])]


@pytest.mark.parametrize("texts, expected", [
    ([" Vraiment", " ?", " Oui", ",", " bien", " sûr", "."],
     [[" Vraiment", " ?"], [" Oui", ","], [" bien"], [" sûr", "."]]),
    ([" Il", " dit", " «", " non", " »", " puis"], [[" Il"], [" dit"], [" «", " non", " »"], [" puis"]]),
    ([" Il", " dit", ' "', " non", ' "', " puis", ' "', " oui"],
     [[" Il"], [" dit"], [' "', " non", ' "'], [" puis"], [' "', " oui"]]),
    ([" ♪", " ♪", " ♪", " Bon", "jour", " ..."], [[" ♪", " ♪", " ♪", " Bon", "jour", " ..."]]),
    ([" :", " Alors", " oui", " !"], [[" :", " Alors"], [" oui", " !"]]),  # the first and last words
    # A sentence starts a group: the closing « » » stays with its sentence, " «" opens the next one
    ([" Fin", " !", " »", " «", " Non", "."], [[" Fin", " !", " »"], [" «", " Non", "."]]),
    # srt.cues() leaves blank words out: one goes with the group before it, or the next at its sentence's start
    ([" ", " oui", " ", " ?", " non"], [[" ", " oui", " ", " ?"], [" non"]]),
    ([], []),
])
def test_units_are_the_groups_srt_never_splits(texts, expected):
    assert groups(texts) == expected


def test_a_group_takes_its_hosts_label_its_first_word_with_a_letter_or_digit():
    # " «" and " ?" have their anchors in S1's turn, but their groups' hosts, " non" and " Vraiment", in S2's
    words = [Word(" Il", 0, 200, 1.0), Word(" dit", 200, 400, 1.0), Word(" «", 1900, 1900, 1.0),
             Word(" non", 2100, 2300, 1.0), Word(" »", 2300, 2300, 1.0), Word(" Vraiment", 2500, 2900, 1.0),
             Word(" ?", 1000, 1000, 1.0)]
    att = attach(words, {S1: [[0.0, 2.0]], S2: [[2.0, 3.0]]})
    assert att.labels == [S1, S1, S2, S2, S2, S2, S2]
    assert counted(att, "in_turn", "unit") == [4, 3]


def test_a_group_without_a_letter_is_hosted_by_its_first_word():
    words = [Word(" Oui", 0, 200, 1.0), Word(".", 200, 200, 1.0), Word(" ♪", 2995, 2995, 1.0),
             Word(" ♪", 1000, 1000, 1.0)]
    assert labels(words, {S1: [[0.0, 2.0]], S2: [[2.0, 4.0]]}) == [S1, S1, S2, S2]


def test_overlap_labels_are_the_other_labels_speaking_at_the_hosts_anchor():
    exclusive = {S1: [[0.0, 4.0]], S2: [], S3: [[4.0, 5.0]]}
    overlapping = {S1: [[0.0, 4.0]], S3: [[1.0, 2.0], [4.0, 5.0]], S2: [[1.5, 3.0]]}
    words = at(500, 1000, 1700, 2000, 2999, 3000, 4500) + [Word(",", 3100, 3100, 1.0)]
    att = attach(words, exclusive, overlapping)
    assert att.labels == [S1, S1, S1, S1, S1, S1, S3, S3]
    assert att.overlaps == [[], [S3], [S2, S3], [S2], [S2], [], [], []]
    assert att.counts["overlapped"] == 4


def test_a_words_overlap_labels_are_its_hosts():
    words = [Word(" oui", 1000, 1200, 1.0), Word(",", 2600, 2600, 1.0)]
    att = attach(words, {S1: [[0.0, 3.0]]}, {S1: [[0.0, 3.0]], S2: [[0.9, 1.5]]})
    assert att.overlaps == [[S2], [S2]] and att.counts["overlapped"] == 2
    assert att.overlaps[0] is not att.overlaps[1]


def test_a_word_without_a_label_has_every_label_speaking_at_its_anchor():
    # Not from NeMo, whose exclusive turns cover all its turns: the rule for a word without a label
    att = attach(at(1500, 9000), {S1: [], S2: []}, {S2: [[1.0, 2.0]], S1: [[1.2, 2.0]]})
    assert att.labels == [None, None] and att.overlaps == [[S1, S2], []]


def runs_of(*hosts):
    """Words from a list of (label, how many hosts), one host every 100 ms, each with a comma after it; and exclusive
    turns that give each run its label."""
    words, exclusive, t = [], {}, 0
    for label, n in hosts:
        start = t
        for _ in range(n):
            words += [Word(" mot", t + 20, t + 40, 1.0), Word(",", t + 40, t + 40, 1.0)]
            t += 100
        if label is not None:
            exclusive.setdefault(label, []).append([start / 1000, t / 1000])
    return words, exclusive


@pytest.mark.parametrize("hosts, short", [
    ([(S1, 3), (S2, 1), (S1, 3)], 1),
    ([(S1, 3), (S2, 2), (S1, 3)], 1),
    ([(S1, 3), (S2, 3), (S1, 3)], 0),
    ([(S2, 1), (S1, 3), (S2, 2)], 0),  # the first and last runs
    ([(S1, 3), (S2, 1), (S3, 1), (S1, 3)], 2),
])
def test_short_runs_are_runs_of_one_or_two_hosts_between_two_other_runs(hosts, short):
    words, exclusive = runs_of(*hosts)
    att = attach(words, exclusive)
    assert att.counts["short_runs"] == short and att.counts["short_runs_in_overlap"] == 0
    assert att.counts["unit"] == len(words) // 2  # the commas, which do not count as hosts


def test_a_run_without_a_label_is_not_a_short_run_but_ends_one():
    # The host at 3400 is 3 s from any turn and from the group before it
    words = [w for t in (0, 100, 200, 300, 3400, 6000, 6100, 6200)
             for w in (Word(" mot", t + 20, t + 40, 1.0), Word(",", t + 40, t + 40, 1.0))]
    att = attach(words, {S1: [[0.0, 0.3], [6.0, 6.3]], S2: [[0.3, 0.4]]})
    assert att.labels[::2] == [S1, S1, S1, S2, None, S1, S1, S1]
    assert counted(att, "short_runs", "unlabelled") == [1, 1]


def test_a_short_run_with_overlap_labels_is_counted_apart():
    words, exclusive = runs_of((S1, 3), (S2, 2), (S1, 3), (S2, 1), (S1, 1))
    overlapping = {S1: [[0.0, 0.8]], S2: [[0.3, 0.5], [0.4, 0.42], [0.8, 0.9]]}  # S1 speaks under S2's first run
    att = attach(words, exclusive, overlapping)
    assert counted(att, "short_runs", "short_runs_in_overlap", "overlapped") == [2, 1, 4]  # 2 hosts, 2 commas


def test_a_short_run_is_in_overlap_when_any_of_its_words_is():
    words, exclusive = runs_of((S1, 3), (S2, 2), (S1, 3))
    overlapping = {S1: [[0.0, 0.3], [0.42, 0.8]], S2: [[0.3, 0.5]]}  # S1 speaks under S2's second host only
    att = attach(words, exclusive, overlapping)
    assert counted(att, "short_runs", "short_runs_in_overlap", "overlapped") == [1, 1, 2]


def test_letters_go_by_exclusive_speech_then_first_piece_then_label():
    assert speakers.letters({S1: [[0.0, 1.0]], S2: [[1.0, 4.0]], S3: [[5.0, 6.5]]}) == {S2: "A", S3: "B", S1: "C"}
    ties = speakers.letters({S1: [[5.0, 6.0]], "speaker_4": [], S2: [[0.0, 0.5], [2.0, 2.5]], S3: []})
    assert ties == {S2: "A", S1: "B", S3: "C", "speaker_4": "D"} and list(ties) == [S2, S1, S3, "speaker_4"]
    # S2's first piece is the earliest, though its last starts after S1's only one
    assert speakers.letters({S1: [[1.0, 2.0]], S2: [[0.0, 0.5], [3.0, 3.5]]}) == {S2: "A", S1: "B"}
    assert speakers.letters({}) == {}


def test_seconds_are_summed_in_milliseconds():
    # Summed in seconds, (0.2 - 0.1) + (0.3 - 0.2) is 0.19999999999999998; truncated, 1.001 * 1000 would be 1000
    assert speakers.seconds({S1: [[0.1, 0.2], [0.2, 0.3]], S2: [], S3: [[1.0, 26.7]], "speaker_4": [[0.0, 1.001]]}) == {
        S1: 0.2, S2: 0.0, S3: 25.7, "speaker_4": 1.001}


def test_names_are_the_display_names_when_two_labels_have_sentences():
    letters = {S2: "A", S1: "B", S3: "C"}
    assert speakers.names([S1, None, S2, S1], letters) == ["Speaker B", None, "Speaker A", "Speaker B"]
    assert speakers.names([S1, None, S1], letters) is None
    assert speakers.names([None, None], letters) is None and speakers.names([], letters) is None


# The reference check: Milestone 0's word rule, score.py's word_labels, on a grid of 1 ms frames built as
# listen_overlap's grid_b builds it, without numpy


def grid_b(turns, n):
    """The turn that started first keeps an overlapped frame: turns are laid down from the last start to the first."""
    grid = [None] * n
    for start, end, label in sorted(turns, key=lambda t: -t[0]):
        a, b = int(round(start * 1000)), int(round(end * 1000))
        grid[a:b] = [label] * (b - a)
    return grid


def ref_anchor(words, k):
    """score.py's anchor of word k, in ms, before it is floored to a frame: the next word is the next of all the
    words, punctuation included."""
    w = words[k]
    stop = min(w.end_ms, words[k + 1].start_ms) if k + 1 < len(words) else w.end_ms
    return (w.start_ms + max(stop, w.start_ms + 10)) / 2


def word_labels(words, grid):
    """score.py's word_labels at 1000 frames a second: the label of the anchor's frame, else of the nearest labelled
    frame within 500, the earlier on a tie. score.py's `/ 1000 * FPS` is left out: at FPS 1000 it only loses whole
    milliseconds to float error (1001 / 1000 * 1000 is 1000.9999999999999)."""
    out = []
    for k in range(len(words)):
        f = int(ref_anchor(words, k))
        if grid[f] is not None:
            out.append(grid[f])
            continue
        frames = [j for j in range(max(0, f - 500), min(len(grid), f + 501)) if grid[j] is not None]
        out.append(grid[min(frames, key=lambda j: abs(j - f))] if frames else None)
    return out


def random_words(rng, tick):
    """Up to 40 words, their times on a grid of `tick` ms, some going back or ending before they start; a few are
    punctuation, which units() groups with a word before or after it."""
    words, t = [], rng.randint(0, 1000)
    for _ in range(rng.randint(1, 40)):
        t = max(t + rng.choice([0, -300, 7, 150, 250, 400, 900, 2500]), 0)  # score.py's grid wraps a negative frame
        end = t + rng.choice([-100, 0, 1, 15, 200, 333, 5000])
        text = rng.choice([" w"] * 6 + [",", " ?", " «", " ..."])
        words.append(Word(text, tick * (t // tick), tick * (end // tick), 1.0))
    return words


def random_turns(rng, tick=1):
    """NeMo's turns over about 20 s, on a grid of `tick` ms, some starting inside the turn before."""
    turns, t = [], rng.randint(0, 1000)
    while t < 20000:
        length = rng.randint(1, 3000)
        turns.append((tick * (t // tick) / 1000, tick * ((t + length) // tick) / 1000, rng.choice("ABC")))
        t += rng.choice([length, length, length + rng.randint(1, 1500), rng.randint(0, length)])
    return turns


def overlapping_of(turns):
    out = {}
    for start, end, label in sorted(turns, key=lambda t: t[0]):
        out.setdefault(label, []).append([start, end])
    return out


def same_as_word_labels(words, turns):
    """attach()'s hosts get word_labels()'s labels on grid_b(), but where rule 4 and the grid part (see below), and
    attach() counts as in turn the hosts whose anchor's frame has a label."""
    att = speakers.attach(words, diarize.exclusive(turns), overlapping_of(turns))
    n = 2000 + max([int(round(e * 1000)) for _, e, _ in turns] + [max(w.start_ms, w.end_ms) for w in words])
    grid = grid_b(turns, n)
    expected = word_labels(words, grid)
    hosts = [next((i for i in g if any(ch.isalnum() for ch in words[i].text)), g.start) for g in speakers.units(words)]
    for k in hosts:
        got, want = att.labels[k], expected[k]
        if got != want:
            # Only at a whole millisecond outside every turn: the grid measures from the anchor's frame to the last
            # frame of the turn before, which starts 1 ms before the turn's end, where rule 4 measures to its end.
            # They part where that turn is exactly 500 ms away, or as far as the turn after
            x = ref_anchor(words, k)
            assert x == int(x) and grid[int(x)] is None
            last = max(j for j in range(int(x)) if grid[j] is not None)
            before = x - (last + 1)
            after = min((j for j in range(int(x), n) if grid[j] is not None), default=math.inf) - x
            assert got == grid[last] and (before == 500 <= after or before == after < 500)
    assert att.counts["joined"] == 0 and att.counts["unit"] == len(words) - len(hosts)
    assert att.counts["in_turn"] == sum(1 for k in hosts if grid[int(ref_anchor(words, k))] is not None)
    assert att.counts["in_turn"] + att.counts["nearest"] == sum(1 for k in hosts if att.labels[k] is not None)


@pytest.mark.parametrize("seed", range(40))
def test_rules_2_to_4_are_milestone_0s_word_rule(seed, monkeypatch):
    rng = random.Random(seed)
    tick = 10 if seed % 2 else 1  # on 10 ms, as Whisper's word times, anchors fall on the edges more often
    turns, words = random_turns(rng, tick), random_words(rng, tick)
    monkeypatch.setattr(speakers, "JOIN_GAP_MS", -math.inf)  # no word is joined
    same_as_word_labels(words, turns)


# Milliseconds that floating point stores just under themselves: int(1.001 * 1000) is 1000
UNDER = [v for v in range(25000) if int(v / 1000 * 1000) != v]
# Where anchors go around each bound: 500 ms before it, at it, 500 ms after it
EDGES = ([-501, -500.5, -500, -499.5], [-1, -0.5, 0, 0.5, 1], [499.5, 500, 500.5, 501])


def edge_turns(rng):
    """Turns over about 20 s whose bounds fall on multiples of 250 ms, some a millisecond off (an odd gap between two
    turns puts the tie on a half millisecond) or on a millisecond of UNDER; some start with or inside the one before."""
    turns, t = [], 250 * rng.randint(0, 4)
    while t < 20000:
        end = t + 250 * rng.randint(1, 6) + rng.choice([0, 0, 1, -1])
        if rng.random() < 0.3:
            end = min([v for v in UNDER if v > t] + [end])
        turns.append((t / 1000, end / 1000, rng.choice("ABC")))
        t = rng.choice([end, end, end + 250 * rng.randint(1, 4) + rng.choice([0, 1]), t + 250 * rng.randint(0, 3)])
    return turns


def edge_words(rng, turns):
    """One-word groups whose anchors fall on the rules' edges: around each bound of `turns` (one place out of each
    group of EDGES) and midway between two bounds; returns the words and their anchors."""
    bounds = sorted({round(x * 1000) for start, end, _ in turns for x in (start, end)})
    targets = sorted([b + rng.choice(edge) for b in bounds for edge in EDGES]
                     + [(a + b) / 2 for a, b in zip(bounds, bounds[1:]) if b - a <= 1001])
    words, anchors = [], []
    for x in targets:
        if x >= 10 and (not anchors or x >= anchors[-1] + 12):
            # A word that ends where it starts has its anchor 5 ms after its start; one of 11 ms, 5.5 ms after, when
            # the next word starts after it ends
            m = math.floor(x)
            words.append(Word(" w", m - 5, m - 5 if x == m else m + 6, 1.0))
            anchors.append(x)
    return words, anchors


@pytest.mark.parametrize("seed", range(40))
def test_rules_2_to_4_are_milestone_0s_word_rule_at_the_edges(seed, monkeypatch):
    rng = random.Random(seed)
    turns = edge_turns(rng)
    words, anchors = edge_words(rng, turns)
    assert [ref_anchor(words, k) for k in range(len(words))] == anchors
    monkeypatch.setattr(speakers, "JOIN_GAP_MS", -math.inf)
    same_as_word_labels(words, turns)


@pytest.mark.parametrize("turns, anchor, rule_4, grid", [
    ([(1.0, 2.0, S1)], 2500, S1, None),
    ([(1.0, 2.0, S1), (3.0, 4.0, S2)], 2500, S1, S2),
    ([(1.0, 2.0, S1), (2.6, 3.0, S2)], 2300, S1, S2),
])
def test_rule_4_and_the_grid_part_only_as_the_reference_check_allows(turns, anchor, rule_4, grid):
    # The turn before is exactly 500 ms away (and the one after no nearer), or as far as the one after
    assert speakers.attach(at(anchor), diarize.exclusive(turns), overlapping_of(turns)).labels == [rule_4]
    assert word_labels(at(anchor), grid_b(turns, 5000)) == [grid]


def spoken_words(rng):
    """Words with spaced punctuation, quotes and music notes as Whisper writes them, and blank words."""
    vocab = "alors je lui ai dit pourquoi partir si tôt le matin".split()
    words, t = [], 0
    for _ in range(rng.randint(0, 60)):
        t += rng.choice([0, -200, 100, 300, 300, 800, 2500])
        if rng.random() < 0.6:
            text = " " + rng.choice(vocab)
        else:
            text = rng.choice([" ?", " !", ",", ".", " :", " «", " »", ' "', " ♪", " ...", " ", "s"])
        words.append(Word(text, t, t + rng.choice([-50, 0, 150, 400]), 1.0))
    return words


@pytest.mark.parametrize("seed", range(40))
def test_a_speaker_change_never_splits_what_srt_keeps_together(seed):
    rng = random.Random(seed)
    words = spoken_words(rng)
    turns = random_turns(rng) if seed % 4 else []
    att = speakers.attach(words, diarize.exclusive(turns), overlapping_of(turns))
    counts = att.counts
    assert list(counts) == list(speakers.COUNTS) and all(type(v) is int for v in counts.values())
    assert sum(counts[k] for k in ("in_turn", "nearest", "joined", "unlabelled", "unit")) == len(words)
    texts = [w.text for w in words]
    punctuation = split_on_punctuation(texts)
    starts = speaker_starts(texts, att.labels)
    for first, end in zip(punctuation, punctuation[1:] + [len(words)]):
        spoken = [i for i in range(first, end) if texts[i].strip()]
        allowed = {spoken[u.start] for u in cue_units.split([texts[i] for i in spoken])}
        assert all(c in allowed for c in starts if first < c < end)
    cut = sentences(words, starts)
    if len(set(att.labels) - {None}) >= 2:
        assert all(len(set(att.labels[s.first:s.last + 1])) == 1 for s in cut)
    names = speakers.names(sentence_labels(cut, att.labels), speakers.letters(diarize.exclusive(turns)))
    for k, s in enumerate(cut):
        if s.first not in punctuation:  # its cue starts at a speaker change
            line = srt.cues(words, [s], None if names is None else [names[k]])[0].lines[0]
            assert re.sub(r"^Speaker [A-Z]: ", "", line)[0] not in "?!:;»,"


WIDTHS = settings.SECTIONS["subtitles"]["max_line"].metadata["range"]  # max_line's allowed range


@pytest.mark.parametrize("width", [WIDTHS[0], 60, WIDTHS[1]])
@pytest.mark.parametrize("seed", range(8))
def test_at_every_allowed_width_a_speaker_change_never_splits_what_srt_keeps_together(width, seed):
    # As at 42 above, with the longest name that width allows: half the line with ": "
    rng = random.Random(seed)
    words = spoken_words(rng)
    turns = random_turns(rng)
    att = speakers.attach(words, diarize.exclusive(turns), overlapping_of(turns), width=width)
    texts = [w.text for w in words]
    punctuation = split_on_punctuation(texts)
    starts = speaker_starts(texts, att.labels)
    for first, end in zip(punctuation, punctuation[1:] + [len(words)]):
        spoken = [i for i in range(first, end) if texts[i].strip()]
        allowed = {spoken[u.start] for u in cue_units.split([texts[i] for i in spoken], width)}
        assert all(c in allowed for c in starts if first < c < end)
    name = "x" * (width // 2 - 4) + " {letter}"
    cut = sentences(words, starts)
    names = speakers.names(sentence_labels(cut, att.labels), speakers.letters(diarize.exclusive(turns)), name)
    layout = replace(settings.DEFAULTS.subtitles, max_line=width)
    for k, s in enumerate(cut):
        if s.first not in punctuation:
            line = srt.cues(words, [s], None if names is None else [names[k]], layout)[0].lines[0]
            assert re.sub(r"^x* [A-Z]: ", "", line)[0] not in "?!:;»,"
