import random
import re
from dataclasses import replace

import pytest

from local_transcribe import settings, srt
from local_transcribe.transcript import Word, join, sentences


def words_of(text, start_ms=0, step_ms=300):
    """One Word per space-separated token, each step_ms long."""
    return [Word(" " + t, start_ms + i * step_ms, start_ms + i * step_ms + step_ms - 50, 1.0)
            for i, t in enumerate(text.split())]


def cues_of(words):
    return srt.cues(words, sentences(words))


def test_timestamp():
    assert srt.timestamp(0) == "00:00:00,000"
    assert srt.timestamp(3_723_045) == "01:02:03,045"


def test_wrap_balances_two_lines_and_refuses_what_does_not_fit():
    assert srt.wrap("short") == ["short"]
    assert srt.wrap("ask not what your country can do for you, ask what you") == [
        "ask not what your country", "can do for you, ask what you"]
    assert srt.wrap("x" * 43) is None
    assert srt.wrap(" ".join(["word"] * 30)) is None


@pytest.mark.parametrize("text, lines", [
    ("Il m'a dit une chose très simple : on part demain matin tôt",
     ["Il m'a dit une chose très", "simple : on part demain matin tôt"]),
    ("Elle dit « je reviens demain » puis il est parti en courant",
     ["Elle dit « je reviens demain »", "puis il est parti en courant"]),
    ("Il appelle ça la méthode des « petits pas » et ça marche bien",
     ["Il appelle ça la méthode des", "« petits pas » et ça marche bien"]),
    ('Elle a dit " je reviens demain " puis il est parti en courant',
     ['Elle a dit " je reviens demain "', "puis il est parti en courant"]),
    ('Il appelle ça la méthode des " petits pas " et ça marche bien',
     ["Il appelle ça la méthode des", '" petits pas " et ça marche bien']),
    ("Il ne fallait surtout pas y toucher ; et maintenant tout est cassé",
     ["Il ne fallait surtout pas y toucher ;", "et maintenant tout est cassé"]),
    ("Il ne fallait surtout pas y toucher ! Et maintenant tout est cassé",
     ["Il ne fallait surtout pas y toucher !", "Et maintenant tout est cassé"]),
])
def test_wrap_keeps_spaced_punctuation_with_its_word(text, lines):
    assert srt.wrap(text) == lines


def test_a_short_sentence_is_one_cue_and_lasts_at_least_a_second():
    words = words_of("Oui.")
    cues = cues_of(words)
    assert len(cues) == 1 and cues[0].lines == ["Oui."]
    assert cues[0].end_ms - cues[0].start_ms == srt.MIN_CUE_MS


def test_a_long_sentence_is_cut_after_a_comma_and_every_cue_fits():
    words = words_of("And so, my fellow Americans, ask not what your country can do for you, "
                     "ask what you can do for your country and what together we can do for the freedom of man.",
                     step_ms=450)
    cues = cues_of(words)
    assert len(cues) > 1
    assert cues[0].lines[-1].endswith(",")
    for c in cues:
        assert len(c.lines) <= srt.MAX_LINES and all(len(line) <= srt.MAX_LINE for line in c.lines)
        assert c.end_ms - c.start_ms <= srt.MAX_CUE_MS
    assert " ".join(" ".join(c.lines) for c in cues).split() == [w.text.strip() for w in words]


def test_the_cut_can_fall_after_the_last_word_that_fits():
    words = words_of("alphabet bravosix charlie7 deltaxy, echoecho foxtrot1 golfgolf hotelxy, "
                     "indiaxyz julietxy kiloxyz.")
    assert [c.lines for c in cues_of(words)] == [
        ["alphabet bravosix charlie7 deltaxy,", "echoecho foxtrot1 golfgolf hotelxy,"], ["indiaxyz julietxy kiloxyz."]]


def test_a_comma_too_early_in_a_full_cue_is_not_where_it_is_cut():
    words = words_of("Bon, je pense que nous allons partir demain matin vers huit heures avec toute la famille au "
                     "complet pour les vacances.")
    assert [c.lines for c in cues_of(words)] == [
        ["Bon, je pense que nous allons partir", "demain matin vers huit heures avec toute"],
        ["la famille au complet pour les vacances."]]


def test_what_follows_the_comma_gets_its_own_cue_when_the_next_word_is_too_late_for_it():
    words = [Word(" Un,", 0, 0, 1.0), Word(" deux", 300, 300, 1.0), Word(" trois", 600, 600, 1.0),
             Word(" quatre.", 9000, 9000, 1.0)]
    assert [c.lines for c in cues_of(words)] == [["Un,"], ["deux trois"], ["quatre."]]


def test_a_french_sentence_keeps_its_spaced_punctuation_with_the_word_before():
    # Whisper writes " ?", " :" and " »" as words of their own; none may start a cue or a line
    words = words_of("Alors je lui ai demandé pourquoi il voulait absolument partir si tôt le matin ? "
                     "Il m'a dit une chose très simple : on part demain matin tôt. "
                     "Elle dit « je reviens demain » puis il est parti en courant.")
    assert [c.lines for c in cues_of(words)] == [
        ["Alors je lui ai demandé pourquoi il", "voulait absolument partir si tôt le"],
        ["matin ?"],
        ["Il m'a dit une chose très", "simple : on part demain matin tôt."],
        ["Elle dit « je reviens demain »", "puis il est parti en courant."]]


@pytest.mark.parametrize("continuation", [",", "s"])
def test_a_word_written_without_a_space_stays_with_the_word_before(continuation):
    head = words_of("Alors je lui ai demandé pourquoi il voulait absolument partir si tôt le samedi")
    t = head[-1].end_ms
    words = head + [Word(continuation, t, t, 1.0)] + words_of("puis il est parti.", start_ms=t + 300)
    assert [c.lines for c in cues_of(words)] == [
        ["Alors je lui ai demandé pourquoi il", "voulait absolument partir si tôt le"],
        [f"samedi{continuation} puis il est parti."]]


def test_a_quote_closed_in_the_next_cue_is_still_a_closing_quote():
    words = words_of('Le gardien nous a dit hier " la porte du jardin est fermée depuis hier soir et personne ne '
                     'sait pourquoi " puis il est reparti.')
    assert [c.lines for c in cues_of(words)] == [
        ['Le gardien nous a dit hier " la porte', "du jardin est fermée depuis hier soir et"],
        ['personne ne sait pourquoi "', "puis il est reparti."]]


def test_a_straight_quote_left_open_does_not_carry_into_the_next_sentence():
    words = words_of('Il dit " oui. Elle a dit " je reviens demain " puis il est parti en courant.')
    assert [c.lines for c in cues_of(words)] == [
        ['Il dit " oui.'], ['Elle a dit " je reviens demain "', "puis il est parti en courant."]]


@pytest.mark.parametrize("text", ["Oui" + " ..." * 40, "♪ " * 40 + "la."])
def test_a_long_run_of_punctuation_is_still_cut_into_lines(text):
    cues = cues_of(words_of(text, step_ms=100))
    assert all(len(c.lines) <= srt.MAX_LINES and all(len(line) <= srt.MAX_LINE for line in c.lines) for c in cues)
    assert " ".join(" ".join(c.lines) for c in cues).split() == text.split()


def test_a_word_too_long_for_a_line_keeps_its_punctuation():
    assert [c.lines for c in cues_of(words_of("x" * 43 + " ?"))] == [["x" * 43 + " ?"]]


def test_a_cue_lasts_at_most_the_maximum_even_for_one_word():
    assert [(c.start_ms, c.end_ms) for c in cues_of([Word(" Bonjour.", 1000, 21000, 1.0)])] == [(1000, 8000)]
    cues = cues_of([Word(" Un", 1000, 1000, 1.0), Word(" deux.", 1300, 21000, 1.0)])
    assert [(c.start_ms, c.end_ms, c.lines) for c in cues] == [(1000, 1300, ["Un"]), (1300, 8300, ["deux."])]


def test_cues_never_run_into_the_next_one():
    words = words_of("Un. Deux. Trois.", step_ms=200)  # sentences of 0.2 s, closer than the minimum cue length
    cues = cues_of(words)
    assert [c.lines for c in cues] == [["Un."], ["Deux."], ["Trois."]]
    for a, b in zip(cues, cues[1:]):
        assert a.end_ms <= b.start_ms


@pytest.mark.parametrize("starts, expected", [
    ([1000, 1000, 1000], [(1000, 1001), (1001, 1002), (1002, 2002)]),
    ([5000, 4000, 6000], [(5000, 5001), (5001, 6000), (6000, 7000)]),
])
def test_cues_keep_the_words_order_when_word_times_go_back(starts, expected):
    words = [Word(f" {t}.", s, s, 1.0) for t, s in zip(["Alpha", "Beta", "Gamma"], starts)]
    cues = cues_of(words)
    assert [c.lines for c in cues] == [["Alpha."], ["Beta."], ["Gamma."]]
    assert [(c.start_ms, c.end_ms) for c in cues] == expected


def test_a_negative_word_time_starts_the_cue_at_zero():
    cues = cues_of([Word(" Hey.", -20, 100, 1.0)])
    assert [(c.start_ms, c.end_ms) for c in cues] == [(0, srt.MIN_CUE_MS)]
    assert srt.render(cues).startswith("1\n00:00:00,000 --> 00:00:01,000\n")


def test_blank_words_give_no_cue_and_no_time():
    assert srt.render(cues_of([Word(" ", 0, 100, 1.0)])) == ""
    words = [Word(" Oui.", 0, 100, 1.0), Word(" ", 2000, 2100, 1.0), Word(" Non.", 4000, 4100, 1.0)]
    assert [(c.start_ms, c.end_ms, c.lines) for c in cues_of(words)] == [(0, 1000, ["Oui."]), (4000, 5000, ["Non."])]


def random_transcript(rng):
    """French-like words with spaced punctuation, blank words, words too long for a line, word times that stand
    still, go back, or last far too long."""
    vocab = ("alors je lui ai demandé pourquoi il voulait absolument partir si tôt le matin avec toute la "
             "famille").split()
    words, t, after_word = [], rng.randint(-100, 2000), False
    for _ in range(rng.randint(0, 80)):
        t += rng.choice([0, -400, 150, 300, 300, 600, 3000])
        r = rng.random()
        if after_word and r < 0.1:
            texts = [rng.choice([" ?", " !", " :", " ;", " »", ","])]
        elif r < 0.15:
            texts, after_word = [" «", " " + rng.choice(vocab)], True
        elif r < 0.18:
            texts = [" "]
        elif r < 0.2:
            texts, after_word = [" " + "x" * rng.choice([43, 90])], False
        else:
            texts, after_word = [" " + rng.choice(vocab) + rng.choice(["", "", "", ",", "."])], True
        for text in texts:
            words.append(Word(text, t, t + rng.choice([-100, 0, 200, 20000]), 1.0))
    return words


def test_every_cue_is_readable_whatever_the_word_times():
    rng = random.Random(1)
    for _ in range(300):
        words = random_transcript(rng)
        cues = cues_of(words)
        srt.render(cues)
        spoken = join(w.text for w in words if w.text.strip())
        assert " ".join(" ".join(c.lines) for c in cues).split() == spoken.split()
        for c in cues:
            assert 0 <= c.start_ms < c.end_ms <= c.start_ms + srt.MAX_CUE_MS
            assert all(line and line == line.strip() for line in c.lines)
            assert len(c.lines) <= srt.MAX_LINES
            assert all(len(line) <= srt.MAX_LINE for line in c.lines) or c.lines[0].split() == [c.lines[0]]
            assert not any(line[0] in "?!:;»," or line.endswith("«") for line in c.lines)
        for a, b in zip(cues, cues[1:]):
            assert a.end_ms <= b.start_ms
            assert a.end_ms - a.start_ms >= srt.MIN_CUE_MS or a.end_ms == b.start_ms
        assert not cues or cues[-1].end_ms - cues[-1].start_ms >= srt.MIN_CUE_MS


def test_render():
    out = srt.render([srt.Cue(0, 1500, ["Bonjour."]), srt.Cue(2000, 3000, ["Ligne une", "ligne deux"])])
    assert out == "1\n00:00:00,000 --> 00:00:01,500\nBonjour.\n\n2\n00:00:02,000 --> 00:00:03,000\nLigne une\nligne deux\n\n"


def named_cues(text, names, step_ms=300):
    words = words_of(text, step_ms=step_ms)
    return [c.lines for c in srt.cues(words, sentences(words), names)]


def test_the_first_cue_of_each_speakers_run_starts_with_the_name():
    assert named_cues("Bonjour. Ça va ? Oui. Et toi ? Bien.",
                      ["Speaker A", "Speaker A", "Speaker B", "Speaker B", "Speaker A"]) == [
        ["Speaker A: Bonjour."], ["Ça va ?"], ["Speaker B: Oui."], ["Et toi ?"], ["Speaker A: Bien."]]


@pytest.mark.parametrize("names, lines", [
    (["Speaker A", None, "Speaker A"], [["Speaker A: Un."], ["Deux."], ["Speaker A: Trois."]]),
    ([None, "Speaker A", "Speaker A"], [["Un."], ["Speaker A: Deux."], ["Trois."]]),
    ([None, None, None], [["Un."], ["Deux."], ["Trois."]]),
])
def test_after_a_run_without_a_speaker_the_name_is_given_again(names, lines):
    assert named_cues("Un. Deux. Trois.", names) == lines


def test_a_sentence_without_a_cue_does_not_end_a_run():
    words = [Word(" Oui.", 0, 100, 1.0), Word(" ", 1000, 1100, 1.0), Word(" Non.", 2000, 2100, 1.0)]
    cues = srt.cues(words, sentences(words, [0, 1, 2]), ["Speaker A", "Speaker B", "Speaker A"])
    assert [c.lines for c in cues] == [["Speaker A: Oui."], ["Non."]]


@pytest.mark.parametrize("text, lines", [
    # One line of 37 characters without the name, two with it
    ("Il m'a dit une chose simple ce matin.", [["Speaker A: Il m'a dit une", "chose simple ce matin."]]),
    # One cue of two lines without the name, two cues with it
    ("Il m'a dit une chose très simple : on part demain matin tôt avec toute la famille.",
     [["Speaker A: Il m'a dit", "une chose très simple :"], ["on part demain matin tôt", "avec toute la famille."]]),
    # Two lines of exactly 42 characters with the name, and no other cut that fits
    ("Il a dit une chose assez simple on partira demain matin vers seize heures.",
     [["Speaker A: Il a dit une chose assez simple", "on partira demain matin vers seize heures."]]),
    # One character more does not fit two lines with the name
    ("Il a dit une chose assez simples on partira demain matin vers seize heures.",
     [["Speaker A: Il a dit une chose assez", "simples on partira demain matin vers seize"], ["heures."]]),
])
def test_the_name_counts_in_the_first_lines_width(text, lines):
    assert len(named_cues(text, None)) == 1
    assert named_cues(text, ["Speaker A"]) == lines


def test_the_name_is_never_alone_on_a_line():
    # The first word does not fit after the name: the line runs over rather than leave the name on its own
    assert named_cues("x" * 35 + " oui.", ["Speaker A"]) == [["Speaker A: " + "x" * 35], ["oui."]]
    assert named_cues("x" * 35 + " oui.", None) == [["x" * 35 + " oui."]]


def test_only_the_first_cue_of_a_long_sentence_has_the_name_and_a_narrower_line():
    # The second cue has the whole width for its two lines: with the name's, it would need a third cue
    assert named_cues("Elle a dit que nous partirions demain matin vers huit heures avec toute la famille pour aller "
                      "voir la mer et les grands bateaux du port avant de rentrer.", ["Speaker A"], 250) == [
        ["Speaker A: Elle a dit que nous partirions", "demain matin vers huit heures avec toute"],
        ["la famille pour aller voir la mer et les", "grands bateaux du port avant de rentrer."]]


@pytest.mark.parametrize("notes, named, unnamed", [
    (20, [["Speaker A: " + "♪ " * 15 + "♪", "♪ ♪ ♪ ♪ Bonjour."]], [["♪ " * 19 + "♪", "Bonjour."]]),
    # Only the first line has the name: the second holds 21 notes
    (40, [["Speaker A: " + "♪ " * 15 + "♪", "♪ " * 20 + "♪"], ["♪ ♪ ♪ Bonjour."]],
     [["♪ " * 20 + "♪", "♪ " * 18 + "♪"], ["Bonjour."]]),
])
def test_a_run_without_letters_after_the_name_is_cut_to_leave_it_room(notes, named, unnamed):
    # After the name, 16 notes fill the line (31 characters)
    assert named_cues("♪ " * notes + "Bonjour.", ["Speaker A"], 100) == named
    assert named_cues("♪ " * notes + "Bonjour.", None, 100) == unnamed


def test_a_word_and_its_punctuation_too_long_for_the_line_after_the_name_run_over():
    # Cut before a " ...", the next line would start with it: the line runs over, by the name at most
    assert named_cues("anticonstitutionnellements ... ...", ["Speaker A"]) == [
        ["Speaker A: anticonstitutionnellements ... ..."]]


@pytest.mark.parametrize("text, starts, names, lines", [
    # The second speaker starts between the quotes: the closing one stays with the word before it
    ('Il dit " nous partirons anticonstitutionnellement " puis il est parti ici .', [0, 5], ["Speaker B", "Speaker A"],
     [['Speaker B: Il dit " nous partirons'], ['Speaker A: anticonstitutionnellement "', "puis il est parti ici ."]]),
    # So it does after a speaker who said no quote
    ('Il dit " nous partirons oui anticonstitutionnellement " puis il est parti ici .', [0, 5, 6],
     ["Speaker B", "Speaker A", "Speaker B"],
     [['Speaker B: Il dit " nous partirons'], ["Speaker A: oui"],
      ['Speaker B: anticonstitutionnellement "', "puis il est parti ici ."]]),
])
def test_a_straight_quote_opened_before_a_speaker_change_closes_after_it(text, starts, names, lines):
    words = words_of(text)
    assert [c.lines for c in srt.cues(words, sentences(words, starts), names)] == lines


def test_what_follows_a_comma_cut_after_the_name_has_the_whole_width():
    # The first cue ends at the comma; the rest fits two lines of 42 characters, not with the name before it
    assert named_cues("a, " + "x" * 20 + " " + "y" * 20 + " " + "z" * 22, ["Speaker A"]) == [
        ["Speaker A: a,"], ["x" * 20 + " " + "y" * 20, "z" * 22]]


# Written by efc895f's srt.cues, before names: without names the subtitles must not change by a byte
GOLDEN_WORDS = [
    (" Alors", 0, 300), (" je", 300, 400), (" lui", 400, 600), (" ai", 600, 700), (" demandé", 700, 1100),
    (" pourquoi", 1100, 1500), (" il", 1500, 1600), (" voulait", 1600, 1900), (" absolument", 1900, 2500),
    (" partir", 2500, 2800), (" si", 2800, 2900), (" tôt", 2900, 3200), (" le", 3200, 3300), (" matin", 3300, 3700),
    (" ?", 3700, 3650), (" Il", 4200, 4300), (" m'a", 4300, 4500), (" dit", 4500, 4700), (" une", 4700, 4800),
    (" chose", 4800, 5100), (" très", 5100, 5300), (" simple", 5300, 5700), (" :", 5700, 5700), (" on", 5800, 5900),
    (" part", 5900, 6100), (" demain", 6100, 6500), (" matin", 6500, 6900), (" tôt", 6900, 7200), (".", 7200, 7200),
    (" Elle", 9000, 9200), (" dit", 9200, 9400), (" «", 9400, 9400), (" je", 9500, 9600), (" reviens", 9600, 10000),
    (" demain", 10000, 10400), (" »", 10400, 10400), (" puis", 10500, 10700), (" il", 10700, 10800),
    (" est", 10800, 10900), (" parti", 10900, 11200), (" en", 11200, 11300), (" courant", 11300, 11800),
    (",", 11800, 11800), (" sans", 11900, 12100), (" rien", 12100, 12300), (" dire", 12300, 12600),
    (" à", 12600, 12700), (" personne", 12700, 13200), (" de", 13200, 13300), (" la", 13300, 13400),
    (" maison", 13400, 13900), (" ni", 13900, 14000), (" du", 14000, 14100), (" village", 14100, 14700),
    (".", 14700, 14700), (" Oui", 14650, 14800), (".", 14800, 14800), (" ", 15000, 15100), (" Le", 20000, 20100),
    (" gardien", 20100, 20500), (" a", 20500, 20600), (" dit", 20600, 20800), (' "', 20800, 20800),
    (" fermé", 20900, 21300), (' "', 21300, 21300), (".", 21300, 21300), (" " + "x" * 43, 22000, 30000),
    (" ?", 30000, 30000),
]
GOLDEN_SRT = (
    "1\n00:00:00,000 --> 00:00:03,300\nAlors je lui ai demandé pourquoi il\nvoulait absolument partir si tôt le\n\n"
    "2\n00:00:03,300 --> 00:00:04,200\nmatin ?\n\n"
    "3\n00:00:04,200 --> 00:00:07,200\nIl m'a dit une chose très\nsimple : on part demain matin tôt.\n\n"
    "4\n00:00:09,000 --> 00:00:11,800\nElle dit « je reviens demain »\npuis il est parti en courant,\n\n"
    "5\n00:00:11,900 --> 00:00:14,650\nsans rien dire à personne\nde la maison ni du village.\n\n"
    "6\n00:00:14,650 --> 00:00:15,650\nOui.\n\n"
    '7\n00:00:20,000 --> 00:00:21,300\nLe gardien a dit " fermé ".\n\n'
    "8\n00:00:22,000 --> 00:00:29,000\n" + "x" * 43 + " ?\n\n"
)


def test_without_names_the_subtitles_are_those_before_names_byte_for_byte():
    words = [Word(text, start, end, 1.0) for text, start, end in GOLDEN_WORDS]
    found = sentences(words)
    for names in ([], [None], [[None] * len(found)]):
        assert srt.render(srt.cues(words, found, *names)) == GOLDEN_SRT


def test_every_cue_is_readable_with_names():
    rng = random.Random(2)
    for _ in range(200):
        words = random_transcript(rng)
        found = sentences(words)
        names = [rng.choice(["Speaker A", "Speaker B", None]) for _ in found]
        cues = srt.cues(words, found, names)
        runs, previous = 0, ...  # the first cue starts a run
        for s, name in zip(found, names):
            if any(w.text.strip() for w in words[s.first:s.last + 1]):
                runs += name is not None and name != previous
                previous = name
        assert sum(1 for c in cues if re.match("Speaker [AB]: ", c.lines[0])) == runs
        lines = [[re.sub("^Speaker [AB]: ", "", c.lines[0])] + c.lines[1:] for c in cues]
        assert not any("Speaker" in line for cue in lines for line in cue)
        spoken = join(w.text for w in words if w.text.strip())
        assert " ".join(" ".join(cue) for cue in lines).split() == spoken.split()
        for c, cue in zip(cues, lines):
            assert len(c.lines) <= srt.MAX_LINES and all(line and line == line.strip() for line in cue)
            # As without names, only a word too long for a line runs over, the name before it
            assert all(len(line) <= srt.MAX_LINE for line in c.lines) or cue[0].split() == [cue[0]]
            assert not any(line[0] in "?!:;»," or line.endswith("«") for line in cue)


@pytest.mark.parametrize("width", [settings.SECTIONS["subtitles"]["max_line"].metadata["range"][0], 60,
                                   settings.SECTIONS["subtitles"]["max_line"].metadata["range"][1]])
def test_every_cue_is_readable_at_every_allowed_width_with_the_longest_name(width):
    # As at 42 above; the longest name takes half the line with ": ", and a line runs over by it at most
    layout = replace(settings.DEFAULTS.subtitles, max_line=width)
    name = "x" * (width // 2 - 4) + " A"
    rng = random.Random(3)
    for _ in range(60):
        words = random_transcript(rng)
        found = sentences(words)
        names = [rng.choice([name, "B", None]) for _ in found]
        cues = srt.cues(words, found, names, layout)
        lines = [[re.sub(f"^({name}|B): ", "", c.lines[0])] + c.lines[1:] for c in cues]
        spoken = join(w.text for w in words if w.text.strip())
        assert " ".join(" ".join(cue) for cue in lines).split() == spoken.split()
        for c, cue in zip(cues, lines):
            assert 0 <= c.start_ms < c.end_ms <= c.start_ms + srt.MAX_CUE_MS
            assert len(c.lines) <= srt.MAX_LINES and all(line and line == line.strip() for line in cue)
            assert all(len(line) <= width for line in c.lines) or cue[0].split() == [cue[0]]
            assert not any(line[0] in "?!:;»," or line.endswith("«") for line in cue)
