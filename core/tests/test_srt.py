import random

import pytest

from local_transcribe import srt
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
