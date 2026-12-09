import pytest

from local_transcribe import text
from local_transcribe.transcript import Sentence


def said(*spans):
    """Sentences from (start ms, end ms, text)."""
    return [Sentence(i, i, start, end, words) for i, (start, end, words) in enumerate(spans)]


@pytest.mark.parametrize("ms, header", [(0, "[00:00:00]"), (3999, "[00:00:03]"), (3_723_045, "[01:02:03]"),
                                        (-20, "[00:00:00]"), (100 * 3_600_000, "[100:00:00]")])
def test_the_header_is_the_time_with_the_seconds_floored(ms, header):
    assert text.header(ms) == header


def test_a_speaker_change_starts_a_paragraph_headed_with_the_name():
    sentences = said((0, 2500, "Bonjour à tous, aujourd'hui on reçoit un invité."), (2600, 3000, "Bienvenue."),
                     (3500, 5000, "Merci de m'avoir invité."), (5100, 6000, "Alors, ce livre ?"))
    assert text.render(sentences, ["Speaker A", "Speaker A", "Speaker B", "Speaker A"]) == (
        "[00:00:00] Speaker A\nBonjour à tous, aujourd'hui on reçoit un invité. Bienvenue.\n\n"
        "[00:00:03] Speaker B\nMerci de m'avoir invité.\n\n"
        "[00:00:05] Speaker A\nAlors, ce livre ?\n")


@pytest.mark.parametrize("start, paragraphs", [(3999, 2), (3998, 1)])
def test_a_pause_of_2_s_starts_a_paragraph_without_repeating_the_name(start, paragraphs):
    sentences = said((0, 1999, "Un."), (start, start + 500, "Deux."))
    expected = {2: "[00:00:00] Speaker A\nUn.\n\n[00:00:03]\nDeux.\n", 1: "[00:00:00] Speaker A\nUn. Deux.\n"}
    assert text.render(sentences, ["Speaker A", "Speaker A"]) == expected[paragraphs]


@pytest.mark.parametrize("last_start, rendered", [
    (60000, "[00:00:00]\nUn. Deux. Trois. Quatre. Cinq. Six.\n\n[00:01:00]\nFin.\n"),
    (59999, "[00:00:00]\nUn. Deux. Trois. Quatre. Cinq. Six. Fin.\n"),
])
def test_a_sentence_starting_60_s_after_its_paragraphs_first_starts_a_paragraph(last_start, rendered):
    # Sentences of 10 s with no pause between them
    six = [(10000 * k, 10000 * (k + 1), t) for k, t in enumerate("Un. Deux. Trois. Quatre. Cinq. Six.".split())]
    sentences = said(*six, (last_start, last_start + 1000, "Fin."))
    assert text.render(sentences) == rendered


def test_after_a_paragraph_cut_by_time_the_next_one_counts_from_its_own_start():
    sentences = said(*[(t, t + 20000, f"Phrase {t // 20000}.") for t in range(0, 180001, 20000)])
    headers = [line for line in text.render(sentences).split("\n") if line.startswith("[")]
    assert headers == ["[00:00:00]", "[00:01:00]", "[00:02:00]", "[00:03:00]"]


@pytest.mark.parametrize("first, names", [((0, 1000), None), ((0, 30000), ["Speaker A"] + ["Speaker B"] * 7)])
def test_a_paragraph_opened_by_a_pause_or_a_speaker_counts_60_s_from_its_own_start(first, names):
    # Sentences of 10 s from 30 s on, with no pause between them, after a pause or a speaker change
    sentences = said((*first, "Un."), *[(30000 + 10000 * k, 40000 + 10000 * k, f"P{k}.") for k in range(7)])
    head = "[00:00:00] Speaker A\nUn.\n\n[00:00:30] Speaker B\n" if names else "[00:00:00]\nUn.\n\n[00:00:30]\n"
    assert text.render(sentences, names) == head + "P0. P1. P2. P3. P4. P5.\n\n[00:01:30]\nP6.\n"


def test_a_run_without_a_speaker_has_no_name_and_the_speaker_after_it_is_named_again():
    sentences = said((0, 1000, "Oui."), (1100, 1500, "♪"), (1600, 2000, "Non."))
    assert text.render(sentences, ["Speaker A", None, "Speaker A"]) == (
        "[00:00:00] Speaker A\nOui.\n\n[00:00:01]\n♪\n\n[00:00:01] Speaker A\nNon.\n")


@pytest.mark.parametrize("names", [None, [None, None, None]])
def test_without_names_headers_carry_the_time_only(names):
    sentences = said((0, 1000, "Oui."), (1100, 1500, "Bien."), (5000, 6000, "Non."))
    assert text.render(sentences, names) == "[00:00:00]\nOui. Bien.\n\n[00:00:05]\nNon.\n"


def test_an_empty_transcript_gives_an_empty_text():
    assert text.render([]) == "" and text.render([], []) == ""


def test_sentences_without_text_are_left_out():
    sentences = said((0, 1000, "Oui."), (1500, 1600, ""), (5000, 6000, "Non."))
    assert text.render(sentences, ["Speaker A", "Speaker B", "Speaker A"]) == (
        "[00:00:00] Speaker A\nOui.\n\n[00:00:05]\nNon.\n")
    assert text.render([Sentence(0, 0, 0, 100, "")]) == ""


def test_a_sentence_whose_time_goes_back_stays_in_its_paragraph():
    sentences = said((5000, 6000, "Oui."), (4000, 4500, "Bon."))
    assert text.render(sentences) == "[00:00:05]\nOui. Bon.\n"
