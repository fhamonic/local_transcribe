from local_transcribe import srt
from local_transcribe.transcript import Word, sentences


def words_of(text, start_ms=0, step_ms=300):
    """One Word per space-separated token, each step_ms long."""
    return [Word(" " + t, start_ms + i * step_ms, start_ms + i * step_ms + step_ms - 50, 1.0)
            for i, t in enumerate(text.split())]


def test_timestamp():
    assert srt.timestamp(0) == "00:00:00,000"
    assert srt.timestamp(3_723_045) == "01:02:03,045"


def test_wrap_balances_two_lines_and_refuses_what_does_not_fit():
    assert srt.wrap("short") == ["short"]
    assert srt.wrap("ask not what your country can do for you, ask what you") == [
        "ask not what your country", "can do for you, ask what you"]
    assert srt.wrap("x" * 43) is None
    assert srt.wrap(" ".join(["word"] * 30)) is None


def test_a_short_sentence_is_one_cue_and_lasts_at_least_a_second():
    words = words_of("Oui.")
    cues = srt.cues(words, sentences(words))
    assert len(cues) == 1 and cues[0].lines == ["Oui."]
    assert cues[0].end_ms - cues[0].start_ms == srt.MIN_CUE_MS


def test_a_long_sentence_is_cut_after_a_comma_and_every_cue_fits():
    words = words_of("And so, my fellow Americans, ask not what your country can do for you, "
                     "ask what you can do for your country and what together we can do for the freedom of man.",
                     step_ms=450)
    cues = srt.cues(words, sentences(words))
    assert len(cues) > 1
    assert cues[0].lines[-1].endswith(",")
    for c in cues:
        assert len(c.lines) <= srt.MAX_LINES and all(len(line) <= srt.MAX_LINE for line in c.lines)
        assert c.end_ms - c.start_ms <= srt.MAX_CUE_MS
    assert " ".join(" ".join(c.lines) for c in cues).split() == [w.text.strip() for w in words]


def test_cues_never_run_into_the_next_one():
    words = words_of("Un. Deux. Trois.", step_ms=200)  # sentences of 0.2 s, closer than the minimum cue length
    cues = srt.cues(words, sentences(words))
    assert [c.lines for c in cues] == [["Un."], ["Deux."], ["Trois."]]
    for a, b in zip(cues, cues[1:]):
        assert a.end_ms <= b.start_ms


def test_render():
    out = srt.render([srt.Cue(0, 1500, ["Bonjour."]), srt.Cue(2000, 3000, ["Ligne une", "ligne deux"])])
    assert out == "1\n00:00:00,000 --> 00:00:01,500\nBonjour.\n\n2\n00:00:02,000 --> 00:00:03,000\nLigne une\nligne deux\n\n"
