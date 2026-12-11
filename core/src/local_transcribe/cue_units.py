"""The runs of texts that no line or cue break may split: the subtitles cut their lines and cues between them
(srt.py), and a speaker change never falls inside one (speakers.py)."""
from local_transcribe import settings
from local_transcribe.transcript import join

MAX_LINE = settings.DEFAULTS.subtitles.max_line  # the default line width, explained in settings.toml

# Punctuation that closes what is before it. French writes most of it after a space, so Whisper gives it as a word
# of its own (" ?", " :", " »"); a line or a cue must not start with it
_CLOSING = set(".,;:!?…»›”’)]}")


def split(texts: list[str], width: int = MAX_LINE, quotes: int = 0, lead: int = 0) -> list[slice]:
    """The texts in runs that no line or cue break may split. A text joins the run before it when no space comes
    before it (Whisper's "," or "."), when it is closing punctuation (" ?", " »", a straight quote that closes an open
    one), or when the run has no letter or digit yet (an opening " «" stays with the word after it). `quotes` counts
    the straight quotes before the texts in their sentence; `lead` the characters before the first run on its line (a
    speaker's name)."""
    starts, alnum = [], False
    for i, text in enumerate(texts):
        t = text.strip()
        closing = t != "" and set(t) <= _CLOSING | {'"'} and ('"' not in t or quotes % 2 == 1)
        joins = starts and (not alnum or closing or not text[:1].isspace())
        # A run of several texts (" ... ... ...", " ♪ ♪ ♪") stops where it would no longer fit on one line. The
        # first leaves room for `lead` only while it has no letter: after one, what it holds is punctuation that
        # closes it, which must not start a line
        room = width - lead if len(starts) == 1 and not alnum else width
        if not joins or (i - starts[-1] > 1 and len(line_text(texts[starts[-1]:i + 1])) > room):
            starts.append(i)
            alnum = False
        alnum = alnum or any(ch.isalnum() for ch in t)
        quotes += t.count('"')
    return [slice(a, b) for a, b in zip(starts, starts[1:] + [len(texts)])]


def line_text(texts) -> str:
    return " ".join(join(texts).split())
