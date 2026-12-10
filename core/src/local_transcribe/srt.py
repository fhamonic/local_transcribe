"""SubRip subtitles from the words and sentences of a transcript."""
import bisect
from dataclasses import dataclass

from local_transcribe import settings
from local_transcribe.transcript import Sentence, Word, join, split_on_punctuation

# The defaults of the layout that cues() takes, explained in settings.toml
MAX_LINE = settings.DEFAULTS.subtitles.max_line  # characters per line
MAX_CUE_MS = settings.DEFAULTS.subtitles.max_cue_ms
MIN_CUE_MS = settings.DEFAULTS.subtitles.min_cue_ms
MAX_LINES = 2

# Punctuation that closes what is before it. French writes most of it after a space, so Whisper gives it as a word
# of its own (" ?", " :", " »"); a line or a cue must not start with it
_CLOSING = set(".,;:!?…»›”’)]}")


@dataclass(frozen=True)
class Cue:
    start_ms: int
    end_ms: int
    lines: list[str]


def timestamp(ms: int) -> str:
    if ms < 0:
        raise ValueError("negative time")
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _units(texts: list[str], width: int = MAX_LINE, quotes: int = 0, lead: int = 0) -> list[slice]:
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
        if not joins or (i - starts[-1] > 1 and len(_text(texts[starts[-1]:i + 1])) > room):
            starts.append(i)
            alnum = False
        alnum = alnum or any(ch.isalnum() for ch in t)
        quotes += t.count('"')
    return [slice(a, b) for a, b in zip(starts, starts[1:] + [len(texts)])]


def _text(texts) -> str:
    return " ".join(join(texts).split())


def _lines(units: list[str], width: int) -> list[str] | None:
    """The units on at most MAX_LINES lines of `width`, cut between two units where the lines balance best; None if
    they do not fit."""
    text = " ".join(units)
    if len(text) <= width:
        return [text]
    best = None
    for i in range(1, len(units)):
        a, b = " ".join(units[:i]), " ".join(units[i:])
        if len(a) <= width and len(b) <= width and (best is None or abs(len(a) - len(b)) < best[0]):
            best = (abs(len(a) - len(b)), [a, b])
    return best[1] if best else None


def wrap(text: str, width: int = MAX_LINE) -> list[str] | None:
    """The text on at most MAX_LINES lines of `width`, cut at the space that balances the lines best among those
    _units() allows; None if it does not fit."""
    texts = [" " + t for t in text.split()]
    return _lines([_text(texts[u]) for u in _units(texts, width)], width)


def _texts(units: list[list[Word]], prefix: str = "") -> list[str]:
    """The units' texts, the prefix glued to the first: a line break falls only between units, so the prefix stays
    with the first word."""
    texts = [_text(w.text for w in u) for u in units]
    texts[0] = prefix + texts[0]
    return texts


def _fits(units: list[list[Word]], prefix: str, layout: settings.Subtitles) -> bool:
    words = [w for u in units for w in u]
    span = max(max(x.start_ms, x.end_ms) for x in words) - words[0].start_ms
    return span <= layout.max_cue_ms and _lines(_texts(units, prefix), layout.max_line) is not None


def _chunks(words: list[Word], prefix: str, quotes: int, layout: settings.Subtitles) -> list[list[list[Word]]]:
    """A sentence's words in chunks that each fit one cue (MAX_LINES lines of the layout's width, its longest cue),
    each chunk a list of the sentence's _units(); the first chunk's first line starts with `prefix`. A full chunk is cut
    after its last comma, semicolon or colon when that leaves at least 30% of it, else after its last unit."""
    chunks, current = [], []
    for unit in (words[u] for u in _units([w.text for w in words], layout.max_line, quotes, len(prefix))):
        if current and not _fits(current + [unit], "" if chunks else prefix, layout):
            cut = len(current)
            for j in range(len(current), 0, -1):
                if current[j - 1][-1].text.rstrip().endswith((",", ";", ":")) and j >= 0.3 * len(current):
                    cut = j
                    break
            chunks.append(current[:cut])
            current = current[cut:]
            if current and not _fits(current + [unit], "", layout):  # what is carried over may not fit with it
                chunks.append(current)
                current = []
        current.append(unit)
    if current:
        chunks.append(current)
    return chunks


def cues(words: list[Word], sentences: list[Sentence], names: list[str | None] | None = None,
         layout: settings.Subtitles = settings.DEFAULTS.subtitles) -> list[Cue]:
    """One cue per sentence, or per piece of a sentence that does not fit one cue, in the order of the words: lines of
    `layout.max_line` characters at most. A cue starts at its first word, but not before zero nor before a millisecond
    after the cue before it (word times can go back); it lasts `layout.min_cue_ms` at least, into the silence after it,
    and `layout.max_cue_ms` at most, and ends by the next cue's start.

    `names` is None (no speakers), or one entry per sentence: its speaker's display name, or None. The first cue of
    each speaker's run starts with "<name>: " on its first line, within the line's width: the first cue, and a cue
    whose sentence's name differs from that of the cue before it (None counts as a name there), when its name is not
    None. A first unit with letters too long to fit beside the name (a long word and the punctuation after it) runs
    over by the name at most.

    A sentence cut at a speaker change, within a sentence of split_on_punctuation(), keeps the straight quotes opened
    before it open."""
    said = [w.text for w in words]
    punctuation = split_on_punctuation(said)
    raw, previous = [], None
    for i, s in enumerate(sentences):
        name = None if names is None else names[i]
        prefix = f"{name}: " if name is not None and name != previous else ""
        p = punctuation[bisect.bisect_right(punctuation, s.first) - 1]
        quotes = sum(t.count('"') for t in said[p:s.first])
        chunks = _chunks([w for w in words[s.first:s.last + 1] if w.text.strip()], prefix, quotes, layout)
        for n, chunk in enumerate(chunks):
            texts = _texts(chunk, prefix if n == 0 else "")
            lines = _lines(texts, layout.max_line) or [" ".join(texts)]  # a unit too long for one line stays whole
            raw.append((chunk[0][0].start_ms, max(max(w.start_ms, w.end_ms) for u in chunk for w in u), lines))
        if chunks:  # a sentence of blank words has no cue, so it neither starts nor ends a run
            previous = name
    starts = []
    for start, _, _ in raw:
        starts.append(max(start, starts[-1] + 1 if starts else 0))
    out = []
    for i, ((_, end, lines), start) in enumerate(zip(raw, starts)):
        # A cue lasts 1 ms at least, even when min_cue_ms is 0: one that ends where it starts is no cue
        end = min(max(end, start + max(layout.min_cue_ms, 1)), start + layout.max_cue_ms)
        if i + 1 < len(starts):
            end = min(end, starts[i + 1])
        out.append(Cue(start, end, lines))
    return out


def render(cue_list: list[Cue]) -> str:
    return "".join(f"{i}\n{timestamp(c.start_ms)} --> {timestamp(c.end_ms)}\n" + "\n".join(c.lines) + "\n\n"
                   for i, c in enumerate(cue_list, 1))
