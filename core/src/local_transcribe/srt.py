"""SubRip subtitles from the words and sentences of a transcript."""
from dataclasses import dataclass

from local_transcribe.transcript import Sentence, Word, join

MAX_LINE = 42  # characters per line, the common broadcast limit
MAX_LINES = 2
MAX_CUE_MS = 7000
MIN_CUE_MS = 1000  # a shorter cue cannot be read; it is extended into the silence after it when there is one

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


def _units(texts: list[str], width: int = MAX_LINE) -> list[slice]:
    """The texts in runs that no line or cue break may split. A text joins the run before it when no space comes
    before it (Whisper's "," or "."), when it is closing punctuation (" ?", " »", a straight quote that closes an open
    one), or when the run has no letter or digit yet (an opening " «" stays with the word after it)."""
    starts, quotes, alnum = [], 0, False
    for i, text in enumerate(texts):
        t = text.strip()
        closing = t != "" and set(t) <= _CLOSING | {'"'} and ('"' not in t or quotes % 2 == 1)
        joins = starts and (not alnum or closing or not text[:1].isspace())
        # A run of several texts (" ... ... ...", " ♪ ♪ ♪") stops where it would no longer fit on one line
        if not joins or (i - starts[-1] > 1 and len(_text(texts[starts[-1]:i + 1])) > width):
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


def _fits(units: list[list[Word]]) -> bool:
    words = [w for u in units for w in u]
    span = max(max(x.start_ms, x.end_ms) for x in words) - words[0].start_ms
    return span <= MAX_CUE_MS and _lines([_text(w.text for w in u) for u in units], MAX_LINE) is not None


def _chunks(words: list[Word]) -> list[list[list[Word]]]:
    """A sentence's words in chunks that each fit one cue (MAX_LINES lines, MAX_CUE_MS), each chunk a list of the
    sentence's _units(). A full chunk is cut after its last comma, semicolon or colon when that leaves at least 30% of
    it, else after its last unit."""
    chunks, current = [], []
    for unit in (words[u] for u in _units([w.text for w in words])):
        if current and not _fits(current + [unit]):
            cut = len(current)
            for j in range(len(current), 0, -1):
                if current[j - 1][-1].text.rstrip().endswith((",", ";", ":")) and j >= 0.3 * len(current):
                    cut = j
                    break
            chunks.append(current[:cut])
            current = current[cut:]
            if current and not _fits(current + [unit]):  # what is carried over may still not fit with this unit
                chunks.append(current)
                current = []
        current.append(unit)
    if current:
        chunks.append(current)
    return chunks


def cues(words: list[Word], sentences: list[Sentence]) -> list[Cue]:
    """One cue per sentence, or per piece of a sentence that does not fit one cue, in the order of the words. A cue
    starts at its first word, but not before zero nor before a millisecond after the cue before it (word times can go
    back); it lasts at most MAX_CUE_MS and ends by the next cue's start."""
    raw = []
    for s in sentences:
        for chunk in _chunks([w for w in words[s.first:s.last + 1] if w.text.strip()]):
            texts = [_text(w.text for w in u) for u in chunk]
            lines = _lines(texts, MAX_LINE) or [" ".join(texts)]  # a unit too long for one line stays whole
            raw.append((chunk[0][0].start_ms, max(max(w.start_ms, w.end_ms) for u in chunk for w in u), lines))
    starts = []
    for start, _, _ in raw:
        starts.append(max(start, starts[-1] + 1 if starts else 0))
    out = []
    for i, ((_, end, lines), start) in enumerate(zip(raw, starts)):
        end = min(max(end, start + MIN_CUE_MS), start + MAX_CUE_MS)
        if i + 1 < len(starts):
            end = min(end, starts[i + 1])
        out.append(Cue(start, end, lines))
    return out


def render(cue_list: list[Cue]) -> str:
    return "".join(f"{i}\n{timestamp(c.start_ms)} --> {timestamp(c.end_ms)}\n" + "\n".join(c.lines) + "\n\n"
                   for i, c in enumerate(cue_list, 1))
