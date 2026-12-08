"""SubRip subtitles from the words and sentences of a transcript."""
from dataclasses import dataclass

from local_transcribe.transcript import Sentence, Word, join

MAX_LINE = 42  # characters per line, the common broadcast limit
MAX_LINES = 2
MAX_CUE_MS = 7000
MIN_CUE_MS = 1000  # a shorter cue cannot be read; it is extended into the silence after it when there is one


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


def wrap(text: str, width: int = MAX_LINE) -> list[str] | None:
    """The text on at most MAX_LINES lines of `width`, cut at the space that balances the lines best; None if it does
    not fit."""
    if len(text) <= width:
        return [text]
    best = None
    for i, ch in enumerate(text):
        if ch == " ":
            a, b = text[:i], text[i + 1:]
            if len(a) <= width and len(b) <= width and (best is None or abs(len(a) - len(b)) < best[0]):
                best = (abs(len(a) - len(b)), [a, b])
    return best[1] if best else None


def _fits(words: list[Word]) -> bool:
    span = max(max(x.start_ms, x.end_ms) for x in words) - words[0].start_ms
    return span <= MAX_CUE_MS and wrap(join(x.text for x in words)) is not None


def _chunks(words: list[Word]) -> list[list[Word]]:
    """A sentence's words in chunks that each fit one cue (MAX_LINES lines, MAX_CUE_MS). A full chunk is cut after
    its last comma, semicolon or colon when that leaves at least 30% of it, else after its last word."""
    chunks, current = [], []
    for w in words:
        if current and not _fits(current + [w]):
            cut = len(current)
            for j in range(len(current) - 1, 0, -1):
                if current[j - 1].text.rstrip().endswith((",", ";", ":")) and j >= 0.3 * len(current):
                    cut = j
                    break
            chunks.append(current[:cut])
            current = current[cut:]
            while current and not _fits(current + [w]):  # what is carried over may still not fit with w
                chunks.append(current)
                current = []
        current.append(w)
    if current:
        chunks.append(current)
    return chunks


def cues(words: list[Word], sentences: list[Sentence]) -> list[Cue]:
    """One cue per sentence, or per piece of a sentence that does not fit one cue. A cue ends at the latest where the
    next one starts (one millisecond later if both start together)."""
    raw = []
    for s in sentences:
        for chunk in _chunks(words[s.first:s.last + 1]):
            text = join(w.text for w in chunk)
            lines = wrap(text) or [text]  # a single word longer than two lines stays whole
            raw.append([chunk[0].start_ms, max(max(w.start_ms, w.end_ms) for w in chunk), lines])
    out = []
    for i, (start, end, lines) in enumerate(raw):
        nxt = raw[i + 1][0] if i + 1 < len(raw) else None
        end = max(end, start + MIN_CUE_MS)
        if nxt is not None:
            end = min(end, nxt)
        out.append(Cue(start, max(end, start + 1), lines))
    return out


def render(cue_list: list[Cue]) -> str:
    return "".join(f"{i}\n{timestamp(c.start_ms)} --> {timestamp(c.end_ms)}\n" + "\n".join(c.lines) + "\n\n"
                   for i, c in enumerate(cue_list, 1))
