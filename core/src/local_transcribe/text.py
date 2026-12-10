"""The transcript as plain text: paragraphs of whole sentences under their time, with the speaker's name where their
run starts."""
from local_transcribe import settings
from local_transcribe.transcript import Sentence

# The defaults of render()'s paragraph rules, explained in settings.toml
PARAGRAPH_PAUSE_MS = settings.DEFAULTS.text.paragraph_pause_ms
PARAGRAPH_MAX_MS = settings.DEFAULTS.text.paragraph_max_ms


def header(ms: int) -> str:
    """`[hh:mm:ss]`, the seconds floored; a time before zero is zero."""
    seconds = max(ms, 0) // 1000
    return f"[{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}]"


def render(sentences: list[Sentence], names: list[str | None] | None = None, pause_ms: int = PARAGRAPH_PAUSE_MS,
           max_ms: int = PARAGRAPH_MAX_MS) -> str:
    """Paragraphs of whole sentences, each a header() line of its start, then its sentences' texts on one line, with a
    blank line between paragraphs. A paragraph starts at the first sentence, at a sentence that starts `pause_ms` or
    more after the one before ends or `max_ms` or more after its paragraph's first starts, and, with `names` (one per
    sentence, as srt.cues() takes them), where the name changes (None counts as a name there). The header of a
    paragraph that starts a name's run ends with the name, unless it is None. Sentences without text (blank words) are
    left out, as the subtitles leave them out."""
    paragraphs, previous, first = [], None, None
    for s, name in zip(sentences, [None] * len(sentences) if names is None else names):
        if not s.text:
            continue
        run = previous is None or name != previous[1]
        if run or s.start_ms - previous[0].end_ms >= pause_ms or s.start_ms - first.start_ms >= max_ms:
            paragraphs.append((header(s.start_ms) + (f" {name}" if run and name is not None else ""), []))
            first = s
        paragraphs[-1][1].append(s.text)
        previous = (s, name)
    return "\n".join(f"{head}\n{' '.join(texts)}\n" for head, texts in paragraphs)
