"""Words and sentences of a whisper.cpp result.

Ported from sniff_machine (helpers/whisper_client.py: whisper_words; helpers/transcripts.py: split_on_punctuation,
build_sentences), without its database layer. The VAD time mapping of whisper_words differs from sniff_machine's:
see docs/spikes/2026-12-08_m0_whisper/NOTE_vad_word_times.md."""
import bisect
import math
import re
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Word:
    text: str  # as Whisper writes it, with the space it puts before most words: " l'histoire", " ?"
    start_ms: int  # DTW time of its first token
    end_ms: int  # DTW time of its last token, moved by the same offset: often equal to start_ms, sometimes before it
    prob: float | None  # product of its token probabilities (None: no token given)


@dataclass(frozen=True)
class Sentence:
    first: int  # index of its first word
    last: int  # index of its last word
    start_ms: int
    end_ms: int
    text: str


# A result whose DTW word times are, by median, further than this from its segment times was read with the wrong
# VAD mapping (for example whisper.cpp changed which times it maps): its words are refused rather than misplaced
MAX_MEDIAN_SHIFT_MS = 2000
MIN_WORDS_FOR_SHIFT_CHECK = 50


def _vad_offsets(segments: list[dict], times: list[int]) -> list[int]:
    """What to add to each DTW time (10 ms units, on the VAD-compressed timeline) to put it on the original one.

    whisper.cpp maps each segment start back to the original audio from its first token's time, and leaves token
    times compressed. So every segment with tokens is a point of that map. The offset is constant within a speech
    region and changes where whisper.cpp joins two regions with 0.2 s of silence; a point inside a join can be off by
    up to the removed pause. Token times run ahead of DTW times, often across a join, so neither a word's own offset
    nor that of the last point before its DTW time is safe. A DTW time takes the offset of one of the two points
    around it: the left one if it comes before the widest step of [left point, DTW times between them, right point],
    since a join adds its 0.2 s to the padding VAD keeps around speech."""
    points = {}
    for segment in segments:
        tokens = segment.get("words") or []
        if tokens:
            points.setdefault(round(100 * tokens[0]["start"]), round(100 * segment["start"]))
    keys = sorted(points)
    offsets, between = [0] * len(times), {}
    for k, t in enumerate(times):
        i = bisect.bisect_right(keys, t) - 1
        if 0 <= i < len(keys) - 1:
            between.setdefault(i, []).append(k)
        else:
            p = keys[max(i, 0)]
            offsets[k] = points[p] - p
    for i, ks in between.items():
        ks.sort(key=times.__getitem__)
        steps = [keys[i]] + [times[k] for k in ks] + [keys[i + 1]]
        widest = max(range(len(steps) - 1), key=lambda j: steps[j + 1] - steps[j])
        for n, k in enumerate(ks):
            p = keys[i] if n < widest else keys[i + 1]
            offsets[k] = points[p] - p
    return offsets


def _has_dtw(segment: dict) -> bool:
    tokens = segment.get("words") or []
    return bool(tokens) and tokens[0]["t_dtw"] >= 0 and tokens[-1]["t_dtw"] >= 0


def whisper_words(result: dict) -> list[Word]:
    """The words of a verbose_json result in order, on the timeline of the audio sent. The request asks for one
    word per segment (max_len=1, split_on_word)."""
    segments = [s for s in result["segments"] if s["text"].strip()]
    offsets = iter(_vad_offsets(result["segments"], [s["words"][0]["t_dtw"] for s in segments if _has_dtw(s)]))
    words, shifts = [], []
    for segment in segments:
        tokens = segment.get("words") or []
        if _has_dtw(segment):
            # The last token keeps the first one's offset: a trailing comma that DTW puts after a removed pause
            # would otherwise end its word after the pause
            offset = next(offsets)
            start, end = tokens[0]["t_dtw"] + offset, tokens[-1]["t_dtw"] + offset
            shifts.append(abs(start - round(100 * segment["start"])))
        else:
            start, end = round(100 * segment["start"]), round(100 * segment["end"])
        prob = math.prod(t["probability"] for t in tokens) if tokens else None
        words.append(Word(segment["text"], 10 * start, 10 * end, prob))  # DTW unit: 10 ms
    # On the 1080 stored transcriptions with 50 timed words or more the medians are 0.14 to 0.46 s; tens of seconds
    # mean the VAD offset was applied twice or never
    if len(shifts) >= MIN_WORDS_FOR_SHIFT_CHECK and 10 * statistics.median(shifts) > MAX_MEDIAN_SHIFT_MS:
        raise ValueError(
            f"word times are {10 * statistics.median(shifts) / 1000:.1f} s (median) away from the segment times: "
            "whisper.cpp may have changed its VAD time mapping"
        )
    return words


# A sentence ends after a word ending with one of these, and the closing quotes or brackets after it
_SENTENCE_END = re.compile(r"[.?!…][»\"')\]]*$")


def split_on_punctuation(texts: list[str]) -> list[int]:
    """The index of the first word of each sentence: a sentence ends after a word ending with . ? ! or …, together
    with the punctuation words that follow it (« ? », « » »)."""
    starts, ended = [0] if texts else [], False
    for i, text in enumerate(texts):
        text = text.strip()
        if ended and (any(ch.isalnum() for ch in text) or (text[:1] != "" and text[:1] in "«(\"[")):
            starts.append(i)
            ended = False
        if _SENTENCE_END.search(text):
            ended = True
    return starts


def ends_sentence(text: str) -> bool:
    """Whether a word of this `text` ends a sentence, as split_on_punctuation() reads it."""
    return _SENTENCE_END.search(text.strip()) is not None


def speaker_starts(texts: list[str], labels: list[str | None]) -> list[int]:
    """The sentence starts of split_on_punctuation() and, when two labels or more have words, every index where a
    word's label differs from the word before it (None counts as a label there): each sentence then has one label, or
    None. With one label or none, the starts are split_on_punctuation()'s alone, so a one-speaker video keeps the
    subtitles it had without speakers. Given each word's speaker's display name instead of its label, two labels of
    one name are one speaker."""
    starts = split_on_punctuation(texts)
    if len(set(labels) - {None}) < 2:
        return starts
    return sorted(set(starts) | {i for i in range(1, len(labels)) if labels[i] != labels[i - 1]})


def sentence_labels(sentences: list[Sentence], labels: list[str | None]) -> list[str | None]:
    """Each sentence's speaker: the first label among its words' `labels`, else None. Cut at speaker_starts(), that is
    the one label its words have; when only one label has words, a sentence has it if one of its words has it."""
    return [next((label for label in labels[s.first:s.last + 1] if label is not None), None) for s in sentences]


def sentences(words: list[Word], starts: list[int] | None = None) -> list[Sentence]:
    """The words cut into sentences at `starts` (split_on_punctuation() by default)."""
    if starts is None:
        starts = split_on_punctuation([w.text for w in words])
    out = []
    for first, end in zip(starts, starts[1:] + [len(words)]):
        part = words[first:end]
        out.append(Sentence(first, end - 1, min(w.start_ms for w in part), max(max(w.start_ms, w.end_ms) for w in part),
                            join(w.text for w in part)))
    return out


def join(texts) -> str:
    """Word texts joined as Whisper spaced them: each carries its own leading space, or none before punctuation."""
    return "".join(texts).strip()
