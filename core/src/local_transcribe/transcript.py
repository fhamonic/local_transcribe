"""Words and sentences of a whisper.cpp result.

Ported from sniff_machine (helpers/whisper_client.py: whisper_words; helpers/transcripts.py: split_on_punctuation,
build_sentences), without its database layer."""
import math
import re
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Word:
    text: str  # as Whisper writes it, with the space it puts before most words: " l'histoire", " ?"
    start_ms: int  # DTW time of its first token
    end_ms: int  # DTW time of its last token: often equal to start_ms, sometimes before it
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


def whisper_words(result: dict) -> list[Word]:
    """The words of a verbose_json result in order, on the timeline of the audio sent. The request asks for one
    word per segment (max_len=1, split_on_word)."""
    words, shifts = [], []
    for segment in result["segments"]:
        if len(segment["text"]) == 0:
            continue
        tokens = segment.get("words") or []
        # With VAD, whisper.cpp maps segment times back to the original audio but leaves token times on the
        # VAD-compressed timeline: carry each DTW time by its token's offset from the segment
        if tokens and tokens[0]["t_dtw"] >= 0 and tokens[-1]["t_dtw"] >= 0:
            start = tokens[0]["t_dtw"] + round(100 * (segment["start"] - tokens[0]["start"]))
            end = tokens[-1]["t_dtw"] + round(100 * (segment["end"] - tokens[-1]["end"]))
            shifts.append(abs(start - round(100 * segment["start"])))
        else:
            start, end = round(100 * segment["start"]), round(100 * segment["end"])
        prob = math.prod(t["probability"] for t in tokens) if tokens else None
        words.append(Word(segment["text"], 10 * start, 10 * end, prob))  # DTW unit: 10 ms
    # On 414 stored transcriptions the medians are 0.1 to 0.5 s; tens of seconds mean the VAD offset was applied
    # twice or never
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
