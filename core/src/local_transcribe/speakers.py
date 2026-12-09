"""Words to speakers: each word's speaker from diarization.json's turns, how it was found, and the letters that stand
for the speakers until they are named (PLAN.md 5.5)."""
import bisect
import math
import string
from dataclasses import dataclass

from local_transcribe import srt
from local_transcribe.transcript import Word, split_on_punctuation

MIN_SPAN_MS = 10  # the span whose middle is a word's anchor, at least, whatever its end and the next word's start
NEAREST_MS = 500  # score.py's reach, with which Milestone 0 scored every engine's words
JOIN_GAP_MS = 2000  # on Milestone 0's 30 recordings, no recording then leaves 2% of its words without a speaker
DISPLAY = "Speaker {letter}"  # a speaker's name until it is named
COUNTS = ("in_turn", "nearest", "joined", "unlabelled", "unit", "overlapped", "short_runs", "short_runs_in_overlap")


@dataclass(frozen=True)
class Attachment:
    labels: list[str | None]  # each word's speaker
    overlaps: list[list[str]]  # each word's other labels speaking at its host's anchor, sorted
    counts: dict[str, int]  # COUNTS, in that order


class _Pieces:
    """Half-open pieces [start ms, end ms) that do not overlap, in order, each with its label."""

    def __init__(self, pieces):
        pieces = sorted(p for p in pieces if p[0] < p[1])
        self.starts, self.ends, self.labels = [p[0] for p in pieces], [p[1] for p in pieces], [p[2] for p in pieces]

    def at(self, x: float) -> str | None:
        k = bisect.bisect_right(self.starts, x) - 1
        return self.labels[k] if k >= 0 and x < self.ends[k] else None

    def near(self, x: float) -> str | None:
        """The label of the piece nearest to `x`, which no piece holds, at most NEAREST_MS away; on a tie, the piece
        before."""
        k = bisect.bisect_right(self.starts, x) - 1  # the piece before x; the one after is k + 1
        options = []
        if k >= 0:
            options.append((x - self.ends[k], 0, self.labels[k]))
        if k + 1 < len(self.starts):
            options.append((self.starts[k + 1] - x, 1, self.labels[k + 1]))
        distance, _, label = min(options, default=(math.inf, 0, None))
        return label if distance <= NEAREST_MS else None


def _ms(turns: list) -> list[tuple[int, int]]:
    return [(round(start * 1000), round(end * 1000)) for start, end in turns]


def _merged(label: str, turns: list) -> _Pieces:
    """A label's turns, joined where they overlap or touch."""
    pieces = []
    for a, b in sorted(_ms(turns)):
        if pieces and a <= pieces[-1][1]:
            pieces[-1][1] = max(pieces[-1][1], b)
        elif a < b:
            pieces.append([a, b])
    return _Pieces((a, b, label) for a, b in pieces)


def units(words: list[Word]) -> list[range]:
    """The words in the groups no subtitle break splits (but for one without a letter, which srt.cues() may cut
    shorter to fit it beside a speaker's name), so that a speaker change at the start of one never starts a cue with
    punctuation: within each sentence of split_on_punctuation(), srt._units() of its words that are not blank, which
    srt.cues() groups; a blank word goes with the group before it, or with its sentence's first group."""
    texts = [w.text for w in words]
    starts = split_on_punctuation(texts)
    cuts = []
    for first, end in zip(starts, starts[1:] + [len(texts)]):
        spoken = [i for i in range(first, end) if texts[i].strip()]
        cuts += [first] + [spoken[u.start] for u in srt._units([texts[i] for i in spoken])[1:]]
    return [range(a, b) for a, b in zip(cuts, cuts[1:] + [len(texts)])]


def anchor(words: list[Word], i: int) -> float:
    """The middle of word i, in ms: of [start, end], the end moved back to the next word's start if that comes first,
    and to at least MIN_SPAN_MS after the start (score.py's word_labels)."""
    w = words[i]
    stop = min(w.end_ms, words[i + 1].start_ms) if i + 1 < len(words) else w.end_ms
    return (w.start_ms + max(stop, w.start_ms + MIN_SPAN_MS)) / 2


def attach(words: list[Word], exclusive: dict, overlapping: dict) -> Attachment:
    """Each word's speaker, from diarization.json's `exclusive_diarization` and `diarization` ({label: [[start s,
    end s], ...]}). The words of a group of units() share the speaker of its host, its first word with a letter or
    digit (else its first word). A host takes the exclusive label at its anchor (in_turn); else the nearest within
    NEAREST_MS (nearest); else that of the last host before it labelled either way, when it starts at most JOIN_GAP_MS
    after that host's group ends, or, before any such host, that of the first one, when its group ends at most
    JOIN_GAP_MS before that host starts (joined); else none (unlabelled). Joined hosts are not joined to. A word's
    overlap labels are the other labels whose turns of `overlapping` hold its host's anchor. Those four counts count
    hosts, `unit` the other words, `overlapped` the words with overlap labels; for the last two, see _short_runs()."""
    pieces = _Pieces((a, b, label) for label, turns in exclusive.items() for a, b in _ms(turns))
    turns = [_merged(label, t) for label, t in overlapping.items()]
    groups = units(words)
    hosts = [next((i for i in g if any(ch.isalnum() for ch in words[i].text)), g.start) for g in groups]
    anchors = [anchor(words, h) for h in hosts]
    ends = [max(max(words[i].start_ms, words[i].end_ms) for i in g) for g in groups]
    counts = dict.fromkeys(COUNTS, 0)
    found = []
    for x in anchors:
        label, rule = pieces.at(x), "in_turn"
        if label is None:
            label, rule = pieces.near(x), "nearest"
        found.append(label)
        if label is not None:
            counts[rule] += 1
    labelled = [k for k, label in enumerate(found) if label is not None]
    host_labels, last = [], None
    for k, label in enumerate(found):
        if label is not None:
            last = k
        else:
            if last is not None:
                to, gap = last, words[hosts[k]].start_ms - ends[last]
            elif labelled:
                to, gap = labelled[0], words[hosts[labelled[0]]].start_ms - ends[k]
            else:
                to, gap = None, math.inf
            label = found[to] if gap <= JOIN_GAP_MS else None
            counts["joined" if label is not None else "unlabelled"] += 1
        host_labels.append(label)
    labels, overlaps = [None] * len(words), [[] for _ in words]
    for g, label, x in zip(groups, host_labels, anchors):
        others = sorted({t.at(x) for t in turns} - {label, None})
        for i in g:
            labels[i], overlaps[i] = label, list(others)
    counts["unit"] = len(words) - len(hosts)
    counts["overlapped"] = sum(1 for o in overlaps if o)
    counts["short_runs"], counts["short_runs_in_overlap"] = _short_runs(labels, overlaps, set(hosts))
    return Attachment(labels, overlaps, counts)


def _short_runs(labels: list[str | None], overlaps: list[list[str]], hosts: set[int]) -> tuple[int, int]:
    """The runs of words of one label (not None) with one or two hosts, between two other runs; and how many of them
    have a word with overlap labels."""
    runs = []  # [first, end) of each run of words with the same label, None included
    for i, label in enumerate(labels):
        if runs and label == labels[i - 1]:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    short = [(a, b) for a, b in runs[1:-1] if labels[a] is not None and len(hosts.intersection(range(a, b))) <= 2]
    return len(short), sum(1 for a, b in short if any(overlaps[a:b]))


def _letter_order(item) -> tuple:
    label, turns = item
    pieces = _ms(turns)
    return -sum(b - a for a, b in pieces), min((a for a, _ in pieces), default=math.inf), label


def letters(exclusive: dict) -> dict[str, str]:
    """{label: "A", ...} for every label of `exclusive_diarization`, by exclusive speech, most first, then by the
    earliest first piece, then by label; a label with no piece comes after those with one. Past 26 labels it raises
    IndexError (NeMo gives 8 at most)."""
    order = sorted(exclusive.items(), key=_letter_order)
    return {label: string.ascii_uppercase[k] for k, (label, _) in enumerate(order)}


def seconds(exclusive: dict) -> dict[str, float]:
    """{label: its exclusive speech in seconds, to the millisecond} in the order of `exclusive_diarization`."""
    return {label: sum(b - a for a, b in _ms(turns)) / 1000 for label, turns in exclusive.items()}


def names(sentence_labels: list[str | None], letters: dict[str, str]) -> list[str | None] | None:
    """srt.cues()'s and text.render()'s `names`: each sentence's display name (DISPLAY with its label's letter), or
    None for a sentence without a speaker. None when fewer than two labels have sentences: one speaker gets no
    prefixes."""
    if len(set(sentence_labels) - {None}) < 2:
        return None
    return [None if label is None else DISPLAY.format(letter=letters[label]) for label in sentence_labels]
