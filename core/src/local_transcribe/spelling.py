"""The spelling list: forms that Whisper writes for a name or a term, each with how to write it. It is applied to the
words each time a project is rendered: nothing is transcribed again, and an entry taken away brings back what was
heard. A prompt comes first, since it makes Whisper write the name itself (whisper_prompt.py); this list corrects what
a prompt leaves, or stands in for one where a prompt costs too much speech."""
import bisect
import math
import re
import unicodedata
from itertools import accumulate

from local_transcribe import transcript
from local_transcribe.transcript import Word

MAX_HEARD = 100  # characters: a form heard is a name or a few words, never a sentence
TOLD = 8  # the forms a run's line names, those written most often first


def form(text: str) -> str:
    """A form heard or written as the list holds it: in NFC, each run of spaces and line breaks one space, none at its
    ends. An editor may save a decomposed é, which no word of Whisper's has."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _unusable(text: str) -> str | None:
    if not text:
        return "nothing is between the quotes"
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") for ch in text):
        return "no control or invisible format character may be in it"
    if not any(ch.isalnum() for ch in text):
        return "it holds no letter and no digit"
    return None


def error(heard: str, written: str) -> str | None:
    """What is wrong with the entry that writes the form `heard` as `written`, both as form() gives them, or None."""
    if (wrong := _unusable(heard)) is not None:
        return f"the form heard: {wrong}"
    if len(heard) > MAX_HEARD:
        return f"the form heard has {len(heard)} characters: it may have {MAX_HEARD} at most"
    if (wrong := _unusable(written)) is not None:
        return f"the form to write: {wrong}"
    if transcript.ends_sentence(written):
        # Each place it is written would end a sentence, and start a subtitle after it
        return "the form to write may not end with . ? ! or …: the mark after the form heard is kept as it is"
    return None


def whole(forms) -> re.Pattern:
    """What finds any of `forms` in a text, whole: between two characters that are neither a letter nor a digit. The
    longest form wins where two start at one place, and the spaces of a form match any run of them: Whisper's words
    carry their own spaces."""
    longest = sorted(forms, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(r"\s+".join(map(re.escape, f.split())) for f in longest) + r")(?!\w)")


def apply(words: list[Word], table: dict[str, str]) -> tuple[list[Word], dict[str, int]]:
    """(`words` with each form heard of `table` ({heard: written}) written its other way, {heard: how many times}).
    A form is found in the words' text as it is, case included, between two characters that are neither a letter nor
    a digit: "Trellem" in "d'Trellem," and not in "Trellems". The longest form wins where two start at one place,
    and what is written is not searched again. The words a form spans become one word, from the first one's start to
    the last one's end: a form written in several words stays on one line. An entry that writes a form as it is
    heard changes nothing: in a later settings file it takes back an earlier one's. With nothing to write, `words`
    is returned itself."""
    table = {heard: written for heard, written in table.items() if heard != written}
    if not table or not words:
        return words, {}
    said = "".join(w.text for w in words)
    cuts = list(accumulate((len(w.text) for w in words), initial=0))  # word k is said[cuts[k]:cuts[k + 1]]
    times, groups = {}, []  # [its first word, its last word, [(start, end, written)]] of the matches that share words
    for match in whole(table).finditer(said):
        start, end = match.span()
        heard = " ".join(match.group().split())
        times[heard] = times.get(heard, 0) + 1
        first, last = bisect.bisect_right(cuts, start) - 1, bisect.bisect_left(cuts, end) - 1
        if groups and first <= groups[-1][1]:  # it starts in the word where the match before it ends
            groups[-1][1] = last
            groups[-1][2].append((start, end, table[heard]))
        else:
            groups.append([first, last, [(start, end, table[heard])]])
    if not groups:
        return words, {}
    out, done = [], 0  # the words before `done` are in `out`
    for first, last, spans in groups:
        out.extend(words[done:first])
        parts, at = [], cuts[first]
        for start, end, written in spans:
            parts += [said[at:start], written]
            at = end
        parts.append(said[at:cuts[last + 1]])
        probs = [w.prob for w in words[first:last + 1]]
        out.append(Word("".join(parts), words[first].start_ms, words[last].end_ms,
                        None if any(p is None for p in probs) else math.prod(probs)))
        done = last + 1
    out.extend(words[done:])
    return out, times


def told(times: dict[str, int], table: dict[str, str]) -> str | None:
    """A run's line on the forms it wrote another way, None for none: the list replaces blindly, and a common word in
    it shows here by its count."""
    if not times:
        return None
    most = sorted(times.items(), key=lambda entry: -entry[1])
    said = ", ".join(f'"{heard}" as "{table[heard]}" {"once" if n == 1 else f"{n} times"}' for heard, n in most[:TOLD])
    more = f", and {len(most) - TOLD} more forms" if len(most) > TOLD else ""
    return f"spellings: {said}{more}"
