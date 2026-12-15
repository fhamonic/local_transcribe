"""The prompt given to Whisper, the names and terms of a video to copy: the one form it is kept in, what makes it
refused, its length in whisper.cpp's tokens, and the fields it adds to a transcription's request and step key."""
import base64
import gzip
import re
import unicodedata
from functools import lru_cache
from importlib import resources

MAX_TOKENS = 223  # whisper.cpp drops the beginning of a longer prompt, and says so in its log only
MAX_WORD = 100  # characters; one of 100,000 crashes whisper-server, whose std::regex is recursive

# The words of whisper.cpp's tokenize() (src/whisper.cpp at 140136e): its pattern runs over bytes in the "C" locale,
# where a letter outside ASCII is no letter and ends a word
_WORDS = re.compile(rb"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^ \t\n\r\f\vA-Za-z0-9]+"
                    rb"|[ \t\n\r\f\v]+(?![^ \t\n\r\f\v])|[ \t\n\r\f\v]+")


@lru_cache(maxsize=1)
def _vocabulary() -> tuple[frozenset[bytes], int]:
    """The tokens of the manifest's Whisper models, and the length of the longest in bytes. Left out: the empty token,
    which no text gives. The file is OpenAI Whisper's vocabulary, under licences/OpenAI-Whisper-MIT.txt;
    core/tests/tools/make_vocabulary.py writes it."""
    packed = resources.files("local_transcribe").joinpath("whisper_vocabulary.txt.gz").read_bytes()
    tokens = frozenset(base64.b64decode(line) for line in gzip.decompress(packed).split())
    return tokens, max(map(len, tokens))


def normalised(text: str) -> str:
    """`text` as it is shown, compared, counted, sent and kept in the step key: in NFC, with one space for each run of
    spaces and line breaks, and none at its ends."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def tokens(text: str) -> int:
    """How many tokens whisper.cpp makes of a space and `text`. It cuts each word into the longest tokens there are,
    from its start: Whisper's own tokeniser can give another number."""
    known, longest = _vocabulary()
    count = 0
    for word in _WORDS.findall(f" {text}".encode("utf-8")):
        start = 0
        while start < len(word):  # each byte alone is a token: there is always one to take
            start = next(end for end in range(min(len(word), start + longest), start, -1) if word[start:end] in known)
            count += 1
    return count


def error(text: str) -> str | None:
    """What is wrong with the prompt `text`, as normalised() gives it, or None."""
    if not text:  # no prompt: the vocabulary is not read for it
        return None
    if any(unicodedata.category(ch) in ("Cc", "Cs") for ch in text):
        return "no control character may be in it"
    if any(len(word) > MAX_WORD for word in text.split()):
        return f"a word of it has more than {MAX_WORD} characters"
    count = tokens(text)
    if count > MAX_TOKENS:
        over = -(-len(text) * (count - MAX_TOKENS) // count // 10) * 10  # rounded up to ten
        return (f"it is too long for Whisper, which would drop its beginning: remove about {over} of its {len(text)} "
                f"characters ({count} tokens, {MAX_TOKENS} at most)")
    return None


def keyed(text: str) -> dict[str, str]:
    """What the prompt `text` changes in the request a step key holds; nothing without a prompt. max_context is there
    as the rule of fields(), not its number: making a key counts nothing."""
    return {"prompt": text, "carry_initial_prompt": "true", "max_context": "prompt+1"} if text else {}


def fields(text: str) -> dict[str, str]:
    """What the prompt `text` changes in the request sent; nothing without a prompt. With carry_initial_prompt, each
    30 s of speech gets it, not the first alone."""
    if not text:
        return {}
    # Smaller, max_context drops the prompt's beginning, or all of it at 0; larger, it adds the last words transcribed
    return {"prompt": f" {text}", "carry_initial_prompt": "true", "max_context": str(tokens(text) + 1)}
