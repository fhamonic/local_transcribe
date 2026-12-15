"""Writes the package's whisper_vocabulary.txt.gz, over which whisper_prompt.tokens() counts a prompt: the tokens at
the head of a ggml Whisper model, in id order, one a line in base64. From core/:

    python tests/tools/make_vocabulary.py MODEL src/local_transcribe/whisper_vocabulary.txt.gz

Each Whisper model of models.json gives the same file, with no time stamp or file name in it. It is OpenAI Whisper's
multilingual vocabulary but for its last token, which is empty: no text gives it. test_whisper_prompt.py holds the
sha256 printed here."""
import base64
import gzip
import hashlib
import struct
import sys
from pathlib import Path


def vocabulary(model: Path) -> list[bytes]:
    """The tokens a ggml Whisper model holds, by their ids."""
    with open(model, "rb") as f:
        if f.read(4) != struct.pack("<I", 0x67676d6c):
            sys.exit(f"{model}: not a ggml model")
        f.seek(11 * 4, 1)  # the sizes of the model
        n_mel, n_fft = struct.unpack("<2i", f.read(8))
        f.seek(n_mel * n_fft * 4, 1)  # the mel filters
        count, = struct.unpack("<i", f.read(4))
        return [f.read(*struct.unpack("<I", f.read(4))) for _ in range(count)]


def main(model: Path, out: Path) -> None:
    tokens = vocabulary(model)
    if tokens.index(b"") != len(tokens) - 1 or len(set(tokens)) != len(tokens):
        sys.exit(f"{model}: its last token alone should be empty, and no token there twice")
    text = b"".join(base64.b64encode(token) + b"\n" for token in tokens[:-1])
    # Not gzip.compress(): its header changed with Python 3.11
    with open(out, "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", compresslevel=9, mtime=0) as packed:
        packed.write(text)
    print(f"{out}: {len(tokens) - 1} tokens, {out.stat().st_size} bytes; sha256 of the text unpacked: "
          f"{hashlib.sha256(text).hexdigest()}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
