"""The prompt given to Whisper: its one form, its length as whisper.cpp counts it over the packaged vocabulary, what is
refused, and what it adds to the request and to the step key."""
import fnmatch
import gzip
import hashlib
from importlib import resources
from pathlib import Path

from local_transcribe import models, settings, whisper_prompt

VOCABULARY = "whisper_vocabulary.txt.gz"


def test_a_prompt_is_normalised_once_spaces_line_breaks_and_accents():
    text = whisper_prompt.normalised("\n Zorblat,\r\n\tQuibbix   et l'été :  Trellum ! ")
    assert text == "Zorblat, Quibbix et l'été : Trellum !"
    assert whisper_prompt.normalised(text) == text
    assert whisper_prompt.normalised(" \n\t ") == ""


def test_the_count_is_whisper_cpps():
    # As whisper_tokenize() of libwhisper at 140136e counts them
    counts = {"Zorblat": 4,
              "Zorblat, Quibbix, Trellum": 12,
              "eigenvalue, Zorblat transform, Trellum's lemma": 15,
              "L'été déjà, Émission nº 2": 15,
              "l’œuvre de Quibbix…": 10,
              "日本 ♪": 3,
              "[_SOT_] <|endoftext|>": 13,  # no text gives a special token
              "x " * 223: 223,
              "x " * 224: 224}
    assert {text: whisper_prompt.tokens(whisper_prompt.normalised(text)) for text in counts} == counts
    # The prompt is whole in each request, and nothing else with it, when max_context is its count and one
    assert whisper_prompt.fields("Zorblat, Quibbix, Trellum") == {
        "prompt": " Zorblat, Quibbix, Trellum", "carry_initial_prompt": "true", "max_context": "13"}


def test_a_prompt_whisper_would_cut_or_choke_on_is_refused():
    longest = " ".join("x" * 223)
    assert [whisper_prompt.error(text) for text in ("", "Zorblat, l’œuvre", longest, "y" * 100)] == [None] * 4
    assert whisper_prompt.error(longest + " x") == (
        "it is too long for Whisper, which would drop its beginning: remove about 10 of its 447 characters (224 "
        "tokens, 223 at most)")
    assert whisper_prompt.error("Zorblat " + "y" * 101) == "a word of it has more than 100 characters"
    for text in ("Zorblat\0Quibbix", "Zorblat\x7f", "Zorblat \ud83d"):
        assert whisper_prompt.error(text) == "no control character may be in it", ascii(text)


def test_the_packaged_vocabulary_is_the_one_the_three_models_share():
    """make_vocabulary.py gave this text from each of the three models. A fourth needs the same check: with another
    vocabulary, its prompts would be counted wrong."""
    assert models.whisper_models() == ["large-v3", "large-v3-turbo", "large-v3-turbo-q8_0"]
    text = gzip.decompress(resources.files("local_transcribe").joinpath(VOCABULARY).read_bytes())
    assert hashlib.sha256(text).hexdigest() == "5b98216c4cec6ec853c7df2f9f6548b27fea6443eac4c08bb5ea76d9ee3f8fbc"
    known, longest = whisper_prompt._vocabulary()
    assert len(known) == 50_256 and b"" not in known and {bytes([b]) for b in range(256)} <= known
    assert max(map(len, known)) == longest


def test_the_vocabulary_is_not_read_without_a_prompt(monkeypatch):
    def read():
        raise AssertionError("the vocabulary is read")
    monkeypatch.setattr(whisper_prompt, "_vocabulary", read)
    assert whisper_prompt.error("") is None
    assert whisper_prompt.keyed("") == whisper_prompt.fields("") == {}
    assert settings.load(None, options={"prompt": " "}).settings.transcribe.prompt == ""
    # Nor for a key, which is made before anything is counted
    assert whisper_prompt.keyed("Zorblat") == {"prompt": "Zorblat", "carry_initial_prompt": "true",
                                               "max_context": "prompt+1"}


def test_the_vocabulary_and_its_licence_are_package_data():
    pyproject = settings.tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    shipped = pyproject["tool"]["setuptools"]["package-data"]["local_transcribe"]
    for name in (VOCABULARY, "licences/OpenAI-Whisper-MIT.txt"):
        assert resources.files("local_transcribe").joinpath(name).is_file()
        # The tests run from the source tree: only package-data puts the file in a wheel
        assert any(fnmatch.fnmatch(name, pattern) for pattern in shipped)
