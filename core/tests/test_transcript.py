import pytest

from local_transcribe.transcript import Word, sentences, split_on_punctuation, whisper_words


def segment(text, start, end, tokens):
    """A one-word segment as whisper-server writes it with max_len=1; times in seconds, t_dtw in 10 ms units."""
    return {"text": text, "start": start, "end": end,
            "words": [{"start": s, "end": e, "t_dtw": dtw, "probability": p} for s, e, dtw, p in tokens]}


def test_dtw_times_are_moved_by_the_offset_the_vad_put_on_the_segment():
    # The segment was mapped back to 61.0 s of the original audio while its token is still at 1.0 s of the
    # VAD-compressed audio: the DTW time (1.2 s) moves by the same 60 s. A DTW time is a point, so a word of one
    # token ends where it starts
    result = {"segments": [segment(" bonjour", 61.0, 61.5, [(1.0, 1.5, 120, 0.9)])]}
    assert whisper_words(result) == [Word(" bonjour", 61200, 61200, 0.9)]


def test_without_a_dtw_time_the_segment_times_are_kept():
    result = {"segments": [segment(" oui", 3.0, 3.4, [(3.0, 3.4, -1, 0.5)])]}
    assert whisper_words(result) == [Word(" oui", 3000, 3400, 0.5)]


def test_empty_segments_are_skipped_and_a_word_without_tokens_has_no_probability():
    result = {"segments": [{"text": "", "start": 0, "end": 0}, {"text": " ah", "start": 1.0, "end": 1.2}]}
    assert whisper_words(result) == [Word(" ah", 1000, 1200, None)]


def test_the_probability_of_a_word_is_the_product_of_its_tokens():
    result = {"segments": [segment(" l'histoire", 2.0, 2.6, [(2.0, 2.2, 200, 0.5), (2.2, 2.6, 220, 0.8)])]}
    assert whisper_words(result)[0].prob == pytest.approx(0.4)


def test_word_times_far_from_their_segments_are_refused():
    # 60 words whose DTW times sit 30 s away from their segments: the VAD offset was applied twice, or never
    result = {"segments": [segment(f" w{i}", 100.0 + i, 100.5 + i, [(100.0 + i, 100.5 + i, 7000 + 100 * i, 1.0)])
                           for i in range(60)]}
    with pytest.raises(ValueError, match="VAD time mapping"):
        whisper_words(result)


@pytest.mark.parametrize("texts, starts", [
    ([" Oui.", " Non."], [0, 1]),
    ([" Vraiment", " ?", " Oui", "."], [0, 2]),  # punctuation written as its own word stays with its sentence
    ([" Il", " dit", " «", " non", " ».", " Puis", " partit."], [0, 5]),
    ([" Fin", " !", " »", " Ensuite"], [0, 3]),  # a closing quote after the end belongs to the sentence before
    ([" Attends", "…", " voilà"], [0, 2]),
    ([" pas", " de", " ponctuation"], [0]),
    ([], []),
])
def test_split_on_punctuation(texts, starts):
    assert split_on_punctuation(texts) == starts


def test_sentences_join_the_words_as_whisper_spaced_them():
    words = [Word(" Bonjour", 0, 400, 1.0), Word(",", 400, 400, 1.0), Word(" toi.", 500, 900, 1.0),
             Word(" Et", 1500, 1600, 1.0), Word(" vous", 1600, 1700, 1.0), Word(" ?", 1800, 1700, 1.0)]
    out = sentences(words)
    assert [(s.first, s.last, s.start_ms, s.end_ms, s.text) for s in out] == [
        (0, 2, 0, 900, "Bonjour, toi."), (3, 5, 1500, 1800, "Et vous ?")]
