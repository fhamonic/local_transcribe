import pytest

from local_transcribe.transcript import (Word, sentence_labels, sentences, speaker_starts, split_on_punctuation,
                                         whisper_words)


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


def times(words):
    return [(w.text, w.start_ms, w.end_ms) for w in words]


# The next three cases are cut from whisper-server results on pieces of jfk joined by generated silence: the expected
# times are within 20 ms of whisper.cpp's own map of their DTW times, rebuilt from the server's log


def test_words_whose_token_times_fell_in_the_join_take_the_offset_of_the_region_their_dtw_time_is_in():
    # jfk, 30 s of silence, jfk: VAD joined the two copies, and Whisper put the token times of "And so, my" in the
    # 0.2 s of the join, where whisper.cpp maps them to the end of the first copy (11.41 s) or into the pause
    # (14.36 s). Their DTW times are in the second copy, which starts at 40.94 s
    result = {"segments": [
        segment(" your", 9.74, 9.97, [(9.85, 10.08, 1006, 1.0)]),
        segment(" country.", 9.97, 10.39, [(10.08, 10.46, 1048, 1.0), (10.46, 10.5, 1072, 1.0)]),
        segment(" And", 11.41, 11.51, [(11.62, 11.62, 1228, 1.0)]),
        segment(" so,", 11.41, 14.36, [(11.62, 11.62, 1264, 1.0), (11.62, 11.62, 1282, 1.0)]),
        segment(" my", 14.36, 41.18, [(11.63, 11.63, 1296, 1.0)]),
        segment(" fellow", 41.18, 41.62, [(11.96, 12.4, 1332, 1.0)]),
    ]}
    assert times(whisper_words(result)) == [(" your", 9950, 9950), (" country.", 10370, 10610), (" And", 41500, 41500),
                                            (" so,", 41860, 42040), (" my", 42180, 42180), (" fellow", 42540, 42540)]


def test_words_after_a_pause_follow_their_dtw_times_when_whisper_timed_them_before_it():
    # "Ask not" alone between two 1.5 s pauses, then "and so, my fellow Americans": Whisper's token times put the first
    # four words before the second pause (offset 67.22 s), their DTW times are after it (offset 68.62 s)
    result = {"segments": [
        segment(" your", 76.28, 77.41, [(10.52, 11.32, 1234, 1.0)]),
        segment(" country.", 77.41, 78.54, [(11.65, 12.01, 1278, 1.0), (12.38, 12.64, 1298, 1.0)]),
        segment(" Ask", 81.0, 81.1, [(13.78, 13.78, 1438, 1.0)]),
        segment(" not,", 81.0, 81.33, [(13.78, 13.78, 1494, 1.0), (13.84, 13.97, 1544, 1.0)]),
        segment(" and", 81.33, 81.69, [(14.11, 14.32, 1620, 1.0)]),
        segment(" so,", 81.69, 82.23, [(14.47, 14.72, 1654, 1.0), (14.72, 15.01, 1672, 1.0)]),
        segment(" my", 82.23, 82.53, [(15.01, 15.31, 1686, 1.0)]),
        segment(" fellow", 82.53, 85.62, [(15.31, 15.88, 1722, 1.0)]),
        segment(" Americans,", 85.62, 86.5, [(17.0, 17.42, 1786, 1.0), (17.75, 17.88, 1786, 1.0)]),
    ]}
    assert times(whisper_words(result))[2:8] == [
        (" Ask", 81600, 81600), (" not,", 82160, 82660), (" and", 84820, 84820), (" so,", 85160, 85340),
        (" my", 85480, 85480), (" fellow", 85840, 85840)]


def test_the_last_word_before_a_pause_keeps_its_region_even_when_the_next_segment_starts_nearer():
    # Before 30 s of silence: the DTW time of "country." (45.88 s compressed) is nearer the next segment's token
    # time (47.16 s) than its own (44.49 s), but the widest step between them is the pause
    result = {"segments": [
        segment(" do", 46.22, 46.32, [(43.52, 43.6, 4506, 1.0)]),
        segment(" for", 46.3, 46.67, [(43.6, 43.79, 4528, 1.0)]),
        segment(" your", 46.67, 47.19, [(43.97, 44.48, 4548, 1.0)]),
        segment(" country.", 47.19, 48.58, [(44.49, 45.36, 4588, 1.0), (45.38, 45.7, 4610, 1.0)]),
        {"text": "", "start": 49.58, "end": 79.19},
        segment(" And", 79.19, 79.29, [(47.16, 47.16, 4770, 1.0)]),
        segment(" so,", 79.24, 79.6, [(47.21, 47.35, 4802, 1.0), (47.35, 47.39, 4826, 1.0)]),
    ]}
    assert times(whisper_words(result)) == [(" do", 47760, 47760), (" for", 47980, 47980), (" your", 48180, 48180),
                                            (" country.", 48580, 48800), (" And", 79730, 79730), (" so,", 80050, 80290)]


def test_a_trailing_comma_that_dtw_puts_after_a_removed_pause_stays_with_its_word():
    # Two regions 30 s apart in the original audio, joined at 5.0 s of the compressed one; the comma's DTW time
    # (5.3 s) is past the join
    result = {"segments": [
        segment(" fellow", 4.0, 4.3, [(4.0, 4.3, 410, 1.0)]),
        segment(" Americans,", 4.3, 35.5, [(4.3, 4.8, 440, 1.0), (4.8, 4.9, 530, 1.0)]),
        segment(" ask", 35.5, 35.8, [(5.5, 5.8, 580, 1.0)]),
    ]}
    assert times(whisper_words(result)) == [(" fellow", 4100, 4100), (" Americans,", 4400, 5300),
                                            (" ask", 35800, 35800)]


def test_without_a_dtw_time_the_segment_times_are_kept():
    result = {"segments": [segment(" oui", 3.0, 3.4, [(3.0, 3.4, -1, 0.5)])]}
    assert whisper_words(result) == [Word(" oui", 3000, 3400, 0.5)]


def test_empty_segments_are_skipped_and_a_word_without_tokens_has_no_probability():
    result = {"segments": [{"text": "", "start": 0, "end": 0}, {"text": " ah", "start": 1.0, "end": 1.2}]}
    assert whisper_words(result) == [Word(" ah", 1000, 1200, None)]


def test_a_segment_of_whitespace_is_not_a_word():
    # It would become a subtitle with a time and no text
    result = {"segments": [segment(" ", 0.0, 0.5, [(0.0, 0.5, 10, 0.9)]),
                           segment(" oui", 0.5, 0.9, [(0.5, 0.9, 60, 0.8)])]}
    assert whisper_words(result) == [Word(" oui", 600, 600, 0.8)]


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


A, B = "speaker_1", "speaker_2"
TEXTS = [" Bonjour", ",", " toi", ".", " Oui", " merci", " et", " vous", " ?", " Bien", "."]


@pytest.mark.parametrize("labels, starts", [
    # Two labels: punctuation starts and label changes, None among the labels
    ([A, A, A, A, B, B, A, A, A, A, A], [0, 4, 6, 9]),
    ([A, A, A, A, A, A, None, None, None, B, B], [0, 4, 6, 9]),
    ([None, None, A, A, A, A, A, A, A, B, B], [0, 2, 4, 9]),
    # One label, or none: the punctuation's starts alone
    ([A, A, A, A, None, None, A, A, A, A, A], [0, 4, 9]),
    ([None] * 11, [0, 4, 9]),
])
def test_sentences_are_cut_where_the_speaker_changes_when_two_speakers_have_words(labels, starts):
    assert speaker_starts(TEXTS, labels) == starts


def test_sentences_cut_at_speaker_changes_have_one_speaker_each():
    words = [Word(t, 100 * i, 100 * i + 80, 1.0) for i, t in enumerate(TEXTS)]
    labels = [A, A, A, A, B, B, None, None, None, B, B]
    out = sentences(words, speaker_starts(TEXTS, labels))
    assert [(s.first, s.last, s.start_ms, s.end_ms, s.text) for s in out] == [
        (0, 3, 0, 380, "Bonjour, toi."), (4, 5, 400, 580, "Oui merci"), (6, 8, 600, 880, "et vous ?"),
        (9, 10, 900, 1080, "Bien.")]
    assert sentence_labels(out, labels) == [A, B, None, B]


def test_with_one_speaker_a_sentence_has_it_when_one_of_its_words_has_it():
    words = [Word(t, 100 * i, 100 * i + 80, 1.0) for i, t in enumerate(TEXTS)]
    labels = [None, None, None, None, None, A, None, None, None, None, None]
    out = sentences(words, speaker_starts(TEXTS, labels))
    assert sentence_labels(out, labels) == [None, A, None]
