"""The spelling list: where a form heard is found in the words, what the words it spans become, which entries are
refused; and a project rendered again with a list, by `name` and by `transcribe`, with what was heard kept."""
from pathlib import Path

import pytest

from local_transcribe import pipeline, spelling, transcript
from local_transcribe.transcript import Word
from test_name import command, made, prebuilt, read, stand_in, state  # noqa: F401  (made, prebuilt, stand_in: fixtures)
from test_pipeline import SPEAKERS_SRT, SPEAKERS_TEXT, project, run  # noqa: F401  (run: the fixture)


def said(*texts: str, prob: float | None = 0.9) -> list[Word]:
    return [Word(text, 500 * i, 500 * i + 200, prob) for i, text in enumerate(texts)]


def written(words: list[Word], table: dict[str, str]) -> tuple[list[str], dict[str, int]]:
    out, times = spelling.apply(words, table)
    return [w.text for w in out], times


def test_a_form_is_written_its_other_way_with_the_space_and_the_marks_around_it_kept():
    assert written(said(" I", " met", " Trellem,", " who", " left."), {"Trellem": "Trellum"}) == (
        [" I", " met", " Trellum,", " who", " left."], {"Trellem": 1})
    assert written(said(" l'ami", " d'Quibix", " arrive"), {"Quibix": "Quibbix"}) == (
        [" l'ami", " d'Quibbix", " arrive"], {"Quibix": 1})
    assert written(said(" Trellem's", " oven,", " Zor-Trellem", " (Trellem)"), {"Trellem": "Trellum"}) == (
        [" Trellum's", " oven,", " Zor-Trellum", " (Trellum)"], {"Trellem": 3})
    assert written(said(" the", " Zorblatshow", " starts"), {"Zorblatshow": "Zorblat Show"})[0] == [
        " the", " Zorblat Show", " starts"]


def test_a_form_is_found_whole_in_its_own_case_and_never_inside_a_word():
    table = {"Trellem": "Trellum", "van": "Vann", "le van": "levain", "été": "Été"}
    assert written(said(" Trellems", " caravan", " van9", " van_", " trellem", " étés", " l'été."), table) == (
        [" Trellems", " caravan", " van9", " van_", " trellem", " étés", " l'Été."], {"été": 1})
    assert written(said(" Le", " van", " le", " van"), {"le van": "levain"}) == ([" Le", " van", " levain"],
                                                                                {"le van": 1})


def test_the_words_a_form_spans_become_one_word_from_the_first_start_to_the_last_end():
    words = [Word(" with", 0, 100, 0.9), Word(" Trel", 400, 500, 0.5), Word(" Lum", 900, 1000, 0.5),
             Word(" ?", 1000, 1000, 1.0)]
    out, times = spelling.apply(words, {"Trel Lum": "Trellum"})
    assert out == [words[0], Word(" Trellum", 400, 1000, 0.25), words[3]] and times == {"Trel Lum": 1}
    assert out[0] is words[0]  # a word that no form touches is the same word
    # Whisper cuts a word it does not know into several, the later ones without a space
    glued = [Word(" Trel", 0, 100, 0.5), Word("lem", 200, 300, None), Word(".", 300, 300, 1.0)]
    assert spelling.apply(glued, {"Trellem": "Trellum"})[0] == [Word(" Trellum", 0, 300, None), glued[2]]
    # The spaces of a form match any run of them, a line's end too
    assert written(said(" Trel", "\n Lum"), {"Trel Lum": "Trellum"})[0] == [" Trellum"]
    # Two forms that share a word: the three words are one
    shared = [Word(" Trel", 0, 100, 0.5), Word("lem-Zor", 200, 300, 0.5), Word("blat", 400, 500, 0.5),
              Word(" Trellem", 600, 700, 0.5)]
    assert spelling.apply(shared, {"Trellem": "Trellum", "Zorblat": "Zorblatt"}) == (
        [Word(" Trellum-Zorblatt", 0, 500, 0.125), Word(" Trellum", 600, 700, 0.5)], {"Trellem": 2, "Zorblat": 1})


def test_the_longest_form_wins_and_what_is_written_is_not_searched_again():
    table = {"Trel Lum": "Trellum", "Trel Lum Show": "The Trellum Show", "Trellum": "X", "A": "B", "B": "A"}
    assert written(said(" Trel", " Lum", " Show", " Trel", " Lum", " A", " B"), table) == (
        [" The Trellum Show", " Trellum", " B", " A"], {"Trel Lum Show": 1, "Trel Lum": 1, "A": 1, "B": 1})


def test_nothing_to_write_gives_the_words_themselves():
    words = said(" Trellem", " left.")
    for table in ({}, {"Quibbix": "Quibix"}, {"Trellem": "Trellem"}):  # the last takes back an earlier file's entry
        out, times = spelling.apply(words, table)
        assert out is words and times == {}
    assert spelling.apply([], {"Trellem": "Trellum"}) == ([], {})


def test_the_subtitles_and_the_text_take_the_forms_written():
    words = said(" Trel", " Lum", " met", " Quibix.", " He", " left.")
    out, _ = spelling.apply(words, {"Trel Lum": "Trellum", "Quibix": "Quibbix"})
    assert [s.text for s in transcript.sentences(out)] == ["Trellum met Quibbix.", "He left."]


def test_a_form_is_kept_in_one_form_whatever_the_editor_saved():
    assert spelling.form("  le \t van\n") == "le van"
    assert spelling.form("e\u0301te\u0301") == "été" and len(spelling.form("e\u0301te\u0301")) == 3


@pytest.mark.parametrize("heard, to_write, wrong", [
    ("", "Trellum", "the form heard: nothing is between the quotes"),
    ("...", "Trellum", "the form heard: it holds no letter and no digit"),
    ("Trel\u200blem", "Trellum", "the form heard: no control or invisible format character may be in it"),
    ("x" * 101, "Trellum", "the form heard has 101 characters: it may have 100 at most"),
    ("Trellem", "", "the form to write: nothing is between the quotes"),
    ("Trellem", "?!", "the form to write: it holds no letter and no digit"),
    ("Trellem", "Trel\x07lum", "the form to write: no control or invisible format character may be in it"),
    ("Dr", "Dr.", "the form to write may not end with . ? ! or …: the mark after the form heard is kept as it is"),
    ("Trellem", 'Trellum!"', "the form to write may not end with . ? ! or …: the mark after the form heard is kept "
                             "as it is"),
])
def test_an_entry_that_cannot_be_used_says_why(heard, to_write, wrong):
    assert spelling.error(heard, to_write) == wrong


def test_an_entry_may_hold_marks_inside_and_take_one_back():
    for heard, to_write in (("St. Trellem", "Saint-Trellum"), ("Trellem", "Trellem"), ("x" * 100, "Dr. Zorblat"),
                            ("C++", "C plus plus"), ("l'ete", "l'été")):
        assert spelling.error(heard, to_write) is None


def test_a_run_tells_the_forms_it_wrote_the_most_frequent_first():
    table = {f"h{n}": f"w{n}" for n in range(12)}
    assert spelling.told({}, table) is None
    assert spelling.told({"h1": 1, "h2": 5}, table) == 'spellings: "h2" as "w2" 5 times, "h1" as "w1" once'
    line = spelling.told({f"h{n}": n + 1 for n in range(12)}, table)
    assert line.startswith('spellings: "h11" as "w11" 12 times, "h10" as "w10" 11 times, ')
    assert line.endswith('"h4" as "w4" 5 times, and 4 more forms')


def content(folder: Path) -> dict:
    """Every file under `folder` with its bytes: state() without the times."""
    return {name: data for name, (data, _) in state(folder).items()}


def respelt(text: str) -> str:
    return text.replace("Americans", "Zorblatians").replace("country can", "land may")


def test_name_writes_a_videos_list_into_its_files_and_an_entry_taken_away_brings_back_what_was_heard(made, capsys):
    before, steps = state(made), project(made)["steps"]
    own = made / "settings.toml"
    own.write_text('[spellings]\n"Americans" = "Zorblatians"\n"country can" = "land may"\n"you" = "you"\n'
                   '"Quibix" = "Quibbix"\n', encoding="utf-8")
    files = f"subtitles: {made / 'talk.srt'}; text: {made / 'talk.txt'}"
    # Two words made one: 13, where Whisper gave 14
    assert command(capsys, "name", made) == (0, [
        f"spellings: 4 entries from {own}",
        'spellings: "Americans" as "Zorblatians" once, "country can" as "land may" once',
        f"13 words, 6 sentences; {files}"])
    assert (read(made / "talk.srt"), read(made / "talk.txt")) == (respelt(SPEAKERS_SRT), respelt(SPEAKERS_TEXT))
    transcript_json = read(made / "transcript.json")
    assert "Zorblatians" in transcript_json and "land may" in transcript_json and "Americans" not in transcript_json
    p = project(made)
    assert p["spellings"] == {"Americans": 1, "country can": 1} == pipeline.open_project(made).spellings
    assert p["settings"]["spellings"] == {"Americans": "Zorblatians", "country can": "land may", "you": "you",
                                          "Quibix": "Quibbix"}
    # What was heard, and what each step was made with, are as they were: nothing is transcribed again
    after = state(made)
    assert {name for name in after if after[name] != before.get(name)} == {
        Path(name) for name in ("settings.toml", "talk.srt", "talk.txt", "transcript.json", "project.json")}
    assert p["steps"] == steps and "Americans" in read(made / "whisper.json")
    # The same list again changes no file
    assert command(capsys, "name", made)[0] == 0 and state(made) == after
    # An entry that finds nothing more: the count is gone with it
    own.write_text('[spellings]\n"Americans" = "Zorblatians"\n', encoding="utf-8")
    assert command(capsys, "name", made)[1][:2] == [f"spellings: 1 entry from {own}",
                                                    'spellings: "Americans" as "Zorblatians" once']
    assert project(made)["spellings"] == {"Americans": 1}
    assert read(made / "talk.srt") == SPEAKERS_SRT.replace("Americans", "Zorblatians")
    # Without the list, every file is back as the run made it
    own.unlink()
    assert command(capsys, "name", made) == (0, [f"14 words, 6 sentences; {files}"])
    assert content(made) == {name: data for name, (data, _) in before.items()}
    assert pipeline.open_project(made).spellings == {}


def test_two_entries_that_swap_two_forms_give_the_same_files_at_each_run(made, capsys):
    (made / "settings.toml").write_text('[spellings]\n"my" = "for"\n"for" = "my"\n', encoding="utf-8")
    assert command(capsys, "name", made)[1][1] == 'spellings: "my" as "for" once, "for" as "my" once'
    swapped = state(made)
    assert "And so, for\n" in read(made / "talk.txt") and "\ndo my\n" in read(made / "talk.txt")
    assert command(capsys, "name", made)[0] == 0 and state(made) == swapped


def test_a_list_changed_after_a_run_is_written_by_the_next_without_an_engine(run):
    data = run.tmp / "data/settings.toml"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text('[spellings]\n"Americans" = "Zorblatians"\n', encoding="utf-8")
    folder = run()
    assert run.messages[0] == f"spellings: 1 entry from {data}"
    assert 'spellings: "Americans" as "Zorblatians" once' in run.messages
    assert read(folder / "talk.srt") == SPEAKERS_SRT.replace("Americans", "Zorblatians")
    assert "Americans" in read(folder / "whisper.json") and project(folder)["spellings"] == {"Americans": 1}
    work, steps = run.work(), project(folder)["steps"]
    data.write_text('[spellings]\n"country can" = "land may"\n', encoding="utf-8")
    run()
    assert read(folder / "talk.txt") == SPEAKERS_TEXT.replace("country can", "land may")
    assert run.work() == work and project(folder)["steps"] == steps
    assert project(folder)["spellings"] == {"country can": 1}
