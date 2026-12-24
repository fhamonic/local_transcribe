"""open_project(), what a front end shows of a finished project: its speakers with their names, their turns and what
naming asks about them, its sentences, its warnings and its files; never a voiceprint; and what is refused."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from local_transcribe import cli, fileio, pipeline
from test_name import (A_TURNS, B_TURNS, command, files_line, made, person_scoring, prebuilt, stand_in,  # noqa: F401
                       voiceprints)  # made, prebuilt, stand_in: the fixtures
from test_pipeline import project


def test_a_finished_project_opens_with_its_speakers_their_turns_its_sentences_and_its_files(made):
    o = pipeline.open_project(made)
    assert (o.folder, Path(o.source).name, o.language, o.model, o.profile, o.warnings) == (
        made, "talk.mp3", "en", "large-v3", None, [])
    assert o.seconds == project(made)["media"]["duration_s"] > 10
    assert [(s.label, s.letter, s.name, s.by, s.person, s.sample_of, s.ask) for s in o.speakers] == [
        ("speaker_1", "A", "Speaker A", None, None, None, None),
        ("speaker_2", "B", "Speaker B", None, None, None, None)]
    assert [s.turns for s in o.speakers] == [[tuple(t) for t in A_TURNS], [tuple(t) for t in B_TURNS]]
    assert [(s.seconds, s.words) for s in o.speakers] == [(6.0, 7), (5.0, 7)]
    assert [(s.text, s.speaker) for s in o.sentences] == [
        ("And so, my", 0), ("fellow Americans, ask", 1), ("not what", 0), ("your country can", 1), ("do for", 0),
        ("you.", 1)]
    assert all(0 <= s.start_ms <= s.end_ms for s in o.sentences) and o.sentences[1].start_ms == 2360
    assert (o.subtitles, o.text, o.spellings) == (made / "talk.srt", made / "talk.txt", {})
    # A file that is gone is not offered
    (made / "talk.txt").unlink()
    assert pipeline.open_project(made).text is None


def test_a_speaker_named_and_registered_opens_with_its_person_and_never_a_voiceprint(made, capsys):
    assert command(capsys, "name", made, "A", "Zorblat", "--register")[0] == 0
    assert command(capsys, "name", made, "B", "Trellum Ézquiv")[0] == 0
    a, b = pipeline.open_project(made).speakers
    assert (a.name, a.by, a.person, a.sample_of) == ("Zorblat", "you", project(made)["speakers"][0]["person"],
                                                    "Zorblat")
    assert (b.name, b.by, b.person, b.sample_of) == ("Trellum Ézquiv", "you", None, None)
    assert len(a.person) == 32
    shown = json.dumps(asdict(pipeline.open_project(made)), default=str)
    assert "vector" not in shown and "embedding" not in shown


def test_a_question_opens_with_the_speaker_it_is_about(made, capsys):
    quibbix = person_scoring("Quibbix", voiceprints(made)["speaker_1"]["vector"], 0.55)
    assert command(capsys, "name", made)[0] == 0
    a, b = pipeline.open_project(made).speakers
    assert a.ask == {"people": [quibbix.id], "names": ["Quibbix"], "scores": [0.55], "too": False, "twin": None}
    assert b.ask is None and (a.name, a.by) == ("Speaker A", None)


def test_a_kept_profile_and_the_warnings_open_with_the_project(made):
    p = project(made)
    fileio.write_json(made / "project.json", {**p, "profile": {"name": "podcast", "settings": {}},
                                              "warnings": ["Whisper skipped speech after 0:12"]})
    o = pipeline.open_project(made)
    assert (o.profile, o.warnings) == ("podcast", ["Whisper skipped speech after 0:12"])


def test_what_is_not_a_finished_project_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no such folder$"):
        pipeline.open_project(tmp_path / "talk.mp3.transcript")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="holds no project of local-transcribe: transcribe a video first$"):
        pipeline.open_project(tmp_path / "empty")


def test_a_transcript_or_speakers_that_are_not_the_projects_are_refused(made):
    path, sentences = made / "transcript.json", json.loads((made / "transcript.json").read_text(encoding="utf-8"))
    fileio.write_json(path, {**sentences, "sentences": [[0, 1, 0, 500, "And so", 2]]})
    with pytest.raises(ValueError, match="transcript.json is not the transcript project.json names: transcribe its "
                                         "video again$"):
        pipeline.open_project(made)
    for unreadable in ("not JSON", json.dumps({"sentences": [[0, 1, 0, 500]]}), json.dumps({"words": []})):
        path.write_text(unreadable, encoding="utf-8")
        with pytest.raises(ValueError, match="transcript.json cannot be read: transcribe its video again$"):
            pipeline.open_project(made)
    fileio.write_json(path, sentences)
    p = project(made)
    fileio.write_json(made / "project.json", {**p, "speakers": [{**p["speakers"][0], "label": "speaker_9"}]})
    with pytest.raises(ValueError, match="project.json names speakers that its diarization does not have"):
        pipeline.open_project(made)


def test_name_with_events_gives_its_lines_then_the_project_as_json(made, capsys):
    assert cli.main(["name", str(made), "--events", "jsonl"]) == 0
    out, err = capsys.readouterr()
    assert [json.loads(line) for line in out.splitlines()] == [
        {"event": "message", "text": files_line(made)}, {"event": "done", "project": str(made)}]
    assert err == ""


def test_the_forms_the_spelling_list_wrote_open_with_their_counts_whatever_a_hand_wrote_there(made):
    for written, opened in (({"Trellem": 2, "Quibix": "many", "le van": True}, {"Trellem": 2}), (["Trellem"], {})):
        fileio.write_json(made / "project.json", {**project(made), "spellings": written})
        assert pipeline.open_project(made).spellings == opened
