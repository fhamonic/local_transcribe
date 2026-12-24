"""The videos of a session: what a drop gives, a video's state from its project folder, and the profile option of a
run."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_transcribe import profiles
from local_transcribe_gui import videos
from local_transcribe_gui.videos import Video


def touch(folder: Path, *names: str) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"x")
    return [folder / name for name in names]


def test_a_folder_gives_its_videos_by_name_and_a_file_is_taken_whatever_its_name(tmp_path):
    show = tmp_path / "show"
    touch(show, "episode-10.mp4", "episode-2.MKV", "Episode-1.mp3", "notes.txt", "cover.png", ".hidden.mp4",
          "episode-2.srt")
    touch(show / "episode-2.MKV.transcript", "audio.wav")
    (show / "clips.mov").mkdir()
    (odd,) = touch(tmp_path, "recording.dat")
    assert videos.found([show]) == [show / "Episode-1.mp3", show / "episode-2.MKV", show / "episode-10.mp4"]
    assert videos.found([odd, show / "notes.txt", show, show / "episode-10.mp4", tmp_path / "gone.mp4"]) == [
        odd, show / "notes.txt", show / "Episode-1.mp3", show / "episode-2.MKV", show / "episode-10.mp4"]


def speaker(by=None, ask=None):
    return SimpleNamespace(by=by, ask=ask)


def test_a_video_added_is_ticked_unless_it_is_transcribed_already_and_is_added_once(projects, tmp_path):
    projects.of["done.mp4"] = SimpleNamespace(speakers=[speaker(by="you"), speaker(by="voice")])
    projects.of["asked.mp4"] = SimpleNamespace(speakers=[speaker(), speaker(ask={"names": ["Quibbix"]}),
                                                         speaker(by="you")])
    # A video's only voice is named nowhere, unless naming asks about it
    projects.of["alone.mp4"] = SimpleNamespace(speakers=[speaker()])
    projects.of["known.mp4"] = SimpleNamespace(speakers=[speaker(ask={"names": ["Quibbix"]})])
    paths = [tmp_path / name for name in ("new.mp4", "done.mp4", "asked.mp4", "alone.mp4", "known.mp4")]
    held = videos.added([], paths)
    assert [(v.name, v.ticked, v.state, videos.status(v)) for v in held] == [
        ("new.mp4", True, "new", ("new", 0)), ("done.mp4", False, "done", ("done", 0)),
        ("asked.mp4", False, "done", ("to_name", 2)), ("alone.mp4", False, "done", ("done", 0)),
        ("known.mp4", False, "done", ("to_name", 1))]
    assert videos.added(held, [*paths, tmp_path / "other.mp4"])[0].name == "other.mp4"


def test_what_cannot_be_read_is_said_and_a_video_not_transcribed_yet_says_nothing(projects, tmp_path):
    projects.refused["taken.mp4"] = "the folder holds the project of another file"
    folder = tmp_path / "broken.mp4.transcript"
    folder.mkdir()
    (folder / "project.json").write_text("{}", encoding="utf-8")
    projects.of["broken.mp4"] = ValueError("diarization.json is not the diarization project.json names")
    new, taken, broken = videos.added([], [tmp_path / name for name in ("new.mp4", "taken.mp4", "broken.mp4")])
    assert (new.unreadable, videos.status(new)) == (None, ("new", 0))
    assert (taken.unreadable, videos.status(taken)) == ("the folder holds the project of another file",
                                                        ("unreadable", 0))
    assert broken.unreadable == "diarization.json is not the diarization project.json names" and broken.ticked


def test_a_run_that_ends_reads_the_project_again_and_keeps_why_it_failed(projects, tmp_path):
    (video,) = videos.added([], [tmp_path / "talk.mp4"])
    video.choice = "podcast"
    videos.finished(video, "no GPU works, and the CPU model is missing")
    assert (video.state, videos.status(video), video.ticked, video.choice) == ("failed", ("failed", 0), True,
                                                                              "podcast")
    projects.of["talk.mp4"], projects.kept["talk.mp4"] = SimpleNamespace(speakers=[]), "podcast"
    videos.finished(video, None)
    assert (video.state, video.failed, video.ticked, video.choice, video.kept) == ("done", None, False, None, "podcast")


@pytest.mark.parametrize("kept, changed, choice, option", [
    (None, False, None, []),  # a new video with no choice: no profile, and nothing to say
    (None, False, "podcast", ["--profile", "podcast"]),
    (None, False, profiles.NONE, []),
    ("podcast", False, None, []),  # its own: naming it again would take its file as it is now
    ("podcast", False, "podcast", []),
    ("podcast", True, None, ["--profile", "podcast"]),  # which is what a changed file asks for
    ("podcast", False, "interview", ["--profile", "interview"]),
    ("podcast", False, profiles.NONE, ["--no-profile"]),
])
def test_a_run_names_a_profile_only_when_the_choice_or_its_file_changed(kept, changed, choice, option):
    video = Video(Path("talk.mp4"), kept=kept, changed=changed, choice=choice)
    assert videos.profile_option(video) == option
    assert video.profile == (choice if choice is not None else kept or "")


def corrected(video: Video) -> list[tuple[str, str, str]]:
    videos.read(video)
    return [(c.heard, c.written, c.where) for c in video.corrections]


def test_a_correction_goes_to_the_videos_own_file_or_to_every_videos_and_is_taken_back_where_it_counts(projects,
                                                                                                      tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    projects.of["a.mp4"] = SimpleNamespace(folder=folder, speakers=[], spellings={"Trel lem": 3})
    (video,) = videos.added([], [tmp_path / "a.mp4"])
    own, every = folder / "settings.toml", tmp_path / "data/settings.toml"
    assert video.corrections == [] and videos.times(video, " Trel  lem ") == 3 and videos.times(video, "Quibix") == 0

    videos.correct(video, " Trel  lem ", "Trellum", every=False)
    assert corrected(video) == [("Trel lem", "Trellum", videos.OWN)] and not every.exists()
    # For every video: the data folder's file says it, and the video's own entry, which would win, is gone
    videos.correct(video, "Trel lem", "Trélum", every=True)
    assert corrected(video) == [("Trel lem", "Trélum", videos.EVERY)]
    assert '"Trel lem"' not in own.read_text(encoding="utf-8")
    # Taken back in this video only: the other videos keep it, and this one writes the form as it is heard
    videos.take_back(video, "Trel lem", every=False)
    assert corrected(video) == [] and '"Trel lem" = "Trélum"\n' in every.read_text(encoding="utf-8")
    assert '"Trel lem" = "Trel lem"\n' in own.read_text(encoding="utf-8")
    videos.correct(video, "Trel lem", "Trellum", every=False)
    assert corrected(video) == [("Trel lem", "Trellum", videos.OWN)]
    # Taken back in every video: no file holds it any more
    videos.take_back(video, "Trel lem", every=True)
    assert corrected(video) == []
    assert not [file for file in (own, every) if '"Trel lem"' in file.read_text(encoding="utf-8")]


def test_a_correction_of_the_profile_a_project_keeps_gives_way_in_the_videos_own_file(projects, tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    folder.mkdir()
    kept = '{"profile": {"name": "podcast", "settings": {"spellings": {"Quibix": "Quibbix"}}}}'
    (folder / "project.json").write_text(kept, encoding="utf-8")
    projects.of["a.mp4"] = SimpleNamespace(folder=folder, speakers=[], spellings={})
    (video,) = videos.added([], [tmp_path / "a.mp4"])
    own, every = folder / "settings.toml", tmp_path / "data/settings.toml"
    assert (video.kept, corrected(video)) == ("podcast", [("Quibix", "Quibbix", videos.PROFILE)])
    # The profile's list comes after every video's: for this video, its own file says it too
    videos.correct(video, "Quibix", "Quibbyx", every=True)
    assert corrected(video) == [("Quibix", "Quibbyx", videos.OWN)]
    assert '"Quibix" = "Quibbyx"\n' in every.read_text(encoding="utf-8")
    videos.take_back(video, "Quibix", every=True)
    assert corrected(video) == [] and '"Quibix"' not in every.read_text(encoding="utf-8")
    assert '"Quibix" = "Quibix"\n' in own.read_text(encoding="utf-8")
    assert (folder / "project.json").read_text(encoding="utf-8") == kept


def test_a_form_that_corrections_wrote_is_corrected_and_taken_back_where_each_was_heard(projects, tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    projects.of["a.mp4"] = SimpleNamespace(folder=folder, speakers=[], spellings={"Trellem": 2, "Trelum": 1})
    (video,) = videos.added([], [tmp_path / "a.mp4"])
    own, every = folder / "settings.toml", tmp_path / "data/settings.toml"
    assert videos.correct(video, "Trellem", "Trellum", every=False) == ["Trellem"]
    assert videos.correct(video, "Trelum", "Trellum", every=True) == ["Trelum"]
    listed = [videos.Correction(*entry) for entry in corrected(video)]
    assert sorted(videos.heard_as(listed, " Dr  Trellum ")) == ["Dr Trellem", "Dr Trellum", "Dr Trelum"]
    assert videos.heard_as(listed, "Trellums") == ["Trellums"] and videos.heard_as([], "Trellum") == ["Trellum"]
    # The text shows Trellum where the list wrote it: corrected, it is where it was heard so and where each form was
    heard = videos.correct(video, "Trellum", "Trélum", every=False)
    assert heard[0] == "Trellum" and sorted(heard) == ["Trellem", "Trellum", "Trelum"]
    assert sorted(corrected(video)) == [(form, "Trélum", videos.OWN) for form in ("Trellem", "Trellum", "Trelum")]
    assert sum(videos.times(video, form) for form in heard) == 3
    assert '"Trelum" = "Trellum"\n' in every.read_text(encoding="utf-8")
    # Taken back by the form the text shows now: each correction that writes it is, and none other
    videos.correct(video, "Quibix", "Quibbix", every=False)
    assert sorted(videos.take_back(video, "Trélum", every=False)) == ["Trellem", "Trellum", "Trelum"]
    assert corrected(video) == [("Quibix", "Quibbix", videos.OWN)]
    assert '"Trelum" = "Trelum"\n' in own.read_text(encoding="utf-8")  # every video's entry, taken back here
    assert videos.take_back(video, "Trellum", every=False) == []
    # Written again as the form that was heard: the correction that wrote it is taken back
    videos.correct(video, "Trellem", "Trellum", every=False)
    assert videos.correct(video, "Trellum", "Trellem", every=False) == ["Trellum", "Trellem"]
    assert sorted(corrected(video)) == [("Quibix", "Quibbix", videos.OWN), ("Trellum", "Trellem", videos.OWN)]
    assert '\n"Trellem" =' not in own.read_text(encoding="utf-8")  # no entry that writes it as it is heard


def test_a_correction_whose_other_form_cannot_be_kept_writes_nothing(projects, tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    projects.of["a.mp4"] = SimpleNamespace(folder=folder, speakers=[], spellings={})
    (video,) = videos.added([], [tmp_path / "a.mp4"])
    long = "Quibbix " * 6 + "Zorblat"
    videos.correct(video, long, "QZ", every=False)
    before = (folder / "settings.toml").read_text(encoding="utf-8")
    # "QZ and QZ" is fine by itself; as it was heard, it is longer than a form heard may be
    for every in (False, True):
        with pytest.raises(ValueError, match=f"the form heard has {2 * len(long) + 5} characters"):
            videos.correct(video, "QZ and QZ", "Trellum", every)
    assert (folder / "settings.toml").read_text(encoding="utf-8") == before and not (tmp_path / "data").exists()
    # An entry of every video's file written over two lines, which only an editor changes: the form it writes is not
    # corrected for every video, not even where it was heard so
    by_hand = '[spellings]\n"Trellem" = """\nTrellum"""\n'
    (tmp_path / "data").mkdir()
    (tmp_path / "data/settings.toml").write_text(by_hand, encoding="utf-8")
    assert (long, "QZ", videos.OWN) in corrected(video) and ("Trellem", "Trellum", videos.EVERY) in corrected(video)
    with pytest.raises(ValueError, match=r"its \[spellings\] cannot be changed from here: change it in an editor"):
        videos.correct(video, "Trellum", "Trélum", every=True)
    assert (tmp_path / "data/settings.toml").read_text(encoding="utf-8") == by_hand
    assert (folder / "settings.toml").read_text(encoding="utf-8") == before


def test_a_correction_that_the_list_cannot_hold_is_refused_and_writes_nothing(projects, tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    projects.of["a.mp4"] = SimpleNamespace(folder=folder, speakers=[], spellings={})
    (video,) = videos.added([], [tmp_path / "a.mp4"])
    for heard, written, why in (("Dr", "Dr.", "the form to write may not end with"),
                                ("...", "Trellum", "the form heard: it holds no letter and no digit"),
                                ("TZQ", "Trellum-Zorblat-Quibbix", r"may have 21 characters at most \(half a line\)")):
        for every in (False, True):
            with pytest.raises(ValueError, match=why):
                videos.correct(video, heard, written, every)
    assert not folder.exists() and not (tmp_path / "data").exists()
    # A video with narrower lines than the others: what it cannot take is not written for every video either
    folder.mkdir()
    (folder / "settings.toml").write_text("[subtitles]\nmax_line = 33\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"may have 16 characters at most \(half a line\)"):
        videos.correct(video, "TZQ", "Trellum-Zorblat-Quibb", every=True)
    assert not (tmp_path / "data").exists()
    videos.correct(video, "TZQ", "Trellum-Zorblat", every=True)
    assert corrected(video) == [("TZQ", "Trellum-Zorblat", videos.EVERY)]
