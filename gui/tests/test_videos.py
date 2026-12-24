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
