"""The videos of a session, without Qt: which files a drop or a folder gives, each video's state as its project folder
tells it, and the profile a run of it takes."""
import os
import re
from dataclasses import dataclass
from pathlib import Path

from local_transcribe import pipeline, profiles

# What a folder gives: a file dropped or opened by itself is taken whatever its name, as ffmpeg may read it
MEDIA = frozenset((".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".wmv",
                   ".flv", ".ogv", ".3gp", ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"))
NEW, DONE, FAILED = "new", "done", "failed"


@dataclass
class Video:
    path: Path
    ticked: bool = True
    project: object | None = None  # pipeline.open_project()'s, once it is transcribed
    kept: str | None = None  # the profile its project keeps, by name
    changed: bool = False  # that profile's file sets other values by now
    choice: str | None = None  # the profile chosen in the window: None for its own, profiles.NONE for none, or a name
    failed: str | None = None  # why its last run failed
    unreadable: str | None = None  # why its settings or its project cannot be read

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def state(self) -> str:
        return FAILED if self.failed is not None else DONE if self.project is not None else NEW

    @property
    def profile(self) -> str:
        """The profile its next run takes, by name; profiles.NONE for none."""
        return self.choice if self.choice is not None else self.kept or profiles.NONE

    @property
    def to_name(self) -> int:
        """How many of its voices wait for a name: those naming asks about, and those left at a letter when two or
        more speak. A video's only voice is named nowhere in its subtitles and text."""
        found = self.project.speakers if self.project is not None else []
        return sum(s.ask is not None or (s.by is None and len(found) > 1) for s in found)


def _natural(path: Path) -> list:
    """Sorts episode-2 before episode-10."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", path.name)]


def found(given: list[Path]) -> list[Path]:
    """The files to add for what was opened or dropped, in order: a file as it is; of a folder, the videos and
    recordings directly in it, by name, and nothing of its sub-folders: a project folder holds the audio of its
    video. Each once, as an absolute path."""
    out = []
    for path in given:
        path = Path(os.path.abspath(path))
        if path.is_dir():
            inside = sorted((p for p in path.iterdir() if p.suffix.lower() in MEDIA and not p.name.startswith(".")
                             and p.is_file()), key=_natural)
        else:
            inside = [path] if path.is_file() else []
        out += [p for p in inside if p not in out]
    return out


def added(videos: list[Video], paths: list[Path]) -> list[Video]:
    """The videos made for the `paths` that `videos` does not hold yet, each read. One already transcribed is not
    ticked: a run of it is asked for on purpose."""
    known = {v.path for v in videos}
    new = [Video(p) for p in paths if p not in known]
    for video in new:
        read(video)
        video.ticked = video.project is None
    return new


def read(video: Video) -> None:
    """Sets what the project folder of `video` tells: its project to show, when it is transcribed, and the profile it
    keeps."""
    video.project, video.kept, video.changed, video.unreadable = None, None, False, None
    try:
        folder, chosen = pipeline.video_settings(video.path, report=lambda message: None)
    except (OSError, ValueError) as e:  # the file is gone, a settings file cannot be used, another video's project
        video.unreadable = str(e)
        return
    if chosen.profile is not None:
        video.kept, video.changed = chosen.profile.name, profiles.changed_since(chosen) is not None
    try:
        video.project = pipeline.open_project(folder)
    except ValueError as e:
        # No project.json is a video not transcribed yet, of which there is nothing to say
        if (folder / "project.json").is_file() and "does not describe a finished transcription" not in str(e):
            video.unreadable = str(e)


def finished(video: Video, error: str | None) -> None:
    """After a run of `video`: its project read again, and why the run failed, when it did. One that succeeded gives
    up its tick, and the window's choice of a profile, which its project now keeps."""
    read(video)
    video.failed = error
    if error is None:
        video.choice, video.ticked = None, False


def profile_option(video: Video) -> list[str]:
    """The option of `transcribe` for the profile of `video`: none while the window's choice is the profile its
    project keeps, since naming it again would take its file as it is now, and could transcribe a finished video
    again; but when that file has changed, which is why a finished video is run again."""
    name = video.profile
    if name == (video.kept or profiles.NONE) and not video.changed:
        return []
    return ["--no-profile"] if name == profiles.NONE else ["--profile", name]


TO_NAME, UNREADABLE = "to_name", "unreadable"


def status(video: Video) -> tuple[str, int]:
    """What the list says of `video`: a state, which is a key of the language files' [state], and how many of its
    voices wait for a name."""
    if video.failed is not None:
        return FAILED, 0
    if video.project is None:
        return (UNREADABLE if video.unreadable else NEW), 0
    waiting = video.to_name
    return (TO_NAME, waiting) if waiting else (DONE, 0)
