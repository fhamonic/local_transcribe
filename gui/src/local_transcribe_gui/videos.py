"""The videos of a session, without Qt: which files a drop or a folder gives, each video's state as its project folder
tells it, the profile a run of it takes, and the corrections of its spelling list."""
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from local_transcribe import fileio, paths, pipeline, profiles, settings, spelling

# What a folder gives: a file dropped or opened by itself is taken whatever its name, as ffmpeg may read it
MEDIA = frozenset((".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".wmv",
                   ".flv", ".ogv", ".3gp", ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"))
NEW, DONE, FAILED = "new", "done", "failed"
OWN, EVERY, PROFILE = "own", "every", "profile"  # the file a correction comes from: the video's, every video's, or not


@dataclass(frozen=True)
class Correction:
    """An entry of the spelling list in effect for a video: a form the text had, and how it is written instead."""
    heard: str
    written: str
    where: str  # OWN, EVERY or PROFILE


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
    corrections: list[Correction] = field(default_factory=list)  # of its spelling list, those that write a form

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
    video.project, video.kept, video.changed, video.unreadable, video.corrections = None, None, False, None, []
    try:
        folder, chosen = pipeline.video_settings(video.path, report=lambda message: None)
    except (OSError, ValueError) as e:  # the file is gone, a settings file cannot be used, another video's project
        video.unreadable = str(e)
        return
    video.corrections = _corrections(folder, chosen)
    if chosen.profile is not None:
        video.kept, video.changed = chosen.profile.name, profiles.changed_since(chosen) is not None
    try:
        video.project = pipeline.open_project(folder)
    except ValueError as e:
        # No project.json is a video not transcribed yet, of which there is nothing to say
        if (folder / "project.json").is_file() and "does not describe a finished transcription" not in str(e):
            video.unreadable = str(e)


def _corrections(folder: Path, chosen: settings.Chosen) -> list[Correction]:
    """The entries of the spelling list of `chosen`, the settings of the project in `folder`, that write a form
    another way: one that writes a form as it is heard only takes another file's back."""
    files = {folder / settings.FILE: OWN, paths.data_dir() / settings.FILE: EVERY}
    return [Correction(heard, written, files.get(origin, PROFILE))
            for heard, written, origin in settings.spellings(chosen) if written != heard]


def _written(folder: Path, heard: str) -> str | None:
    """How the spelling list in effect for the project in `folder` writes the form `heard`; None when it has no entry
    for it."""
    return _in_effect(folder).settings.spellings.get(spelling.form(heard))


def _in_effect(folder: Path) -> settings.Chosen:
    return profiles.in_effect(folder, fileio.read_json(folder / "project.json"))


def heard_as(corrections: list[Correction], shown: str) -> list[str]:
    """The forms heard that the form `shown` of a text may stand for: itself, and for each of `corrections` whose
    written form is whole in it, `shown` with that part as it was heard. The text shows what the list wrote, and the
    list holds what was heard: "Trellum" picked in a text where the list writes "Trellem" so is "Trellem" too. Each
    correction is put back alone: a form that spans what two corrections wrote is not found."""
    shown = spelling.form(shown)
    forms = [shown]
    for found in corrections:
        heard = spelling.form(spelling.whole([found.written]).sub(lambda _: found.heard, shown))
        if heard not in forms:
            forms.append(heard)
    return forms


def correct(video: Video, shown: str, written: str, every: bool) -> list[str]:
    """Makes the spelling list write the form `shown` of the text of `video` as `written`, where it was heard so and
    where a correction wrote it (heard_as()): for this video, in its own settings file, or with `every` for every
    video, in the data folder's. The video's next `name` writes its text with it. Returns the forms heard it is now
    written for. Raises settings.SettingsError, a ValueError, when an entry or a file cannot be used: nothing is
    written then."""
    folder, written = video.project.folder, spelling.form(written)
    forms = heard_as(_corrections(folder, _in_effect(folder)), shown)
    for heard in forms:  # first whether each can be kept, with this video's line and every video's
        if heard != written:
            profiles.set_spelling(heard, written, folder, write=False)
            if every:
                profiles.set_spelling(heard, written, write=False)
    for heard in forms:
        if heard == written:  # the correction that wrote `shown` from the form now asked for
            _take_back(folder, heard, every)
        else:
            _correct(folder, heard, written, every)
    return forms


def _correct(folder: Path, heard: str, written: str, every: bool) -> None:
    if every:
        profiles.set_spelling(heard, written)
        profiles.set_spelling(heard, None, folder)  # the video's own entry would win over it
    else:
        profiles.set_spelling(heard, written, folder)
    # The profile's list comes after every video's: the video's own file, which comes last, then says it too
    if _written(folder, heard) != written:
        profiles.set_spelling(heard, written, folder)


def take_back(video: Video, shown: str, every: bool) -> list[str]:
    """Makes the spelling list leave as they are heard the forms that the form `shown` of the text of `video` stands
    for (heard_as()): in this video, or with `every` in every video too. An entry of the profile, or without `every`
    of every video's file, stays in its file: the video's own file then writes the form as it is heard, which takes
    it back there. Returns the forms heard it took back. Raises settings.SettingsError as correct()."""
    folder = video.project.folder
    listed = _corrections(folder, _in_effect(folder))
    forms = [heard for heard in heard_as(listed, shown) if any(found.heard == heard for found in listed)]
    for heard in forms:
        _take_back(folder, heard, every)
    return forms


def _take_back(folder: Path, heard: str, every: bool) -> None:
    if every:
        profiles.set_spelling(heard, None)
    profiles.set_spelling(heard, None, folder)
    if _written(folder, heard) not in (None, heard):
        profiles.set_spelling(heard, heard, folder)


def times(video: Video, heard: str) -> int:
    """How many times the last run of `video` wrote the form `heard` another way."""
    return video.project.spellings.get(spelling.form(heard), 0) if video.project is not None else 0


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
