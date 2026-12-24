"""Profiles: settings for a kind of video, each a settings file with a name, in the data folder's profiles/. The project
of a video transcribed with one keeps a copy of its values, which every later command on it takes: read from the file
each time, a name added to a profile's prompt would transcribe again every video made with it."""
import unicodedata
from pathlib import Path

from local_transcribe import fileio, library, paths, settings

NONE = ""  # in_effect()'s and transcribe_video()'s `name` for no profile: text, so that the app can send it


def folder() -> Path:
    return paths.data_dir() / "profiles"


def _files() -> dict[str, list[Path]]:
    """The profiles' files under library.key() of their names, in its order: names that differ by their capitals or by
    the form of their accents are one name, and on some systems one file."""
    found = {}
    for path in folder().iterdir() if folder().is_dir() else []:
        # Not glob(): whether it ignores the suffix's capitals depends on the system. macOS leaves "._podcast.toml"
        # beside podcast.toml on a disk it shares
        if path.suffix.lower() == ".toml" and not path.name.startswith(".") and path.is_file():
            found.setdefault(library.key(path.stem), []).append(path)
    return {key: sorted(found[key]) for key in sorted(found)}


def _only(files: list[Path]) -> Path:
    """The file of a name, of those _files() gives it; raises ValueError for several."""
    if len(files) > 1:
        raise ValueError(f"{settings.listed([str(path) for path in files])} are one name in two spellings: rename one "
                         "of them")
    return files[0]


def find(name: str) -> settings.Profile:
    """The profile `name`, as its file is now. Raises ValueError when no file, or more than one, has that name, and
    settings.SettingsError when the file cannot be used."""
    files = _files()
    if library.key(name) not in files:
        names = [unicodedata.normalize("NFC", same[0].stem) for same in files.values()]
        there = f"there {'is' if len(names) == 1 else 'are'} {settings.listed(names)}" if names else "there is none yet"
        raise ValueError(f"no profile {name} in {folder()}: {there}; settings --profile NAME writes one")
    return settings.read_profile(_only(files[library.key(name)]))


def listing() -> list[settings.Profile]:
    """Every profile, by name; `error` says why one cannot be used."""
    found = []
    for files in _files().values():
        for path in files:
            try:
                _only(files)
                found.append(settings.read_profile(path))
            except (OSError, ValueError) as e:
                found.append(settings.Profile(unicodedata.normalize("NFC", path.stem), {}, path, str(e)))
    return found


# Windows opens a device under these names, with any extension. Refused everywhere: a data folder may be copied there
_DEVICES = {"con", "prn", "aux", "nul", *(f"{port}{n}" for port in ("com", "lpt") for n in range(1, 10))}
MAX_NAME = 60  # characters


def _name_error(name: str) -> str | None:
    """What is wrong with the name of a new profile, in NFC, or None: it is a file's on every system, and one word in a
    shell."""
    if not name[:1].isalnum() or any(unicodedata.category(ch)[0] not in "LM" and unicodedata.category(ch) != "Nd"
                                     and ch not in "-_" for ch in name):
        return "use letters, digits, - and _, with a letter or a digit first"
    if len(name) > MAX_NAME:
        return f"{MAX_NAME} characters at most"
    return "Windows keeps this name for a device" if name.casefold() in _DEVICES else None


def to_edit(name: str) -> Path:
    """The file of the profile `name`, there or to be written. Raises ValueError when more than one file has that name,
    and for one that no new file may have."""
    if files := _files().get(library.key(name)):
        return _only(files)
    name = unicodedata.normalize("NFC", name)
    error = _name_error(name)
    if error is not None:
        raise ValueError(f"{settings.brief(name)} cannot name a profile: {error}")
    return folder() / f"{name}.toml"


def write(name: str, values: dict[str, dict]) -> Path:
    """Makes the profile `name` set `values` ({section: {key: value}}) and nothing else, in its file, which is
    returned: there already, its other lines stay as they are (settings.set_in()), unless it cannot be changed that
    way, and is then written anew as a new one is, from the template. Nothing is written when the name cannot be a
    profile's (ValueError), or when a value, or the values together over the data folder's settings.toml, cannot be
    used (settings.SettingsError). The projects made with the profile keep their copy of it."""
    path = to_edit(name)
    profile = settings.profile(unicodedata.normalize("NFC", path.stem), values)
    settings.load(paths.data_dir() / settings.FILE, profile=profile)
    text = None
    try:
        text = settings.set_in(path.read_bytes().decode("utf-8-sig"), profile.values)
    except (FileNotFoundError, UnicodeDecodeError):
        pass
    if text is None:
        text = settings.set_in(settings.template(settings.PROFILE), profile.values)
    path.parent.mkdir(parents=True, exist_ok=True)
    fileio.write_text(path, text)
    return path


def remove(name: str) -> Path:
    """Deletes the file of the profile `name`, which is returned. The projects made with it keep their copy, and their
    later runs take it still. Raises ValueError when no file, or more than one, has that name."""
    files = _files().get(library.key(name))
    if not files:
        raise ValueError(f"no profile {name} in {folder()}")
    path = _only(files)
    path.unlink()
    return path


def in_effect(project_folder: Path, project: dict, name: str | None = None,
              options: dict | None = None) -> settings.Chosen:
    """The settings in effect for the project in `project_folder`, whose project.json holds `project` ({} when it holds
    none, or another video's): the defaults, the data folder's settings.toml, the profile, the project folder's
    settings.toml, then a run's `options`, as settings.load() takes them. The profile is the one `name` names, or none
    (NONE), or the copy `project` keeps (None). Nothing else may read a project folder's settings: it would miss the
    profile."""
    try:
        if name is None:
            profile = settings.kept_profile(project, project_folder / "project.json")
        else:
            profile = find(name) if name != NONE else None
        return settings.load(paths.data_dir() / settings.FILE, project_folder / settings.FILE, profile, options)
    except settings.SettingsError as e:
        # Correcting the profile's file would not help: the values refused are the copy's
        if name is None and settings.KEPT in str(e):
            raise settings.SettingsError(f"{e}; transcribe its video again with --profile NAME "
                                         "or --no-profile") from None
        raise


def changed_since(chosen: settings.Chosen) -> Path | None:
    """The file of the profile the project keeps, when it sets other values than the copy by now, or cannot be read.
    None when it sets the same, whatever its comments; when no file, or more than one, has that name; and when `chosen`
    has no kept profile."""
    kept, files = chosen.profile, []
    if kept is None or kept.path is not None:
        return None
    try:
        files = _files().get(library.key(kept.name), [])
        return files[0] if len(files) == 1 and settings.read_profile(files[0]).values != kept.values else None
    except (OSError, ValueError):  # said, never an error: the copy is all that is needed
        return files[0] if files else None


def line(chosen: settings.Chosen) -> str | None:
    """What is said of the profile of `chosen`, None without one."""
    profile = chosen.profile
    if profile is None:
        return None
    if profile.path is not None:
        return f"profile {profile.name}, from {profile.path}" + (
            "" if profile.values else ": it sets nothing, every line of it is commented out")
    changed = changed_since(chosen)
    return f"profile {profile.name}, kept by this project" + (
        f"; {changed} has changed since: give --profile again to take it as it is now" if changed else "")


def told(chosen: settings.Chosen, transcribing: bool = True) -> list[str]:
    """What a command says of the settings it takes: the profile; each value that differs from the default, but not this
    run's options, which the user has just typed; and each value of the profile that a later one replaces. Without
    `transcribing`, nothing of [transcribe], which `name` does not apply."""
    said = line(chosen)
    lines = [said] if said is not None else []
    changed = {name for name, _, origin in chosen.changed() if origin != settings.THIS_RUN}
    for row in settings.view(chosen):
        section, key = row.name.split(".")
        if section == "transcribe" and not transcribing:
            continue
        if row.name in changed:
            lines.append(f"setting {row.name} = {settings.brief(row.value)}, from {row.origin}")
        of_profile = chosen.profile.values.get(section, {}) if chosen.profile is not None else {}
        if of_profile.get(key, row.value) != row.value:
            replaced, now = settings.told_apart(of_profile[key], row.value)
            lines.append(f"profile {chosen.profile.name}'s {row.name} = {replaced} gives way to {now}, from "
                         f"{row.origin}")
    return lines
