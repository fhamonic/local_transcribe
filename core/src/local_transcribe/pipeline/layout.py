"""Project folders: where a source's project goes and the files the core writes there; whose project a folder holds,
from the source its project.json records, read as the system that recorded it; the project's id; and whether a name
taken from the video is a plain file name on this system."""
import contextlib
import ctypes
import errno
import json
import os
import re
import secrets
import sys
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

from local_transcribe import media, paths


def outputs(source: PurePath, folder: Path) -> list[Path]:
    """The files the core writes in the project `folder`; the last, the subtitles with speakers beside subtitles
    edited by hand, only when needed."""
    return [folder / name for name in ("audio.wav", "whisper.json", "diarization.json", "transcript.json",
                                       "project.json", f"{source.stem}.srt", f"{source.stem}.txt",
                                       f"{source.stem}.speakers.srt")]


def same_file(a: Path, b: Path) -> bool:
    # samefile also sees through links and case-insensitive disks
    return a.exists() and b.exists() and os.path.samefile(a, b)


def _project_source(folder: Path) -> dict | None:
    """The source recorded by the project.json in `folder` (path, bytes, mtime); {} when there is none."""
    try:
        recorded = json.loads((folder / "project.json").read_text(encoding="utf-8"))["source"]
        return recorded if isinstance(recorded.get("path"), str) else None
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None  # not a project.json of this app


def _is_source(recorded: dict, source: Path) -> bool:
    owner = Path(recorded["path"])
    if os.path.normcase(os.path.abspath(owner)) == os.path.normcase(str(source)) or same_file(owner, source):
        return True
    # Moved with its folder, or on a drive that came back under another letter or mount point: the recorded path is
    # gone, and the name and size still match
    return (not owner.exists() and owner.name == source.name
            and recorded.get("bytes") == source.stat().st_size)


def is_project_of(project: dict, source: Path) -> bool:
    recorded = project.get("source")
    return isinstance(recorded, dict) and isinstance(recorded.get("path"), str) and _is_source(recorded, source)


def another_video(project: dict, source: Path, info: media.MediaInfo) -> str | None:
    """The video of the `project` a folder holds when it is not `source`'s and its decisions cannot be about
    `source`'s audio: that video is still there, or its length is not `source`'s. None otherwise: a video renamed
    since, or moved, is still the same recording, whose decisions follow it."""
    recorded = project.get("source")
    if not project or is_project_of(project, source) or not isinstance(recorded, dict):
        return None
    path = recorded.get("path") if isinstance(recorded.get("path"), str) else None
    media_info = project.get("media") if isinstance(project.get("media"), dict) else {}
    length = media_info.get("duration_s")
    if (path is not None and Path(path).exists()) or not isinstance(length, (int, float)) or abs(
            length - info.duration_s) > 0.05:
        return path or "another video"
    return None


ID = re.compile(r"[0-9a-f]{16,64}")


def project_id(project: dict) -> str:
    """The id `project` has, or a new one. Random: two folders of the same video are two projects."""
    kept = project.get("id")
    # Only hex is kept: the id is meant to name a folder of the data folder
    return kept if isinstance(kept, str) and ID.fullmatch(kept) else secrets.token_hex(16)


def writable(folder: Path) -> bool:
    """Tried rather than read from permissions, which say nothing of read-only mounts, network shares or Windows ACLs.
    Leaves no trace."""
    try:
        if folder.is_dir():
            # Not tempfile: on Windows it takes a refusal for a name already taken, and tries two billion others
            probe = folder / f"{secrets.token_hex(4)}.tmp"
            deleted_at_close = getattr(os, "O_TEMPORARY", 0)  # Windows' own
            fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | deleted_at_close, 0o600)
            try:
                if not deleted_at_close:
                    probe.unlink()
            finally:
                os.close(fd)
        else:
            folder.mkdir()
            with contextlib.suppress(OSError):  # an indexer briefly holding the new folder: it was writable
                folder.rmdir()
        return True
    except PermissionError:
        return False
    except OSError as e:
        if e.errno == errno.EROFS:
            return False
        raise


# The longest paths that the engines have in a project folder: whisper-server's log, and nemo-speech's unfinished output
WHISPER_DEEPEST = "logs/attempt10/whisper-server.log"
NEMO_DEEPEST = "logs/diarize/attempt10/diarization.nemo.json.tmp"
FOLDER_ROOM = "x" * 11  # Windows makes a folder only where its path leaves room for this much more


def path_limit() -> int | None:
    """How many characters a file's path may have on Windows, unless long paths are allowed there; None elsewhere."""
    if sys.platform != "win32":
        return None
    with contextlib.suppress(AttributeError):  # before Windows 10 1607
        allowed = ctypes.WinDLL("ntdll").RtlAreLongPathsEnabled
        allowed.restype = ctypes.c_ubyte
        if allowed():
            return None
    return 259


def too_long(path: Path) -> str | None:
    """What is wrong with the length of `path`, for a message that names it, when Windows allows no such path; else
    None. The subtitles have the longest one, and are written last: found only then, it wastes the whole run."""
    limit, text = path_limit(), str(path)
    if limit is None or text.startswith("\\\\?\\"):  # the form that has no limit
        return None
    length = len(text.encode("utf-16-le", "surrogatepass")) // 2  # as Windows counts
    return f"would have {length} characters, and Windows allows {limit}" if length > limit else None


def check_export(path: Path, advice: str) -> None:
    """Raises ValueError, which ends with `advice`, when the subtitles `path` cannot be written for its length."""
    if wrong := too_long(path.with_name(path.name + ".part")):  # fileio.write_text()'s name for it
        raise ValueError(f"the path of the subtitles {wrong}: {advice}")


def check_lengths(source: Path, folder: Path, speakers: bool) -> None:
    """Raises ValueError when a file that a run writes in the project `folder`, with or without `speakers`, would have
    too long a path."""
    check_export(folder / f"{source.stem}.srt", "give the video a shorter name, or move it to a folder nearer the "
                 "disk's root (or choose a shorter project folder with -o)")
    if wrong := too_long(folder / (NEMO_DEEPEST if speakers else WHISPER_DEEPEST)):
        raise ValueError(f"the project folder {folder} is too deep: the path of a file in it {wrong}; move the video "
                         "nearer the disk's root, or choose a shorter project folder with -o")


def project_folder(source: Path, out_dir: Path | None = None, report=print) -> Path:
    """`out_dir` as given; else "<file name>.transcript" next to the source, or in the app's data folder when the
    source's folder is not writable. A default folder that holds another source's project is refused: only an explicit
    `out_dir` may replace it."""
    if out_dir is not None:
        return Path(os.path.abspath(out_dir))
    name = source.name + ".transcript"  # talk.mp3 and talk.wav must not share a project
    folder = source.parent / name
    # A folder whose own path is too long cannot be made: what says that it may be written is then the source's
    if not writable(source.parent if too_long(folder / FOLDER_ROOM) else folder):
        folder = paths.data_dir() / "projects" / name
        report(f"{source.parent} is not writable: the project goes to {folder}")
    recorded = _project_source(folder)
    if recorded == {} or (recorded is not None and _is_source(recorded, source)):
        return folder
    owner = recorded["path"] if recorded else "another file"
    raise ValueError(f"{folder} holds the project of {owner}: pass -o to replace it, or choose another folder")


def recorded_source(path: str) -> PurePath:
    """A source path project.json records, as the system that recorded it reads it: an absolute path starts with "/"
    on POSIX, where a file name may hold a backslash, and with a drive or "\\\\" on Windows. Its name gives the
    exports' (outputs()), whichever system opens the project."""
    return PurePosixPath(path) if path.startswith("/") else PureWindowsPath(path)


_NOT_IN_WINDOWS_NAMES = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def plain_name(name: str, system: type[PurePath] = type(PurePath())) -> bool:
    """Whether `name` is the name of a file directly in a folder as the paths of `system` (the running system's) join
    it there: no folder separator, drive or share, and no character the system refuses in a file name."""
    path = system(name)
    if path.name != name or path.anchor or name == ".." or "\0" in name:
        return False
    return not issubclass(system, PureWindowsPath) or not _NOT_IN_WINDOWS_NAMES.search(name)
