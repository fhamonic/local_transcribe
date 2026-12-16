"""The subtitles and the text, written into the project folder without overwriting a hand's edits: project.json's
`exports` records the hashes of what the core wrote there, so that a file holding none of them is kept, and a run
that stops while replacing one has recorded first the hashes it may then hold."""
import contextlib
from dataclasses import dataclass
from pathlib import Path

from local_transcribe import fileio, models
from local_transcribe.pipeline import layout


def _recorded(exports, path: Path):
    """`path`'s entry in project.json's `exports`. A source typed in another case on a disk that ignores case names
    the subtitles in that case too: the entry of the same file then counts."""
    if not isinstance(exports, dict):
        return None
    if path.name in exports:
        return exports[path.name]
    return next((entry for name, entry in exports.items() if layout.same_file(path.parent / name, path)), None)


def _hashes(entry) -> list | None:
    """The hashes of an entry of project.json's `exports`: a str, or a list after a run that stopped; None for none."""
    return [entry] if isinstance(entry, str) else entry if isinstance(entry, list) else None


def _export(path: Path, text: str, exports, warn, pending, ours_only: bool = False) -> str | list | None:
    """Writes `text` to `path` unless the file there is to be kept, which `warn` is told; returns the entry to record
    in project.json's `exports`, None for none. A file is kept when it was edited since the core wrote it, which its
    entry in `exports` tells, and, with `ours_only`, when it has no entry and differs from `text`: the core did not
    write it. Without `ours_only`, a file with no entry is written over, as Milestone 1 did. Before the file is
    replaced, `pending(hashes)` records the hashes it may then hold, for a run that stops before project.json gets the
    new entry: an entry that is a list holds such hashes, each of them the core's."""
    recorded = _recorded(exports, path)
    new = fileio.text_sha256(text)
    there = models.sha256(path) if path.is_file() else None
    if there == new:
        return new  # not replaced: a player holding it open on Windows would fail the run for nothing
    ours = _hashes(recorded)
    if there is not None and ours is None and ours_only:
        warn(f"{path.name} is in the project folder but local-transcribe did not write it: kept as it is; to have it "
             "written, delete or rename it and run again")
        return None
    if there is not None and ours is not None and there not in ours:
        warn(f"{path.name} was edited since it was written: kept as it is, without this run's changes; to have it "
             "written again, delete it and run again")
        return recorded
    pending([h for h in (there, new) if h is not None])
    fileio.write_text(path, text)
    return new


@dataclass(frozen=True)
class _Exported:
    """What write_exports() did: project.json's `exports`, and the files that hold this run's subtitles and text, None
    for one that was kept and so holds none."""
    entries: dict
    subtitles: Path | None
    text: Path | None


def write_exports(subtitles: Path, speakers_srt: Path, text_path: Path, srt_text: str, named: bool, plain: str, earlier,
                  warn, record) -> _Exported:
    """Writes the subtitles `srt_text` and the text `plain` through _export(): project.json's `exports` then has an
    entry per file the core wrote. Subtitles edited by hand are kept; when this run names speakers (`named`) and its
    subtitles are none of those recorded for the edited ones, they go to `speakers_srt` instead. In any other run,
    `speakers_srt` holds an earlier run's subtitles and is removed, unless it was edited, the core did not write it, or
    it cannot be read or removed. `record(exports)` writes the entries known so far to project.json, before a file is
    replaced."""
    known = {}  # by name: the earlier entries of these files, replaced as each is exported
    for path in (subtitles, speakers_srt, text_path):
        if _hashes(entry := _recorded(earlier, path)) is not None:
            known[path.name] = entry

    def export(path: Path, content: str, ours_only: bool) -> str | None:
        """The warning when the file was kept, else None."""
        told = []
        entry = _export(path, content, known, told.append, lambda hashes: record({**known, path.name: hashes}),
                        ours_only)
        if entry is None:
            known.pop(path.name, None)
        else:
            known[path.name] = entry
        return told[0] if told else None

    kept = export(subtitles, srt_text, ours_only=False)
    told, holds = kept, None if kept else subtitles
    # Kept, the subtitles were edited: they miss this run's names unless this run's subtitles are those recorded
    if kept and named and fileio.text_sha256(srt_text) not in _hashes(known[subtitles.name]):
        if wrong := layout.too_long(speakers_srt.with_name(speakers_srt.name + ".part")):
            told = (f"{subtitles.name} was edited since it was written: kept as it is; this run's subtitles, with the "
                    f"speakers, are not written, since the path of {speakers_srt.name} {wrong}")
        elif export(speakers_srt, srt_text, ours_only=True) is None:
            holds = speakers_srt
            told = (f"{subtitles.name} was edited since it was written: kept as it is; this run's subtitles, with the "
                    f"speakers, are in {speakers_srt.name}; to have {subtitles.name} written again, delete it and run "
                    "again")
        else:
            why = "edited as well" if speakers_srt.name in known else "which local-transcribe did not write"
            told = (f"{subtitles.name} was edited since it was written: kept as it is; this run's subtitles, with the "
                    f"speakers, would go to {speakers_srt.name}, {why}: kept as it is too; to have this run's "
                    "subtitles written, delete one of the two and run again")
    elif speakers_srt.name in known and speakers_srt.is_file():
        # An edited copy stays, with its entry; so does one held open on Windows, readable or not, for a later run
        with contextlib.suppress(OSError):
            if models.sha256(speakers_srt) in _hashes(known[speakers_srt.name]):
                speakers_srt.unlink()
                known.pop(speakers_srt.name)
                if kept:
                    told = f"{kept}; {speakers_srt.name}, an earlier run's subtitles with the speakers, was removed"
    if not speakers_srt.is_file():
        known.pop(speakers_srt.name, None)
    # Before the text's export, which may stop the run: a copy removed above is not there for a later run to tell of
    if told:
        warn(told)
    text_kept = export(text_path, plain, ours_only=True)
    if text_kept:
        warn(text_kept)
    return _Exported(known, holds, None if text_kept else text_path)
