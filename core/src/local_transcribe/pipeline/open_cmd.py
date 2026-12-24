"""What a front end shows of a finished project, read from its folder without the source video or an engine: the
speakers with their names and their turns, the sentences, the warnings and the files to open. Never a voiceprint."""
import os
from dataclasses import dataclass
from pathlib import Path

from local_transcribe import fileio, library
from local_transcribe.pipeline import layout, project_view, render


@dataclass(frozen=True)
class Speaker:
    label: str  # the engine's, which no user sees
    letter: str
    name: str  # as the subtitles and the text show it
    by: str | None  # who named it: "you", "voice", or None for a speaker not named
    person: str | None  # the id of the person of the voice library it names
    seconds: float  # its speech, where it speaks alone
    words: int
    turns: list[tuple[int, int]]  # where it speaks alone, in ms, in order
    sample_of: str | None  # the person of the voice library whose sample this voice is already, by name
    ask: dict | None  # project.json's question about it: {"names", "scores", "too", "twin", "people"}


@dataclass(frozen=True)
class Sentence:
    start_ms: int
    end_ms: int
    text: str
    speaker: int | None  # its speaker's place in Opened.speakers


@dataclass(frozen=True)
class Opened:
    folder: Path
    source: str  # the video's path, as the system that made the project wrote it
    seconds: float  # the video's length
    language: str
    model: str | None
    profile: str | None  # the name of the profile the project keeps
    speakers: list[Speaker]  # in the order of their letters; none without speakers
    sentences: list[Sentence]
    warnings: list[str]  # the last transcription's
    subtitles: Path | None  # the .srt, when it is there
    text: Path | None  # the .txt, when it is there
    spellings: dict[str, int]  # {a form heard that the spelling list wrote its other way: how many times}


def open_project(folder: Path) -> Opened:
    """The project in `folder`, for a front end to show. Raises ValueError when the folder holds no finished project,
    or files that are not the result its project.json describes (project_view.opened()), and when transcript.json or
    project.json's speakers cannot be read. The voice library is read, never created: for the people whose sample a
    speaker's voice is already."""
    folder = Path(os.path.abspath(folder))
    found = project_view.opened(folder)
    p = found.project
    path = folder / "transcript.json"
    try:
        sentences = [Sentence(int(start), int(end), str(text), who if who is None else int(who))
                     for _, _, start, end, text, who in fileio.read_json(path)["sentences"]]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{path} cannot be read: transcribe its video again") from None
    voices = library.read()
    asked = {q.get("label"): q.get("ask") for q in p.get("questions") or [] if isinstance(q, dict)}
    try:
        speakers = []
        for s in p.get("speakers") or []:
            label = s["label"]
            holder = found.holder(voices, label)
            speakers.append(Speaker(
                label, found.letters[label], str(s["name"]), s.get("by"), s.get("person"), float(s["seconds"]),
                int(s["words"]),
                [tuple(turn) for turn in render.in_ms(found.content["exclusive_diarization"].get(label, []))],
                holder.name if holder is not None else None,
                asked[label] if isinstance(asked.get(label), dict) else None))
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{folder / 'project.json'} names speakers that its diarization does not have: transcribe "
                         "its video again") from None
    if any(s.speaker is not None and not 0 <= s.speaker < len(speakers) for s in sentences):
        raise ValueError(f"{path} is not the transcript project.json names: transcribe its video again")
    kept, media = p.get("profile"), p.get("media")
    respelt = p.get("spellings") if isinstance(p.get("spellings"), dict) else {}
    stem = layout.recorded_source(p["source"]["path"]).stem
    files = [f if layout.plain_name(f.name) and f.is_file() else None
             for f in (folder / f"{stem}.srt", folder / f"{stem}.txt")]
    return Opened(folder, p["source"]["path"],
                  float(media["duration_s"]) if isinstance(media, dict) and type(media.get("duration_s")) in (
                      int, float) else 0.0,
                  p["language"], p.get("model") if isinstance(p.get("model"), str) else None,
                  kept["name"] if isinstance(kept, dict) and isinstance(kept.get("name"), str) else None,
                  speakers, sentences, [w for w in p.get("warnings") or [] if isinstance(w, str)], *files,
                  {heard: n for heard, n in respelt.items() if isinstance(heard, str) and type(n) is int})
