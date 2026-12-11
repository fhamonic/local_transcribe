"""A finished project folder as `name` and `voices add` read it, without the source video or any engine: refused
when its files are not the result its project.json describes; its speakers by letter, their voiceprints, and the
samples of the voice library they make."""
import json
from dataclasses import dataclass
from pathlib import Path

from local_transcribe import diarize, fileio, library, paths, settings, speakers, steps, whisper
from local_transcribe.pipeline import layout, render, voiceprints_step


@dataclass(frozen=True)
class _Project:
    """A project folder as `name` and `voices add` read it, without the source video or any engine."""
    folder: Path
    project: dict  # project.json
    content: dict | None  # diarization.json's, its turns rebuilt from nemo-speech's output; None without speakers
    letters: dict[str, str]  # {label: letter}; {} without speakers

    def label(self, speaker: str) -> str:
        """The label of `speaker`, a letter (any case) or a label; raises ValueError for none."""
        if speaker in self.letters:
            return speaker
        found = next((label for label, letter in self.letters.items() if letter == speaker.upper()), None)
        if found is None:
            known = ", ".join(self.letters.values())
            raise ValueError(f"{self.folder} has no speaker {speaker}"
                             + (f": its speakers are {known}" if known else ": it has no speakers"))
        return found

    @property
    def recording(self) -> str | None:
        """The PCM sha256 of the audio the speakers were found in, as the speakers step's record has it."""
        made_of = (steps.stored(self.project, "diarize") or {}).get("input")
        return made_of.get("pcm_sha256") if isinstance(made_of, dict) else None

    def voiceprints(self, values: settings.Settings, fetch, report) -> voiceprints_step.Voiceprints:
        """Its speakers' voiceprints, made from audio.wav once it is known to hold the speakers' audio."""
        return voiceprints_step.Voiceprints(self.folder, self.content, self.recording, values.voices.min_speech_ms,
                                            fetch, report, checked=False)

    def source(self, label: str) -> dict:
        """Where a sample of `label`'s voice comes from, as the voice library records it."""
        return {"kind": library.PROJECT_SPEAKER, "project_id": self.project["id"], "folder": str(self.folder),
                "file": self.project["source"]["path"], "label": label,
                "turns_sha256": render.turns_sha256(self.content)}

    def holder(self, voices: library.Library, label: str) -> library.Person | None:
        """The person whose sample `label`'s voice is already, whatever made it."""
        return library.holder(voices, {"recording": self.recording, "source": self.source(label)})

    def sample(self, label: str, made: dict) -> dict:
        """The library sample of `label`'s voiceprint `made` (voiceprints_step.Voiceprints.of())."""
        return library.sample(made["vector"], made["seconds"], made["pieces"], self.recording, self.source(label))


def _opened(folder: Path) -> _Project:
    """The project in `folder`; raises ValueError when there is none, or its files are not the result its project.json
    describes. A path that is not there, a file (a video's project folder named when there is one where
    project_folder() puts it) and a project.json that cannot be read each get their own message."""
    path = folder / "project.json"
    again = "run local-transcribe transcribe on its video again"
    if not folder.exists():
        raise ValueError(f"{folder}: no such folder")
    if not folder.is_dir():
        name = folder.name + ".transcript"
        found = next((f for f in (folder.parent / name, paths.data_dir() / "projects" / name)
                      if (f / "project.json").is_file()), None)
        raise ValueError(f"{folder} is a file: give its project folder" + (f", {found}" if found else ""))
    try:
        p = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        p = {}
    except OSError as e:
        raise ValueError(f"{path} cannot be read: {e.strerror or type(e).__name__}") from None
    except ValueError as e:  # UnicodeDecodeError included
        raise ValueError(f"{path} cannot be read: not JSON ({e})") from None
    if not isinstance(p, dict) or not p:
        raise ValueError(f"{folder} holds no project of local-transcribe: run local-transcribe transcribe first")
    if "id" not in p and "app" in p:  # Milestone 1's projects have no id
        raise ValueError(f"{folder / 'project.json'} was made by an earlier version of local-transcribe: {again}")
    try:
        whole = (layout.ID.fullmatch(p["id"]) and isinstance(p["source"]["path"], str)
                 and p["language"] in whisper.LANGUAGES and isinstance(p["steps"]["audio"]["output"]["pcm_sha256"], str)
                 and steps.stored(p, "transcribe"))
    except (KeyError, TypeError):
        whole = False
    if not whole:
        raise ValueError(f"{folder / 'project.json'} does not describe a finished transcription: {again}")
    content = None
    if (record := steps.stored(p, "diarize")) is not None:
        data = fileio.read_json(folder / "diarization.json")
        if not steps.same(steps.stored(data, "diarize"), record) or not isinstance(data.get("engine_output"), dict):
            raise ValueError(f"{folder / 'diarization.json'} is not the diarization project.json names: {again}")
        try:
            content = {**data, **diarize.turns(data["engine_output"])}
        except (KeyError, TypeError) as e:
            raise ValueError(f"{folder / 'diarization.json'} cannot be read ({e!r}): {again}") from None
    letters = speakers.letters(content["exclusive_diarization"]) if content is not None else {}
    return _Project(folder, p, content, letters)
