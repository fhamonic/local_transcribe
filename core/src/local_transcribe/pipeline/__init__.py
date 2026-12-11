"""A video in, a project folder out: audio, raw Whisper result, speakers, transcript, subtitles and text, the speakers
named by the user or by voice (PLAN.md 5.5, milestones 1 and 2)."""
import os
import tempfile
from pathlib import Path

from local_transcribe import diarize, edits, library, media, models, paths, settings, voiceprint
from local_transcribe.pipeline import model_fetch, name_cmd, project_view, render, wording
from local_transcribe.pipeline.layout import project_folder
from local_transcribe.pipeline.name_cmd import Change, name_project
from local_transcribe.pipeline.transcribe_cmd import transcribe_video
from local_transcribe.pipeline.transcription_step import whisper_models

__all__ = ["transcribe_video", "name_project", "Change", "add_from_project", "add_from_file", "remove_person",
           "rename_person", "whisper_models", "project_folder"]


def add_from_project(name: str, folder: Path, speaker: str, same_person: bool, report=print,
                     models_dir: Path | None = None, progress=None) -> None:
    """`voices add NAME --project DIR --speaker B`: B's voiceprint, made from the project's audio.wav with the model in
    `models_dir` (paths.models_dir() by default), as a sample of NAME. Refused when the user decided B is someone else
    (or unnamed; a person the library does not hold, the refusal then giving the `name --register` that does it, or
    naming the files left out they may be in), when B's voice is a sample already, and when B has no voiceprint. The
    project's files are left as they are."""
    folder = Path(os.path.abspath(folder))
    opened = project_view._opened(folder)
    if opened.content is None:
        raise ValueError(f"{folder} has no speakers: run local-transcribe transcribe on its video with speakers")
    label = opened.label(speaker)
    letter = opened.letters[label]
    # The project's settings too, as `name` takes them: its voiceprints are those `name` would make
    values = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE).settings
    voices = library.read()
    decided = edits.read(folder)
    decision = edits.decisions(render._carried(decided, opened.content, voices)[0]).get(label)
    target = voices.find(name)
    if edits.fixed(decision):
        same = (decision.person == target.id if decision.person is not None and target is not None
                else decision.person is None and decision.name is not None
                and library.key(decision.name) == library.key(name))
        if not same:
            known = voices.get(decision.person) if decision.person is not None else None
            if decision.person is not None and known is None:
                left_out = voices.may_hold(person=decision.person)
                if left_out:
                    raise ValueError(f"{letter} is named {decision.name} in {folder}, a voice not in this voice "
                                     f"library, or in a file it leaves out: {library.to_correct(voices, left_out)}")
                raise ValueError(f"{letter} is named {decision.name} in {folder}, a voice not in this voice library; "
                                 f"to register {letter}'s voice as {name}'s and name {letter} so there: "
                                 f"local-transcribe name {wording.shell_word(str(folder))} {letter} "
                                 f"{wording.shell_word(name)} --register")
            was = "kept unnamed" if decision.unnamed and decision.person is None and decision.name is None else (
                f"named {known.name if known else decision.name}")
            raise ValueError(f"{letter} is {was} in {folder}: its voice is not {name}'s")
    library.checked_name(name)
    prints = opened.voiceprints(values, model_fetch._fetcher(models_dir or paths.models_dir(), report, progress),
                                report)
    made = name_cmd._to_add(opened, label, voices, prints, "add")
    added = library.add(name, opened.sample(label, made), same_person, values.voices.same_person_min_score)
    name_cmd._added([(added, f"the voiceprint of {letter} in {folder}")], report)
    report(f"to name it there: local-transcribe name {wording.shell_word(str(folder))} {letter} "
           f"{wording.shell_word(added.person.name)}")


MIN_RANGE_MS, SHORT_RANGE_MS = voiceprint.MIN_STRETCH * 1000 // voiceprint.FPS, 3000


def add_from_file(name: str, video: Path, ranges_ms: list[tuple[int, int]], same_person: bool, models_dir: Path,
                  report=print) -> None:
    """`voices add NAME --file VIDEO --range A-B ...`: one sample of NAME made from the ranges of VIDEO's audio, taken
    as the stretches a label's voiceprint is made from (voiceprint.pieces()): each lasts 1 s or more (warned under
    3 s), and the pieces made of them voices.min_speech_ms or more. Needs ffmpeg and the voices extra. What can be
    refused without the audio is, before it is extracted."""
    library.checked_name(name)
    video = Path(os.path.abspath(video))
    if not video.is_file():
        raise FileNotFoundError(f"{video}: no such file")
    voiceprint.Embedder.versions()  # without the voices extra, refused before the audio is extracted
    values = settings.load(paths.data_dir() / settings.FILE).settings
    ranges = sorted((int(a), int(b)) for a, b in ranges_ms)
    for (a, b), after in zip(ranges, ranges[1:] + [None]):
        if b - a < MIN_RANGE_MS:
            raise ValueError(f"{library._clock(a)}-{library._clock(b)} lasts under 1 s: a range lasts 1 s or more")
        if after is not None and after[0] < b:
            raise ValueError(f"{library._clock(a)}-{library._clock(b)} and {library._clock(after[0])}-"
                             f"{library._clock(after[1])} overlap")
        if b - a < SHORT_RANGE_MS:
            report(f"warning: {library._clock(a)}-{library._clock(b)} lasts under 3 s: a voiceprint of short "
                   "stretches is less reliable")
    picked = voiceprint.pieces([(a * voiceprint.FPS // 1000, b * voiceprint.FPS // 1000) for a, b in ranges])
    speech_ms = sum(b - a for a, b in picked) * 1000 // voiceprint.FPS
    if speech_ms < values.voices.min_speech_ms:
        raise ValueError("the ranges give "
                         f"{wording._beside(speech_ms / 1000, values.voices.min_speech_ms / 1000, decimals=1)} "
                         "s of speech (20 ranges at most, evenly spread, and 10 s at most of each), under "
                         f"voices.min_speech_ms = {values.voices.min_speech_ms}")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / diarize.WAV
        media.extract_wav(video, wav)
        recording = media.pcm_sha256(wav)
        with voiceprint.open_wav(wav) as w:
            end_ms = w.getnframes() * 1000 // voiceprint.SR
            if ranges[-1][1] > end_ms:
                raise ValueError(f"{library._clock(ranges[-1][0])}-{library._clock(ranges[-1][1])} ends after the "
                                 f"audio, which lasts {library._clock(end_ms)}")
            pcm = [voiceprint.read_pcm(w, a * voiceprint.HOP, b * voiceprint.HOP) for a, b in picked]
        embedder = voiceprint.Embedder(models.ensure(voiceprint.MODEL, models_dir, on_wait=lambda: report(
            f"waiting for another copy of local-transcribe to finish fetching {voiceprint.MODEL}")))
        vector = voiceprint.vector_of(embedder.embed(pcm))
    if vector is None:
        raise ValueError("no voiceprint could be made of these ranges")
    source = {"kind": library.FILE_RANGES, "file": str(video), "bytes": video.stat().st_size,
              "ranges_ms": [list(r) for r in ranges]}
    added = library.add(name, library.sample(vector, speech_ms / 1000, len(picked), recording, source), same_person,
                        values.voices.same_person_min_score)
    name_cmd._added([(added, f"the voiceprint of {video.name} at "
                             f"{', '.join(f'{library._clock(a)}-{library._clock(b)}' for a, b in ranges)}")], report)


def remove_person(name: str, report=print) -> None:
    """`voices remove NAME`: the person's file, with every sample of their voice, deleted, their id kept in
    removed.json. A project drops the decisions naming them the next time `name` or `transcribe` runs on it."""
    person = library.remove(name)
    samples = f"{len(person.samples)} sample" + ("" if len(person.samples) == 1 else "s")
    report(f"removed {person.name} from the voice library, with the {samples} of their voice; a project drops the "
           "decisions naming them the next time local-transcribe name or transcribe runs on it")


def rename_person(old: str, new: str, report=print) -> None:
    """`voices rename OLD NEW`: the person's file alone. A project names them anew the next time `name` or
    `transcribe` runs on it."""
    before, after = library.rename(old, new)
    report(f"renamed {before.name} to {after.name}; a project shows the new name the next time local-transcribe name "
           "or transcribe runs on it")
