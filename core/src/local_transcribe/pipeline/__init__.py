"""A video in, a project folder out: audio, raw Whisper result, speakers, transcript, subtitles and text, the speakers
named by the user or by voice (PLAN.md 5.5, milestones 1 and 2)."""
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from local_transcribe import (diarize, edits, fileio, library, media, models, paths, settings, steps, transcript,
                              voiceprint)
from local_transcribe.pipeline import layout, model_fetch, project_view, render, voiceprints_step, wording
from local_transcribe.pipeline.layout import project_folder
from local_transcribe.pipeline.transcribe_cmd import transcribe_video
from local_transcribe.pipeline.transcription_step import whisper_models

__all__ = ["transcribe_video", "name_project", "Change", "add_from_project", "add_from_file", "remove_person",
           "rename_person", "whisper_models", "project_folder"]


@dataclass(frozen=True)
class Change:
    """What `name PROJECT B ...` changes before the project is rendered again. B (`speaker`) is a letter, as the
    subtitles show it, or a label. B is `person` (a person of the voice library when the name is one's, else a free
    name), and with `register` that person gets B's voiceprint as a sample (made with them when there is none; E3
    unless `same_person`); or the person `refuse` is never proposed for B; or B stays `unnamed`; or with `auto` B goes
    back to naming by voice. Without a speaker, `register` registers every named speaker (_register_all())."""
    speaker: str | None
    person: str | None = None
    register: bool = False
    same_person: bool = False
    refuse: str | None = None
    unnamed: bool = False
    auto: bool = False


def name_project(folder: Path, change: Change | None = None, report=print, models_dir: Path | None = None,
                 progress=None) -> None:
    """`name`: names the speakers of the project in `folder` again with the voice library, the settings and edits.json
    (carried to the diarization, as transcribe_video() does), after `change` if given, and renders it (_render())
    without the source video, ffmpeg or an engine: from whisper.json and diarization.json, and the voiceprints naming
    needs (_for_naming()), the library's samples of its speakers or made from audio.wav with the voices extra and the
    model in `models_dir` (paths.models_dir() by default), as transcribe_video() makes them. When audio.wav is not
    the speakers' audio, none is made, which a line says, and the user's decisions still apply. Only project.json's
    `speakers`, `questions`, `settings` and `exports` are rewritten; it, transcript.json, the subtitles and the text
    are written only when they change. Refusals raise ValueError (library.Refused for the library's) before anything
    is written."""
    folder = Path(os.path.abspath(folder))
    opened = project_view._opened(folder)
    p, content = opened.project, opened.content
    # Named after the video on the system that made the project: on this one, a name may leave the folder
    source = layout._recorded_source(p["source"]["path"])
    for name in (f"{source.stem}.srt", f"{source.stem}.txt", f"{source.stem}.speakers.srt"):
        if not layout._plain_name(name):
            raise ValueError(f"{json.dumps(name, ensure_ascii=False)}, named after the video, is not a file name in "
                             f"{folder} on this system: run local-transcribe transcribe on its video again on this "
                             "system")
    chosen = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE)
    for name, value, origin in chosen.changed():
        report(f"setting {name} = {settings.shown(value)}, from {origin}")
    values = chosen.settings
    decided = edits.read(folder)
    result = fileio._read_json(folder / "whisper.json")
    if not steps.same(steps.stored(result, "transcribe"), steps.stored(p, "transcribe")) or not isinstance(
            result.get("segments"), list):
        raise ValueError(f"{folder / 'whisper.json'} is not the transcription project.json names: run "
                         "local-transcribe transcribe on its video again")
    try:
        words = transcript.whisper_words(result)
    except (KeyError, TypeError, AttributeError, IndexError) as e:
        raise ValueError(f"{folder / 'whisper.json'} cannot be read ({e!r}): run local-transcribe transcribe on its "
                         "video again") from None
    voices = library.read()
    if change is not None and content is None:
        raise ValueError(f"{folder} has no speakers: run local-transcribe transcribe on its video with speakers")
    warnings = []

    def warn(message: str) -> None:
        if message not in warnings:
            warnings.append(message)
            report(f"warning: {message}")

    new, told, vectors, prints = decided, [], None, None
    if content is not None:
        for line in render._left_out(voices):
            warn(line)
        new, told = render._carried(decided, content, voices)
        prints = opened.voiceprints(values, model_fetch._fetcher(models_dir or paths.models_dir(), report, progress),
                                    report)
    if change is not None and change.speaker is None:
        new = _register_all(opened, new, voices, prints, values, change.same_person, report, warn)
    elif change is not None:
        new = _changed(opened, new, change, voices, prints, values, report)
    # A choice that changes nothing makes no file
    if new != decided and (decided is not None or edits.has_decisions(new)):
        fileio.write_json(folder / edits.FILE, new)
    for line in told:
        report(line)
    if content is not None:
        voices = library.read() if change is not None and change.register else voices
        vectors, _ = voiceprints_step._for_naming(prints, voices, new, warn)
    project_path = folder / "project.json"
    render._render(source, folder, p["language"], words, content, values, render._voices(voices, new, vectors),
                   p.get("exports"), warn, report,
                   record=lambda known: fileio.write_json(project_path, {**p, "exports": known}),
                   final=lambda r, exports: {**p, "speakers": r.speakers, "questions": r.questions,
                                             "settings": asdict(values), "exports": exports},
                   always=False)


def _changed(opened: project_view._Project, decided: dict | None, change: Change, voices: library.Library,
             prints: voiceprints_step._Voiceprints, values: settings.Settings, report) -> dict:
    """edits.json's content with `change` made; with `register`, the sample added to the library first, once the
    project folder is known to be writable. A name that is no person's, while the library leaves out a file that may
    be theirs (Library.may_hold()), is warned of."""
    label = opened.label(change.speaker)
    letter, turns = opened.letters[label], render._in_ms(opened.content["exclusive_diarization"][label])
    sha = render._turns_sha256(opened.content)
    if change.refuse is not None:
        person = voices.find(change.refuse)
        if person is None:
            raise ValueError(f"{change.refuse} {wording._not_in_the_library(bool(voices.may_hold(change.refuse)))}: "
                             "--not takes the name of one of its people")
        return edits.refused(decided, sha, label, turns, person.id, person.name)
    if change.unnamed:
        return edits.decided(decided, sha, label, turns, unnamed=True)
    if change.auto:
        return edits.automatic(decided, sha, label, turns)
    person = voices.find(change.person)
    if change.register:
        library.checked_name(change.person)
        if not layout._writable(opened.folder):
            raise ValueError(f"{opened.folder} is not writable: {letter} cannot be named there, so its voiceprint is "
                             "not stored")
        made = _to_add(opened, label, voices, prints, "register")
        added = library.add(change.person, opened.sample(label, made), change.same_person,
                            values.voices.same_person_min_score)
        _added([(added, f"{letter}'s voiceprint")], report)
        person = added.person
    if person is not None:
        return edits.decided(decided, sha, label, turns, person=person.id, name=person.name)
    name = library.checked_name(change.person)
    if voices.may_hold(name):
        report(f"warning: {name} may be in a file the voice library leaves out: {letter} is named {name}, but not as "
               "that person; once the file is corrected: local-transcribe name "
               f"{wording.shell_word(str(opened.folder))} {letter} {wording.shell_word(name)}")
    return edits.decided(decided, sha, label, turns, name=name)


def _to_add(opened: project_view._Project, label: str, voices: library.Library, prints: voiceprints_step._Voiceprints,
            verb: str) -> dict:
    """`label`'s voiceprint, made to be added to the voice library. Refused (`verb`, "register" or "add", says what
    for) when it is a sample already, before anything is made; when it cannot be made; and when its label has too
    little speech of its own."""
    other = opened.holder(voices, label)
    if other is not None:
        raise library.Refused(f"this voice is already a sample of {other.name}")
    letter = opened.letters[label]
    try:
        made = prints.of([label])[label]
    except (voiceprints_step.NotTheAudio, voiceprint.VoicesUnavailable) as e:
        raise ValueError(f"{letter} has no voiceprint to {verb}: {e}") from None
    if made["vector"] is None:
        raise ValueError(f"{letter} has no voiceprint to {verb}: too little speech of its own")
    return made


def _register_all(opened: project_view._Project, decided: dict | None, voices: library.Library,
                  prints: voiceprints_step._Voiceprints, values: settings.Settings, same_person: bool, report,
                  warn) -> dict | None:
    """`name PROJECT --register`: the voiceprint of every speaker named, by the user (a person of the voice library,
    or a free name, who becomes one) or by voice, added as a sample of that person, then the user's decision. A
    speaker not named, whose voice is a sample already, or with too little speech of its own is left out, a line
    telling each. All or nothing: every voiceprint is made and every sample checked (library.add_all()) before anything
    is written, and one refused refuses all, giving every reason. Returns edits.json's new content."""
    letters, sha = opened.letters, render._turns_sha256(opened.content)
    vectors, _ = voiceprints_step._for_naming(prints, voices, decided, warn)
    outcomes = render._outcomes(opened.content, values, render._voices(voices, decided, vectors))
    decisions = edits.decisions(decided)
    named, refused = {}, {}  # by label: the name its voice goes under; why it cannot
    for label, o in outcomes.items():
        d, other = decisions.get(label), opened.holder(voices, label)
        free = d is not None and d.person is None and d.name is not None
        if o.person is None and not free:
            report(f"{letters[label]} is not registered: it is not named")
        elif o.unknown:
            refused[label] = (f"{o.name} {wording._not_in_the_library(bool(voices.may_hold(person=o.person)))}: name "
                              f"{letters[label]} again, then register it")
        elif other is not None:
            report(f"{letters[label]} is not registered: its voice is already a sample of {other.name}")
        else:
            named[label] = o.name
    if not named and not refused:
        return decided
    if not layout._writable(opened.folder):
        raise ValueError(f"{opened.folder} is not writable: its speakers cannot be named there, so their voiceprints "
                         "are not stored")
    try:
        made = prints.of(list(named))
    except (voiceprints_step.NotTheAudio, voiceprint.VoicesUnavailable) as e:
        raise ValueError(f"the voiceprints to register cannot be made: {e}") from None
    for label in [label for label in named if made[label]["vector"] is None]:
        report(f"{letters[label]} is not registered: too little speech of its own")
        del named[label]
    added = []
    if named:
        try:
            added = library.add_all([(name, opened.sample(label, made[label])) for label, name in named.items()],
                                    same_person, values.voices.same_person_min_score, write=not refused)
        except library.Refused as e:
            refused.update((list(named)[k], why) for k, why in e.reasons.items())
    if refused:
        raise library.Refused("no voice is registered:" + "".join(
            f"\n  {letter}: {refused[label]}" for label, letter in letters.items() if label in refused))
    if not added:
        return decided
    _added([(a, f"{letters[label]}'s voiceprint") for label, a in zip(named, added)], report)
    new = decided
    for label, a in zip(named, added):
        new = edits.decided(new, sha, label, render._in_ms(opened.content["exclusive_diarization"][label]),
                            person=a.person.id, name=a.person.name)
    return new


def _added(added: list[tuple[library.Added, str]], report) -> None:
    """Tells that each voiceprint was stored, with `what` it is: Q1's line first, once."""
    report(library.CONSENT)
    for a, what in added:
        how = ("new in the voice library" if a.created else
               f"{a.score:.2f} against {a.person.name}'s voice" if a.score is not None else
               f"{len(a.person.samples)} samples")
        report(f"{what} is now a sample of {a.person.name} ({how})")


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
    made = _to_add(opened, label, voices, prints, "add")
    added = library.add(name, opened.sample(label, made), same_person, values.voices.same_person_min_score)
    _added([(added, f"the voiceprint of {letter} in {folder}")], report)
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
    _added([(added, f"the voiceprint of {video.name} at "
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
