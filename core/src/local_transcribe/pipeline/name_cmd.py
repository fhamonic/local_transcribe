"""The `name` command: a project's speakers named again, after the change the user asks for (Change), with the voice
library, the settings and edits.json, without the source video or an engine; with --register, the voiceprints of
the speakers named added to the voice library first."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

from local_transcribe import edits, fileio, library, paths, settings, steps, transcript, voiceprint
from local_transcribe.pipeline import layout, model_fetch, project_view, render, voiceprints_step, wording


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
    (carried to the diarization, as transcribe_video() does), after `change` if given, and renders it (render.render())
    without the source video, ffmpeg or an engine: from whisper.json and diarization.json, and the voiceprints naming
    needs (voiceprints_step.for_naming()), the library's samples of its speakers or made from audio.wav with the voices
    extra and the model in `models_dir` (paths.models_dir() by default), as transcribe_video() makes them. When
    audio.wav is not the speakers' audio, none is made, which a line says, and the user's decisions still apply. Only
    project.json's `speakers`, `questions`, `settings` and `exports` are rewritten; it, transcript.json, the subtitles
    and the text are written only when they change. Refusals raise ValueError (library.Refused for the library's) before
    anything is written."""
    folder = Path(os.path.abspath(folder))
    opened = project_view.opened(folder)
    p, content = opened.project, opened.content
    # Named after the video on the system that made the project: on this one, a name may leave the folder
    source = layout.recorded_source(p["source"]["path"])
    for name in (f"{source.stem}.srt", f"{source.stem}.txt", f"{source.stem}.speakers.srt"):
        if not layout.plain_name(name):
            raise ValueError(f"{json.dumps(name, ensure_ascii=False)}, named after the video, is not a file name in "
                             f"{folder} on this system: run local-transcribe transcribe on its video again on this "
                             "system")
    chosen = settings.load(paths.data_dir() / settings.FILE, folder / settings.FILE)
    values = chosen.settings
    for name, value, origin in chosen.changed():
        if not name.startswith("transcribe."):  # nothing here applies those
            report(f"setting {name} = {settings.brief(value)}, from {origin}")
    for key, (now, then) in steps.asked_otherwise(steps.stored(p, "transcribe"), values.transcribe).items():
        # A default differs too, when an option gave the words' run another value: nothing the user wrote waits then
        if (origin := chosen.origins.get(f"transcribe.{key}")) is not None:
            asked, made = settings.told_apart(now, then)
            report(f"setting transcribe.{key} = {asked}, from {origin}, waits for the next transcribe: the words were "
                   f"made with {made}")
    decided = edits.read(folder)
    result = fileio.read_json(folder / "whisper.json")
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
        for line in render.left_out_warnings(voices):
            warn(line)
        new, told = render.carried_edits(decided, content, voices)
        prints = opened.voiceprints(values, model_fetch.fetcher(models_dir or paths.models_dir(), report, progress),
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
        vectors, _ = voiceprints_step.for_naming(prints, voices, new, warn)
    project_path = folder / "project.json"
    render.render(source, folder, p["language"], words, content, values, render.voices_of(voices, new, vectors),
                  p.get("exports"), warn, report,
                  record=lambda known: fileio.write_json(project_path, {**p, "exports": known}),
                  final=lambda r, exports: {**p, "speakers": r.speakers, "questions": r.questions,
                                            "settings": settings.recorded(values), "exports": exports},
                  always=False)


def _changed(opened: project_view.Project, decided: dict | None, change: Change, voices: library.Library,
             prints: voiceprints_step.Voiceprints, values: settings.Settings, report) -> dict:
    """edits.json's content with `change` made; with `register`, the sample added to the library first, once the
    project folder is known to be writable. A name that is no person's, while the library leaves out a file that may
    be theirs (Library.may_hold()), is warned of."""
    label = opened.label(change.speaker)
    letter, turns = opened.letters[label], render.in_ms(opened.content["exclusive_diarization"][label])
    sha = render.turns_sha256(opened.content)
    if change.refuse is not None:
        person = voices.find(change.refuse)
        if person is None:
            raise ValueError(f"{change.refuse} {wording.not_in_the_library(bool(voices.may_hold(change.refuse)))}: "
                             "--not takes the name of one of its people")
        return edits.refused(decided, sha, label, turns, person.id, person.name)
    if change.unnamed:
        return edits.decided(decided, sha, label, turns, unnamed=True)
    if change.auto:
        return edits.automatic(decided, sha, label, turns)
    person = voices.find(change.person)
    if change.register:
        library.checked_name(change.person)
        if not layout.writable(opened.folder):
            raise ValueError(f"{opened.folder} is not writable: {letter} cannot be named there, so its voiceprint is "
                             "not stored")
        made = to_add(opened, label, voices, prints, "register")
        added = library.add(change.person, opened.sample(label, made), change.same_person,
                            values.voices.same_person_min_score)
        report_added([(added, f"{letter}'s voiceprint")], report)
        person = added.person
    if person is not None:
        return edits.decided(decided, sha, label, turns, person=person.id, name=person.name)
    name = library.checked_name(change.person)
    if voices.may_hold(name):
        report(f"warning: {name} may be in a file the voice library leaves out: {letter} is named {name}, but not as "
               "that person; once the file is corrected: local-transcribe name "
               f"{wording.shell_word(str(opened.folder))} {letter} {wording.shell_word(name)}")
    return edits.decided(decided, sha, label, turns, name=name)


def to_add(opened: project_view.Project, label: str, voices: library.Library, prints: voiceprints_step.Voiceprints,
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


def _register_all(opened: project_view.Project, decided: dict | None, voices: library.Library,
                  prints: voiceprints_step.Voiceprints, values: settings.Settings, same_person: bool, report,
                  warn) -> dict | None:
    """`name PROJECT --register`: the voiceprint of every speaker named, by the user (a person of the voice library,
    or a free name, who becomes one) or by voice, added as a sample of that person, then the user's decision. A
    speaker not named, whose voice is a sample already, or with too little speech of its own is left out, a line
    telling each. All or nothing: every voiceprint is made and every sample checked (library.add_all()) before anything
    is written, and one refused refuses all, giving every reason. Returns edits.json's new content."""
    letters, sha = opened.letters, render.turns_sha256(opened.content)
    vectors, _ = voiceprints_step.for_naming(prints, voices, decided, warn)
    outcomes = render.outcomes_of(opened.content, values, render.voices_of(voices, decided, vectors))
    decisions = edits.decisions(decided)
    named, refused = {}, {}  # by label: the name its voice goes under; why it cannot
    for label, o in outcomes.items():
        d, other = decisions.get(label), opened.holder(voices, label)
        free = d is not None and d.person is None and d.name is not None
        if o.person is None and not free:
            report(f"{letters[label]} is not registered: it is not named")
        elif o.unknown:
            refused[label] = (f"{o.name} {wording.not_in_the_library(bool(voices.may_hold(person=o.person)))}: name "
                              f"{letters[label]} again, then register it")
        elif other is not None:
            report(f"{letters[label]} is not registered: its voice is already a sample of {other.name}")
        else:
            named[label] = o.name
    if not named and not refused:
        return decided
    if not layout.writable(opened.folder):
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
    report_added([(a, f"{letters[label]}'s voiceprint") for label, a in zip(named, added)], report)
    new = decided
    for label, a in zip(named, added):
        new = edits.decided(new, sha, label, render.in_ms(opened.content["exclusive_diarization"][label]),
                            person=a.person.id, name=a.person.name)
    return new


def report_added(added: list[tuple[library.Added, str]], report) -> None:
    """Tells that each voiceprint was stored, with `what` it is: Q1's line first, once."""
    report(library.CONSENT)
    for a, what in added:
        how = ("new in the voice library" if a.created else
               f"{a.score:.2f} against {a.person.name}'s voice" if a.score is not None else
               f"{len(a.person.samples)} samples")
        report(f"{what} is now a sample of {a.person.name} ({how})")
