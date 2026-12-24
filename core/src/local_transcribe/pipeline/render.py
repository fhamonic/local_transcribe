"""A project rendered from its words and its speakers' turns, as transcribe_video() and name_project() share it: who
says what under the settings, the speakers named (naming.decide()) with the user's decisions carried to these turns,
then transcript.json, the subtitles, the text and project.json written, and the lines that tell the result."""
from dataclasses import dataclass
from pathlib import Path, PurePath

from local_transcribe import (
    diarize, edits, fileio, library, naming, settings, speakers, spelling, srt, steps, text, transcript,
)
from local_transcribe.pipeline import layout, protected_exports, wording


@dataclass(frozen=True)
class _Said:
    """Who says what: the speakers of the words and sentences, as transcript.json, the exports and project.json take
    them."""
    sentences: list[transcript.Sentence]  # cut at speaker changes as well when two speakers have words
    labels: list[str | None]  # each word's speaker
    sentence_labels: list[str | None]  # each sentence's
    names: list[str | None] | None  # srt.cues()'s and text.render()'s: None for fewer than two speakers
    letters: dict[str, str]  # {label: letter}, in letter order; {} without speakers
    seconds: dict[str, float]  # each label's exclusive speech
    attachment: speakers.Attachment | None  # None without speakers
    display: dict[str, str]  # {label: its display name}, in letter order


def _said(words: list[transcript.Word], content: dict | None, values: settings.Settings = settings.DEFAULTS,
          named: dict[str, str] | None = None) -> _Said:
    """The speakers of `words` from diarization.json's `content`, under the settings `values`; None: without
    speakers. `named` gives labels their names ({label: name}), the others being speakers.name with their letter.
    What groups words by speaker goes by those display names, not by label: two labels of one name are one speaker in
    the sentences' cuts and in the names of the subtitles and the text."""
    if content is None:
        attachment, labels, letters, seconds = None, [None] * len(words), {}, {}
    else:
        exclusive = content["exclusive_diarization"]
        # Grouped at the subtitles' width: a speaker change then never starts a cue with punctuation
        attachment = speakers.attach(words, exclusive, content["diarization"], values.speakers.nearest_ms,
                                     values.speakers.join_gap_ms, values.subtitles.max_line)
        labels, letters, seconds = attachment.labels, speakers.letters(exclusive), speakers.seconds(exclusive)
    display = speakers.display(letters, values.speakers.name, named)
    by_name = [None if label is None else display[label] for label in labels]
    sentences = transcript.sentences(words, transcript.speaker_starts([w.text for w in words], by_name))
    sentence_labels = transcript.sentence_labels(sentences, labels)
    return _Said(sentences, labels, sentence_labels,
                 speakers.names(sentence_labels, letters, values.speakers.name, named), letters, seconds, attachment,
                 display)


def _transcript(language: str, words: list[transcript.Word], said: _Said) -> dict:
    """transcript.json: the speakers in letter order; each word and sentence as in Milestone 1, then its speaker's
    index in `speakers` (None for none); and each word that other speakers' turns overlap, with their indexes."""
    index = {None: None, **{label: k for k, label in enumerate(said.letters)}}
    overlaps = said.attachment.overlaps if said.attachment is not None else []
    return {
        "language": language,
        "speakers": [{"label": label, "letter": letter, "seconds": said.seconds[label]}
                     for label, letter in said.letters.items()],
        "words": [[w.start_ms, w.end_ms, w.text, w.prob, index[label]] for w, label in zip(words, said.labels)],
        "sentences": [[s.first, s.last, s.start_ms, s.end_ms, s.text, index[label]]
                      for s, label in zip(said.sentences, said.sentence_labels)],
        "overlaps": [[i, sorted(index[label] for label in others)] for i, others in enumerate(overlaps) if others],
    }


def _score(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def _project_speakers(said: _Said, outcomes: dict[str, naming.Outcome] | None = None) -> list[dict]:
    """project.json's `speakers`: transcript.json's, each with how many words it has, its display name, and from
    naming's `outcomes`, the person it names (an id, or None), who named it ("you", "voice" or None) and its best
    score against the voice library (None when it was not compared)."""
    found = outcomes or {}
    return [{"label": label, "letter": letter, "seconds": said.seconds[label], "words": said.labels.count(label),
             "name": said.display[label], "person": found[label].person if label in found else None,
             "by": found[label].by if label in found else None,
             "score": _score(found[label].score) if label in found else None}
            for label, letter in said.letters.items()]


def _questions(said: _Said, outcomes: dict[str, naming.Outcome]) -> list[dict]:
    """project.json's `questions`: the labels naming asks about, in letter order."""
    return [{"label": label, "letter": letter,
             "ask": {"people": ask.people, "names": ask.names, "scores": [_score(x) for x in ask.scores],
                     "too": ask.too, "twin": _score(ask.twin)}}
            for label, letter in said.letters.items() if (ask := outcomes[label].ask) is not None]


@dataclass(frozen=True)
class _Voices:
    """What naming takes beside the turns: each label's voiceprint entry ({label: {"vector", "status", "pieces",
    "seconds"}}, None when none could be read), the voice library's people and the user's decisions."""
    vectors: dict[str, dict] | None
    people: list[naming.Person]
    decisions: dict[str, naming.Decision]
    left_out: frozenset[str] = frozenset()  # the people decided, by id, the library may hold in a file it leaves out


@dataclass(frozen=True)
class Rendered:
    said: _Said
    outcomes: dict[str, naming.Outcome]  # naming's, by label; {} without speakers
    speakers: list[dict]  # project.json's `speakers`
    questions: list[dict]  # project.json's `questions`
    spellings: dict[str, int]  # {a form heard that the spelling list wrote its other way: how many times}


def in_ms(turns: list) -> list[list[int]]:
    return [[round(a * 1000), round(b * 1000)] for a, b in turns]


def outcomes_of(content: dict, values: settings.Settings, voices: _Voices) -> dict[str, naming.Outcome]:
    """naming.decide() for the labels of diarization.json's `content`, in letter order."""
    letters = speakers.letters(content["exclusive_diarization"])
    shown = speakers.display(letters, values.speakers.name)
    vectors = voices.vectors or {}
    labels = [naming.Label(label, shown[label], vectors.get(label, {}).get("vector"),
                           vectors.get(label, {}).get("seconds", 0.0), in_ms(content["diarization"].get(label, [])))
              for label in letters]
    return naming.decide(labels, voices.people, voices.decisions, values.voices)


def render(source: PurePath, folder: Path, language: str, words: list[transcript.Word], content: dict | None,
           values: settings.Settings, voices: _Voices, earlier_exports, warn, report, record, final, always: bool,
           took: str = "") -> Rendered:
    """What transcribe_video() and name_project() share once the words and the speakers' turns are known: naming the
    speakers (naming.decide(), with `voices`), the words' speakers, transcript.json, the subtitles and the text of
    `source` (through protected_exports.write_exports(), which keeps files edited by hand), the last write of
    project.json and the lines that tell what was named and asked (when the library has a person or the user a decision)
    and which files hold the result. `record(exports)` writes project.json before an export is replaced;
    `final(rendered, exports)` gives the project.json to write at the end. With `always`, transcript.json and
    project.json are written even when they hold that already (a run's result); else only when they change. `took` goes
    after the counts in the last line. The words are first written as the spelling list says (spelling.apply()):
    whisper.json keeps what was heard, and every file written here has the forms of the list."""
    words, respelt = spelling.apply(words, values.spellings)
    outcomes = outcomes_of(content, values, voices) if content is not None else {}
    said = _said(words, content, values, {label: o.name for label, o in outcomes.items()})
    if said.attachment is not None:
        unlabelled = wording.unlabelled_warning(said.labels, values.speakers.unlabelled_warn_share,
                                                values.speakers.unlabelled_warn_min_words)
        if unlabelled is not None:
            warn(unlabelled)
    write = fileio.write_json if always else fileio.write_json_if_changed
    *_, transcript_path, project_path, subtitles, text_path, speakers_srt = layout.outputs(source, folder)
    write(transcript_path, _transcript(language, words, said))
    srt_text = srt.render(srt.cues(words, said.sentences, said.names, values.subtitles))
    plain = text.render(said.sentences, said.names, values.text.paragraph_pause_ms, values.text.paragraph_max_ms)
    exported = protected_exports.write_exports(subtitles, speakers_srt, text_path, srt_text, said.names is not None,
                                               plain, earlier_exports, warn, record)
    rendered = Rendered(said, outcomes, _project_speakers(said, outcomes), _questions(said, outcomes), respelt)
    write(project_path, with_spellings(final(rendered, exported.entries), respelt))
    if (line := spelling.told(respelt, values.spellings)) is not None:
        report(line)
    if voices.people or voices.decisions:
        for line in wording.told(outcomes, said.letters, folder, values.voices, left_out=voices.left_out):
            report(line)
    # The files that hold this run's output: the subtitles may have gone to their copy with the speakers
    files = "; ".join(f"{what}: {held}" if held else f"{what}: none written ({path} kept)"
                      for what, held, path in (("subtitles", exported.subtitles, subtitles),
                                               ("text", exported.text, text_path)))
    report(f"{wording.how_many(len(words), len(said.sentences))}{took}; {files}")
    return rendered


def with_spellings(project: dict, respelt: dict[str, int]) -> dict:
    """project.json's content `project` with `spellings`, the forms that the spelling list wrote their other way and
    how many times each; without the key when it wrote none, as a project made before there was a list."""
    project = {key: value for key, value in project.items() if key != settings.SPELLINGS}
    return {**project, settings.SPELLINGS: respelt} if respelt else project


def turns_sha256(content: dict) -> str:
    """The diarization edits.json's decisions, and the samples the voice library takes from a project's speakers, are
    about: the canonical sha256 of the overlapping turns diarize.turns() rebuilds from nemo-speech's output. Not the
    diarize step's key, which a redo on another device path keeps while the labels change."""
    return steps.canonical_sha256(diarize.turns(content["engine_output"])["diarization"])


def carried_edits(decided: dict | None, content: dict, voices: library.Library) -> tuple[dict | None, list[str]]:
    """`decided` without the decisions naming a person removed from the voice library (edits.without()), then carried
    to diarization.json's `content` (edits.carry()): (edits.json's new content, or `decided` itself when unchanged; the
    lines that tell each drop and move)."""
    exclusive = content["exclusive_diarization"]
    sha, letters = turns_sha256(content), speakers.letters(exclusive)
    kept, dropped = edits.without(decided, voices.removed, sha, letters)
    carried, moved = edits.carry(kept, sha, {label: in_ms(t) for label, t in exclusive.items()}, letters,
                                 lambda i: (p := voices.get(i)) and p.name)
    return carried, dropped + moved


def voices_of(voices: library.Library, decided: dict | None, vectors: dict[str, dict] | None) -> _Voices:
    decisions = edits.decisions(decided)
    left_out = frozenset(d.person for d in decisions.values() if d.person is not None and voices.get(d.person) is None
                         and voices.may_hold(person=d.person))
    return _Voices(vectors, voices.candidates(), decisions, left_out)


def left_out_warnings(voices: library.Library) -> list[str]:
    """A warning per file the voice library leaves out, as `voices list` gives them; but removed.json's, which says
    what is lost while it cannot be read."""
    return [f"{voices.folder / name} cannot be read: people removed from the voice library may be named again until "
            "it is corrected" if name == library.REMOVED else f"{voices.folder / name} {voices.why(name)}: left out"
            for name in voices.unreadable]
