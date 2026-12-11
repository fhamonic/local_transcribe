"""The voiceprints that naming compares with the voice library: those of the library's samples of a project's speakers,
or made from its audio.wav on the CPU when first needed, with the embedding model fetched then, and kept in memory
only."""
import time
from pathlib import Path

from local_transcribe import diarize, edits, library, media, steps, voiceprint


class _OnFirstUse:
    """voiceprint.Embedder, made when a label first needs it, with the model `fetch` gives: no model is fetched or
    loaded when no label has speech enough for a voiceprint. `fetching_s` is the time the fetch took."""

    def __init__(self, fetch):
        self.fetch, self.embedder, self.fetching_s = fetch, None, 0.0

    def embed(self, pieces: list[bytes]) -> list:
        if self.embedder is None:
            voiceprint.Embedder.versions()  # without the voices extra, refused before the model is fetched
            t = time.monotonic()
            # Offline, a full disk, a damaged download (requests' errors are OSErrors): the run still ends normally
            try:
                model = self.fetch(voiceprint.MODEL)
            except (RuntimeError, OSError) as e:
                raise voiceprint.VoicesUnavailable(f"cannot fetch {voiceprint.MODEL}: {e}") from e
            self.fetching_s = time.monotonic() - t
            self.embedder = voiceprint.Embedder(model)
        return self.embedder.embed(pieces)


MADE, FROM_LIBRARY = "made", "from the voice library"  # a label's status in project.json's `voiceprints`
NOT_THE_AUDIO = ("audio.wav is not the audio the speakers were found in: run local-transcribe transcribe on its video "
                 "again")


class NotTheAudio(Exception):
    """audio.wav does not hold the audio the speakers were found in: no voiceprint is made of it."""


def _made(wav: Path, turns: dict, labels, embedder, min_speech_ms: int) -> dict[str, dict]:
    """The voiceprints of `labels`, made from the 16 kHz mono WAV `wav` as voiceprint.label_vectors() makes those of
    every label of `turns`, diarization.json's overlapping ones, from which each label's clean stretches come: {label:
    {"vector", "seconds", "pieces", "status"}}, `pieces` counted. The vector is rounded to 7 decimals, as a sample of
    the voice library is: a voiceprint made again and the one its sample holds are then the same. `embedder` is
    called only for the labels of `labels` that get a vector."""
    out = {}
    with voiceprint.open_wav(wav) as w:
        n = w.getnframes() // voiceprint.HOP + 1
        for label, stretches in voiceprint.clean_stretches(turns, n).items():
            if label not in labels:
                continue
            picked = voiceprint.pieces(stretches)
            frames = sum(b - a for a, b in picked)
            vector = None
            if frames * 1000 // voiceprint.FPS >= min_speech_ms:
                vector = voiceprint.vector_of(embedder.embed(
                    [voiceprint.read_pcm(w, a * voiceprint.HOP, b * voiceprint.HOP) for a, b in picked]))
            out[label] = {"vector": None if vector is None else [round(x, 7) for x in vector],
                          "seconds": frames / voiceprint.FPS, "pieces": len(picked),
                          "status": voiceprint.LITTLE_SPEECH if vector is None else MADE}
    return out


class _Voiceprints:
    """The voiceprints of a project's speakers for one command: made from its audio.wav when first asked for, on the
    CPU, and kept in memory only. Voiceprints are biometric: only those the user registers are kept, in the voice
    library (PLAN.md 5.5)."""

    def __init__(self, folder: Path, content: dict, recording: str | None, min_speech_ms: int, fetch, report,
                 checked: bool):
        """`content`: diarization.json's; `recording`: the PCM sha256 of the audio its speakers were found in, which
        audio.wav must hold. With `checked`, it is known to (this run's audio step); else it is checked before the
        first voiceprint is made."""
        # Not the stored turns, which a hand may change: those nemo-speech's output gives, as
        # render.turns_sha256() hashes
        self.wav, self.turns = folder / diarize.WAV, diarize.turns(content["engine_output"])["diarization"]
        self.turns_sha256 = steps.canonical_sha256(self.turns)
        self.recording, self.min_speech_ms, self.report = recording, min_speech_ms, report
        self.checked = True if checked else None  # None: not known yet
        self.embedder, self.made, self.seconds = _OnFirstUse(fetch), {}, None  # seconds: None until one is made

    def found(self, voices: library.Library) -> dict[str, dict]:
        """{label: its sample}, for the labels whose voiceprint the voice library holds (Library.voiceprints())."""
        if self.recording is None:
            return {}
        return {label: s for label, s in voices.voiceprints(self.recording, self.turns_sha256,
                                                             self.min_speech_ms).items() if label in self.turns}

    def of(self, labels, from_library: int = 0) -> dict[str, dict]:
        """The voiceprints of `labels` ({label: {"vector", "seconds", "pieces", "status"}}): those not made yet are, in
        one go, with a line that tells it and how many others come `from_library`. Raises NotTheAudio, or
        VoicesUnavailable for what keeps voiceprints from being made here."""
        wanted = [label for label in labels if label not in self.made]
        if wanted:
            if self.checked is None:
                try:
                    self.checked = media.pcm_sha256(self.wav) == self.recording
                except (OSError, ValueError):
                    self.checked = False
            if not self.checked:
                raise NotTheAudio(NOT_THE_AUDIO)
            t, fetching = time.monotonic(), self.embedder.fetching_s
            made = _made(self.wav, self.turns, wanted, self.embedder, self.min_speech_ms)
            took = time.monotonic() - t - (self.embedder.fetching_s - fetching)
            self.made.update(made)
            self.seconds = (self.seconds or 0.0) + took
            little = sum(1 for v in made.values() if v["vector"] is None)
            self.report(f"voiceprints of {diarize.speakers(len(made))} in {took:.1f} s"
                        + (f" ({little} with too little speech of {'its' if little == 1 else 'their'} own)"
                           if little else "")
                        + (f"; {from_library} from the voice library" if from_library else ""))
        return {label: self.made[label] for label in labels}


def _for_naming(prints: _Voiceprints, voices: library.Library, decided: dict | None,
                warn) -> tuple[dict[str, dict] | None, dict | None]:
    """The voiceprints naming compares with the voice library, by label, and project.json's `voiceprints` block, None
    when none was made. Naming needs none, and none is made or read, when the library has no one to compare with (no
    sample under this version's recipe) or edits.json decides every label. Else every label gets one, since naming
    also compares the labels the user named with the others (step 4): its sample's when the library has it, else
    made. Those that cannot be made are warned of, and their labels have none: the library's are still compared."""
    decisions = edits.decisions(decided)
    if (not any(p.reference is not None for p in voices.candidates())
            or all(edits.fixed(decisions.get(label)) for label in prints.turns)):
        return None, None
    found = prints.found(voices)
    vectors = {label: {"vector": s["vector"], "seconds": s["seconds"]} for label, s in found.items()}
    missing = [label for label in prints.turns if label not in found]
    if not missing:
        return vectors, None
    try:
        made = prints.of(missing, from_library=len(found))
    except NotTheAudio as e:
        warn(str(e))
        return vectors, None
    except voiceprint.VoicesUnavailable as e:
        warn(f"no voiceprints: {e}")
        return vectors, {"error": str(e)}
    status = {label: FROM_LIBRARY if label in found else made[label]["status"] for label in prints.turns}
    return {**vectors, **made}, {"model": voiceprint.RECIPE, "status": status}
