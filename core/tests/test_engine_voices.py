"""With the voices extra and WeSpeaker's model: the voiceprints of two_voices.mp3's two speakers, as the real
nemo-speech finds them, and the Embedder's session, made from the model's bytes, against one made from its path; and
with both real engines, a voice registered from one project named by voice in another, and in a copy of the first
without its voiceprint made again. Skipped without the extra and LT_MODELS_DIR (see conftest.py), the first and the
last without LT_NEMO_SPEECH, and the last without whisper-server's LT_WHISPER_SERVER."""
import json
import math
import os
import shutil

import pytest

from local_transcribe import cli, diarize, library, nemo, supervisor, voiceprint
from conftest import NEMO_MODEL, ffmpeg_or_skip
from test_engine_nemo import FIXTURES, no_downloads, run, two_voices  # noqa: F401  no_downloads: the data folder

pytestmark = pytest.mark.engine
SR = voiceprint.SR


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both unit


def test_two_voices_get_voiceprints_apart_each_like_a_few_seconds_of_its_own_voice(nemo_engine, voices, tmp_path):
    binary, models_dir = nemo_engine
    folder = two_voices(tmp_path / "project")
    result = run(binary, supervisor.Attempt("CPU", nemo.cpu_env()), models_dir / NEMO_MODEL, folder)
    turns = diarize.turns(result.output)["diarization"]
    embedder = voiceprint.Embedder(voices)
    made = voiceprint.label_vectors(folder / "audio.wav", turns, embedder, 2000)
    assert sorted(made) == ["speaker_1", "speaker_2"]
    assert {label: v.status for label, v in made.items()} == {"speaker_1": "cached", "speaker_2": "cached"}
    # The voice heard first speaks again from 30.75 s; the other from 4.85 s (fixtures/README.md)
    first = min(turns, key=lambda label: turns[label][0][0])
    second = next(label for label in turns if label != first)
    apart = cosine(made[first].vector, made[second].vector)
    assert apart <= 0.45, f"the two voices' cosine: {apart:.3f}"
    with voiceprint.open_wav(folder / "audio.wav") as w:
        own = {first: voiceprint.read_pcm(w, 31 * SR, 35 * SR), second: voiceprint.read_pcm(w, 10 * SR, 14 * SR)}
    for label, pcm in own.items():
        alike = cosine(made[label].vector, voiceprint.vector_of(embedder.embed([pcm])))
        assert alike >= 0.6, f"{label} against 4 s of its own voice: {alike:.3f}"


def test_the_session_from_the_models_bytes_in_a_folder_of_any_name_gives_the_vectors_of_one_from_its_path(
        voices, tmp_path):
    import numpy as np
    import onnxruntime as ort
    folder = two_voices(tmp_path / "project")
    model = tmp_path / "modèles é 日本" / voices.name
    model.parent.mkdir()
    try:
        os.link(voices, model)
    except OSError:
        shutil.copyfile(voices, model)
    embedder = voiceprint.Embedder(model)
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    by_path = ort.InferenceSession(str(voices), sess_options=opts, providers=["CPUExecutionProvider"])
    with voiceprint.open_wav(folder / "audio.wav") as w:
        pieces = [voiceprint.read_pcm(w, a * SR, b * SR) for a, b in ((1, 4), (10, 20))]
    rows = embedder.embed(pieces)
    for pcm, row in zip(pieces, rows):
        expected = by_path.run(["embs"], {"feats": voiceprint.features(pcm)[None].astype(np.float32)})[0][0]
        assert row.shape == (voiceprint.DIM,) and np.array_equal(row, expected)
    # Under 0.5 s, WeSpeaker's output would be NaN: the row is, without running it
    (short,) = embedder.embed([pieces[0][:2 * voiceprint.MIN_EMBED_SAMPLES - 2]])
    assert all(math.isnan(x) for x in short)


def test_a_voice_registered_from_one_project_names_its_speaker_by_voice_in_another(engine, nemo_engine, voices,
                                                                                   tmp_path, capsys):
    ffmpeg_or_skip()
    server, models_dir = engine
    binary, _ = nemo_engine
    video = FIXTURES / "two_voices.mp3"

    def transcribe(out) -> dict:
        args = ["transcribe", str(video), "-o", str(out), "--model", "large-v3-turbo-q8_0", "--whisper-server",
                str(server), "--nemo-speech", str(binary), "--models-dir", str(models_dir)]
        assert cli.main(args) == 0, capsys.readouterr().err
        return json.loads((out / "project.json").read_text(encoding="utf-8"))

    first, second, third = tmp_path / "first", tmp_path / "second", tmp_path / "third"
    p = transcribe(first)
    # The voice of 25.9 s is A; the one of 11 s, B, is never registered
    assert [s["letter"] for s in sorted(p["speakers"], key=lambda s: -s["seconds"])] == ["A", "B"]
    assert p["voiceprints"] is None  # no voice library yet: none made
    capsys.readouterr()
    assert cli.main(["name", str(first), "A", "Zorblat", "--register", "--models-dir", str(models_dir)]) == 0
    err = capsys.readouterr().err.splitlines()
    assert library.CONSENT in err and err[0].startswith("voiceprints of 1 speaker in "), err
    # Ranges of the same voice in the file, with the real Embedder: a second sample, which must score the first (E3)
    assert cli.main(["voices", "add", "Zorblat", "--file", str(video), "--range", "0:10-0:20", "--range", "0:20-0:30",
                     "--models-dir", str(models_dir)]) == 0
    added = capsys.readouterr().err.splitlines()[-1]
    assert added.startswith("the voiceprint of two_voices.mp3 at 0:10-0:20, 0:20-0:30 is now a sample of Zorblat ("
                            ), added
    (person,) = library.read().people
    assert [s["source"]["kind"] for s in person.samples] == ["project-speaker", "file-ranges"]
    # Transcribed again into another folder: A's voiceprint, made there by the real engines, names it by voice
    (tmp_path / "data/voices" / f"{person.id}.json").write_text(json.dumps({**person.content(), "samples": [
        {**sample, "rules": None} if sample["source"]["kind"] == "project-speaker" else sample
        for sample in person.samples]}), encoding="utf-8")  # a sample of other rules: A's voiceprint is made again
    q = transcribe(second)
    err = capsys.readouterr().err.splitlines()
    assert [(s["letter"], s["name"], s["by"]) for s in q["speakers"]] == [("A", "Zorblat", "voice"),
                                                                          ("B", "Speaker B", None)], err
    assert any(line.startswith("named by voice: A Zorblat (") for line in err), err
    assert q["voiceprints"]["status"] == {label: "made" for label in q["voiceprints"]["status"]}, q["voiceprints"]
    assert "Zorblat: " in (second / "two_voices.srt").read_text(encoding="utf-8")
    # The sample as registered: a copy of the first project, without its decision, takes A's voiceprint from it, B's
    # alone made; A then scores against both samples, the file's ranges' too
    (tmp_path / "data/voices" / f"{person.id}.json").write_text(json.dumps(person.content()), encoding="utf-8")
    shutil.copytree(first, third)
    (third / "edits.json").unlink()
    assert cli.main(["name", str(third), "--models-dir", str(models_dir)]) == 0
    err = capsys.readouterr().err.splitlines()
    assert [line for line in err if line.startswith("voiceprints of ")] == [
        line for line in err if line.startswith("voiceprints of 1 speaker in ") and line.endswith(
            "; 1 from the voice library")] != [], err
    r = json.loads((third / "project.json").read_text(encoding="utf-8"))
    assert [(s["letter"], s["name"], s["by"]) for s in r["speakers"]] == [("A", "Zorblat", "voice"),
                                                                          ("B", "Speaker B", None)], err
    assert not (tmp_path / "data/vectors").exists()
