"""With the voices extra and WeSpeaker's model: the voiceprints of two_voices.mp3's two speakers, as the real
nemo-speech finds them, and the Embedder's session, made from the model's bytes, against one made from its path.
Skipped without the extra and LT_MODELS_DIR (see conftest.py), and the first without LT_NEMO_SPEECH."""
import math
import os
import shutil

import pytest

from local_transcribe import diarize, nemo, supervisor, voiceprint
from conftest import NEMO_MODEL
from test_engine_nemo import no_downloads, run, two_voices  # noqa: F401  no_downloads: the data folder in tmp_path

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
