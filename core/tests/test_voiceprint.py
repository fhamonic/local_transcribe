"""Voiceprints: the pieces of speech each label's voiceprint is made from, the WAV reader, the vector of the
embeddings, and with the voices extra the features and the Embedder's failures; then the voiceprints naming needs, made
in memory (voiceprints_step.Voiceprints, for_naming) on a synthetic audio.wav with test_pipeline.py's stand-in
Embedder, or taken from the voice library, and their failures; and in whole runs, their place among the steps, a run
without the voices extra, and that no file holds them."""
import io
import math
import random
import re
import struct
import sys
import types
import wave
from pathlib import Path

import pytest
import requests

from conftest import NO_EXTRA, make_bundle, voices_extra_or_skip
from local_transcribe import (cli, diarize, library, media, models, settings, steps, vcruntime,
                              voiceprint)
from local_transcribe.pipeline import render, voiceprints_step
from local_transcribe.voiceprint import CACHED, LITTLE_SPEECH
from test_pipeline import (diarization_json, project, run, stand_in_embedder, stand_in_row)  # noqa: F401  run

REAL_EMBEDDER = voiceprint.Embedder  # before any test stands in for it
# How a missing package of the voices extra is told to be installed
HINT = ('install its packages with pip install "numpy>=2,<3" "onnxruntime>=1.23,<1.24" "kaldi-native-fbank>=1.23" '
        '(onnxruntime 1.23 exists for Python 3.10 to 3.13 only)')
WESPEAKER_SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"


def per_frame(turns: dict, n: int) -> dict:
    """clean_stretches() frame by frame, as the prototype's boolean matrix computes them: the reference."""
    active = [set() for _ in range(n)]
    for label, spans in turns.items():
        for start, end in spans:
            for frame in range(max(round(start * 100), 0), min(round(end * 100), n)):
                active[frame].add(label)
    runs = {label: [] for label in turns}
    for frame, labels in enumerate(active):
        if len(labels) == 1:
            pieces = runs[next(iter(labels))]
            if pieces and pieces[-1][1] == frame:
                pieces[-1][1] = frame + 1
            else:
                pieces.append([frame, frame + 1])
    return {label: [(a, b) for a, b in pieces if b - a >= 100] for label, pieces in runs.items()}


def test_a_clean_stretch_is_where_a_label_alone_has_turns_for_1_s_or_more():
    assert voiceprint.clean_stretches({"A": [[0.0, 5.0]], "B": [[4.0, 6.5]]}, 1000) == {"A": [(0, 400)],
                                                                                        "B": [(500, 650)]}
    # Another label's turn inside one cuts it in two; a label with no time alone has no stretch
    assert voiceprint.clean_stretches({"A": [[0.0, 10.0]], "B": [[3.0, 4.0]]}, 1000) == {"A": [(0, 300), (400, 1000)],
                                                                                         "B": []}
    assert voiceprint.clean_stretches({"A": [[0.0, 0.99]], "B": [[2.0, 3.0]]}, 1000) == {"A": [], "B": [(200, 300)]}


def test_a_labels_own_turns_that_overlap_or_touch_count_once():
    turns = {"A": [[0.0, 2.0], [1.0, 3.0], [3.0, 4.5]], "B": [[6.0, 7.5], [6.5, 7.0]]}
    assert voiceprint.clean_stretches(turns, 1000) == {"A": [(0, 450)], "B": [(600, 750)]}


def test_turns_past_the_end_are_cut_there_and_turns_of_no_frame_are_none():
    # 3 s of audio: B's turn from 4 s has no frame, and A's runs to the end
    assert voiceprint.clean_stretches({"A": [[1.0, 5.0]], "B": [[4.0, 5.0]]}, 300) == {"A": [(100, 300)], "B": []}
    # Shorter than a frame once rounded: it neither cuts A's stretch nor makes one
    assert voiceprint.clean_stretches({"A": [[0.0, 3.0]], "B": [[1.004, 1.0049]]}, 300) == {"A": [(0, 300)], "B": []}


def test_the_stretches_are_the_prototypes_frame_by_frame_on_random_turns():
    rng = random.Random(7)
    for _ in range(150):
        n = rng.randrange(50, 3000)
        turns = {}
        for label in ("speaker_1", "speaker_2", "speaker_3")[:rng.randrange(1, 4)]:
            turns[label] = []
            for _ in range(rng.randrange(1, 8)):
                start = round(rng.uniform(-0.2, n / 100 + 2), rng.choice((1, 2, 3, 6)))
                turns[label].append([start, round(start + rng.uniform(0, 12), rng.choice((1, 2, 3, 6)))])
        assert voiceprint.clean_stretches(turns, n) == per_frame(turns, n), turns


def test_the_spread_keeps_the_ends_and_at_most_as_many_as_asked():
    assert voiceprint.spread(0, 20) == [] and voiceprint.spread(1, 20) == [0] and voiceprint.spread(5, 20) == [0, 1, 2,
                                                                                                             3, 4]
    assert voiceprint.spread(39, 20) == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
    # 1.5 steps: ties of round() go to the even number, as numpy's do
    assert voiceprint.spread(4, 3) == [0, 2, 3] and voiceprint.spread(10, 7) == [0, 2, 3, 4, 6, 8, 9]


def test_the_spread_is_numpys_linspace():
    voices_extra_or_skip()
    import numpy as np
    for count in range(1, 401):
        for most in range(1, 21):
            expected = np.unique(np.linspace(0, count - 1, min(most, count)).round().astype(int)).tolist()
            assert voiceprint.spread(count, most) == expected, (count, most)


def long_and_short(long: int, frames: int, short: int) -> list[tuple[int, int]]:
    """`long` stretches of `frames` frames, then `short` of 1 s, 1 s apart."""
    out, at = [], 0
    for length in [frames] * long + [100] * short:
        out.append((at, at + length))
        at += length + 100
    return out


def test_the_stretches_of_3_s_or_more_are_used_alone_once_they_make_60_s():
    # 20 of 3 s: 60 s, and the 1 s ones are left out
    assert voiceprint.pieces(long_and_short(20, 300, 5)) == long_and_short(20, 300, 0)
    # 19 of 3 s and one of 2.99 s: under 60 s of long ones, so every stretch, spread
    stretches = long_and_short(19, 300, 0) + [(10_000_000, 10_000_299)] + long_and_short(0, 0, 5)
    assert voiceprint.pieces(stretches) == [stretches[i] for i in voiceprint.spread(25, 20)]
    # Long ones under 60 s, with short ones: all of them, spread
    stretches = long_and_short(10, 590, 30)
    assert voiceprint.pieces(stretches) == [voiceprint.central(*stretches[i]) for i in voiceprint.spread(40, 20)]
    # Long ones one frame short of 60 s: all of them too
    stretches = long_and_short(18, 300, 0) + [(200_000, 200_599)] + [(300_000 + 200 * i, 300_100 + 200 * i)
                                                                      for i in range(5)]
    assert voiceprint.pieces(stretches) == [stretches[i] for i in voiceprint.spread(24, 20)]
    # 62.5 s of stretches of 2.5 s: none is a long one
    stretches = long_and_short(25, 250, 5)
    assert voiceprint.pieces(stretches) == [stretches[i] for i in voiceprint.spread(30, 20)]


def test_at_most_20_pieces_evenly_spread_each_cut_to_its_central_10_s():
    stretches = long_and_short(30, 2500, 0)
    picked = voiceprint.pieces(stretches)
    assert len(picked) == 20 and all(b - a == 1000 for a, b in picked)
    assert picked[0] == (750, 1750) and picked[-1] == (29 * 2600 + 750, 29 * 2600 + 1750)
    assert voiceprint.central(0, 1000) == (0, 1000) and voiceprint.central(0, 1001) == (0, 1000)
    assert voiceprint.central(10, 1011) == (10, 1010) and voiceprint.central(0, 2001) == (500, 1500)


def wav_bytes(seconds: float, rate: int = 16000, channels: int = 1, width: int = 2, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(rng.randbytes(int(rate * seconds) * channels * width))
    return buf.getvalue()


def float_wav() -> bytes:
    """A WAV of 32-bit floats (format 3), which `wave` does not read."""
    data = struct.pack("<4f", 0.0, 0.5, -0.5, 0.0)
    fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
    return (b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE"
            + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data)


@pytest.mark.parametrize("content, found", [
    (wav_bytes(0.1, rate=44100), "it is 44100 Hz, 1 channel, 16-bit"),
    (wav_bytes(0.1, channels=2), "it is 16000 Hz, 2 channels, 16-bit"),
    (wav_bytes(0.1, width=1), "it is 16000 Hz, 1 channel, 8-bit"),
    (wav_bytes(0.1, width=3), "it is 16000 Hz, 1 channel, 24-bit"),
    (float_wav(), "not a PCM WAV file (unknown format: 3)"),
    (b"not a wav at all", "not a PCM WAV file (file does not start with RIFF id)"),
], ids=["44.1 kHz", "stereo", "8-bit", "24-bit", "float", "not a WAV"])
def test_the_reader_takes_16_khz_mono_16_bit_pcm_only(tmp_path, content, found):
    path = tmp_path / "audio.wav"
    path.write_bytes(content)
    with pytest.raises(ValueError) as e:
        voiceprint.open_wav(path)
    assert str(e.value).startswith(f"{path}: ") and found in str(e.value)


def test_the_reader_gives_a_range_of_samples_clipped_to_the_file(tmp_path):
    path = tmp_path / "audio.wav"
    path.write_bytes(wav_bytes(1.0))
    with wave.open(str(path)) as w:
        samples = w.readframes(16000)
    with voiceprint.open_wav(path) as w:
        assert voiceprint.read_pcm(w, 160, 480) == samples[320:960]
        assert voiceprint.read_pcm(w, -10, 5) == samples[:10]
        assert voiceprint.read_pcm(w, 15990, 17000) == samples[31980:]
        assert voiceprint.read_pcm(w, 17000, 18000) == b"" and voiceprint.read_pcm(w, 500, 400) == b""


def test_the_vector_is_the_unit_mean_of_the_unit_finite_rows():
    v = voiceprint.vector_of([[3.0, 4.0], [0.0, 2.0], [math.nan, 1.0], [math.inf, 0.0]])
    # (0.6, 0.8) and (0, 1): their mean (0.3, 0.9), made unit
    assert v == pytest.approx([0.3 / math.sqrt(0.9), 0.9 / math.sqrt(0.9)]) and all(type(x) is float for x in v)
    assert voiceprint.vector_of([[math.nan, 1.0]]) is None and voiceprint.vector_of([]) is None


class Embedded:
    """An Embedder stand-in that records the pieces it is given and gives `rows(pieces)`."""

    def __init__(self, rows=lambda pieces: [stand_in_row(p) for p in pieces]):
        self.rows, self.calls = rows, []

    def embed(self, pieces):
        self.calls.append(pieces)
        return self.rows(pieces)


def test_a_label_gets_a_vector_from_min_speech_ms_of_pieces_and_only_then_the_embedder_runs(tmp_path):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(wav_bytes(12.0))
    # Alone: A 2 s, B 1.99 s, C 0.5 s (no stretch); D 2.5 s in two stretches; E from 9.5 s to past the end, which
    # is the end of the last frame, partial: the prototype counts samples // 160 + 1 frames
    turns = {"A": [[0.0, 2.0]], "B": [[2.0, 3.99]], "C": [[4.0, 4.5]], "D": [[5.0, 6.0], [7.0, 8.5]],
             "E": [[9.5, 12.5]]}
    embedder = Embedded()
    made = voiceprint.label_vectors(wav, turns, embedder, 2000)
    assert {label: (v.status, v.pieces_ms, v.seconds) for label, v in made.items()} == {
        "A": (CACHED, [[0, 2000]], 2.0), "B": (LITTLE_SPEECH, [[2000, 3990]], 1.99), "C": (LITTLE_SPEECH, [], 0.0),
        "D": (CACHED, [[5000, 6000], [7000, 8500]], 2.5), "E": (CACHED, [[9500, 12010]], 2.51)}
    assert made["B"].vector is None and made["C"].vector is None
    # Each label's pieces are the WAV's samples over their frames
    with wave.open(str(wav)) as w:
        samples = w.readframes(w.getnframes())
    assert embedder.calls == [[samples[0:64000]], [samples[160000:192000], samples[224000:272000]],
                              [samples[304000:]]]
    assert made["A"].vector == pytest.approx(voiceprint.vector_of([stand_in_row(samples[0:64000])]))
    assert len(made["D"].vector) == voiceprint.DIM
    above = voiceprint.label_vectors(wav, turns, Embedded(), 2010)
    assert {label: v.status for label, v in above.items()} == {"A": LITTLE_SPEECH, "B": LITTLE_SPEECH,
                                                               "C": LITTLE_SPEECH, "D": CACHED, "E": CACHED}


def silence(path: Path, seconds: float) -> Path:
    """`path`, made a WAV of `seconds` of silence, 16 kHz mono PCM16."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(2 * int(16000 * seconds)))
    return path


def test_a_labels_seconds_and_status_are_those_of_its_pieces_not_of_its_speech_alone(tmp_path):
    # A alone for 15 s, of which its piece takes the central 10 s; B alone 21 times for 1 s, of which 20 are taken
    turns = {"A": [[0.0, 15.0]], "B": [[16.0 + 2 * i, 17.0 + 2 * i] for i in range(21)]}
    embedder = Embedded()
    made = voiceprint.label_vectors(silence(tmp_path / "audio.wav", 58.0), turns, embedder, 12000)
    assert (made["A"].pieces_ms, made["A"].seconds, made["A"].status) == ([[2500, 12500]], 10.0, LITTLE_SPEECH)
    assert made["B"].pieces_ms == [[16000 + 2000 * i, 17000 + 2000 * i] for i in voiceprint.spread(21, 20)]
    assert (len(made["B"].pieces_ms), made["B"].seconds, made["B"].status) == (20, 20.0, CACHED)
    assert [len(pieces) for pieces in embedder.calls] == [20]


def test_a_label_whose_pieces_all_give_nan_gets_no_vector(tmp_path):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(wav_bytes(6.0))
    turns = {"A": [[0.0, 2.5], [3.0, 5.5]]}
    nan = Embedded(lambda pieces: [[math.nan] * voiceprint.DIM for _ in pieces])
    assert voiceprint.label_vectors(wav, turns, nan, 2000)["A"] == voiceprint.Voiceprint(
        None, LITTLE_SPEECH, [[0, 2500], [3000, 5500]], 5.0)
    # One finite row is enough, and alone makes the vector
    one = Embedded(lambda pieces: [[math.nan] * voiceprint.DIM, stand_in_row(pieces[1])])
    assert voiceprint.label_vectors(wav, turns, one, 2000)["A"].vector == pytest.approx(
        voiceprint.vector_of([stand_in_row(one.calls[0][1])]))


@pytest.mark.parametrize("blocked, reason", [
    (None, f"{NO_EXTRA} (no onnxruntime): {HINT}"),
    (ImportError("DLL load failed while importing onnxruntime_pybind11_state"),
     "onnxruntime cannot be loaded: DLL load failed while importing onnxruntime_pybind11_state"),
    (OSError(22, "[WinError 1114] A dynamic link library (DLL) initialization routine failed"),
     "onnxruntime cannot be loaded: [Errno 22] [WinError 1114] A dynamic link library (DLL) initialization routine "
     "failed"),
    (ModuleNotFoundError("No module named 'sympy'", name="sympy"), "onnxruntime cannot be loaded: No module named "
                                                                   "'sympy'"),
], ids=["missing", "a library that cannot load", "a library that fails as it loads", "a dependency missing"])
def test_without_its_packages_the_embedder_says_why(monkeypatch, tmp_path, blocked, reason):
    import_module = voiceprint.importlib.import_module

    def without_onnxruntime(name):
        if name == "onnxruntime":
            if blocked is None:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            raise blocked
        return import_module(name)
    monkeypatch.setattr(voiceprint.importlib, "import_module", without_onnxruntime)
    for numpy in ("numpy", "kaldi_native_fbank"):  # so that onnxruntime is the one missing, extra or not
        monkeypatch.setitem(sys.modules, numpy, sys.modules.get(numpy) or type(sys)(numpy))
    for attempt in (voiceprint.Embedder.versions, lambda: voiceprint.Embedder(tmp_path / "model.onnx")):
        with pytest.raises(voiceprint.VoicesUnavailable) as e:
            attempt()
        assert str(e.value) == reason


def test_a_package_missing_for_real_is_said_the_same_way(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)  # import then raises ModuleNotFoundError
    with pytest.raises(voiceprint.VoicesUnavailable, match=f"^{re.escape(f'{NO_EXTRA} (no numpy): {HINT}')}$"):
        voiceprint.Embedder.versions()


def test_in_a_bundle_which_has_no_pip_a_missing_package_means_extracting_it_again(monkeypatch, tmp_path):
    make_bundle(tmp_path / "bundle", monkeypatch)
    monkeypatch.setattr(vcruntime, "unfit_for_onnxruntime", lambda: None)  # this bundle holds no runtime either
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert cli.voiceprints_line() == f"voiceprints: numpy is missing. {vcruntime.EXTRACT}"


def test_onnxruntimes_telemetry_is_off_before_it_reads_a_model(monkeypatch, tmp_path):
    asked = []
    onnxruntime = types.SimpleNamespace(
        disable_telemetry_events=lambda: asked.append("telemetry off"), SessionOptions=types.SimpleNamespace,
        InferenceSession=lambda model, **options: asked.append("a session"))
    monkeypatch.setattr(voiceprint, "_packages", lambda: [None, None, onnxruntime])
    (tmp_path / "model.onnx").touch()
    REAL_EMBEDDER(tmp_path / "model.onnx")
    assert asked == ["telemetry off", "a session"]


def test_the_hint_names_the_packages_of_the_voices_extra():
    """pip install "local-transcribe-core[voices]" installs nothing where the core was installed before the extra
    existed: the hint names the extra's packages, as pyproject.toml lists them."""
    project = settings.tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert list(voiceprint.REQUIREMENTS) == project["project"]["optional-dependencies"]["voices"]
    assert voiceprint.NOT_INSTALLED.format("no numpy") == f"{NO_EXTRA} (no numpy): {HINT}"


def test_the_versions_in_the_key_are_those_of_the_three_packages(monkeypatch):
    for module, version in (("numpy", "2.9.0"), ("kaldi_native_fbank", "1.99.0"), ("onnxruntime", "1.23.9")):
        monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(__version__=version))
    assert REAL_EMBEDDER.versions() == {"onnxruntime": "1.23.9", "kaldi-native-fbank": "1.99.0", "numpy": "2.9.0"}


def test_devices_says_why_voiceprints_cannot_be_made(monkeypatch):
    for module, _ in voiceprint.PACKAGES:
        monkeypatch.setitem(sys.modules, module, None)
    assert cli.voiceprints_line() == f"voiceprints: {NO_EXTRA} (no numpy): {HINT}"


def test_the_recipe_and_the_rules_change_only_on_purpose():
    """Both are part of every voiceprint's key, and the recipe tells which voiceprints can be compared: a change
    makes every voiceprint again."""
    assert (voiceprint.RECIPE, voiceprint.RULES) == ("wespeaker-resnet34-lm@7bb2f06e/fbank80-hamming-cmn/1", 1)
    assert models.manifest()[voiceprint.MODEL]["sha256"] == WESPEAKER_SHA256


def test_a_piece_under_half_a_second_gives_a_row_of_nan_without_running_the_model():
    embedder = REAL_EMBEDDER.__new__(REAL_EMBEDDER)  # no session, no packages: the short piece needs neither
    (row,) = embedder.embed([b"\x01\x00" * (voiceprint.SR // 2 - 1)])
    assert len(row) == 256 and all(math.isnan(x) for x in row)


def test_the_features_are_the_recipes_kaldi_filter_banks_with_their_mean_removed():
    voices_extra_or_skip()
    import kaldi_native_fbank as knf
    import numpy as np
    rng = random.Random(3)
    samples = [int(8000 * math.sin(i / 7) + rng.gauss(0, 900)) for i in range(16000 + 1234)]
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq, opts.frame_opts.frame_length_ms, opts.frame_opts.frame_shift_ms = 16000, 25, 10
    opts.frame_opts.dither, opts.frame_opts.window_type, opts.frame_opts.snip_edges = 0.0, "hamming", True
    opts.mel_opts.num_bins, opts.use_energy = 80, False
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(16000, [float(s) for s in samples])
    fb.input_finished()
    direct = np.array([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    feats = voiceprint.features(pcm)
    assert feats.shape == ((len(samples) - 400) // 160 + 1, 80)
    assert np.array_equal(feats, direct - direct.mean(axis=0, keepdims=True))
    assert np.allclose(feats.mean(axis=0), 0, atol=1e-4)


def test_a_model_file_onnxruntime_cannot_read_is_said(tmp_path):
    voices_extra_or_skip()
    model = tmp_path / "voxceleb_resnet34_LM.onnx"
    model.write_bytes(b"not a model")
    with pytest.raises(voiceprint.VoicesUnavailable, match=f"^onnxruntime cannot read {re.escape(str(model))}: "):
        voiceprint.Embedder(model)
    with pytest.raises(voiceprint.VoicesUnavailable, match=f"^cannot read {re.escape(str(tmp_path / 'gone.onnx'))}: "):
        voiceprint.Embedder(tmp_path / "gone.onnx")


# Made when naming needs them: voiceprints_step.Voiceprints and for_naming

SEGMENTS = [[0.0, 4.0, 1], [3.5, 8.0, 2], [8.0, 9.5, 3], [9.5, 12.0, 1]]  # speaker_3: 1.5 s alone
LABELS = ["speaker_1", "speaker_2", "speaker_3"]
RANGES = {"kind": library.FILE_RANGES, "file": "/v.mp3", "bytes": 1, "ranges_ms": [[0, 30000]]}


def unit(axis: int) -> list[float]:
    return [1.0 if i == axis else 0.0 for i in range(voiceprint.DIM)]


def people(*named: tuple[str, list[dict]]) -> library.Library:
    """A voice library of the people `named`, (name, samples) each, read from no folder."""
    return library.Library(Path("voices"), [library.Person(f"{n:032x}", name, "2026-12-10", samples)
                                            for n, (name, samples) in enumerate(named, 1)], frozenset(), [])


ELSEWHERE = people(("Zorblat", [library.sample(unit(200), 30.0, 3, "elsewhere", RANGES)]))  # someone to compare with


class Step:
    """A project folder holding 12 s of noise as audio.wav and the diarization of SEGMENTS, whose voiceprints
    voiceprints_step.Voiceprints makes with the stand-in Embedder; LT_DATA_DIR in tmp_path."""

    def __init__(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
        self.tmp, self.folder = tmp_path, tmp_path / "project"
        self.folder.mkdir()
        (self.folder / "audio.wav").write_bytes(wav_bytes(12.0))
        self.pcm = media.pcm_sha256(self.folder / "audio.wav")
        output = {"segments": [{"start": a, "end": b, "speaker": n} for a, b, n in SEGMENTS], "file": "audio.wav"}
        derived = diarize.turns(output)
        self.content = {**derived, "speaker_embeddings": {label: None for label in derived["diarization"]},
                        "engine_output": output}
        self.sha = steps.canonical_sha256(derived["diarization"])
        self.embedded, self.fetched, self.messages, self.warnings = [], [], [], []
        monkeypatch.setattr(voiceprint, "Embedder", stand_in_embedder(self.embedded))

    def fetch(self, name: str) -> Path:
        self.fetched.append(name)
        path = self.tmp / "models" / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
        return path

    def prints(self, min_speech_ms: int = 2000, fetch=None, checked: bool = True) -> voiceprints_step.Voiceprints:
        return voiceprints_step.Voiceprints(self.folder, self.content, self.pcm, min_speech_ms, fetch or self.fetch,
                                            self.messages.append, checked)

    def naming(self, voices: library.Library, decided: dict | None = None, **options) -> tuple:
        """voiceprints_step.for_naming()'s (voiceprints, block); `warnings` holds this call's."""
        self.warnings = []
        return voiceprints_step.for_naming(self.prints(**options), voices, decided, self.warnings.append)

    def sample(self, label: str, made: dict) -> dict:
        """The library's sample of `label`'s voiceprint `made`, as `name --register` takes it."""
        return library.sample(made["vector"], made["seconds"], made["pieces"], self.pcm,
                              {"kind": library.PROJECT_SPEAKER, "label": label, "turns_sha256": self.sha})


@pytest.fixture
def step(tmp_path, monkeypatch):
    return Step(tmp_path, monkeypatch)


def rounded(v: voiceprint.Voiceprint) -> dict:
    """label_vectors()'s voiceprint as voiceprints_step.Voiceprints gives it."""
    return {"vector": None if v.vector is None else [round(x, 7) for x in v.vector], "seconds": v.seconds,
            "pieces": len(v.pieces_ms), "status": voiceprints_step.MADE if v.vector is not None else LITTLE_SPEECH}


def test_voiceprints_are_made_as_label_vectors_makes_them_kept_in_memory_and_made_once(step):
    prints = step.prints()
    made = prints.of(LABELS)
    turns = diarize.turns(step.content["engine_output"])["diarization"]
    assert made == {label: rounded(v) for label, v in voiceprint.label_vectors(
        step.folder / "audio.wav", turns, Embedded(), 2000).items()}
    assert made["speaker_3"] == {"vector": None, "seconds": 1.5, "pieces": 1, "status": LITTLE_SPEECH}
    # speaker_1 alone from 0 to 3.5 s and from 9.5 s to the end; rounded to 7 decimals as a sample is, not fewer
    assert (made["speaker_1"]["seconds"], made["speaker_1"]["pieces"]) == (6.0, 2)
    vector = made["speaker_1"]["vector"]
    assert all(round(x, 7) == x for x in vector) and any(round(x, 6) != x for x in vector)
    assert step.fetched == [voiceprint.MODEL] and len(step.embedded) == 2
    assert step.messages == [f"voiceprints of 3 speakers in {prints.seconds:.1f} s (1 with too little speech of its "
                             "own)"]
    # Nothing is written: neither in the data folder nor anywhere else
    assert sorted(path.relative_to(step.tmp).as_posix() for path in step.tmp.rglob("*")) == [
        "models", f"models/{voiceprint.MODEL}", "project", "project/audio.wav"]
    # Asked again, whole or in part: neither made nor told again
    assert prints.of(["speaker_2"]) == {"speaker_2": made["speaker_2"]} and prints.of(LABELS) == made
    assert len(step.embedded) == 2 and len(step.messages) == 1
    # Some labels alone: the others are not embedded
    step.embedded.clear()
    assert step.prints().of(["speaker_2", "speaker_3"]) == {label: made[label] for label in ("speaker_2", "speaker_3")}
    assert len(step.embedded) == 1


def test_some_labels_are_made_as_those_of_every_label_are_on_random_turns(tmp_path):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(wav_bytes(20.0, seed=3))
    rng = random.Random(7)
    for _ in range(25):
        turns = {f"speaker_{n}": sorted([a, a + rng.uniform(0.3, 5.0)] for a in (rng.uniform(0, 21) for _ in range(
            rng.randint(1, 5)))) for n in range(1, rng.randint(3, 6))}
        every = voiceprints_step._made(wav, turns, list(turns), Embedded(), 1000)
        assert every == {label: rounded(v) for label, v in voiceprint.label_vectors(wav, turns, Embedded(),
                                                                                    1000).items()}
        some = rng.sample(sorted(turns), rng.randint(1, len(turns) - 1))
        embedder = Embedded()
        assert voiceprints_step._made(wav, turns, some, embedder, 1000) == {label: every[label] for label in some}
        assert len(embedder.calls) == sum(1 for label in some if every[label]["vector"] is not None)


def test_the_turns_are_those_nemo_speechs_output_gives_not_the_stored_ones(step):
    made = step.prints().of(LABELS)
    step.content["diarization"]["speaker_3"] = [[0.0, 12.0]]  # edited by hand: everyone would be overlapped
    prints = step.prints()
    assert prints.of(LABELS) == made and prints.turns_sha256 == step.sha == render.turns_sha256(step.content)


@pytest.mark.parametrize("audio", ["other samples", "gone", "not a WAV"])
def test_audio_wav_is_checked_to_hold_the_speakers_audio_before_a_voiceprint_is_made_of_it(step, audio):
    wav = step.folder / "audio.wav"
    if audio == "gone":
        wav.unlink()
    else:
        wav.write_bytes(wav_bytes(12.0, seed=2) if audio == "other samples" else b"not a WAV")
    prints = step.prints(checked=False)
    with pytest.raises(voiceprints_step.NotTheAudio, match=f"^{re.escape(voiceprints_step.NOT_THE_AUDIO)}$"):
        prints.of(["speaker_1"])
    # Checked once a command: put back, audio.wav is read again by the next
    wav.write_bytes(wav_bytes(12.0))
    with pytest.raises(voiceprints_step.NotTheAudio):
        prints.of(["speaker_1"])
    assert step.embedded == [] == step.fetched
    assert voiceprints_step.NOT_THE_AUDIO == ("audio.wav is not the audio the speakers were found in: transcribe its "
                                              "video again")
    assert step.prints(checked=False).of(["speaker_1"])["speaker_1"]["status"] == voiceprints_step.MADE


def decisions(**labels: dict) -> dict:
    return {"format": 1, "speakers": {"turns_sha256": "0" * 64, "labels": {
        label: {**entry, "turns": [[0, 1000]]} for label, entry in labels.items()}}}


def test_naming_needs_voiceprints_with_someone_to_compare_with_and_a_label_the_user_left_to_it(step):
    assert step.naming(people()) == (None, None)
    # A person without a sample of this version's recipe is no one to compare with
    older = library.sample(unit(200), 30.0, 3, "elsewhere", RANGES)
    assert step.naming(people(("Zorblat", [{**older, "model": "another/recipe"}]))) == (None, None)
    every = decisions(speaker_1={"person": "1" * 32, "name": "Zorblat"}, speaker_2={"name": "Trellum"},
                      speaker_3={"unnamed": True})
    assert step.naming(ELSEWHERE, every) == (None, None)
    assert step.embedded == [] == step.fetched and step.messages == []
    # A refusal decides nothing: every label gets one, those the user named too, which naming compares (twins)
    refused = decisions(speaker_1={"person": "1" * 32, "name": "Zorblat"}, speaker_2={"name": "Trellum"},
                        speaker_3={"not": ["1" * 32]})
    vectors, block = step.naming(ELSEWHERE, refused)
    assert sorted(vectors) == LABELS and step.warnings == []
    assert block == {"model": voiceprint.RECIPE, "status": {
        "speaker_1": voiceprints_step.MADE, "speaker_2": voiceprints_step.MADE, "speaker_3": LITTLE_SPEECH}}


def test_a_label_whose_voiceprint_is_a_sample_is_taken_from_the_library_and_the_others_made(step, monkeypatch):
    made = step.prints(min_speech_ms=1000).of(LABELS)  # each label's, from 1 s of pieces: speaker_3 too
    step.embedded.clear()
    step.messages.clear()
    one = people(("Quibbix", [step.sample("speaker_1", made["speaker_1"])]))
    vectors, block = step.naming(one, min_speech_ms=1000)
    assert vectors == {"speaker_1": {"vector": made["speaker_1"]["vector"], "seconds": 6.0},
                       "speaker_2": made["speaker_2"], "speaker_3": made["speaker_3"]}
    assert len(step.embedded) == 2 and block["status"] == {
        "speaker_1": voiceprints_step.FROM_LIBRARY, "speaker_2": voiceprints_step.MADE,
        "speaker_3": voiceprints_step.MADE}
    assert step.messages[0].startswith("voiceprints of 2 speakers in ") and step.messages[0].endswith(
        " s; 1 from the voice library")
    # Every label a sample: nothing is made, read or fetched; no audio.wav, no voices extra, no model
    every = people(*((name, [step.sample(label, made[label])]) for label, name in zip(
        LABELS, ("Quibbix", "Trellum", "Vexmorn"))))
    (step.folder / "audio.wav").unlink()

    def never(*args):
        raise AssertionError("no voiceprint is made")
    monkeypatch.setattr(voiceprint, "Embedder", never)
    step.messages.clear()
    vectors, block = step.naming(every, min_speech_ms=1000, fetch=never, checked=False)
    assert block is None and step.messages == [] and step.warnings == []
    assert vectors == {label: {"vector": made[label]["vector"], "seconds": made[label]["seconds"]} for label in LABELS}
    # A sample of less speech than a voiceprint needs now stands for none: that label's is to be made, here of an
    # audio.wav that is gone, which is warned of; the library's are still compared
    vectors, block = step.naming(every, min_speech_ms=1600, fetch=never, checked=False)
    assert sorted(vectors) == ["speaker_1", "speaker_2"] and block is None
    assert step.warnings == [voiceprints_step.NOT_THE_AUDIO] and step.messages == []


def failed(step, block: dict, reason: str) -> None:
    """Naming's voiceprints that could not be made, with `reason`, as a run tells it."""
    assert block == {"error": reason} and step.warnings == [f"no voiceprints: {reason}"]


def test_without_the_voices_extra_naming_warns_fetches_nothing_and_still_compares_the_librarys(step, monkeypatch):
    made = step.prints().of(LABELS)
    step.fetched.clear()
    monkeypatch.setattr(voiceprint, "Embedder", REAL_EMBEDDER)
    for module, _ in voiceprint.PACKAGES:
        monkeypatch.setitem(sys.modules, module, None)
    vectors, block = step.naming(people(("Quibbix", [step.sample("speaker_1", made["speaker_1"])])))
    failed(step, block, f"{NO_EXTRA} (no numpy): {HINT}")
    assert sorted(vectors) == ["speaker_1"] and step.fetched == []


STOPPED = "voxceleb_resnet34_LM.onnx: the download stopped at 0.0 MB of 26.5 MB (offline); run again to resume it"


@pytest.mark.parametrize("error", [RuntimeError(STOPPED), requests.ConnectionError("Max retries exceeded"),
                                   PermissionError(13, "Permission denied")], ids=["stopped", "requests", "a folder"])
def test_a_model_that_cannot_be_fetched_is_warned_of(step, error):
    def offline(name):
        raise error
    vectors, block = step.naming(ELSEWHERE, fetch=offline)
    failed(step, block, f"cannot fetch {voiceprint.MODEL}: {error}")
    assert vectors == {}


def test_a_model_onnxruntime_cannot_read_is_warned_of(step, monkeypatch):
    voices_extra_or_skip()
    monkeypatch.setattr(voiceprint, "Embedder", REAL_EMBEDDER)
    vectors, block = step.naming(ELSEWHERE)  # the stand-in's fetch gives an empty file
    failed(step, block, block["error"])
    assert block["error"].startswith(f"onnxruntime cannot read {step.tmp / 'models' / voiceprint.MODEL}: ")


def test_the_time_leaves_out_the_models_fetch_and_is_in_tenths(step, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(voiceprints_step, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    class Slow(voiceprint.Embedder):  # the stand-in, each label's embedding taking 0.0617 s
        def embed(self, pieces):
            clock[0] += 0.0617
            return super().embed(pieces)
    monkeypatch.setattr(voiceprint, "Embedder", Slow)

    def download(name):
        clock[0] += 50.0
        return step.fetch(name)
    prints = step.prints(fetch=download)
    prints.of(LABELS)
    assert prints.seconds == pytest.approx(0.1234)  # the two labels', without the download's 50 s
    assert step.messages == ["voiceprints of 3 speakers in 0.1 s (1 with too little speech of its own)"]


def test_another_fault_ends_the_run(step, monkeypatch):
    """Only what keeps voiceprints from being made here is warned of: a bug still shows its traceback."""
    monkeypatch.setattr(voiceprint, "vector_of", lambda rows: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        step.naming(ELSEWHERE)


def test_no_model_is_fetched_when_no_label_has_speech_enough(step):
    prints = step.prints(min_speech_ms=60000)
    assert {label: v["status"] for label, v in prints.of(LABELS).items()} == dict.fromkeys(LABELS, LITTLE_SPEECH)
    assert step.fetched == [] and step.embedded == []
    assert step.messages == [f"voiceprints of 3 speakers in {prints.seconds:.1f} s (3 with too little speech of their "
                             "own)"]


# In whole runs

def strings(vector: list[float]) -> set[bytes]:
    """How each value of `vector` would be written, in JSON or in a text; but those too short to tell apart from other
    numbers."""
    return {repr(x).encode() for x in vector if len(repr(x)) >= 8}


def numbers(path: Path) -> set[bytes]:
    """The decimal numbers written in the file `path`, whole: 0.1234567 is not 0.12345678's start."""
    return set(re.findall(rb"-?\d+\.\d+(?:e-?\d+)?", path.read_bytes()))


def test_a_run_makes_voiceprints_after_the_speakers_only_for_naming_never_keeps_them_and_takes_registered_ones(
        run, monkeypatch):
    folder = run()
    p = project(folder)
    # No voice library: none made, none fetched, nothing said
    assert p["voiceprints"] is None and "voiceprints" not in p["seconds"] and run.embedded == []
    assert voiceprint.MODEL not in run.fetched and not [m for m in run.messages if m.startswith("voiceprints of")]
    (run.tmp / "data/settings.toml").write_text("[voices]\nname_min_speech_ms = 2000\n", encoding="utf-8")
    library.add("Zorblat", library.sample(unit(200), 30.0, 3, "elsewhere", RANGES), False, 0.6)
    run.messages[:] = []
    run()
    p = project(folder)
    assert p["voiceprints"] == {"model": voiceprint.RECIPE, "status": {"speaker_1": voiceprints_step.MADE,
                                                                       "speaker_2": voiceprints_step.MADE}}
    assert "embed" not in p["steps"] and p["reused"] == ["audio", "transcribe", "diarize"]
    assert list(p).index("voiceprints") == list(p).index("diarization") + 1
    # After the speakers' line
    at = next(n for n, m in enumerate(run.messages) if m.startswith("reusing diarization.json: "))
    assert run.messages[at + 1] == f"voiceprints of 2 speakers in {p['seconds']['voiceprints']:.1f} s"
    # No file holds any of their values, as made or each piece's row: the project folder, the data folder, the library
    turns = diarize.turns(diarization_json(folder)["engine_output"])["diarization"]
    made = voiceprints_step._made(folder / "audio.wav", turns, list(turns), Embedded(), 2000)
    rows = [stand_in_row(pcm) for pieces in run.embedded for pcm in pieces]
    exact = voiceprint.label_vectors(folder / "audio.wav", turns, Embedded(), 2000)
    values = set().union(*map(strings, [v["vector"] for v in made.values()] + [v.vector for v in exact.values()]
                              + rows))
    files = [path for path in run.tmp.rglob("*") if path.is_file()]
    assert {"project.json", "diarization.json", "nemo-speech.log"} < {path.name for path in files}
    assert len(values) > 2000 and [path for path in files if values & numbers(path)] == []
    assert not (run.tmp / "data/vectors").exists()
    # Each run makes them again, the same
    calls = len(run.embedded)
    run()
    assert project(folder)["voiceprints"] == p["voiceprints"] and len(run.embedded) == 2 * calls
    # A label registered (its voiceprint a sample): taken from the library, the other made
    pcm, sha = p["steps"]["audio"]["output"]["pcm_sha256"], steps.canonical_sha256(turns)

    def register(label: str, name: str) -> None:
        source = {"kind": library.PROJECT_SPEAKER, "label": label, "turns_sha256": sha}
        library.add(name, library.sample(made[label]["vector"], made[label]["seconds"], made[label]["pieces"], pcm,
                                         source), False, 0.6)
    register("speaker_1", "Quibbix")
    run.messages[:], calls = [], len(run.embedded)
    run()
    assert len(run.embedded) == calls + 1 and run.messages[at + 1].startswith("voiceprints of 1 speaker in ")
    assert run.messages[at + 1].endswith(" s; 1 from the voice library")
    assert project(folder)["voiceprints"]["status"] == {"speaker_1": voiceprints_step.FROM_LIBRARY,
                                                        "speaker_2": voiceprints_step.MADE}
    # Both: none made, nor the model fetched or loaded
    register("speaker_2", "Vexmorn")
    monkeypatch.setattr(voiceprint, "Embedder", None)
    run.messages[:], fetched = [], list(run.fetched)
    run()
    p = project(folder)
    assert p["voiceprints"] is None and "voiceprints" not in p["seconds"] and run.fetched == fetched
    assert [(s["name"], s["by"], s["score"]) for s in p["speakers"]] == [("Quibbix", "voice", 1.0),
                                                                       ("Vexmorn", "voice", 1.0)]
    assert run.messages[-2] == "named by voice: A Quibbix (1.00), B Vexmorn (1.00)"


def test_without_the_voices_extra_a_run_ends_normally_with_one_warning_when_naming_needs_voiceprints(run, monkeypatch,
                                                                                                   capsys):
    monkeypatch.setattr(voiceprint, "Embedder", REAL_EMBEDDER)
    for module, _ in voiceprint.PACKAGES:
        monkeypatch.setitem(sys.modules, module, None)
    args = ["transcribe", str(run.source), "--whisper-server", str(run.server), "--nemo-speech", str(run.nemo),
            "--models-dir", str(run.tmp / "models")]
    folder = run.source.parent / "talk.mp3.transcript"
    # No voice library: no voiceprint is needed, nor the extra
    code = cli.main(args)
    err = capsys.readouterr().err
    assert code == 0 and "warning" not in err and project(folder)["voiceprints"] is None
    library.add("Zorblat", library.sample(unit(200), 30.0, 3, "elsewhere", RANGES), False, 0.6)
    code = cli.main(args)
    err = capsys.readouterr().err
    assert code == 0, err
    p = project(folder)
    reason = f"{NO_EXTRA} (no numpy): {HINT}"
    assert [line for line in err.splitlines() if "warning" in line] == [f"warning: no voiceprints: {reason}"]
    assert p["voiceprints"] == {"error": reason} and p["warnings"] == [f"no voiceprints: {reason}"]
    assert p["diarization"]["labels"] == 2 and voiceprint.MODEL not in run.fetched and "voiceprints" not in p["seconds"]
    for name in ("talk.srt", "talk.txt", "transcript.json"):
        assert (folder / name).is_file()
    assert not (run.tmp / "data/vectors").exists()
