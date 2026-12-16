"""Voiceprints: one vector per speaker of a diarization, made by WeSpeaker ResNet34-LM on onnxruntime's CPU from the
speech each speaker has alone (PLAN.md 3.6). Every voiceprint is made the same way, the pieces of speech included:
those of different videos, and later those of registered voices, are compared with each other.

Choosing the pieces needs nothing but the standard library. Only Embedder imports numpy, kaldi-native-fbank and
onnxruntime, the voices extra, and only when it is used: without them, a run has no voiceprints and says why."""
import importlib
import math
import wave
from dataclasses import dataclass
from pathlib import Path

from local_transcribe import paths, vcruntime

MODEL = "wespeaker-resnet34-lm"  # its name in models.json
# The model and the features: a voiceprint made under another recipe is never compared with these
RECIPE = "wespeaker-resnet34-lm@7bb2f06e/fbank80-hamming-cmn/1"
RULES = 1  # the version of the rules that choose the pieces, below: a library sample of other rules is made again
SR = 16000
FPS = 100  # frames per second: times are counted in 10 ms frames
HOP = SR // FPS  # samples per frame
DIM = 256
MIN_STRETCH = 1 * FPS  # a clean stretch lasts 1 s or more
LONG_STRETCH = 3 * FPS  # the stretches of 3 s or more are used alone
LONG_TOTAL = 60 * FPS  # when they add up to 60 s or more
MAX_PIECES = 20  # evenly spread in time
PIECE_CAP = 10 * FPS  # each piece is cut to its central 10 s
MIN_EMBED_SAMPLES = SR // 2  # WeSpeaker gives NaN under 0.5 s
CACHED, LITTLE_SPEECH = "cached", "little speech"
# (module, distribution): the voices extra, numpy first since onnxruntime imports it
PACKAGES = (("numpy", "numpy"), ("kaldi_native_fbank", "kaldi-native-fbank"), ("onnxruntime", "onnxruntime"))
# The voices extra of pyproject.toml. The hint names them, not the extra: an install of the core made before the extra
# existed (pip install -e, then a newer checkout) would answer that it has no such extra, and install nothing
REQUIREMENTS = ("numpy>=2,<3", "onnxruntime>=1.23,<1.24", "kaldi-native-fbank>=1.23")
NOT_INSTALLED = ("the voices extra is not installed ({}): install its packages with pip install "
                 + " ".join(f'"{requirement}"' for requirement in REQUIREMENTS)
                 + " (onnxruntime 1.23 exists for Python 3.10 to 3.13 only)")


class VoicesUnavailable(RuntimeError):
    """Voiceprints cannot be made here; the message says why, as the run tells it."""


@dataclass(frozen=True)
class Voiceprint:
    """A label's voiceprint: its unit vector, None when it has too little speech of its own; the pieces it was made
    from, [start ms, end ms] each; and their seconds."""
    vector: list[float] | None
    status: str  # CACHED or LITTLE_SPEECH
    pieces_ms: list[list[int]]
    seconds: float


def _merged(spans: list[list[float]], n: int) -> list[list[int]]:
    """A label's turns, in seconds, as runs of frames clipped to [0, n): turns that overlap or touch make one run."""
    frames = sorted((min(max(round(s * FPS), 0), n), min(max(round(e * FPS), 0), n)) for s, e in spans)
    runs = []
    for a, b in frames:
        if a >= b:
            continue
        if runs and a <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    return runs


def clean_stretches(turns: dict, n: int) -> dict[str, list[tuple[int, int]]]:
    """{label: [(start frame, end frame), ...]}: the maximal runs of 1 s or more where the label is the only one with a
    turn, among `n` frames. `turns` are diarization.json's overlapping ones, {label: [[start s, end s], ...]}; a turn
    marks the frames from round(start × 100) to round(end × 100), the end excluded. Computed on the runs' ends, not
    frame by frame: a recording may last hours."""
    changes = {}  # frame: [(label, starts)]
    for label, spans in turns.items():
        for a, b in _merged(spans, n):
            changes.setdefault(a, []).append((label, True))
            changes.setdefault(b, []).append((label, False))
    clean = {label: [] for label in turns}
    active = set()
    points = sorted(changes)
    for p, q in zip(points, points[1:]):
        for label, starts in changes[p]:
            (active.add if starts else active.discard)(label)
        if len(active) == 1:
            runs = clean[next(iter(active))]
            if runs and runs[-1][1] == p:
                runs[-1][1] = q
            else:
                runs.append([p, q])
    return {label: [(a, b) for a, b in runs if b - a >= MIN_STRETCH] for label, runs in clean.items()}


def spread(count: int, most: int) -> list[int]:
    """Up to `most` indexes evenly spread over `count` items, first and last included: numpy's
    unique(linspace(0, count - 1, min(most, count)).round().astype(int)), computed the same way."""
    m = min(most, count)
    if m <= 0:
        return []
    if m == 1:
        return [0]
    step = (count - 1) / (m - 1)
    return sorted({round(i * step) for i in range(m - 1)} | {count - 1})


def central(start: int, end: int) -> tuple[int, int]:
    """The central 10 s of a stretch of frames, or the whole stretch when it is not longer."""
    if end - start <= PIECE_CAP:
        return start, end
    first = (start + end) // 2 - PIECE_CAP // 2
    return first, first + PIECE_CAP


def pieces(stretches: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The pieces, in frames, that make a label's voiceprint from its clean stretches: the stretches of 3 s or more when
    they add up to 60 s or more, else all of them; then 20 at most, evenly spread in time, each cut to its central
    10 s."""
    long = [r for r in stretches if r[1] - r[0] >= LONG_STRETCH]
    use = long if sum(b - a for a, b in long) >= LONG_TOTAL else stretches
    return [central(*use[i]) for i in spread(len(use), MAX_PIECES)]


def open_wav(path: Path) -> wave.Wave_read:
    """The WAV file `path`, open, once checked to be 16 kHz mono PCM16, as the core's ffmpeg writes audio.wav."""
    try:
        w = wave.open(str(path), "rb")
    except (wave.Error, EOFError) as e:
        raise ValueError(f"{path}: not a PCM WAV file ({e})") from None
    found = (w.getframerate(), w.getnchannels(), w.getsampwidth())
    if found != (SR, 1, 2):
        w.close()
        raise ValueError(f"{path}: 16 kHz mono 16-bit PCM is wanted, it is {found[0]} Hz, {found[1]} channel"
                         f"{'s' if found[1] != 1 else ''}, {8 * found[2]}-bit")
    return w


def read_pcm(w: wave.Wave_read, start: int, end: int) -> bytes:
    """The samples of the open WAV `w` from index `start` to `end` (excluded), clipped to the file, as little-endian
    16-bit integers; read without loading the rest of the file."""
    end = min(end, w.getnframes())
    start = max(0, min(start, end))
    w.setpos(start)
    return w.readframes(end - start)


def _unit(v: list[float]) -> list[float]:
    norm = max(math.sqrt(sum(x * x for x in v)), 1e-12)
    return [x / norm for x in v]


def vector_of(embeddings) -> list[float] | None:
    """unit(mean(unit(e))) over the rows of `embeddings` whose values are all finite, as plain floats; None when no row
    is."""
    rows = [_unit(row) for row in ([float(x) for x in e] for e in embeddings) if all(map(math.isfinite, row))]
    if not rows:
        return None
    return _unit([sum(column) / len(rows) for column in zip(*rows)])


def label_vectors(wav: Path, turns: dict, embedder, min_speech_ms: int) -> dict[str, Voiceprint]:
    """{label: Voiceprint} for every label of `turns`, diarization.json's overlapping ones, from the 16 kHz mono WAV
    `wav`. A label whose pieces last less than `min_speech_ms` in all, or whose pieces all give a non-finite embedding,
    has no vector. `embedder.embed(pcm pieces)` gives one row of floats per piece; it is called only for the labels
    that get a vector."""
    out = {}
    with open_wav(wav) as w:
        n = w.getnframes() // HOP + 1
        for label, stretches in clean_stretches(turns, n).items():
            picked = pieces(stretches)
            frames = sum(b - a for a, b in picked)
            vector = None
            if frames * 1000 // FPS >= min_speech_ms:
                vector = vector_of(embedder.embed([read_pcm(w, a * HOP, b * HOP) for a, b in picked]))
            out[label] = Voiceprint(vector, LITTLE_SPEECH if vector is None else CACHED,
                                    [[a * 1000 // FPS, b * 1000 // FPS] for a, b in picked], frames / FPS)
    return out


def _packages() -> list:
    """numpy, kaldi_native_fbank and onnxruntime, imported."""
    unfit = vcruntime.unfit_for_onnxruntime()
    if unfit:
        raise VoicesUnavailable(unfit)
    found = []
    for module, distribution in PACKAGES:
        try:
            found.append(importlib.import_module(module))
        except ModuleNotFoundError as e:
            if e.name != module:  # one of its own imports
                raise VoicesUnavailable(f"{distribution} cannot be loaded: {e}") from e
            if paths.app_dir() is not None:  # a bundle has no pip
                raise VoicesUnavailable(f"{distribution} is missing. {vcruntime.EXTRACT}") from e
            raise VoicesUnavailable(NOT_INSTALLED.format(f"no {distribution}")) from e
        except (ImportError, OSError) as e:  # a library it needs, which Windows may lack (onnxruntime's DLLs)
            raise VoicesUnavailable(f"{distribution} cannot be loaded: {e}") from e
    return found


def features(pcm: bytes):
    """WeSpeaker's input for a piece of PCM16 samples: Kaldi's filter banks (80 bins, 25 ms frames every 10 ms, no
    dither, a Hamming window, snip_edges, no energy) of the samples scaled back to 16-bit, with their mean over time
    removed. These are the features that reproduced pyannote's own vectors in Milestone 0."""
    np, knf, _ = _packages()
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SR
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0.0
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = 80
    opts.use_energy = False
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(SR, (x * 32768.0).tolist())
    fb.input_finished()
    feats = np.stack([np.array(fb.get_frame(i)) for i in range(fb.num_frames_ready)])
    return feats - feats.mean(axis=0, keepdims=True)


class Embedder:
    """WeSpeaker on an onnxruntime CPU session: one interop thread, onnxruntime's default threads within each
    operation."""

    @staticmethod
    def versions() -> dict:
        """The versions of the packages that make voiceprints. Raises VoicesUnavailable when one is missing or cannot be
        loaded."""
        np, knf, ort = _packages()
        return {"onnxruntime": ort.__version__, "kaldi-native-fbank": knf.__version__, "numpy": np.__version__}

    def __init__(self, model: Path):
        """Raises VoicesUnavailable when the packages or the model file cannot be used."""
        self.np, _, ort = _packages()
        try:
            data = Path(model).read_bytes()
        except OSError as e:
            raise VoicesUnavailable(f"cannot read {model}: {e.strerror or e}") from e
        ort.disable_telemetry_events()  # on by default in onnxruntime's Windows wheels
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        try:
            # From its bytes, not its path: a models folder of any name then works on Windows too
            self.session = ort.InferenceSession(data, sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception as e:  # onnxruntime's own errors (InvalidProtobuf, InvalidArgument...) derive from no other
            raise VoicesUnavailable(f"onnxruntime cannot read {model}: {e}") from e

    def embed(self, pcm_pieces: list[bytes]) -> list:
        """One row of DIM floats per piece of PCM16 samples; NaN for a piece under 0.5 s."""
        rows = []
        for pcm in pcm_pieces:
            if len(pcm) // 2 < MIN_EMBED_SAMPLES:
                rows.append([math.nan] * DIM)
                continue
            feats = features(pcm)[None].astype(self.np.float32)
            rows.append(self.session.run(["embs"], {"feats": feats})[0][0])
        return rows
