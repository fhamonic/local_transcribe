"""Candidate D without PyTorch: SaT sentences, Silero VAD speech probabilities and WeSpeaker ResNet34-LM speaker
embeddings, all on ONNX Runtime (CPU). Run with the venv at <work>/venv-d; models are read from <work>/models/d,
where <work> is the "work" path of local/config.json.

Imports numpy, onnxruntime, kaldi_native_fbank and soundfile. sat_sentences() also imports wtpsplit (its ONNX path,
which needs transformers and tokenizers for the xlm-roberta tokenizer, not torch); the other functions never do.
Audio everywhere is 16 kHz mono float32 in [-1, 1]. Times are seconds unless a name says otherwise."""
import bisect
import itertools
import os

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf

from m0common import CONFIG

MODELS = os.path.join(CONFIG["work"], "models", "d")
SAT_DIR = os.path.join(MODELS, "sat-12l-sm")  # model_optimized.onnx + config.json
TOKENIZER_DIR = os.path.join(MODELS, "xlm-roberta-base")  # config.json, tokenizer.json, tokenizer_config.json, sentencepiece.bpe.model
SILERO = os.path.join(MODELS, "silero", "silero_vad.onnx")  # v6.3
WESPEAKER = os.path.join(MODELS, "wespeaker", "voxceleb_resnet34_LM.onnx")

SR = 16000
FRAME = SR // 100  # one speech_mask() frame = 10 ms
# As the PyTorch server of docs/spikes/2026-12-08_sentence_voice_id. threshold is explicit because wtpsplit derives its default
# (0.25 for names containing "sm") from the model string, which is a local path here.
SAT_PARAMS = dict(threshold=0.25, stride=32, block_size=512, weighting="hat",
                  split_on_input_newlines=False, strip_whitespace=False)
MIN_EMBED_S = 0.5  # embed() returns NaN for shorter segments, like the old /embed server's min_duration
THREADS = int(os.environ.get("ROUTE_D_THREADS", "0"))  # intra-op threads for SaT and WeSpeaker; 0 = ONNX Runtime default

_sessions = {}


def _session(path, threads):
    """A cached CPU InferenceSession."""
    if path not in _sessions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        _sessions[path] = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    return _sessions[path]


def load_wav(path, start=0.0, end=None):
    """The 16 kHz mono float32 samples of a wav file, whole or between start and end."""
    info = sf.info(path)
    assert info.samplerate == SR and info.channels == 1, f"expected 16 kHz mono, got {info.samplerate} Hz x {info.channels}"
    stop = None if end is None else int(round(end * SR))
    return sf.read(path, start=int(round(start * SR)), stop=stop, dtype="float32")[0]


_sat = None


def sat_sentences(words):
    """Index of the first word of each sentence of a list of word texts, by SaT sat-12l-sm on ONNX Runtime CPU, offline."""
    global _sat
    if _sat is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from wtpsplit import SaT
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = THREADS
        _sat = SaT(SAT_DIR, tokenizer_name_or_path=TOKENIZER_DIR, ort_providers=["CPUExecutionProvider"],
                   ort_kwargs={"sess_options": opts})
    words = list(words)
    if not words:
        return []
    text = " ".join(words)
    sentences = _sat.split(text, **SAT_PARAMS)
    assert "".join(sentences) == text
    offsets = list(itertools.accumulate((len(w) + 1 for w in words[:-1]), initial=0))
    ends = list(itertools.accumulate(len(s) for s in sentences))
    sentence_of = [bisect.bisect_right(ends, o) for o in offsets]
    return [i for i in range(len(words)) if i == 0 or sentence_of[i] != sentence_of[i - 1]]


TAIL_S = 1.5  # a sentence's audio ends at most this long after the start of its last word (word end times are unreliable)


def sentence_spans(word_starts, starts):
    """(start, end) of each sentence: first word to next sentence, at most TAIL_S after its last word's start (old rule)."""
    out = []
    for k, first in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(word_starts)
        s, last = min(word_starts[first:end]), max(word_starts[first:end])
        nxt = word_starts[end] if end < len(word_starts) else last + TAIL_S
        out.append((s, max(s + 0.001, min(max(nxt, last), last + TAIL_S))))
    return out


def speech_mask(wav):
    """Silero VAD v6.3 speech probability of each 10 ms frame (samples 160i..160i+160): the 32 ms window holding its centre."""
    session = _session(SILERO, 1)
    window, context = 512, 64  # at 16 kHz, as silero-vad's OnnxWrapper
    n = len(wav)
    padded = np.zeros(-(-n // window) * window, dtype=np.float32)
    padded[:n] = wav
    state = np.zeros((2, 1, 128), dtype=np.float32)
    ctx = np.zeros((1, context), dtype=np.float32)
    sr = np.array(SR, dtype=np.int64)
    probs = np.empty(len(padded) // window, dtype=np.float32)
    for j in range(len(probs)):
        x = np.concatenate([ctx, padded[None, j * window:(j + 1) * window]], axis=1)
        out, state = session.run(None, {"input": x, "state": state, "sr": sr})
        probs[j] = out[0, 0]
        ctx = x[:, -context:]
    centres = np.arange(-(-n // FRAME)) * FRAME + FRAME // 2
    return probs[np.minimum(centres // window, len(probs) - 1)]


def speech_audio(wav, prob, start, end, threshold=0.5):
    """The samples of wav between start and end (seconds) whose 10 ms frame has speech probability >= threshold, joined."""
    a, b = int(round(start * 100)), int(round(end * 100))
    keep = np.where(prob[a:b] >= threshold)[0] + a
    if not len(keep):
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([wav[i * FRAME:(i + 1) * FRAME] for i in keep])


def fbank(x, snip_edges=True, window_type="hamming"):
    """80-dim Kaldi fbank of 16 kHz audio with WeSpeaker's reference settings (infer_onnx.py), mean-subtracted over time."""
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SR
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0.0
    opts.frame_opts.window_type = window_type
    opts.frame_opts.snip_edges = snip_edges
    opts.mel_opts.num_bins = 80
    opts.use_energy = False
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(SR, (np.asarray(x, dtype=np.float32) * 32768.0).tolist())
    fb.input_finished()
    feats = np.stack([np.array(fb.get_frame(i)) for i in range(fb.num_frames_ready)])
    return feats - feats.mean(axis=0, keepdims=True)


def embed(segments, **fbank_options):
    """WeSpeaker ResNet34-LM 256-d embedding (raw, not normalised) of each audio segment; a NaN row when under MIN_EMBED_S."""
    session = _session(WESPEAKER, THREADS)
    out = np.full((len(segments), 256), np.nan, dtype=np.float32)
    for k, x in enumerate(segments):
        if len(x) < MIN_EMBED_S * SR:
            continue
        feats = fbank(x, **fbank_options)[None].astype(np.float32)
        out[k] = session.run(["embs"], {"feats": feats})[0][0]
    return out
