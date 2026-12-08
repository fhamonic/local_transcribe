"""Runs inside the amd_speechbrain image, without GPU: time ECAPA on the sentence spans of one recording.
usage: ecapa_cpu_probe.py <input.json> <wav> [threads]"""
import json, math, sys, time
import numpy as np, soundfile as sf, torch
from speechbrain.inference.speaker import EncoderClassifier
import os
if len(sys.argv) > 3:
    torch.set_num_threads(int(sys.argv[3]))
segments = json.load(open(sys.argv[1]))["segments"]
t0 = time.monotonic()
clf = EncoderClassifier.from_hparams(source=os.environ["SPEECHBRAIN_MODEL"], savedir=os.environ["SPEECHBRAIN_SAVEDIR"], run_opts={"device": "cpu"})
clf.eval(); t_load = time.monotonic() - t0
audio, rate = sf.read(sys.argv[2], dtype="float32")
chunks = []
for start, end in segments:  # as the server: a span longer than 30 s is cut in equal chunks
    end = min(end, len(audio) / rate)
    if end - start < 0.5:
        continue
    n = math.ceil((end - start) / 30.0); step = (end - start) / n
    chunks += [(start + k * step, start + (k + 1) * step) for k in range(n)]
chunks.sort(key=lambda c: c[1] - c[0], reverse=True)
t0 = time.monotonic(); done = 0.0
with torch.inference_mode():
    for b in range(0, len(chunks), 16):
        wavs = [audio[int(s * rate):int(e * rate)] for s, e in chunks[b:b + 16]]
        m = max(len(w) for w in wavs)
        batch = torch.from_numpy(np.stack([np.pad(w, (0, m - len(w)), mode="wrap") for w in wavs]))
        clf.encode_batch(batch, torch.tensor([len(w) / m for w in wavs]))
        done += sum(len(w) for w in wavs) / rate
t_run = time.monotonic() - t0
print(f"RESULT ecapa device=cpu threads={torch.get_num_threads()} load={t_load:.1f}s chunks={len(chunks)} audio={done / 60:.1f}min run={t_run:.1f}s realtime_x={done / t_run:.0f}", flush=True)
