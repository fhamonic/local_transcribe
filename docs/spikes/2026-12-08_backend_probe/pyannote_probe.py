"""Runs inside the amd_pyannote image: usage pyannote_probe.py <cpu|cuda> <out.json> [threads]"""
import json, math, os, sys, time
from collections import defaultdict
import soundfile as sf
import torch
from pyannote.audio import Pipeline

device, out_path = sys.argv[1], sys.argv[2]
if len(sys.argv) > 3:
    torch.set_num_threads(int(sys.argv[3]))
t0 = time.monotonic()
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
pipeline.to(torch.device(device))
t_load = time.monotonic() - t0

stages = {}  # name -> [first call, last call]
def hook(name, _, file=None, total=None, completed=None):
    now = time.monotonic()
    stages.setdefault(name, [now, now])[1] = now

samples, sample_rate = sf.read("/audio/test.wav", dtype="float32", always_2d=True)
waveform = torch.from_numpy(samples.T)
t1 = time.monotonic()
output = pipeline({"waveform": waveform, "sample_rate": sample_rate}, hook=hook)
t_run = time.monotonic() - t1
duration = samples.shape[0] / sample_rate

diarization, exclusive = defaultdict(list), defaultdict(list)
for turn, speaker in output.speaker_diarization:
    diarization[speaker].append([turn.start, turn.end])
for turn, speaker in output.exclusive_speaker_diarization:
    exclusive[speaker].append([turn.start, turn.end])
embeddings = {}
if output.speaker_embeddings is not None:
    for speaker, row in zip(output.speaker_diarization.labels(), output.speaker_embeddings):
        row = [float(x) for x in row.astype("float32")]
        embeddings[speaker] = row if any(row) and all(map(math.isfinite, row)) else None
json.dump({"diarization": diarization, "exclusive_diarization": exclusive, "speaker_embeddings": embeddings, "duration": duration},
          open(out_path, "w"))
os.chmod(out_path, 0o666)
order = sorted(stages.items(), key=lambda kv: kv[1][0])
marks = [t1] + [last for _, (first, last) in order]
print(f"RESULT device={device} cuda_available={torch.cuda.is_available()} threads={torch.get_num_threads()} "
      f"audio={duration:.0f}s load={t_load:.1f}s run={t_run:.1f}s realtime_x={duration / t_run:.1f} "
      f"speakers={len(exclusive)}", flush=True)
print("STAGES (seconds until each stage's last progress call, in order): " +
      ", ".join(f"{name}={marks[i + 1] - marks[i]:.1f}" for i, (name, _) in enumerate(order)), flush=True)
