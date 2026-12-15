"""Runs inside the amd_wtpsplit image, without GPU: time SaT on the transcript of one recording.
usage: sat_cpu_probe.py <input.json> [threads]"""
import json, sys, time
import torch
from wtpsplit import SaT
if len(sys.argv) > 2:
    torch.set_num_threads(int(sys.argv[2]))
text = json.load(open(sys.argv[1]))["text"]
t0 = time.monotonic(); sat = SaT("sat-12l-sm"); t_load = time.monotonic() - t0
t0 = time.monotonic()
sentences = sat.split(text, split_on_input_newlines=False, strip_whitespace=False, weighting="hat", stride=32)
t_run = time.monotonic() - t0
assert "".join(sentences) == text
print(f"RESULT sat device=cpu threads={torch.get_num_threads()} load={t_load:.1f}s words={len(text.split())} sentences={len(sentences)} run={t_run:.1f}s", flush=True)
