# Backend probe, 2026-12-08

The commands behind section 3.1 of [PLAN.md](../../../PLAN.md): Whisper through Vulkan against the existing HIP image, and pyannote on CPU against GPU. Run on the RX 7900 GRE machine (ROCm device 0, render node `/dev/dri/renderD128`), with the sniff_machine images `amd_whisper` and `amd_pyannote` already built.

`$P` is a work folder holding `audio/test.wav` (16 kHz mono; the probe used the 12-minute sample, a French video with 4 speakers, kept outside the repository), `models/` and `out/`.

## Whisper: HIP against Vulkan

```bash
# The Vulkan build. --network host: name resolution fails inside docker build on this machine
docker build --network host -t probe_whisper_vulkan:tmp -f Dockerfile.whisper_vulkan .

# The model files, copied out of the existing image (3.1 GB)
cid=$(docker create amd_whisper:latest)
docker cp "$cid:/app/models/ggml-large-v3.bin" "$P/models/"
docker cp "$cid:/app/models/ggml-silero-v6.2.0.bin" "$P/models/"
docker rm "$cid"

# HIP: the existing image, as sniff_machine starts it
docker run -d --name probe_whisper_hip --device /dev/kfd --device /dev/dri \
    -e ROCR_VISIBLE_DEVICES=0 -p 127.0.0.1:8079:3000 amd_whisper:latest
./post_whisper.sh 127.0.0.1:8079 "$P/audio/test.wav" "$P/out/hip.json"
docker rm -f probe_whisper_hip

# Vulkan: same server flags, only the discrete GPU's render node
docker run -d --name probe_whisper_vulkan --device /dev/dri/renderD128 \
    -v "$P/models:/models:ro" -p 127.0.0.1:8078:3000 probe_whisper_vulkan:tmp \
    /app/build/bin/whisper-server --host 0.0.0.0 --port 3000 --model /models/ggml-large-v3.bin \
    --no-flash-attn --dtw large.v3 --vad-model /models/ggml-silero-v6.2.0.bin --print-progress
./post_whisper.sh 127.0.0.1:8078 "$P/audio/test.wav" "$P/out/vulkan.json"
docker rm -f probe_whisper_vulkan

python3 compare_words.py "$P/out/hip.json" "$P/out/vulkan.json"
```

Wait for `curl http://127.0.0.1:<port>/health` to answer before posting: whisper.cpp opens its port once the model is loaded. Each request was sent twice; the times in PLAN.md are both runs.

## pyannote: CPU against GPU

```bash
# CPU only, no network
docker run --rm --network none --entrypoint python3 \
    -v "$P/audio:/audio:ro" -v "$P/out:/out" -v "$PWD/pyannote_probe.py:/probe.py:ro" \
    amd_pyannote:latest /probe.py cpu /out/pyannote_cpu.json

# GPU (ROCm)
docker run --rm --network none --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=0 \
    --entrypoint python3 \
    -v "$P/audio:/audio:ro" -v "$P/out:/out" -v "$PWD/pyannote_probe.py:/probe.py:ro" \
    amd_pyannote:latest /probe.py cuda /out/pyannote_gpu.json

python3 compare_diar.py "$P/out/pyannote_gpu.json" "$P/out/pyannote_cpu.json"
```

`compare_diar.py` also accepts a result stored by sniff_machine (`cache/pyannote_result/<content>_<id>.json`) as the reference.
