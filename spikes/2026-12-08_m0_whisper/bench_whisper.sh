#!/usr/bin/env bash
# Times one whisper-server configuration on the 12-minute sample, as sniff_machine requests it (post_whisper.sh of
# ../2026-12-08_backend_probe), twice. Records wall time per request, VRAM and GTT of each GPU before the server
# starts, once the model is loaded and at their peak during the requests, and the device lines of the server log
# (which GPU and driver ggml chose).
#
#   bench_whisper.sh NAME MODEL [extra server flags...]
#
# Environment:
#   SERVER  path to whisper-server (required unless HIP_IMAGE is set)
#   HIP_IMAGE  run the server from this ROCm image instead (amd_whisper:latest: whisper-server under /app/build/bin,
#           the same flags as its own entrypoint), with WORK/models mounted read-only and ROCR_VISIBLE_DEVICES=0
#   WORK    folder with models/ and audio/; results go to WORK/whisper/NAME (required)
#   AUDIO   file name under WORK/audio, or an absolute path (default sample12.wav)
#   RUNS    number of requests (default 2)
#   DTW     DTW preset, which must match the model (default large.v3.turbo when MODEL contains "turbo", else
#           large.v3)
#   and whatever selects the driver and device. On the RX 7900 GRE machine (checked 2026-12-08):
#     RADV, dGPU    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_VISIBLE_DEVICES=0
#     RADV, iGPU    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_VISIBLE_DEVICES=1
#     AMD, dGPU     VK_ICD_FILENAMES=/etc/vulkan/icd.d/amd_icd64.json GGML_VK_VISIBLE_DEVICES=0 GGML_VK_DISABLE_COOPMAT=1
#     CPU           -ng -t N as server flags
#   With no variable set, AMD's implicit switchable-graphics layer hides the RADV devices, and the AMD driver
#   (amdgpu-pro 24.10) aborts while compiling ggml's KHR_coopmat matmul shader unless GGML_VK_DISABLE_COOPMAT=1.
#   GGML_VK_VISIBLE_DEVICES counts devices in the order Vulkan lists them, and Mesa's implicit device_select layer
#   reorders that list (here it puts the dGPU, the boot VGA device, first; with NODEVICE_SELECT=1 RADV lists the
#   iGPU first). MESA_VK_DEVICE_SELECT=1002:744c MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 exposes only the dGPU,
#   chosen by PCI id, under either driver. Check devices.txt: ggml_vulkan names the device and driver it got.
# whisper-server uses 4 CPU threads unless -t is given: pass -t for CPU-only runs (-ng).
# The server falls back to the CPU without an error when ggml-vulkan sees no usable device; without -ng this script
# then stops before the first request. LD_LIBRARY_PATH and LD_PRELOAD are removed for the server.
# Run nothing else on the machine meanwhile: the times are only comparable on an idle machine.
set -euo pipefail
: "${WORK:?set WORK to the work folder}"
HIP_IMAGE=${HIP_IMAGE:-}
[[ -n $HIP_IMAGE ]] || : "${SERVER:?set SERVER to the whisper-server binary, or HIP_IMAGE}"
NAME=$1; MODEL=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$WORK/whisper/$NAME"
CPU_ONLY=0; for a in "$@"; do [[ $a == -ng || $a == --no-gpu ]] && CPU_ONLY=1; done
PORT=$((18000 + RANDOM % 1000))
AUDIO=${AUDIO:-sample12.wav}; [[ $AUDIO == /* ]] || AUDIO=$WORK/audio/$AUDIO
RUNS=${RUNS:-2}
if [[ -z ${DTW:-} ]]; then [[ $MODEL == *turbo* ]] && DTW=large.v3.turbo || DTW=large.v3; fi
[[ -f $AUDIO && -f $WORK/models/$MODEL ]] || { echo "missing $AUDIO or $WORK/models/$MODEL"; exit 1; }
mkdir -p "$OUT"
# A rerun under the same NAME must not leave an earlier run's files beside the new meta.txt.
rm -f "$OUT"/run*.json "$OUT"/devices.txt "$OUT"/memory.txt "$OUT"/server.log "$OUT"/meta.txt

# VRAM and GTT in MB of every amdgpu card, labelled with its PCI address (card numbers can change between boots)
gpumem() {
    local c
    for c in /sys/class/drm/card[0-9]; do
        [[ -r $c/device/mem_info_vram_used ]] || continue
        printf '%s(%s) vram=%d gtt=%d  ' "${c##*/}" "$(basename "$(readlink -f "$c/device")")" \
            $(( $(cat "$c/device/mem_info_vram_used") / 1048576 )) $(( $(cat "$c/device/mem_info_gtt_used") / 1048576 ))
    done
}

{ echo "name=$NAME model=$MODEL audio=$(basename "$AUDIO") flags=$* dtw=$DTW"
  env | grep -E '^(VK_|GGML_|AMD_VULKAN_ICD|DRI_PRIME|MESA_VK|NODEVICE_SELECT|DISABLE_LAYER_AMD|WHISPER_ARG)' | sort | sed 's/^/env /' || true
  echo "load before: $(cut -d' ' -f1-3 /proc/loadavg)"; date -Is
  echo "memory before start (MB): $(gpumem)"; } > "$OUT/meta.txt"

devices() {
    grep -E "^ggml_vulkan|^ggml_cuda_init|^  Device [0-9]+:|^load_backend|whisper_backend_init_gpu: (found|using)|whisper_model_load: .*total size|^whisper_init_with_params_no_state: (use gpu|gpu_device|flash attn|dtw)" \
        "$OUT/server.log" > "$OUT/devices.txt" || true
}

PID=; MON=; CONTAINER=
trap '[[ -n $MON ]] && kill $MON 2>/dev/null; [[ -n $CONTAINER ]] && docker rm -f $CONTAINER >/dev/null 2>&1; [[ -n $PID ]] && kill $PID 2>/dev/null; wait 2>/dev/null || true' EXIT
if [[ -n $HIP_IMAGE ]]; then
    # docker run stays in the foreground (in the background of this script), so PID is the docker client's: it
    # exits when the server dies. The EXIT trap removes the container.
    CONTAINER=m0_whisper_hip_$PORT
    echo "server: $HIP_IMAGE ($(docker image inspect -f '{{.Id}}' "$HIP_IMAGE")), ROCR_VISIBLE_DEVICES=0" >> "$OUT/meta.txt"
    docker run --rm --name "$CONTAINER" --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=0 \
        -v "$WORK/models:/models:ro" -p "127.0.0.1:$PORT:3000" --entrypoint /app/build/bin/whisper-server "$HIP_IMAGE" \
        --host 0.0.0.0 --port 3000 --model "/models/$MODEL" --no-flash-attn --dtw "$DTW" \
        --vad-model /models/ggml-silero-v6.2.0.bin --print-progress "$@" > "$OUT/server.log" 2>&1 &
    PID=$!
else
    # The login profile's LD_LIBRARY_PATH (/opt/gcc-15/lib64) would swap the system libstdc++ and libgomp: run as a
    # stock system would, like the diarization runners do. env execs the server, so PID is the server's.
    echo "server env: LD_LIBRARY_PATH and LD_PRELOAD removed" >> "$OUT/meta.txt"
    env -u LD_LIBRARY_PATH -u LD_PRELOAD "$SERVER" --host 127.0.0.1 --port "$PORT" --model "$WORK/models/$MODEL" \
        --no-flash-attn --dtw "$DTW" --vad-model "$WORK/models/ggml-silero-v6.2.0.bin" --print-progress "$@" \
        > "$OUT/server.log" 2>&1 &
    PID=$!
fi

healthy=0
for _ in $(seq 1 600); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { healthy=1; break; }
    kill -0 $PID 2>/dev/null || break
    sleep 0.5
done
[[ $healthy == 1 ]] || { echo "server not healthy after load"; tail -20 "$OUT/server.log"; exit 1; }
echo "memory after load (MB): $(gpumem)" >> "$OUT/meta.txt"
devices
# Silent CPU fallback (bad GGML_VK_VISIBLE_DEVICES index, no usable Vulkan device) still answers HTTP 200: stop here
# unless the model went to a Vulkan device. ("no GPU found" is no sign: the VAD context always prints it.)
if [[ $CPU_ONLY == 0 ]] && ! grep -qE 'whisper_model_load: +(Vulkan|ROCm)[0-9]+ total size' "$OUT/server.log"; then
    echo "model not loaded on a GPU device (CPU fallback?); pass -ng for a CPU run"; cat "$OUT/devices.txt"; exit 1
fi

# peak of each counter every 0.2 s while the requests run
( declare -A peak
  while true; do
      for c in /sys/class/drm/card[0-9]; do
          [[ -r $c/device/mem_info_vram_used ]] || continue
          for k in vram gtt; do
              v=$(( $(cat "$c/device/mem_info_${k}_used") / 1048576 )); key="${c##*/}($(basename "$(readlink -f "$c/device")"))_$k"
              (( v > ${peak[$key]:-0} )) && peak[$key]=$v
          done
      done
      { printf 'memory peak during requests (MB):'; for key in "${!peak[@]}"; do printf ' %s=%d' "$key" "${peak[$key]}"; done; echo; } > "$OUT/memory.txt"
      sleep 0.2
  done ) & MON=$!

for run in $(seq 1 "$RUNS"); do
    t0=$(date +%s.%N)
    res=$(LC_ALL=C "$HERE/../2026-12-08_backend_probe/post_whisper.sh" "127.0.0.1:$PORT" "$AUDIO" "$OUT/run$run.json")
    t1=$(date +%s.%N)
    echo "run$run seconds=$(echo "$t1 - $t0" | bc) $res" >> "$OUT/meta.txt"
    # post_whisper.sh exits 0 whatever happened; a crashed server answers http=000
    [[ $res == http=200* ]] && kill -0 $PID 2>/dev/null || { echo "request $run failed: $res"; tail -20 "$OUT/server.log"; exit 1; }
    python3 -I - "$OUT/run$run.json" >> "$OUT/meta.txt" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
words = [w for s in d.get("segments", []) for w in s.get("words", [])]
dtw = sum(1 for w in words if w.get("t_dtw", -1) != -1)
print(f"  language={d.get('language')} segments={len(d.get('segments', []))} words={len(words)} words_with_t_dtw={dtw}")
EOF
done
kill $MON 2>/dev/null; wait $MON 2>/dev/null || true; MON=
echo "load after: $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/meta.txt"
cat "$OUT/memory.txt" >> "$OUT/meta.txt"
devices
cat "$OUT/meta.txt"; cat "$OUT/devices.txt"
