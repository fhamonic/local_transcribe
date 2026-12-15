#!/usr/bin/env bash
# Milestone 0 timed runs, strictly one at a time: whisper-server configurations on the 12-minute sample, then the
# diarization candidates on the tuning and test recordings. Rules: ../2026-12-08_m0_diarization/README.md.
#
#   m0_measure.sh 1     whisper on the dGPU (HIP, RADV, AMD driver), the default environment once, NeMo's two presets
#                       on the tuning set and the preset choice, then every engine on the five shortest test recordings
#   m0_measure.sh 2     the chosen engines on the whole test set (the long recording last, per engine), NeMo on the
#                       iGPU, whisper on the iGPU and on the CPU, NeMo on the CPU for the long recording
#   m0_measure.sh 3     added after the results: speakrs on five tuning recordings at its default threading, with
#                       MATMUL_NUM_THREADS at 8 and 16, and beside a Whisper engine on the GPU
#
# Each run waits for an idle machine: CPU use under GATE_CPU % over 3 s (from /proc/stat; the load average here sits
# near 1.7 from kernel workers in D state that use no CPU) and the dGPU under GATE_GPU % busy. After GATE_MAX s it
# runs anyway and says so. Every start and end goes to <work>/m0_logs/timeline.log, each run's output to
# <work>/m0_logs/<step>.log. Finished runs are skipped, so the script can be started again after a stop.
# Run nothing else on the machine meanwhile.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
WORK=$(python3 -I -c "import json; print(json.load(open('$ROOT/local/config.json'))['work'])")
export WORK SERVER=$WORK/bin/whisper-vulkan/whisper-server
DIAR=$ROOT/docs/spikes/2026-12-08_m0_diarization
B=$ROOT/docs/spikes/2026-12-08_m0_whisper/bench_whisper.sh
PY=$WORK/venv-d/bin/python
R=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json
A=/etc/vulkan/icd.d/amd_icd64.json
LOGS=$WORK/m0_logs; mkdir -p "$LOGS"
TL=$LOGS/timeline.log
GATE_CPU=${GATE_CPU:-10}; GATE_GPU=${GATE_GPU:-20}; GATE_MAX=${GATE_MAX:-900}; MIN_FREE_GB=20
DGPU_PCI=0000:03:00.0
DGPU=; for c in /sys/class/drm/card[0-9]; do [[ $(basename "$(readlink -f "$c/device")") == "$DGPU_PCI" ]] && DGPU=$c/device; done
[[ -n $DGPU ]] || { echo "no card at $DGPU_PCI"; exit 1; }

cpu_busy() {  # percent of all CPUs busy over 3 s; iowait counts as idle
    local a b
    a=($(head -1 /proc/stat)); sleep 3; b=($(head -1 /proc/stat))
    local idle=$(( (b[4] + b[5]) - (a[4] + a[5]) )) total=0 i
    for i in 1 2 3 4 5 6 7 8; do total=$(( total + b[i] - a[i] )); done
    echo $(( total > 0 ? 100 * (total - idle) / total : 0 ))
}
gpu_busy() {  # mean of 10 samples over 2 s
    local s=0 i
    for i in $(seq 1 10); do s=$(( s + $(cat "$DGPU/gpu_busy_percent") )); sleep 0.2; done
    echo $(( s / 10 ))
}
vram() { echo $(( $(cat "$DGPU/mem_info_vram_used") / 1048576 )); }

gate() {  # $1 = step; waits for an idle machine, then logs the start
    local free c g waited=0 note=""
    free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    if (( free < MIN_FREE_GB )); then echo "$(date -Is) STOP $1: / has ${free} GB free" | tee -a "$TL"; exit 2; fi
    if docker ps --format '{{.Names}}' | grep -q '^m0_'; then
        echo "$(date -Is) STOP $1: an m0_ container is still running" | tee -a "$TL"; exit 2
    fi
    while true; do
        c=$(cpu_busy); g=$(gpu_busy)
        (( c < GATE_CPU && g < GATE_GPU )) && break
        if (( waited >= GATE_MAX )); then note=" GATE-TIMEOUT"; break; fi
        sleep 10; waited=$(( waited + 15 ))
    done
    echo "$(date -Is) start $1 cpu=${c}% gpu=${g}% vram=$(vram)MB load=$(cut -d' ' -f1 /proc/loadavg) waited=${waited}s$note" >> "$TL"
}
finish() { echo "$(date -Is) end $1 rc=$2" >> "$TL"; }

# whisper NAME MODEL [server flags...], with the environment given before the call
whisper() {
    local name=$1
    if grep -q '^load after:' "$WORK/whisper/$name/meta.txt" 2>/dev/null; then echo "skip $name (done)"; return 0; fi
    gate "whisper/$name"
    "$B" "$@" > "$LOGS/whisper_$name.log" 2>&1
    local rc=$?; finish "whisper/$name" $rc; echo "whisper $name rc=$rc"
}

# diar ENGINE KEY command...: one recording per process, so each one gets its own gate and log line
diar() {
    local engine=$1 key=$2; shift 2
    if [[ -e $WORK/runs/$engine/$key.json || -e $WORK/runs/$engine/$key.failed.json ]]; then return 0; fi
    gate "$engine/$key"
    (cd "$DIAR" && "$@" --keys "$key") >> "$LOGS/$engine.log" 2>&1
    local rc=$?; finish "$engine/$key" $rc
    if [[ $rc != 0 && ! -e $WORK/runs/$engine/$key.json && ! -e $WORK/runs/$engine/$key.failed.json ]]; then
        # an out-of-memory kill by the systemd scope leaves no record: write one, so the key is not run again
        printf '{"engine": "%s", "key": "%s", "error": "runner exited with code %s and wrote no output (137: killed, e.g. by the memory cap)"}\n' \
            "$engine" "$key" "$rc" > "$WORK/runs/$engine/$key.failed.json"
    fi
    echo "$engine $key rc=$rc"
}

nemo_choice() {  # sets PRE (v3 or v3off) and PRESET (extra runner flags) from the recorded choice
    local e; e=$(cat "$LOGS/nemo_choice.txt" 2>/dev/null) || { echo "no NeMo preset chosen yet"; exit 1; }
    case $e in
        nemo_v3_vulkan) PRE=v3; PRESET=() ;;
        nemo_v3off_vulkan) PRE=v3off; PRESET=(--preset v3-offline) ;;
        *) echo "unexpected choice $e"; exit 1 ;;
    esac
}

keys() {  # keys of a set, shortest first
    python3 -I -c "
import json; s = json.load(open('$ROOT/local/m0_sets.json'))['$1']
print(' '.join(r['key'] for r in sorted(s, key=lambda r: r['minutes'])))"
}

SHORT5="R06 R13 R14 R07 R19"
ROUTE_D=(env -u LD_LIBRARY_PATH "$PY" -W ignore run_route_d.py --set test)
SPEAKRS=(python3 run_speakrs.py --engine-name speakrs_cpu --skip-overlap)

{ echo "$(date -Is) phase $1 begins: $(uname -r), governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)," \
       "mesa-vulkan-drivers $(dpkg-query -W -f '${Version}' mesa-vulkan-drivers 2>/dev/null | head -c 40)," \
       "vulkan-amdgpu-pro $(dpkg-query -W -f '${Version}' vulkan-amdgpu-pro 2>/dev/null | head -c 40)," \
       "gates cpu<${GATE_CPU}% gpu<${GATE_GPU}% max ${GATE_MAX}s"; } >> "$TL"

case ${1:-} in
1)
    for m in large-v3:ggml-large-v3.bin turbo:ggml-large-v3-turbo.bin turbo-q8:ggml-large-v3-turbo-q8_0.bin; do
        HIP_IMAGE=amd_whisper:latest whisper "hip_${m%%:*}" "${m#*:}"
    done
    for m in large-v3:ggml-large-v3.bin turbo:ggml-large-v3-turbo.bin turbo-q8:ggml-large-v3-turbo-q8_0.bin; do
        VK_ICD_FILENAMES=$R GGML_VK_VISIBLE_DEVICES=0 whisper "vk_radv_dgpu_${m%%:*}" "${m#*:}"
    done
    for m in large-v3:ggml-large-v3.bin turbo:ggml-large-v3-turbo.bin turbo-q8:ggml-large-v3-turbo-q8_0.bin; do
        VK_ICD_FILENAMES=$A GGML_VK_VISIBLE_DEVICES=0 GGML_VK_DISABLE_COOPMAT=1 whisper "vk_amd_dgpu_${m%%:*}" "${m#*:}"
    done
    # no variable set: expected to abort on the first request (AMD driver, coopmat shader); recorded, not fatal
    RUNS=1 whisper vk_default_large-v3 ggml-large-v3.bin

    for k in $(keys tune); do diar nemo_v3_vulkan "$k" python3 run_nemo.py --set tune --engine-name nemo_v3_vulkan --device vulkan:0 --icd radv; done
    for k in $(keys tune); do diar nemo_v3off_vulkan "$k" python3 run_nemo.py --set tune --engine-name nemo_v3off_vulkan --device vulkan:0 --icd radv --preset v3-offline; done
    (cd "$DIAR" && python3 score.py --set tune nemo_v3_vulkan nemo_v3off_vulkan) > "$LOGS/score_nemo_tune.txt" 2>&1
    if [[ ! -s $LOGS/nemo_choice.txt ]]; then
        (cd "$DIAR" && python3 pick_nemo_preset.py nemo_v3_vulkan nemo_v3off_vulkan) > "$LOGS/nemo_choice.txt" 2>> "$LOGS/score_nemo_tune.txt" \
            || { echo "preset choice failed"; rm -f "$LOGS/nemo_choice.txt"; exit 1; }
    fi
    nemo_choice
    echo "$(date -Is) NeMo preset chosen on the tuning set: $(cat "$LOGS/nemo_choice.txt")" >> "$TL"

    for k in $SHORT5; do diar "nemo_${PRE}_vulkan" "$k" python3 run_nemo.py --engine-name "nemo_${PRE}_vulkan" --device vulkan:0 --icd radv "${PRESET[@]}"; done
    for k in $SHORT5; do diar route_d_cpu "$k" "${ROUTE_D[@]}"; done
    for k in $SHORT5; do diar speakrs_cpu "$k" "${SPEAKRS[@]}"; done
    for k in $SHORT5; do diar "nemo_${PRE}_cpu" "$k" python3 run_nemo.py --engine-name "nemo_${PRE}_cpu" --device cpu "${PRESET[@]}"; done
    for k in $SHORT5; do diar "nemo_${PRE}_vulkan_amdvlk" "$k" python3 run_nemo.py --engine-name "nemo_${PRE}_vulkan_amdvlk" --device vulkan:0 --icd amdvlk --env GGML_VK_DISABLE_COOPMAT=1 "${PRESET[@]}"; done
    (cd "$DIAR" && python3 score.py "nemo_${PRE}_vulkan" route_d_cpu speakrs_cpu "nemo_${PRE}_cpu" "nemo_${PRE}_vulkan_amdvlk") > "$LOGS/score_phase1.txt" 2>&1
    ;;
2)
    nemo_choice
    ALL=$(keys test); REST=$(echo "$ALL" | tr ' ' '\n' | grep -v '^R05$' | tr '\n' ' ')
    for k in $REST R05; do diar "nemo_${PRE}_vulkan" "$k" python3 run_nemo.py --engine-name "nemo_${PRE}_vulkan" --device vulkan:0 --icd radv "${PRESET[@]}"; done
    for k in $REST; do diar route_d_cpu "$k" "${ROUTE_D[@]}"; done
    # route D has no memory guard of its own: run the long recording in a capped scope
    diar route_d_cpu R05 systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 -- "${ROUTE_D[@]}"
    for k in $REST R05; do diar speakrs_cpu "$k" "${SPEAKRS[@]}"; done
    for k in $REST; do diar "nemo_${PRE}_cpu" "$k" python3 run_nemo.py --engine-name "nemo_${PRE}_cpu" --device cpu "${PRESET[@]}"; done
    for k in $SHORT5; do diar "nemo_${PRE}_igpu" "$k" python3 run_nemo.py --engine-name "nemo_${PRE}_igpu" --device vulkan:1 --icd radv "${PRESET[@]}"; done
    (cd "$DIAR" && python3 score.py "nemo_${PRE}_vulkan" route_d_cpu speakrs_cpu "nemo_${PRE}_cpu" "nemo_${PRE}_vulkan_amdvlk" "nemo_${PRE}_igpu") > "$LOGS/score_phase2.txt" 2>&1

    for m in turbo-q8:ggml-large-v3-turbo-q8_0.bin turbo:ggml-large-v3-turbo.bin; do
        VK_ICD_FILENAMES=$R GGML_VK_VISIBLE_DEVICES=1 whisper "vk_radv_igpu_${m%%:*}" "${m#*:}"
    done
    RUNS=1 VK_ICD_FILENAMES=$R GGML_VK_VISIBLE_DEVICES=1 whisper vk_radv_igpu_large-v3 ggml-large-v3.bin
    for m in turbo-q8:ggml-large-v3-turbo-q8_0.bin turbo:ggml-large-v3-turbo.bin large-v3:ggml-large-v3.bin; do
        RUNS=1 whisper "cpu_${m%%:*}" "${m#*:}" -ng -t 8
    done
    diar "nemo_${PRE}_cpu" R05 python3 run_nemo.py --engine-name "nemo_${PRE}_cpu" --device cpu "${PRESET[@]}"
    (cd "$DIAR" && python3 score.py "nemo_${PRE}_vulkan" route_d_cpu speakrs_cpu "nemo_${PRE}_cpu" "nemo_${PRE}_vulkan_amdvlk" "nemo_${PRE}_igpu") > "$LOGS/score_phase2.txt" 2>&1
    ;;
3)
    # speakrs probes, on tuning recordings only: its default threading; matrixmultiply's MATMUL_NUM_THREADS at 8 and
    # 16 (the binary also names SPEAKRS_AHC_THREADS, tried by hand afterwards); and beside a Whisper engine on the GPU
    TS=(python3 run_speakrs.py --set tune --skip-overlap)
    for k in T08 T11 T12 T16 T17; do diar speakrs_tune "$k" "${TS[@]}" --engine-name speakrs_tune; done
    for t in 8 16; do
        for k in T08 T11; do diar "speakrs_tune_t$t" "$k" "${TS[@]}" --engine-name "speakrs_tune_t$t" --env "MATMUL_NUM_THREADS=$t"; done
    done
    e=speakrs_tune_beside; w=vk_radv_dgpu_turbo_beside_speakrs
    if [[ ! -e $WORK/runs/$e/T16.json ]]; then
        gate "$e/T16+whisper/$w"
        RUNS=8 VK_ICD_FILENAMES=$R GGML_VK_VISIBLE_DEVICES=0 "$B" "$w" ggml-large-v3-turbo.bin > "$LOGS/whisper_$w.log" 2>&1 &
        wpid=$!
        # speakrs starts once the model is loaded, so the two overlap; the last requests run alone, for contrast
        until grep -q '^memory after load' "$WORK/whisper/$w/meta.txt" 2>/dev/null || ! kill -0 $wpid 2>/dev/null; do sleep 1; done
        echo "$(date -Is) speakrs starts beside whisper" >> "$TL"
        (cd "$DIAR" && "${TS[@]}" --engine-name "$e" --keys T16) >> "$LOGS/$e.log" 2>&1; rc=$?
        echo "$(date -Is) speakrs ends beside whisper rc=$rc" >> "$TL"
        wait $wpid; finish "$e/T16+whisper/$w" "$rc/$?"
    fi
    (cd "$DIAR" && python3 score.py --set tune speakrs_tune speakrs_tune_t8 speakrs_tune_t16 speakrs_tune_beside) > "$LOGS/score_phase3.txt" 2>&1
    ;;
*) echo "usage: m0_measure.sh 1|2|3"; exit 1 ;;
esac
echo "$(date -Is) phase $1 ends" >> "$TL"
