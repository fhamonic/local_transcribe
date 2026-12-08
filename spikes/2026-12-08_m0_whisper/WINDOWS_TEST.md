# Testing on Windows: whisper-server with Vulkan, and NeMo diarization

The Windows cells of Milestone 0 ([PLAN.md](../../PLAN.md), sections 9 and 10): Windows + AMD on the RX 7900 GRE machine's Windows partition, and Windows + NVIDIA on a card of 8 GB or more. On a smaller card, use large-v3-turbo q8_0 (`-Model ggml-large-v3-turbo-q8_0.bin -Dtw large.v3.turbo`, about 1.4 GiB on the AMD card) instead of large-v3 (about 4.7 GiB). Section 6, NeMo diarization, needs no build and can run first. It uses the same server flags as [bench_whisper.sh](bench_whisper.sh) and the same request as [post_whisper.sh](../2026-12-08_backend_probe/post_whisper.sh), so the results compare with the Linux runs. The pass criteria are those of section 9: the run completes, every word has a DTW time, the speed is at least 5× real time (at most 147 s for the 736 s sample), and the word difference against the HIP reference is at most 15%.

Everything below runs in Windows PowerShell (5.1 or 7). Use `curl.exe`, never `curl`: in Windows PowerShell 5.1, `curl` is an alias of `Invoke-WebRequest`.

## 1. Files

| What | Where from | Check |
|---|---|---|
| `whisper-vulkan-win-x64-140136e.zip` | Artifacts of the `whisper-vulkan` run ([whisper-vulkan.yml](../../.github/workflows/whisper-vulkan.yml), in this private repository): run 48085442954 of 2026-12-08, also downloaded to `local/work/ci/48085442954/` on Linux | sha256 printed in the run summary |
| `ggml-large-v3.bin`, 3,095,033,483 bytes | `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin`, or a copy of `local/work/models/` | sha256 `64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2` |
| `ggml-silero-v6.2.0.bin`, 885,098 bytes | `https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin`, or a copy of `local/work/models/` | sha256 `2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987` |
| `sample12.wav` (the 12-minute sample, 16 kHz mono, 736 s) | `local/work/audio/` on Linux, copied over a disk both systems read | same sha256 as `sha256sum` gives on Linux |
| VC++ runtime, only if a DLL is reported missing | `https://aka.ms/vc14/vc_redist.x64.exe` (Microsoft) | |

The sample and the outputs stay on this machine.

```powershell
$M0 = 'C:\m0'          # no spaces in this path: Start-Process below does not quote arguments
New-Item -ItemType Directory -Force "$M0\models", "$M0\audio", "$M0\out" | Out-Null
Expand-Archive "$HOME\Downloads\whisper-vulkan-win-x64-140136e.zip" -DestinationPath $M0
$BIN = "$M0\whisper-vulkan-win-x64-140136e"
Get-ChildItem $BIN | Unblock-File
curl.exe -fL -o "$M0\models\ggml-large-v3.bin" https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin
curl.exe -fL -o "$M0\models\ggml-silero-v6.2.0.bin" https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin
# copy sample12.wav into $M0\audio, then:
Get-FileHash "$M0\models\*.bin", "$M0\audio\sample12.wav" | Format-List Path, Hash
Get-CimInstance Win32_VideoController | Format-List Name, DriverVersion, DriverDate
[Environment]::OSVersion.Version
```

## 2. Start the server

The flags of `bench_whisper.sh`. `--no-flash-attn` stays: DTW timestamps are switched off when flash attention is on, and it is also the workaround for the AMD bugs in section 5.

```powershell
function Start-Whisper([int]$Dev, [string]$Tag, [string]$Model = 'ggml-large-v3.bin', [string]$Dtw = 'large.v3') {
    Get-Process whisper-server -ErrorAction SilentlyContinue | Stop-Process   # a leftover server would answer instead
    $script:OUT = "$M0\out\$Tag"
    New-Item -ItemType Directory -Force $OUT | Out-Null
    $argv = @('--host', '127.0.0.1', '--port', '8080', '--model', "$M0\models\$Model", '--no-flash-attn',
              '--dtw', $Dtw, '--vad-model', "$M0\models\ggml-silero-v6.2.0.bin", '--print-progress', '-dev', "$Dev")
    $script:SRV = Start-Process -FilePath "$BIN\whisper-server.exe" -ArgumentList $argv -PassThru -NoNewWindow `
        -RedirectStandardOutput "$OUT\server.out.log" -RedirectStandardError "$OUT\server.log"
    for ($i = 0; $i -lt 600; $i++) {
        curl.exe -sf -o NUL http://127.0.0.1:8080/health
        if ($LASTEXITCODE -eq 0) { return }
        if ($SRV.HasExited) { throw "server exited during load: see $OUT\server.log" }
        Start-Sleep -Milliseconds 500
    }
    throw 'server not ready after 300 s'
}
# Get-Content, not Select-String -Path: it can read the log while the server still writes it
function Show-Devices { Get-Content "$OUT\server.log" | Select-String -Pattern 'ggml_vulkan:|whisper_backend_init_gpu' | ForEach-Object Line }
```

## 3. Pick the GPU

`-dev N` takes the N-th GPU in ggml's list, integrated GPUs included, and nothing puts the discrete GPU first. So read the list once, then always pass `-dev`.

```powershell
Start-Whisper -Dev 0 -Tag probe
Show-Devices
Stop-Process -Id $SRV.Id
```

- `ggml_vulkan: N = <GPU name> (<driver>) | uma: ...` lists the GPUs at start (uma: 0 is a discrete GPU). Use the N of the RX 7900 GRE as `-dev`.
- Before any request, the last line must be `whisper_backend_init_gpu: using VulkanN backend`. If it says `no GPU found`, or there is no `ggml_vulkan` line at all, the run would be on the CPU: see section 5, and do not time it.
- After the first request a second `whisper_backend_init_gpu: no GPU found` appears. That is the VAD model, which whisper.cpp always runs on the CPU (`use_gpu = false` in `whisper_vad_init_context`); it is expected. Judge the GPU by the lines written before the first request.
- If the `ggml_vulkan: N =` lines are missing (they are debug-level; the source says they print at start, but this was not run), start with `-dev 0`, send one request (section 4), and see in Task Manager which GPU's memory rises.

## 4. Two timed runs

The request of `post_whisper.sh`: the file plus its 17 fields.

```powershell
$Form = @(
    '--form-string', 'language=fr', '--form-string', 'response_format=verbose_json',
    '--form-string', 'beam_size=5', '--form-string', 'temperature=0.0', '--form-string', 'temperature_inc=0.4',
    '--form-string', 'entropy_thold=2.20', '--form-string', 'logprob_thold=-0.8', '--form-string', 'no_speech_thold=0.4',
    '--form-string', 'max_context=0', '--form-string', 'suppress_nst=true', '--form-string', 'split_on_word=true',
    '--form-string', 'vad=true', '--form-string', 'vad_threshold=0.6', '--form-string', 'vad_min_silence_duration_ms=500',
    '--form-string', 'vad_max_speech_duration_s=20', '--form-string', 'vad_speech_pad_ms=400', '--form-string', 'max_len=1')
function Send-Whisper([string]$Run) {
    $r = curl.exe -sS -o "$OUT\$Run.json" -w 'http=%{http_code} seconds=%{time_total}' `
        http://127.0.0.1:8080/inference -F "file=@$M0\audio\sample12.wav" @Form
    "$Run $r bytes=$((Get-Item "$OUT\$Run.json").Length)" | Tee-Object -FilePath "$OUT\times.txt" -Append
}

Start-Whisper -Dev 0 -Tag win-dgpu      # the N found in section 3
Show-Devices | Set-Content "$OUT\devices.txt"
Send-Whisper run1
Send-Whisper run2
Stop-Process -Id $SRV.Id
```

Run 1 may include one-time work on the first use of the GPU; run 2 is the steady state. Close other GPU programs, and leave the machine alone while it runs.

Optional, as a stand-in for small hardware: the same with the integrated GPU (`-Tag win-igpu` and its `-dev`), or large-v3-turbo (`-Model ggml-large-v3-turbo.bin -Dtw large.v3.turbo`; measured on Linux in Milestone 0, PLAN.md section 3.6).

### What to record

- Windows version, Adrenalin version (AMD Software, System tab), and the `Get-CimInstance` output of section 1.
- `devices.txt`: the `ggml_vulkan` lines and the `whisper_backend_init_gpu` lines.
- `times.txt`: http code, seconds and bytes of both runs.
- Whether progress reaches the log during a request. While run 1 is going, in a second PowerShell window, run `Get-Content C:\m0\out\win-dgpu\server.log -Tail 2` a few times over a minute. Note whether `progress =` lines appear as the request goes, or only all at once when it ends. The app reads them from this file to show progress and to detect a hung server; if Windows holds them back, it needs a patched build.
- GPU memory, from Task Manager: in Performance > GPU (the RX 7900 GRE), "Dedicated GPU memory" and "Shared GPU memory" before the start, after the model has loaded, and the highest value seen during the runs. In Details, the "Dedicated GPU memory" column (right-click a column header > Select columns) shows the same per process for `whisper-server.exe`.
- If the server exits or a request fails: the last 30 lines of `server.log` (`Get-Content "$OUT\server.log" -Tail 30`).
- Then copy `$M0\out` to Linux and compare it with the HIP output of the same sample: `python3 spikes/2026-12-08_backend_probe/compare_words.py <HIP run1.json> <out/win-dgpu/run1.json>`.

## 5. Known AMD-on-Windows problems

| Symptom | Cause (source) | Workaround |
|---|---|---|
| The same token repeated, `!` or random text; RDNA1, RDNA2, GCN/Vega | Wrong flash-attention output with AMD's Windows driver: llama.cpp #33118 (RX 5500M, Adrenalin 26.11.2), fixed by llama.cpp #33123, which this build has; an earlier RDNA2 case was fixed by #19921 | Keep `--no-flash-attn` |
| Crash inside `amdvlk64.dll` (RX 9070 XT, RDNA4, Adrenalin 26.5.1) | whisper.cpp #3806, closed as stale with no fix | Keep `--no-flash-attn` |
| Abort on the first request while the GPU pipelines compile (AMD's driver on a card that reports cooperative-matrix support) | Seen on Linux in Milestone 0 with AMD's packaged driver and the Linux build of v1.9.5 + a46fadb, even with `--no-flash-attn` (PLAN.md section 3.6); the Windows driver comes from the same vendor | `$env:GGML_VK_DISABLE_COOPMAT='1'` in the same window before `Start-Whisper`; record one run with it and, if the first crashed, say so |
| Crash at start, before or right after the device lines | An overlay injected into the process: FPS Monitor on an RX 7900 XT, whisper.cpp #2867 | Quit or uninstall overlays (FPS counters, recorders, chat or game overlays). To try whether a Vulkan layer is the cause: `$env:VK_LOADER_DEBUG='layer'` shows the layers that load, and `$env:VK_LOADER_LAYERS_DISABLE='~implicit~'` (loader 1.3.262 or newer) turns them off; set it in the same window before `Start-Whisper`. This does not stop an overlay that injects itself another way. |
| `Invalid queue` at the first request, old driver (AMD 20.x, Vega iGPU) | `vkGetDeviceQueue2` returns nothing on that driver (Vibe patch 0001, not upstream) | Update the driver; otherwise CPU only (`-ng`) |
| Access violation while the model loads | MSVCP140.dll older than 14.40 (Vibe #1438) | This build has `/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR`, which avoids it. If it still happens, install the VC++ runtime of section 1. |
| `no GPU found` at start (before any request), or no `ggml_vulkan` line | `vulkan-1.dll` (installed by the GPU driver) or `ggml-vulkan.dll` missing or not loadable. The load failure is silent and the server runs on the CPU. | Check that `ggml-vulkan.dll` is next to `whisper-server.exe`; reinstall the driver. `DEPENDENTS.txt` in the zip lists every DLL the files need. |
| A missing `VCRUNTIME140.dll`, `MSVCP140.dll` or `VCOMP140.DLL` | VC++ runtime not installed | Install the VC++ runtime of section 1 |

## 6. Diarization with NeMo-Speech.cpp (prebuilt, no build needed)

NeMo-Speech.cpp publishes Windows binaries with Vulkan, so this runs before any `whisper-server` build exists. It also
tries ggml's Vulkan backend, which `whisper-server` uses too, on the Windows driver. Same folders as section 1.

```powershell
curl.exe -fL -o "$M0\nemo.zip" https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/nemo-speech-0.3.1-windows-x86_64-vulkan.zip
(Get-FileHash "$M0\nemo.zip").Hash   # must be 3427C6C73003FBB68FAA6FF1C0A71ADABF22A1814688DA6BDE05ED8A144A91EA
Expand-Archive "$M0\nemo.zip" -DestinationPath "$M0\nemo"
Get-ChildItem -Recurse "$M0\nemo" | Unblock-File
$NEMO = (Get-ChildItem -Recurse "$M0\nemo" -Filter nemo-speech.exe | Select-Object -First 1).FullName
curl.exe -fL -o "$M0\models\Nemotron-3-Diarization.q8_0.gguf" https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/main/Nemotron-3-Diarization.q8_0.gguf
(Get-FileHash "$M0\models\Nemotron-3-Diarization.q8_0.gguf").Hash   # must be 08456D9E22CD9A323C0364D98375F3746D6E68507EBB705CD46438C534C7A3A1
& $NEMO doctor --json | Out-File "$M0\out\nemo_doctor.json"   # lists the devices: vulkan:0, vulkan:1, ...
foreach ($dev in 'vulkan:0', 'cpu') {   # add 'vulkan:1' when doctor lists a second GPU (the integrated one)
    $tag = $dev -replace ':', ''
    $t = Measure-Command { & $NEMO diarize "$M0\audio\sample12.wav" --model "$M0\models\Nemotron-3-Diarization.q8_0.gguf" --device $dev --preset v3-offline --format json -o "$M0\out\nemo_$tag.json" --force *> "$M0\out\nemo_$tag.log" }
    "$dev $([math]::Round($t.TotalSeconds, 1)) s, exit code $LASTEXITCODE" | Tee-Object -Append "$M0\out\nemo_times.txt"
}
```

If a Vulkan run ends without output and with a non-zero exit code on AMD's driver, run it once more after
`$env:GGML_VK_DISABLE_COOPMAT='1'` in the same window (the workaround measured on Linux, section 5), and record both.
To check that the GPU did the work, watch Task Manager's GPU graphs (Performance tab) during the Vulkan run.

Record `nemo_doctor.json` (device names and drivers), `nemo_times.txt`, the JSON outputs and the logs, and copy
`$M0\out` to Linux: the labels are compared with NeMo's run of the same sample on Linux.
