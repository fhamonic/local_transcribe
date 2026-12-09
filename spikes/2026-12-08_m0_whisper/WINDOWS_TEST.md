# Testing on Windows: whisper-server with Vulkan, and NeMo diarization

The Windows cells of Milestone 0 ([PLAN.md](../../PLAN.md), sections 9 and 10): Windows + AMD on the RX 7900 GRE machine's Windows partition, and Windows + NVIDIA on a card of 8 GB or more. On a smaller card, use large-v3-turbo q8_0 (`-Model ggml-large-v3-turbo-q8_0.bin -Dtw large.v3.turbo`, about 1.4 GiB on the AMD card) instead of large-v3 (about 4.7 GiB). Section 6, NeMo diarization, needs no build and can run first. Section 7, optional, runs the app's own core after the others. Sections 2 to 4 use the same server flags as [bench_whisper.sh](bench_whisper.sh) and the same request as [post_whisper.sh](../2026-12-08_backend_probe/post_whisper.sh), so the results compare with the Linux runs. The pass criteria are those of section 9: the run completes, every word has a DTW time, the speed is at least 5× real time (at most 147 s for the 736 s sample), and the word difference against the HIP reference is at most 15%.

Everything below runs in Windows PowerShell (5.1 or 7). Use `curl.exe`, never `curl`: in Windows PowerShell 5.1, `curl` is an alias of `Invoke-WebRequest`.

Sections 1 to 6 share variables and functions: run them in one window. In another window, first set `$M0`, `$SHARE` and `$BIN` again (section 1) and paste the definitions of sections 2 and 4 that the step uses.

Windows PowerShell 5.1 writes the files of `Tee-Object`, `Out-File`, `>` and `*>` in UTF-16, and those of `Set-Content` and `Add-Content` in the ANSI code page; PowerShell 7 writes UTF-8. On Linux, `find results/out -type f -exec file {} + | grep UTF-16` lists the UTF-16 files, and `iconv -f UTF-16 -t UTF-8 <file>` converts one.

## 1. Files

The files come first from the folder `local_transcribe_windows` on the disk both systems read (exFAT; Windows gives it a drive letter). They are copied to `C:\m0`: the models must load from the local disk, not from exFAT at each start. Downloading is the fallback for a file the shared folder lacks.

| File (same relative path in the shared folder and in `C:\m0`) | Fallback | Check |
|---|---|---|
| `whisper-vulkan-win-x64-140136e.zip`, 17,739,222 bytes | Artifacts of run 48129257156 of `whisper-vulkan` ([whisper-vulkan.yml](../../.github/workflows/whisper-vulkan.yml), in this private repository), also in `local/work/ci/48129257156/` on Linux. Not run 48085442954: its zip has the same name but lacks the runtime DLLs. | sha256 `0e3909acccf423b8ceafc741f52815ff70c0d82e63b9ff27d0986aee498d304d`, also in the run summary |
| `models\ggml-large-v3.bin`, 3,095,033,483 bytes | `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin` | sha256 `64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2` |
| `models\ggml-large-v3-turbo-q8_0.bin`, 874,188,075 bytes (smaller cards, section 7) | `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin` | sha256 `317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1` |
| `models\ggml-silero-v6.2.0.bin`, 885,098 bytes | `https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin` | sha256 `2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987` |
| `models\Nemotron-3-Diarization.q8_0.gguf` (section 6) | section 6 | section 6 |
| `audio\sample12.wav` (the 12-minute sample, 16 kHz mono, 736 s) | none: only on the shared disk | `SHA256SUMS.txt` |
| `nemo-speech-0.3.1-windows-x86_64-vulkan.zip` (section 6) | section 6 | section 6 |
| `core-m1.zip`: the `core\` folder of branch `m1` (section 7) | section 7 | `SHA256SUMS.txt` |

`SHA256SUMS.txt` in the shared folder holds the sha256 of each file above, in `sha256sum` format. `results\` there receives `C:\m0\out` at the end.

The zip now carries the VC++ and OpenMP runtimes: `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` and `vcomp140.dll`, version 14.52 (`VC_RUNTIME.txt`). Do not install the VC++ redistributable. A missing-DLL error now means the zip is broken: record the message, the file list below, and the zip's line of `hashes.txt`.

The sample and the outputs stay on this machine and the shared disk.

```powershell
$M0 = 'C:\m0'          # no spaces in this path: Start-Process below does not quote arguments
$SHARE = 'E:\local_transcribe_windows'   # the folder on the disk both systems read: adjust the drive letter
New-Item -ItemType Directory -Force "$M0\models", "$M0\audio", "$M0\out" | Out-Null
Copy-Item "$SHARE\SHA256SUMS.txt" $M0   # the check below reads this copy
$SUMS = Get-Content "$M0\SHA256SUMS.txt" | Where-Object { $_ -match '^[0-9a-fA-F]{64} [ *]' }
foreach ($line in $SUMS) {   # each file to the same relative path under C:\m0
    $rel = $line.Substring(66) -replace '/', '\'
    if (-not (Test-Path "$SHARE\$rel")) { "not in the shared folder: $rel"; continue }
    "copying $rel"
    New-Item -ItemType Directory -Force (Split-Path "$M0\$rel") | Out-Null
    Copy-Item "$SHARE\$rel" "$M0\$rel"
}
```

Fallback, only for a file reported as not in the shared folder (the zip: download it from the run's page first):

```powershell
curl.exe -fL -o "$M0\models\ggml-large-v3.bin" https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin
curl.exe -fL -o "$M0\models\ggml-large-v3-turbo-q8_0.bin" https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin
curl.exe -fL -o "$M0\models\ggml-silero-v6.2.0.bin" https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin
Move-Item "$HOME\Downloads\whisper-vulkan-win-x64-140136e.zip" $M0
```

Check the copies in `C:\m0`, not the shared files:

```powershell
$SUMS = @(Get-Content "$M0\SHA256SUMS.txt" | Where-Object { $_ -match '^[0-9a-fA-F]{64} [ *]' })
$SUMS | ForEach-Object {
    $want, $rel = $_.Substring(0, 64), ($_.Substring(66) -replace '/', '\')
    $got = if (Test-Path "$M0\$rel") { (Get-FileHash "$M0\$rel").Hash } else { 'missing' }
    # -eq ignores case: Get-FileHash gives upper case, SHA256SUMS.txt lower case
    '{0,-7} {1}' -f $(if ($got -eq $want) { 'OK' } elseif ($got -eq 'missing') { 'MISSING' } else { 'WRONG' }), $rel
} | Tee-Object "$M0\out\hashes.txt"
```

Expected: `OK` on every line. Without the shared folder there is no `SHA256SUMS.txt`: compare `Get-FileHash "$M0\models\*.bin", "$M0\*.zip" | Format-List Path, Hash` with the table.

```powershell
$BIN = "$M0\whisper-vulkan-win-x64-140136e"
Remove-Item $BIN -Recurse -Force -ErrorAction SilentlyContinue   # an earlier unpack of the old zip must not leave files behind
Expand-Archive "$M0\whisper-vulkan-win-x64-140136e.zip" -DestinationPath $M0
Get-ChildItem $BIN | Unblock-File
Get-ChildItem $BIN -Name
Select-String -Path "$BIN\BUILD_INFO.txt" -Pattern 'run \d+'
Get-CimInstance Win32_VideoController | Format-List Name, DriverVersion, DriverDate
[Environment]::OSVersion.Version
```

Expected: 22 files: `whisper-server.exe`, `whisper.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-vulkan.dll`, nine `ggml-cpu-*.dll`, the four runtime DLLs, `LICENSE`, `VC_RUNTIME.txt`, `BUILD_INFO.txt` and `DEPENDENTS.txt`. There is no `whisper-cli.exe`. The `BUILD_INFO.txt` line says `run 48129257156`; another run number means the old zip.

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
- Whether progress reaches the log during a request. While run 1 is going, in a second PowerShell window, run `Get-Content C:\m0\out\win-dgpu\server.log -Tail 2` a few times over a minute. Note whether `progress =` lines appear as the request goes, only all at once when it ends, or never. The app reads them from this file to show progress and to detect a hung server; if Windows holds them back, it needs a patched build. Answered on 2026-12-08: they reach the log as the request goes (the logs of the interrupted runs of section 7 end mid-run on a complete line).
- GPU memory, from Task Manager: in Performance > GPU (the RX 7900 GRE), "Dedicated GPU memory" and "Shared GPU memory" before the start, after the model has loaded, and the highest value seen during the runs. In Details, the "Dedicated GPU memory" column (right-click a column header > Select columns) shows the same per process for `whisper-server.exe`.
- If the server exits or a request fails: the last 30 lines of `server.log` (`Get-Content "$OUT\server.log" -Tail 30`).
- Then copy `$M0\out` to the shared folder: `New-Item -ItemType Directory -Force "$SHARE\results" | Out-Null; Copy-Item "$M0\out" "$SHARE\results" -Recurse -Force` puts it in `results\out` (without `results`, the first copy would become `results` itself). On Linux, compare it with the HIP output of the same sample: `python3 spikes/2026-12-08_backend_probe/compare_words.py <HIP run1.json> <out/win-dgpu/run1.json>`.

## 5. Known AMD-on-Windows problems

| Symptom | Cause (source) | Workaround |
|---|---|---|
| The same token repeated, `!` or random text; RDNA1, RDNA2, GCN/Vega | Wrong flash-attention output with AMD's Windows driver: llama.cpp #33118 (RX 5500M, Adrenalin 26.11.2), fixed by llama.cpp #33123, which this build has; an earlier RDNA2 case was fixed by #19921 | Keep `--no-flash-attn` |
| Crash inside `amdvlk64.dll` (RX 9070 XT, RDNA4, Adrenalin 26.5.1) | whisper.cpp #3806, closed as stale with no fix | Keep `--no-flash-attn` |
| Abort on the first request while the GPU pipelines compile (AMD's driver on a card that reports cooperative-matrix support) | Seen on Linux in Milestone 0 with AMD's packaged driver and the Linux build of v1.9.5 + a46fadb, even with `--no-flash-attn` (PLAN.md section 3.6). Not seen on Windows on 2026-12-08: the RX 7900 GRE (`matrix cores: KHR_coopmat_m1`) ran section 4 without the variable, faster than with it | `$env:GGML_VK_DISABLE_COOPMAT='1'` in the same window before `Start-Whisper`; record one run with it and, if the first crashed, say so |
| Crash at start, before or right after the device lines | An overlay injected into the process: FPS Monitor on an RX 7900 XT, whisper.cpp #2867 | Quit or uninstall overlays (FPS counters, recorders, chat or game overlays). To try whether a Vulkan layer is the cause: `$env:VK_LOADER_DEBUG='layer'` shows the layers that load, and `$env:VK_LOADER_LAYERS_DISABLE='~implicit~'` (loader 1.3.262 or newer) turns them off; set it in the same window before `Start-Whisper`. This does not stop an overlay that injects itself another way. |
| `Invalid queue` at the first request, old driver (AMD 20.x, Vega iGPU) | `vkGetDeviceQueue2` returns nothing on that driver (Vibe patch 0001, not upstream) | Update the driver; otherwise CPU only (`-ng`) |
| Access violation while the model loads | MSVCP140.dll older than 14.40 (Vibe #1438) | This build has `/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR`, which avoids it, and ships its own `msvcp140.dll` 14.52 next to `whisper-server.exe`. If it still happens, record it with the last 30 lines of `server.log`. |
| `no GPU found` at start (before any request), or no `ggml_vulkan` line | `vulkan-1.dll` (installed by the GPU driver) or `ggml-vulkan.dll` missing or not loadable. The load failure is silent and the server runs on the CPU. | Check that `ggml-vulkan.dll` is next to `whisper-server.exe`; reinstall the driver. `DEPENDENTS.txt` in the zip lists every DLL the files need. |
| A missing `VCRUNTIME140.dll`, `MSVCP140.dll`, `VCOMP140.DLL` or other DLL | The zip is broken: these runtimes ship in it (section 1) | Do not install the VC++ redistributable, which would hide the fault. Record the message, `Get-ChildItem $BIN -Name` and the zip's line of `hashes.txt`. |

## 6. Diarization with NeMo-Speech.cpp (prebuilt, no build needed)

NeMo-Speech.cpp publishes Windows binaries with Vulkan, so this runs before any `whisper-server` build exists. It also
tries ggml's Vulkan backend, which `whisper-server` uses too, on the Windows driver. Same folders as section 1.

```powershell
$NZ = "$M0\nemo-speech-0.3.1-windows-x86_64-vulkan.zip"   # copied in section 1; downloaded only if missing
if (-not (Test-Path $NZ)) { curl.exe -fL -o $NZ https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/nemo-speech-0.3.1-windows-x86_64-vulkan.zip }
(Get-FileHash $NZ).Hash   # must be 3427C6C73003FBB68FAA6FF1C0A71ADABF22A1814688DA6BDE05ED8A144A91EA
Remove-Item "$M0\nemo" -Recurse -Force -ErrorAction SilentlyContinue   # Expand-Archive refuses files already there
Expand-Archive $NZ -DestinationPath "$M0\nemo"
Get-ChildItem -Recurse "$M0\nemo" | Unblock-File
$NEMO = (Get-ChildItem -Recurse "$M0\nemo" -Filter nemo-speech.exe | Select-Object -First 1).FullName
$NM = "$M0\models\Nemotron-3-Diarization.q8_0.gguf"   # copied in section 1; downloaded only if missing
if (-not (Test-Path $NM)) { curl.exe -fL -o $NM https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/main/Nemotron-3-Diarization.q8_0.gguf }
(Get-FileHash $NM).Hash   # must be 08456D9E22CD9A323C0364D98375F3746D6E68507EBB705CD46438C534C7A3A1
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
`$M0\out` to the shared folder as in section 4: the labels are compared with NeMo's run of the same sample on Linux.

## 7. The app's core on Windows (optional)

After sections 2 to 6. This runs the Python core in `core/` (branch `m1`) on Windows: the job object that ends `whisper-server` with the core, the error mode that keeps DLL and crash dialogs away, the `msvcrt` file locks, the `.exe` lookup, and the server started in the models folder with bare file names. It first ran on 2026-12-08, at commit 8fb608f (PLAN.md section 9, M1). Since then the core tries AMD's cooperative-matrix shaders on first on Windows, and the checks that showed their result only in the console save it to a file. To keep the first session's results apart, start a new session, before section 1's copy, with `Rename-Item C:\m0\out out-2026-12-08`; then section 1 copies the new `core-m1.zip`, and step 2 below replaces `C:\m0\core` with it (`core_commit.txt` names the commit).

Open a new PowerShell window for this section, so that nothing set in sections 2 to 6 (`GGML_VK_DISABLE_COOPMAT`, `VK_LOADER_*`) carries over. Do not click inside a window while the core runs: in the classic console a click starts a selection, which pauses the program until Esc.

**1. Python 3.12.**

```powershell
winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
```

Expected: Python 3.12.10, the last 3.12 with a Windows installer. Without winget, run `https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe` with its default options, which include the `py` launcher. Then open a new PowerShell window: it sees the new PATH. Never run `Activate.ps1`: the default execution policy blocks it, and nothing below needs it.

**2. The venv, the core and ffmpeg.** ffmpeg is BtbN's LGPL build ([FFmpeg-Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds), formerly `BtbN/FFmpeg-Builds`). Its `latest` release is rebuilt daily, so the zip is checked against the `checksums.sha256` of the same release, not against a fixed hash.

```powershell
$M0 = 'C:\m0'
Set-Location $M0   # not inside C:\m0\core, which the next lines replace
py -3.12 --version
py -3.12 -m venv "$M0\venv"
if (Test-Path "$M0\core-m1.zip") {
    Remove-Item "$M0\core" -Recurse -Force -ErrorAction SilentlyContinue   # a core unpacked earlier must not leave files behind
    Expand-Archive "$M0\core-m1.zip" -DestinationPath $M0   # gives C:\m0\core with src\, tests\ and pyproject.toml
    $z = [IO.File]::ReadAllBytes("$M0\core-m1.zip")   # git archive ends the zip with the commit id, as its comment
    [Text.Encoding]::ASCII.GetString($z, $z.Length - 40, 40) | Tee-Object "$M0\out\core_commit.txt"
}
& "$M0\venv\Scripts\python.exe" -m pip install -e "$M0\core[test]"
$FF = 'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest'
curl.exe -fL -o "$M0\ffmpeg-lgpl.zip" "$FF/ffmpeg-master-latest-win64-lgpl.zip"
curl.exe -fL -o "$M0\ffmpeg-checksums.sha256" "$FF/checksums.sha256"
$want = (Select-String -Path "$M0\ffmpeg-checksums.sha256" -Pattern ' ffmpeg-master-latest-win64-lgpl\.zip$').Line.Split(' ')[0]
if ((Get-FileHash "$M0\ffmpeg-lgpl.zip").Hash -eq $want) {
    Remove-Item "$M0\ffmpeg" -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive "$M0\ffmpeg-lgpl.zip" -DestinationPath "$M0\ffmpeg"
} else { 'MISMATCH: download both files again' }
```

Expected: `Python 3.12.10`, the core's 40-character commit id, a `Successfully installed` line from pip, and no `MISMATCH` line. A mismatch can come from a daily rebuild landing between the two downloads. If `py` is not found, use `& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"` in its place: winget's per-user install puts Python there. Without the shared `core-m1.zip`: on this repository's GitHub page, pick branch `m1`, then Code > Download ZIP; unpack it, move its `core` folder to `C:\m0\core`, and read the commit id from the downloaded zip with the two `$z` lines.

**3. The variables.** Paste this block in every new window of this section.

```powershell
$M0 = 'C:\m0'
$BIN = "$M0\whisper-vulkan-win-x64-140136e"
$PY = "$M0\venv\Scripts\python.exe"
$LT = "$M0\venv\Scripts\local-transcribe.exe"
$env:LT_WHISPER_SERVER = "$BIN\whisper-server.exe"   # with .exe: the engine tests check this exact file
$env:LT_MODELS_DIR = "$M0\models"
$env:LT_DATA_DIR = "$M0\data"   # instead of %LOCALAPPDATA%\local-transcribe
$env:LT_FFMPEG_DIR = (Get-ChildItem "$M0\ffmpeg" -Recurse -Filter ffmpeg.exe | Select-Object -First 1).DirectoryName
& "$env:LT_FFMPEG_DIR\ffmpeg.exe" -version | Select-Object -First 1
Set-Location "$M0\core"   # pytest reads pyproject.toml here: the test folder and the engine marker
```

Expected: a line starting `ffmpeg version`. How the settings combine: `--whisper-server` wins over `LT_WHISPER_SERVER`, and `--models-dir` over `LT_MODELS_DIR`. With neither the option nor the variable, the core looks in `LT_DATA_DIR`, under `engines\whisper\` and `models\`. A server path given by the option or the variable that is not a file is an error; the core does not look elsewhere. A models folder that does not exist is created, and the model downloaded into it. `LT_FFMPEG_DIR` is the folder holding `ffmpeg.exe` and `ffprobe.exe` (the build's `bin`); without it, or without them in it, the core takes them from the PATH.

**4. Unit tests.**

```powershell
Set-Location "$M0\core"
& $PY -m pytest -q -rs -m "not engine" -p no:cacheprovider --continue-on-collection-errors | Tee-Object "$M0\out\core_unit.txt"
```

Expected, predicted from the Linux collection: with the core of branch `m2`, `164 passed, 127 skipped, 7 deselected` (on Linux all 292 pass); with that of branch `m1`, `140 passed, 56 skipped, 7 deselected` (on Linux all 197 pass). The skipped tests start a stand-in server through its `#!` line, send POSIX signals or need a disk that tells case apart, so they test nothing here: a skip is not a pass. `-rs` lists their reasons, which must be only these: `the fake server is started through its shebang`, `the stand-in server is a script run by its shebang`, `no SIGHUP`, `POSIX signals, and the fake's shebang`, `stand-in engines are shell scripts`, `PR_SET_PDEATHSIG is Linux's`, `the disk ignores case: the other spelling is the same file`. A skip naming ffmpeg means step 3 did not find it. An `ERROR collecting` line names a test file that does not import on Windows; the other files still run. A failure or an error is a result: keep the file.

**5. Engine tests.** They load `ggml-large-v3-turbo-q8_0.bin` and `ggml-silero-v6.2.0.bin` from `LT_MODELS_DIR` and take a few minutes. `--basetemp` keeps each test's folder, with its `whisper-server.log`, in `C:\m0\out\core_engine_tmp`; pytest empties that folder at each run.

```powershell
Set-Location "$M0\core"
$env:LT_REQUIRE_ENGINE = '1'   # a missing server, model or ffmpeg fails instead of skipping
& $PY -m pytest -q -rs -m engine -p no:cacheprovider --continue-on-collection-errors --basetemp "$M0\out\core_engine_tmp" | Tee-Object "$M0\out\core_engine.txt"
Remove-Item Env:LT_REQUIRE_ENGINE
```

Expected: `7 passed` and the other tests deselected, as on Linux. `test_amd_driver_with_matrix_cores_is_tried_with_them_on_then_off` runs the RX 7900 GRE's two attempts, cooperative matrices on, then off, and transcribes the JFK clip with the first one the warm-up accepts; it skips if the card reports no matrix cores. Its folder in `core_engine_tmp` shows which ran: `attempt0` alone means they worked on; an `attempt1` folder means they failed on and the card ran with them off. On 2026-12-08 the earlier version of this test sent only the warm-up, which passed with them on; a transcription with them on and this model (`large-v3-turbo-q8_0`) has not run on Windows yet. A failure in that transcription (a `ConnectionError`, say) would mean the warm-up let through an attempt that crashed later: a finding. On Linux, AMD's packaged driver aborts with them on during the warm-up, so outside Windows the core tries them off only. Two tests may fail here for a reason that is a result, not a broken core:
- `test_a_port_taken_while_the_model_loads_is_not_blamed_on_the_device` and `test_another_program_answering_on_the_port_is_not_taken_for_the_engine` hand the server a port another socket holds. Its HTTP library sets `SO_REUSEADDR`, which on Windows can let it share the port instead of failing to bind. Both passed on 2026-12-08 on the RX 7900 GRE machine.

These tests start `whisper-server` without the error mode the app sets (only the command line sets it, in the last test). So Windows may show a dialog saying `whisper-server.exe` stopped working, most likely during the AMD test, and the test then probably waits until it is closed (untested). Close it and note which test ran. Such a dialog says nothing about the app.

**6. Devices.**

```powershell
cmd /c "$LT devices 2>&1" | Tee-Object "$M0\out\core_devices.txt"   # cmd adds the messages on stderr to the file
cmd /c "$BIN\whisper-server.exe --help 2>&1" | Select-String 'ggml_vulkan: \d' | ForEach-Object Line | Tee-Object "$M0\out\core_vulkan_lines.txt"
```

Expected: one `gpu:N` line per GPU, discrete first, such as `gpu:0  <name> (AMD proprietary driver), discrete, tried with cooperative matrices on, then off if that fails` and `gpu:1  <name> (AMD proprietary driver), integrated: used only with --device gpu:1`. The second command prints the engine's own device lines, as in section 3. Compare the two by name, not by number: `gpu:N` counts in the core's order, `-dev N` in ggml's.
- The core adds `tried with cooperative matrices on, then off if that fails` only when the driver name in parentheses is exactly `AMD proprietary driver` and the `ggml_vulkan` line shows `matrix cores:` with a value other than `none`. On 2026-12-08 the RX 7900 GRE showed `KHR_coopmat_m1` there, and the integrated Radeon `none`. A discrete AMD GPU without the suffix is a finding.
- A `no GPU listed with DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1=1: ...` line means the core's second listing failed. Record it.
- No `gpu:N` line and an empty `core_vulkan_lines.txt`: the engine printed no device under `--help`. No `gpu:N` line but device lines in the file: the core's pattern did not match them. Either way, step 7 then runs on the CPU (`starting whisper-server: CPU`).

**7. Transcribe the sample.** Run it bare, not through a pipe: the progress line has no line end until the next message, so a pipe would hide it.

```powershell
Remove-Item "$M0\out\core_sample12" -Recurse -Force -ErrorAction SilentlyContinue   # an m2 core would reuse a result left there
$t = Get-Date
& $LT transcribe "$M0\audio\sample12.wav" -o "$M0\out\core_sample12"
"exit code $LASTEXITCODE, $([math]::Round(((Get-Date) - $t).TotalSeconds)) s in all" | Tee-Object "$M0\out\core_sample12_time.txt"
Get-Content "$M0\out\core_sample12\project.json" -Encoding UTF8
```

Expected on the console:

```
extracting the audio (12.3 min)
starting whisper-server: <name> (AMD proprietary driver)
whisper-server ready: <name> (AMD proprietary driver), model large-v3 on Vulkan<N>
language: fr (fr <p>, en <p>)
transcribing: <P>%
<W> words, <S> sentences in <T> s (<X>x real time); subtitles: C:\m0\out\core_sample12\sample12.srt
```

- `<P>` is the last percentage the server printed, close to 100.
- The first run pauses after `extracting the audio` while the core checks the sha256 of `ggml-large-v3.bin`. It does so once, then writes `ggml-large-v3.bin.verified` beside the model.
- On Linux, the CI build of the same whisper.cpp commit gave 1957 words in 90 s (8.2×). On Windows on 2026-12-08, with the shaders off: 1965 words in 80.2 s (9.2×); the server started by hand with them on took 70 to 74 s. The pass bound is 147 s.
- In `project.json`: `model` is `large-v3`, `engine.backend` is `Vulkan<N>`, and `warnings` is empty. With cooperative matrices on working, as on 2026-12-08 with the direct server (section 4), `engine.attempt` is `<name> (AMD proprietary driver)`, and `engine.env` and `engine.failures` are empty. If they failed, the console shows a `not usable:` line (or a `failed during` line, for a failure after the warm-up), then `starting whisper-server: <name> (AMD proprietary driver), cooperative matrices off`; `engine.attempt` then ends in `, cooperative matrices off`, `engine.env` holds `GGML_VK_DISABLE_COOPMAT`, and `engine.failures` says why the first attempt failed.
- Progress: on 2026-12-08 the `progress =` lines reached the server's log during the run, and `transcribing:` climbed in the windows check 8.1 opened, but not in the main window. The line is rewritten in place with a carriage return, which some programs show only at a line end. Note which program runs this window (the blue Windows PowerShell console, Windows Terminal, PowerShell ISE or VS Code's terminal) and whether `transcribing:` climbs in it. If the first device failed, the log that ran is in `attempt1`.
- After the run, save the console lines: select them with the mouse, press Enter (classic console) or Ctrl+C (Windows Terminal), then run `Get-Clipboard | Set-Content C:\m0\out\core_sample12_console.txt`.

Then run it a second time (a core of branch `m2` or later; that of `m1` transcribes again):

```powershell
Copy-Item "$M0\out\core_sample12\project.json" "$M0\out\core_sample12_project_first.json"
$t = Get-Date
& $LT transcribe "$M0\audio\sample12.wav" -o "$M0\out\core_sample12"
"exit code $LASTEXITCODE, $([math]::Round(((Get-Date) - $t).TotalSeconds)) s in all" | Tee-Object "$M0\out\core_sample12_again_time.txt"
```

Expected: a few seconds in all, and no `starting whisper-server` line. The console shows:

```
reusing audio.wav: same source, ffmpeg and options
reusing whisper.json: same audio, whisper-server, model and settings (large-v3, language fr, made on <name> (AMD proprietary driver)); --redo transcribes again
<W> words, <S> sentences; subtitles: C:\m0\out\core_sample12\sample12.srt
```

- In the new `project.json`: `"reused": ["audio", "transcribe"]`, and `seconds` holds only `total`. `id`, `engine`, `model` and `steps` are the same as in `core_sample12_project_first.json`. `steps.transcribe.engine.libraries` lists `whisper.dll` and the `ggml*.dll` files of the engine folder with their sha256; an empty list means the core did not find them beside `whisper-server.exe`.
- If the first run fell back to the CPU, it used the CPU model. The second run tries the GPUs again: if one works, it transcribes again on it, as designed; if they fail again, it reuses the CPU's result and starts no CPU server.
- To time a transcription again in a folder that holds one, pass `--redo`. Its logs then skip the folder that holds the earlier result's log (usually `attempt0`, so they start at `attempt1`); that folder is removed once the new result is written.

**8. Windows-only checks.** Each check writes to its own folder. Checks 8.3 and 8.4 empty theirs first: with an m2 core, a finished result left there would be reused, start no server and test nothing. They use the 11-second `tests\fixtures\jfk.mp3` with `--model large-v3-turbo-q8_0`. Check 8.3's folders hold only the two small models: with the default model, the core would download `large-v3` into them.

8.1. Closing the window, or killing the core, ends the server. Run the lines one at a time. The new window inherits this window's `LT_*` variables; `$LT` and `$M0` are filled in before it starts.

```powershell
Start-Process powershell "-NoExit -Command & '$LT' transcribe '$M0\audio\sample12.wav' -o '$M0\out\core_close'"
# once the new window shows "transcribing:", close it with its X button, then:
Start-Sleep 5; "whisper-server left: $(@(Get-Process whisper-server -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\core_close_check.txt"
```

Expected: `whisper-server left: 0`. No `whisper-server.exe` is left. This passes whether the core's own shutdown or its job object stopped the server. To test the job object alone, kill the core's `python.exe` outright, so that none of its code runs. Python's launchers in front of it keep the server out of their own jobs.

```powershell
Start-Process powershell "-NoExit -Command & '$LT' transcribe '$M0\audio\sample12.wav' -o '$M0\out\core_kill'"
# once the new window shows "transcribing:", back in this window:
$core = (Get-CimInstance Win32_Process -Filter "Name = 'whisper-server.exe'").ParentProcessId
Stop-Process -Id $core -Force; Start-Sleep 2
"whisper-server left: $(@(Get-Process whisper-server -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\core_kill_check.txt"
```

Expected: `whisper-server left: 0` again; then close the new window. Any other number means the job object did not hold it: run `Stop-Process -Name whisper-server`.

8.2. Ctrl+C. Run the first line alone, press Ctrl+C once `transcribing:` shows, then run the second line.

```powershell
$global:LASTEXITCODE = -1; & $LT transcribe "$M0\audio\sample12.wav" -o "$M0\out\core_ctrlc"
"exit code $LASTEXITCODE, whisper-server left: $(@(Get-Process whisper-server -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\core_ctrlc_check.txt"
```

Expected: `cancelled` within a few seconds, then `exit code 130, whisper-server left: 0`. Untested: whether PowerShell records the exit code of a command stopped by Ctrl+C. `exit code -1` means it did not: note that.

8.3. Models folders with an accented name. `whisper-server.exe` receives its arguments in the ANSI code page, and whisper.cpp reads a model path as UTF-8, so a full path with any non-ASCII letter stops it while it loads. The core therefore starts it in the models folder with bare file names. Both folders test this: `è`, as in a French user name under `%LOCALAPPDATA%`, and `Ω`. The first line records the ANSI code page. With 65001 (the option "Use Unicode UTF-8 for worldwide language support"), full paths work too, and this check proves less.

```powershell
(Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\Nls\CodePage).ACP | Tee-Object "$M0\out\core_acp.txt"
$i = 0
foreach ($d in 'C:\m0\modèles', 'C:\m0\modèles-Ω') {
    $i++
    New-Item -ItemType Directory -Force $d | Out-Null
    Copy-Item "$M0\models\ggml-large-v3-turbo-q8_0.bin", "$M0\models\ggml-silero-v6.2.0.bin" $d
    Remove-Item "$M0\out\core_accents$i" -Recurse -Force -ErrorAction SilentlyContinue
    & $LT transcribe "$M0\core\tests\fixtures\jfk.mp3" -o "$M0\out\core_accents$i" --model large-v3-turbo-q8_0 --models-dir $d
    "exit code $LASTEXITCODE for $d"
    Get-Content "$M0\out\core_accents$i\logs\attempt0\whisper-server.log" -Encoding UTF8 -TotalCount 2
}
```

Expected: `1252` first, on a French or English Windows. Then, twice: `whisper-server ready: ..., model large-v3-turbo-q8_0 on Vulkan<N>`, the words line, `exit code 0`, and the log's first two lines. The first passes `--model ggml-large-v3-turbo-q8_0.bin` and `--vad-model ggml-silero-v6.2.0.bin` without a folder; the second is `# in C:\m0\modèles` (then `modèles-Ω`). `jfk.srt` is then in `C:\m0\out\core_accents1` and `core_accents2`. If `New-Item` fails on the second name, the console did not pass `Ω` on: note it.

8.4. A dead proxy. The core sends its requests to `whisper-server` without any proxy. Nothing is downloaded: both models are already in `C:\m0\models`.

```powershell
Remove-Item Env:NO_PROXY -ErrorAction SilentlyContinue   # one that lists 127.0.0.1 would pass this check for the wrong reason
$env:HTTP_PROXY = 'http://127.0.0.1:9'; $env:HTTPS_PROXY = 'http://127.0.0.1:9'
Remove-Item "$M0\out\core_proxy" -Recurse -Force -ErrorAction SilentlyContinue
& $LT transcribe "$M0\core\tests\fixtures\jfk.mp3" -o "$M0\out\core_proxy" --model large-v3-turbo-q8_0
Remove-Item Env:HTTP_PROXY, Env:HTTPS_PROXY
```

Expected: the same lines as 8.3. Requests sent through the proxy would end, after five minutes per device, in `not ready after 300 s`.

8.5. The server named without `.exe`.

```powershell
cmd /c "$LT devices --whisper-server $BIN\whisper-server 2>&1" | Tee-Object "$M0\out\core_noexe.txt"
```

Expected: the same `gpu:N` lines as step 6.

8.6. A missing DLL is named. Work on a copy: never rename anything in `$BIN`. `whisper-server.exe` imports `whisper.dll` (`DEPENDENTS.txt`).

```powershell
$COPY = "$M0\server-copy"
Remove-Item $COPY -Recurse -Force -ErrorAction SilentlyContinue
Copy-Item $BIN $COPY -Recurse
Rename-Item "$COPY\whisper.dll" whisper.dll.off
$t = Get-Date; $out = cmd /c "$LT devices --whisper-server $COPY\whisper-server.exe 2>&1"; $code = $LASTEXITCODE
@($out) + "exit code $code after $([math]::Round(((Get-Date) - $t).TotalSeconds)) s" | Tee-Object "$M0\out\core_missing_dll.txt"
Remove-Item $COPY -Recurse -Force
```

Expected within seconds, with no dialog box: `error: C:\m0\server-copy\whisper-server.exe cannot start: exit code 0xC0000135: a DLL it needs is missing (the VC++ runtime?)`, then `exit code 1 after <N> s`. If it lists GPUs instead, Windows found another `whisper.dll`, and `where.exe whisper.dll` names it.

**9. What to record.** `C:\m0\out` already holds `hashes.txt`, `core_commit.txt`, `core_unit.txt`, `core_engine.txt` and `core_engine_tmp\`, `core_devices.txt`, `core_vulkan_lines.txt`, `core_sample12\` (with `project.json` and `logs\`), `core_sample12_time.txt`, `core_sample12_console.txt`, `core_sample12_project_first.json`, `core_sample12_again_time.txt`, `core_acp.txt`, the folders of checks 8.1 to 8.4, and the files of checks 8.1, 8.2, 8.5 and 8.6. Save the driver and Windows versions:

```powershell
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate | Format-List | Out-File "$M0\out\versions.txt"
Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' | Select-Object ProductName, DisplayVersion, CurrentBuild, UBR | Format-List | Out-File -Append "$M0\out\versions.txt"
```

Write into `C:\m0\out\core_notes.txt` (Notepad):
- the Python and ffmpeg version lines of steps 2 and 3, and the version AMD Software (Adrenalin) shows on its System tab;
- the program that ran step 7's window, and whether `transcribing:` climbed in it;
- any dialog box, and whether 8.2 printed `cancelled`.

Then copy everything to the shared folder:

```powershell
$SHARE = 'E:\local_transcribe_windows'   # the folder on the disk both systems read: adjust the drive letter
New-Item -ItemType Directory -Force "$SHARE\results" | Out-Null   # without it, the copy would become results itself
Copy-Item "$M0\out" "$SHARE\results" -Recurse -Force
Get-ChildItem "$SHARE\results\out" -Name
```

Expected: `results\out` holds the outputs of sections 4, 6 and 7.
