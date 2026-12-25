# Testing on Windows: whisper-server with Vulkan, and NeMo diarization

The Windows cells of Milestone 0 ([PLAN.md](../../PLAN.md), sections 9 and 10): Windows + AMD on the RX 7900 GRE machine's Windows partition, and Windows + NVIDIA on a card of 8 GB or more. On a smaller card, use large-v3-turbo q8_0 (`-Model ggml-large-v3-turbo-q8_0.bin -Dtw large.v3.turbo`, about 1.4 GiB on the AMD card) instead of large-v3 (about 4.7 GiB). Section 6, NeMo diarization, needs no build and can run first. Section 7, optional, runs the app's own core after the others, and section 8 its speakers step. To try the Windows bundle, what a user downloads, go straight to section 8.11: it needs none of the others. Sections 2 to 4 use the same server flags as [bench_whisper.sh](../../docs/spikes/2026-12-08_m0_whisper/bench_whisper.sh) and the same request as [post_whisper.sh](../../docs/spikes/2026-12-08_backend_probe/post_whisper.sh), so the results compare with the Linux runs. The pass criteria are those of section 9: the run completes, every word has a DTW time, the speed is at least 5× real time (at most 147 s for the 736 s sample), and the word difference against the HIP reference is at most 15%.

Everything below runs in Windows PowerShell (5.1 or 7). Use `curl.exe`, never `curl`: in Windows PowerShell 5.1, `curl` is an alias of `Invoke-WebRequest`.

Sections 1 to 6 share variables and functions: run them in one window. In another window, first set `$M0`, `$SHARE` and `$BIN` again (section 1) and paste the definitions of sections 2 and 4 that the step uses.

Windows PowerShell 5.1 writes the files of `Tee-Object`, `Out-File`, `>` and `*>` in UTF-16, and those of `Set-Content` and `Add-Content` in the ANSI code page; PowerShell 7 writes UTF-8. On Linux, `find results/out -type f -exec file {} + | grep UTF-16` lists the UTF-16 files, and `iconv -f UTF-16 -t UTF-8 <file>` converts one.

## 0. The automatic run of the core's checks

[run_windows_tests.ps1](run_windows_tests.ps1), copied into the shared folder, runs the core's checks below with no hand on the keyboard: section 1's copy and hashes, section 7 and section 8, then the copy of the results back to the shared folder. It needs Python 3.12 (section 7, step 1); it unpacks, installs and downloads the rest as the steps below do. A full run takes about 10 minutes, and more the first time, to copy the models. Open a Windows PowerShell window and run, with the shared folder's drive letter:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\local_transcribe_windows\run_windows_tests.ps1
```

`-ExecutionPolicy Bypass` lets this one run go: Windows' default refuses scripts, and nothing in the system changes. Do not use the computer while it runs: windows open and close by themselves. Each step prints its name, then a line `OK`, `CHECK` (a value to look at, with what was expected) or `FAILED` (with why); the lines gather in `C:\m0\out\summary.txt`. A step that fails does not stop the others.

- The checks done by hand below are done by the script, once the engine works: `whisper-server` transcribing, or `nemo-speech` started. In the runs of 2026-12-11, 2026-12-15 and 2026-12-16, the script stopped `whisper-server` too early, before any progress of the transcription: it still looked for speech or, in `ctrlc` on 2026-12-16, had just finished that. Those runs say nothing of a stop while the graphics card transcribes. By hand, the window closed during that work left no `whisper-server` on 2026-12-09 and 2026-12-11, nor did Ctrl+C on 2026-12-11.
  - Closing: the core runs in a pseudo console of the script's own (Windows' ConPTY, which Windows Terminal is built on), with no window, and the script closes it as closing a Windows Terminal tab does. The core then gets the close event a window's X button sends. On 2026-12-11 a window of its own did not work: Windows gave the consoles to Windows Terminal, and the check found no window to close. If the script says `not run` for it, close the window by hand as in section 7's 8.1.
  - Killing: it stops the engine's parent process, the core.
  - Ctrl+C: the core runs in a console window, and a helper process sends Ctrl+C to that console.
  - Only Notepad's look at the settings file (8.6) is left out; the file's bytes are checked instead.
- `-Only` runs some steps, by name, in their own order: `files`, `setup`, `unit`, `engine`, `devices`, `sample`, `close`, `kill`, `ctrlc`, `accents`, `proxy`, `noexe`, `missingdll`, `versions`, `w4`, `w1`, `w2`, `w3`, `w5`, `w6`, `w7`, `w8`, `w9`, `w10`, `copy`. `files` and `setup` are needed once for a new core. With `-Bundle` there are more (section 8.11). For example, `-Only files,setup,unit,engine,w1,copy` reruns the tests and W1. `-Skip` leaves steps out. `-Share` names the shared folder when it is not found by itself.
- `-Core` names the zip of the core to test (section 1). By default it is `core.zip`, the core of the same commit as this sheet and the script, whose tests' last lines the script expects (section 7, steps 4 and 5). Another core needs its own, as the `core-m2.zip` of section 1 does: `-Core core-m2.zip -ExpectUnit '834 passed, 264 skipped, 14 deselected' -ExpectEngine '14 passed'`.
- `-Bundle` tries the Windows bundle in place of a core installed from its source: section 8.11.
- Without `-Only`, an earlier `C:\m0\out` is first renamed `out-<its date and time>`. The results go to the shared folder's `results\run-<date>-<time>\`: `out\` and the folders of W1 (its projects, without the models folders of links), W7 and W8.

The sections below say what each check does and what to expect.

## 1. Files

The files come first from the folder `local_transcribe_windows` on the disk both systems read (exFAT; Windows gives it a drive letter). They are copied to `C:\m0`: the models must load from the local disk, not from exFAT at each start. Downloading is the fallback for a file the shared folder lacks.

| File (same relative path in the shared folder and in `C:\m0`) | Fallback | Check |
|---|---|---|
| `whisper-vulkan-win-x64-140136e.zip`, 17,739,222 bytes | `local/work/ci/48129257156/` on Linux. It is the artifact of run 48129257156 of [whisper-vulkan.yml](../../.github/workflows/whisper-vulkan.yml), which is deleted from GitHub since it holds Microsoft's DLLs; a new run makes other files, without them. Not run 48085442954: its zip has the same name but lacks the runtime DLLs. | sha256 `0e3909acccf423b8ceafc741f52815ff70c0d82e63b9ff27d0986aee498d304d`, also in the run summary |
| `models\ggml-large-v3.bin`, 3,095,033,483 bytes | `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin` | sha256 `64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2` |
| `models\ggml-large-v3-turbo-q8_0.bin`, 874,188,075 bytes (smaller cards, section 7) | `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin` | sha256 `317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1` |
| `models\ggml-silero-v6.2.0.bin`, 885,098 bytes | `https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin` | sha256 `2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987` |
| `models\Nemotron-3-Diarization.q8_0.gguf` (section 6) | section 6 | section 6 |
| `models\voxceleb_resnet34_LM.onnx`, 26,530,309 bytes (WeSpeaker, for the voiceprints of an m2 core, sections 8.7 and 8.8) | `https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx` | sha256 `7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068` |
| `audio\sample12.wav` (the 12-minute sample, 16 kHz mono, 736 s) | none: only on the shared disk | `SHA256SUMS.txt` |
| `nemo-speech-0.3.1-windows-x86_64-vulkan.zip` (section 6) | section 6 | section 6 |
| `core.zip`: the `core\` folder of the same commit as this sheet, made with `git archive --format=zip <commit> core`, which ends the zip with the commit id (sections 7 and 8) | section 7 | `SHA256SUMS.txt` |
| `core-m1.zip` and `core-m2.zip`, only to compare with an earlier core: made in the same way, from the commits `4486d7e` and `3bfdab5` | section 7 | `SHA256SUMS.txt` |

Two branches that no longer exist, `m1` and `m2`, gave these two names; their commits are in the history of `main`. Below, an *m1 core* is one of 2026-12-08, before the speakers (the last is `4486d7e`), and an *m2 core* one that finds them, up to `3bfdab5` of 2026-12-11. What is said of an m2 core holds for every later one too, unless the sheet says otherwise.

`SHA256SUMS.txt` in the shared folder holds the sha256 of each file above, in `sha256sum` format. `results\` there receives `C:\m0\out` at the end.

The zip of run 48129257156 carries the VC++ and OpenMP runtimes: `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` and `vcomp140.dll`, version 14.52 (`VC_RUNTIME.txt`). Do not install the VC++ redistributable. A missing-DLL error then means the zip is broken: record the message, the file list below, and the zip's line of `hashes.txt`. The workflow's later zips leave these runtimes out, and the Windows bundle puts them back: to test such a zip by itself, install the redistributable first (https://aka.ms/vc14/vc_redist.x64.exe), and expect `THIRD_PARTY_NOTICES.txt` and `Apache-2.0.txt` in place of the four DLLs and `VC_RUNTIME.txt` below.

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
curl.exe -fL -o "$M0\models\voxceleb_resnet34_LM.onnx" https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx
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

Expected: `OK` on every line. Without the shared folder there is no `SHA256SUMS.txt`: compare `Get-FileHash "$M0\models\*.bin", "$M0\models\*.onnx", "$M0\*.zip" | Format-List Path, Hash` with the table.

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

Expected: 22 files: `whisper-server.exe`, `whisper.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-vulkan.dll`, nine `ggml-cpu-*.dll`, the four runtime DLLs, `LICENSE`, `VC_RUNTIME.txt`, `BUILD_INFO.txt` and `DEPENDENTS.txt`. There is no `whisper-cli.exe`. The `BUILD_INFO.txt` line says `run 48129257156`; another run number means another zip.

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
- Then copy `$M0\out` to the shared folder: `New-Item -ItemType Directory -Force "$SHARE\results" | Out-Null; Copy-Item "$M0\out" "$SHARE\results" -Recurse -Force` puts it in `results\out` (without `results`, the first copy would become `results` itself). On Linux, compare it with the HIP output of the same sample: `python3 docs/spikes/2026-12-08_backend_probe/compare_words.py <HIP run1.json> <out/win-dgpu/run1.json>`.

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
| A missing `VCRUNTIME140.dll`, `MSVCP140.dll`, `VCOMP140.DLL` or other DLL | The zip is broken: these runtimes ship in that of run 48129257156 (section 1; a later zip by itself needs the redistributable) | Do not install the VC++ redistributable, which would hide the fault. Record the message, `Get-ChildItem $BIN -Name` and the zip's line of `hashes.txt`. |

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

After sections 2 to 6. This runs the Python core in `core/` on Windows, from the zip step 2 unpacks (`$CORE`: `core.zip`, the core of the same commit as this sheet; or `core-m2.zip` or `core-m1.zip`, section 1's earlier ones, of which the second has no speakers for section 8): the job object that ends `whisper-server` with the core, the error mode that keeps DLL and crash dialogs away, the `msvcrt` file locks, the `.exe` lookup, and the server started in the models folder with bare file names. It first ran on 2026-12-08, at commit 8fb608f (PLAN.md section 9, M1). Since then the core tries AMD's cooperative-matrix shaders on first on Windows, and the checks that showed their result only in the console save it to a file. To keep an earlier session's results apart, start a new session, before section 1's copy, with `Rename-Item C:\m0\out out-<its date>` (for the session of 2026-12-09, `out-2026-12-09`); then section 1 copies the zips, and step 2 below replaces `C:\m0\core` with `$CORE` (`core_commit.txt` names the commit).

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
$CORE = "$M0\core.zip"   # the core to test, or an earlier one: core-m2.zip, core-m1.zip
if (Test-Path $CORE) {
    Remove-Item "$M0\core" -Recurse -Force -ErrorAction SilentlyContinue   # a core unpacked earlier must not leave files behind
    Expand-Archive $CORE -DestinationPath $M0   # gives C:\m0\core with src\, tests\ and pyproject.toml
    $z = [IO.File]::ReadAllBytes($CORE)   # git archive ends the zip with the commit id, as its comment
    [Text.Encoding]::ASCII.GetString($z, $z.Length - 40, 40) | Tee-Object "$M0\out\core_commit.txt"
}
& "$M0\venv\Scripts\python.exe" -m pip install -e "$M0\core[test]"
# The voiceprints' packages (an m2 core's voices extra), onnxruntime without the packages it declares and does not need
& "$M0\venv\Scripts\python.exe" -m pip install "numpy>=2,<3" "kaldi-native-fbank>=1.23"
& "$M0\venv\Scripts\python.exe" -m pip install --no-deps "onnxruntime>=1.23,<1.24"
& "$M0\venv\Scripts\python.exe" -c "import numpy, kaldi_native_fbank, onnxruntime; print('voices:', onnxruntime.__version__, kaldi_native_fbank.__version__, numpy.__version__)"
"msvcp140.dll in System32: $(Test-Path "$env:SystemRoot\System32\msvcp140.dll"), msvcp140_1.dll: $(Test-Path "$env:SystemRoot\System32\msvcp140_1.dll")" | Tee-Object "$M0\out\core_voices_runtime.txt"
$FF = 'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest'
curl.exe -fL -o "$M0\ffmpeg-lgpl.zip" "$FF/ffmpeg-master-latest-win64-lgpl.zip"
curl.exe -fL -o "$M0\ffmpeg-checksums.sha256" "$FF/checksums.sha256"
$want = (Select-String -Path "$M0\ffmpeg-checksums.sha256" -Pattern ' ffmpeg-master-latest-win64-lgpl\.zip$').Line.Split(' ')[0]
if ((Get-FileHash "$M0\ffmpeg-lgpl.zip").Hash -eq $want) {
    Remove-Item "$M0\ffmpeg" -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive "$M0\ffmpeg-lgpl.zip" -DestinationPath "$M0\ffmpeg"
} else { 'MISMATCH: download both files again' }
```

Expected: `Python 3.12.10`, the core's 40-character commit id, three `Successfully installed` lines from pip, `voices: 1.23.2 1.23.3 2.<x>` and no `MISMATCH` line. onnxruntime and kaldi-native-fbank import the VC++ runtime's `msvcp140.dll` (onnxruntime also `msvcp140_1.dll`), which neither wheel carries: an `ImportError` with `DLL load failed` instead of the `voices:` line means this Windows lacks it. Do not install it: record the error with `core_voices_runtime.txt`; the core then makes no voiceprints, with a warning, and steps 4, 5 and 7 say what changes. A mismatch can come from a daily rebuild landing between the two downloads. If `py` is not found, use `& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"` in its place: winget's per-user install puts Python there. Without the shared `core.zip`: on this repository's GitHub page, open the commit to test, then Browse files, and Code > Download ZIP; unpack it, move its `core` folder to `C:\m0\core`, and read the commit id from the downloaded zip with the two `$z` lines.

**3. The variables.** Paste this block in every new window of this section.

```powershell
$M0 = 'C:\m0'
$BIN = "$M0\whisper-vulkan-win-x64-140136e"
$PY = "$M0\venv\Scripts\python.exe"
$LT = "$M0\venv\Scripts\local-transcribe.exe"
$env:LT_WHISPER_SERVER = "$BIN\whisper-server.exe"   # with .exe: the engine tests check this exact file
$env:LT_NEMO_SPEECH = (Get-ChildItem "$M0\nemo" -Recurse -Filter nemo-speech.exe | Select-Object -First 1).FullName   # section 6's unpack; an m1 core ignores it
$env:LT_NEMO_SPEECH
$env:LT_MODELS_DIR = "$M0\models"
$env:LT_DATA_DIR = "$M0\data"   # instead of %LOCALAPPDATA%\local-transcribe
$env:LT_FFMPEG_DIR = (Get-ChildItem "$M0\ffmpeg" -Recurse -Filter ffmpeg.exe | Select-Object -First 1).DirectoryName
& "$env:LT_FFMPEG_DIR\ffmpeg.exe" -version | Select-Object -First 1
Set-Location "$M0\core"   # pytest reads pyproject.toml here: the test folder and the engine marker
```

Expected: the path of `nemo-speech.exe` under `C:\m0\nemo`, then a line starting `ffmpeg version`. An empty first line means section 6's unpack is missing: run its first six lines. How the settings combine: `--whisper-server` wins over `LT_WHISPER_SERVER`, `--nemo-speech` over `LT_NEMO_SPEECH`, and `--models-dir` over `LT_MODELS_DIR`. Without `nemo-speech` given or installed under `LT_DATA_DIR\engines\nemo\bin\`, an m2 core still transcribes, and ends with a `no speakers:` warning. With neither the option nor the variable, the core looks in `LT_DATA_DIR`, under `engines\whisper\` and `models\`. A server path given by the option or the variable that is not a file is an error; the core does not look elsewhere. A models folder that does not exist is created, and the model downloaded into it. `LT_FFMPEG_DIR` is the folder holding `ffmpeg.exe` and `ffprobe.exe` (the build's `bin`); without it, or without them in it, the core takes them from the PATH.

**4. Unit tests.**

```powershell
Set-Location "$M0\core"
& $PY -m pytest -q -rs -m "not engine" -p no:cacheprovider --continue-on-collection-errors | Tee-Object "$M0\out\core_unit.txt"
```

Expected, predicted from the Linux collection by [core/tests/tools/wincount.py](../../core/tests/tools/wincount.py): with the core of the same commit as this sheet (`core.zip`), `1011 passed, 298 skipped, 15 deselected` (on Linux all 1310 pass; at `adac80b` these counts were what ran on Windows: on GitHub's Windows Server 2025 on 2026-12-24 and, with the bundle's Python, on the RX 7900 GRE machine on 2026-12-25); with `core-m2.zip`, `834 passed, 264 skipped, 14 deselected` (on Linux all 1099 pass); with `core-m1.zip`, `140 passed, 56 skipped, 7 deselected` (on Linux all 197 pass). The skipped tests start a stand-in engine through its `#!` line, send POSIX signals, need a disk that tells case apart, or check what only Linux does, so they test nothing here: a skip is not a pass. `-rs` lists their reasons, which must be only these: `the fake server is started through its shebang`, `the stand-in server is a script run by its shebang`, `the stand-in is started through its shebang`, `the fake engines are started through their shebang`, `no SIGHUP`, `POSIX signals, and the fake's shebang`, `stand-in engines are shell scripts`, `PR_SET_PDEATHSIG is Linux's`, `the disk ignores case: the other spelling is the same file`, `the Linux archive's links`, `a backslash is a separator there`, `a read-only folder that root writes into`, `a file name that is not UTF-8`, `Linux's out-of-memory killer`. The speakers' Windows-only code runs here with nothing stood in for: the memory reading through `GlobalMemoryStatusEx`, and the model's short path or link for nemo-speech; a failure in `test_diarize.py` or `test_nemo.py` that names one of them is a finding. A skip naming ffmpeg means step 3 did not find it, and 4 skips with `the voices extra is not installed` mean step 2 printed no `voices:` line. An `ERROR collecting` line names a test file that does not import on Windows; the other files still run. A failure or an error is a result: keep the file.

**5. Engine tests.** They load `ggml-large-v3-turbo-q8_0.bin`, `ggml-silero-v6.2.0.bin` and, with an m2 core, `Nemotron-3-Diarization.q8_0.gguf` from `LT_MODELS_DIR`, and take a few minutes. `--basetemp` keeps each test's folder, with its `whisper-server.log`, in `C:\m0\out\core_engine_tmp`; pytest empties that folder at each run.

```powershell
Set-Location "$M0\core"
$env:LT_REQUIRE_ENGINE = '1'   # a missing server, model or ffmpeg fails instead of skipping
& $PY -m pytest -q -rs -m engine -p no:cacheprovider --continue-on-collection-errors --basetemp "$M0\out\core_engine_tmp" | Tee-Object "$M0\out\core_engine.txt"
Remove-Item Env:LT_REQUIRE_ENGINE
```

Expected: with the core of the same commit as this sheet, `15 passed` and the other tests deselected, as on Linux: whisper's 8; NeMo's 4 in `test_engine_nemo.py`, which need step 3's `LT_NEMO_SPEECH`; and the voices' 3 in `test_engine_voices.py`, which need step 2's packages and `voxceleb_resnet34_LM.onnx` in `LT_MODELS_DIR` (section 1). With `core-m2.zip`, `14 passed`: whisper's are 7. With an m1 core, `7 passed`. `LT_REQUIRE_ENGINE = 'whisper,nemo'` instead of `'1'` leaves the voiceprints' tests to skip, should step 2's packages not load, and `'whisper'` requires whisper's only, should nemo-speech be missing too. `test_engine_voices.py` makes the two voices' voiceprints with WeSpeaker on onnxruntime's CPU (both `cached`, at a cosine of 0.45 or less from each other, each at 0.6 or more from 4 s of its own voice), and loads the model from a folder named `modèles é 日本`: a failure there is about onnxruntime on Windows, and its folder in `core_engine_tmp` is a result. Its third test registers the first voice from one project, adds a second sample from stretches of the file, and must have a second project, which makes that voice's voiceprint again, and a copy of the first, which takes it from the library, name that voice by voice and leave the other unnamed. NeMo's tests are part of section 8:
- `test_two_voices_on_each_attempt_of_the_ladder` diarizes `tests\fixtures\two_voices.mp3` on every attempt of the default ladder: on the RX 7900 GRE with AMD's driver, the cooperative-matrix shaders on, then off, then the CPU. Each must find the two voices where they change (check W4).
- `test_a_models_folder_and_a_project_folder_named_with_accents_and_kanji` runs the Windows branch for a model in a folder named `modèles é 日本`: its settings file, `logs\diarize\attempt0\diarize.nemo.yaml` in that test's folder of `core_engine_tmp`, names the model's short path, or a link `logs/diarize/attempt0/nemotron.<pid>.gguf` that is removed after the run (check W1).
- `test_a_device_index_past_the_end_fails_that_attempt_and_the_ladder_goes_on` expects nemo-speech's own error text for device 99, as on Linux: different text there is a finding, not a broken core.
- `test_command_line_end_to_end_with_both_engines_then_reused` transcribes `two_voices.mp3` from the command line with both engines, then runs again and reuses both. Without a voice library, it expects no voiceprint made, whether step 2's packages load or not. It expects the text's headers to name the speakers in the order X, Y, X, with the subtitles' names in the same order; that was seen on Linux with the RX 7900 GRE only. Another order, or another number of named paragraphs, is a result about NeMo on this device, not a broken core: keep that test's folder in `core_engine_tmp`.

`test_a_prompt_is_counted_as_whisper_server_counts_it` compares the core's count of a prompt's tokens with the one `whisper-server` logs, on accents, Japanese and the longest prompt allowed, which holds a word of 100 letters and one of 300 bytes; then it transcribes the JFK clip with a prompt in capitals, which must put the text in capitals, and with the longest prompt. `whisper-server` finds a prompt's words with `std::regex`, whose stack use and letters outside ASCII change from one system to another: another count on Windows, or a `ConnectionError`, is a finding. The test passed there on 2026-12-16, the capitals included, on the RX 7900 GRE: ordinary text in their place, with the counts right, means that the prompt is not used, or that it has another effect on this device; keep the test's folder in `core_engine_tmp`.

`test_amd_driver_with_matrix_cores_is_tried_with_them_on_then_off` runs the RX 7900 GRE's two attempts, cooperative matrices on, then off, and transcribes the JFK clip with the first one the warm-up accepts; it skips if the card reports no matrix cores. Its folder in `core_engine_tmp` shows which ran: `attempt0` alone means they worked on; an `attempt1` folder means they failed on and the card ran with them off. On 2026-12-08 the earlier version of this test sent only the warm-up, which passed with them on; a transcription with them on and this model (`large-v3-turbo-q8_0`) ran on Windows on 2026-12-11, 2026-12-15 and 2026-12-16, each time with `attempt0` alone. A failure in that transcription (a `ConnectionError`, say) would mean the warm-up let through an attempt that crashed later: a finding. On Linux, AMD's packaged driver aborts with them on during the warm-up, so outside Windows the core tries them off only. Two tests may fail here for a reason that is a result, not a broken core:
- `test_a_port_taken_while_the_model_loads_is_not_blamed_on_the_device` and `test_another_program_answering_on_the_port_is_not_taken_for_the_engine` hand the server a port another socket holds. Its HTTP library sets `SO_REUSEADDR`, which on Windows can let it share the port instead of failing to bind. Both passed on 2026-12-08 on the RX 7900 GRE machine.

These tests start `whisper-server` without the error mode the app sets (only the command line sets it, in the last test). So Windows may show a dialog saying `whisper-server.exe` stopped working, most likely during the AMD test, and the test then probably waits until it is closed (untested). Close it and note which test ran. Such a dialog says nothing about the app.

**6. Devices.**

```powershell
cmd /c "$LT devices 2>&1" | Tee-Object "$M0\out\core_devices.txt"   # cmd adds the messages on stderr to the file
cmd /c "$BIN\whisper-server.exe --help 2>&1" | Select-String 'ggml_vulkan: \d' | ForEach-Object Line | Tee-Object "$M0\out\core_vulkan_lines.txt"
```

Expected: one `gpu:N` line per GPU, discrete first, such as `gpu:0  <name> (AMD proprietary driver), discrete, tried with cooperative matrices on, then off if that fails` and `gpu:1  <name> (AMD proprietary driver), integrated: used only with --device gpu:1`. The second command prints the engine's own device lines, as in section 3. Compare the two by name, not by number: `gpu:N` counts in the core's order, `-dev N` in ggml's. With an m2 core, `speakers with gpu:N:` lines follow, which section 8.1 checks, and the last line is `voiceprints: on the CPU, with onnxruntime 1.23.2` (or why there are none).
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
finding the speakers
diarizing with nemo-speech: <name> (AMD proprietary driver)
<N> speakers in <t> s (<x>x real time) on <name> (AMD proprietary driver)
<W> words, <S> sentences in <T> s (<X>x real time); subtitles: C:\m0\out\core_sample12\sample12.srt; text: C:\m0\out\core_sample12\sample12.txt
```

With an m1 core, the three speakers lines are absent, and the last line ends at `sample12.srt`; so it does with an m2 core older than the text export. An m2 core of 2026-12-10 before the voice library's rework also prints `voiceprints of <N> speakers in <t> s`.

- `<P>` is the last percentage the server printed, close to 100.
- The first run pauses after `extracting the audio` while the core checks the sha256 of `ggml-large-v3.bin`. It does so once, then writes `ggml-large-v3.bin.verified` beside the model.
- On Linux, the CI build of the same whisper.cpp commit gave 1957 words in 90 s (8.2×). On Windows on 2026-12-08, with the shaders off: 1965 words in 80.2 s (9.2×); the server started by hand with them on took 70 to 74 s. The pass bound is 147 s.
- The speakers: Milestone 0 found 3 speakers in this sample on both systems, in 1.8 s on this GPU under Windows (409×). The first run downloads nothing for them: `Nemotron-3-Diarization.q8_0.gguf` is in `C:\m0\models` (section 1), and the core checks its sha256 once, then writes `.verified` beside it. `diarization.json` holds their turns, and the subtitles and `sample12.txt` name them (section 8.5). A `warning: no speakers: ...` line instead means the step failed, and the transcript and subtitles are still written: keep the console lines and `logs\diarize\`.
- The voiceprints: none is made, and the voices extra is not needed, since there is no voice library yet to compare the speakers with (PLAN.md decision 11): `project.json`'s `voiceprints` is null, and nothing goes to the data folder but the models. Checks 8.7 and 8.8 make them.
- In `project.json`: `model` is `large-v3`, `engine.backend` is `Vulkan<N>`, and `warnings` is empty. With an m2 core, `diarization.attempt` names the GPU, `diarization.device` is `vulkan:<K>` in nemo-speech's numbering, `diarization.labels` is the count above (with any label that line says was found only while another speaks) and `diarization.failures` is empty. With cooperative matrices on working, as on 2026-12-08 with the direct server (section 4), `engine.attempt` is `<name> (AMD proprietary driver)`, and `engine.env` and `engine.failures` are empty. If they failed, the console shows a `not usable:` line (or a `failed during` line, for a failure after the warm-up), then `starting whisper-server: <name> (AMD proprietary driver), cooperative matrices off`; `engine.attempt` then ends in `, cooperative matrices off`, `engine.env` holds `GGML_VK_DISABLE_COOPMAT`, and `engine.failures` says why the first attempt failed.
- Progress: on 2026-12-08 the `progress =` lines reached the server's log during the run, and `transcribing:` climbed in the windows check 8.1 opened, but not in the main window. The line is rewritten in place with a carriage return, which some programs show only at a line end. Note which program runs this window (the blue Windows PowerShell console, Windows Terminal, PowerShell ISE or VS Code's terminal) and whether `transcribing:` climbs in it. If the first device failed, the log that ran is in `attempt1`.
- After the run, save the console lines: select them with the mouse, press Enter (classic console) or Ctrl+C (Windows Terminal), then run `Get-Clipboard | Set-Content C:\m0\out\core_sample12_console.txt`.

Then run it a second time (an m1 core transcribes again):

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
reusing diarization.json: same audio, nemo-speech, model and preset (<N> speakers, made on <name> (AMD proprietary driver)); --redo diarizes again
<W> words, <S> sentences; subtitles: C:\m0\out\core_sample12\sample12.srt; text: C:\m0\out\core_sample12\sample12.txt
```

- In the new `project.json`: `"reused": ["audio", "transcribe", "diarize"]` (without `"diarize"` for a core older than the speakers), and `seconds` holds only `total`. `id`, `engine`, `model` and `steps` are the same as in `core_sample12_project_first.json`. `steps.transcribe.engine.libraries` lists `whisper.dll` and the `ggml*.dll` files of the engine folder with their sha256; an empty list means the core did not find them beside `whisper-server.exe`. `steps.diarize.engine.libraries` lists every DLL beside `nemo-speech.exe`, the runtime DLLs included.
- If the first run fell back to the CPU, it used the CPU model. The second run tries the GPUs again: if one works, it transcribes again on it, as designed; if they fail again, it reuses the CPU's result and starts no CPU server.
- To time a transcription again in a folder that holds one, pass `--redo`. Its logs then skip the folder that holds the earlier result's log (usually `attempt0`, so they start at `attempt1`); that folder is removed once the new result is written.

**8. Windows-only checks.** Each check writes to its own folder. Checks 8.3 and 8.4 empty theirs first: with an m2 core, a finished result left there would be reused, start no server and test nothing. They use the 11-second `tests\fixtures\jfk.mp3` with `--model large-v3-turbo-q8_0`. Check 8.3's folders hold only the two small models, Nemotron and WeSpeaker: with the default model, the core would download `large-v3` into them, and without Nemotron an m2 core would download it.

8.1. Closing the window, or killing the core, ends the server. Run the lines one at a time. The new window inherits this window's `LT_*` variables; `$LT` and `$M0` are filled in before it starts.

```powershell
Start-Process powershell "-NoExit -Command & '$LT' transcribe '$M0\audio\sample12.wav' -o '$M0\out\core_close'"
# once the new window shows "transcribing:" with a number above 0%, close it with its X button, then:
Start-Sleep 5; "whisper-server left: $(@(Get-Process whisper-server -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\core_close_check.txt"
```

Expected: `whisper-server left: 0`. No `whisper-server.exe` is left. This passes whether the core's own shutdown or its job object stopped the server. To test the job object alone, kill the core's `python.exe` outright, so that none of its code runs. Python's launchers in front of it keep the server out of their own jobs.

```powershell
Start-Process powershell "-NoExit -Command & '$LT' transcribe '$M0\audio\sample12.wav' -o '$M0\out\core_kill'"
# once the new window shows "transcribing:" with a number above 0%, back in this window:
$core = (Get-CimInstance Win32_Process -Filter "Name = 'whisper-server.exe'").ParentProcessId
Stop-Process -Id $core -Force; Start-Sleep 2
"whisper-server left: $(@(Get-Process whisper-server -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\core_kill_check.txt"
```

Expected: `whisper-server left: 0` again; then close the new window. Any other number means the job object did not hold it: run `Stop-Process -Name whisper-server`.

8.2. Ctrl+C. Run the first line alone, press Ctrl+C once `transcribing:` shows a number above 0%, then run the second line. At 0%, the graphics card may not have begun; where the number does not climb in this window (step 7), wait 10 seconds.

```powershell
$global:LASTEXITCODE = -1; & $LT transcribe "$M0\audio\sample12.wav" -o "$M0\out\core_ctrlc"
"exit code $LASTEXITCODE, whisper-server left: $(@(Get-Process whisper-server -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\core_ctrlc_check.txt"
```

Expected: `cancelled` within a few seconds, then `exit code 130, whisper-server left: 0`, as on 2026-12-09 and 2026-12-11. `exit code -1` would mean that PowerShell did not record the exit code: note that.

8.3. Models folders with an accented name. `whisper-server.exe` receives its arguments in the ANSI code page, and whisper.cpp reads a model path as UTF-8, so a full path with any non-ASCII letter stops it while it loads. The core therefore starts it in the models folder with bare file names. Both folders test this: `è`, as in a French user name under `%LOCALAPPDATA%`, and `Ω`. The first line records the ANSI code page. With 65001 (the option "Use Unicode UTF-8 for worldwide language support"), full paths work too, and this check proves less.

```powershell
(Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\Nls\CodePage).ACP | Tee-Object "$M0\out\core_acp.txt"
$i = 0
foreach ($d in 'C:\m0\modèles', 'C:\m0\modèles-Ω') {
    $i++
    New-Item -ItemType Directory -Force $d | Out-Null
    Copy-Item "$M0\models\ggml-large-v3-turbo-q8_0.bin", "$M0\models\ggml-silero-v6.2.0.bin", "$M0\models\Nemotron-3-Diarization.q8_0.gguf", "$M0\models\voxceleb_resnet34_LM.onnx" $d
    Remove-Item "$M0\out\core_accents$i" -Recurse -Force -ErrorAction SilentlyContinue
    & $LT transcribe "$M0\core\tests\fixtures\jfk.mp3" -o "$M0\out\core_accents$i" --model large-v3-turbo-q8_0 --models-dir $d
    "exit code $LASTEXITCODE for $d"
    Get-Content "$M0\out\core_accents$i\logs\attempt0\whisper-server.log" -Encoding UTF8 -TotalCount 2
}
```

Expected: `1252` first, on a French or English Windows. Then, twice: `whisper-server ready: ..., model large-v3-turbo-q8_0 on Vulkan<N>`, with an m2 core `1 speaker in <t> s ...` and `voiceprints of 1 speaker in <t> s`, the words line, `exit code 0`, and the log's first two lines. Section 8 checks the speakers' side of these folder names. The first passes `--model ggml-large-v3-turbo-q8_0.bin` and `--vad-model ggml-silero-v6.2.0.bin` without a folder; the second is `# in C:\m0\modèles` (then `modèles-Ω`). `jfk.srt` is then in `C:\m0\out\core_accents1` and `core_accents2`. If `New-Item` fails on the second name, the console did not pass `Ω` on: note it.

8.4. A dead proxy. The core sends its requests to `whisper-server` without any proxy. Nothing is downloaded: the models are already in `C:\m0\models`.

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

**9. What to record.** `C:\m0\out` already holds `hashes.txt`, `core_commit.txt`, `core_voices_runtime.txt`, `core_unit.txt`, `core_engine.txt` and `core_engine_tmp\`, `core_devices.txt`, `core_vulkan_lines.txt`, `core_sample12\` (with `project.json` and `logs\`), `core_sample12_time.txt`, `core_sample12_console.txt`, `core_sample12_project_first.json`, `core_sample12_again_time.txt`, `core_acp.txt`, the folders of checks 8.1 to 8.4, and the files of checks 8.1, 8.2, 8.5 and 8.6. Save the driver and Windows versions:

```powershell
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate | Format-List | Out-File "$M0\out\versions.txt"
Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' | Select-Object ProductName, DisplayVersion, CurrentBuild, UBR | Format-List | Out-File -Append "$M0\out\versions.txt"
```

`ProductName` says Windows 10 on Windows 11 too: `CurrentBuild` is 22000 or more on Windows 11.

Write into `C:\m0\out\core_notes.txt` (Notepad):
- the Python, `voices:` and ffmpeg lines of steps 2 and 3 (or the error that took the place of `voices:`), and the version AMD Software (Adrenalin) shows on its System tab;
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

## 8. The core's speakers, and the Windows bundle

8.1 to 8.10 come after section 7, with a core that finds speakers; 8.11 to 8.13 try the Windows bundle, and need no section before them. The run starts nemo-speech once per attempt, with the project folder as its working folder (PLAN.md section 5.2). These checks cover what only Windows can show: the paths nemo-speech.exe is given, since it reads them in the ANSI code page (W1); no `nemo-speech.exe` left behind (W2); a missing DLL (W3); its device lines and the cooperative-matrix shaders (W4); the subtitles and text with the speakers' names, the text's bytes, and a copy of the subtitles held open by another program (W5); the settings files, saved as Windows editors save them, refused when wrong, and listed through a redirected output (W6); a voice registered on Windows, against the voiceprint Linux makes of the same audio and turns: the numbers onnxruntime gives on Windows (W7); the voice library in a data folder named outside the ANSI code page: registering a voice, naming it by voice in another project, registering every named speaker at once, the list, and a rename that writes no project (W8); a profile named with accents (W9); and a prompt given on PowerShell's command line: the longest one, and none (W10). Step 5's NeMo engine tests, and step 7's speakers, already cover part of W1 and W4. W9 and W10 need the core of the same commit as this sheet: `core-m2.zip`'s has no profiles and no prompt. Use a window with step 3's variables: they set `LT_NEMO_SPEECH`. Each check writes to its own folder or file under `C:\m0\out`.

**8.1. Devices (W4).** nemo-speech's own device lines, then the core's listing for both engines.

```powershell
cmd /c "$env:LT_NEMO_SPEECH --verbose doctor --json 1>$M0\out\nemo_doctor_verbose.json 2>$M0\out\nemo_doctor_verbose_stderr.txt"
"exit code $LASTEXITCODE" | Tee-Object "$M0\out\nemo_doctor_verbose_exit.txt"
Select-String 'ggml_vulkan: \d' "$M0\out\nemo_doctor_verbose_stderr.txt" | ForEach-Object Line
cmd /c "$LT devices 2>&1" | Tee-Object "$M0\out\core_devices_speakers.txt"
```

Expected:
- `exit code 0`, and the same `ggml_vulkan: N = ...` lines as `core_vulkan_lines.txt` (section 7, step 6), with one more field, `fp4:`. Section 6 saved doctor's stdout only, so whether nemo-speech.exe prints these lines on Windows is first seen here.
- Then step 6's `gpu:N` lines, followed by one `speakers with gpu:N:` line per GPU. On the RX 7900 GRE: `speakers with gpu:0: the same GPU, nemo-speech's vulkan:0, tried with cooperative matrices on, then off if that fails`. The integrated GPU gets `the same GPU, nemo-speech's vulkan:1`.
- No `warning: nemo-speech's device lines and its JSON list different GPUs` line. That line means the core read nemo-speech's GPUs from its JSON, without their drivers: record it.
- `speakers with gpu:N: on the CPU: nemo-speech does not list it` means the two engines named the same GPU differently: compare the two device lists.

The other half of W4 is in step 7's `project.json`. `diarization.attempt` is `<name> (AMD proprietary driver)` without `, cooperative matrices off`, and `diarization.failures` is empty: the attempt with the shaders on was kept.

**8.2. Folder names (W1).** Nine runs, one for each pair of project folder name and models folder name: plain ASCII, `é` (inside code page 1252), and `日本` (outside it). The models folders hold hard links to the models in `C:\m0\models`, so nothing is copied or downloaded. The names are built from their code points, because a console may not pass on what is pasted.

```powershell
fsutil 8dot3name query C: | Tee-Object "$M0\out\w1_8dot3.txt"   # whether C: gives new folders a short name; it may want an administrator's window, and model_path below shows it anyway
$e = [string][char]0xE9; $jp = [string][char]0x65E5 + [char]0x672C
$names = @('plain', "accent-$e", "kanji-$jp")
foreach ($m in $names) {
    $d = "$M0\w1\models-$m"
    New-Item -ItemType Directory -Force $d | Out-Null
    foreach ($f in 'ggml-large-v3-turbo-q8_0.bin', 'ggml-silero-v6.2.0.bin', 'Nemotron-3-Diarization.q8_0.gguf', 'voxceleb_resnet34_LM.onnx') {
        if (-not (Test-Path "$d\$f")) { New-Item -ItemType HardLink -Path "$d\$f" -Target "$M0\models\$f" | Out-Null }
    }
}
$rows = foreach ($p in $names) { foreach ($m in $names) {
    $out = "$M0\w1\project-$p\run-$($names.IndexOf($m))"
    Remove-Item $out -Recurse -Force -ErrorAction SilentlyContinue
    & $LT transcribe "$M0\core\tests\fixtures\two_voices.mp3" -o $out --model large-v3-turbo-q8_0 --models-dir "$M0\w1\models-$m"
    $code = $LASTEXITCODE
    $j = Get-Content "$out\project.json" -Raw -Encoding UTF8 | ConvertFrom-Json; $d = $j.diarization
    $yaml = Get-Content "$out\logs\diarize\attempt0\diarize.nemo.yaml" -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
    [pscustomobject]@{ project = $p; models = $m; exit = $code; labels = $d.labels; error = $d.error
                       model_path = ($yaml -replace '(?s)^.*model_path: ', '').Trim()
                       left = (Get-ChildItem "$out\logs\diarize" -Recurse -Filter 'nemotron.*.gguf' -Name) -join ' ' }
} }
$rows | Format-List | Out-File "$M0\out\w1_matrix.txt" -Width 400
$rows | Format-Table project, models, exit, labels -AutoSize
```

Expected: nine rows with `exit` 0 and `labels` 2, and in `w1_matrix.txt` no `error` and nothing `left`. nemo-speech.exe makes its input's path absolute in the ANSI code page, from its working folder's path: the core starts it in a project folder named with `日本` under that folder's short name (on 2026-12-11, before that, those three rows had no `labels` and the error `No mapping for the Unicode character exists in the target multi-byte code page`). A row with that error again means the short name did not help. Without a voice library no voiceprint is made, so WeSpeaker's model is not read here: step 5's `test_the_session_from_the_models_bytes_in_a_folder_of_any_name_gives_the_vectors_of_one_from_its_path` reads it from a folder named `modèles é 日本`. `model_path` shows what nemo-speech was given:
- for `models-plain`, the model's own path, `"C:/m0/w1/models-plain/Nemotron-3-Diarization.q8_0.gguf"`;
- for the two others, the model's short name (such as `"C:/m0/w1/MODELS~1/NEMOTR~1.GGU"`), when `w1_8dot3.txt` says C: makes them, or else `"logs/diarize/attempt0/nemotron.<pid>.gguf"`, a link the core removes after the run.

A row with no labels and an `error` is a finding: keep that run's `logs\diarize`. The project folders hold the other half of W1: nemo-speech runs in them, and is given only the bare names `audio.wav`, `logs/diarize/...`.

Then record what nemo-speech.exe does by itself with the model's path as it is, in UTF-8, in its settings file. The core does not depend on this: the record tells whether the short name or the link is needed at all.

```powershell
$plain = "$M0\w1\project-plain\run-0"   # it holds audio.wav from the first run above
Push-Location $plain
foreach ($m in $names) {
    $model = "$M0\w1\models-$m\Nemotron-3-Diarization.q8_0.gguf" -replace '\\', '/'
    [IO.File]::WriteAllText("$plain\direct.yaml", "diar:`n  model_path: `"$model`"`n", (New-Object Text.UTF8Encoding $false))
    cmd /c "$env:LT_NEMO_SPEECH --json diarize audio.wav --config direct.yaml --preset v3-offline --device cpu --format json -o direct.json --force 2>direct_err.txt"
    "$m exit code $LASTEXITCODE" | Tee-Object -Append "$M0\out\w1_direct.txt"
    Get-Content direct_err.txt -Tail 1 | Tee-Object -Append "$M0\out\w1_direct.txt"
}
Remove-Item direct.yaml, direct.json, direct_err.txt -ErrorAction SilentlyContinue
Pop-Location
```

Recorded, not asserted: `plain exit code 0`. For the two others, exit code 0 means nemo-speech.exe reads a UTF-8 path in its settings file; another exit code, most likely 3 with a `missing_model` line, means it does not.

**8.3. No nemo-speech.exe left behind (W2).** The speakers of a 60-minute file take about 80 s on the CPU (45× real time), long enough to close, kill and interrupt. The first run transcribes it on the GPU without speakers, a few minutes with `large-v3-turbo-q8_0`. The runs after it reuse that transcription, since the device is not part of its record, and only diarize, on the CPU.

```powershell
$long = "$M0\audio\sample60.wav"   # the sample five times over
if (-not (Test-Path $long)) { & "$env:LT_FFMPEG_DIR\ffmpeg.exe" -v error -stream_loop 4 -i "$M0\audio\sample12.wav" -c copy $long }
Remove-Item "$M0\out\w2" -Recurse -Force -ErrorAction SilentlyContinue
& $LT transcribe $long -o "$M0\out\w2" --model large-v3-turbo-q8_0 --no-speakers
```

Expected: the words line, and no speakers line. Then three checks, as in section 7's 8.1 and 8.2. Run the lines one at a time, and act once a window shows `diarizing with nemo-speech: CPU`.

```powershell
Start-Process powershell "-NoExit -Command & '$LT' transcribe '$long' -o '$M0\out\w2' --model large-v3-turbo-q8_0 --device cpu"
# once the new window shows "diarizing with nemo-speech: CPU", close it with its X button, then:
Start-Sleep 5; "nemo-speech left: $(@(Get-Process nemo-speech -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\w2_close.txt"
```

```powershell
Start-Process powershell "-NoExit -Command & '$LT' transcribe '$long' -o '$M0\out\w2' --model large-v3-turbo-q8_0 --device cpu"
# once the new window shows "diarizing with nemo-speech: CPU", back in this window:
$core = (Get-CimInstance Win32_Process -Filter "Name = 'nemo-speech.exe'").ParentProcessId
Stop-Process -Id $core -Force; Start-Sleep 2
"nemo-speech left: $(@(Get-Process nemo-speech -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\w2_kill.txt"
```

Then close the new window. For Ctrl+C, run the first line alone, press Ctrl+C once `diarizing with nemo-speech: CPU` shows, then run the second line.

```powershell
$global:LASTEXITCODE = -1; & $LT transcribe $long -o "$M0\out\w2" --model large-v3-turbo-q8_0 --device cpu
"exit code $LASTEXITCODE, nemo-speech left: $(@(Get-Process nemo-speech -ErrorAction SilentlyContinue).Count)" | Tee-Object "$M0\out\w2_ctrlc.txt"
```

Expected: `nemo-speech left: 0` in all three files, and `cancelled` then `exit code 130` for Ctrl+C. Any other number means the job object did not hold it: run `Stop-Process -Name nemo-speech`. Last, let one run finish, and keep its console lines as in step 7:

```powershell
& $LT transcribe $long -o "$M0\out\w2" --model large-v3-turbo-q8_0 --device cpu
Get-ChildItem "$M0\out\w2\logs\diarize" -Recurse -Name | Tee-Object "$M0\out\w2_logs.txt"
```

Expected: `reusing whisper.json: ...`, then `diarizing with nemo-speech: CPU` and `<N> speakers in <t> s (<x>x real time) on CPU`, about 80 s at 45×, then `voiceprints of <N> speakers in <t> s`. `w2_logs.txt` lists the finished run's `attemptN` folder, with `nemo-speech.log`, `diarize.nemo.yaml` and `diarization.nemo.json`, and no `.tmp` file. The interrupted runs' folders are gone: nothing names them, so each diarization removes them before its first attempt. On Linux the same sequence on 10 minutes of audio gave exactly this, in 14 s on the CPU.

**8.4. A missing DLL (W3).** Work on a copy of nemo-speech's folder: never rename anything in `C:\m0\nemo`.

```powershell
$NCOPY = "$M0\nemo-copy"
Remove-Item $NCOPY -Recurse -Force -ErrorAction SilentlyContinue
Copy-Item (Split-Path $env:LT_NEMO_SPEECH) $NCOPY -Recurse
Rename-Item "$NCOPY\ggml-base.dll" ggml-base.dll.off
Remove-Item "$M0\out\w3" -Recurse -Force -ErrorAction SilentlyContinue
$t = Get-Date
& $LT transcribe "$M0\core\tests\fixtures\jfk.mp3" -o "$M0\out\w3" --model large-v3-turbo-q8_0 --nemo-speech "$NCOPY\nemo-speech.exe"
"exit code $LASTEXITCODE after $([math]::Round(((Get-Date) - $t).TotalSeconds)) s" | Tee-Object "$M0\out\w3_missing_dll.txt"
(Get-Content "$M0\out\w3\project.json" -Raw -Encoding UTF8 | ConvertFrom-Json).diarization | Format-List | Out-File -Append "$M0\out\w3_missing_dll.txt" -Width 400
cmd /c "$LT devices --nemo-speech $NCOPY\nemo-speech.exe 2>&1" | Tee-Object -Append "$M0\out\w3_missing_dll.txt"
Remove-Item $NCOPY -Recurse -Force
```

Expected, with no dialog box:
- The transcription goes through, then `warning: no speakers: C:\m0\nemo-copy\nemo-speech.exe --version printed no version (exit code 0xC0000135: a DLL it needs is missing (the VC++ runtime?))`, then the words line and `exit code 0`. `jfk.srt` and `jfk.txt` are written, without names.
- `project.json`'s `diarization` holds that reason as its `error`.
- `devices` prints the `gpu:N` lines, then `speakers: nemo-speech cannot list its GPUs: C:\m0\nemo-copy\nemo-speech.exe cannot start: exit code 0xC0000135: a DLL it needs is missing (the VC++ runtime?)`.

If `Rename-Item` finds no `ggml-base.dll`, list the folder with `Get-ChildItem $NCOPY -Name`, and rename another `ggml*.dll` instead. If the speakers are found anyway, Windows found another copy of the DLL, and `where.exe ggml-base.dll` names it.

**8.5. The subtitles and the text with speakers (W5).** On step 7's sample, in its folder. Every run here reuses step 7's audio, transcription and speakers, so each takes a few seconds. First the names and the text file's bytes:

```powershell
$f = "$M0\out\core_sample12"
"cues with a name: $((Select-String '^Speaker [A-H]: ' "$f\sample12.srt" -Encoding UTF8).Count)" | Tee-Object "$M0\out\w5_names.txt"
Get-Content "$f\sample12.txt" -Encoding UTF8 -TotalCount 5 | Tee-Object -Append "$M0\out\w5_names.txt"
$b = [IO.File]::ReadAllBytes("$f\sample12.txt")
"first CR at: $([Array]::IndexOf($b, [byte]13)), starts with a BOM: $($b[0] -eq 0xEF)" | Tee-Object -Append "$M0\out\w5_names.txt"
(Get-Content "$f\project.json" -Raw -Encoding UTF8 | ConvertFrom-Json) | Select-Object speakers, attach | ConvertTo-Json -Depth 4 | Out-File -Append "$M0\out\w5_names.txt"
```

Expected:
- About 55 cues with a name: Linux's transcription of the sample, 1957 words, gave 55 of 221 cues; this one has other words (1965 on 2026-12-08), so the count may differ a little.
- The text starts with a header line, `[00:00:01] Speaker A` on Linux, then a paragraph on one line, a blank line, and the next `[hh:mm:ss] Speaker X` header. In Notepad, the accents show as they should, and its status bar says `Unix (LF)` and `UTF-8`.
- `first CR at: -1` and `starts with a BOM: False`.
- `speakers`: 3, lettered A, B and C, each with its `seconds` and `words`; on Linux 1077, 610 and 254 words. `attach.unlabelled` is small (16 on Linux), and `warnings` in `project.json` has no `have no speaker` line.

Then a copy of the subtitles held open. A player holding `sample12.speakers.srt` open stops Windows from deleting it, and the core must then leave it, not fail. The first two runs make that copy: subtitles without names, edited by hand, then a run with the speakers.

```powershell
& $LT transcribe "$M0\audio\sample12.wav" -o $f --no-speakers
[IO.File]::AppendAllText("$f\sample12.srt", "`n9999`n01:00:00,000 --> 01:00:01,000`nedited by hand`n")
& $LT transcribe "$M0\audio\sample12.wav" -o $f
function Exports { "copy there: $(Test-Path "$f\sample12.speakers.srt"); exports: $(((Get-Content "$f\project.json" -Raw -Encoding UTF8 | ConvertFrom-Json).exports.PSObject.Properties.Name | Sort-Object) -join ', ')" }
Exports | Tee-Object "$M0\out\w5_held.txt"
```

Expected: the second run warns `sample12.srt was edited since it was written: kept as it is; this run's subtitles, with the speakers, are in sample12.speakers.srt; to have sample12.srt written again, delete it and run again`, and its last line names the files that hold its output: `1957 words, ...; subtitles: C:\m0\out\core_sample12\sample12.speakers.srt; text: C:\m0\out\core_sample12\sample12.txt` (with this sample's own counts). `w5_held.txt` says `copy there: True; exports: sample12.speakers.srt, sample12.srt, sample12.txt`. A run that names no one leaves the copy out of date: it removes it. The run after it, with the speakers, writes it again:

```powershell
& $LT transcribe "$M0\audio\sample12.wav" -o $f --no-speakers
Exports | Tee-Object -Append "$M0\out\w5_held.txt"
& $LT transcribe "$M0\audio\sample12.wav" -o $f
Exports | Tee-Object -Append "$M0\out\w5_held.txt"
```

Expected: the first warns `sample12.srt was edited since it was written: kept as it is, without this run's changes; to have it written again, delete it and run again; sample12.speakers.srt, an earlier run's subtitles with the speakers, was removed`, and its last line ends `subtitles: none written (C:\m0\out\core_sample12\sample12.srt kept); text: C:\m0\out\core_sample12\sample12.txt`. The second gives the same warning and last line as the run before them. `w5_held.txt` now ends `copy there: False; exports: sample12.srt, sample12.txt`, then `copy there: True; exports: sample12.speakers.srt, sample12.srt, sample12.txt`. Now hold the copy open, as a player would, then as a program that lets no one read it, and run each time:

```powershell
$h = [IO.File]::Open("$f\sample12.speakers.srt", 'Open', 'Read', 'Read')   # others may read it, not delete it
Remove-Item "$f\sample12.srt"
& $LT transcribe "$M0\audio\sample12.wav" -o $f
Exports | Tee-Object -Append "$M0\out\w5_held.txt"
$h.Close()
$h = [IO.File]::Open("$f\sample12.speakers.srt", 'Open', 'Read', 'None')   # others may not even read it
& $LT transcribe "$M0\audio\sample12.wav" -o $f
Exports | Tee-Object -Append "$M0\out\w5_held.txt"
$h.Close()
& $LT transcribe "$M0\audio\sample12.wav" -o $f
Exports | Tee-Object -Append "$M0\out\w5_held.txt"
```

Expected: the three runs end with the words line and no warning. The first writes `sample12.srt` again, with the names. The first two cannot remove the copy, and keep it with its entry; the third, once it is closed, removes it. The last three lines of `w5_held.txt`: `copy there: True; exports: sample12.speakers.srt, sample12.srt, sample12.txt` twice, then `copy there: False; exports: sample12.srt, sample12.txt`. A run that ends with an error naming `sample12.speakers.srt` is a finding: keep its console lines. Run `$h.Close()` before going on, whatever happened.

**8.6. The settings files (W6).** On step 7's sample, after 8.5; each run reuses everything, so it takes a few seconds. The data folder is step 3's `LT_DATA_DIR`, `C:\m0\data`. First the two templates, then the video's edited as some Windows editors save a file, with a byte order mark and CRLF line ends:

```powershell
$f = "$M0\out\core_sample12"
& $LT settings | Tee-Object "$M0\out\w6_settings.txt"
& $LT settings "$M0\audio\sample12.wav" -o $f | Tee-Object -Append "$M0\out\w6_settings.txt"
$t = [IO.File]::ReadAllText("$f\settings.toml").Replace('# name = "Speaker {letter}"', 'name = "Intervenant {letter}"').Replace("`n", "`r`n")
[IO.File]::WriteAllText("$f\settings.toml", $t, (New-Object Text.UTF8Encoding $true))
cmd /c "$LT transcribe $M0\audio\sample12.wav -o $f 2>&1" | Tee-Object -Append "$M0\out\w6_settings.txt"   # its lines are on stderr
"cues with Intervenant: $((Select-String '^Intervenant [A-H]: ' "$f\sample12.srt" -Encoding UTF8).Count), with Speaker: $((Select-String '^Speaker [A-H]: ' "$f\sample12.srt" -Encoding UTF8).Count)" | Tee-Object -Append "$M0\out\w6_settings.txt"
notepad "$M0\data\settings.toml"
```

Expected:
- The first command prints `C:\m0\data\settings.toml: written, every setting in it commented out at its default; to change one, remove the "# " before its line and edit its value`, then twenty-two lines such as `transcribe.prompt = ""  (default)`, `speakers.name = "Speaker {letter}"  (default)`, `subtitles.max_line = 42  (default)`, `voices.min_speech_ms = 2000  (default)` and `voices.name_min_score = 0.6  (default)`. The second prints the same for `C:\m0\out\core_sample12\settings.toml`.
- The run's first line is `setting speakers.name = "Intervenant {letter}", from C:\m0\out\core_sample12\settings.toml`, then the four `reusing` lines; the subtitles are written again with the new name: about 55 cues with `Intervenant`, none with `Speaker`.
- Notepad shows a commented file that reads as text: the explanations, the accents and the `♪`, `«` and `»` of the `max_line` note show as they should, and its status bar says `Unix (LF)` and `UTF-8`. Close it without saving.

Then a setting under the wrong section, which must stop the run before anything is written, and a name outside code page 1252 (`ł`), listed through a redirected output, which Windows writes in that code page:

```powershell
$before = (Get-Item "$f\sample12.srt").LastWriteTimeUtc
Add-Content "$f\settings.toml" "max_line = 40"
& $LT transcribe "$M0\audio\sample12.wav" -o $f
"exit code $LASTEXITCODE; subtitles untouched: $((Get-Item "$f\sample12.srt").LastWriteTimeUtc -eq $before)" | Tee-Object -Append "$M0\out\w6_settings.txt"
[IO.File]::WriteAllText("$f\settings.toml", "[speakers]`nname = `"G$([char]0x142)os {letter}`"`n")
& $LT settings "$M0\audio\sample12.wav" -o $f > "$M0\out\w6_list.txt"
"exit code $LASTEXITCODE" | Tee-Object -Append "$M0\out\w6_list.txt"
Remove-Item "$f\settings.toml", "$M0\data\settings.toml"
& $LT transcribe "$M0\audio\sample12.wav" -o $f
```

Expected:
- `max_line = 40`, added at the end, falls in the template's last section, `[spellings]`, where a line is a correction of a word. The run prints `error: C:\m0\out\core_sample12\settings.toml: [spellings] max_line = 40: max_line is a setting, and goes under [subtitles]; the spelling list cannot correct the word max_line`, and `w6_settings.txt` ends `exit code 1; subtitles untouched: True`.
- `w6_list.txt` starts `C:\m0\out\core_sample12\settings.toml: there already, left as it is`, then lists the twenty-two settings, with `speakers.name = "G\u0142os {letter}"  (from C:\m0\out\core_sample12\settings.toml)`, and ends `exit code 0`. With the option "Use Unicode UTF-8 for worldwide language support" (ANSI code page 65001), the `ł` shows as it is instead. An exit code of 1 with a `UnicodeEncodeError` is a finding.
- With both files removed, the last run has no `setting` line and the subtitles name `Speaker A` again.

**8.7. Voiceprints (W7).** On step 7's sample, after 8.6. The core makes a speaker's voiceprint with onnxruntime on the CPU only when naming needs it, and keeps none but the samples the user registers, in the voice library. Here one speaker is registered into a library of its own, then its sample, the project's `audio.wav` and `diarization.json` are copied for Linux, and the project is given back its names:

```powershell
$f = "$M0\out\core_sample12"
$keep = $env:LT_DATA_DIR
Remove-Item "$M0\w7" -Recurse -Force -ErrorAction SilentlyContinue
$env:LT_DATA_DIR = "$M0\w7\data"
cmd /c "$LT name $f A Brimvoxel --register 2>&1" | Tee-Object "$M0\out\w7_voiceprints.txt"
Get-Content "$f\diarization.json" -Raw -Encoding UTF8 | ConvertFrom-Json | Select-Object embedding_model, embedding_status, speaker_embeddings | ConvertTo-Json -Depth 3 | Out-File -Append "$M0\out\w7_voiceprints.txt"
Get-ChildItem $env:LT_DATA_DIR -Recurse -Name | Tee-Object -Append "$M0\out\w7_voiceprints.txt"
Remove-Item "$M0\out\w7" -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory "$M0\out\w7" | Out-Null
Copy-Item "$f\audio.wav", "$f\diarization.json", "$f\project.json", "$f\edits.json", "$env:LT_DATA_DIR\voices\*.json" "$M0\out\w7"
$env:LT_DATA_DIR = $keep
Remove-Item "$f\edits.json"
& $LT name $f
```

Expected:
- `name` prints the voiceprints line of A, `voiceprints of 1 speaker in <t> s`, then `a voiceprint is biometric data: register someone's voice only with their agreement` and `A's voiceprint is now a sample of Brimvoxel (new in the voice library)`; then that of the other speakers, which naming compares with Brimvoxel's voice, `voiceprints of <N-1> speakers in <t> s; 1 from the voice library`, and the words line. On Linux, 3 speakers took 2.1 s in all.
- `diarization.json` has no `embedding_model` and no `embedding_status`, and its `speaker_embeddings` are null for each speaker.
- The data folder holds `voices` alone, with one file named with 32 hexadecimal characters and `.json`, and `voices.lock`: no `vectors`.
- The last `name`, with step 3's data folder again and without `edits.json`, names `Speaker A` again.

If step 2 printed no `voices:` line, `name` ends with `error: A has no voiceprint to register: the voices extra is not installed ...` and writes nothing: record it. Linux makes there the voiceprint of the registered speaker from `w7`'s `audio.wav` and `diarization.json`, and compares it with the sample's vector in the person file: the same recording and turns hashes, the same pieces and seconds, and a cosine of 0.9999 or more, mean onnxruntime and the filter banks give Windows Linux's numbers.

**8.8. The voice library (W8).** In a data folder of its own, named with `é` and `日本`, so that the library's files and its lock live under a path outside the ANSI code page. Two projects of `two_voices.mp3`: in the first, speaker A is registered under an invented name; the second, transcribed after, must name A by voice; then its other speaker gets a name, and `name --register` registers every speaker named there at once; the first then asks about that one, whose voiceprint is made from under 10 s of speech. Then the list, a rename, which writes no project: each shows the new name when it is next named; and a removal, after which the project that named that person drops the name. Each transcription takes about a minute; the rest a few seconds.

```powershell
$e = [string][char]0xE9; $jp = [string][char]0x65E5 + [char]0x672C
$keep = $env:LT_DATA_DIR
Remove-Item "$M0\w8" -Recurse -Force -ErrorAction SilentlyContinue
$env:LT_DATA_DIR = "$M0\w8\data-$e-$jp"
$one, $two, $video = "$M0\w8\one", "$M0\w8\two", "$M0\core\tests\fixtures\two_voices.mp3"
& $LT transcribe $video -o $one --model large-v3-turbo-q8_0
cmd /c "$LT name $one A Zorblat --register 2>&1" | Tee-Object "$M0\out\w8_library.txt"
cmd /c "$LT transcribe $video -o $two --model large-v3-turbo-q8_0 2>&1" | Tee-Object -Append "$M0\out\w8_library.txt"
& $LT name $two B "Plorv$e"
cmd /c "$LT name $two --register 2>&1" | Tee-Object -Append "$M0\out\w8_library.txt"
cmd /c "$LT name $one 2>&1" | Tee-Object -Append "$M0\out\w8_library.txt"
cmd /c "$LT voices list 2>&1" | Tee-Object -Append "$M0\out\w8_library.txt"
& $LT voices rename Zorblat "Zorbl$e"
"exit code $LASTEXITCODE" | Tee-Object -Append "$M0\out\w8_library.txt"
function Speakers($f) {
    $p = Get-Content "$f\project.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    "$f`: " + (($p.speakers | ForEach-Object { "$($_.letter) $($_.name) by $($_.by) $($_.score)" }) -join '; ') + "; cues with Zorbl${e}: $((Select-String "^Zorbl${e}: " "$f\two_voices.srt" -Encoding UTF8).Count)" | Tee-Object -Append "$M0\out\w8_library.txt"
}
foreach ($f in $one, $two) { Speakers $f }
foreach ($f in $one, $two) { & $LT name $f; Speakers $f }
Get-ChildItem $env:LT_DATA_DIR -Recurse -Name | Tee-Object -Append "$M0\out\w8_library.txt"
& $LT voices remove "Plorv$e" --yes
"exit code $LASTEXITCODE" | Tee-Object -Append "$M0\out\w8_library.txt"
cmd /c "$LT name $two 2>&1" | Tee-Object -Append "$M0\out\w8_library.txt"
Speakers $two
Get-ChildItem "$env:LT_DATA_DIR\voices" -Name | Tee-Object -Append "$M0\out\w8_library.txt"
$env:LT_DATA_DIR = $keep
```

Expected:
- The first `name` prints `voiceprints of 1 speaker in <t> s`, `a voiceprint is biometric data: register someone's voice only with their agreement`, `A's voiceprint is now a sample of Zorblat (new in the voice library)`, then `voiceprints of 1 speaker in <t> s; 1 from the voice library` (B's, to compare with Zorblat's voice) and the words line.
- The second transcription prints `voiceprints of 1 speaker in <t> s; 1 from the voice library` when NeMo gave the same turns as in `one`, A's voiceprint then being its sample's (`voiceprints of 2 speakers in <t> s` otherwise), then `named by voice: A Zorblat (1.00)`: the same file gives the same voice, so a score other than 1.00 means NeMo or onnxruntime gave other numbers for it the second time; record it.
- `name $two --register` prints `A is not registered: its voice is already a sample of Zorblat` (or, with other turns than `one`'s, adds A's voiceprint as Zorblat's second sample, close to 1.00 against Zorblat's voice), then Q1's line once and `B's voiceprint is now a sample of Plorvé (new in the voice library)`, and the words line. `name $one` then prints `B: is this Plorvé? (1.00); if so: local-transcribe name "C:\m0\w8\one" B "Plorvé", if not: ...`: B's pieces last 9.25 s on Linux, under the 10 s that `voices.name_min_speech_ms` asks of a name by voice. In `w8_library.txt` the console lines may show the `é` as another character, from the console's code page; the files below are what counts.
- `voices list` prints `Plorvé: 1 sample from 1 recording, <N> s of speech` and `Zorblat: 1 sample from 1 recording, <N> s of speech` (2 samples with other turns, still from 1 recording).
- The rename prints `renamed Zorblat to Zorblé; a project shows the new name the next time local-transcribe name or transcribe runs on it`, then `exit code 0`. The first two `Speakers` lines still say `Zorblat`, with no cue with `Zorblé`; after each project's `name`, `one` has `A Zorblé by you` and `B Speaker B by` with a score of 1 or nearly (asked), `two` has `A Zorblé by voice` with a score of 1 or nearly (`by you` if `--register` added its sample) and `B Plorvé by you`, and both have cues with `Zorblé`.
- The data folder holds `voices` with two `<32 hexadecimal>.json` files and `voices.lock`, and no `vectors`. It also holds `engines\nemo\no-downloads`, an empty folder that the core makes to keep nemo-speech from downloading.
- The removal prints `removed Plorvé from the voice library, with the 1 sample of their voice; a project drops the decisions naming them the next time local-transcribe name or transcribe runs on it`, then `exit code 0`. `name $two` then prints `B was named a person since removed from the voice library: that name is dropped` and the words line; `two` has `B Speaker B by` with a score under 0.5, and the `voices` folder holds one `<32 hexadecimal>.json`, `removed.json` and `voices.lock`.

An error naming a path under `data-é-日本`, or a run that waits without end (the lock), is a finding: keep the console lines and copy `C:\m0\w8`.

**8.9. A profile (W9).** In a data folder of its own. The profile's name, `Été`, and its prompt hold accents, inside code page 1252: the name must come whole from PowerShell, as a file's name and back in the messages, and `whisper-server` must count the prompt's tokens as the core does. The run asks for the profile in capitals, `ÉTÉ`. A name is then added to the profile's prompt: the project goes by its own copy, so the last run transcribes nothing. It takes under a minute.

```powershell
$e = [string][char]0xE9; $cap = [string][char]0xC9
$f, $clip = "$M0\out\w9\jfk", "$M0\core\tests\fixtures\jfk.mp3"
$keep = $env:LT_DATA_DIR
Remove-Item "$M0\out\w9" -Recurse -Force -ErrorAction SilentlyContinue
$env:LT_DATA_DIR = "$M0\out\w9\data"
$ete = "${cap}t$e"
$toml = "$env:LT_DATA_DIR\profiles\$ete.toml"
& $LT settings --profile $ete | Tee-Object "$M0\out\w9_profiles.txt"
$t = [IO.File]::ReadAllText($toml).Replace('# prompt = ""', "prompt = `"Zorblat, l'${e}t$e de Quibbix, ${cap}mission Trellum`"").Replace('# speakers = true', 'speakers = false')
[IO.File]::WriteAllText($toml, $t)
& $LT profiles | Tee-Object -Append "$M0\out\w9_profiles.txt"
cmd /c "$LT transcribe $clip -o $f --model large-v3-turbo-q8_0 --profile $($ete.ToUpperInvariant()) 2>&1" | Tee-Object -Append "$M0\out\w9_profiles.txt"
$r = (Get-Content "$f\project.json" -Raw -Encoding UTF8 | ConvertFrom-Json).steps.transcribe
"$($r.prompt_tokens) tokens, cut in $(@(Get-ChildItem "$f\logs" -Recurse -Filter whisper-server.log | Select-String 'initial prompt is too long').Count) logs: $($r.parameters.request.prompt)" | Tee-Object -Append "$M0\out\w9_profiles.txt"
[IO.File]::WriteAllText($toml, $t.Replace('mission Trellum', 'mission Trellum, Vexilo'))
cmd /c "$LT transcribe $clip -o $f --model large-v3-turbo-q8_0 2>&1" | Tee-Object -Append "$M0\out\w9_profiles.txt"
$env:LT_DATA_DIR = $keep
```

Expected, where the accents may show as other characters, from the console's code page (the file's name in Explorer, and `project.json`, are what counts):
- `settings --profile` prints `C:\m0\out\w9\data\profiles\Été.toml: written, every setting in it commented out at its default; to change one, remove the "# " before its line and edit its value`, then the twenty-two settings.
- `profiles` prints `C:\m0\out\w9\data\profiles: 1 profile`, then `Été: transcribe.prompt = "Zorblat, l'été de Quibbix, Émission Trellum", transcribe.speakers = false`.
- The first run starts with `profile Été, from C:\m0\out\w9\data\profiles\Été.toml`, the file's spelling and not the one typed, then a `setting` line for each of the two values, and ends with the words line.
- `20 tokens, cut in 0 logs:`, then the prompt as `profiles` shows it. A log that says `initial prompt is too long` means that `whisper-server` counts more tokens on Windows than the core: a finding, as step 5's test of the count would show too.
- The last run starts with `profile Été, kept by this project; C:\m0\out\w9\data\profiles\Été.toml has changed since: give --profile again to take it as it is now`, then the two `setting` lines, `from the kept profile Été`, and `reusing whisper.json`.

By hand, and only with the bundle's `local-transcribe.exe`: the last check of 8.12.

**8.10. The prompt on the command line (W10).** PowerShell must pass on a long text with accents whole, and `--prompt=`, which the core's messages give for no prompt. First a prompt one token too long, refused before anything is written; then the longest allowed, 223 tokens with accents and a word of 98 letters; then `--prompt=`; then `--prompt ""`, whose empty argument Windows PowerShell 5.1 leaves out. Each run is typed in PowerShell itself, not given to `cmd`, since what PowerShell passes on is what is checked. The longest word allowed, of 100 characters and up to 300 bytes, is in step 5's test of the count.

```powershell
$e = [string][char]0xE9
$f, $clip = "$M0\out\w10", "$M0\core\tests\fixtures\jfk.mp3"
Remove-Item $f, "$M0\out\w10_prompt.txt" -Recurse -Force -ErrorAction SilentlyContinue
$longest = "L'${e}t$e, la cr$([char]0xE8)me, " + ('Zorblat' * 14) + (' x' * 169)
function Asked($what) {
    $code, $r = $LASTEXITCODE, $null
    if (Test-Path "$f\project.json") { $r = (Get-Content "$f\project.json" -Raw -Encoding UTF8 | ConvertFrom-Json).steps.transcribe }
    "${what}: exit code $code; $($r.prompt_tokens) tokens, whole: $($r.parameters.request.prompt -ceq $longest), cut in $(@(Get-ChildItem "$f\logs" -Recurse -Filter whisper-server.log -ErrorAction SilentlyContinue | Select-String 'initial prompt is too long').Count) logs" | Tee-Object -Append "$M0\out\w10_prompt.txt"
}
& $LT transcribe $clip -o $f --model large-v3-turbo-q8_0 --no-speakers --prompt "$longest x"; Asked '224 tokens'
& $LT transcribe $clip -o $f --model large-v3-turbo-q8_0 --no-speakers --prompt $longest; Asked 'the longest'
& $LT transcribe $clip -o $f --model large-v3-turbo-q8_0 --no-speakers --prompt=; Asked '--prompt='
& $LT transcribe $clip -o $f --model large-v3-turbo-q8_0 --no-speakers --prompt ""; Asked 'an empty argument'
```

Expected:
- The first prints `error: this run's options: transcribe.prompt = "L'été, la crème, ZorblatZorblatZorblatZorblatZorblatZorbl...": it is too long for Whisper, which would drop its beginning: remove about 10 of its 455 characters (224 tokens, 223 at most)`, then `224 tokens: exit code 1;  tokens, whole: False, cut in 0 logs`: there is no project.
- The second transcribes: `the longest: exit code 0; 223 tokens, whole: True, cut in 0 logs`. The text it gives does not count: such a prompt may change how it is written, or make Whisper skip speech, which the run then warns of.
- The third prints `transcribing again with prompt = "" (it was "L'été, la crème, ZorblatZorblatZorblatZorblatZorblatZorbl..."); Ctrl+C keeps the transcription there is`, then `--prompt=: exit code 0;  tokens, whole: False, cut in 0 logs`.
- The fourth is recorded only. `exit code 0` with `reusing whisper.json` means that the empty argument got through (PowerShell 7.3 and later); `exit code 2` with `--prompt: expected one argument`, that PowerShell left it out, as Windows PowerShell 5.1 did on 2026-12-16, which is why the messages say `--prompt=`.

**8.11. The Windows bundle, by script (W11 to W18).** The bundle is the zip that a user downloads: the program with its own Python, its own engines, its own ffmpeg, and the DLLs of Microsoft's that they need. The script runs everything through it: the tests, the checks of sections 7 and 8, and those below. What an earlier session installed in `C:\m0` (the venv, the core, the engines, ffmpeg) is neither used nor changed. Only W17 uses it, to compare.

**Before.** In the shared folder, each with its line in `SHA256SUMS.txt`:
- the bundle's zip, such as `local-transcribe-0.3.0-windows-x64.zip`;
- `core.zip`, of the bundle's own commit: here it only gives the tests;
- `pytest.zip`, if there is one: the program that runs the tests. Without it, the script downloads pytest with the installed Python 3.12 (section 7, step 1);
- the models and `audio\sample12.wav`, as in section 1. Those already in `C:\m0` are not copied again.

The script itself, `run_windows_tests.ps1`, is of the same commit, and needs no line. Leave `C:\m0\out` and `C:\m0\ffmpeg` of an earlier session where they are: W17 compares with them. About 2 GB must be free on `C:`, and 2 GB more if the folders `C:\m0\modèles` and `C:\m0\modèles-Ω` of an earlier session are gone: the script stops at once when there is less than it needs.

**The command.** Close the other programs, above all those that use the graphics card. Open "Windows PowerShell" from the Start menu, not as administrator. Paste this line, with the shared folder's drive letter and the zip's name:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\local_transcribe_windows\run_windows_tests.ps1 -Bundle local-transcribe-0.3.0-windows-x64.zip
```

It takes about 10 minutes when the models are in `C:\m0` already. Do not touch the computer meanwhile: windows open and close by themselves. The script asks Windows not to go to sleep, and to open no error box for the programs it starts, since a box waits for a click. It goes on after a check that fails. It stops early only when nothing else could work: the zip is absent, damaged or cannot be unpacked, or the disk is full. It then says so in one sentence.

At the end it shows a table, one line for each step: `OK`, `NOT OK` or `not run`. `C:\m0\out\summary.txt` says what each one saw, and what was expected. The results go to the shared folder, in `results\run-<date>-<time>\`: `out\`, and the folders of W1, W7, W8, W12 and W15. Until the end, its folder `early\` holds the text files of the steps already done.

If `files` or `setup` is not OK and the script does not say `STOPPED EARLY`, let it go on. If nothing moves for 15 minutes, look for a box behind the windows, write down its words and close it. If that does not help, close the PowerShell window: `early\` has what was done. Then run the same command again, with `-Only`, the names of the steps that are left, and `copy`.

**What each step expects.** The most telling come first, right after `files` and `setup`:

| | What it does | Expected |
|---|---|---|
| W11 | Compares every file with the list in `bundle.json`. Runs `--version`. Then looks at which copies of Microsoft's DLLs each program loads during a run with speakers, and during a voiceprint. | No difference. `--version` names every part, and Microsoft's runtime in `runtime\python`. No copy from `System32` in place of one of the bundle's. Python, whisper-server and nemo-speech were each seen at work. |
| W12 | Starts the program as Explorer does for a dropped file: names with `é`, `日本`, `&`, `%` and `!`, then no file at all. | Each time the window waits for Enter. Exit codes 0, 0, 0, then 2. The subtitles are written. |
| W13 | Starts it without a window, as another program would, and reads what it says. | It ends by itself, twice. |
| W15 | Copies the bundle to a folder named `essai é 日本 & 100%`, and runs it there. Then takes one DLL away from nemo-speech. | Exit codes 0, the graphics card, 2 speakers. Then `devices` says that `ggml-base.dll` is missing. |
| `unit` to `w10` | The tests, and the checks of sections 7 and 8, with the bundle's programs. | What those sections say. The tests' counts are those of section 7, steps 4 and 5. |
| W14 | Stops the program's launcher during a transcription, as Task Manager does; then sends Ctrl+Break. | Nothing left running. Exit code 149 for Ctrl+Break. The `helper exit code -1073741510` beside it is no error: Ctrl+Break also ends the helper that sends it. |
| W16 | Takes the command that `voices add` prints for the user, and pastes it in PowerShell. Its path holds `é`, spaces, `&` and `%`. | Exit code 0, and the speaker has the name. |
| W17 | Runs again on an earlier session's project, made with another ffmpeg. | The sound is the same, sample for sample, so the transcription and the speakers are reused. For an `.m4a` file it only records: a few samples may differ by 1. Both sounds are at 16 kHz in mono already, so ffmpeg has no rate to change and no channels to mix: the video of section 8.12 asks that of it. |
| W18 | Looks at which engines made the 12-minute sample, and compares every file again. | The bundle's. No difference: nothing was written in its folder. |
| `byhand` | Prepares `C:\m0\byhand` for section 8.12. It also links the models to `%LOCALAPPDATA%\local-transcribe\models`, where the program looks for them when started by hand, so that it does not download 3.2 GB. | `OK`. If it had to make `%LOCALAPPDATA%\local-transcribe`, it puts the file `made_by_the_tests.txt` there, for the cleaning. |

W11 also prints the version of each of Microsoft's DLLs, in `System32` and in the bundle. This matters on a computer that has them in `System32`: if the bundle lost its own, everything would still work there, and only W11 would tell.

**When W11 is not OK,** send `out\w11_bundle.txt` first: what the other steps say may come from the same fault.
- `missing` or `changed` files: an antivirus may have taken them. Look in Windows Security, Virus & threat protection, Protection history, and note the name it gives. Do not turn it off.
- `1 of them in place of its own`, or more: Windows took Microsoft's DLLs elsewhere. The file names the program and the DLL.
- `never seen at work`: the program ended between two looks, and nothing is known of it. Run the step alone.
- `10 s after the program ended`: something still held the file that the program's words go to. If one of the bundle's programs is named after it, that program was left running: a fault of the core. If it says `nothing`, run the step alone.

To run some steps alone, add `-Only` and their names, as in section 0. The bundle stays unpacked in `C:\m0\bundle`, so `files` and `setup` are not needed again: `-Bundle local-transcribe-0.3.0-windows-x64.zip -Only w11,copy`.

**On 2026-12-16** the bundle of version 0.2.0, of commit `c911998`, ran on the RX 7900 GRE machine: Windows 11 Home 25H2 (build 26200.9974), AMD's driver 32.0.32029.2010, Smart App Control off, Microsoft's DLLs of version 14.51.36247 in `System32`. Every step was `OK`, in 10 minutes.
- W11: the bundle's programs loaded 13 copies of Microsoft's DLLs, each from its own folder: 14.52.37029 for Python and whisper-server, 14.44.35211 for nemo-speech, 14.40.33810 for numpy.
- `unit` and `engine`: the counts of section 7. `sample`: 76.0 s in all, 69.1 s of it for the transcription. Its subtitles, text and `transcript.json` are, byte for byte, those that the core installed from its source made on 2026-12-15.
- W12: the window waited for Enter in the terminal that Windows chose and in Windows Console Host.
- W14: exit code 149, and nothing left running. Here, and in `close` and `kill`, `whisper-server` still looked for speech; in `ctrlc` it had just finished that (section 0).
- W17: the `.m4a` file's samples were the same too.

**The same day**, the bundle of commit `4a840ef` ran on the same computer, then on Windows 11 26H2 (build 26300.10251). Every step was `OK` but two, in 10 minutes.
- W11 was `FAILED`: the script read the program's words just after it ended, when something still held their file (`lt_watch.out`, "used by another process"). No difference with `bundle.json`, and `--version` named every part; which DLLs the programs load was not seen. The script now waits for that file, and writes in `w11_bundle.txt` for how long it was held.
- W17 was `NOT RUN`: no earlier results made with another ffmpeg were in `C:\m0`.
- `close`, `kill`, `ctrlc` and W14: nothing left running, this time with whisper-server transcribing. `sample`: 77 s, and the first run's subtitles, text and `transcript.json`, byte for byte.

**On 2026-12-24** the bundle of version 0.3.0, made for its author's own tests from commit `d3bf3e1`, the first that holds the window, ran on the same computer: Windows 11 Home 26H2 (build 26300.10251), AMD's driver 32.0.32029.2010, Smart App Control off, Microsoft's DLLs of version 14.51.36247 in `System32`. Every step was `OK` but two, in about 10 minutes.
- W6 was `NOT OK`, by a fault of the core's that Linux shows as well. Since the spelling list, the template's last section is `[spellings]`: the line added at the end was refused there with `[spellings] "max_line" = 40: text in double quotes is wanted, the form to write`, which does not say where the setting goes. The exit code was 1, and the subtitles were untouched. The core now says `max_line is a setting, and goes under [subtitles]`, which 8.6 expects, and which ran on Windows the next day (below).
- W17 was `NOT RUN`: no earlier results made with another ffmpeg were in `C:\m0`.
- W11: no difference with `bundle.json`, and the 13 copies of Microsoft's DLLs of 2026-12-16, each from its own folder. No step starts the window: which copies it loads, `msvcp140_2.dll` among them, was not seen.
- `unit` and `engine`: `1006 passed, 298 skipped, 15 deselected`, the counts of section 7 at that commit, and `15 passed`. `sample`: 75 s in all.
- `close`, `kill`, `ctrlc` and W14: nothing left running.

**On 2026-12-25** the bundle of commit `adac80b`, made for its author's own tests with the corrected core, ran seven steps on the same computer, in about 3 minutes: `-Only files,setup,w11,unit,sample,w6,copy`. All were `OK` but W11.
- W6 was `OK`: the line added at the end was refused with `[spellings] max_line = 40: max_line is a setting, and goes under [subtitles]; the spelling list cannot correct the word max_line`, the exit code 1 and the subtitles untouched. Before it, 54 cues began with `Intervenant` and none with `Speaker`.
- `unit`: `1011 passed, 298 skipped, 15 deselected`, the counts of section 7. `sample`: 75 s in all, then 1 s with everything reused.
- W11 was `FAILED`, by a fault of the script: it asked Windows twice for the path of a program it watched, got nothing the second time, most likely because the program had just ended, and stopped on that entry when it listed the DLLs (`Path`, an empty string). No difference with `bundle.json`, `--version` named every part and the bundle's own runtime, and the runs' exit codes were 0. Which DLLs the programs load was not written, so it is not known for this bundle; it differs from the bundle of 2026-12-24 only by its README, files of the core's Python package and the commit it names: no program and no DLL. The script now reads the path once (below).

**The same day**, with the corrected script, the bundle of commit `2219b3b`, which differs from that one only by the commit it names, ran `-Only files,setup,w11,unit,copy` on the same computer, in about 1 minute. All five steps were `OK`.
- W11: no difference with `bundle.json`, and the 13 copies of Microsoft's DLLs of 2026-12-16, each from its own folder and with the same versions. The fault of the run before needs a program that ends between two readings of its path, which a run cannot be made to meet: this one shows that the corrected script reaches its end, not that it met that case again.
- `unit`: `1011 passed, 298 skipped, 15 deselected`.

**The same day**, the package of version 0.3.0 built as a release's is, from commit `fb9f022`, ran the whole script on the same computer: Windows 11 Home 26H2 (build 26300.10251), AMD's driver 32.0.32029.2010, Smart App Control off, Microsoft's DLLs of version 14.51.36247 in `System32`. It is the first of version 0.3.0 run there that is not marked for its author's own tests, and it differs from the bundle of commit `2219b3b` by that alone: the line of its `README.txt` that says so, and the mark and the commit in `bundle.json`. Every step was `OK` but one, in about 10 minutes.
- W17 was `NOT RUN`: no earlier results made with another ffmpeg were in `C:\m0`.
- W11: no difference with `bundle.json`; `--version` named every part and the commit, with no word of own tests; the 13 copies of Microsoft's DLLs of 2026-12-16, each from its own folder and with the same versions.
- `unit` and `engine`: `1011 passed, 298 skipped, 15 deselected`, the counts of section 7, and `15 passed`. `sample`: 77 s in all, then 1 s with everything reused; its subtitles, text and `transcript.json` are, byte for byte, those of 2026-12-24.
- W6: `OK`, with the refusal that the day's first run had. W18: no engine file from outside the package, and no file of its folder changed by the runs.
- `close`, `kill`, `ctrlc` and W14: nothing left running.
- The checks by hand of 8.12 were not done with this package. Of its window, 8.13 says what was seen.

**8.12. The Windows bundle, by hand (W12 again, W19 to W22).** After the script, in this order: the first is worth the most. It takes more than an hour: 64 minutes on 2026-12-16, with some checks left out. Write what you see in `byhand.txt`, in the shared folder's `results`. To copy a window's words, select them with the mouse, then right-click; do not press Enter, which may close the window. Look at what you pasted.

Everything is in `C:\m0\byhand`: the zip, marked as a browser marks a download, and three sound files to drop. Start from a fresh folder: if it holds a `.transcript` folder or `checked` already, run the command of section 8.11 with `-Only byhand` at its end, which empties it and makes it again. **Take this zip, not the one in the shared folder.** That disk is exFAT, which keeps no such mark: with its zip, neither Windows' warning nor the box Unblock can be tried. Then put a copy of a short video of yours there too, with its sound in stereo at 48 kHz, as most videos have: a copy, since the script and the cleaning delete this folder. The sound files are at 16 kHz in mono already, so they do not try all of ffmpeg's work.

**W19. A user's first minutes.** In Explorer, in `C:\m0\byhand`:

| Do | Expected, and what to write down |
|---|---|
| Right-click the zip, Properties. | A box Unblock at the bottom. Leave it unticked, and close. If there is none, check that you are in `C:\m0\byhand`, write it down, and go on. |
| Right-click the zip, Extract All, and take the folder it proposes. | Any error about a path. |
| Open the new folder, then the one inside it: the program is there. Drop the file whose name starts with `réunion` on `local-transcribe.exe`. | Windows may say "Windows protected your PC": copy its words, then More info, Run anyway. Write down whether the file is then transcribed, or only the help shows, and whether a second dialog comes. If Windows says nothing, write that down, and whether "Check apps and files" is on (Windows Security, App & browser control, Reputation-based protection settings). At the end the window says `Press Enter to close this window.` Copy its last three lines. |
| Drop it again. | No dialog. Three lines start with `reusing`. |
| Drop your video. | Subtitles that say what is said in it. Write down yes or no, and nothing of the video. |
| Select two of the files, and drop them together. | `error: one video at a time`, and the window stays. |
| Open the zip itself with a double-click, go into its folder, double-click `local-transcribe.exe` there, and choose Run if Windows asks. | `local-transcribe.exe runs only from its whole folder`, and the window stays. |
| Beside the extracted program, rename `runtime\python\python312.dll`; double-click `local-transcribe.exe`; then give the file its name back. | Windows' own box names `python312.dll`: close it. The program's window should then say `Extract the zip again`. Write down whether it does. |
| Right-click the extracted folder, Scan with Microsoft Defender. Then look at the Protection history. | No threat, or the name and the file. Write down what the history says, or that it is empty. |
| The way that the release's text gives. Make a folder `C:\m0\byhand\checked`, and copy there the zip and `SHA256SUMS` of `C:\m0\byhand`; the list has no `.txt` at its end. In PowerShell, run the two lines below this table. Then right-click that new zip, Properties, tick Unblock, OK; Extract All. Look at the Properties of the `local-transcribe.exe` extracted there, then drop `second.mp3` on it. | The second line prints one line that ends with the zip's name. Red words mean that a file is not there under that name, not that the zip is damaged. The program's Properties show no box Unblock, and Windows shows no dialog when it starts. |

```powershell
cd C:\m0\byhand\checked
Select-String (Get-FileHash local-transcribe-0.3.0-windows-x64.zip).Hash SHA256SUMS
```

**W20. The window closed.** Do this one even if you skip the next. Delete the folder `long.wav.transcript` if it is there, since the program would reuse it, and drop `long.wav`. Once the window says `transcribing` with a number above 0%, close it with its X: at 0%, the graphics card may not have begun. Open Task Manager, Details: after 5 seconds, there is no `whisper-server.exe` and no `python.exe` of the bundle's. Drop the file again: it ends without an error.

**W12 again, in the other terminal.** Windows shows a program's window in "Windows Console Host" or in "Windows Terminal", and the launcher must wait for Enter in both.

1. In Settings, System, For developers (in later versions, Advanced), Terminal, write down what is chosen.
2. Choose Windows Console Host. Do it also when Let Windows decide is chosen: that setting may open Windows Terminal, as Windows did on this computer on 2026-12-11. Only when Windows Console Host is chosen already, choose Windows Terminal.
3. Run the step again, with the command below and the shared folder's drive letter.
4. Drop the `réunion` file once more by hand. The window waits for Enter.
5. Do W20 once more.
6. Choose again what you wrote down.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File E:\local_transcribe_windows\run_windows_tests.ps1 -Bundle local-transcribe-0.3.0-windows-x64.zip -Only w12,copy
```

**The download of the models.** In the other checks, the models are always there. In a new PowerShell window, with the network on, run these lines. They download about 1 GB into `C:\m0\byhand\first`:

```powershell
$env:LT_DATA_DIR = 'C:\m0\byhand\first'
C:\m0\bundle\local-transcribe-0.3.0-windows-x64\local-transcribe.exe transcribe C:\m0\byhand\second.mp3 -o C:\m0\byhand\first\project --model large-v3-turbo-q8_0
```

Expected: `downloading` with a number that climbs to 100%, for `large-v3-turbo-q8_0` and `nemotron-3-diarization-q8_0`, and a transcription without an error. `silero-v6.2.0` comes first, but it is small, and the next one's line covers its own at once. Close that window at the end: the first line holds for it alone.

**W21. A command pasted in cmd.exe.** Open "Command Prompt", and paste these three lines, the first two as well: they keep the invented voice out of your own voice library.

```
set LT_DATA_DIR=C:\m0\byhand\data
set LT_MODELS_DIR=C:\m0\models
C:\m0\bundle\local-transcribe-0.3.0-windows-x64\local-transcribe.exe voices add Zorblat --project C:\m0\out\w11 --speaker A
```

The last line starts with `to name it there:`. Paste what follows these words, in the same window. Expected: a line with the words and the sentences, and no error. From a folder whose name holds a space or an accent, the printed command starts with `& "` and is for PowerShell only: cmd.exe refuses it.

**W22. Signing out.** Delete `long.wav.transcript` and drop `long.wav` once more. Once it says `transcribing` with a number above 0%, write the number down, sign out of Windows, then in again. Open Task Manager, Details, and sort by name. Expected: no line `whisper-server.exe`, and the next drop works.

**A profile on a shortcut**, if there is time left. In PowerShell, run `C:\m0\byhand\<the extracted folder>\local-transcribe-0.3.0-windows-x64\local-transcribe.exe settings --profile podcast`. Make a shortcut to that `local-transcribe.exe`, and add ` transcribe --profile podcast` at the end of its target, in its Properties. Drop `second.mp3` on the shortcut. Expected: the first line is `profile podcast, from ...`. This was never tried: no page for users may promise it before.

**On 2026-12-16** these checks were done on the same computer, with the zip of the shared folder and not the marked one.
- As expected: the file dropped, then dropped again; two files together; the program opened inside the zip; no threat for Defender, whose history is not noted. Extract All took 41 seconds, and put the program two folders deep.
- The release's command printed the zip's line, with `SHA256SUMS.txt`, the shared folder's list, in place of `SHA256SUMS`.
- W21: no error.
- W22: after signing in again, no `whisper-server.exe` was seen, and the next drop worked. How far the run was at signing out is not written down.
- Without `python312.dll`, Windows' box named it. Whether the program's window then said what to do was not written down.
- Not done: Windows' warning and the box Unblock, which that zip could not show; W20; W12 again; a video; the download of the models; the shortcut.

**Later that day**, with the zip of commit `4a840ef`, downloaded from the draft release with Firefox:
- Firefox gave no warning. The zip's Properties had the box Unblock, left unticked. A video dropped on the program: Windows said "Windows protected your PC" (in French), and after More info, Run anyway, the video was transcribed, on the graphics card. Its subtitles say what is said in it.
- W20: closed at 13%; neither `whisper-server.exe` nor `python.exe` was left, and the file dropped again was transcribed without an error.
- The download of the models: as expected, then 1 speaker and the subtitles.
- A copy of `second.mp3` with a name of 120 letters: not refused, and transcribed, with 273 characters in the path of its subtitles. The core refuses such a path, with `Windows allows 259`, only where Windows does not allow long ones.
- The zip with Unblock ticked: the program worked, and Windows showed no box. That proves little: the same program had been allowed once already, and Windows showed its box only that first time.
- The first session's W21 had left its invented voice in the user's own voice library, so its two `set` lines had not been pasted. It was removed.
- Not done: W12 again in the other terminal, and the shortcut.

**Cleaning up.** Give the terminal its first setting back, if you have not. Then, in PowerShell:

```powershell
Remove-Item C:\m0\bundle, C:\m0\bundle-tests, C:\m0\pytest, C:\m0\w12, C:\m0\w15, C:\m0\byhand -Recurse -Force
$data = "$env:LOCALAPPDATA\local-transcribe"
if (Test-Path "$data\made_by_the_tests.txt") { Remove-Item $data -Recurse -Force } else { "$data was there before the tests: left as it is" }
```

The last line deletes the program's data folder only if the tests made it. That takes away the links to the models, not the models of `C:\m0\models`. Leave this line out if you have used the program for yourself since: your voice library and your settings are in that folder. Where the folder was there before, the tests added two things to it: links to the models it did not have, which take no space as long as `C:\m0\models` is there, and `profiles\podcast.toml`, if the check of the shortcut wrote it.

What no check here can tell, since this computer has Microsoft's DLLs and a graphics driver: how the bundle does on a computer without them; on Windows 10; with an NVIDIA or Intel card; where Smart App Control is on; with another antivirus; and with another code page than Western Europe's.

**8.13. The bundle's window (W23).** After the script of 8.11, which leaves the bundle unpacked in `C:\m0\bundle`, pytest in `C:\m0\pytest` and the marked zip in `C:\m0\byhand`. About 45 minutes by hand. The shared folder holds two more files, each with its line in `SHA256SUMS.txt`: `gui.zip`, the `gui\` folder of the bundle's commit (`git archive --format=zip <commit> gui`), and `video\two_voices.mp4`, a short video with two voices. On 2026-12-24 that was the fixture's sound under moving pictures, H.264 and AAC, 1280 by 720: `ffmpeg -f lavfi -i testsrc2=duration=36.97:size=1280x720:rate=25 -i core/tests/fixtures/two_voices.mp3 -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest two_voices.mp4`. Write what you see in `window_byhand.txt`, in the shared folder's `results`: the number of each check, then OK, or what happened. A photo of the screen helps for anything that looks wrong.

**The window's own tests, with the bundle's Python and Qt.** No window shows. In the PowerShell window of the script, one line at a time; `E:` is the shared disk:

```powershell
$S = 'E:\local_transcribe_windows'
$B = 'C:\m0\bundle\local-transcribe-0.3.0-windows-x64'
Remove-Item C:\m0\guitests -Recurse -Force -ErrorAction SilentlyContinue
Expand-Archive $S\gui.zip -DestinationPath C:\m0\guitests -Force
Remove-Item C:\m0\guitests\gui\src -Recurse -Force
cd C:\m0\guitests\gui
$env:QT_QPA_PLATFORM = 'offscreen'
$env:PYTHONPATH = 'C:\m0\pytest'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:LT_DATA_DIR = 'C:\m0\guitests\data'
$old = $env:PATH
$ff = Get-ChildItem C:\m0\ffmpeg -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if ($ff) { $env:PATH = $ff.DirectoryName + ';' + $env:PATH }
cmd /c "$B\runtime\python\python.exe -m pytest -q -rs -p no:cacheprovider > C:\m0\out\gui_tests.txt 2>&1"
Get-Content C:\m0\out\gui_tests.txt -Tail 6
Copy-Item C:\m0\out\gui_tests.txt $S\results\
$env:PATH = $old
Remove-Item Env:QT_QPA_PLATFORM, Env:PYTHONPATH, Env:PYTHONDONTWRITEBYTECODE
cd C:\m0
```

Expected: the last line says `102 passed, 2 skipped`, the two being written for a Unix stop (`a stop is Ctrl+C's signal there`, `a stop ends the run at once there`). Where `C:\m0\ffmpeg` holds no `ffmpeg.exe`, which a run of the script without `-Bundle` puts there, it says `101 passed, 3 skipped`: the test that plays clips has no ffmpeg to make them with. The tests come from `gui.zip` and the window from the bundle, since the zip's own `src` is removed. A failure is a result: the file is kept.

**Starting it.** With its files and the models apart from the user's own:

```powershell
$env:LT_MODELS_DIR = 'C:\m0\models'
$env:LT_DATA_DIR = 'C:\m0\gui-data'
Remove-Item C:\m0\gui-data, C:\m0\gui-try -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force C:\m0\gui-try | Out-Null
$name = "vid$([char]0xE9)o essai.mp4"
Copy-Item $S\video\two_voices.mp4 (Join-Path C:\m0\gui-try $name)
Copy-Item $S\video\two_voices.mp4 C:\m0\gui-try\second.mp4
& $B\local-transcribe-gui.exe
```

The prompt comes back at once, and the window should appear within a few seconds. The last line starts it again, in this same PowerShell window. If no window appears after 20 seconds, `& $B\runtime\python\python.exe -I -B -m local_transcribe_gui` prints why: copy what it prints.

**The checks.** Names of buttons are in English, then in French in brackets.

| | Do | Expected, and what to write down |
|---|---|---|
| G1 | Look at the window. | It shows "Drop videos or a folder here" [Déposez ici des vidéos ou un dossier], in the language of this Windows. No console window opened with it. |
| G2 | From File Explorer, in `C:\m0\gui-try`, drag the file whose name starts with `vid` onto the window. | It is listed at the left, ticked, with its first picture. Its name is right, with its accent. |
| G3 | Press the play button, or the space bar. Click in the timeline under the picture. Press the left and right arrows. | The picture moves and the sound is heard; the video jumps where the click is; the arrows move it by 5 seconds. |
| G4 | Click Transcribe [Transcrire]. | The bottom line names each step, and a bar moves. Write down how long it takes. No console window opens or flashes. At the end the timeline shows two voices in two colours, and the table of voices has two lines. |
| G5 | Drag `second.mp4` onto the window too, leave only it ticked, click Transcribe and, when the bottom line says that it transcribes, Stop [Arrêter]. Then open the Task Manager, tab Details. | It stops within a few seconds. No `whisper-server.exe` and no `nemo-speech.exe` is left. |
| G6 | Click Transcribe again on `second.mp4` and, during the run, close the window with its X; say yes. Then start the window again, drag both videos onto it, and let `second.mp4` be transcribed to its end. | It asks whether to stop the transcription and close. A few seconds later the Task Manager shows no `whisper-server.exe`, `nemo-speech.exe`, `python.exe`, `pythonw.exe` or `local-transcribe-gui.exe`. |
| G7 | Click the first video. In the table of voices, double click a name, type `Zorblat`, press Enter. Tick Keep [Garder] on that line, and agree. Click the small triangle at the end of a line. | The name shows in the table and on the timeline within a few seconds. A box asks for the person's agreement; the tick then stays, greyed, in the middle of its column. The triangle plays that voice. |
| G8 | Click "Read the text..." [Lire le texte...]. Click a time in the text. Select the word `Columbia` with the mouse, type `Colombia` in the second field, click Correct [Corriger]. Click "Copy the text" [Copier le texte] and paste it in Notepad. | A second window shows the text; the video plays from the time clicked. The selected word goes to the first field. The text says `Colombia` in 2 places within a few seconds, and the line under the fields says so. The pasted text is whole, with its accents. |
| G9 | In File Explorer, open the first video's `.transcript` folder and its `settings.toml` with Notepad; near its end, in `"Columbia" = "Colombia"`, change `Colombia` to `Colombie`, and save. In the text's window, select `Houston`, type `Huston`, Correct. Then, for each of the two: Corrections, choose the line, "Take it back" [Annuler la correction]. | The text says `Colombie` and `Huston`, then `Columbia` and `Houston` again. |
| G10 | Click Settings... [Réglages...]. In the file, `C:\m0\gui-data\window.toml`, change the line `# language = "auto"` to `language = "en"`, or `"fr"` on a Windows in English; save, close the window, start it again. Then write `language = fr`, without the quotes; save, start again. Then put the `#` back. | Write down what Windows opens the file with, or whether it asks. The window comes in the other language, Qt's own buttons too. Without the quotes it comes in the language of this Windows, with a red line at its bottom that names line 8 and says to use quotes. |
| G11 | Look at the main window with a transcribed video. | Write down the screen's scale (Settings, Display, Scale), and any text cut or out of place. |
| G12 | Click Details [Détails] after a run. | The lines are readable, with their accents. |
| G13 | Close the window. In `C:\m0\byhand`, right-click the zip, Extract All, Extract. In the new folder, and the one inside it, double click `local-transcribe-gui.exe`. Close the window it shows, without transcribing: started this way it keeps its files with the user's own. | Windows may say "Windows protected your PC": More info, Run anyway. The window appears, with no console window. |

At the end, `Copy-Item C:\m0\gui-data $S\results\window_gui-data -Recurse -Force` and `Copy-Item C:\m0\gui-try\second.mp4.transcript $S\results\window_second_transcript -Recurse -Force` keep the window's own files for the record. `Remove-Item C:\m0\guitests, C:\m0\gui-data, C:\m0\gui-try -Recurse -Force` then cleans up, the kept voice with them; 8.12's lines clean up the rest.

**On 2026-12-24** these checks were done on the RX 7900 GRE machine, right after the script, with the bundle of commit `d3bf3e1`: Windows 11 Home 26H2 (build 26300.10251), in French, a screen of 1080 lines at 100%.
- The window's own tests: `101 passed, 3 skipped`. The test that plays clips found no ffmpeg to make them with, and did not run; playing was seen by hand, in G3.
- G1 to G13 were all as expected. The window came in French, and no console window showed, then or during a run. The video played with its sound. It was transcribed on the graphics card in a few seconds, not measured. Stop, tried twice at different steps, and the window closed during a run left no program behind. The voice kept in G7 then named itself in `second.mp4`, which is a copy of the same video: its `project.json`, among the results, says `from the voice library`.
- G10: Windows opened the file with the editor it has for `.toml` files there. With `language = "en"`, all was in English but the box that opens files, which is Windows' own and follows the system's language.
- G13: Windows showed its warning; after Run anyway, the window came.
- Not tried: a scale other than 100%; a Windows without the media features (Media Foundation), and one without Microsoft's DLLs in `System32`; Windows 10.

**On 2026-12-25**, after the seven steps of 8.11's record of that day, three checks more were done with the window of the bundle of commit `adac80b`, on a new copy of the video and a new data folder. The video was transcribed. `Columbia` was corrected to `Colombia` from the window: the text among the results says it in its 2 places, and the video's `settings.toml` holds that one entry. Then `name` was given as a word to correct, with `nom`: the window refused it with `Cette correction ne peut pas être gardée : [spellings] "name" = "nom": name is a setting, and goes under [speakers]; the spelling list cannot correct the word name`, and nothing of it is in that file.

**The same day**, after the whole script of 8.11's last record, the window of the package built as a release's is, from commit `fb9f022`, was started once from `C:\m0\bundle`, with a new data folder and a new copy of the video. It came with no console window. The video, dropped on it, was transcribed, and the timeline showed two voices in two colours. The note says `R1 OK, R2 OK`; no file of this try was kept. G1 to G13 were not done again with this package: its window's files are those of the bundle of 2026-12-24, byte for byte.

**8.14. What to record.** After the bundle's script (8.11), nothing needs copying: the results are in the shared folder, with 8.12's notes in `results\byhand.txt` and 8.13's in `results\window_byhand.txt` beside them. After 8.1 to 8.10 done by hand, `C:\m0\out` also holds `nemo_doctor_verbose.json`, `nemo_doctor_verbose_stderr.txt`, `nemo_doctor_verbose_exit.txt`, `core_devices_speakers.txt`, `w1_8dot3.txt`, `w1_matrix.txt`, `w1_direct.txt`, `w2\`, `w2_close.txt`, `w2_kill.txt`, `w2_ctrlc.txt`, `w2_logs.txt`, `w3_missing_dll.txt`, `w5_names.txt`, `w5_held.txt`, `w6_settings.txt`, `w6_list.txt`, `w7_voiceprints.txt`, `w7\`, `w8_library.txt`, `w9_profiles.txt`, `w9\`, `w10_prompt.txt` and `w10\`, as well as `w3\`. `C:\m0\w1` holds the nine projects and `C:\m0\w8` the voice library's: copy them too. Note in `core_notes.txt` any dialog box, and the console lines of 8.3's last run. Then copy everything to the shared folder as in section 7, step 9, and add:

```powershell
Copy-Item "$M0\w1" "$SHARE\results" -Recurse -Force
Copy-Item "$M0\w8" "$SHARE\results" -Recurse -Force
```
