<#
.SYNOPSIS
    Runs the core's checks of WINDOWS_TEST.md (sections 1, 7 and 8) with no hand on the keyboard, then copies the
    results to the shared folder.

.DESCRIPTION
    Each step writes what it saw under C:\m0\out (UTF-8), as the sheet names the files, and one line to
    out\summary.txt: OK, CHECK (a value to look at, with what was expected) or FAILED (the step stopped, with why).
    A step that fails does not stop the others. The checks the sheet does by hand are done by the script: closing the
    console the core runs in (a pseudo console of the script's own, closed as a Windows Terminal tab is), killing the
    core, and Ctrl+C (in a console window of its own, sent by a helper process). Notepad's look at the settings file is
    the only check left out.

    It needs Python 3.12 (WINDOWS_TEST.md, section 7, step 1) and the shared folder; everything else it copies,
    unpacks or installs into C:\m0, as the sheet does. A full run takes about 10 minutes. With no -Only, an earlier
    C:\m0\out is renamed out-<its date> first, so that this run's results stand apart.

    The results go to <shared folder>\results\run-<date>-<time>\: out\, and the folders of W1, W7 and W8 (W1 without
    its models folders, which hold links to C:\m0\models).

.PARAMETER Share
    The shared folder; by default the first drive's \local_transcribe_windows.

.PARAMETER Core
    The zip of the core to test, in C:\m0, where the step files copies it from the shared folder if SHA256SUMS.txt
    lists it. By default core.zip: the core\ folder of the commit this script comes from (git archive --format=zip
    <commit> core), the core that the defaults of ExpectUnit and ExpectEngine are for. Another commit's core needs its
    own two.

.PARAMETER Only
    The steps to run, by name, in their own order: files, setup, unit, engine, devices, sample, close, kill, ctrlc,
    accents, proxy, noexe, missingdll, versions, w4, w1, w2, w3, w5, w6, w7, w8, w9, w10, copy. files and setup are
    needed once per new core; the others then run alone. -Only unit,engine,w1,copy reruns the tests and W1.
    With -Bundle: files, setup, w11, w12, w13, w15, then unit to w10 as above, then w14, w16, w17, w18, byhand, copy.

.PARAMETER ExpectUnit
    The start of the unit tests' last line, for the step unit: by default the line predicted for the core of this
    script's commit by core\tests\tools\wincount.py (WINDOWS_TEST.md, section 7, step 4).

.PARAMETER ExpectEngine
    The start of the engine tests' last line, for the step engine (WINDOWS_TEST.md, section 7, step 5).

.PARAMETER Bundle
    The zip of the Windows bundle to try (WINDOWS_TEST.md, section 8.11), which the step files copies from the shared
    folder to C:\m0, and checks against SHA256SUMS.txt. The same checks then run through the bundle's
    local-transcribe.exe, with the bundle's own Python, engines and ffmpeg, and its own checks are added, w11 to w18;
    the most telling come first. -Core then gives the tests alone: it must be the core of the bundle's commit. What an
    earlier run left in C:\m0 (venv, core, engines, ffmpeg) is neither used nor changed, but that w17 compares with its
    ffmpeg and its results. About 10 minutes. The run stops early only when nothing else could work: the zip absent,
    damaged or impossible to unpack, or no disk space. At the end, a table: OK, NOT OK or not run for each step.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File E:\local_transcribe_windows\run_windows_tests.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File E:\local_transcribe_windows\run_windows_tests.ps1 -Only files,setup,unit,engine,w1,copy

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File E:\local_transcribe_windows\run_windows_tests.ps1 -Bundle local-transcribe-0.3.0-windows-x64.zip
#>
param(
    [string]$Share = '',
    [string]$M0 = 'C:\m0',
    [string]$Core = 'core.zip',
    [string[]]$Only = @(),
    [string[]]$Skip = @(),
    [string]$ExpectUnit = '1011 passed, 298 skipped, 15 deselected',
    [string]$ExpectEngine = '15 passed',
    [string]$Bundle = ''
)

$ErrorActionPreference = 'Stop'
# -File passes "a,b" as one string, not as a list
$Only = @($Only | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ })
$Skip = @($Skip | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ })
$Steps = @('files', 'setup', 'unit', 'engine', 'devices', 'sample', 'close', 'kill', 'ctrlc', 'accents', 'proxy',
           'noexe', 'missingdll', 'versions', 'w4', 'w1', 'w2', 'w3', 'w5', 'w6', 'w7', 'w8', 'w9', 'w10', 'copy')
if ($Bundle) {
    $Bundle = Split-Path $Bundle -Leaf   # given with its folder or without: it is looked for in the shared folder
    $Steps = @('files', 'setup', 'w11', 'w12', 'w13', 'w15') + @($Steps | Where-Object { @('files', 'setup', 'copy') -notcontains $_ }) +
             @('w14', 'w16', 'w17', 'w18', 'byhand', 'copy')
}
foreach ($s in $Only + $Skip) { if ($Steps -notcontains $s) { throw "unknown step $s; the steps are: $($Steps -join ', ')" } }

# Built from their code points: this file is ASCII, which Windows PowerShell reads in the ANSI code page
$E = [string][char]0xE9                                    # e acute, inside code page 1252
$JP = [string][char]0x65E5 + [char]0x672C                  # nihon, outside it
$EGRAVE = [string][char]0xE8                               # e grave
$ECAPITAL = [string][char]0xC9                             # capital e acute
$OMEGA = [string][char]0x3A9                               # capital omega
$LSTROKE = [string][char]0x142                             # l with stroke, outside 1252

$Utf8 = New-Object Text.UTF8Encoding $false
# The core writes to a pipe in the ANSI code page: read it so, and write the files in UTF-8
$Ansi = [Text.Encoding]::GetEncoding([Globalization.CultureInfo]::CurrentCulture.TextInfo.ANSICodePage)
$SavedOutputEncoding = [Console]::OutputEncoding
[Console]::OutputEncoding = $Ansi

$Out = Join-Path $M0 'out'
$BIN = Join-Path $M0 'whisper-vulkan-win-x64-140136e'
$PY = Join-Path $M0 'venv\Scripts\python.exe'
$LT = Join-Path $M0 'venv\Scripts\local-transcribe.exe'
$Sample = Join-Path $M0 'audio\sample12.wav'
$CoreDir = Join-Path $M0 'core'
$NemoExe, $FfmpegDir = '', ''   # Set-Env gives them
if ($Bundle) {
    $Root = Join-Path $M0 ('bundle\' + [IO.Path]::GetFileNameWithoutExtension($Bundle))
    $BIN = Join-Path $Root 'engines\whisper'
    $PY = Join-Path $Root 'runtime\python\python.exe'
    $LT = Join-Path $Root 'local-transcribe.exe'
    $CoreDir = Join-Path $M0 'bundle-tests\core'   # its tests alone; C:\m0\core stays what C:\m0\venv runs
}
$Jfk = Join-Path $CoreDir 'tests\fixtures\jfk.mp3'
$TwoVoices = Join-Path $CoreDir 'tests\fixtures\two_voices.mp3'
$Small = 'large-v3-turbo-q8_0'
# The models folders of the step accents, and what it copies there: 1 GB in each
$AccentFolders = @((Join-Path $M0 "mod${EGRAVE}les"), (Join-Path $M0 "mod${EGRAVE}les-$OMEGA"))
$AccentModels = @('ggml-large-v3-turbo-q8_0.bin', 'ggml-silero-v6.2.0.bin', 'Nemotron-3-Diarization.q8_0.gguf', 'voxceleb_resnet34_LM.onnx')

# With -Bundle: the step that runs, what each step that ran came to, and why the rest is left out, if it is
$Current = ''
$Outcomes = @{}
$Stopped = ''
$Titles = @{
    files = 'the files, copied and checked'; setup = 'the bundle and the tests, unpacked'
    w11 = 'the bundle is whole, and loads its own Microsoft DLLs'; w12 = 'a file dropped on the program'
    w13 = 'started with no window'; w15 = 'from a folder with a difficult name'
    unit = 'the unit tests'; engine = 'the engine tests'; devices = 'the graphics cards'
    sample = 'the 12-minute sample, twice'; close = 'its window closed'; kill = 'the core killed'; ctrlc = 'Ctrl+C'
    accents = 'models folders with accents'; proxy = 'a dead proxy'; noexe = 'a server named without .exe'
    missingdll = 'a DLL missing beside whisper-server'; versions = 'the versions of Windows and of the drivers'
    w4 = 'nemo-speech and the graphics cards'; w1 = 'folder names, nine runs'; w2 = 'no nemo-speech left behind'
    w3 = 'a DLL missing beside nemo-speech'; w5 = 'subtitles and text with speakers'; w6 = 'the settings files'
    w7 = 'a voiceprint'; w8 = 'the voice library'; w9 = 'a profile'; w10 = 'the prompt on the command line'
    w14 = 'the launcher killed, and Ctrl+Break'; w16 = 'a printed command, pasted'
    w17 = 'an earlier project, with the new ffmpeg'; w18 = 'the engines that ran, and the files again'
    byhand = 'what the checks by hand need'; copy = 'the results, copied'
}

function Selected([string]$Name) {
    if (($Skip -contains $Name) -or ($Steps -notcontains $Name)) { return $false }
    if ($script:Stopped -and $Name -ne 'copy') { return $false }
    return ($Only.Count -eq 0) -or ($Only -contains $Name)
}

function Write-Text([string]$Name, [string[]]$Lines, [switch]$Append) {
    # A file of out\, in UTF-8 with LF line ends
    $path = Join-Path $Out $Name
    New-Item -ItemType Directory -Force (Split-Path $path) | Out-Null
    $text = ($Lines -join "`n") + "`n"
    if ($Append) { [IO.File]::AppendAllText($path, $text, $Utf8) } else { [IO.File]::WriteAllText($path, $text, $Utf8) }
}

function Note([string]$Step, [string]$Status, [string]$What) {
    $line = '{0,-10} {1,-6} {2}' -f $Step, $Status, $What
    try { Write-Text 'summary.txt' $line -Append } catch { Write-Host "not written in summary.txt: $($_.Exception.Message)" }
    $color = 'Yellow'
    if ($Status -eq 'OK') { $color = 'Green' } elseif ($Status -eq 'FAILED') { $color = 'Red' }
    Write-Host $line -ForegroundColor $color
    # For the table: one line that is not OK is enough, and w2-close counts for w2. NOT RUN leaves the step out of it
    $key = if ($script:Current) { $script:Current } else { $Step }
    if ($Status -eq 'OK') {
        if (-not $script:Outcomes.ContainsKey($key)) { $script:Outcomes[$key] = 'OK' }
    } elseif ($Status -ne 'NOT RUN') {
        $script:Outcomes[$key] = 'NOT OK'
    }
}

function Give-Up([string]$Step, [string]$Why) {
    # Nothing else could work: the steps after this one are left out, but for the copy of the results
    $script:Stopped = $Why
    Note $Step 'FAILED' $Why
}

function Check([string]$Step, [bool]$Ok, [string]$What, [string]$Expected) {
    if ($Ok) { Note $Step 'OK' $What } else { Note $Step 'CHECK' "$What (expected: $Expected)" }
}

function Run-Native([string]$Exe, [string[]]$Arguments, [string]$Log = '', [switch]$Append, [switch]$Quiet) {
    # Runs `Exe` with `Arguments`, its stdout and stderr together: shown as they come (but with -Quiet) and written to
    # out\<Log>. Returns its exit code and its lines.
    $lines = New-Object System.Collections.Generic.List[string]
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'   # a line on stderr is not an error of the script
    $global:LASTEXITCODE = -1
    try {
        & $Exe @Arguments 2>&1 | ForEach-Object {
            # A line on stderr comes as an error record; "$_" of an empty one is "System...RemoteException"
            if ($_ -is [System.Management.Automation.ErrorRecord]) { $s = $_.Exception.Message } else { $s = "$_" }
            $lines.Add($s)
            if (-not $Quiet) { Write-Host $s }
        }
        $code = $global:LASTEXITCODE
    } finally {
        $ErrorActionPreference = $saved
    }
    if ($Log) {
        Write-Text $Log (@("> $Exe $($Arguments -join ' ')") + $lines.ToArray() + @("exit code $code")) -Append:$Append
    }
    return New-Object PSObject -Property @{ Code = $code; Lines = $lines.ToArray() }
}

function LT([string[]]$Arguments, [string]$Log = '', [switch]$Append) {
    if ($Bundle -and -not (Test-Path $LT)) {
        # Taken by an antivirus, say, which w11 tells: what the launcher starts still runs, and the trip is not lost
        return Run-Native $PY (@('-I', '-B', '-m', 'local_transcribe') + $Arguments) $Log -Append:$Append
    }
    return Run-Native $LT $Arguments $Log -Append:$Append
}

function Read-Json([string]$Path) {
    return Get-Content $Path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Count-CutPrompts([string]$Folder) {
    # How many of whisper-server's logs in the project `Folder` say that it dropped the beginning of the prompt
    $logs = @(Get-ChildItem (Join-Path $Folder 'logs') -Recurse -Filter whisper-server.log)
    if (-not $logs.Count) { throw "no whisper-server.log under $Folder" }
    return @($logs | Select-String -Pattern 'initial prompt is too long').Count
}

function Count-Running([string]$Name) {
    return @(Get-Process $Name -ErrorAction SilentlyContinue).Count
}

function Stop-Engines {
    foreach ($n in 'whisper-server', 'nemo-speech') {
        Get-Process $n -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }
}

function Stop-Core([string]$Folder) {
    # The core's launcher and Python left by a check in a window, found by their output folder
    Get-CimInstance Win32_Process -Filter "Name = 'local-transcribe.exe' OR Name = 'python.exe'" |
        Where-Object { $_.CommandLine -and $_.CommandLine.Contains($Folder) } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

function Set-Env {
    # Section 7, step 3. With -Bundle, no variable names an engine: the bundle must find its own
    if ($Bundle) {
        $script:NemoExe = Join-Path $Root 'engines\nemo\bin\nemo-speech.exe'
        $script:FfmpegDir = Join-Path $Root 'engines\ffmpeg'
        foreach ($v in 'LT_WHISPER_SERVER', 'LT_NEMO_SPEECH', 'LT_FFMPEG_DIR', 'PYTHONPATH', 'PYTHONHOME', 'PYTHONDONTWRITEBYTECODE') {
            Remove-Item "Env:$v" -ErrorAction SilentlyContinue
        }
    } else {
        $env:LT_WHISPER_SERVER = Join-Path $BIN 'whisper-server.exe'
        $nemo = Get-ChildItem (Join-Path $M0 'nemo') -Recurse -Filter nemo-speech.exe -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($nemo) { $env:LT_NEMO_SPEECH = $nemo.FullName } else { Remove-Item Env:LT_NEMO_SPEECH -ErrorAction SilentlyContinue }
        $ff = Get-ChildItem (Join-Path $M0 'ffmpeg') -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($ff) { $env:LT_FFMPEG_DIR = $ff.DirectoryName }
        $script:NemoExe, $script:FfmpegDir = $env:LT_NEMO_SPEECH, $env:LT_FFMPEG_DIR
    }
    $env:LT_MODELS_DIR = Join-Path $M0 'models'
    $env:LT_DATA_DIR = Join-Path $M0 'data'
    foreach ($v in 'LT_VOICES_DIR', 'LT_REQUIRE_ENGINE', 'HTTP_PROXY', 'HTTPS_PROXY') {
        Remove-Item "Env:$v" -ErrorAction SilentlyContinue
    }
}

function Set-TestEnv {
    # With -Bundle, for the test suite alone, which looks for no bundle: where pytest, the engines and ffmpeg are. Set-Env
    # undoes it
    if (-not $Bundle) { return }
    $env:PYTHONPATH = Join-Path $M0 'pytest'
    $env:PYTHONDONTWRITEBYTECODE = '1'   # the bundle must stay as it was unpacked
    $env:LT_WHISPER_SERVER = Join-Path $BIN 'whisper-server.exe'
    $env:LT_NEMO_SPEECH = $NemoExe
    $env:LT_FFMPEG_DIR = $FfmpegDir
}

function Dll-Version([string]$Path) {
    # As the core says it: the numbers of the file, not its text, which some files have otherwise
    $dll = Get-Item -LiteralPath $Path -ErrorAction SilentlyContinue
    if (-not $dll) { return 'none' }
    $v = $dll.VersionInfo
    return "$($v.FileMajorPart).$($v.FileMinorPart).$($v.FileBuildPart).$($v.FilePrivatePart)"
}

function System-Runtime {
    # Microsoft's runtime as another program, or Windows, installed it: what a bundle without its own would load
    $found = foreach ($name in 'msvcp140.dll', 'msvcp140_1.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcomp140.dll') {
        "$name $(Dll-Version (Join-Path $env:SystemRoot "System32\$name"))"
    }
    return "Microsoft's runtime in System32: $($found -join ', ')"
}

function Run-Unattended {
    # Until this process ends: the computer does not go to sleep, as it does when nobody touches it; and a program started
    # from here that lacks a DLL, or crashes, ends with an error code, where Windows would open a box and wait for a click
    Add-Type -Name Unattended -Namespace LtCheck -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint state);
[DllImport("kernel32.dll")] public static extern uint GetErrorMode();
[DllImport("kernel32.dll")] public static extern uint SetErrorMode(uint mode);
'@
    [void][LtCheck.Unattended]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS and ES_SYSTEM_REQUIRED
    [void][LtCheck.Unattended]::SetErrorMode([uint32]([LtCheck.Unattended]::GetErrorMode() -bor 0x8003))   # the core's, proc.py
}

function Results-Folder { return Join-Path $Share ('results\run-' + $RunStart.ToString('yyyy-MM-dd-HHmm')) }

function Copy-Early {
    # After each step, the text files it wrote: should the run be cut short, the shared folder has them already
    try {
        $early = Join-Path (Results-Folder) 'early'
        New-Item -ItemType Directory -Force $early | Out-Null
        Copy-Item (Join-Path $Out '*.txt') $early -Force
    } catch { }   # the step copy says it, if the folder is gone
}

function Step([string]$Name, [scriptblock]$Body) {
    if (-not (Selected $Name)) { return }
    Write-Host ''
    Write-Host "=== $Name ($(Get-Date -Format 'HH:mm:ss')) ===" -ForegroundColor Cyan
    Set-Location $M0
    $script:Current = $Name
    try {
        & $Body
    } catch {
        Note $Name 'FAILED' ("{0} (script line {1})" -f $_.Exception.Message, $_.InvocationInfo.ScriptLineNumber)
    }
    $script:Current = ''
    Set-Location $M0
    Stop-Engines   # none left for the next step, whatever happened
    if ($Bundle -and $Share -and $Name -ne 'copy') { Copy-Early }
}

# --- Windows of their own, for the checks the sheet does by hand -------------------------------------------------

# Sends Ctrl+C to the console of the process -ProcessId, as a key press in it would: run in a process of its own, since
# it leaves its own console to attach to that one
$CtrlCHelper = @'
param([int]$ProcessId)
Add-Type -Name ConsoleApi -Namespace LtCheck -MemberDefinition @"
[DllImport("kernel32.dll", SetLastError = true)] public static extern bool FreeConsole();
[DllImport("kernel32.dll", SetLastError = true)] public static extern bool AttachConsole(uint processId);
[DllImport("kernel32.dll", SetLastError = true)] public static extern bool SetConsoleCtrlHandler(IntPtr handler, bool add);
[DllImport("kernel32.dll", SetLastError = true)] public static extern bool GenerateConsoleCtrlEvent(uint ctrlEvent, uint processGroupId);
"@
[void][LtCheck.ConsoleApi]::FreeConsole()
if (-not [LtCheck.ConsoleApi]::AttachConsole([uint32]$ProcessId)) { exit 2 }
[void][LtCheck.ConsoleApi]::SetConsoleCtrlHandler([IntPtr]::Zero, $true)   # this process ignores the one it sends
if (-not [LtCheck.ConsoleApi]::GenerateConsoleCtrlEvent(0, 0)) { exit 3 }
Start-Sleep -Milliseconds 500
exit 0
'@

# Presses Enter in the console of the process -ProcessId, or sends Ctrl+Break to it: run in a process of its own, as
# $CtrlCHelper. Ctrl+Break reaches that process too, and Windows PowerShell may stop in its debugger there, for an answer
# that never comes: so C# ends the process as soon as the event is sent, and Act-OnConsole does not wait for ever
$ConsoleHelper = @'
param([int]$ProcessId, [string]$Action)
$ErrorActionPreference = 'Stop'   # an error then gives exit code 1, not 0
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
namespace LtCheck
{
    public static class OtherConsole
    {
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct Record   // an INPUT_RECORD that holds a KEY_EVENT_RECORD
        {
            public short EventType, Padding; public int KeyDown; public short Repeat, VirtualKey, ScanCode;
            public char Character; public int ControlKeys;
        }
        [DllImport("kernel32.dll")] static extern bool FreeConsole();
        [DllImport("kernel32.dll")] static extern bool AttachConsole(uint processId);
        [DllImport("kernel32.dll")] static extern bool GenerateConsoleCtrlEvent(uint signal, uint processGroupId);
        [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
        [DllImport("kernel32.dll")] static extern bool TerminateProcess(IntPtr process, uint exitCode);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
        static extern IntPtr CreateFileW(string name, uint access, uint share, IntPtr security, uint creation, uint flags, IntPtr template);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
        static extern bool WriteConsoleInputW(IntPtr input, Record[] records, int count, out int written);

        static uint Enter()
        {
            IntPtr input = CreateFileW("CONIN`$", 0xC0000000, 3, IntPtr.Zero, 3, 0, IntPtr.Zero);
            if (input == new IntPtr(-1)) return 3;
            Record[] records = new Record[2];
            for (int i = 0; i < 2; i++)
            {
                records[i].EventType = 1; records[i].KeyDown = 1 - i; records[i].Repeat = 1;
                records[i].VirtualKey = 13; records[i].ScanCode = 28; records[i].Character = (char)13;
            }
            int written;
            return WriteConsoleInputW(input, records, 2, out written) && written == 2 ? 0u : 4u;
        }

        public static void Act(int processId, string action)
        {
            uint code = 2;
            FreeConsole();
            if (AttachConsole((uint)processId))
                code = action != "break" ? Enter() : GenerateConsoleCtrlEvent(1, 0) ? 0u : 5u;
            TerminateProcess(GetCurrentProcess(), code);
        }
    }
}
"@
[LtCheck.OtherConsole]::Act($ProcessId, $Action)
'@

# A pseudo console of the script's own (Windows' ConPTY, which Windows Terminal is built on), to start the core in and
# close: closing it is what closing a Windows Terminal tab does, and its programs get the close event a window's X
# button sends. Windows decides where a console window opens (a window of conhost, or Windows Terminal's), so the script
# would have none of its own to close. C# 5: what Windows PowerShell 5.1's Add-Type compiles. After Microsoft's ConPTY
# sample (MiniTerm).
$PtySource = @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace LtCheck
{
    public class Pty
    {
        [StructLayout(LayoutKind.Sequential)]
        struct Coord { public short X; public short Y; }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct StartupInfo
        {
            public int cb; public string lpReserved; public string lpDesktop; public string lpTitle;
            public int dwX; public int dwY; public int dwXSize; public int dwYSize;
            public int dwXCountChars; public int dwYCountChars; public int dwFillAttribute; public int dwFlags;
            public short wShowWindow; public short cbReserved2; public IntPtr lpReserved2;
            public IntPtr hStdInput; public IntPtr hStdOutput; public IntPtr hStdError;
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct StartupInfoEx { public StartupInfo StartupInfo; public IntPtr lpAttributeList; }

        [StructLayout(LayoutKind.Sequential)]
        struct ProcessInformation { public IntPtr hProcess; public IntPtr hThread; public int dwProcessId; public int dwThreadId; }

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool CreatePipe(out IntPtr readPipe, out IntPtr writePipe, IntPtr attributes, int size);
        [DllImport("kernel32.dll")]
        static extern int CreatePseudoConsole(Coord size, IntPtr input, IntPtr output, uint flags, out IntPtr console);
        [DllImport("kernel32.dll")]
        static extern void ClosePseudoConsole(IntPtr console);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool InitializeProcThreadAttributeList(IntPtr list, int count, int flags, ref IntPtr size);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool UpdateProcThreadAttribute(IntPtr list, uint flags, IntPtr attribute, IntPtr value, IntPtr size,
                                                     IntPtr previous, IntPtr returnSize);
        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        static extern bool CreateProcessW(string application, StringBuilder commandLine, IntPtr processAttributes,
                                          IntPtr threadAttributes, bool inheritHandles, uint creationFlags,
                                          IntPtr environment, string currentDirectory, ref StartupInfoEx startupInfo,
                                          out ProcessInformation information);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool CloseHandle(IntPtr handle);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool ReadFile(IntPtr file, byte[] buffer, int count, out int read, IntPtr overlapped);

        const uint ExtendedStartupInfoPresent = 0x00080000;
        const int StartfUseStdHandles = 0x00000100;
        static readonly IntPtr ProcThreadAttributePseudoConsole = new IntPtr(0x00020016);

        IntPtr console, inputWrite, outputRead;
        public int ProcessId;

        public static Pty Start(string commandLine, string folder)
        {
            Pty pty = new Pty();
            IntPtr inputRead, outputWrite;
            if (!CreatePipe(out inputRead, out pty.inputWrite, IntPtr.Zero, 0)
                || !CreatePipe(out pty.outputRead, out outputWrite, IntPtr.Zero, 0))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "CreatePipe failed");
            Coord size = new Coord();
            size.X = 120;
            size.Y = 30;
            int result = CreatePseudoConsole(size, inputRead, outputWrite, 0, out pty.console);
            CloseHandle(inputRead);   // the pseudo console keeps copies of its own
            CloseHandle(outputWrite);
            if (result != 0) throw new Win32Exception(result, "CreatePseudoConsole failed");
            // Its output is read and dropped: unread, it would fill the pipe and stop the console, and its closing
            Thread drain = new Thread(pty.Drain);
            drain.IsBackground = true;
            drain.Start();
            IntPtr listSize = IntPtr.Zero;
            InitializeProcThreadAttributeList(IntPtr.Zero, 1, 0, ref listSize);   // fails, giving the size
            IntPtr list = Marshal.AllocHGlobal(listSize);
            if (!InitializeProcThreadAttributeList(list, 1, 0, ref listSize))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "InitializeProcThreadAttributeList failed");
            if (!UpdateProcThreadAttribute(list, 0, ProcThreadAttributePseudoConsole, pty.console, new IntPtr(IntPtr.Size),
                                           IntPtr.Zero, IntPtr.Zero))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "UpdateProcThreadAttribute failed");
            StartupInfoEx info = new StartupInfoEx();
            info.StartupInfo.cb = Marshal.SizeOf(typeof(StartupInfoEx));
            // No standard handle of this process: else a console program takes them, not the pseudo console's
            info.StartupInfo.dwFlags = StartfUseStdHandles;
            info.lpAttributeList = list;
            ProcessInformation process;
            if (!CreateProcessW(null, new StringBuilder(commandLine), IntPtr.Zero, IntPtr.Zero, false,
                                ExtendedStartupInfoPresent, IntPtr.Zero, folder, ref info, out process))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "CreateProcess failed");
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
            pty.ProcessId = process.dwProcessId;
            return pty;
        }

        void Drain()
        {
            byte[] buffer = new byte[4096];
            int read;
            while (ReadFile(outputRead, buffer, buffer.Length, out read, IntPtr.Zero) && read > 0) { }
        }

        public void Close()
        {
            if (console != IntPtr.Zero)
            {
                ClosePseudoConsole(console);
                console = IntPtr.Zero;
            }
        }
    }
}
'@

function Start-InWindow([string]$Name, [string[]]$Arguments) {
    # The core with `Arguments`, in a classic console window of its own (conhost, whatever the default terminal), its
    # lines in out\<Name>.log. Returns the window's process and the core launcher's (local-transcribe.exe).
    $log = Join-Path $Out "$Name.log"
    $quoted = ($Arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $line = 'cmd.exe /c ""' + $LT + '" ' + $quoted + ' > "' + $log + '" 2>&1"'
    $window = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\conhost.exe') -ArgumentList $line -PassThru
    $launcher = Find-Launcher $Arguments[-1] $log
    return New-Object PSObject -Property @{ Window = $window; Pty = $null; Launcher = $launcher; Log = $log }
}

function Start-InPty([string]$Name, [string[]]$Arguments) {
    # The core with `Arguments`, in a pseudo console of the script's own (see $PtySource), its lines in out\<Name>.log
    if (-not ('LtCheck.Pty' -as [type])) { Add-Type -TypeDefinition $PtySource -Language CSharp }
    $log = Join-Path $Out "$Name.log"
    $quoted = ($Arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $line = 'cmd.exe /c ""' + $LT + '" ' + $quoted + ' > "' + $log + '" 2>&1"'
    $pty = [LtCheck.Pty]::Start($line, $M0)
    $launcher = Find-Launcher $Arguments[-1] $log
    return New-Object PSObject -Property @{ Window = $null; Pty = $pty; Launcher = $launcher; Log = $log }
}

function Find-Launcher([string]$Folder, [string]$Log) {
    # The core's launcher (local-transcribe.exe) that writes to `Folder`, held so that its exit code can be read
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        $found = Get-CimInstance Win32_Process -Filter "Name = 'local-transcribe.exe'" |
            Where-Object { $_.CommandLine -and $_.CommandLine.Contains($Folder) } | Select-Object -First 1
        if ($found) {
            $launcher = Get-Process -Id $found.ProcessId -ErrorAction SilentlyContinue
            if ($launcher) { [void]$launcher.Handle; return $launcher }
        }
    }
    throw "the core did not start (see $Log)"
}

function Count-Core([string]$Folder) {
    # The core's Python processes that write to `Folder`
    return @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -and $_.CommandLine.Contains($Folder) }).Count
}

function Wait-Engine([string]$Engine, [string]$Folder, [int]$Seconds) {
    # Until `Engine` runs (and for whisper-server, transcribes: its log in `Folder` shows progress under 100%, where the
    # warm-up, one second of silence, shows 100% alone); false after `Seconds`
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ((Count-Running $Engine) -gt 0) {
            if ($Engine -ne 'whisper-server') { Start-Sleep 3; return $true }
            $logs = Get-ChildItem (Join-Path $Folder 'logs') -Recurse -Filter whisper-server.log -ErrorAction SilentlyContinue
            foreach ($l in $logs) {
                # Get-Content reads a file the server still writes; Select-String -Path may not
                if (Get-Content $l.FullName -ErrorAction SilentlyContinue | Select-String -Pattern 'progress = +[0-9]{1,2}%' -Quiet) {
                    Start-Sleep 2
                    return $true
                }
            }
        }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Send-CtrlC($Started) {
    $helper = Join-Path $env:TEMP 'lt_ctrl_c.ps1'
    [IO.File]::WriteAllText($helper, $CtrlCHelper, $Utf8)
    $p = Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden -PassThru -Wait -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$helper`"", '-ProcessId', $Started.Launcher.Id)
    return $p.ExitCode
}

function Act-OnConsole([int]$ProcessId, [string]$Action) {
    # $ConsoleHelper on the console of the process `ProcessId`: enter or break. Returns what became of the helper
    $helper = Join-Path $env:TEMP 'lt_console.ps1'
    [IO.File]::WriteAllText($helper, $ConsoleHelper, $Utf8)
    $p = Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden -PassThru -ArgumentList @(
        '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', "`"$helper`"", '-ProcessId', $ProcessId, '-Action', $Action)
    [void]$p.Handle   # held so that its exit code can be read
    if ($p.WaitForExit(30000)) { return "helper exit code $($p.ExitCode)" }
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    return 'helper stopped after 30 s'
}

function Window-Check([string]$Step, [string]$Engine, [string]$Action, [string]$Name, [string[]]$Arguments,
                      [string]$CheckFile, [switch]$Fresh) {
    # One of the sheet's checks by hand: the core started in a window of its own, `Action` (close, kill, ctrlc, ctrlbreak,
    # or launcher: local-transcribe.exe killed, not the core) once `Engine` works, then how many of `Engine` are left. The
    # last of `Arguments` is the output folder; with -Fresh it is emptied first, so that no log of an earlier run sets
    # the action off early
    $folder = $Arguments[-1]
    Stop-Core $folder
    Stop-Engines
    if ($Fresh) { Remove-Item $folder -Recurse -Force -ErrorAction SilentlyContinue }
    if ($Action -eq 'close') {
        try {
            $started = Start-InPty $Name $Arguments
        } catch {
            Stop-Core $folder
            Write-Text $CheckFile "not run: $($_.Exception.Message)"
            Note $Step 'CHECK' "not run: the core could not be started in a pseudo console: $($_.Exception.Message)"
            return
        }
    } else {
        $started = Start-InWindow $Name $Arguments
    }
    if (-not (Wait-Engine $Engine $folder 300)) {
        if ($started.Window) { Stop-Process -Id $started.Window.Id -Force -ErrorAction SilentlyContinue }
        if ($started.Pty) { $started.Pty.Close() }
        Stop-Core $folder
        throw "$Engine did not get to work within 300 s (see $($started.Log))"
    }
    $how = ''
    if ($Action -eq 'close') {
        $started.Pty.Close()
        # Windows gives a program 5 s to end after a close: when the engine and the core ended, up to 15 s
        $t0 = Get-Date
        $engineGone, $coreGone = $null, $null
        while (((Get-Date) - $t0).TotalSeconds -lt 15 -and ($engineGone -eq $null -or $coreGone -eq $null)) {
            $s = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
            if ($engineGone -eq $null -and (Count-Running $Engine) -eq 0) { $engineGone = $s }
            if ($coreGone -eq $null -and (Count-Core $folder) -eq 0) { $coreGone = $s }
            Start-Sleep -Milliseconds 250
        }
        $how = 'its console closed'
        if ($engineGone -ne $null) { $how += "; $Engine ended after $engineGone s" }
        if ($coreGone -ne $null) { $how += "; the core after $coreGone s" } else { $how += '; the close did not reach the core: still running after 15 s' }
    } elseif ($Action -eq 'kill') {
        $corePid = (Get-CimInstance Win32_Process -Filter "Name = '$Engine.exe'" | Select-Object -First 1).ParentProcessId
        Stop-Process -Id $corePid -Force
        $how = "killed the core, process $corePid"
        Start-Sleep 2
    } elseif ($Action -eq 'launcher') {
        Stop-Process -Id $started.Launcher.Id -Force
        Start-Sleep 2
        $coreLeft = Count-Core $folder
        $how = "killed the launcher, process $($started.Launcher.Id); Python processes left: $coreLeft"
    } elseif ($Action -eq 'ctrlbreak') {
        $how = "Ctrl+Break sent ($(Act-OnConsole $started.Launcher.Id 'break'))"
        if (-not $started.Launcher.WaitForExit(60000)) { $how += '; the core did not end within 60 s' }
        Start-Sleep 2
    } else {
        $sent = Send-CtrlC $started
        $how = "Ctrl+C sent (helper exit code $sent)"
        if (-not $started.Launcher.WaitForExit(60000)) { $how += '; the core did not end within 60 s' }
        Start-Sleep 2
    }
    $left = Count-Running $Engine
    $line = "$Engine left: $left"
    if ($Action -eq 'ctrlc' -or $Action -eq 'ctrlbreak') {
        $code = if ($started.Launcher.HasExited) { $started.Launcher.ExitCode } else { 'none, still running' }
        $line = "exit code $code, $line"
    }
    Write-Text $CheckFile @($line, $how)
    $cancelled = (Test-Path $started.Log) -and (Select-String -Path $started.Log -Pattern '^cancelled' -Quiet)
    if ($started.Window) { Stop-Process -Id $started.Window.Id -Force -ErrorAction SilentlyContinue }
    if ($started.Pty) { $started.Pty.Close() }
    Stop-Core $folder
    Stop-Engines
    if ($Action -eq 'ctrlc') {
        Check $Step (($left -eq 0) -and ($code -eq 130) -and $cancelled) "$line, 'cancelled' printed: $cancelled" 'exit code 130, 0 left, cancelled'
    } elseif ($Action -eq 'ctrlbreak') {
        Check $Step (($left -eq 0) -and ($code -eq 149)) "$line ($how)" 'exit code 149, 0 left'
    } elseif ($Action -eq 'launcher') {
        Check $Step (($left -eq 0) -and ($coreLeft -eq 0)) "$line ($how)" "$Engine left: 0, Python processes left: 0"
    } elseif ($Action -eq 'close') {
        Check $Step (($left -eq 0) -and $coreGone -ne $null) "$line ($how)" "$Engine left: 0, the core ended"
    } else {
        Check $Step ($left -eq 0) "$line ($how)" "$Engine left: 0"
    }
}

# --- A bundle's own checks (-Bundle) -----------------------------------------------------------------------------

function Bundle-Differences {
    # The bundle's files against those its bundle.json lists, with their sha256: a line for each difference
    $want = @{}
    foreach ($p in (Read-Json (Join-Path $Root 'bundle.json')).files.PSObject.Properties) { $want[($p.Name -replace '/', '\')] = $p.Value }
    $sha = [Security.Cryptography.SHA256]::Create()
    foreach ($path in [IO.Directory]::GetFiles($Root, '*', [IO.SearchOption]::AllDirectories)) {
        $name = $path.Substring($Root.Length + 1)
        if ($name -eq 'bundle.json') { continue }
        if (-not $want.ContainsKey($name)) { "not in bundle.json: $name"; continue }
        try {
            $stream = [IO.File]::OpenRead($path)
            try { $got = [BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '' } finally { $stream.Close() }
            if ($got -ne $want[$name]) { "changed: $name" }   # -ne ignores case
        } catch { "cannot be read: ${name}: $($_.Exception.Message)" }   # an antivirus refuses it, say
        $want.Remove($name)
    }
    $want.Keys | ForEach-Object { "missing: $_" }
}

function Unseen-Programs($Seen) {
    # Those of the bundle's programs that Watch-Runtimes never saw with a DLL that each must load, from anywhere
    $wanted = @{ 'runtime\python\python.exe' = 'msvcp140_1.dll'; 'engines\whisper\whisper-server.exe' = 'vcomp140.dll'
                 'engines\nemo\bin\nemo-speech.exe' = 'vcomp140.dll' }
    foreach ($program in $wanted.Keys) {
        $start, $end = "$(Join-Path $Root $program)|", "\$($wanted[$program])"
        if (-not @($Seen.Keys | Where-Object { $_.StartsWith($start, [StringComparison]::OrdinalIgnoreCase) -and $_.EndsWith($end, [StringComparison]::OrdinalIgnoreCase) }).Count) { Split-Path $program -Leaf }
    }
}

function Still-Running {
    # The bundle's programs that are running, for a message. Each .Path is read once, as in Watch-Runtimes
    $left = @(Get-Process -Name 'local-transcribe', 'python', 'whisper-server', 'nemo-speech', 'ffmpeg' -ErrorAction SilentlyContinue |
        ForEach-Object { $program = $_.Path; if ($program -and $program.StartsWith($Root, [StringComparison]::OrdinalIgnoreCase)) { "$($_.Name) $($_.Id)" } })
    if ($left.Count) { $left -join ', ' } else { 'nothing' }
}

function Read-Ended([string]$Path, [string]$Log) {
    # The lines of a file that a program wrote before it ended. Something may still hold the file for a moment, as on
    # 2026-12-16: waited for, and said in `Log`. Held for longer, it may be by a program that the bundle left running
    $start, $first = (Get-Date), $null
    while ($true) {
        $lines = $null
        try { $lines = [IO.File]::ReadAllLines($Path, $Ansi) } catch { $why = $_.Exception.Message }
        $waited = ((Get-Date) - $start).TotalSeconds
        if ($null -ne $lines) {
            if ($first) { Write-Text $Log ('{0} was held for {1:0.0} s after the program ended; then running from the bundle: {2}' -f (Split-Path $Path -Leaf), $waited, $first) -Append }
            return $lines
        }
        if (-not $first) { $first = Still-Running }
        if ($waited -ge 10) { throw "$why 10 s after the program ended; still running from the bundle: $(Still-Running)" }
        Start-Sleep -Milliseconds 200
    }
}

function Watch-Runtimes([string[]]$Arguments, [string]$Log, $Seen) {
    # Runs the bundle's program, and looks all along at which copies of Microsoft's runtime its processes hold: each a
    # "program|DLL" added to the hashtable `Seen`. Returns its exit code
    $stdout, $stderr = (Join-Path $env:TEMP 'lt_watch.out'), (Join-Path $env:TEMP 'lt_watch.err')
    $line = ($Arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $p = Start-Process -FilePath $LT -ArgumentList $line -NoNewWindow -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    [void]$p.Handle   # held so that its exit code can be read
    $deadline = (Get-Date).AddSeconds(900)
    while (-not $p.HasExited -and (Get-Date) -lt $deadline) {
        foreach ($q in @(Get-Process -Name 'python', 'whisper-server', 'nemo-speech' -ErrorAction SilentlyContinue)) {
            try {
                # Read once: each .Path asks Windows again, and the second answer can be empty, most likely for a
                # process that has just ended. On 2026-12-25 that made a key with no program, on which w11 stopped
                $exe = $q.Path
                if (-not $exe -or -not $exe.StartsWith($Root, [StringComparison]::OrdinalIgnoreCase)) { continue }
                foreach ($m in $q.Modules) {
                    if ($m.FileName -and $m.ModuleName -match '^(msvcp|vcruntime|vcomp|concrt)\d') { $Seen["$exe|$($m.FileName)"] = $true }
                }
            } catch { }   # it was starting or ending: the next look finds it, or it is gone
        }
        Start-Sleep -Milliseconds 50
    }
    $code = 'none, stopped after 900 s'
    if ($p.HasExited) { $code = $p.ExitCode } else { Stop-Process -Id $p.Id -Force; Start-Sleep 2 }
    $said = @(Read-Ended $stdout $Log) + @(Read-Ended $stderr $Log)
    Write-Text $Log (@("> local-transcribe.exe $line") + $said + "exit code $code") -Append
    $said | ForEach-Object { Write-Host $_ }
    return $code
}

function Drop([string]$Line, [switch]$OldConsole) {
    # Starts the launcher with the command line `Line` as Explorer does for a file dropped on it: alone on a new console,
    # in the default terminal, or with -OldConsole in conhost's window. Once its Python has ended, says whether the
    # launcher still waits, presses Enter there, and reads its exit code
    if ($OldConsole) {
        [void](Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\conhost.exe') -ArgumentList ('"' + $LT + '" ' + $Line) -PassThru)
        $launcher = Find-Launcher $LT 'no log: a window of its own'
    } else {
        $options = @{ FilePath = $LT; PassThru = $true }   # no -NoNewWindow nor redirection: started by the shell
        if ($Line) { $options.ArgumentList = $Line }
        $launcher = Start-Process @options
        [void]$launcher.Handle   # held so that its exit code can be read
    }
    $deadline = (Get-Date).AddSeconds(300)
    $started = $false
    $quiet = 0
    # Three looks without its Python once it was seen; fifteen when it was not, as it may have come and gone in between
    while (-not $launcher.HasExited -and (Get-Date) -lt $deadline -and $quiet -lt $(if ($started) { 3 } else { 15 })) {
        Start-Sleep -Milliseconds 500
        if ((Count-Core $Root) -gt 0) { $started = $true; $quiet = 0 } else { $quiet++ }
    }
    $waits = -not $launcher.HasExited
    $sent = 'Enter not sent'
    if ($waits) { $sent = "Enter sent, $(Act-OnConsole $launcher.Id 'enter')" }
    $ended = $launcher.WaitForExit(15000)
    $code = if ($ended) { $launcher.ExitCode } else { 'none, still running' }
    if (-not $ended) { Stop-Process -Id $launcher.Id -Force -ErrorAction SilentlyContinue }
    return New-Object PSObject -Property @{ Waits = $waits; Enter = $sent; Code = $code }
}

function Show-Table {
    # What each step came to, on the screen and in out\table.txt
    $lines = @()
    foreach ($name in $Steps) {
        if ($Only.Count -and $Only -notcontains $name) { continue }
        $state = if ($script:Outcomes.ContainsKey($name)) { $script:Outcomes[$name] } else { 'not run' }
        $lines += '{0,-11} {1,-8} {2}' -f $name, $state, $Titles[$name]
    }
    if ($script:Stopped) { $lines += @('', "STOPPED EARLY: $($script:Stopped)") }
    try { Write-Text 'table.txt' $lines } catch { Write-Host "table.txt is not written: $($_.Exception.Message)" }
    foreach ($line in $lines) {
        $color = 'Gray'
        if ($line -match '^\S+ +OK ') { $color = 'Green' } elseif ($line -match '^\S+ +NOT OK ' -or $line -match '^STOPPED') { $color = 'Red' }
        Write-Host $line -ForegroundColor $color
    }
}

function Enough-Space($Sums) {
    # Whether C:\m0's disk has room for the files not there yet, the copies of the step accents, and 1.5 GB more; if not,
    # the run stops
    $needed = 1.5GB
    foreach ($line in $Sums) {
        $rel = $line.Substring(66) -replace '/', '\'
        $src, $dst = (Get-Item (Join-Path $Share $rel) -ErrorAction SilentlyContinue), (Get-Item (Join-Path $M0 $rel) -ErrorAction SilentlyContinue)
        if ($src -and (-not $dst -or $dst.Length -ne $src.Length)) { $needed += $src.Length }
    }
    if (Selected 'accents') {
        foreach ($d in $AccentFolders) {
            foreach ($m in $AccentModels) {
                if (Test-Path (Join-Path $d $m)) { continue }
                $model = Get-Item (Join-Path $Share "models\$m"), (Join-Path $M0 "models\$m") -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($model) { $needed += $model.Length }
            }
        }
    }
    $disk = [IO.Path]::GetPathRoot($M0)
    $free = (New-Object IO.DriveInfo $disk).AvailableFreeSpace
    $room = '{0:N1} GB free on {1}, {2:N1} GB needed' -f ($free / [math]::Pow(2, 30)), $disk, ($needed / [math]::Pow(2, 30))
    Write-Host $room
    if ($free -ge $needed) { return $true }
    Give-Up 'files' "not enough disk space: $room"
    return $false
}

function Bring-Bundle {
    # The bundle's zip in C:\m0, copied from the shared folder if it is not there. Returns why it cannot be used, or ''
    $zip = Join-Path $M0 $Bundle
    if (-not (Test-Path $zip) -and $Share -and (Test-Path (Join-Path $Share $Bundle))) { Copy-Item (Join-Path $Share $Bundle) $zip }
    if (-not (Test-Path $zip)) {
        $others = @(Get-ChildItem "$Share\*", "$M0\*" -Filter 'local-transcribe-*.zip' -ErrorAction SilentlyContinue | ForEach-Object { $_.Name } | Sort-Object -Unique)
        return "$Bundle is neither in the shared folder nor in $M0$(if ($others.Count) { "; there: $($others -join ', ')" })"
    }
    $line = @(Get-Content (Join-Path $M0 'SHA256SUMS.txt') -ErrorAction SilentlyContinue | Where-Object { $_ -match '^[0-9a-fA-F]{64} [ *]' -and $_.Substring(66).Trim() -eq $Bundle })
    if ($line.Count -and (Get-FileHash $zip -Algorithm SHA256).Hash -ne $line[0].Substring(0, 64)) {
        return "$zip is damaged, or is not the one that SHA256SUMS.txt lists: copy it to the shared folder again, with its line"
    }
    return ''
}

function Unpack-Bundle([string]$Zip, [string]$Folder) {
    # Expand-Archive takes back everything when one file fails, as one that an antivirus refuses does: then file by file,
    # going on without those. Returns a line for each that failed
    try {
        Expand-Archive $Zip -DestinationPath $Folder -Force
        return
    } catch {
        "Expand-Archive: $($_.Exception.Message)"
    }
    Add-Type -AssemblyName 'System.IO.Compression', 'System.IO.Compression.FileSystem'
    $archive = [IO.Compression.ZipFile]::OpenRead($Zip)
    try {
        foreach ($entry in $archive.Entries) {
            $path = Join-Path $Folder ($entry.FullName -replace '/', '\')
            try {
                New-Item -ItemType Directory -Force (Split-Path $path) | Out-Null
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $path, $true)
            } catch {
                "$($entry.FullName): $($_.Exception.Message)"
            }
        }
    } finally { $archive.Dispose() }
}

function Setup-Bundle {
    # The bundle; the tests of -Core's zip, without its src\, since the core that runs is the bundle's; and pytest, which
    # the bundle does not have: from pytest.zip if the shared folder gave one, else through the installed Python's pip
    $log = 'core_setup.txt'
    $fault = Bring-Bundle
    if ($fault) { Give-Up 'setup' $fault; return }
    $folder = Join-Path $M0 'bundle'
    Stop-Core $Root   # a run whose window was closed may have left one, which holds the files to delete
    Stop-Engines
    Start-Sleep 1
    Remove-Item $folder -Recurse -Force -ErrorAction SilentlyContinue   # no file of an earlier one left
    $t = Get-Date
    $failed = @(Unpack-Bundle (Join-Path $M0 $Bundle) $folder)
    $seconds = [math]::Round(((Get-Date) - $t).TotalSeconds)
    Write-Text $log (@("$Bundle unpacked in $seconds s, $($failed.Count) errors") + $failed)
    if (-not (Test-Path $PY)) {
        Give-Up 'setup' "$Bundle cannot be unpacked to ${Root}: $(($failed + 'it holds no runtime\python\python.exe')[0])"
        return
    }
    $made = (Read-Json (Join-Path $Root 'bundle.json')).commit
    $commit = 'none'
    try {
        $tests = Split-Path $CoreDir
        Remove-Item $tests -Recurse -Force -ErrorAction SilentlyContinue
        $zip = Join-Path $M0 $Core
        Expand-Archive $zip -DestinationPath $tests -Force
        Remove-Item (Join-Path $CoreDir 'src') -Recurse -Force
        $z = [IO.File]::ReadAllBytes($zip)   # git archive ends the zip with the commit id, as its comment
        $commit = [Text.Encoding]::ASCII.GetString($z, $z.Length - 40, 40)
        Write-Text 'core_commit.txt' $commit
    } catch { Write-Text $log "the tests: $($_.Exception.Message)" -Append }
    $version = 'none'
    try {
        $folder = Join-Path $M0 'pytest'
        Remove-Item $folder -Recurse -Force -ErrorAction SilentlyContinue
        $ready = Join-Path $M0 'pytest.zip'
        if (Test-Path $ready) {
            Expand-Archive $ready -DestinationPath $folder -Force
        } else {
            [void](Run-Native 'py' @('-3.12', '-m', 'pip', 'install', '--target', $folder, 'pytest>=8') $log -Append -Quiet)
        }
        Set-Env
        Set-TestEnv
        $version = @((Run-Native $PY @('-c', 'import pytest; print(pytest.__version__)') $log -Append).Lines)[-1]
    } catch { Write-Text $log "pytest: $($_.Exception.Message)" -Append }
    Set-Env
    $runtime = System-Runtime
    Write-Text 'core_voices_runtime.txt' $runtime
    Check 'setup' ($failed.Count -eq 0 -and $made -eq $commit -and $version -match '^\d+\.') "bundle of commit $made, unpacked in $seconds s with $($failed.Count) errors; tests of commit $commit; pytest $version; $runtime" 'no error, the bundle and the tests of one commit, a version of pytest'
}

# --- The run -----------------------------------------------------------------------------------------------------

if (-not $Share) {
    $drive = Get-PSDrive -PSProvider FileSystem |
        Where-Object { $_.Root -and (Test-Path (Join-Path $_.Root 'local_transcribe_windows')) } | Select-Object -First 1
    if ($drive) { $Share = Join-Path $drive.Root 'local_transcribe_windows' }
}
if ((Selected 'files') -or (Selected 'copy')) {
    if (-not $Share -or -not (Test-Path $Share)) { throw 'no shared folder found: give it with -Share <drive>:\local_transcribe_windows' }
}
New-Item -ItemType Directory -Force $M0 | Out-Null
if ($Only.Count -eq 0 -and (Test-Path $Out)) {
    $was = 'out-' + (Get-Item $Out).LastWriteTime.ToString('yyyy-MM-dd-HHmmss')
    try {
        Rename-Item $Out $was
        Write-Host "the earlier results are now in $M0\$was"
    } catch {
        $Out = Join-Path $M0 ('results-' + (Get-Date).ToString('yyyy-MM-dd-HHmmss'))   # a program has a file of out\ open
        Write-Host "$M0\out cannot be renamed ($($_.Exception.Message)): this run writes to $Out"
    }
}
New-Item -ItemType Directory -Force $Out | Out-Null
$RunStart = Get-Date
Write-Text 'summary.txt' @("run of $($RunStart.ToString('yyyy-MM-dd HH:mm')); steps: $(if ($Only.Count) { $Only -join ', ' } else { 'all' })$(if ($Skip.Count) { '; skipped: ' + ($Skip -join ', ') })$(if ($Bundle) { "; bundle: $Bundle" })")
if ($Bundle) {
    try { Run-Unattended } catch { Write-Host "Windows may go to sleep during the run, or wait at an error box: $($_.Exception.Message)" }
    $global:ProgressPreference = 'SilentlyContinue'   # the bar slows Expand-Archive, which reads this one alone
}

Step 'files' {
    # Section 1: the shared folder's files to C:\m0 (those already there and whole are kept), then their sha256
    Copy-Item (Join-Path $Share 'SHA256SUMS.txt') $M0 -Force
    $sums = @(Get-Content (Join-Path $M0 'SHA256SUMS.txt') | Where-Object { $_ -match '^[0-9a-fA-F]{64} [ *]' })
    if ($Bundle -and -not (Enough-Space $sums)) { return }
    $report = @()
    $bad = 0
    foreach ($line in $sums) {
        $want, $rel = $line.Substring(0, 64), ($line.Substring(66) -replace '/', '\')
        $src, $dst = (Join-Path $Share $rel), (Join-Path $M0 $rel)
        $got = 'missing'
        if ((Test-Path $dst) -and (Test-Path $src) -and (Get-Item $dst).Length -eq (Get-Item $src).Length) {
            $got = (Get-FileHash $dst -Algorithm SHA256).Hash
        }
        if ($got -ne $want -and (Test-Path $src)) {
            Write-Host "copying $rel"
            New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
            Copy-Item $src $dst -Force
            $got = (Get-FileHash $dst -Algorithm SHA256).Hash
        }
        $state = 'OK'
        if ($got -eq 'missing') { $state = 'MISSING' } elseif ($got -ne $want) { $state = 'WRONG' }   # -ne ignores case
        if ($state -ne 'OK') { $bad++ }
        $report += ('{0,-7} {1}' -f $state, $rel)
    }
    if ($Bundle -and -not ($report -like "* $Bundle")) {
        $bad++
        $report += "NOT LISTED in SHA256SUMS.txt, so not checked: $Bundle"
        if (Test-Path (Join-Path $Share $Bundle)) { Copy-Item (Join-Path $Share $Bundle) $M0 -Force }
    }
    Write-Text 'hashes.txt' $report
    $report | ForEach-Object { Write-Host $_ }
    if ($Bundle) {   # it has its own engines: the step setup unpacks it
        $fault = Bring-Bundle
        if ($fault) { Give-Up 'files' $fault } else { Check 'files' ($bad -eq 0) "$($sums.Count) files, $bad not OK" 'every file OK' }
        return
    }
    # Section 1's and section 6's unpacking, when not done yet
    if (-not (Test-Path (Join-Path $BIN 'whisper-server.exe'))) {
        Expand-Archive (Join-Path $M0 'whisper-vulkan-win-x64-140136e.zip') -DestinationPath $M0 -Force
        Get-ChildItem $BIN | Unblock-File
    }
    if (-not (Get-ChildItem (Join-Path $M0 'nemo') -Recurse -Filter nemo-speech.exe -ErrorAction SilentlyContinue)) {
        Expand-Archive (Join-Path $M0 'nemo-speech-0.3.1-windows-x86_64-vulkan.zip') -DestinationPath (Join-Path $M0 'nemo') -Force
        Get-ChildItem -Recurse (Join-Path $M0 'nemo') | Unblock-File
    }
    Check 'files' ($bad -eq 0) "$($sums.Count) files, $bad not OK" 'every file OK'
}

Step 'setup' {
    if ($Bundle) { Setup-Bundle; return }
    # Section 7, step 2: the venv, the core of -Core, the voices extra and ffmpeg
    $version = Run-Native 'py' @('-3.12', '--version') 'core_setup.txt'   # not $py: names ignore case, $PY is the venv's
    if ($version.Code -ne 0) { throw 'Python 3.12 is not installed: winget install -e --id Python.Python.3.12 (section 7, step 1)' }
    if (-not (Test-Path $PY)) { [void](Run-Native 'py' @('-3.12', '-m', 'venv', (Join-Path $M0 'venv')) 'core_setup.txt' -Append) }
    $zip = Join-Path $M0 $Core
    if (-not (Test-Path $zip)) { throw "$zip is not there: run the step files first" }
    Remove-Item (Join-Path $M0 'core') -Recurse -Force -ErrorAction SilentlyContinue   # no file of an earlier core left
    Expand-Archive $zip -DestinationPath $M0 -Force
    $z = [IO.File]::ReadAllBytes($zip)   # git archive ends the zip with the commit id, as its comment
    $commit = [Text.Encoding]::ASCII.GetString($z, $z.Length - 40, 40)
    Write-Text 'core_commit.txt' $commit
    $pip = @(
        (Run-Native $PY @('-m', 'pip', 'install', '-e', (Join-Path $M0 'core[test]')) 'core_setup.txt' -Append -Quiet),
        (Run-Native $PY @('-m', 'pip', 'install', 'numpy>=2,<3', 'kaldi-native-fbank>=1.23') 'core_setup.txt' -Append -Quiet),
        (Run-Native $PY @('-m', 'pip', 'install', '--no-deps', 'onnxruntime>=1.23,<1.24') 'core_setup.txt' -Append -Quiet))
    $voices = Run-Native $PY @('-c', "import numpy, kaldi_native_fbank, onnxruntime; print('voices:', onnxruntime.__version__, kaldi_native_fbank.__version__, numpy.__version__)") 'core_setup.txt' -Append
    $runtime = "msvcp140.dll in System32: $(Test-Path "$env:SystemRoot\System32\msvcp140.dll"), msvcp140_1.dll: $(Test-Path "$env:SystemRoot\System32\msvcp140_1.dll")"
    Write-Text 'core_voices_runtime.txt' (@($runtime) + $voices.Lines)
    if (-not (Get-ChildItem (Join-Path $M0 'ffmpeg') -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue)) {
        $ff = 'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest'
        [void](Run-Native 'curl.exe' @('-fsSL', '-o', (Join-Path $M0 'ffmpeg-lgpl.zip'), "$ff/ffmpeg-master-latest-win64-lgpl.zip") 'core_setup.txt' -Append)
        [void](Run-Native 'curl.exe' @('-fsSL', '-o', (Join-Path $M0 'ffmpeg-checksums.sha256'), "$ff/checksums.sha256") 'core_setup.txt' -Append)
        $want = (Select-String -Path (Join-Path $M0 'ffmpeg-checksums.sha256') -Pattern ' ffmpeg-master-latest-win64-lgpl\.zip$').Line.Split(' ')[0]
        if ((Get-FileHash (Join-Path $M0 'ffmpeg-lgpl.zip')).Hash -ne $want) { throw 'the ffmpeg zip does not match its checksum: run the step again' }
        Expand-Archive (Join-Path $M0 'ffmpeg-lgpl.zip') -DestinationPath (Join-Path $M0 'ffmpeg') -Force
    }
    Set-Env
    $ok = (($pip | Where-Object { $_.Code -ne 0 }).Count -eq 0) -and ($voices.Lines -match '^voices: ').Count -gt 0
    Check 'setup' $ok "commit $commit; $($version.Lines[-1]); $(($voices.Lines | Select-Object -Last 1)); $runtime" 'pip without error and a voices: line'
}

Set-Env
if (-not (Test-Path $LT) -and ($Steps | Where-Object { (Selected $_) -and @('files', 'setup', 'versions', 'copy') -notcontains $_ })) {
    Note 'setup' 'FAILED' "$LT is not there: run the step setup first$(if ($Bundle) { '; if it ran, an antivirus may have taken the file' })"
}

# With -Bundle alone, the most telling checks, first (section 8.11): should the rest be cut short, these are done

Step 'w11' {
    # The bundle is whole and names itself, and its programs load its own copies of Microsoft's runtime although System32
    # has some: the version alone would not tell, the path does. The voiceprint puts onnxruntime in python.exe
    $log = 'w11_bundle.txt'
    $runtime = System-Runtime
    Write-Host $runtime
    $differences = @(Bundle-Differences)
    Write-Text $log (@($runtime, "differences with bundle.json: $($differences.Count)") + $differences)
    if (-not (Test-Path $LT)) { throw "$LT is not there; $($differences.Count) differences with bundle.json, such as: $(($differences | Select-Object -First 5) -join ', ')" }
    $about = Read-Json (Join-Path $Root 'bundle.json')
    $r = LT @('--version') $log -Append
    $names = @("local-transcribe $($about.version)") + @($about.components | ForEach-Object { "$($_.name) $($_.version)" })
    $unnamed = @($names | Where-Object { $r.Lines -notcontains $_ })
    $own = Join-Path $Root 'runtime\python\msvcp140.dll'
    $named = $r.Lines -contains "Visual C++ runtime $(Dll-Version $own), $own"
    $o = Join-Path $Out 'w11'
    Remove-Item $o, (Join-Path $Out 'w11_data') -Recurse -Force -ErrorAction SilentlyContinue
    $keep = $env:LT_DATA_DIR
    $env:LT_DATA_DIR = Join-Path $Out 'w11_data'
    $seen = @{}
    try {
        $codes = @((Watch-Runtimes @('transcribe', $TwoVoices, '-o', $o, '--model', $Small) $log $seen),
                   (Watch-Runtimes @('voices', 'add', 'Zorblat', '--project', $o, '--speaker', 'A') $log $seen))
        if (@(Unseen-Programs $seen).Count) {   # one may come and go between two looks: once more
            $codes += Watch-Runtimes @('transcribe', $TwoVoices, '-o', $o, '--model', $Small, '--redo') $log $seen
            $codes += Watch-Runtimes @('devices') $log $seen
        }
    } finally { $env:LT_DATA_DIR = $keep }
    $unseen = @(Unseen-Programs $seen)
    # A copy from elsewhere is wrong where the bundle has that DLL beside the program; another may come with a driver
    $foreign = @($seen.Keys | Where-Object { -not $_.Split('|')[1].StartsWith("$Root\", [StringComparison]::OrdinalIgnoreCase) })
    $wrong = @($foreign | Where-Object { $x = $_.Split('|'); Test-Path -LiteralPath (Join-Path (Split-Path $x[0]) (Split-Path $x[1] -Leaf)) })
    $loaded = @('', 'loaded by the bundle''s programs:') + @($seen.Keys | Sort-Object | ForEach-Object { $x = $_.Split('|'); "$(Split-Path $x[0] -Leaf): $(Dll-Version $x[1]) $($x[1])" })
    Write-Text $log $loaded -Append
    $loaded | ForEach-Object { Write-Host $_ }
    $failed = @($codes | Where-Object { $_ -ne 0 }).Count
    $ok = $differences.Count -eq 0 -and $unnamed.Count -eq 0 -and $named -and $failed -eq 0 -and $wrong.Count -eq 0 -and $unseen.Count -eq 0
    $facts = "$($differences.Count) differences with bundle.json; --version: $($unnamed.Count) parts not named, its own runtime named: $named; exit codes $($codes -join ', '); $($seen.Count) copies of the runtime seen, $($foreign.Count) from outside the bundle, $($wrong.Count) of them in place of its own"
    if ($unseen.Count) { $facts += "; never seen at work, so nothing is known of: $($unseen -join ', ')" }
    Check 'w11' $ok $facts '0 differences, 0 not named, True, exit codes 0, 0 in place of its own, and every program seen'
}

Step 'w12' {
    # A file dropped on the launcher, as far as a script can: the hand's drop is in section 8.12
    $startup = Get-ItemProperty 'HKCU:\Console\%%Startup' -ErrorAction SilentlyContinue
    $terminal = switch -Wildcard ("$($startup.DelegationTerminal)") {
        '{B23D10C0*' { 'Windows Console Host' }
        '{E12CFF52*' { 'Windows Terminal' }
        default { "Windows decides $_" }
    }
    $lines = @("default terminal: $terminal")
    $folder = Join-Path $M0 'w12'
    Remove-Item $folder -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $folder | Out-Null
    $bad = 0
    $hard = "r${E}union $JP & 100% !.mp3"
    # The name that holds a variable's is not for conhost, which would put the variable's value in its place
    foreach ($case in @(@($hard, $false), @('a&b%PATH%c^d.mp3', $false), @($hard, $true))) {
        $name, $inConhost = $case
        $video = Join-Path $folder $name
        Remove-Item -LiteralPath $video, "$video.transcript" -Recurse -Force -ErrorAction SilentlyContinue
        Copy-Item $TwoVoices $video
        $line = if ($video.Contains(' ')) { '"' + $video + '"' } else { $video }   # as Explorer quotes it
        $d = Drop $line -OldConsole:$inConhost
        $srt = Test-Path -LiteralPath (Join-Path "$video.transcript" ([IO.Path]::GetFileNameWithoutExtension($name) + '.srt'))
        if (-not $d.Waits -or $d.Code -ne 0 -or -not $srt) { $bad++ }
        $lines += "$name in $(if ($inConhost) { 'conhost' } else { 'the default terminal' }): waits for Enter: $($d.Waits), $($d.Enter), exit code $($d.Code), subtitles: $srt"
    }
    $d = Drop ''   # a double click
    if (-not $d.Waits -or $d.Code -ne 2) { $bad++ }
    $lines += "no file: waits for Enter: $($d.Waits), $($d.Enter), exit code $($d.Code)"
    Write-Text 'w12_drop.txt' $lines -Append   # the step is run a second time, in the other terminal
    Check 'w12' ($bad -eq 0) ($lines -join '; ') 'each waits for Enter; exit codes 0, 0, 0 and 2; subtitles for the three files'
}

Step 'w13' {
    # Started by a program that shows no window and reads its output, all of it or stdout alone: nobody can press Enter
    $facts = @()
    foreach ($all in $true, $false) {
        $info = New-Object Diagnostics.ProcessStartInfo $LT, '--version'
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.RedirectStandardOutput = $true
        $info.RedirectStandardInput = $all
        $info.RedirectStandardError = $all
        $p = [Diagnostics.Process]::Start($info)
        if ($all) { $p.StandardInput.Close() }
        $ended = $p.WaitForExit(30000)
        $said = 'nothing read'
        if ($ended) { $said = $p.StandardOutput.ReadToEnd() } else { $p.Kill() }
        Write-Text 'w13_hidden.txt' @("all redirected: $all; ended by itself: $ended", $said) -Append
        $facts += $ended
    }
    Check 'w13' ($facts -notcontains $false) "ended by itself within 30 s: with all three redirected $($facts[0]), with stdout alone $($facts[1])" 'True twice: it must not wait for an Enter that nobody can press'
}

Step 'w15' {
    # A copy of the bundle under a folder named with e acute, nihon, spaces, & and %; then a nemo-speech that lost a DLL
    $odd = Join-Path $M0 "w15\essai $E $JP & 100%"
    Remove-Item (Join-Path $M0 'w15') -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $odd | Out-Null
    Copy-Item $Root (Join-Path $odd 'lt') -Recurse
    $exe, $o = (Join-Path $odd 'lt\local-transcribe.exe'), (Join-Path $odd 'projet')
    $d = Run-Native $exe @('devices') 'w15_devices.txt'
    $r = Run-Native $exe @('transcribe', $TwoVoices, '-o', $o, '--model', $Small) 'w15_run.txt'
    $p = Read-Json (Join-Path $o 'project.json')
    $dll = Join-Path $odd 'lt\engines\nemo\bin\ggml-base.dll'
    Rename-Item $dll ggml-base.dll.off
    $no = Run-Native $exe @('devices') 'w15_devices_no_nemo.txt'
    Rename-Item "$dll.off" ggml-base.dll
    $gpus = ($d.Lines -match '^gpu:\d').Count
    $named = ($no.Lines -match '^speakers: nemo-speech cannot list its GPUs: .*a DLL it needs is missing: ggml-base\.dll').Count -gt 0
    $ok = $d.Code -eq 0 -and $gpus -gt 0 -and $r.Code -eq 0 -and $p.diarization.labels -eq 2 -and $p.engine.attempt -ne 'CPU' -and $no.Code -eq 0 -and $named
    Check 'w15' $ok "devices: exit code $($d.Code), $gpus gpu:N lines; the run: exit code $($r.Code), on $($p.engine.attempt), $($p.diarization.labels) speakers; devices without ggml-base.dll: exit code $($no.Code), the DLL named: $named" 'exit codes 0, a graphics card used, 2 speakers, True'
}

# The checks of section 7, then of section 8

Step 'unit' {
    # Section 7, step 4
    Set-Location $CoreDir
    Set-TestEnv
    try {
        $r = Run-Native $PY @('-m', 'pytest', '-q', '-rs', '-m', 'not engine', '-p', 'no:cacheprovider', '--continue-on-collection-errors') 'core_unit.txt'
    } finally { Set-Env }
    $last = @($r.Lines | Where-Object { $_ -match '\d+ (passed|failed|error)' })[-1]
    Check 'unit' (($last -match ('^' + [regex]::Escape($ExpectUnit) + '(,| in )')) -and ($last -notmatch 'failed|error')) $last $ExpectUnit
}

Step 'engine' {
    # Section 7, step 5
    Set-Location $CoreDir
    Set-TestEnv
    $env:LT_REQUIRE_ENGINE = '1'
    try {
        $r = Run-Native $PY @('-m', 'pytest', '-q', '-rs', '-m', 'engine', '-p', 'no:cacheprovider', '--continue-on-collection-errors', '--basetemp', (Join-Path $Out 'core_engine_tmp')) 'core_engine.txt'
    } finally { Set-Env }
    $last = @($r.Lines | Where-Object { $_ -match '\d+ (passed|failed|error)' })[-1]
    Check 'engine' (($last -match ('^' + [regex]::Escape($ExpectEngine) + '(,| in )')) -and ($last -notmatch 'failed|error')) $last $ExpectEngine
}

Step 'devices' {
    # Section 7, step 6
    $r = LT @('devices') 'core_devices.txt'
    $help = Run-Native (Join-Path $BIN 'whisper-server.exe') @('--help') -Quiet
    Write-Text 'core_vulkan_lines.txt' @($help.Lines | Where-Object { $_ -match 'ggml_vulkan: \d' })
    $gpus = @($r.Lines | Where-Object { $_ -match '^gpu:\d' }).Count
    Check 'devices' (($r.Code -eq 0) -and $gpus -gt 0 -and ($r.Lines -match '^voiceprints: on the CPU').Count -gt 0) "$gpus gpu:N lines; $(($r.Lines | Select-Object -Last 1))" 'gpu:N lines and voiceprints: on the CPU'
}

Step 'sample' {
    # Section 7, step 7: the 12-minute sample, then again, reusing everything
    $f = Join-Path $Out 'core_sample12'
    Remove-Item $f -Recurse -Force -ErrorAction SilentlyContinue
    $t = Get-Date
    $r = LT @('transcribe', $Sample, '-o', $f) 'core_sample12_console.txt'
    Write-Text 'core_sample12_time.txt' "exit code $($r.Code), $([math]::Round(((Get-Date) - $t).TotalSeconds)) s in all"
    Copy-Item (Join-Path $f 'project.json') (Join-Path $Out 'core_sample12_project_first.json')
    $first = Read-Json (Join-Path $f 'project.json')
    $t = Get-Date
    $r2 = LT @('transcribe', $Sample, '-o', $f) 'core_sample12_again_console.txt'
    $s2 = [math]::Round(((Get-Date) - $t).TotalSeconds)
    Write-Text 'core_sample12_again_time.txt' "exit code $($r2.Code), $s2 s in all"
    $p = Read-Json (Join-Path $f 'project.json')
    $words = ($p.speakers | ForEach-Object { $_.words }) -join ', '
    Check 'sample' (($r.Code -eq 0) -and ($r2.Code -eq 0) -and $first.diarization.labels -ge 1 -and (@($p.reused) -join ',') -eq 'audio,transcribe,diarize') "exit codes $($r.Code), $($r2.Code); model $($first.model) on $($first.engine.attempt); $($first.diarization.labels) speakers on $($first.diarization.attempt) ($words words); reused $(@($p.reused) -join ', ') in $s2 s" 'exit codes 0, speakers found, everything reused the second time'
}

Step 'close' {
    # Section 7, check 8.1: the window closed while it transcribes
    Window-Check 'close' 'whisper-server' 'close' 'core_close' @('transcribe', $Sample, '-o', (Join-Path $Out 'core_close')) 'core_close_check.txt' -Fresh
}

Step 'kill' {
    # Section 7, check 8.1: the core killed outright, so that only its job object can stop the server
    Window-Check 'kill' 'whisper-server' 'kill' 'core_kill' @('transcribe', $Sample, '-o', (Join-Path $Out 'core_kill')) 'core_kill_check.txt' -Fresh
}

Step 'ctrlc' {
    # Section 7, check 8.2
    Window-Check 'ctrlc' 'whisper-server' 'ctrlc' 'core_ctrlc' @('transcribe', $Sample, '-o', (Join-Path $Out 'core_ctrlc')) 'core_ctrlc_check.txt' -Fresh
}

Step 'accents' {
    # Section 7, check 8.3: models folders named with an accent, and with an omega
    $acp = (Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\Nls\CodePage).ACP
    Write-Text 'core_acp.txt' $acp
    $i = 0
    $results = @()
    foreach ($d in $AccentFolders) {
        $i++
        New-Item -ItemType Directory -Force $d | Out-Null
        foreach ($m in $AccentModels) {
            if (-not (Test-Path (Join-Path $d $m))) { Copy-Item (Join-Path $M0 "models\$m") $d }
        }
        $o = Join-Path $Out "core_accents$i"
        Remove-Item $o -Recurse -Force -ErrorAction SilentlyContinue
        $r = LT @('transcribe', $Jfk, '-o', $o, '--model', $Small, '--models-dir', $d) "core_accents$i.txt"
        $p = Read-Json (Join-Path $o 'project.json')
        $results += "exit code $($r.Code), $($p.diarization.labels) speaker"
    }
    Check 'accents' (($results | Where-Object { $_ -notmatch '^exit code 0, 1 speaker' }).Count -eq 0) "code page $acp; $($results -join '; ')" 'exit code 0, 1 speaker, twice'
}

Step 'proxy' {
    # Section 7, check 8.4: a dead proxy, which requests to the local server must not go through
    Remove-Item Env:NO_PROXY -ErrorAction SilentlyContinue
    $env:HTTP_PROXY = 'http://127.0.0.1:9'
    $env:HTTPS_PROXY = 'http://127.0.0.1:9'
    $o = Join-Path $Out 'core_proxy'
    Remove-Item $o -Recurse -Force -ErrorAction SilentlyContinue
    try {
        $r = LT @('transcribe', $Jfk, '-o', $o, '--model', $Small) 'core_proxy.txt'
    } finally {
        Remove-Item Env:HTTP_PROXY, Env:HTTPS_PROXY -ErrorAction SilentlyContinue
    }
    Check 'proxy' ($r.Code -eq 0) "exit code $($r.Code)" 'exit code 0'
}

Step 'noexe' {
    # Section 7, check 8.5: the server named without .exe
    $r = LT @('devices', '--whisper-server', (Join-Path $BIN 'whisper-server')) 'core_noexe.txt'
    Check 'noexe' (($r.Lines -match '^gpu:\d').Count -gt 0) "exit code $($r.Code), $(($r.Lines -match '^gpu:\d').Count) gpu:N lines" 'the gpu:N lines of devices'
}

Step 'missingdll' {
    # Section 7, check 8.6: on a copy of the server's folder, whisper.dll taken away
    $copy = Join-Path $M0 'server-copy'
    Remove-Item $copy -Recurse -Force -ErrorAction SilentlyContinue
    Copy-Item $BIN $copy -Recurse
    Rename-Item (Join-Path $copy 'whisper.dll') whisper.dll.off
    $t = Get-Date
    $r = LT @('devices', '--whisper-server', (Join-Path $copy 'whisper-server.exe')) 'core_missing_dll.txt'
    $s = [math]::Round(((Get-Date) - $t).TotalSeconds)
    Remove-Item $copy -Recurse -Force
    Check 'missingdll' (($r.Code -eq 1) -and ($r.Lines -match '0xC0000135').Count -gt 0 -and $s -lt 30) "exit code $($r.Code) after $s s: $(($r.Lines | Select-Object -First 1))" 'exit code 1 within seconds, naming 0xC0000135'
}

Step 'versions' {
    # Section 7, step 9
    $v = Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name): driver $($_.DriverVersion) of $($_.DriverDate)" }
    $w = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
    $more = @()
    if ($Bundle) {
        $smart = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy' -ErrorAction SilentlyContinue).VerifiedAndReputablePolicyState
        $more = @((System-Runtime), "Smart App Control: '$smart' (0 off, 1 on, 2 evaluation)")
    }
    Write-Text 'versions.txt' (@($v) + "$($w.ProductName) $($w.DisplayVersion), build $($w.CurrentBuild).$($w.UBR)" + $more)
    Note 'versions' 'OK' ((@($v) + $more) -join '; ')
}

Step 'w4' {
    # Section 8.1: nemo-speech's own device lines, then the core's listing
    $r = Run-Native $NemoExe @('--verbose', 'doctor', '--json') -Quiet
    Write-Text 'nemo_doctor_verbose.txt' $r.Lines
    Write-Text 'nemo_doctor_verbose_exit.txt' "exit code $($r.Code)"
    $d = LT @('devices') 'core_devices_speakers.txt'
    $speakers = @($d.Lines | Where-Object { $_ -match '^speakers with gpu:\d' })
    $mismatch = ($d.Lines -match 'list different GPUs').Count -gt 0
    Check 'w4' (($r.Code -eq 0) -and $speakers.Count -gt 0 -and -not $mismatch) "doctor exit code $($r.Code); $($speakers -join '; ')" "doctor exit code 0, speakers with gpu:N lines, no 'list different GPUs'"
}

Step 'w1' {
    # Section 8.2: nine runs, each pair of project folder and models folder named plain, with e acute, with nihon
    $fsutil = Run-Native 'fsutil' @('8dot3name', 'query', 'C:') 'w1_8dot3.txt' -Quiet
    $names = @('plain', "accent-$E", "kanji-$JP")
    $w1 = Join-Path $M0 'w1'
    foreach ($m in $names) {
        $d = Join-Path $w1 "models-$m"
        New-Item -ItemType Directory -Force $d | Out-Null
        foreach ($f in 'ggml-large-v3-turbo-q8_0.bin', 'ggml-silero-v6.2.0.bin', 'Nemotron-3-Diarization.q8_0.gguf', 'voxceleb_resnet34_LM.onnx') {
            if (-not (Test-Path (Join-Path $d $f))) { New-Item -ItemType HardLink -Path (Join-Path $d $f) -Target (Join-Path $M0 "models\$f") | Out-Null }
        }
    }
    $rows = @()
    foreach ($p in $names) {
        foreach ($m in $names) {
            $o = Join-Path $w1 "project-$p\run-$($names.IndexOf($m))"
            Remove-Item $o -Recurse -Force -ErrorAction SilentlyContinue
            $r = LT @('transcribe', $TwoVoices, '-o', $o, '--model', $Small, '--models-dir', (Join-Path $w1 "models-$m")) 'w1_runs.txt' -Append
            $j = Read-Json (Join-Path $o 'project.json')
            $yaml = Get-Content (Join-Path $o 'logs\diarize\attempt0\diarize.nemo.yaml') -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
            $left = (Get-ChildItem (Join-Path $o 'logs\diarize') -Recurse -Filter 'nemotron.*.gguf' -Name -ErrorAction SilentlyContinue) -join ' '
            $rows += New-Object PSObject -Property ([ordered]@{ project = $p; models = $m; exit = $r.Code; labels = $j.diarization.labels
                error = $j.diarization.error; model_path = ($yaml -replace '(?s)^.*model_path: ', '').Trim(); left = $left })
        }
    }
    Write-Text 'w1_matrix.txt' ($rows | Format-List | Out-String -Width 400)
    # What nemo-speech.exe does by itself with the model's path as it is, in UTF-8, in its settings file: recorded
    $plain = Join-Path $w1 'project-plain\run-0'
    Set-Location $plain
    $direct = @()
    foreach ($m in $names) {
        $model = (Join-Path $w1 "models-$m\Nemotron-3-Diarization.q8_0.gguf") -replace '\\', '/'
        [IO.File]::WriteAllText((Join-Path $plain 'direct.yaml'), "diar:`n  model_path: `"$model`"`n", $Utf8)
        $r = Run-Native $NemoExe @('--json', 'diarize', 'audio.wav', '--config', 'direct.yaml', '--preset', 'v3-offline', '--device', 'cpu', '--format', 'json', '-o', 'direct.json', '--force') -Quiet
        $direct += "$m exit code $($r.Code)"
        $direct += ($r.Lines | Select-Object -Last 1)
    }
    Remove-Item (Join-Path $plain 'direct.yaml'), (Join-Path $plain 'direct.json') -ErrorAction SilentlyContinue
    Write-Text 'w1_direct.txt' $direct
    $bad = @($rows | Where-Object { $_.exit -ne 0 -or $_.labels -ne 2 -or $_.error -or $_.left })
    Check 'w1' ($bad.Count -eq 0) "$($rows.Count - $bad.Count) of 9 runs with 2 speakers$(if ($bad.Count) { '; not: ' + (($bad | ForEach-Object { "$($_.project)/$($_.models): $($_.error)" }) -join '; ') })" '9 runs, exit 0, 2 speakers, nothing left'
}

Step 'w2' {
    # Section 8.3: no nemo-speech.exe left behind, on the CPU, with an hour of audio
    $long = Join-Path $M0 'audio\sample60.wav'
    if (-not (Test-Path $long)) {
        [void](Run-Native (Join-Path $FfmpegDir 'ffmpeg.exe') @('-v', 'error', '-stream_loop', '4', '-i', $Sample, '-c', 'copy', $long))
    }
    $w2 = Join-Path $Out 'w2'
    Remove-Item $w2 -Recurse -Force -ErrorAction SilentlyContinue
    $first = LT @('transcribe', $long, '-o', $w2, '--model', $Small, '--no-speakers') 'w2_first.txt'
    if ($first.Code -ne 0) { throw "the transcription without speakers ended with exit code $($first.Code) (see w2_first.txt)" }
    $a = @('transcribe', $long, '--model', $Small, '--device', 'cpu', '-o', $w2)   # -o's folder last: Start-InWindow finds the core by it
    Window-Check 'w2-close' 'nemo-speech' 'close' 'w2_close_run' $a 'w2_close.txt'
    Window-Check 'w2-kill' 'nemo-speech' 'kill' 'w2_kill_run' $a 'w2_kill.txt'
    Window-Check 'w2-ctrlc' 'nemo-speech' 'ctrlc' 'w2_ctrlc_run' $a 'w2_ctrlc.txt'
    $r = LT $a 'w2_last.txt'
    $logs = @(Get-ChildItem (Join-Path $w2 'logs\diarize') -Recurse -Name)
    Write-Text 'w2_logs.txt' $logs
    $tmp = @($logs | Where-Object { $_ -match '\.tmp$' }).Count
    $attempts = @($logs | Where-Object { $_ -match '^attempt\d+$' })
    Check 'w2' (($r.Code -eq 0) -and $tmp -eq 0 -and $attempts.Count -eq 1) "the last run: exit code $($r.Code), $(($r.Lines -match ' speakers in ') -join ''); logs: $($attempts -join ', '), $tmp .tmp" "exit code 0, one attempt folder, no .tmp"
}

Step 'w3' {
    # Section 8.4: on a copy of nemo-speech's folder, ggml-base.dll taken away
    $copy = Join-Path $M0 'nemo-copy'
    Remove-Item $copy -Recurse -Force -ErrorAction SilentlyContinue
    Copy-Item (Split-Path $NemoExe) $copy -Recurse
    Rename-Item (Join-Path $copy 'ggml-base.dll') ggml-base.dll.off
    $o = Join-Path $Out 'w3'
    Remove-Item $o -Recurse -Force -ErrorAction SilentlyContinue
    $r = LT @('transcribe', $Jfk, '-o', $o, '--model', $Small, '--nemo-speech', (Join-Path $copy 'nemo-speech.exe')) 'w3_missing_dll.txt'
    $p = Read-Json (Join-Path $o 'project.json')
    $d = LT @('devices', '--nemo-speech', (Join-Path $copy 'nemo-speech.exe')) 'w3_missing_dll.txt' -Append
    Remove-Item $copy -Recurse -Force
    $named = "$($p.diarization.error)" -match '0xC0000135'
    Check 'w3' (($r.Code -eq 0) -and $named -and ($d.Lines -match '0xC0000135').Count -gt 0) "exit code $($r.Code); $($p.diarization.error)" 'exit code 0, the speakers error and devices naming 0xC0000135'
}

Step 'w5' {
    # Section 8.5: the names, the text's bytes, then a copy of the subtitles held open (needs the step sample)
    $f = Join-Path $Out 'core_sample12'
    if (-not (Test-Path (Join-Path $f 'project.json'))) { throw 'no core_sample12: run the step sample first' }
    $cues = @(Select-String -Path (Join-Path $f 'sample12.srt') -Pattern '^Speaker [A-H]: ' -Encoding UTF8).Count
    $b = [IO.File]::ReadAllBytes((Join-Path $f 'sample12.txt'))
    $cr, $bom = [Array]::IndexOf($b, [byte]13), ($b[0] -eq 0xEF)
    $p = Read-Json (Join-Path $f 'project.json')
    Write-Text 'w5_names.txt' (@("cues with a name: $cues") + @(Get-Content (Join-Path $f 'sample12.txt') -Encoding UTF8 -TotalCount 5) +
        @("first CR at: $cr, starts with a BOM: $bom", ($p | Select-Object speakers, attach | ConvertTo-Json -Depth 4)))
    function Exports { "copy there: $(Test-Path (Join-Path $f 'sample12.speakers.srt')); exports: $(((Read-Json (Join-Path $f 'project.json')).exports.PSObject.Properties.Name | Sort-Object) -join ', ')" }
    $held = @()
    [void](LT @('transcribe', $Sample, '-o', $f, '--no-speakers') 'w5_runs.txt' -Append)
    [IO.File]::AppendAllText((Join-Path $f 'sample12.srt'), "`n9999`n01:00:00,000 --> 01:00:01,000`nedited by hand`n")
    [void](LT @('transcribe', $Sample, '-o', $f) 'w5_runs.txt' -Append)
    $held += Exports
    [void](LT @('transcribe', $Sample, '-o', $f, '--no-speakers') 'w5_runs.txt' -Append)
    $held += Exports
    [void](LT @('transcribe', $Sample, '-o', $f) 'w5_runs.txt' -Append)
    $held += Exports
    $h = [IO.File]::Open((Join-Path $f 'sample12.speakers.srt'), 'Open', 'Read', 'Read')   # others may read it, not delete it
    try {
        Remove-Item (Join-Path $f 'sample12.srt')
        [void](LT @('transcribe', $Sample, '-o', $f) 'w5_runs.txt' -Append)
        $held += Exports
    } finally { $h.Close() }
    $h = [IO.File]::Open((Join-Path $f 'sample12.speakers.srt'), 'Open', 'Read', 'None')   # others may not even read it
    try {
        $last = LT @('transcribe', $Sample, '-o', $f) 'w5_runs.txt' -Append
        $held += Exports
    } finally { $h.Close() }
    [void](LT @('transcribe', $Sample, '-o', $f) 'w5_runs.txt' -Append)
    $held += Exports
    Write-Text 'w5_held.txt' $held
    $want = @('copy there: True; exports: sample12.speakers.srt, sample12.srt, sample12.txt',
              'copy there: False; exports: sample12.srt, sample12.txt',
              'copy there: True; exports: sample12.speakers.srt, sample12.srt, sample12.txt',
              'copy there: True; exports: sample12.speakers.srt, sample12.srt, sample12.txt',
              'copy there: True; exports: sample12.speakers.srt, sample12.srt, sample12.txt',
              'copy there: False; exports: sample12.srt, sample12.txt')
    $same = ($held -join '|') -eq ($want -join '|')
    Check 'w5' ($same -and $cr -eq -1 -and -not $bom -and $cues -gt 30 -and $last.Code -eq 0) "$cues cues with a name; first CR at $cr, BOM $bom; held-open sequence as expected: $same" 'about 55 cues, no CR, no BOM, the sequence of WINDOWS_TEST.md 8.5'
}

Step 'w6' {
    # Section 8.6: the settings files (Notepad's look at them is left out: the bytes are recorded instead)
    $f = Join-Path $Out 'core_sample12'
    if (-not (Test-Path (Join-Path $f 'project.json'))) { throw 'no core_sample12: run the step sample first' }
    Remove-Item (Join-Path $f 'settings.toml'), (Join-Path $env:LT_DATA_DIR 'settings.toml') -ErrorAction SilentlyContinue
    $a = LT @('settings') 'w6_settings.txt'
    $b = LT @('settings', $Sample, '-o', $f) 'w6_settings.txt' -Append
    $toml = Join-Path $f 'settings.toml'
    $t = [IO.File]::ReadAllText($toml).Replace('# name = "Speaker {letter}"', 'name = "Intervenant {letter}"').Replace("`n", "`r`n")
    [IO.File]::WriteAllText($toml, $t, (New-Object Text.UTF8Encoding $true))   # as some Windows editors save it
    $c = LT @('transcribe', $Sample, '-o', $f) 'w6_settings.txt' -Append
    $int = @(Select-String -Path (Join-Path $f 'sample12.srt') -Pattern '^Intervenant [A-H]: ' -Encoding UTF8).Count
    $spk = @(Select-String -Path (Join-Path $f 'sample12.srt') -Pattern '^Speaker [A-H]: ' -Encoding UTF8).Count
    $data = [IO.File]::ReadAllBytes((Join-Path $env:LT_DATA_DIR 'settings.toml'))
    $facts = @("cues with Intervenant: $int, with Speaker: $spk",
               "the data folder's template: first CR at $([Array]::IndexOf($data, [byte]13)), starts with a BOM: $($data[0] -eq 0xEF)")
    $before = (Get-Item (Join-Path $f 'sample12.srt')).LastWriteTimeUtc
    Add-Content $toml 'max_line = 40'
    $d = LT @('transcribe', $Sample, '-o', $f) 'w6_settings.txt' -Append
    $untouched = (Get-Item (Join-Path $f 'sample12.srt')).LastWriteTimeUtc -eq $before
    $facts += "exit code $($d.Code); subtitles untouched: $untouched"
    [IO.File]::WriteAllText($toml, "[speakers]`nname = `"G${LSTROKE}os {letter}`"`n")
    # Redirected by cmd, as the sheet does: Windows writes stdout in the ANSI code page, which lacks l with stroke
    cmd /c "$LT settings $Sample -o $f > $Out\w6_list.txt"   # unquoted, as in the sheet: C:\m0's paths hold no space
    $listed = $LASTEXITCODE
    $facts += "the list redirected: exit code $listed"
    Remove-Item $toml, (Join-Path $env:LT_DATA_DIR 'settings.toml')
    [void](LT @('transcribe', $Sample, '-o', $f) 'w6_settings.txt' -Append)
    Write-Text 'w6_settings.txt' $facts -Append
    $settings = @($a.Lines | Where-Object { $_ -match '  \((default|from )' }).Count
    $refused = ($d.Lines -match '\[spellings\] max_line = 40: max_line is a setting, and goes under \[subtitles\]').Count -gt 0
    Check 'w6' (($c.Code -eq 0) -and $int -gt 30 -and $spk -eq 0 -and $d.Code -eq 1 -and $untouched -and $refused -and $listed -eq 0 -and $settings -eq 22) "$settings settings listed; $($facts -join '; ')" '22 settings, Intervenant cues only, max_line refused with exit code 1, subtitles untouched, the redirected list exit code 0'
}

Step 'w7' {
    # Section 8.7: one speaker of the sample registered into a library of its own, copied for Linux to compare
    $f = Join-Path $Out 'core_sample12'
    if (-not (Test-Path (Join-Path $f 'project.json'))) { throw 'no core_sample12: run the step sample first' }
    $keep = $env:LT_DATA_DIR
    $w7 = Join-Path $M0 'w7'
    Remove-Item $w7 -Recurse -Force -ErrorAction SilentlyContinue
    $env:LT_DATA_DIR = Join-Path $w7 'data'
    try {
        $r = LT @('name', $f, 'A', 'Brimvoxel', '--register') 'w7_voiceprints.txt'
        $listing = @(Get-ChildItem $env:LT_DATA_DIR -Recurse -Name)
        Write-Text 'w7_voiceprints.txt' $listing -Append
        $copy = Join-Path $Out 'w7'
        Remove-Item $copy -Recurse -Force -ErrorAction SilentlyContinue
        New-Item -ItemType Directory $copy | Out-Null
        Copy-Item (Join-Path $f 'audio.wav'), (Join-Path $f 'diarization.json'), (Join-Path $f 'project.json'), (Join-Path $f 'edits.json') $copy
        Copy-Item (Join-Path $env:LT_DATA_DIR 'voices\*.json') $copy
    } finally {
        $env:LT_DATA_DIR = $keep
    }
    Remove-Item (Join-Path $f 'edits.json') -ErrorAction SilentlyContinue
    $back = LT @('name', $f) 'w7_voiceprints.txt' -Append
    $vectors = ($listing -match 'vectors').Count -gt 0
    Check 'w7' (($r.Code -eq 0) -and ($r.Lines -match 'is now a sample of Brimvoxel').Count -gt 0 -and -not $vectors -and $back.Code -eq 0) "exit code $($r.Code); data folder: $($listing -join ', ')" 'a sample of Brimvoxel, no vectors folder'
}

Step 'w8' {
    # Section 8.8: the voice library in a data folder named with e acute and nihon
    $keep = $env:LT_DATA_DIR
    $w8 = Join-Path $M0 'w8'
    Remove-Item $w8 -Recurse -Force -ErrorAction SilentlyContinue
    $env:LT_DATA_DIR = Join-Path $w8 "data-$E-$JP"
    $one, $two = (Join-Path $w8 'one'), (Join-Path $w8 'two')
    $log = 'w8_library.txt'
    function Speakers([string]$Folder) {
        $p = Read-Json (Join-Path $Folder 'project.json')
        $cues = @(Select-String -Path (Join-Path $Folder 'two_voices.srt') -Pattern "^Zorbl${E}: " -Encoding UTF8).Count
        $line = "${Folder}: " + (($p.speakers | ForEach-Object { "$($_.letter) $($_.name) by $($_.by) $($_.score)" }) -join '; ') + "; cues with Zorbl${E}: $cues"
        Write-Text $log $line -Append
        return $line
    }
    try {
        [void](LT @('transcribe', $TwoVoices, '-o', $one, '--model', $Small) $log -Append)
        $reg = LT @('name', $one, 'A', 'Zorblat', '--register') $log -Append
        $second = LT @('transcribe', $TwoVoices, '-o', $two, '--model', $Small) $log -Append
        [void](LT @('name', $two, 'B', "Plorv$E") $log -Append)
        [void](LT @('name', $two, '--register') $log -Append)
        $asked = LT @('name', $one) $log -Append
        [void](LT @('voices', 'list') $log -Append)
        $ren = LT @('voices', 'rename', 'Zorblat', "Zorbl$E") $log -Append
        foreach ($f in $one, $two) { [void](Speakers $f) }
        foreach ($f in $one, $two) { [void](LT @('name', $f) $log -Append); [void](Speakers $f) }
        Write-Text $log @(Get-ChildItem $env:LT_DATA_DIR -Recurse -Name) -Append
        $rem = LT @('voices', 'remove', "Plorv$E", '--yes') $log -Append
        $drop = LT @('name', $two) $log -Append
        $after = Speakers $two
        $voices = @(Get-ChildItem (Join-Path $env:LT_DATA_DIR 'voices') -Name)
        Write-Text $log $voices -Append
    } finally {
        $env:LT_DATA_DIR = $keep
    }
    $people = @($voices | Where-Object { $_ -match '^[0-9a-f]{32}\.json$' }).Count
    $ok = ($reg.Code -eq 0) -and ($second.Lines -match "^named by voice: A Zorblat \(").Count -gt 0 -and
          ($asked.Lines -match "^B: is this Plorv$E\?").Count -gt 0 -and $ren.Code -eq 0 -and $rem.Code -eq 0 -and
          ($drop.Lines -match 'since removed from the voice library: that name is dropped').Count -gt 0 -and
          $people -eq 1 -and ($voices -contains 'removed.json')
    Check 'w8' $ok "$(($second.Lines -match '^named by voice') -join ''); $after; voices folder: $($voices.Count) files" 'named by voice, asked about Plorve, rename and removal done, the name dropped, one person left and removed.json'
}

Step 'w9' {
    # Section 8.9: a profile named with accents, with a prompt that has some: written, listed, found in capitals, kept
    $keep = $env:LT_DATA_DIR
    $w9 = Join-Path $Out 'w9'
    Remove-Item $w9 -Recurse -Force -ErrorAction SilentlyContinue
    $env:LT_DATA_DIR = Join-Path $w9 'data'
    $f = Join-Path $w9 'jfk'
    $log = 'w9_profiles.txt'
    $ete = "${ECAPITAL}t$E"
    $toml = Join-Path $env:LT_DATA_DIR "profiles\$ete.toml"
    $asked = "Zorblat, l'${E}t$E de Quibbix, ${ECAPITAL}mission Trellum"
    try {
        $written = LT @('settings', '--profile', $ete) $log -Append
        $t = [IO.File]::ReadAllText($toml).Replace('# prompt = ""', "prompt = `"$asked`"").Replace('# speakers = true', 'speakers = false')
        [IO.File]::WriteAllText($toml, $t, $Utf8)
        $list = LT @('profiles') $log -Append
        $first = LT @('transcribe', $Jfk, '-o', $f, '--model', $Small, '--profile', $ete.ToUpperInvariant()) $log -Append
        $p = Read-Json (Join-Path $f 'project.json')
        $cut = Count-CutPrompts $f
        # A name added to the profile since: the project goes by its copy, and transcribes nothing
        [IO.File]::WriteAllText($toml, $t.Replace('mission Trellum', 'mission Trellum, Vexilo'), $Utf8)
        $again = LT @('transcribe', $Jfk, '-o', $f, '--model', $Small) $log -Append
    } finally {
        $env:LT_DATA_DIR = $keep
    }
    $codes = "$($written.Code), $($list.Code), $($first.Code), $($again.Code)"
    # -ccontains and -ceq tell capitals apart: the file's name is told, not the one typed
    $listed = $list.Lines -ccontains "${ete}: transcribe.prompt = `"$asked`", transcribe.speakers = false"
    $taken = $first.Lines -ccontains "profile $ete, from $toml"
    $kept = ($again.Lines -ccontains ("profile $ete, kept by this project; $toml has changed since: give --profile " +
                                      'again to take it as it is now')) -and
            ($again.Lines -match '^reusing whisper\.json: ').Count -gt 0
    $whole = $p.steps.transcribe.parameters.request.prompt -ceq $asked
    $tokens = $p.steps.transcribe.prompt_tokens
    $facts = "exit codes $codes; listed: $listed; taken in capitals: $taken; the prompt whole: $whole, $tokens tokens, cut in $cut logs; kept, and nothing transcribed: $kept"
    Check 'w9' ($codes -eq '0, 0, 0, 0' -and $listed -and $taken -and $whole -and $tokens -eq 20 -and $cut -eq 0 -and $kept) $facts 'exit codes 0, 20 tokens, cut in 0 logs, True for the rest'
}

Step 'w10' {
    # Section 8.10: the longest prompt allowed, given on the command line, then none: by --prompt=, then by an empty
    # argument, which Windows PowerShell may not pass on
    $f = Join-Path $Out 'w10'
    Remove-Item $f -Recurse -Force -ErrorAction SilentlyContinue
    $log = 'w10_prompt.txt'
    $clip = @('transcribe', $Jfk, '-o', $f, '--model', $Small, '--no-speakers')
    $longest = "L'${E}t$E, la cr${EGRAVE}me, " + ('Zorblat' * 14) + (' x' * 169)   # 223 tokens, a word of 98 letters
    $over = LT ($clip + @('--prompt', "$longest x")) $log -Append
    $refused = $over.Code -eq 1 -and ($over.Lines -match '\(224 tokens, 223 at most\)').Count -gt 0 -and -not (Test-Path $f)
    $most = LT ($clip + @('--prompt', $longest)) $log -Append
    $asked = (Read-Json (Join-Path $f 'project.json')).steps.transcribe
    $cut = Count-CutPrompts $f
    $whole = $asked.parameters.request.prompt -ceq $longest
    $facts = "224 tokens refused: $refused; the longest: exit code $($most.Code), whole: $whole, $($asked.prompt_tokens) tokens, cut in $cut logs, $($most.Lines[-1])"
    $none = LT ($clip + @('--prompt=')) $log -Append
    $now = (Read-Json (Join-Path $f 'project.json')).steps.transcribe
    $without = ($none.Lines -match '^transcribing again with prompt = "" \(it was ').Count -gt 0 -and
               -not $now.prompt_tokens -and -not $now.parameters.request.prompt
    $facts += "; --prompt=: exit code $($none.Code), transcribed again without: $without"
    $empty = LT ($clip + @('--prompt', '')) $log -Append
    $how = "exit code $($empty.Code), neither of the two expected"
    if ($empty.Code -eq 0 -and ($empty.Lines -match '^reusing whisper\.json: ').Count -gt 0) { $how = 'none, as --prompt=' }
    if ($empty.Code -eq 2 -and ($empty.Lines -match '--prompt: expected one argument').Count -gt 0) { $how = 'not passed on, exit code 2' }
    $facts += "; an empty argument: $how"
    Check 'w10' ($refused -and $most.Code -eq 0 -and $whole -and $asked.prompt_tokens -eq 223 -and $cut -eq 0 -and $none.Code -eq 0 -and $without) $facts 'exit codes 0, 223 tokens, cut in 0 logs, True for the rest; the empty argument is recorded only'
}

# With -Bundle alone, the rest of section 8.11

Step 'w14' {
    # The launcher killed, and Ctrl+Break; close, kill, ctrlc and w2 have run through the launcher already
    Window-Check 'w14-kill' 'whisper-server' 'launcher' 'w14_launcher' @('transcribe', $Sample, '-o', (Join-Path $Out 'w14_launcher')) 'w14_launcher_check.txt' -Fresh
    Window-Check 'w14-break' 'whisper-server' 'ctrlbreak' 'w14_break' @('transcribe', $Sample, '-o', (Join-Path $Out 'w14_break')) 'w14_break_check.txt' -Fresh
}

Step 'w16' {
    # The command that a run prints for the user, pasted in Windows PowerShell. The folder of w15 without nihon, which a
    # redirected output cannot hold
    $odd = Join-Path $M0 "w15\essai $E & 100%"
    $first = Join-Path $M0 "w15\essai $E $JP & 100%"
    if (Test-Path $first) { Rename-Item $first "essai $E & 100%" }
    if (-not (Test-Path $odd)) { throw 'no copy of the bundle there: run the step w15 first' }
    $o = Join-Path $odd 'projet'
    $keep = $env:LT_DATA_DIR
    $env:LT_DATA_DIR = Join-Path $M0 'w15\data'
    try {
        $add = Run-Native (Join-Path $odd 'lt\local-transcribe.exe') @('voices', 'add', "Zorbl$E", '--project', $o, '--speaker', 'B') 'w16_paste.txt'
        $line = @($add.Lines | Where-Object { $_ -match '^to name it there: ' } | ForEach-Object { $_ -replace '^to name it there: ', '' })[0]
        if (-not $line) { throw 'voices add printed no command (see w16_paste.txt)' }
        $paste = Join-Path $M0 'w15\paste.ps1'
        [IO.File]::WriteAllText($paste, "$line`r`nexit `$LASTEXITCODE`r`n", (New-Object Text.UTF8Encoding $true))   # a BOM: PowerShell 5.1 then reads UTF-8
        $r = Run-Native 'powershell.exe' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $paste) 'w16_paste.txt' -Append
    } finally { $env:LT_DATA_DIR = $keep }
    $name = @((Read-Json (Join-Path $o 'project.json')).speakers | Where-Object { $_.letter -eq 'B' })[0].name
    Check 'w16' ($r.Code -eq 0 -and $name -ceq "Zorbl$E") "pasted: $line; exit code $($r.Code), speaker B is now $name" "exit code 0, Zorbl$E"
}

Step 'w17' {
    # An earlier run's sample, made with another ffmpeg: the bundle's gives the same samples, so that only the audio is
    # made again. This step alone uses C:\m0\ffmpeg, to compare with it
    $mine = (Run-Native (Join-Path $FfmpegDir 'ffmpeg.exe') @('-version') -Quiet).Lines[0]
    $old = Get-ChildItem $M0 -Directory -Filter 'out*' | Sort-Object LastWriteTime -Descending | Where-Object {
        $j = Join-Path $_.FullName 'core_sample12\project.json'
        $_.FullName -ne $Out -and (Test-Path $j) -and (Read-Json $j).steps.audio.engine -ne $mine } | Select-Object -First 1
    if (-not $old) {
        Note 'w17' 'NOT RUN' "no $M0\out-<date> of a run with another ffmpeg to compare with"
        return
    }
    $f = Join-Path $Out 'w17'
    Remove-Item $f -Recurse -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $old.FullName 'core_sample12') $f -Recurse
    $before = (Read-Json (Join-Path $f 'project.json')).steps.audio
    $r = LT @('transcribe', $Sample, '-o', $f) 'w17_ffmpeg.txt'
    $p = Read-Json (Join-Path $f 'project.json')
    $after = $p.steps.audio
    $lines = @("before: $($before.engine)", "  $($before.output.pcm_sha256)", "now: $($after.engine)", "  $($after.output.pcm_sha256)")
    $same = $before.output.pcm_sha256 -eq $after.output.pcm_sha256
    # An aac file too, for the record: between the bundle's ffmpeg and another build, a few samples in 100000 may differ by
    # 1, and then a project is transcribed again
    $earlier = Get-ChildItem (Join-Path $M0 'ffmpeg') -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    $aac = 'not compared, no C:\m0\ffmpeg'
    if ($earlier) {
        $m4a = Join-Path $Out 'w17.m4a'
        [void](Run-Native $earlier.FullName @('-v', 'error', '-y', '-i', $Sample, '-t', '60', '-c:a', 'aac', $m4a) 'w17_ffmpeg.txt' -Append)
        $hashes = @()
        try {
            foreach ($folder in $earlier.DirectoryName, $FfmpegDir) {
                $env:LT_FFMPEG_DIR = $folder
                $g = Join-Path $Out 'w17_aac'
                Remove-Item $g -Recurse -Force -ErrorAction SilentlyContinue
                [void](LT @('transcribe', $m4a, '-o', $g, '--model', $Small, '--no-speakers') 'w17_ffmpeg.txt' -Append)
                $hashes += (Read-Json (Join-Path $g 'project.json')).steps.audio.output.pcm_sha256
            }
        } finally { Set-Env }
        $lines += @("aac, C:\m0\ffmpeg: $($hashes[0])", "aac, the bundle's: $($hashes[1])")
        $aac = "$($hashes[0] -eq $hashes[1])"
    }
    Write-Text 'w17_ffmpeg.txt' $lines -Append
    $reused = @($p.reused) -join ','
    Check 'w17' ($r.Code -eq 0 -and $same -and $reused -eq 'transcribe,diarize') "against $($old.Name): exit code $($r.Code), same samples: $same, reused: $reused; an aac file, for the record, same samples: $aac" 'exit code 0, True, transcribe,diarize; the aac file may say False'
}

Step 'w18' {
    # After everything: the engines of the sample's run were the bundle's files, and no file of the bundle has changed
    $files = (Read-Json (Join-Path $Root 'bundle.json')).files.PSObject.Properties
    $hashes = @($files | Where-Object { $_.Name -like 'engines/*' } | ForEach-Object { $_.Value })
    $differences = @(Bundle-Differences)
    Write-Text 'w18_files.txt' (@("differences with bundle.json: $($differences.Count)") + $differences)
    $f = Join-Path $Out 'core_sample12_project_first.json'
    if (-not (Test-Path $f)) { throw "$($differences.Count) differences with bundle.json; no core_sample12_project_first.json: run the step sample first" }
    $made = (Read-Json $f).steps
    $foreign = @()
    foreach ($engine in $made.transcribe.engine, $made.diarize.engine) {
        foreach ($file in @($engine) + @($engine.libraries)) { if ($hashes -notcontains $file.sha256) { $foreign += $file.file } }
    }
    $ffmpeg = $made.audio.engine -eq (Run-Native (Join-Path $FfmpegDir 'ffmpeg.exe') @('-version') -Quiet).Lines[0]
    Write-Text 'w18_files.txt' (@("engine files not of the bundle: $($foreign.Count)") + $foreign) -Append
    Check 'w18' ($foreign.Count -eq 0 -and $ffmpeg -and $differences.Count -eq 0) "$($foreign.Count) engine files not of the bundle; its ffmpeg: $ffmpeg; $($differences.Count) differences with bundle.json" '0, True, 0'
}

Step 'byhand' {
    # What section 8.12 needs: the zip, marked as a browser leaves it, and the list of sha256 to check it with; files to
    # drop; and links, which take no space, to the models where a program started by hand looks for them, so that it
    # downloads nothing. That folder may be the user's own: a file in it says when it is not
    $folder = Join-Path $M0 'byhand'
    Remove-Item $folder -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $folder | Out-Null
    $zip = Join-Path $folder $Bundle
    Copy-Item (Join-Path $M0 $Bundle) $zip
    Set-Content $zip -Stream Zone.Identifier -Value "[ZoneTransfer]`r`nZoneId=3"
    Copy-Item (Join-Path $M0 'SHA256SUMS.txt') (Join-Path $folder 'SHA256SUMS') -ErrorAction SilentlyContinue   # named as in a release
    Copy-Item $TwoVoices (Join-Path $folder "r${E}union & caf${E}.mp3")
    Copy-Item $Jfk (Join-Path $folder 'second.mp3')
    Copy-Item $Sample (Join-Path $folder 'long.wav')
    $data = Join-Path $env:LOCALAPPDATA 'local-transcribe'
    $mark = Join-Path $data 'made_by_the_tests.txt'
    $there = Test-Path $data
    $to = Join-Path $data 'models'
    New-Item -ItemType Directory -Force $to | Out-Null
    if (-not $there) { [IO.File]::WriteAllText($mark, "run_windows_tests.ps1 made this folder: WINDOWS_TEST.md, section 8.12, says how to clean up.`r`n", $Utf8) }
    $links = 0
    foreach ($model in Get-ChildItem (Join-Path $M0 'models') -File) {
        $link = Join-Path $to $model.Name
        if (-not (Test-Path $link)) { New-Item -ItemType HardLink -Path $link -Target $model.FullName | Out-Null; $links++ }
    }
    Note 'byhand' 'OK' "$folder is ready; $links links made in $to; $data was made by these tests: $(Test-Path $mark)"
}

Step 'copy' {
    # To <shared folder>\results\run-<date>-<time>: out, and the projects of W1, W7 and W8
    $dest = Results-Folder
    New-Item -ItemType Directory -Force $dest | Out-Null
    Note 'copy' 'OK' "to $dest"   # before the copy, so that the summary there has it
    Copy-Item $Out (Join-Path $dest 'out') -Recurse -Force
    if (Test-Path (Join-Path $M0 'w1')) {
        New-Item -ItemType Directory -Force (Join-Path $dest 'w1') | Out-Null
        Get-ChildItem (Join-Path $M0 'w1') -Directory -Filter 'project-*' | ForEach-Object { Copy-Item $_.FullName (Join-Path $dest 'w1') -Recurse -Force }
    }
    foreach ($w in 'w7', 'w8') {
        if (Test-Path (Join-Path $M0 $w)) { Copy-Item (Join-Path $M0 $w) (Join-Path $dest $w) -Recurse -Force }
    }
    if ($Bundle) {
        if (Test-Path (Join-Path $M0 'w12')) { Copy-Item (Join-Path $M0 'w12') (Join-Path $dest 'w12') -Recurse -Force }
        Get-Item (Join-Path $M0 'w15\*\projet') -ErrorAction SilentlyContinue | ForEach-Object { Copy-Item $_.FullName (Join-Path $dest 'w15') -Recurse -Force }
        Remove-Item (Join-Path $dest 'early') -Recurse -Force -ErrorAction SilentlyContinue   # all in out\ now
    }
}

[Console]::OutputEncoding = $SavedOutputEncoding
Set-Location $M0
Write-Host ''
Write-Host "Done in $([math]::Round(((Get-Date) - $RunStart).TotalMinutes)) min. Summary ($Out\summary.txt):" -ForegroundColor Cyan
Get-Content (Join-Path $Out 'summary.txt') -Encoding UTF8 | ForEach-Object { Write-Host $_ }
if ($Bundle) {
    Write-Host ''
    Show-Table
    if ($Outcomes['copy'] -eq 'OK') { Copy-Item (Join-Path $Out 'table.txt') (Join-Path (Results-Folder) 'out') -Force -ErrorAction SilentlyContinue }
}
