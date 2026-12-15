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
    unpacks or installs into C:\m0, as the sheet does. A full run takes about 25 minutes. With no -Only, an earlier
    C:\m0\out is renamed out-<its date> first, so that this run's results stand apart.

    The results go to <shared folder>\results\run-<date>-<time>\: out\, and the folders of W1, W7 and W8 (W1 without
    its models folders, which hold links to C:\m0\models).

.PARAMETER Share
    The shared folder; by default the first drive's \local_transcribe_windows.

.PARAMETER Core
    The zip of the core to test, in C:\m0, where the step files copies it from the shared folder if SHA256SUMS.txt
    lists it. By default core.zip: the core\ folder of the commit this script comes from (git archive --format=zip
    <commit> core), the core that the defaults of ExpectUnit and ExpectEngine are for. Another core needs its own, as
    branch m2's does:
        -Core core-m2.zip -ExpectUnit '834 passed, 264 skipped, 14 deselected' -ExpectEngine '14 passed'

.PARAMETER Only
    The steps to run, by name, in their own order: files, setup, unit, engine, devices, sample, close, kill, ctrlc,
    accents, proxy, noexe, missingdll, versions, w4, w1, w2, w3, w5, w6, w7, w8, w9, w10, copy. files and setup are
    needed once per new core; the others then run alone. -Only unit,engine,w1,copy reruns the tests and W1.

.PARAMETER ExpectUnit
    The start of the unit tests' last line, for the step unit: by default the line predicted for the core of this
    script's commit by core\tests\tools\wincount.py (WINDOWS_TEST.md, section 7, step 4).

.PARAMETER ExpectEngine
    The start of the engine tests' last line, for the step engine (WINDOWS_TEST.md, section 7, step 5).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File E:\local_transcribe_windows\run_windows_tests.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File E:\local_transcribe_windows\run_windows_tests.ps1 -Only files,setup,unit,engine,w1,copy
#>
param(
    [string]$Share = '',
    [string]$M0 = 'C:\m0',
    [string]$Core = 'core.zip',
    [string[]]$Only = @(),
    [string[]]$Skip = @(),
    [string]$ExpectUnit = '874 passed, 278 skipped, 15 deselected',
    [string]$ExpectEngine = '15 passed'
)

$ErrorActionPreference = 'Stop'
# -File passes "a,b" as one string, not as a list
$Only = @($Only | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ })
$Skip = @($Skip | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ })
$Steps = @('files', 'setup', 'unit', 'engine', 'devices', 'sample', 'close', 'kill', 'ctrlc', 'accents', 'proxy',
           'noexe', 'missingdll', 'versions', 'w4', 'w1', 'w2', 'w3', 'w5', 'w6', 'w7', 'w8', 'w9', 'w10', 'copy')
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
$Jfk = Join-Path $M0 'core\tests\fixtures\jfk.mp3'
$TwoVoices = Join-Path $M0 'core\tests\fixtures\two_voices.mp3'
$Small = 'large-v3-turbo-q8_0'

function Selected([string]$Name) {
    if ($Skip -contains $Name) { return $false }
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
    Write-Text 'summary.txt' $line -Append
    $color = 'Yellow'
    if ($Status -eq 'OK') { $color = 'Green' } elseif ($Status -eq 'FAILED') { $color = 'Red' }
    Write-Host $line -ForegroundColor $color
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
    # Section 7, step 3
    $env:LT_WHISPER_SERVER = Join-Path $BIN 'whisper-server.exe'
    $nemo = Get-ChildItem (Join-Path $M0 'nemo') -Recurse -Filter nemo-speech.exe -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($nemo) { $env:LT_NEMO_SPEECH = $nemo.FullName } else { Remove-Item Env:LT_NEMO_SPEECH -ErrorAction SilentlyContinue }
    $env:LT_MODELS_DIR = Join-Path $M0 'models'
    $env:LT_DATA_DIR = Join-Path $M0 'data'
    $ff = Get-ChildItem (Join-Path $M0 'ffmpeg') -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($ff) { $env:LT_FFMPEG_DIR = $ff.DirectoryName }
    foreach ($v in 'LT_VOICES_DIR', 'LT_REQUIRE_ENGINE', 'HTTP_PROXY', 'HTTPS_PROXY') {
        Remove-Item "Env:$v" -ErrorAction SilentlyContinue
    }
}

function Step([string]$Name, [scriptblock]$Body) {
    if (-not (Selected $Name)) { return }
    Write-Host ''
    Write-Host "=== $Name ($(Get-Date -Format 'HH:mm:ss')) ===" -ForegroundColor Cyan
    Set-Location $M0
    try {
        & $Body
    } catch {
        Note $Name 'FAILED' ("{0} (script line {1})" -f $_.Exception.Message, $_.InvocationInfo.ScriptLineNumber)
    }
    Set-Location $M0
    Stop-Engines   # none left for the next step, whatever happened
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
    # Until `Engine` runs (and for whisper-server, transcribes: its log in `Folder` shows progress); false after
    # `Seconds`
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ((Count-Running $Engine) -gt 0) {
            if ($Engine -ne 'whisper-server') { Start-Sleep 3; return $true }
            $logs = Get-ChildItem (Join-Path $Folder 'logs') -Recurse -Filter whisper-server.log -ErrorAction SilentlyContinue
            foreach ($l in $logs) {
                # Get-Content reads a file the server still writes; Select-String -Path may not
                if (Get-Content $l.FullName -ErrorAction SilentlyContinue | Select-String -Pattern 'progress =' -Quiet) {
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

function Window-Check([string]$Step, [string]$Engine, [string]$Action, [string]$Name, [string[]]$Arguments,
                      [string]$CheckFile, [switch]$Fresh) {
    # One of the sheet's checks by hand: the core started in a window of its own, `Action` (close, kill or ctrlc) once
    # `Engine` works, then how many of `Engine` are left. The last of `Arguments` is the output folder; with -Fresh it
    # is emptied first, so that no log of an earlier run sets the action off early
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
    } else {
        $sent = Send-CtrlC $started
        $how = "Ctrl+C sent (helper exit code $sent)"
        if (-not $started.Launcher.WaitForExit(60000)) { $how += '; the core did not end within 60 s' }
        Start-Sleep 2
    }
    $left = Count-Running $Engine
    $line = "$Engine left: $left"
    if ($Action -eq 'ctrlc') {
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
    } elseif ($Action -eq 'close') {
        Check $Step (($left -eq 0) -and $coreGone -ne $null) "$line ($how)" "$Engine left: 0, the core ended"
    } else {
        Check $Step ($left -eq 0) "$line ($how)" "$Engine left: 0"
    }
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
    Rename-Item $Out $was
    Write-Host "the earlier results are now in $M0\$was"
}
New-Item -ItemType Directory -Force $Out | Out-Null
$RunStart = Get-Date
Write-Text 'summary.txt' @("run of $($RunStart.ToString('yyyy-MM-dd HH:mm')); steps: $(if ($Only.Count) { $Only -join ', ' } else { 'all' })$(if ($Skip.Count) { '; skipped: ' + ($Skip -join ', ') })")

Step 'files' {
    # Section 1: the shared folder's files to C:\m0 (those already there and whole are kept), then their sha256
    Copy-Item (Join-Path $Share 'SHA256SUMS.txt') $M0 -Force
    $sums = @(Get-Content (Join-Path $M0 'SHA256SUMS.txt') | Where-Object { $_ -match '^[0-9a-fA-F]{64} [ *]' })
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
    Write-Text 'hashes.txt' $report
    $report | ForEach-Object { Write-Host $_ }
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
    Note 'setup' 'FAILED' "$LT is not there: run the step setup first"
}

Step 'unit' {
    # Section 7, step 4
    Set-Location (Join-Path $M0 'core')
    $r = Run-Native $PY @('-m', 'pytest', '-q', '-rs', '-m', 'not engine', '-p', 'no:cacheprovider', '--continue-on-collection-errors') 'core_unit.txt'
    $last = @($r.Lines | Where-Object { $_ -match '\d+ (passed|failed|error)' })[-1]
    Check 'unit' (($last -match ('^' + [regex]::Escape($ExpectUnit) + '(,| in )')) -and ($last -notmatch 'failed|error')) $last $ExpectUnit
}

Step 'engine' {
    # Section 7, step 5
    Set-Location (Join-Path $M0 'core')
    $env:LT_REQUIRE_ENGINE = '1'
    try {
        $r = Run-Native $PY @('-m', 'pytest', '-q', '-rs', '-m', 'engine', '-p', 'no:cacheprovider', '--continue-on-collection-errors', '--basetemp', (Join-Path $Out 'core_engine_tmp')) 'core_engine.txt'
    } finally {
        Remove-Item Env:LT_REQUIRE_ENGINE -ErrorAction SilentlyContinue
    }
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
    foreach ($d in (Join-Path $M0 "mod${EGRAVE}les"), (Join-Path $M0 "mod${EGRAVE}les-$OMEGA")) {
        $i++
        New-Item -ItemType Directory -Force $d | Out-Null
        foreach ($m in 'ggml-large-v3-turbo-q8_0.bin', 'ggml-silero-v6.2.0.bin', 'Nemotron-3-Diarization.q8_0.gguf', 'voxceleb_resnet34_LM.onnx') {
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
    Write-Text 'versions.txt' (@($v) + "$($w.ProductName) $($w.DisplayVersion), build $($w.CurrentBuild).$($w.UBR)")
    Note 'versions' 'OK' (@($v) -join '; ')
}

Step 'w4' {
    # Section 8.1: nemo-speech's own device lines, then the core's listing
    $r = Run-Native $env:LT_NEMO_SPEECH @('--verbose', 'doctor', '--json') -Quiet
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
        $r = Run-Native $env:LT_NEMO_SPEECH @('--json', 'diarize', 'audio.wav', '--config', 'direct.yaml', '--preset', 'v3-offline', '--device', 'cpu', '--format', 'json', '-o', 'direct.json', '--force') -Quiet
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
        [void](Run-Native (Join-Path $env:LT_FFMPEG_DIR 'ffmpeg.exe') @('-v', 'error', '-stream_loop', '4', '-i', $Sample, '-c', 'copy', $long))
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
    Copy-Item (Split-Path $env:LT_NEMO_SPEECH) $copy -Recurse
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
    $refused = ($d.Lines -match 'unknown setting max_line in \[voices\] \(max_line goes under \[subtitles\]\)').Count -gt 0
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

Step 'copy' {
    # To <shared folder>\results\run-<date>-<time>: out, and the projects of W1, W7 and W8
    $dest = Join-Path $Share ('results\run-' + $RunStart.ToString('yyyy-MM-dd-HHmm'))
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
}

[Console]::OutputEncoding = $SavedOutputEncoding
Set-Location $M0
Write-Host ''
Write-Host "Done in $([math]::Round(((Get-Date) - $RunStart).TotalMinutes)) min. Summary ($Out\summary.txt):" -ForegroundColor Cyan
Get-Content (Join-Path $Out 'summary.txt') -Encoding UTF8 | ForEach-Object { Write-Host $_ }
