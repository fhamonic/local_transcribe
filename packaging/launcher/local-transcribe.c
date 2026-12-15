/* local-transcribe.exe: runs the bundle's own Python on the core, with this program's arguments unchanged.
 *
 *   <this folder>\runtime\python\python.exe -I -B -m local_transcribe <arguments>
 *
 * The core is a child process in the same console. A video dropped on the program arrives as its argument, and the
 * window Explorer opened for it stays open until Enter is pressed. Built with mingw-w64 (build.sh). */
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <wchar.h>

#define PYTHON L"runtime\\python\\python.exe"
#define OPTIONS L" -I -B -m local_transcribe"
#define LONGEST 32768 /* characters: CreateProcess's limit on a command line, its NUL included */

static HANDLE job;
static JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits;

/* On stderr, as the core's own messages: in UTF-16 on a console, which shows any path. To a file or a pipe in UTF-8,
 * where the core writes in Windows' ANSI code page: that page lacks some characters of a path. */
static void say(const wchar_t *text)
{
    static char bytes[4 * LONGEST];
    HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
    DWORD mode, done;
    int n;
    if (GetConsoleMode(err, &mode)) {
        WriteConsoleW(err, text, lstrlenW(text), &done, NULL);
    } else if ((n = WideCharToMultiByte(CP_UTF8, 0, text, -1, bytes, sizeof bytes, NULL, NULL)) > 1) {
        WriteFile(err, bytes, n - 1, &done, NULL);
    }
}

/* The core receives each of these events too, and ends by itself: this process only has to outlast it, for its exit
 * code. A handler, not SetConsoleCtrlHandler(NULL, TRUE): the core would inherit that, and ignore Ctrl+C. */
static BOOL WINAPI on_event(DWORD event)
{
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) {
        /* The window closes, or the session ends. Windows ends this process as soon as this returns, which closes the
         * job: without this, that would kill the core instead of leaving it to its own event. */
        limits.BasicLimitInformation.LimitFlags &= ~JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits);
    }
    return TRUE;
}

/* What follows the program's name on the command line, as it was written: quoting the arguments again would need every
 * rule of how programs split them */
static const wchar_t *arguments(void)
{
    const wchar_t *p = GetCommandLineW();
    BOOL quoted = FALSE;
    for (; *p && (quoted || (*p != L' ' && *p != L'\t')); p++)
        if (*p == L'"')
            quoted = !quoted;
    while (*p == L' ' || *p == L'\t')
        p++;
    return p;
}

static DWORD run(void)
{
    static wchar_t folder[LONGEST], command[LONGEST + 64], message[2 * LONGEST];
    STARTUPINFOW start = {0};
    PROCESS_INFORMATION core;
    const DWORD streams[] = {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
    HANDLE inherited[3];
    const wchar_t *rest = arguments();
    DWORD n = GetModuleFileNameW(NULL, folder, LONGEST), code = 1;
    int i;

    if (n == 0 || n >= LONGEST) {
        say(L"error: local-transcribe.exe cannot find its own folder\n");
        return 1;
    }
    while (n && folder[n - 1] != L'\\')
        n--;
    folder[n] = 0;
    if (n + lstrlenW(PYTHON OPTIONS) + lstrlenW(rest) + 4 > LONGEST) {
        say(L"error: the command line is too long\n");
        return 1;
    }
    swprintf(command, LONGEST, L"%ls" PYTHON, folder);
    if (GetFileAttributesW(command) == INVALID_FILE_ATTRIBUTES) {
        swprintf(message, 2 * LONGEST, L"error: %ls not found: local-transcribe.exe runs only from its whole folder. If "
                 L"you opened it inside the zip file, extract the zip first (right-click it, Extract All).\n", command);
        say(message);
        return 1;
    }
    swprintf(command, LONGEST, L"\"%ls" PYTHON L"\"" OPTIONS L"%ls%ls", folder, *rest ? L" " : L"", rest);

    /* The core ends with this process, however it ends. Its engines stay outside this job, as under pip's launcher
     * (SILENT_BREAKAWAY_OK): the core ties them to itself with a job of its own (proc.py). */
    job = CreateJobObjectW(NULL, NULL);
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits);
    SetConsoleCtrlHandler(on_event, TRUE);

    start.cb = sizeof start;
    start.dwFlags = STARTF_USESTDHANDLES;
    for (i = 0; i < 3; i++) {
        inherited[i] = GetStdHandle(streams[i]);
        SetHandleInformation(inherited[i], HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    }
    start.hStdInput = inherited[0];
    start.hStdOutput = inherited[1];
    start.hStdError = inherited[2];
    if (!CreateProcessW(NULL, command, NULL, NULL, TRUE, CREATE_SUSPENDED, NULL, NULL, &start, &core)) {
        swprintf(message, 2 * LONGEST, L"error: Windows error %lu starting %ls\n", GetLastError(), command);
        say(message);
        return 1;
    }
    AssignProcessToJobObject(job, core.hProcess);
    ResumeThread(core.hThread);
    WaitForSingleObject(core.hProcess, INFINITE);
    GetExitCodeProcess(core.hProcess, &code);
    if (code == STATUS_DLL_NOT_FOUND || code == STATUS_ENTRYPOINT_NOT_FOUND) { /* Python itself could not start */
        swprintf(message, 2 * LONGEST, L"error: local-transcribe cannot start (0x%08lX): a file of its folder is "
                 L"missing or is not the right one. Extract the zip again (right-click it, Extract All).\n", code);
        say(message);
    } else if (code >= 0xC0000000 && code != STATUS_CONTROL_C_EXIT) { /* a crash: the core cannot tell of it */
        swprintf(message, 2 * LONGEST, L"error: local-transcribe ended unexpectedly (0x%08lX)\n", code);
        say(message);
    }
    return code;
}

/* Whether Explorer opened a window for this program, alone on its console, and closes it when the program ends. Asked
 * before the core starts; the core then counts two processes, and does not ask for Enter itself. A console can also be
 * one that nobody sees, where no Enter would ever come: that of a program which redirects a stream, or starts this one
 * hidden or without a window, and that of a service or of a task run while nobody is signed in, whose session is 0.
 * With kernel32 alone: Windows does not tell a program that loads user32.dll that the session ends (on_event). */
static BOOL own_window(void)
{
    DWORD ids[2], n, session;
    STARTUPINFOW start;
    GetStartupInfoW(&start);
    return GetConsoleProcessList(ids, 2) == 1 && GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &n)
           && GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &n) && GetConsoleMode(GetStdHandle(STD_ERROR_HANDLE), &n)
           && GetConsoleWindow() && !((start.dwFlags & STARTF_USESHOWWINDOW) && start.wShowWindow == SW_HIDE)
           && !(ProcessIdToSessionId(GetCurrentProcessId(), &session) && session == 0);
}

int wmain(void)
{
    BOOL waits = own_window();
    DWORD code = run(), done;
    wchar_t key;
    if (waits) {
        HANDLE in = CreateFileW(L"CONIN$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                                OPEN_EXISTING, 0, NULL);
        say(L"Press Enter to close this window.");
        FlushConsoleInputBuffer(in); /* what was typed during the run is not the answer */
        while (ReadConsoleW(in, &key, 1, &done, NULL) && done && key != L'\n')
            ;
    }
    return (int)code;
}
